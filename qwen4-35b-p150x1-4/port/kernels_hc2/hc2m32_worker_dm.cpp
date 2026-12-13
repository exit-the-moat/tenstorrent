// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// hcfuse2 M=32 worker data movement (64 worker cores m = 0..63, paired with 4 stream reducers SR[0..3]):
//   - Built for B=4 x R=8 = 32 rows (1 exact full Tensix 32x32 tile!)
//   - Reads full 32x32 bf16 tiles (2048 B, 1 NOC read/tile) of h, nw, optional o_prev & 256-B compact iv_prev
//   - Stages full-tile partials + 32-row packed sum-of-squares to SR[s] (16 workers/stream)
//   - Receives dual-NOC multicast of zl[0..7] + 512-B [v_pk(256B) | rq_pk(256B)] in cb_zl[8]
//   - Sends full-tile p2 partials to combiners (m < 16)
//   - Compile-time modes:
//       COMBINE:  0 = none (final HC), 1 = full [1,4,32,2048] injb, 2 = compact 256-B 8-bank-striped inj_v (written by SR[0])
//       FUSE_INJ: 0 = plain hc2_m32(h), 1 = fused h_new = h_prev + inj_v[t,s] * o_prev
//       WRITE_H:  0 = no h_out, 1 = write h_new (full 32 rows) to DRAM h_out during W_ZLWAIT (0 us critical path)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a = 0, cb_n = 1, cb_ones = 2, cb_w1a = 3, cb_w1b = 4;
constexpr uint32_t cb_p1 = 7, cb_st = 8, cb_rb_out = 15;
constexpr uint32_t cb_zl = 16, cb_rb = 17, cb_w2a = 18, cb_w2b = 19;
constexpr uint32_t cb_p2 = 22, cb_rp = 23, cb_mix = 24, cb_inj = 25;
constexpr uint32_t cb_o = 26, cb_injs = 27, cb_hw = 29;

constexpr uint32_t BF_PAGE = 2048;
constexpr uint32_t B8_PAGE = 1088;
constexpr uint32_t IV_BYTES = 256;  // 32 rows * 4 streams * 2 B = 256 B (64-B aligned!)

static FORCE_INLINE void broadcast_rows32_to_tile(uint32_t* dst32, const uint16_t* vals32) {
    for (uint32_t t = 0; t < 16; t++) {
        const uint16_t v = vals32[t];
        const uint32_t vp = (uint32_t(v) << 16) | uint32_t(v);
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; i++) {
            dst32[t * 8 + i] = vp;
            dst32[128 + t * 8 + i] = vp;
        }
    }
    for (uint32_t r = 0; r < 16; r++) {
        const uint16_t v = vals32[16 + r];
        const uint32_t vp = (uint32_t(v) << 16) | uint32_t(v);
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; i++) {
            dst32[256 + r * 8 + i] = vp;
            dst32[384 + r * 8 + i] = vp;
        }
    }
}

void kernel_main() {
    constexpr uint32_t ROLE     = get_compile_time_arg_val(0);
    constexpr uint32_t COMBINE  = get_compile_time_arg_val(1);
    constexpr uint32_t FUSE_INJ = get_compile_time_arg_val(2);
    constexpr uint32_t WRITE_H  = get_compile_time_arg_val(3);

    constexpr auto h_a    = TensorAccessorArgs<4>();
    constexpr auto nw_a   = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto w1_a   = TensorAccessorArgs<nw_a.next_compile_time_args_offset()>();
    constexpr auto w2_a   = TensorAccessorArgs<w1_a.next_compile_time_args_offset()>();
    constexpr auto mx_a   = TensorAccessorArgs<w2_a.next_compile_time_args_offset()>();
    constexpr auto ib_a   = TensorAccessorArgs<mx_a.next_compile_time_args_offset()>();
    constexpr auto o_a    = TensorAccessorArgs<ib_a.next_compile_time_args_offset()>();
    constexpr auto iv_a   = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto hout_a = TensorAccessorArgs<iv_a.next_compile_time_args_offset()>();

    const uint32_t h_addr    = get_arg_val<uint32_t>(0);
    const uint32_t nw_addr   = get_arg_val<uint32_t>(1);
    const uint32_t w1_addr   = get_arg_val<uint32_t>(2);
    const uint32_t w2_addr   = get_arg_val<uint32_t>(3);
    const uint32_t mx_addr   = get_arg_val<uint32_t>(4);
    const uint32_t ib_addr   = get_arg_val<uint32_t>(5);
    const uint32_t o_addr    = get_arg_val<uint32_t>(6);
    const uint32_t iv_addr   = get_arg_val<uint32_t>(7);
    const uint32_t hout_addr = get_arg_val<uint32_t>(8);
    const uint32_t m         = get_arg_val<uint32_t>(9);
    const uint32_t rx        = get_arg_val<uint32_t>(10);
    const uint32_t ry        = get_arg_val<uint32_t>(11);
    const uint32_t cx        = get_arg_val<uint32_t>(12);
    const uint32_t cy        = get_arg_val<uint32_t>(13);

    const uint32_t s = m >> 4;
    const uint32_t k_in_s = m & 15;
    const uint32_t w1_p0 = 36 * m;
    const uint32_t w2_p0 = 32 * m;

    if constexpr (ROLE == 0) {
        const auto hh = TensorAccessor(h_a, h_addr, BF_PAGE);
        const auto w1 = TensorAccessor(w1_a, w1_addr, B8_PAGE);
        const auto w2 = TensorAccessor(w2_a, w2_addr, B8_PAGE);
        CircularBuffer ca(cb_a), c1(cb_ones), cw1a(cb_w1a), cw2a(cb_w2a), crb(cb_rb), cz(cb_zl);

        // 1. Read full 32x32 tiles of h[4m..4m+3] (+ 256-B compact inj_v if FUSE_INJ) and fill col 0 of cb_ones
        ca.reserve_back(4);
        const uint32_t pa = ca.get_write_ptr();
        {
            for (uint32_t k = 0; k < 4; k++) {
                noc_async_read(hh.get_noc_addr(4 * m + k), pa + k * BF_PAGE, BF_PAGE);
            }
            uint32_t pinjs = 0;
            uint32_t iv_tmp = 0;
            if constexpr (FUSE_INJ >= 1) {
                const auto iv = TensorAccessor(iv_a, iv_addr, BF_PAGE);
                CircularBuffer cinjs(cb_injs);
                cinjs.reserve_back(1);
                pinjs = cinjs.get_write_ptr();
                iv_tmp = pinjs;  // copied to stack before tile expansion
                noc_async_read(iv.get_noc_addr(m & 7), iv_tmp, IV_BYTES);
            }
            c1.reserve_back(1);
            uint16_t* one16 = reinterpret_cast<uint16_t*>(c1.get_write_ptr());
            #pragma GCC unroll 8
            for (uint32_t r = 0; r < 16; r++) {
                one16[r * 16] = 0x3F80u;
                one16[512 + r * 16] = 0x3F80u;
            }
            asm volatile("" ::: "memory");
            c1.push_back(1);
            noc_async_read_barrier();
            if constexpr (FUSE_INJ >= 1) {
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint16_t* iv16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(iv_tmp);
                uint16_t iv_loc[32];
                for (uint32_t t = 0; t < 32; t++) iv_loc[t] = iv16[t * 4 + s];
                broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(pinjs), iv_loc);
                asm volatile("" ::: "memory");
                CircularBuffer(cb_injs).push_back(1);
            }
        }
        ca.push_back(4);

        // 2. Read W1a (20 bfp8 tiles = 4 bank-staggered reads of 5 tiles)
        cw1a.reserve_back(20);
        const uint32_t pw1a = cw1a.get_write_ptr();
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t b = (k + m) & 3;
            noc_async_read(w1.get_noc_addr(w1_p0 + b), pw1a + b * 5 * B8_PAGE, 5 * B8_PAGE);
        }
        noc_async_read_barrier();
        cw1a.push_back(20);

        // 3. Prefetch W2a (16 bfp8 tiles) during reduction
        cw2a.reserve_back(16);
        const uint32_t pw2a = cw2a.get_write_ptr();
        const uint32_t b_a0 = (m & 1) ? 4 : 0;
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t b = (k + m) & 3;
            noc_async_read(w2.get_noc_addr(w2_p0 + b_a0 + b), pw2a + b * 4 * B8_PAGE, 4 * B8_PAGE);
        }
        noc_async_read_barrier();
        cw2a.push_back(16);

        // 4. Hidden inside W_ZLWAIT: write h_new (full 32 rows) to DRAM h_out
        if constexpr (FUSE_INJ >= 1 && WRITE_H == 1) {
            const auto ho = TensorAccessor(hout_a, hout_addr, BF_PAGE);
            CircularBuffer chw(cb_hw);
            chw.wait_front(4);
            const uint32_t phw = chw.get_read_ptr();
            for (uint32_t k = 0; k < 4; k++) {
                noc_async_write(phw + k * BF_PAGE, ho.get_noc_addr(4 * m + k), BF_PAGE);
            }
        }

        // 5. Wait for direct hardware-multicast zl[0..7] + 512-B [v_pk(256B) | rq_pk(256B)] in cb_zl[8] (sem 1)
        cz.reserve_back(9);
        crb.reserve_back(1);
        volatile tt_l1_ptr uint32_t* sem_zl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        noc_semaphore_wait_min(sem_zl, 1);
        cz.push_back(9);

        // Build full 32-row cb_rb while TRISC runs C_MM2 (100% hidden!)
        invalidate_l1_cache();
        const uint32_t t8_addr = cz.get_read_ptr() + 8 * BF_PAGE;
        const volatile tt_l1_ptr uint16_t* rq16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(t8_addr + 256 + s * 64);
        uint16_t rq_loc[32];
        for (uint32_t t = 0; t < 32; t++) rq_loc[t] = rq16[t];
        broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(crb.get_write_ptr()), rq_loc);
        asm volatile("" ::: "memory");
        crb.push_back(1);

        if constexpr (FUSE_INJ >= 1 && WRITE_H == 1) {
            noc_async_write_barrier();
            CircularBuffer(cb_hw).pop_front(4);
        }
    } else {
        const auto nw = TensorAccessor(nw_a, nw_addr, BF_PAGE);
        const auto w1 = TensorAccessor(w1_a, w1_addr, B8_PAGE);
        const auto w2 = TensorAccessor(w2_a, w2_addr, B8_PAGE);
        const auto mx = TensorAccessor(mx_a, mx_addr, BF_PAGE);
        CircularBuffer cn(cb_n), cw1b(cb_w1b), cw2b(cb_w2b), cp1(cb_p1), cst(cb_st);
        const uint32_t zl_base = CircularBuffer(cb_zl).get_read_ptr();

        // 1. Read full 32x32 tiles of nw[4m..4m+3] (+ o_prev[4*(m&15)..+3] if FUSE_INJ)
        cn.reserve_back(4);
        const uint32_t pn = cn.get_write_ptr();
        {
            for (uint32_t k = 0; k < 4; k++) {
                noc_async_read(nw.get_noc_addr(4 * m + k), pn + k * BF_PAGE, BF_PAGE);
            }
            if constexpr (FUSE_INJ >= 1) {
                const auto oo = TensorAccessor(o_a, o_addr, BF_PAGE);
                CircularBuffer co(cb_o);
                constexpr uint32_t NO = (FUSE_INJ >= 2) ? (4u * FUSE_INJ) : 4u;
                co.reserve_back(NO);
                const uint32_t po = co.get_write_ptr();
                const uint32_t om0 = 4 * k_in_s;
                for (uint32_t s_i = 0; s_i < FUSE_INJ; s_i++) {
                    const uint32_t p_off = s_i * 64u + om0;
                    const uint32_t dst_b = po + s_i * 4u * BF_PAGE;
                    for (uint32_t k = 0; k < 4; k++) {
                        const uint32_t kk = (k + s) & 3;
                        noc_async_read(oo.get_noc_addr(p_off + kk), dst_b + kk * BF_PAGE, BF_PAGE);
                    }
                }
            }
            noc_async_read_barrier();
        }
        cn.push_back(4);
        if constexpr (FUSE_INJ >= 1) {
            CircularBuffer(cb_o).push_back((FUSE_INJ >= 2) ? (4u * FUSE_INJ) : 4u);
        }

        // 2. Read W1b (16 bfp8 tiles)
        cw1b.reserve_back(16);
        const uint32_t pw1b = cw1b.get_write_ptr();
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t b = (k + m) & 3;
            noc_async_read(w1.get_noc_addr(w1_p0 + 4 + b), pw1b + b * 4 * B8_PAGE, 4 * B8_PAGE);
        }
        noc_async_read_barrier();
        cw1b.push_back(16);

        // 3. Prefetch W2b (16 bfp8 tiles)
        cw2b.reserve_back(16);
        const uint32_t pw2b = cw2b.get_write_ptr();
        const uint32_t b_b0 = (m & 1) ? 0 : 4;
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t b = (k + m) & 3;
            noc_async_read(w2.get_noc_addr(w2_p0 + b_b0 + b), pw2b + b * 4 * B8_PAGE, 4 * B8_PAGE);
        }

        // 4. Incremental staging of full-tile Phase-1 partials to SR[s].cb_st[0..144]
        const uint32_t st_base = cst.get_write_ptr();
        const uint32_t ss_scratch = CircularBuffer(cb_rb_out).get_write_ptr();  // unused on workers!
        {
            // ss: pack 32 rows' col-0 scalars -> face 0 (rows 0..15) & face 1 (rows 16..31) row k_in_s of tile 144;
            // zero faces 2 & 3 row k_in_s (all 32-B writes, 16-B aligned, race-free across k_in_s=0..15!)
            cp1.wait_front(1);
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint16_t* ss_in = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cp1.get_read_ptr());
            volatile tt_l1_ptr uint16_t* ss_pk = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ss_scratch);
            for (uint32_t r = 0; r < 16; r++) {
                ss_pk[r]      = ss_in[r * 16];         // face 0 col 0, rows 0..15
                ss_pk[16 + r] = ss_in[512 + r * 16];   // face 2 col 0, rows 16..31
                ss_pk[32 + r] = 0;                     // zeros for faces 2 & 3
            }
            asm volatile("" ::: "memory");
            const uint32_t ss_tile = st_base + 144 * BF_PAGE;
            noc_async_write(ss_scratch,      get_noc_addr(rx, ry, ss_tile + k_in_s * 32),        32);
            noc_async_write(ss_scratch + 32, get_noc_addr(rx, ry, ss_tile + 512 + k_in_s * 32),  32);
            noc_async_write(ss_scratch + 64, get_noc_addr(rx, ry, ss_tile + 1024 + k_in_s * 32), 32);
            noc_async_write(ss_scratch + 64, get_noc_addr(rx, ry, ss_tile + 1536 + k_in_s * 32), 32);
            cp1.pop_front(1);

            // nt = 5..8 (full tiles!)
            cp1.wait_front(4);
            const uint32_t p_hi = cp1.get_read_ptr();
            for (uint32_t j = 0; j < 4; j++) {
                const uint32_t src = p_hi + j * BF_PAGE;
                const uint32_t dst = st_base + ((5 + j) * 16 + k_in_s) * BF_PAGE;
                noc_async_write(src, get_noc_addr(rx, ry, dst), BF_PAGE);
            }
            cp1.pop_front(4);

            // nt = 0..3
            cp1.wait_front(4);
            const uint32_t p_lo = cp1.get_read_ptr();
            for (uint32_t j = 0; j < 4; j++) {
                const uint32_t src = p_lo + j * BF_PAGE;
                const uint32_t dst = st_base + (j * 16 + k_in_s) * BF_PAGE;
                noc_async_write(src, get_noc_addr(rx, ry, dst), BF_PAGE);
            }
            cp1.pop_front(4);

            // nt = 4
            cp1.wait_front(1);
            const uint32_t p_4 = cp1.get_read_ptr();
            const uint32_t dst4 = st_base + (4 * 16 + k_in_s) * BF_PAGE;
            noc_async_write(p_4, get_noc_addr(rx, ry, dst4), BF_PAGE);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(0)), 1);
            noc_async_atomic_barrier();
            cp1.pop_front(1);
        }

        // 5. Finish W2b prefetch
        noc_async_read_barrier();
        cw2b.push_back(16);

        // 6. Full injb DRAM write ONLY when COMBINE == 1 (COMBINE == 2 writes compact inj_v from SR[0])
        if constexpr (COMBINE == 1) {
            const auto ib = TensorAccessor(ib_a, ib_addr, BF_PAGE);
            volatile tt_l1_ptr uint32_t* sem_zl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
            noc_semaphore_wait_min(sem_zl, 1);
            invalidate_l1_cache();
            CircularBuffer cinj(cb_inj);
            const volatile tt_l1_ptr uint16_t* v16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(zl_base + 8 * BF_PAGE);
            cinj.reserve_back(1);
            const uint32_t pinj = cinj.get_write_ptr();
            uint16_t v_loc[32];
            for (uint32_t t = 0; t < 32; t++) v_loc[t] = v16[t * 4 + s];
            broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(pinj), v_loc);
            asm volatile("" ::: "memory");
            for (uint32_t i = 0; i < 4; i++) {
                noc_async_write(pinj, ib.get_noc_addr(4 * m + i), BF_PAGE);
            }
        }

        // 7. Send full-tile p2 (m >= 16) or combine & write mixed (m < 16)
        CircularBuffer crp(cb_rp);
        crp.reserve_back(12);
        const uint32_t rp_base = crp.get_write_ptr();
        if (m >= 16) {
            CircularBuffer cp2(cb_p2);
            cp2.wait_front(4);
            const uint32_t ps = cp2.get_read_ptr();
            const uint32_t slot = 4 * (s - 1);
            for (uint32_t i = 0; i < 4; i++) {
                noc_async_write(ps + i * BF_PAGE, get_noc_addr(cx, cy, rp_base + (slot + i) * BF_PAGE), BF_PAGE);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(2)), 1);
            noc_async_atomic_barrier();
            cp2.pop_front(4);
        } else {
            volatile tt_l1_ptr uint32_t* sem_rp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
            noc_semaphore_wait_min(sem_rp, 3);
            crp.push_back(12);
            CircularBuffer cm(cb_mix);
            cm.wait_front(4);
            const uint32_t ms = cm.get_read_ptr();
            for (uint32_t i = 0; i < 4; i++) {
                noc_async_write(ms + i * BF_PAGE, mx.get_noc_addr(4 * m + i), BF_PAGE);
            }
            noc_async_write_barrier();
            cm.pop_front(4);
        }
    }
}
