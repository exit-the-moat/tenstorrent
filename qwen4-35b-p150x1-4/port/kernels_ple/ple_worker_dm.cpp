// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Q4_PLE_FUSE worker data movement (64 workers m = 0..63 on (0,0)..(7,7)):
//   stream s = m >> 4 (0..3), chunk c = m & 15 (0..15), owns tiles 4c..4c+3 of stream s.
//   Inputs:
//     pkv   : [1, 1, 10240] bf16 TILE (WIDTH_SHARDED L1 or interleaved): tiles s*64 + 4c..+3 = pk[s], tiles 256 + 4c..+3 = pv
//     hr    : [1, 4, 1, 2048] bf16 TILE DRAM (ple_h_in)
//     w_all : [1, 28, 1, 2048] bf16 TILE DRAM (0..3=gk, 4..7=gq, 8..11=gc, 12..15=w0, 16..19=w1, 20..23=w2, 24..27=w3)
//     cb_all: [1, 36, 1, 2048] bf16 TILE DRAM (slot*4 + s for slot=0..8) — shifted in place at end
//     out   : [1, 4, 1, 2048] bf16 TILE DRAM (ple_buf)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_pk   = 0;   // 4 bf16
constexpr uint32_t cb_hr   = 1;   // 4 bf16
constexpr uint32_t cb_pv   = 2;   // 4 bf16
constexpr uint32_t cb_gk   = 3;   // 4 bf16
constexpr uint32_t cb_gq   = 4;   // 4 bf16
constexpr uint32_t cb_gc   = 5;   // 4 bf16
constexpr uint32_t cb_w0   = 6;   // 4 bf16
constexpr uint32_t cb_w1   = 7;   // 4 bf16
constexpr uint32_t cb_w2   = 8;   // 4 bf16
constexpr uint32_t cb_w3   = 9;   // 4 bf16
constexpr uint32_t cb_c0   = 10;  // 4 bf16
constexpr uint32_t cb_c3   = 11;  // 4 bf16
constexpr uint32_t cb_c6   = 12;  // 4 bf16
constexpr uint32_t cb_one  = 13;  // 1 bf16 (col 0 = 1.0 for row sum)
constexpr uint32_t cb_p1   = 14;  // 3 fp32 (sp, sh, sv)
constexpr uint32_t cb_sc1  = 15;  // 2 bf16 (rsqrt_pk, rsqrt_hr broadcast tiles)
constexpr uint32_t cb_p2   = 16;  // 1 fp32 (dot)
constexpr uint32_t cb_sc2  = 17;  // 2 bf16 (gsig, gvn_scale broadcast tiles)
constexpr uint32_t cb_gvn  = 18;  // 4 bf16
constexpr uint32_t cb_out  = 19;  // 4 bf16
// Shared-address scratch CBs matching reducer CB indices:
constexpr uint32_t cb_r1   = 20;  // 1 fp32 (reducer Stage-1 inbox: 16 x 16 B)
constexpr uint32_t cb_r2   = 21;  // 1 fp32 (reducer Stage-2 inbox: 16 x 16 B)
constexpr uint32_t cb_sh   = 22;  // 32 bf16 (shift staging: 8 slots x 4 tiles; only row-0 128 B/tile used -> 4 KB!)

constexpr uint32_t BF_PAGE = 2048;
constexpr uint32_t F32_PAGE = 4096;

template <typename Acc>
inline void read_row0_4(const Acc& acc, uint32_t page0, uint32_t dst) {
    for (uint32_t k = 0; k < 4; k++) {
        const uint64_t src = acc.get_noc_addr(page0 + k);
        noc_async_read(src, dst + k * BF_PAGE, 64);
        noc_async_read(src + 512, dst + k * BF_PAGE + 512, 64);
    }
}

template <typename Acc>
inline void write_row0_4(const Acc& acc, uint32_t page0, uint32_t src) {
    for (uint32_t k = 0; k < 4; k++) {
        const uint64_t dst = acc.get_noc_addr(page0 + k);
        noc_async_write(src + k * BF_PAGE, dst, 64);
        noc_async_write(src + k * BF_PAGE + 512, dst + 512, 64);
    }
}

inline void fill_row0_bcast(uint32_t ptr, uint16_t val) {
    const uint32_t vp = (uint32_t(val) << 16) | uint32_t(val);
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ptr);
    for (uint32_t i = 0; i < 8; i++) {
        p[i] = vp;
        p[128 + i] = vp;
    }
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr auto pkv_a = TensorAccessorArgs<1>();
    constexpr auto hr_a  = TensorAccessorArgs<pkv_a.next_compile_time_args_offset()>();
    constexpr auto w_a   = TensorAccessorArgs<hr_a.next_compile_time_args_offset()>();
    constexpr auto cb_a  = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto out_a = TensorAccessorArgs<cb_a.next_compile_time_args_offset()>();

    const uint32_t pkv_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t hr_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t w_addr   = get_common_arg_val<uint32_t>(2);
    const uint32_t cb_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t m  = get_arg_val<uint32_t>(0);
    const uint32_t rx = get_arg_val<uint32_t>(1);
    const uint32_t ry = get_arg_val<uint32_t>(2);

    const uint32_t s = m >> 4;
    const uint32_t c = m & 15;
    const uint32_t t0 = 4 * c;
    const uint32_t s_pg = s * 64 + t0;

    // Reserve shared-address CBs early so addresses match reducer cores
    CircularBuffer cr1(cb_r1), cr2(cb_r2);
    cr1.reserve_back(1);
    cr2.reserve_back(1);
    const uint32_t r1_base = cr1.get_write_ptr();
    const uint32_t r2_base = cr2.get_write_ptr();

    if constexpr (ROLE == 0) {
        const auto pkv = TensorAccessor(pkv_a, pkv_addr, BF_PAGE);
        const auto hr  = TensorAccessor(hr_a, hr_addr, BF_PAGE);
        const auto ww  = TensorAccessor(w_a, w_addr, BF_PAGE);

        CircularBuffer cpk(cb_pk), chr(cb_hr), cpv(cb_pv), cone(cb_one);
        cpk.reserve_back(4); chr.reserve_back(4); cpv.reserve_back(4); cone.reserve_back(1);
        read_row0_4(pkv, s_pg, cpk.get_write_ptr());
        read_row0_4(hr, s_pg, chr.get_write_ptr());
        read_row0_4(pkv, 256 + t0, cpv.get_write_ptr());

        // Zero cb_one and fill col 0 with 1.0f (bf16 0x3F80) while reads are in flight
        const uint32_t p1z = cone.get_write_ptr();
        const uint64_t z0 = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t z = 0; z < BF_PAGE; z += 512) noc_async_read(z0, p1z + z, 512);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint16_t* o16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p1z);
        for (uint32_t r = 0; r < 16; r++) {
            o16[r * 16] = 0x3F80u;
            o16[512 + r * 16] = 0x3F80u;
        }
        asm volatile("" ::: "memory");
        cone.push_back(1);
        cpk.push_back(4); chr.push_back(4); cpv.push_back(4);

        // Prefetch gk, gq, gc (needed for Stage 2 & Stage 3) while Stage-1 reduction runs!
        CircularBuffer cgk(cb_gk), cgq(cb_gq), cgc(cb_gc);
        cgk.reserve_back(4); cgq.reserve_back(4); cgc.reserve_back(4);
        read_row0_4(ww, (0 * 4 + s) * 64 + t0, cgk.get_write_ptr());
        read_row0_4(ww, (1 * 4 + s) * 64 + t0, cgq.get_write_ptr());
        read_row0_4(ww, (2 * 4 + s) * 64 + t0, cgc.get_write_ptr());
        noc_async_read_barrier();
        cgk.push_back(4); cgq.push_back(4); cgc.push_back(4);

        // Wait for Stage-1 broadcast [rsqrt_pk, rsqrt_hr] in r1_base (written by reducer s)
        CircularBuffer csc1(cb_sc1);
        csc1.reserve_back(2);
        volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        noc_semaphore_wait(sem1, 1);
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint16_t* sc1 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(r1_base);
        fill_row0_bcast(csc1.get_write_ptr(), sc1[0]);
        fill_row0_bcast(csc1.get_write_ptr() + BF_PAGE, sc1[1]);
        asm volatile("" ::: "memory");
        csc1.push_back(2);

        // Prefetch w0..w3 + cb[0,3,6] for Stage 3 while Stage-2 reduction runs!
        const auto cba = TensorAccessor(cb_a, cb_addr, BF_PAGE);
        CircularBuffer cw0(cb_w0), cw1(cb_w1), cw2(cb_w2), cw3(cb_w3), cc0(cb_c0), cc3(cb_c3), cc6(cb_c6);
        cw0.reserve_back(4); cw1.reserve_back(4); cw2.reserve_back(4); cw3.reserve_back(4);
        cc0.reserve_back(4); cc3.reserve_back(4); cc6.reserve_back(4);
        read_row0_4(ww, (3 * 4 + s) * 64 + t0, cw0.get_write_ptr());
        read_row0_4(ww, (4 * 4 + s) * 64 + t0, cw1.get_write_ptr());
        read_row0_4(ww, (5 * 4 + s) * 64 + t0, cw2.get_write_ptr());
        read_row0_4(ww, (6 * 4 + s) * 64 + t0, cw3.get_write_ptr());
        read_row0_4(cba, (0 * 4 + s) * 64 + t0, cc0.get_write_ptr());
        read_row0_4(cba, (3 * 4 + s) * 64 + t0, cc3.get_write_ptr());
        read_row0_4(cba, (6 * 4 + s) * 64 + t0, cc6.get_write_ptr());
        noc_async_read_barrier();
        cw0.push_back(4); cw1.push_back(4); cw2.push_back(4); cw3.push_back(4);
        cc0.push_back(4); cc3.push_back(4); cc6.push_back(4);

        // Wait for Stage-2 broadcast [gsig, gvn_scale] in r2_base (written by reducer s)
        CircularBuffer csc2(cb_sc2);
        csc2.reserve_back(2);
        volatile tt_l1_ptr uint32_t* sem3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
        noc_semaphore_wait(sem3, 1);
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint16_t* sc2 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(r2_base);
        fill_row0_bcast(csc2.get_write_ptr(), sc2[0]);
        fill_row0_bcast(csc2.get_write_ptr() + BF_PAGE, sc2[1]);
        asm volatile("" ::: "memory");
        csc2.push_back(2);

        // Prefetch cb_all slots 1..8 (row-0 128B/tile) into cb_sh for fast in-place shift!
        CircularBuffer csh(cb_sh);
        csh.reserve_back(32);
        const uint32_t shp = csh.get_write_ptr();
        for (uint32_t sl = 1; sl < 9; sl++) {
            read_row0_4(cba, (sl * 4 + s) * 64 + t0, shp + (sl - 1) * 4 * BF_PAGE);
        }
        noc_async_read_barrier();
        csh.push_back(32);
    } else {
        // BRISC: send Stage-1 (sp, sh, sv) and Stage-2 (dot) fp32 partials to reducer s, write ple_buf & shifted cb_all
        CircularBuffer cp1(cb_p1), cp2(cb_p2), cgvn(cb_gvn), cout(cb_out), csh(cb_sh);

        // Stage 1: wait for 3 fp32 partial tiles (sp, sh, sv), pack 3 floats into 16 B -> reducer s
        cp1.wait_front(3);
        invalidate_l1_cache();
        const uint32_t p1 = cp1.get_read_ptr();
        volatile tt_l1_ptr uint32_t* tmp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1);
        const uint32_t sp_u = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p1 + 0 * F32_PAGE);
        const uint32_t sh_u = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p1 + 1 * F32_PAGE);
        const uint32_t sv_u = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p1 + 2 * F32_PAGE);
        tmp[0] = sp_u; tmp[1] = sh_u; tmp[2] = sv_u; tmp[3] = 0;
        asm volatile("" ::: "memory");
        noc_async_write(p1, get_noc_addr(rx, ry, r1_base + c * 16), 16);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
        cp1.pop_front(3);

        // Stage 2: wait for 1 fp32 partial tile (dot), send 16 B -> reducer s
        cp2.wait_front(1);
        const uint32_t p2 = cp2.get_read_ptr();
        noc_async_write(p2, get_noc_addr(rx, ry, r2_base + c * 16), 16);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(2)), 1);
        noc_async_atomic_barrier();
        cp2.pop_front(1);

        // Stage 3: write out (ple_buf) + shifted cb_all slots 0..7 + cb_all slot 8 (gvn)
        const auto out = TensorAccessor(out_a, out_addr, BF_PAGE);
        const auto cba = TensorAccessor(cb_a, cb_addr, BF_PAGE);

        cout.wait_front(4);
        write_row0_4(out, s_pg, cout.get_read_ptr());
        cgvn.wait_front(4);
        csh.wait_front(32);
        const uint32_t shp = csh.get_read_ptr();
        for (uint32_t sl = 0; sl < 8; sl++) {
            write_row0_4(cba, (sl * 4 + s) * 64 + t0, shp + sl * 4 * BF_PAGE);
        }
        write_row0_4(cba, (8 * 4 + s) * 64 + t0, cgvn.get_read_ptr());
        noc_async_write_barrier();
        cout.pop_front(4);
        cgvn.pop_front(4);
        csh.pop_front(32);
    }
}
