// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// hcfuse2 M=32 reducer data movement (4 stream-reducer cores rid = 0..3, one per HC stream):
//   - Each SR[rid] reduces 16 workers in parallel -> R[rid, 0..31] (face 0 cols 0..15 + face 1 cols 0..15) and Q_rid[0..8]
//   - SR[1..3] send rq[rid, 0..31] (64 B) + full-tile Q_rid[0..8] to SR[0]
//   - SR[0] computes zl[0..7] + v[0..31, 0..3], packs 512-B [v_pk(256B) | rq_pk(256B)] in cb_zl[8], dual-NOC multicasts
//   - COMBINE == 2: SR[0] writes 256-B compact inj_v to all 8 DRAM banks (pages 0..7)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_ones = 2, cb_st = 8, cb_r = 9, cb_rrow = 11;
constexpr uint32_t cb_q = 12, cb_q123 = 13, cb_zl_out = 14, cb_rb_out = 15;
constexpr uint32_t cb_zl = 16;

constexpr uint32_t BF_PAGE = 2048;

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
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t COMBINE = get_compile_time_arg_val(1);
    constexpr auto ib_a        = TensorAccessorArgs<2>();

    const uint32_t rid = get_arg_val<uint32_t>(0);

    if constexpr (ROLE == 0) {
        const uint32_t wa_x0 = get_arg_val<uint32_t>(1), wa_y0 = get_arg_val<uint32_t>(2);
        const uint32_t wa_x1 = get_arg_val<uint32_t>(3), wa_y1 = get_arg_val<uint32_t>(4);
        const uint32_t wb_x0 = get_arg_val<uint32_t>(5), wb_y0 = get_arg_val<uint32_t>(6);
        const uint32_t wb_x1 = get_arg_val<uint32_t>(7), wb_y1 = get_arg_val<uint32_t>(8);
        const uint32_t sr0_x = get_arg_val<uint32_t>(9), sr0_y = get_arg_val<uint32_t>(10);
        const uint32_t ib_addr = get_arg_val<uint32_t>(11);

        const uint32_t wa_n = (wa_x1 - wa_x0 + 1) * (wa_y1 - wa_y0 + 1);
        const uint32_t wb_n = (wb_x1 - wb_x0 + 1) * (wb_y1 - wb_y0 + 1);

        CircularBuffer c1(cb_ones), crrow(cb_rrow), cst(cb_st), cr(cb_r), crbo(cb_rb_out);
        CircularBuffer czl_pad(cb_zl);
        c1.reserve_back(1);
        crrow.reserve_back(1);
        crbo.reserve_back(2);
        const uint32_t p0 = crbo.get_write_ptr();
        const uint32_t p1 = p0 + BF_PAGE;
        if (rid == 0) {
            volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1 + 256);
            fl[0] = 0; fl[1] = 0; fl[2] = 0; fl[3] = 0;
        }

        // 1. Build row 0 of cb_ones: cols 0..15 = 1.0, cols 16..31 = 0.0 (sums 16 workers of this stream!)
        uint32_t* o32 = reinterpret_cast<uint32_t*>(c1.get_write_ptr());
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; i++) {
            o32[i] = 0x3F803F80u;
            o32[128 + i] = 0;
        }
        asm volatile("" ::: "memory");
        c1.push_back(1);

        // 2. Wait for 16 workers of stream `rid` to stage partials into cb_st[0..144]
        cst.reserve_back(145);
        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_wait_min(sem0, 16);
        cst.push_back(145);

        // 3. Wait cb_r (R[rid, 0..15] in face 0 row 0, R[rid, 16..31] in face 1 row 0) -> build 32-row cb_rrow + rq = 0.25*R
        uint16_t rq_loc[32];
        {
            cr.wait_front(1);
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint16_t* r16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cr.get_read_ptr());
            uint16_t r_loc[32];
            for (uint32_t t = 0; t < 16; t++) {
                const uint16_t r0 = r16[t];
                const uint16_t r1 = r16[256 + t];
                r_loc[t]      = r0;
                r_loc[16 + t] = r1;
                rq_loc[t]      = ((r0 & 0x7F80u) > 0x0100u) ? (r0 - 0x0100u) : 0;
                rq_loc[16 + t] = ((r1 & 0x7F80u) > 0x0100u) ? (r1 - 0x0100u) : 0;
            }
            broadcast_rows32_to_tile(reinterpret_cast<uint32_t*>(crrow.get_write_ptr()), r_loc);
            asm volatile("" ::: "memory");
            if (rid > 0) {
                volatile tt_l1_ptr uint16_t* dst16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p1);
                for (uint32_t t = 0; t < 32; t++) dst16[t] = rq_loc[t];
                asm volatile("" ::: "memory");
                noc_async_write(p1, get_noc_addr(sr0_x, sr0_y, p1 + rid * 64), 64);
                noc_async_write_barrier();
            }
            crrow.push_back(1);
            cr.pop_front(1);
        }

        // 4. SR[0] only: DUAL-NOC pipelined multicast (NCRISC -> rect A, BRISC -> rect B)
        if (rid == 0) {
            CircularBuffer czlo(cb_zl_out);
            const uint32_t zdst = czl_pad.get_write_ptr();
            volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1 + 256);
            const uint32_t sx0 = (noc_index == 0) ? wa_x0 : wa_x1;
            const uint32_t sy0 = (noc_index == 0) ? wa_y0 : wa_y1;
            const uint32_t sx1 = (noc_index == 0) ? wa_x1 : wa_x0;
            const uint32_t sy1 = (noc_index == 0) ? wa_y1 : wa_y0;

            // Chunk 0: zl[0..3]
            czlo.wait_front(4);
            const uint32_t s0 = czlo.get_read_ptr();
            fl[0] = s0;
            asm volatile("" ::: "memory");
            noc_async_write_multicast(s0, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst), 4 * BF_PAGE, wa_n);
            czlo.pop_front(4);

            // Chunk 1: zl[4..7]
            czlo.wait_front(4);
            const uint32_t s1 = czlo.get_read_ptr();
            fl[1] = s1;
            asm volatile("" ::: "memory");
            noc_async_write_multicast(s1, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst + 4 * BF_PAGE), 4 * BF_PAGE, wa_n);
            czlo.pop_front(4);

            // Chunk 2: pack v[0..31, 0..3] (256 B at p0+0) + rq[0..3, 0..31] (256 B at p0+256) -> multicast 512 B
            volatile tt_l1_ptr uint16_t* d16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p0);
            if constexpr (COMBINE > 0) {
                czlo.wait_front(1);
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint16_t* v_tile = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(czlo.get_read_ptr());
                for (uint32_t r = 0; r < 16; r++) {
                    for (uint32_t s = 0; s < 4; s++) {
                        d16[r * 4 + s]        = v_tile[r * 16 + s];          // face 0 rows 0..15, cols 0..3
                        d16[(16 + r) * 4 + s] = v_tile[512 + r * 16 + s];    // face 2 rows 16..31, cols 0..3
                    }
                }
                czlo.pop_front(1);
            }
            invalidate_l1_cache();
            volatile tt_l1_ptr uint16_t* rq_out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p0 + 256);
            const volatile tt_l1_ptr uint16_t* rq_in = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(p1);
            for (uint32_t t = 0; t < 32; t++) rq_out[t] = rq_loc[t];
            for (uint32_t i = 32; i < 128; i++) rq_out[i] = rq_in[i];
            asm volatile("" ::: "memory");
            fl[2] = p0;
            asm volatile("" ::: "memory");

            noc_async_write_multicast(p0, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst + 8 * BF_PAGE), 512, wa_n);
            noc_async_write_barrier();

            const uint32_t sem1_addr = get_semaphore(1);
            const uint32_t one_addr = get_semaphore(2);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = 1;
            noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(sx0, sy0, sx1, sy1, sem1_addr), wa_n);
            noc_async_write_barrier();

            // COMBINE == 2: stripe 256-B compact inj_v across all 8 DRAM banks (pages 0..7)
            if constexpr (COMBINE == 2) {
                const auto ib = TensorAccessor(ib_a, ib_addr, BF_PAGE);
                for (uint32_t b = 0; b < 8; b++) {
                    noc_async_write(p0, ib.get_noc_addr(b), 256);
                }
                noc_async_write_barrier();
            }
        }
    } else {
        if (rid > 0) {
            const uint32_t sr0_x = get_arg_val<uint32_t>(1);
            const uint32_t sr0_y = get_arg_val<uint32_t>(2);
            CircularBuffer cq(cb_q), cq123(cb_q123);
            const uint32_t qdst = cq123.get_write_ptr() + (rid - 1) * 9 * BF_PAGE;
            // Pipelined 4 + 4 (+ 1 full tile!) sends to SR[0].cb_q123[(rid-1)*9 + ...]
            cq.wait_front(4);
            noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst), 4 * BF_PAGE);
            cq.pop_front(4);

            cq.wait_front(4);
            noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst + 4 * BF_PAGE), 4 * BF_PAGE);
            cq.pop_front(4);

            if constexpr (COMBINE > 0) {
                cq.wait_front(1);
                noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst + 8 * BF_PAGE), BF_PAGE);
                cq.pop_front(1);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(sr0_x, sr0_y, get_semaphore(1)), 1);
            noc_async_atomic_barrier();
        } else {
            const uint32_t wb_x0 = get_arg_val<uint32_t>(3), wb_y0 = get_arg_val<uint32_t>(4);
            const uint32_t wb_x1 = get_arg_val<uint32_t>(5), wb_y1 = get_arg_val<uint32_t>(6);
            const uint32_t wb_n = (wb_x1 - wb_x0 + 1) * (wb_y1 - wb_y0 + 1);
            CircularBuffer cq123(cb_q123), crbo(cb_rb_out), czl_pad(cb_zl);
            cq123.reserve_back(27);
            volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
            noc_semaphore_wait_min(sem1, 3);
            cq123.push_back(27);

            // SR[0] BRISC: multicast rect B in parallel with NCRISC's rect A!
            const uint32_t bx0 = (noc_index == 0) ? wb_x0 : wb_x1;
            const uint32_t by0 = (noc_index == 0) ? wb_y0 : wb_y1;
            const uint32_t bx1 = (noc_index == 0) ? wb_x1 : wb_x0;
            const uint32_t by1 = (noc_index == 0) ? wb_y1 : wb_y0;
            const uint32_t zdst = czl_pad.get_write_ptr();
            const uint32_t p1 = crbo.get_write_ptr() + BF_PAGE;
            volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1 + 256);

            uint32_t s0 = 0;
            do { invalidate_l1_cache(); s0 = fl[0]; } while (s0 == 0);
            noc_async_write_multicast(s0, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst), 4 * BF_PAGE, wb_n);

            uint32_t s1 = 0;
            do { invalidate_l1_cache(); s1 = fl[1]; } while (s1 == 0);
            noc_async_write_multicast(s1, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst + 4 * BF_PAGE), 4 * BF_PAGE, wb_n);

            uint32_t p0 = 0;
            do { invalidate_l1_cache(); p0 = fl[2]; } while (p0 == 0);
            noc_async_write_multicast(p0, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst + 8 * BF_PAGE), 512, wb_n);
            noc_async_write_barrier();

            const uint32_t sem1_addr = get_semaphore(1);
            const uint32_t one_addr = p1 + 272;
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = 1;
            asm volatile("" ::: "memory");
            noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, sem1_addr), wb_n);
            noc_async_write_barrier();
        }
    }
}
