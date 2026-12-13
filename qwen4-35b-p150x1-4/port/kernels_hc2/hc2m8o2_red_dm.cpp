// SPDX-License-Identifier: Apache-2.0
// hc2m8_opt v2 8-core reducer data movement:
//   - Early rq multicast from SR_B[0] at t~6us (W_SEM_RQ) so workers compute hmr during zl_wait!
//   - Pipelined SR_B: reduces nt=5..8 (R_SEM_P1_B1) IMMEDIATELY while workers compute nt=0..4,
//     then reduces ONLY nt=4 (R_SEM_P1_B2) -> minimal critical path!
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_ones = 2, cb_st = 8, cb_r = 9, cb_rrow = 11;
constexpr uint32_t cb_q = 12, cb_q123 = 13, cb_zl_out = 14, cb_rb_out = 15;
constexpr uint32_t cb_zl = 16, cb_st_ss = 30, cb_st_4 = 31;

constexpr uint32_t W_SEM_RQ = 0, W_SEM_ZLA = 1, W_SEM_ZLB = 5;
constexpr uint32_t R_SEM_P1_A = 0, R_SEM_P1_B1 = 0, R_SEM_Q = 1, R_SEM_SS = 3, R_SEM_P1_B2 = 4, R_SEM_RQ_ARR = 5;

constexpr uint32_t BF_PAGE = 2048;

void kernel_main() {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t COMBINE = get_compile_time_arg_val(1);
    constexpr auto ib_a        = TensorAccessorArgs<2>();

    const uint32_t rid = get_arg_val<uint32_t>(0);
    const uint32_t grp = get_arg_val<uint32_t>(1);  // 0 = SR_A (nt=0..3), 1 = SR_B (nt=5..8 then nt=4)

    if constexpr (ROLE == 0) {
        const uint32_t wa_x0 = get_arg_val<uint32_t>(2), wa_y0 = get_arg_val<uint32_t>(3);
        const uint32_t wa_x1 = get_arg_val<uint32_t>(4), wa_y1 = get_arg_val<uint32_t>(5);
        const uint32_t wb_x0 = get_arg_val<uint32_t>(6), wb_y0 = get_arg_val<uint32_t>(7);
        const uint32_t wb_x1 = get_arg_val<uint32_t>(8), wb_y1 = get_arg_val<uint32_t>(9);
        const uint32_t sr0_x = get_arg_val<uint32_t>(10), sr0_y = get_arg_val<uint32_t>(11);
        const uint32_t ib_addr = get_arg_val<uint32_t>(12);

        const uint32_t wa_n = (wa_x1 - wa_x0 + 1) * (wa_y1 - wa_y0 + 1);
        const uint32_t wb_n = (wb_x1 - wb_x0 + 1) * (wb_y1 - wb_y0 + 1);

        CircularBuffer c1(cb_ones), cst_ss(cb_st_ss), crrow(cb_rrow), cst(cb_st), cr(cb_r), crbo(cb_rb_out);
        CircularBuffer czl_pad(cb_zl);
        c1.reserve_back(1);
        crrow.reserve_back(1);
        crbo.reserve_back(2);
        const uint32_t p0 = crbo.get_write_ptr();
        const uint32_t p1 = p0 + BF_PAGE;
        if (rid == 0) {
            volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1 + 64);
            fl[0] = 0; fl[1] = 0; fl[2] = 0; fl[3] = 0;
        }

        uint32_t* o32 = reinterpret_cast<uint32_t*>(c1.get_write_ptr());
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; i++) {
            o32[i] = 0x3F803F80u;
            o32[128 + i] = 0;
        }
        asm volatile("" ::: "memory");
        c1.push_back(1);

        // 1. EARLY ss arrival -> TRISC computes R[rid]
        cst_ss.reserve_back(1);
        volatile tt_l1_ptr uint32_t* sem_ss = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_SS));
        noc_semaphore_wait_min(sem_ss, 16);
        cst_ss.push_back(1);

        // 2. Build cb_rrow + on SR_B: gather rq[0..3] at SR_B[0] and IMMEDIATELY multicast 64-B rq to ALL 64 workers!
        uint16_t rq_loc[8];
        {
            cr.wait_front(1);
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint16_t* r16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cr.get_read_ptr());
            uint32_t* rr32 = reinterpret_cast<uint32_t*>(crrow.get_write_ptr());
            for (uint32_t t = 0; t < 8; t++) {
                const uint16_t rt = r16[t];
                const uint32_t rtp = (uint32_t(rt) << 16) | uint32_t(rt);
                #pragma GCC unroll 8
                for (uint32_t i = 0; i < 8; i++) {
                    rr32[t * 8 + i] = rtp;
                    rr32[128 + t * 8 + i] = rtp;
                }
                if (grp == 1) {
                    rq_loc[t] = ((rt & 0x7F80u) > 0x0100u) ? (rt - 0x0100u) : 0;
                }
            }
            asm volatile("" ::: "memory");
            crrow.push_back(1);
            cr.pop_front(1);

            if (grp == 1) {
                if (rid > 0) {
                    volatile tt_l1_ptr uint16_t* dst16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p1);
                    for (uint32_t t = 0; t < 8; t++) dst16[t] = rq_loc[t];
                    asm volatile("" ::: "memory");
                    noc_async_write(p1, get_noc_addr(sr0_x, sr0_y, p1 + rid * 16), 16);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(sr0_x, sr0_y, get_semaphore(R_SEM_RQ_ARR)), 1);
                    noc_async_atomic_barrier();
                } else {
                    volatile tt_l1_ptr uint32_t* sem_rqa = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_RQ_ARR));
                    noc_semaphore_wait_min(sem_rqa, 3);
                    invalidate_l1_cache();
                    volatile tt_l1_ptr uint16_t* rq_out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p0 + 256);
                    const volatile tt_l1_ptr uint16_t* rq_in = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(p1);
                    for (uint32_t t = 0; t < 8; t++) rq_out[t] = rq_loc[t];
                    for (uint32_t i = 8; i < 32; i++) rq_out[i] = rq_in[i];
                    asm volatile("" ::: "memory");
                    // Multicast 64-B rq[0..3] to BOTH worker rects on NOC0 (0.15 us!) + signal W_SEM_RQ!
                    const uint32_t zdst = czl_pad.get_write_ptr() + 8 * BF_PAGE + 256;
                    const uint32_t sx0 = (noc_index == 0) ? wa_x0 : wa_x1, sy0 = (noc_index == 0) ? wa_y0 : wa_y1;
                    const uint32_t sx1 = (noc_index == 0) ? wa_x1 : wa_x0, sy1 = (noc_index == 0) ? wa_y1 : wa_y0;
                    const uint32_t bx0 = (noc_index == 0) ? wb_x0 : wb_x1, by0 = (noc_index == 0) ? wb_y0 : wb_y1;
                    const uint32_t bx1 = (noc_index == 0) ? wb_x1 : wb_x0, by1 = (noc_index == 0) ? wb_y1 : wb_y0;
                    noc_async_write_multicast(p0 + 256, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst), 64, wa_n);
                    noc_async_write_multicast(p0 + 256, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst), 64, wb_n);
                    noc_async_write_barrier();
                    const uint32_t one_addr = get_semaphore(2);
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = 1;
                    noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(sx0, sy0, sx1, sy1, get_semaphore(W_SEM_RQ)), wa_n);
                    noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, get_semaphore(W_SEM_RQ)), wb_n);
                    noc_async_write_barrier();
                }
            }
        }

        // 3. Wait for p1 partials:
        //    SR_A: 64 tiles (nt=0..3) via R_SEM_P1_A
        //    SR_B: 64 tiles (nt=5..8) via R_SEM_P1_B1 FIRST, then 16 tiles (nt=4) via R_SEM_P1_B2!
        cst.reserve_back(64);
        volatile tt_l1_ptr uint32_t* sem_p1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_P1_A));
        noc_semaphore_wait_min(sem_p1, 16);
        cst.push_back(64);

        if (grp == 1) {
            CircularBuffer cst4(cb_st_4);
            cst4.reserve_back(16);
            volatile tt_l1_ptr uint32_t* sem_b2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_P1_B2));
            noc_semaphore_wait_min(sem_b2, 16);
            cst4.push_back(16);
        }

        // 4. SR_A[0] / SR_B[0]: dual-NOC multicast zl to workers
        if (rid == 0) {
            CircularBuffer czlo(cb_zl_out);
            const uint32_t zdst = czl_pad.get_write_ptr();
            volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1 + 64);
            const uint32_t sx0 = (noc_index == 0) ? wa_x0 : wa_x1, sy0 = (noc_index == 0) ? wa_y0 : wa_y1;
            const uint32_t sx1 = (noc_index == 0) ? wa_x1 : wa_x0, sy1 = (noc_index == 0) ? wa_y1 : wa_y0;

            if (grp == 0) {
                czlo.wait_front(4);
                const uint32_t s0 = czlo.get_read_ptr();
                fl[0] = s0;
                asm volatile("" ::: "memory");
                noc_async_write_multicast(s0, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst), 4 * BF_PAGE, wa_n);
                noc_async_write_barrier();
                const uint32_t one_addr = get_semaphore(2);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = 1;
                noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(sx0, sy0, sx1, sy1, get_semaphore(W_SEM_ZLA)), wa_n);
                noc_async_write_barrier();
                czlo.pop_front(4);
            } else {
                // SR_B[0] TRISC produces in order:
                //   batch 0 (3 tiles: zl[5..7]) + optional 1 tile (v) -> BEFORE nt=4 finishes!
                //   batch 1 (1 tile: zl[4]) -> RIGHT AFTER nt=4 arrives!
                czlo.wait_front(3);
                const uint32_t s57 = czlo.get_read_ptr();
                fl[0] = s57;
                asm volatile("" ::: "memory");
                noc_async_write_multicast(s57, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst + 5 * BF_PAGE), 3 * BF_PAGE, wa_n);
                czlo.pop_front(3);

                uint32_t sv = 0;
                if constexpr (COMBINE > 0) {
                    czlo.wait_front(1);
                    sv = czlo.get_read_ptr();
                    fl[1] = sv;
                    asm volatile("" ::: "memory");
                    noc_async_write_multicast(sv, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst + 8 * BF_PAGE), 256, wa_n);
                    czlo.pop_front(1);
                }

                czlo.wait_front(1);
                const uint32_t s4 = czlo.get_read_ptr();
                fl[2] = s4;
                asm volatile("" ::: "memory");
                noc_async_write_multicast(s4, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst + 4 * BF_PAGE), BF_PAGE, wa_n);
                noc_async_write_barrier();

                const uint32_t one_addr = get_semaphore(2);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = 1;
                noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(sx0, sy0, sx1, sy1, get_semaphore(W_SEM_ZLB)), wa_n);
                if constexpr (COMBINE == 2) {
                    const auto ib = TensorAccessor(ib_a, ib_addr, BF_PAGE);
                    for (uint32_t b = 0; b < 8; b++) noc_async_write(sv, ib.get_noc_addr(b), 256);
                }
                noc_async_write_barrier();
                czlo.pop_front(1);
            }
        }
    } else {
        if (rid > 0) {
            const uint32_t sr0_x = get_arg_val<uint32_t>(2);
            const uint32_t sr0_y = get_arg_val<uint32_t>(3);
            CircularBuffer cq(cb_q), cq123(cb_q123);
            if (grp == 0) {
                const uint32_t qdst = cq123.get_write_ptr() + (rid - 1) * 4 * BF_PAGE;
                cq.wait_front(4);
                noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst), 4 * BF_PAGE);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(sr0_x, sr0_y, get_semaphore(R_SEM_Q)), 1);
                noc_async_atomic_barrier();
                cq.pop_front(4);
            } else {
                // Send batch 0: 4 tiles (nt=5..8) -> cb_q123[(rid-1)*4 + 0..3], signal R_SEM_Q (+1 -> 3)
                const uint32_t qdst0 = cq123.get_write_ptr() + (rid - 1) * 4 * BF_PAGE;
                cq.wait_front(4);
                noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst0), 4 * BF_PAGE);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(sr0_x, sr0_y, get_semaphore(R_SEM_Q)), 1);
                noc_async_atomic_barrier();
                cq.pop_front(4);
                // Send batch 1: 1 tile (nt=4) -> cb_q123[12 + (rid-1)], signal R_SEM_Q (+1 -> 6)
                const uint32_t qdst1 = cq123.get_write_ptr() + (12 + (rid - 1)) * BF_PAGE;
                cq.wait_front(1);
                noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst1), BF_PAGE);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(sr0_x, sr0_y, get_semaphore(R_SEM_Q)), 1);
                noc_async_atomic_barrier();
                cq.pop_front(1);
            }
        } else {
            const uint32_t wb_x0 = get_arg_val<uint32_t>(4), wb_y0 = get_arg_val<uint32_t>(5);
            const uint32_t wb_x1 = get_arg_val<uint32_t>(6), wb_y1 = get_arg_val<uint32_t>(7);
            const uint32_t wb_n = (wb_x1 - wb_x0 + 1) * (wb_y1 - wb_y0 + 1);
            CircularBuffer cq123(cb_q123), crbo(cb_rb_out), czl_pad(cb_zl);
            const uint32_t bx0 = (noc_index == 0) ? wb_x0 : wb_x1, by0 = (noc_index == 0) ? wb_y0 : wb_y1;
            const uint32_t bx1 = (noc_index == 0) ? wb_x1 : wb_x0, by1 = (noc_index == 0) ? wb_y1 : wb_y0;
            const uint32_t zdst = czl_pad.get_write_ptr();
            const uint32_t p1 = crbo.get_write_ptr() + BF_PAGE;
            volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1 + 64);
            volatile tt_l1_ptr uint32_t* sem_q = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R_SEM_Q));

            if (grp == 0) {
                cq123.reserve_back(12);
                noc_semaphore_wait_min(sem_q, 3);
                cq123.push_back(12);

                uint32_t s0 = 0;
                do { invalidate_l1_cache(); s0 = fl[0]; } while (s0 == 0);
                noc_async_write_multicast(s0, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst), 4 * BF_PAGE, wb_n);
                noc_async_write_barrier();
                const uint32_t one_addr = p1 + 80;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = 1;
                asm volatile("" ::: "memory");
                noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, get_semaphore(W_SEM_ZLA)), wb_n);
                noc_async_write_barrier();
            } else {
                // Batch 0: 12 tiles (nt=5..8 from SR_B[1..3]) -> push 12!
                cq123.reserve_back(15);
                noc_semaphore_wait_min(sem_q, 3);
                cq123.push_back(12);

                // Multicast zl[5..7] + v IMMEDIATELY while waiting for nt=4!
                uint32_t s57 = 0;
                do { invalidate_l1_cache(); s57 = fl[0]; } while (s57 == 0);
                noc_async_write_multicast(s57, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst + 5 * BF_PAGE), 3 * BF_PAGE, wb_n);
                if constexpr (COMBINE > 0) {
                    uint32_t sv = 0;
                    do { invalidate_l1_cache(); sv = fl[1]; } while (sv == 0);
                    noc_async_write_multicast(sv, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst + 8 * BF_PAGE), 256, wb_n);
                }

                // Batch 1: 3 tiles (nt=4 from SR_B[1..3]) -> push 3!
                noc_semaphore_wait_min(sem_q, 6);
                cq123.push_back(3);

                uint32_t s4 = 0;
                do { invalidate_l1_cache(); s4 = fl[2]; } while (s4 == 0);
                noc_async_write_multicast(s4, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst + 4 * BF_PAGE), BF_PAGE, wb_n);
                noc_async_write_barrier();

                const uint32_t one_addr = p1 + 80;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = 1;
                asm volatile("" ::: "memory");
                noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, get_semaphore(W_SEM_ZLB)), wb_n);
                noc_async_write_barrier();
            }
        }
    }
}
