// SPDX-License-Identifier: Apache-2.0
// pfg_dn_rm_dm.cpp: Pipelined Direct ROW_MAJOR output pfg_dn (strip untilize -> contiguous row writes to y_rm).
// Eliminates the entire 55.5 ms to_layout(y_tile -> ROW_MAJOR) conversion AND overlaps y_rm writes behind TRISC!
// CTAs: [ROLE, KT, NT, BT, SPG, GOFF, SW, CMAX] + accessors(codes, scales, sel, g, x, y_rm) + [RBK] + acc(cnt)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_ctl = 5, cb_tbl = 6, cb_tbl2 = 8, cb_sel = 7, cb_out = 16;
#ifndef PFX3_D
#define PFX3_D 4
#endif

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT   = get_compile_time_arg_val(1);
    constexpr uint32_t NT   = get_compile_time_arg_val(2);
    constexpr uint32_t BT   = get_compile_time_arg_val(3);
    constexpr uint32_t SPG  = get_compile_time_arg_val(4);
    constexpr uint32_t GOFF = get_compile_time_arg_val(5);
    constexpr uint32_t SW   = get_compile_time_arg_val(6);
    constexpr uint32_t CMAX = get_compile_time_arg_val(7);
    constexpr uint32_t NSO  = (KT + 15) / 16;
    constexpr uint32_t NB   = KT / BT;
    constexpr uint32_t D    = PFX3_D;
    constexpr uint32_t NSTRIPS     = NT / SW;
    constexpr uint32_t ROW_BYTES   = NT * 64;
    constexpr uint32_t STRIP_BYTES = SW * 64;

    constexpr auto c_a = TensorAccessorArgs<8>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto l_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();
    constexpr auto x_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto t_a = TensorAccessorArgs<o_a.next_compile_time_args_offset() + 1>();

    const uint32_t rowb = get_common_arg_val<uint32_t>(7);
    const uint32_t me   = get_arg_val<uint32_t>(0);

    CircularBuffer ctb(ROLE == 0 ? cb_tbl : cb_tbl2);
    ctb.reserve_back(1);
    {
        constexpr uint32_t E = 256, NC = PFG_NC;
#ifndef PFG_WD_NUM
#define PFG_WD_NUM 4
#endif
        const auto cn = TensorAccessor(t_a, get_common_arg_val<uint32_t>(6), (E + 32) * 4);
        CircularBuffer csc(ROLE == 0 ? 9 : 10);
        csc.reserve_back(1);
        uint32_t* cnt = reinterpret_cast<uint32_t*>(csc.get_write_ptr());
        noc_async_read(cn.get_noc_addr(0), reinterpret_cast<uint32_t>(cnt), (E + 32) * 4);
        noc_async_read_barrier();
        asm volatile("fence" ::: "memory");
        const uint32_t card = cnt[E + 1];
        uint32_t T = 0;
        for (uint32_t e = 0; e < E; e++) {
            if (e % PFG_NOWN != card) continue;
            const uint32_t ng = (cnt[e] + 31) >> 5;
            for (uint32_t g0 = 0; g0 < ng; g0 += CMAX) {
                const uint32_t c = ng - g0 < CMAX ? ng - g0 : CMAX;
                T += NSTRIPS * (PFG_WD_NUM + c);
            }
        }
        uint32_t* row = reinterpret_cast<uint32_t*>(ctb.get_write_ptr());
        const uint32_t lo = me * T, hi = (me + 1) * T;
        uint32_t W0 = 0, gs = 0, nj = 0, a_prev = 0xFFFFFFFFu;
        bool done = false;
        for (uint32_t e = 0; e < E && !done; e++) {
            const uint32_t ng = (cnt[e] + 31) >> 5;
            if (e % PFG_NOWN == card) {
                for (uint32_t g0 = 0; g0 < ng; g0 += CMAX) {
                    const uint32_t c = ng - g0 < CMAX ? ng - g0 : CMAX;
                    const uint32_t a = gs + g0;
                    const uint32_t wj = PFG_WD_NUM + c;
                    const uint32_t s0 = W0 * NC, step = wj * NC;
                    W0 += NSTRIPS * wj;
                    if (s0 >= hi) { done = true; break; }
                    if (s0 + NSTRIPS * step <= lo) continue;
                    const uint32_t plo = s0 >= lo ? 0 : (lo - s0 + step - 1) / step;
                    uint32_t phi = (hi - s0 + step - 1) / step;
                    if (phi > NSTRIPS) phi = NSTRIPS;
                    for (uint32_t st = plo; st < phi; st++) {
                        const uint32_t nw = (nj == 0 || a != a_prev) ? 1u : 0u;
                        row[1 + nj] = a | (c << 12) | (e << 16) | (st << 24) | (nw << 30);
                        nj++;
                        a_prev = a;
                    }
                }
            }
            gs += ng;
        }
        row[0] = nj;
        asm volatile("fence" ::: "memory");
    }

    volatile tt_l1_ptr uint32_t* tv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctb.get_write_ptr());
    if constexpr (ROLE == 0) {
        CircularBuffer cct(cb_ctl);
        cct.reserve_back(1);
        noc_async_read(get_noc_addr(ctb.get_write_ptr()), cct.get_write_ptr(), rowb);
        noc_async_read_barrier();
        cct.push_back(1);
    }
    const uint32_t nj = tv[0];
    if (nj == 0) return;

    if constexpr (ROLE == 0) {
        const auto cc = TensorAccessor(c_a, get_common_arg_val<uint32_t>(0), BT * 512);
        CircularBuffer cw(cb_w);
        // Batch all NB=4 pages (KT=16 tiles = 8 KB) of each col in ONE noc_async_read_barrier()!
        // cb_w has RBK * BT tiles (RBK = 2 * NB or 4 * NB), so wp never wraps!
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t mt = tv[1 + q];
            const uint32_t e = (mt >> 16) & 255, st = (mt >> 24) & 63;
            const uint32_t p0 = st * SW;
            for (uint32_t dp = 0; dp < SW; dp++) {
                const uint32_t nt = p0 + dp;
                const uint32_t page0 = (e * NT + nt) * NB;
                cw.reserve_back(KT);
                const uint32_t wp = cw.get_write_ptr();
                for (uint32_t i = 0; i < NB; i++) {
                    noc_async_read(cc.get_noc_addr(page0 + i), wp + i * BT * 512, BT * 512);
                }
                noc_async_read_barrier();
                cw.push_back(KT);
            }
        }
    } else {
#ifdef PFG_BFP8_A
        constexpr uint32_t XTB = 1088;
#else
        constexpr uint32_t XTB = 2048;
#endif
        const auto ss = TensorAccessor(s_a, get_common_arg_val<uint32_t>(1), SPG);
        const auto sl = TensorAccessor(l_a, get_common_arg_val<uint32_t>(2), 2048);
        const auto gt = TensorAccessor(g_a, get_common_arg_val<uint32_t>(3), 256);
        const auto xx = TensorAccessor(x_a, get_common_arg_val<uint32_t>(4), XTB);
        const auto oo = TensorAccessor(o_a, get_common_arg_val<uint32_t>(5), ROW_BYTES);
        CircularBuffer cl(cb_sel), cs(cb_s), cg(cb_g), ca(cb_a), co(cb_out);

        cl.reserve_back(16);
        for (uint32_t t = 0; t < 16; t++) {
            noc_async_read(sl.get_noc_addr(t), cl.get_write_ptr() + t * 2048, 2048);
        }
        noc_async_read_barrier();
        cl.push_back(16);

        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);

        // Pipelined loop: push job q's (scales + g + optional A) FIRST in ONE barrier,
        // then drain job q-1's untilized y_rm writes in parallel with TRISC computing job q!
        for (uint32_t q = 0; q <= nj; q++) {
            if (q < nj) {
                const uint32_t mt = tv[1 + q];
                const uint32_t a = mt & 4095, c = (mt >> 12) & 15, e = (mt >> 16) & 255, st = (mt >> 24) & 63;
                const uint32_t p0 = st * SW;

                // Batch ALL SW scales + g[e] + optional A into ONE noc_async_read_barrier()!
                cs.reserve_back(SW * NSO);
                const uint32_t sp0 = cs.get_write_ptr();
                for (uint32_t dp = 0; dp < SW; dp++) {
                    const uint32_t sp = sp0 + dp * NSO * 1024;
                    noc_async_read(ss.get_noc_addr(e * NT + p0 + dp), sp, GOFF);
                    for (uint32_t z = GOFF; z < NSO * 1024; z += 512) {
                        const uint32_t len = (NSO * 1024 - z) < 512 ? (NSO * 1024 - z) : 512;
                        noc_async_read(zeros, sp + z, len);
                    }
                }
                cg.reserve_back(1);
                noc_async_read(gt.get_noc_addr(e), cg.get_write_ptr(), 256);

                const bool nw = ((mt >> 30) & 1) != 0;
                if (nw) {
                    ca.reserve_back(CMAX * KT);
                    const uint32_t ap = ca.get_write_ptr();
                    for (uint32_t r = 0; r < c; r++) {
                        for (uint32_t k = 0; k < KT; k++) {
                            noc_async_read(xx.get_noc_addr((a + r) * KT + k), ap + (r * KT + k) * XTB, XTB);
                        }
                    }
                }
                noc_async_read_barrier();
                cs.push_back(SW * NSO);
                cg.push_back(1);
                if (nw) ca.push_back(CMAX * KT);
            }

            if (q > 0) {
                const uint32_t mp = tv[q];
                const uint32_t ap = mp & 4095, cp = (mp >> 12) & 15, stp = (mp >> 24) & 63;
                const uint32_t col_off = stp * STRIP_BYTES;
                for (uint32_t r = 0; r < cp; r++) {
                    co.wait_front(SW);
                    const uint32_t op = co.get_read_ptr();
                    const uint32_t base_row = (ap + r) * 32;
                    for (uint32_t row = 0; row < 32; row++) {
                        noc_async_write(op + row * STRIP_BYTES, oo.get_noc_addr(base_row + row, col_off), STRIP_BYTES);
                    }
                    noc_async_writes_flushed();
                    co.pop_front(SW);
                }
            }
        }
        noc_async_write_barrier();
    }
}
