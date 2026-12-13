// SPDX-License-Identifier: Apache-2.0
// pfg_dn_bf_pk_dm.cpp: Multi-tile packed local-expert native BF4/BF8 Direct-RM pfg_dn
// with column-streamed cw + 2x cb_a + nw reuse + full q/q-1 BRISC overlap + CMAX*SW single-flush + PFG_TOPO_RTA!
// Weights: [E_loc * NT * NPAGES_COL, PAGE_BYTES] raw bytes (PT tiles/page).
// CTAs: [ROLE, KT, NT, WTB, PT, SW, CMAX] + acc(w_raw, x_mid, y_rm, cnt)
// Common RTAs: [w_addr, x_addr, o_addr, cnt_addr, rowb]; Per-core RTA: [me, lo_w, hi_w, W_TOT]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w = 0, cb_a = 2, cb_ctl = 5, cb_tbl = 6, cb_tbl2 = 8, cb_out = 16;

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT   = get_compile_time_arg_val(1);
    constexpr uint32_t NT   = get_compile_time_arg_val(2);
    constexpr uint32_t WTB  = get_compile_time_arg_val(3);  // 576 (bf4) or 1088 (bf8)
    constexpr uint32_t PT   = get_compile_time_arg_val(4);  // 8 (bf4) or 4 (bf8)
    constexpr uint32_t SW   = get_compile_time_arg_val(5);
    constexpr uint32_t CMAX = get_compile_time_arg_val(6);

    constexpr uint32_t NSTRIPS     = NT / SW;
    constexpr uint32_t NPAGES_COL  = KT / PT;
    constexpr uint32_t PAGE_BYTES  = PT * WTB;
    constexpr uint32_t ROW_BYTES   = NT * 64;
    constexpr uint32_t STRIP_BYTES = SW * 64;

    constexpr auto w_a = TensorAccessorArgs<7>();
    constexpr auto x_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto t_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();

    const uint32_t rowb = get_common_arg_val<uint32_t>(4);
    const uint32_t me   = get_arg_val<uint32_t>(0);

    CircularBuffer ctb(ROLE == 0 ? cb_tbl : cb_tbl2);
    ctb.reserve_back(1);
    {
        constexpr uint32_t E = 256, NC = PFG_NC;
#ifndef PFG_WD_NUM
#define PFG_WD_NUM 2
#endif
        const auto cn = TensorAccessor(t_a, get_common_arg_val<uint32_t>(3), (E + 32) * 4);
        CircularBuffer csc(ROLE == 0 ? 9 : 10);
        csc.reserve_back(1);
        uint32_t* cnt = reinterpret_cast<uint32_t*>(csc.get_write_ptr());
        noc_async_read(cn.get_noc_addr(0), reinterpret_cast<uint32_t>(cnt), (E + 32) * 4);
        noc_async_read_barrier();
        asm volatile("fence" ::: "memory");

        uint32_t T = 0;
        for (uint32_t e = 0; e < E; e++) {
            if (cnt[e] == 0) continue;
            const uint32_t ng = (cnt[e] + 31) >> 5;
            for (uint32_t g0 = 0; g0 < ng; g0 += CMAX) {
                const uint32_t c = ng - g0 < CMAX ? ng - g0 : CMAX;
                T += NSTRIPS * (PFG_WD_NUM + c);
            }
        }
        uint32_t* row = reinterpret_cast<uint32_t*>(ctb.get_write_ptr());
#ifdef PFG_TOPO_RTA
        const uint64_t W_TOT = get_arg_val<uint32_t>(3);
        const uint64_t lo = static_cast<uint64_t>(get_arg_val<uint32_t>(1)) * T;
        const uint64_t hi = static_cast<uint64_t>(get_arg_val<uint32_t>(2)) * T;
#else
        constexpr uint64_t W_TOT = NC;
        const uint64_t lo = static_cast<uint64_t>(me) * T, hi = static_cast<uint64_t>(me + 1) * T;
#endif
        uint64_t W0 = 0;
        uint32_t gs = 0, nj = 0, a_prev = 0xFFFFFFFFu;
        bool done = false;
        for (uint32_t e = 0; e < E && !done; e++) {
            if (cnt[e] == 0) continue;
            const uint32_t ng = (cnt[e] + 31) >> 5;
            const uint32_t e_loc = e / PFG_EP_N;
            for (uint32_t g0 = 0; g0 < ng; g0 += CMAX) {
                const uint32_t c = ng - g0 < CMAX ? ng - g0 : CMAX;
                const uint32_t a = gs + g0;
                const uint32_t wj = PFG_WD_NUM + c;
                const uint64_t s0 = W0 * W_TOT, step = static_cast<uint64_t>(wj) * W_TOT;
                W0 += NSTRIPS * wj;
                if (s0 >= hi) { done = true; break; }
                if (s0 + NSTRIPS * step <= lo) continue;
                const uint32_t plo = s0 >= lo ? 0 : (lo - s0 + step - 1) / step;
                uint32_t phi = (hi - s0 + step - 1) / step;
                if (phi > NSTRIPS) phi = NSTRIPS;
                for (uint32_t st = plo; st < phi; st++) {
                    const uint32_t nw = (nj == 0 || a != a_prev) ? 1u : 0u;
                    row[1 + nj] = a | (c << 12) | (e_loc << 16) | (st << 24) | (nw << 30);
                    nj++;
                    a_prev = a;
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
        const auto ww = TensorAccessor(w_a, get_common_arg_val<uint32_t>(0), PAGE_BYTES);
        CircularBuffer cw(cb_w);
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t mt = tv[1 + q];
            const uint32_t e_loc = (mt >> 16) & 255, st = (mt >> 24) & 63;
            const uint32_t p0 = st * SW;
            for (uint32_t dp = 0; dp < SW; dp++) {
                const uint32_t pg0 = (e_loc * NT + p0 + dp) * NPAGES_COL;
                cw.reserve_back(KT);
                const uint32_t wp = cw.get_write_ptr();
                for (uint32_t k = 0; k < NPAGES_COL; k++) {
                    noc_async_read(ww.get_noc_addr(pg0 + k), wp + k * PAGE_BYTES, PAGE_BYTES);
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
        const auto xx = TensorAccessor(x_a, get_common_arg_val<uint32_t>(1), XTB);
        const auto oo = TensorAccessor(o_a, get_common_arg_val<uint32_t>(2), ROW_BYTES);
        CircularBuffer ca(cb_a), co(cb_out);

        const uint32_t o_base = co.get_read_ptr();
        constexpr uint32_t SLOT_BYTES = SW * 2048;
        uint32_t o_slot = 0;

        for (uint32_t q = 0; q <= nj; q++) {
            if (q < nj) {
                const uint32_t mt = tv[1 + q];
                if ((mt >> 30) & 1) {
                    const uint32_t a = mt & 4095, c = (mt >> 12) & 15;
                    ca.reserve_back(CMAX * KT);
                    const uint32_t ap = ca.get_write_ptr();
                    for (uint32_t r = 0; r < c; r++) {
                        for (uint32_t k = 0; k < KT; k++) {
                            noc_async_read(xx.get_noc_addr((a + r) * KT + k), ap + (r * KT + k) * XTB, XTB);
                        }
                    }
                    noc_async_read_barrier();
                    ca.push_back(CMAX * KT);
                }
            }
            if (q > 0) {
                const uint32_t mp = tv[q];
                const uint32_t ap = mp & 4095, cp = (mp >> 12) & 15, stp = (mp >> 24) & 63;
                const uint32_t col_off = stp * STRIP_BYTES;
                for (uint32_t r = 0; r < cp; r++) {
                    co.wait_front((r + 1) * SW);
                    const uint32_t op = o_base + ((o_slot + r) % CMAX) * SLOT_BYTES;
                    const uint32_t base_row = (ap + r) * 32;
                    for (uint32_t row = 0; row < 32; row++) {
                        noc_async_write(op + row * STRIP_BYTES, oo.get_noc_addr(base_row + row, col_off), STRIP_BYTES);
                    }
                }
                noc_async_writes_flushed();
                co.pop_front(cp * SW);
                o_slot += cp;
            }
        }
        noc_async_write_barrier();
    }
}
