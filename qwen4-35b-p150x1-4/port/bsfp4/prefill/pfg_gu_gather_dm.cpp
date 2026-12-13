// SPDX-License-Identifier: Apache-2.0
// pfg_gu_gather_dm.cpp: Pipelined Zero-Pack Direct-Gather pfg_gu DM + Batched ROLE-0 full-column weight reads!
// CTAs: [ROLE, KT, NT, BT, SPG, GOFF, GT_BLK, CMAX] + acc(codes, scales, sel, g, x_rm, mid) + [RBK] + acc(cnt, gidx)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_ctl = 5, cb_tbl = 6, cb_tbl2 = 8, cb_sel = 7, cb_out = 16;
constexpr uint32_t cb_rm = 29, cb_gidx = 30;
#ifndef PFX3_D
#define PFX3_D 4
#endif

void kernel_main() {
    constexpr uint32_t ROLE   = get_compile_time_arg_val(0);
    constexpr uint32_t KT     = get_compile_time_arg_val(1);
    constexpr uint32_t NT     = get_compile_time_arg_val(2);
    constexpr uint32_t BT     = get_compile_time_arg_val(3);
    constexpr uint32_t SPG    = get_compile_time_arg_val(4);
    constexpr uint32_t GOFF   = get_compile_time_arg_val(5);
    constexpr uint32_t GT_BLK = get_compile_time_arg_val(6);
    constexpr uint32_t CMAX   = get_compile_time_arg_val(7);
    constexpr uint32_t NSO    = (KT + 15) / 16;
    constexpr uint32_t NB     = KT / BT;
    constexpr uint32_t D      = PFX3_D;
    constexpr uint32_t NCOL   = 2;
    constexpr uint32_t NP     = NT / 2;
    constexpr uint32_t NSTRIPS     = KT / GT_BLK;
    constexpr uint32_t ROW_BYTES   = KT * 64;
    constexpr uint32_t STRIP_BYTES = GT_BLK * 64;

    constexpr auto c_a = TensorAccessorArgs<8>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto l_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();
    constexpr auto x_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto t_a = TensorAccessorArgs<o_a.next_compile_time_args_offset() + 1>();
    constexpr auto i_a = TensorAccessorArgs<t_a.next_compile_time_args_offset()>();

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
                T += NP * NCOL * (PFG_WD_NUM + c);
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
                    const uint32_t wj = NCOL * (PFG_WD_NUM + c);
                    const uint32_t s0 = W0 * NC, step = wj * NC;
                    W0 += NP * wj;
                    if (s0 >= hi) { done = true; break; }
                    if (s0 + NP * step <= lo) continue;
                    const uint32_t plo = s0 >= lo ? 0 : (lo - s0 + step - 1) / step;
                    uint32_t phi = (hi - s0 + step - 1) / step;
                    if (phi > NP) phi = NP;
                    for (uint32_t p = plo; p < phi; p++) {
                        const uint32_t nw = (nj == 0 || a != a_prev) ? 1u : 0u;
                        row[1 + nj] = a | (c << 12) | (e << 16) | (p << 24) | (nw << 30);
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
        // True D-page batched DRAM reads (avoids draining 1 page per barrier!)
        // cb_w has RBK * BT tiles where RBK is a multiple of D (and D divides NB).
        constexpr uint32_t BATCH = D;
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t mt = tv[1 + q];
            const uint32_t e = (mt >> 16) & 255, p = (mt >> 24) & 63;
            for (uint32_t col = 0; col < NCOL; col++) {
                const uint32_t nt = col ? NT / 2 + p : p;
                const uint32_t page0 = (e * NT + nt) * NB;
                for (uint32_t i0 = 0; i0 < NB; i0 += BATCH) {
                    cw.reserve_back(BT * BATCH);
                    const uint32_t wp = cw.get_write_ptr();
                    for (uint32_t j = 0; j < BATCH; j++) {
                        noc_async_read(cc.get_noc_addr(page0 + i0 + j), wp + j * BT * 512, BT * 512);
                    }
                    noc_async_read_barrier();
                    cw.push_back(BT * BATCH);
                }
            }
        }
    } else {
#ifdef PFG_BFP8_OUT
        constexpr uint32_t OTB = 1088;
#else
        constexpr uint32_t OTB = 2048;
#endif
        const auto ss = TensorAccessor(s_a, get_common_arg_val<uint32_t>(1), SPG);
        const auto sl = TensorAccessor(l_a, get_common_arg_val<uint32_t>(2), 2048);
        const auto gt = TensorAccessor(g_a, get_common_arg_val<uint32_t>(3), 256);
        const auto xx = TensorAccessor(x_a, get_common_arg_val<uint32_t>(4), ROW_BYTES);
        const auto oo = TensorAccessor(o_a, get_common_arg_val<uint32_t>(5), OTB);
        const auto gi = TensorAccessor(i_a, get_common_arg_val<uint32_t>(8), 128);
        CircularBuffer cl(cb_sel), cs(cb_s), cg(cb_g), co(cb_out), crm(cb_rm), cgi(cb_gidx);

        cl.reserve_back(16);
        for (uint32_t t = 0; t < 16; t++) {
            noc_async_read(sl.get_noc_addr(t), cl.get_write_ptr() + t * 2048, 2048);
        }
        noc_async_read_barrier();
        cl.push_back(16);

        cgi.reserve_back(CMAX);
        const uint32_t gi_l1 = cgi.get_write_ptr();
        volatile tt_l1_ptr uint32_t* idx_buf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gi_l1);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        const uint32_t o_base = co.get_read_ptr();
        constexpr uint32_t O_RING = 2 * CMAX;
        uint32_t o_idx = 0;

        for (uint32_t q = 0; q <= nj; q++) {
            if (q < nj) {
                const uint32_t mt = tv[1 + q];
                const uint32_t a = mt & 4095, c = (mt >> 12) & 15, e = (mt >> 16) & 255, p = (mt >> 24) & 63;
                const bool nw = ((mt >> 30) & 1) != 0;
                cs.reserve_back(NCOL * NSO);
                const uint32_t sp0 = cs.get_write_ptr();
                for (uint32_t col = 0; col < NCOL; col++) {
                    const uint32_t nt = col ? NT / 2 + p : p;
                    const uint32_t sp = sp0 + col * NSO * 1024;
                    noc_async_read(ss.get_noc_addr(e * NT + nt), sp, GOFF);
                    for (uint32_t z = GOFF; z < NSO * 1024; z += 512) {
                        const uint32_t len = (NSO * 1024 - z) < 512 ? (NSO * 1024 - z) : 512;
                        noc_async_read(zeros, sp + z, len);
                    }
                }
                cg.reserve_back(1);
                noc_async_read(gt.get_noc_addr(e), cg.get_write_ptr(), 256);
                if (nw) {
                    for (uint32_t r = 0; r < c; r++) {
                        noc_async_read(gi.get_noc_addr(a + r), gi_l1 + r * 128, 128);
                    }
                }
                noc_async_read_barrier();
                cs.push_back(NCOL * NSO);
                cg.push_back(1);
                if (nw) asm volatile("fence" ::: "memory");
            }
            if (q > 0) {
                const uint32_t mp = tv[q];
                const uint32_t ap = mp & 4095, cp = (mp >> 12) & 15, pp = (mp >> 24) & 63;
                co.wait_front(cp);
                for (uint32_t r = 0; r < cp; r++) {
                    const uint32_t src = o_base + ((o_idx + r) % O_RING) * OTB;
                    noc_async_write(src, oo.get_noc_addr((ap + r) * NP + pp), OTB);
                }
                noc_async_writes_flushed();
                co.pop_front(cp);
                o_idx += cp;
            }
            if (q < nj) {
                const uint32_t mt = tv[1 + q];
                if ((mt >> 30) & 1) {
                    const uint32_t c = (mt >> 12) & 15;
                    for (uint32_t r = 0; r < c; r++) {
                        volatile tt_l1_ptr uint32_t* ridx = idx_buf + r * 32;
                        for (uint32_t st = 0; st < NSTRIPS; st++) {
                            crm.reserve_back(GT_BLK);
                            const uint32_t dst = crm.get_write_ptr();
                            const uint32_t col_off = st * STRIP_BYTES;
                            for (uint32_t row = 0; row < 32; row++) {
                                const uint32_t tok = ridx[row];
                                if (tok == 0xFFFFFFFFu) {
                                    for (uint32_t z = 0; z < STRIP_BYTES; z += 512) {
                                        noc_async_read(zeros, dst + row * STRIP_BYTES + z, 512);
                                    }
                                } else {
                                    noc_async_read(xx.get_noc_addr(tok, col_off), dst + row * STRIP_BYTES, STRIP_BYTES);
                                }
                            }
                            noc_async_read_barrier();
                            crm.push_back(GT_BLK);
                        }
                    }
                }
            }
        }
        noc_async_write_barrier();
    }
}
