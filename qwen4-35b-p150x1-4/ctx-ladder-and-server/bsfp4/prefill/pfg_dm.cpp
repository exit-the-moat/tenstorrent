// SPDX-License-Identifier: Apache-2.0
// bsfp4 PF1 PFG: grouped prefill expert matmul, data movement (from pfx3_dm.cpp). A job = (slot group g, column job p):
// the group is a run of c <= CMAX slots (32 token rows each) of ONE expert e; every column of the job is decoded once and
// used for all c slots. ACT = 1 (gate_up + capped SwiGLU): the job's columns are gate p and up NT/2 + p, the output is
// the activation tile (slot, p) of mid [1, S, 32, NT/2 * 32]; ACT = 0: one column p, output tile (slot, p).
// Per-job metadata in the runtime args (one word per job): a | c << 10 | e << 14 | p << 22 | new-group << 30.
//  ROLE 0 (reader): the code blocks of each job's columns, D in flight.
//  ROLE 1 (writer): the Sel tiles; per job the scale pages + g; the previous job's outputs; the group's A tiles
//    (c x KT tiles into a CMAX x KT reservation, after the previous group's outputs are out: no circular wait).
// compile-time: [ROLE, KT, NT, BT, SPG, GOFF, ACT, CMAX] + accessors codes, scales, sel, g, x, out + [RBK]
// runtime: [codes, scales, sel, g, x, out, nj, meta x nj]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_ctl = 5, cb_tbl = 6, cb_tbl2 = 8, cb_sel = 7, cb_out = 16,
                   cb_wt = 29, cb_map = 30;
#ifndef PFX3_D
#define PFX3_D 4
#endif

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t BT = get_compile_time_arg_val(3);
    constexpr uint32_t SPG = get_compile_time_arg_val(4);
    constexpr uint32_t GOFF = get_compile_time_arg_val(5);
    constexpr uint32_t ACT = get_compile_time_arg_val(6);
    constexpr uint32_t CMAX = get_compile_time_arg_val(7);
    constexpr uint32_t NSO = (KT + 15) / 16;
    constexpr uint32_t NB = KT / BT;
    constexpr uint32_t D = PFX3_D;
    constexpr uint32_t NCOL = ACT ? 2 : 1;          // decoded columns per job
    constexpr uint32_t NP = ACT ? NT / 2 : NT;      // output column tiles
    constexpr auto c_a = TensorAccessorArgs<8>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto l_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();
    constexpr auto x_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    // PF1b: this core's row of the job table (runtime 6 = table, 7 = row bytes, 8 = core index): [nj, meta x nj]
#ifdef PFG_COMMON_RTA
#define PFG_ARG(i) get_common_arg_val<uint32_t>(i)
    const uint32_t rowb = get_common_arg_val<uint32_t>(7), me = get_arg_val<uint32_t>(0);
#else
#define PFG_ARG(i) get_arg_val<uint32_t>(i)
    const uint32_t rowb = get_arg_val<uint32_t>(7), me = get_arg_val<uint32_t>(8);
#endif
    constexpr auto t_a = TensorAccessorArgs<o_a.next_compile_time_args_offset() + 1>();
    constexpr auto w_a = TensorAccessorArgs<t_a.next_compile_time_args_offset()>();     // PF2: weight tiles [1, S, 32, 32] fp32
    constexpr auto m_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();     // PF2: row map [1, 1, S, 32] uint32
    constexpr auto b_a = TensorAccessorArgs<m_a.next_compile_time_args_offset()>();     // PF2: ob [1, 1, K M, H] fp32
    CircularBuffer ctb(ROLE == 0 ? cb_tbl : cb_tbl2);
    ctb.reserve_back(1);
#ifdef PFG_SELF
    {   // bsfp4: this core's job row computed here from CRoute's expert counts (runtime 6 = cnt [E + 32]: counts, [E] = S,
        // [E + 1] = card), no table from core 0. Jobs in (expert, group, column) order with weight wj = NCOL (3 + 2 c);
        // the job whose start weight W satisfies me T <= W NC < (me + 1) T is ours (T = total weight, NC = PFG_NC).
#ifdef PFG_Q4
        constexpr uint32_t E = 256, NC = PFG_NC;
#ifndef PFG_WD_NUM
#define PFG_WD_NUM 4
#endif
        const auto cn = TensorAccessor(t_a, PFG_ARG(6), (E + 32) * 4);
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
                    const uint32_t c = ng - g0 < CMAX ? ng - g0 : CMAX, a = gs + g0, wj = NCOL * (PFG_WD_NUM + c);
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
#else
        constexpr uint32_t E = 128, NC = PFG_NC;
        const auto cn = TensorAccessor(t_a, PFG_ARG(6), (E + 32) * 4);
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
                T += NP * NCOL * (3 + 2 * c);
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
                    const uint32_t c = ng - g0 < CMAX ? ng - g0 : CMAX, a = gs + g0, wj = NCOL * (3 + 2 * c);
                    const uint32_t s0 = W0 * NC, step = wj * NC;
                    W0 += NP * wj;
                    if (s0 >= hi) { done = true; break; }
                    if (s0 + NP * step <= lo) continue;
                    const uint32_t plo = s0 >= lo ? 0 : (lo - s0 + step - 1) / step;
                    uint32_t phi = (hi - s0 + step - 1) / step;
                    if (phi > NP) phi = NP;
                    for (uint32_t p = plo; p < phi; p++) {
                        const uint32_t nw = (nj == 0 || a != a_prev) ? 1u : 0u;
                        row[1 + nj] = a | (c << 10) | (e << 14) | (p << 22) | (nw << 30);
                        nj++;
                        a_prev = a;
                    }
                }
            }
            gs += ng;
        }
#endif
        row[0] = nj;
        asm volatile("fence" ::: "memory");
    }
#else
    const auto tb = TensorAccessor(t_a, PFG_ARG(6), rowb);
    noc_async_read(tb.get_noc_addr(me), ctb.get_write_ptr(), rowb);
    noc_async_read_barrier();
#endif
    volatile tt_l1_ptr uint32_t* tv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctb.get_write_ptr());
    if constexpr (ROLE == 0) {   // the compute's copy (it reads it through its UNPACK thread)
        CircularBuffer cct(cb_ctl);
        cct.reserve_back(1);
        noc_async_read(get_noc_addr(ctb.get_write_ptr()), cct.get_write_ptr(), rowb);
        noc_async_read_barrier();
        cct.push_back(1);
    }
    const uint32_t nj = tv[0];
    if (nj == 0) return;
#define get_meta(i) tv[1 + (i)]
#ifdef PFG_BF8
    if constexpr (ROLE == 0) {   // TR1: the job's columns, KT BF8 tiles each (N-major: page (e NT + nt) KT + k), into cb_dec
        const auto wb = TensorAccessor(c_a, PFG_ARG(0), 1088);
        CircularBuffer cd_(26);
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t mt = get_meta(q);
            #ifdef PFG_Q4
            const uint32_t e = (mt >> 16) & 255, p = (mt >> 24) & 63;
#else
            const uint32_t e = (mt >> 14) & 255, p = (mt >> 22) & 255;
#endif
            for (uint32_t col = 0; col < NCOL; col++) {
                const uint32_t nt = col ? NT / 2 + p : p;
                cd_.reserve_back(KT);
                const uint32_t dp = cd_.get_write_ptr();
                for (uint32_t k = 0; k < KT; k++) noc_async_read(wb.get_noc_addr((e * NT + nt) * KT + k), dp + k * 1088, 1088);
                noc_async_read_barrier();
                cd_.push_back(KT);
            }
        }
        return;
    }
#endif
    if constexpr (ROLE == 0) {
        const auto cc = TensorAccessor(c_a, PFG_ARG(0), BT * 512);
        CircularBuffer cw(cb_w);
        const uint32_t w0 = cw.get_write_ptr();
        constexpr uint32_t RBK = get_compile_time_arg_val(o_a.next_compile_time_args_offset());   // cb_w blocks
        uint32_t b = 0;
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t mt = get_meta(q);
            #ifdef PFG_Q4
            const uint32_t e = (mt >> 16) & 255, p = (mt >> 24) & 63;
#else
            const uint32_t e = (mt >> 14) & 255, p = (mt >> 22) & 255;
#endif
            for (uint32_t col = 0; col < NCOL; col++) {
                const uint32_t nt = col ? NT / 2 + p : p;
                const uint32_t page0 = (e * NT + nt) * NB;
                for (uint32_t i = 0; i < NB + D - 1; i++) {
                    if (i < NB) {
                        cw.reserve_back(BT * D);
                        noc_async_read(cc.get_noc_addr(page0 + i), w0 + ((b + i) % RBK) * BT * 512, BT * 512);
                    }
                    if (i >= D - 1) {
                        noc_async_read_barrier();
                        cw.push_back(BT);
                    }
                }
                b += NB;
            }
        }
    } else {
        const auto ss = TensorAccessor(s_a, PFG_ARG(1), SPG);
        const auto sl = TensorAccessor(l_a, PFG_ARG(2), 2048);
        const auto gt = TensorAccessor(g_a, PFG_ARG(3), 256);
#ifdef PFG_BFP8_A
        constexpr uint32_t XTB = 1088;
#else
        constexpr uint32_t XTB = 2048;
#endif
#ifdef PFG_BFP8_OUT
        constexpr uint32_t OTB = 1088;
#else
        constexpr uint32_t OTB = 2048;
#endif
        const auto xx = TensorAccessor(x_a, PFG_ARG(4), XTB);
        const auto oo = TensorAccessor(o_a, PFG_ARG(5), OTB);
        CircularBuffer cl(cb_sel), cs(cb_s), cg(cb_g), ca(cb_a), co(cb_out);
        cl.reserve_back(16);
        for (uint32_t t = 0; t < 16; t++) noc_async_read(sl.get_noc_addr(t), cl.get_write_ptr() + t * 2048, 2048);
        noc_async_read_barrier();
        cl.push_back(16);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t q = 0; q <= nj; q++) {
#ifdef PFG_BF8
            if (false) {
#else
            if (q < nj) {   // this job's scale pages + g (the compute decodes before it needs A)
#endif
                const uint32_t mt = get_meta(q);
                #ifdef PFG_Q4
            const uint32_t e = (mt >> 16) & 255, p = (mt >> 24) & 63;
#else
            const uint32_t e = (mt >> 14) & 255, p = (mt >> 22) & 255;
#endif
                for (uint32_t col = 0; col < NCOL; col++) {
                    const uint32_t nt = col ? NT / 2 + p : p;
                    cs.reserve_back(NSO);
                    const uint32_t sp = cs.get_write_ptr();
                    noc_async_read(ss.get_noc_addr(e * NT + nt), sp, GOFF);
                    for (uint32_t z = GOFF; z < NSO * 1024; z += 512) {
                        noc_async_read(zeros, sp + z, NSO * 1024 - z < 512 ? NSO * 1024 - z : 512);
                    }
                    noc_async_read_barrier();
                    cs.push_back(NSO);
                }
                cg.reserve_back(1);
                noc_async_read(gt.get_noc_addr(e), cg.get_write_ptr(), 256);
                noc_async_read_barrier();
                cg.push_back(1);
            }
            if (q > 0) {   // the previous job's c output tiles
                const uint32_t mp = get_meta(q - 1);
                #ifdef PFG_Q4
                const uint32_t a = mp & 4095, c = (mp >> 12) & 15, p = (mp >> 24) & 63;
#else
                const uint32_t a = mp & 1023, c = (mp >> 10) & 15, p = (mp >> 22) & 255;
#endif
                for (uint32_t r = 0; r < c; r++) {
                    co.wait_front(1);
#ifdef PFG_SCAT   // fp32 rows -> their k-major rows of ob (tile (row / 32) NTO + p, row % 32)
                    {
                        const auto ob = TensorAccessor(b_a, PFG_ARG(11), 4096);
                        const uint32_t nto = PFG_ARG(12);
                        volatile tt_l1_ptr uint32_t* mp_ = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(cb_map).get_write_ptr());
                        const uint32_t src = co.get_read_ptr();
                        for (uint32_t i = 0; i < 32; i++) {
                            const uint32_t idx = mp_[r * 32 + i];
                            if (idx == 0xFFFFFFFFu) continue;
                            const uint32_t ri = idx & 31, so = (i >> 4) * 2048 + (i & 15) * 64, dof = (ri >> 4) * 2048 + (ri & 15) * 64;
                            const uint64_t d = ob.get_noc_addr((idx >> 5) * nto + p);
                            noc_async_write(src + so, d + dof, 64);
                            noc_async_write(src + so + 1024, d + dof + 1024, 64);
                        }
                    }
#else
                    noc_async_write(co.get_read_ptr(), oo.get_noc_addr((a + r) * NP + p), OTB);
#endif
                    noc_async_writes_flushed();
                    co.pop_front(1);
                }
            }
            if (q < nj) {
                const uint32_t mt = get_meta(q);
                if ((mt >> 30) & 1) {   // a new group: its c slots' A tiles (the compute released the previous group)
                    #ifdef PFG_Q4
                    const uint32_t a = mt & 4095, c = (mt >> 12) & 15;
#else
                    const uint32_t a = mt & 1023, c = (mt >> 10) & 15;
#endif
                    ca.reserve_back(CMAX * KT);
                    const uint32_t ap = ca.get_write_ptr();
                    for (uint32_t r = 0; r < c; r++)
                        for (uint32_t k = 0; k < KT; k++)
                            noc_async_read(xx.get_noc_addr((a + r) * KT + k), ap + (r * KT + k) * XTB, XTB);
#ifdef PFG_WT   // the c slots' routing-weight tiles (the compute multiplies the SwiGLU rows)
                    {   // the slot's 32 weights (single-page row, 128 B per slot) -> a tile with every column = w[row]
                        const auto ww = TensorAccessor(w_a, PFG_ARG(9), PFG_ARG(13));
                        CircularBuffer cwt(cb_wt), cst(31);
                        cwt.reserve_back(CMAX);
                        const uint32_t stg = cst.get_write_ptr(), wr = stg + 4096;
                        for (uint32_t r = 0; r < c; r++) {
                            noc_async_read(ww.get_noc_addr(0, (a + r) * 128), wr, 128);
                            noc_async_read_barrier();
                            volatile tt_l1_ptr uint32_t* wv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wr);
                            volatile tt_l1_ptr uint32_t* tv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg);
                            for (uint32_t row = 0; row < 32; row++) {
                                const uint32_t v = wv[row], fb = (row >> 4) * 512 + (row & 15) * 16;
                                for (uint32_t col = 0; col < 16; col++) {
                                    tv[fb + col] = v;
                                    tv[fb + 256 + col] = v;
                                }
                            }
                            asm volatile("fence" ::: "memory");
                            noc_async_read(get_noc_addr(stg), cwt.get_write_ptr() + r * 4096, 4096);
                            noc_async_read_barrier();
                        }
                    }
#endif
#ifdef PFG_SCAT   // the c slots' row maps (writer scratch, used when this group's outputs go out)
                    {
                        const auto mm_ = TensorAccessor(m_a, PFG_ARG(10), PFG_ARG(13));
                        const uint32_t mw = CircularBuffer(cb_map).get_write_ptr();
                        for (uint32_t r = 0; r < c; r++) noc_async_read(mm_.get_noc_addr(0, (a + r) * 128), mw + r * 128, 128);
                    }
#endif
                    noc_async_read_barrier();
                    ca.push_back(CMAX * KT);
#ifdef PFG_WT
                    CircularBuffer(cb_wt).push_back(CMAX);
#endif
                }
            }
        }
        noc_async_write_barrier();
    }
}
