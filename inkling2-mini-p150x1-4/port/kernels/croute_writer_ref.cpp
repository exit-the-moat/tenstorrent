// SPDX-License-Identifier: Apache-2.0
// bsfp4 S35 on-card prefill routing, writer.
//  phase A (every active core, its row tiles): per token row the top-K of sel (descending keys, strict '>' keeps the
//    lower expert id on ties: the decode rtx rule), weights w_k = s_k * (scale / (sum_k s_k + 1e-20)) (rtx order);
//    ids -> idsT [M, K] uint32 RM, w -> wT [M, K] fp32 RM (page = one token); then a bump of semaphore 0 on core 0.
//  phase B (core 0, after all bumps): rows >= n take row 0's ids (host: ids[n:] = ids[0]); per expert counts, groups of
//    32 (slots), exclusive scan, rank in (token, k) order; outputs (RM single-page rows): gidx [SMAX*32] (token of
//    slot position, 0 elsewhere), sidx [M*K] (m-major), sk [K*M] (k-major), wk [K*M] fp32 (k-major), cnt [E + 32]
//    (cnt[E] = S); with NM > 1 also this card's split: gidxc [SMAX*32] (slots [c Sp, (c+1) Sp), zero padded) and
//    skc [K*M] (local position, Sp*32 = the zero row for pairs of other cards), Sp = ceil(S / NM).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

inline uint32_t key(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
union FU { float f; uint32_t u; };

void kernel_main() {
    constexpr uint32_t ET = get_compile_time_arg_val(0), E = ET * 32;
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(2);
    constexpr uint32_t SMAX = get_compile_time_arg_val(3);
    constexpr uint32_t NM = get_compile_time_arg_val(4);
    constexpr auto ids_a = TensorAccessorArgs<5>();
    constexpr auto w_a = TensorAccessorArgs<ids_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto si_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto sk_a = TensorAccessorArgs<si_a.next_compile_time_args_offset()>();
    constexpr auto wk_a = TensorAccessorArgs<sk_a.next_compile_time_args_offset()>();
    constexpr auto cn_a = TensorAccessorArgs<wk_a.next_compile_time_args_offset()>();
    constexpr auto gc_a = TensorAccessorArgs<cn_a.next_compile_time_args_offset()>();
    constexpr auto skc_a = TensorAccessorArgs<gc_a.next_compile_time_args_offset()>();
#ifdef CR_PFG
    constexpr auto tg_a = TensorAccessorArgs<skc_a.next_compile_time_args_offset()>();   // PF4 job table gate_up
    constexpr auto td_a = TensorAccessorArgs<tg_a.next_compile_time_args_offset()>();    // PF4 job table down
#endif
    const uint32_t M = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const uint32_t r0 = get_arg_val<uint32_t>(2), nr = get_arg_val<uint32_t>(3), nact = get_arg_val<uint32_t>(4);
    const uint32_t c0x = get_arg_val<uint32_t>(5), c0y = get_arg_val<uint32_t>(6), is0 = get_arg_val<uint32_t>(7);
    const uint32_t card = get_arg_val<uint32_t>(8);
    const auto idsT = TensorAccessor(ids_a, get_arg_val<uint32_t>(9), K * 4);
    const auto wT = TensorAccessor(w_a, get_arg_val<uint32_t>(10), K * 4);
    CircularBuffer cs(16), csel(17), cst(2), cbig(3);
    cst.reserve_back(1);
    const uint32_t stg = cst.get_write_ptr();   // K ids + K weights per row of a row tile: 32 * 2 * K * 4 bytes
    // ---------------- phase A
    for (uint32_t r = 0; r < nr; r++) {
        cs.wait_front(ET);
        csel.wait_front(ET);
        const uint32_t sb = cs.get_read_ptr(), selb = csel.get_read_ptr();
        for (uint32_t i = 0; i < 32; i++) {
            const uint32_t m = (r0 + r) * 32 + i;
            const uint32_t fo = (i >> 4) * 2 * 1024 + (i & 15) * 64;   // byte offset of row i, columns 0..15, in an fp32 tile
            uint32_t keys[K], ids[K];
            for (uint32_t k = 0; k < K; k++) { keys[k] = 0; ids[k] = 0; }
            uint32_t thr = 0;
            for (uint32_t et = 0; et < ET; et++) {
                for (uint32_t h = 0; h < 2; h++) {
                    const uint32_t* rp = reinterpret_cast<const uint32_t*>(selb + et * 4096 + fo + h * 1024);
                    for (uint32_t c = 0; c < 16; c++) {
                        const uint32_t kv = key(rp[c]);
                        if (kv <= thr) continue;
                        const uint32_t e = 32 * et + 16 * h + c;
                        uint32_t p = K - 1;
                        while (p > 0 && kv > keys[p - 1]) {
                            keys[p] = keys[p - 1];
                            ids[p] = ids[p - 1];
                            p--;
                        }
                        keys[p] = kv;
                        ids[p] = e;
                        thr = keys[K - 1];
                    }
                }
            }
            FU sum, sc, t;
            sum.f = 0.0f;
            float sv[K];
            for (uint32_t k = 0; k < K; k++) {
                const uint32_t e = ids[k], et = e >> 5, cc = e & 31;
                t.u = *reinterpret_cast<const uint32_t*>(sb + et * 4096 + fo + (cc >> 4) * 1024 + (cc & 15) * 4);
                sv[k] = t.f;
                sum.f += t.f;
            }
            sc.u = SCALE_BITS;
            const float inv = sc.f / (sum.f + 1e-20f);
            volatile tt_l1_ptr uint32_t* oi = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg + i * 64);
            volatile tt_l1_ptr uint32_t* ow = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg + 2048 + i * 64);
            for (uint32_t k = 0; k < K; k++) {
                t.f = sv[k] * inv;
                oi[k] = ids[k];
                ow[k] = t.u;
            }
            noc_async_write(stg + i * 64, idsT.get_noc_addr(m), K * 4);   // 64-byte aligned on both sides
            noc_async_write(stg + 2048 + i * 64, wT.get_noc_addr(m), K * 4);
        }
        noc_async_write_barrier();
        cs.pop_front(ET);
        csel.pop_front(ET);
    }
    if (nr > 0) {
        noc_semaphore_inc(get_noc_addr(c0x, c0y, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
    }
    if (!is0) return;
#ifdef CR_NOB
    return;
#endif
    // ---------------- phase B (core 0)
#ifndef CR_NOWAIT
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), nact);
#endif
    cbig.reserve_back(1);
    const uint32_t B0 = cbig.get_write_ptr();
    const uint32_t MK = M * K;
    volatile tt_l1_ptr uint32_t* id_ = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(B0);
    volatile tt_l1_ptr uint32_t* w_ = id_ + MK;
    volatile tt_l1_ptr uint32_t* gi = w_ + MK;           // SMAX * 32
    volatile tt_l1_ptr uint32_t* si = gi + SMAX * 32;    // MK
    volatile tt_l1_ptr uint32_t* sk = si + MK;           // MK
    volatile tt_l1_ptr uint32_t* wk = sk + MK;           // MK
    volatile tt_l1_ptr uint32_t* cn = wk + MK;           // E + 32 (+ E ngrp, + E gstart, + E running)
    volatile tt_l1_ptr uint32_t* gc = cn + 4 * E + 32;   // SMAX * 32
    volatile tt_l1_ptr uint32_t* skc = gc + SMAX * 32;   // MK
    {   // rows land at a 64-byte stride (DRAM -> L1 offsets must match), in the gidx / gc area, then compacted
        const uint32_t tmp = reinterpret_cast<uint32_t>(gi);   // >= 2 * M * 64 bytes free there before the grouping
        for (uint32_t m = 0; m < M; m++) {
            noc_async_read(idsT.get_noc_addr(m), tmp + m * 64, K * 4);
            noc_async_read(wT.get_noc_addr(m), tmp + M * 64 + m * 64, K * 4);
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* tp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp);
        for (uint32_t m = 0; m < M; m++)
            for (uint32_t k = 0; k < K; k++) {
                id_[m * K + k] = tp[m * 16 + k];
                w_[m * K + k] = tp[M * 16 + m * 16 + k];
            }
    }
#ifdef CR_B1
    return;
#endif
#ifdef CR_DUMP
    {
        const auto siT0 = TensorAccessor(si_a, get_arg_val<uint32_t>(12), MK * 4);
        noc_async_write(B0, siT0.get_noc_addr(0), MK * 4);
        noc_async_write_barrier();
        return;
    }
#endif
    for (uint32_t i = n * K; i < MK; i++) id_[i] = id_[i % K];   // padding rows: row 0's experts
    volatile tt_l1_ptr uint32_t* ng = cn + E + 32;
    volatile tt_l1_ptr uint32_t* gs = ng + E;
    volatile tt_l1_ptr uint32_t* run = gs + E;
    for (uint32_t e = 0; e < E + 32; e++) cn[e] = 0;
    for (uint32_t i = 0; i < MK; i++) cn[id_[i]]++;
    uint32_t S = 0;
    for (uint32_t e = 0; e < E; e++) {
        ng[e] = (cn[e] + 31) / 32;
        gs[e] = S;
        S += ng[e];
        run[e] = 0;
    }
    cn[E] = S;
    for (uint32_t i = 0; i < SMAX * 32; i++) gi[i] = 0;
    for (uint32_t i = 0; i < MK; i++) {
        const uint32_t e = id_[i], rk = run[e]++;
        const uint32_t pos = (gs[e] + rk / 32) * 32 + rk % 32;
        si[i] = pos;
        gi[pos] = i / K;
        const uint32_t m = i / K, k = i % K;
        sk[k * M + m] = pos;
        wk[k * M + m] = w_[i];
    }
#ifdef CR_B2
    return;
#endif
    const auto gT = TensorAccessor(g_a, get_arg_val<uint32_t>(11), SMAX * 32 * 4);
    const auto siT = TensorAccessor(si_a, get_arg_val<uint32_t>(12), MK * 4);
    const auto skT = TensorAccessor(sk_a, get_arg_val<uint32_t>(13), MK * 4);
    const auto wkT = TensorAccessor(wk_a, get_arg_val<uint32_t>(14), MK * 4);
    const auto cnT = TensorAccessor(cn_a, get_arg_val<uint32_t>(15), (E + 32) * 4);
    noc_async_write(reinterpret_cast<uint32_t>(gi), gT.get_noc_addr(0), SMAX * 32 * 4);
    noc_async_write(reinterpret_cast<uint32_t>(si), siT.get_noc_addr(0), MK * 4);
    noc_async_write(reinterpret_cast<uint32_t>(sk), skT.get_noc_addr(0), MK * 4);
    noc_async_write(reinterpret_cast<uint32_t>(wk), wkT.get_noc_addr(0), MK * 4);
    noc_async_write(reinterpret_cast<uint32_t>(cn), cnT.get_noc_addr(0), (E + 32) * 4);
#ifdef CR_PFG   // bsfp4 PF2b (1 card): per slot row its k-major row (0xFFFFFFFF = padding) and its routing weight
    if constexpr (NM == 1) {
        volatile tt_l1_ptr uint32_t* rmp = gc;                // SMAX * 32 (the unused split area)
        volatile tt_l1_ptr uint32_t* wrw = skc + MK;          // SMAX * 32 (the extra area of the PFG layout)
        for (uint32_t i = 0; i < SMAX * 32; i++) {
            rmp[i] = 0xFFFFFFFFu;
            wrw[i] = 0;
        }
        for (uint32_t i = 0; i < MK; i++) {
            rmp[sk[i]] = i;
            wrw[sk[i]] = wk[i];
        }
        const auto gcT = TensorAccessor(gc_a, get_arg_val<uint32_t>(16), SMAX * 32 * 4);   // rmap
        const auto skcT = TensorAccessor(skc_a, get_arg_val<uint32_t>(17), SMAX * 32 * 4);  // wrow
        noc_async_write(reinterpret_cast<uint32_t>(rmp), gcT.get_noc_addr(0), SMAX * 32 * 4);
        noc_async_write(reinterpret_cast<uint32_t>(wrw), skcT.get_noc_addr(0), SMAX * 32 * 4);
        noc_async_write_barrier();
        // PF4: the two job tables; row buffer = the start of the rmap area (already written out)
        constexpr uint32_t NC = PFG_NC, RW = PFG_RW;
        volatile tt_l1_ptr uint32_t* row = rmp;
        const auto tTg = TensorAccessor(tg_a, get_arg_val<uint32_t>(18), RW * 4);
        const auto tTd = TensorAccessor(td_a, get_arg_val<uint32_t>(19), RW * 4);
        for (uint32_t ph = 0; ph < 2; ph++) {
            const uint32_t NP = ph == 0 ? PFG_NP_GU : PFG_NP_DN, NCOL = ph == 0 ? 2 : 1, CM = ph == 0 ? PFG_CM_GU : PFG_CM_DN;
            uint32_t T = 0;   // total weight
            for (uint32_t e = 0; e < E; e++)
                for (uint32_t g0 = 0; g0 < ng[e]; g0 += CM) {
                    if (e % PFG_NOWN != card) continue;   // PF5: EP by expert owner
                    const uint32_t c = ng[e] - g0 < CM ? ng[e] - g0 : CM;
                    T += NP * (NCOL * 3 + 2 * c * NCOL);
                }
            uint32_t core = 0, nj = 0, cum = 0, prev_a = 0xFFFFFFFFu;
            for (uint32_t e = 0; e < E; e++)
                for (uint32_t g0 = 0; g0 < ng[e]; g0 += CM) {
                    if (e % PFG_NOWN != card) continue;
                    const uint32_t c = ng[e] - g0 < CM ? ng[e] - g0 : CM, a = gs[e] + g0;
                    const uint32_t wj = NCOL * 3 + 2 * c * NCOL;
                    for (uint32_t p = 0; p < NP; p++) {
                        const uint32_t nw = (nj == 0 || a != prev_a) ? 1u : 0u;
                        row[1 + nj] = a | (c << 10) | (e << 14) | (p << 22) | (nw << 30);
                        nj++;
                        prev_a = a;
                        cum += wj;
                        // the core is full when the running weight reaches its share (as the host plan's searchsorted)
                        if (core + 1 < NC && (uint64_t)cum * NC >= (uint64_t)T * (core + 1)) {
                            row[0] = nj;
                            noc_async_write(reinterpret_cast<uint32_t>(row), (ph == 0 ? tTg.get_noc_addr(core) : tTd.get_noc_addr(core)), (1 + nj) * 4);
                            noc_async_write_barrier();
                            core++;
                            nj = 0;
                            prev_a = 0xFFFFFFFFu;
                        }
                    }
                }
            for (; core < NC; core++) {   // the last core's row, then empty rows
                row[0] = nj;
                noc_async_write(reinterpret_cast<uint32_t>(row), (ph == 0 ? tTg.get_noc_addr(core) : tTd.get_noc_addr(core)), (1 + nj) * 4);
                noc_async_write_barrier();
                nj = 0;
            }
        }
    }
#endif
    if constexpr (NM > 1) {   // this card's slot groups [a, b) of the even split
        const uint32_t Sp = (S + NM - 1) / NM, a = card * Sp < S ? card * Sp : S, b = (card + 1) * Sp < S ? (card + 1) * Sp : S;
        for (uint32_t i = 0; i < SMAX * 32; i++) gc[i] = 0;
        for (uint32_t i = a * 32; i < b * 32; i++) gc[i - a * 32] = gi[i];
        for (uint32_t i = 0; i < MK; i++) {
            const uint32_t p = sk[i];
            skc[i] = (p >= a * 32 && p < b * 32) ? p - a * 32 : Sp * 32;
        }
        const auto gcT = TensorAccessor(gc_a, get_arg_val<uint32_t>(16), SMAX * 32 * 4);
        const auto skcT = TensorAccessor(skc_a, get_arg_val<uint32_t>(17), MK * 4);
        noc_async_write(reinterpret_cast<uint32_t>(gc), gcT.get_noc_addr(0), SMAX * 32 * 4);
        noc_async_write(reinterpret_cast<uint32_t>(skc), skcT.get_noc_addr(0), MK * 4);
    }
    noc_async_write_barrier();
}
