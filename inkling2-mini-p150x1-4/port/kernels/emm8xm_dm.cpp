// SPDX-License-Identifier: Apache-2.0
// ink2 S68 emm8xm: the BF8 experts of the MXFP8 layers for the M tokens of a verify pass, one program. Every RISC builds
// the same union of the 8M routed ids (first appearance order: expert ue[u], uc[u] tokens ut[u][r]); expert u is computed
// ONCE with an activation tile whose row r is token ut[u][r] (emm8x's compute is row-agnostic: each output row = that
// token's one-token result, bitwise). Phase 1 = gate_up + capped SwiGLU on (u, pair n) jobs, phase 2 = down on (u, nt)
// jobs; both split contiguously over the cores on the card; a global barrier between them (emmv's gbarrier). The
// compute gets its loop counts and per-job u through a control page (cb_ctl, written by ROLE 0).
// Weights N-major as emm8x: the KT tiles of output tile (e, nt) at pages (e * NT + nt) * KT ...; ROLE 0 streams the first
// KT/2 of each job, ROLE 1 the rest; ROLE 0 loads the activations, ROLE 1 writes the outputs.
// mid [1, UM, 32, N1/2] (tile u * NP + n), out [1, UM, 32, N2] (tile u * NT2 + nt), UM = 8 M.
// compile-time: [ROLE, NCORE, M, KT1, NT1, BK1, TB1, KT2, NT2, BK2, TB2, ROWW] + accessors x, w1, ids, mid, w2, out.
// runtime: [me, cx, cy, x, w1, ids, mid, w2, out, NCORE x (noc x, y)].
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_w2 = 2, cb_ids = 3, cb_ids2 = 4, cb_ctl = 5, cb_out = 16;
constexpr uint32_t SEM_ROW = 0, SEM_ARR = 1, SEM_LREL = 2, SEM_REL = 3, SEM_LOC = 4;
constexpr uint32_t UMAXC = 128;   // ink2 S88: M <= 32 (union <= 128 experts, <= 32 tokens each)
uint8_t ue[UMAXC], uc[UMAXC], ut[UMAXC * 32];   // globals: not on the small RISC stack

constexpr uint32_t RA_NOC = 9;
inline uint64_t core_sem(uint32_t i, uint32_t sem) {
    return get_noc_addr(get_arg_val<uint32_t>(RA_NOC + 2 * i), get_arg_val<uint32_t>(RA_NOC + 1 + 2 * i), get_semaphore(sem));
}
template <uint32_t NCORE, uint32_t ROWW>
inline void gbarrier(uint32_t me) {   // emmv's: row leaders gather their row, core 0 the leaders, the release fans out
    const uint32_t cx = get_arg_val<uint32_t>(1), cy = get_arg_val<uint32_t>(2);
    const uint32_t lead = me - me % ROWW;
    const uint32_t nrow = NCORE - lead < ROWW ? NCORE - lead : ROWW;
    if (me != lead) {
        noc_semaphore_inc(core_sem(lead, SEM_ROW), 1);
        noc_async_atomic_barrier();
    } else {
        volatile tt_l1_ptr uint32_t* rw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ROW));
        noc_semaphore_wait(rw, nrow - 1);
        noc_semaphore_set(rw, 0);
        noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(SEM_ARR)), 1);
        noc_async_atomic_barrier();
        if (me == 0) {
            volatile tt_l1_ptr uint32_t* arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ARR));
            noc_semaphore_wait(arr, (NCORE + ROWW - 1) / ROWW);
            noc_semaphore_set(arr, 0);
            for (uint32_t i = 0; i < NCORE; i += ROWW) noc_semaphore_inc(core_sem(i, SEM_LREL), 1);
            noc_async_atomic_barrier();
        }
        volatile tt_l1_ptr uint32_t* lr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_LREL));
        noc_semaphore_wait(lr, 1);
        noc_semaphore_set(lr, 0);
        for (uint32_t i = lead; i < lead + nrow; i++) noc_semaphore_inc(core_sem(i, SEM_REL), 1);
        noc_async_atomic_barrier();
    }
    volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REL));
    noc_semaphore_wait(rel, 1);
    noc_semaphore_set(rel, 0);
}
inline void cb_rewind(uint32_t cb) {
    LocalCBInterface& i = get_local_cb_interface(cb);
    i.fifo_rd_ptr = i.fifo_wr_ptr = i.fifo_limit - i.fifo_size;
    i.fifo_wr_tile_ptr = 0;
}
inline void cb_drain(uint32_t cb) { CircularBuffer(cb).reserve_back(get_local_cb_interface(cb).fifo_num_pages); }

#ifndef EMM8_K0   // bsfp4 S103: EP slot range (this card's k of each token)
#define EMM8_K0 0
#define EMM8_K1 8
#endif
inline uint32_t build_union(volatile tt_l1_ptr uint16_t* id, uint32_t NS) {
    uint32_t U = 0;
    for (uint32_t s = 0; s < NS; s++) {
        if ((s & 7) < EMM8_K0 || (s & 7) >= EMM8_K1) continue;
        const uint32_t e = id[s];
        uint32_t u = 0;
        while (u < U && ue[u] != e) u++;
        if (u == U) {
            ue[u] = e;
            uc[u] = 0;
            U++;
        }
        ut[u * 32 + uc[u]] = s / 8;
        uc[u]++;
    }
    return U;
}

// P 0: gate_up pairs (u, n), 2 jobs each (gate tile n, up tile NT/2 + n), activation = the gathered x rows (KT tiles)
// P 1: down (u, nt), activation = mid tiles u * KT .. (KT = NP of phase 1, all 32 rows)
template <uint32_t P, typename AA, typename WA, typename OA>
inline void phase(const AA& aa, const WA& ww, const OA& oo, uint32_t j0, uint32_t j1) {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(P ? 7 : 3);
    constexpr uint32_t NT = get_compile_time_arg_val(P ? 8 : 4);
    constexpr uint32_t BK = get_compile_time_arg_val(P ? 9 : 5);
    constexpr uint32_t TB = get_compile_time_arg_val(P ? 10 : 6);
    constexpr uint32_t HALF = KT / 2;
    constexpr uint32_t NP = NT / 2;
    CircularBuffer cx(cb_x), cw(ROLE == 0 ? cb_w : cb_w2), co(cb_out);
    uint32_t cur = 0xFFFFFFFFu, wr = 0;
    const uint32_t nout = j1 - j0;   // P 0: one activation tile per pair; P 1: one output tile per job
    auto drain = [&](bool block) {
        if constexpr (ROLE == 1) {
            while (wr < nout && (block || co.pages_available_at_front(1))) {
                co.wait_front(1);
                noc_async_write(co.get_read_ptr(), oo.get_noc_addr(j0 + wr), 2048);   // P 0: mid tile u * NP + n = pair index
                noc_async_write_barrier();
                co.pop_front(1);
                wr++;
            }
        }
    };
    const uint32_t nsub = P ? 1 : 2;
    for (uint32_t j = j0; j < j1; j++) {
        const uint32_t u = P ? j / NT : j / NP;
        if constexpr (ROLE == 0) {
            if (u != cur) {
                cx.reserve_back(KT);
                const uint32_t xb = cx.get_write_ptr();
                if constexpr (P == 0) {   // rows r = tokens of u: row t of x tile k (x in L1, 32-byte row pieces)
                    for (uint32_t r = 0; r < uc[u]; r++) {
                        const uint32_t t = ut[u * 32 + r];
                        const uint32_t tro = t < 16 ? t * 32 : 1024 + (t - 16) * 32;   // bf16 row t (faces 0 / 2)
                        for (uint32_t k = 0; k < KT; k++) {
                            const uint64_t s = aa.get_noc_addr(k);
                            const uint32_t rro = r < 16 ? r * 32 : 1024 + (r - 16) * 32;
                            noc_async_read(s + tro, xb + k * 2048 + rro, 32);
                            noc_async_read(s + 512 + tro, xb + k * 2048 + 512 + rro, 32);
                        }
                    }
                } else {
                    for (uint32_t k = 0; k < KT; k++) noc_async_read(aa.get_noc_addr(u * KT + k), xb + k * 2048, 2048);
                }
                noc_async_read_barrier();
                cx.push_back(KT);
                cur = u;
            }
        }
        const uint32_t e = ue[u];
        for (uint32_t sj = 0; sj < nsub; sj++) {
            const uint32_t nt = P ? j % NT : (sj ? NP + j % NP : j % NP);
            const uint32_t page0 = (e * NT + nt) * KT + (ROLE == 0 ? 0 : HALF);
            for (uint32_t b = 0; b < HALF; b += BK) {
                cw.reserve_back(BK);
                const uint32_t p = cw.get_write_ptr();
                for (uint32_t i = 0; i < BK; i++) noc_async_read(ww.get_noc_addr(page0 + b + i), p + i * TB, TB);
                noc_async_read_barrier();
                cw.push_back(BK);
                drain(false);
            }
        }
    }
    drain(true);
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NCORE = get_compile_time_arg_val(1);
    constexpr uint32_t M = get_compile_time_arg_val(2);
    constexpr uint32_t NT1 = get_compile_time_arg_val(4), NT2 = get_compile_time_arg_val(8);
    constexpr uint32_t TB1 = get_compile_time_arg_val(6), TB2 = get_compile_time_arg_val(10);
    constexpr uint32_t ROWW = get_compile_time_arg_val(11);
    constexpr uint32_t NS = 8 * M;
    constexpr auto x_a = TensorAccessorArgs<12>();
    constexpr auto w1_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<w1_a.next_compile_time_args_offset()>();
    constexpr auto m_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
    constexpr auto w2_a = TensorAccessorArgs<m_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<w2_a.next_compile_time_args_offset()>();
    const uint32_t me = get_arg_val<uint32_t>(0);
    const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(3), 2048);
    const auto w1 = TensorAccessor(w1_a, get_arg_val<uint32_t>(4), TB1);
    const auto idt = TensorAccessor(i_a, get_arg_val<uint32_t>(5), 2 * NS);
    const auto mid = TensorAccessor(m_a, get_arg_val<uint32_t>(6), 2048);
    const auto w2 = TensorAccessor(w2_a, get_arg_val<uint32_t>(7), TB2);
    const auto out = TensorAccessor(o_a, get_arg_val<uint32_t>(8), 2048);
    CircularBuffer ci(ROLE == 0 ? cb_ids : cb_ids2);
    ci.reserve_back(1);
    noc_async_read(idt.get_noc_addr(0, 0), ci.get_write_ptr(), 2 * NS);
    noc_async_read_barrier();
    const uint32_t U = build_union(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ci.get_write_ptr()), NS);
    const uint32_t J1 = U * (NT1 / 2), J2 = U * NT2;
    const uint32_t a1 = me * J1 / NCORE, b1 = (me + 1) * J1 / NCORE;
    const uint32_t a2 = me * J2 / NCORE, b2 = (me + 1) * J2 / NCORE;
    if constexpr (ROLE == 0) {   // the compute's control page: [n1, u per pair, n2, u per job]
        CircularBuffer cc(cb_ctl);
        cc.reserve_back(1);
        volatile tt_l1_ptr uint32_t* c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cc.get_write_ptr());
        uint32_t o = 0;
        c[o++] = b1 - a1;
        for (uint32_t j = a1; j < b1; j++) c[o++] = j / (NT1 / 2);
        c[o++] = b2 - a2;
        for (uint32_t j = a2; j < b2; j++) c[o++] = j / NT2;
        cc.push_back(1);
    }
    phase<0>(xx, w1, mid, a1, b1);
    if constexpr (ROLE == 0) {
        cb_drain(cb_x); cb_drain(cb_w);
        cb_rewind(cb_x); cb_rewind(cb_w);
        volatile tt_l1_ptr uint32_t* lc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_LOC));
        noc_semaphore_wait(lc, 1);   // the writer passed the barrier: every core's mid tiles are written
        noc_semaphore_set(lc, 0);
    } else {
        cb_drain(cb_w2);
        cb_rewind(cb_w2); cb_rewind(cb_out);
        noc_async_write_barrier();
        gbarrier<NCORE, ROWW>(me);
        noc_semaphore_inc(get_noc_addr(get_semaphore(SEM_LOC)), 1);
        noc_async_atomic_barrier();
    }
    phase<1>(mid, w2, out, a2, b2);
}
