// SPDX-License-Identifier: Apache-2.0
// bsfp4 S44 ExpertMMV data movement: the verify pass's experts for M tokens (NS = 8 M slots, slot s = 8 t + k), every
// touched expert read once. One source for both RISCs.
//  Both RISCs group the slots on the card (ids [NS] uint16): union u = distinct experts in order of first appearance,
//  per u the list of its slots (ascending). Jobs = (u, p) with p < PJ (ACT: gate/up pairs NT/2, else N tiles NT);
//  a job weighs WD + R_u (decode + R_u M passes); core `me` takes the contiguous job range whose weight midpoints
//  fall in its 1/NC share. All from device data: traceable for any routing.
//  ROLE 0 (reader): the control page for the compute [nj, R_j...], then per job and sub-job the scale page + g
//          (cb_s / cb_g) and all code blocks (cb_w, D in flight, the emm4 pattern).
//  ROLE 1 (writer): per (job, routed slot) the group-split activation (cb_a, two KT-tile buffers; zeros written by the
//          first two builds only, then only the 2 x 32 B data rows per tile), and the output tile of each item.
//  Activation rows: ACT: token t = s / 8, row t of A's tiles (A = [1, 1, M, K] in L1); down: slot s's row 0 of mid.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_ctl = 5, cb_ids = 6, cb_ids2 = 7, cb_out = 16;
constexpr uint32_t SEM_ROW = 0, SEM_ARR = 1, SEM_LREL = 2, SEM_REL = 3;   // S49 barrier between the fused phases
constexpr uint32_t SEM_LOC = 4;   // S51: writer -> own reader, after the barrier before the combine
constexpr uint32_t cb_cd = 12, cb_cw = 13, cb_cy = 14, cb_cst = 15, cb_cys = 17, cb_ch = 19, cb_ci = 20, cb_cho = 21;   // S51 combine

#ifdef BS_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define BZ(n) DeviceZoneScopedN(n)
#else
#define BZ(n)
#endif

#ifndef EMMV_RMAX
#define EMMV_RMAX 8
#endif
// bsfp4 S90: MMAX = routed slots per run of an expert (an expert with more slots gets several runs), UMAX runs
#ifndef EMMV_K
#define EMMV_K 8
#endif
#ifndef EMMV_EMAX
#define EMMV_EMAX 256
#endif
constexpr uint32_t MMAX = EMMV_RMAX, UMAX = 192;
uint16_t ue[UMAX];
uint8_t uc[UMAX], us[UMAX * MMAX], uo[UMAX], udone[UMAX];
constexpr uint32_t EMAX = EMMV_EMAX;
uint8_t own_e[EMAX];   // S53: this card's experts (the combine's own-slot test)   // grouping (globals: not on the small RISC stack)

template <uint32_t KT, typename Acc>
inline void build_rows(const Acc& a, uint32_t page0, uint32_t roff, uint32_t dst, bool zero) {
    if (zero) {   // tile 0 from MEM_ZEROS, then doubling local copies (build_in0)
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t z = 0; z < 2048; z += 512) noc_async_read(zeros, dst + z, 512);
        noc_async_read_barrier();
        for (uint32_t done = 1; done < KT;) {
            const uint32_t n = done < KT - done ? done : KT - done;
            noc_async_read(get_noc_addr(dst), dst + done * 2048, n * 2048);
            noc_async_read_barrier();
            done += n;
        }
    }
    for (uint32_t t = 0; t < KT; t++) {
        const uint32_t u = t % 16, ra = 2 * u, rb = 2 * u + 1;
        const uint32_t da = dst + t * 2048 + ((ra >> 4) * 2 + 0) * 512 + (ra & 15) * 32;
        const uint32_t db = dst + t * 2048 + ((rb >> 4) * 2 + 1) * 512 + (rb & 15) * 32;
        noc_async_read(a.get_noc_addr(page0 + t, roff), da, 32);
        noc_async_read(a.get_noc_addr(page0 + t, 512 + roff), db, 32);
    }
    noc_async_read_barrier();
}


// PK = 2: slots j < n share one tile set; slot j's two data rows of K tile t (u = t % 16, v = u % 8) are 16 j + 2 v
// (cols 0-15) and 16 j + 2 v + 1 (cols 16-31). Rows of absent slots keep stale (finite) data: their P rows feed only
// Z tiles that are never written out.
template <uint32_t KT, typename Acc>
inline void build_rows2(const Acc& a, uint32_t n, const uint32_t* page0, const uint32_t* roff, uint32_t dst, bool zero, uint32_t me) {
    if (zero) {
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t z = 0; z < 2048; z += 512) noc_async_read(zeros, dst + z, 512);
        noc_async_read_barrier();
        for (uint32_t done = 1; done < KT;) {
            const uint32_t m = done < KT - done ? done : KT - done;
            noc_async_read(get_noc_addr(dst), dst + done * 2048, m * 2048);
            noc_async_read_barrier();
            done += m;
        }
    }
    for (uint32_t ti = 0; ti < KT; ti++) {
#ifdef EMMV_STAGGER_A
        const uint32_t t = (ti + me) & (KT - 1);
#else
        const uint32_t t = ti;
#endif
        const uint32_t v = (t % 16) % 8;
        for (uint32_t j = 0; j < n; j++) {
            const uint32_t ra = 16 * j + 2 * v, rb = ra + 1;
            const uint32_t da = dst + t * 2048 + ((ra >> 4) * 2 + 0) * 512 + (ra & 15) * 32;
            const uint32_t db = dst + t * 2048 + ((rb >> 4) * 2 + 1) * 512 + (rb & 15) * 32;
            const uint64_t src = (j > 0 && page0[j] == page0[0]) ? a.get_noc_addr(page0[0] + t) : a.get_noc_addr(page0[j] + t);
            noc_async_read(src + roff[j], da, 32);
            noc_async_read(src + 512 + roff[j], db, 32);
        }
    }
    noc_async_read_barrier();
}


// common compile-time args: [ROLE, M, D, RB, BT, NC, WD, WR, PK, ROWW, FUSED, P1, P2] + ids accessor at 13;
// a phase block at P: [KT, NT, ACT, SPG, GOFF] + accessors (codes, scales, A, out).
// runtime: [me, k0, k1, emod, erem, ids, cx, cy, NC x (x, y)] + phase 1 (codes, scales, A, out) + phase 2 (the same).
#ifdef EMMV_SLIMRT
// Common RTAs: [0:k0, 1:k1, 2:emod, 3:erem, 4:ids, 5:c0x, 6:c0y, 7:xlo, 8:ylo, 9:xhi, 10:yhi, 11..phases..comb]
// Per-core RTA: [0:me]
#define EMMV_CARG(i) get_common_arg_val<uint32_t>(i)
constexpr uint32_t RA_PH0 = 11;
template <uint32_t NCORE, uint32_t ROWW>
inline void gbarrier(uint32_t me) {
    const uint32_t c0x = EMMV_CARG(5), c0y = EMMV_CARG(6);
    volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REL));
    if (me != 0) {
        noc_semaphore_inc(get_noc_addr(c0x, c0y, get_semaphore(SEM_ARR)), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(rel, 1);
        noc_semaphore_set(rel, 0);
    } else {
        volatile tt_l1_ptr uint32_t* arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ARR));
        noc_semaphore_wait(arr, NCORE - 1);
        noc_semaphore_set(arr, 0);
        volatile tt_l1_ptr uint32_t* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_LREL));
        *one = 1;
        asm volatile("fence" ::: "memory");
        const uint32_t xlo = EMMV_CARG(7), ylo = EMMV_CARG(8), xhi = EMMV_CARG(9), yhi = EMMV_CARG(10);
        const uint64_t mcast = (noc_index == 0)
            ? get_noc_multicast_addr(xlo, ylo, xhi, yhi, get_semaphore(SEM_REL))
            : get_noc_multicast_addr(xhi, yhi, xlo, ylo, get_semaphore(SEM_REL));
        noc_semaphore_set_multicast(reinterpret_cast<uint32_t>(one), mcast, NCORE - 1);
        noc_async_write_barrier();
    }
}
#else
#define EMMV_CARG(i) get_arg_val<uint32_t>(i)
constexpr uint32_t RA_NOC = 8;
inline uint64_t core_sem(uint32_t i, uint32_t sem) {
    return get_noc_addr(get_arg_val<uint32_t>(RA_NOC + 2 * i), get_arg_val<uint32_t>(RA_NOC + 1 + 2 * i), get_semaphore(sem));
}
// row leaders gather their row, core 0 gathers the leaders, then the release fans out (emm4x's gbarrier)
template <uint32_t NCORE, uint32_t ROWW>
inline void gbarrier(uint32_t me) {
    const uint32_t cx = get_arg_val<uint32_t>(6), cy = get_arg_val<uint32_t>(7);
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
#endif
inline void cb_drain(uint32_t cb) { CircularBuffer(cb).reserve_back(get_local_cb_interface(cb).fifo_num_pages); }   // all pages free again
inline void cb_rewind(uint32_t cb) {
    LocalCBInterface& i = get_local_cb_interface(cb);
    i.fifo_rd_ptr = i.fifo_wr_ptr = i.fifo_limit - i.fifo_size;
    i.fifo_wr_tile_ptr = 0;
}

template <uint32_t P, uint32_t RP>
inline void vphase(uint32_t U, uint32_t me) {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t M = get_compile_time_arg_val(1);
    constexpr uint32_t D = get_compile_time_arg_val(2);
    constexpr uint32_t RB = get_compile_time_arg_val(3);
    constexpr uint32_t BT = get_compile_time_arg_val(4);
    constexpr uint32_t NC = get_compile_time_arg_val(5);
    constexpr uint32_t WD_CTA = get_compile_time_arg_val(6);
    constexpr uint32_t WR_CTA = get_compile_time_arg_val(7);
#ifdef EMMV_WD2
    constexpr uint32_t WD = get_compile_time_arg_val(P + 2) ? WD_CTA : EMMV_WD2;
    constexpr uint32_t WR = get_compile_time_arg_val(P + 2) ? WR_CTA : EMMV_WR2;
#else
    constexpr uint32_t WD = WD_CTA;
    constexpr uint32_t WR = WR_CTA;
#endif
    constexpr uint32_t PK = get_compile_time_arg_val(8);   // slots per M pass (2: token pairs)
    constexpr uint32_t KT = get_compile_time_arg_val(P + 0);
    constexpr uint32_t NT = get_compile_time_arg_val(P + 1);
    constexpr uint32_t ACT = get_compile_time_arg_val(P + 2);
    constexpr uint32_t SPG = get_compile_time_arg_val(P + 3);
    constexpr uint32_t GOFF = get_compile_time_arg_val(P + 4);
    constexpr uint32_t NSO = (KT + 15) / 16, NB = KT / BT;
    constexpr uint32_t PJ = ACT ? NT / 2 : NT, NSUB = ACT ? 2 : 1;
    constexpr auto c_a = TensorAccessorArgs<P + 5>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto a_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    const uint32_t c_addr = EMMV_CARG(RP), s_addr = EMMV_CARG(RP + 1);
    const uint32_t a_addr = EMMV_CARG(RP + 2), o_addr = EMMV_CARG(RP + 3);
    // ---- this core's job range (weights WD + R_u per job, midpoints in [me, me + 1) / NC of the total)
#ifdef EMMV_WPASS   // S99: a job costs its M passes (ceil(R / PK) token pairs), not R
    auto rw = [&](uint32_t u) -> uint32_t { return (uc[u] + PK - 1) / PK; };
#else
    auto rw = [&](uint32_t u) -> uint32_t { return uc[u]; };
#endif
    uint32_t W = 0;
    for (uint32_t u = 0; u < U; u++) W += PJ * (WD + WR * rw(u));
    auto first_job = [&](uint32_t thr) -> uint32_t {   // first job with (2 start + w) NC >= thr
        uint32_t B = 0, J = 0;
        for (uint32_t u = 0; u < U; u++) {
            const uint32_t w = WD + WR * rw(u);
            if ((2 * (B + (PJ - 1) * w) + w) * NC >= thr) {
                const uint32_t x0 = (2 * B + w) * NC;
                if (x0 >= thr) return J;
                const uint32_t st = 2 * w * NC;
                return J + (thr - x0 + st - 1) / st;
            }
            B += PJ * w;
            J += PJ;
        }
        return J;
    };
    const uint32_t jb = first_job(me * 2 * W), je = first_job((me + 1) * 2 * W);
    const uint32_t nj = je - jb;

    if constexpr (ROLE == 0) {
        // control page for the compute: [nj, R per job] (RISC stores, fence, then the push)
        CircularBuffer cct(cb_ctl);
        cct.reserve_back(1);
        volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cct.get_write_ptr());
        ctl[0] = nj;
        for (uint32_t j = jb; j < je; j++) {   // R | first job of this core's run of u << 8 | last << 9 (S46 activation reuse)
            const uint32_t u = j / PJ;
            ctl[1 + j - jb] = uc[u] | ((j == jb || (j - 1) / PJ != u) ? 256u : 0u) | ((j + 1 == je || (j + 1) / PJ != u) ? 512u : 0u);
        }
        asm volatile("fence" ::: "memory");
        cct.push_back(1);

        const auto cc = TensorAccessor(c_a, c_addr, BT * 512);
        const auto ss = TensorAccessor(s_a, s_addr, SPG);
        CircularBuffer cw(cb_w), cs(cb_s), cg(cb_g);
        const uint32_t w0 = cw.get_write_ptr();
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        uint32_t b = 0;
        for (uint32_t j = jb; j < je; j++) {
            const uint32_t u = j / PJ, p = j % PJ, e = ue[u];
            for (uint32_t sb = 0; sb < NSUB; sb++) {
                const uint32_t nt = ACT ? (sb ? NT / 2 + p : p) : p;
                {   // scale page prefix -> cb_s (rest zero: 0 * NaN in the scale apply), g block -> its g tile (cb_g)
                    const uint64_t sa = ss.get_noc_addr(e * NT + nt);
                    cs.reserve_back(NSO);
                    cg.reserve_back(1);
                    const uint32_t sp = cs.get_write_ptr();
                    noc_async_read(sa, sp, GOFF);
                    noc_async_read(sa + GOFF, cg.get_write_ptr(), 128);
                    for (uint32_t z = GOFF; z < NSO * 1024; z += 512)
                        noc_async_read(zeros, sp + z, NSO * 1024 - z < 512 ? NSO * 1024 - z : 512);
                    noc_async_read_barrier();
                    cg.push_back(1);
                    cs.push_back(NSO);
                }
                const uint32_t page0 = (e * NT + nt) * NB;
#ifdef EMMV_TRID   // S99: D code blocks really in flight (one transaction id each; the plain barrier waited for all,
                   // so after the first D only one read was ever outstanding)
                uint32_t pd = 0;
                for (uint32_t i = 0; i < NB; i++) {
                    if (i - pd >= D) {
                        noc_async_read_barrier_with_trid(1 + pd % D);
                        cw.push_back(BT);
                        pd++;
                    }
                    cw.reserve_back(BT * (i - pd + 1));
                    noc_async_read_set_trid(1 + i % D);
                    noc_async_read(cc.get_noc_addr(page0 + i), w0 + ((b + i) % RB) * BT * 512, BT * 512);
                }
                for (; pd < NB; pd++) {
                    noc_async_read_barrier_with_trid(1 + pd % D);
                    cw.push_back(BT);
                }
                noc_async_read_set_trid(0);
#else
                for (uint32_t i = 0; i < NB + D - 1; i++) {
                    if (i < NB) {
                        const uint32_t gb = b + i;
                        cw.reserve_back(BT * D);
                        noc_async_read(cc.get_noc_addr(page0 + i), w0 + (gb % RB) * BT * 512, BT * 512);
                    }
                    if (i >= D - 1) {
                        noc_async_read_barrier();
                        cw.push_back(BT);
                    }
                }
#endif
                b += NB;
            }
        }
    } else {
        const auto aa = TensorAccessor(a_a, a_addr, 2048);
        const auto o = TensorAccessor(o_a, o_addr, 2048);
        CircularBuffer ca(cb_a), co(cb_out);

        constexpr uint32_t RM_ = M < MMAX ? M : MMAX;   // S90: slots per run
        constexpr uint32_t PMAX = (RM_ + PK - 1) / PK;   // pass buffers per activation set (cb_a = PMAX x KT tiles)
        uint32_t zeroed = 0, run = 0;   // zero fills per ring position (S49: phase 2's records are a fraction of the ring)
        const uint32_t nrec = get_local_cb_interface(cb_a).fifo_num_pages / (PMAX * KT);
        for (uint32_t j = jb; j < je; j++) {
            const uint32_t u = j / PJ, p = j % PJ, R = uc[u];
            if (j == jb || (j - 1) / PJ != u) {   // first job of a run of u: build all its passes once
                ca.reserve_back(PMAX * KT);
                {BZ("In0");
                for (uint32_t r = 0, i = 0; r < R; r += PK, i++) {
                    const uint32_t n = R - r < PK ? R - r : PK;
                    uint32_t pg[2], ro[2];
                    for (uint32_t q = 0; q < n; q++) {
                        const uint32_t s = us[u * MMAX + r + q];
#ifdef EMMV_PACK   // S92: mid packed, slot s = row s % 32 of row tile s / 32
                        pg[q] = ACT ? 0 : (s >> 5) * KT;
                        ro[q] = ACT ? ((s / EMMV_K) >> 4) * 1024 + ((s / EMMV_K) & 15) * 32 : ((s & 31) >> 4) * 1024 + (s & 15) * 32;
#else
                        pg[q] = ACT ? 0 : s * KT;
                        ro[q] = ACT ? ((s / EMMV_K) >> 4) * 1024 + ((s / EMMV_K) & 15) * 32 : 0;   // S90b: rows 16..31 in faces 2 / 3
#endif
                    }
                    const uint32_t dst = ca.get_write_ptr() + i * KT * 2048;
                    const uint32_t zb = 1u << ((run % nrec) * PMAX + i);
                    const bool z = !(zeroed & zb);
                    zeroed |= zb;
                    if constexpr (PK == 1) {
                        build_rows<KT>(aa, pg[0], ro[0], dst, z);
                    } else {
                        build_rows2<KT>(aa, n, pg, ro, dst, z, me);
                    }
                }}
                ca.push_back(PMAX * KT);
                run++;
            }
            for (uint32_t r = 0; r < R; r += PK) {   // this job's outputs, pass by pass
                const uint32_t n = R - r < PK ? R - r : PK;
                co.wait_front(PK);
                for (uint32_t q = 0; q < n; q++) {
#ifdef EMMV_PACK   // S92: row 0 of the result tile -> row s % 32 of out's row tile s / 32 (2 x 32 B)
                    const uint32_t s = us[u * MMAX + r + q];
                    const uint64_t d = o.get_noc_addr((s >> 5) * PJ + p) + ((s & 31) >> 4) * 1024 + (s & 15) * 32;
                    noc_async_write(co.get_read_ptr() + q * 2048, d, 32);
                    noc_async_write(co.get_read_ptr() + q * 2048 + 512, d + 512, 32);
#else
                    noc_async_write(co.get_read_ptr() + q * 2048, o.get_noc_addr(us[u * MMAX + r + q] * PJ + p), 2048);
#endif
                }
                noc_async_writes_flushed();
                co.pop_front(PK);
            }
        }
        noc_async_write_barrier();
    }
}

// S51 combine (after the down phase and a barrier): y[t] = sum_k w[t, k] out[8 t + k] for H tile i = me < HT, exactly the
// decode tail's combine per token (tailp: TW = the weights in row 0 cols 0..7 fp32, TD = the 8 slot rows in rows 0..7,
// TW @ TD at HiFi4, packed bf16); slots outside this card's share (kr / em) stay zero rows with weight 0.
// compile-time at PC: [HT] + accessors (out, w, y); runtime at RC: [out, w, y]
template <uint32_t PC, uint32_t RC, uint32_t M>
inline void vcombine(uint32_t me, uint32_t k0, uint32_t k1, uint32_t emod, uint32_t erem, volatile tt_l1_ptr uint16_t* id) {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t HT = get_compile_time_arg_val(PC);
    constexpr auto d_a = TensorAccessorArgs<PC + 1>();
    constexpr auto w_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto y_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
#ifdef EMMV_TAIL_INJ
    constexpr auto h_a = TensorAccessorArgs<y_a.next_compile_time_args_offset()>();
    constexpr auto ij_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto ho_a = TensorAccessorArgs<ij_a.next_compile_time_args_offset()>();
#endif
    if (me >= HT) return;
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    if constexpr (ROLE == 0) {
        const auto dd = TensorAccessor(d_a, EMMV_CARG(RC), 2048);
        const auto ww = TensorAccessor(w_a, EMMV_CARG(RC + 1), 4096);
        CircularBuffer cd(cb_cd), cw(cb_cw), cst(cb_cst);
        // all weight tiles ([1, 1, 8 M, 1] fp32 TILE: slot s at row s % 32 col 0 of tile s / 32) into the staging CB
        constexpr uint32_t NWT = (EMMV_K * M + 31) / 32;
        cst.reserve_back(1);
        const uint32_t ws = cst.get_write_ptr(), tws = ws + NWT * 4096;   // tws: one staged TW row (32 B aligned)
        for (uint32_t q = 0; q < NWT; q++) noc_async_read(ww.get_noc_addr(q, 0), ws + q * 4096, 4096);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* wv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tws);
        {   // wait for the writer: every core's out rows are written (its barrier)
            volatile tt_l1_ptr uint32_t* lc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_LOC));
            noc_semaphore_wait(lc, 1);
            noc_semaphore_set(lc, 0);
        }
        for (uint32_t t = 0; t < M; t++) {
            cd.reserve_back(1);
            cw.reserve_back(1);
            const uint32_t dp = cd.get_write_ptr(), wp = cw.get_write_ptr();
#ifdef EMMV_FASTCOMB
            if (t < 2) {
                for (uint32_t o = 0; o < 2048; o += 512) noc_async_read(zeros, dp + o, 512);
                for (uint32_t o = 0; o < 4096; o += 512) noc_async_read(zeros, wp + o, 512);
                noc_async_read_barrier();
            }
            for (uint32_t k = 0; k < 16; k++) wv[k] = 0;
#else
            for (uint32_t o = 0; o < 2048; o += 512) noc_async_read(zeros, dp + o, 512);
            for (uint32_t o = 0; o < 4096; o += 512) noc_async_read(zeros, wp + o, 512);
            for (uint32_t k = 0; k < 16; k++) wv[k] = 0;
            noc_async_read_barrier();
#endif
            for (uint32_t k = 0; k < EMMV_K; k++) {
                const uint32_t s = EMMV_K * t + k;
                if (k < k0 || k >= k1 || !own_e[id[s]]) continue;
                const uint32_t r = s % 32;
                wv[k] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ws + (s / 32) * 4096 + (r >> 4) * 2048 + (r & 15) * 64);
#ifdef EMMV_PACK
                const uint64_t src = dd.get_noc_addr((s >> 5) * HT + me) + ((s & 31) >> 4) * 1024 + (s & 15) * 32;
#else
                const uint64_t src = dd.get_noc_addr(s * HT + me);
#endif
                noc_async_read(src, dp + k * 32, 32);
                noc_async_read(src + 512, dp + 512 + k * 32, 32);
            }
            asm volatile("fence" ::: "memory");
            noc_async_read(get_noc_addr(tws), wp, EMMV_K <= 8 ? 32 : 64);
            noc_async_read_barrier();
            cd.push_back(1);
            cw.push_back(1);
        }
#ifdef EMMV_TAIL_INJ
        {
            const auto hh = TensorAccessor(h_a, EMMV_CARG(RC + 3), 2048);
            const auto ii = TensorAccessor(ij_a, EMMV_CARG(RC + 4), 2048);
            CircularBuffer ch(cb_ch), ci(cb_ci);
            ch.reserve_back(4);
            ci.reserve_back(4);
            const uint32_t hp = ch.get_write_ptr(), ip = ci.get_write_ptr();
            for (uint32_t s = 0; s < 4; s++) {
                noc_async_read(hh.get_noc_addr(s * HT + me), hp + s * 2048, 2048);
                noc_async_read(ii.get_noc_addr(s * HT + me), ip + s * 2048, 2048);
            }
            noc_async_read_barrier();
            ch.push_back(4);
            ci.push_back(4);
        }
#endif
    } else {
        const auto yy = TensorAccessor(y_a, EMMV_CARG(RC + 2), 2048);
        CircularBuffer cy(cb_cy), cys(cb_cys);
        cys.reserve_back(1);
        const uint32_t ys = cys.get_write_ptr();
        for (uint32_t o = 0; o < 2048; o += 512) noc_async_read(zeros, ys + o, 512);
        noc_async_read_barrier();
        for (uint32_t t = 0; t < M; t++) {   // token t's row 0 -> row t of the y tile
            cy.wait_front(1);
            const uint32_t yp = cy.get_read_ptr();
            const uint32_t yo = (t >> 4) * 1024 + (t & 15) * 32;   // S90b: rows 16..31 in faces 2 / 3
            noc_async_read(get_noc_addr(yp), ys + yo, 32);
            noc_async_read(get_noc_addr(yp + 512), ys + 512 + yo, 32);
            noc_async_read_barrier();
            cy.pop_front(1);
        }
#ifdef EMMV_TAIL_INJ
        cys.push_back(1);
        {
            const auto ho = TensorAccessor(ho_a, EMMV_CARG(RC + 5), 2048);
            CircularBuffer cho(cb_cho);
            for (uint32_t s = 0; s < 4; s++) {
                cho.wait_front(1);
                noc_async_write(cho.get_read_ptr(), ho.get_noc_addr(s * HT + me), 2048);
                noc_async_writes_flushed();
                cho.pop_front(1);
            }
            noc_async_write_barrier();
        }
#else
        noc_async_write(ys, yy.get_noc_addr(me), 2048);
        noc_async_write_barrier();
#endif
    }
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t M = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(5);
    constexpr uint32_t ROWW = get_compile_time_arg_val(9);
    constexpr uint32_t FUSED = get_compile_time_arg_val(10);
    constexpr uint32_t P1 = get_compile_time_arg_val(11), P2 = get_compile_time_arg_val(12), PC = get_compile_time_arg_val(13);
    constexpr uint32_t NS = EMMV_K * M;
    constexpr auto i_a = TensorAccessorArgs<14>();
#ifdef EMMV_SLIMRT
    constexpr uint32_t R1 = RA_PH0, R2 = R1 + 4, RC = R1 + (FUSED ? 8 : 4);
    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t k0 = EMMV_CARG(0), k1 = EMMV_CARG(1);
    const uint32_t emod = EMMV_CARG(2), erem = EMMV_CARG(3);
    const uint32_t i_addr = EMMV_CARG(4);
#else
    constexpr uint32_t R1 = RA_NOC + 2 * NC, R2 = R1 + 4, RC = R1 + (FUSED ? 8 : 4);
    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t k0 = get_arg_val<uint32_t>(1), k1 = get_arg_val<uint32_t>(2);   // S48 EP: this card's slot positions k in [k0, k1)
    const uint32_t emod = get_arg_val<uint32_t>(3), erem = get_arg_val<uint32_t>(4);   // S48 EP by expert: e % emod == erem
    const uint32_t i_addr = get_arg_val<uint32_t>(5);
#endif
    // ---- grouping (both RISCs, identical)
    CircularBuffer ci(ROLE == 0 ? cb_ids : cb_ids2);
    {
        constexpr uint32_t ID_BYTES = ((2 * NS + 63) / 64) * 64;
        const auto ids = TensorAccessor(i_a, i_addr, ID_BYTES);
        ci.reserve_back(1);
        noc_async_read(ids.get_noc_addr(0, 0), ci.get_write_ptr(), ID_BYTES);
        noc_async_read_barrier();
    }
    volatile tt_l1_ptr uint16_t* id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ci.get_write_ptr());
    // S53: emod bit 16 = balanced owners: card erem of (emod & 0xFFFF) takes the experts a deterministic greedy assigns it
    // (union over the slots in [k0, k1), heaviest first by WD + WR x R, ties by first appearance, each to the least-loaded
    // card, ties to the lowest card); otherwise e % emod == erem. own_e[e] = 1 for this card's experts (the combine).
    const bool bal = emod & 0x10000u;
    const uint32_t ncard = emod & 0xFFFFu;
    for (uint32_t e = 0; e < EMAX; e++) own_e[e] = 0;
    uint32_t U = 0;
    for (uint32_t s = 0; s < NS; s++) {
        if (s % EMMV_K < k0 || s % EMMV_K >= k1) continue;
        const uint32_t e = id[s];
        if (!bal && e % ncard != erem) continue;
        uint32_t u = U;   // S90: the last run of e; a new run when it is full (or e is new)
        for (uint32_t v = U; v-- > 0;) {
            if (ue[v] == e) {
                u = uc[v] < MMAX ? v : U;
                break;
            }
        }
        if (u == U) {
            ue[u] = e;
            uc[u] = 0;
            U++;
        }
        us[u * MMAX + uc[u]] = s;
        uc[u]++;
    }
    if (bal) {
        constexpr uint32_t WD_ = get_compile_time_arg_val(6), WR_ = get_compile_time_arg_val(7);
        uint32_t load[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint8_t* done = udone;   // S90: global (192 entries do not belong on the RISC stack)
        for (uint32_t u = 0; u < U; u++) done[u] = 0;
        for (uint32_t it = 0; it < U; it++) {
            uint32_t best = 0, bw = 0;
            for (uint32_t u = 0; u < U; u++) {   // heaviest not yet assigned (first appearance on ties)
                if (done[u]) continue;
                const uint32_t w = WD_ + WR_ * uc[u];
                if (w > bw) {
                    bw = w;
                    best = u;
                }
            }
            uint32_t c = 0;
            for (uint32_t q = 1; q < ncard; q++)
                if (load[q] < load[c]) c = q;
            load[c] += bw;
            done[best] = 1;
            uo[best] = c;
            for (uint32_t v = 0; v < U; v++) {   // S90: the other runs of the same expert go to the same card
                if (!done[v] && ue[v] == ue[best]) {
                    done[v] = 1;
                    uo[v] = c;
                    load[c] += WD_ + WR_ * uc[v];
                    it++;
                }
            }
        }
        uint32_t V = 0;   // keep this card's experts, in their first-appearance order
        for (uint32_t u = 0; u < U; u++) {
            if (uo[u] != erem) continue;
            ue[V] = ue[u];
            uc[V] = uc[u];
            for (uint32_t r = 0; r < uc[u]; r++) us[V * MMAX + r] = us[u * MMAX + r];
            V++;
        }
        U = V;
    }
    for (uint32_t u = 0; u < U; u++) own_e[ue[u]] = 1;
    vphase<P1, R1>(U, me);
    if constexpr (FUSED) {
        if constexpr (ROLE == 0) {
            for (uint32_t c : (const uint32_t[]){cb_w, cb_s, cb_g, cb_ctl}) cb_drain(c);
            for (uint32_t c : (const uint32_t[]){cb_w, cb_s, cb_g, cb_ctl}) cb_rewind(c);
        } else {
            cb_drain(cb_a);
            for (uint32_t c : (const uint32_t[]){cb_a, cb_out}) cb_rewind(c);
            noc_async_write_barrier();
            gbarrier<NC, ROWW>(me);   // every core's phase-1 rows (mid) written before any phase-2 activation build
        }
        vphase<P2, R2>(U, me);
    }
    if constexpr (PC != 0) {   // S51: the combine after the (last) down phase
        if constexpr (ROLE == 1) {
            noc_async_write_barrier();
            gbarrier<NC, ROWW>(me);   // every core's out rows written
            noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], get_semaphore(SEM_LOC)), 1);   // release this core's reader
            noc_async_atomic_barrier();
        }
        vcombine<PC, RC, M>(me, k0, k1, emod, erem, id);
    }
}
