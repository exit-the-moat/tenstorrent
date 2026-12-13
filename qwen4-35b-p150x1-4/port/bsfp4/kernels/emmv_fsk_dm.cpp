// SPDX-License-Identifier: Apache-2.0
// bsfp4 ExpertMMVFSQ4 data movement (Q4_DF2_MOE_FS=1):
//   110-core K-split P1 (KT=32, U*64 jobs) + zero-bubble continuous NCRISC P1->P2->COMB DRAM streaming
//   + BRISC-only 48-core sum+SwiGLU ACT + 64-core overlapped Combine + optional fused 4-stream HC Inject.
// Supports M<=8, K=8 or K=9 (+shared e=256 read ONCE), A in L1 or DRAM, tail_inj on/off.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifdef BS_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define BZ(n) DeviceZoneScopedN(n)
#else
#define BZ(n)
#endif

constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_ctl = 5, cb_ids = 6, cb_ids2 = 7, cb_sel = 8;
constexpr uint32_t cb_act_g0 = 9, cb_act_g1 = 10, cb_act_u0 = 11, cb_act_u1 = 18, cb_act_o = 22;
constexpr uint32_t cb_cd = 12, cb_cw = 13, cb_cy = 14, cb_cst = 15, cb_out = 16, cb_cys = 17;
constexpr uint32_t cb_ch = 19, cb_ci = 20, cb_cho = 21;

constexpr uint32_t SEM_ARR = 0, SEM_REL = 1, SEM_LOC = 2;

#ifndef EMMV_K
#define EMMV_K 9
#endif
#ifndef EMMV_EMAX
#define EMMV_EMAX 257
#endif

constexpr uint32_t UMAX = 96, MMAX = 8;
uint16_t ue[UMAX];
uint8_t uc[UMAX], us[UMAX * MMAX];

template <uint32_t NCORE>
inline void gbarrier(uint32_t me) {
    const uint32_t cx = get_common_arg_val<uint32_t>(1), cy = get_common_arg_val<uint32_t>(2);
    const uint32_t xlo = get_common_arg_val<uint32_t>(3), ylo = get_common_arg_val<uint32_t>(4);
    const uint32_t xhi = get_common_arg_val<uint32_t>(5), yhi = get_common_arg_val<uint32_t>(6);
    if (me != 0) {
        noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(SEM_ARR)), 1);
        noc_async_atomic_barrier();
    } else {
        volatile tt_l1_ptr uint32_t* arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ARR));
        noc_semaphore_wait(arr, NCORE - 1);
        noc_semaphore_set(arr, 0);
        volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REL));
        noc_semaphore_set(rel, 1);
        const uint64_t mcast = (noc_index == 0)
            ? get_noc_multicast_addr(xlo, ylo, xhi, yhi, get_semaphore(SEM_REL))
            : get_noc_multicast_addr(xhi, yhi, xlo, ylo, get_semaphore(SEM_REL));
        noc_semaphore_set_multicast_loopback_src(get_semaphore(SEM_REL), mcast, NCORE);
        noc_async_write_barrier();
    }
    volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REL));
    noc_semaphore_wait(rel, 1);
    noc_semaphore_set(rel, 0);
}

struct NcrState {
    uint32_t w0, issued, pd;
};

// Phase 1 (IS_GU=true): K-split by 2 -> KT_JOB=KT_FULL/2 (32), NT=32, NJ_EX=64 (j -> u=j/64, nt=(j%64)>>1, kh=j&1)
// Phase 2 (IS_GU=false): KT_JOB=KT_FULL (16), NT=64, NJ_EX=64
template <uint32_t P, uint32_t RP, bool IS_GU>
inline void fs_phase_rd(uint32_t U, uint32_t me, NcrState& st) {
    constexpr uint32_t D       = get_compile_time_arg_val(2);
    constexpr uint32_t RB      = get_compile_time_arg_val(3);
    constexpr uint32_t BT      = get_compile_time_arg_val(4);
    constexpr uint32_t NC      = get_compile_time_arg_val(5);

    constexpr uint32_t KT_FULL = get_compile_time_arg_val(P + 0);
    constexpr uint32_t NT      = get_compile_time_arg_val(P + 1);
    constexpr uint32_t SPG     = get_compile_time_arg_val(P + 2);
    constexpr uint32_t GOFF    = get_compile_time_arg_val(P + 3);
    constexpr uint32_t KS      = IS_GU ? 2u : 1u;
    constexpr uint32_t KT_JOB  = KT_FULL / KS;
    constexpr uint32_t NJ_EX   = NT * KS;
    constexpr uint32_t NSO     = KT_JOB / 16;
    constexpr uint32_t NB_FULL = KT_FULL / BT;
    constexpr uint32_t NB      = KT_JOB / BT;

    constexpr auto c_a = TensorAccessorArgs<P + 4>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();

    const uint32_t total_jobs = U * NJ_EX;
    const uint32_t base = total_jobs / NC;
    const uint32_t rem  = total_jobs % NC;
    const uint32_t jb = me * base + (me < rem ? me : rem);
    const uint32_t nj = base + (me < rem ? 1 : 0);

    CircularBuffer cct(cb_ctl);
    cct.reserve_back(1);
    volatile tt_l1_ptr uint32_t* ctl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cct.get_write_ptr());
    ctl[0] = nj;
    for (uint32_t ji = 0; ji < nj; ji++) {
        const uint32_t j = jb + ji;
        const uint32_t u = j / NJ_EX;
        if constexpr (IS_GU) {
            ctl[1 + ji] = (j & 1u);
        } else {
            const uint32_t f_first = (ji == 0 || (j - 1) / NJ_EX != u) ? 1u : 0u;
            const uint32_t f_last  = (ji + 1 == nj || (j + 1) / NJ_EX != u) ? 2u : 0u;
            ctl[1 + ji] = f_first | f_last;
        }
    }
    asm volatile("fence" ::: "memory");
    cct.push_back(1);

    const auto cc = TensorAccessor(c_a, get_common_arg_val<uint32_t>(RP), BT * 512);
    const auto ss = TensorAccessor(s_a, get_common_arg_val<uint32_t>(RP + 1), SPG);
    CircularBuffer cw(cb_w), cs(cb_s), cg(cb_g);
    constexpr uint32_t SA_TRID = D + 1;

    auto issue_sa = [&](uint32_t j) {
        const uint32_t u = j / NJ_EX;
        const uint32_t remj = j % NJ_EX;
        const uint32_t nt = IS_GU ? (remj >> 1) : remj;
        const uint32_t kh = IS_GU ? (remj & 1u) : 0u;
        const uint32_t e = ue[u];
        const uint64_t sa = ss.get_noc_addr(e * NT + nt);
        cs.reserve_back(NSO);
        cg.reserve_back(1);
        noc_async_read_set_trid(SA_TRID);
        noc_async_read(sa + kh * (NSO * 1024), cs.get_write_ptr(), NSO * 1024);
        noc_async_read(sa + GOFF, cg.get_write_ptr(), 128);
    };

    bool sa_pending = false;
    if (nj > 0) {
        issue_sa(jb);
        sa_pending = true;
    }

    for (uint32_t ji = 0; ji < nj; ji++) {
        const uint32_t j = jb + ji;
        const uint32_t u = j / NJ_EX;
        const uint32_t remj = j % NJ_EX;
        const uint32_t nt = IS_GU ? (remj >> 1) : remj;
        const uint32_t kh = IS_GU ? (remj & 1u) : 0u;
        const uint32_t e = ue[u];
        const uint32_t page0 = (e * NT + nt) * NB_FULL + kh * NB;
        for (uint32_t i = 0; i < NB; i++) {
            if (st.issued - st.pd >= D) {
                noc_async_read_barrier_with_trid(1 + st.pd % D);
                cw.push_back(BT);
                st.pd++;
            }
            cw.reserve_back(BT * (st.issued - st.pd + 1));
            noc_async_read_set_trid(1 + st.issued % D);
            noc_async_read(cc.get_noc_addr(page0 + i), st.w0 + (st.issued % RB) * BT * 512, BT * 512);
            st.issued++;
            if (i == 0 && sa_pending) {
                noc_async_read_barrier_with_trid(SA_TRID);
                cg.push_back(1);
                cs.push_back(NSO);
                sa_pending = false;
                if (ji + 1 < nj) {
                    issue_sa(jb + ji + 1);
                    sa_pending = true;
                }
            }
        }
    }
    if (sa_pending) {
        noc_async_read_barrier_with_trid(SA_TRID);
        cg.push_back(1);
        cs.push_back(NSO);
    }
    if constexpr (!IS_GU) {
        for (; st.pd < st.issued; st.pd++) {
            noc_async_read_barrier_with_trid(1 + st.pd % D);
            cw.push_back(BT);
        }
        noc_async_read_set_trid(0);
    }
}

template <uint32_t P, uint32_t RP, bool IS_GU>
inline void fs_phase_wr(uint32_t U, uint32_t me) {
    constexpr uint32_t M       = get_compile_time_arg_val(1);
    constexpr uint32_t NC      = get_compile_time_arg_val(5);
    constexpr uint32_t KT_FULL = get_compile_time_arg_val(P + 0);
    constexpr uint32_t NT      = get_compile_time_arg_val(P + 1);
    constexpr uint32_t KS      = IS_GU ? 2u : 1u;
    constexpr uint32_t NJ_EX   = NT * KS;
    constexpr uint32_t RBYTES  = ((M * 32 + 63) / 64) * 64;

    constexpr auto c_a  = TensorAccessorArgs<P + 4>();
    constexpr auto s_a  = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto a_a  = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto o0_a = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    constexpr auto o1_a = TensorAccessorArgs<o0_a.next_compile_time_args_offset()>();
    constexpr auto o2_a = TensorAccessorArgs<o1_a.next_compile_time_args_offset()>();
    constexpr auto o3_a = TensorAccessorArgs<o2_a.next_compile_time_args_offset()>();

    const uint32_t total_jobs = U * NJ_EX;
    const uint32_t base = total_jobs / NC;
    const uint32_t rem  = total_jobs % NC;
    const uint32_t jb = me * base + (me < rem ? me : rem);
    const uint32_t nj = base + (me < rem ? 1 : 0);

    const auto aa = TensorAccessor(a_a, get_common_arg_val<uint32_t>(RP + 2), 2048);
    const auto o0 = TensorAccessor(o0_a, get_common_arg_val<uint32_t>(RP + 3), 2048);
    const auto o1 = TensorAccessor(o1_a, get_common_arg_val<uint32_t>(RP + 4), 2048);
    const auto o2 = TensorAccessor(o2_a, get_common_arg_val<uint32_t>(RP + 5), 2048);
    const auto o3 = TensorAccessor(o3_a, get_common_arg_val<uint32_t>(RP + 6), 2048);
    CircularBuffer ca(cb_a), co(cb_out);

    if constexpr (IS_GU) {
        if (nj > 0) {
            ca.reserve_back(KT_FULL);
            const uint32_t dst = ca.get_write_ptr();
            for (uint32_t ti = 0; ti < KT_FULL; ti++) {
                const uint32_t t = (ti + me) & (KT_FULL - 1);
                const uint64_t src = aa.get_noc_addr(t);
                noc_async_read(src, dst + t * 2048, RBYTES);
                noc_async_read(src + 512, dst + t * 2048 + 512, RBYTES);
            }
            noc_async_read_barrier();
            ca.push_back(KT_FULL);
        }
        for (uint32_t ji = 0; ji < nj; ji++) {
            const uint32_t j = jb + ji;
            const uint32_t u = j / NJ_EX, remj = j % NJ_EX, nt = remj >> 1, kh = remj & 1u, R = uc[u];
            const bool is_up = (nt >= NT / 2);
            const uint32_t col = is_up ? (nt - NT / 2) : nt;
            co.wait_front(1);
            const uint32_t yp = co.get_read_ptr();
            for (uint32_t r = 0; r < R; r++) {
                const uint32_t s = us[u * MMAX + r];
                const uint32_t tok = s / EMMV_K;
                const uint32_t soff = tok * 32;
                const uint32_t doff = ((s & 31) >> 4) * 1024 + (s & 15) * 32;
                const uint32_t tile_id = (s >> 5) * (NT / 2) + col;
                const uint64_t dbase = is_up ? (kh ? o3.get_noc_addr(tile_id) : o2.get_noc_addr(tile_id))
                                             : (kh ? o1.get_noc_addr(tile_id) : o0.get_noc_addr(tile_id));
                noc_async_write(yp + soff, dbase + doff, 32);
                noc_async_write(yp + 512 + soff, dbase + doff + 512, 32);
            }
            noc_async_writes_flushed();
            co.pop_front(1);
        }
        noc_async_write_barrier();
    } else {
        for (uint32_t ji = 0; ji < nj; ji++) {
            const uint32_t j = jb + ji;
            const uint32_t u = j / NJ_EX, nt = j % NJ_EX, R = uc[u];
            if (ji == 0 || (j - 1) / NJ_EX != u) {
                ca.reserve_back(KT_FULL);
                const uint32_t dst = ca.get_write_ptr();
                for (uint32_t ti = 0; ti < KT_FULL; ti++) {
                    const uint32_t t = (ti + me) & (KT_FULL - 1);
                    for (uint32_t r = 0; r < R; r++) {
                        const uint32_t s = us[u * MMAX + r];
                        const uint32_t soff = ((s & 31) >> 4) * 1024 + (s & 15) * 32;
                        const uint64_t src = aa.get_noc_addr((s >> 5) * KT_FULL + t) + soff;
                        noc_async_read(src, dst + t * 2048 + r * 32, 32);
                        noc_async_read(src + 512, dst + t * 2048 + 512 + r * 32, 32);
                    }
                }
                noc_async_read_barrier();
                ca.push_back(KT_FULL);
            }
            co.wait_front(1);
            const uint32_t yp = co.get_read_ptr();
            for (uint32_t r = 0; r < R; r++) {
                const uint32_t s = us[u * MMAX + r];
                const uint32_t doff = ((s & 31) >> 4) * 1024 + (s & 15) * 32;
                const uint64_t dbase = o0.get_noc_addr((s >> 5) * NT + nt) + doff;
                noc_async_write(yp + r * 32, dbase, 32);
                noc_async_write(yp + 512 + r * 32, dbase + 512, 32);
            }
            noc_async_writes_flushed();
            co.pop_front(1);
        }
        noc_async_write_barrier();
    }
}

template <uint32_t PA, uint32_t RA>
inline void fs_act_brisc(uint32_t me) {
    constexpr uint32_t NMID = get_compile_time_arg_val(PA);
    constexpr auto mg0_a = TensorAccessorArgs<PA + 1>();
    constexpr auto mg1_a = TensorAccessorArgs<mg0_a.next_compile_time_args_offset()>();
    constexpr auto mu0_a = TensorAccessorArgs<mg1_a.next_compile_time_args_offset()>();
    constexpr auto mu1_a = TensorAccessorArgs<mu0_a.next_compile_time_args_offset()>();
    constexpr auto mo_a  = TensorAccessorArgs<mu1_a.next_compile_time_args_offset()>();
    if (me >= NMID) return;
    const auto mg0 = TensorAccessor(mg0_a, get_common_arg_val<uint32_t>(RA + 0), 2048);
    const auto mg1 = TensorAccessor(mg1_a, get_common_arg_val<uint32_t>(RA + 1), 2048);
    const auto mu0 = TensorAccessor(mu0_a, get_common_arg_val<uint32_t>(RA + 2), 2048);
    const auto mu1 = TensorAccessor(mu1_a, get_common_arg_val<uint32_t>(RA + 3), 2048);
    const auto mo  = TensorAccessor(mo_a,  get_common_arg_val<uint32_t>(RA + 4), 2048);
    CircularBuffer cg0(cb_act_g0), cg1(cb_act_g1), cu0(cb_act_u0), cu1(cb_act_u1), co(cb_act_o);
    cg0.reserve_back(1); cg1.reserve_back(1); cu0.reserve_back(1); cu1.reserve_back(1);
    noc_async_read(mg0.get_noc_addr(me), cg0.get_write_ptr(), 2048);
    noc_async_read(mg1.get_noc_addr(me), cg1.get_write_ptr(), 2048);
    noc_async_read(mu0.get_noc_addr(me), cu0.get_write_ptr(), 2048);
    noc_async_read(mu1.get_noc_addr(me), cu1.get_write_ptr(), 2048);
    noc_async_read_barrier();
    cg0.push_back(1); cg1.push_back(1); cu0.push_back(1); cu1.push_back(1);
    co.wait_front(1);
    noc_async_write(co.get_read_ptr(), mo.get_noc_addr(me), 2048);
    noc_async_write_barrier();
    co.pop_front(1);
}

inline void l1_copy32(uint32_t dst_addr, uint32_t src_addr) {
    volatile uint32_t* d = reinterpret_cast<volatile uint32_t*>(dst_addr);
    const volatile uint32_t* s = reinterpret_cast<const volatile uint32_t*>(src_addr);
    for (uint32_t i = 0; i < 8; i++) d[i] = s[i];
}

template <uint32_t PC, uint32_t RC, uint32_t M>
inline void fs_combine(uint32_t me) {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t HT   = get_compile_time_arg_val(PC);
    constexpr auto d_a = TensorAccessorArgs<PC + 1>();
    constexpr auto w_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto y_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
#ifdef EMMV_TAIL_INJ
    constexpr auto h_a  = TensorAccessorArgs<y_a.next_compile_time_args_offset()>();
    constexpr auto ij_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto ho_a = TensorAccessorArgs<ij_a.next_compile_time_args_offset()>();
#endif
    if (me >= HT) return;
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    if constexpr (ROLE == 0) {
        const auto dd = TensorAccessor(d_a, get_common_arg_val<uint32_t>(RC), 2048);
        const auto ww = TensorAccessor(w_a, get_common_arg_val<uint32_t>(RC + 1), 4096);
        CircularBuffer cd(cb_cd), cw(cb_cw), cst(cb_cst);
        constexpr uint32_t NWT = (EMMV_K * M + 31) / 32;
        cst.reserve_back(1);
        const uint32_t ws = cst.get_write_ptr(), tws = ws + NWT * 4096;
        for (uint32_t q = 0; q < NWT; q++) noc_async_read(ww.get_noc_addr(q, 0), ws + q * 4096, 4096);
#ifdef EMMV_TAIL_INJ
        const auto hh = TensorAccessor(h_a, get_common_arg_val<uint32_t>(RC + 3), 2048);
        const auto ii = TensorAccessor(ij_a, get_common_arg_val<uint32_t>(RC + 4), 2048);
        CircularBuffer ch(cb_ch), ci(cb_ci);
        ch.reserve_back(4);
        ci.reserve_back(4);
        const uint32_t hp = ch.get_write_ptr(), ip = ci.get_write_ptr();
        for (uint32_t s = 0; s < 4; s++) {
            noc_async_read(hh.get_noc_addr(s * HT + me), hp + s * 2048, 2048);
            noc_async_read(ii.get_noc_addr(s * HT + me), ip + s * 2048, 2048);
        }
#endif
        noc_async_read_barrier();
#ifdef EMMV_TAIL_INJ
        ch.push_back(4);
        ci.push_back(4);
#endif
        volatile tt_l1_ptr uint32_t* wv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tws);
        {
            volatile tt_l1_ptr uint32_t* lc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_LOC));
            noc_semaphore_wait(lc, 1);
            noc_semaphore_set(lc, 0);
        }
        uint32_t zdone = 0;
        for (uint32_t t = 0; t < M; t++) {
            cd.reserve_back(1);
            cw.reserve_back(1);
            const uint32_t dp = cd.get_write_ptr(), wp = cw.get_write_ptr();
            if (zdone < 2) {
                for (uint32_t o = 0; o < 2048; o += 512) noc_async_read(zeros, dp + o, 512);
                for (uint32_t o = 0; o < 4096; o += 512) noc_async_read(zeros, wp + o, 512);
                zdone++;
                noc_async_read_barrier();
            }
            for (uint32_t k = 0; k < 16; k++) wv[k] = 0;
            for (uint32_t k = 0; k < EMMV_K; k++) {
                const uint32_t s = EMMV_K * t + k;
                const uint32_t r = s & 31;
                wv[k] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ws + (s >> 5) * 4096 + (r >> 4) * 2048 + (r & 15) * 64);
                const uint64_t src = dd.get_noc_addr((s >> 5) * HT + me) + ((s & 31) >> 4) * 1024 + (s & 15) * 32;
                noc_async_read(src, dp + k * 32, 32);
                noc_async_read(src + 512, dp + 512 + k * 32, 32);
            }
            l1_copy32(wp, tws);
            if constexpr (EMMV_K > 8) l1_copy32(wp + 32, tws + 32);
            asm volatile("fence" ::: "memory");
            noc_async_read_barrier();
            cd.push_back(1);
            cw.push_back(1);
        }
    } else {
        const auto yy = TensorAccessor(y_a, get_common_arg_val<uint32_t>(RC + 2), 2048);
        CircularBuffer cy(cb_cy), cys(cb_cys);
        cys.reserve_back(1);
        const uint32_t ys = cys.get_write_ptr();
        for (uint32_t o = 0; o < 2048; o += 512) noc_async_read(zeros, ys + o, 512);
        noc_async_read_barrier();
        for (uint32_t t = 0; t < M; t++) {
            cy.wait_front(1);
            const uint32_t yp = cy.get_read_ptr();
            const uint32_t yo = t * 32;
            l1_copy32(ys + yo, yp);
            l1_copy32(ys + 512 + yo, yp + 512);
            cy.pop_front(1);
        }
        asm volatile("fence" ::: "memory");
#ifdef EMMV_TAIL_INJ
        cys.push_back(1);
        {
            const auto ho = TensorAccessor(ho_a, get_common_arg_val<uint32_t>(RC + 5), 2048);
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
    constexpr uint32_t M    = get_compile_time_arg_val(1);
    constexpr uint32_t NC   = get_compile_time_arg_val(5);
    constexpr uint32_t P1   = get_compile_time_arg_val(6);
    constexpr uint32_t PA   = get_compile_time_arg_val(7);
    constexpr uint32_t P2   = get_compile_time_arg_val(8);
    constexpr uint32_t PC   = get_compile_time_arg_val(9);

    constexpr auto i_a   = TensorAccessorArgs<10>();
    constexpr auto sel_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();

    constexpr uint32_t NS = EMMV_K * M;
    constexpr uint32_t ID_BYTES = ((2 * NS + 63) / 64) * 64;
    constexpr uint32_t R1 = 8, RA = R1 + 7, R2 = RA + 5, RC = R2 + 7;

    const uint32_t me = get_arg_val<uint32_t>(0);

    CircularBuffer ci(ROLE == 0 ? cb_ids : cb_ids2);
    {
        const auto ids = TensorAccessor(i_a, get_common_arg_val<uint32_t>(0), ID_BYTES);
        ci.reserve_back(1);
        noc_async_read(ids.get_noc_addr(0, 0), ci.get_write_ptr(), ID_BYTES);
        if constexpr (ROLE == 0) {
            const auto sel = TensorAccessor(sel_a, get_common_arg_val<uint32_t>(7), 2048);
            CircularBuffer csl(cb_sel);
            csl.reserve_back(16);
            const uint32_t sp = csl.get_write_ptr();
            for (uint32_t t = 0; t < 16; t++) {
                const uint32_t ti = (t + me) & 15;
                noc_async_read(sel.get_noc_addr(ti), sp + ti * 2048, 2048);
            }
            noc_async_read_barrier();
            csl.push_back(16);
        } else {
            noc_async_read_barrier();
        }
    }

    volatile tt_l1_ptr uint16_t* id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ci.get_write_ptr());
    uint32_t U = 0;
    for (uint32_t s = 0; s < NS; s++) {
        const uint16_t e = id[s];
        uint32_t u = U;
        for (uint32_t v = 0; v < U; v++) {
            if (ue[v] == e) { u = v; break; }
        }
        if (u == U) {
            ue[u] = e;
            uc[u] = 0;
            U++;
        }
        us[u * MMAX + uc[u]] = static_cast<uint8_t>(s);
        uc[u]++;
    }

    if constexpr (ROLE == 0) {
        NcrState st{CircularBuffer(cb_w).get_write_ptr(), 0, 0};
        {BZ("P1"); fs_phase_rd<P1, R1, true>(U, me, st);}
        {BZ("P2"); fs_phase_rd<P2, R2, false>(U, me, st);}
        {BZ("COMB"); fs_combine<PC, RC, M>(me);}
    } else {
        {BZ("P1"); fs_phase_wr<P1, R1, true>(U, me);}
        {BZ("B1"); gbarrier<NC>(me);}
        {BZ("ACT"); fs_act_brisc<PA, RA>(me);}
        {BZ("B1B"); gbarrier<NC>(me);}
        {BZ("P2"); fs_phase_wr<P2, R2, false>(U, me);}
        {BZ("B2"); gbarrier<NC>(me);}
        noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], get_semaphore(SEM_LOC)), 1);
        noc_async_atomic_barrier();
        {BZ("COMB"); fs_combine<PC, RC, M>(me);}
    }
}
