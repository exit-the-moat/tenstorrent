// SPDX-License-Identifier: Apache-2.0
// bsfp4 ExpertMMVFSQ4 v2 data movement (Q4_DF2_MOE_OPT=1):
//   - O(NS) LUT dedup (~0.4 us vs 4.4 us) + high-R experts (e=256 R=8!) placed on base-job tail cores!
//   - bfp4_b cb_sel (16 x 512 B = 8 KB vs 32 KB -> 4x less L1 traffic).
//   - Core-0 NOC1 multicast of x (64 x 768 B = 48 KB -> ~2 us vs 13.3 us, race-free via SEM_X_ARR/REL).
//   - Pre-zeroed COMB cd/cw hidden inside NCRISC's 11 us idle wait before SEM_LOC!
//   - Unrolled non-volatile l1_copy32.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_ctl = 5, cb_ids = 6, cb_ids2 = 7, cb_sel = 8;
constexpr uint32_t cb_act_g0 = 9, cb_act_g1 = 10, cb_act_u0 = 11, cb_act_u1 = 18, cb_act_o = 22;
constexpr uint32_t cb_cd = 12, cb_cw = 13, cb_cy = 14, cb_cst = 15, cb_out = 16, cb_cys = 17;
constexpr uint32_t cb_ch = 19, cb_ci = 20, cb_cho = 21;

constexpr uint32_t SEM_ARR = 0, SEM_REL = 1, SEM_LOC = 2, SEM_X_ARR = 3, SEM_X_REL = 4;

#ifndef EMMV_K
#define EMMV_K 9
#endif
#ifndef EMMV_EMAX
#define EMMV_EMAX 257
#endif
#ifndef SEL_PAGE
#define SEL_PAGE 576
#endif

constexpr uint32_t UMAX = 96, MMAX = 8;
uint16_t ue[UMAX], ue_tmp[UMAX];
uint8_t uc[UMAX], uc_tmp[UMAX], us[UMAX * MMAX], us_tmp[UMAX * MMAX];
uint8_t e2u[260];
#ifdef EMMV_EP2
uint8_t slot_local[EMMV_K * MMAX];
#ifndef EMMV_EP_SHIFT
#define EMMV_EP_SHIFT 1u
#define EMMV_EP_MASK 1u
#define EMMV_SH_LOC 128u
#endif
#endif

template <uint32_t NCORE, uint32_t S_ARR = SEM_ARR, uint32_t S_REL = SEM_REL>
inline void gbarrier(uint32_t me) {
    const uint32_t cx = get_common_arg_val<uint32_t>(1), cy = get_common_arg_val<uint32_t>(2);
    const uint32_t xlo = get_common_arg_val<uint32_t>(3), ylo = get_common_arg_val<uint32_t>(4);
    const uint32_t xhi = get_common_arg_val<uint32_t>(5), yhi = get_common_arg_val<uint32_t>(6);
    if (me != 0) {
        noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(S_ARR)), 1);
        noc_async_atomic_barrier();
    } else {
        volatile tt_l1_ptr uint32_t* arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(S_ARR));
        noc_semaphore_wait(arr, NCORE - 1);
        noc_semaphore_set(arr, 0);
        volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(S_REL));
        noc_semaphore_set(rel, 1);
        const uint64_t mcast = (noc_index == 0)
            ? get_noc_multicast_addr(xlo, ylo, xhi, yhi, get_semaphore(S_REL))
            : get_noc_multicast_addr(xhi, yhi, xlo, ylo, get_semaphore(S_REL));
        noc_semaphore_set_multicast_loopback_src(get_semaphore(S_REL), mcast, NCORE);
        noc_async_write_barrier();
    }
    volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(S_REL));
    noc_semaphore_wait(rel, 1);
    noc_semaphore_set(rel, 0);
}

struct NcrState {
    uint32_t w0, issued, pd;
};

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
#ifdef USE_XMCAST
        // Core-0 reads x (64 tiles x 768 B) and multicasts LINKED to all 110 cores (1 path reserve!).
        const uint32_t cx = get_common_arg_val<uint32_t>(1), cy = get_common_arg_val<uint32_t>(2);
        const uint32_t xlo = get_common_arg_val<uint32_t>(3), ylo = get_common_arg_val<uint32_t>(4);
        const uint32_t xhi = get_common_arg_val<uint32_t>(5), yhi = get_common_arg_val<uint32_t>(6);
        ca.reserve_back(KT_FULL);
        const uint32_t dst = ca.get_write_ptr();
        constexpr uint32_t TBYTES = 512 + RBYTES;  // 768 B for M=8 (64B aligned, covers face0+face1 rows 0..7)
        if (me == 0) {
            for (uint32_t t = 0; t < KT_FULL; t++) {
                noc_async_read(aa.get_noc_addr(t), dst + t * 2048, TBYTES);
            }
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_X_ARR));
            noc_semaphore_wait(arr, NC - 1);
            noc_semaphore_set(arr, 0);
            const uint64_t mbase = (noc_index == 0)
                ? get_noc_multicast_addr(xlo, ylo, xhi, yhi, dst)
                : get_noc_multicast_addr(xhi, yhi, xlo, ylo, dst);
            for (uint32_t t = 0; t < KT_FULL; t++) {
                noc_async_write_multicast(dst + t * 2048, mbase + t * 2048, TBYTES, NC - 1, true /* linked */);
            }
            volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_X_REL));
            noc_semaphore_set(rel, 1);
            const uint64_t mrel = (noc_index == 0)
                ? get_noc_multicast_addr(xlo, ylo, xhi, yhi, get_semaphore(SEM_X_REL))
                : get_noc_multicast_addr(xhi, yhi, xlo, ylo, get_semaphore(SEM_X_REL));
            noc_semaphore_set_multicast_loopback_src(get_semaphore(SEM_X_REL), mrel, NC, false /* unlink on final sem */);
            noc_async_write_barrier();
        } else {
            noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(SEM_X_ARR)), 1);
            noc_async_atomic_barrier();
        }
        volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_X_REL));
        noc_semaphore_wait(rel, 1);
        noc_semaphore_set(rel, 0);
        if (nj > 0) ca.push_back(KT_FULL);
#else
        if (nj > 0) {
            ca.reserve_back(KT_FULL);
            const uint32_t dst = ca.get_write_ptr();
            constexpr uint32_t TBYTES = 512 + RBYTES;
            for (uint32_t ti = 0; ti < KT_FULL; ti++) {
                const uint32_t t = (ti + me) & (KT_FULL - 1);
                noc_async_read(aa.get_noc_addr(t), dst + t * 2048, TBYTES);
            }
            noc_async_read_barrier();
            ca.push_back(KT_FULL);
        }
#endif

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
    uint32_t* __restrict d = reinterpret_cast<uint32_t*>(dst_addr);
    const uint32_t* __restrict s = reinterpret_cast<const uint32_t*>(src_addr);
#pragma GCC unroll 8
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
        // Pre-zero BOTH double-buffered slots of cd & cw BEFORE SEM_LOC (hidden in NCRISC's ~11 us wait!)
        cd.reserve_back(2);
        cw.reserve_back(2);
        const uint32_t dp0 = cd.get_write_ptr(), wp0 = cw.get_write_ptr();
        for (uint32_t o = 0; o < 4096; o += 512) noc_async_read(zeros, dp0 + o, 512);
        for (uint32_t o = 0; o < 8192; o += 512) noc_async_read(zeros, wp0 + o, 512);
        noc_async_read_barrier();
#ifdef EMMV_TAIL_INJ
        ch.push_back(4);
        ci.push_back(4);
#endif
        uint32_t* wv = reinterpret_cast<uint32_t*>(tws);
        for (uint32_t k = 0; k < 16; k++) wv[k] = 0;
        {
            volatile tt_l1_ptr uint32_t* lc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_LOC));
            noc_semaphore_wait(lc, 1);
            noc_semaphore_set(lc, 0);
        }
        for (uint32_t t = 0; t < M; t++) {
            if (t >= 2) {
                cd.reserve_back(1);
                cw.reserve_back(1);
            }
            const uint32_t dp = (t < 2) ? (dp0 + t * 2048) : cd.get_write_ptr();
            const uint32_t wp = (t < 2) ? (wp0 + t * 4096) : cw.get_write_ptr();
            for (uint32_t k = 0; k < EMMV_K; k++) {
                const uint32_t s = EMMV_K * t + k;
#ifdef EMMV_EP2
                if (!slot_local[s]) {
                    wv[k] = 0;
                    continue;
                }
#endif
                const uint32_t r = s & 31;
                wv[k] = *reinterpret_cast<const uint32_t*>(ws + (s >> 5) * 4096 + (r >> 4) * 2048 + (r & 15) * 64);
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
#ifdef EMMV_EP2
    constexpr auto ep_a  = TensorAccessorArgs<sel_a.next_compile_time_args_offset()>();
#endif

    constexpr uint32_t NS = EMMV_K * M;
    constexpr uint32_t ID_BYTES = ((2 * NS + 63) / 64) * 64;
    constexpr uint32_t R1 = 8, RA = R1 + 7, R2 = RA + 5, RC = R2 + 7;
#ifdef EMMV_EP2
#ifdef EMMV_TAIL_INJ
    constexpr uint32_t REP = RC + 6;
#else
    constexpr uint32_t REP = RC + 3;
#endif
#endif

    const uint32_t me = get_arg_val<uint32_t>(0);

    CircularBuffer ci(ROLE == 0 ? cb_ids : cb_ids2);
    {
        const auto ids = TensorAccessor(i_a, get_common_arg_val<uint32_t>(0), ID_BYTES);
        ci.reserve_back(1);
        noc_async_read(ids.get_noc_addr(0, 0), ci.get_write_ptr(), ID_BYTES);
#ifdef EMMV_EP2
        const auto epc_t = TensorAccessor(ep_a, get_common_arg_val<uint32_t>(REP), 64);
        noc_async_read(epc_t.get_noc_addr(0), ci.get_write_ptr() + ID_BYTES, 64);
#endif
        if constexpr (ROLE == 0) {
            const auto sel = TensorAccessor(sel_a, get_common_arg_val<uint32_t>(7), SEL_PAGE);
            CircularBuffer csl(cb_sel);
            csl.reserve_back(16);
            const uint32_t sp = csl.get_write_ptr();
            for (uint32_t t = 0; t < 16; t++) {
                const uint32_t ti = (t + me) & 15;
                noc_async_read(sel.get_noc_addr(ti), sp + ti * SEL_PAGE, SEL_PAGE);
            }
            // Clear e2u LUT while NOC reads are in flight!
            uint32_t* ep = reinterpret_cast<uint32_t*>(e2u);
            for (uint32_t k = 0; k < 65; k++) ep[k] = 0xFFFFFFFFu;
            noc_async_read_barrier();
            csl.push_back(16);
        } else {
            uint32_t* ep = reinterpret_cast<uint32_t*>(e2u);
            for (uint32_t k = 0; k < 65; k++) ep[k] = 0xFFFFFFFFu;
            noc_async_read_barrier();
        }
    }

    // O(NS) LUT dedup + partition: R==1 first, 2..7 middle, R==8 (shared e=256) LAST on base-job tail cores!
    const uint16_t* id = reinterpret_cast<const uint16_t*>(ci.get_write_ptr());
    asm volatile("fence" ::: "memory");
#ifdef EMMV_EP2
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* epc = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ci.get_write_ptr() + ID_BYTES);
    const uint32_t ep_card = epc[0];
    const uint32_t ep_has_sh = epc[1];
#endif
    uint32_t U = 0;
#ifdef SORT_R
    for (uint32_t s = 0; s < NS; s++) {
        uint16_t e = id[s];
#ifdef EMMV_EP2
        if (e >= 256) {
            if (!ep_has_sh) { slot_local[s] = 0; continue; }
            e = EMMV_SH_LOC;
        } else {
            if ((e & EMMV_EP_MASK) != ep_card) { slot_local[s] = 0; continue; }
            e = e >> EMMV_EP_SHIFT;
        }
        slot_local[s] = 1;
#endif
        uint32_t u = e2u[e];
        if (u == 0xFFu) {
            u = U++;
            e2u[e] = static_cast<uint8_t>(u);
            ue_tmp[u] = e;
            uc_tmp[u] = 0;
        }
        us_tmp[u * MMAX + uc_tmp[u]] = static_cast<uint8_t>(s);
        uc_tmp[u]++;
    }
    uint32_t out_u = 0;
    for (uint32_t pass = 0; pass < 3; pass++) {
        for (uint32_t u = 0; u < U; u++) {
            const uint32_t c = uc_tmp[u];
            const bool match = (pass == 0) ? (c == 1) : ((pass == 1) ? (c > 1 && c < M) : (c >= M));
            if (match) {
                ue[out_u] = ue_tmp[u];
                uc[out_u] = static_cast<uint8_t>(c);
                for (uint32_t r = 0; r < c; r++) us[out_u * MMAX + r] = us_tmp[u * MMAX + r];
                out_u++;
            }
        }
    }
#else
    for (uint32_t s = 0; s < NS; s++) {
        uint16_t e = id[s];
#ifdef EMMV_EP2
        if (e >= 256) {
            if (!ep_has_sh) { slot_local[s] = 0; continue; }
            e = EMMV_SH_LOC;
        } else {
            if ((e & EMMV_EP_MASK) != ep_card) { slot_local[s] = 0; continue; }
            e = e >> EMMV_EP_SHIFT;
        }
        slot_local[s] = 1;
#endif
        uint32_t u = e2u[e];
        if (u == 0xFFu) {
            u = U++;
            e2u[e] = static_cast<uint8_t>(u);
            ue[u] = e;
            uc[u] = 0;
        }
        us[u * MMAX + uc[u]] = static_cast<uint8_t>(s);
        uc[u]++;
    }
#endif

    if constexpr (ROLE == 0) {
        NcrState st{CircularBuffer(cb_w).get_write_ptr(), 0, 0};
        fs_phase_rd<P1, R1, true>(U, me, st);
        fs_phase_rd<P2, R2, false>(U, me, st);
        fs_combine<PC, RC, M>(me);
    } else {
        fs_phase_wr<P1, R1, true>(U, me);
        gbarrier<NC>(me);
        fs_act_brisc<PA, RA>(me);
        gbarrier<NC>(me);
        fs_phase_wr<P2, R2, false>(U, me);
        gbarrier<NC>(me);
        noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], get_semaphore(SEM_LOC)), 1);
        noc_async_atomic_barrier();
        fs_combine<PC, RC, M>(me);
    }
}
