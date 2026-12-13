// SPDX-License-Identifier: Apache-2.0
// bsfp4 ExpertMM4 data movement (Inkling-2-Mini NVFP4 experts kept as 4-bit codes + E4M3 block scales), one source
// for both RISCs (ROLE 0 = reader, ROLE 1 = writer). out[j, n] = A_j @ W[ids[j]][:, n-tile] for the jobs
// (job = j * NT + n) j0 .. j0 + nj of this core.
//  codes : per (expert, N tile) KT tiles of 512 B (E2M1 codes in the Bfp4 mantissa layout, no exponent section: the
//          compute forces the shared exponent), BT tiles per DRAM page. Blocks of BT tiles alternate between the RISCs
//          (ROLE 0 even -> cb_w, ROLE 1 odd -> cb_w2), one NOC read per block, D blocks in flight per RISC.
//  scales: per (expert, N tile) one page: FP8 scale tile image (32 groups x 32 n per 16 K tiles) + g (bf16 hi | lo << 16)
//          at byte GOFF. ROLE 0 prefetches it one job ahead and builds the job's g tile (slot 0 g_hi, slot 1 g_lo).
//  A     : ROLE 0 builds the group-split activation tiles (K tile t, u = t % 16: x[32t:32t+16] in row 2u cols 0-15,
//          x[32t+16:32t+32] in row 2u+1 cols 16-31, rest zero) from row 0 of A's tiles: once (SHARED, gate_up) or per
//          slot (down; cb_a double-buffered).
//  ROLE 1 writes the job outputs at the end.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#ifdef BS_DBG
#include "api/debug/dprint.h"
#endif
constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_w2 = 4, cb_ids = 6, cb_ids2 = 7, cb_stg = 8, cb_gst = 9, cb_out = 16;

#ifdef BS_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define BZ(n) DeviceZoneScopedN(n)
#else
#define BZ(n)
#endif
#ifndef IN0_SKIPZ
#define IN0_SKIPZ false   // emm4x phase 2 (mk_emm4x.py): the first build reuses phase 1's zeros (BS_REUSEZ)
#define IN0_FIRST_DONE
#endif
template <uint32_t KT, uint32_t KTA, uint32_t A_L1, typename Acc>
inline void build_in0(const Acc& a, uint32_t page0, uint32_t dst, uint32_t stg, bool zero = true, uint32_t tb = 0, uint32_t te = KTA) {
#ifdef BS_BDELAY
    for (volatile uint32_t d = 0; d < BS_BDELAY; d = d + 1) {
    }
#endif
    // all reads of the build under their own transaction id, waited for by that id
    constexpr uint32_t TRID_A = 13;
    noc_async_read_set_trid(TRID_A);
    // zero the KT tiles with few NOC commands: tile 0 from MEM_ZEROS, then doubling local copies
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
#ifdef BS_ZWR
    // bsfp4 S24 BS_ZWR: the zero fill by local NOC writes (own counters): with BS_Q0DEEP the job's code reads are in flight
    // here, and a read barrier would wait for them
    if (zero) {
        for (uint32_t z = 0; z < 2048; z += 512) noc_async_write(MEM_ZEROS_BASE, get_noc_addr(dst + z), 512);
        noc_async_write_barrier();
    }
#else
    if (zero)
        for (uint32_t z = 0; z < 2048; z += 512) noc_async_read(zeros, dst + z, 512);
#endif
    if constexpr (!A_L1) {
        // A in DRAM: 64-byte aligned chunks (rows 0-1 of faces 0 and 1) into the staging buffer
        for (uint32_t t = 0; t < KTA; t++) {
            noc_async_read(a.get_noc_addr(page0 + t, 0), stg + t * 128, 64);
            noc_async_read(a.get_noc_addr(page0 + t, 512), stg + t * 128 + 64, 64);
        }
    }
#ifdef BS_ZWR
    if constexpr (!A_L1) {BZ("Ist"); noc_async_read_barrier();}
#else
    {BZ("Ist"); noc_async_read_barrier();}
#endif
#ifdef BS_PLAINZERO
    for (uint32_t t = 1; t < KT; t++)
        for (uint32_t z = 0; z < 2048; z += 512) noc_async_read(zeros, dst + t * 2048 + z, 512);
    noc_async_read_barrier();
    for (uint32_t done = KT; done < KT;) {
#else
    for (uint32_t done = zero ? 1 : KT; done < KT;) {
#endif
        const uint32_t n = done < KT - done ? done : KT - done;
#ifdef BS_ZWR
        noc_async_write(dst, get_noc_addr(dst + done * 2048), n * 2048);
        noc_async_write_barrier();
#else
        noc_async_read(get_noc_addr(dst), dst + done * 2048, n * 2048);
        noc_async_read_barrier();
#endif
        done += n;
    }
    { BZ("Izd"); }
    for (uint32_t t = tb; t < te; t++) {  // K tiles >= KTA (padding beyond A's width) stay zero
        const uint32_t u = t % 16, ra = 2 * u, rb = 2 * u + 1;
        const uint32_t da = dst + t * 2048 + ((ra >> 4) * 2 + 0) * 512 + (ra & 15) * 32;
        const uint32_t db = dst + t * 2048 + ((rb >> 4) * 2 + 1) * 512 + (rb & 15) * 32;
        if constexpr (A_L1) {  // L1 -> L1 needs only 16-byte alignment: the two row-0 halves straight from A
            noc_async_read(a.get_noc_addr(page0 + t, 0), da, 32);
            noc_async_read(a.get_noc_addr(page0 + t, 512), db, 32);
        } else {
            noc_async_read(get_noc_addr(stg + t * 128), da, 32);
            noc_async_read(get_noc_addr(stg + t * 128 + 64), db, 32);
        }
    }
    noc_async_read_barrier();
}

// fused capped SwiGLU (ACTP): job jj of a slot = gate tile jj/2 (even) or up tile NT/2 + jj/2 (odd)
#define NTOF(job) (ACTP ? ((((job) % NT) & 1) ? NT / 2 + ((job) % NT) / 2 : ((job) % NT) / 2) : ((job) % NT))

constexpr uint32_t SEM_ARR = 0, SEM_REL = 1, SEM_ROW = 2, SEM_LREL = 3;

#include "tailp_dm.hpp"

#ifdef BS_REUSEZ
constexpr bool REUSEZ = true;
#else
constexpr bool REUSEZ = false;
#endif
#if defined(BS_IN0SPLIT) && defined(BS_REUSEZ) && defined(BS_SLOTSYNC)
constexpr bool IN0SPLIT = true;
#else
constexpr bool IN0SPLIT = false;
#endif
#ifdef BS_SLIMRT
constexpr uint32_t SS_SEM0 = 2, SS_SCR = 12, SS_IN0_FL = 13, SS_IN0_SCR = 14;   // slots 0..9 -> semaphores 2..11 (SEM_ROW/SEM_LREL unused in SLOTSYNC)
#elif defined(BS_SS9)
constexpr uint32_t SS_SEM0 = 4, SS_SCR = 13, SS_IN0_FL = 14, SS_IN0_SCR = 15;
#else
constexpr uint32_t SS_SEM0 = 4, SS_SCR = 12, SS_IN0_FL = 13, SS_IN0_SCR = 14;
#endif
constexpr uint32_t cb_zr = 28, cb_zs = 29, SEMK0 = 4;   // bsfp4 S31 K-split (no SLOTSYNC)   // BS_SLOTSYNC: per-slot pair counters (coordinator), poll scratch

#ifdef BS_Q0DEEP
constexpr bool Q0DEEP = true;
#else
constexpr bool Q0DEEP = false;
#endif
template <uint32_t CT0, uint32_t RT0, uint32_t ACTP, uint32_t WAITREL>
inline void emm4_phase() {
    bool released = false;
    bool first_build = true;
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    //
    constexpr uint32_t KT = get_compile_time_arg_val(CT0 + 1);
    constexpr uint32_t NT = get_compile_time_arg_val(CT0 + 2);
    constexpr uint32_t NSLOT = get_compile_time_arg_val(CT0 + 3);
    constexpr uint32_t SHARED = get_compile_time_arg_val(CT0 + 4);
    constexpr uint32_t D = get_compile_time_arg_val(CT0 + 5);
    constexpr uint32_t RB = get_compile_time_arg_val(CT0 + 6);
    constexpr uint32_t BT = get_compile_time_arg_val(CT0 + 7);
    constexpr uint32_t SPG = get_compile_time_arg_val(CT0 + 8);
    constexpr uint32_t GOFF = get_compile_time_arg_val(CT0 + 9);
    constexpr uint32_t A_L1 = get_compile_time_arg_val(CT0 + 10);
    constexpr uint32_t KTA = get_compile_time_arg_val(CT0 + 11);  // A tiles per slot (<= KT)
    constexpr uint32_t NSO = (KT + 15) / 16;
    constexpr uint32_t NB = KT / BT;
    constexpr auto c_a = TensorAccessorArgs<CT0 + 12>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto a_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
#ifdef BS_SLIMRT
    const uint32_t c_addr = get_common_arg_val<uint32_t>(ACTP ? 0 : 5);
    const uint32_t s_addr = get_common_arg_val<uint32_t>(ACTP ? 1 : 6);
    const uint32_t a_addr = get_common_arg_val<uint32_t>(ACTP ? 2 : 4);
    const uint32_t i_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(ACTP ? 4 : 7);
    const uint32_t j0 = get_arg_val<uint32_t>(RT0 + 0), nj = get_arg_val<uint32_t>(RT0 + 1);
#else
    const uint32_t c_addr = get_arg_val<uint32_t>(RT0 + 0), s_addr = get_arg_val<uint32_t>(RT0 + 1);
    const uint32_t a_addr = get_arg_val<uint32_t>(RT0 + 2), i_addr = get_arg_val<uint32_t>(RT0 + 3);
    const uint32_t o_addr = get_arg_val<uint32_t>(RT0 + 4), j0 = get_arg_val<uint32_t>(RT0 + 5), nj = get_arg_val<uint32_t>(RT0 + 6);
#endif
    const auto cc = TensorAccessor(c_a, c_addr, BT * 512);
    const auto ss = TensorAccessor(s_a, s_addr, SPG);
    const auto ids = TensorAccessor(i_a, i_addr, 2 * NSLOT);
    CircularBuffer cw(ROLE == 0 ? cb_w : cb_w2), ci(ROLE == 0 ? cb_ids : cb_ids2);
    ci.reserve_back(1);
    if (ACTP || !Q0DEEP) {   // BS_Q0DEEP: phase 2 reuses phase 1's ids (same tensor, same CB start)
        noc_async_read(ids.get_noc_addr(0, 0), ci.get_write_ptr(), 2 * NSLOT);
        noc_async_read_barrier();
    }
    volatile tt_l1_ptr uint16_t* id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ci.get_write_ptr());
    constexpr uint32_t TRID_S = 15;
#ifndef BS_IN0AT
#define BS_IN0AT 99
#endif

    uint32_t cur_slot = 0xFFFFFFFFu, cur_slot0 = 0xFFFFFFFFu;
#ifdef BS_IN0FIRST
    if constexpr (ROLE == 0 && !SHARED) {  // debug: first slot's activation tiles before anything else
        const auto aa = TensorAccessor(a_a, a_addr, 2048);
        CircularBuffer ca(cb_a);
        const uint32_t slot0 = j0 / NT;
        ca.reserve_back(KT);
        build_in0<KT, KTA, A_L1>(aa, SHARED ? 0 : slot0 * KTA, ca.get_write_ptr(), CircularBuffer(cb_stg).get_write_ptr());
        ca.push_back(KT);
        cur_slot0 = slot0;
    }
#endif
#ifdef BS_HS
    {   // handshake: no push towards the compute before it has started (cb 10: one token from its packer)
        CircularBuffer crd(ROLE == 0 ? 10 : 11);
        crd.wait_front(1);
        crd.pop_front(1);
    }
#endif
#ifndef BS_NOPREF
    if (ROLE == 0 && nj > 0) {  // prefetch job j0's scale page (idle cores: none; their j0 may be past the last slot): prefix -> cb_s, g block (128 B) -> its g tile (cb_g)
        CircularBuffer cs(cb_s), cg(cb_g);
#ifdef BS_KS1
        constexpr uint32_t KS0 = ACTP ? BS_KS1 : BS_KS2;
        const uint32_t job = KS0 > 1 ? (ACTP ? get_arg_val<uint32_t>(RT0 + 9) + 2 * (j0 / KS0) : get_arg_val<uint32_t>(RT0 + 9) + j0 / KS0) : j0;
#else
        const uint32_t job = j0;
#endif
        const uint32_t e = id[job / NT];
        const uint64_t sa = ss.get_noc_addr(e * NT + NTOF(job));
        cs.reserve_back(NSO);
        cg.reserve_back(1);
        noc_async_read_set_trid(TRID_S);
        noc_async_read(sa, cs.get_write_ptr(), GOFF);
        noc_async_read(sa + GOFF, cg.get_write_ptr(), 128);
        noc_async_read_set_trid(0);
    }
#endif
#ifdef BS_WDELAY
    if constexpr (ROLE == 1) {
        for (volatile uint32_t d = 0; d < BS_WDELAY; d = d + 1) {
        }
    }
#endif
#ifdef BS_DELAY
    if constexpr (ROLE == 0) {
        for (volatile uint32_t d = 0; d < BS_DELAY; d = d + 1) {
        }
    }
#endif
#ifdef BS_ZEROALL   // debug: zero this RISC's CBs at kernel start
    {
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        auto zfill = [&](uint32_t base, uint32_t bytes) {
            for (uint32_t z = 0; z < bytes; z += 512) noc_async_read(zeros, base + z, bytes - z < 512 ? bytes - z : 512);
        };
        zfill(cw.get_write_ptr(), BT * RB * 512);
        if constexpr (ROLE == 0) {
#if BS_ZEROALL & 1
            zfill(CircularBuffer(cb_a).get_write_ptr(), (SHARED ? KT : 2 * KT) * 2048);
#endif
#if BS_ZEROALL & 8
            zfill(CircularBuffer(cb_a).get_write_ptr(), KT * 2048);
#endif
#if BS_ZEROALL & 16
            zfill(CircularBuffer(cb_a).get_write_ptr() + KT * 2048, KT * 2048);
#endif
#if BS_ZEROALL & 2
            zfill(CircularBuffer(cb_s).get_write_ptr() + NSO * 1024, 2 * NSO * 1024);
#endif
#if BS_ZEROALL & 4
            zfill(CircularBuffer(cb_g).get_write_ptr() + 2048, 2 * 2048);
#endif
        }
        noc_async_read_barrier();
    }
#endif
    cur_slot = cur_slot0;
    const uint32_t w0 = cw.get_write_ptr();
    constexpr uint32_t MY = ROLE == 0 ? (NB + 1) / 2 : NB / 2;
#ifdef BS_KS1
    constexpr uint32_t KS = ACTP ? BS_KS1 : BS_KS2;   // bsfp4 S31: K parts per unit (see mk_ksplit.py)
#else
    constexpr uint32_t KS = 1;
#endif
    constexpr uint32_t SUBS = ACTP ? 2 : 1;            // sub-jobs per task (gate, up)
#ifdef BS_SLIMRT
    const uint32_t kper = 0, kex = 0, kjb = 0;
#else
    const uint32_t kper = get_arg_val<uint32_t>(RT0 + 7), kex = get_arg_val<uint32_t>(RT0 + 8), kjb = get_arg_val<uint32_t>(RT0 + 9);
#endif
#ifdef BS_SLOTSYNC
    // ink-ep BS_SLOTSYNC: phase 1 (ACTP) job q = pair j0 / 2 + NCORE * (q / 2), gate / up by q & 1; the writer writes each
    // activation tile as soon as the compute pushes it and counts it on the coordinator (semaphore SS_SEM0 + slot)
    constexpr uint32_t SS_NC = get_compile_time_arg_val(1);
#ifdef BS_SLIMRT
    constexpr uint32_t SS_CX = get_compile_time_arg_val(8), SS_CY = get_compile_time_arg_val(9);
#else
    const uint32_t SS_CX = get_arg_val<uint32_t>(0), SS_CY = get_arg_val<uint32_t>(1);
#endif
    uint32_t ss_wr = 0;
    auto ss_drain = [&](bool block) {
        if constexpr (ROLE == 1 && ACTP) {
            CircularBuffer co(cb_out);
            const auto o = TensorAccessor(o_a, o_addr, 2048);
            while (ss_wr < nj / 2 && (block || co.pages_available_at_front(1))) {
                co.wait_front(1);
                const uint32_t pair = j0 / 2 + SS_NC * ss_wr;
                noc_async_write(co.get_read_ptr(), o.get_noc_addr(pair), 2048);
                noc_async_write_barrier();
                co.pop_front(1);
                const uint32_t pslot = (2 * pair) / NT;
                noc_semaphore_inc(get_noc_addr(SS_CX, SS_CY, get_semaphore(SS_SEM0 + pslot)), 1);
                noc_async_atomic_barrier();
                ss_wr++;
            }
        }
    };
#define JOBQ(q) (ACTP ? j0 + ((q) >> 1) * (2 * SS_NC) + ((q) & 1) : j0 + (q))
#else
#define JOBQ(q) (j0 + (q))
#endif
    uint32_t b = 0;
    // KS > 1: round-robin tasks: sub-job q = task v = j0 + (q / SUBS) NC (j0 = core index; unit v / KS, part v % KS)
    constexpr uint32_t KNC = get_compile_time_arg_val(1);
    auto owned_before = [&](uint32_t c_, uint32_t t_) -> uint32_t {   // owned tasks of core c_ before its task t_
        uint32_t n_ = 0;
        for (uint32_t tt = 0; tt < t_; tt++) n_ += (c_ + KNC * tt) % KS == KS - 1;
        return n_;
    };
    auto jobof = [&](uint32_t qq) -> uint32_t {
        if constexpr (KS > 1) {
            const uint32_t ku_ = (j0 + (qq / SUBS) * KNC) / KS;
            return ACTP ? kjb + 2 * ku_ + (qq & 1) : kjb + ku_;
        } else {
            return JOBQ(qq);
        }
    };
#ifdef BS_KS1
    const uint32_t zr_base = get_local_cb_interface(cb_zr).fifo_limit - get_local_cb_interface(cb_zr).fifo_size;
#else
    const uint32_t zr_base = 0;
#endif
    (void)zr_base; (void)kper; (void)kex;
    // writer: the Z exchange of sub-job qq (done one iteration late, after the next sub-job's reads are issued)
    auto kx = [&](uint32_t qq) {
        if constexpr (ROLE == 1 && KS > 1) {
            const uint32_t kv = j0 + (qq / SUBS) * KNC, kp_ = kv % KS, ku_ = kv / KS;
            if (kp_ + 1 < KS) {   // helper: this core's Z^T -> the owner's slot, then its semaphore
                const uint32_t vo = ku_ * KS + KS - 1;
                const uint32_t co_ = vo % KNC;
                const uint32_t sl = owned_before(co_, vo / KNC) * SUBS + qq % SUBS;
                const uint32_t ox = get_arg_val<uint32_t>(3 + 2 * co_), oy = get_arg_val<uint32_t>(4 + 2 * co_);
                CircularBuffer czs(cb_zs);
                czs.wait_front(1);
                noc_async_write(czs.get_read_ptr(), get_noc_addr(ox, oy, zr_base + (sl * (KS - 1) + kp_) * 4096), 4096);
                noc_async_write_barrier();
                czs.pop_front(1);
                noc_semaphore_inc(get_noc_addr(ox, oy, get_semaphore(SEMK0 + sl)), 1);
                noc_async_atomic_barrier();
            } else {               // owner: wait for the KS - 1 helper tiles of this sub-job, push them in order
                const uint32_t sl = owned_before(j0, qq / SUBS) * SUBS + qq % SUBS;
                volatile tt_l1_ptr uint32_t* sk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEMK0 + sl));
                noc_semaphore_wait(sk, KS - 1);
                noc_semaphore_set(sk, 0);
                CircularBuffer czr(cb_zr);
                czr.reserve_back(KS - 1);
                czr.push_back(KS - 1);
            }
        }
    };
    const uint32_t nq = KS > 1 ? nj * SUBS : nj;
    for (uint32_t q = 0; q < nq; q++) {
        if (q < 3) { BZ("Jst"); }
        const uint32_t job = jobof(q), slot = job / NT, nt = NTOF(job), e = id[slot];
        auto sstep = [&]() {   // the job's scale page / g block in, its zero padding, the pushes, the next job's prefetch
        if constexpr (ROLE == 0) {
            CircularBuffer cs(cb_s), cg(cb_g);
#ifdef BS_NOPREF
            {
                const uint64_t sa0 = ss.get_noc_addr(e * NT + nt);
                cs.reserve_back(NSO);
                cg.reserve_back(1);
                noc_async_read_set_trid(TRID_S);
                noc_async_read(sa0, cs.get_write_ptr(), GOFF);
                noc_async_read(sa0 + GOFF, cg.get_write_ptr(), 128);
            }
#endif
            noc_async_read_barrier();  // see the block barrier below: no per-id barriers
            const uint32_t sp = cs.get_write_ptr();
            {   // unused scale entries (padding, never-written tail) must be 0, not stale L1: 0 * NaN in the scale apply
                const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
                noc_async_read_set_trid(12);
                for (uint32_t z = GOFF; z < NSO * 1024; z += 512) {
                    noc_async_read(zeros, sp + z, NSO * 1024 - z < 512 ? NSO * 1024 - z : 512);
                }
                noc_async_read_barrier();
            }
            // g arrived by NOC (32 words = slots 0 and 1 of the g tile): no RISC stores before the push
            cg.push_back(1);
            cs.push_back(NSO);
#ifdef BS_NOPREF
            if (false) {
#else
            if (q + 1 < nq) {
#endif
                const uint32_t jn = jobof(q + 1);
                cs.reserve_back(NSO);
                noc_async_read_set_trid(TRID_S);
                const uint64_t sa = ss.get_noc_addr(id[jn / NT] * NT + NTOF(jn));
                cg.reserve_back(1);
                noc_async_read(sa, cs.get_write_ptr(), GOFF);
                noc_async_read(sa + GOFF, cg.get_write_ptr(), 128);
            }
        }
        };
        const uint32_t page0 = (e * NT + nt) * NB;
#ifdef BS_JOBALT
        // short jobs (down: 9 pages): whole jobs alternate between the RISCs, so each reads 9 consecutive pages
        const uint32_t my = (q & 1) == ROLE ? NB : 0;
#else
        const uint32_t kpq = KS > 1 ? (j0 + (q / SUBS) * KNC) % KS : 0;
        const uint32_t pb0 = KS > 1 ? kpq * NB / KS : 0, nbp = KS > 1 ? (kpq + 1) * NB / KS - pb0 : NB;
        const uint32_t my = KS > 1 ? (ROLE == 0 ? (nbp + 1) / 2 : nbp / 2) : MY;
#endif
        const uint32_t ain = my == 0 ? 0 : (BS_IN0AT < (my < D ? my : D) ? BS_IN0AT : (my < D ? my : D) - 1);
        const bool deep = Q0DEEP && q == 0 && my != 0;
        const bool late = deep || (Q0DEEP && !SHARED && my != 0 && slot != cur_slot);   // slot change: build after the pushes
        const uint32_t DQ = deep ? my + 1 : D, I0B = deep ? my + DQ - 1 : 0, ainq = late ? my + DQ - 1 : ain;
        if (!deep) sstep();
        for (uint32_t i = 0; i < my + DQ - 1 + (late ? 1 : 0); i++) {
            if (deep && i == my) sstep();   // after the code reads are issued; its barrier covers them
            if (i < my) {
#ifdef BS_ALTBLK
                const uint32_t gb = b + i, bb = 2 * i + ROLE;   // old: alternate blocks (each RISC only half the banks)
#else
                // reader: first (NB+1)/2 blocks of the job, writer: the rest. Contiguous page runs per RISC reach all 8
                // banks from both NOCs (alternate blocks put each NOC on 4 banks: 394 vs 455 GB/s in rdx_bench)
#ifdef BS_JOBALT
                const uint32_t gb = b + i, bb = i;
#else
                const uint32_t gb = b + i, bb = pb0 + (ROLE == 0 ? i : (nbp + 1) / 2 + i);
#endif
#endif
                cw.reserve_back(BT * DQ);
                noc_async_read_set_trid(1 + gb % D);
#ifndef BS_FAKE
                noc_async_read(cc.get_noc_addr(page0 + bb), w0 + (gb % RB) * BT * 512, BT * 512);
#endif
            }
#ifdef BS_P1IN0
            if constexpr (ROLE == 1 && SHARED) {
                if (deep && q == 0 && i == my - 1) {
                    const auto aw = TensorAccessor(a_a, a_addr, 2048);
                    CircularBuffer caw(cb_a);
                    caw.reserve_back(KT);
                    const uint32_t dst = caw.get_write_ptr();
                    for (uint32_t z = 0; z < 2048; z += 512) noc_async_write(MEM_ZEROS_BASE, get_noc_addr(dst + z), 512);
                    noc_async_write_barrier();
                    for (uint32_t done = 1; done < KT;) {
                        const uint32_t n = done < KT - done ? done : KT - done;
                        noc_async_write(dst, get_noc_addr(dst + done * 2048), n * 2048);
                        noc_async_write_barrier();
                        done += n;
                    }
                    noc_async_read_set_trid(13);
                    if constexpr (A_L1) {
                        for (uint32_t t = 0; t < KTA; t++) {
                            const uint32_t u = t % 16, ra = 2 * u, rb = 2 * u + 1;
                            const uint32_t da = dst + t * 2048 + ((ra >> 4) * 2 + 0) * 512 + (ra & 15) * 32;
                            const uint32_t db = dst + t * 2048 + ((rb >> 4) * 2 + 1) * 512 + (rb & 15) * 32;
                            noc_async_read(aw.get_noc_addr(t, 0), da, 32);
                            noc_async_read(aw.get_noc_addr(t, 512), db, 32);
                        }
                    } else {
                        const uint32_t stg = CircularBuffer(cb_stg).get_write_ptr();
                        for (uint32_t t = 0; t < KTA; t++) {
                            noc_async_read(aw.get_noc_addr(t, 0), stg + t * 128, 64);
                            noc_async_read(aw.get_noc_addr(t, 512), stg + t * 128 + 64, 64);
                        }
                    }
                    noc_async_read_set_trid(0);
                }
            }
#endif
#ifdef BS_SLOTSYNC
            if constexpr (ROLE == 1 && !ACTP && IN0SPLIT) {   // BS_IN0SPLIT: phase 2, first slot, the writer's rows
                if (q == 0 && i == I0B) {
                    volatile tt_l1_ptr uint32_t* scr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SS_IN0_SCR));
                    const uint64_t src = get_noc_addr(SS_CX, SS_CY, get_semaphore(SS_SEM0 + slot));
                    do {
                        noc_async_read(src, get_semaphore(SS_IN0_SCR), 4);
                        noc_async_read_barrier();
                    } while (*scr < KTA);
                    const auto aw2 = TensorAccessor(a_a, a_addr, 2048);
                    {BZ("In0s");
                    build_in0<KT, KTA, A_L1>(aw2, slot * KTA, CircularBuffer(cb_a).get_write_ptr(), CircularBuffer(cb_stg).get_write_ptr(), false, KTA / 2, KTA);}
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SS_IN0_FL)) = 1;
                }
            }
#endif
#ifndef BS_IN0R
            if constexpr (ROLE == 1 && SHARED) {   // the shared activation by the writer (its reads are not critical)
                if (q == 0 && i == I0B) {
#ifdef BS_P1IN0
                    if (!deep) {
#endif
                    const auto aw = TensorAccessor(a_a, a_addr, 2048);
                    CircularBuffer caw(cb_a);
                    caw.reserve_back(KT);
                    {BZ("In0w");
                    build_in0<KT, KTA, A_L1>(aw, 0, caw.get_write_ptr(), CircularBuffer(cb_stg).get_write_ptr());}
                    caw.push_back(KT);
#ifdef BS_P1IN0
                    }
#endif
                }
            }
            constexpr bool RD_SHARED = false;
#else
            constexpr bool RD_SHARED = SHARED;
#endif
            if constexpr (ROLE == 0 && (RD_SHARED || !SHARED)) {
                // activation tiles are needed only by the job's matmul phase: build them once the first blocks are in
                // flight (shared A once, else at each slot change)
                if (i == ainq && (SHARED ? q == 0 : slot != cur_slot)) {
                    const auto aa = TensorAccessor(a_a, a_addr, 2048);
                    CircularBuffer ca(cb_a);
                    if constexpr (WAITREL) {
#ifdef BS_SLOTSYNC
                        {   // slot ready when all its KTA pair outputs are counted on the coordinator
                            volatile tt_l1_ptr uint32_t* scr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SS_SCR));
                            const uint64_t src = get_noc_addr(SS_CX, SS_CY, get_semaphore(SS_SEM0 + slot));
                            do {
                                noc_async_read(src, get_semaphore(SS_SCR), 4);
                                noc_async_read_barrier();
                            } while (*scr < KTA);
                        }
                        if (false)
#endif
                        if (!released) {   // phase 2: phase 1's outputs are A; wait for the global barrier
                            volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REL));
                            noc_semaphore_wait(rel, 1);
                            noc_semaphore_set(rel, 0);
                            released = true;
                        }
                    }
                    ca.reserve_back(KT);
                    #ifndef BS_NO_IN0
                    {BZ("In0");
                    build_in0<KT, KTA, A_L1>(aa, SHARED ? 0 : slot * KTA, ca.get_write_ptr(), CircularBuffer(cb_stg).get_write_ptr(), !(REUSEZ && WAITREL && first_build), 0, (IN0SPLIT && WAITREL && first_build) ? KTA / 2 : KTA);
                    if (IN0SPLIT && WAITREL && first_build) {   // the writer's half
                        volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SS_IN0_FL));
                        noc_semaphore_wait(fl, 1);
                        noc_semaphore_set(fl, 0);
                    }}
                    first_build = false;
#endif
                    ca.push_back(KT);
                    cur_slot = slot;
                }
            }
#ifdef BS_SLOTSYNC
            ss_drain(false);
#endif
            if (i >= DQ - 1 && i < my + DQ - 1) {
#ifdef BS_TRIDQ
                if (!deep && i - (DQ - 1) < (i < my ? i : my - 1)) {
                    noc_async_read_barrier_with_trid(1 + (b + i - (DQ - 1)) % D);
                    cw.push_back(BT);
                    continue;
                }
#endif
                // the plain barrier (issued vs received counters) is exact; the per-id barrier only checks the NIU's
                // outstanding count, which can still read 0 for a request not yet accepted: blocks were then pushed
                // before their data landed (the TP4 down first-call bug, short jobs). Same speed here.
                noc_async_read_barrier();
                cw.push_back(BT);
#ifdef BS_P1IN0
                if constexpr (ROLE == 1 && SHARED) {
                    if (deep && q == 0 && i == DQ - 1) {
                        CircularBuffer caw(cb_a);
                        if constexpr (!A_L1) {
                            const uint32_t dst = caw.get_write_ptr();
                            const uint32_t stg = CircularBuffer(cb_stg).get_write_ptr();
                            for (uint32_t t = 0; t < KTA; t++) {
                                const uint32_t u = t % 16, ra = 2 * u, rb = 2 * u + 1;
                                const uint32_t da = dst + t * 2048 + ((ra >> 4) * 2 + 0) * 512 + (ra & 15) * 32;
                                const uint32_t db = dst + t * 2048 + ((rb >> 4) * 2 + 1) * 512 + (rb & 15) * 32;
                                noc_async_read(get_noc_addr(stg + t * 128), da, 32);
                                noc_async_read(get_noc_addr(stg + t * 128 + 64), db, 32);
                            }
                            noc_async_read_barrier();
                        }
                        caw.push_back(KT);
                    }
                }
#endif
            }
        }
        b += my;
        if (q > 0) kx(q - 1);
    }
    if (nq > 0) kx(nq - 1);
    noc_async_read_set_trid(0);
#ifdef BS_DUMP
    if constexpr (ROLE == 1) {  // debug: after the outputs, dump cb_a (2 KT pages), cb_s (NSO pages), cb_g page 0
        CircularBuffer co(cb_out);
        co.wait_front(nj);   // compute done with every job (its last push)
        const uint32_t dbg = get_arg_val<uint32_t>(RT0 + 7), core = get_arg_val<uint32_t>(RT0 + 8);
        constexpr uint32_t DB = (2 * KT + 2) * 2048 + 3 * NSO * 1024;
        const auto dd = TensorAccessor(TensorAccessorArgs<o_a.next_compile_time_args_offset()>(), dbg, DB);
        uint64_t dst = dd.get_noc_addr(core);
        noc_async_write(CircularBuffer(cb_a).get_read_ptr(), dst, 2 * KT * 2048);
        noc_async_write(CircularBuffer(cb_g).get_read_ptr(), dst + 2 * KT * 2048, 2 * 2048);
        noc_async_write(CircularBuffer(cb_s).get_read_ptr(), dst + (2 * KT + 2) * 2048, 3 * NSO * 1024);
        noc_async_write_barrier();
    }
#endif
#ifdef BS_SLOTSYNC
    if constexpr (ROLE == 1 && ACTP) ss_drain(true);
    else
#endif
    if constexpr (ROLE == 1) {
        CircularBuffer co(cb_out);
        const auto o = TensorAccessor(o_a, o_addr, 2048);
        constexpr uint32_t OD = ACTP ? 2 : 1;   // one activation tile per (gate, up) job pair
        if constexpr (KS > 1) {   // owned tasks (v % KS == KS - 1) in task order, page = unit
            constexpr uint32_t KNC2 = get_compile_time_arg_val(1);
            uint32_t k_ = 0;
            for (uint32_t t = 0; t < nj; t++) {
                const uint32_t v = j0 + KNC2 * t;
                if (v % KS != KS - 1) continue;
                co.wait_front(k_ + 1);
                noc_async_write(co.get_read_ptr() + k_ * 2048, o.get_noc_addr(kjb / OD + v / KS), 2048);
                k_++;
            }
            noc_async_write_barrier();
            co.pop_front(k_);
        } else {
        co.wait_front(nj / OD);
        for (uint32_t q = 0; q < nj / OD; q++)
            noc_async_write(co.get_read_ptr() + q * 2048, o.get_noc_addr(j0 / OD + q), 2048);
        noc_async_write_barrier();
        co.pop_front(nj / OD);
        }
    }
}
#undef JOBQ


// phase boundary: a produced CB is waited empty (reserve of all its pages), then every local pointer goes back to the
// CB start, so phase 2 (other KT) starts its blocks at page 0 like a fresh program
inline void cb_rewind(uint32_t cb) {
    LocalCBInterface& i = get_local_cb_interface(cb);
    i.fifo_rd_ptr = i.fifo_wr_ptr = i.fifo_limit - i.fifo_size;
    i.fifo_wr_tile_ptr = 0;
}
inline void cb_drain(uint32_t cb) { CircularBuffer(cb).reserve_back(get_local_cb_interface(cb).fifo_num_pages); }

// global barrier, writer side (ROLE 1): arrival and release trees over the rows; the release lands in SEM_REL of every
// core, which that core's reader waits for
template <uint32_t NCORE, uint32_t ROWW>
inline void gbarrier() {
    {
        const uint32_t cx = get_arg_val<uint32_t>(0), cy = get_arg_val<uint32_t>(1), me = get_arg_val<uint32_t>(2);
        const uint32_t lead = me - me % ROWW;
        const uint32_t nrow = NCORE - lead < ROWW ? NCORE - lead : ROWW;
        auto at = [](uint32_t i, uint32_t sem) {
            return get_noc_addr(get_arg_val<uint32_t>(3 + 2 * i), get_arg_val<uint32_t>(4 + 2 * i), get_semaphore(sem));
        };
        if (me != lead) {
            noc_semaphore_inc(at(lead, SEM_ROW), 1);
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
                for (uint32_t i = 0; i < NCORE; i += ROWW) noc_semaphore_inc(at(i, SEM_LREL), 1);
                noc_async_atomic_barrier();
            }
            volatile tt_l1_ptr uint32_t* lr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_LREL));
            noc_semaphore_wait(lr, 1);
            noc_semaphore_set(lr, 0);
            for (uint32_t i = lead; i < lead + nrow; i++) noc_semaphore_inc(at(i, SEM_REL), 1);
            noc_async_atomic_barrier();
        }
    }
}

inline void wait_release() {
    volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REL));
    noc_semaphore_wait(rel, 1);
    noc_semaphore_set(rel, 0);
}

#ifdef BS_Q4TAIL
constexpr uint32_t QT_V = 12, QT_SH = 13, QT_D = 14, QT_H = 15, QT_INJ = 17, QT_SCR = 19, QT_OUT = 20;

template <uint32_t CT0>
inline void q4_tail_reader_phase(uint32_t tail_id) {
    constexpr uint32_t K = get_compile_time_arg_val(CT0);
    constexpr uint32_t HT = get_compile_time_arg_val(CT0 + 1);
    constexpr uint32_t HAS_SH = get_compile_time_arg_val(CT0 + 2);
    constexpr uint32_t NV = get_compile_time_arg_val(CT0 + 3);
    constexpr auto d_a = TensorAccessorArgs<CT0 + 4>();
    constexpr auto v_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto sh_a = TensorAccessorArgs<v_a.next_compile_time_args_offset()>();
    constexpr auto h_a = TensorAccessorArgs<sh_a.next_compile_time_args_offset()>();
    constexpr auto inj_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    const auto dd = TensorAccessor(d_a, get_common_arg_val<uint32_t>(7), 2048);
    const auto vv = TensorAccessor(v_a, get_common_arg_val<uint32_t>(8), 2048);
    const auto sh = TensorAccessor(sh_a, get_common_arg_val<uint32_t>(9), 2048);
    const auto hh = TensorAccessor(h_a, get_common_arg_val<uint32_t>(10), 2048);
    const auto ij = TensorAccessor(inj_a, get_common_arg_val<uint32_t>(11), 2048);
    CircularBuffer cv(QT_V), csh(QT_SH), cd(QT_D), ch(QT_H), cinj(QT_INJ), scr(QT_SCR);
    scr.reserve_back(1);
    cv.reserve_back(K + HAS_SH);
    if constexpr (HAS_SH) csh.reserve_back(1);
    ch.reserve_back(4);
    cinj.reserve_back(4);
    noc_async_read(vv.get_noc_addr(0, 0), scr.get_write_ptr(), 64);
    const uint32_t shp = HAS_SH ? csh.get_write_ptr() : 0;
    const uint32_t hp = ch.get_write_ptr(), ip = cinj.get_write_ptr();
#ifdef BS_Q4TAIL_ROW0
    if constexpr (HAS_SH) {
        noc_async_read(sh.get_noc_addr(tail_id, 0), shp, 64);
        noc_async_read(sh.get_noc_addr(tail_id, 512), shp + 512, 64);
    }
    for (uint32_t s = 0; s < 4; s++) {
        const uint32_t pg = s * HT + tail_id;
        noc_async_read(hh.get_noc_addr(pg, 0), hp + s * 2048, 64);
        noc_async_read(hh.get_noc_addr(pg, 512), hp + s * 2048 + 512, 64);
        noc_async_read(ij.get_noc_addr(pg, 0), ip + s * 2048, 64);
        noc_async_read(ij.get_noc_addr(pg, 512), ip + s * 2048 + 512, 64);
    }
#else
    if constexpr (HAS_SH) noc_async_read(sh.get_noc_addr(tail_id, 0), shp, 2048);
    for (uint32_t s = 0; s < 4; s++) {
        const uint32_t pg = s * HT + tail_id;
        noc_async_read(hh.get_noc_addr(pg, 0), hp + s * 2048, 2048);
        noc_async_read(ij.get_noc_addr(pg, 0), ip + s * 2048, 2048);
    }
#endif
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr.get_write_ptr());
    volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cv.get_write_ptr());
    for (uint32_t j = 0; j < NV; j++) dst[j * 1024] = src[j];
    for (uint32_t j = NV; j < K + HAS_SH; j++) dst[j * 1024] = 0x3F80;  // 1.0f in bf16 for unweighted shared expert slot
    cv.push_back(K + HAS_SH);
    if constexpr (HAS_SH) csh.push_back(1);
    ch.push_back(4);
    cinj.push_back(4);
    // Wait for all cores to finish Phase-2 writes to d (multicast SEM_REL from core 0)
    volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REL));
    noc_semaphore_wait(rel, 1);
    cd.reserve_back(K);
    const uint32_t dp = cd.get_write_ptr();
    for (uint32_t j = 0; j < K; j++) {
#ifdef BS_Q4TAIL_ROW0
        noc_async_read(dd.get_noc_addr(j * HT + tail_id, 0), dp + j * 2048, 32);
        noc_async_read(dd.get_noc_addr(j * HT + tail_id, 512), dp + j * 2048 + 512, 32);
#else
        noc_async_read(dd.get_noc_addr(j * HT + tail_id, 0), dp + j * 2048, 2048);
#endif
    }
    noc_async_read_barrier();
    cd.push_back(K);
}

template <uint32_t CT0, uint32_t HT_CT>
inline void q4_tail_writer_phase(uint32_t tail_id) {
    constexpr uint32_t HT = get_compile_time_arg_val(HT_CT);
    constexpr auto o_a = TensorAccessorArgs<CT0>();
    const auto hnew = TensorAccessor(o_a, get_common_arg_val<uint32_t>(12), 2048);
    CircularBuffer cout(QT_OUT);
    for (uint32_t s = 0; s < 4; s++) {
        cout.wait_front(1);
        const uint32_t rp = cout.get_read_ptr();
        const uint32_t pg = s * HT + tail_id;
#ifdef BS_Q4TAIL_ROW0
        noc_async_write(rp, hnew.get_noc_addr(pg, 0), 64);
        noc_async_write(rp + 512, hnew.get_noc_addr(pg, 512), 64);
#else
        noc_async_write(rp, hnew.get_noc_addr(pg, 0), 2048);
#endif
        cout.pop_front(1);
    }
    noc_async_write_barrier();
}
#endif

// one program, two ExpertMM4 phases (+ the MoE tail with TAIL). compile-time args: [ROLE, NCORE, P1, P2, ROWW, PTR, PTW,
// TAIL, phase-1 args, phase-2 args, tail reader args, tail writer args]; runtime args: [coordinator x, y, my index,
// NCORE (x, y) pairs, phase-1 (7), phase-2 (7), tail tiles n (0: no tail on this core), tail reader (12), tail writer (6)]
void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NCORE = get_compile_time_arg_val(1);
    constexpr uint32_t P1 = get_compile_time_arg_val(2);   // compile-time base of phase 1
    constexpr uint32_t P2 = get_compile_time_arg_val(3);   // compile-time base of phase 2
    constexpr uint32_t ROWW = get_compile_time_arg_val(4);  // cores per row (barrier tree)
    constexpr uint32_t PTR = get_compile_time_arg_val(5);
    constexpr uint32_t PTW = get_compile_time_arg_val(6);
    constexpr uint32_t TAIL = get_compile_time_arg_val(7);
#ifdef BS_SLIMRT
    constexpr uint32_t R1 = 0, R2 = 2, RT = 4;
#else
    constexpr uint32_t R1 = 3 + 2 * NCORE, R2 = R1 + 10, RT = R2 + 10;   // + per, extra, unit base (S31)
#endif
    emm4_phase<P1, R1, 1, 0>();
    if constexpr (ROLE == 0) {
        cb_drain(cb_w); cb_drain(cb_s); cb_drain(cb_g); cb_drain(cb_a);
        for (uint32_t c : (const uint32_t[]){cb_w, cb_s, cb_g, cb_a, cb_ids, cb_stg}) cb_rewind(c);
    } else {
        cb_drain(cb_w2);
#ifndef BS_IN0R
        cb_drain(cb_a);   // BS_IN0W: phase 1's shared activation is produced by the writer
#ifdef BS_KS1
        cb_drain(cb_zr);
        cb_rewind(cb_zr);
        cb_rewind(cb_zs);
#endif
        for (uint32_t c : (const uint32_t[]){cb_w2, cb_out, cb_ids2, cb_a}) cb_rewind(c);
#else
        for (uint32_t c : (const uint32_t[]){cb_w2, cb_out, cb_ids2}) cb_rewind(c);
#endif
    }
#ifndef BS_SLOTSYNC
    if constexpr (ROLE == 1) gbarrier<NCORE, ROWW>();   // phase 1 outputs written
#endif
    emm4_phase<P2, R2, 0, ROLE == 0 ? 1 : 0>();
    if constexpr (TAIL == 2) {
#ifdef BS_Q4TAIL
        constexpr uint32_t HT = get_compile_time_arg_val(PTR + 1);
        constexpr uint32_t SS_CX = get_compile_time_arg_val(8), SS_CY = get_compile_time_arg_val(9);
        constexpr uint32_t MX0 = get_compile_time_arg_val(10), MY0 = get_compile_time_arg_val(11);
        constexpr uint32_t MX1 = get_compile_time_arg_val(12), MY1 = get_compile_time_arg_val(13);
        const uint32_t tail_id = get_arg_val<uint32_t>(4);
        if constexpr (ROLE == 1) {
            noc_semaphore_inc(get_noc_addr(SS_CX, SS_CY, get_semaphore(SEM_ARR)), 1);
            noc_async_atomic_barrier();
            if (tail_id == 0) {
                volatile tt_l1_ptr uint32_t* arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ARR));
                noc_semaphore_wait(arr, NCORE);
                const uint32_t dst_sem = get_semaphore(SEM_REL);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_sem) = 1;
                const uint64_t mc = (noc_index == 0)
                    ? get_noc_multicast_addr(MX0, MY0, MX1, MY1, dst_sem)
                    : get_noc_multicast_addr(MX1, MY1, MX0, MY0, dst_sem);
                noc_semaphore_set_multicast(dst_sem, mc, NCORE - 1);
                noc_async_write_barrier();
            } else if (tail_id >= HT) {
                volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REL));
                noc_semaphore_wait(rel, 1);
            }
            if (tail_id < HT) q4_tail_writer_phase<PTW, PTR + 1>(tail_id);
        } else {
            if (tail_id < HT) q4_tail_reader_phase<PTR>(tail_id);
        }
#endif
    } else if constexpr (TAIL == 1) {
        const uint32_t tn = get_arg_val<uint32_t>(RT);
        if constexpr (ROLE == 1) {
            gbarrier<NCORE, ROWW>();                        // phase 2 outputs (the slot rows) written everywhere
            if (tn) tail_writer_phase<PTW, RT + 13>();
        } else {
            wait_release();
            if (tn) tail_reader_phase<PTR, RT + 1>();
        }
    }
}
