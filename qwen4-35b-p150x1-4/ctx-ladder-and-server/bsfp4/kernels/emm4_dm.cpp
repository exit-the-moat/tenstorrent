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
inline void build_in0(const Acc& a, uint32_t page0, uint32_t dst, uint32_t stg, bool zero = true, uint32_t tb = 0, uint32_t te = KTA,
                      uint32_t ro = 0) {   // ro: A row inside the tile's 32 rows (AROW: A [1,1,R,H], token row r at r*32 B)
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
            noc_async_read(a.get_noc_addr(page0 + t, ro), stg + t * 128, 64);
            noc_async_read(a.get_noc_addr(page0 + t, 512 + ro), stg + t * 128 + 64, 64);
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
        if constexpr (A_L1) {  // L1 -> L1 needs only 16-byte alignment: the two row halves straight from A
            noc_async_read(a.get_noc_addr(page0 + t, ro), da, 32);
            noc_async_read(a.get_noc_addr(page0 + t, 512 + ro), db, 32);
        } else {
            noc_async_read(get_noc_addr(stg + t * 128), da, 32);
            noc_async_read(get_noc_addr(stg + t * 128 + 64), db, 32);
        }
    }
    noc_async_read_barrier();
}

#ifdef BS_ACT
// fused capped SwiGLU: job jj of a slot = gate tile jj/2 (even) or up tile NT/2 + jj/2 (odd)
#define NTOF(job) ((((job) % NT) & 1) ? NT / 2 + ((job) % NT) / 2 : ((job) % NT) / 2)
#else
#define NTOF(job) ((job) % NT)
#endif

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t NSLOT = get_compile_time_arg_val(3);
    constexpr uint32_t SHARED = get_compile_time_arg_val(4);
    constexpr uint32_t D = get_compile_time_arg_val(5);
    constexpr uint32_t RB = get_compile_time_arg_val(6);
    constexpr uint32_t BT = get_compile_time_arg_val(7);
    constexpr uint32_t SPG = get_compile_time_arg_val(8);
    constexpr uint32_t GOFF = get_compile_time_arg_val(9);
    constexpr uint32_t A_L1 = get_compile_time_arg_val(10);
    constexpr uint32_t KTA = get_compile_time_arg_val(11);  // A tiles per slot (<= KT)
    constexpr uint32_t NSO = (KT + 15) / 16;
    constexpr uint32_t NB = KT / BT;
    constexpr auto c_a = TensorAccessorArgs<12>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto a_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
    const uint32_t c_addr =
#ifdef BS_SLIMRT
        get_common_arg_val<uint32_t>(0), s_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t a_addr = get_common_arg_val<uint32_t>(2), i_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(4), nrow = get_common_arg_val<uint32_t>(5);
    const uint32_t j0 = get_arg_val<uint32_t>(0), nj = get_arg_val<uint32_t>(1), cid = get_arg_val<uint32_t>(2);
    const uint32_t qrot = (nj > 0 && nj <= 4) ? ((cid >> 1) % nj) : 0;
    const uint32_t bstg = (cid + ROLE * 4) & 7;
#else
        get_arg_val<uint32_t>(0), s_addr = get_arg_val<uint32_t>(1);
    const uint32_t a_addr = get_arg_val<uint32_t>(2), i_addr = get_arg_val<uint32_t>(3);
    const uint32_t o_addr = get_arg_val<uint32_t>(4), j0 = get_arg_val<uint32_t>(5), nj = get_arg_val<uint32_t>(6);
    const uint32_t nrow = get_arg_val<uint32_t>(7);   // AROW: jobs span nrow A rows (ids [1,1,1,nrow*NSLOT])
#endif
    const auto cc = TensorAccessor(c_a, c_addr, BT * 512);
    const auto ss = TensorAccessor(s_a, s_addr, SPG);
    CircularBuffer cw(ROLE == 0 ? cb_w : cb_w2), ci(ROLE == 0 ? cb_ids : cb_ids2);
#ifndef BS_E1
    const auto ids = TensorAccessor(i_a, i_addr, 2 * NSLOT);
    ci.reserve_back(1);
    noc_async_read(ids.get_noc_addr(0, 0), ci.get_write_ptr(), 2 * NSLOT * nrow);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ci.get_write_ptr());
#endif
    constexpr uint32_t TRID_S = 15;
#ifndef BS_IN0AT
#define BS_IN0AT 99
#endif

    uint32_t cur_slot = 0xFFFFFFFFu, cur_slot0 = 0xFFFFFFFFu, cur_row = 0xFFFFFFFFu;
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
    if (ROLE == 0 && nj > 0) {  // prefetch job 0's scale page (idle cores: none; their j0 may be past the last slot): prefix -> cb_s, g block (128 B) -> its g tile (cb_g)
        CircularBuffer cs(cb_s), cg(cb_g);
#if defined(BS_SLIMRT) && defined(BS_E1)
        const uint32_t job = j0 + qrot, e = 0;
#elif defined(BS_E1)
        const uint32_t job = j0, e = 0;
#else
        const uint32_t job = j0, e = id[job / NT];
#endif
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
    uint32_t b = 0;
    for (uint32_t q = 0; q < nj; q++) {
        if (q < 3) { BZ("Jst"); }
#if defined(BS_SLIMRT) && defined(BS_E1)
        const uint32_t qq = (q + qrot < nj) ? (q + qrot) : (q + qrot - nj);
        const uint32_t job = j0 + qq, slot = job / NT, nt = NTOF(job), e = 0;
#elif defined(BS_E1)
        const uint32_t job = j0 + q, slot = job / NT, nt = NTOF(job), e = 0;
#else
        const uint32_t job = j0 + q, slot = job / NT, nt = NTOF(job), e = id[slot];
#endif
        // AROW: the A row a job reads is row = slot / NSLOT of [1,1,R,H]; a 32x32 bf16 tile is 4 faces of 16x16, so row
        // r's first half sits at (r >> 4)*1024 + (r & 15)*32 (second half +512). dn reads A [1,S,1,I], one row per slot
        // (row = slot, no in-tile offset). Plain calls: NSLOT = nslot -> row 0 / slot, unchanged.
        const uint32_t row = SHARED ? slot / NSLOT : slot;
        const uint32_t aoff = SHARED ? (row >> 4) * 1024 + (row & 15) * 32 : 0;
        const uint32_t page0 = (e * NT + nt) * NB;
#ifdef BS_JOBALT
        // short jobs (down: 9 pages): whole jobs alternate between the RISCs, so each reads 9 consecutive pages
        const uint32_t my = (q & 1) == ROLE ? NB : 0;
#else
        const uint32_t my = MY;
#endif
#if defined(BS_Q0DEEP) && defined(BS_P1IN0) && defined(BS_SLIMRT)
        // Q4_GQB_FAST: bank-staggered full-job bursts (my <= RB, double-buffered in cb_w/cb_w2).
        // Every core spreads code reads across all 8 DRAM banks (k = (i + bstg) & 7), scale reads via qrot,
        // and A_L1 reads via (k + cid) % KTA; job 0 overlaps ROLE 1's entire build_in0 behind DRAM reads!
        if (SHARED && nrow == 1 && my > 0 && my <= RB && (q == 0 || nj <= 4)) {
            cw.reserve_back(BT * my);
            for (uint32_t i = 0; i < my; i++) {
                const uint32_t k = ((my & (my - 1)) == 0) ? ((i + bstg) & (my - 1)) : ((i + bstg) % my);
                const uint32_t gb = b + k;
                const uint32_t bb = ROLE == 0 ? k : (NB + 1) / 2 + k;
                noc_async_read_set_trid(1 + gb % D);
                noc_async_read(cc.get_noc_addr(page0 + bb), w0 + (gb % RB) * BT * 512, BT * 512);
            }
            if constexpr (ROLE == 1) {
                if (q == 0) {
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
                        for (uint32_t k = 0; k < KTA; k++) {
                            const uint32_t t = ((KTA & (KTA - 1)) == 0) ? ((k + cid) & (KTA - 1)) : ((k + cid) % KTA);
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
                    noc_async_read_barrier();
                    cw.push_back(BT * my);
                    if constexpr (!A_L1) {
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
                    cur_row = 0;
                } else {
                    noc_async_read_barrier();
                    cw.push_back(BT * my);
                }
            } else {
                CircularBuffer cs(cb_s), cg(cb_g);
                noc_async_read_barrier();
                cw.push_back(BT * my);
                if constexpr (GOFF < NSO * 1024) {
                    const uint32_t sp = cs.get_write_ptr();
                    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
                    noc_async_read_set_trid(12);
                    for (uint32_t z = GOFF; z < NSO * 1024; z += 512) {
                        noc_async_read(zeros, sp + z, NSO * 1024 - z < 512 ? NSO * 1024 - z : 512);
                    }
                    noc_async_read_barrier();
                }
                cg.push_back(1);
                cs.push_back(NSO);
                if (q + 1 < nj) {
#ifdef BS_E1
                    const uint32_t qn = (q + 1 + qrot < nj) ? (q + 1 + qrot) : (q + 1 + qrot - nj);
                    const uint32_t jn = j0 + qn;
                    const uint64_t sa = ss.get_noc_addr(NTOF(jn));
#else
                    const uint32_t jn = job + 1;
                    const uint64_t sa = ss.get_noc_addr(id[jn / NT] * NT + NTOF(jn));
#endif
                    cs.reserve_back(NSO);
                    noc_async_read_set_trid(TRID_S);
                    cg.reserve_back(1);
                    noc_async_read(sa, cs.get_write_ptr(), GOFF);
                    noc_async_read(sa + GOFF, cg.get_write_ptr(), 128);
                }
            }
            b += my;
            continue;
        }
#endif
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
            if constexpr (GOFF < NSO * 1024) {
                const uint32_t sp = cs.get_write_ptr();
                // unused scale entries (padding, never-written tail) must be 0, not stale L1: 0 * NaN in the scale apply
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
            if (q + 1 < nj) {
#endif
#if defined(BS_SLIMRT) && defined(BS_E1)
                const uint32_t qn = (q + 1 + qrot < nj) ? (q + 1 + qrot) : (q + 1 + qrot - nj);
                const uint32_t jn = j0 + qn;
                const uint64_t sa = ss.get_noc_addr(NTOF(jn));
#elif defined(BS_E1)
                const uint32_t jn = job + 1;
                const uint64_t sa = ss.get_noc_addr(NTOF(jn));
#else
                const uint32_t jn = job + 1;
                const uint64_t sa = ss.get_noc_addr(id[jn / NT] * NT + NTOF(jn));
#endif
                cs.reserve_back(NSO);
                noc_async_read_set_trid(TRID_S);
                cg.reserve_back(1);
                noc_async_read(sa, cs.get_write_ptr(), GOFF);
                noc_async_read(sa + GOFF, cg.get_write_ptr(), 128);
            }
        }
        const uint32_t ain = my == 0 ? 0 : (BS_IN0AT < (my < D ? my : D) ? BS_IN0AT : (my < D ? my : D) - 1);
        for (uint32_t i = 0; i < my + D - 1; i++) {
            if (i < my) {
#ifdef BS_ALTBLK
                const uint32_t gb = b + i, bb = 2 * i + ROLE;   // old: alternate blocks (each RISC only half the banks)
#else
                // reader: first (NB+1)/2 blocks of the job, writer: the rest. Contiguous page runs per RISC reach all 8
                // banks from both NOCs (alternate blocks put each NOC on 4 banks: 394 vs 455 GB/s in rdx_bench)
#ifdef BS_JOBALT
                const uint32_t gb = b + i, bb = i;
#else
                const uint32_t gb = b + i, bb = ROLE == 0 ? i : (NB + 1) / 2 + i;
#endif
#endif
                cw.reserve_back(BT * D);
                noc_async_read_set_trid(1 + gb % D);
#ifndef BS_FAKE
                noc_async_read(cc.get_noc_addr(page0 + bb), w0 + (gb % RB) * BT * 512, BT * 512);
#endif
            }
#ifndef BS_IN0R
            constexpr bool RD_SHARED = false;
#else
            constexpr bool RD_SHARED = SHARED;
#endif
            if constexpr (ROLE == 0 && (RD_SHARED || !SHARED)) {
                // activation tiles are needed only by the job's matmul phase: build them once the first blocks are in
                // flight (shared A once, else at each slot change)
                if (i == ain && row != cur_slot) {
                    const auto aa = TensorAccessor(a_a, a_addr, 2048);
                    CircularBuffer ca(cb_a);
                    ca.reserve_back(KT);
                    #ifndef BS_NO_IN0
                    {BZ("In0");
                    build_in0<KT, KTA, A_L1>(aa, SHARED ? 0 : slot * KTA, ca.get_write_ptr(), CircularBuffer(cb_stg).get_write_ptr(), !(IN0_SKIPZ), 0, KTA,
                                             aoff);}
                    IN0_FIRST_DONE;
#endif
                    ca.push_back(KT);
                    cur_slot = row;
                }
            }
            if (i >= D - 1) {
                // the plain barrier (issued vs received counters) is exact; the per-id barrier only checks the NIU's
                // outstanding count, which can still read 0 for a request not yet accepted: blocks were then pushed
                // before their data landed (the TP4 down first-call bug, short jobs). Same speed here.
                noc_async_read_barrier();
                cw.push_back(BT);
            }
#ifndef BS_IN0R
            if constexpr (ROLE == 1 && SHARED) {
                // AROW: the shared activation by the writer (its reads are not critical), one build per A row. Done after
                // this job's code blocks are pushed: compute can then finish the job's D2/D1 and pop the previous row's
                // A before the writer waits for the single-buffered cb_a (at i == 0 the writer blocked first and compute
                // never got its blocks: multi-row deadlock at a row change, RD=8).
                if (i == my + D - 2 && row != cur_row) {
                    const auto aw = TensorAccessor(a_a, a_addr, 2048);
                    CircularBuffer caw(cb_a);
                    caw.reserve_back(KT);
                    {BZ("In0w");
                    build_in0<KT, KTA, A_L1>(aw, 0, caw.get_write_ptr(), CircularBuffer(cb_stg).get_write_ptr(), true, 0, KTA, aoff);}
                    caw.push_back(KT);
                    cur_row = row;
                }
            }
#endif
        }
        b += my;
    }
    noc_async_read_set_trid(0);
#ifdef BS_DUMP
    if constexpr (ROLE == 1) {  // debug: after the outputs, dump cb_a (2 KT pages), cb_s (NSO pages), cb_g page 0
        CircularBuffer co(cb_out);
        co.wait_front(nj);   // compute done with every job (its last push)
        const uint32_t dbg = get_arg_val<uint32_t>(8), core = get_arg_val<uint32_t>(9);
        constexpr uint32_t DB = (2 * KT + 2) * 2048 + 3 * NSO * 1024;
        const auto dd = TensorAccessor(TensorAccessorArgs<o_a.next_compile_time_args_offset()>(), dbg, DB);
        uint64_t dst = dd.get_noc_addr(core);
        noc_async_write(CircularBuffer(cb_a).get_read_ptr(), dst, 2 * KT * 2048);
        noc_async_write(CircularBuffer(cb_g).get_read_ptr(), dst + 2 * KT * 2048, 2 * 2048);
        noc_async_write(CircularBuffer(cb_s).get_read_ptr(), dst + (2 * KT + 2) * 2048, 3 * NSO * 1024);
        noc_async_write_barrier();
    }
#endif
    if constexpr (ROLE == 1) {
        CircularBuffer co(cb_out);
        const auto o = TensorAccessor(o_a, o_addr, 2048);
#ifdef BS_ACT
        constexpr uint32_t OD = 2;   // one activation tile per (gate, up) job pair
#else
        constexpr uint32_t OD = 1;
#endif
        co.wait_front(nj / OD);
        for (uint32_t q = 0; q < nj / OD; q++) {
#if defined(BS_SLIMRT) && defined(BS_E1)
            const uint32_t qq = (q + qrot < nj) ? (q + qrot) : (q + qrot - nj);
            noc_async_write(co.get_read_ptr() + q * 2048, o.get_noc_addr(j0 + qq), 2048);
#else
            noc_async_write(co.get_read_ptr() + q * 2048, o.get_noc_addr(j0 / OD + q), 2048);
#endif
        }
        noc_async_write_barrier();
        co.pop_front(nj / OD);
    }
}
