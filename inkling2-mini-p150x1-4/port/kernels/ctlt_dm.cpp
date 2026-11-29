// SPDX-License-Identifier: Apache-2.0
// bsfp4 S91 CtlMT data movement (see ctlt_compute.cpp), core k of a job's NC-core group, M <= 32 token rows.
//  ROLE 0 (reader): phase A tiles (rows 0..M-1 of the [x ; m] K tiles, the other rows zero) + down weights, the
//    constants (selectors S_0..S_3, ones row, all ones), x / m tiles of this core's N tiles (whole tiles), the norm weight
//    tiles (rows replicated, host-built); then three exact relayouts by RISC stores into a staging tile + a local NOC
//    copy into the CB (RISC stores into an unpacked CB are not seen): ix / im diagonal -> column 0; Q'[n][t] =
//    RS_n[t][0]; inv row 0 -> column 0.
//  ROLE 1 (writer): forget / gain tiles (CTL_WFG order), gather 1 (token group g's 8 rows of P0 / P1 / SS -> rows
//    8c'..8c'+7 of G[set + q][g] on every core, c' = k mod NC/2), gather 2 (row 0 of T -> row k of G2), output rows
//    0..M-1 of every N tile -> rows base..base+M-1 of the output tile (row runs).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t c_a = 0, c_d = 1, c_part = 2, c_g = 3, c_cst = 4, c_rr = 6, c_rc = 8, c_f = 9, c_gw = 10, c_xm = 11,
                   c_w = 13, c_t = 14, c_g2 = 15, c_out = 16, c_rs = 19, c_inv = 20, c_invc = 21, c_qt = 22, c_scr = 23;
constexpr uint32_t SEM = 0, SEM2 = 1;
constexpr uint32_t SEMR = 2, SEMQ = 3, SEMI = 4, SEMH = 5;   // S105b: h arrived (CT_HBC)
#ifdef CT_HBC
constexpr bool HBC = true;
#else
constexpr bool HBC = false;
#endif   // S105 groups: Q' staging ready, Q' rows arrived, inv arrived
#ifndef CT_NGRP
#define CT_NGRP 1
#endif
constexpr uint32_t T32 = 4096, T16 = 2048;

inline void zero_fill(uint32_t dst, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t z = 0; z < bytes; z += 512) noc_async_read(zeros, dst + z, 512);
}
// fp32 tile element (r, c) byte offset
inline uint32_t e32(uint32_t r, uint32_t c) { return (((r >> 4) << 1) | (c >> 4)) * 1024 + (r & 15) * 64 + (c & 15) * 4; }
// rows 0..M-1 of a 32-column fp32 tile (faces 0/1 for rows < 16, 2/3 above), straight from src to dst
template <uint32_t M>
inline void read_rows32(uint64_t src, uint32_t dst) {
    constexpr uint32_t n1 = M < 16 ? M : 16, n2 = M > 16 ? M - 16 : 0;
    noc_async_read(src, dst, n1 * 64);
    noc_async_read(src + 1024, dst + 1024, n1 * 64);
    if constexpr (n2) {
        noc_async_read(src + 2048, dst + 2048, n2 * 64);
        noc_async_read(src + 3072, dst + 3072, n2 * 64);
    }
}
// staging tile (zeroed, RISC stores) -> CB page, by a local NOC copy
inline void stage_commit(uint32_t stg, uint32_t dst) {
    asm volatile("fence" ::: "memory");
    noc_async_read(get_noc_addr(stg), dst, T32);
    noc_async_read_barrier();
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NC = get_compile_time_arg_val(1);
    constexpr uint32_t KPC = get_compile_time_arg_val(2);
    constexpr uint32_t PER = get_compile_time_arg_val(3);
    constexpr uint32_t HT = get_compile_time_arg_val(4);
    constexpr uint32_t NG = get_compile_time_arg_val(5);
    constexpr uint32_t M = get_compile_time_arg_val(6);
    constexpr auto x_a = TensorAccessorArgs<7>();
    constexpr auto m_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto d_a = TensorAccessorArgs<m_a.next_compile_time_args_offset()>();
    constexpr auto f_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<f_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto c_ad = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto pw_a = TensorAccessorArgs<c_ad.next_compile_time_args_offset()>();
    const uint32_t x_addr = get_arg_val<uint32_t>(0), m_addr = get_arg_val<uint32_t>(1), d_addr = get_arg_val<uint32_t>(2);
    const uint32_t f_addr = get_arg_val<uint32_t>(3), g_addr = get_arg_val<uint32_t>(4), o_addr = get_arg_val<uint32_t>(5);
    const uint32_t cst_addr = get_arg_val<uint32_t>(6), k = get_arg_val<uint32_t>(7), pw_addr = get_arg_val<uint32_t>(8);
#ifndef CTL_WTB
#define CTL_WTB 4096
#endif
    const auto xx = TensorAccessor(x_a, x_addr, T32);
    const auto mm = TensorAccessor(m_a, m_addr, T32);
    constexpr uint32_t PERL = PER / CT_NGRP;   // this core's N tiles (PER = the virtual core's)
    // S105 runtime tail (after the writer's NC nocs + base): group g, noc of core k of group 0, then (CT_NGRP - 1) x noc of
    // core k of groups 1.. (group 0 only)
    constexpr uint32_t RG = 10 + 2 * NC;
    const uint32_t grp = CT_NGRP > 1 ? get_arg_val<uint32_t>(RG) : 0;
    const uint32_t c0 = k * PER + grp * PERL;
    if constexpr (ROLE == 0) {
        const auto dd = TensorAccessor(d_a, d_addr, T16);
        const auto cc = TensorAccessor(c_ad, cst_addr, T32);
        const auto pw = TensorAccessor(pw_a, pw_addr, T16);
        CircularBuffer ca(c_a), cd(c_d), ccst(c_cst), cxm(c_xm), cw(c_w), cscr(c_scr);
        const bool runA = !HBC || grp == 0;
        if (runA) {
        ca.reserve_back(KPC);
        cd.reserve_back(2 * KPC);
        }
        const uint32_t a0 = ca.get_write_ptr(), dw = cd.get_write_ptr();
        if (runA) {
        zero_fill(a0, KPC * T32);   // rows >= M stay zero (a NaN there would leak through 0 * NaN in the selectors)
        noc_async_read_barrier();
        }
        for (uint32_t i = 0; i < (runA ? KPC : 0); i++) {
            const uint32_t t = k * KPC + i;
            read_rows32<M>(t < HT ? xx.get_noc_addr(t) : mm.get_noc_addr(t - HT), a0 + i * T32);
            noc_async_read(dd.get_noc_addr(2 * k * KPC + 2 * i), dw + 2 * i * T16, T16);
            noc_async_read(dd.get_noc_addr(2 * k * KPC + 2 * i + 1), dw + (2 * i + 1) * T16, T16);
        }
        ccst.reserve_back(7);   // S_0..S_3, ones row, all ones, Pi
        for (uint32_t j = 0; j < 7; j++) noc_async_read(cc.get_noc_addr(j), ccst.get_write_ptr() + j * T32, T32);
        noc_async_read_barrier();
        if (runA) ca.push_back(KPC);
        if (runA) cd.push_back(2 * KPC);
        ccst.push_back(7);
        // phase B inputs (independent of h)
        cxm.reserve_back(2 * PERL);
        cw.reserve_back(PERL);
        const uint32_t p0 = cxm.get_write_ptr();
        for (uint32_t n = 0; n < PERL; n++) {
            noc_async_read(xx.get_noc_addr(c0 + n), p0 + n * T32, T32);
            noc_async_read(mm.get_noc_addr(c0 + n), p0 + (PERL + n) * T32, T32);
            noc_async_read(pw.get_noc_addr(c0 + n), cw.get_write_ptr() + n * T16, T16);
        }
        noc_async_read_barrier();
        cxm.push_back(2 * PERL);
        cw.push_back(PERL);
        // staging tile for the relayouts (+ S105: the Q' staging tile of group 0, zeroed before the other groups write)
        cscr.reserve_back(CT_NGRP > 1 ? 2 : 1);
        const uint32_t stg = cscr.get_write_ptr();
        const uint32_t stq = CT_NGRP > 1 ? stg + T32 : stg;
        if constexpr (CT_NGRP > 1) {
            if (grp == 0) {
                zero_fill(stq, T32);
                noc_async_read_barrier();
                for (uint32_t q = 1; q < CT_NGRP; q++) {
                    const uint32_t nx = get_arg_val<uint32_t>(RG + 1 + 2 * q), ny = get_arg_val<uint32_t>(RG + 2 + 2 * q);
                    noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(SEMR)), 1);
                }
                noc_async_atomic_barrier();
            }
        }
        volatile tt_l1_ptr uint32_t* sv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg);
        // (1) ix / im: diagonal -> column 0
        if (runA) {
            CircularBuffer crr(c_rr), crc(c_rc);
            crr.wait_front(2);
            crc.reserve_back(2);
            for (uint32_t q = 0; q < 2; q++) {
                zero_fill(stg, T32);
                noc_async_read_barrier();
                invalidate_l1_cache();
                volatile tt_l1_ptr uint32_t* rv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(crr.get_read_ptr() + q * T32);
                for (uint32_t t = 0; t < M; t++) sv[e32(t, 0) / 4] = rv[e32(t, t) / 4];
                stage_commit(stg, crc.get_write_ptr() + q * T32);
            }
            crr.pop_front(2);
            crc.push_back(2);
        }
        if constexpr (HBC) {   // S105b: h of group 0 (core k) -> core k of the other groups, by NOC (the same CB address)
            CircularBuffer ch(7);
            if (grp == 0) {
                ch.wait_front(2);   // a second consumer of c_h (the compute pops it at its end)
                for (uint32_t q = 1; q < CT_NGRP; q++) {
                    const uint32_t nx = get_arg_val<uint32_t>(RG + 1 + 2 * q), ny = get_arg_val<uint32_t>(RG + 2 + 2 * q);
                    noc_async_write(ch.get_read_ptr(), get_noc_addr(nx, ny, ch.get_read_ptr()), 2 * T16);
                }
                noc_async_write_barrier();
                for (uint32_t q = 1; q < CT_NGRP; q++) {
                    const uint32_t nx = get_arg_val<uint32_t>(RG + 1 + 2 * q), ny = get_arg_val<uint32_t>(RG + 2 + 2 * q);
                    noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(SEMH)), 1);
                }
                noc_async_atomic_barrier();
            } else {
                ch.reserve_back(2);
                volatile tt_l1_ptr uint32_t* sh = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEMH));
                noc_semaphore_wait(sh, 1);
                noc_semaphore_set(sh, 0);
                ch.push_back(2);
            }
        }
        // (2) Q'[n][t] = RS_n[t][0]
        if constexpr (CT_NGRP == 1) {
            CircularBuffer crs(c_rs), cqt(c_qt);
            crs.wait_front(PER);
            cqt.reserve_back(1);
            zero_fill(stg, T32);
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t n = 0; n < PER; n++) {
                volatile tt_l1_ptr uint32_t* rv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(crs.get_read_ptr() + n * T32);
                for (uint32_t t = 0; t < M; t++) sv[e32(n, t) / 4] = rv[e32(t, 0) / 4];
            }
            stage_commit(stg, cqt.get_write_ptr());
            crs.pop_front(PER);
            cqt.push_back(1);
        } else {   // S105: rows grp PERL + n of virtual core k's Q' (group 0's staging tile, local or by NOC)
            CircularBuffer crs(c_rs), cqt(c_qt);
            crs.wait_front(PERL);
            invalidate_l1_cache();
            if (grp == 0) {
                volatile tt_l1_ptr uint32_t* qv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stq);
                for (uint32_t n = 0; n < PERL; n++) {
                    volatile tt_l1_ptr uint32_t* rv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(crs.get_read_ptr() + n * T32);
                    for (uint32_t t = 0; t < M; t++) qv[e32(n, t) / 4] = rv[e32(t, 0) / 4];
                }
                volatile tt_l1_ptr uint32_t* sq = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEMQ));
                noc_semaphore_wait(sq, CT_NGRP - 1);
                noc_semaphore_set(sq, 0);
                invalidate_l1_cache();
                cqt.reserve_back(1);
                stage_commit(stq, cqt.get_write_ptr());
                cqt.push_back(1);
            } else {
                zero_fill(stg, T32);
                noc_async_read_barrier();
                invalidate_l1_cache();
                for (uint32_t n = 0; n < PERL; n++) {
                    volatile tt_l1_ptr uint32_t* rv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(crs.get_read_ptr() + n * T32);
                    for (uint32_t t = 0; t < M; t++) sv[e32(n, t) / 4] = rv[e32(t, 0) / 4];
                }
                asm volatile("fence" ::: "memory");
                volatile tt_l1_ptr uint32_t* sr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEMR));
                noc_semaphore_wait(sr, 1);
                noc_semaphore_set(sr, 0);
                const uint32_t nx0 = get_arg_val<uint32_t>(RG + 1), ny0 = get_arg_val<uint32_t>(RG + 2);
                const uint32_t stq0 = stg + T32;   // the same CB address on core k of group 0
                for (uint32_t n = 0; n < PERL; n++) {   // row n -> row grp PERL + n (rows < 16: faces 0 / 1)
                    const uint32_t r = grp * PERL + n;
                    noc_async_write(stg + e32(n, 0), get_noc_addr(nx0, ny0, stq0 + e32(r, 0)), 64);
                    noc_async_write(stg + e32(n, 16), get_noc_addr(nx0, ny0, stq0 + e32(r, 16)), 64);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(nx0, ny0, get_semaphore(SEMQ)), 1);
                noc_async_atomic_barrier();
            }
            crs.pop_front(PERL);
        }
        // (3) inv: row 0 -> column 0
        if (grp == 0) {
            CircularBuffer cinv(c_inv), cinvc(c_invc);
            cinv.wait_front(1);
            cinvc.reserve_back(1);
            zero_fill(stg, T32);
            noc_async_read_barrier();
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* rv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cinv.get_read_ptr());
            for (uint32_t t = 0; t < M; t++) sv[e32(t, 0) / 4] = rv[e32(0, t) / 4];
            stage_commit(stg, cinvc.get_write_ptr());
            if constexpr (CT_NGRP > 1) {   // S105: the column-0 inv tile to core k of the other groups (same CB address)
                for (uint32_t q = 1; q < CT_NGRP; q++) {
                    const uint32_t nx = get_arg_val<uint32_t>(RG + 1 + 2 * q), ny = get_arg_val<uint32_t>(RG + 2 + 2 * q);
                    noc_async_write(cinvc.get_write_ptr(), get_noc_addr(nx, ny, cinvc.get_write_ptr()), T32);
                }
                noc_async_write_barrier();
                for (uint32_t q = 1; q < CT_NGRP; q++) {
                    const uint32_t nx = get_arg_val<uint32_t>(RG + 1 + 2 * q), ny = get_arg_val<uint32_t>(RG + 2 + 2 * q);
                    noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(SEMI)), 1);
                }
                noc_async_atomic_barrier();
            }
            cinv.pop_front(1);
            cinvc.push_back(1);
        } else {
            CircularBuffer cinvc(c_invc);
            cinvc.reserve_back(1);
            volatile tt_l1_ptr uint32_t* si = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEMI));
            noc_semaphore_wait(si, 1);
            noc_semaphore_set(si, 0);
            cinvc.push_back(1);
        }
    } else {
        CircularBuffer cpart(c_part), cg(c_g), cout(c_out), cfw(c_f), cgw2(c_gw);
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM));
        constexpr uint32_t HALF = NC / 2;
        {   // forget / gain tiles: page (j % 2) * HT + c0 + j / 2 (K tile j % 2 of N tile c0 + j / 2)
            const auto ff = TensorAccessor(f_a, f_addr, CTL_WTB);
            const auto gg = TensorAccessor(g_a, g_addr, CTL_WTB);
            cfw.reserve_back(2 * PERL);
            cgw2.reserve_back(2 * PERL);
            for (uint32_t j = 0; j < 2 * PERL; j++) {
                const uint32_t page = (j % 2) * HT + c0 + j / 2;
                noc_async_read(ff.get_noc_addr(page), cfw.get_write_ptr() + j * CTL_WTB, CTL_WTB);
                noc_async_read(gg.get_noc_addr(page), cgw2.get_write_ptr() + j * CTL_WTB, CTL_WTB);
            }
        }
        const bool runA = !HBC || grp == 0;
        if (runA) cg.reserve_back(6 * NG);   // every row is written by one of the set's cores
        const uint32_t g0 = cg.get_write_ptr();
        noc_async_read_barrier();
        cfw.push_back(2 * PERL);
        cgw2.push_back(2 * PERL);
        if (runA) {
        cpart.wait_front(3);
        const uint32_t pp = cpart.get_read_ptr();
        const uint32_t set = k < HALF ? 0 : 3, cr = k % HALF;
        const uint32_t doff = ((cr >= 2) ? 2048 : 0) + ((8 * cr) & 15) * 64;
        for (uint32_t j = 0; j < NC; j++) {
            const uint32_t nx = get_arg_val<uint32_t>(9 + 2 * j), ny = get_arg_val<uint32_t>(10 + 2 * j);
            for (uint32_t q = 0; q < 3; q++) {
                for (uint32_t g = 0; g < NG; g++) {
                    const uint32_t soff = ((g >= 2) ? 2048 : 0) + ((8 * g) & 15) * 64;
                    const uint32_t src = pp + q * T32 + soff;
                    const uint32_t dstb = g0 + ((set + q) * NG + g) * T32 + doff;
                    noc_async_write(src, get_noc_addr(nx, ny, dstb), 512);
                    noc_async_write(src + 1024, get_noc_addr(nx, ny, dstb + 1024), 512);
                }
            }
        }
        noc_async_write_barrier();
        for (uint32_t j = 0; j < NC; j++) {
            const uint32_t nx = get_arg_val<uint32_t>(9 + 2 * j), ny = get_arg_val<uint32_t>(10 + 2 * j);
            noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(SEM)), 1);
        }
        cpart.pop_front(3);
        noc_semaphore_wait(sem, NC);
        noc_semaphore_set(sem, 0);
        cg.push_back(6 * NG);
        }
        if (grp == 0) {   // gather 2: row 0 of T (columns = tokens) -> row k of G2 on every core (rows >= NC zero)
            CircularBuffer ct(c_t), cg2(c_g2);
            volatile tt_l1_ptr uint32_t* sem2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM2));
            cg2.reserve_back(1);
            const uint32_t q2 = cg2.get_write_ptr();
            const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
            for (uint32_t z = NC * 64; z < 1024; z += 512) {
                const uint32_t len = 1024 - z < 512 ? 1024 - z : 512;
                noc_async_read(zeros, q2 + z, len);
                noc_async_read(zeros, q2 + 1024 + z, len);
            }
            for (uint32_t z = 2048; z < T32; z += 512) noc_async_read(zeros, q2 + z, 512);
            noc_async_read_barrier();
            ct.wait_front(1);
            const uint32_t t0 = ct.get_read_ptr();
            for (uint32_t j = 0; j < NC; j++) {
                const uint32_t nx = get_arg_val<uint32_t>(9 + 2 * j), ny = get_arg_val<uint32_t>(10 + 2 * j);
                noc_async_write(t0, get_noc_addr(nx, ny, q2 + k * 64), 64);
                noc_async_write(t0 + 1024, get_noc_addr(nx, ny, q2 + 1024 + k * 64), 64);
            }
            noc_async_write_barrier();
            for (uint32_t j = 0; j < NC; j++) {
                const uint32_t nx = get_arg_val<uint32_t>(9 + 2 * j), ny = get_arg_val<uint32_t>(10 + 2 * j);
                noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(SEM2)), 1);
            }
            ct.pop_front(1);
            noc_semaphore_wait(sem2, NC);
            noc_semaphore_set(sem2, 0);
            cg2.push_back(1);
        }
        // output: rows 0..M-1 of each bf16 N tile -> rows base..base+M-1 of output tile c0 + n (row runs per face)
        const auto oo = TensorAccessor(o_a, o_addr, T16);
        const uint32_t base = get_arg_val<uint32_t>(9 + 2 * NC);
        for (uint32_t n = 0; n < PERL; n++) {
            cout.wait_front(1);
            const uint32_t q0 = cout.get_read_ptr();
            for (uint32_t r = 0; r < M;) {
                const uint32_t d = base + r, sf = r >> 4, df = d >> 4;
                uint32_t L = 16 - (r & 15);
                if (16 - (d & 15) < L) L = 16 - (d & 15);
                if (M - r < L) L = M - r;
                const uint32_t so = sf * 1024 + (r & 15) * 32, dof = df * 1024 + (d & 15) * 32;
                noc_async_write(q0 + so, oo.get_noc_addr(c0 + n, dof), L * 32);
                noc_async_write(q0 + so + 512, oo.get_noc_addr(c0 + n, dof + 512), L * 32);
                r += L;
            }
            noc_async_write_barrier();
            cout.pop_front(1);
        }
        noc_async_atomic_barrier();
    }
}
