// SPDX-License-Identifier: Apache-2.0
// ink2-small: fused loop controller step out = x - tanh(h F) x + tanh(h G) m, h = bf16(rms(x) Dx + rms(m) Dm),
// on NC cores in one program. Data movement, ROLE 0 = reader, ROLE 1 = writer, core k:
//  phase A: K tiles k*KPC .. of the concatenated [x ; m] row (x tiles 0..71, m 72..143) as fp32 row tiles (row 0),
//           the matching down-weight tiles (bf16 [2H, R], R = 64 = 2 N tiles). The compute's partials P0, P1 (row 0)
//           and its sum of squares go to row (k mod NC/2) of the G tiles of every core (x set if k < NC/2, else m set),
//           then a semaphore increment there (ROLE 1).
//  phase B: core k owns output N tiles c0 = k*PER ..: "block" activation tiles (tile j: h[j%2] in row j/2) against the
//           forget / gain tiles (K tile j%2, N tile c0 + j/2) give packed rows (row r = N tile c0 + r); x / m packed the
//           same way; ROLE 1 unpacks the packed result rows into row 0 of the output tiles.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t c_a = 0, c_d = 1, c_part = 2, c_g = 3, c_ones = 4, c_h = 7, c_b = 8, c_f = 9, c_gw = 10, c_xm = 11,
                   c_out = 16, c_stage = 12, c_w = 13, c_t = 14, c_g2 = 15;
constexpr uint32_t SEM = 0, SEM2 = 1;

inline void zero_doubling(uint32_t dst, uint32_t n, uint32_t tb) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t z = 0; z < tb; z += 512) noc_async_read(zeros, dst + z, 512);
    noc_async_read_barrier();
    for (uint32_t done = 1; done < n;) {
        const uint32_t m = done < n - done ? done : n - done;
        noc_async_read(get_noc_addr(dst), dst + done * tb, m * tb);
        noc_async_read_barrier();
        done += m;
    }
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NC = get_compile_time_arg_val(1);
    constexpr uint32_t KPC = get_compile_time_arg_val(2);   // phase A K tiles per core
    constexpr uint32_t PER = get_compile_time_arg_val(3);   // phase B N tiles per core (<= 16)
    constexpr uint32_t HT = get_compile_time_arg_val(4);    // H / 32
    constexpr uint32_t NORM = get_compile_time_arg_val(5);  // 1: output bf16(rms(out) * w) (the following wnorm fused)
    constexpr auto x_a = TensorAccessorArgs<6>();
    constexpr auto m_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto d_a = TensorAccessorArgs<m_a.next_compile_time_args_offset()>();
    constexpr auto f_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<f_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto one_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto pw_a = TensorAccessorArgs<one_a.next_compile_time_args_offset()>();
    const uint32_t x_addr = get_arg_val<uint32_t>(0), m_addr = get_arg_val<uint32_t>(1), d_addr = get_arg_val<uint32_t>(2);
    const uint32_t f_addr = get_arg_val<uint32_t>(3), g_addr = get_arg_val<uint32_t>(4), o_addr = get_arg_val<uint32_t>(5);
    const uint32_t one_addr = get_arg_val<uint32_t>(6), k = get_arg_val<uint32_t>(7), pw_addr = get_arg_val<uint32_t>(8);
    constexpr uint32_t T32 = 4096, T16 = 2048;
#ifndef CTL_WTB
#define CTL_WTB 4096   // forget / gain weight tile bytes: 4096 fp32, 2048 bf16, 1088 bf8 (INK_CTL_DT)
#endif
    const auto xx = TensorAccessor(x_a, x_addr, T32);
    const auto mm = TensorAccessor(m_a, m_addr, T32);
    const uint32_t c0 = k * PER;
    if constexpr (ROLE == 0) {
        const auto dd = TensorAccessor(d_a, d_addr, T16);
        const auto ff = TensorAccessor(f_a, f_addr, CTL_WTB);
        const auto gg = TensorAccessor(g_a, g_addr, CTL_WTB);
        const auto one = TensorAccessor(one_a, one_addr, T32);
        CircularBuffer ca(c_a), cd(c_d), cones(c_ones), cf(c_f), cgw(c_gw), cxm(c_xm), chh(c_h), cb(c_b);
        // phase A activation row tiles + down weights + the ones row
        ca.reserve_back(KPC);
        const uint32_t a0 = ca.get_write_ptr();
        // no zero fill: only row 0 of the A row tiles matters (down matmul row 0, sum of squares = (a a^T)[0][0])
#ifdef CTL_ACH
        constexpr uint32_t ACH = CTL_ACH, NCH = KPC / ACH;
        static_assert(KPC % ACH == 0, "CTL_ACH must divide KPC");
        cd.reserve_back(2 * KPC);
        {
            const auto dd = TensorAccessor(d_a, d_addr, T16);
            const uint32_t dw = cd.get_write_ptr();
            for (uint32_t c = 0; c < NCH; c++) {
                noc_async_read_set_trid(1 + c);
                for (uint32_t i = c * ACH; i < (c + 1) * ACH; i++) {
                    const uint32_t t = k * KPC + i;
                    const uint64_t src = t < HT ? xx.get_noc_addr(t) : mm.get_noc_addr(t - HT);
                    noc_async_read(src, a0 + i * T32, 64);
                    noc_async_read(src + 1024, a0 + i * T32 + 1024, 64);
                    noc_async_read(dd.get_noc_addr(2 * k * KPC + 2 * i), dw + 2 * i * T16, T16);
                    noc_async_read(dd.get_noc_addr(2 * k * KPC + 2 * i + 1), dw + (2 * i + 1) * T16, T16);
                }
            }
            noc_async_read_set_trid(0);
            cones.reserve_back(2);
            noc_async_read(one.get_noc_addr(0), cones.get_write_ptr(), T32);
            noc_async_read(one.get_noc_addr(1), cones.get_write_ptr() + T32, T32);
            for (uint32_t c = 0; c < NCH; c++) {
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                noc_async_read_barrier_with_trid(1 + c);
                ca.push_back(ACH);
                cd.push_back(2 * ACH);
            }
            if constexpr (NORM) {
                const auto pw = TensorAccessor(pw_a, pw_addr, T16);
                CircularBuffer cw(c_w);
                cw.reserve_back(1);
                noc_async_read(pw.get_noc_addr(k), cw.get_write_ptr(), T16);
                noc_async_read_barrier();
                cw.push_back(1);
            }
            noc_async_read_barrier();
            cones.push_back(2);
        }
        if (false)
#endif
        for (uint32_t i = 0; i < KPC; i++) {
            const uint32_t t = k * KPC + i;
            const uint64_t src = t < HT ? xx.get_noc_addr(t) : mm.get_noc_addr(t - HT);
            noc_async_read(src, a0 + i * T32, 64);                // fp32 row 0, cols 0-15 (face 0)
            noc_async_read(src + 1024, a0 + i * T32 + 1024, 64);  // cols 16-31 (face 1)
        }
#ifndef CTL_ACH
        cd.reserve_back(2 * KPC);
#ifdef CTL_SPLITR
        for (uint32_t i = 0; i < KPC; i++) noc_async_read(dd.get_noc_addr(2 * k * KPC + i), cd.get_write_ptr() + i * T16, T16);
#else
        for (uint32_t i = 0; i < 2 * KPC; i++) noc_async_read(dd.get_noc_addr(2 * k * KPC + i), cd.get_write_ptr() + i * T16, T16);
#endif
        cones.reserve_back(2);
        noc_async_read(one.get_noc_addr(0), cones.get_write_ptr(), T32);       // ones row
        noc_async_read(one.get_noc_addr(1), cones.get_write_ptr() + T32, T32); // all ones
        if constexpr (NORM) {
            const auto pw = TensorAccessor(pw_a, pw_addr, T16);
            CircularBuffer cw(c_w);
            cw.reserve_back(1);
            noc_async_read(pw.get_noc_addr(k), cw.get_write_ptr(), T16);
            noc_async_read_barrier();
            cw.push_back(1);
        }
        noc_async_read_barrier();
#ifdef CTL_SPLITR
        {   // the writer's half of the down pages
            CircularBuffer cfl(21);
            cfl.wait_front(1);
            cfl.pop_front(1);
        }
#endif
        ca.push_back(KPC);
        cd.push_back(2 * KPC);
        cones.push_back(2);
#endif
        // phase B weights and packed x / m (independent of h: fetched while phase A runs)
#ifndef CTL_WFG
        cf.reserve_back(2 * PER);
#ifndef CTL_SPLITR
        cgw.reserve_back(2 * PER);
#endif
        for (uint32_t j = 0; j < 2 * PER; j++) {
            const uint32_t page = (j % 2) * HT + c0 + j / 2;
            noc_async_read(ff.get_noc_addr(page), cf.get_write_ptr() + j * CTL_WTB, CTL_WTB);
#ifndef CTL_SPLITR
            noc_async_read(gg.get_noc_addr(page), cgw.get_write_ptr() + j * CTL_WTB, CTL_WTB);
#endif
        }
#endif
        cxm.reserve_back(2);
        const uint32_t p0 = cxm.get_write_ptr();
        zero_doubling(p0, 2, T32);
        for (uint32_t r = 0; r < PER; r++) {
            noc_async_read(xx.get_noc_addr(c0 + r), p0 + r * 64, 64);
            noc_async_read(xx.get_noc_addr(c0 + r) + 1024, p0 + 1024 + r * 64, 64);
            noc_async_read(mm.get_noc_addr(c0 + r), p0 + T32 + r * 64, 64);
            noc_async_read(mm.get_noc_addr(c0 + r) + 1024, p0 + T32 + 1024 + r * 64, 64);
        }
        noc_async_read_barrier();
#ifndef CTL_WFG
        cf.push_back(2 * PER);
#ifndef CTL_SPLITR
        cgw.push_back(2 * PER);
#endif
#endif
        cxm.push_back(2);
        // phase B block activation tiles from h (bf16, 2 tiles, row 0)
        cb.reserve_back(2 * PER);
        const uint32_t b0 = cb.get_write_ptr();
        zero_doubling(b0, 2 * PER, T16);
        chh.wait_front(2);
        const uint32_t h0 = chh.get_read_ptr();
        for (uint32_t j = 0; j < 2 * PER; j++) {
            const uint32_t r = j / 2, hs = h0 + (j % 2) * T16;
            noc_async_read(get_noc_addr(hs), b0 + j * T16 + r * 32, 32);              // face 0 row r
            noc_async_read(get_noc_addr(hs + 512), b0 + j * T16 + 512 + r * 32, 32);  // face 1 row r
        }
        noc_async_read_barrier();
        chh.pop_front(2);
        cb.push_back(2 * PER);
    } else {
        CircularBuffer cpart(c_part), cg(c_g), cout(c_out), cst(c_stage);
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM));
        constexpr uint32_t HALF = NC / 2;
#ifdef CTL_SPLITR
        {   // second half of the down pages (into cb 1 behind the reader's half) and all gain tiles (cb 10)
            const auto dd = TensorAccessor(d_a, d_addr, T16);
            const auto gg = TensorAccessor(g_a, g_addr, CTL_WTB);
            CircularBuffer cd(c_d), cgw(c_gw), cfl(21);
            const uint32_t d0 = cd.get_write_ptr();
            for (uint32_t i = KPC; i < 2 * KPC; i++) noc_async_read(dd.get_noc_addr(2 * k * KPC + i), d0 + i * T16, T16);
            cgw.reserve_back(2 * PER);
            for (uint32_t j = 0; j < 2 * PER; j++) {
                const uint32_t page = (j % 2) * HT + c0 + j / 2;
                noc_async_read(gg.get_noc_addr(page), cgw.get_write_ptr() + j * CTL_WTB, CTL_WTB);
            }
            noc_async_read_barrier();
            cfl.reserve_back(1);
            cfl.push_back(1);
            cgw.push_back(2 * PER);
        }
#endif
#ifdef CTL_WFG
        // bsfp4 S25 CTL_WFG: phase B's forget / gain tiles by the writer at its start (the reader's NOC carries phase A)
        CircularBuffer cfw(c_f), cgw2(c_gw);
        {
            const auto ff = TensorAccessor(f_a, f_addr, CTL_WTB);
            const auto gg = TensorAccessor(g_a, g_addr, CTL_WTB);
            cfw.reserve_back(2 * PER);
            cgw2.reserve_back(2 * PER);
            for (uint32_t j = 0; j < 2 * PER; j++) {
                const uint32_t page = (j % 2) * HT + c0 + j / 2;
                noc_async_read(ff.get_noc_addr(page), cfw.get_write_ptr() + j * CTL_WTB, CTL_WTB);
                noc_async_read(gg.get_noc_addr(page), cgw2.get_write_ptr() + j * CTL_WTB, CTL_WTB);
            }
        }
#endif
        // G: 6 fp32 tiles (x: P0, P1, SS; m: P0, P1, SS); rows 0..HALF-1 come from the cores, the rest is zero
        cg.reserve_back(6);
        const uint32_t g0 = cg.get_write_ptr();
        {
            const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
            for (uint32_t t = 0; t < 6; t++) {
                const uint32_t b = g0 + t * T32;
                for (uint32_t z = HALF * 64; z < 1024; z += 512) {             // faces 0 / 1, rows HALF..15
                    const uint32_t len = 1024 - z < 512 ? 1024 - z : 512;
                    noc_async_read(zeros, b + z, len);
                    noc_async_read(zeros, b + 1024 + z, len);
                }
                for (uint32_t q = 2048; q < T32; q += 512) noc_async_read(zeros, b + q, 512);  // faces 2, 3
            }
            noc_async_read_barrier();
        }
#ifdef CTL_WFG
        cfw.push_back(2 * PER);
        cgw2.push_back(2 * PER);
#endif
        cpart.wait_front(3);
        const uint32_t pp = cpart.get_read_ptr();
        const uint32_t set = k < HALF ? 0 : 3, row = k % HALF;
        for (uint32_t j = 0; j < NC; j++) {
            const uint32_t nx = get_arg_val<uint32_t>(9 + 2 * j), ny = get_arg_val<uint32_t>(10 + 2 * j);
            for (uint32_t t = 0; t < 3; t++) {
                const uint32_t dstb = g0 + (set + t) * T32 + row * 64;
                noc_async_write(pp + t * T32, get_noc_addr(nx, ny, dstb), 64);
                noc_async_write(pp + t * T32 + 1024, get_noc_addr(nx, ny, dstb + 1024), 64);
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
        cg.push_back(6);
        if constexpr (NORM) {   // second gather: this core's sum of squares of out (every entry of T) -> row k of G2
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
        // phase B output: packed row r -> row 0 of output tile c0 + r (fp32, or bf16 with NORM)
        constexpr uint32_t TO = NORM ? T16 : T32, RB = NORM ? 32 : 64, F1 = NORM ? 512 : 1024;
        const auto oo2 = TensorAccessor(o_a, o_addr, TO);
        const uint32_t orow = get_arg_val<uint32_t>(9 + 2 * NC);
        if (orow != 0xFFFFFFFFu) {   // row output (2-row k|v): packed row r -> row orow of output tile c0 + r
            cout.wait_front(1);
            const uint32_t q0 = cout.get_read_ptr();
            for (uint32_t r = 0; r < PER; r++) {
                noc_async_write(q0 + r * RB, oo2.get_noc_addr(c0 + r, orow * RB), RB);
                noc_async_write(q0 + F1 + r * RB, oo2.get_noc_addr(c0 + r, F1 + orow * RB), RB);
            }
            noc_async_write_barrier();
            cout.pop_front(1);
            noc_async_atomic_barrier();
            return;
        }
        cst.reserve_back(PER);
        const uint32_t s0 = cst.get_write_ptr();
        zero_doubling(s0, PER, TO);
        cout.wait_front(1);
        const uint32_t q0 = cout.get_read_ptr();
        for (uint32_t r = 0; r < PER; r++) {
            noc_async_read(get_noc_addr(q0 + r * RB), s0 + r * TO, RB);
            noc_async_read(get_noc_addr(q0 + F1 + r * RB), s0 + r * TO + F1, RB);
        }
        noc_async_read_barrier();
        cout.pop_front(1);
        for (uint32_t r = 0; r < PER; r++) noc_async_write(s0 + r * TO, oo2.get_noc_addr(c0 + r), TO);
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
}
