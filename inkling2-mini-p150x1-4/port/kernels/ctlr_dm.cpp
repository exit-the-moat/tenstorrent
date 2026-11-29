// SPDX-License-Identifier: Apache-2.0
// bsfp4 S78 CtlMR data movement: ink2's fused loop controller step (ctl_dm.cpp, variants CTL_WFG + NORM = 1, as the
// decode's CtlFused.multi) for the M token rows of a verify pass in ONE core group per job: the weights (down, forget,
// gain, the packed norm weight, the ones) are read ONCE and stay in their CBs; per token t the reader loads row t of
// x / m [1, 1, M, H] fp32 (the one-token kernel's row 0: x / m reads moved by t * 64 bytes, as ctl_dm_m.cpp) and the
// writer runs the two gathers and writes row t of the job's output [1, 1, 32, H] bf16 (the row mode). Per token the
// compute (ctlr_compute.cpp) runs the one-token instruction sequence, so every row is bitwise the one-token CtlFused
// row. Gathers per token: double-buffered G / G2 (CB 3: 12 tiles, CB 15: 2 tiles), the semaphores count cumulatively
// (wait for (i + 1) x NC, no reset between tokens). Tokens T0 .. T0+M-1 (S78b: several groups per job split
// the tokens): reader args 9 / 10, writer 10 + 2 NC / 11 + 2 NC.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t c_a = 0, c_d = 1, c_part = 2, c_g = 3, c_ones = 4, c_h = 7, c_b = 8, c_f = 9, c_gw = 10, c_xm = 11,
                   c_out = 16, c_w = 13, c_t = 14, c_g2 = 15;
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
    constexpr uint32_t KPC = get_compile_time_arg_val(2);
    constexpr uint32_t PER = get_compile_time_arg_val(3);
    constexpr uint32_t HT = get_compile_time_arg_val(4);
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
#define CTL_WTB 4096
#endif
    const auto xx = TensorAccessor(x_a, x_addr, T32);
    const auto mm = TensorAccessor(m_a, m_addr, T32);
    const uint32_t c0 = k * PER;
    if constexpr (ROLE == 0) {
        const uint32_t M = get_arg_val<uint32_t>(9), T0 = get_arg_val<uint32_t>(10);   // tokens T0 .. T0+M-1
        const auto dd = TensorAccessor(d_a, d_addr, T16);
        const auto one = TensorAccessor(one_a, one_addr, T32);
        const auto pw = TensorAccessor(pw_a, pw_addr, T16);
        CircularBuffer ca(c_a), cd(c_d), cones(c_ones), cxm(c_xm), chh(c_h), cb(c_b), cw(c_w);
        // once: the down weight tiles, the ones, the packed norm weight
        cd.reserve_back(2 * KPC);
        for (uint32_t i = 0; i < 2 * KPC; i++) noc_async_read(dd.get_noc_addr(2 * k * KPC + i), cd.get_write_ptr() + i * T16, T16);
        cones.reserve_back(2);
        noc_async_read(one.get_noc_addr(0), cones.get_write_ptr(), T32);
        noc_async_read(one.get_noc_addr(1), cones.get_write_ptr() + T32, T32);
        cw.reserve_back(1);
        noc_async_read(pw.get_noc_addr(k), cw.get_write_ptr(), T16);
        noc_async_read_barrier();
        cd.push_back(2 * KPC);
        cones.push_back(2);
        cw.push_back(1);
        for (uint32_t t = T0; t < T0 + M; t++) {
            const uint32_t RO = t * 64;   // fp32 row t of faces 0 / 1 (t < 16)
            // phase A activation row tiles (only row 0 matters, as the one-token kernel)
            ca.reserve_back(KPC);
            const uint32_t a0 = ca.get_write_ptr();
            for (uint32_t i = 0; i < KPC; i++) {
                const uint32_t tt = k * KPC + i;
                const uint64_t src = tt < HT ? xx.get_noc_addr(tt) : mm.get_noc_addr(tt - HT);
                noc_async_read(src + RO, a0 + i * T32, 64);
                noc_async_read(src + 1024 + RO, a0 + i * T32 + 1024, 64);
            }
            noc_async_read_barrier();
            ca.push_back(KPC);
            // packed x / m rows of this core's output tiles
            cxm.reserve_back(2);
            const uint32_t p0 = cxm.get_write_ptr();
            zero_doubling(p0, 2, T32);
            for (uint32_t r = 0; r < PER; r++) {
                noc_async_read(xx.get_noc_addr(c0 + r) + RO, p0 + r * 64, 64);
                noc_async_read(xx.get_noc_addr(c0 + r) + 1024 + RO, p0 + 1024 + r * 64, 64);
                noc_async_read(mm.get_noc_addr(c0 + r) + RO, p0 + T32 + r * 64, 64);
                noc_async_read(mm.get_noc_addr(c0 + r) + 1024 + RO, p0 + T32 + 1024 + r * 64, 64);
            }
            noc_async_read_barrier();
            cxm.push_back(2);
            // phase B block activation tiles from h
            cb.reserve_back(2 * PER);
            const uint32_t b0 = cb.get_write_ptr();
            zero_doubling(b0, 2 * PER, T16);
            chh.wait_front(2);
            const uint32_t h0 = chh.get_read_ptr();
            for (uint32_t j = 0; j < 2 * PER; j++) {
                const uint32_t r = j / 2, hs = h0 + (j % 2) * T16;
                noc_async_read(get_noc_addr(hs), b0 + j * T16 + r * 32, 32);
                noc_async_read(get_noc_addr(hs + 512), b0 + j * T16 + 512 + r * 32, 32);
            }
            noc_async_read_barrier();
            chh.pop_front(2);
            cb.push_back(2 * PER);
        }
    } else {
        const uint32_t M = get_arg_val<uint32_t>(10 + 2 * NC), T0 = get_arg_val<uint32_t>(11 + 2 * NC);
        const uint32_t RB0 = get_arg_val<uint32_t>(12 + 2 * NC);   // S80: output row base (a shared k|v tile), RB0 + t < 16
        CircularBuffer cpart(c_part), cg(c_g), cout(c_out), ct(c_t), cg2(c_g2);
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM));
        volatile tt_l1_ptr uint32_t* sem2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM2));
        constexpr uint32_t HALF = NC / 2;
        // once: forget / gain tiles (CTL_WFG: the writer reads them)
        {
            CircularBuffer cfw(c_f), cgw2(c_gw);
            const auto ff = TensorAccessor(f_a, f_addr, CTL_WTB);
            const auto gg = TensorAccessor(g_a, g_addr, CTL_WTB);
            cfw.reserve_back(2 * PER);
            cgw2.reserve_back(2 * PER);
            for (uint32_t j = 0; j < 2 * PER; j++) {
                const uint32_t page = (j % 2) * HT + c0 + j / 2;
                noc_async_read(ff.get_noc_addr(page), cfw.get_write_ptr() + j * CTL_WTB, CTL_WTB);
                noc_async_read(gg.get_noc_addr(page), cgw2.get_write_ptr() + j * CTL_WTB, CTL_WTB);
            }
            noc_async_read_barrier();
            cfw.push_back(2 * PER);
            cgw2.push_back(2 * PER);
        }
        const auto oo2 = TensorAccessor(o_a, o_addr, T16);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t i_ = 0; i_ < M; i_++) {
            const uint32_t t = T0 + i_;
            // G: 6 fp32 tiles (x: P0, P1, SS; m: P0, P1, SS); rows 0..HALF-1 from the cores, the rest zero
            cg.reserve_back(6);
            const uint32_t g0 = cg.get_write_ptr();
            for (uint32_t q = 0; q < 6; q++) {
                const uint32_t b = g0 + q * T32;
                for (uint32_t z = HALF * 64; z < 1024; z += 512) {
                    const uint32_t len = 1024 - z < 512 ? 1024 - z : 512;
                    noc_async_read(zeros, b + z, len);
                    noc_async_read(zeros, b + 1024 + z, len);
                }
                for (uint32_t z = 2048; z < T32; z += 512) noc_async_read(zeros, b + z, 512);
            }
            noc_async_read_barrier();
            cpart.wait_front(3);
            const uint32_t pp = cpart.get_read_ptr();
            const uint32_t set = k < HALF ? 0 : 3, row = k % HALF;
            for (uint32_t j = 0; j < NC; j++) {
                const uint32_t nx = get_arg_val<uint32_t>(9 + 2 * j), ny = get_arg_val<uint32_t>(10 + 2 * j);
                for (uint32_t q = 0; q < 3; q++) {
                    const uint32_t dstb = g0 + (set + q) * T32 + row * 64;
                    noc_async_write(pp + q * T32, get_noc_addr(nx, ny, dstb), 64);
                    noc_async_write(pp + q * T32 + 1024, get_noc_addr(nx, ny, dstb + 1024), 64);
                }
            }
            noc_async_write_barrier();
            for (uint32_t j = 0; j < NC; j++) {
                const uint32_t nx = get_arg_val<uint32_t>(9 + 2 * j), ny = get_arg_val<uint32_t>(10 + 2 * j);
                noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(SEM)), 1);
            }
            cpart.pop_front(3);
            noc_semaphore_wait_min(sem, (i_ + 1) * NC);
            cg.push_back(6);
            // second gather (NORM): this core's sum of squares of out -> row k of G2
            cg2.reserve_back(1);
            const uint32_t q2 = cg2.get_write_ptr();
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
            noc_semaphore_wait_min(sem2, (i_ + 1) * NC);
            cg2.push_back(1);
            // output: packed row r -> row t of output tile c0 + r (bf16)
            cout.wait_front(1);
            const uint32_t qo = cout.get_read_ptr();
            for (uint32_t r = 0; r < PER; r++) {
                noc_async_write(qo + r * 32, oo2.get_noc_addr(c0 + r, (RB0 + t) * 32), 32);
                noc_async_write(qo + 512 + r * 32, oo2.get_noc_addr(c0 + r, 512 + (RB0 + t) * 32), 32);
            }
            noc_async_write_barrier();
            cout.pop_front(1);
        }
        noc_async_atomic_barrier();
    }
}
