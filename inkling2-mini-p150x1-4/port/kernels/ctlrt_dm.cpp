// SPDX-License-Identifier: Apache-2.0
// ink2 S84: CtlRT, the fused loop-controller step for M token rows with the rows in the tile (from ink2's ctl_dm.cpp):
// out_t = x_t - tanh(h_t F) x_t + tanh(h_t G) m_t, h_t = bf16(rms(x_t) Dx + rms(m_t) Dm), the fused norm
// y_t = bf16(rms(out_t) w), for t < M <= 8 in ONE pass over the weights. Core k of NC = 8, ROLE 0 = reader, 1 = writer.
//  phase A: K tiles k*KPC .. of [x ; m] with all M rows (rows >= M zeroed), the down tiles; the compute's partials
//           P0, P1, SS (rows = tokens) go row by row to row 4 t + (k mod NC/2) of the G tiles of every core (x set if
//           k < NC/2, else m set) + a semaphore increment there.
//  phase B: core k owns output N tiles c0 = k*PER ..: the h rows (2 bf16 tiles, rows = tokens) @ forget / gain tiles,
//           x / m tiles c0 .. (rows = tokens); the per-token sums of squares of out (row 0, tokens in columns) go to row
//           k of G2 on every core; the output rows t -> row base + t of output tiles c0 ...
// Constants (fp32 TILE, cst): S (row t: ones at columns 4t .. 4t+3), I (identity), E_0 .. E_{PER-1} (row r all ones);
// ones (tile 0: ones row, tile 1: all ones); wr: the norm weight with every row = w (bf16, tile n = N tile n).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t c_a = 0, c_d = 1, c_part = 2, c_g = 3, c_one = 4, c_cst = 8, c_f = 9, c_gw = 10, c_xm = 11,
                   c_e = 12, c_w = 13, c_t = 18, c_g2 = 19, c_out = 16;
constexpr uint32_t SEM = 0, SEM2 = 1;

// zero rows r0 .. 31 of an fp32 tile (the rows the peers never write: a peer's rows may land before this runs)
inline void zero_rows32(uint32_t b, uint32_t r0) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    if (r0 < 16) {
        for (uint32_t h = 0; h < 2; h++) noc_async_read(zeros, b + h * 1024 + r0 * 64, (16 - r0) * 64);
        for (uint32_t q = 2048; q < 4096; q += 512) noc_async_read(zeros, b + q, 512);
    } else {
        for (uint32_t h = 0; h < 2; h++) noc_async_read(zeros, b + 2048 + h * 1024 + (r0 - 16) * 64, (32 - r0) * 64);
    }
}

inline void zero_fill(uint32_t dst, uint32_t n, uint32_t tb) {   // n tiles of tb bytes: one zero tile, then doubling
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

// fp32 tile: byte offset of row r, column half h (rows 0-15 faces 0 / 1, rows 16-31 faces 2 / 3); bf16: half the sizes
inline uint32_t roff32(uint32_t r, uint32_t h) { return (r < 16 ? 0 : 2048) + h * 1024 + (r & 15) * 64; }
inline uint32_t roff16(uint32_t r, uint32_t h) { return (r < 16 ? 0 : 1024) + h * 512 + (r & 15) * 32; }

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NC = get_compile_time_arg_val(1);
    constexpr uint32_t KPC = get_compile_time_arg_val(2);
    constexpr uint32_t PER = get_compile_time_arg_val(3);
    constexpr uint32_t HT = get_compile_time_arg_val(4);
    constexpr uint32_t M = get_compile_time_arg_val(5);
    constexpr uint32_t WTB = get_compile_time_arg_val(6);   // forget / gain tile bytes
    constexpr auto x_a = TensorAccessorArgs<7>();
    constexpr auto m_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto d_a = TensorAccessorArgs<m_a.next_compile_time_args_offset()>();
    constexpr auto f_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<f_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto one_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto cst_a = TensorAccessorArgs<one_a.next_compile_time_args_offset()>();
    constexpr auto wr_a = TensorAccessorArgs<cst_a.next_compile_time_args_offset()>();
    const uint32_t x_addr = get_arg_val<uint32_t>(0), m_addr = get_arg_val<uint32_t>(1), d_addr = get_arg_val<uint32_t>(2);
    const uint32_t f_addr = get_arg_val<uint32_t>(3), g_addr = get_arg_val<uint32_t>(4), o_addr = get_arg_val<uint32_t>(5);
    const uint32_t one_addr = get_arg_val<uint32_t>(6), k = get_arg_val<uint32_t>(7), cst_addr = get_arg_val<uint32_t>(8);
    const uint32_t wr_addr = get_arg_val<uint32_t>(9);
    constexpr uint32_t T32 = 4096, T16 = 2048;
    const auto xx = TensorAccessor(x_a, x_addr, T32);
    const auto mm = TensorAccessor(m_a, m_addr, T32);
    const uint32_t c0 = k * PER;
    if constexpr (ROLE == 0) {
        const auto dd = TensorAccessor(d_a, d_addr, T16);
        const auto one = TensorAccessor(one_a, one_addr, T32);
        const auto cs = TensorAccessor(cst_a, cst_addr, T32);
        const auto wr = TensorAccessor(wr_a, wr_addr, T16);
        CircularBuffer ca(c_a), cd(c_d), cones(c_one), ccst(c_cst), ce(c_e), cw(c_w), cxm(c_xm);
        // phase A: [x ; m] tiles, rows 0 .. M-1 (fp32 rows of 64 B per face; rows >= M zero), down tiles
        ca.reserve_back(KPC);
        const uint32_t a0 = ca.get_write_ptr();
        zero_fill(a0, KPC, T32);
        for (uint32_t i = 0; i < KPC; i++) {
            const uint32_t t = k * KPC + i;
            const uint64_t src = t < HT ? xx.get_noc_addr(t) : mm.get_noc_addr(t - HT);
            noc_async_read(src, a0 + i * T32, M * 64);                // rows 0 .. M-1, cols 0-15 (face 0)
            noc_async_read(src + 1024, a0 + i * T32 + 1024, M * 64);  // cols 16-31 (face 1)
        }
        cd.reserve_back(2 * KPC);
        for (uint32_t i = 0; i < 2 * KPC; i++) noc_async_read(dd.get_noc_addr(2 * k * KPC + i), cd.get_write_ptr() + i * T16, T16);
        cones.reserve_back(2);
        noc_async_read(one.get_noc_addr(0), cones.get_write_ptr(), T32);
        noc_async_read(one.get_noc_addr(1), cones.get_write_ptr() + T32, T32);
        ccst.reserve_back(2);
        noc_async_read(cs.get_noc_addr(0), ccst.get_write_ptr(), T32);        // S
        noc_async_read(cs.get_noc_addr(1), ccst.get_write_ptr() + T32, T32);  // I
        noc_async_read_barrier();
        ca.push_back(KPC);
        cd.push_back(2 * KPC);
        cones.push_back(2);
        ccst.push_back(2);
        // phase B inputs independent of h: x / m tiles c0 .. (rows 0 .. M-1, rest zero), E_r, the row-replicated norm weight
        cxm.reserve_back(2 * PER);
        const uint32_t p0 = cxm.get_write_ptr();
        zero_fill(p0, 2 * PER, T32);
        for (uint32_t r = 0; r < PER; r++) {
            for (uint32_t h = 0; h < 2; h++) {
                noc_async_read(xx.get_noc_addr(c0 + r) + h * 1024, p0 + r * T32 + h * 1024, M * 64);
                noc_async_read(mm.get_noc_addr(c0 + r) + h * 1024, p0 + (PER + r) * T32 + h * 1024, M * 64);
            }
        }
        ce.reserve_back(PER);
        for (uint32_t r = 0; r < PER; r++) noc_async_read(cs.get_noc_addr(2 + r), ce.get_write_ptr() + r * T32, T32);
        cw.reserve_back(PER);
        for (uint32_t r = 0; r < PER; r++) noc_async_read(wr.get_noc_addr(c0 + r), cw.get_write_ptr() + r * T16, T16);
        noc_async_read_barrier();
        cxm.push_back(2 * PER);
        ce.push_back(PER);
        cw.push_back(PER);
    } else {
        CircularBuffer cpart(c_part), cg(c_g), cout(c_out), cfw(c_f), cgw(c_gw);
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM));
        constexpr uint32_t HALF = NC / 2;
        {   // phase B forget / gain tiles at the writer's start (as CTL_WFG)
            const auto ff = TensorAccessor(f_a, f_addr, WTB);
            const auto gg = TensorAccessor(g_a, g_addr, WTB);
            cfw.reserve_back(2 * PER);
            cgw.reserve_back(2 * PER);
            for (uint32_t j = 0; j < 2 * PER; j++) {
                const uint32_t page = (j % 2) * HT + c0 + j / 2;
                noc_async_read(ff.get_noc_addr(page), cfw.get_write_ptr() + j * WTB, WTB);
                noc_async_read(gg.get_noc_addr(page), cgw.get_write_ptr() + j * WTB, WTB);
            }
        }
        // G: 6 fp32 tiles (x: P0, P1, SS; m: P0, P1, SS); row 4 t + c = core c's row t, all other rows zero
        cg.reserve_back(6);
        const uint32_t g0 = cg.get_write_ptr();
        for (uint32_t t = 0; t < 6; t++) {
            if (4 * M < 32) zero_rows32(g0 + t * T32, 4 * M);   // rows 0 .. 4M-1 come from the cores
        }
        noc_async_read_barrier();
        cfw.push_back(2 * PER);
        cgw.push_back(2 * PER);
        cpart.wait_front(3);
        const uint32_t pp = cpart.get_read_ptr();
        const uint32_t set = k < HALF ? 0 : 3, row = k % HALF;
        for (uint32_t j = 0; j < NC; j++) {
            const uint32_t nx = get_arg_val<uint32_t>(10 + 2 * j), ny = get_arg_val<uint32_t>(11 + 2 * j);
            for (uint32_t t = 0; t < 3; t++) {
                for (uint32_t tk = 0; tk < M; tk++) {
                    const uint32_t r = 4 * tk + row;
                    for (uint32_t h = 0; h < 2; h++) {
                        noc_async_write(pp + t * T32 + roff32(tk, h), get_noc_addr(nx, ny, g0 + (set + t) * T32 + roff32(r, h)), 64);
                    }
                }
            }
        }
        noc_async_write_barrier();
        for (uint32_t j = 0; j < NC; j++) {
            const uint32_t nx = get_arg_val<uint32_t>(10 + 2 * j), ny = get_arg_val<uint32_t>(11 + 2 * j);
            noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(SEM)), 1);
        }
        cpart.pop_front(3);
        noc_semaphore_wait(sem, NC);
        noc_semaphore_set(sem, 0);
        cg.push_back(6);
        {   // second gather: row 0 of T (this core's sum of squares of out per token, tokens in columns) -> row k of G2
            CircularBuffer ct(c_t), cg2(c_g2);
            volatile tt_l1_ptr uint32_t* sem2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM2));
            cg2.reserve_back(1);
            const uint32_t q2 = cg2.get_write_ptr();
            zero_rows32(q2, NC);   // rows 0 .. NC-1 come from the cores
            noc_async_read_barrier();
            ct.wait_front(1);
            const uint32_t t0 = ct.get_read_ptr();
            for (uint32_t j = 0; j < NC; j++) {
                const uint32_t nx = get_arg_val<uint32_t>(10 + 2 * j), ny = get_arg_val<uint32_t>(11 + 2 * j);
                noc_async_write(t0, get_noc_addr(nx, ny, q2 + k * 64), 64);
                noc_async_write(t0 + 1024, get_noc_addr(nx, ny, q2 + 1024 + k * 64), 64);
            }
            noc_async_write_barrier();
            for (uint32_t j = 0; j < NC; j++) {
                const uint32_t nx = get_arg_val<uint32_t>(10 + 2 * j), ny = get_arg_val<uint32_t>(11 + 2 * j);
                noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(SEM2)), 1);
            }
            ct.pop_front(1);
            noc_semaphore_wait(sem2, NC);
            noc_semaphore_set(sem2, 0);
            cg2.push_back(1);
        }
        // output: row t of out tile r -> row base + t of output tile c0 + r (bf16)
        const auto oo = TensorAccessor(o_a, o_addr, T16);
        const uint32_t base = get_arg_val<uint32_t>(10 + 2 * NC);
        cout.wait_front(PER);
        const uint32_t q0 = cout.get_read_ptr();
        for (uint32_t r = 0; r < PER; r++) {
            for (uint32_t tk = 0; tk < M; tk++) {
                for (uint32_t h = 0; h < 2; h++) {
                    noc_async_write(q0 + r * T16 + roff16(tk, h), oo.get_noc_addr(c0 + r, roff16(base + tk, h)), 32);
                }
            }
        }
        noc_async_write_barrier();
        cout.pop_front(PER);
    }
}
