// SPDX-License-Identifier: Apache-2.0
// bsfp4 S56 HNormM reader: per-head norms for the M tokens of a verify pass. X is the M-row projection output
// [1, 1, M, *] bf16 (rows = tokens); output row q (< 32) of this job takes the W values of (token t_q, head h_q), given
// by the fixed-length row map (runtime args 5 .. 36: t << 8 | h, 0xFFFF = empty row). The tiles are laid out exactly
// as hnorm_reader.cpp's plain mode (rows = heads), which is bitwise equal to the decode's packed flat mode (S56 probe),
// so the unchanged hnorm_compute.cpp gives every row bitwise.
//   W = 128 (NT = 4): row q, part c = row t of tile p0 + 4h + c (64-byte aligned staging reads, 32-byte L1 copies).
//   W = 16 (NT = 1):  row q = face (h % 2) of row t of tile p0 + h / 2, columns 0..15.
// The scale (HAS_S) is this job's prebuilt [32, W] fp32 tile set (row q = the scale of head h_q).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_s = 1, cb_ones = 2, cb_m = 3, cb_stg = 4;

inline uint32_t rowoff16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }  // bf16 row r, face 0 / 2

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_S = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_M = get_compile_time_arg_val(2);
    constexpr uint32_t W = get_compile_time_arg_val(3);
    constexpr auto x_a = TensorAccessorArgs<4>();
    constexpr auto s_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto m_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
    const auto s = TensorAccessor(s_a, get_arg_val<uint32_t>(1), 4096);
    const auto one = TensorAccessor(o_a, get_arg_val<uint32_t>(2), 2048);
    const auto m = TensorAccessor(m_a, get_arg_val<uint32_t>(3), 2048);
    const uint32_t p0 = get_arg_val<uint32_t>(4);
    const uint32_t xr0 = get_arg_val<uint32_t>(37);   // ink2 S98: x row base (token t -> row xr0 + t)
    CircularBuffer cx(cb_x), cs(cb_s), co(cb_ones), cm(cb_m);
    cx.reserve_back(NT);
    const uint32_t xb = cx.get_write_ptr();
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < NT * 2048; o += 512) noc_async_read(zeros, xb + o, 512);
    CircularBuffer cst(cb_stg);
    cst.reserve_back(1);
    const uint32_t stg = cst.get_write_ptr();
    noc_async_read_barrier();
    // staging: 64-byte aligned pieces holding row t (rows t & ~1, t | 1 of a face), then the 32-byte copies
    for (uint32_t q = 0; q < 32; q++) {
        const uint32_t e = get_arg_val<uint32_t>(5 + q);
        if (e == 0xFFFFu) continue;
        const uint32_t t = (e >> 8) + xr0, h = e & 0xFF, ro = t < 16 ? (t & ~1u) * 32 : 1024 + ((t - 16) & ~1u) * 32;
        if constexpr (W == 128) {
            for (uint32_t c = 0; c < 4; c++) {
                const uint32_t pg = p0 + 4 * h + c, sp = stg + (q * 4 + c) * 128;
                noc_async_read(x.get_noc_addr(pg, ro), sp, 64);
                noc_async_read(x.get_noc_addr(pg, 512 + ro), sp + 64, 64);
            }
        } else {
            noc_async_read(x.get_noc_addr(p0 + h / 2, (h % 2) * 512 + ro), stg + q * 128, 64);
        }
    }
    noc_async_read_barrier();
    for (uint32_t q = 0; q < 32; q++) {
        const uint32_t e = get_arg_val<uint32_t>(5 + q);
        if (e == 0xFFFFu) continue;
        const uint32_t t = (e >> 8) + xr0, odd = (t & 1) * 32;
        if constexpr (W == 128) {
            for (uint32_t c = 0; c < 4; c++) {
                const uint32_t sp = stg + (q * 4 + c) * 128, dst = xb + c * 2048 + rowoff16(q);
                noc_async_read(get_noc_addr(sp + odd), dst, 32);
                noc_async_read(get_noc_addr(sp + 64 + odd), dst + 512, 32);
            }
        } else {
            noc_async_read(get_noc_addr(stg + q * 128 + odd), xb + rowoff16(q), 32);
        }
    }
    if constexpr (HAS_S) {
        cs.reserve_back(NT);
        for (uint32_t j = 0; j < NT; j++) noc_async_read(s.get_noc_addr(j, 0), cs.get_write_ptr() + j * 4096, 4096);
    }
    co.reserve_back(1);
    noc_async_read(one.get_noc_addr(0, 0), co.get_write_ptr(), 2048);
    if constexpr (HAS_M) {
        cm.reserve_back(1);
        noc_async_read(m.get_noc_addr(0, 0), cm.get_write_ptr(), 2048);
    }
    noc_async_read_barrier();
    cx.push_back(NT);
    if constexpr (HAS_S) cs.push_back(NT);
    co.push_back(1);
    if constexpr (HAS_M) cm.push_back(1);
}
