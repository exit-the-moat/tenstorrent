// SPDX-License-Identifier: Apache-2.0
// bsfp4 S70 HNormMP reader: the decode's packed per-head norm (hnorm_reader.cpp HN_PACK + HN_SPACK, W = 128) for up to
// 4 (token, head) rows of an M-row projection output X [1, 1, M, *] bf16 (rows = tokens): packed row 4c + k = part c
// (columns 32c .. 32c + 31) of entry k = (token t_k, head h_k), read from row t_k of tile p0 + 4 h_k + c. The unchanged
// hnorm_compute.cpp (HN_PACK) then computes every row exactly as the decode does for that head.
// Runtime args: x, s (prebuilt packed fp32 scale tiles, page = core index), ones, p0, core index, 4 entries (t << 8 | h,
// 0xFFFF = empty).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_s = 1, cb_ones = 2, cb_stg = 4;

inline uint32_t rowoff16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }  // bf16 row r, face 0 / 2

void kernel_main() {
    constexpr auto x_a = TensorAccessorArgs<0>();
    constexpr auto s_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
    const auto s = TensorAccessor(s_a, get_arg_val<uint32_t>(1), 4096);
    const auto one = TensorAccessor(o_a, get_arg_val<uint32_t>(2), 2048);
    const uint32_t p0 = get_arg_val<uint32_t>(3);
    const uint32_t ci = get_arg_val<uint32_t>(4);
    CircularBuffer cx(cb_x), cs(cb_s), co(cb_ones), cst(cb_stg);
    cx.reserve_back(1);
    cs.reserve_back(1);
    cst.reserve_back(1);
    const uint32_t xb = cx.get_write_ptr(), sb = cs.get_write_ptr(), stg = cst.get_write_ptr();
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    noc_async_read(s.get_noc_addr(ci, 0), sb, 4096);
    for (uint32_t o = 0; o < 2048; o += 512) noc_async_read(zeros, xb + o, 512);
    noc_async_read_barrier();
    for (uint32_t k = 0; k < 4; k++) {
        const uint32_t e = get_arg_val<uint32_t>(5 + k);
        if (e == 0xFFFFu) continue;
        const uint32_t t = e >> 8, h = e & 0xFF, te = t & ~1u, ro = te < 16 ? te * 32 : 1024 + (te - 16) * 32;   // S89: rows >= 16
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t pg = p0 + 4 * h + c, sp = stg + (k * 4 + c) * 128;
            noc_async_read(x.get_noc_addr(pg, ro), sp, 64);
            noc_async_read(x.get_noc_addr(pg, 512 + ro), sp + 64, 64);
        }
    }
    noc_async_read_barrier();
    for (uint32_t k = 0; k < 4; k++) {
        const uint32_t e = get_arg_val<uint32_t>(5 + k);
        if (e == 0xFFFFu) continue;
        const uint32_t odd = ((e >> 8) & 1) * 32;
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t sp = stg + (k * 4 + c) * 128, dst = xb + rowoff16(4 * c + k);
            noc_async_read(get_noc_addr(sp + odd), dst, 32);
            noc_async_read(get_noc_addr(sp + 64 + odd), dst + 512, 32);
        }
    }
    co.reserve_back(1);
    noc_async_read(one.get_noc_addr(0, 0), co.get_write_ptr(), 2048);
    noc_async_read_barrier();
    cx.push_back(1);
    cs.push_back(1);
    co.push_back(1);
}
