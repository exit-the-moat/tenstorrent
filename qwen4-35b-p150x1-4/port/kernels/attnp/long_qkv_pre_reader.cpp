// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// long_qkv_pre_reader.cpp: Fused Long-Ctx QKV+gate+qi+ki pre-SDPA reader for DramLin(_pf_wall) output!
// _pf_wall layout in qkv [1, R, N_pad] (contiguous per-section, NOT interleaved):
//   Q_all    : base=0,                      STRIDE=8, NT=8  (NH heads, RMSNorm + 64-dim HF RoPE)
//   K_all    : base=NH*8,                   STRIDE=8, NT=8  (NKV heads, RMSNorm + 64-dim HF RoPE)
//   V_all    : base=(NH+NKV)*8,             STRIDE=8, NT=8  (NKV heads, bypass compute)
//   gate_all : base=(NH+2*NKV)*8,           STRIDE=8, NT=8  (NH heads, bypass compute)
//   qi       : base=(2*NH+2*NKV)*8,         STRIDE=4, NT=4  (IDXH=4 heads, RMSNorm + 64-dim HF RoPE)
//   ki       : base=(2*NH+2*NKV)*8 + 16,    STRIDE=4, NT=4  (1 head, bypass compute)
//
// Reads cos256/sin256 ([1, 1, R, 256] TILE) tiles 0..1 and broadcasts row `srow` to row 0 of cb_cs[0..3],
// matching LongStepViews without any extra device tensor upload!
//
// Compile-time args: [ROLE, NH, STRIDE, NT, acc(src), acc(w), acc(cos), acc(sin), acc(one), SRC_XT]
//   ROLE: 0=Q, 1=K, 2=V, 4=gate, 5=QI, 6=KI
// Per-core runtime args: [src_addr, w_addr, cos_addr, sin_addr, one_addr, base, srow, h0, hs]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_cs = 2, cb_ones = 3, cb_stage = 5, cb_out = 16;

constexpr uint32_t rowoff(uint32_t r, uint32_t c) {
    return (r >> 4) * 1024u + c * 512u + (r & 15u) * 32u;
}

void kernel_main() {
    constexpr uint32_t ROLE   = get_compile_time_arg_val(0);
    constexpr uint32_t NH     = get_compile_time_arg_val(1);
    constexpr uint32_t STRIDE = get_compile_time_arg_val(2);
    constexpr uint32_t NT     = get_compile_time_arg_val(3);
    constexpr auto src_a = TensorAccessorArgs<4>();
    constexpr auto w_a   = TensorAccessorArgs<src_a.next_compile_time_args_offset()>();
    constexpr auto cos_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto sin_a = TensorAccessorArgs<cos_a.next_compile_time_args_offset()>();
    constexpr auto one_a = TensorAccessorArgs<sin_a.next_compile_time_args_offset()>();
    constexpr uint32_t SRC_XT = get_compile_time_arg_val(one_a.next_compile_time_args_offset());

    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr   = get_arg_val<uint32_t>(1);
    const uint32_t cos_addr = get_arg_val<uint32_t>(2);
    const uint32_t sin_addr = get_arg_val<uint32_t>(3);
    const uint32_t one_addr = get_arg_val<uint32_t>(4);
    const uint32_t base     = get_arg_val<uint32_t>(5);
    const uint32_t srow     = get_arg_val<uint32_t>(6);
    const uint32_t h0       = get_arg_val<uint32_t>(7);
    const uint32_t hs       = get_arg_val<uint32_t>(8);
    (void)NH;

    constexpr uint32_t tb = 2048u;
    const auto src = TensorAccessor(src_a, src_addr, tb);
    Noc noc;

    constexpr bool HAS_COMPUTE = (ROLE == 0u || ROLE == 1u || ROLE == 5u);
    CircularBuffer cx(HAS_COMPUTE ? cb_x : cb_out);
    cx.reserve_back(NT);
    const uint32_t px = cx.get_write_ptr();
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t j = 0; j < NT; j++) {
        for (uint32_t q4 = 0; q4 < 4u; q4++) {
            noc_async_read(zeros, px + j * tb + q4 * 512u, 512u);
        }
    }

    CircularBuffer stg(cb_stage);
    stg.reserve_back(6);
    const uint32_t sb = stg.get_write_ptr();
    const uint32_t pr = (srow & ~1u), sr = (srow & 1u) * 32u;
    const uint32_t xt = (srow >> 5) * SRC_XT, prx = pr & 31u;
    for (uint32_t h = h0; h < h0 + hs; h++) {
        for (uint32_t j = 0; j < NT; j++) {
            const uint32_t page = base + h * STRIDE + j + xt;
            const uint32_t sl = sb + ((h - h0) * NT + j) * 128u;
            noc_async_read(src.get_noc_addr(page, rowoff(prx, 0)), sl, 64u);
            noc_async_read(src.get_noc_addr(page, rowoff(prx, 1)), sl + 64u, 64u);
        }
    }
    noc.async_read_barrier();
    for (uint32_t h = h0; h < h0 + hs; h++) {
        for (uint32_t j = 0; j < NT; j++) {
            const uint32_t sl = sb + ((h - h0) * NT + j) * 128u;
            noc_async_read(get_noc_addr(sl + sr),       px + j * tb + rowoff(h, 0), 32u);
            noc_async_read(get_noc_addr(sl + 64u + sr), px + j * tb + rowoff(h, 1), 32u);
        }
    }

    if constexpr (HAS_COMPUTE) {
        const auto w   = TensorAccessor(w_a, w_addr, tb);
        const auto cs  = TensorAccessor(cos_a, cos_addr, tb);
        const auto sn  = TensorAccessor(sin_a, sin_addr, tb);
        const auto one = TensorAccessor(one_a, one_addr, tb);
        CircularBuffer cw(cb_w), ccs(cb_cs), co(cb_ones);
        cw.reserve_back(NT);
        ccs.reserve_back(4);
        co.reserve_back(1);
        for (uint32_t j = 0; j < NT; j++) {
            noc.async_read(w, cw, tb, {.page_id = j}, {.offset_bytes = j * tb});
        }
        noc.async_read(cs, ccs, tb, {.page_id = 0}, {.offset_bytes = 0});
        noc.async_read(cs, ccs, tb, {.page_id = 1}, {.offset_bytes = tb});
        noc.async_read(sn, ccs, tb, {.page_id = 0}, {.offset_bytes = 2u * tb});
        noc.async_read(sn, ccs, tb, {.page_id = 1}, {.offset_bytes = 3u * tb});
        noc.async_read(one, co, tb, {.page_id = 0}, {.offset_bytes = 0});
        noc.async_read_barrier();
        if (srow > 0u) {
            const uint32_t pcs = ccs.get_write_ptr();
            const uint32_t ro0 = rowoff(srow, 0);
            const uint32_t ro1 = rowoff(srow, 1);
            for (uint32_t t = 0; t < 4u; t++) {
                const uint32_t pt = pcs + t * tb;
                noc_async_read(get_noc_addr(pt + ro0), pt,        32u);
                noc_async_read(get_noc_addr(pt + ro1), pt + 512u, 32u);
            }
            noc.async_read_barrier();
        }
        cx.push_back(NT);
        cw.push_back(NT);
        ccs.push_back(4);
        co.push_back(1);
    } else {
        noc.async_read_barrier();
        cx.push_back(NT);
    }
}
