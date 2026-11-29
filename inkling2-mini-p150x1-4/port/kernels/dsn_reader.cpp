// SPDX-License-Identifier: Apache-2.0
// ink2 dsn: one decode row x a DRAM width-sharded weight (shard b = columns of DRAM bank b, row-major tiles inside the
// shard), several cores per bank, each owning a column sub-strip [nl0, nl0 + ntl) of one bank: no K split, no reduction.
// Reader: row 0 of the KT activation tiles into zeroed tiles (cb_x), then the weight strip in subblock-major order:
// for each subblock of SB columns, for each K row, the SB tiles of that row = ONE contiguous read inside the bank shard
// (rows batched RB at a time behind one barrier).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1;

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);    // weight columns (tiles) of the whole tensor
    constexpr uint32_t RB = get_compile_time_arg_val(2);    // K rows per barrier batch
    constexpr uint32_t WTB = get_compile_time_arg_val(3);   // weight tile bytes (1088 bf8)
    constexpr auto x_a = TensorAccessorArgs<4>();
    constexpr auto w_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(1), WTB);
    const uint32_t nl0 = get_arg_val<uint32_t>(2), ntl = get_arg_val<uint32_t>(3), SB = get_arg_val<uint32_t>(4);
    if (ntl == 0) {
        return;
    }
    // activation row 0
    CircularBuffer cx(cb_x);
    cx.reserve_back(KT);
    const uint32_t xb = cx.get_write_ptr();
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < KT * 2048; o += 512) {
        noc_async_read(zeros, xb + o, 512);
    }
    noc_async_read_barrier();
    for (uint32_t k = 0; k < KT; k++) {
        noc_async_read(xx.get_noc_addr(k, 0), xb + k * 2048, 32);
        noc_async_read(xx.get_noc_addr(k, 512), xb + k * 2048 + 512, 32);
    }
    noc_async_read_barrier();
    cx.push_back(KT);
    // weight strip, subblock-major
    CircularBuffer cw(cb_w);
    for (uint32_t s0 = 0; s0 < ntl; s0 += SB) {
        const uint32_t w = (ntl - s0) < SB ? (ntl - s0) : SB;
        for (uint32_t k0 = 0; k0 < KT; k0 += RB) {
            const uint32_t kr = (KT - k0) < RB ? (KT - k0) : RB;
            cw.reserve_back(kr * w);
            const uint32_t wb = cw.get_write_ptr();
            for (uint32_t r = 0; r < kr; r++) {
                noc_async_read(ww.get_noc_addr((k0 + r) * NT + nl0 + s0), wb + r * w * WTB, w * WTB);
            }
            noc_async_read_barrier();
            cw.push_back(kr * w);
        }
    }
}
