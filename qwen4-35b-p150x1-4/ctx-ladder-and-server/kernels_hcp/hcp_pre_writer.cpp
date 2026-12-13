// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// p3_hc: 110-core fused prefill HC pre writer (batched 16-tile double-buffered bursts).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16, cb_hw = 17;
constexpr uint32_t TB = 2048;

void kernel_main() {
    constexpr uint32_t NT       = get_compile_time_arg_val(0);
    constexpr uint32_t KS       = get_compile_time_arg_val(1);
    constexpr uint32_t FUSE_INJ = get_compile_time_arg_val(2);
    constexpr uint32_t WRITE_H  = get_compile_time_arg_val(3);
    constexpr auto out_a        = TensorAccessorArgs<4>();
    constexpr auto hout_a       = TensorAccessorArgs<out_a.next_compile_time_args_offset()>();

    const uint32_t out_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t hout_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t u0        = get_arg_val<uint32_t>(0);
    const uint32_t u1        = get_arg_val<uint32_t>(1);

    const auto out = TensorAccessor(out_a, out_addr, TB);
    CircularBuffer cout(cb_out);

    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t r = u >> 2;
        const uint32_t j = u & 3;
        if constexpr (FUSE_INJ == 1 && WRITE_H == 1) {
            const auto hout = TensorAccessor(hout_a, hout_addr, TB);
            CircularBuffer chw(cb_hw);
            const uint32_t hbase = j * KS + r * NT;
            for (uint32_t b = 0; b < NT; b += 16) {
                chw.wait_front(16);
                const uint32_t p = chw.get_read_ptr();
                for (uint32_t k = 0; k < 16; k++) {
                    noc_async_write(p + k * TB, hout.get_noc_addr(hbase + b + k), TB);
                }
                noc_async_write_barrier();
                chw.pop_front(16);
            }
        }
        const uint32_t obase = u * NT;
        for (uint32_t b = 0; b < NT; b += 16) {
            cout.wait_front(16);
            const uint32_t p = cout.get_read_ptr();
            for (uint32_t k = 0; k < 16; k++) {
                noc_async_write(p + k * TB, out.get_noc_addr(obase + b + k), TB);
            }
            noc_async_write_barrier();
            cout.pop_front(16);
        }
    }
}
