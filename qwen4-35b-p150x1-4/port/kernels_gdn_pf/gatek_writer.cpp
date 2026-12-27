// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from tt-kernels/gdn_prefill/qwen38/kernels/gatek_writer.cpp:
// GDN prefill output gate, writer: supports bf16 (TBO=2048) or fp32 (TBO=4096) output tiles.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t TBO = get_compile_time_arg_val(0);
    constexpr auto o_a = TensorAccessorArgs<1>();
    const uint32_t o_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t t0 = get_arg_val<uint32_t>(0);
    const uint32_t t1 = get_arg_val<uint32_t>(1);
    const auto o = TensorAccessor(o_a, o_addr, TBO);
    CircularBuffer co(cb_out);
    constexpr uint32_t G = 4;
    for (uint32_t t = t0; t < t1; t += G) {
        const uint32_t g = (t1 - t) < G ? (t1 - t) : G;
        co.wait_front(g);
        const uint32_t p = co.get_read_ptr();
        for (uint32_t i = 0; i < g; i++) {
            noc_async_write(p + i * TBO, o.get_noc_addr(t + i, 0), TBO);
        }
        noc_async_write_barrier();
        co.pop_front(g);
    }
}
