// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// PFL_SH_V2: 110-core fused shared-expert SwiGLU writer -> bfloat8_b (1088 B/tile, 2x smaller DRAM!).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr auto a_a = TensorAccessorArgs<0>();
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t t0     = get_arg_val<uint32_t>(0);
    const uint32_t t1     = get_arg_val<uint32_t>(1);

    constexpr uint32_t TB = 1088;
    const auto a = TensorAccessor(a_a, a_addr, TB);
    CircularBuffer co(cb_out);

    constexpr uint32_t B = 8;
    for (uint32_t t = t0; t < t1; t += B) {
        const uint32_t b = (t1 - t) < B ? (t1 - t) : B;
        co.wait_front(b);
        const uint32_t p = co.get_read_ptr();
        for (uint32_t i = 0; i < b; i++) {
            noc_async_write(p + i * TB, a.get_noc_addr(t + i, 0), TB);
        }
        noc_async_write_barrier();
        co.pop_front(b);
    }
}
