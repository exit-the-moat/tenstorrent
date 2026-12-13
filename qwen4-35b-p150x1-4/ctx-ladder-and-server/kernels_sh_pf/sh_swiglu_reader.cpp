// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// PFL_SH_FAST: 110-core fused shared-expert SwiGLU reader (common_runtime_args for zero-overhead dispatch).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_g = 0, cb_u = 1;

void kernel_main() {
    constexpr uint32_t NT_H = get_compile_time_arg_val(0);  // 16
    constexpr uint32_t NT_Y = get_compile_time_arg_val(1);  // 33
    constexpr auto y_a = TensorAccessorArgs<2>();

    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t t0     = get_arg_val<uint32_t>(0);
    const uint32_t t1     = get_arg_val<uint32_t>(1);

    constexpr uint32_t TB = 2048;
    const auto y = TensorAccessor(y_a, y_addr, TB);
    CircularBuffer cg(cb_g), cu(cb_u);

    constexpr uint32_t B = 8;
    for (uint32_t t = t0; t < t1; t += B) {
        const uint32_t b = (t1 - t) < B ? (t1 - t) : B;
        cg.reserve_back(b);
        cu.reserve_back(b);
        const uint32_t pg = cg.get_write_ptr();
        const uint32_t pu = cu.get_write_ptr();
        for (uint32_t i = 0; i < b; i++) {
            const uint32_t idx = t + i;
            const uint32_t mt = idx / NT_H;
            const uint32_t nt = idx - mt * NT_H;
            const uint32_t base = mt * NT_Y + nt;
            noc_async_read(y.get_noc_addr(base, 0), pg + i * TB, TB);
            noc_async_read(y.get_noc_addr(base + NT_H, 0), pu + i * TB, TB);
        }
        noc_async_read_barrier();
        cg.push_back(b);
        cu.push_back(b);
    }
}
