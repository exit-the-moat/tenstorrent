// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// PFL_SH_FAST: 110-core fused shared-expert gate (+ optional add ex) writer (common_runtime_args).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);  // 64
    constexpr auto out_a = TensorAccessorArgs<1>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t u0       = get_arg_val<uint32_t>(0);
    const uint32_t u1       = get_arg_val<uint32_t>(1);

    constexpr uint32_t TB = 2048;
    constexpr uint32_t HALF_NT = NT / 2;
    constexpr uint32_t B = 8;

    const auto out = TensorAccessor(out_a, out_addr, TB);
    CircularBuffer cout(cb_out);

    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t mt  = u >> 1;
        const uint32_t nt0 = (u & 1) * HALF_NT;
        const uint32_t row_base = mt * NT + nt0;
        for (uint32_t k = 0; k < HALF_NT; k += B) {
            cout.wait_front(B);
            const uint32_t p = cout.get_read_ptr();
            for (uint32_t i = 0; i < B; i++) {
                noc_async_write(p + i * TB, out.get_noc_addr(row_base + k + i, 0), TB);
            }
            noc_async_write_barrier();
            cout.pop_front(B);
        }
    }
}
