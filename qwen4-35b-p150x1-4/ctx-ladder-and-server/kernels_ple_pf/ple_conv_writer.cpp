// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// PFL_PLE_FAST: 110-core fused PLE conv + residual add writer (4-tile bursts + common_runtime_args).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);  // 64
    constexpr auto out_a  = TensorAccessorArgs<2>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t u0       = get_arg_val<uint32_t>(0);
    const uint32_t u1       = get_arg_val<uint32_t>(1);

    constexpr uint32_t TB = 2048;
    constexpr uint32_t B = 4;
    const auto out = TensorAccessor(out_a, out_addr, TB);
    CircularBuffer cout(cb_out);

    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t j  = u / NT;
        const uint32_t nt = u - j * NT;
        const uint32_t j_off = j * MT * NT + nt;
        for (uint32_t mt = 0; mt < MT; mt += B) {
            const uint32_t b = (MT - mt) < B ? (MT - mt) : B;
            cout.wait_front(b);
            const uint32_t p = cout.get_read_ptr();
            for (uint32_t i = 0; i < b; i++) {
                noc_async_write(p + i * TB, out.get_noc_addr(j_off + (mt + i) * NT, 0), TB);
            }
            noc_async_write_barrier();
            cout.pop_front(b);
        }
    }
}
