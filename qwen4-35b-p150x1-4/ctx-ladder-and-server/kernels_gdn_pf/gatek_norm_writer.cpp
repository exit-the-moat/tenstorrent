// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused 110-core GDN RMSNorm + output gate writer: writes 4 contiguous tiles per (r, h) to flat [1, T, Nv*128].
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t DT  = get_compile_time_arg_val(0); // 4
    constexpr uint32_t TBO = get_compile_time_arg_val(1); // 2048 bf16
    constexpr auto o_a = TensorAccessorArgs<2>();

    const uint32_t o_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t u0     = get_arg_val<uint32_t>(0);
    const uint32_t u1     = get_arg_val<uint32_t>(1);

    const auto out = TensorAccessor(o_a, o_addr, TBO);
    CircularBuffer cout(cb_out);
    for (uint32_t u = u0; u < u1; u++) {
        cout.wait_front(DT);
        const uint32_t p = cout.get_read_ptr();
        const uint32_t t_base = u * DT;
        for (uint32_t d = 0; d < DT; d++) {
            noc_async_write(p + d * TBO, out.get_noc_addr(t_base + d), TBO);
        }
        noc_async_write_barrier();
        cout.pop_front(DT);
    }
}
