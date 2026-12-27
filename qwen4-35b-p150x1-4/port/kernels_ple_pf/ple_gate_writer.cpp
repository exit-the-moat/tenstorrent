// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// PFL_PLE_FAST: 110-core fused PLE gate + rms_norm(gv)*wc writer.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_gvn = 16, cb_gate = 17;

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);  // 64
    constexpr auto gvn_a  = TensorAccessorArgs<2>();
    constexpr auto gate_a = TensorAccessorArgs<gvn_a.next_compile_time_args_offset()>();

    const uint32_t gvn_addr  = get_arg_val<uint32_t>(0);
    const uint32_t gate_addr = get_arg_val<uint32_t>(1);
    const uint32_t u0        = get_arg_val<uint32_t>(2);
    const uint32_t u1        = get_arg_val<uint32_t>(3);

    constexpr uint32_t TB = 2048;
    constexpr uint32_t B = 8;
    const auto gvnt  = TensorAccessor(gvn_a,  gvn_addr,  TB);
    const auto gatet = TensorAccessor(gate_a, gate_addr, TB);

    CircularBuffer cgvn(cb_gvn), cgate(cb_gate);

    for (uint32_t u = u0; u < u1; u++) {
        cgate.wait_front(1);
        noc_async_write(cgate.get_read_ptr(), gatet.get_noc_addr(u, 0), TB);
        noc_async_write_barrier();
        cgate.pop_front(1);

        const uint32_t row_base = u * NT;
        for (uint32_t b = 0; b < NT; b += B) {
            cgvn.wait_front(B);
            const uint32_t p = cgvn.get_read_ptr();
            for (uint32_t i = 0; i < B; i++) {
                noc_async_write(p + i * TB, gvnt.get_noc_addr(row_base + b + i, 0), TB);
            }
            noc_async_write_barrier();
            cgvn.pop_front(B);
        }
    }
}
