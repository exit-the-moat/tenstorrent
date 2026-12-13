// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// PFL_SH_FAST: 110-core fused shared-expert gate (+ optional routed-expert add) reader (common_runtime_args).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_g = 0, cb_o = 1, cb_ex = 2;

void kernel_main() {
    constexpr uint32_t NT       = get_compile_time_arg_val(0);  // 64
    constexpr uint32_t NT_Y     = get_compile_time_arg_val(1);  // 33
    constexpr uint32_t GATE_COL = get_compile_time_arg_val(2);  // 32
    constexpr uint32_t HAS_ADD  = get_compile_time_arg_val(3);  // 0 or 1
    constexpr auto o_a  = TensorAccessorArgs<4>();
    constexpr auto y_a  = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto ex_a = TensorAccessorArgs<y_a.next_compile_time_args_offset()>();

    const uint32_t o_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t y_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t ex_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t u0      = get_arg_val<uint32_t>(0);
    const uint32_t u1      = get_arg_val<uint32_t>(1);

    constexpr uint32_t TB = 2048;
    constexpr uint32_t HALF_NT = NT / 2;
    constexpr uint32_t B = 8;

    const auto o  = TensorAccessor(o_a,  o_addr,  TB);
    const auto y  = TensorAccessor(y_a,  y_addr,  TB);
    const auto ex = TensorAccessor(ex_a, ex_addr, TB);

    CircularBuffer cg(cb_g), co(cb_o), cex(cb_ex);

    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t mt  = u >> 1;
        const uint32_t nt0 = (u & 1) * HALF_NT;

        cg.reserve_back(1);
        noc_async_read(y.get_noc_addr(mt * NT_Y + GATE_COL, 0), cg.get_write_ptr(), TB);
        noc_async_read_barrier();
        cg.push_back(1);

        const uint32_t row_base = mt * NT + nt0;
        for (uint32_t k = 0; k < HALF_NT; k += B) {
            co.reserve_back(B);
            const uint32_t po = co.get_write_ptr();
            if constexpr (HAS_ADD == 1) {
                cex.reserve_back(B);
                const uint32_t pe = cex.get_write_ptr();
                for (uint32_t i = 0; i < B; i++) {
                    const uint32_t tid = row_base + k + i;
                    noc_async_read(o.get_noc_addr(tid, 0), po + i * TB, TB);
                    noc_async_read(ex.get_noc_addr(tid, 0), pe + i * TB, TB);
                }
                noc_async_read_barrier();
                co.push_back(B);
                cex.push_back(B);
            } else {
                for (uint32_t i = 0; i < B; i++) {
                    noc_async_read(o.get_noc_addr(row_base + k + i, 0), po + i * TB, TB);
                }
                noc_async_read_barrier();
                co.push_back(B);
            }
        }
    }
}
