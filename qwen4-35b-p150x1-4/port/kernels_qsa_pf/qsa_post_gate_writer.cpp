// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_post_gate_writer.cpp: writes gated output [1, 1, S, NH*256] bf8_b (8 tiles/unit).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t NH = get_compile_time_arg_val(0);
    constexpr auto out_a = TensorAccessorArgs<1>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    if (nu == 0) return;

    constexpr uint32_t cb_out = 16;
    const uint32_t pg = get_tile_size(cb_out);
    const auto out_acc = TensorAccessor(out_a, out_addr, pg);

    for (uint32_t i = 0; i < nu; i++) {
        const uint32_t u = u0 + i;
        cb_wait_front(cb_out, 8);
        const uint32_t p = get_read_ptr(cb_out);
        const uint32_t base = u * 8;
        for (uint32_t d = 0; d < 8; d++) {
            noc_async_write_page(base + d, out_acc, p + d * pg);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 8);
    }
}
