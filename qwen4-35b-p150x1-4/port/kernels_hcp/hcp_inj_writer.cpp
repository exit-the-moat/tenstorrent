// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// p3_hc: 110-core pipelined standalone prefill inject writer (batched 8-tile bursts).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;
constexpr uint32_t TB = 2048;

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t KS = get_compile_time_arg_val(1);
    constexpr auto ho_a   = TensorAccessorArgs<2>();

    const uint32_t ho_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t u0      = get_arg_val<uint32_t>(0);
    const uint32_t u1      = get_arg_val<uint32_t>(1);

    const auto ho = TensorAccessor(ho_a, ho_addr, TB);
    CircularBuffer cout(cb_out);
    constexpr uint32_t HALF_NT = NT / 2;

    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t r = u >> 1;
        const uint32_t half = u & 1;
        const uint32_t t0 = half * HALF_NT;
        for (uint32_t j = 0; j < 4; j++) {
            const uint32_t hbase = j * KS + r * NT + t0;
            for (uint32_t b = 0; b < HALF_NT; b += 8) {
                cout.wait_front(8);
                const uint32_t p = cout.get_read_ptr();
                for (uint32_t k = 0; k < 8; k++) {
                    noc_async_write(p + k * TB, ho.get_noc_addr(hbase + b + k), TB);
                }
                noc_async_write_barrier();
                cout.pop_front(8);
            }
        }
    }
}
