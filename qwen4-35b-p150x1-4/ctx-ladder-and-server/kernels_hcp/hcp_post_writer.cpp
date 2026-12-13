// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// p3_hc: 110-core pipelined prefill HC post writer (batched 4-tile bursts + compact 128 KB inj_v).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16, cb_v = 17;
constexpr uint32_t TB = 2048;

void kernel_main() {
    constexpr uint32_t NT      = get_compile_time_arg_val(0);
    constexpr uint32_t COMBINE = get_compile_time_arg_val(1);
    constexpr auto mx_a        = TensorAccessorArgs<2>();
    constexpr auto iv_a        = TensorAccessorArgs<mx_a.next_compile_time_args_offset()>();

    const uint32_t mx_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t iv_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t u0      = get_arg_val<uint32_t>(0);
    const uint32_t u1      = get_arg_val<uint32_t>(1);

    const auto mx = TensorAccessor(mx_a, mx_addr, TB);
    CircularBuffer cout(cb_out);
    constexpr uint32_t HALF_NT = NT / 2;

    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t r = u >> 1;
        const uint32_t half = u & 1;
        const uint32_t t0 = half * HALF_NT;
        const uint32_t obase = r * NT + t0;

        if constexpr (COMBINE == 1) {
            if (half == 0) {
                const auto iv = TensorAccessor(iv_a, iv_addr, TB);
                CircularBuffer cv(cb_v);
                cv.wait_front(1);
                noc_async_write(cv.get_read_ptr(), iv.get_noc_addr(r), TB);
                noc_async_write_barrier();
                cv.pop_front(1);
            }
        }

        for (uint32_t i = 0; i < HALF_NT; i += 4) {
            cout.wait_front(4);
            const uint32_t p = cout.get_read_ptr();
            for (uint32_t k = 0; k < 4; k++) {
                noc_async_write(p + k * TB, mx.get_noc_addr(obase + i + k), TB);
            }
            noc_async_write_barrier();
            cout.pop_front(4);
        }
    }
}
