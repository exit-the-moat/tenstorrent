// SPDX-License-Identifier: Apache-2.0
// bsfp4 K1b: head-major -> token-major tile copy: o [1, NH, M, HD] (TILE) -> y [1, 1, M, NH * HD] (TILE):
// y tile (r, h * CT + c) = o tile (h * MT + r) * CT + c (CT = HD / 32). Pure tile moves (the values are untouched).
// Jobs = output tiles, consecutive per core; one reader + one writer through cb 0.
// Compile args: role, MT, CT, NH, page bytes, accessors o, y. Runtime args: nj, t0, o, y.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t MT = get_compile_time_arg_val(1);
    constexpr uint32_t CT = get_compile_time_arg_val(2);
    constexpr uint32_t NH = get_compile_time_arg_val(3);
    constexpr uint32_t PB = get_compile_time_arg_val(4);
    constexpr auto o_a = TensorAccessorArgs<5>();
    constexpr auto y_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const uint32_t nj = get_arg_val<uint32_t>(0), t0 = get_arg_val<uint32_t>(1);
    CircularBuffer c0(0);
    if (ROLE == 0) {
        const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(2), PB);
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t t = t0 + q, r = t / (NH * CT), hc = t % (NH * CT), h = hc / CT, c = hc % CT;
            c0.reserve_back(1);
            noc_async_read(o.get_noc_addr((h * MT + r) * CT + c, 0), c0.get_write_ptr(), PB);
            noc_async_read_barrier();
            c0.push_back(1);
        }
    } else {
        const auto y = TensorAccessor(y_a, get_arg_val<uint32_t>(3), PB);
        for (uint32_t q = 0; q < nj; q++) {
            c0.wait_front(1);
            noc_async_write(c0.get_read_ptr(), y.get_noc_addr(t0 + q, 0), PB);
            noc_async_write_barrier();
            c0.pop_front(1);
        }
    }
}
