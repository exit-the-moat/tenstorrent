// SPDX-License-Identifier: Apache-2.0
// ink2 S146 OGate data movement. Output tile j of out [1, 1, M, NH * HD] = (row tile r, head h, column tile d):
// ROLE 0 reads o tile (h * MT + r) * CT + d of the attention output o [1, NH, M, HD] (bsfp4's TPerm mapping) and the
// gate tile r * YT + G0T + h * CT + d of the projection output y [1, 1, M, Y] (the gate columns, no slice);
// ROLE 1 writes out tile r * (NH * CT) + h * CT + d. Runtime args: n, j0, o, y, out.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t MT = get_compile_time_arg_val(1);
    constexpr uint32_t CT = get_compile_time_arg_val(2);
    constexpr uint32_t NH = get_compile_time_arg_val(3);
    constexpr uint32_t YT = get_compile_time_arg_val(4);
    constexpr uint32_t G0T = get_compile_time_arg_val(5);
    constexpr auto o_a = TensorAccessorArgs<6>();
    constexpr auto y_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto w_a = TensorAccessorArgs<y_a.next_compile_time_args_offset()>();
    const uint32_t n = get_arg_val<uint32_t>(0), j0 = get_arg_val<uint32_t>(1);
    constexpr uint32_t HC = NH * CT;
    if constexpr (ROLE == 0) {
        const auto oa = TensorAccessor(o_a, get_arg_val<uint32_t>(2), 2048);
        const auto ya = TensorAccessor(y_a, get_arg_val<uint32_t>(3), 2048);
        CircularBuffer co(0), cg(1);
        for (uint32_t k = 0; k < n; k++) {
            const uint32_t j = j0 + k, r = j / HC, hc = j % HC, h = hc / CT, d = hc % CT;
            co.reserve_back(1);
            cg.reserve_back(1);
            noc_async_read(oa.get_noc_addr((h * MT + r) * CT + d, 0), co.get_write_ptr(), 2048);
            noc_async_read(ya.get_noc_addr(r * YT + G0T + hc, 0), cg.get_write_ptr(), 2048);
            noc_async_read_barrier();
            co.push_back(1);
            cg.push_back(1);
        }
    } else {
        const auto wa = TensorAccessor(w_a, get_arg_val<uint32_t>(4), 2048);
        CircularBuffer cw(16);
        for (uint32_t k = 0; k < n; k++) {
            cw.wait_front(1);
            noc_async_write(cw.get_read_ptr(), wa.get_noc_addr(j0 + k, 0), 2048);
            noc_async_write_barrier();
            cw.pop_front(1);
        }
    }
}
