// SPDX-License-Identifier: Apache-2.0
// ink2 S89: SGateM writer for a stream of a batched pass: rows 0 .. M-1 of each output tile -> rows orb .. orb+M-1 of
// the shared [1, 1, 32, NH * 128] tile (other streams' rows untouched). From sgate_writer.cpp.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t OTB = get_compile_time_arg_val(0);
    constexpr uint32_t M = get_compile_time_arg_val(1);
    constexpr auto o_a = TensorAccessorArgs<2>();
    const uint32_t j0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(2), OTB);
    const uint32_t orb = get_arg_val<uint32_t>(3);
    constexpr uint32_t ROW = OTB / 64, FACE = OTB / 4;
    CircularBuffer co(16);
    for (uint32_t k = 0; k < n; k++) {
        co.wait_front(1);
        const uint32_t src = co.get_read_ptr();
        for (uint32_t h = 0; h < 2; h++) {
            for (uint32_t r = 0; r < M;) {
                const uint32_t dr = orb + r, seg = (M - r) < (16 - (dr & 15)) ? (M - r) : (16 - (dr & 15));
                noc_async_write(src + (r >> 4) * 2 * FACE + h * FACE + (r & 15) * ROW, o.get_noc_addr(j0 + k, (dr >> 4) * 2 * FACE + h * FACE + (dr & 15) * ROW), seg * ROW);
                r += seg;
            }
        }
        noc_async_write_barrier();
        co.pop_front(1);
    }
}
