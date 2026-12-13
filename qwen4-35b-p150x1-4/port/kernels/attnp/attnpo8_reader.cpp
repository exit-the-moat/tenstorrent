// SPDX-License-Identifier: Apache-2.0
// attnpo8_reader.cpp: R-row batched post-SDPA reader (8 cores j=0..7).
// Loops b = 0..R-1, reading tile b*8 + j of SDPA output [1, R, NH, 256] and packed gate [1, R, NH, 256].
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_a = 0, cb_g = 1;

void kernel_main() {
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr auto a_a = TensorAccessorArgs<1>();
    constexpr auto g_a = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    const uint32_t j = get_arg_val<uint32_t>(0);
    const uint32_t a_addr = get_arg_val<uint32_t>(1);
    const uint32_t g_addr = get_arg_val<uint32_t>(2);
    constexpr uint32_t tb = 2048;
    const auto a = TensorAccessor(a_a, a_addr, tb);
    const auto g = TensorAccessor(g_a, g_addr, tb);
    Noc noc;
    CircularBuffer ca(cb_a), cg(cb_g);
    for (uint32_t b = 0; b < R; b++) {
        ca.reserve_back(1);
        cg.reserve_back(1);
        noc.async_read(a, ca, tb, {.page_id = b * 8 + j}, {.offset_bytes = 0});
        noc.async_read(g, cg, tb, {.page_id = b * 8 + j}, {.offset_bytes = 0});
        noc.async_read_barrier();
        ca.push_back(1);
        cg.push_back(1);
    }
}
