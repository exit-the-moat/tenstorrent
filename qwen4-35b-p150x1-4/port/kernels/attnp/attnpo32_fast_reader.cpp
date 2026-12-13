// SPDX-License-Identifier: Apache-2.0
// attnpo32_fast_reader.cpp: 64-core (4 row-chunks x 2 head-groups x 8 col-tiles) post-SDPA reader for M=32!
// Reuses unmodified attnpo8_compute.cpp with R_CHUNK=8.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_a = 0, cb_g = 1;

void kernel_main() {
    constexpr uint32_t R_CHUNK = get_compile_time_arg_val(0);  // 8
    constexpr auto a_a = TensorAccessorArgs<1>();
    constexpr auto g_a = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    const uint32_t j      = get_arg_val<uint32_t>(0);
    const uint32_t r0     = get_arg_val<uint32_t>(1);  // 0, 8, 16, or 24
    const uint32_t a_addr = get_arg_val<uint32_t>(2);
    const uint32_t g_addr = get_arg_val<uint32_t>(3);

    constexpr uint32_t tb = 2048;
    const auto a = TensorAccessor(a_a, a_addr, tb);
    const auto g = TensorAccessor(g_a, g_addr, tb);
    Noc noc;
    CircularBuffer ca(cb_a), cg(cb_g);
    for (uint32_t r = 0; r < R_CHUNK; r++) {
        const uint32_t pg = (r0 + r) * 8 + j;
        ca.reserve_back(1);
        cg.reserve_back(1);
        noc.async_read(a, ca, tb, {.page_id = pg}, {.offset_bytes = 0});
        noc.async_read(g, cg, tb, {.page_id = pg}, {.offset_bytes = 0});
        noc.async_read_barrier();
        ca.push_back(1);
        cg.push_back(1);
    }
}
