// SPDX-License-Identifier: Apache-2.0
// Reader for 110-core FusedQi21Swiglu: reads interleaved [gate, up] tile pairs [1, 1, M, 2*N] in IO_CHUNK bursts.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t t_start = get_arg_val<uint32_t>(1);
    const uint32_t t_end   = get_arg_val<uint32_t>(2);

    constexpr uint32_t IO_CHUNK = get_compile_time_arg_val(0);
    constexpr auto in_args = TensorAccessorArgs<1>();
    const auto s_in = TensorAccessor(in_args, in_addr);

    constexpr uint32_t cb_in = 0;
    const uint32_t tile_bytes = get_tile_size(cb_in);

    for (uint32_t t = t_start; t < t_end; t += IO_CHUNK) {
        const uint32_t cnt = (t + IO_CHUNK <= t_end) ? IO_CHUNK : (t_end - t);
        const uint32_t in_cnt = cnt * 2u;
        const uint32_t base = t * 2u;

        cb_reserve_back(cb_in, in_cnt);
        uint32_t l1_in = get_write_ptr(cb_in);
        for (uint32_t k = 0; k < in_cnt; ++k) {
            noc_async_read_page(base + k, s_in, l1_in + k * tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, in_cnt);
    }
}
