// SPDX-License-Identifier: Apache-2.0
// Writer for 110-core FusedQi21Swiglu: writes [1, 1, M, N] output tiles in IO_CHUNK bursts.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t t_start  = get_arg_val<uint32_t>(1);
    const uint32_t t_end    = get_arg_val<uint32_t>(2);

    constexpr uint32_t IO_CHUNK = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    const auto d_out = TensorAccessor(out_args, out_addr);

    constexpr uint32_t cb_out = 16;
    const uint32_t tile_bytes = get_tile_size(cb_out);

    for (uint32_t t = t_start; t < t_end; t += IO_CHUNK) {
        const uint32_t cnt = (t + IO_CHUNK <= t_end) ? IO_CHUNK : (t_end - t);
        cb_wait_front(cb_out, cnt);
        uint32_t l1_out = get_read_ptr(cb_out);
        for (uint32_t k = 0; k < cnt; ++k) {
            noc_async_write_page(t + k, d_out, l1_out + k * tile_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, cnt);
    }
    noc_async_write_barrier();
}
