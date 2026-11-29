// SPDX-License-Identifier: Apache-2.0
// ink2 dsn writer: the strip's output tiles (bf16) to out tile nl0 + j of [1,1,1,NT*32].
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr auto o_a = TensorAccessorArgs<0>();
    const auto oo = TensorAccessor(o_a, get_arg_val<uint32_t>(0), 2048);
    const uint32_t nl0 = get_arg_val<uint32_t>(1), ntl = get_arg_val<uint32_t>(2), SB = get_arg_val<uint32_t>(3);
    CircularBuffer co(cb_out);
    for (uint32_t s0 = 0; s0 < ntl; s0 += SB) {
        co.wait_front(SB);
        const uint32_t b = co.get_read_ptr();
        for (uint32_t j = 0; j < SB; j++) {
            noc_async_write(b + j * 2048, oo.get_noc_addr(nl0 + s0 + j), 2048);
        }
        noc_async_write_barrier();
        co.pop_front(SB);
    }
}
