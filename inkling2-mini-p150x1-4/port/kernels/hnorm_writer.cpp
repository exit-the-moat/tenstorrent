// SPDX-License-Identifier: Apache-2.0
// ink2: per-head norm, writer: NT output tiles.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t OTB = get_compile_time_arg_val(1);
    constexpr auto o_a = TensorAccessorArgs<2>();
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(0), OTB);
    CircularBuffer co(cb_out);
    co.wait_front(NT);
    for (uint32_t j = 0; j < NT; j++) {
        noc_async_write(co.get_read_ptr() + j * OTB, o.get_noc_addr(j, 0), OTB);
    }
    noc_async_write_barrier();
    co.pop_front(NT);
}
