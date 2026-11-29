// SPDX-License-Identifier: Apache-2.0
// ink2: attention output gate, writer: output [1,1,1,NH*128] bf16, whole tiles.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t OTB = get_compile_time_arg_val(0);
    constexpr auto o_a = TensorAccessorArgs<1>();
    const uint32_t j0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(2), OTB);
    CircularBuffer co(cb_out);
    for (uint32_t k = 0; k < n; k++) {
        co.wait_front(1);
        noc_async_write(co.get_read_ptr(), o.get_noc_addr(j0 + k, 0), OTB);
        noc_async_write_barrier();
        co.pop_front(1);
    }
    // megakernel flag (args 3 = semaphore id, 4 = consumer count, then x/y pairs): bump it on each consumer core
    const uint32_t ssem = get_arg_val<uint32_t>(3), ncons = get_arg_val<uint32_t>(4);
    for (uint32_t c = 0; c < ncons; c++) {
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(5 + 2 * c), get_arg_val<uint32_t>(6 + 2 * c), get_semaphore(ssem)), 1);
    }
    noc_async_atomic_barrier();
}
