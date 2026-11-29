// SPDX-License-Identifier: Apache-2.0
// ink2: Inkling router selection, reader (one core): the router logits [1,1,1,E] fp32 and the selection bias
// [1,1,1,E] fp32, E/32 tiles each (row 0 only).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_l = 0, cb_b = 1;

void kernel_main() {
    constexpr uint32_t ET = get_compile_time_arg_val(0);
    constexpr auto l_a = TensorAccessorArgs<1>();
    constexpr auto b_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();
    const auto lg = TensorAccessor(l_a, get_arg_val<uint32_t>(0), 4096);
    const auto bs = TensorAccessor(b_a, get_arg_val<uint32_t>(1), 4096);
    CircularBuffer cl(cb_l), cb(cb_b);
    cl.reserve_back(ET);
    cb.reserve_back(ET);
    for (uint32_t j = 0; j < ET; j++) {
        noc_async_read(lg.get_noc_addr(j, 0), cl.get_write_ptr() + j * 4096, 4096);
        noc_async_read(bs.get_noc_addr(j, 0), cb.get_write_ptr() + j * 4096, 4096);
    }
    noc_async_read_barrier();
    cl.push_back(ET);
    cb.push_back(ET);
}
