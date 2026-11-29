// SPDX-License-Identifier: Apache-2.0
// ink2 S124 ConvPF writer: output tile (t, c) of [1, 1, M, C] bf16, in the reader's order (channel-major).
// Runtime args: out, nch, channels (x CMAX).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t XW = get_compile_time_arg_val(1);
    constexpr auto o_a = TensorAccessorArgs<2>();
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(0), 2048);
    const uint32_t nch = get_arg_val<uint32_t>(1);
    CircularBuffer co(cb_out);
    for (uint32_t ci_ = 0; ci_ < nch; ci_++) {
        const uint32_t c = get_arg_val<uint32_t>(2 + ci_);
        for (uint32_t t = 0; t < MT; t++) {
            co.wait_front(1);
            noc_async_write(co.get_read_ptr(), o.get_noc_addr(t * XW + c, 0), 2048);
            noc_async_writes_flushed();
            co.pop_front(1);
        }
    }
    noc_async_write_barrier();
}
