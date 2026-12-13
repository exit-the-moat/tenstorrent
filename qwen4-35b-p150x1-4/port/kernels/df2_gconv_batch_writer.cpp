// SPDX-License-Identifier: Apache-2.0
// df2_gconv_batch_writer.cpp: writes core c's NT_M full 32x32 output tiles [1, 1, 32*NT_M, 2048].
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t NT_M = get_compile_time_arg_val(0);
    constexpr auto oa = TensorAccessorArgs<1>();
    const uint32_t c        = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t tb = 2048;
    const auto oo = TensorAccessor(oa, out_addr, tb);
    CircularBuffer co(cb_out);
    for (uint32_t tm = 0; tm < NT_M; tm++) {
        co.wait_front(1);
        noc_async_write(co.get_read_ptr(), oo.get_noc_addr(tm * 64 + c), tb);
        noc_async_write_barrier();
        co.pop_front(1);
    }
}
