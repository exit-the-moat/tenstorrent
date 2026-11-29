// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// ep5 tp4d (DF_DCONV=1): writer of one dynamic-conv application: the output tiles t0 .. t0 + tn - 1 of one core.
// Runtime args: out address, t0, tn.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr auto oa = TensorAccessorArgs<0>();
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t t0 = get_arg_val<uint32_t>(1);
    const uint32_t tn = get_arg_val<uint32_t>(2);
    constexpr uint32_t tb = 2048;
    const auto out = TensorAccessor(oa, o_addr, tb);
    CircularBuffer co(cb_out);
    for (uint32_t t = t0; t < t0 + tn; t++) {
        co.wait_front(1);
        noc_async_write(co.get_read_ptr(), out.get_noc_addr(t), tb);
        noc_async_write_barrier();
        co.pop_front(1);
    }
}
