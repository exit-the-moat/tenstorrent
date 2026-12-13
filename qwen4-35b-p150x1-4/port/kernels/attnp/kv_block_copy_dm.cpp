// SPDX-License-Identifier: Apache-2.0
// kv_block_copy_dm.cpp: 32-core raw tile-page DMA copy for DevicePagedKVPool (write_prefill_blocks & on-card COW).
// Dtype-agnostic: copies NT_BLK pages of PAGE_B bytes (2048 for bf16, 1088 for bf8) from src[src_t0 + i] -> dst[dst_t0 + i].
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_buf = 0;

void kernel_main() {
    constexpr uint32_t PAGE_B = get_compile_time_arg_val(0);
    constexpr auto sa = TensorAccessorArgs<1>();
    constexpr auto da = TensorAccessorArgs<sa.next_compile_time_args_offset()>();

    const uint32_t tid    = get_arg_val<uint32_t>(0);
    const uint32_t s_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t d_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t src_t0 = get_common_arg_val<uint32_t>(2);
    const uint32_t dst_t0 = get_common_arg_val<uint32_t>(3);

    const auto src = TensorAccessor(sa, s_addr, PAGE_B);
    const auto dst = TensorAccessor(da, d_addr, PAGE_B);

    const uint32_t p = CircularBuffer(cb_buf).get_write_ptr();
    noc_async_read(src.get_noc_addr(src_t0 + tid), p, PAGE_B);
    noc_async_read_barrier();
    noc_async_write(p, dst.get_noc_addr(dst_t0 + tid), PAGE_B);
    noc_async_write_barrier();
}
