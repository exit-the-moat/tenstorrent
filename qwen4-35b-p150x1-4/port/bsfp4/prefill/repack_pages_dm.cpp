// SPDX-License-Identifier: Apache-2.0
// repack_pages_dm.cpp: Repack PT contiguous tiles of size WTB from TILE_LAYOUT tensor into 1 raw RM page of PT*WTB bytes!
// CTAs: [WTB, PT, NC] + acc(src, dst)
// Common RTAs: [src_addr, dst_addr, n_pages]; Per-core RTA: [me]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t WTB = get_compile_time_arg_val(0);
    constexpr uint32_t PT  = get_compile_time_arg_val(1);
    constexpr uint32_t NC  = get_compile_time_arg_val(2);
    constexpr uint32_t PAGE_BYTES = PT * WTB;

    constexpr auto s_a = TensorAccessorArgs<3>();
    constexpr auto d_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();

    const uint32_t n_pages = get_common_arg_val<uint32_t>(2);
    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t p0 = (me * n_pages) / NC;
    const uint32_t p1 = ((me + 1) * n_pages) / NC;
    if (p0 >= p1) return;

    const auto src = TensorAccessor(s_a, get_common_arg_val<uint32_t>(0), WTB);
    const auto dst = TensorAccessor(d_a, get_common_arg_val<uint32_t>(1), PAGE_BYTES);
    CircularBuffer cb(0);
    cb.reserve_back(1);
    const uint32_t buf = cb.get_write_ptr();

    for (uint32_t pg = p0; pg < p1; pg++) {
        const uint32_t t0 = pg * PT;
        for (uint32_t k = 0; k < PT; k++) {
            noc_async_read(src.get_noc_addr(t0 + k), buf + k * WTB, WTB);
        }
        noc_async_read_barrier();
        noc_async_write(buf, dst.get_noc_addr(pg), PAGE_BYTES);
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
}
