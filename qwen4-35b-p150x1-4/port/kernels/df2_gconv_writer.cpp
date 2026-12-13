// SPDX-License-Identifier: Apache-2.0
// df2_gconv_writer.cpp: writes core c's output tile [1, 1, 8, 2048] (zeros inactive rows 8..31? Wait: BLOCK=8 rows in Faces 0 & 1!).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr auto oa = TensorAccessorArgs<0>();
    const uint32_t c = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    constexpr uint32_t tb = 2048;
    const auto oo = TensorAccessor(oa, out_addr, tb);
    CircularBuffer co(cb_out);
    co.wait_front(1);
    // Write active Faces 0 & 1 (rows 0..7 = 256B each) and zero unused rows 8..31 so matmuls see clean zeros!
    const uint32_t po = co.get_read_ptr();
    noc_async_write(po, oo.get_noc_addr(c, 0), 256);
    noc_async_write(MEM_ZEROS_BASE, oo.get_noc_addr(c, 256), 256);
    noc_async_write(po + 512, oo.get_noc_addr(c, 512), 256);
    noc_async_write(MEM_ZEROS_BASE, oo.get_noc_addr(c, 768), 256);
    noc_async_write(MEM_ZEROS_BASE, oo.get_noc_addr(c, 1024), 512);
    noc_async_write(MEM_ZEROS_BASE, oo.get_noc_addr(c, 1536), 512);
    noc_async_write_barrier();
    co.pop_front(1);
}
