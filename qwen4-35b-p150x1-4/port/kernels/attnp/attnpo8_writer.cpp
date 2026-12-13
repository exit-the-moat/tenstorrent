// SPDX-License-Identifier: Apache-2.0
// attnpo8_writer.cpp: R-row batched post-SDPA writer (8 cores j=0..7, R <= 16).
// Unpacks row h (head h) of batch b into row b of output tile 8*h + j of [1, R, NH*256] (wod.amc width-sharded L1).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16, cb_build = 2;

constexpr uint32_t rowoff(uint32_t r, uint32_t c) { return (r >> 4) * 1024 + c * 512 + (r & 15) * 32; }

void kernel_main() {
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t NH = get_compile_time_arg_val(1);
    constexpr auto o_a = TensorAccessorArgs<2>();
    const uint32_t j = get_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_arg_val<uint32_t>(1);
    constexpr uint32_t tb = 2048;
    const auto o = TensorAccessor(o_a, o_addr, tb);
    CircularBuffer co(cb_out), cb(cb_build);
    cb.reserve_back(NH);
    const uint32_t b0 = cb.get_write_ptr();
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    // Zero rows R..31 of every output tile (rows 0..R-1 are filled below)
    const uint32_t rem0 = (16 - R) * 32;
    for (uint32_t h = 0; h < NH; h++) {
        const uint32_t p = b0 + h * tb;
        if (rem0 > 0) {
            noc_async_read(zeros, p + R * 32, rem0);
            noc_async_read(zeros, p + 512 + R * 32, rem0);
        }
        noc_async_read(zeros, p + 1024, 512);
        noc_async_read(zeros, p + 1536, 512);
    }
    for (uint32_t b = 0; b < R; b++) {
        co.wait_front(1);
        const uint32_t src = co.get_read_ptr();
        const uint32_t doff0 = rowoff(b, 0), doff1 = rowoff(b, 1);
        for (uint32_t h = 0; h < NH; h++) {
            noc_async_read(get_noc_addr(src + rowoff(h, 0)), b0 + h * tb + doff0, 32);
            noc_async_read(get_noc_addr(src + rowoff(h, 1)), b0 + h * tb + doff1, 32);
        }
        noc_async_read_barrier();
        co.pop_front(1);
    }
    for (uint32_t h = 0; h < NH; h++) {
        noc_async_write(b0 + h * tb, o.get_noc_addr(8 * h + j, 0), tb);
    }
    noc_async_write_barrier();
}
