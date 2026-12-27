// SPDX-License-Identifier: Apache-2.0
// ple_u8_tilize_writer.cpp: Write tilized bf16 PLE tiles [1, 1, C, H] to DRAM.
// CTAs: [NT, HT_BLK] + acc(out); Common RTA: [out_addr]; Per-core RTA: [mt0, mt1]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t NT     = get_compile_time_arg_val(0);
    constexpr uint32_t HT_BLK = get_compile_time_arg_val(1);
    constexpr auto out_a = TensorAccessorArgs<2>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t mt0 = get_arg_val<uint32_t>(0);
    const uint32_t mt1 = get_arg_val<uint32_t>(1);
    if (mt0 >= mt1) return;

    constexpr uint32_t NSTRIPS = NT / HT_BLK;
    const auto outT = TensorAccessor(out_a, out_addr, 2048);
    CircularBuffer cout(cb_out);

    for (uint32_t mt = mt0; mt < mt1; mt++) {
        for (uint32_t blk = 0; blk < NSTRIPS; blk++) {
            cout.wait_front(HT_BLK);
            const uint32_t src = cout.get_read_ptr();
            const uint32_t base_tile = mt * NT + blk * HT_BLK;
            for (uint32_t j = 0; j < HT_BLK; j++) {
                noc_async_write(src + j * 2048, outT.get_noc_addr(base_tile + j), 2048);
            }
            noc_async_writes_flushed();
            cout.pop_front(HT_BLK);
        }
    }
    noc_async_write_barrier();
}
