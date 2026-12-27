// SPDX-License-Identifier: Apache-2.0
// ple_u8_tilize_compute.cpp: Hardware tilize_block for decoded bf16 PLE strips.
// CTAs: [NT, HT_BLK]; Per-core RTA: [mt0, mt1]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in = 0, cb_out = 16;

void kernel_main() {
    constexpr uint32_t NT     = get_compile_time_arg_val(0); // 64
    constexpr uint32_t HT_BLK = get_compile_time_arg_val(1); // 16
    constexpr uint32_t NSTRIPS = NT / HT_BLK;

    const uint32_t mt0 = get_arg_val<uint32_t>(0);
    const uint32_t mt1 = get_arg_val<uint32_t>(1);
    if (mt0 >= mt1) return;

    CircularBuffer cin(cb_in), cout(cb_out);
    compute_kernel_hw_startup(cb_in, cb_out);
    tilize_init(cb_in, HT_BLK, cb_out);
    const uint32_t total = (mt1 - mt0) * NSTRIPS;
    for (uint32_t b = 0; b < total; b++) {
        cin.wait_front(HT_BLK);
        cout.reserve_back(HT_BLK);
        tilize_block(cb_in, HT_BLK, cb_out);
        cout.push_back(HT_BLK);
        cin.pop_front(HT_BLK);
    }
    tilize_uninit(cb_in, cb_out);
}
