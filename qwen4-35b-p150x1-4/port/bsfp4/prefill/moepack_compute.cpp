// SPDX-License-Identifier: Apache-2.0
// moepack_compute.cpp: Hardware tilize_block for gathered token-row strips.
// CTAs: [HT, HT_BLK, NC]; Common RTA: [nslot]; Per-core RTA: [core_id]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in = 0, cb_out = 16;

void kernel_main() {
    constexpr uint32_t HT_ = get_compile_time_arg_val(0);
    constexpr uint32_t HT_BLK = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t NSTRIPS = HT_ / HT_BLK;

    const uint32_t nslot = get_common_arg_val<uint32_t>(0);
    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t per = nslot / NC;
    const uint32_t rem = nslot - per * NC;
    const uint32_t ns = per + (me < rem ? 1u : 0u);
    if (ns == 0) return;

    CircularBuffer cin(cb_in), cout(cb_out);
    compute_kernel_hw_startup(cb_in, cb_out);
    tilize_init(cb_in, HT_BLK, cb_out);
    const uint32_t total = ns * NSTRIPS;
    for (uint32_t b = 0; b < total; b++) {
        cin.wait_front(HT_BLK);
        cout.reserve_back(HT_BLK);
        tilize_block(cb_in, HT_BLK, cb_out);
        cout.push_back(HT_BLK);
        cin.pop_front(HT_BLK);
    }
    tilize_uninit(cb_in, cb_out);
}
