// SPDX-License-Identifier: Apache-2.0
// embed_hc4_compute.cpp: Hardware tilize_block for fused embed_hc4_tile.
// CTAs: [HT, HT_BLK, NC]; Common RTAs: [MT]; Per-core RTA: [me]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_rm = 0, cb_out = 16;

void kernel_main() {
    constexpr uint32_t HT_    = get_compile_time_arg_val(0);
    constexpr uint32_t HT_BLK = get_compile_time_arg_val(1);
    constexpr uint32_t NC     = get_compile_time_arg_val(2);
    constexpr uint32_t NSTRIPS = HT_ / HT_BLK;

    const uint32_t MT = get_common_arg_val<uint32_t>(0);
    const uint32_t me = get_arg_val<uint32_t>(0);

    const uint32_t njobs = MT * NSTRIPS;
    const uint32_t per = njobs / NC;
    const uint32_t rem = njobs - per * NC;
    const uint32_t nj = per + (me < rem ? 1u : 0u);
    if (nj == 0) return;

    CircularBuffer crm(cb_rm), cout(cb_out);
    compute_kernel_hw_startup(cb_rm, cb_out);
    tilize_init(cb_rm, HT_BLK, cb_out);
    for (uint32_t j = 0; j < nj; j++) {
        crm.wait_front(HT_BLK);
        cout.reserve_back(HT_BLK);
        tilize_block(cb_rm, HT_BLK, cb_out);
        cout.push_back(HT_BLK);
        crm.pop_front(HT_BLK);
    }
    tilize_uninit(cb_rm, cb_out);
}
