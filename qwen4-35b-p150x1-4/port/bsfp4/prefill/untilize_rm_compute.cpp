// SPDX-License-Identifier: Apache-2.0
// untilize_rm_compute.cpp: Balanced 110-core hardware pack_untilize TILE -> ROW_MAJOR.
// CTAs: [HT, SW, NC]; Common RTAs: [MT]; Per-core RTA: [me]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/pack_untilize.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in = 0, cb_out = 16;

void kernel_main() {
    constexpr uint32_t HT_ = get_compile_time_arg_val(0);
    constexpr uint32_t SW  = get_compile_time_arg_val(1);
    constexpr uint32_t NC  = get_compile_time_arg_val(2);
    constexpr uint32_t NSTRIPS = HT_ / SW;
    constexpr uint32_t UBLK = (SW >= 8) ? 8 : 4;

    const uint32_t MT = get_common_arg_val<uint32_t>(0);
    const uint32_t me = get_arg_val<uint32_t>(0);

    const uint32_t njobs = MT * NSTRIPS;
#ifdef PFG_TOPO_RTA
    const uint32_t lo_w = get_arg_val<uint32_t>(1);
    const uint32_t hi_w = get_arg_val<uint32_t>(2);
    const uint32_t wtot = get_arg_val<uint32_t>(3);
    const uint32_t j0 = (njobs * lo_w) / wtot;
    const uint32_t nj = (njobs * hi_w) / wtot - j0;
#else
    const uint32_t per = njobs / NC;
    const uint32_t rem = njobs - per * NC;
    const uint32_t nj = per + (me < rem ? 1u : 0u);
#endif
    if (nj == 0) return;

    CircularBuffer cin(cb_in), cout(cb_out);
    compute_kernel_hw_startup(cb_in, cb_out);
    pack_untilize_init<UBLK, SW>(cb_in, cb_out);
    for (uint32_t j = 0; j < nj; j++) {
        cout.reserve_back(SW);
        for (uint32_t b = 0; b < SW / UBLK; b++) {
            cin.wait_front(UBLK);
            pack_untilize_block<UBLK, SW>(cb_in, 1, cb_out, b);
            cin.pop_front(UBLK);
        }
        cout.push_back(SW);
    }
    pack_untilize_uninit(cb_out);
}
