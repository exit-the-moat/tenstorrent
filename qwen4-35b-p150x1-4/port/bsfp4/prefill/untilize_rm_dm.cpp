// SPDX-License-Identifier: Apache-2.0
// untilize_rm_dm.cpp: Balanced 110-core Dual-NOC TILE [C, H] -> ROW_MAJOR [C, H] bf16 via hardware pack_untilize.
// CTAs: [ROLE, HT, SW, NC] + acc(in_tile, out_rm); Common RTAs: [in_addr, out_addr, MT]; Per-core RTA: [me]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in = 0, cb_out = 16;

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t HT_  = get_compile_time_arg_val(1);
    constexpr uint32_t SW   = get_compile_time_arg_val(2);
    constexpr uint32_t NC   = get_compile_time_arg_val(3);
    constexpr uint32_t NSTRIPS = HT_ / SW;
    constexpr uint32_t ROW_BYTES = HT_ * 64;
    constexpr uint32_t STRIP_BYTES = SW * 64;

    constexpr auto i_a = TensorAccessorArgs<4>();
    constexpr auto o_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();

    const uint32_t in_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t MT       = get_common_arg_val<uint32_t>(2);
    const uint32_t me       = get_arg_val<uint32_t>(0);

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
    const uint32_t j0 = me * per + (me < rem ? me : rem);
#endif
    if (nj == 0) return;

    if constexpr (ROLE == 0) {
#ifdef URM_IN_BF8
        constexpr uint32_t IN_TB = 1088;
#else
        constexpr uint32_t IN_TB = 2048;
#endif
        const auto in_acc = TensorAccessor(i_a, in_addr, IN_TB);
        CircularBuffer cin(cb_in);
        for (uint32_t j = j0; j < j0 + nj; j++) {
            const uint32_t tr = j / NSTRIPS;
            const uint32_t st = j - tr * NSTRIPS;
            const uint32_t base = tr * HT_ + st * SW;
            cin.reserve_back(SW);
            const uint32_t dst = cin.get_write_ptr();
            for (uint32_t d = 0; d < SW; d++) {
                noc_async_read(in_acc.get_noc_addr(base + d), dst + d * IN_TB, IN_TB);
            }
            noc_async_read_barrier();
            cin.push_back(SW);
        }
    } else {
        const auto out_acc = TensorAccessor(o_a, out_addr, ROW_BYTES);
        CircularBuffer cout(cb_out);
        for (uint32_t j = j0; j < j0 + nj; j++) {
            const uint32_t tr = j / NSTRIPS;
            const uint32_t st = j - tr * NSTRIPS;
            const uint32_t col_off = st * STRIP_BYTES;
            const uint32_t r0 = tr * 32;
            cout.wait_front(SW);
            const uint32_t src = cout.get_read_ptr();
            for (uint32_t r = 0; r < 32; r++) {
                noc_async_write(src + r * STRIP_BYTES, out_acc.get_noc_addr(r0 + r, col_off), STRIP_BYTES);
            }
            noc_async_writes_flushed();
            cout.pop_front(SW);
        }
        noc_async_write_barrier();
    }
}
