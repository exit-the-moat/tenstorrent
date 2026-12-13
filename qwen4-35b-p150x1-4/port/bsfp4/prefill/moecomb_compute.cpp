// SPDX-License-Identifier: Apache-2.0
// moecomb_compute.cpp: Tilize K strips into cb_tile, then accumulate sum_{k=0..K-1} y_k * w_k directly in fp32 DEST
// via FPU ELWMUL + BroadcastType::COL with acc_to_dest=1 (4 output tiles per pass, PCC 0.999998 vs fp32).
// CTAs: [HT, HT_BLK, K, NC]; Common RTA: [njobs]; Per-core RTA: [core_id]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tilize.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_rm = 0, cb_w = 1, cb_tile = 24, cb_out = 16;

void kernel_main() {
    constexpr uint32_t HT_BLK = get_compile_time_arg_val(1);
    constexpr uint32_t KK = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);

    const uint32_t njobs = get_common_arg_val<uint32_t>(0);
    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t per = njobs / NC;
    const uint32_t rem = njobs - per * NC;
    const uint32_t nj = per + (me < rem ? 1u : 0u);
    if (nj == 0) return;

    CircularBuffer crm(cb_rm), cw(cb_w), ct(cb_tile), cout(cb_out);
    compute_kernel_hw_startup(cb_rm, cb_tile);

    for (uint32_t j = 0; j < nj; j++) {
        // Phase 1: Tilize all K strips into cb_tile (K * HT_BLK tiles)
        tilize_init(cb_rm, HT_BLK, cb_tile);
        for (uint32_t k = 0; k < KK; k++) {
            crm.wait_front(HT_BLK);
            ct.reserve_back(HT_BLK);
            tilize_block(cb_rm, HT_BLK, cb_tile);
            ct.push_back(HT_BLK);
            crm.pop_front(HT_BLK);
        }
        tilize_uninit(cb_rm, cb_tile);

        // Phase 2: Weighted sum over k=0..K-1 directly in fp32 DEST via ELWMUL+COL acc_to_dest=1 (4 tiles/pass)
        ct.wait_front(KK * HT_BLK);
        cw.wait_front(KK);
        UNPACK((llk_unpack_AB_init<BroadcastType::COL>(cb_tile, cb_w)));
        MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MathFidelity::HiFi4>(
            cb_tile, cb_w, 1)));
        pack_reconfig_data_format(cb_out);
        for (uint32_t g = 0; g < HT_BLK; g += 4) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < KK; k++) {
                for (uint32_t u = 0; u < 4; u++) {
                    UNPACK((llk_unpack_AB<BroadcastType::COL>(cb_tile, cb_w, k * HT_BLK + g + u, k)));
                    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::COL, true, MathFidelity::HiFi4>(
                        cb_tile, cb_w, u, false)));
                }
            }
            tile_regs_commit();
            cout.reserve_back(4);
            tile_regs_wait();
            pack_tile(0, cb_out);
            pack_tile(1, cb_out);
            pack_tile(2, cb_out);
            pack_tile(3, cb_out);
            tile_regs_release();
            cout.push_back(4);
        }
        ct.pop_front(KK * HT_BLK);
        cw.pop_front(KK);
    }
}
