// SPDX-License-Identifier: Apache-2.0
// 110-core B=128 block mean-pool compute: REDUCE_COL over 4 tiles per d=0..3 -> 4 row-0 tiles.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_COL
#include "api/compute/common.h"
#include "api/compute/reduce.h"

void kernel_main() {
    constexpr uint32_t NH        = get_compile_time_arg_val(0);
    constexpr uint32_t NUM_CORES = get_compile_time_arg_val(1);

    const uint32_t n_blocks      = get_common_arg_val<uint32_t>(0);
    const uint32_t out_ht        = get_common_arg_val<uint32_t>(1);

    const uint32_t cid           = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_in     = 0;
    constexpr uint32_t cb_scaler = 1;
    constexpr uint32_t cb_tmp    = 16;

    compute_kernel_hw_startup(cb_in, cb_scaler, cb_tmp);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL>(cb_in, cb_scaler, cb_tmp);
    cb_wait_front(cb_scaler, 1);

    const uint32_t total_units = NH * out_ht;

    for (uint32_t u = cid; u < total_units; u += NUM_CORES) {
        const uint32_t ot = u % out_ht;
        const uint32_t b_start = ot * 32u;
        const uint32_t b_rem = (b_start < n_blocks) ? (n_blocks - b_start) : 0u;
        const uint32_t b_cnt = (b_rem < 32u) ? b_rem : 32u;

        for (uint32_t bi = 0; bi < b_cnt; ++bi) {
            cb_wait_front(cb_in, 16);
            cb_reserve_back(cb_tmp, 4);
            tile_regs_acquire();
            for (uint32_t d = 0; d < 4u; ++d) {
                for (uint32_t st = 0; st < 4u; ++st) {
                    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(cb_in, cb_scaler, d * 4u + st, 0u, d);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < 4u; ++d) {
                pack_tile(d, cb_tmp);
            }
            tile_regs_release();
            cb_pop_front(cb_in, 16);
            cb_push_back(cb_tmp, 4);
        }
    }
    reduce_uninit();
}
