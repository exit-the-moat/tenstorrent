// SPDX-License-Identifier: Apache-2.0
// 1-Program Fused Router9M8 + ExpertMMV_BF4BF8 (M<=8, 110 cores, static disjoint 64-CB layout)
//   CBs  0..16 : emmv_bf
//   CBs 17..34 : rt9m8 (RT9M8_CB_OFF = 17)
//   Sems 0.. 7 : emmv_bf
//   Sems 8.. 9 : full 110-core NOC_1 stage barrier (num_cores = 110)
//   Sems 10..13: rt9m8 (RT9M8_SEM_OFF = 10)
#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#endif

#include "mega_cb_reconfig.hpp"
#include "stage_rt9m8_full.hpp"
#include "stage_emmv_full.hpp"

void kernel_main() {
    const uint32_t core_x = get_arg_val<uint32_t>(0);
    const uint32_t core_y = get_arg_val<uint32_t>(1);
    const bool is_rt9 = (core_x < 9u) && (core_y < 8u);

    // Stage 1: 72-core Router9M8 (CBs 17..34, sems 10..13) -> writes ids_l1 & wts_l1
    if (is_rt9) {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
        stage_rt9m8::run_dm(3u, 6u);
#elif defined(COMPILE_FOR_TRISC)
        stage_rt9m8::run_compute(0u, 0u);
#endif
    }

    // Full 110-core barrier (BRISC gather on (0,0) + NOC_1 mcast release; NCRISC waits on sem 9)
#if defined(COMPILE_FOR_BRISC)
    const bool is_coord   = (get_arg_val<uint32_t>(2) != 0u);
    const uint32_t cx     = get_common_arg_val<uint32_t>(0);
    const uint32_t cy     = get_common_arg_val<uint32_t>(1);
    const uint32_t x0     = get_common_arg_val<uint32_t>(2);
    const uint32_t y0     = get_common_arg_val<uint32_t>(3);
    const uint32_t x1     = get_common_arg_val<uint32_t>(4);
    const uint32_t y1     = get_common_arg_val<uint32_t>(5);
    mega_gdn::stage_barrier_brisc(
        get_semaphore(8), get_semaphore(9),
        cx, cy, x0, y0, x1, y1,
        110u, is_coord, 1u);
#elif defined(COMPILE_FOR_NCRISC)
    volatile tt_l1_ptr uint32_t* rel_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(9));
    noc_semaphore_wait_min(rel_ptr, 1u);
    invalidate_l1_cache();
#endif

    // Stage 2: 110-core ExpertMMV_BF4BF8 (CBs 0..16, sems 0..7) -> reads ids_l1 & wts_l1 -> writes out
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    stage_emmv::run_dm(7u, 34u);
#elif defined(COMPILE_FOR_TRISC)
    stage_emmv::run_compute(0u, 0u);
#endif
}
