// SPDX-License-Identifier: Apache-2.0
// df2_gconv_compute.cpp: fp32-accumulated grouped_conv (+ optional residual add) on 1 tile per core.
// out = (base0 + d0) * x0 + (base1 + d1) * x1 (+ res)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x0 = 0, cb_x1 = 1, cb_b0 = 2, cb_d0 = 3, cb_b1 = 4, cb_d1 = 5, cb_res = 6, cb_out = 16;

void kernel_main() {
    constexpr uint32_t HAS_RES = get_compile_time_arg_val(0);
    constexpr uint32_t SUM_ND  = get_compile_time_arg_val(1);
    binary_op_init_common(cb_b0, cb_d0, cb_out);

    CircularBuffer cx0(cb_x0), cx1(cb_x1), cb0(cb_b0), cd0(cb_d0), cb1(cb_b1), cd1(cb_d1), co(cb_out);
    cx0.wait_front(SUM_ND);
    cx1.wait_front(SUM_ND);
    cb0.wait_front(1);
    cd0.wait_front(1);
    cb1.wait_front(1);
    cd1.wait_front(1);

    tile_regs_acquire();
    // DST1 = sum(x0), DST3 = sum(x1) using ONLY DST0..3 (fp32_dest_acc_en limits DST to 0..3!)
    copy_tile_to_dst_init_short(cb_x0);
    copy_tile(cb_x0, 0, 1);
    if constexpr (SUM_ND > 1) {
        for (uint32_t rk = 1; rk < SUM_ND; rk++) {
            copy_tile_to_dst_init_short(cb_x0);
            copy_tile(cb_x0, rk, 0);
            add_binary_tile_init();
            add_binary_tile(1, 0, 1);
        }
    }
    copy_tile_to_dst_init_short(cb_x1);
    copy_tile(cb_x1, 0, 3);
    if constexpr (SUM_ND > 1) {
        for (uint32_t rk = 1; rk < SUM_ND; rk++) {
            copy_tile_to_dst_init_short(cb_x1);
            copy_tile(cb_x1, rk, 0);
            add_binary_tile_init();
            add_binary_tile(3, 0, 3);
        }
    }
    // DST0 = base0 + d0 (fp32), DST2 = base1 + d1 (fp32)
    add_tiles_init(cb_b0, cb_d0);
    add_tiles(cb_b0, cb_d0, 0, 0, 0);
    add_tiles_init(cb_b1, cb_d1);
    add_tiles(cb_b1, cb_d1, 0, 0, 2);

    // DST0 = c0 * x0, DST2 = c1 * x1 (fp32 SFPU), DST0 = DST0 + DST2
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    mul_binary_tile(2, 3, 2);
    add_binary_tile_init();
    add_binary_tile(0, 2, 0);

    if constexpr (HAS_RES) {
        CircularBuffer cres(cb_res);
        cres.wait_front(1);
        copy_tile_to_dst_init_short(cb_res);
        copy_tile(cb_res, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        cres.pop_front(1);
    }

    tile_regs_commit();
    co.reserve_back(1);
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    co.push_back(1);

    cx0.pop_front(SUM_ND);
    cx1.pop_front(SUM_ND);
    cb0.pop_front(1);
    cd0.pop_front(1);
    cb1.pop_front(1);
    cd1.pop_front(1);
}
