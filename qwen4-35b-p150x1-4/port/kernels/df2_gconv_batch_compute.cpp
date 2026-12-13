// SPDX-License-Identifier: Apache-2.0
// df2_gconv_batch_compute.cpp: fp32-accumulated grouped_conv (+ optional residual add) over NT_M tiles per core.
// out[tm] = (base0 + d0[tm]) * x0[tm] + (base1 + d1[tm]) * x1[tm] (+ res[tm])
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x0 = 0, cb_x1 = 1, cb_b0 = 2, cb_d0 = 3, cb_b1 = 4, cb_d1 = 5, cb_res = 6, cb_out = 16;

void kernel_main() {
    constexpr uint32_t HAS_RES = get_compile_time_arg_val(0);
    constexpr uint32_t NT_M    = get_compile_time_arg_val(1);
    binary_op_init_common(cb_b0, cb_d0, cb_out);

    CircularBuffer cx0(cb_x0), cx1(cb_x1), cb0(cb_b0), cd0(cb_d0), cb1(cb_b1), cd1(cb_d1), co(cb_out);
    cb0.wait_front(1);
    cb1.wait_front(1);

    for (uint32_t tm = 0; tm < NT_M; tm++) {
        cx0.wait_front(1);
        cx1.wait_front(1);
        cd0.wait_front(1);
        cd1.wait_front(1);

        tile_regs_acquire();
        add_tiles_init(cb_b0, cb_d0);
        add_tiles(cb_b0, cb_d0, 0, 0, 0);
        add_tiles_init(cb_b1, cb_d1);
        add_tiles(cb_b1, cb_d1, 0, 0, 2);
        copy_tile_to_dst_init_short(cb_x0);
        copy_tile(cb_x0, 0, 1);
        copy_tile_to_dst_init_short(cb_x1);
        copy_tile(cb_x1, 0, 3);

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

        cx0.pop_front(1);
        cx1.pop_front(1);
        cd0.pop_front(1);
        cd1.pop_front(1);
    }

    cb0.pop_front(1);
    cb1.pop_front(1);
}
