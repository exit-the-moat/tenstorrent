// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// p3_hc: 110-core pipelined prefill HC post compute.
// - COMBINE == 1 & half == 0: v = 2.0 * sigmoid(0.25 * l[r]) -> cb_v (1 tile)
// - Per 2 col tiles: p[0..3] = g * h (4 tiles/DST), mixed = 0.25 * (p0 + p1 + p2 + p3) -> cb_out (2 tiles/DST)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_g = 0, cb_h = 1, cb_l = 2, cb_p = 24, cb_out = 16, cb_v = 17;

void kernel_main() {
    constexpr uint32_t NT      = get_compile_time_arg_val(0);
    constexpr uint32_t COMBINE = get_compile_time_arg_val(1);
    constexpr uint32_t Q_BITS  = get_compile_time_arg_val(2); // 0.25f
    constexpr uint32_t TWO_BITS = get_compile_time_arg_val(3); // 2.0f

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t u1 = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_g, cb_h, cb_p);
    CircularBuffer cg(cb_g), ch(cb_h), cp(cb_p), cout(cb_out);
    constexpr uint32_t HALF_NT = NT / 2;

    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t half = u & 1;

        if constexpr (COMBINE == 1) {
            if (half == 0) {
                CircularBuffer cl(cb_l), cv(cb_v);
                cl.wait_front(1);
                cv.reserve_back(1);
                copy_tile_to_dst_init_short(cb_l);
                pack_reconfig_data_format(cb_v);
                tile_regs_acquire();
                copy_tile(cb_l, 0, 0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, Q_BITS);
                sigmoid_tile_init();
                sigmoid_tile(0);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, TWO_BITS);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_v);
                tile_regs_release();
                cv.push_back(1);
                cl.pop_front(1);
            }
        }

        for (uint32_t i = 0; i < HALF_NT; i += 2) {
            cg.wait_front(8);
            ch.wait_front(8);
            cp.reserve_back(8);
            mul_tiles_init(cb_g, cb_h);
            pack_reconfig_data_format(cb_p);
            for (uint32_t d = 0; d < 2; d++) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_g, cb_h, d * 4 + k, d * 4 + k, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_p);
                tile_regs_release();
            }
            cp.push_back(8);
            cg.pop_front(8);
            ch.pop_front(8);

            cp.wait_front(8);
            cout.reserve_back(2);
            add_tiles_init(cb_p, cb_p, true);
            pack_reconfig_data_format(cb_out);
            tile_regs_acquire();
            for (uint32_t d = 0; d < 2; d++) {
                add_tiles(cb_p, cb_p, d * 4 + 0, d * 4 + 1, d);
                add_tiles(cb_p, cb_p, d * 4 + 2, d * 4 + 3, d);
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0, Q_BITS);
            mul_unary_tile(1, Q_BITS);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            pack_tile(1, cb_out);
            tile_regs_release();
            cout.push_back(2);
            cp.pop_front(8);
        }
    }
}
