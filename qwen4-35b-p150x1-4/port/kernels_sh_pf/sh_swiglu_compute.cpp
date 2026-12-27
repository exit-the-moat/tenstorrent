// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// PFL_SH_FAST: 110-core fused shared-expert SwiGLU compute: out = silu(gate) * up (fp32 DST, 2 tiles/pass).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_g = 0, cb_u = 1, cb_out = 16;

void kernel_main() {
    const uint32_t nt = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_g, cb_u, cb_out);
    CircularBuffer cg(cb_g), cu(cb_u), co(cb_out);

    constexpr uint32_t G = 2;
    for (uint32_t t = 0; t < nt; t += G) {
        const uint32_t g = (nt - t) < G ? (nt - t) : G;
        cg.wait_front(g);
        cu.wait_front(g);
        co.reserve_back(g);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_g);
        for (uint32_t i = 0; i < g; i++) {
            copy_tile(cb_g, i, G + i);
        }
        silu_tile_init();
        for (uint32_t i = 0; i < g; i++) {
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (false, 8), G + i, VectorMode::RC));
        }
        copy_tile_to_dst_init_short(cb_u);
        for (uint32_t i = 0; i < g; i++) {
            copy_tile(cb_u, i, i);
        }
        mul_binary_tile_init();
        for (uint32_t i = 0; i < g; i++) {
            mul_binary_tile(i, G + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < g; i++) {
            pack_tile(i, cb_out);
        }
        tile_regs_release();
        co.push_back(g);
        cg.pop_front(g);
        cu.pop_front(g);
    }
}
