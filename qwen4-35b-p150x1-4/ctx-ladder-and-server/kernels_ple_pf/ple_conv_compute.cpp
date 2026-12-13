// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// PFL_PLE_FAST: 110-core fused PLE dilated-3 4-tap conv + silu + residual add compute.
//   conv = sum_{k=0..3} tap_k * cw_k
//   out = h + vr * gate + silu(conv)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_taps = 0, cb_cw = 1, cb_h = 2, cb_vr = 3, cb_gate = 4;
constexpr uint32_t cb_p = 6, cb_out = 16;

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    const uint32_t u0     = get_arg_val<uint32_t>(0);
    const uint32_t u1     = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_taps, cb_cw, cb_p);
    CircularBuffer ctaps(cb_taps), ccw(cb_cw), ch(cb_h), cvr(cb_vr), cgate(cb_gate), cp(cb_p), cout(cb_out);

    for (uint32_t u = u0; u < u1; u++) {
        ccw.wait_front(4);
        for (uint32_t mt = 0; mt < MT; mt++) {
            ctaps.wait_front(4);
            cvr.wait_front(1);
            cgate.wait_front(1);
            ch.wait_front(1);

            // Compute tap_k * cw_k (4 tiles) and sum in fp32 DST -> silu -> + gv + h -> cb_out!
            // DST (fp32 = 4 regs):
            //   Step 1: dst 0..3 = tap_k * cw_k -> sum into dst 0 -> silu(dst 0) -> pack to cb_p[0]
            cp.reserve_back(1);
            mul_tiles_init(cb_taps, cb_cw);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_taps, cb_cw, k, k, k);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(2, 3, 2);
            add_binary_tile(0, 2, 0);
            silu_tile_init();
            MATH(SFPU_UNARY_CALL(
                DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (false, 8), 0, VectorMode::RC));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_p);
            tile_regs_release();
            cp.push_back(1);
            ctaps.pop_front(4);

            // Step 2: dst 0 = vr * gate -> pack to cb_p[1]
            cp.reserve_back(1);
            mul_tiles_init(cb_vr, cb_gate);
            tile_regs_acquire();
            mul_tiles(cb_vr, cb_gate, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_p);
            tile_regs_release();
            cp.push_back(1);
            cvr.pop_front(1);
            cgate.pop_front(1);

            // Step 3: out = h + gv + silu(conv) -> cb_out
            cp.wait_front(2);
            cout.reserve_back(1);
            add_tiles_init(cb_p, cb_p, false);
            tile_regs_acquire();
            add_tiles(cb_p, cb_p, 0, 1, 0);  // dst 0 = silu(conv) + gv
            copy_tile_to_dst_init_short(cb_h);
            copy_tile(cb_h, 0, 1);           // dst 1 = h
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);        // dst 0 = h + gv + silu(conv)
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cout.push_back(1);
            cp.pop_front(2);
            ch.pop_front(1);
        }
        ccw.pop_front(4);
    }
}
