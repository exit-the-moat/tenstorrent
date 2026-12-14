// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_post_gate_compute.cpp: 110-core fused o * sigmoid(gate) -> bf8_b (8 tiles/unit).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_o   = 0;
constexpr uint32_t cb_g   = 1;
constexpr uint32_t cb_sg  = 2;
constexpr uint32_t cb_out = 16;

void kernel_main() {
    const uint32_t nu = get_arg_val<uint32_t>(0);
    if (nu == 0) return;

    compute_kernel_hw_startup(cb_g, cb_o, cb_out);
    CircularBuffer co(cb_o), cg(cb_g), csg(cb_sg), cout(cb_out);

    for (uint32_t u = 0; u < nu; u++) {
        cg.wait_front(8);
        csg.reserve_back(8);
        reconfig_data_format_srca(cb_g);
        copy_tile_init(cb_g);
        pack_reconfig_data_format(cb_sg);
        tile_regs_acquire();
        for (uint32_t d = 0; d < 8; d++) copy_tile(cb_g, d, d);
        sigmoid_tile_init();
        for (uint32_t d = 0; d < 8; d++) sigmoid_tile(d);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 8; d++) pack_tile(d, cb_sg, d);
        tile_regs_release();
        csg.push_back(8);
        cg.pop_front(8);

        co.wait_front(8);
        csg.wait_front(8);
        cout.reserve_back(8);
        reconfig_data_format(cb_o, cb_sg);
        mul_tiles_init(cb_o, cb_sg);
        pack_reconfig_data_format(cb_out);
        tile_regs_acquire();
        for (uint32_t d = 0; d < 8; d++) mul_tiles(cb_o, cb_sg, d, d, d);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 8; d++) pack_tile(d, cb_out, d);
        tile_regs_release();
        cout.push_back(8);
        co.pop_front(8);
        csg.pop_front(8);
    }
}
