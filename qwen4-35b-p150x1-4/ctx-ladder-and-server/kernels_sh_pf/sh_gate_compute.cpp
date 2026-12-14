// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// PFL_SH_FAST: 110-core fused shared-expert gate (+ optional add ex) compute:
//   out = o * sigmoid(g[:, 0:1]) [+ ex]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_g = 0, cb_o = 1, cb_ex = 2, cb_gsig = 3, cb_tmp = 4, cb_out = 16;

void kernel_main() {
    constexpr uint32_t NT      = get_compile_time_arg_val(0);  // 64
    constexpr uint32_t HAS_ADD = get_compile_time_arg_val(1);  // 0 or 1
    const uint32_t u0          = get_arg_val<uint32_t>(0);
    const uint32_t u1          = get_arg_val<uint32_t>(1);

    constexpr uint32_t HALF_NT = NT / 2;
    constexpr uint32_t B = 8;

    compute_kernel_hw_startup(cb_o, cb_gsig, cb_out);
    CircularBuffer cg(cb_g), co(cb_o), cex(cb_ex), cgs(cb_gsig), ctmp(cb_tmp), cout(cb_out);

    for (uint32_t u = u0; u < u1; u++) {
        cg.wait_front(1);
        cgs.reserve_back(1);
        copy_tile_init(cb_g);
        tile_regs_acquire();
        copy_tile(cb_g, 0, 0);
        sigmoid_tile_init();
        sigmoid_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_gsig);
        tile_regs_release();
        cgs.push_back(1);
        cg.pop_front(1);

        cgs.wait_front(1);
        if constexpr (HAS_ADD == 0) {
            mul_bcast_cols_init_short(cb_o, cb_gsig);
            for (uint32_t k = 0; k < HALF_NT; k += B) {
                co.wait_front(B);
                cout.reserve_back(B);
                for (uint32_t k0 = 0; k0 < B; k0 += 4) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < 4; i++) {
                        mul_tiles_bcast_cols(cb_o, cb_gsig, k0 + i, 0, i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < 4; i++) {
                        pack_tile(i, cb_out);
                    }
                    tile_regs_release();
                }
                cout.push_back(B);
                co.pop_front(B);
            }
        } else {
            for (uint32_t k = 0; k < HALF_NT; k += B) {
                co.wait_front(B);
                ctmp.reserve_back(B);
                mul_bcast_cols_init_short(cb_o, cb_gsig);
                for (uint32_t k0 = 0; k0 < B; k0 += 4) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < 4; i++) {
                        mul_tiles_bcast_cols(cb_o, cb_gsig, k0 + i, 0, i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < 4; i++) {
                        pack_tile(i, cb_tmp);
                    }
                    tile_regs_release();
                }
                ctmp.push_back(B);
                co.pop_front(B);

                ctmp.wait_front(B);
                cex.wait_front(B);
                cout.reserve_back(B);
                add_tiles_init(cb_tmp, cb_ex, false);
                for (uint32_t k0 = 0; k0 < B; k0 += 4) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < 4; i++) {
                        add_tiles(cb_tmp, cb_ex, k0 + i, k0 + i, i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < 4; i++) {
                        pack_tile(i, cb_out);
                    }
                    tile_regs_release();
                }
                cout.push_back(B);
                ctmp.pop_front(B);
                cex.pop_front(B);
            }
        }
        cgs.pop_front(1);
    }
}
