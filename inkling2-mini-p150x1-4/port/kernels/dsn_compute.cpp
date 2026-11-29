// SPDX-License-Identifier: Apache-2.0
// ink2 dsn compute: for each subblock of SB output tiles, accumulate x[k] @ W[k, n..n+SB) over all KT rows in DEST
// (fp32), then pack the SB tiles. The weight rows arrive RB at a time (RB x SB tiles per CB block).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_out = 16;

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t RB = get_compile_time_arg_val(1);
    const uint32_t ntl = get_arg_val<uint32_t>(0), SB = get_arg_val<uint32_t>(1);
    if (ntl == 0) {
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
    matmul_init(cb_x, cb_w, 0);
    CircularBuffer cx(cb_x), cw(cb_w), co(cb_out);
    cx.wait_front(KT);
    for (uint32_t s0 = 0; s0 < ntl; s0 += SB) {
        tile_regs_acquire();
        for (uint32_t k0 = 0; k0 < KT; k0 += RB) {
            cw.wait_front(RB * SB);
            for (uint32_t r = 0; r < RB; r++) {
                for (uint32_t j = 0; j < SB; j++) {
                    matmul_tiles(cb_x, cb_w, k0 + r, r * SB + j, j);
                }
            }
            cw.pop_front(RB * SB);
        }
        tile_regs_commit();
        co.reserve_back(SB);
        tile_regs_wait();
        for (uint32_t j = 0; j < SB; j++) {
            pack_tile(j, cb_out);
        }
        tile_regs_release();
        co.push_back(SB);
    }
    cx.pop_front(KT);
}
