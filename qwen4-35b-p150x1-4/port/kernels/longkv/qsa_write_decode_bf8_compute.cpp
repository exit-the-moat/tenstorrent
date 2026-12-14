// SPDX-License-Identifier: Apache-2.0
// qsa_write_decode_bf8_compute.cpp: Single-tile bf16 -> bfloat8_b packer for qsa_write_decode_bf8.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t cb_in = 0u;
    constexpr uint32_t cb_pk = 1u;

    compute_kernel_hw_startup(cb_in, cb_pk);
    copy_tile_init(cb_in);

    cb_wait_front(cb_in, 1u);
    cb_reserve_back(cb_pk, 1u);
    tile_regs_acquire();
    copy_tile(cb_in, 0u, 0u);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0u, cb_pk, 0u);
    tile_regs_release();
    cb_pop_front(cb_in, 1u);
    cb_push_back(cb_pk, 1u);
}
