// SPDX-License-Identifier: Apache-2.0
// qsa_write_decode_blk4_compute.cpp: 8-tile bf16 -> bfloat8_b packer for blk4 decode writer.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t DHT   = 8u;
    constexpr uint32_t cb_in = 0u;
    constexpr uint32_t cb_pk = 1u;

    compute_kernel_hw_startup(cb_in, cb_pk);
    copy_tile_init(cb_in);

    cb_wait_front(cb_in, DHT);
    cb_reserve_back(cb_pk, DHT);
    for (uint32_t d = 0; d < DHT; d += 4u) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4u; ++k) {
            copy_tile(cb_in, d + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < 4u; ++k) {
            pack_tile(k, cb_pk, d + k);
        }
        tile_regs_release();
    }
    cb_pop_front(cb_in, DHT);
    cb_push_back(cb_pk, DHT);
}
