// SPDX-License-Identifier: Apache-2.0
// qsa_write_prefill_blk4_compute.cpp: 8-tile-chunked bf16 -> bfloat8_b packer for blk4 prefill writer.
//
// Compile-time args: [NT, NKV, N_CORES]
// Per-core runtime args: [cid]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t NT      = get_compile_time_arg_val(0);
    constexpr uint32_t NKV     = get_compile_time_arg_val(1);
    constexpr uint32_t N_CORES = get_compile_time_arg_val(2);
    const uint32_t cid         = get_arg_val<uint32_t>(0);

    constexpr uint32_t TOTAL_U = 2u * NKV * NT;
    constexpr uint32_t DHT     = 8u;
    constexpr uint32_t cb_in   = 0u;
    constexpr uint32_t cb_bf8  = 1u;

    compute_kernel_hw_startup(cb_in, cb_bf8);
    copy_tile_init(cb_in);

    for (uint32_t job = cid; job < TOTAL_U; job += N_CORES) {
        cb_wait_front(cb_in, DHT);
        cb_reserve_back(cb_bf8, DHT);
        for (uint32_t d = 0; d < DHT; d += 4u) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4u; ++k) {
                copy_tile(cb_in, d + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4u; ++k) {
                pack_tile(k, cb_bf8, d + k);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_in, DHT);
        cb_push_back(cb_bf8, DHT);
    }
}
