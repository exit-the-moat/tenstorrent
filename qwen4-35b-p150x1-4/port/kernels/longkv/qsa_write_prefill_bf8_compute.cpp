// SPDX-License-Identifier: Apache-2.0
// qsa_write_prefill_bf8_compute.cpp: Streaming bf16 -> bfloat8_b tile packer for qsa_write_prefill_bf8.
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

    constexpr uint32_t N_TOTAL = 2u * NT * NKV * 8u;
    constexpr uint32_t cb_in   = 0u;
    constexpr uint32_t cb_out  = 1u;

    compute_kernel_hw_startup(cb_in, cb_out);
    copy_tile_init(cb_in);

    for (uint32_t job = cid; job < N_TOTAL; job += N_CORES) {
        cb_wait_front(cb_in, 1u);
        cb_reserve_back(cb_out, 1u);
        tile_regs_acquire();
        copy_tile(cb_in, 0u, 0u);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0u, cb_out, 0u);
        tile_regs_release();
        cb_pop_front(cb_in, 1u);
        cb_push_back(cb_out, 1u);
    }
}
