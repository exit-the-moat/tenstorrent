// SPDX-License-Identifier: Apache-2.0
// pb17b HCK2 compute: per output tile, dst = part 0 (bf16 -> fp32 dest), += part s (SFPU fp32 add, part order),
// pack to the bf16 output CB. Same as kernels/sumn_compute.cpp (inkling2/spec_ep) with a bf16 output format.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_out = 16;

void kernel_main() {
    constexpr uint32_t NX = get_compile_time_arg_val(0);
    constexpr uint32_t SILU_N = get_compile_time_arg_val(1);
    const uint32_t n = get_arg_val<uint32_t>(0);
    const uint32_t t0 = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_x, cb_x, cb_out);
    CircularBuffer cx(cb_x), co(cb_out);
    for (uint32_t k = 0; k < n; k++) {
        cx.wait_front(NX);
        co.reserve_back(1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_x);
        copy_tile_to_dst_init_short(cb_x);
        copy_tile(cb_x, 0, 0);
        for (uint32_t s = 1; s < NX; s++) {
            copy_tile_to_dst_init_short(cb_x);
            copy_tile(cb_x, s, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        if (t0 + k < SILU_N) {
            silu_tile_init();
            silu_tile(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);
        cx.pop_front(NX);
    }
}
