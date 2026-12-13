// SPDX-License-Identifier: Apache-2.0
// kv_write_paged_b4_bf8_compute.cpp: Unpack bfloat8_b -> bfloat16, then repack patched bfloat16 -> bfloat8_b.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in = 0, cb_bf16 = 2, cb_patched = 3, cb_out = 16;

void kernel_main() {
    const uint32_t b_start = get_arg_val<uint32_t>(0);
    const uint32_t b_end   = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_in, cb_in, cb_bf16);
    CircularBuffer cin(cb_in), cbf(cb_bf16), cpat(cb_patched), cout(cb_out);

    for (uint32_t b = b_start; b < b_end; b++) {
        // 1. Unpack 2 bfloat8_b tiles -> bfloat16
        cin.wait_front(2);
        cbf.reserve_back(2);
        reconfig_data_format_srca(cb_in);
        copy_tile_init(cb_in);
        pack_reconfig_data_format(cb_bf16);
        tile_regs_acquire();
        copy_tile(cb_in, 0, 0);
        copy_tile(cb_in, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_bf16);
        pack_tile(1, cb_bf16);
        tile_regs_release();
        cbf.push_back(2);
        cin.pop_front(2);

        // 2. Repack 2 patched bfloat16 tiles -> bfloat8_b
        cpat.wait_front(2);
        cout.reserve_back(2);
        reconfig_data_format_srca(cb_patched);
        copy_tile_init(cb_patched);
        pack_reconfig_data_format(cb_out);
        tile_regs_acquire();
        copy_tile(cb_patched, 0, 0);
        copy_tile(cb_patched, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        pack_tile(1, cb_out);
        tile_regs_release();
        cout.push_back(2);
        cpat.pop_front(2);
    }
}
