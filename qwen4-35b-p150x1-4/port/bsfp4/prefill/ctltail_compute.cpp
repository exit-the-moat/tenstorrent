// SPDX-License-Identifier: Apache-2.0
// bsfp4 CTL tail compute (SFPU fp32, the eager op order): fg = tanh(F); t1 = x - fg x; mg = tanh(G); out = t1 + mg mm.
// cb 0 (F, G, x, mm per job) unpacks to DEST in fp32. Runtime args: nj.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t nj = get_arg_val<uint32_t>(0);
    CircularBuffer c0(0), co(16);
    compute_kernel_hw_startup(0, 16);
    if (nj == 0) return;
    pack_reconfig_data_format(16);
    for (uint32_t q = 0; q < nj; q++) {
        c0.wait_front(4);
        tile_regs_acquire();
        copy_tile_init(0);
        copy_tile(0, 0, 0);          // F
        tanh_tile_init();
        tanh_tile(0);                // fg
        copy_tile_init(0);
        copy_tile(0, 2, 1);          // x
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);    // fg x
        sub_binary_tile_init();
        sub_binary_tile(1, 0, 2);    // t1 = x - fg x
        copy_tile_init(0);
        copy_tile(0, 1, 0);          // G
        tanh_tile_init();
        tanh_tile(0);                // mg
        copy_tile_init(0);
        copy_tile(0, 3, 1);          // mm
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);    // mg mm
        add_binary_tile_init();
        add_binary_tile(2, 0, 2);    // out
        tile_regs_commit();
        tile_regs_wait();
        co.reserve_back(1);
        pack_tile(2, 16);
        co.push_back(1);
        tile_regs_release();
        c0.pop_front(4);
    }
}
