// SPDX-License-Identifier: Apache-2.0
// ink2: attention output gate, compute: out = o * sigmoid(g) in fp32 (accurate sigmoid), packed bf16 (RNE).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_o = 0, cb_g = 1, cb_out = 16;

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_o, cb_o, cb_out);
    CircularBuffer co(cb_o), cg(cb_g), out(cb_out);
    pack_reconfig_data_format(cb_out);
    for (uint32_t k = 0; k < n; k++) {
        co.wait_front(1);
        cg.wait_front(1);
        out.reserve_back(1);
        tile_regs_acquire();
        copy_tile_to_dst_init_short(cb_o);
        copy_tile(cb_o, 0, 0);
        copy_tile_to_dst_init_short(cb_g);
        copy_tile(cb_g, 0, 1);
        sigmoid_tile_init();
        sigmoid_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
        co.pop_front(1);
        cg.pop_front(1);
    }
}
