// SPDX-License-Identifier: Apache-2.0
// ink2: loop-controller merge, compute (fp32 SFPU, accurate tanh):
//   out = (x - tanh(f) * x) + tanh(g) * m       (= Inkling2LoopMessageGate's (1 - forget) x + gain m, ALG order)

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_f = 0, cb_g = 1, cb_x = 2, cb_m = 3, cb_out = 16;

inline void copy_in(uint32_t cb, uint32_t dst) {
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, 0, dst);
}

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_f, cb_f, cb_out);
    pack_reconfig_data_format(cb_out);
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t c = cb_f; c <= cb_m; c++) {
            CircularBuffer(c).wait_front(1);
        }
        CircularBuffer(cb_out).reserve_back(1);
        tile_regs_acquire();
        copy_in(cb_f, 0);
        copy_in(cb_x, 1);
        copy_in(cb_g, 2);
        copy_in(cb_m, 3);
        tanh_tile_init();
        tanh_tile(0);
        tanh_tile(2);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);   // tanh(f) * x
        sub_binary_tile_init();
        sub_binary_tile(1, 0, 1);   // x - tanh(f) * x
        mul_binary_tile_init();
        mul_binary_tile(2, 3, 2);   // tanh(g) * m
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(1, cb_out);
        tile_regs_release();
        CircularBuffer(cb_out).push_back(1);
        for (uint32_t c = cb_f; c <= cb_m; c++) {
            CircularBuffer(c).pop_front(1);
        }
    }
}
