// SPDX-License-Identifier: Apache-2.0
// ink2: weighted combine, compute: out_t = sum_k d_k,t * w_k (fp32 SFPU, slot order), packed to the output format.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_d = 0, cb_w = 1, cb_out = 16;

inline void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_d, cb_d, cb_out);
    CircularBuffer cd(cb_d), cw(cb_w), out(cb_out);
    cw.wait_front(K);
    pack_reconfig_data_format(cb_out);
    for (uint32_t i = 0; i < n; i++) {
        cd.wait_front(K);
        out.reserve_back(1);
        tile_regs_acquire();
        copy_in(cb_d, 0, 0);
        copy_in(cb_w, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        for (uint32_t k = 1; k < K; k++) {
            copy_in(cb_d, k, 1);
            copy_in(cb_w, k, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
        cd.pop_front(K);
    }
    cw.pop_front(K);
}
