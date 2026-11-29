// SPDX-License-Identifier: Apache-2.0
// ink2: Inkling capped SwiGLU (packed: rows = slots), compute (fp32 SFPU, accurate tanh / sigmoid):
//   a = tanh(g * GS) * sigmoid(g) * tanh(u * US)    (GS = 1/4, US = 1/25; the caps' factors 4 * 25 ride on the
//   routing weights, as INK_ALG does), packed to the output format.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_g = 0, cb_u = 1, cb_out = 16;

uint32_t g_k = 0;
inline void copy_in(uint32_t cb, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, g_k, dst);
}

void kernel_main() {
    constexpr uint32_t GS = get_compile_time_arg_val(0);
    constexpr uint32_t US = get_compile_time_arg_val(1);
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_g, cb_g, cb_out);
    CircularBuffer g(cb_g), u(cb_u), out(cb_out);
    pack_reconfig_data_format(cb_out);
    g.wait_front(n);
    u.wait_front(n);
    for (uint32_t k = 0; k < n; k++) {
        g_k = k;
        out.reserve_back(1);
        tile_regs_acquire();
        copy_in(cb_g, 0);
        copy_in(cb_g, 1);
        copy_in(cb_u, 2);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, GS);
        mul_unary_tile(2, US);
        tanh_tile_init();
        tanh_tile(0);
        tanh_tile(2);
        sigmoid_tile_init();
        sigmoid_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        mul_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
    }
    g.pop_front(n);
    u.pop_front(n);
}
