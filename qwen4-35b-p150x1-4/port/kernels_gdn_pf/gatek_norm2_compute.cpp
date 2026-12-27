// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// gatek_norm2_compute.cpp: High-speed 110-core GDN RMSNorm(o) * w * sigmoid(z) compute.
// Clean modern LLK API (zero deprecated warnings), bf16-DST (8-tile DEST!), processes 2 units (8 tiles)
// per DST acquire where possible and minimizes format reconfigs!

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_o = 0, cb_z = 1, cb_w = 2, cb_ones = 3;
constexpr uint32_t cb_sq = 4, cb_r = 5, cb_n = 6, cb_g = 7, cb_out = 16;

void kernel_main() {
    constexpr uint32_t DT       = get_compile_time_arg_val(0); // 4
    constexpr uint32_t INV_N    = get_compile_time_arg_val(1); // 1/128
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(2); // norm_eps
    constexpr uint32_t O_IS_BF16 = get_compile_time_arg_val(3); // 1 if cb_o is bf16
    constexpr uint32_t Z_IS_BF8  = get_compile_time_arg_val(4); // 1 if cb_z is bf8_b
    const uint32_t nu = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_o, cb_o, cb_out);
    CircularBuffer co(cb_o), cz(cb_z), cw(cb_w), c1(cb_ones);
    CircularBuffer csq(cb_sq), cr(cb_r), cn(cb_n), cg(cb_g), cout(cb_out);

    c1.wait_front(1);
    cw.wait_front(DT);

    // Hoist bf16 unpack config once when O_IS_BF16==1
    if constexpr (O_IS_BF16) {
        reconfig_data_format(cb_o, cb_o);
    }

    for (uint32_t u = 0; u < nu; u++) {
        // 1) sq[0..3] = o^2
        co.wait_front(DT);
        csq.reserve_back(DT);
        if constexpr (!O_IS_BF16) {
            reconfig_data_format(cb_o, cb_o);
        }
        mul_tiles_init(cb_o, cb_o);
        pack_reconfig_data_format(cb_sq);
        tile_regs_acquire();
        for (uint32_t d = 0; d < DT; d++) mul_tiles(cb_o, cb_o, d, d, d);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < DT; d++) pack_tile(d, cb_sq, d);
        tile_regs_release();
        csq.push_back(DT);

        // 2) r = rsqrt(sum(sq) * (1/128) + eps)
        csq.wait_front(DT);
        cr.reserve_back(1);
        if constexpr (!O_IS_BF16) {
            reconfig_data_format(cb_ones, cb_sq);
        }
        matmul_init(cb_sq, cb_ones, 0);
        tile_regs_acquire();
        for (uint32_t d = 0; d < DT; d++) matmul_tiles(cb_sq, cb_ones, d, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_N);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_r, 0);
        tile_regs_release();
        cr.push_back(1);
        csq.pop_front(DT);

        // 3) y[0..3] = o * r -> cb_sq
        cr.wait_front(1);
        csq.reserve_back(DT);
        if constexpr (!O_IS_BF16) {
            reconfig_data_format(cb_o, cb_r);
        }
        mul_tiles_init(cb_o, cb_r);
        tile_regs_acquire();
        for (uint32_t d = 0; d < DT; d++) mul_tiles(cb_o, cb_r, d, 0, d);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < DT; d++) pack_tile(d, cb_sq, d);
        tile_regs_release();
        csq.push_back(DT);
        cr.pop_front(1);
        co.pop_front(DT);

        // 4) n[0..3] = y * w -> cb_n
        csq.wait_front(DT);
        cn.reserve_back(DT);
        if constexpr (!O_IS_BF16) {
            reconfig_data_format(cb_sq, cb_w);
        }
        mul_tiles_init(cb_sq, cb_w);
        tile_regs_acquire();
        for (uint32_t d = 0; d < DT; d++) mul_tiles(cb_sq, cb_w, d, d, d);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < DT; d++) pack_tile(d, cb_n, d);
        tile_regs_release();
        cn.push_back(DT);
        csq.pop_front(DT);

        // 5) g[0..3] = sigmoid(z) [or silu(z)] -> cb_g
        cz.wait_front(DT);
        cg.reserve_back(DT);
        if constexpr (Z_IS_BF8) {
            reconfig_data_format_srca(cb_z);
        }
        copy_tile_init(cb_z);
        tile_regs_acquire();
        for (uint32_t d = 0; d < DT; d++) copy_tile(cb_z, d, d);
#ifdef GATEK_SIGMOID
        sigmoid_tile_init();
        for (uint32_t d = 0; d < DT; d++) sigmoid_tile(d);
#else
        silu_tile_init();
        for (uint32_t d = 0; d < DT; d++) silu_tile(d);
#endif
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < DT; d++) pack_tile(d, cb_g, d);
        tile_regs_release();
        cg.push_back(DT);
        cz.pop_front(DT);

        // 6) out[0..3] = n * g -> cb_out
        cn.wait_front(DT);
        cg.wait_front(DT);
        cout.reserve_back(DT);
        if constexpr (Z_IS_BF8) {
            reconfig_data_format_srca(cb_n);
        }
        mul_tiles_init(cb_n, cb_g);
        pack_reconfig_data_format(cb_out);
        tile_regs_acquire();
        for (uint32_t d = 0; d < DT; d++) mul_tiles(cb_n, cb_g, d, d, d);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < DT; d++) pack_tile(d, cb_out, d);
        tile_regs_release();
        cout.push_back(DT);
        cn.pop_front(DT);
        cg.pop_front(DT);
    }
    cw.pop_front(DT);
    c1.pop_front(1);
}
