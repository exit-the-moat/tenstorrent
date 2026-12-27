// SPDX-License-Identifier: Apache-2.0
// gatek_norm2_v4_compute.cpp: Pure-FPU 2-unit (8/8 DEST!) batched RMSNorm(o) * w * sigmoid(z) compute!
// Zero SFPU mul_binary_tile! Cuts acquires & inits by 2x across all 6 steps.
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
    constexpr uint32_t DT        = get_compile_time_arg_val(0); // 4
    constexpr uint32_t INV_N     = get_compile_time_arg_val(1);
    constexpr uint32_t EPS_BITS  = get_compile_time_arg_val(2);
    constexpr uint32_t O_IS_BF16 = get_compile_time_arg_val(3);
    constexpr uint32_t Z_IS_BF8  = get_compile_time_arg_val(4);
    const uint32_t nu = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_o, cb_o, cb_out);
    CircularBuffer co(cb_o), cz(cb_z), cw(cb_w), c1(cb_ones);
    CircularBuffer csq(cb_sq), cr(cb_r), cn(cb_n), cg(cb_g), cout(cb_out);

    c1.wait_front(1);
    cw.wait_front(DT);

    if constexpr (O_IS_BF16) {
        reconfig_data_format(cb_o, cb_o);
    }

    for (uint32_t u = 0; u < nu; ) {
        const uint32_t nb = (u + 2 <= nu) ? 2u : 1u;
        const uint32_t nt = nb * DT; // 8 or 4

        // 1) sq[0..nt-1] = o^2 (full 8/8 DEST)
        co.wait_front(nt);
        csq.reserve_back(nt);
        if constexpr (!O_IS_BF16) reconfig_data_format(cb_o, cb_o);
        mul_tiles_init(cb_o, cb_o);
        pack_reconfig_data_format(cb_sq);
        tile_regs_acquire();
        for (uint32_t d = 0; d < nt; d++) mul_tiles(cb_o, cb_o, d, d, d);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < nt; d++) pack_tile(d, cb_sq, d);
        tile_regs_release();
        csq.push_back(nt);

        // 2) r[0..nb-1] = rsqrt(sum(sq) * (1/128) + eps)
        csq.wait_front(nt);
        cr.reserve_back(nb);
        if constexpr (!O_IS_BF16) reconfig_data_format(cb_ones, cb_sq);
        matmul_init(cb_sq, cb_ones, 0);
        tile_regs_acquire();
        for (uint32_t b = 0; b < nb; b++) {
            for (uint32_t d = 0; d < DT; d++) matmul_tiles(cb_sq, cb_ones, b * DT + d, 0, b);
        }
        binop_with_scalar_tile_init();
        for (uint32_t b = 0; b < nb; b++) {
            mul_unary_tile(b, INV_N);
            add_unary_tile(b, EPS_BITS);
        }
        rsqrt_tile_init();
        for (uint32_t b = 0; b < nb; b++) rsqrt_tile(b);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t b = 0; b < nb; b++) pack_tile(b, cb_r, b);
        tile_regs_release();
        cr.push_back(nb);
        csq.pop_front(nt);

        // 3) y[0..nt-1] = o * r -> cb_sq (full 8/8 DEST)
        cr.wait_front(nb);
        csq.reserve_back(nt);
        if constexpr (!O_IS_BF16) reconfig_data_format(cb_o, cb_r);
        mul_tiles_init(cb_o, cb_r);
        tile_regs_acquire();
        for (uint32_t b = 0; b < nb; b++) {
            for (uint32_t d = 0; d < DT; d++) mul_tiles(cb_o, cb_r, b * DT + d, b, b * DT + d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < nt; d++) pack_tile(d, cb_sq, d);
        tile_regs_release();
        csq.push_back(nt);
        cr.pop_front(nb);
        co.pop_front(nt);

        // 4) n[0..nt-1] = y * w -> cb_n (full 8/8 DEST)
        csq.wait_front(nt);
        cn.reserve_back(nt);
        if constexpr (!O_IS_BF16) reconfig_data_format(cb_sq, cb_w);
        mul_tiles_init(cb_sq, cb_w);
        tile_regs_acquire();
        for (uint32_t b = 0; b < nb; b++) {
            for (uint32_t d = 0; d < DT; d++) mul_tiles(cb_sq, cb_w, b * DT + d, d, b * DT + d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < nt; d++) pack_tile(d, cb_n, d);
        tile_regs_release();
        cn.push_back(nt);
        csq.pop_front(nt);

        // 5) g[0..nt-1] = sigmoid(z) -> cb_g (full 8/8 DEST)
        cz.wait_front(nt);
        cg.reserve_back(nt);
        if constexpr (Z_IS_BF8) reconfig_data_format_srca(cb_z);
        copy_tile_init(cb_z);
        tile_regs_acquire();
        for (uint32_t d = 0; d < nt; d++) copy_tile(cb_z, d, d);
#ifdef GATEK_SIGMOID
        sigmoid_tile_init();
        for (uint32_t d = 0; d < nt; d++) sigmoid_tile(d);
#else
        silu_tile_init();
        for (uint32_t d = 0; d < nt; d++) silu_tile(d);
#endif
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < nt; d++) pack_tile(d, cb_g, d);
        tile_regs_release();
        cg.push_back(nt);
        cz.pop_front(nt);

        // 6) out[0..nt-1] = n * g -> cb_out (full 8/8 DEST)
        cn.wait_front(nt);
        cg.wait_front(nt);
        cout.reserve_back(nt);
        if constexpr (Z_IS_BF8) reconfig_data_format_srca(cb_n);
        mul_tiles_init(cb_n, cb_g);
        pack_reconfig_data_format(cb_out);
        tile_regs_acquire();
        for (uint32_t d = 0; d < nt; d++) mul_tiles(cb_n, cb_g, d, d, d);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < nt; d++) pack_tile(d, cb_out, d);
        tile_regs_release();
        cout.push_back(nt);
        cn.pop_front(nt);
        cg.pop_front(nt);

        u += nb;
    }
    cw.pop_front(DT);
    c1.pop_front(1);
}
