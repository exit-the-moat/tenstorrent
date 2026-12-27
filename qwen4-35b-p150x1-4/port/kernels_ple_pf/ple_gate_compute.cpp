// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// PFL_PLE_FAST: 110-core fused PLE gate + rms_norm(gv)*wc compute (fp32 DST).
// Exact math matching DevPLE:
//   g = sum_c(k*h*wk*wq) * rsqrt(mean(k^2)+eps) * rsqrt(mean(h^2)+eps) / sqrt(H)
//   gate = sigmoid(sign(g) * sqrt(clamp(|g|, 1e-6, 1e30)))
//   gvn = (gate * rsqrt(gate^2 * mean(vr^2) + eps)) * vr * wc
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_h = 0, cb_k = 1, cb_vr = 2, cb_wkq = 3, cb_wc = 4, cb_ones = 5;
constexpr uint32_t cb_h2 = 6, cb_k2 = 7, cb_v2 = 8, cb_kh = 9, cb_tmp = 10;
constexpr uint32_t cb_s = 11, cb_scale = 12;
constexpr uint32_t cb_gvn = 16, cb_gate = 17;

void kernel_main() {
    constexpr uint32_t NT         = get_compile_time_arg_val(0);  // 64
    constexpr uint32_t INV_H_BITS = get_compile_time_arg_val(1);  // 1.0f / 2048.0f
    constexpr uint32_t INV_S_BITS = get_compile_time_arg_val(2);  // 1.0f / sqrt(2048.0f)
    constexpr uint32_t EPS_BITS   = get_compile_time_arg_val(3);  // 1e-6f
    constexpr uint32_t BIG_BITS   = get_compile_time_arg_val(4);  // 1e30f

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t u1 = get_arg_val<uint32_t>(1);

    constexpr uint32_t B = 8;
    compute_kernel_hw_startup(cb_h, cb_k, cb_h2);
    CircularBuffer ch(cb_h), ck(cb_k), cvr(cb_vr), cwkq(cb_wkq), cwc(cb_wc), cones(cb_ones);
    CircularBuffer ch2(cb_h2), ck2(cb_k2), cv2(cb_v2), ckh(cb_kh), ctmp(cb_tmp);
    CircularBuffer cs(cb_s), cscale(cb_scale), cgvn(cb_gvn), cgate(cb_gate);

    cones.wait_front(1);

    for (uint32_t u = u0; u < u1; u++) {
        // Pass 1a: compute h^2, k^2, h*k*wkq into 64-tile L1 buffers
        ch2.reserve_back(NT);
        ck2.reserve_back(NT);
        ckh.reserve_back(NT);
        for (uint32_t b = 0; b < NT; b += B) {
            ch.wait_front(B);
            ck.wait_front(B);
            cwkq.wait_front(B);

            // h^2 -> cb_h2
            reconfig_data_format(cb_h, cb_h);
            pack_reconfig_data_format(cb_h2);
            mul_tiles_init(cb_h, cb_h);
            for (uint32_t i = 0; i < B; i += 4) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_h, cb_h, i + k, i + k, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_h2);
                tile_regs_release();
            }

            // k^2 -> cb_k2
            reconfig_data_format(cb_k, cb_k);
            pack_reconfig_data_format(cb_k2);
            mul_tiles_init(cb_k, cb_k);
            for (uint32_t i = 0; i < B; i += 4) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_k, cb_k, i + k, i + k, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_k2);
                tile_regs_release();
            }

            // h * k -> cb_tmp, then tmp * wkq -> cb_kh
            ctmp.reserve_back(B);
            reconfig_data_format(cb_h, cb_k);
            pack_reconfig_data_format(cb_tmp);
            mul_tiles_init(cb_h, cb_k);
            for (uint32_t i = 0; i < B; i += 4) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_h, cb_k, i + k, i + k, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_tmp);
                tile_regs_release();
            }
            ctmp.push_back(B);
            ch.pop_front(B);
            ck.pop_front(B);

            ctmp.wait_front(B);
            reconfig_data_format(cb_tmp, cb_wkq);
            pack_reconfig_data_format(cb_kh);
            mul_tiles_init(cb_tmp, cb_wkq);
            for (uint32_t i = 0; i < B; i += 4) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_tmp, cb_wkq, i + k, i + k, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_kh);
                tile_regs_release();
            }
            ctmp.pop_front(B);
            cwkq.pop_front(B);
        }
        ch2.push_back(NT);
        ck2.push_back(NT);
        ckh.push_back(NT);

        // Pass 1b: vr^2 -> cb_v2 (vr is already all NT tiles in cb_vr)
        cvr.wait_front(NT);
        cv2.reserve_back(NT);
        reconfig_data_format(cb_vr, cb_vr);
        pack_reconfig_data_format(cb_v2);
        mul_tiles_init(cb_vr, cb_vr);
        for (uint32_t i = 0; i < NT; i += 4) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_vr, cb_vr, i + k, i + k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_v2);
            tile_regs_release();
        }
        cv2.push_back(NT);

        // Pass 1c: 4 exact fp32 row-sums via matmul_tiles(..., cb_ones) -> cb_s (4 fp32 tiles)
        // [0] = inv_h = rsqrt(mean(h^2) + eps)
        // [1] = inv_k = rsqrt(mean(k^2) + eps)
        // [2] = mean_v2 = mean(vr^2)
        // [3] = dot_scaled = sum(h*k*wkq) / sqrt(H)
        ch2.wait_front(NT);
        ck2.wait_front(NT);
        cv2.wait_front(NT);
        ckh.wait_front(NT);

        reconfig_data_format(cb_h2, cb_ones);
        pack_reconfig_data_format(cb_s);
        matmul_init(cb_h2, cb_ones, cb_s);

        // [0]: inv_h
        cs.reserve_back(1);
        tile_regs_acquire();
        for (uint32_t c = 0; c < NT; c++) matmul_tiles(cb_h2, cb_ones, c, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_H_BITS);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_s);
        tile_regs_release();
        cs.push_back(1);
        ch2.pop_front(NT);

        // [1]: inv_k
        cs.reserve_back(1);
        reconfig_data_format(cb_k2, cb_ones);
        matmul_init(cb_k2, cb_ones, cb_s);
        tile_regs_acquire();
        for (uint32_t c = 0; c < NT; c++) matmul_tiles(cb_k2, cb_ones, c, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_H_BITS);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_s);
        tile_regs_release();
        cs.push_back(1);
        ck2.pop_front(NT);

        // [2]: mean_v2
        cs.reserve_back(1);
        reconfig_data_format(cb_v2, cb_ones);
        matmul_init(cb_v2, cb_ones, cb_s);
        tile_regs_acquire();
        for (uint32_t c = 0; c < NT; c++) matmul_tiles(cb_v2, cb_ones, c, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_H_BITS);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_s);
        tile_regs_release();
        cs.push_back(1);
        cv2.pop_front(NT);

        // [3]: dot_scaled
        cs.reserve_back(1);
        reconfig_data_format(cb_kh, cb_ones);
        matmul_init(cb_kh, cb_ones, cb_s);
        tile_regs_acquire();
        for (uint32_t c = 0; c < NT; c++) matmul_tiles(cb_kh, cb_ones, c, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_S_BITS);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_s);
        tile_regs_release();
        cs.push_back(1);
        ckh.pop_front(NT);

        // Pass 1d: compute gate -> cb_gate (bf16 out) & scale_v -> cb_scale (bf16 L1)
        cs.wait_front(4);
        cgate.reserve_back(1);
        cscale.reserve_back(1);
        reconfig_data_format_srca(cb_s);
        copy_tile_to_dst_init_short(cb_s);

        tile_regs_acquire();
        copy_tile(cb_s, 0, 0);  // dst 0 = inv_h
        copy_tile(cb_s, 1, 1);  // dst 1 = inv_k
        copy_tile(cb_s, 3, 2);  // dst 2 = dot_scaled
        mul_binary_tile_init();
        mul_binary_tile(2, 0, 2);
        mul_binary_tile(2, 1, 2);  // dst 2 = g
        // Save g into dst 3 via copy_dest_values? No, compute g into dst 3 too from cb_s:
        copy_tile(cb_s, 3, 3);
        mul_binary_tile_init();
        mul_binary_tile(3, 0, 3);
        mul_binary_tile(3, 1, 3);  // dst 3 = g

        // dst 3 = sqrt(clamp(|g|, 1e-6, 1e30))
        abs_tile_init();
        abs_tile(3);
        clamp_tile_init();
        clamp_tile(3, EPS_BITS, BIG_BITS);
        sqrt_tile_init();
        sqrt_tile(3);

        // dst 2 = sigmoid(sign(g) * dst 3) = gate
        sign_tile_init();
        sign_tile(2);
        mul_binary_tile_init();
        mul_binary_tile(2, 3, 2);
        sigmoid_tile_init();
        sigmoid_tile(2);

        // Now dst 2 = gate! Compute scale_v = gate * rsqrt(gate^2 * mean_v2 + eps) in dst 0:
        copy_tile_to_dst_init_short(cb_s);
        copy_tile(cb_s, 2, 1);  // dst 1 = mean_v2
        mul_binary_tile_init();
        mul_binary_tile(2, 2, 0);  // dst 0 = gate^2
        mul_binary_tile(0, 1, 0);  // dst 0 = gate^2 * mean_v2
        binop_with_scalar_tile_init();
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);             // dst 0 = inv_gv
        mul_binary_tile_init();
        mul_binary_tile(2, 0, 0);  // dst 0 = gate * inv_gv = scale_v

        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_gate);
        pack_tile(2, cb_gate);
        pack_reconfig_data_format(cb_scale);
        pack_tile(0, cb_scale);
        tile_regs_release();
        cgate.push_back(1);
        cscale.push_back(1);
        cs.pop_front(4);

        // Pass 2: gvn[nt] = (vr[nt] * scale_v) * wc[nt]
        cscale.wait_front(1);
        for (uint32_t b = 0; b < NT; b += B) {
            cwc.wait_front(B);
            ctmp.reserve_back(B);
            reconfig_data_format(cb_vr, cb_scale);
            pack_reconfig_data_format(cb_tmp);
            mul_tiles_init(cb_vr, cb_scale);
            for (uint32_t i = 0; i < B; i += 4) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_vr, cb_scale, b + i + k, 0, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_tmp);
                tile_regs_release();
            }
            ctmp.push_back(B);

            ctmp.wait_front(B);
            cgvn.reserve_back(B);
            reconfig_data_format(cb_tmp, cb_wc);
            pack_reconfig_data_format(cb_gvn);
            mul_tiles_init(cb_tmp, cb_wc);
            for (uint32_t i = 0; i < B; i += 4) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_tmp, cb_wc, i + k, i + k, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_gvn);
                tile_regs_release();
            }
            cgvn.push_back(B);
            ctmp.pop_front(B);
            cwc.pop_front(B);
        }
        cscale.pop_front(1);
        cvr.pop_front(NT);
    }
    cones.pop_front(1);
}
