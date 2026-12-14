// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Q4_PLE_FUSE reducer compute (4 stream reducers s = 0..3):
//   Stage 1: mean_pk2 = sum(sp)/2048, mean_hr2 = sum(sh)/2048, mean_pv2 = sum(sv)/2048 (saved in cb_mpv!)
//            -> rsqrt(mean_pk2 + EPS) in col 0, rsqrt(mean_hr2 + EPS) in col 1 -> cb_ro1 (bf16).
//   Stage 2: g = sum(dot) / sqrt(2048) -> g_s = sign(g) * sqrt(max(|g|, 1e-6)) -> gsig = sigmoid(g_s)
//            -> gvn_scale = gsig * rsqrt(gsig*gsig * mean_pv2 + EPS)
//            -> [gsig, gvn_scale] in col 0, col 1 -> cb_ro2 (bf16).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/circular_buffer.h"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void ple_pack_col01_stage1() {
    // DST[0] col 0 = rsqrt_pk (lane 0 of dst_reg[0])
    // DST[1] col 0 = rsqrt_hr (lane 0 of dst_reg[32])
    // Put rsqrt_hr into col 1 (lane 0 of dst_reg[1]!)
    sfpi::vFloat r = sfpi::dst_reg[32];
    sfpi::dst_reg[1] = r;
}
inline void ple_signed_sqrt_clamp(uint32_t clamp_bits) {
    // Input g is in DST[0] col 1 (dst_reg[1] lane 0, because cb_ro col 1 = 1/sqrt(2048)!)
    // Compute sign(g) * sqrt(max(|g|, 1e-6)) and place in DST[0] col 0 (dst_reg[0])!
    sfpi::vFloat g = sfpi::dst_reg[1];
    sfpi::vFloat ag = sfpi::abs(g);
    sfpi::vFloat eps = sfpi::vFloat(1e-6f);
    v_if (ag < eps) {
        ag = eps;
    }
    v_endif;
    // Place clamped |g| in dst_reg[0] for sqrt_tile, and save sign (+1 / -1) in dst_reg[32] (DST[1] col 0)
    sfpi::vFloat sgn = sfpi::vFloat(0.0f);
    v_if (g > sfpi::vFloat(0.0f)) {
        sgn = sfpi::vFloat(1.0f);
    } v_elseif (g < sfpi::vFloat(0.0f)) {
        sgn = sfpi::vFloat(-1.0f);
    }
    v_endif;
    sfpi::dst_reg[0] = ag;
    sfpi::dst_reg[32] = sgn;
}
inline void ple_apply_sign() {
    sfpi::vFloat v = sfpi::dst_reg[0], s = sfpi::dst_reg[32];
    sfpi::dst_reg[0] = v * s;
}
inline void ple_prep_gvn_denom(uint32_t eps_bits) {
    // DST[0] col 0 = gsig, DST[1] col 0 = mean_pv2 -> put gsig*gsig*mean_pv2 + EPS into DST[1] col 0!
    sfpi::vFloat gsig = sfpi::dst_reg[0];
    sfpi::vFloat mpv  = sfpi::dst_reg[32];
    sfpi::vFloat eps  = sfpi::vFloat(1e-6f);  // exact EPS = 1e-6f
    sfpi::dst_reg[32] = gsig * gsig * mpv + eps;
}
inline void ple_pack_col01_stage2() {
    // DST[0] col 0 = gsig, DST[1] col 0 = rsqrt(denom) -> put gsig * rsqrt(denom) into DST[0] col 1 (dst_reg[1])!
    sfpi::vFloat gsig = sfpi::dst_reg[0];
    sfpi::vFloat rsq  = sfpi::dst_reg[32];
    sfpi::dst_reg[1] = gsig * rsq;
}
}
#endif

constexpr uint32_t cb_ri1 = 0;  // 3 fp32
constexpr uint32_t cb_ro1 = 1;  // 1 bf16
constexpr uint32_t cb_ri2 = 2;  // 1 fp32
constexpr uint32_t cb_ro2 = 3;  // 1 bf16
constexpr uint32_t cb_ro  = 4;  // 1 fp32
constexpr uint32_t cb_mpv = 5;  // 1 fp32 (local saved mean_pv2)

#define PLE_RSQRT_R(IDX) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (false, 2, false, false, false), IDX, VectorMode::R)))
#define PLE_SQRT_R(IDX)  MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sqrt, (false, 2, false, false, false), IDX, VectorMode::R)))
#define PLE_SIG_R(IDX)   MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, DST_ACCUM_MODE, 2), IDX, VectorMode::R)))

void kernel_main() {
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(0);

    compute_kernel_hw_startup(cb_ri1, cb_ro, cb_mpv);
    CircularBuffer cri1(cb_ri1), cro1(cb_ro1), cri2(cb_ri2), cro2(cb_ro2), cro(cb_ro), cmpv(cb_mpv);

    cro.wait_front(1);
    cri1.wait_front(3);

    // Stage 1: mean_pk2 -> DST[0], mean_hr2 -> DST[1], mean_pv2 -> DST[2]
    matmul_init(cb_ri1, cb_ro, 0);
    tile_regs_acquire();
    matmul_tiles(cb_ri1, cb_ro, 0, 0, 0);  // col 0 = sum(sp) / 2048
    matmul_tiles(cb_ri1, cb_ro, 1, 0, 1);  // col 0 = sum(sh) / 2048
    matmul_tiles(cb_ri1, cb_ro, 2, 0, 2);  // col 0 = sum(sv) / 2048

    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_BITS);
    add_unary_tile(1, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    rsqrt_tile(1);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::ple_pack_col01_stage1, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    tile_regs_wait();
    cro1.reserve_back(1);
    pack_reconfig_data_format(cb_ro1);
    pack_tile(0, cb_ro1);
    cmpv.reserve_back(1);
    pack_reconfig_data_format(cb_mpv);
    pack_tile(2, cb_mpv);
    tile_regs_release();
    cro1.push_back(1);
    cmpv.push_back(1);
    cri1.pop_front(3);

    // Stage 2: dot -> g -> g_s -> gsig & gvn_scale
    cri2.wait_front(1);
    cmpv.wait_front(1);
    reconfig_data_format(cb_ri2, cb_ro);
    matmul_init(cb_ri2, cb_ro, 0);
    tile_regs_acquire();
    matmul_tiles(cb_ri2, cb_ro, 0, 0, 0);  // col 1 = sum(dot) / sqrt(2048)!
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::ple_signed_sqrt_clamp, 0, VectorMode::RC_custom, EPS_BITS)));
    sqrt_tile_init();
    sqrt_tile(0);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::ple_apply_sign, 0, VectorMode::RC_custom)));
    sigmoid_tile_init();
    PLE_SIG_R(0);                          // DST[0] col 0 = gsig
    reconfig_data_format_srca(cb_mpv);
    copy_tile_init(cb_mpv);
    copy_tile(cb_mpv, 0, 1);               // DST[1] col 0 = mean_pv2 (fp32 unpack_to_dest!)
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::ple_prep_gvn_denom, 0, VectorMode::RC_custom, EPS_BITS)));
    rsqrt_tile_init();
    rsqrt_tile(1);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::ple_pack_col01_stage2, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    tile_regs_wait();
    cro2.reserve_back(1);
    pack_reconfig_data_format(cb_ro2);
    pack_tile(0, cb_ro2);
    tile_regs_release();
    cro2.push_back(1);
    cri2.pop_front(1);
    cmpv.pop_front(1);
    cro.pop_front(1);
}
