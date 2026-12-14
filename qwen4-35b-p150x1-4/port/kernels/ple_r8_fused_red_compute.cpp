// SPDX-License-Identifier: Apache-2.0
// ple_r8_fused_red_compute.cpp: R=8 stream reducer compute for rows 0..7!
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void ple_pack_col01_stage1_r8() {
    sfpi::vFloat r0 = sfpi::dst_reg[32]; sfpi::dst_reg[1] = r0;
    sfpi::vFloat r1 = sfpi::dst_reg[34]; sfpi::dst_reg[3] = r1;
}
inline void ple_signed_sqrt_clamp_r8(uint32_t clamp_bits) {
    (void)clamp_bits;
    for (uint32_t d0 = 0; d0 <= 2; d0 += 2) {
        sfpi::vFloat g = sfpi::dst_reg[d0 + 1];
        sfpi::vFloat ag = sfpi::abs(g);
        sfpi::vFloat eps = sfpi::vFloat(1e-6f);
        v_if (ag < eps) {
            ag = eps;
        }
        v_endif;
        sfpi::vFloat sgn = sfpi::vFloat(0.0f);
        v_if (g > sfpi::vFloat(0.0f)) {
            sgn = sfpi::vFloat(1.0f);
        } v_elseif (g < sfpi::vFloat(0.0f)) {
            sgn = sfpi::vFloat(-1.0f);
        }
        v_endif;
        sfpi::dst_reg[d0] = ag;
        sfpi::dst_reg[32 + d0] = sgn;
    }
}
inline void ple_apply_sign_r8() {
    for (uint32_t d0 = 0; d0 <= 2; d0 += 2) {
        sfpi::vFloat v = sfpi::dst_reg[d0], s = sfpi::dst_reg[32 + d0];
        sfpi::dst_reg[d0] = v * s;
    }
}
inline void ple_prep_gvn_denom_r8(uint32_t eps_bits) {
    (void)eps_bits;
    for (uint32_t d0 = 0; d0 <= 2; d0 += 2) {
        sfpi::vFloat gsig = sfpi::dst_reg[d0];
        sfpi::vFloat mpv  = sfpi::dst_reg[32 + d0];
        sfpi::vFloat eps  = sfpi::vFloat(1e-6f);
        sfpi::dst_reg[32 + d0] = gsig * gsig * mpv + eps;
    }
}
inline void ple_pack_col01_stage2_r8() {
    for (uint32_t d0 = 0; d0 <= 2; d0 += 2) {
        sfpi::vFloat gsig = sfpi::dst_reg[d0];
        sfpi::vFloat rsq  = sfpi::dst_reg[32 + d0];
        sfpi::dst_reg[d0 + 1] = gsig * rsq;
    }
}
}
#endif

constexpr uint32_t cb_ri1 = 0;
constexpr uint32_t cb_ro1 = 1;
constexpr uint32_t cb_ri2 = 2;
constexpr uint32_t cb_ro2 = 3;
constexpr uint32_t cb_ro  = 4;
constexpr uint32_t cb_mpv = 5;

#define PLE_SIG_R(IDX)   MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, DST_ACCUM_MODE, 8), IDX, VectorMode::R)))

void kernel_main() {
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(0);

    compute_kernel_hw_startup(cb_ri1, cb_ro, cb_mpv);
    CircularBuffer cri1(cb_ri1), cro1(cb_ro1), cri2(cb_ri2), cro2(cb_ro2), cro(cb_ro), cmpv(cb_mpv);

    cro.wait_front(1);
    cri1.wait_front(3);

    matmul_init(cb_ri1, cb_ro, 0);
    tile_regs_acquire();
    matmul_tiles(cb_ri1, cb_ro, 0, 0, 0);
    matmul_tiles(cb_ri1, cb_ro, 1, 0, 1);
    matmul_tiles(cb_ri1, cb_ro, 2, 0, 2);

    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_BITS);
    add_unary_tile(1, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    rsqrt_tile(1);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::ple_pack_col01_stage1_r8, 0, VectorMode::RC_custom)));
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

    cri2.wait_front(1);
    cmpv.wait_front(1);
    reconfig_data_format(cb_ri2, cb_ro);
    matmul_init(cb_ri2, cb_ro, 0);
    tile_regs_acquire();
    matmul_tiles(cb_ri2, cb_ro, 0, 0, 0);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::ple_signed_sqrt_clamp_r8, 0, VectorMode::RC_custom, EPS_BITS)));
    sqrt_tile_init();
    sqrt_tile(0);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::ple_apply_sign_r8, 0, VectorMode::RC_custom)));
    sigmoid_tile_init();
    PLE_SIG_R(0);
    reconfig_data_format_srca(cb_mpv);
    copy_tile_init(cb_mpv);
    copy_tile(cb_mpv, 0, 1);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::ple_prep_gvn_denom_r8, 0, VectorMode::RC_custom, EPS_BITS)));
    rsqrt_tile_init();
    rsqrt_tile(1);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::ple_pack_col01_stage2_r8, 0, VectorMode::RC_custom)));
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
