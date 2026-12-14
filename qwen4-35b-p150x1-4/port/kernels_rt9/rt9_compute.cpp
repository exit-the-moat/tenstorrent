// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Q4_RT9_FUSE v4 compute kernel (9*KS cores, KS in {4, 8}):
//   - All cores: (64/KS)-tile matmul into fp32 DST[0].
//   - Reducer cores (ks == 0): (KS-1)-way K-reduction in-place in fp32 DST[0] (4-instr sfpi row-0 add).
//   - Core (0, 0): overlapped VectorMode::R sigmoid(g) + 2-pass fused softmax -> cb_out.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/dataflow/circular_buffer.h"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void rt9_add_row0() {
    sfpi::vFloat a0 = sfpi::dst_reg[0], b0 = sfpi::dst_reg[32]; sfpi::dst_reg[0] = a0 + b0;
    sfpi::vFloat a1 = sfpi::dst_reg[1], b1 = sfpi::dst_reg[33]; sfpi::dst_reg[1] = a1 + b1;
    sfpi::vFloat a8 = sfpi::dst_reg[8], b8 = sfpi::dst_reg[40]; sfpi::dst_reg[8] = a8 + b8;
    sfpi::vFloat a9 = sfpi::dst_reg[9], b9 = sfpi::dst_reg[41]; sfpi::dst_reg[9] = a9 + b9;
}
inline void rt9_mul_col0_7() {
    sfpi::vFloat a0 = sfpi::dst_reg[0], b0 = sfpi::dst_reg[32]; sfpi::dst_reg[0] = a0 * b0;
    sfpi::vFloat a1 = sfpi::dst_reg[1], b1 = sfpi::dst_reg[33]; sfpi::dst_reg[1] = a1 * b1;
}
}
#endif

constexpr uint32_t cb_a0 = 0, cb_a1 = 1, cb_w0 = 2, cb_w1 = 3, cb_p = 4;
constexpr uint32_t cb_kred = 5, cb_sum = 6;
constexpr uint32_t cb_x = 9, cb_m = 10, cb_ones = 11, cb_e = 12;
constexpr uint32_t cb_g = 14, cb_gs = 15, cb_out = 16;

#define RT9_SIG_R(IDX) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, DST_ACCUM_MODE, 2), IDX, VectorMode::R)))

void kernel_main() {
    constexpr uint32_t KS   = get_compile_time_arg_val(0);
    constexpr uint32_t HALF = 32 / KS;
    const uint32_t nt = get_arg_val<uint32_t>(0);
    const uint32_t ks = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_w0, cb_a0, cb_p);
    matmul_init(cb_a0, cb_w0, 0);
    CircularBuffer ca0(cb_a0), ca1(cb_a1), cw0(cb_w0), cw1(cb_w1), cp(cb_p);

    ca0.wait_front(HALF);
    cw0.wait_front(HALF);
    tile_regs_acquire();
    for (uint32_t i = 0; i < HALF; i++) {
        matmul_tiles(cb_a0, cb_w0, i, i, 0);
    }
    ca1.wait_front(HALF);
    cw1.wait_front(HALF);
    for (uint32_t i = 0; i < HALF; i++) {
        matmul_tiles(cb_a1, cb_w1, i, i, 0);
    }
    ca0.pop_front(HALF);
    cw0.pop_front(HALF);
    ca1.pop_front(HALF);
    cw1.pop_front(HALF);

    if (ks > 0) {
        tile_regs_commit();
        tile_regs_wait();
        cp.reserve_back(1);
        pack_reconfig_data_format(cb_p);
        pack_tile(0, cb_p);
        tile_regs_release();
        cp.push_back(1);
        return;
    }

    CircularBuffer ckred(cb_kred), csum(cb_sum);
    ckred.wait_front(KS - 1);
    reconfig_data_format_srca(cb_kred);
    copy_tile_init(cb_kred);
    for (uint32_t j = 0; j < KS - 1; j++) {
        copy_tile(cb_kred, j, 1);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rt9_add_row0, 0, VectorMode::RC_custom)));
    }
    tile_regs_commit();
    tile_regs_wait();
    csum.reserve_back(1);
    pack_reconfig_data_format(cb_sum);
    pack_tile(0, cb_sum);
    tile_regs_release();
    csum.push_back(1);
    ckred.pop_front(KS - 1);

    if (nt > 0) return;

    CircularBuffer cg(cb_g), cgs(cb_gs), cx(cb_x), cm(cb_m), cones(cb_ones), ce(cb_e), cout(cb_out);

    cg.wait_front(1);
    cgs.reserve_back(1);
    reconfig_data_format_srca(cb_g);
    copy_tile_init(cb_g);
    tile_regs_acquire();
    copy_tile(cb_g, 0, 0);
    sigmoid_tile_init();
    RT9_SIG_R(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_gs);
    tile_regs_release();
    cgs.push_back(1);
    cg.pop_front(1);

    cx.wait_front(1);
    cm.wait_front(1);
    ce.reserve_back(1);
    reconfig_data_format(cb_x, cb_m);
    sub_tiles_init(cb_x, cb_m);
    tile_regs_acquire();
    sub_tiles(cb_x, cb_m, 0, 0, 0);
    exp_tile_init();
    exp_tile(0, VectorMode::R);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_e);
    tile_regs_release();
    ce.push_back(1);
    cx.pop_front(1);
    cm.pop_front(1);

    cones.wait_front(1);
    ce.wait_front(1);
    cout.reserve_back(1);
    reconfig_data_format(cb_e, cb_ones);
    matmul_init(cb_e, cb_ones, 0);
    tile_regs_acquire();
    matmul_tiles(cb_e, cb_ones, 0, 0, 0);
    recip_tile_init();
    recip_tile(0, VectorMode::R);
    copy_tile_init(cb_e);
    copy_tile(cb_e, 0, 1);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rt9_mul_col0_7, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cout.push_back(1);
    ce.pop_front(1);
    cones.pop_front(1);
}
