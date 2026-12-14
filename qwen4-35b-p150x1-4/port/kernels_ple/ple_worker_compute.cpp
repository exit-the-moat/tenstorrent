// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Q4_PLE_FUSE worker compute (64 workers):
//   Stage 1: partial sum(pk^2), sum(hr^2), sum(pv^2) over 4 tiles -> cb_p1 (3 fp32 tiles, col 0 = sum).
//   Stage 2: key = pk * rsqrt_pk * gk, q = hr * rsqrt_hr * gq, partial sum(key * q) -> cb_p2 (1 fp32 tile).
//   Stage 3: gv = pv * gsig, gvn = pv * gvn_scale * gc -> cb_gvn;
//            conv = c0*w0 + c3*w1 + c6*w2 + gvn*w3, out = hr + gv + silu(conv) -> cb_out.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/circular_buffer.h"
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <uint32_t A, uint32_t B, uint32_t O>
inline void ple_mul_row0() {
    sfpi::vFloat a0 = sfpi::dst_reg[A*32+0], b0 = sfpi::dst_reg[B*32+0]; sfpi::dst_reg[O*32+0] = a0 * b0;
    sfpi::vFloat a1 = sfpi::dst_reg[A*32+1], b1 = sfpi::dst_reg[B*32+1]; sfpi::dst_reg[O*32+1] = a1 * b1;
    sfpi::vFloat a8 = sfpi::dst_reg[A*32+8], b8 = sfpi::dst_reg[B*32+8]; sfpi::dst_reg[O*32+8] = a8 * b8;
    sfpi::vFloat a9 = sfpi::dst_reg[A*32+9], b9 = sfpi::dst_reg[B*32+9]; sfpi::dst_reg[O*32+9] = a9 * b9;
}
template <uint32_t A, uint32_t B, uint32_t O>
inline void ple_add_row0() {
    sfpi::vFloat a0 = sfpi::dst_reg[A*32+0], b0 = sfpi::dst_reg[B*32+0]; sfpi::dst_reg[O*32+0] = a0 + b0;
    sfpi::vFloat a1 = sfpi::dst_reg[A*32+1], b1 = sfpi::dst_reg[B*32+1]; sfpi::dst_reg[O*32+1] = a1 + b1;
    sfpi::vFloat a8 = sfpi::dst_reg[A*32+8], b8 = sfpi::dst_reg[B*32+8]; sfpi::dst_reg[O*32+8] = a8 + b8;
    sfpi::vFloat a9 = sfpi::dst_reg[A*32+9], b9 = sfpi::dst_reg[B*32+9]; sfpi::dst_reg[O*32+9] = a9 + b9;
}
template <uint32_t S, uint32_t D>
inline void ple_copy_row0() {
    sfpi::vFloat v0 = sfpi::dst_reg[S*32+0]; sfpi::dst_reg[D*32+0] = v0;
    sfpi::vFloat v1 = sfpi::dst_reg[S*32+1]; sfpi::dst_reg[D*32+1] = v1;
    sfpi::vFloat v8 = sfpi::dst_reg[S*32+8]; sfpi::dst_reg[D*32+8] = v8;
    sfpi::vFloat v9 = sfpi::dst_reg[S*32+9]; sfpi::dst_reg[D*32+9] = v9;
}
}
#endif

constexpr uint32_t cb_pk   = 0;
constexpr uint32_t cb_hr   = 1;
constexpr uint32_t cb_pv   = 2;
constexpr uint32_t cb_gk   = 3;
constexpr uint32_t cb_gq   = 4;
constexpr uint32_t cb_gc   = 5;
constexpr uint32_t cb_w0   = 6;
constexpr uint32_t cb_w1   = 7;
constexpr uint32_t cb_w2   = 8;
constexpr uint32_t cb_w3   = 9;
constexpr uint32_t cb_c0   = 10;
constexpr uint32_t cb_c3   = 11;
constexpr uint32_t cb_c6   = 12;
constexpr uint32_t cb_one  = 13;
constexpr uint32_t cb_p1   = 14;  // 3 fp32
constexpr uint32_t cb_sc1  = 15;  // 2 bf16
constexpr uint32_t cb_p2   = 16;  // 1 fp32
constexpr uint32_t cb_sc2  = 17;  // 2 bf16
constexpr uint32_t cb_gvn  = 18;  // 4 bf16
constexpr uint32_t cb_out  = 19;  // 4 bf16
constexpr uint32_t cb_tmp  = 23;  // 4 bf16 scratch
constexpr uint32_t cb_silu = 24;  // 4 bf16 scratch (silu(conv))

#define PLE_SIG_R(IDX) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, DST_ACCUM_MODE, 2), IDX, VectorMode::R)))
#define PLE_MUL(A, B, O) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::ple_mul_row0<A, B, O>, 0, VectorMode::RC_custom)))
#define PLE_ADD(A, B, O) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::ple_add_row0<A, B, O>, 0, VectorMode::RC_custom)))
#define PLE_COPY(S, D) MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::ple_copy_row0<S, D>, 0, VectorMode::RC_custom)))

inline void sum_sq_4(uint32_t cb_in, uint32_t cb_ones, uint32_t cb_sq, uint32_t cb_dst) {
    CircularBuffer csq(cb_sq), cdst(cb_dst);
    csq.reserve_back(4);
    reconfig_data_format(cb_in, cb_in);
    mul_tiles_init(cb_in, cb_in, false);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_in, cb_in, k, k, k);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_sq);
    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
    tile_regs_release();
    csq.push_back(4);

    csq.wait_front(4);
    cdst.reserve_back(1);
    reconfig_data_format(cb_sq, cb_ones);
    matmul_init(cb_sq, cb_ones, 0);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_sq, cb_ones, k, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_dst);
    pack_tile(0, cb_dst);
    tile_regs_release();
    cdst.push_back(1);
    csq.pop_front(4);
}

void kernel_main() {
    compute_kernel_hw_startup(cb_pk, cb_pk, cb_tmp);

    CircularBuffer cpk(cb_pk), chr(cb_hr), cpv(cb_pv), cone(cb_one);
    cpk.wait_front(4); chr.wait_front(4); cpv.wait_front(4); cone.wait_front(1);

    // Stage 1: sum(pk^2), sum(hr^2), sum(pv^2) -> cb_p1 (3 fp32 tiles)
    sum_sq_4(cb_pk, cb_one, cb_tmp, cb_p1);
    sum_sq_4(cb_hr, cb_one, cb_tmp, cb_p1);
    sum_sq_4(cb_pv, cb_one, cb_tmp, cb_p1);

    // Stage 2: key * q = (pk * gk) * (hr * gq) * (rsqrt_pk * rsqrt_hr) -> sum -> cb_p2
    CircularBuffer cgk(cb_gk), cgq(cb_gq), csc1(cb_sc1), ctmp(cb_tmp), cp2(cb_p2);
    cgk.wait_front(4); cgq.wait_front(4); csc1.wait_front(2);

    ctmp.reserve_back(4);
    reconfig_data_format(cb_pk, cb_gk);
    pack_reconfig_data_format(cb_tmp);
    for (uint32_t k = 0; k < 4; k++) {
        tile_regs_acquire();
        mul_tiles_init(cb_sc1, cb_sc1, false);
        mul_tiles(cb_sc1, cb_sc1, 0, 1, 2);
        mul_tiles_init(cb_pk, cb_gk, false);
        mul_tiles(cb_pk, cb_gk, k, k, 0);
        mul_tiles_init(cb_hr, cb_gq, false);
        mul_tiles(cb_hr, cb_gq, k, k, 1);
        PLE_MUL(0, 1, 0);
        PLE_MUL(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp);
        tile_regs_release();
    }
    ctmp.push_back(4);
    cpk.pop_front(4); cgk.pop_front(4); cgq.pop_front(4); csc1.pop_front(2);

    ctmp.wait_front(4);
    cp2.reserve_back(1);
    reconfig_data_format(cb_tmp, cb_one);
    matmul_init(cb_tmp, cb_one, 0);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_tmp, cb_one, k, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_p2);
    pack_tile(0, cb_p2);
    tile_regs_release();
    cp2.push_back(1);
    ctmp.pop_front(4);
    cone.pop_front(1);

    // Stage 3: gv, gvn, conv, out = hr + gv + silu(conv) — strictly DST[0..3] (SyncHalf fp32!), zero DST reuse by FPU!
    CircularBuffer cgc(cb_gc), csc2(cb_sc2), cw0(cb_w0), cw1(cb_w1), cw2(cb_w2), cw3(cb_w3);
    CircularBuffer cc0(cb_c0), cc3(cb_c3), cc6(cb_c6), cgvn(cb_gvn), cout(cb_out), csilu(cb_silu);
    cgc.wait_front(4); csc2.wait_front(2);
    cw0.wait_front(4); cw1.wait_front(4); cw2.wait_front(4); cw3.wait_front(4);
    cc0.wait_front(4); cc3.wait_front(4); cc6.wait_front(4);

    // 3a: cb_silu = pv * gvn_scale (4 tiles), then cb_gvn & cb_tmp = cb_silu * gc (4 tiles)
    reconfig_data_format(cb_pv, cb_sc2);
    pack_reconfig_data_format(cb_gvn);
    csilu.reserve_back(4);
    mul_tiles_init(cb_pv, cb_sc2);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_pv, cb_sc2, k, 1, k);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_silu);
    tile_regs_release();
    csilu.push_back(4);

    csilu.wait_front(4);
    cgvn.reserve_back(4);
    ctmp.reserve_back(4);
    mul_tiles_init(cb_silu, cb_gc);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_silu, cb_gc, k, k, k);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t k = 0; k < 4; k++) {
        pack_tile(k, cb_gvn);
        pack_tile(k, cb_tmp);
    }
    tile_regs_release();
    cgvn.push_back(4);
    ctmp.push_back(4);
    csilu.pop_front(4);

    // 3b: cb_silu[k] = silu(cb_tmp[k]*w3 + c0*w0 + c3*w1 + c6*w2) using fresh DST[0..3] per tile
    ctmp.wait_front(4);
    csilu.reserve_back(4);
    for (uint32_t k = 0; k < 4; k++) {
        tile_regs_acquire();
        mul_tiles_init(cb_tmp, cb_w3); mul_tiles(cb_tmp, cb_w3, k, k, 0);
        mul_tiles_init(cb_c0,  cb_w0); mul_tiles(cb_c0,  cb_w0, k, k, 1);
        mul_tiles_init(cb_c3,  cb_w1); mul_tiles(cb_c3,  cb_w1, k, k, 2);
        mul_tiles_init(cb_c6,  cb_w2); mul_tiles(cb_c6,  cb_w2, k, k, 3);
        PLE_ADD(0, 1, 0);
        PLE_ADD(2, 3, 2);
        PLE_ADD(0, 2, 0);
        PLE_COPY(0, 1);
        sigmoid_tile_init();
        PLE_SIG_R(1);
        PLE_MUL(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_silu);
        tile_regs_release();
    }
    csilu.push_back(4);
    ctmp.pop_front(4);

    // 3c: cb_out[k] = pv[k]*gsig + (hr[k] + silu_conv[k]) using fresh DST[0..1]
    csilu.wait_front(4);
    cout.reserve_back(4);
    for (uint32_t k = 0; k < 4; k++) {
        tile_regs_acquire();
        mul_tiles_init(cb_pv, cb_sc2);
        mul_tiles(cb_pv, cb_sc2, k, 0, 0);     // DST[0] = gv = pv * gsig
        add_tiles_init(cb_hr, cb_silu, false);
        add_tiles(cb_hr, cb_silu, k, k, 1);    // DST[1] = hr + silu(conv)
        PLE_ADD(0, 1, 0);                      // DST[0] = hr + gv + silu(conv)
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    cout.push_back(4);
    csilu.pop_front(4);
    cpv.pop_front(4); chr.pop_front(4); cgc.pop_front(4); csc2.pop_front(2);
    cw0.pop_front(4); cw1.pop_front(4); cw2.pop_front(4); cw3.pop_front(4);
    cc0.pop_front(4); cc3.pop_front(4); cc6.pop_front(4);
}
