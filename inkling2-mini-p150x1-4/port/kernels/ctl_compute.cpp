// SPDX-License-Identifier: Apache-2.0
// ink2-small: fused controller step, compute of core k (see ctl_dm.cpp).
//  A: P0 / P1 = sum over its K tiles of row(x or m) @ down (fp32 accumulate), SS = sum of squares (row tile @ its
//     transpose) -> c_part (fp32) for the gather.
//  after the gather (c_g: x set P0, P1, SS, m set P0, P1, SS; rows = cores): column sums (ones row @ G),
//     ix / im = rsqrt(SS / H + eps), h_n = bf16(Sx_n * ix + Sm_n * im) -> c_h.
//  B: F / G packed (row r = N tile c0 + r) = sum_j block_j @ forget / gain tile j; out = x - tanh(F) x + tanh(G) m.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t c_a = 0, c_d = 1, c_part = 2, c_g = 3, c_ones = 4, c_s = 5, c_r = 6, c_h = 7, c_b = 8, c_f = 9,
                   c_gw = 10, c_xm = 11, c_out = 16, c_w = 13, c_t = 14, c_g2 = 15, c_o32 = 17, c_sq = 18, c_rs = 19,
                   c_inv = 20;

#ifdef CTL_ROWS
#define CR_U(N, FN, T, I, ...) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, T, I, VectorMode::R, ##__VA_ARGS__)))
#define CR_B(N, FN, T, A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, T, A, B, O, VectorMode::R)))
#define C_MULS(N, I, P) CR_U(N, calculate_binop_with_scalar, (APPROX, MUL_UNARY, N, DST_ACCUM_MODE), I, P)
#define C_ADDS(N, I, P) CR_U(N, calculate_binop_with_scalar, (APPROX, ADD_UNARY, N, DST_ACCUM_MODE), I, P)
#define C_RSQRT(N, I) CR_U(N, calculate_rsqrt, (APPROX, N, DST_ACCUM_MODE, false), I)
#define C_TANH(N, I) CR_U(N, calculate_tanh, (false, DST_ACCUM_MODE, N), I)
#define C_MUL(N, A, B, O) CR_B(N, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, N, DST_ACCUM_MODE), A, B, O)
#define C_ADD(N, A, B, O) CR_B(N, calculate_sfpu_binary, (APPROX, ckernel::BinaryOp::ADD, N, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), A, B, O)
#define C_SUB(N, A, B, O) CR_B(N, calculate_sfpu_binary, (APPROX, ckernel::BinaryOp::SUB, N, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), A, B, O)
#else
#define C_MULS(N, I, P) mul_unary_tile(I, P)
#define C_ADDS(N, I, P) add_unary_tile(I, P)
#define C_RSQRT(N, I) rsqrt_tile(I)
#define C_TANH(N, I) tanh_tile(I)
#define C_MUL(N, A, B, O) mul_binary_tile(A, B, O)
#define C_ADD(N, A, B, O) add_binary_tile(A, B, O)
#define C_SUB(N, A, B, O) sub_binary_tile(A, B, O)
#endif

#ifdef CTL_BFID2
template <MathFidelity F>
inline void mmf_init(uint32_t in0, uint32_t in1) {
    state_configure(in1, in0, __builtin_LINE());
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, 0)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0)));
}
template <MathFidelity F>
inline void mmf(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst)));
}
#endif

void kernel_main() {
    constexpr uint32_t KPC = get_compile_time_arg_val(0);
    constexpr uint32_t PER = get_compile_time_arg_val(1);
    constexpr uint32_t INV_H = get_compile_time_arg_val(2);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(3);
    constexpr uint32_t NORM = get_compile_time_arg_val(4);
    constexpr int N0 = 2;                          // row 0 (rows 0..3)
    constexpr int NP = 2 * ((PER + 3) / 4);        // packed rows 0..PER-1
    CircularBuffer ca(c_a), cd(c_d), cpart(c_part), cg(c_g), cones(c_ones), cs(c_s), cr(c_r), ch(c_h), cb(c_b), cf(c_f),
        cgw(c_gw), cxm(c_xm), cout(c_out);
    compute_kernel_hw_startup<SrcOrder::Reverse>(c_a, c_d, c_part);
    // ---- A
#ifdef CTL_ACH
    constexpr uint32_t ACH = CTL_ACH;
    cpart.reserve_back(3);
    tile_regs_acquire();
    for (uint32_t c = 0; c < KPC / ACH; c++) {   // per chunk as it lands; each destination keeps its order
        ca.wait_front((c + 1) * ACH);
        cd.wait_front(2 * (c + 1) * ACH);
        if (c) reconfig_data_format<SrcOrder::Reverse>(c_a, c_d);
        matmul_init(c_a, c_d, 0);
        for (uint32_t i = c * ACH; i < (c + 1) * ACH; i++) {
            matmul_tiles(c_a, c_d, i, 2 * i, 0);
            matmul_tiles(c_a, c_d, i, 2 * i + 1, 1);
        }
        reconfig_data_format(c_a, c_a);
        matmul_init(c_a, c_a, 1);
        for (uint32_t i = c * ACH; i < (c + 1) * ACH; i++) matmul_tiles(c_a, c_a, i, i, 2);
    }
#else
    ca.wait_front(KPC);
    cd.wait_front(2 * KPC);
    cpart.reserve_back(3);
    tile_regs_acquire();
    matmul_init(c_a, c_d, 0);
    for (uint32_t i = 0; i < KPC; i++) {
        matmul_tiles(c_a, c_d, i, 2 * i, 0);
        matmul_tiles(c_a, c_d, i, 2 * i + 1, 1);
    }
    reconfig_data_format(c_a, c_a);
    matmul_init(c_a, c_a, 1);
    for (uint32_t i = 0; i < KPC; i++) matmul_tiles(c_a, c_a, i, i, 2);
#endif
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < 3; t++) pack_tile(t, c_part);
    tile_regs_release();
    cpart.push_back(3);
    ca.pop_front(KPC);
    cd.pop_front(2 * KPC);
    // ---- gather results: column sums, rsqrt
    cg.wait_front(6);
    cones.wait_front(2);
    reconfig_data_format(c_g, c_ones);
    pack_reconfig_data_format(c_s);
    matmul_init(c_ones, c_g, 0);
    cs.reserve_back(4);
    tile_regs_acquire();
    matmul_tiles(c_ones, c_g, 0, 0, 0);  // x P0
    matmul_tiles(c_ones, c_g, 0, 1, 1);  // x P1
    matmul_tiles(c_ones, c_g, 0, 3, 2);  // m P0
    matmul_tiles(c_ones, c_g, 0, 4, 3);  // m P1
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < 4; t++) pack_tile(t, c_s);
    tile_regs_release();
    cs.push_back(4);
    cr.reserve_back(2);
    tile_regs_acquire();
    matmul_tiles(c_ones, c_g, 0, 2, 0);  // x SS
    matmul_tiles(c_ones, c_g, 0, 5, 1);  // m SS
    binop_with_scalar_tile_init();
    C_MULS(N0, 0, INV_H);
    C_MULS(N0, 1, INV_H);
    C_ADDS(N0, 0, EPS_BITS);
    C_ADDS(N0, 1, EPS_BITS);
    rsqrt_tile_init();
    C_RSQRT(N0, 0);
    C_RSQRT(N0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, c_r);
    pack_tile(1, c_r);
    tile_regs_release();
    cr.push_back(2);
    cg.pop_front(6);
    // h_n = bf16(Sx_n * ix + Sm_n * im)
    cs.wait_front(4);
    cr.wait_front(2);
    reconfig_data_format(c_s, c_r);
    pack_reconfig_data_format(c_h);
    mul_bcast_scalar_init(c_s, c_r);
    ch.reserve_back(2);
    tile_regs_acquire();
    mul_tiles_bcast_scalar(c_s, c_r, 0, 0, 0);
    mul_tiles_bcast_scalar(c_s, c_r, 1, 0, 1);
    mul_tiles_bcast_scalar(c_s, c_r, 2, 1, 2);
    mul_tiles_bcast_scalar(c_s, c_r, 3, 1, 3);
    add_binary_tile_init();
    C_ADD(N0, 0, 2, 0);
    C_ADD(N0, 1, 3, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, c_h);
    pack_tile(1, c_h);
    tile_regs_release();
    ch.push_back(2);
    cs.pop_front(4);
    cr.pop_front(2);
    // ---- B
    cb.wait_front(2 * PER);
    cf.wait_front(2 * PER);
    cgw.wait_front(2 * PER);
    cxm.wait_front(2);
    reconfig_data_format(c_f, c_b);
    pack_reconfig_data_format(NORM ? c_o32 : c_out);
    cout.reserve_back(1);
    tile_regs_acquire();
#ifdef CTL_BFID2
    mmf_init<MathFidelity::HiFi2>(c_b, c_f);
    for (uint32_t j = 0; j < 2 * PER; j++) mmf<MathFidelity::HiFi2>(c_b, c_f, j, j, 0);
    mmf_init<MathFidelity::HiFi2>(c_b, c_gw);
    for (uint32_t j = 0; j < 2 * PER; j++) mmf<MathFidelity::HiFi2>(c_b, c_gw, j, j, 1);
#else
    matmul_init(c_b, c_f, 0);
    for (uint32_t j = 0; j < 2 * PER; j++) matmul_tiles(c_b, c_f, j, j, 0);
    matmul_init(c_b, c_gw, 0);
    for (uint32_t j = 0; j < 2 * PER; j++) matmul_tiles(c_b, c_gw, j, j, 1);
#endif
    reconfig_data_format_srca(c_xm);
    copy_init(c_xm);
    copy_tile(c_xm, 0, 2);
    copy_tile(c_xm, 1, 3);
    tanh_tile_init();
    C_TANH(NP, 0);
    C_TANH(NP, 1);
    mul_binary_tile_init();
    C_MUL(NP, 0, 2, 0);   // tanh(F) x
    C_MUL(NP, 1, 3, 1);   // tanh(G) m
    sub_binary_tile_init();
    C_SUB(NP, 2, 0, 2);   // x - tanh(F) x
    add_binary_tile_init();
    C_ADD(NP, 2, 1, 2);   // + tanh(G) m
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(2, NORM ? c_o32 : c_out);
    tile_regs_release();
    if constexpr (!NORM) {
        cout.push_back(1);
    } else {
        CircularBuffer co32(c_o32), csq(c_sq), crs(c_rs), ct(c_t), cg2(c_g2), cinv(c_inv), cw(c_w);
        co32.push_back(1);
        co32.wait_front(1);
        // T = ones @ ((out * out) @ ones): every entry this core's sum of squares
        reconfig_data_format(c_o32, c_o32);
        pack_reconfig_data_format(c_sq);
        mul_tiles_init(c_o32, c_o32);
        csq.reserve_back(1);
        tile_regs_acquire();
        mul_tiles(c_o32, c_o32, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_sq);
        tile_regs_release();
        csq.push_back(1);
        csq.wait_front(1);
        reconfig_data_format(c_ones, c_sq);
        matmul_init(c_sq, c_ones, 0);
        crs.reserve_back(1);
        tile_regs_acquire();
        matmul_tiles(c_sq, c_ones, 0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_rs);
        tile_regs_release();
        crs.push_back(1);
        csq.pop_front(1);
        crs.wait_front(1);
        reconfig_data_format(c_rs, c_ones);
        matmul_init(c_ones, c_rs, 0);
        ct.reserve_back(1);
        tile_regs_acquire();
        matmul_tiles(c_ones, c_rs, 1, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_t);
        tile_regs_release();
        ct.push_back(1);
        crs.pop_front(1);
        // total from the gather, inv = rsqrt(total / H + eps)
        cg2.wait_front(1);
        reconfig_data_format(c_g2, c_ones);
        matmul_init(c_ones, c_g2, 0);
        cinv.reserve_back(1);
        tile_regs_acquire();
        matmul_tiles(c_ones, c_g2, 0, 0, 0);
        binop_with_scalar_tile_init();
        C_MULS(N0, 0, INV_H);
        C_ADDS(N0, 0, EPS_BITS);
        rsqrt_tile_init();
        C_RSQRT(N0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_inv);
        tile_regs_release();
        cinv.push_back(1);
        cg2.pop_front(1);
        // y = bf16(out * inv * w)
        cinv.wait_front(1);
        cw.wait_front(1);
        reconfig_data_format(c_o32, c_inv);
        pack_reconfig_data_format(c_out);
        mul_bcast_scalar_init(c_o32, c_inv);
        tile_regs_acquire();
        mul_tiles_bcast_scalar(c_o32, c_inv, 0, 0, 0);
        reconfig_data_format_srca(c_w);
        copy_init(c_w);
        copy_tile(c_w, 0, 1);
        mul_binary_tile_init();
        C_MUL(NP, 0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_out);
        tile_regs_release();
        cout.push_back(1);
        cinv.pop_front(1);
        cw.pop_front(1);
        co32.pop_front(1);
    }
    cb.pop_front(2 * PER);
    cf.pop_front(2 * PER);
    cgw.pop_front(2 * PER);
    cxm.pop_front(2);
}
