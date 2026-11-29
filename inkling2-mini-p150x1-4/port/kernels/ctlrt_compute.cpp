// SPDX-License-Identifier: Apache-2.0
// ink2 S84: CtlRT compute (rows in the tile, M <= 8 token rows; see ctlrt_dm.cpp). The one-token ctl_compute.cpp chain with
// every row-0 quantity carried per token row, the same per-element functions (calculate_* with VectorMode::RC):
//  A: P0 / P1 = sum over its K tiles of A @ down, SS = sum A A^T (fp32 accumulate) -> c_part.
//  gather (G rows 4 t + c): sums S @ G (row t), ix / im = rsqrt(diag / H + eps) as diagonal tiles (I masks),
//     h = bf16(diag(ix) @ Sx + diag(im) @ Sm) -> c_h (rows = tokens).
//  B: per N tile r: F = h @ forget_r, G = h @ gain_r, out = x - tanh(F) x + tanh(G) m (fp32) -> c_o32.
//  norm: rs_r = (out_r * out_r) @ ones, D_r = rs_r * I, Z = sum_r E_r @ D_r (row r = the token sums of tile r),
//     T = ones @ Z (row 0: this core's per-token sum, tokens in columns) -> writer gather G2 -> inv = rsqrt(ones @ G2 / H
//     + eps) as diag(inv); y_r = bf16((diag(inv) @ out_r) * w_r) -> c_out.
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

constexpr uint32_t c_a = 0, c_d = 1, c_part = 2, c_g = 3, c_one = 4, c_s = 5, c_r = 6, c_h = 7, c_cst = 8, c_f = 9,
                   c_gw = 10, c_xm = 11, c_e = 12, c_w = 13, c_o32 = 14, c_sq = 15, c_out = 16, c_dr = 17, c_t = 18,
                   c_g2 = 19, c_inv = 20, c_z = 21;

// token rows 0 .. M-1 only: VectorMode::R (faces 0 / 1) with NI = ceil(M / 2) iterations (2 rows each); M <= 8
#ifndef CTLRT_M
#define CTLRT_M 8
#endif
constexpr int NI = 2 * ((CTLRT_M + 3) / 4);   // even iteration counts only (odd counts misplace the face-1 pass: M = 2 / 5 / 6 failed)
#define CR_U(FN, T, I, ...) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, T, I, VectorMode::R, ##__VA_ARGS__)))
#define CR_B(FN, T, A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, T, A, B, O, VectorMode::R)))
#define C_MULS(I, P) CR_U(calculate_binop_with_scalar, (APPROX, MUL_UNARY, NI, DST_ACCUM_MODE), I, P)
#define C_ADDS(I, P) CR_U(calculate_binop_with_scalar, (APPROX, ADD_UNARY, NI, DST_ACCUM_MODE), I, P)
#define C_RSQRT(I) CR_U(calculate_rsqrt, (APPROX, NI, DST_ACCUM_MODE, false), I)
#define C_TANH(I) CR_U(calculate_tanh, (false, DST_ACCUM_MODE, NI), I)
#define C_MUL(A, B, O) CR_B(calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, NI, DST_ACCUM_MODE), A, B, O)
#define C_ADD(A, B, O) CR_B(calculate_sfpu_binary, (APPROX, ckernel::BinaryOp::ADD, NI, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), A, B, O)
#define C_SUB(A, B, O) CR_B(calculate_sfpu_binary, (APPROX, ckernel::BinaryOp::SUB, NI, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), A, B, O)

inline void copy_from(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

void kernel_main() {
    constexpr uint32_t KPC = get_compile_time_arg_val(0);
    constexpr uint32_t PER = get_compile_time_arg_val(1);
    constexpr uint32_t INV_H = get_compile_time_arg_val(2);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(3);
    CircularBuffer ca(c_a), cd(c_d), cpart(c_part), cg(c_g), cones(c_one), cs(c_s), cr(c_r), ch(c_h), ccst(c_cst),
        cf(c_f), cgw(c_gw), cxm(c_xm), ce(c_e), cw(c_w), co32(c_o32), csq(c_sq), cout(c_out), cdr(c_dr), ct(c_t),
        cg2(c_g2), cinv(c_inv), cz(c_z);
    compute_kernel_hw_startup<SrcOrder::Reverse>(c_a, c_d, c_part);
    // ---- A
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
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(c_part);
    for (uint32_t t = 0; t < 3; t++) pack_tile(t, c_part);
    tile_regs_release();
    cpart.push_back(3);
    ca.pop_front(KPC);
    cd.pop_front(2 * KPC);
    // ---- gather results: per-token sums (S @ G), ix / im as diagonal tiles
    cg.wait_front(6);
    cones.wait_front(2);
    ccst.wait_front(2);
    reconfig_data_format(c_g, c_cst);
    pack_reconfig_data_format(c_s);
    matmul_init(c_cst, c_g, 0);
    cs.reserve_back(4);
    tile_regs_acquire();
    matmul_tiles(c_cst, c_g, 0, 0, 0);  // x P0
    matmul_tiles(c_cst, c_g, 0, 1, 1);  // x P1
    matmul_tiles(c_cst, c_g, 0, 3, 2);  // m P0
    matmul_tiles(c_cst, c_g, 0, 4, 3);  // m P1
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < 4; t++) pack_tile(t, c_s);
    tile_regs_release();
    cs.push_back(4);
    cr.reserve_back(2);
    tile_regs_acquire();
    reconfig_data_format(c_g, c_cst);
    matmul_init(c_cst, c_g, 0);
    matmul_tiles(c_cst, c_g, 0, 2, 0);  // x SS (token t at [t][t])
    matmul_tiles(c_cst, c_g, 0, 5, 1);  // m SS
    copy_from(c_cst, 1, 2);             // I
    mul_binary_tile_init();
    C_MUL(0, 2, 0);
    C_MUL(1, 2, 1);
    binop_with_scalar_tile_init();
    C_MULS(0, INV_H);
    C_MULS(1, INV_H);
    C_ADDS(0, EPS_BITS);
    C_ADDS(1, EPS_BITS);
    rsqrt_tile_init();
    C_RSQRT(0);
    C_RSQRT(1);
    mul_binary_tile_init();
    C_MUL(0, 2, 0);   // diag(ix)
    C_MUL(1, 2, 1);   // diag(im)
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(c_r);
    pack_tile(0, c_r);
    pack_tile(1, c_r);
    tile_regs_release();
    cr.push_back(2);
    cg.pop_front(6);
    // h = bf16(diag(ix) @ Sx + diag(im) @ Sm)
    cs.wait_front(4);
    cr.wait_front(2);
    reconfig_data_format(c_s, c_r);
    pack_reconfig_data_format(c_h);
    matmul_init(c_r, c_s, 0);
    ch.reserve_back(2);
    tile_regs_acquire();
    matmul_tiles(c_r, c_s, 0, 0, 0);
    matmul_tiles(c_r, c_s, 0, 1, 1);
    matmul_tiles(c_r, c_s, 1, 2, 2);
    matmul_tiles(c_r, c_s, 1, 3, 3);
    add_binary_tile_init();
    C_ADD(0, 2, 0);
    C_ADD(1, 3, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, c_h);
    pack_tile(1, c_h);
    tile_regs_release();
    ch.push_back(2);
    cs.pop_front(4);
    cr.pop_front(2);
    // ---- B (one N tile per acquire)
    ch.wait_front(2);
    cf.wait_front(2 * PER);
    cgw.wait_front(2 * PER);
    cxm.wait_front(2 * PER);
    co32.reserve_back(PER);
    for (uint32_t r = 0; r < PER; r++) {
        tile_regs_acquire();
        reconfig_data_format(c_f, c_h);
        matmul_init(c_h, c_f, 0);
        matmul_tiles(c_h, c_f, 0, 2 * r, 0);
        matmul_tiles(c_h, c_f, 1, 2 * r + 1, 0);
        matmul_init(c_h, c_gw, 0);
        matmul_tiles(c_h, c_gw, 0, 2 * r, 1);
        matmul_tiles(c_h, c_gw, 1, 2 * r + 1, 1);
        copy_from(c_xm, r, 2);
        copy_tile(c_xm, PER + r, 3);
        tanh_tile_init();
        C_TANH(0);
        C_TANH(1);
        mul_binary_tile_init();
        C_MUL(0, 2, 0);   // tanh(F) x
        C_MUL(1, 3, 1);   // tanh(G) m
        sub_binary_tile_init();
        C_SUB(2, 0, 2);   // x - tanh(F) x
        add_binary_tile_init();
        C_ADD(2, 1, 2);   // + tanh(G) m
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(c_o32);
        pack_tile(2, c_o32);
        tile_regs_release();
    }
    co32.push_back(PER);
    // ---- norm: per token sum of squares of this core's tiles -> T (row 0, tokens in columns)
    co32.wait_front(PER);
    ce.wait_front(PER);
    cdr.reserve_back(PER);
    for (uint32_t r = 0; r < PER; r++) {
        reconfig_data_format(c_o32, c_o32);
        pack_reconfig_data_format(c_sq);
        mul_tiles_init(c_o32, c_o32);
        csq.reserve_back(1);
        tile_regs_acquire();
        mul_tiles(c_o32, c_o32, r, r, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_sq);
        tile_regs_release();
        csq.push_back(1);
        csq.wait_front(1);
        reconfig_data_format(c_one, c_sq);
        matmul_init(c_sq, c_one, 0);
        tile_regs_acquire();
        matmul_tiles(c_sq, c_one, 0, 1, 0);   // rs_r: row t = sum over the 32 columns, every column
        copy_from(c_cst, 1, 1);
        mul_binary_tile_init();
        C_MUL(0, 1, 0);                       // D_r = rs_r * I
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(c_dr);
        pack_tile(0, c_dr);
        tile_regs_release();
        csq.pop_front(1);
    }
    cdr.push_back(PER);
    cdr.wait_front(PER);
    reconfig_data_format(c_dr, c_e);
    pack_reconfig_data_format(c_z);
    matmul_init(c_e, c_dr, 0);
    cz.reserve_back(1);
    tile_regs_acquire();
    for (uint32_t r = 0; r < PER; r++) matmul_tiles(c_e, c_dr, r, r, 0);   // Z row r = the token sums of tile r
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, c_z);
    tile_regs_release();
    cz.push_back(1);
    cdr.pop_front(PER);
    cz.wait_front(1);
    reconfig_data_format(c_z, c_one);
    pack_reconfig_data_format(c_t);
    matmul_init(c_one, c_z, 0);
    ct.reserve_back(1);
    tile_regs_acquire();
    matmul_tiles(c_one, c_z, 1, 0, 0);   // every row: sum over r (this core's per-token total)
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, c_t);
    tile_regs_release();
    ct.push_back(1);
    cz.pop_front(1);
    // total from the gather, diag(inv)
    cg2.wait_front(1);
    reconfig_data_format(c_g2, c_one);
    pack_reconfig_data_format(c_inv);
    matmul_init(c_one, c_g2, 0);
    cinv.reserve_back(1);
    tile_regs_acquire();
    matmul_tiles(c_one, c_g2, 1, 0, 0);
    binop_with_scalar_tile_init();
    C_MULS(0, INV_H);
    C_ADDS(0, EPS_BITS);
    rsqrt_tile_init();
    C_RSQRT(0);
    copy_from(c_cst, 1, 1);
    mul_binary_tile_init();
    C_MUL(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, c_inv);
    tile_regs_release();
    cinv.push_back(1);
    cg2.pop_front(1);
    // y_r = bf16((diag(inv) @ out_r) * w_r)
    cinv.wait_front(1);
    cw.wait_front(PER);
    cout.reserve_back(PER);
    for (uint32_t r = 0; r < PER; r++) {
        reconfig_data_format(c_o32, c_inv);
        matmul_init(c_inv, c_o32, 0);
        tile_regs_acquire();
        matmul_tiles(c_inv, c_o32, 0, r, 0);
        copy_from(c_w, r, 1);
        mul_binary_tile_init();
        C_MUL(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(c_out);
        pack_tile(0, c_out);
        tile_regs_release();
    }
    cout.push_back(PER);
    cinv.pop_front(1);
    cw.pop_front(PER);
    co32.pop_front(PER);
    ce.pop_front(PER);
    ccst.pop_front(2);
    cones.pop_front(2);
    ch.pop_front(2);
    cf.pop_front(2 * PER);
    cgw.pop_front(2 * PER);
    cxm.pop_front(2 * PER);
}
