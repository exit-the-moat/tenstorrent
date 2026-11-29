// SPDX-License-Identifier: Apache-2.0
// bsfp4 S91 CtlMT: the fused loop-controller step with the M <= 32 token rows IN the tile rows (one group per job, the
// weights read once, the matmul count independent of M). Per token, every value is produced by the same FPU / SFPU op
// in the same operand role and K position as ink2's 1-token ctl_compute.cpp (CTL_ROWS), so each row is bitwise the
// 1-token row:
//  A: P0 / P1 = rows @ down (fp32 accumulate over this core's K tiles), SS = A A^T (token t on the diagonal).
//  gather (ctlt_dm.cpp writer): core c' of a set writes token group g's 8 rows into rows 8c'..8c'+7 of G[q][g];
//     selector S_g (row 8g + t' ones at k = 8c' + t') @ G[q][g], accumulated over g: row t = the 1-token ones-row sum.
//  ix / im = rsqrt(SS / H + eps) on the diagonal; the reader moves the diagonal to column 0 (exact copies);
//     h = bf16(Sx * ix + Sm * im) with a column broadcast (the same ELWMUL as the 1-token scalar broadcast).
//  B: per N tile n of this core: F / G = h0 @ W[K0, n] + h1 @ W[K1, n]; out = x - tanh(F) x + tanh(G) m.
//  norm: sq = out * out, RS_n = sq @ ones (row sums), the reader packs Q'[n][t] = RS_n[t][0], T = ones @ Q' (the 1-token
//     packed order), gather of T's row 0 (rows = cores, columns = tokens), inv = rsqrt(ones-row @ G2 / H + eps), the
//     reader moves row 0 to column 0, y = bf16(out * inv (column broadcast) * w).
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

constexpr uint32_t c_a = 0, c_d = 1, c_part = 2, c_g = 3, c_cst = 4, c_s = 5, c_rr = 6, c_h = 7, c_rc = 8, c_f = 9,
                   c_gw = 10, c_xm = 11, c_w = 13, c_t = 14, c_g2 = 15, c_out = 16, c_o32 = 17, c_sq = 18, c_rs = 19,
                   c_inv = 20, c_invc = 21, c_qt = 22;
#ifdef CT_ZONES   // S105 probe: nested zones, each from its section to the end of the kernel
#include "tools/profiler/kernel_profiler.hpp"
#define CTZ_CAT2(a, b) a##b
#define CTZ_CAT(a, b) CTZ_CAT2(a, b)
#define CTZ(n)                                                                                       DO_PRAGMA(message(PROFILER_MSG_NAME(n)));                                                        auto constexpr CTZ_CAT(hz_, __LINE__) = kernel_profiler::Hash16_CT(PROFILER_MSG_NAME(n));        kernel_profiler::profileScope<CTZ_CAT(hz_, __LINE__)> CTZ_CAT(zz_, __LINE__) = kernel_profiler::profileScope<CTZ_CAT(hz_, __LINE__)>();
#else
#define CTZ(n)
#endif
#ifndef CT_NGRP   // S105: groups per job (ctlt_dm.cpp); runtime arg 0 = this core's group
#define CT_NGRP 1
#endif
constexpr uint32_t c_gt = 24;   // the gather tiles permuted to token-major rows
constexpr uint32_t T_SEL = 0, T_ONEROW = 4, T_ONEALL = 5, T_PI = 6;   // tiles of c_cst
// The FPU's 32-term dot groups K positions: the 4 core partials of a token must sit in the aligned block 4t'..4t'+3
// (as rows 0..3 in the 1-token gather; a strided layout is not bitwise, ctlmt_fpu_probe.py). The writer's gather is
// core-major (contiguous 512-byte writes); Pi (row 4t' + c <- row 8c + t') reorders each tile exactly first.

// the 1-token kernel's CTL_ROWS SFPU calls (same template arguments), on the whole tile (8 iterations per face)
// Only the M token rows are computed: M <= 16 -> faces 0 / 1 (VectorMode::R) with 2 ceil(M / 4) iterations (the
// 1-token kernel's row mode), else the whole tile. Rows >= M are never written out. (CT_MR = M, a compile-time arg.)
#define CT_VM (CT_MR <= 16 ? VectorMode::R : VectorMode::RC)
#define CT_IT (CT_MR <= 16 ? 2 * ((CT_MR + 3) / 4) : 8)
#define CT_U(FN, T, I, ...) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, T, I, CT_VM, ##__VA_ARGS__)))
#define CT_B(FN, T, A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, T, A, B, O, CT_VM)))
#define C_MULS(I, P) CT_U(calculate_binop_with_scalar, (APPROX, MUL_UNARY, CT_IT, DST_ACCUM_MODE), I, P)
#define C_ADDS(I, P) CT_U(calculate_binop_with_scalar, (APPROX, ADD_UNARY, CT_IT, DST_ACCUM_MODE), I, P)
#define C_RSQRT(I) CT_U(calculate_rsqrt, (APPROX, CT_IT, DST_ACCUM_MODE, false), I)
#define C_TANH(I) CT_U(calculate_tanh, (false, DST_ACCUM_MODE, CT_IT), I)
#define C_MUL(A, B, O) CT_B(calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, CT_IT, DST_ACCUM_MODE), A, B, O)
#define C_ADD(A, B, O) CT_B(calculate_sfpu_binary, (APPROX, ckernel::BinaryOp::ADD, CT_IT, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), A, B, O)
#define C_SUB(A, B, O) CT_B(calculate_sfpu_binary, (APPROX, ckernel::BinaryOp::SUB, CT_IT, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), A, B, O)

void kernel_main() {
    constexpr uint32_t KPC = get_compile_time_arg_val(0);
    constexpr uint32_t PER = get_compile_time_arg_val(1);
    constexpr uint32_t INV_H = get_compile_time_arg_val(2);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(3);
    constexpr uint32_t NG = get_compile_time_arg_val(4);   // token groups of 8
    constexpr uint32_t CT_MR = get_compile_time_arg_val(5);   // M (rows the SFPU computes)
    constexpr uint32_t PERL = PER / CT_NGRP;
    const uint32_t grp = CT_NGRP > 1 ? get_arg_val<uint32_t>(0) : 0;
    CircularBuffer ca(c_a), cd(c_d), cpart(c_part), cg(c_g), ccst(c_cst), cs(c_s), crr(c_rr), ch(c_h), crc(c_rc), cf(c_f),
        cgw(c_gw), cxm(c_xm), cw(c_w), ct(c_t), cg2(c_g2), cout(c_out), co32(c_o32), csq(c_sq), crs(c_rs), cinv(c_inv),
        cinvc(c_invc), cqt(c_qt);
    compute_kernel_hw_startup<SrcOrder::Reverse>(c_a, c_d, c_part);
    CTZ("Z0A");
#ifdef CT_HBC
    if (grp == 0) {   // S105b: phase A / gather / h on group 0 only; the other groups get h by NOC
#endif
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
    for (uint32_t t = 0; t < 3; t++) pack_tile(t, c_part);
    tile_regs_release();
    cpart.push_back(3);
    ca.pop_front(KPC);
    cd.pop_front(2 * KPC);
    CTZ("Z1G");
    // ---- gather: permute to token-major, then the selector sums over the token groups
    cg.wait_front(6 * NG);
    ccst.wait_front(7);
    CircularBuffer cgt(c_gt);
    reconfig_data_format(c_g, c_cst);
    pack_reconfig_data_format(c_gt);
    matmul_init(c_cst, c_g, 0);
    cgt.reserve_back(6 * NG);
    for (uint32_t i = 0; i < 6 * NG; i++) {
        tile_regs_acquire();
        matmul_tiles(c_cst, c_g, T_PI, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_gt);
        tile_regs_release();
    }
    cgt.push_back(6 * NG);
    cg.pop_front(6 * NG);
    cgt.wait_front(6 * NG);
    reconfig_data_format(c_gt, c_cst);
    pack_reconfig_data_format(c_s);
    matmul_init(c_cst, c_gt, 0);
    cs.reserve_back(4);
    tile_regs_acquire();
    for (uint32_t g = 0; g < NG; g++) matmul_tiles(c_cst, c_gt, T_SEL + g, 0 * NG + g, 0);   // x P0
    for (uint32_t g = 0; g < NG; g++) matmul_tiles(c_cst, c_gt, T_SEL + g, 1 * NG + g, 1);   // x P1
    for (uint32_t g = 0; g < NG; g++) matmul_tiles(c_cst, c_gt, T_SEL + g, 3 * NG + g, 2);   // m P0
    for (uint32_t g = 0; g < NG; g++) matmul_tiles(c_cst, c_gt, T_SEL + g, 4 * NG + g, 3);   // m P1
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t t = 0; t < 4; t++) pack_tile(t, c_s);
    tile_regs_release();
    cs.push_back(4);
    crr.reserve_back(2);
    pack_reconfig_data_format(c_rr);
    tile_regs_acquire();
    for (uint32_t g = 0; g < NG; g++) matmul_tiles(c_cst, c_gt, T_SEL + g, 2 * NG + g, 0);   // x SS (diagonal)
    for (uint32_t g = 0; g < NG; g++) matmul_tiles(c_cst, c_gt, T_SEL + g, 5 * NG + g, 1);   // m SS
    binop_with_scalar_tile_init();
    C_MULS(0, INV_H);
    C_MULS(1, INV_H);
    C_ADDS(0, EPS_BITS);
    C_ADDS(1, EPS_BITS);
    rsqrt_tile_init();
    C_RSQRT(0);
    C_RSQRT(1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, c_rr);
    pack_tile(1, c_rr);
    tile_regs_release();
    crr.push_back(2);
    cgt.pop_front(6 * NG);
    CTZ("Z2H");
    // h = bf16(Sx * ix + Sm * im): ix / im in column 0 (the reader's diagonal move)
    cs.wait_front(4);
    crc.wait_front(2);
    reconfig_data_format(c_s, c_rc);
    pack_reconfig_data_format(c_h);
    mul_bcast_cols_init(c_s, c_rc);
    ch.reserve_back(2);
    tile_regs_acquire();
    mul_tiles_bcast_cols(c_s, c_rc, 0, 0, 0);
    mul_tiles_bcast_cols(c_s, c_rc, 1, 0, 1);
    mul_tiles_bcast_cols(c_s, c_rc, 2, 1, 2);
    mul_tiles_bcast_cols(c_s, c_rc, 3, 1, 3);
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
    crc.pop_front(2);
#ifdef CT_HBC
    } else {
        ccst.wait_front(7);   // the constants (the norm's ones tile) as group 0's phase A would have waited
    }
#endif
    CTZ("Z3B");
    // ---- B, one output N tile at a time
    ch.wait_front(2);
    cf.wait_front(2 * PERL);
    cgw.wait_front(2 * PERL);
    cxm.wait_front(2 * PERL);
    for (uint32_t n = 0; n < PERL; n++) {
        reconfig_data_format(c_f, c_h);
        pack_reconfig_data_format(c_o32);
        co32.reserve_back(1);
        tile_regs_acquire();
        matmul_init(c_h, c_f, 0);
        matmul_tiles(c_h, c_f, 0, 2 * n, 0);
        matmul_tiles(c_h, c_f, 1, 2 * n + 1, 0);
        matmul_init(c_h, c_gw, 0);
        matmul_tiles(c_h, c_gw, 0, 2 * n, 1);
        matmul_tiles(c_h, c_gw, 1, 2 * n + 1, 1);
        reconfig_data_format_srca(c_xm);
        copy_init(c_xm);
        copy_tile(c_xm, n, 2);
        copy_tile(c_xm, PERL + n, 3);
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
        pack_tile(2, c_o32);
        tile_regs_release();
        co32.push_back(1);
    }
    CTZ("Z4N");
    // ---- fused norm: per-token sums of squares in the 1-token order
    co32.wait_front(PERL);
    for (uint32_t n = 0; n < PERL; n++) {
        reconfig_data_format(c_o32, c_o32);
        pack_reconfig_data_format(c_sq);
        mul_tiles_init(c_o32, c_o32);
        csq.reserve_back(1);
        tile_regs_acquire();
        mul_tiles(c_o32, c_o32, n, n, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_sq);
        tile_regs_release();
        csq.push_back(1);
        csq.wait_front(1);
        reconfig_data_format(c_cst, c_sq);
        pack_reconfig_data_format(c_rs);
        matmul_init(c_sq, c_cst, 0);
        crs.reserve_back(1);
        tile_regs_acquire();
        matmul_tiles(c_sq, c_cst, 0, T_ONEALL, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_rs);
        tile_regs_release();
        crs.push_back(1);
        csq.pop_front(1);
    }
    if (grp == 0) {
    cqt.wait_front(1);   // Q'[n][t] = RS_n[t][0] (the reader)
    reconfig_data_format(c_qt, c_cst);
    pack_reconfig_data_format(c_t);
    matmul_init(c_cst, c_qt, 0);
    ct.reserve_back(1);
    tile_regs_acquire();
    matmul_tiles(c_cst, c_qt, T_ONEALL, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, c_t);
    tile_regs_release();
    ct.push_back(1);
    cqt.pop_front(1);
    cg2.wait_front(1);   // rows = cores, columns = tokens (the writer's second gather)
    reconfig_data_format(c_g2, c_cst);
    pack_reconfig_data_format(c_inv);
    matmul_init(c_cst, c_g2, 0);
    cinv.reserve_back(1);
    tile_regs_acquire();
    matmul_tiles(c_cst, c_g2, T_ONEROW, 0, 0);
    binop_with_scalar_tile_init();
    C_MULS(0, INV_H);
    C_ADDS(0, EPS_BITS);
    rsqrt_tile_init();
    C_RSQRT(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, c_inv);
    tile_regs_release();
    cinv.push_back(1);
    cg2.pop_front(1);
    }
    cinvc.wait_front(1);   // inv_t in column 0 (the reader; S105: group 0's, by NOC)
    cw.wait_front(PERL);
    for (uint32_t n = 0; n < PERL; n++) {
        reconfig_data_format(c_o32, c_invc);
        pack_reconfig_data_format(c_out);
        mul_bcast_cols_init(c_o32, c_invc);
        cout.reserve_back(1);
        tile_regs_acquire();
        mul_tiles_bcast_cols(c_o32, c_invc, n, 0, 0);
        reconfig_data_format_srca(c_w);
        copy_init(c_w);
        copy_tile(c_w, n, 1);
        mul_binary_tile_init();
        C_MUL(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_out);
        tile_regs_release();
        cout.push_back(1);
    }
    cinvc.pop_front(1);
    cw.pop_front(PERL);
    co32.pop_front(PERL);
    ch.pop_front(2);
    cf.pop_front(2 * PERL);
    cgw.pop_front(2 * PERL);
    cxm.pop_front(2 * PERL);
}
