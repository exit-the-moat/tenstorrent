// SPDX-License-Identifier: Apache-2.0
// ink2-small: MoE tail, compute. Per tile: x = bf16(W @ D_t) (combine, rounded like the unfused bf16 combine output);
//  c = x*T3 + h1*T2 + h2*T1 + h3*T0 (fp32, conv4 math), mo = bf16(c); out = bf16(resid + mo); xf = x (new h1, fp32).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_d = 0, cb_w = 1, cb_h1 = 4, cb_h2 = 5, cb_h3 = 6, cb_t0 = 7, cb_t1 = 8, cb_t2 = 9, cb_t3 = 10,
                   cb_r = 11, cb_xb = 12, cb_mo = 13, cb_out = 16, cb_xf = 17;

inline void cp(uint32_t cb, uint32_t t, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, t, dst);
}

#ifndef TAIL_NOROWS
#define TAIL_ROWS
#endif
#ifdef TAIL_ROWS
#define TL_MUL(A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, 2, DST_ACCUM_MODE), A, B, O, VectorMode::R)))
#define TL_ADD(A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary, (APPROX, ckernel::BinaryOp::ADD, 2, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), A, B, O, VectorMode::R)))
#else
#define TL_MUL(A, B, O) mul_binary_tile(A, B, O)
#define TL_ADD(A, B, O) add_binary_tile(A, B, O)
#endif
inline void madd(uint32_t h, uint32_t t, uint32_t k) {   // dst0 += h[k] * t[k]
    cp(h, k, 1);
    cp(t, k, 2);
    mul_binary_tile_init();
    TL_MUL(1, 2, 1);
    add_binary_tile_init();
    TL_ADD(0, 1, 0);
}

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_w, cb_d, cb_xb);
    CircularBuffer cd(cb_d), cw(cb_w), cxb(cb_xb), cmo(cb_mo), co(cb_out), cxf(cb_xf);
    cw.wait_front(1);
    cd.wait_front(n);
    for (uint32_t c = cb_h1; c <= cb_r; c++) CircularBuffer(c).wait_front(n);
    for (uint32_t k = 0; k < n; k++) {
        reconfig_data_format<SrcOrder::Reverse>(cb_w, cb_d);
        matmul_init(cb_w, cb_d, 0);
        cxb.reserve_back(1);
        tile_regs_acquire();
        matmul_tiles(cb_w, cb_d, 0, k, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_xb);
        pack_tile(0, cb_xb);
        tile_regs_release();
        cxb.push_back(1);

        cxb.wait_front(1);
        cmo.reserve_back(1);
        cxf.reserve_back(1);
        tile_regs_acquire();
        cp(cb_xb, 0, 0);
        cp(cb_xb, 0, 3);
        cp(cb_t3, k, 1);
        mul_binary_tile_init();
        TL_MUL(0, 1, 0);
        madd(cb_h1, cb_t2, k);
        madd(cb_h2, cb_t1, k);
        madd(cb_h3, cb_t0, k);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_mo);
        pack_tile(0, cb_mo);
        pack_reconfig_data_format(cb_xf);
        pack_tile(3, cb_xf);
        tile_regs_release();
        cmo.push_back(1);
        cxf.push_back(1);
        cxb.pop_front(1);

        cmo.wait_front(1);
        co.reserve_back(1);
        tile_regs_acquire();
        cp(cb_mo, 0, 0);
        cp(cb_r, k, 1);
        add_binary_tile_init();
        TL_ADD(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);
        cmo.pop_front(1);
    }
    cd.pop_front(n);
    cw.pop_front(1);
    for (uint32_t c = cb_h1; c <= cb_r; c++) CircularBuffer(c).pop_front(n);
}
