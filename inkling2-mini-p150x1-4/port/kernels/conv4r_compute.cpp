// SPDX-License-Identifier: Apache-2.0
// ink2 conv4r: conv4 compute + the layer's residual update: RND = the conv result rounded to bf16 first (packed to
// cb 9 and read back, as ttnn.typecast rounds), RES = + the residual row (cb 8), then packed in the output format.
// ink2: fused 4-tap causal short conv, compute: out = x*T3 + h1*T2 + h2*T1 + h3*T0 in fp32 on the SFPU (taps arrive
// pre-scaled by the caller, e.g. 1/sqrt(5) with +1 folded into T3), plus x copied to an fp32 tile (the new h1).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_h1 = 1, cb_h2 = 2, cb_h3 = 3, cb_t0 = 4, cb_t1 = 5, cb_t2 = 6, cb_t3 = 7, cb_out = 16,
                   cb_xf = 17;

uint32_t g_k = 0;  // tile index within the CBs (all n tiles are resident)
inline void copy_in(uint32_t cb, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, g_k, dst);
}

#ifndef C4R_NOROWS
#define C4R_ROWS
#endif
#ifdef C4R_ROWS
#define CR_MUL(A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, 2, DST_ACCUM_MODE), A, B, O, VectorMode::R)))
#define CR_ADD(A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary, (APPROX, ckernel::BinaryOp::ADD, 2, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), A, B, O, VectorMode::R)))
#else
#define CR_MUL(A, B, O) mul_binary_tile(A, B, O)
#define CR_ADD(A, B, O) add_binary_tile(A, B, O)
#endif

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    constexpr uint32_t RES = get_compile_time_arg_val(0), RND = get_compile_time_arg_val(1);
    constexpr uint32_t cb_res = 8, cb_rnd = 9;
    compute_kernel_hw_startup(cb_h1, cb_h1, cb_out);
    for (uint32_t c = cb_x; c <= cb_t3; c++) {
        CircularBuffer(c).wait_front(n);
    }
    if constexpr (RES) {
        CircularBuffer(cb_res).wait_front(n);
    }
    for (uint32_t k = 0; k < n; k++) {
        g_k = k;
        CircularBuffer(cb_out).reserve_back(1);
        CircularBuffer(cb_xf).reserve_back(1);
        tile_regs_acquire();
        copy_in(cb_x, 0);
        copy_in(cb_x, 3);
        copy_in(cb_t3, 1);
        mul_binary_tile_init();
        CR_MUL(0, 1, 0);
        copy_in(cb_h1, 1);
        copy_in(cb_t2, 2);
        mul_binary_tile_init();
        CR_MUL(1, 2, 1);
        add_binary_tile_init();
        CR_ADD(0, 1, 0);
        copy_in(cb_h2, 1);
        copy_in(cb_t1, 2);
        mul_binary_tile_init();
        CR_MUL(1, 2, 1);
        add_binary_tile_init();
        CR_ADD(0, 1, 0);
        copy_in(cb_h3, 1);
        copy_in(cb_t0, 2);
        mul_binary_tile_init();
        CR_MUL(1, 2, 1);
        add_binary_tile_init();
        CR_ADD(0, 1, 0);
        if constexpr (RND) {
            tile_regs_commit();
            tile_regs_wait();
            CircularBuffer(cb_rnd).reserve_back(1);
            pack_reconfig_data_format(cb_rnd);
            pack_tile(0, cb_rnd);
            pack_reconfig_data_format(cb_xf);
            pack_tile(3, cb_xf);
            tile_regs_release();
            CircularBuffer(cb_rnd).push_back(1);
            CircularBuffer(cb_rnd).wait_front(1);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_rnd);
            copy_tile_to_dst_init_short(cb_rnd);
            copy_tile(cb_rnd, 0, 0);
            CircularBuffer(cb_rnd).pop_front(1);
        }
        if constexpr (RES) {
            copy_in(cb_res, 1);
            add_binary_tile_init();
            CR_ADD(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        if constexpr (!RND) {
            pack_reconfig_data_format(cb_xf);
            pack_tile(3, cb_xf);
        }
        tile_regs_release();
        CircularBuffer(cb_out).push_back(1);
        CircularBuffer(cb_xf).push_back(1);
    }
    for (uint32_t c = cb_x; c <= cb_t3; c++) {
        CircularBuffer(c).pop_front(n);
    }
    if constexpr (RES) {
        CircularBuffer(cb_res).pop_front(n);
    }
}
