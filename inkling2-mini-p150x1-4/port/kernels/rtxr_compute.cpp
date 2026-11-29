// SPDX-License-Identifier: Apache-2.0
// ink2 S83: Route8XR compute = ink2's rtx_compute.cpp with the selection over the 4 M packed token rows.
// ink2-small: router + top-8, compute. Every core: logit tile j = sum_k x_k @ R[k, j] (fp32 accumulation) -> cb_p.
// Core 0 (SEL) then, on the gathered logit tiles: s = sigmoid(logits), sel = s + bias (as route8_compute).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_r = 1, cb_b = 2, cb_p = 3, cb_l = 4, cb_s = 16, cb_sel = 17;

// ink2 S83 Route8XR: 4 M packed rows (token t, logit tile e at row 4 t + e): the same per-element SFPU functions as the
// one-token RTX_ROWS path, over the whole tile (VectorMode::RC, 8 iterations per face)
#define RX_ADD(A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary, (APPROX, ckernel::BinaryOp::ADD, 8, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), A, B, O, VectorMode::RC)))
#define RX_SIG(I) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, DST_ACCUM_MODE, 8), I, VectorMode::RC)))

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t ET = get_compile_time_arg_val(1);
    constexpr uint32_t CH = get_compile_time_arg_val(2);
    const uint32_t sel = get_arg_val<uint32_t>(0);
    constexpr uint32_t KQ = get_compile_time_arg_val(3);   // K parts per logit tile (slots j*KQ + q)
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_r, cb_p);
    CircularBuffer cx(cb_x), cr(cb_r), cp(cb_p);
    reconfig_data_format(cb_r, cb_x);
    matmul_init(cb_x, cb_r, 0);
    cp.reserve_back(1);
    tile_regs_acquire();
    for (uint32_t k0 = 0; k0 < KT; k0 += CH) {
        cx.wait_front(CH);
        cr.wait_front(CH);
        for (uint32_t k = 0; k < CH; k++) matmul_tiles(cb_x, cb_r, k, k, 0);
        cx.pop_front(CH);
        cr.pop_front(CH);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_p);
    pack_tile(0, cb_p);
    tile_regs_release();
    cp.push_back(1);
    if (sel) {   // ink2 S86: ST = ceil(M / 8) selector tiles, part tile (u, q) at index u * KQ + q
        constexpr uint32_t ST = (RTXR_M + 7) / 8;
        CircularBuffer l(cb_l), b(cb_b), s(cb_s), sl(cb_sel);
        l.wait_front(KQ * ST);
        b.wait_front(1);
        s.reserve_back(ST);
        sl.reserve_back(ST);
        for (uint32_t u = 0; u < ST; u++) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_l);
            copy_tile_to_dst_init_short(cb_l);
            copy_tile(cb_l, u * KQ, 0);
            for (uint32_t q = 1; q < KQ; q++) {   // fp32 sum of the K parts
                copy_tile_to_dst_init_short(cb_l);
                copy_tile(cb_l, u * KQ + q, 1);
                add_binary_tile_init();
                RX_ADD(0, 1, 0);
            }
            sigmoid_tile_init();
            RX_SIG(0);
            reconfig_data_format_srca(cb_b);
            copy_tile_to_dst_init_short(cb_b);
            copy_tile(cb_b, 0, 1);
            add_binary_tile_init();
            RX_ADD(1, 0, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_s);
            pack_tile(0, cb_s);
            pack_reconfig_data_format(cb_sel);
            pack_tile(1, cb_sel);
            tile_regs_release();
        }
        s.push_back(ST);
        sl.push_back(ST);
        l.pop_front(KQ * ST);
        b.pop_front(1);
    }
}
