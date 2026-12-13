// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// hcfuse2 v4 reducer compute (2 stream-reducer cores rid = 0, 1):
//   - Row-0/1 SFPU (2 iters, VectorMode::R)
//   - Pipelined cb_q pushes (4 + 4 + 1) so SR[1] BRISC sends Q_23 while next tiles compute
//   - Skips t=8 inject tile when COMBINE == 0
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_ones = 2, cb_st = 8, cb_r = 9, cb_rrow = 11;
constexpr uint32_t cb_q = 12, cb_q23 = 13, cb_zl_out = 14;

ALWI void silu_row0_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_silu,
        (DST_ACCUM_MODE, 2),
        idst,
        VectorMode::R));
}

ALWI void sigmoid_row0_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sigmoid,
        (false, DST_ACCUM_MODE, 2),
        idst,
        VectorMode::R));
}

ALWI void rsqrt_row01_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_rsqrt,
        (APPROX, 2, DST_ACCUM_MODE, false),
        idst,
        VectorMode::R));
}

ALWI void mul_unary_row01_tile(uint32_t idst, uint32_t param1) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, MUL_UNARY, 2, DST_ACCUM_MODE),
        idst,
        VectorMode::R,
        param1));
}

ALWI void add_unary_row01_tile(uint32_t idst, uint32_t param1) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, ADD_UNARY, 2, DST_ACCUM_MODE),
        idst,
        VectorMode::R,
        param1));
}

void kernel_main() {
    constexpr uint32_t INV_N    = get_compile_time_arg_val(0);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t COMBINE  = get_compile_time_arg_val(2);
    const uint32_t rid = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_ones, cb_st, cb_r);
    CircularBuffer c1(cb_ones), cst(cb_st), cr(cb_r), crrow(cb_rrow), cq(cb_q);

    c1.wait_front(1);
    cst.wait_front(10);

    // 1. Compute R (rows 0 and 1 col 0)
    {
        cr.reserve_back(1);
        pack_reconfig_data_format(cb_r);
        matmul_init(cb_ones, cb_st, 0);
        tile_regs_acquire();
        matmul_tiles(cb_ones, cb_st, 0, 9, 0);
        binop_with_scalar_tile_init();
        mul_unary_row01_tile(0, INV_N);
        add_unary_row01_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_row01_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_r);
        tile_regs_release();
        cr.push_back(1);
    }
    c1.pop_front(1);

    // 2. Q[0..7(+8)] = cb_rrow @ cb_st[0..7(+8)], pipelined 4 + 4 (+ 1)
    crrow.wait_front(1);
    {
        matmul_init(cb_rrow, cb_st, 0);
        pack_reconfig_data_format(cb_q);
        // t = 0..3
        cq.reserve_back(4);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; t++) matmul_tiles(cb_rrow, cb_st, 0, t, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; t++) pack_tile(t, cb_q);
        tile_regs_release();
        cq.push_back(4);
        // t = 4..7
        cq.reserve_back(4);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; t++) matmul_tiles(cb_rrow, cb_st, 0, 4 + t, t);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; t++) pack_tile(t, cb_q);
        tile_regs_release();
        cq.push_back(4);
        // t = 8 (inject logits, only if COMBINE > 0)
        if constexpr (COMBINE > 0) {
            cq.reserve_back(1);
            tile_regs_acquire();
            matmul_tiles(cb_rrow, cb_st, 0, 8, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_q);
            tile_regs_release();
            cq.push_back(1);
        }
    }
    crrow.pop_front(1);
    cst.pop_front(10);

    // 3. SR[0] only: zl[0..7] = silu_row0(Q_01 + Q_23), and v = 2*sigmoid_row0((Q_01[8]+Q_23[8])*0.25) if COMBINE > 0
    if (rid == 0) {
        constexpr uint32_t NQ = (COMBINE > 0) ? 9 : 8;
        CircularBuffer cq23(cb_q23), czlo(cb_zl_out);
        cq.wait_front(NQ);
        cq23.wait_front(NQ);
        {
            // t = 0..3
            czlo.reserve_back(4);
            reconfig_data_format(cb_q23, cb_q);
            add_tiles_init(cb_q, cb_q23);
            pack_reconfig_data_format(cb_zl_out);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4; t++) add_tiles(cb_q, cb_q23, t, t, t);
            silu_tile_init();
            for (uint32_t t = 0; t < 4; t++) silu_row0_tile(t);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < 4; t++) pack_tile(t, cb_zl_out);
            tile_regs_release();
            czlo.push_back(4);
            // t = 4..7
            czlo.reserve_back(4);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4; t++) add_tiles(cb_q, cb_q23, 4 + t, 4 + t, t);
            silu_tile_init();
            for (uint32_t t = 0; t < 4; t++) silu_row0_tile(t);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < 4; t++) pack_tile(t, cb_zl_out);
            tile_regs_release();
            czlo.push_back(4);
            // t = 8
            if constexpr (COMBINE > 0) {
                czlo.reserve_back(1);
                tile_regs_acquire();
                add_tiles(cb_q, cb_q23, 8, 8, 0);
                binop_with_scalar_tile_init();
                mul_unary_row01_tile(0, 0x3E800000u);  // 0.25
                sigmoid_tile_init();
                sigmoid_row0_tile(0);
                binop_with_scalar_tile_init();
                mul_unary_row01_tile(0, 0x40000000u);  // 2.0
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_zl_out);
                tile_regs_release();
                czlo.push_back(1);
            }
        }
        cq.pop_front(NQ);
        cq23.pop_front(NQ);
    }
}
