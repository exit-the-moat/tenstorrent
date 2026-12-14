// SPDX-License-Identifier: Apache-2.0
// hc2m8_opt v2 8-core reducer compute:
//   - Early R[rid] from cb_st_ss (overlapped with workers' mm1)
//   - SR_A: reduces nt=0..3 (4 tiles) -> SR_A[0] sums 4 streams + silu -> zl[0..3]
//   - SR_B: pipelined! Reduces nt=5..8 (4 tiles) FIRST while workers compute nt=0..4 ->
//     SR_B[0] computes zl[5..7] + v BEFORE nt=4 arrives, then computes ONLY zl[4] (1 tile)!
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

constexpr uint32_t cb_ones = 2, cb_st = 8, cb_r = 9, cb_sum = 10, cb_rrow = 11;
constexpr uint32_t cb_q = 12, cb_q123 = 13, cb_zl_out = 14, cb_st_ss = 30, cb_st_4 = 31;

ALWI void silu_rows07_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, 4), idst, VectorMode::R));
}
ALWI void sigmoid_rows07_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, DST_ACCUM_MODE, 4), idst, VectorMode::R));
}
ALWI void rsqrt_row0_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, 2, DST_ACCUM_MODE, false, false), idst, VectorMode::R));
}
ALWI void mul_unary_rows07_tile(uint32_t idst, uint32_t param1) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar, (APPROX, MUL_UNARY, 4), idst, VectorMode::R, param1));
}
ALWI void add_unary_row0_tile(uint32_t idst, uint32_t param1) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar, (APPROX, ADD_UNARY, 2), idst, VectorMode::R, param1));
}

template <uint32_t CB_IN>
static inline void sum_16_workers(CircularBuffer& csum, uint32_t nt0, uint32_t ncnt) {
    csum.reserve_back(ncnt);
    reconfig_data_format(CB_IN, CB_IN);
    add_tiles_init(CB_IN, CB_IN, true);
    pack_reconfig_data_format(cb_sum);
    tile_regs_acquire();
    for (uint32_t t = 0; t < ncnt; t++) {
        const uint32_t base = (nt0 + t) * 16;
        for (uint32_t k = 0; k < 16; k += 2) {
            add_tiles(CB_IN, CB_IN, base + k, base + k + 1, t);
        }
    }
    tile_regs_commit(); tile_regs_wait();
    for (uint32_t t = 0; t < ncnt; t++) pack_tile(t, cb_sum);
    tile_regs_release();
    csum.push_back(ncnt);
}

static inline void scale_by_r(CircularBuffer& csum, CircularBuffer& cq, uint32_t ncnt) {
    csum.wait_front(ncnt);
    cq.reserve_back(ncnt);
    reconfig_data_format(cb_rrow, cb_sum);
    mul_tiles_init(cb_sum, cb_rrow);
    pack_reconfig_data_format(cb_q);
    tile_regs_acquire();
    for (uint32_t t = 0; t < ncnt; t++) mul_tiles(cb_sum, cb_rrow, t, 0, t);
    tile_regs_commit(); tile_regs_wait();
    for (uint32_t t = 0; t < ncnt; t++) pack_tile(t, cb_q);
    tile_regs_release();
    cq.push_back(ncnt);
    csum.pop_front(ncnt);
}

void kernel_main() {
    constexpr uint32_t INV_N    = get_compile_time_arg_val(0);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t COMBINE  = get_compile_time_arg_val(2);
    const uint32_t rid = get_arg_val<uint32_t>(0);
    const uint32_t grp = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_ones, cb_st_ss, cb_r);
    CircularBuffer c1(cb_ones), cst_ss(cb_st_ss), cst(cb_st), cr(cb_r), csum(cb_sum), crrow(cb_rrow), cq(cb_q);

    // 1. EARLY R[rid] from cb_st_ss
    c1.wait_front(1); cst_ss.wait_front(1);
    {
        cr.reserve_back(1);
        pack_reconfig_data_format(cb_r);
        matmul_init(cb_ones, cb_st_ss, 0);
        tile_regs_acquire();
        matmul_tiles(cb_ones, cb_st_ss, 0, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_rows07_tile(0, INV_N);
        add_unary_row0_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_row0_tile(0);
        tile_regs_commit(); tile_regs_wait();
        pack_tile(0, cb_r);
        tile_regs_release();
        cr.push_back(1);
    }
    c1.pop_front(1); cst_ss.pop_front(1);

    // 2. Reduce 4 tiles in cb_st (SR_A: nt=0..3; SR_B: nt=5..8!)
    cst.wait_front(64);
    crrow.wait_front(1);
    sum_16_workers<cb_st>(csum, 0, 4);
    scale_by_r(csum, cq, 4);
    cst.pop_front(64);

    if (grp == 0) {
        crrow.pop_front(1);
        if (rid == 0) {
            CircularBuffer cq123(cb_q123), czlo(cb_zl_out);
            cq.wait_front(4); cq123.wait_front(12);
            czlo.reserve_back(4);
            reconfig_data_format(cb_q123, cb_q);
            add_tiles_init(cb_q, cb_q123, true);
            pack_reconfig_data_format(cb_zl_out);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 4; t++) add_tiles(cb_q, cb_q123, t, t, t);
            for (uint32_t t = 0; t < 4; t++) add_tiles(cb_q123, cb_q123, 4 + t, 8 + t, t);
            silu_tile_init();
            for (uint32_t t = 0; t < 4; t++) silu_rows07_tile(t);
            tile_regs_commit(); tile_regs_wait();
            for (uint32_t t = 0; t < 4; t++) pack_tile(t, cb_zl_out);
            tile_regs_release();
            czlo.push_back(4);
            cq.pop_front(4); cq123.pop_front(12);
        }
    } else {
        // SR_B: on rid == 0, IMMEDIATELY compute zl[5..7] + v BEFORE nt=4 even arrives!
        CircularBuffer cst4(cb_st_4);
        if (rid == 0) {
            CircularBuffer cq123(cb_q123), czlo(cb_zl_out);
            cq.wait_front(4); cq123.wait_front(12);
            // zl[5..7] (3 tiles)
            czlo.reserve_back(3);
            reconfig_data_format(cb_q123, cb_q);
            add_tiles_init(cb_q, cb_q123, true);
            pack_reconfig_data_format(cb_zl_out);
            tile_regs_acquire();
            for (uint32_t t = 0; t < 3; t++) add_tiles(cb_q, cb_q123, t, t, t);
            for (uint32_t t = 0; t < 3; t++) add_tiles(cb_q123, cb_q123, 4 + t, 8 + t, t);
            silu_tile_init();
            for (uint32_t t = 0; t < 3; t++) silu_rows07_tile(t);
            tile_regs_commit(); tile_regs_wait();
            for (uint32_t t = 0; t < 3; t++) pack_tile(t, cb_zl_out);
            tile_regs_release();
            czlo.push_back(3);
            // v (nt=8, index 3)
            if constexpr (COMBINE > 0) {
                czlo.reserve_back(1);
                add_tiles_init(cb_q, cb_q123, true);
                tile_regs_acquire();
                add_tiles(cb_q, cb_q123, 3, 3, 0);
                add_tiles(cb_q123, cb_q123, 7, 11, 0);
                binop_with_scalar_tile_init();
                mul_unary_rows07_tile(0, 0x3E800000u);  // 0.25
                sigmoid_tile_init();
                sigmoid_rows07_tile(0);
                binop_with_scalar_tile_init();
                mul_unary_rows07_tile(0, 0x40000000u);  // 2.0
                tile_regs_commit(); tile_regs_wait();
                pack_tile(0, cb_zl_out);
                tile_regs_release();
                czlo.push_back(1);
            }
            cq.pop_front(4); cq123.pop_front(12);

            // Now reduce nt=4 (1 tile!) from cb_st_4 -> scale -> sum 4 streams -> silu -> zl[4]!
            cst4.wait_front(16);
            sum_16_workers<cb_st_4>(csum, 0, 1);
            scale_by_r(csum, cq, 1);
            crrow.pop_front(1); cst4.pop_front(16);

            cq.wait_front(1); cq123.wait_front(3);
            czlo.reserve_back(1);
            reconfig_data_format(cb_q123, cb_q);
            add_tiles_init(cb_q, cb_q123, true);
            pack_reconfig_data_format(cb_zl_out);
            tile_regs_acquire();
            add_tiles(cb_q, cb_q123, 0, 0, 0);
            add_tiles(cb_q123, cb_q123, 1, 2, 0);
            silu_tile_init();
            silu_rows07_tile(0);
            tile_regs_commit(); tile_regs_wait();
            pack_tile(0, cb_zl_out);
            tile_regs_release();
            czlo.push_back(1);
            cq.pop_front(1); cq123.pop_front(3);
        } else {
            // SR_B[1..3]: reduce nt=4 (1 tile!) -> cb_q[4]
            cst4.wait_front(16);
            sum_16_workers<cb_st_4>(csum, 0, 1);
            scale_by_r(csum, cq, 1);
            crrow.pop_front(1); cst4.pop_front(16);
        }
    }
}
