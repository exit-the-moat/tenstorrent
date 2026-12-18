// SPDX-License-Identifier: Apache-2.0
// Compute kernel for fused H3 QKV split + QK RMSNorm (FP32) + Interleaved RoPE + bf8/bf16 pack.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"

constexpr uint32_t Wt      = 4;
constexpr uint32_t cb_x    = 0;
constexpr uint32_t cb_qn   = 1;
constexpr uint32_t cb_kn   = 2;
constexpr uint32_t cb_cos  = 3;
constexpr uint32_t cb_sin  = 4;
constexpr uint32_t cb_tmat = 5;
constexpr uint32_t cb_scal = 6;
constexpr uint32_t cb_eps  = 7;
constexpr uint32_t cb_out  = 16;

constexpr uint32_t cb_x2   = 24;  // fp32, 4 tiles
constexpr uint32_t cb_mean = 25;  // fp32, 1 tile
constexpr uint32_t cb_inv  = 26;  // fp32, 1 tile
constexpr uint32_t cb_tmp  = 27;  // bf16, 4 tiles
constexpr uint32_t cb_norm = 28;  // bf16, 4 tiles
constexpr uint32_t cb_rot  = 29;  // bf16, 4 tiles
constexpr uint32_t cb_c    = 30;  // bf16, 4 tiles
constexpr uint32_t cb_s    = 31;  // bf16, 4 tiles

static ALWI void process_qk(uint32_t cb_gamma) {
    cb_wait_front(cb_x, Wt);

    // 1. x^2 -> cb_x2 (fp32)
    cb_reserve_back(cb_x2, Wt);
    reconfig_data_format(cb_x, cb_x);
    pack_reconfig_data_format(cb_x2);
    mul_tiles_init(cb_x, cb_x);
    tile_regs_acquire();
    for (uint32_t j = 0; j < Wt; ++j) {
        mul_tiles(cb_x, cb_x, j, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Wt; ++j) {
        pack_tile(j, cb_x2);
    }
    tile_regs_release();
    cb_push_back(cb_x2, Wt);

    // 2. mean(x^2) across Wt=4 tiles -> cb_mean (fp32, col 0)
    cb_wait_front(cb_x2, Wt);
    cb_reserve_back(cb_mean, 1);
    reconfig_data_format(cb_scal, cb_x2);
    pack_reconfig_data_format(cb_mean);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2, cb_scal, cb_mean);
    tile_regs_acquire();
    for (uint32_t j = 0; j < Wt; ++j) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2, cb_scal, j, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_mean);
    tile_regs_release();
    reduce_uninit();
    cb_pop_front(cb_x2, Wt);
    cb_push_back(cb_mean, 1);

    // 3. inv_rms = rsqrt(mean(x^2) + eps) -> cb_inv (fp32, col 0)
    cb_wait_front(cb_mean, 1);
    cb_reserve_back(cb_inv, 1);
    reconfig_data_format(cb_mean, cb_eps);
    pack_reconfig_data_format(cb_inv);
    add_tiles_init(cb_mean, cb_eps);
    tile_regs_acquire();
    add_tiles(cb_mean, cb_eps, 0, 0, 0);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_inv);
    tile_regs_release();
    cb_pop_front(cb_mean, 1);
    cb_push_back(cb_inv, 1);

    // 4a. tmp = x * bcast_col(inv_rms) -> cb_tmp (bf16)
    cb_wait_front(cb_inv, 1);
    cb_reserve_back(cb_tmp, Wt);
    reconfig_data_format(cb_x, cb_inv);
    pack_reconfig_data_format(cb_tmp);
    mul_bcast_cols_init_short(cb_x, cb_inv);
    tile_regs_acquire();
    for (uint32_t j = 0; j < Wt; ++j) {
        mul_tiles_bcast_cols(cb_x, cb_inv, j, 0, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Wt; ++j) {
        pack_tile(j, cb_tmp);
    }
    tile_regs_release();
    cb_pop_front(cb_x, Wt);
    cb_pop_front(cb_inv, 1);
    cb_push_back(cb_tmp, Wt);

    // 4b. norm = tmp * bcast_row(gamma) -> cb_norm (bf16)
    cb_wait_front(cb_tmp, Wt);
    cb_reserve_back(cb_norm, Wt);
    reconfig_data_format(cb_tmp, cb_gamma);
    pack_reconfig_data_format(cb_norm);
    mul_bcast_rows_init_short(cb_tmp, cb_gamma);
    tile_regs_acquire();
    for (uint32_t j = 0; j < Wt; ++j) {
        mul_tiles_bcast_rows(cb_tmp, cb_gamma, j, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Wt; ++j) {
        pack_tile(j, cb_norm);
    }
    tile_regs_release();
    cb_pop_front(cb_tmp, Wt);
    cb_push_back(cb_norm, Wt);

    // 5a. rot = norm @ trans_mat -> cb_rot (bf16)
    cb_wait_front(cb_norm, Wt);
    cb_reserve_back(cb_rot, Wt);
    reconfig_data_format(cb_tmat, cb_norm);
    pack_reconfig_data_format(cb_rot);
    matmul_init(cb_norm, cb_tmat);
    tile_regs_acquire();
    for (uint32_t j = 0; j < Wt; ++j) {
        matmul_tiles(cb_norm, cb_tmat, j, 0, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Wt; ++j) {
        pack_tile(j, cb_rot);
    }
    tile_regs_release();
    cb_push_back(cb_rot, Wt);

    // 5b. c = norm * cos -> cb_c (bf16)
    cb_reserve_back(cb_c, Wt);
    reconfig_data_format(cb_norm, cb_cos);
    pack_reconfig_data_format(cb_c);
    mul_tiles_init(cb_norm, cb_cos);
    tile_regs_acquire();
    for (uint32_t j = 0; j < Wt; ++j) {
        mul_tiles(cb_norm, cb_cos, j, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Wt; ++j) {
        pack_tile(j, cb_c);
    }
    tile_regs_release();
    cb_pop_front(cb_norm, Wt);
    cb_push_back(cb_c, Wt);

    // 5c. s = rot * sin -> cb_s (bf16)
    cb_wait_front(cb_rot, Wt);
    cb_reserve_back(cb_s, Wt);
    reconfig_data_format(cb_rot, cb_sin);
    pack_reconfig_data_format(cb_s);
    mul_tiles_init(cb_rot, cb_sin);
    tile_regs_acquire();
    for (uint32_t j = 0; j < Wt; ++j) {
        mul_tiles(cb_rot, cb_sin, j, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Wt; ++j) {
        pack_tile(j, cb_s);
    }
    tile_regs_release();
    cb_pop_front(cb_rot, Wt);
    cb_push_back(cb_s, Wt);

    // 5d. out = c + s -> cb_out (bf8 or bf16)
    cb_wait_front(cb_c, Wt);
    cb_wait_front(cb_s, Wt);
    cb_reserve_back(cb_out, Wt);
    reconfig_data_format(cb_c, cb_s);
    pack_reconfig_data_format(cb_out);
    add_tiles_init(cb_c, cb_s);
    tile_regs_acquire();
    for (uint32_t j = 0; j < Wt; ++j) {
        add_tiles(cb_c, cb_s, j, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Wt; ++j) {
        pack_tile(j, cb_out);
    }
    tile_regs_release();
    cb_pop_front(cb_c, Wt);
    cb_pop_front(cb_s, Wt);
    cb_push_back(cb_out, Wt);
}

static ALWI void process_v() {
    cb_wait_front(cb_x, Wt);
    cb_reserve_back(cb_out, Wt);
    reconfig_data_format_srca(cb_x);
    pack_reconfig_data_format(cb_out);
    copy_tile_to_dst_init_short(cb_x);
    tile_regs_acquire();
    for (uint32_t j = 0; j < Wt; ++j) {
        copy_tile(cb_x, j, j);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < Wt; ++j) {
        pack_tile(j, cb_out);
    }
    tile_regs_release();
    cb_pop_front(cb_x, Wt);
    cb_push_back(cb_out, Wt);
}

void kernel_main() {
    const uint32_t num_units = get_arg_val<uint32_t>(0);
    constexpr uint32_t H_GRP = get_compile_time_arg_val(0);

    if (num_units == 0) return;

    binary_op_init_common(cb_x, cb_x, cb_x2);

    cb_wait_front(cb_qn, Wt);
    cb_wait_front(cb_kn, Wt);
    cb_wait_front(cb_tmat, 1);
    cb_wait_front(cb_scal, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t u = 0; u < num_units; ++u) {
        cb_wait_front(cb_cos, Wt);
        cb_wait_front(cb_sin, Wt);
        for (uint32_t hi = 0; hi < H_GRP; ++hi) {
            process_qk(cb_qn);
            process_qk(cb_kn);
            process_v();
        }
        cb_pop_front(cb_cos, Wt);
        cb_pop_front(cb_sin, Wt);
    }

    cb_pop_front(cb_qn, Wt);
    cb_pop_front(cb_kn, Wt);
    cb_pop_front(cb_tmat, 1);
    cb_pop_front(cb_scal, 1);
    cb_pop_front(cb_eps, 1);
}