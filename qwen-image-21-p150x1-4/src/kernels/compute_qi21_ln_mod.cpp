// SPDX-License-Identifier: Apache-2.0
// Compute kernel v3 for fused Qwen-Image 2.1 (optional addcmul) + FP32 LayerNorm + Scale + bf8/bf16 pack.
// Batches addcmul and Pass 2 in BCHUNK-tile groups with CHUNK-tile DST ops (up to 8 FP32 tiles with dst_full_sync_en),
// slashing per-row reconfig/init/acquire overhead and removing redundant pack_reconfig_data_format calls.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    constexpr uint32_t Wt         = get_compile_time_arg_val(0);  // 128
    constexpr uint32_t DO_ADDCMUL = get_compile_time_arg_val(1);
    constexpr uint32_t CHUNK      = get_compile_time_arg_val(2);  // 4 or 8
    constexpr uint32_t BCHUNK     = get_compile_time_arg_val(3);  // 8 or 16 (multiple of CHUNK)
    constexpr uint32_t RCHUNK     = 32;  // 4 batches of 32 tiles = 128 tiles

    if (num_rows == 0) return;

    constexpr uint32_t cb_x      = 0;
    constexpr uint32_t cb_s      = 1;
    constexpr uint32_t cb_scal   = 2;
    constexpr uint32_t cb_eps    = 3;
    constexpr uint32_t cb_y      = 4;
    constexpr uint32_t cb_g      = 5;
    constexpr uint32_t cb_out    = 16;
    constexpr uint32_t cb_res_w  = 18;

    constexpr uint32_t cb_xbuf   = 24;  // bf16, Wt=128 tiles (only when DO_ADDCMUL)
    constexpr uint32_t cb_xc_all = 25;  // bf16, Wt=128 tiles (xc = x - mu cached in L1!)
    constexpr uint32_t cb_x2     = 26;  // fp32, RCHUNK=32 tiles
    constexpr uint32_t cb_mu     = 27;  // fp32, 1 tile
    constexpr uint32_t cb_var    = 28;  // fp32, 1 tile
    constexpr uint32_t cb_inv    = 29;  // fp32, 1 tile
    constexpr uint32_t cb_tmp    = 30;  // bf16, BCHUNK tiles

    binary_op_init_common(cb_x, cb_x, cb_x2);

    cb_wait_front(cb_s, Wt);
    if constexpr (DO_ADDCMUL) {
        cb_wait_front(cb_g, Wt);
    }
    cb_wait_front(cb_scal, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t r = 0; r < num_rows; ++r) {
        if constexpr (DO_ADDCMUL) {
            cb_reserve_back(cb_xbuf, Wt);
            for (uint32_t j = 0; j < Wt; j += BCHUNK) {
                cb_wait_front(cb_y, BCHUNK);
                cb_reserve_back(cb_tmp, BCHUNK);
                reconfig_data_format(cb_y, cb_g);
                pack_reconfig_data_format(cb_tmp);
                mul_bcast_rows_init_short(cb_y, cb_g);
                for (uint32_t jj = 0; jj < BCHUNK; jj += CHUNK) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < CHUNK; ++k) {
                        mul_tiles_bcast_rows(cb_y, cb_g, jj + k, j + jj + k, k);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < CHUNK; ++k) {
                        pack_tile(k, cb_tmp);
                    }
                    tile_regs_release();
                }
                cb_pop_front(cb_y, BCHUNK);
                cb_push_back(cb_tmp, BCHUNK);

                cb_wait_front(cb_x, BCHUNK);
                cb_wait_front(cb_tmp, BCHUNK);
                cb_reserve_back(cb_res_w, BCHUNK);
                reconfig_data_format(cb_x, cb_tmp);
                pack_reconfig_data_format(cb_xbuf);  // cb_xbuf and cb_res_w are both bf16!
                add_tiles_init(cb_x, cb_tmp);
                for (uint32_t jj = 0; jj < BCHUNK; jj += CHUNK) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < CHUNK; ++k) {
                        add_tiles(cb_x, cb_tmp, jj + k, jj + k, k);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < CHUNK; ++k) {
                        pack_tile(k, cb_xbuf);
                    }
                    for (uint32_t k = 0; k < CHUNK; ++k) {
                        pack_tile(k, cb_res_w);
                    }
                    tile_regs_release();
                }
                cb_pop_front(cb_x, BCHUNK);
                cb_pop_front(cb_tmp, BCHUNK);
                cb_push_back(cb_res_w, BCHUNK);
            }
            cb_push_back(cb_xbuf, Wt);
        }

        constexpr uint32_t cb_src = DO_ADDCMUL ? cb_xbuf : cb_x;
        cb_wait_front(cb_src, Wt);

        // Pass 1b: mu = (1/DIM) * sum(src[0..Wt-1]) in FP32 (1 init!)
        cb_reserve_back(cb_mu, 1);
        reconfig_data_format(cb_scal, cb_src);
        pack_reconfig_data_format(cb_mu);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_src, cb_scal, cb_mu);
        tile_regs_acquire();
        for (uint32_t j = 0; j < Wt; ++j) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_src, cb_scal, j, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mu);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(cb_mu, 1);
        cb_wait_front(cb_mu, 1);

        // Pass 1c: xc_all[0..Wt-1] = src - bcast_col(mu) (1 init for all 128 tiles!)
        cb_reserve_back(cb_xc_all, Wt);
        reconfig_data_format(cb_src, cb_mu);
        pack_reconfig_data_format(cb_xc_all);
        sub_bcast_cols_init_short(cb_src, cb_mu);
        for (uint32_t j = 0; j < Wt; j += CHUNK) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < CHUNK; ++k) {
                sub_tiles_bcast_cols(cb_src, cb_mu, j + k, 0, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < CHUNK; ++k) {
                pack_tile(k, cb_xc_all);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_src, Wt);
        cb_pop_front(cb_mu, 1);
        cb_push_back(cb_xc_all, Wt);
        cb_wait_front(cb_xc_all, Wt);

        // Pass 1d: var = (1/DIM) * sum(xc_all^2) in FP32, RCHUNK=32 tiles per batch
        for (uint32_t j0 = 0; j0 < Wt; j0 += RCHUNK) {
            cb_reserve_back(cb_x2, RCHUNK);
            reconfig_data_format(cb_xc_all, cb_xc_all);
            pack_reconfig_data_format(cb_x2);
            mul_tiles_init(cb_xc_all, cb_xc_all);
            for (uint32_t jj = 0; jj < RCHUNK; jj += CHUNK) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < CHUNK; ++k) {
                    mul_tiles(cb_xc_all, cb_xc_all, j0 + jj + k, j0 + jj + k, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < CHUNK; ++k) {
                    pack_tile(k, cb_x2);
                }
                tile_regs_release();
            }
            cb_push_back(cb_x2, RCHUNK);
            cb_wait_front(cb_x2, RCHUNK);

            if (j0 == 0) {
                cb_reserve_back(cb_var, 1);
                reconfig_data_format(cb_scal, cb_x2);
                pack_reconfig_data_format(cb_var);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2, cb_scal, cb_var);
                tile_regs_acquire();
                for (uint32_t k = 0; k < RCHUNK; ++k) {
                    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2, cb_scal, k, 0, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_var);
                tile_regs_release();
                reduce_uninit();
                cb_push_back(cb_var, 1);
            } else {
                cb_wait_front(cb_var, 1);
                cb_reserve_back(cb_inv, 1);
                reconfig_data_format(cb_scal, cb_x2);
                pack_reconfig_data_format(cb_inv);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2, cb_scal, cb_inv);
                tile_regs_acquire();
                for (uint32_t k = 0; k < RCHUNK; ++k) {
                    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2, cb_scal, k, 0, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_inv);
                tile_regs_release();
                reduce_uninit();
                cb_push_back(cb_inv, 1);

                cb_wait_front(cb_inv, 1);
                reconfig_data_format(cb_var, cb_inv);
                pack_reconfig_data_format(cb_var);
                add_tiles_init(cb_var, cb_inv);
                tile_regs_acquire();
                add_tiles(cb_var, cb_inv, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                cb_pop_front(cb_var, 1);
                cb_pop_front(cb_inv, 1);
                cb_reserve_back(cb_var, 1);
                pack_tile(0, cb_var);
                tile_regs_release();
                cb_push_back(cb_var, 1);
            }
            cb_pop_front(cb_x2, RCHUNK);
        }

        // inv_std = rsqrt(var + eps)
        cb_wait_front(cb_var, 1);
        cb_reserve_back(cb_inv, 1);
        reconfig_data_format(cb_var, cb_eps);
        pack_reconfig_data_format(cb_inv);
        add_tiles_init(cb_var, cb_eps);
        tile_regs_acquire();
        add_tiles(cb_var, cb_eps, 0, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_inv);
        tile_regs_release();
        cb_pop_front(cb_var, 1);
        cb_push_back(cb_inv, 1);

        // Pass 2: out[j] = (xc_all[j] * bcast_col(inv)) * bcast_row(s[j]) -> cb_out (bf8 or bf16)
        cb_wait_front(cb_inv, 1);
        for (uint32_t j = 0; j < Wt; j += BCHUNK) {
            cb_reserve_back(cb_tmp, BCHUNK);
            reconfig_data_format(cb_xc_all, cb_inv);
            pack_reconfig_data_format(cb_tmp);
            mul_bcast_cols_init_short(cb_xc_all, cb_inv);
            for (uint32_t jj = 0; jj < BCHUNK; jj += CHUNK) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < CHUNK; ++k) {
                    mul_tiles_bcast_cols(cb_xc_all, cb_inv, j + jj + k, 0, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < CHUNK; ++k) {
                    pack_tile(k, cb_tmp);
                }
                tile_regs_release();
            }
            cb_push_back(cb_tmp, BCHUNK);

            cb_wait_front(cb_tmp, BCHUNK);
            cb_reserve_back(cb_out, BCHUNK);
            reconfig_data_format(cb_tmp, cb_s);
            pack_reconfig_data_format(cb_out);
            mul_bcast_rows_init_short(cb_tmp, cb_s);
            for (uint32_t jj = 0; jj < BCHUNK; jj += CHUNK) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < CHUNK; ++k) {
                    mul_tiles_bcast_rows(cb_tmp, cb_s, jj + k, j + jj + k, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < CHUNK; ++k) {
                    pack_tile(k, cb_out);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_tmp, BCHUNK);
            cb_push_back(cb_out, BCHUNK);
        }
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_xc_all, Wt);
    }

    cb_pop_front(cb_s, Wt);
    if constexpr (DO_ADDCMUL) {
        cb_pop_front(cb_g, Wt);
    }
    cb_pop_front(cb_scal, 1);
    cb_pop_front(cb_eps, 1);
}
