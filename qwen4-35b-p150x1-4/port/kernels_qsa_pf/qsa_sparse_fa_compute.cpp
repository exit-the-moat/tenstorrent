// SPDX-License-Identifier: Apache-2.0
//
// qsa_sparse_fa_compute.cpp (v2 TURBO): Stage 2 TRISC 110-core Online FlashAttention for bfloat8_b Sparse-Coalesced QSA!
//   Optimizations vs v1:
//     - matmul_block(ct_dim=4, rt_dim=1) for BOTH Q@K^T (K in [d, kt] layout) AND P@V (V in [kt, d] layout)!
//     - Hoisted reduce_init / binary_max_tile_init / mul_init out of NH_G head loops!
//     - Hardware L1 packer accumulation (llk_pack_reconfig_l1_acc) for l_new = l_chunk + l_old * alpha!

#include <cstdint>
#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"

void kernel_main() {
    constexpr uint32_t NH_G     = get_compile_time_arg_val(0);
    constexpr uint32_t NKV      = get_compile_time_arg_val(1);
    constexpr uint32_t EXP_APRX = get_compile_time_arg_val(2);

    const uint32_t G_per_kv  = get_common_arg_val<uint32_t>(0);
    const uint32_t cid       = get_arg_val<uint32_t>(0);
    const uint32_t num_cores = get_arg_val<uint32_t>(1);

    constexpr uint32_t DHT  = 8u;
    constexpr uint32_t SK_T = 4u;

    constexpr uint32_t cb_q     = 0;
    constexpr uint32_t cb_k     = 1;
    constexpr uint32_t cb_v     = 2;
    constexpr uint32_t cb_mask  = 3;
    constexpr uint32_t cb_s     = 4;
    constexpr uint32_t cb_p     = 5;
    constexpr uint32_t cb_o     = 6;
    constexpr uint32_t cb_m_A   = 7;
    constexpr uint32_t cb_m_B   = 8;
    constexpr uint32_t cb_l_A   = 9;
    constexpr uint32_t cb_l_B   = 10;
    constexpr uint32_t cb_alpha = 11;
    constexpr uint32_t cb_scale = 12;
    constexpr uint32_t cb_zero  = 13;
    constexpr uint32_t cb_out   = 14;
    constexpr uint32_t cb_ctrl  = 15;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_s);
    matmul_block_init(cb_q, cb_k, 1, SK_T, 1, DHT);
    cb_wait_front(cb_scale, 1);
    cb_wait_front(cb_zero, 1);

    const uint32_t G_total = NKV * G_per_kv;

    for (uint32_t w = cid; w < G_total; w += num_cores) {
        cb_wait_front(cb_ctrl, 1);
        invalidate_l1_cache();
        const uint32_t n_chunks = ckernel::read_tile_value(cb_ctrl, 0, 0);
        cb_pop_front(cb_ctrl, 1);

        cb_wait_front(cb_q, NH_G * DHT);

        uint32_t cb_m_old = cb_m_A;
        uint32_t cb_m_new = cb_m_B;
        uint32_t cb_l_old = cb_l_A;
        uint32_t cb_l_new = cb_l_B;

        for (uint32_t c = 0; c < n_chunks; ++c) {
            const bool is_first = (c == 0u);

            // -----------------------------------------------------------------
            // Step A: S[h, 0..3] = Q_scaled[h, 0..7] @ K[0..7, 0..3]^T + mask[0..3]
            // Uses matmul_block(ct_dim=4, rt_dim=1) -> 8 MOP calls/head instead of 32 matmul_tiles!
            // -----------------------------------------------------------------
            cb_wait_front(cb_k, SK_T * DHT);
            cb_wait_front(cb_mask, SK_T);
            cb_reserve_back(cb_s, NH_G * SK_T);
            pack_reconfig_data_format(cb_s);

            for (uint32_t h = 0; h < NH_G; ++h) {
                tile_regs_acquire();
                reconfig_data_format(cb_k, cb_q);
                matmul_block_init(cb_q, cb_k, 1 /*transpose*/, SK_T /*ct*/, 1 /*rt*/, DHT /*kt*/);
                const uint32_t q_base = h * DHT;
                for (uint32_t d = 0; d < DHT; ++d) {
                    matmul_block(cb_q, cb_k, q_base + d, d * SK_T, 0, 1, SK_T, 1, DHT);
                }
                reconfig_data_format(cb_zero, cb_mask);
                add_tiles_init(cb_zero, cb_mask, true /*acc_to_dest*/);
                for (uint32_t kt = 0; kt < SK_T; ++kt) {
                    add_tiles(cb_zero, cb_mask, 0, kt, kt);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t kt = 0; kt < SK_T; ++kt) {
                    pack_tile(kt, cb_s);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_k, SK_T * DHT);
            cb_pop_front(cb_mask, SK_T);
            cb_push_back(cb_s, NH_G * SK_T);

            // -----------------------------------------------------------------
            // Step B: m_new[h] = max(m_old[h], row_max(S[h, 0..3]))
            // Hoisted reduce_init + binary_max_tile_init (reuses cb_alpha as m_chunk when !is_first)
            // -----------------------------------------------------------------
            cb_wait_front(cb_s, NH_G * SK_T);
            const uint32_t cb_m_dst = is_first ? cb_m_new : cb_alpha;
            cb_reserve_back(cb_m_dst, NH_G);
            reconfig_data_format(cb_s, cb_scale);
            pack_reconfig_data_format(cb_m_dst);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_scale, cb_m_dst);
            binary_max_tile_init();

            for (uint32_t h = 0; h < NH_G; ++h) {
                tile_regs_acquire();
                for (uint32_t kt = 0; kt < SK_T; ++kt) {
                    reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_scale, h * SK_T + kt, 0, kt);
                }
                binary_max_tile(0, 1, 0, VectorMode::C);
                binary_max_tile(2, 3, 2, VectorMode::C);
                binary_max_tile(0, 2, 0, VectorMode::C);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_m_dst);
                tile_regs_release();
            }
            reduce_uninit();
            cb_push_back(cb_m_dst, NH_G);

            if (!is_first) {
                cb_wait_front(cb_m_old, NH_G);
                cb_wait_front(cb_alpha, NH_G);
                cb_reserve_back(cb_m_new, NH_G);
                reconfig_data_format_srca(cb_m_old);
                copy_tile_init(cb_m_old);
                binary_max_tile_init();
                pack_reconfig_data_format(cb_m_new);
                for (uint32_t h = 0; h < NH_G; ++h) {
                    tile_regs_acquire();
                    copy_tile(cb_m_old, h, 0);
                    copy_tile(cb_alpha, h, 1);
                    binary_max_tile(0, 1, 0, VectorMode::C);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_m_new);
                    tile_regs_release();
                }
                cb_pop_front(cb_alpha, NH_G);
                cb_push_back(cb_m_new, NH_G);
            }

            // -----------------------------------------------------------------
            // Step C: P[h, 0..3] = exp(S[h, 0..3] - m_new[h]) -> cb_p (bf16)
            // -----------------------------------------------------------------
            cb_wait_front(cb_m_new, NH_G);
            cb_reserve_back(cb_p, NH_G * SK_T);
            reconfig_data_format(cb_s, cb_m_new);
            sub_bcast_cols_init_short(cb_s, cb_m_new);
            if constexpr (EXP_APRX == 1) {
                exp_tile_init<true, 0x3F800000, InputClamping::ClampToNegative>();
            } else {
                exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
            }
            PACK((llk_pack_relu_config(ReluConfig::zero())));
            pack_reconfig_data_format(cb_p);

            for (uint32_t h = 0; h < NH_G; ++h) {
                tile_regs_acquire();
                for (uint32_t kt = 0; kt < SK_T; ++kt) {
                    sub_tiles_bcast_cols(cb_s, cb_m_new, h * SK_T + kt, h, kt);
                    if constexpr (EXP_APRX == 1) {
                        exp_tile<true, false, InputClamping::ClampToNegative>(kt);
                    } else {
                        exp_tile<false, false, InputClamping::ClampToNegative>(kt);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t kt = 0; kt < SK_T; ++kt) {
                    pack_tile(kt, cb_p);
                }
                tile_regs_release();
            }
            PACK((llk_pack_relu_config(ReluConfig::none())));
            cb_pop_front(cb_s, NH_G * SK_T);
            cb_push_back(cb_p, NH_G * SK_T);

            // -----------------------------------------------------------------
            // Step D: alpha[h] = exp(m_old - m_new), l_new = sum(P) + alpha * l_old
            // Hoisted reduce_init<SUM> + hardware L1 packer accumulation!
            // -----------------------------------------------------------------
            if (!is_first) {
                cb_reserve_back(cb_alpha, NH_G);
                reconfig_data_format(cb_m_old, cb_m_new);
                sub_tiles_init(cb_m_old, cb_m_new);
                exp_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
                PACK((llk_pack_relu_config(ReluConfig::zero())));
                pack_reconfig_data_format(cb_alpha);
                for (uint32_t h = 0; h < NH_G; ++h) {
                    tile_regs_acquire();
                    sub_tiles(cb_m_old, cb_m_new, h, h, 0);
                    exp_tile<false, false, InputClamping::ClampToNegative>(0, VectorMode::C);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_alpha);
                    tile_regs_release();
                }
                PACK((llk_pack_relu_config(ReluConfig::none())));
                cb_pop_front(cb_m_old, NH_G);
                cb_push_back(cb_alpha, NH_G);
            }

            cb_wait_front(cb_p, NH_G * SK_T);
            cb_reserve_back(cb_l_new, NH_G);
            reconfig_data_format(cb_scale, cb_p);
            pack_reconfig_data_format(cb_l_new);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_scale, cb_l_new);

            for (uint32_t h = 0; h < NH_G; ++h) {
                tile_regs_acquire();
                for (uint32_t kt = 0; kt < SK_T; ++kt) {
                    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_scale, h * SK_T + kt, 0, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, cb_l_new, h);
                tile_regs_release();
            }
            reduce_uninit();

            if (!is_first) {
                cb_wait_front(cb_alpha, NH_G);
                cb_wait_front(cb_l_old, NH_G);
                reconfig_data_format(cb_l_old, cb_alpha);
                mul_tiles_init(cb_l_old, cb_alpha);
                PACK((llk_pack_reconfig_l1_acc(1)));
                for (uint32_t h = 0; h < NH_G; ++h) {
                    tile_regs_acquire();
                    mul_tiles(cb_l_old, cb_alpha, h, h, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0, cb_l_new, h);
                    tile_regs_release();
                }
                PACK((llk_pack_reconfig_l1_acc(0)));
                cb_pop_front(cb_l_old, NH_G);
            }
            cb_push_back(cb_l_new, NH_G);

            // -----------------------------------------------------------------
            // Step E: O_new = (!is_first ? O_old * alpha : 0) + P @ V
            // Hoisted Pass 1 (O *= alpha in-place) + Pass 2 (P @ V with hardware L1 packer acc!)
            // -----------------------------------------------------------------
            cb_wait_front(cb_v, SK_T * DHT);
            pack_reconfig_data_format(cb_o);

            if (is_first) {
                cb_reserve_back(cb_o, NH_G * DHT);
                reconfig_data_format(cb_v, cb_p);
                matmul_block_init(cb_p, cb_v, 0, 4, 1, SK_T);
                for (uint32_t h = 0; h < NH_G; ++h) {
                    for (uint32_t dh = 0; dh < 2u; ++dh) {
                        const uint32_t d0 = dh * 4u;
                        tile_regs_acquire();
                        for (uint32_t kt = 0; kt < SK_T; ++kt) {
                            matmul_block(cb_p, cb_v, h * SK_T + kt, kt * DHT + d0, 0, 0, 4, 1, SK_T);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t di = 0; di < 4u; ++di) {
                            pack_tile<true>(di, cb_o, h * DHT + d0 + di);
                        }
                        tile_regs_release();
                    }
                }
                cb_push_back(cb_o, NH_G * DHT);
            } else {
                // Pass 1: O_old *= alpha (hoisted mul_bcast_cols_init ONCE for all 64 tiles!)
                cb_wait_front(cb_o, NH_G * DHT);
                reconfig_data_format(cb_o, cb_alpha);
                mul_bcast_cols_init_short(cb_o, cb_alpha);
                for (uint32_t h = 0; h < NH_G; ++h) {
                    for (uint32_t dh = 0; dh < 2u; ++dh) {
                        tile_regs_acquire();
                        for (uint32_t di = 0; di < 4u; ++di) {
                            mul_tiles_bcast_cols(cb_o, cb_alpha, di, h, di);
                        }
                        tile_regs_commit();
                        cb_pop_front(cb_o, 4);
                        cb_reserve_back(cb_o, 4);
                        tile_regs_wait();
                        for (uint32_t di = 0; di < 4u; ++di) {
                            pack_tile(di, cb_o);
                        }
                        tile_regs_release();
                        cb_push_back(cb_o, 4);
                    }
                }
                // Pass 2: O += P @ V via hardware L1 packer acc (hoisted matmul_block_init ONCE!)
                reconfig_data_format(cb_v, cb_p);
                matmul_block_init(cb_p, cb_v, 0, 4, 1, SK_T);
                PACK((llk_pack_reconfig_l1_acc(1)));
                for (uint32_t h = 0; h < NH_G; ++h) {
                    for (uint32_t dh = 0; dh < 2u; ++dh) {
                        const uint32_t d0 = dh * 4u;
                        tile_regs_acquire();
                        for (uint32_t kt = 0; kt < SK_T; ++kt) {
                            matmul_block(cb_p, cb_v, h * SK_T + kt, kt * DHT + d0, 0, 0, 4, 1, SK_T);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t di = 0; di < 4u; ++di) {
                            pack_tile<true>(di, cb_o, h * DHT + d0 + di);
                        }
                        tile_regs_release();
                    }
                }
                PACK((llk_pack_reconfig_l1_acc(0)));
            }
            cb_pop_front(cb_v, SK_T * DHT);
            cb_pop_front(cb_p, NH_G * SK_T);
            if (!is_first) {
                cb_pop_front(cb_alpha, NH_G);
            }

            uint32_t tmp_m = cb_m_old; cb_m_old = cb_m_new; cb_m_new = tmp_m;
            uint32_t tmp_l = cb_l_old; cb_l_old = cb_l_new; cb_l_new = tmp_l;
        }

        cb_pop_front(cb_q, NH_G * DHT);
        cb_wait_front(cb_m_old, NH_G);
        cb_pop_front(cb_m_old, NH_G);

        // Step F: inv_l = 1/l, O_out = O * inv_l -> cb_out (bf16)
        cb_wait_front(cb_l_old, NH_G);
        cb_reserve_back(cb_alpha, NH_G);
        reconfig_data_format_srca(cb_l_old);
        copy_tile_init(cb_l_old);
        recip_tile_init();
        pack_reconfig_data_format(cb_alpha);
        for (uint32_t h = 0; h < NH_G; ++h) {
            tile_regs_acquire();
            copy_tile(cb_l_old, h, 0);
            recip_tile(0, VectorMode::C);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_alpha);
            tile_regs_release();
        }
        cb_pop_front(cb_l_old, NH_G);
        cb_push_back(cb_alpha, NH_G);

        cb_wait_front(cb_alpha, NH_G);
        cb_wait_front(cb_o, NH_G * DHT);
        reconfig_data_format(cb_o, cb_alpha);
        mul_bcast_cols_init_short(cb_o, cb_alpha);
        pack_reconfig_data_format(cb_out);

        for (uint32_t h = 0; h < NH_G; ++h) {
            cb_reserve_back(cb_out, DHT);
            for (uint32_t dh = 0; dh < 2u; ++dh) {
                tile_regs_acquire();
                for (uint32_t di = 0; di < 4u; ++di) {
                    mul_tiles_bcast_cols(cb_o, cb_alpha, di, h, di);
                }
                tile_regs_commit();
                cb_pop_front(cb_o, 4);
                tile_regs_wait();
                for (uint32_t di = 0; di < 4u; ++di) {
                    pack_tile(di, cb_out);
                }
                tile_regs_release();
            }
            cb_push_back(cb_out, DHT);
        }
        cb_pop_front(cb_alpha, NH_G);
    }
}
