// SPDX-License-Identifier: Apache-2.0
// qi21_fa_bf8_compute.cpp (v5): 110-core Blackhole Non-Causal HD=128 bfloat8_b FlashAttention!
//   - Supports SQ_T in {4, 8, 16}, SK_T in {8, 12, 16, 24, 32}.
//   - Supports split QK/PV math fidelity (e.g. QK=HiFi2, PV=LoFi) via llk_math_matmul_*_no_mop<FID, 0>.
//   - ZERO cb_p_sum pack on critical-path TRISC2: replaced by P @ ONES matmul on TRISC1 FPU matching PV_FID.

#include <cstdint>

#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/reduce_custom.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/experimental/matmul_custom.h"
#include "api/compute/experimental/sdpa_sub_custom.h"

template <MathFidelity FID>
ALWI void h3_mm_init_short(
    uint32_t in0_cb_id,
    uint32_t in1_cb_id,
    const bool transpose,
    uint32_t ct_dim,
    uint32_t rt_dim,
    uint32_t kt_dim) {
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_init_no_mop<FID, 0>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
}

template <MathFidelity FID>
ALWI void h3_mm_reinit_short(
    uint32_t in0_cb_id,
    uint32_t in1_cb_id,
    const bool transpose,
    uint32_t ct_dim,
    uint32_t rt_dim,
    uint32_t kt_dim) {
    UNPACK((llk_unpack_AB_matmul_init(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_reinit_no_mop<FID, 0>(in0_cb_id, in1_cb_id, transpose, ct_dim, rt_dim)));
}

template <MathFidelity FID>
ALWI void h3_mm_block(
    uint32_t in0_cb_id,
    uint32_t in1_cb_id,
    uint32_t in0_tile_index,
    uint32_t in1_tile_index,
    uint32_t idst,
    const bool transpose,
    uint32_t ct_dim,
    uint32_t rt_dim,
    uint32_t kt_dim) {
    UNPACK((llk_unpack_AB_matmul(in0_cb_id, in1_cb_id, in0_tile_index, in1_tile_index, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_no_mop<FID, 0>(in0_cb_id, in1_cb_id, idst, ct_dim, rt_dim)));
}

ALWI void h3_reduce_copy_init(uint32_t cbid) {
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
        0, true /*within_face_16x16_transpose*/, cbid)));
    MATH((llk_math_eltwise_unary_datacopy_init<
          DataCopyType::A2D,
          DST_ACCUM_MODE,
          BroadcastType::NONE,
          false,
          PackMode::Default>(cbid)));
}

static __attribute__((noinline, noclone)) void h3_cfg_pack_w(uint32_t cb, uint32_t w) {
    PACK((llk_pack_init<ckernel::PackMode::Default, false, true, true>(cb, w)));
}

ALWI void h3_pack_unpack_barrier() {
    PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::PACK_DONE)));
    UNPACK((t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::PACK_DONE)));
    UNPACK((t6_semaphore_get<>(semaphore::PACK_DONE)));
}

void kernel_main() {
    constexpr uint32_t SQ_T        = get_compile_time_arg_val(0);  // 4, 8, or 16
    constexpr uint32_t SK_T        = get_compile_time_arg_val(1);  // 8/12/16/24/32 (multiple of 4)
    constexpr uint32_t NH          = get_compile_time_arg_val(2);
    constexpr uint32_t IS_JOINT    = get_compile_time_arg_val(3);
    constexpr uint32_t V_PARTIAL   = get_compile_time_arg_val(4);
    constexpr uint32_t J_PARTIAL   = get_compile_time_arg_val(5);
    constexpr uint32_t MCAST_N     = get_compile_time_arg_val(6);
    constexpr uint32_t NUM_ROWS    = get_compile_time_arg_val(7);
    constexpr uint32_t EXP_APRX    = get_compile_time_arg_val(8);
    constexpr uint32_t OUT_BF8     = get_compile_time_arg_val(9);
    constexpr uint32_t QK_FID_ID   = get_compile_time_arg_val(10);  // 0=LoFi, 1=HiFi2, 2=HiFi4
    constexpr uint32_t PV_FID_ID   = get_compile_time_arg_val(11);  // 0=LoFi, 1=HiFi2, 2=HiFi4

    constexpr MathFidelity QK_FID = (QK_FID_ID == 2u) ? MathFidelity::HiFi4
                                  : ((QK_FID_ID == 1u) ? MathFidelity::HiFi2 : MathFidelity::LoFi);
    constexpr MathFidelity PV_FID = (PV_FID_ID == 2u) ? MathFidelity::HiFi4
                                  : ((PV_FID_ID == 1u) ? MathFidelity::HiFi2 : MathFidelity::LoFi);

    const uint32_t q_v_tiles      = get_common_arg_val<uint32_t>(0);
    const uint32_t k_v_tiles      = get_common_arg_val<uint32_t>(1);
    const uint32_t j_tiles        = get_common_arg_val<uint32_t>(2);
    const uint32_t q_num_chunks   = get_common_arg_val<uint32_t>(3);
    const uint32_t k_num_chunks   = get_common_arg_val<uint32_t>(4);
    const uint32_t q_groups_head  = get_common_arg_val<uint32_t>(5);

    const uint32_t x = get_arg_val<uint32_t>(0);
    const uint32_t y = get_arg_val<uint32_t>(1);

    constexpr uint32_t DHT        = 4u;
    constexpr uint32_t Q_TILES    = SQ_T * DHT;
    constexpr uint32_t K_TILES    = SK_T * DHT;
    constexpr uint32_t V_TILES    = SK_T * DHT;
    constexpr uint32_t QK_TILES   = SQ_T * SK_T;
    constexpr uint32_t O_TILES    = SQ_T * DHT;
    constexpr uint32_t NUM_Q_SB   = SQ_T / 2u;
    constexpr uint32_t NUM_K_SB   = SK_T / 4u;
    constexpr uint32_t HALF_K_SB  = (SK_T / 2u - 1u) / 4u;
    // Double-overlap P[0..1]@V AND P[2..3]@V in Phase 2A when SK_T is multiple of 16 and NUM_Q_SB >= 4!
    constexpr bool     DBL_P2A    = ((SK_T % 16u) == 0u) && (NUM_Q_SB >= 4u);
    constexpr uint32_t P_START_Q  = DBL_P2A ? 2u : 1u;
    constexpr uint32_t ALPHA_B1   = (SQ_T < 8u) ? SQ_T : 8u;
    constexpr uint32_t L_RT       = (SQ_T < 8u) ? SQ_T : 8u;

    constexpr uint32_t cb_q      = 0;
    constexpr uint32_t cb_k      = 1;
    constexpr uint32_t cb_v      = 2;
    constexpr uint32_t cb_mask   = 3;
    constexpr uint32_t cb_scale  = 4;
    constexpr uint32_t cb_qscale = 5;
    constexpr uint32_t cb_q_s    = 6;
    constexpr uint32_t cb_out    = 16;
    constexpr uint32_t cb_o_B    = 22;
    constexpr uint32_t cb_qk     = 24;
    constexpr uint32_t cb_o_A    = 25;
    constexpr uint32_t cb_m_A    = 26;
    constexpr uint32_t cb_m_B    = 27;
    constexpr uint32_t cb_l_A    = 28;
    constexpr uint32_t cb_l_B    = 29;
    constexpr uint32_t cb_alpha  = 30;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q_s, cb_k, cb_qk);
    matmul_init(cb_q_s, cb_k);
    PACK((t6_semaphore_init(semaphore::FPU_SFPU, 0, 1)));
    PACK((t6_semaphore_init(semaphore::UNPACK_MATH_DONE, 0, 1)));
    PACK((t6_semaphore_init(semaphore::PACK_DONE, 0, 2)));

    // All output/intermediate CBs are bfloat16 -> configure packer data format ONCE!
    pack_reconfig_data_format(cb_qk);

    cb_wait_front(cb_mask, 3);
    cb_wait_front(cb_scale, 1);
    cb_wait_front(cb_qscale, 1);

    const uint32_t total_k_tiles = k_v_tiles + (IS_JOINT ? j_tiles : 0u);
    const uint32_t total_groups  = NH * q_groups_head;

    for (uint32_t g_idx = y; g_idx < total_groups; g_idx += NUM_ROWS) {
        const uint32_t g = g_idx % q_groups_head;
        const uint32_t q_chunk = g * MCAST_N + x;
        const bool active_q = (q_chunk < q_num_chunks);

        if (!active_q) {
            for (uint32_t kc = 0; kc < k_num_chunks; ++kc) {
                cb_wait_front(cb_k, K_TILES);
                cb_pop_front(cb_k, K_TILES);
                cb_wait_front(cb_v, V_TILES);
                cb_pop_front(cb_v, V_TILES);
            }
            continue;
        }

        // Pre-scale Q by 1/sqrt(128) ONCE per Q-chunk: cb_q (bf8) * cb_qscale (bf16) -> cb_q_s (bf16)
        cb_wait_front(cb_q, Q_TILES);
        cb_reserve_back(cb_q_s, Q_TILES);
        reconfig_data_format(cb_q, cb_qscale);
        h3_cfg_pack_w(cb_q_s, 1u);
        mul_tiles_init(cb_q, cb_qscale);
        for (uint32_t i = 0; i < Q_TILES; i += 8u) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 8u; ++j) {
                mul_tiles(cb_q, cb_qscale, i + j, 0u, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 8u; ++j) {
                pack_tile(j, cb_q_s);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_q, Q_TILES);
        cb_push_back(cb_q_s, Q_TILES);
        cb_wait_front(cb_q_s, Q_TILES);

        uint32_t cb_m_old = cb_m_A;
        uint32_t cb_m_new = cb_m_B;
        uint32_t cb_l_old = cb_l_A;
        uint32_t cb_l_cur = cb_l_B;
        uint32_t cb_o_old = cb_o_A;
        uint32_t cb_o_cur = cb_o_B;

        for (uint32_t kc = 0; kc < k_num_chunks; ++kc) {
            const bool is_first = (kc == 0u);
            const uint32_t k_start = kc * SK_T;

            const bool has_v_part = (V_PARTIAL > 0u) && (k_v_tiles > 0u) &&
                                    ((k_v_tiles - 1u) >= k_start) && ((k_v_tiles - 1u) < k_start + SK_T);
            const bool has_j_part = (IS_JOINT != 0u) && (J_PARTIAL > 0u) && (total_k_tiles > 0u) &&
                                    ((total_k_tiles - 1u) >= k_start) && ((total_k_tiles - 1u) < k_start + SK_T);
            const bool has_pad    = (k_start + SK_T > total_k_tiles);
            const bool need_mask  = (has_v_part || has_j_part || has_pad);
            const bool ov_first   = (!need_mask) && ((SK_T % 8u) == 0u);

            // =================================================================
            // PHASE 1: Q_s @ K^T (in QK_FID) + sub_exp(prev_r) + row-max
            // =================================================================
            cb_wait_front(cb_k, K_TILES);
            cb_reserve_back(cb_qk, QK_TILES);
            cb_reserve_back(cb_m_new, SQ_T);
            if (!is_first) {
                cb_wait_front(cb_m_old, SQ_T);
            }

            exp_packthread_tile_init<(EXP_APRX == 1u), 0x3F800000, InputClamping::None>();

            reconfig_data_format_srca(cb_k);
            h3_mm_init_short<QK_FID>(cb_q_s, cb_k, true /*transpose*/, 4u /*ct*/, 2u /*rt*/, DHT /*kt*/);

            for (uint32_t qsb = 0; qsb < NUM_Q_SB; ++qsb) {
                const uint32_t r = qsb * 2u;
                const uint32_t prev_r = (qsb - 1u) * 2u;

                h3_cfg_pack_w(cb_qk, 4u);

                for (uint32_t ksb = 0; ksb < NUM_K_SB; ++ksb) {
                    const uint32_t c = ksb * 4u;

                    // 1A: sub_exp on prev row-pair
                    if (qsb > 0u) {
                        reconfig_data_format_srca(cb_qk);
                        sub_bcast_cols_init_short_custom(cb_qk, cb_m_new, 4u);
                        tile_regs_acquire();
                        sub_tiles_bcast_cols_custom(cb_qk, cb_m_new, prev_r * SK_T + c, prev_r, 0u, 4u);
                        sub_tiles_bcast_cols_custom(cb_qk, cb_m_new, (prev_r + 1u) * SK_T + c, prev_r + 1u, 4u, 4u);
                        tile_regs_commit();

                        tile_regs_wait();
                        PACK((llk_pack_relu_config(ReluConfig::zero())));
                        for (uint32_t d = 0; d < 8u; ++d) {
                            exp_packthread_tile<(EXP_APRX == 1u), false, InputClamping::None, 32>(d, VectorMode::None);
                        }
                        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                        pack_tile<true>(0u, cb_qk, prev_r * SK_T + c);
                        pack_tile<true>(4u, cb_qk, (prev_r + 1u) * SK_T + c);
                        PACK((llk_pack_relu_config(ReluConfig::none())));
                        tile_regs_release();

                        reconfig_data_format_srca(cb_k);
                        h3_mm_reinit_short<QK_FID>(cb_q_s, cb_k, true /*transpose*/, 4u /*ct*/, 2u /*rt*/, DHT /*kt*/);
                    }

                    // 1B: Q_s@K^T on cur row-pair (overlaps TRISC2 exp above!)
                    tile_regs_acquire();
                    for (uint32_t d = 0; d < DHT; ++d) {
                        h3_mm_block<QK_FID>(cb_q_s, cb_k, r * DHT + d, d * SK_T + c, 0u, true, 4u, 2u, DHT);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0u, cb_qk, r * SK_T + c);
                    pack_tile<true>(4u, cb_qk, (r + 1u) * SK_T + c);
                    if (ov_first && ksb == HALF_K_SB) {
                        PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::UNPACK_MATH_DONE)));
                    }
                    tile_regs_release();
                }

                // 1C: Exact tail mask on cur row-pair
                reconfig_data_format_srca(cb_qk);
                if (need_mask) {
                    h3_cfg_pack_w(cb_qk, 1u);
                    copy_tile_init(cb_mask);
                    PACK((llk_pack_reconfig_l1_acc(1)));
                    for (uint32_t c = 0; c < SK_T; ++c) {
                        const uint32_t kt = k_start + c;
                        uint32_t midx = 99u;
                        if (has_v_part && kt == k_v_tiles - 1u) midx = 0u;
                        else if (has_j_part && kt == total_k_tiles - 1u) midx = 1u;
                        else if (kt >= total_k_tiles) midx = 2u;
                        if (midx != 99u) {
                            tile_regs_acquire();
                            copy_tile(cb_mask, midx, 0u);
                            tile_regs_commit();
                            tile_regs_wait();
                            pack_tile<true>(0u, cb_qk, r * SK_T + c);
                            pack_tile<true>(0u, cb_qk, (r + 1u) * SK_T + c);
                            tile_regs_release();
                        }
                    }
                    PACK((llk_pack_reconfig_l1_acc(0)));
                }

                PACK((t6_semaphore_post<p_stall::STALL_PACK>(semaphore::FPU_SFPU)));

                // 1D: Fused row-max for cur row-pair (2 rows -> cb_m_new)
                h3_cfg_pack_w(cb_m_new, 1u);
                tile_regs_acquire();
                if (!is_first) {
                    h3_reduce_copy_init(cb_m_old);
                    copy_tile(cb_m_old, r, 0u);
                    copy_tile(cb_m_old, r + 1u, 1u);
                }
                reduce_block_max_row_init_runtime(cb_m_new, SK_T, true /*respect_trigger*/);
                reduce_block_max_row_runtime(cb_qk, cb_scale, r * SK_T, 0u, true, ov_first);
                reduce_block_max_row_runtime(cb_qk, cb_scale, (r + 1u) * SK_T, 1u, true, ov_first);
                reduce_block_max_row_uninit_runtime(cb_qk, true, ov_first);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0u, cb_m_new);
                pack_tile(1u, cb_m_new);
                tile_regs_release();
                cb_push_back(cb_m_new, 2u);
                cb_wait_front(cb_m_new, r + 2u);
            }

            cb_pop_front(cb_k, K_TILES);

            // =================================================================
            // PHASE 2A: Drain sub_exp(last_r) overlapped with P@V (in PV_FID)
            // =================================================================
            cb_wait_front(cb_v, V_TILES);
            cb_reserve_back(cb_o_cur, O_TILES);
            cb_reserve_back(cb_l_cur, SQ_T);

            h3_pack_unpack_barrier();

            {
                const uint32_t last_r = (NUM_Q_SB - 1u) * 2u;
                reconfig_data_format_srca(cb_v);
                h3_mm_init_short<PV_FID>(cb_qk, cb_v, false /*transpose*/, DHT /*ct=4*/, 2u /*rt=2*/, SK_T /*kt*/);
                h3_cfg_pack_w(cb_qk, 4u);

                for (uint32_t ksb = 0; ksb < NUM_K_SB; ++ksb) {
                    const uint32_t c = ksb * 4u;

                    // 2A-1: sub_exp on last row-pair
                    reconfig_data_format_srca(cb_qk);
                    sub_bcast_cols_init_short_custom(cb_qk, cb_m_new, 4u);
                    tile_regs_acquire();
                    sub_tiles_bcast_cols_custom(cb_qk, cb_m_new, last_r * SK_T + c, last_r, 0u, 4u);
                    sub_tiles_bcast_cols_custom(cb_qk, cb_m_new, (last_r + 1u) * SK_T + c, last_r + 1u, 4u, 4u);
                    tile_regs_commit();

                    tile_regs_wait();
                    PACK((llk_pack_relu_config(ReluConfig::zero())));
                    for (uint32_t d = 0; d < 8u; ++d) {
                        exp_packthread_tile<(EXP_APRX == 1u), false, InputClamping::None, 32>(d, VectorMode::None);
                    }
                    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                    pack_tile<true>(0u, cb_qk, last_r * SK_T + c);
                    pack_tile<true>(4u, cb_qk, (last_r + 1u) * SK_T + c);
                    PACK((llk_pack_relu_config(ReluConfig::none())));
                    tile_regs_release();

                    // 2A-2: Overlapped P@V
                    reconfig_data_format_srca(cb_v);
                    h3_mm_reinit_short<PV_FID>(cb_qk, cb_v, false /*transpose*/, DHT /*ct=4*/, 2u /*rt=2*/, SK_T /*kt*/);
                    if constexpr (DBL_P2A) {
                        constexpr uint32_t HALF_KSB = NUM_K_SB / 2u;
                        const uint32_t p_qsb = (ksb < HALF_KSB) ? 0u : 1u;
                        const uint32_t p_r   = p_qsb * 2u;
                        const uint32_t local_step = (ksb < HALF_KSB) ? ksb : (ksb - HALF_KSB);
                        const uint32_t kt_base = local_step * 8u;
                        if (local_step > 0u) PACK((llk_pack_reconfig_l1_acc(1)));
                        tile_regs_acquire();
                        for (uint32_t dc = 0; dc < 8u; ++dc) {
                            h3_mm_block<PV_FID>(cb_qk, cb_v, p_r * SK_T + kt_base + dc, (kt_base + dc) * DHT, 0u, false, DHT, 2u, SK_T);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile<true>(0u, cb_o_cur, p_r * DHT);
                        pack_tile<true>(4u, cb_o_cur, (p_r + 1u) * DHT);
                        if (local_step > 0u) PACK((llk_pack_reconfig_l1_acc(0)));
                        tile_regs_release();
                    } else {
                        if (ksb > 0u) PACK((llk_pack_reconfig_l1_acc(1)));
                        tile_regs_acquire();
                        for (uint32_t dc = 0; dc < 4u; ++dc) {
                            h3_mm_block<PV_FID>(cb_qk, cb_v, c + dc, (c + dc) * DHT, 0u, false, DHT, 2u, SK_T);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile<true>(0u, cb_o_cur, 0u);
                        pack_tile<true>(4u, cb_o_cur, DHT);
                        if (ksb > 0u) PACK((llk_pack_reconfig_l1_acc(0)));
                        tile_regs_release();
                    }
                }
            }
            cb_push_back(cb_qk, QK_TILES);
            cb_wait_front(cb_qk, QK_TILES);

            // =================================================================
            // PHASE 2B: Remaining P[qsb]@V + batched exact alpha = exp(m_old - m_new)
            // =================================================================
            if (!is_first) {
                cb_wait_front(cb_l_old, SQ_T);
                cb_wait_front(cb_o_old, O_TILES);
                cb_reserve_back(cb_alpha, SQ_T);
                exp_packthread_tile_init<false, 0x3F800000, InputClamping::ClampToNegative>();
                reconfig_data_format_srca(cb_m_old);
                sub_tiles_init(cb_m_old, cb_m_new);
                h3_cfg_pack_w(cb_alpha, 1u);
                tile_regs_acquire();
                for (uint32_t i = 0; i < ALPHA_B1; ++i) {
                    sub_tiles(cb_m_old, cb_m_new, i, i, i);
                }
                tile_regs_commit();
                tile_regs_wait();
                PACK((llk_pack_relu_config(ReluConfig::zero())));
                for (uint32_t i = 0; i < ALPHA_B1; ++i) {
                    exp_packthread_tile<false, false, InputClamping::ClampToNegative, 8>(i, VectorMode::C);
                }
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                for (uint32_t i = 0; i < ALPHA_B1; ++i) {
                    pack_tile(i, cb_alpha);
                }
                PACK((llk_pack_relu_config(ReluConfig::none())));
                tile_regs_release();
                cb_push_back(cb_alpha, ALPHA_B1);
            }

            reconfig_data_format_srca(cb_v);
            h3_cfg_pack_w(cb_o_cur, 4u);
            h3_mm_init_short<PV_FID>(cb_qk, cb_v, false /*transpose*/, DHT /*ct=4*/, 2u /*rt=2*/, SK_T /*kt*/);
            for (uint32_t qsb = P_START_Q; qsb < NUM_Q_SB; ++qsb) {
                const uint32_t r = qsb * 2u;
                if constexpr (SQ_T == 16u) {
                    if (!is_first && qsb == P_START_Q + 1u) {
                        reconfig_data_format_srca(cb_m_old);
                        sub_tiles_init(cb_m_old, cb_m_new);
                        h3_cfg_pack_w(cb_alpha, 1u);
                        tile_regs_acquire();
                        for (uint32_t i = 0; i < 8u; ++i) {
                            sub_tiles(cb_m_old, cb_m_new, 8u + i, 8u + i, i);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        PACK((llk_pack_relu_config(ReluConfig::zero())));
                        for (uint32_t i = 0; i < 8u; ++i) {
                            exp_packthread_tile<false, false, InputClamping::ClampToNegative, 8>(i, VectorMode::C);
                        }
                        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                        for (uint32_t i = 0; i < 8u; ++i) {
                            pack_tile(i, cb_alpha);
                        }
                        PACK((llk_pack_relu_config(ReluConfig::none())));
                        tile_regs_release();
                        cb_push_back(cb_alpha, 8u);

                        reconfig_data_format_srca(cb_v);
                        h3_cfg_pack_w(cb_o_cur, 4u);
                        h3_mm_reinit_short<PV_FID>(cb_qk, cb_v, false /*transpose*/, DHT /*ct=4*/, 2u /*rt=2*/, SK_T /*kt*/);
                    }
                }
                tile_regs_acquire();
                for (uint32_t kt = 0; kt < SK_T; ++kt) {
                    h3_mm_block<PV_FID>(cb_qk, cb_v, r * SK_T + kt, kt * DHT, 0u, false, DHT, 2u, SK_T);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0u, cb_o_cur, r * DHT);
                pack_tile<true>(4u, cb_o_cur, (r + 1u) * DHT);
                tile_regs_release();
            }
            cb_pop_front(cb_v, V_TILES);

            // =================================================================
            // PHASE 2C: Row-sum via FPU matmul: l_cur = P @ ONES (matching PV_FID!)
            // =================================================================
            reconfig_data_format_srca(cb_scale);
            h3_cfg_pack_w(cb_l_cur, 1u);
            h3_mm_init_short<PV_FID>(cb_qk, cb_scale, false /*transpose*/, 1u /*ct*/, L_RT /*rt*/, SK_T /*kt*/);
            for (uint32_t r0 = 0; r0 < SQ_T; r0 += L_RT) {
                tile_regs_acquire();
                for (uint32_t kt = 0; kt < SK_T; ++kt) {
                    h3_mm_block<PV_FID>(cb_qk, cb_scale, r0 * SK_T + kt, 0u, 0u, false, 1u, L_RT, SK_T);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t dr = 0; dr < L_RT; ++dr) {
                    pack_tile<true>(dr, cb_l_cur, r0 + dr);
                }
                tile_regs_release();
            }
            cb_pop_front(cb_qk, QK_TILES);

            // =================================================================
            // PHASE 2D: Batched SALAD L1-acc (!is_first): O_cur += O_old * alpha, l_cur += l_old * alpha!
            // =================================================================
            if (!is_first) {
                cb_wait_front(cb_alpha, SQ_T);
                mul_bcast_cols_init_short(cb_o_old, cb_alpha);
                PACK((llk_pack_reconfig_l1_acc(1)));
                h3_cfg_pack_w(cb_o_cur, 4u);
                for (uint32_t r = 0; r < SQ_T; r += 2u) {
                    tile_regs_acquire();
                    for (uint32_t dr = 0; dr < 2u; ++dr) {
                        for (uint32_t d = 0; d < DHT; ++d) {
                            mul_tiles_bcast_cols(cb_o_old, cb_alpha, (r + dr) * DHT + d, r + dr, dr * DHT + d);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0u, cb_o_cur, r * DHT);
                    pack_tile<true>(4u, cb_o_cur, (r + 1u) * DHT);
                    tile_regs_release();
                }

                h3_cfg_pack_w(cb_l_cur, 1u);
                for (uint32_t r0 = 0; r0 < SQ_T; r0 += L_RT) {
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < L_RT; ++i) {
                        mul_tiles_bcast_cols(cb_l_old, cb_alpha, r0 + i, r0 + i, i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < L_RT; ++i) {
                        pack_tile<true>(i, cb_l_cur, r0 + i);
                    }
                    tile_regs_release();
                }
                PACK((llk_pack_reconfig_l1_acc(0)));

                cb_pop_front(cb_m_old, SQ_T);
                cb_pop_front(cb_l_old, SQ_T);
                cb_pop_front(cb_o_old, O_TILES);
                cb_pop_front(cb_alpha, SQ_T);
            }

            cb_push_back(cb_o_cur, O_TILES);
            cb_push_back(cb_l_cur, SQ_T);

            uint32_t tmp;
            tmp = cb_m_old; cb_m_old = cb_m_new; cb_m_new = tmp;
            tmp = cb_l_old; cb_l_old = cb_l_cur; cb_l_cur = tmp;
            tmp = cb_o_old; cb_o_old = cb_o_cur; cb_o_cur = tmp;
        }

        // =====================================================================
        // Final Normalization: inv_l = recip(l_old), cb_out = O_old * inv_l
        // =====================================================================
        cb_pop_front(cb_q_s, Q_TILES);
        cb_pop_front(cb_m_old, SQ_T);
        cb_wait_front(cb_l_old, SQ_T);
        cb_reserve_back(cb_alpha, SQ_T);
        reconfig_data_format_srca(cb_l_old);
        h3_cfg_pack_w(cb_alpha, 1u);
        copy_tile_init(cb_l_old);
        recip_tile_init();
        for (uint32_t r0 = 0; r0 < SQ_T; r0 += L_RT) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < L_RT; ++i) {
                copy_tile(cb_l_old, r0 + i, i);
                recip_tile(i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < L_RT; ++i) {
                pack_tile(i, cb_alpha);
            }
            tile_regs_release();
        }
        cb_pop_front(cb_l_old, SQ_T);
        cb_push_back(cb_alpha, SQ_T);

        cb_wait_front(cb_alpha, SQ_T);
        cb_wait_front(cb_o_old, O_TILES);
        if constexpr (OUT_BF8) { pack_reconfig_data_format(cb_out); }
        h3_cfg_pack_w(cb_out, 1u);
        mul_bcast_cols_init_short(cb_o_old, cb_alpha);
        for (uint32_t r = 0; r < SQ_T; r += 2u) {
            cb_reserve_back(cb_out, 2u * DHT);
            tile_regs_acquire();
            for (uint32_t dr = 0; dr < 2u; ++dr) {
                for (uint32_t d = 0; d < DHT; ++d) {
                    mul_tiles_bcast_cols(cb_o_old, cb_alpha, (r + dr) * DHT + d, r + dr, dr * DHT + d);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 8u; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            cb_push_back(cb_out, 2u * DHT);
        }
        cb_pop_front(cb_o_old, O_TILES);
        cb_pop_front(cb_alpha, SQ_T);
        if constexpr (OUT_BF8) { pack_reconfig_data_format(cb_qk); }
    }
}
