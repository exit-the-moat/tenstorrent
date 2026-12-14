#pragma once
// Auto-wrapped 100% exact B=1 emmv stage header (from emmv_bf_dm.cpp, emmv_bf_compute.cpp)
// Preserves all SFPU/LLK/NoC math verbatim; isolated in namespace stage_emmv.

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#endif

#if defined(COMPILE_FOR_TRISC)

#endif

#ifndef EMMV_DM_CTA_BASE
#define EMMV_DM_CTA_BASE 0
#endif
#ifndef EMMV_CP_CTA_BASE
#define EMMV_CP_CTA_BASE 0
#endif

namespace stage_emmv {

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
// SPDX-License-Identifier: Apache-2.0
// emmv_bf_dm.cpp: Single-Copy Native BF4/BF8 ExpertMMV v5 (with optional -DEMMV_TP4_V2=1).
//
// EMMV_TP4_V2=1 optimizations (opt-in via Q4_EMMV_TP4_V2=1):
//   1. 3-rect NOC_0 A_MCAST from 2 leaders (is_a_ldr=1,2) instead of 10 row leaders redundantly reading A.
//      When M_ROWS == 1, uses row-0-only 128 B/tile A_MCAST (8 KB total vs 69.6/131 KB) + backwards in-place unpack.
//   2. 2-rect NOC_1 row multicast in P2_MID (spread10 West [1,2] + East [7..9/10]) replacing 5-6 serial unicasts.
//   3. Next-job 4-page prefetch in P1_GU (double-buffered 2x32 cb_w1 across all bursts & job boundaries)
//      paired with pipelined BU_U=4 streaming in P2_WDN.
//
// CTAs: [ROLE, M_ROWS, KK, EP_N, WTB_DN, PT_DN, HAS_SH, A_BF8, NC_P1, A_FOL, MID_BF8, WT_FMT]
//       + TensorAccessorArgs(A, w_gu, w_dn, ids, wt, cxy, mid_w, sh, out)
// Common RTAs (baseline 0..31): [a_addr..out_addr, ids_bytes, p1_x0, p1_y0, ldr0_x..ldr9_y]
// Common RTAs (EMMV_TP4_V2 32..51):
//   [a_ldr0_x, a_ldr0_y, a_ldr1_x, a_ldr1_y, n_a_rects,
//    r0_x0, r0_y0, r0_x1, r0_y1, r0_n, r1_x0..r1_n, r2_x0..r2_n]
// Per-core RTA:
//   baseline:    [me, is_p2, ht, is_a_ldr, a_x0, a_y0, a_x1, a_y1, is_m_ldr, m_lx, m_ly, m_fol, f0_x..f5_x]
//   EMMV_TP4_V2: [me, is_p2, ht, is_a_ldr, a_x0, a_y0, a_x1, a_y1, is_m_ldr, m_lx, m_ly, m_fol,
//                 w_x0, w_x1, w_n, e_x0, e_x1, e_n]


#ifdef EMMV_ZONES
#define EZ(n) DeviceZoneScopedN(n)
#else
#define EZ(n)
#endif

constexpr uint32_t cb_a    = 0;
constexpr uint32_t cb_w1   = 1;
constexpr uint32_t cb_w2   = 2;
constexpr uint32_t cb_wm1  = 3;
constexpr uint32_t cb_mid1 = 5;
constexpr uint32_t cb_mid2 = 6;
constexpr uint32_t cb_sh   = 7;
constexpr uint32_t cb_ctl  = 8;
constexpr uint32_t cb_meta = 9;
constexpr uint32_t cb_wt_t = 11;
constexpr uint32_t cb_out  = 16;

constexpr uint32_t SEM_RDY     = 0;
constexpr uint32_t SEM_A_VAL   = 1;
constexpr uint32_t SEM_P1_DONE = 2;
constexpr uint32_t SEM_MID_V0  = 3;
constexpr uint32_t SEM_MID_V1  = 4;
constexpr uint32_t SEM_MID_C0  = 5;
constexpr uint32_t SEM_MID_C1  = 6;
constexpr uint32_t SEM_P2_GO   = 7;

FORCE_INLINE void run_dm(uint32_t rta_base, uint32_t crta_base) {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(EMMV_DM_CTA_BASE + (0));  // 0=NCRISC(NOC_0), 1=BRISC(NOC_1)
    constexpr uint32_t M_ROWS  = get_compile_time_arg_val(EMMV_DM_CTA_BASE + (1));  // 1..32
    constexpr uint32_t KK      = get_compile_time_arg_val(EMMV_DM_CTA_BASE + (2));  // 8 or 9
    constexpr uint32_t EP_N    = get_compile_time_arg_val(EMMV_DM_CTA_BASE + (3));  // 1, 2, or 4 (power of 2)
    constexpr uint32_t WTB_DN  = get_compile_time_arg_val(EMMV_DM_CTA_BASE + (4));  // 1088 (bf8) or 576 (bf4)
    constexpr uint32_t PT_DN   = get_compile_time_arg_val(EMMV_DM_CTA_BASE + (5));  // 4 (bf8) or 8 (bf4)
    constexpr uint32_t HAS_SH  = get_compile_time_arg_val(EMMV_DM_CTA_BASE + (6));  // 0 or 1
    constexpr uint32_t A_BF8   = get_compile_time_arg_val(EMMV_DM_CTA_BASE + (7));  // 0 (bf16) or 1 (bf8)
    constexpr uint32_t NC_P1   = get_compile_time_arg_val(EMMV_DM_CTA_BASE + (8));  // 110
    constexpr uint32_t A_FOL   = get_compile_time_arg_val(EMMV_DM_CTA_BASE + (9));
    constexpr uint32_t MID_BF8 = get_compile_time_arg_val(EMMV_DM_CTA_BASE + (10)); // 1 (bf8 1088B) or 0 (bf16 2048B)
    constexpr uint32_t WT_FMT  = get_compile_time_arg_val(EMMV_DM_CTA_BASE + (11)); // 0=u16 RM, 1=f32 TILE, 2=bf16 TILE

#ifndef EMMV_NP_GU
#define EMMV_NP_GU 16u
#endif
#ifndef EMMV_IT_DN
#define EMMV_IT_DN 16u
#endif
#ifndef EMMV_BU_U
#define EMMV_BU_U 1u
#endif
    constexpr uint32_t KT_GU   = 64u;
    constexpr uint32_t NP_GU   = EMMV_NP_GU;
    constexpr uint32_t NP_SH   = (NP_GU == 4u) ? 2u : ((NP_GU == 8u) ? 3u : 4u);
    constexpr uint32_t NP_MSK  = NP_GU - 1u;
    constexpr uint32_t PG_GU   = 16u;
    constexpr uint32_t PGB_GU  = 8u * 576u;    // 4608 B
    constexpr uint32_t IT_DN   = EMMV_IT_DN;
    constexpr uint32_t HT_DN   = 64u;
    constexpr uint32_t PG_DN   = IT_DN / PT_DN;
    constexpr uint32_t PGB_DN  = PT_DN * WTB_DN;
    constexpr uint32_t TB_A    = A_BF8 ? 1088u : 2048u;
    constexpr uint32_t TB_MID  = MID_BF8 ? 1088u : 2048u;
    constexpr uint32_t TB_BF16 = 2048u;
    constexpr uint32_t E_TOT   = (KK > 8u) ? 257u : 256u;
    constexpr uint32_t E_ARR   = 258u;
    constexpr uint32_t EP_MASK = EP_N - 1u;
#ifdef K4_REP2
    constexpr uint32_t EP_SH   = 0u;
#else
    constexpr uint32_t EP_SH   = (EP_N == 4u) ? 2u : ((EP_N == 2u) ? 1u : 0u);
#endif
    constexpr uint32_t NWT_F32 = (M_ROWS * KK + 31u) >> 5;

    constexpr auto a_a   = TensorAccessorArgs<EMMV_DM_CTA_BASE + 12>();
    constexpr auto wgu_a = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    constexpr auto wdn_a = TensorAccessorArgs<wgu_a.next_compile_time_args_offset()>();
    constexpr auto ids_a = TensorAccessorArgs<wdn_a.next_compile_time_args_offset()>();
    constexpr auto wt_a  = TensorAccessorArgs<ids_a.next_compile_time_args_offset()>();
    constexpr auto cxy_a = TensorAccessorArgs<wt_a.next_compile_time_args_offset()>();
    constexpr auto mid_a = TensorAccessorArgs<cxy_a.next_compile_time_args_offset()>();
    constexpr auto sh_a  = TensorAccessorArgs<mid_a.next_compile_time_args_offset()>();
    constexpr auto out_a = TensorAccessorArgs<sh_a.next_compile_time_args_offset()>();

    const uint32_t a_addr    = get_common_arg_val<uint32_t>(crta_base + (0));
    const uint32_t wgu_addr  = get_common_arg_val<uint32_t>(crta_base + (1));
    const uint32_t wdn_addr  = get_common_arg_val<uint32_t>(crta_base + (2));
    const uint32_t ids_addr  = get_common_arg_val<uint32_t>(crta_base + (3));
    const uint32_t wt_addr   = get_common_arg_val<uint32_t>(crta_base + (4));
    const uint32_t cxy_addr  = get_common_arg_val<uint32_t>(crta_base + (5));
    const uint32_t mid_addr  = get_common_arg_val<uint32_t>(crta_base + (6));
    const uint32_t sh_addr   = get_common_arg_val<uint32_t>(crta_base + (7));
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(crta_base + (8));
    const uint32_t ids_bytes = get_common_arg_val<uint32_t>(crta_base + (9));
    const uint32_t p1_x0     = get_common_arg_val<uint32_t>(crta_base + (10));
    const uint32_t p1_y0     = get_common_arg_val<uint32_t>(crta_base + (11));

    const uint32_t me       = get_arg_val<uint32_t>(rta_base + (0));
    const uint32_t is_p2    = get_arg_val<uint32_t>(rta_base + (1));
    const uint32_t ht       = get_arg_val<uint32_t>(rta_base + (2));
    const uint32_t is_a_ldr = get_arg_val<uint32_t>(rta_base + (3));
    const uint32_t a_x0     = get_arg_val<uint32_t>(rta_base + (4));
    const uint32_t a_y0     = get_arg_val<uint32_t>(rta_base + (5));
    const uint32_t a_x1     = get_arg_val<uint32_t>(rta_base + (6));
    const uint32_t a_y1     = get_arg_val<uint32_t>(rta_base + (7));
    const uint32_t is_m_ldr = get_arg_val<uint32_t>(rta_base + (8));
    const uint32_t m_lx     = get_arg_val<uint32_t>(rta_base + (9));
    const uint32_t m_ly     = get_arg_val<uint32_t>(rta_base + (10));
    const uint32_t m_fol    = get_arg_val<uint32_t>(rta_base + (11));

    // L1 scratch layout inside cb_meta (24576 B total):
    //   ROLE 0 owns [0 .. 19391]
    //   ROLE 1 owns [20480 .. 22751] (+22720..22751: two 16-B mcast semaphore source slots)
    const uint32_t meta_base = get_write_ptr(cb_meta);
    uint16_t* ue_arr  = reinterpret_cast<uint16_t*>(meta_base + (ROLE == 0 ? 1856u : 21632u));
    uint16_t* e2u_arr = reinterpret_cast<uint16_t*>(meta_base + (ROLE == 0 ? 2400u : 22176u));
    const uint32_t cxy_l1 = meta_base + (ROLE == 0 ? 0u : 20480u);
    const uint32_t ids_l1 = meta_base + (ROLE == 0 ? 512u : 20992u);
    const uint32_t wt_l1  = meta_base + 1152u;

    uint32_t U = 0;
    {
        EZ("META");
        const auto idsT = TensorAccessor(ids_a, ids_addr, ids_bytes);
        noc_async_read(idsT.get_noc_addr(0), ids_l1, ids_bytes);
        if constexpr (EP_N > 1) {
            const auto cxyT = TensorAccessor(cxy_a, cxy_addr, 512);
            noc_async_read(cxyT.get_noc_addr(0), cxy_l1, 512);
        }
        uint32_t wt_tile_l1 = 0u;
        if constexpr (ROLE == 0) {
            if constexpr (WT_FMT == 0) {
                const auto wtT = TensorAccessor(wt_a, wt_addr, ids_bytes);
                noc_async_read(wtT.get_noc_addr(0), wt_l1, ids_bytes);
            } else if constexpr (WT_FMT == 1) {
                wt_tile_l1 = get_write_ptr(cb_wt_t);
                const auto wtT = TensorAccessor(wt_a, wt_addr, 4096u);
                for (uint32_t wti = 0; wti < NWT_F32; wti++) {
                    noc_async_read(wtT.get_noc_addr(wti), wt_tile_l1 + wti * 4096u, 4096u);
                }
            } else {
                wt_tile_l1 = get_write_ptr(cb_wt_t);
                const auto wtT = TensorAccessor(wt_a, wt_addr, 2048u);
                noc_async_read(wtT.get_noc_addr(0), wt_tile_l1, 2048u);
            }
        }
        uint32_t* e2u32 = reinterpret_cast<uint32_t*>(e2u_arr);
        for (uint32_t i = 0; i < E_ARR / 2u; i++) e2u32[i] = 0xFFFFFFFFu;

        noc_async_read_barrier();
        asm volatile("fence" ::: "memory");

        const uint32_t my_card = (EP_N > 1) ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cxy_l1)[127] : 0u;
        const volatile tt_l1_ptr uint16_t* ids_p = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(ids_l1);
        const volatile tt_l1_ptr uint16_t* wt_p  = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(wt_l1);
        uint16_t* uw_init = reinterpret_cast<uint16_t*>(meta_base + 2944u);

#ifdef K4_REP2
        constexpr uint8_t K4_PAIRS[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
        constexpr uint8_t K4_REM[4] = {0, 5, 1, 4};
        const volatile tt_l1_ptr uint8_t* slot_lut = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(cxy_l1);

        uint32_t act_mask[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        for (uint32_t s = 0; s < M_ROWS * KK; s++) {
            const uint32_t e = ids_p[s];
            if (e < 256u) {
                act_mask[e >> 5] |= (1u << (e & 31u));
            }
        }

        uint16_t p_cnt[6] = {0u, 0u, 0u, 0u, 0u, 0u};
        {
            uint32_t p6 = 0u;
            for (uint32_t w = 0; w < 8u; w++) {
                const uint32_t m = act_mask[w];
                const uint32_t base_e = w << 5;
                for (uint32_t b = 0; b < 32u; b++) {
                    const uint32_t e = base_e + b;
                    const uint32_t p = (e < 252u) ? p6 : static_cast<uint32_t>(K4_REM[e - 252u]);
                    if ((m >> b) & 1u) {
                        p_cnt[p]++;
                    }
                    p6 = (p6 == 5u) ? 0u : (p6 + 1u);
                }
            }
        }

        uint16_t flow[4][4] = {{0}};
        uint16_t load[4] = {0u, 0u, 0u, 0u};
        for (uint32_t p = 0; p < 6u; p++) {
            const uint32_t a = K4_PAIRS[p][0];
            const uint32_t bc = K4_PAIRS[p][1];
            for (uint32_t c = 0; c < p_cnt[p]; c++) {
                if (load[a] <= load[bc]) {
                    flow[a][bc]++;
                    load[a]++;
                } else {
                    flow[bc][a]++;
                    load[bc]++;
                }
            }
        }

        while (true) {
            uint32_t max_l = load[0];
            uint32_t min_l = load[0];
            for (uint32_t c = 1; c < 4u; c++) {
                if (load[c] > max_l) max_l = load[c];
                if (load[c] < min_l) min_l = load[c];
            }
            if (max_l < min_l + 2u) break;
            bool moved = false;
            for (uint32_t tgt_l = min_l; tgt_l + 1u < max_l && !moved; tgt_l++) {
                for (uint32_t hi = 0; hi < 4u && !moved; hi++) {
                    if (load[hi] != max_l) continue;
                    for (uint32_t lo = 0; lo < 4u && !moved; lo++) {
                        if (load[lo] != tgt_l) continue;
                        if (flow[hi][lo] > 0u) {
                            flow[hi][lo]--;
                            flow[lo][hi]++;
                            load[hi]--;
                            load[lo]++;
                            moved = true;
                        } else {
                            for (uint32_t m1 = 0; m1 < 4u && !moved; m1++) {
                                if (m1 == hi || m1 == lo || flow[hi][m1] == 0u) continue;
                                if (flow[m1][lo] > 0u) {
                                    flow[hi][m1]--;
                                    flow[m1][hi]++;
                                    flow[m1][lo]--;
                                    flow[lo][m1]++;
                                    load[hi]--;
                                    load[lo]++;
                                    moved = true;
                                } else {
                                    for (uint32_t m2 = 0; m2 < 4u && !moved; m2++) {
                                        if (m2 == hi || m2 == lo || m2 == m1 || flow[m1][m2] == 0u) continue;
                                        if (flow[m2][lo] > 0u) {
                                            flow[hi][m1]--;
                                            flow[m1][hi]++;
                                            flow[m1][m2]--;
                                            flow[m2][m1]++;
                                            flow[m2][lo]--;
                                            flow[lo][m2]++;
                                            load[hi]--;
                                            load[lo]++;
                                            moved = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (!moved) break;
        }

        uint16_t seen_p[6] = {0u, 0u, 0u, 0u, 0u, 0u};
        {
            uint32_t p6 = 0u;
            for (uint32_t w = 0; w < 8u; w++) {
                const uint32_t m = act_mask[w];
                const uint32_t base_e = w << 5;
                for (uint32_t b = 0; b < 32u; b++) {
                    const uint32_t e = base_e + b;
                    const uint32_t p = (e < 252u) ? p6 : static_cast<uint32_t>(K4_REM[e - 252u]);
                    if ((m >> b) & 1u) {
                        const uint32_t a = K4_PAIRS[p][0];
                        const uint32_t bc = K4_PAIRS[p][1];
                        const uint32_t sp = seen_p[p]++;
                        const uint32_t owner = (sp < flow[a][bc]) ? a : bc;
                        if (owner == my_card) {
                            const uint32_t slot = static_cast<uint32_t>(slot_lut[e]);
                            const uint32_t u = U++;
                            e2u_arr[e] = static_cast<uint16_t>(u);
                            ue_arr[u]  = static_cast<uint16_t>(slot);
                            if constexpr (ROLE == 0) {
                                uint32_t* zp = reinterpret_cast<uint32_t*>(uw_init + u * 32u);
                                for (uint32_t i = 0; i < 16u; i++) zp[i] = 0u;
                            }
                        }
                    }
                    p6 = (p6 == 5u) ? 0u : (p6 + 1u);
                }
            }
        }

        if constexpr (ROLE == 0) {
            for (uint32_t t = 0; t < M_ROWS; t++) {
                const uint32_t rb = t * KK;
                for (uint32_t k = 0; k < KK; k++) {
                    const uint32_t s = rb + k;
                    const uint32_t e = ids_p[s];
                    if (e >= 256u) continue;
                    const uint32_t u = e2u_arr[e];
                    if (u == 0xFFFFu) continue;
                    uint16_t w_bf16 = 0u;
                    if constexpr (WT_FMT == 0) {
                        w_bf16 = wt_p[s];
                    } else if constexpr (WT_FMT == 1) {
                        const uint32_t sr = s & 31u;
                        const uint32_t woff = (s >> 5) * 4096u + ((sr >> 4) << 11) + ((sr & 15u) << 6);
                        const uint32_t bits = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(wt_tile_l1 + woff);
                        w_bf16 = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
                    } else {
                        w_bf16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(wt_tile_l1)[k];
                    }
                    uw_init[u * 32u + t] = w_bf16;
                }
            }
        }
#else
        for (uint32_t t = 0; t < M_ROWS; t++) {
            const uint32_t rb = t * KK;
            for (uint32_t k = 0; k < KK; k++) {
                const uint32_t s = rb + k;
                const uint32_t e = ids_p[s];
                if (e >= E_TOT) continue;
                if constexpr (EP_N > 1) {
                    if ((e & EP_MASK) != my_card) continue;
                }
                uint32_t u = e2u_arr[e];
                if (u == 0xFFFFu) {
                    u = U++;
                    e2u_arr[e] = static_cast<uint16_t>(u);
                    ue_arr[u]  = static_cast<uint16_t>(e);
                    if constexpr (ROLE == 0) {
                        uint32_t* zp = reinterpret_cast<uint32_t*>(uw_init + u * 32u);
                        for (uint32_t i = 0; i < 16u; i++) zp[i] = 0u;
                    }
                }
                if constexpr (ROLE == 0) {
                    uint16_t w_bf16 = 0u;
                    if constexpr (WT_FMT == 0) {
                        w_bf16 = wt_p[s];
                    } else if constexpr (WT_FMT == 1) {
                        const uint32_t sr = s & 31u;
                        const uint32_t woff = (s >> 5) * 4096u + ((sr >> 4) << 11) + ((sr & 15u) << 6);
                        const uint32_t bits = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(wt_tile_l1 + woff);
                        w_bf16 = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
                    } else {
                        w_bf16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(wt_tile_l1)[k];
                    }
                    uw_init[u * 32u + t] = w_bf16;
                }
            }
        }
#endif
    }
    uint16_t* uw_arr = reinterpret_cast<uint16_t*>(meta_base + 2944u);

    const uint32_t njobs_tot = U * NP_GU;
    const uint32_t per = njobs_tot / NC_P1;
    const uint32_t rem = njobs_tot - per * NC_P1;
    const uint32_t nj_p1 = per + (me < rem ? 1u : 0u);
    const uint32_t j0_p1 = me * per + (me < rem ? me : rem);

    if constexpr (ROLE == 0) {
        CircularBuffer cctl(cb_ctl);
        cctl.reserve_back(1);
        volatile tt_l1_ptr uint32_t* cp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cctl.get_write_ptr());
        cp[0] = (nj_p1 & 0xFFFu) | ((U & 0xFFFu) << 12) | ((is_p2 & 1u) << 24);
        asm volatile("fence" ::: "memory");
        cctl.push_back(1);

        const uint32_t sem_rdy_l1  = get_semaphore(SEM_RDY);
        const uint32_t sem_aval_l1 = get_semaphore(SEM_A_VAL);
        const uint32_t sem_p1_l1   = get_semaphore(SEM_P1_DONE);
        const uint32_t sem_p2go_l1 = get_semaphore(SEM_P2_GO);
        volatile tt_l1_ptr uint32_t* rdy_ptr  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rdy_l1);
        volatile tt_l1_ptr uint32_t* aval_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_aval_l1);
        volatile tt_l1_ptr uint32_t* p1_ptr   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_p1_l1);
        volatile tt_l1_ptr uint32_t* val_src  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_base + 1792u);

        const auto wguT = TensorAccessor(wgu_a, wgu_addr, PGB_GU);
        CircularBuffer cw1(cb_w1), cwm(cb_wm1);

#ifdef EMMV_TP4_V2
        if (U > 0) {
            EZ("A_MCAST");
            CircularBuffer ca(cb_a);
            ca.reserve_back(KT_GU);
            const uint32_t a_l1 = ca.get_write_ptr();
            const uint32_t a_ldr0_x = get_common_arg_val<uint32_t>(crta_base + (32));
            const uint32_t a_ldr0_y = get_common_arg_val<uint32_t>(crta_base + (33));
            const uint32_t a_ldr1_x = get_common_arg_val<uint32_t>(crta_base + (34));
            const uint32_t a_ldr1_y = get_common_arg_val<uint32_t>(crta_base + (35));
            const uint32_t n_rects  = get_common_arg_val<uint32_t>(crta_base + (36));

            if (is_a_ldr > 0u) {
                const auto aT = TensorAccessor(a_a, a_addr, TB_A);
                const uint32_t kt0 = (is_a_ldr == 1u) ? 0u : 32u;
                if constexpr (M_ROWS == 1u) {
                    const uint32_t pk_off = (is_a_ldr == 1u) ? 0u : 4096u;
                    const uint32_t pk_base = a_l1 + pk_off;
                    for (uint32_t k = 0; k < 32u; k++) {
                        const uint64_t src = aT.get_noc_addr(kt0 + k);
                        const uint32_t d = pk_base + k * 128u;
                        if constexpr (A_BF8 == 0u) {
                            noc_async_read(src, d, 64u);
                            noc_async_read(src + 512u, d + 64u, 64u);
                        } else {
                            noc_async_read(src, d, 96u);
                            noc_async_read(src + 320u, d + 96u, 32u);
                        }
                    }
                    noc_async_read_barrier();
                    noc_semaphore_wait(rdy_ptr, NC_P1 - 2u);
                    noc_semaphore_set(rdy_ptr, 0);
                    for (uint32_t ri = 0; ri < n_rects; ri++) {
                        const uint32_t b = 37u + ri * 5u;
                        const uint32_t rx0 = get_common_arg_val<uint32_t>(crta_base + (b + 0u));
                        const uint32_t ry0 = get_common_arg_val<uint32_t>(crta_base + (b + 1u));
                        const uint32_t rx1 = get_common_arg_val<uint32_t>(crta_base + (b + 2u));
                        const uint32_t ry1 = get_common_arg_val<uint32_t>(crta_base + (b + 3u));
                        const uint32_t rn  = get_common_arg_val<uint32_t>(crta_base + (b + 4u));
                        const uint32_t nd  = (ri == 0u) ? (rn - 1u) : rn;
                        noc_async_write_multicast(pk_base, get_noc_multicast_addr(rx0, ry0, rx1, ry1, pk_base), 4096u, nd);
                    }
                } else {
                    const uint32_t half_off = kt0 * TB_A;
                    const uint32_t half_base = a_l1 + half_off;
                    for (uint32_t k = 0; k < 32u; k++) {
                        noc_async_read(aT.get_noc_addr(kt0 + k), half_base + k * TB_A, TB_A);
                    }
                    noc_async_read_barrier();
                    noc_semaphore_wait(rdy_ptr, NC_P1 - 2u);
                    noc_semaphore_set(rdy_ptr, 0);
                    for (uint32_t ri = 0; ri < n_rects; ri++) {
                        const uint32_t b = 37u + ri * 5u;
                        const uint32_t rx0 = get_common_arg_val<uint32_t>(crta_base + (b + 0u));
                        const uint32_t ry0 = get_common_arg_val<uint32_t>(crta_base + (b + 1u));
                        const uint32_t rx1 = get_common_arg_val<uint32_t>(crta_base + (b + 2u));
                        const uint32_t ry1 = get_common_arg_val<uint32_t>(crta_base + (b + 3u));
                        const uint32_t rn  = get_common_arg_val<uint32_t>(crta_base + (b + 4u));
                        const uint32_t nd  = (ri == 0u) ? (rn - 1u) : rn;
                        noc_async_write_multicast(half_base, get_noc_multicast_addr(rx0, ry0, rx1, ry1, half_base), 32u * TB_A, nd);
                    }
                }
                noc_async_write_barrier();
                if (is_a_ldr == 2u) {
                    noc_semaphore_inc(get_noc_addr(a_ldr0_x, a_ldr0_y, sem_aval_l1), 1u);
                    noc_semaphore_wait(aval_ptr, 1u);
                    noc_semaphore_set(aval_ptr, 0);
                } else {
                    noc_semaphore_wait(aval_ptr, 1u);
                    noc_semaphore_set(aval_ptr, 0);
                    *val_src = 1u;
                    asm volatile("fence" ::: "memory");
                    for (uint32_t ri = 0; ri < n_rects; ri++) {
                        const uint32_t b = 37u + ri * 5u;
                        const uint32_t rx0 = get_common_arg_val<uint32_t>(crta_base + (b + 0u));
                        const uint32_t ry0 = get_common_arg_val<uint32_t>(crta_base + (b + 1u));
                        const uint32_t rx1 = get_common_arg_val<uint32_t>(crta_base + (b + 2u));
                        const uint32_t ry1 = get_common_arg_val<uint32_t>(crta_base + (b + 3u));
                        const uint32_t rn  = get_common_arg_val<uint32_t>(crta_base + (b + 4u));
                        const uint32_t nd  = (ri == 0u) ? (rn - 1u) : rn;
                        noc_semaphore_set_multicast(meta_base + 1792u, get_noc_multicast_addr(rx0, ry0, rx1, ry1, sem_aval_l1), nd);
                    }
                    noc_async_write_barrier();
                }
            } else {
                noc_semaphore_inc(get_noc_addr(a_ldr0_x, a_ldr0_y, sem_rdy_l1), 1);
                noc_semaphore_inc(get_noc_addr(a_ldr1_x, a_ldr1_y, sem_rdy_l1), 1);
                if (nj_p1 > 0) {
                    const uint32_t u0 = j0_p1 >> NP_SH;
                    const uint32_t np0 = j0_p1 & NP_MSK;
                    const uint32_t e0 = ue_arr[u0] >> EP_SH;
                    const uint32_t pg_base0 = (e0 * NP_GU + np0) * PG_GU;
                    cw1.reserve_back(32);
                    const uint32_t dst0 = cw1.get_write_ptr();
                    noc_async_read(wguT.get_noc_addr(pg_base0),      dst0,               PGB_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base0 + 1u), dst0 + PGB_GU,      PGB_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base0 + 2u), dst0 + 2u * PGB_GU, PGB_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base0 + 3u), dst0 + 3u * PGB_GU, PGB_GU);
                }
                noc_semaphore_wait(aval_ptr, 1u);
                noc_semaphore_set(aval_ptr, 0);
            }

            if (nj_p1 > 0) {
                if constexpr (M_ROWS == 1u) {
                    invalidate_l1_cache();
                    for (int32_t kt = 63; kt >= 0; kt--) {
                        const uint32_t s_addr = a_l1 + static_cast<uint32_t>(kt) * 128u;
                        const uint32_t d_addr = a_l1 + static_cast<uint32_t>(kt) * TB_A;
                        const volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(s_addr);
                        if constexpr (A_BF8 == 0u) {
                            volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d_addr);
                            volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d_addr + 512u);
                            for (uint32_t w = 0; w < 16u; w++) d1[w] = s32[16u + w];
                            for (uint32_t w = 0; w < 16u; w++) d0[w] = s32[w];
                        } else {
                            volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d_addr);
                            volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d_addr + 320u);
                            for (uint32_t w = 0; w < 8u; w++) d1[w] = s32[24u + w];
                            for (uint32_t w = 0; w < 24u; w++) d0[w] = s32[w];
                        }
                    }
                    asm volatile("fence" ::: "memory");
                }
                ca.push_back(KT_GU);
            }
        }

        // Next-job 4-page prefetch in P1_GU (double-buffered 2x32 cb_w1 across all bursts & job boundaries)
        if (nj_p1 > 0) {
            EZ("P1_GU");
            const uint32_t total_bursts = nj_p1 * 4u;
            if (is_a_ldr > 0u) {
                const uint32_t u0 = j0_p1 >> NP_SH;
                const uint32_t np0 = j0_p1 & NP_MSK;
                const uint32_t e0 = ue_arr[u0] >> EP_SH;
                const uint32_t pg_base0 = (e0 * NP_GU + np0) * PG_GU;
                cw1.reserve_back(32);
                const uint32_t dst0 = cw1.get_write_ptr();
                noc_async_read(wguT.get_noc_addr(pg_base0),      dst0,               PGB_GU);
                noc_async_read(wguT.get_noc_addr(pg_base0 + 1u), dst0 + PGB_GU,      PGB_GU);
                noc_async_read(wguT.get_noc_addr(pg_base0 + 2u), dst0 + 2u * PGB_GU, PGB_GU);
                noc_async_read(wguT.get_noc_addr(pg_base0 + 3u), dst0 + 3u * PGB_GU, PGB_GU);
            }
            for (uint32_t b = 0; b < total_bursts; b++) {
                noc_async_read_barrier();
                cw1.push_back(32);

                const uint32_t nb = b + 1u;
                if (nb < total_bursts) {
                    const uint32_t nj = j0_p1 + (nb >> 2);
                    const uint32_t npg = (nb & 3u) * 4u;
                    const uint32_t nu = nj >> NP_SH;
                    const uint32_t nnp = nj & NP_MSK;
                    const uint32_t ne = ue_arr[nu] >> EP_SH;
                    const uint32_t pg_base_n = (ne * NP_GU + nnp) * PG_GU + npg;
                    cw1.reserve_back(32);
                    const uint32_t dst_n = cw1.get_write_ptr();
                    noc_async_read(wguT.get_noc_addr(pg_base_n),      dst_n,               PGB_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base_n + 1u), dst_n + PGB_GU,      PGB_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base_n + 2u), dst_n + 2u * PGB_GU, PGB_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base_n + 3u), dst_n + 3u * PGB_GU, PGB_GU);
                }

                if ((b & 3u) == 0u) {
                    const uint32_t u = (j0_p1 + (b >> 2)) >> NP_SH;
                    cwm.reserve_back(1);
                    volatile tt_l1_ptr uint16_t* tw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cwm.get_write_ptr());
                    const uint16_t* src_w = uw_arr + u * 32u;
                    for (uint32_t r = 0; r < 16u; r++) {
                        const uint16_t w0 = src_w[r];
                        const uint16_t w1 = src_w[r + 16u];
                        tw[r * 16u]        = w0;
                        tw[256u + r * 16u] = w0;
                        tw[512u + r * 16u] = w1;
                        tw[768u + r * 16u] = w1;
                    }
                    asm volatile("fence" ::: "memory");
                    cwm.push_back(1);
                }
            }
        }
#else
        if (U > 0) {
            EZ("A_MCAST");
            CircularBuffer ca(cb_a);
            ca.reserve_back(KT_GU);
            const uint32_t a_l1 = ca.get_write_ptr();
            if (is_a_ldr) {
                const auto aT = TensorAccessor(a_a, a_addr, TB_A);
                for (uint32_t kt = 0; kt < KT_GU; kt++) {
                    noc_async_read(aT.get_noc_addr(kt), a_l1 + kt * TB_A, TB_A);
                }
                noc_async_read_barrier();
                noc_semaphore_wait(rdy_ptr, A_FOL);
                noc_semaphore_set(rdy_ptr, 0);
                const uint64_t mc_a = get_noc_multicast_addr(a_x0, a_y0, a_x1, a_y1, a_l1);
                noc_async_write_multicast(a_l1, mc_a, KT_GU * TB_A, A_FOL);
                noc_async_write_barrier();
                *val_src = 1u;
                asm volatile("fence" ::: "memory");
                const uint64_t mc_v = get_noc_multicast_addr(a_x0, a_y0, a_x1, a_y1, sem_aval_l1);
                noc_semaphore_set_multicast(meta_base + 1792u, mc_v, A_FOL);
                noc_async_write_barrier();
            } else {
                noc_semaphore_inc(get_noc_addr(a_x0, a_y0, sem_rdy_l1), 1);
                if (nj_p1 > 0) {
                    const uint32_t u0 = j0_p1 >> NP_SH;
                    const uint32_t np0 = j0_p1 & NP_MSK;
                    const uint32_t e0 = ue_arr[u0] >> EP_SH;
                    const uint32_t pg_base0 = (e0 * NP_GU + np0) * PG_GU;
                    cw1.reserve_back(32);
                    const uint32_t dst0 = cw1.get_write_ptr();
                    noc_async_read(wguT.get_noc_addr(pg_base0),      dst0,               PGB_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base0 + 1u), dst0 + PGB_GU,      PGB_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base0 + 2u), dst0 + 2u * PGB_GU, PGB_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base0 + 3u), dst0 + 3u * PGB_GU, PGB_GU);
                }
                noc_semaphore_wait(aval_ptr, 1u);
                noc_semaphore_set(aval_ptr, 0);
            }
            if (nj_p1 > 0) {
                ca.push_back(KT_GU);
            }
        }

        if (nj_p1 > 0) {
            EZ("P1_GU");
            for (uint32_t j = j0_p1; j < j0_p1 + nj_p1; j++) {
                const uint32_t u  = j >> NP_SH;
                const uint32_t np = j & NP_MSK;
                const uint32_t e_loc = ue_arr[u] >> EP_SH;

                cwm.reserve_back(1);
                volatile tt_l1_ptr uint16_t* tw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cwm.get_write_ptr());
                const uint16_t* src_w = uw_arr + u * 32u;
                for (uint32_t r = 0; r < 16u; r++) {
                    const uint16_t w0 = src_w[r];
                    const uint16_t w1 = src_w[r + 16u];
                    tw[r * 16u]        = w0;
                    tw[256u + r * 16u] = w0;
                    tw[512u + r * 16u] = w1;
                    tw[768u + r * 16u] = w1;
                }
                asm volatile("fence" ::: "memory");
                cwm.push_back(1);

                const uint32_t pg_base = (e_loc * NP_GU + np) * PG_GU;
                uint32_t pg0 = 0u;
                if (j == j0_p1 && !is_a_ldr) {
                    noc_async_read_barrier();
                    cw1.push_back(32);
                    pg0 = 4u;
                }
                for (uint32_t pg = pg0; pg < PG_GU; pg += 4u) {
                    cw1.reserve_back(32);
                    const uint32_t dst = cw1.get_write_ptr();
                    noc_async_read(wguT.get_noc_addr(pg_base + pg),      dst,               PGB_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base + pg + 1u), dst + PGB_GU,      PGB_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base + pg + 2u), dst + 2u * PGB_GU, PGB_GU);
                    noc_async_read(wguT.get_noc_addr(pg_base + pg + 3u), dst + 3u * PGB_GU, PGB_GU);
                    noc_async_read_barrier();
                    cw1.push_back(32);
                }
            }
        }
#endif

        if (U > 0 && me == 0) {
            EZ("P1_BAR");
            noc_semaphore_wait(p1_ptr, NC_P1);
            noc_semaphore_set(p1_ptr, 0);
            for (uint32_t l = 0; l < 10u; l++) {
                const uint32_t lx = get_common_arg_val<uint32_t>(crta_base + (12u + 2u * l));
                const uint32_t ly = get_common_arg_val<uint32_t>(crta_base + (13u + 2u * l));
                noc_semaphore_inc(get_noc_addr(lx, ly, sem_p2go_l1), 1);
            }
            noc_async_atomic_barrier();
        }

        if (is_p2 && U > 0) {
            EZ("P2_WDN");
            const auto wdnT = TensorAccessor(wdn_a, wdn_addr, PGB_DN);
            CircularBuffer cw2(cb_w2);
            constexpr uint32_t BU_U  = EMMV_BU_U;
            constexpr uint32_t BU_IT = BU_U * IT_DN;
            for (uint32_t u0 = 0; u0 < U; u0 += BU_U) {
                const uint32_t cnt = (U - u0 < BU_U) ? (U - u0) : BU_U;
                cw2.reserve_back(BU_IT);
                const uint32_t dst = cw2.get_write_ptr();
#if defined(EMMV_TP4_OPT) || defined(EMMV_TP4_V2)
                const uint32_t rot = ht % cnt;
                for (uint32_t idx = 0; idx < cnt; idx++) {
                    const uint32_t b = (idx + rot < cnt) ? (idx + rot) : (idx + rot - cnt);
                    const uint32_t e_loc = ue_arr[u0 + b] >> EP_SH;
                    const uint32_t pg_base = (e_loc * HT_DN + ht) * PG_DN;
                    const uint32_t b_dst = dst + b * IT_DN * WTB_DN;
                    for (uint32_t pg = 0; pg < PG_DN; pg++) {
                        noc_async_read(wdnT.get_noc_addr(pg_base + pg), b_dst + pg * PGB_DN, PGB_DN);
                    }
                }
#else
                for (uint32_t b = 0; b < cnt; b++) {
                    const uint32_t e_loc = ue_arr[u0 + b] >> EP_SH;
                    const uint32_t pg_base = (e_loc * HT_DN + ht) * PG_DN;
                    const uint32_t b_dst = dst + b * IT_DN * WTB_DN;
                    for (uint32_t pg = 0; pg < PG_DN; pg++) {
                        noc_async_read(wdnT.get_noc_addr(pg_base + pg), b_dst + pg * PGB_DN, PGB_DN);
                    }
                }
#endif
                noc_async_read_barrier();
                cw2.push_back(BU_IT);
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    } else {
        if (nj_p1 > 0) {
            EZ("P1_MIDW");
            const auto midT = TensorAccessor(mid_a, mid_addr, TB_MID);
            CircularBuffer cm1(cb_mid1);
            for (uint32_t j = j0_p1; j < j0_p1 + nj_p1; j++) {
                cm1.wait_front(1);
                noc_async_write(cm1.get_read_ptr(), midT.get_noc_addr(j), TB_MID);
                noc_async_writes_flushed();
                cm1.pop_front(1);
            }
            noc_async_write_barrier();
        }
        if (U > 0) {
            const uint32_t sem_p1_l1 = get_semaphore(SEM_P1_DONE);
            noc_semaphore_inc(get_noc_addr(p1_x0, p1_y0, sem_p1_l1), 1);
            noc_async_atomic_barrier();
        }

        if (is_p2) {
            if constexpr (HAS_SH == 1) {
                const auto shT = TensorAccessor(sh_a, sh_addr, TB_BF16);
                CircularBuffer csh(cb_sh);
                csh.reserve_back(1);
                noc_async_read(shT.get_noc_addr(ht), csh.get_write_ptr(), TB_BF16);
                noc_async_read_barrier();
                csh.push_back(1);
            }

            if (U > 0) {
                EZ("P2_MID");
                CircularBuffer cm2(cb_mid2);
                const uint32_t sem_p2go_l1 = get_semaphore(SEM_P2_GO);
                const uint32_t sv_l1[2] = {get_semaphore(SEM_MID_V0), get_semaphore(SEM_MID_V1)};
                const uint32_t sc_l1[2] = {get_semaphore(SEM_MID_C0), get_semaphore(SEM_MID_C1)};
                volatile tt_l1_ptr uint32_t* p2go_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_p2go_l1);
                volatile tt_l1_ptr uint32_t* sv_ptr[2] = {
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sv_l1[0]),
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sv_l1[1]),
                };
                volatile tt_l1_ptr uint32_t* sc_ptr[2] = {
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sc_l1[0]),
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sc_l1[1]),
                };

                constexpr uint32_t BU_U  = EMMV_BU_U;
                constexpr uint32_t BU_IT = BU_U * IT_DN;
                if (is_m_ldr) {
#ifdef EMMV_TP4_V2
                    const uint32_t w_x0 = get_arg_val<uint32_t>(rta_base + (12));
                    const uint32_t w_x1 = get_arg_val<uint32_t>(rta_base + (13));
                    const uint32_t w_n  = get_arg_val<uint32_t>(rta_base + (14));
                    const uint32_t e_x0 = get_arg_val<uint32_t>(rta_base + (15));
                    const uint32_t e_x1 = get_arg_val<uint32_t>(rta_base + (16));
                    const uint32_t e_n  = get_arg_val<uint32_t>(rta_base + (17));
                    const uint32_t w_sx0 = (noc_index == 0) ? w_x0 : w_x1;
                    const uint32_t w_sx1 = (noc_index == 0) ? w_x1 : w_x0;
                    const uint32_t e_sx0 = (noc_index == 0) ? e_x0 : e_x1;
                    const uint32_t e_sx1 = (noc_index == 0) ? e_x1 : e_x0;
#else
                    uint32_t fx[6];
                    for (uint32_t f = 0; f < m_fol; f++) fx[f] = get_arg_val<uint32_t>(rta_base + (12u + f));
#endif

                    noc_semaphore_wait(p2go_ptr, 1u);
                    noc_semaphore_set(p2go_ptr, 0);

                    const auto midT = TensorAccessor(mid_a, mid_addr, TB_MID);
                    uint32_t blk = 0u;
                    for (uint32_t u0 = 0; u0 < U; u0 += BU_U, blk++) {
                        const uint32_t s = blk & 1u;
                        const uint32_t cnt = (U - u0 < BU_U) ? (U - u0) : BU_U;
                        const uint32_t nt = cnt * IT_DN;
                        cm2.reserve_back(BU_IT);
                        if (blk >= 2u) {
                            noc_semaphore_wait(sc_ptr[s], m_fol);
                            noc_semaphore_set(sc_ptr[s], 0);
                        }
                        const uint32_t slot_addr = cm2.get_write_ptr();
                        const uint32_t m_base = u0 * IT_DN;
                        for (uint32_t it = 0; it < nt; it++) {
                            noc_async_read(midT.get_noc_addr(m_base + it), slot_addr + it * TB_MID, TB_MID);
                        }
                        noc_async_read_barrier();
                        const uint32_t nbytes = nt * TB_MID;
#ifdef EMMV_TP4_V2
                        if (w_n > 0u) {
                            noc_async_write_multicast(slot_addr, get_noc_multicast_addr(w_sx0, m_ly, w_sx1, m_ly, slot_addr), nbytes, w_n);
                        }
                        if (e_n > 0u) {
                            noc_async_write_multicast(slot_addr, get_noc_multicast_addr(e_sx0, m_ly, e_sx1, m_ly, slot_addr), nbytes, e_n);
                        }
                        noc_async_write_barrier();
                        const uint32_t seq = (blk >> 1) + 1u;
                        const uint32_t seq_l1 = meta_base + 22720u + s * 16u;
                        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(seq_l1) = seq;
                        asm volatile("fence" ::: "memory");
                        if (w_n > 0u) {
                            noc_semaphore_set_multicast(seq_l1, get_noc_multicast_addr(w_sx0, m_ly, w_sx1, m_ly, sv_l1[s]), w_n);
                        }
                        if (e_n > 0u) {
                            noc_semaphore_set_multicast(seq_l1, get_noc_multicast_addr(e_sx0, m_ly, e_sx1, m_ly, sv_l1[s]), e_n);
                        }
                        noc_async_write_barrier();
#else
                        for (uint32_t f = 0; f < m_fol; f++) {
                            noc_async_write(slot_addr, get_noc_addr(fx[f], m_ly, slot_addr), nbytes);
                        }
                        noc_async_write_barrier();
                        for (uint32_t f = 0; f < m_fol; f++) {
                            noc_semaphore_inc(get_noc_addr(fx[f], m_ly, sv_l1[s]), 1);
                        }
#endif
                        cm2.push_back(BU_IT);
                    }
                    noc_async_atomic_barrier();
                } else {
                    const uint64_t ldr_sc[2] = {
                        get_noc_addr(m_lx, m_ly, sc_l1[0]),
                        get_noc_addr(m_lx, m_ly, sc_l1[1]),
                    };
                    uint32_t blk = 0u;
                    for (uint32_t u0 = 0; u0 < U; u0 += BU_U, blk++) {
                        const uint32_t s   = blk & 1u;
                        const uint32_t seq = (blk >> 1) + 1u;
                        cm2.reserve_back(BU_IT);
                        if (blk >= 2u) {
                            noc_semaphore_inc(ldr_sc[s], 1);
                        }
                        noc_semaphore_wait(sv_ptr[s], seq);
                        cm2.push_back(BU_IT);
                    }
                    noc_semaphore_set(sv_ptr[0], 0);
                    noc_semaphore_set(sv_ptr[1], 0);
                    noc_async_atomic_barrier();
                }
            }
            {
                EZ("P2_OUT");
                const auto outT = TensorAccessor(out_a, out_addr, TB_BF16);
                CircularBuffer co(cb_out);
                co.wait_front(1);
                noc_async_write(co.get_read_ptr(), outT.get_noc_addr(ht), TB_BF16);
                noc_async_write_barrier();
                co.pop_front(1);
            }
        }
    }
}
#elif defined(COMPILE_FOR_TRISC)
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// emmv_bf_compute.cpp: Single-Copy Native BF4/BF8 ExpertMMV Compute (M=1..32, EP=1/2/4).
// Phase 1 (110 cores): A @ W_gu^T (TR=1, bf4 weights) -> SiLU(gate)*up -> row-wise * w[t,u] (BroadcastType::COL) -> mid_w.
// Phase 2 (64 cores):  sum_{u=0..U-1} mid_w[u] @ W_dn[u, ht]^T (TR=1, bf8 or bf4 weights) in single fp32/bf16 DEST + optional sh.
//
// CTAs: [HAS_SH]
// Defines: EMMV_BF_LOFI, EMMV_IT_DN, EMMV_BU_U, EMMV_TP4_V2


template <MathFidelity F, uint32_t TR = 0>
inline void mmfb_init(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t rt, uint32_t kt) {
    state_configure(in1, in0, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, TR, ct, rt, kt)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, TR, ct, rt)));
}

template <MathFidelity F>
inline void mmfb(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct, uint32_t rt, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, rt, kt)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, ct, rt)));
}

constexpr uint32_t cb_a    = 0;
constexpr uint32_t cb_w1   = 1;
constexpr uint32_t cb_w2   = 2;
constexpr uint32_t cb_wm1  = 3;
constexpr uint32_t cb_tmp  = 4;
constexpr uint32_t cb_mid1 = 5;
constexpr uint32_t cb_mid2 = 6;
constexpr uint32_t cb_sh   = 7;
constexpr uint32_t cb_ctl  = 8;
constexpr uint32_t cb_out  = 16;

inline uint32_t ctl_pop_word(CircularBuffer& cct) {
    cct.wait_front(1);
    uint32_t v = 0;
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_ctl).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        v = p[0];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, v);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, v);
    }));
    MATH(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    PACK(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    cct.pop_front(1);
    return v;
}

#ifdef EMMV_BF_LOFI
constexpr MathFidelity MF = MathFidelity::LoFi;
#else
constexpr MathFidelity MF = MathFidelity::HiFi2;
#endif

FORCE_INLINE void run_compute(uint32_t rta_base, uint32_t crta_base) {
    constexpr uint32_t HAS_SH = get_compile_time_arg_val(EMMV_CP_CTA_BASE + (0));
#ifndef EMMV_IT_DN
#define EMMV_IT_DN 16u
#endif
#ifndef EMMV_BU_U
#define EMMV_BU_U 1u
#endif
    constexpr uint32_t KT_GU  = 64u;
    constexpr uint32_t IT_DN  = EMMV_IT_DN;
    constexpr uint32_t BU_U   = EMMV_BU_U;
    constexpr uint32_t BU_IT  = BU_U * IT_DN;

    CircularBuffer ca(cb_a), cw1(cb_w1), cw2(cb_w2), cwm(cb_wm1), ctmp(cb_tmp),
                   cm1(cb_mid1), cm2(cb_mid2), csh(cb_sh), cctl(cb_ctl), co(cb_out);

    compute_kernel_hw_startup(cb_a, cb_w1);

    const uint32_t ctl   = ctl_pop_word(cctl);
    const uint32_t nj_p1 = ctl & 0xFFFu;
    const uint32_t U     = (ctl >> 12) & 0xFFFu;
    const uint32_t is_p2 = (ctl >> 24) & 1u;

    // =========================================================================
    // PHASE 1: A[1, 64] @ W_gu^T[64, 2] -> SiLU(g)*u -> row_mul(w[t,u]) -> mid_w
    // =========================================================================
    if (nj_p1 > 0) {
        ca.wait_front(KT_GU);
        for (uint32_t j = 0; j < nj_p1; j++) {
            reconfig_data_format(cb_w1, cb_a);
            mmfb_init<MF, 1>(cb_a, cb_w1, 2, 1, 1);
            tile_regs_acquire();
            for (uint32_t bg = 0; bg < 4u; bg++) {
                cw1.wait_front(32);
                for (uint32_t k = 0; k < 16u; k++) {
                    mmfb<MF>(cb_a, cb_w1, bg * 16u + k, 2u * k, 0, 2, 1, 1);
                }
                cw1.pop_front(32);
            }
            silu_tile_init();
            silu_tile(0);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            ctmp.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(cb_tmp);
            pack_tile(0, cb_tmp);
            tile_regs_release();
            ctmp.push_back(1);

            // Row-wise linear weight push-down: mid_w = cb_tmp * cb_wm1 (COL broadcast)
            ctmp.wait_front(1);
            cwm.wait_front(1);
            reconfig_data_format(cb_tmp, cb_wm1);
            UNPACK((llk_unpack_AB_init<BroadcastType::COL>(cb_tmp, cb_wm1)));
            MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MF>(cb_tmp, cb_wm1, 1)));
            tile_regs_acquire();
            UNPACK((llk_unpack_AB<BroadcastType::COL>(cb_tmp, cb_wm1, 0, 0)));
            MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::COL, true, MF>(cb_tmp, cb_wm1, 0, false)));
            tile_regs_commit();
            cm1.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(cb_mid1);
            pack_tile(0, cb_mid1);
            tile_regs_release();
            cm1.push_back(1);
            ctmp.pop_front(1);
            cwm.pop_front(1);
        }
        ca.pop_front(KT_GU);
    }

    // =========================================================================
    // PHASE 2 (8x8 = 64 cores): sum_{u=0..U-1} mid_w[u] @ W_dn[u, ht]^T + optional sh
    // =========================================================================
    if (is_p2) {
        if (U > 0) {
            reconfig_data_format(cb_w2, cb_mid2);
            mmfb_init<MF, 1>(cb_mid2, cb_w2, 1, 1, 1);
            tile_regs_acquire();
            for (uint32_t u0 = 0; u0 < U; u0 += BU_U) {
                const uint32_t cnt = (U - u0 < BU_U) ? (U - u0) : BU_U;
                const uint32_t nt = cnt * IT_DN;
                cm2.wait_front(BU_IT);
                cw2.wait_front(BU_IT);
                for (uint32_t k = 0; k < nt; k++) {
                    mmfb<MF>(cb_mid2, cb_w2, k, k, 0, 1, 1, 1);
                }
                cm2.pop_front(BU_IT);
                cw2.pop_front(BU_IT);
            }
            tile_regs_commit();
            if constexpr (HAS_SH == 0) {
                co.reserve_back(1);
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                pack_tile(0, cb_out);
                tile_regs_release();
                co.push_back(1);
            } else {
                ctmp.reserve_back(1);
                tile_regs_wait();
                pack_reconfig_data_format(cb_tmp);
                pack_tile(0, cb_tmp);
                tile_regs_release();
                ctmp.push_back(1);

                ctmp.wait_front(1);
                csh.wait_front(1);
                reconfig_data_format(cb_tmp, cb_sh);
                add_tiles_init(cb_tmp, cb_sh);
                tile_regs_acquire();
                add_tiles(cb_tmp, cb_sh, 0, 0, 0);
                tile_regs_commit();
                co.reserve_back(1);
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                pack_tile(0, cb_out);
                tile_regs_release();
                co.push_back(1);
                ctmp.pop_front(1);
                csh.pop_front(1);
            }
        } else {
            if constexpr (HAS_SH == 1) {
                csh.wait_front(1);
                reconfig_data_format_srca(cb_sh);
                copy_tile_init(cb_sh);
                tile_regs_acquire();
                copy_tile(cb_sh, 0, 0);
                tile_regs_commit();
                co.reserve_back(1);
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                pack_tile(0, cb_out);
                tile_regs_release();
                co.push_back(1);
                csh.pop_front(1);
            } else {
                tile_regs_acquire();
                tile_regs_commit();
                co.reserve_back(1);
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                pack_tile(0, cb_out);
                tile_regs_release();
                co.push_back(1);
            }
        }
    }
}
#endif

}  // namespace stage_emmv
