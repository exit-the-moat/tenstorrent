// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// emmv_bf_dm.cpp: Single-Copy Native BF4/BF8 ExpertMMV v5 (M=1..32, K=8/9, EP=1/2/4, 1-program fused P1+P2+Combine+SH).
// True Dual-NOC Blackhole Architecture:
//   - ROLE 0 (NCRISC, NOC_0 @ 442 GB/s): 10-row A_MCAST overlapped with w_gu first-4-page prefetch -> 110c P1_GU
//     (4-page bursts, 10-row West/East interleaved job partition) -> 64c P2_WDN on exact spread10 (all 10 rows).
//   - ROLE 1 (BRISC,  NOC_1): P1_MIDW (bf8, 17.4 KB/exp) -> 10-row-leader unicast P2_MID (bf8 17.4 KB/exp,
//     hidden behind NOC_0 w_dn reads, zero NOC_1 multicast!) -> optional sh read -> P2_OUT.
//   - Supports K=8 (E=256 routed) and K=9 (Q4_SH9=1: e=256 shared expert at local slot E/EP_N on Card 0!).
//   - Supports ALL 3 weight formats directly (zero conversion op):
//       WT_FMT=0: uint16 RM [1, pad] (raw bf16 bits)
//       WT_FMT=1: float32 TILE [1, 1, K*M, 1] (direct Router9M8Fused / Route8Verify L1 output!)
//       WT_FMT=2: bfloat16 TILE [1, 1, 1, K] (direct RouterTopK8 M=1 output!)
//   - 100% trace-safe: all 8 semaphores self-reset to 0; CB pointers wrap cleanly for any odd/even U.
//
// CTAs: [ROLE, M_ROWS, KK, EP_N, WTB_DN, PT_DN, HAS_SH, A_BF8, NC_P1, A_FOL, MID_BF8, WT_FMT]
//       + TensorAccessorArgs(A, w_gu, w_dn, ids, wt, cxy, mid_w, sh, out)
// Common RTAs: [a_addr, wgu_addr, wdn_addr, ids_addr, wt_addr, cxy_addr, mid_addr, sh_addr, out_addr,
//               ids_bytes, p1_x0, p1_y0, ldr0_x, ldr0_y, ..., ldr9_x, ldr9_y]  (32 uint32s)
// Per-core RTA: [me, is_p2, ht, is_a_ldr, a_x0, a_y0, a_x1, a_y1, is_m_ldr, m_lx, m_ly, m_fol,
//                f0_x, f1_x, f2_x, f3_x, f4_x, f5_x]  (18 uint32s)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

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

void kernel_main() {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);  // 0=NCRISC(NOC_0), 1=BRISC(NOC_1)
    constexpr uint32_t M_ROWS  = get_compile_time_arg_val(1);  // 1..32
    constexpr uint32_t KK      = get_compile_time_arg_val(2);  // 8 or 9
    constexpr uint32_t EP_N    = get_compile_time_arg_val(3);  // 1, 2, or 4 (power of 2)
    constexpr uint32_t WTB_DN  = get_compile_time_arg_val(4);  // 1088 (bf8) or 576 (bf4)
    constexpr uint32_t PT_DN   = get_compile_time_arg_val(5);  // 4 (bf8) or 8 (bf4)
    constexpr uint32_t HAS_SH  = get_compile_time_arg_val(6);  // 0 or 1
    constexpr uint32_t A_BF8   = get_compile_time_arg_val(7);  // 0 (bf16) or 1 (bf8)
    constexpr uint32_t NC_P1   = get_compile_time_arg_val(8);  // 110
    constexpr uint32_t A_FOL   = get_compile_time_arg_val(9);  // followers per A strip (10 for 11x1)
    constexpr uint32_t MID_BF8 = get_compile_time_arg_val(10); // 1 (bf8 1088B) or 0 (bf16 2048B)
    constexpr uint32_t WT_FMT  = get_compile_time_arg_val(11); // 0=u16 RM, 1=f32 TILE, 2=bf16 TILE

    constexpr uint32_t KT_GU   = 64u;
    constexpr uint32_t NP_GU   = 16u;
    constexpr uint32_t PG_GU   = 16u;
    constexpr uint32_t PGB_GU  = 8u * 576u;    // 4608 B
    constexpr uint32_t IT_DN   = 16u;
    constexpr uint32_t HT_DN   = 64u;
    constexpr uint32_t PG_DN   = IT_DN / PT_DN;
    constexpr uint32_t PGB_DN  = PT_DN * WTB_DN;
    constexpr uint32_t TB_A    = A_BF8 ? 1088u : 2048u;
    constexpr uint32_t TB_MID  = MID_BF8 ? 1088u : 2048u;
    constexpr uint32_t TB_BF16 = 2048u;
    constexpr uint32_t E_TOT   = (KK > 8u) ? 257u : 256u;
    constexpr uint32_t E_ARR   = 258u;
    constexpr uint32_t EP_MASK = EP_N - 1u;
    constexpr uint32_t EP_SH   = (EP_N == 4u) ? 2u : ((EP_N == 2u) ? 1u : 0u);
    constexpr uint32_t NWT_F32 = (M_ROWS * KK + 31u) >> 5;

    constexpr auto a_a   = TensorAccessorArgs<12>();
    constexpr auto wgu_a = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    constexpr auto wdn_a = TensorAccessorArgs<wgu_a.next_compile_time_args_offset()>();
    constexpr auto ids_a = TensorAccessorArgs<wdn_a.next_compile_time_args_offset()>();
    constexpr auto wt_a  = TensorAccessorArgs<ids_a.next_compile_time_args_offset()>();
    constexpr auto cxy_a = TensorAccessorArgs<wt_a.next_compile_time_args_offset()>();
    constexpr auto mid_a = TensorAccessorArgs<cxy_a.next_compile_time_args_offset()>();
    constexpr auto sh_a  = TensorAccessorArgs<mid_a.next_compile_time_args_offset()>();
    constexpr auto out_a = TensorAccessorArgs<sh_a.next_compile_time_args_offset()>();

    const uint32_t a_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t wgu_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t wdn_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t ids_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t wt_addr   = get_common_arg_val<uint32_t>(4);
    const uint32_t cxy_addr  = get_common_arg_val<uint32_t>(5);
    const uint32_t mid_addr  = get_common_arg_val<uint32_t>(6);
    const uint32_t sh_addr   = get_common_arg_val<uint32_t>(7);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(8);
    const uint32_t ids_bytes = get_common_arg_val<uint32_t>(9);
    const uint32_t p1_x0     = get_common_arg_val<uint32_t>(10);
    const uint32_t p1_y0     = get_common_arg_val<uint32_t>(11);

    const uint32_t me       = get_arg_val<uint32_t>(0);
    const uint32_t is_p2    = get_arg_val<uint32_t>(1);
    const uint32_t ht       = get_arg_val<uint32_t>(2);
    const uint32_t is_a_ldr = get_arg_val<uint32_t>(3);
    const uint32_t a_x0     = get_arg_val<uint32_t>(4);
    const uint32_t a_y0     = get_arg_val<uint32_t>(5);
    const uint32_t a_x1     = get_arg_val<uint32_t>(6);
    const uint32_t a_y1     = get_arg_val<uint32_t>(7);
    const uint32_t is_m_ldr = get_arg_val<uint32_t>(8);
    const uint32_t m_lx     = get_arg_val<uint32_t>(9);
    const uint32_t m_ly     = get_arg_val<uint32_t>(10);
    const uint32_t m_fol    = get_arg_val<uint32_t>(11);

    // L1 scratch layout inside cb_meta (24576 B total):
    //   ROLE 0 owns [0 .. 19391]:
    //     +0     : cxy (512 B)
    //     +512   : ids (640 B, up to 32*9*2=576 B)
    //     +1152  : wt_rm (640 B, WT_FMT==0)
    //     +1792  : val_src (64 B)
    //     +1856  : ue[258] (544 B)
    //     +2400  : e2u[258] (544 B)
    //     +2944  : uw[257 * 32] (16448 B -> 19392)
    //   ROLE 1 owns [20480 .. 22719]:
    //     +20480 : cxy (512 B)
    //     +20992 : ids (640 B)
    //     +21632 : ue[258] (544 B)
    //     +22176 : e2u[258] (544 B -> 22720)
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
                        // WT_FMT == 2: M=1 bfloat16 TILE [1,1,1,K] (k < 16 in face 0 row 0)
                        w_bf16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(wt_tile_l1)[k];
                    }
                    uw_init[u * 32u + t] = w_bf16;
                }
            }
        }
    }
    uint16_t* uw_arr = reinterpret_cast<uint16_t*>(meta_base + 2944u);

    const uint32_t njobs_tot = U * NP_GU;
    const uint32_t per = njobs_tot / NC_P1;
    const uint32_t rem = njobs_tot - per * NC_P1;
    const uint32_t nj_p1 = per + (me < rem ? 1u : 0u);
    const uint32_t j0_p1 = me * per + (me < rem ? me : rem);

    if constexpr (ROLE == 0) {
        // =========================================================================
        // ROLE 0 (NCRISC, NOC_0 @ 442 GB/s):
        //   Phase 1: 10-row A_MCAST overlapped with w_gu prefetch + P1_GU + me==0 P1_BAR
        //   Phase 2: Pure w_dn streaming on exact spread10 (64 cores, ALL 10 rows, 442 GB/s!)
        // =========================================================================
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
                    const uint32_t u0 = j0_p1 >> 4;
                    const uint32_t np0 = j0_p1 & 15u;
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
                const uint32_t u  = j >> 4;
                const uint32_t np = j & 15u;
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

        if (U > 0 && me == 0) {
            EZ("P1_BAR");
            noc_semaphore_wait(p1_ptr, NC_P1);
            noc_semaphore_set(p1_ptr, 0);
            for (uint32_t l = 0; l < 10u; l++) {
                const uint32_t lx = get_common_arg_val<uint32_t>(12u + 2u * l);
                const uint32_t ly = get_common_arg_val<uint32_t>(13u + 2u * l);
                noc_semaphore_inc(get_noc_addr(lx, ly, sem_p2go_l1), 1);
            }
            noc_async_atomic_barrier();
        }

        if (is_p2 && U > 0) {
            EZ("P2_WDN");
            const auto wdnT = TensorAccessor(wdn_a, wdn_addr, PGB_DN);
            CircularBuffer cw2(cb_w2);
            for (uint32_t u = 0; u < U; u++) {
                const uint32_t e_loc = ue_arr[u] >> EP_SH;
                const uint32_t pg_base = (e_loc * HT_DN + ht) * PG_DN;
                cw2.reserve_back(IT_DN);
                const uint32_t dst = cw2.get_write_ptr();
                for (uint32_t pg = 0; pg < PG_DN; pg++) {
                    noc_async_read(wdnT.get_noc_addr(pg_base + pg), dst + pg * PGB_DN, PGB_DN);
                }
                noc_async_read_barrier();
                cw2.push_back(IT_DN);
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    } else {
        // =========================================================================
        // ROLE 1 (BRISC, NOC_1):
        //   Phase 1: write cb_mid1 -> DRAM mid_w[j] (bf8 1088B/tile), barrier, signal SEM_P1_DONE
        //   Phase 2 (if is_p2): optional sh[ht] read + 10-row-leader unicast P2_MID + P2_OUT
        // =========================================================================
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

                if (is_m_ldr) {
                    uint32_t fx[6];
                    for (uint32_t f = 0; f < m_fol; f++) fx[f] = get_arg_val<uint32_t>(12u + f);

                    noc_semaphore_wait(p2go_ptr, 1u);
                    noc_semaphore_set(p2go_ptr, 0);

                    const auto midT = TensorAccessor(mid_a, mid_addr, TB_MID);
                    for (uint32_t u = 0; u < U; u++) {
                        const uint32_t s = u & 1u;
                        cm2.reserve_back(IT_DN);
                        if (u >= 2u) {
                            noc_semaphore_wait(sc_ptr[s], m_fol);
                            noc_semaphore_set(sc_ptr[s], 0);
                        }
                        const uint32_t slot_addr = cm2.get_write_ptr();
                        const uint32_t m_base = u * IT_DN;
                        for (uint32_t it = 0; it < IT_DN; it++) {
                            noc_async_read(midT.get_noc_addr(m_base + it), slot_addr + it * TB_MID, TB_MID);
                        }
                        noc_async_read_barrier();
                        for (uint32_t f = 0; f < m_fol; f++) {
                            noc_async_write(slot_addr, get_noc_addr(fx[f], m_ly, slot_addr), IT_DN * TB_MID);
                        }
                        noc_async_write_barrier();
                        for (uint32_t f = 0; f < m_fol; f++) {
                            noc_semaphore_inc(get_noc_addr(fx[f], m_ly, sv_l1[s]), 1);
                        }
                        cm2.push_back(IT_DN);
                    }
                    noc_async_atomic_barrier();
                } else {
                    const uint64_t ldr_sc[2] = {
                        get_noc_addr(m_lx, m_ly, sc_l1[0]),
                        get_noc_addr(m_lx, m_ly, sc_l1[1]),
                    };
                    for (uint32_t u = 0; u < U; u++) {
                        const uint32_t s   = u & 1u;
                        const uint32_t seq = (u >> 1) + 1u;
                        cm2.reserve_back(IT_DN);
                        if (u >= 2u) {
                            noc_semaphore_inc(ldr_sc[s], 1);
                        }
                        noc_semaphore_wait(sv_ptr[s], seq);
                        cm2.push_back(IT_DN);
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
