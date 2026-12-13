// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// shfuse_bf8_dm.cpp: 1-Program 68-Core (64 spread10 + 4 sg) Fused BF8 TPShared (SwiGLU + sigmoid gate).
// Supports M=1..32 (M=1 decode, M=8 DFlash2, M=32 B=4 batched DFlash2) across ND=1, 2, 4!
// Replaces TPShared.__call__'s 8 unfused ops (~50 us/L) with 1 single Dual-NOC program (~10-15 us/L).
//
// CTAs: [ROLE, IT, KS, K_PER, N_KRED_CB] + TensorAccessorArgs(x, w_p1, w_p2, out)
// Common RTAs: [x_addr, wp1_addr, wp2_addr, out_addr,
//               c0_x, c0_y, s0_x, s0_y,
//               w_x0, w_y0, w_x1, w_y1,
//               ea_x0, ea_y0, ea_x1, ea_y1,
//               eb_x0, eb_y0, eb_x1, eb_y1]  (20 uint32s)
// Per-core RTA: [is_sg, cid_or_s, col, k_start, k_cnt, is_red, red_x, red_y, kred_slot, ht]  (10 uint32s)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x       = 0;  // 4 tiles bf16 (2048 B)
constexpr uint32_t cb_w1      = 1;  // 4 tiles bf8  (1088 B)
constexpr uint32_t cb_p1      = 2;  // 1 tile  bf16 (2048 B)
constexpr uint32_t cb_kred    = 3;  // N_KRED_CB tiles bf16 (2048 B)
constexpr uint32_t cb_a_out   = 4;  // 1 tile  bf16 (2048 B)
constexpr uint32_t cb_act_all = 5;  // IT+1 tiles bf16 (2048 B)
constexpr uint32_t cb_w2      = 6;  // IT tiles bf8 (1088 B)
constexpr uint32_t cb_out     = 16; // 1 tile  bf16 (2048 B)
constexpr uint32_t cb_val     = 17; // 1 page 64B (for mcast semaphore source)

constexpr uint32_t SEM_KRED      = 0;
constexpr uint32_t SEM_P1_DONE   = 1;
constexpr uint32_t SEM_MCAST_RDY = 2;
constexpr uint32_t SEM_ACT_VAL   = 3;
constexpr uint32_t SEM_C0_GO     = 4;

void kernel_main() {
    constexpr uint32_t ROLE      = get_compile_time_arg_val(0); // 0=NCRISC(NOC_0), 1=BRISC(NOC_1)
    constexpr uint32_t IT        = get_compile_time_arg_val(1); // 16 (ND=1), 8 (ND=2), 4 (ND=4)
    constexpr uint32_t KS        = get_compile_time_arg_val(2); // 2, 4, 8
    constexpr uint32_t K_PER     = get_compile_time_arg_val(3); // 32, 16, 8
    constexpr uint32_t N_KRED_CB = get_compile_time_arg_val(4); // 2*KS - 1 (3, 7, 15)

    constexpr uint32_t TB_BF16 = 2048u;
    constexpr uint32_t TB_BF8  = 1088u;
    constexpr uint32_t ACT_BYTES = (IT + 1u) * TB_BF16;

    constexpr auto x_a   = TensorAccessorArgs<5>();
    constexpr auto wp1_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto wp2_a = TensorAccessorArgs<wp1_a.next_compile_time_args_offset()>();
    constexpr auto out_a = TensorAccessorArgs<wp2_a.next_compile_time_args_offset()>();

    const uint32_t x_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t wp1_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wp2_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t c0_x     = get_common_arg_val<uint32_t>(4);
    const uint32_t c0_y     = get_common_arg_val<uint32_t>(5);
    const uint32_t w_x0     = get_common_arg_val<uint32_t>(8);
    const uint32_t w_y0     = get_common_arg_val<uint32_t>(9);
    const uint32_t w_x1     = get_common_arg_val<uint32_t>(10);
    const uint32_t w_y1     = get_common_arg_val<uint32_t>(11);
    const uint32_t ea_x0    = get_common_arg_val<uint32_t>(12);
    const uint32_t ea_y0    = get_common_arg_val<uint32_t>(13);
    const uint32_t ea_x1    = get_common_arg_val<uint32_t>(14);
    const uint32_t ea_y1    = get_common_arg_val<uint32_t>(15);
    const uint32_t eb_x0    = get_common_arg_val<uint32_t>(16);
    const uint32_t eb_y0    = get_common_arg_val<uint32_t>(17);
    const uint32_t eb_x1    = get_common_arg_val<uint32_t>(18);
    const uint32_t eb_y1    = get_common_arg_val<uint32_t>(19);

    const uint32_t is_sg     = get_arg_val<uint32_t>(0);
    const uint32_t cid       = get_arg_val<uint32_t>(1);
    const uint32_t col       = get_arg_val<uint32_t>(2);
    const uint32_t k_start   = get_arg_val<uint32_t>(3);
    const uint32_t k_cnt     = get_arg_val<uint32_t>(4);
    const uint32_t is_red    = get_arg_val<uint32_t>(5);
    const uint32_t red_x     = get_arg_val<uint32_t>(6);
    const uint32_t red_y     = get_arg_val<uint32_t>(7);
    const uint32_t kred_slot = get_arg_val<uint32_t>(8);
    const uint32_t ht        = get_arg_val<uint32_t>(9);

    const uint32_t act_base  = get_write_ptr(cb_act_all);
    const uint32_t kred_base = get_write_ptr(cb_kred);

    if constexpr (ROLE == 0) {
        // =====================================================================
        // ROLE 0 (NCRISC, NOC_0 @ 442 GB/s):
        //   1. Reserve cb_act_all + signal Core (0,0) SEM_MCAST_RDY (spread10 cid>0)
        //   2. Stream W_p1 (k_cnt tiles, bf8) -> cb_w1
        //   3. Immediately prefetch ALL IT tiles of W_p2[:, ht] -> cb_w2 (overlapped!)
        //   4. Core (0,0): wait SEM_C0_GO & SEM_MCAST_RDY==63 -> 3 NOC_0 multicasts of cb_act_all
        //      Other spread10: wait SEM_ACT_VAL==1 -> push cb_act_all
        // =====================================================================
        CircularBuffer cw1(cb_w1), cw2(cb_w2), cact(cb_act_all);
        if (!is_sg) {
            cact.reserve_back(IT + 1u);
            if (cid > 0u) {
                noc_semaphore_inc(get_noc_addr(c0_x, c0_y, get_semaphore(SEM_MCAST_RDY)), 1);
                noc_async_atomic_barrier();
            }
        }

        const auto wp1T = TensorAccessor(wp1_a, wp1_addr, TB_BF8);
        const uint32_t w1_base = col * 64u + k_start;
        for (uint32_t k = 0; k < k_cnt; k += 4u) {
            cw1.reserve_back(4);
            const uint32_t dst = cw1.get_write_ptr();
            noc_async_read(wp1T.get_noc_addr(w1_base + k),      dst,               TB_BF8);
            noc_async_read(wp1T.get_noc_addr(w1_base + k + 1u), dst + TB_BF8,      TB_BF8);
            noc_async_read(wp1T.get_noc_addr(w1_base + k + 2u), dst + 2u * TB_BF8, TB_BF8);
            noc_async_read(wp1T.get_noc_addr(w1_base + k + 3u), dst + 3u * TB_BF8, TB_BF8);
            noc_async_read_barrier();
            cw1.push_back(4);
        }

        if (is_sg) {
            return;
        }

        // Prefetch W_p2[:, ht] (IT tiles bf8) IMMEDIATELY while Phase 1 reduction/gather runs!
        const auto wp2T = TensorAccessor(wp2_a, wp2_addr, TB_BF8);
        cw2.reserve_back(IT);
        const uint32_t w2_dst = cw2.get_write_ptr();
        const uint32_t w2_base = ht * IT;
        for (uint32_t i = 0; i < IT; i++) {
            noc_async_read(wp2T.get_noc_addr(w2_base + i), w2_dst + i * TB_BF8, TB_BF8);
        }
        noc_async_read_barrier();
        cw2.push_back(IT);

        if (cid == 0u) {
            volatile tt_l1_ptr uint32_t* go_ptr  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_C0_GO));
            volatile tt_l1_ptr uint32_t* rdy_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_MCAST_RDY));
            noc_semaphore_wait(go_ptr, 1);
            noc_semaphore_set(go_ptr, 0);
            noc_semaphore_wait(rdy_ptr, 63);
            noc_semaphore_set(rdy_ptr, 0);
            asm volatile("fence" ::: "memory");

            // 3 physically contiguous NOC_0 multicasts covering ALL 63 other spread10 cores:
            //   West (0..2, 0..9): 29 dests (excludes self (0,0))
            //   East A (7..9, 0..9): 30 dests
            //   East B (10, 0..3): 4 dests
            const uint64_t mc_w  = get_noc_multicast_addr(w_x0,  w_y0,  w_x1,  w_y1,  act_base);
            const uint64_t mc_ea = get_noc_multicast_addr(ea_x0, ea_y0, ea_x1, ea_y1, act_base);
            const uint64_t mc_eb = get_noc_multicast_addr(eb_x0, eb_y0, eb_x1, eb_y1, act_base);
            noc_async_write_multicast(act_base, mc_w,  ACT_BYTES, 29, false);
            noc_async_write_multicast(act_base, mc_ea, ACT_BYTES, 30, false);
            noc_async_write_multicast(act_base, mc_eb, ACT_BYTES, 4,  false);
            noc_async_write_barrier();

            const uint32_t val_l1 = get_write_ptr(cb_val);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(val_l1) = 1u;
            asm volatile("fence" ::: "memory");
            const uint32_t sem_act = get_semaphore(SEM_ACT_VAL);
            noc_semaphore_set_multicast(val_l1, get_noc_multicast_addr(w_x0,  w_y0,  w_x1,  w_y1,  sem_act), 29, false);
            noc_semaphore_set_multicast(val_l1, get_noc_multicast_addr(ea_x0, ea_y0, ea_x1, ea_y1, sem_act), 30, false);
            noc_semaphore_set_multicast(val_l1, get_noc_multicast_addr(eb_x0, eb_y0, eb_x1, eb_y1, sem_act), 4,  false);
            noc_async_write_barrier();
            cact.push_back(IT + 1u);
        } else {
            volatile tt_l1_ptr uint32_t* aval_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ACT_VAL));
            noc_semaphore_wait(aval_ptr, 1);
            noc_semaphore_set(aval_ptr, 0);
            asm volatile("fence" ::: "memory");
            cact.push_back(IT + 1u);
        }
    } else {
        // =====================================================================
        // ROLE 1 (BRISC, NOC_1):
        //   1. Stream x[k_start..k_start+k_cnt-1] -> cb_x (overlapped with NOC_0 W_p1!)
        //   2. K-reduction unicasts & SwiGLU/sigmoid gather -> Core (0,0) cb_act_all
        //   3. Write Phase 2 output tile -> out[ht]
        // =====================================================================
        CircularBuffer cx(cb_x), cp1(cb_p1), ckred(cb_kred), caout(cb_a_out), cout(cb_out);
        if (is_red) {
            ckred.reserve_back(N_KRED_CB);
        }

        const auto xT = TensorAccessor(x_a, x_addr, TB_BF16);
        for (uint32_t k = 0; k < k_cnt; k += 4u) {
            cx.reserve_back(4);
            const uint32_t dst = cx.get_write_ptr();
            noc_async_read(xT.get_noc_addr(k_start + k),      dst,                TB_BF16);
            noc_async_read(xT.get_noc_addr(k_start + k + 1u), dst + TB_BF16,      TB_BF16);
            noc_async_read(xT.get_noc_addr(k_start + k + 2u), dst + 2u * TB_BF16, TB_BF16);
            noc_async_read(xT.get_noc_addr(k_start + k + 3u), dst + 3u * TB_BF16, TB_BF16);
            noc_async_read_barrier();
            cx.push_back(4);
        }

        if (!is_red) {
            cp1.wait_front(1);
            noc_async_write(cp1.get_read_ptr(), get_noc_addr(red_x, red_y, kred_base + kred_slot * TB_BF16), TB_BF16);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(red_x, red_y, get_semaphore(SEM_KRED)), 1);
            noc_async_atomic_barrier();
            cp1.pop_front(1);
        } else {
            const uint32_t n_expect = is_sg ? 3u : (2u * KS - 1u);
            volatile tt_l1_ptr uint32_t* kr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_KRED));
            noc_semaphore_wait(kr_ptr, n_expect);
            noc_semaphore_set(kr_ptr, 0);
            asm volatile("fence" ::: "memory");
            ckred.push_back(N_KRED_CB);

            caout.wait_front(1);
            if (!is_sg && cid == 0u) {
                // Core (0,0) IS R_0: DMA-copy a[0] locally to act_base + 0 (bypasses L1 dcache), wait for IT remote tiles
                noc_async_read(get_noc_addr(c0_x, c0_y, caout.get_read_ptr()), act_base, TB_BF16);
                noc_async_read_barrier();
                caout.pop_front(1);

                volatile tt_l1_ptr uint32_t* p1d_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_P1_DONE));
                noc_semaphore_wait(p1d_ptr, IT);
                noc_semaphore_set(p1d_ptr, 0);
                asm volatile("fence" ::: "memory");
                // Wake Core (0,0) ROLE 0 for 3-rect NOC_0 multicast via atomic inc
                noc_semaphore_inc(get_noc_addr(c0_x, c0_y, get_semaphore(SEM_C0_GO)), 1);
                noc_async_atomic_barrier();
            } else {
                const uint32_t c0_slot = is_sg ? IT : col;
                noc_async_write(caout.get_read_ptr(), get_noc_addr(c0_x, c0_y, act_base + c0_slot * TB_BF16), TB_BF16);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(c0_x, c0_y, get_semaphore(SEM_P1_DONE)), 1);
                noc_async_atomic_barrier();
                caout.pop_front(1);
            }
        }

        if (is_sg) {
            return;
        }

        // Phase 2: write single output tile out[ht]
        const auto outT = TensorAccessor(out_a, out_addr, TB_BF16);
        cout.wait_front(1);
        noc_async_write(cout.get_read_ptr(), outT.get_noc_addr(ht), TB_BF16);
        noc_async_write_barrier();
        cout.pop_front(1);
    }
}
