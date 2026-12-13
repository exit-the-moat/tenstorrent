#pragma once
// Auto-wrapped 100% exact B=1 hc2_inj stage header (from kernels_hc2/hc2_{worker,red}_{dm,compute}.cpp)
// Reusable for both Stage 4 (post-GDN grm) and Stage 7 (post-MoE gra_next).
// Preserves all SFPU/LLK/NoC math verbatim; isolated in namespace stage_hc2::worker / stage_hc2::red.

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#endif

#ifndef HC2_WD_CTA_BASE
#define HC2_WD_CTA_BASE 0
#endif
#ifndef HC2_WC_CTA_BASE
#define HC2_WC_CTA_BASE 0
#endif
#ifndef HC2_RD_CTA_BASE
#define HC2_RD_CTA_BASE 0
#endif
#ifndef HC2_RC_CTA_BASE
#define HC2_RC_CTA_BASE 0
#endif

namespace stage_hc2 {

namespace worker {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// hcfuse2 v4 worker data movement (64 worker cores m = 0..63), with optional -DHC2_FUSE_AG4=1
// overlapping nw + W1b DRAM prefetch with fused Row-0 EDM AllGather on (9,0..3)!

constexpr uint32_t cb_a = 0, cb_n = 1, cb_ones = 2, cb_w1a = 3, cb_w1b = 4;
constexpr uint32_t cb_p1 = 7, cb_st = 8;
constexpr uint32_t cb_zl = 16, cb_rb = 17, cb_w2a = 18, cb_w2b = 19;
constexpr uint32_t cb_p2 = 22, cb_rp = 23, cb_mix = 24, cb_inj = 25;
constexpr uint32_t cb_o = 26, cb_injs = 27, cb_hw = 29;

constexpr uint32_t W_SEM_AG = 3;
constexpr uint32_t BF_PAGE = 2048;
constexpr uint32_t B8_PAGE = 1088;

template <bool EN>
FORCE_INLINE void run_worker_dm(uint32_t rta_base) {
    if constexpr (EN) {
    constexpr uint32_t ROLE     = get_compile_time_arg_val(HC2_WD_CTA_BASE + (0));
    constexpr uint32_t COMBINE  = get_compile_time_arg_val(HC2_WD_CTA_BASE + (1));
    constexpr uint32_t FUSE_INJ = get_compile_time_arg_val(HC2_WD_CTA_BASE + (2));
    constexpr uint32_t WRITE_H  = get_compile_time_arg_val(HC2_WD_CTA_BASE + (3));

    constexpr auto h_a    = TensorAccessorArgs<HC2_WD_CTA_BASE + 4>();
    constexpr auto nw_a   = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto w1_a   = TensorAccessorArgs<nw_a.next_compile_time_args_offset()>();
    constexpr auto w2_a   = TensorAccessorArgs<w1_a.next_compile_time_args_offset()>();
    constexpr auto mx_a   = TensorAccessorArgs<w2_a.next_compile_time_args_offset()>();
    constexpr auto ib_a   = TensorAccessorArgs<mx_a.next_compile_time_args_offset()>();
    constexpr auto o_a    = TensorAccessorArgs<ib_a.next_compile_time_args_offset()>();
    constexpr auto iv_a   = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto hout_a = TensorAccessorArgs<iv_a.next_compile_time_args_offset()>();

    const uint32_t h_addr    = get_arg_val<uint32_t>(rta_base + (0));
    const uint32_t nw_addr   = get_arg_val<uint32_t>(rta_base + (1));
    const uint32_t w1_addr   = get_arg_val<uint32_t>(rta_base + (2));
    const uint32_t w2_addr   = get_arg_val<uint32_t>(rta_base + (3));
    const uint32_t mx_addr   = get_arg_val<uint32_t>(rta_base + (4));
    const uint32_t ib_addr   = get_arg_val<uint32_t>(rta_base + (5));
    const uint32_t o_addr    = get_arg_val<uint32_t>(rta_base + (6));
    const uint32_t iv_addr   = get_arg_val<uint32_t>(rta_base + (7));
    const uint32_t hout_addr = get_arg_val<uint32_t>(rta_base + (8));
    const uint32_t m         = get_arg_val<uint32_t>(rta_base + (9));
    const uint32_t rx        = get_arg_val<uint32_t>(rta_base + (10));
    const uint32_t ry        = get_arg_val<uint32_t>(rta_base + (11));
    const uint32_t cx        = get_arg_val<uint32_t>(rta_base + (12));
    const uint32_t cy        = get_arg_val<uint32_t>(rta_base + (13));

    const uint32_t s = m >> 4;
    const uint32_t w1_p0 = 36 * m;
    const uint32_t w2_p0 = 32 * m;

    if constexpr (ROLE == 0) {
        const auto hh = TensorAccessor(h_a, h_addr, BF_PAGE);
        const auto w1 = TensorAccessor(w1_a, w1_addr, B8_PAGE);
        const auto w2 = TensorAccessor(w2_a, w2_addr, B8_PAGE);
        CircularBuffer ca(cb_a), c1(cb_ones), cw1a(cb_w1a), cw2a(cb_w2a), crb(cb_rb), cz(cb_zl);

        // 1. Read row 0 of h[4m..4m+3] (+ 64 B of inj_v if FUSE_INJ) and fill col 0 of cb_ones (32 writes)
        ca.reserve_back(4);
        const uint32_t pa = ca.get_write_ptr();
        {
            for (uint32_t k = 0; k < 4; k++) {
                const uint64_t src = hh.get_noc_addr(4 * m + k);
                noc_async_read(src, pa + k * BF_PAGE, 64);
                noc_async_read(src + 512, pa + k * BF_PAGE + 512, 64);
            }
            uint32_t pinjs = 0;
            if constexpr (FUSE_INJ >= 1) {
                const auto iv = TensorAccessor(iv_a, iv_addr, BF_PAGE);
                CircularBuffer cinjs(cb_injs);
                cinjs.reserve_back(1);
                pinjs = cinjs.get_write_ptr();
                noc_async_read(iv.get_noc_addr(m & 7), pinjs, 64);
            }
            c1.reserve_back(1);
            uint16_t* one16 = reinterpret_cast<uint16_t*>(c1.get_write_ptr());
            #pragma GCC unroll 8
            for (uint32_t r = 0; r < 16; r++) {
                one16[r * 16] = 0x3F80u;
                one16[512 + r * 16] = 0x3F80u;
            }
            asm volatile("" ::: "memory");
            c1.push_back(1);
            noc_async_read_barrier();
            if constexpr (FUSE_INJ >= 1) {
                invalidate_l1_cache();
                const uint16_t vs = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pinjs)[s];
                const uint32_t vpack = (uint32_t(vs) << 16) | uint32_t(vs);
                uint32_t* p32 = reinterpret_cast<uint32_t*>(pinjs);
                #pragma GCC unroll 8
                for (uint32_t i = 0; i < 8; i++) {
                    p32[i] = vpack;
                    p32[128 + i] = vpack;
                }
                asm volatile("" ::: "memory");
                CircularBuffer(cb_injs).push_back(1);
            }
        }
        ca.push_back(4);

        // 2. Read W1a (20 bfp8 tiles = 4 bank-staggered reads of 5 tiles)
        cw1a.reserve_back(20);
        const uint32_t pw1a = cw1a.get_write_ptr();
        {
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t b = (k + m) & 3;
                noc_async_read(w1.get_noc_addr(w1_p0 + b), pw1a + b * 5 * B8_PAGE, 5 * B8_PAGE);
            }
            noc_async_read_barrier();
        }
        cw1a.push_back(20);

        // 3. Prefetch W2a (16 bfp8 tiles) during reduction
        cw2a.reserve_back(16);
        const uint32_t pw2a = cw2a.get_write_ptr();
        const uint32_t b_a0 = (m & 1) ? 4 : 0;
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t b = (k + m) & 3;
            noc_async_read(w2.get_noc_addr(w2_p0 + b_a0 + b), pw2a + b * 4 * B8_PAGE, 4 * B8_PAGE);
        }
        {
            noc_async_read_barrier();
        }
        cw2a.push_back(16);

        // 4. Hidden inside W_ZLWAIT: write h_new row 0 to DRAM h_out (64-B aligned, 512 B/core)
        if constexpr (FUSE_INJ >= 1 && WRITE_H == 1) {
            const auto ho = TensorAccessor(hout_a, hout_addr, BF_PAGE);
            CircularBuffer chw(cb_hw);
            chw.wait_front(4);
            const uint32_t phw = chw.get_read_ptr();
            {
                for (uint32_t k = 0; k < 4; k++) {
                    const uint64_t dst = ho.get_noc_addr(4 * m + k);
                    noc_async_write(phw + k * BF_PAGE, dst, 64);
                    noc_async_write(phw + k * BF_PAGE + 512, dst + 512, 64);
                }
            }
        }

        // 5. Wait for direct hardware-multicast zl[0..7] (544 B/tile) + [v, rq] in cb_zl[8] (sem 1)
        cz.reserve_back(9);
        crb.reserve_back(1);
        volatile tt_l1_ptr uint32_t* sem_zl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        {
            noc_semaphore_wait_min(sem_zl, 1);
        }
        cz.push_back(9);

        // Build cb_rb row 0 while TRISC is already running C_MM2! (0.04 us, 100% hidden)
        invalidate_l1_cache();
        const uint32_t t8_addr = cz.get_read_ptr() + 8 * BF_PAGE;
        const uint16_t rqs = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(t8_addr + 16)[s];
        const uint32_t rqp = (uint32_t(rqs) << 16) | uint32_t(rqs);
        uint32_t* rb32 = reinterpret_cast<uint32_t*>(crb.get_write_ptr());
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; i++) {
            rb32[i] = rqp;
            rb32[128 + i] = rqp;
        }
        asm volatile("" ::: "memory");
        crb.push_back(1);

        if constexpr (FUSE_INJ >= 1 && WRITE_H == 1) {
            noc_async_write_barrier();
            CircularBuffer(cb_hw).pop_front(4);
        }
    } else {
        const auto nw = TensorAccessor(nw_a, nw_addr, BF_PAGE);
        const auto w1 = TensorAccessor(w1_a, w1_addr, B8_PAGE);
        const auto w2 = TensorAccessor(w2_a, w2_addr, B8_PAGE);
        const auto mx = TensorAccessor(mx_a, mx_addr, BF_PAGE);
        CircularBuffer cn(cb_n), cw1b(cb_w1b), cw2b(cb_w2b), cp1(cb_p1), cst(cb_st);
        const uint32_t zl_base = CircularBuffer(cb_zl).get_read_ptr();

        // 1. Read row 0 of nw[4m..4m+3] (+ row 0 of o_prev[4*(m&15)..4*(m&15)+3] if FUSE_INJ)
        cn.reserve_back(4);
        const uint32_t pn = cn.get_write_ptr();
        for (uint32_t k = 0; k < 4; k++) {
            const uint64_t src = nw.get_noc_addr(4 * m + k);
            noc_async_read(src, pn + k * BF_PAGE, 64);
            noc_async_read(src + 512, pn + k * BF_PAGE + 512, 64);
        }
#ifdef HC2_FUSE_AG4
        noc_async_read_barrier();
        cn.push_back(4);

        // Prefetch W1b in parallel with EDM Row-0 AllGather on (9,0..3)!
        cw1b.reserve_back(16);
        const uint32_t pw1b = cw1b.get_write_ptr();
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t b = (k + m) & 3;
            noc_async_read(w1.get_noc_addr(w1_p0 + 4 + b), pw1b + b * 4 * B8_PAGE, 4 * B8_PAGE);
        }

        if constexpr (FUSE_INJ >= 1) {
            volatile tt_l1_ptr uint32_t* sem_ag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_AG));
            noc_semaphore_wait_min(sem_ag, 1);

            const auto oo = TensorAccessor(o_a, o_addr, BF_PAGE);
            CircularBuffer co(cb_o);
            constexpr uint32_t NO = (FUSE_INJ >= 2) ? (4u * FUSE_INJ) : 4u;
            co.reserve_back(NO);
            const uint32_t po = co.get_write_ptr();
            const uint32_t om0 = 4 * (m & 15);
            for (uint32_t s_i = 0; s_i < FUSE_INJ; s_i++) {
                const uint32_t p_off = s_i * 64u + om0;
                const uint32_t dst_b = po + s_i * 4u * BF_PAGE;
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t kk = (k + s) & 3;
                    const uint64_t src = oo.get_noc_addr(p_off + kk);
                    noc_async_read(src, dst_b + kk * BF_PAGE, 64);
                    noc_async_read(src + 512, dst_b + kk * BF_PAGE + 512, 64);
                }
            }
            noc_async_read_barrier();
            co.push_back(NO);
        } else {
            noc_async_read_barrier();
        }
        cw1b.push_back(16);
#else
        {
            if constexpr (FUSE_INJ >= 1) {
                const auto oo = TensorAccessor(o_a, o_addr, BF_PAGE);
                CircularBuffer co(cb_o);
                constexpr uint32_t NO = (FUSE_INJ >= 2) ? (4u * FUSE_INJ) : 4u;
                co.reserve_back(NO);
                const uint32_t po = co.get_write_ptr();
                const uint32_t om0 = 4 * (m & 15);
                for (uint32_t s_i = 0; s_i < FUSE_INJ; s_i++) {
                    const uint32_t p_off = s_i * 64u + om0;
                    const uint32_t dst_b = po + s_i * 4u * BF_PAGE;
                    for (uint32_t k = 0; k < 4; k++) {
                        const uint32_t kk = (k + s) & 3;
                        const uint64_t src = oo.get_noc_addr(p_off + kk);
                        noc_async_read(src, dst_b + kk * BF_PAGE, 64);
                        noc_async_read(src + 512, dst_b + kk * BF_PAGE + 512, 64);
                    }
                }
            }
            noc_async_read_barrier();
        }
        cn.push_back(4);
        if constexpr (FUSE_INJ >= 1) {
            CircularBuffer(cb_o).push_back((FUSE_INJ >= 2) ? (4u * FUSE_INJ) : 4u);
        }

        // 2. Read W1b (16 bfp8 tiles)
        cw1b.reserve_back(16);
        const uint32_t pw1b = cw1b.get_write_ptr();
        {
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t b = (k + m) & 3;
                noc_async_read(w1.get_noc_addr(w1_p0 + 4 + b), pw1b + b * 4 * B8_PAGE, 4 * B8_PAGE);
            }
            noc_async_read_barrier();
        }
        cw1b.push_back(16);
#endif

        // 3. Prefetch W2b (16 bfp8 tiles)
        cw2b.reserve_back(16);
        const uint32_t pw2b = cw2b.get_write_ptr();
        const uint32_t b_b0 = (m & 1) ? 0 : 4;
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t b = (k + m) & 3;
            noc_async_read(w2.get_noc_addr(w2_p0 + b_b0 + b), pw2b + b * 4 * B8_PAGE, 4 * B8_PAGE);
        }

        // 4. Incremental staging of Phase-1 partials to SR[s/2].cb_st[0..9], row = m % 32
        const uint32_t row = m & 31;
        const uint32_t row_off = ((row >= 16) ? 1024 : 0) + (row & 15) * 32;
        const uint32_t st_base = cst.get_write_ptr();
        {
            cp1.wait_front(1);
            noc_async_write(cp1.get_read_ptr(), get_noc_addr(rx, ry, st_base + 9 * BF_PAGE + row_off), 32);
            cp1.pop_front(1);

            cp1.wait_front(4);
            const uint32_t p_hi = cp1.get_read_ptr();
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t src = p_hi + k * BF_PAGE;
                const uint32_t dst = st_base + (5 + k) * BF_PAGE + row_off;
                noc_async_write(src, get_noc_addr(rx, ry, dst), 32);
                noc_async_write(src + 512, get_noc_addr(rx, ry, dst + 512), 32);
            }
            cp1.pop_front(4);

            cp1.wait_front(4);
            const uint32_t p_lo = cp1.get_read_ptr();
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t src = p_lo + k * BF_PAGE;
                const uint32_t dst = st_base + k * BF_PAGE + row_off;
                noc_async_write(src, get_noc_addr(rx, ry, dst), 32);
                noc_async_write(src + 512, get_noc_addr(rx, ry, dst + 512), 32);
            }
            cp1.pop_front(4);

            cp1.wait_front(1);
            const uint32_t p_4 = cp1.get_read_ptr();
            const uint32_t dst4 = st_base + 4 * BF_PAGE + row_off;
            noc_async_write(p_4, get_noc_addr(rx, ry, dst4), 32);
            noc_async_write(p_4 + 512, get_noc_addr(rx, ry, dst4 + 512), 32);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(0)), 1);
            noc_async_atomic_barrier();
            cp1.pop_front(1);
        }

        // 5. Finish W2b prefetch
        {
            noc_async_read_barrier();
        }
        cw2b.push_back(16);

        // 6. Full injb DRAM write ONLY when COMBINE == 1
        if constexpr (COMBINE == 1) {
            const auto ib = TensorAccessor(ib_a, ib_addr, BF_PAGE);
            volatile tt_l1_ptr uint32_t* sem_zl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
            noc_semaphore_wait_min(sem_zl, 1);
            invalidate_l1_cache();
            {
                CircularBuffer cinj(cb_inj);
                const uint32_t v_addr = zl_base + 8 * BF_PAGE;
                const uint16_t vs = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(v_addr)[s];
                const uint32_t vpack = (uint32_t(vs) << 16) | uint32_t(vs);
                cinj.reserve_back(1);
                const uint32_t pinj = cinj.get_write_ptr();
                uint32_t* ip = reinterpret_cast<uint32_t*>(pinj);
                #pragma GCC unroll 8
                for (uint32_t i = 0; i < 512; i++) ip[i] = vpack;
                asm volatile("" ::: "memory");
                for (uint32_t i = 0; i < 4; i++) {
                    noc_async_write(pinj, ib.get_noc_addr(4 * m + i), BF_PAGE);
                }
            }
        }

        // 7. Send p2 row 0 (m >= 16) or combine & write mixed (m < 16)
        CircularBuffer crp(cb_rp);
        crp.reserve_back(12);
        const uint32_t rp_base = crp.get_write_ptr();
        if (m >= 16) {
            CircularBuffer cp2(cb_p2);
            cp2.wait_front(4);
            const uint32_t ps = cp2.get_read_ptr();
            const uint32_t slot = 4 * (s - 1);
            {
                for (uint32_t i = 0; i < 4; i++) {
                    const uint32_t src = ps + i * BF_PAGE;
                    const uint32_t dst = rp_base + (slot + i) * BF_PAGE;
                    noc_async_write(src, get_noc_addr(cx, cy, dst), 32);
                    noc_async_write(src + 512, get_noc_addr(cx, cy, dst + 512), 32);
                }
                noc_async_write_barrier();
            }
            noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(2)), 1);
            noc_async_atomic_barrier();
            cp2.pop_front(4);
        } else {
            volatile tt_l1_ptr uint32_t* sem_rp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
            {
                noc_semaphore_wait_min(sem_rp, 3);
            }
            crp.push_back(12);
            CircularBuffer cm(cb_mix);
            cm.wait_front(4);
            const uint32_t ms = cm.get_read_ptr();
            {
                for (uint32_t i = 0; i < 4; i++) {
                    noc_async_write(ms + i * BF_PAGE, mx.get_noc_addr(4 * m + i), BF_PAGE);
                }
                noc_async_write_barrier();
            }
            cm.pop_front(4);
        }
    }
    }
}
#elif defined(COMPILE_FOR_TRISC)
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// hcfuse2 v4 worker compute (64 worker cores m = 0..63):
//   - Optional Phase 0: fused inject h_new = h_prev + inj_v[s] * o_prev (100% hidden behind W1 DRAM reads)
//   - Row-0 SFPU sigmoid (2 iters, VectorMode::R)

constexpr uint32_t cb_a = 0, cb_n = 1, cb_ones = 2, cb_w1a = 3, cb_w1b = 4;
constexpr uint32_t cb_hm = 5, cb_sq = 6, cb_p1 = 7;
constexpr uint32_t cb_zl = 16, cb_rb = 17, cb_w2a = 18, cb_w2b = 19;
constexpr uint32_t cb_hmr = 20, cb_g = 21, cb_p2 = 22, cb_rp = 23, cb_mix = 24;
constexpr uint32_t cb_o = 26, cb_injs = 27, cb_hnew = 28, cb_hw = 29;

ALWI void sigmoid_row0_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sigmoid,
        (false, DST_ACCUM_MODE, 2 /* 2 iters = even+odd cols of rows 0..3 */),
        idst,
        VectorMode::R));
}

FORCE_INLINE void run_worker_compute(uint32_t rta_base) {
    constexpr uint32_t FUSE_INJ = get_compile_time_arg_val(HC2_WC_CTA_BASE + (0));
    constexpr uint32_t WRITE_H  = get_compile_time_arg_val(HC2_WC_CTA_BASE + (1));
    const uint32_t m = get_arg_val<uint32_t>(rta_base + (0));

    compute_kernel_hw_startup(cb_a, cb_n, cb_hm);
    CircularBuffer ca(cb_a), cn(cb_n), c1(cb_ones), cw1a(cb_w1a), cw1b(cb_w1b);
    CircularBuffer chm(cb_hm), csq(cb_sq), cp1(cb_p1);

    // Optional Phase 0: fused inject h_new = h_prev + v_s * o_prev
    constexpr uint32_t cb_hcur = (FUSE_INJ >= 1) ? cb_hnew : cb_a;
    if constexpr (FUSE_INJ >= 1) {
        CircularBuffer co(cb_o), cinjs(cb_injs), chn(cb_hnew);
        ca.wait_front(4);
        {
            if constexpr (FUSE_INJ >= 2) {
                constexpr uint32_t NO = 4u * FUSE_INJ;
                co.wait_front(NO);
                chm.reserve_back(4);
                pack_reconfig_data_format(cb_hm);
                add_init(cb_o, cb_o, FUSE_INJ > 2);
                tile_regs_acquire();
                for (uint32_t p = 0; p < FUSE_INJ; p += 2) {
                    for (uint32_t k = 0; k < 4; k++) add_tiles(cb_o, cb_o, p * 4 + k, (p + 1) * 4 + k, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hm);
                tile_regs_release();
                chm.push_back(4);
                co.pop_front(NO);

                chm.wait_front(4);
                cinjs.wait_front(1);
                csq.reserve_back(4);
                pack_reconfig_data_format(cb_sq);
                mul_tiles_init(cb_hm, cb_injs);
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hm, cb_injs, k, 0, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
                tile_regs_release();
                csq.push_back(4);
                chm.pop_front(4);
                cinjs.pop_front(1);
            } else {
                co.wait_front(4);
                cinjs.wait_front(1);
                csq.reserve_back(4);
                pack_reconfig_data_format(cb_sq);
                mul_tiles_init(cb_o, cb_injs);
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_o, cb_injs, k, 0, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
                tile_regs_release();
                csq.push_back(4);
                co.pop_front(4);
                cinjs.pop_front(1);
            }

            // Step 0b: cb_hnew (+ cb_hw copy if WRITE_H) = h_prev + cb_sq
            csq.wait_front(4);
            chn.reserve_back(4);
            if constexpr (WRITE_H == 1) {
                CircularBuffer(cb_hw).reserve_back(4);
            }
            add_tiles_init(cb_a, cb_sq, false);
            pack_reconfig_data_format(cb_hnew);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) add_tiles(cb_a, cb_sq, k, k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hnew);
            if constexpr (WRITE_H == 1) {
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hw);
            }
            tile_regs_release();
            chn.push_back(4);
            if constexpr (WRITE_H == 1) {
                CircularBuffer(cb_hw).push_back(4);
            }
            ca.pop_front(4);
            csq.pop_front(4);
        }
    }

    // Phase 1a: hm = h * nw (4 tiles), sq = h * h (4 tiles)
    CircularBuffer ch(cb_hcur);
    ch.wait_front(4);
    cn.wait_front(4);
    {
        chm.reserve_back(4);
        pack_reconfig_data_format(cb_hm);
        mul_tiles_init(cb_hcur, cb_n);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hcur, cb_n, k, k, k);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hm);
        tile_regs_release();
        chm.push_back(4);

        csq.reserve_back(4);
        mul_tiles_init(cb_hcur, cb_hcur);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hcur, cb_hcur, k, k, k);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
        tile_regs_release();
        csq.push_back(4);
    }
    ch.pop_front(4);
    cn.pop_front(4);

    // Phase 1b: ss = sq @ ones -> push 1 tile immediately for staging
    csq.wait_front(4);
    c1.wait_front(1);
    {
        cp1.reserve_back(1);
        reconfig_data_format(cb_ones, cb_sq);
        matmul_init(cb_sq, cb_ones, 0);
        pack_reconfig_data_format(cb_p1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_sq, cb_ones, k, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_p1);
        tile_regs_release();
        cp1.push_back(1);
    }
    csq.pop_front(4);
    c1.pop_front(1);

    // Phase 1c: mm1 (nt=5..8 on cb_w1b -> push 4; nt=0..3 on cb_w1a -> push 4; nt=4 -> push 1)
    chm.wait_front(4);
    cw1b.wait_front(16);
    {
        cp1.reserve_back(4);
        reconfig_data_format(cb_w1b, cb_hm);
        matmul_init(cb_hm, cb_w1b, 0);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; j++) {
            for (uint32_t k = 0; k < 4; k++) {
                matmul_tiles(cb_hm, cb_w1b, k, j * 4 + k, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p1);
        tile_regs_release();
        cp1.push_back(4);
    }
    cw1b.pop_front(16);

    cw1a.wait_front(20);
    {
        cp1.reserve_back(4);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; j++) {
            for (uint32_t k = 0; k < 4; k++) {
                matmul_tiles(cb_hm, cb_w1a, k, j * 4 + k, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p1);
        tile_regs_release();
        cp1.push_back(4);

        cp1.reserve_back(1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; k++) {
            matmul_tiles(cb_hm, cb_w1a, k, 16 + k, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_p1);
        tile_regs_release();
        cp1.push_back(1);
    }
    cw1a.pop_front(20);

    // Phase 2a: g[0..3] = sigmoid(zl[0..7] @ W2[0..3]) in ONE DST acquire
    CircularBuffer cz(cb_zl), cw2a(cb_w2a), cw2b(cb_w2b), cg(cb_g);
    cz.wait_front(9);
    cw2a.wait_front(16);
    cw2b.wait_front(16);
    {
        cg.reserve_back(4);
        reconfig_data_format(cb_w2a, cb_zl);
        matmul_init(cb_zl, cb_w2a, 0);
        pack_reconfig_data_format(cb_g);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 2; j++) {
            for (uint32_t k = 0; k < 8; k++) {
                matmul_tiles(cb_zl, cb_w2a, k, j * 8 + k, j);
            }
        }
        for (uint32_t j = 0; j < 2; j++) {
            for (uint32_t k = 0; k < 8; k++) {
                matmul_tiles(cb_zl, cb_w2b, k, j * 8 + k, 2 + j);
            }
        }
        sigmoid_tile_init();
        for (uint32_t j = 0; j < 4; j++) sigmoid_row0_tile(j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_g);
        tile_regs_release();
        cg.push_back(4);
    }
    cz.pop_front(9);
    cw2a.pop_front(16);
    cw2b.pop_front(16);

    // Phase 2b: hmr[0..3] = hm[0..3] * (0.25 * R_s), then p2[0..3] = g[0..3] * hmr[0..3]
    CircularBuffer crb(cb_rb), chmr(cb_hmr), cp2(cb_p2);
    crb.wait_front(1);
    {
        chmr.reserve_back(4);
        reconfig_data_format(cb_rb, cb_hm);
        mul_tiles_init(cb_hm, cb_rb);
        pack_reconfig_data_format(cb_hmr);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; j++) mul_tiles(cb_hm, cb_rb, j, 0, j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_hmr);
        tile_regs_release();
        chmr.push_back(4);
    }
    chm.pop_front(4);
    crb.pop_front(1);

    cg.wait_front(4);
    chmr.wait_front(4);
    {
        cp2.reserve_back(4);
        mul_tiles_init(cb_g, cb_hmr);
        pack_reconfig_data_format(cb_p2);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; j++) mul_tiles(cb_g, cb_hmr, j, j, j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p2);
        tile_regs_release();
        cp2.push_back(4);
    }
    cg.pop_front(4);
    chmr.pop_front(4);

    // Phase 2c: Combiners (m < 16): mix[0..3] = p2 + rp[0..3] + rp[4..7] + rp[8..11]
    if (m < 16) {
        CircularBuffer crp(cb_rp), cm(cb_mix);
        cp2.wait_front(4);
        crp.wait_front(12);
        {
            cm.reserve_back(4);
            reconfig_data_format(cb_rp, cb_p2);
            add_tiles_init(cb_p2, cb_rp, true);
            pack_reconfig_data_format(cb_mix);
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; i++) add_tiles(cb_p2, cb_rp, i, i, i);
            for (uint32_t i = 0; i < 4; i++) add_tiles(cb_rp, cb_rp, 4 + i, 8 + i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 4; i++) pack_tile(i, cb_mix);
            tile_regs_release();
            cm.push_back(4);
        }
        cp2.pop_front(4);
        crp.pop_front(12);
    }
}
#endif
}  // namespace worke

namespace red {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// hcfuse2 v4 reducer data movement (2 stream-reducer cores rid = 0, 1):
//   - Fast rows-0..1 init of S_2x16 and cb_rrow (32 stores vs 1024 -> 4.4 us faster startup)
//   - Pipelined row-0 Q1 send (576 B vs 18432 B)
//   - Compact 544-B single-packet multicast of zl[0..7] row 0 + v[0..3] + rq[0..3] (544 B vs 16 KB!)
//   - COMBINE == 2: SR[0] writes 64-B compact inj_v to DRAM (eliminates 512 KB worker W_INJB!)

constexpr uint32_t cb_ones = 2, cb_st = 8, cb_r = 9, cb_rrow = 11;
constexpr uint32_t cb_q = 12, cb_q23 = 13, cb_zl_out = 14, cb_rb_out = 15;
constexpr uint32_t cb_zl = 16;

constexpr uint32_t BF_PAGE = 2048;

template <bool EN>
FORCE_INLINE void run_red_dm(uint32_t rta_base) {
    if constexpr (EN) {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(HC2_RD_CTA_BASE + (0));
    constexpr uint32_t COMBINE = get_compile_time_arg_val(HC2_RD_CTA_BASE + (1));
    constexpr auto ib_a        = TensorAccessorArgs<EN ? (HC2_RD_CTA_BASE + 2) : 0>();

    const uint32_t rid = get_arg_val<uint32_t>(rta_base + (0));

    if constexpr (ROLE == 0) {
        // Runtime args: 0: rid, 1..8: all-64 rect A & rect B, 9: sr0_x, 10: sr0_y, 11: ib_add
        const uint32_t wa_x0 = get_arg_val<uint32_t>(rta_base + (1)), wa_y0 = get_arg_val<uint32_t>(rta_base + (2));
        const uint32_t wa_x1 = get_arg_val<uint32_t>(rta_base + (3)), wa_y1 = get_arg_val<uint32_t>(rta_base + (4));
        const uint32_t wb_x0 = get_arg_val<uint32_t>(rta_base + (5)), wb_y0 = get_arg_val<uint32_t>(rta_base + (6));
        const uint32_t wb_x1 = get_arg_val<uint32_t>(rta_base + (7)), wb_y1 = get_arg_val<uint32_t>(rta_base + (8));
        const uint32_t sr0_x = get_arg_val<uint32_t>(rta_base + (9)), sr0_y = get_arg_val<uint32_t>(rta_base + (10));
        const uint32_t ib_addr = get_arg_val<uint32_t>(rta_base + (11));

        const uint32_t wa_n = (wa_x1 - wa_x0 + 1) * (wa_y1 - wa_y0 + 1);
        const uint32_t wb_n = (wb_x1 - wb_x0 + 1) * (wb_y1 - wb_y0 + 1);

        // 1. Build rows 0..1 of S_2x16 in cb_ones (only rows 0..1 are multiplied!)
        CircularBuffer c1(cb_ones), crrow(cb_rrow), cst(cb_st), cr(cb_r), crbo(cb_rb_out);
        CircularBuffer czl_pad(cb_zl);
        c1.reserve_back(1);
        crrow.reserve_back(1);
        crbo.reserve_back(2);
        // Zero SR[0] dual-NOC handoff flags in cb_rb_out[1] + 64..79 before R_Q1WAIT finishes
        if (rid == 0) {
            volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(crbo.get_write_ptr() + BF_PAGE + 64);
            fl[0] = 0; fl[1] = 0; fl[2] = 0; fl[3] = 0;
        }
        uint32_t* o32 = reinterpret_cast<uint32_t*>(c1.get_write_ptr());
        uint32_t* rr32 = reinterpret_cast<uint32_t*>(crrow.get_write_ptr());
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; i++) {
            o32[i] = 0x3F803F80u;        // row 0, cols 0..15 = 1
            o32[8 + i] = 0;              // row 1, cols 0..15 = 0
            o32[128 + i] = 0;            // row 0, cols 16..31 = 0
            o32[128 + 8 + i] = 0x3F803F80u; // row 1, cols 16..31 = 1
        }
        asm volatile("" ::: "memory");
        c1.push_back(1);

        // 2. Wait for 32 workers to stage partials
        cst.reserve_back(10);
        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        {
            noc_semaphore_wait_min(sem0, 32);
        }
        cst.push_back(10);

        // 3. Wait cb_r -> build cb_rrow row 0 & compute rq (0.25*R); SR[1] sends (rq2, rq3) to SR[0]
        uint16_t rq0 = 0, rq1 = 0;
        {
            cr.wait_front(1);
            invalidate_l1_cache();
            volatile tt_l1_ptr uint16_t* r16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cr.get_read_ptr());
            const uint16_t r0 = r16[0];
            const uint16_t r1 = r16[16];
            const uint32_t r0p = (uint32_t(r0) << 16) | uint32_t(r0);
            const uint32_t r1p = (uint32_t(r1) << 16) | uint32_t(r1);
            #pragma GCC unroll 8
            for (uint32_t i = 0; i < 8; i++) {
                rr32[i] = r0p;
                rr32[128 + i] = r1p;
            }
            asm volatile("" ::: "memory");
            rq0 = ((r0 & 0x7F80u) > 0x0100u) ? (r0 - 0x0100u) : 0;
            rq1 = ((r1 & 0x7F80u) > 0x0100u) ? (r1 - 0x0100u) : 0;
            if (rid == 1) {
                const uint32_t p1 = crbo.get_write_ptr() + BF_PAGE;
                volatile tt_l1_ptr uint16_t* dst16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p1);
                dst16[0] = rq0;
                dst16[1] = rq1;
                asm volatile("" ::: "memory");
                noc_async_write(p1, get_noc_addr(sr0_x, sr0_y, p1), 16);
                noc_async_write_barrier();
            }
            crrow.push_back(1);
            cr.pop_front(1);
        }

        // 4. SR[0] only: DUAL-NOC pipelined multicast (NCRISC -> rect A on NOC 1, BRISC -> rect B on NOC 0)!
        if (rid == 0) {
            CircularBuffer czlo(cb_zl_out);
            const uint32_t zdst = czl_pad.get_write_ptr();
            const uint32_t p0 = crbo.get_write_ptr();
            const uint32_t p1 = p0 + BF_PAGE;
            volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1 + 64);
            const uint32_t sx0 = (noc_index == 0) ? wa_x0 : wa_x1;
            const uint32_t sy0 = (noc_index == 0) ? wa_y0 : wa_y1;
            const uint32_t sx1 = (noc_index == 0) ? wa_x1 : wa_x0;
            const uint32_t sy1 = (noc_index == 0) ? wa_y1 : wa_y0;
            {
                // Chunk 0: zl[0..3]
                czlo.wait_front(4);
                const uint32_t s0 = czlo.get_read_ptr();
                fl[0] = s0;
                asm volatile("" ::: "memory");
                noc_async_write_multicast(s0, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst), 4 * BF_PAGE, wa_n);
                czlo.pop_front(4);

                // Chunk 1: zl[4..7]
                czlo.wait_front(4);
                const uint32_t s1 = czlo.get_read_ptr();
                fl[1] = s1;
                asm volatile("" ::: "memory");
                noc_async_write_multicast(s1, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst + 4 * BF_PAGE), 4 * BF_PAGE, wa_n);
                czlo.pop_front(4);

                // Chunk 2: pack v[0..3] (bytes 0..7) + rq[0..3] (bytes 16..23) into 64 B -> multicast to cb_zl[8]!
                volatile tt_l1_ptr uint32_t* d32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p0);
                if constexpr (COMBINE > 0) {
                    czlo.wait_front(1);
                    invalidate_l1_cache();
                    const volatile tt_l1_ptr uint32_t* v32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(czlo.get_read_ptr());
                    d32[0] = v32[0];
                    d32[1] = v32[1];
                    czlo.pop_front(1);
                }
                volatile tt_l1_ptr uint16_t* d16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p0 + 16);
                const volatile tt_l1_ptr uint16_t* r23 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(p1);
                d16[0] = rq0;
                d16[1] = rq1;
                d16[2] = r23[0];
                d16[3] = r23[1];
                asm volatile("" ::: "memory");
                fl[2] = p0;
                asm volatile("" ::: "memory");

                noc_async_write_multicast(p0, get_noc_multicast_addr(sx0, sy0, sx1, sy1, zdst + 8 * BF_PAGE), 64, wa_n);
                noc_async_write_barrier();

                const uint32_t sem1_addr = get_semaphore(1);
                const uint32_t one_addr = get_semaphore(2);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = 1;
                noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(sx0, sy0, sx1, sy1, sem1_addr), wa_n);
                noc_async_write_barrier();

                // COMBINE == 2: stripe 64-B inj_v across all 8 DRAM banks (pages 0..7) so 64 consumers never contend!
                if constexpr (COMBINE == 2) {
                    const auto ib = TensorAccessor(ib_a, ib_addr, BF_PAGE);
                    for (uint32_t b = 0; b < 8; b++) {
                        noc_async_write(p0, ib.get_noc_addr(b), 64);
                    }
                    noc_async_write_barrier();
                }
            }
        }
    } else {
        if (rid == 1) {
            const uint32_t sr0_x = get_arg_val<uint32_t>(rta_base + (1));
            const uint32_t sr0_y = get_arg_val<uint32_t>(rta_base + (2));
            CircularBuffer cq(cb_q), cq23(cb_q23);
            const uint32_t qdst = cq23.get_write_ptr();
            // Pipelined 4 + 4 (+ 1) full-chunk writes (only 3 NOC descriptors, overlapped with RC_QMM!)
            cq.wait_front(4);
            {
                noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst), 4 * BF_PAGE);
                cq.pop_front(4);

                cq.wait_front(4);
                noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst + 4 * BF_PAGE), 4 * BF_PAGE);
                cq.pop_front(4);

                if constexpr (COMBINE > 0) {
                    cq.wait_front(1);
                    noc_async_write(cq.get_read_ptr(), get_noc_addr(sr0_x, sr0_y, qdst + 8 * BF_PAGE), 64);
                    cq.pop_front(1);
                }
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(sr0_x, sr0_y, get_semaphore(1)), 1);
                noc_async_atomic_barrier();
            }
        } else {
            const uint32_t wb_x0 = get_arg_val<uint32_t>(rta_base + (3)), wb_y0 = get_arg_val<uint32_t>(rta_base + (4));
            const uint32_t wb_x1 = get_arg_val<uint32_t>(rta_base + (5)), wb_y1 = get_arg_val<uint32_t>(rta_base + (6));
            const uint32_t wb_n = (wb_x1 - wb_x0 + 1) * (wb_y1 - wb_y0 + 1);
            CircularBuffer cq23(cb_q23), crbo(cb_rb_out), czl_pad(cb_zl);
            constexpr uint32_t NQ = (COMBINE > 0) ? 9 : 8;
            cq23.reserve_back(NQ);
            volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
            {
                noc_semaphore_wait_min(sem1, 1);
            }
            cq23.push_back(NQ);

            // SR[0] BRISC: multicast rect B on NOC 1 in parallel with NCRISC's rect A on NOC 0!
            // On Blackhole NOC 1, multicast rect must be (max_x, max_y, min_x, min_y).
            const uint32_t bx0 = (noc_index == 0) ? wb_x0 : wb_x1;
            const uint32_t by0 = (noc_index == 0) ? wb_y0 : wb_y1;
            const uint32_t bx1 = (noc_index == 0) ? wb_x1 : wb_x0;
            const uint32_t by1 = (noc_index == 0) ? wb_y1 : wb_y0;
            const uint32_t zdst = czl_pad.get_write_ptr();
            const uint32_t p1 = crbo.get_write_ptr() + BF_PAGE;
            volatile tt_l1_ptr uint32_t* fl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1 + 64);
            {
                uint32_t s0 = 0;
                do { invalidate_l1_cache(); s0 = fl[0]; } while (s0 == 0);
                noc_async_write_multicast(s0, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst), 4 * BF_PAGE, wb_n);

                uint32_t s1 = 0;
                do { invalidate_l1_cache(); s1 = fl[1]; } while (s1 == 0);
                noc_async_write_multicast(s1, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst + 4 * BF_PAGE), 4 * BF_PAGE, wb_n);

                uint32_t p0 = 0;
                do { invalidate_l1_cache(); p0 = fl[2]; } while (p0 == 0);
                noc_async_write_multicast(p0, get_noc_multicast_addr(bx0, by0, bx1, by1, zdst + 8 * BF_PAGE), 64, wb_n);
                noc_async_write_barrier();

                const uint32_t sem1_addr = get_semaphore(1);
                const uint32_t one_addr = p1 + 80;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = 1;
                asm volatile("" ::: "memory");
                noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, sem1_addr), wb_n);
                noc_async_write_barrier();
            }
        }
    }
    }
}
#elif defined(COMPILE_FOR_TRISC)
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// hcfuse2 v4 reducer compute (2 stream-reducer cores rid = 0, 1):
//   - Row-0/1 SFPU (2 iters, VectorMode::R)
//   - Pipelined cb_q pushes (4 + 4 + 1) so SR[1] BRISC sends Q_23 while next tiles compute
//   - Skips t=8 inject tile when COMBINE == 0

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

FORCE_INLINE void run_red_compute(uint32_t rta_base) {
    constexpr uint32_t INV_N    = get_compile_time_arg_val(HC2_RC_CTA_BASE + (0));
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(HC2_RC_CTA_BASE + (1));
    constexpr uint32_t COMBINE  = get_compile_time_arg_val(HC2_RC_CTA_BASE + (2));
    const uint32_t rid = get_arg_val<uint32_t>(rta_base + (0));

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
#endif
}  // namespace red

}  // namespace stage_hc2
