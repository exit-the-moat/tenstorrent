#pragma once
// Auto-wrapped exact M<=8 rt9m8 stage header (from bsfp4/kernels/rt9m8_dm.cpp + rt9m8_compute.cpp)
// Static disjoint CBs (RT9M8_CB_OFF=17 -> 17..34) & Semaphores (RT9M8_SEM_OFF=10 -> 10..13).
#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#elif defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/dataflow/circular_buffer.h"
#endif

#if defined(COMPILE_FOR_TRISC)
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void rt9_add_rows07() {
#pragma GCC unroll 4
    for (int s = 0; s < 4; s++) {
        sfpi::vFloat a0 = sfpi::dst_reg[s],     b0 = sfpi::dst_reg[32 + s]; sfpi::dst_reg[s]     = a0 + b0;
        sfpi::vFloat a1 = sfpi::dst_reg[8 + s], b1 = sfpi::dst_reg[40 + s]; sfpi::dst_reg[8 + s] = a1 + b1;
    }
}
inline void rt9_mul_col0_7() {
    sfpi::vFloat a0 = sfpi::dst_reg[0], b0 = sfpi::dst_reg[32]; sfpi::dst_reg[0] = a0 * b0;
    sfpi::vFloat a1 = sfpi::dst_reg[1], b1 = sfpi::dst_reg[33]; sfpi::dst_reg[1] = a1 * b1;
}
}  // namespace ckernel::sfpu
#endif
#endif

#ifndef RT9M8_CB_OFF
#define RT9M8_CB_OFF 17
#endif
#ifndef RT9M8_SEM_OFF
#define RT9M8_SEM_OFF 10
#endif
#ifndef RT9M8_DM_CTA_BASE
#define RT9M8_DM_CTA_BASE 0
#endif
#ifndef RT9M8_CP_CTA_BASE
#define RT9M8_CP_CTA_BASE 0
#endif

namespace stage_rt9m8 {

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
// SPDX-License-Identifier: Apache-2.0
// Q4_RT9_M8 (72 cores = 9x8): single-program fused M<=8 Router9 Matmul ([M,2048]@[2048,288])
// + 64-way parallel Top-8 + 8-way parallel Merge/Softmax/Sigmoid(col 256) -> L1 ids & wts for ExpertMMVQ4/ExpertMMVFSQ4!

constexpr uint32_t cb_a0 = RT9M8_CB_OFF + 0, cb_a1 = RT9M8_CB_OFF + 1, cb_w0 = RT9M8_CB_OFF + 2, cb_w1 = RT9M8_CB_OFF + 3, cb_p = RT9M8_CB_OFF + 4;
constexpr uint32_t cb_kred = RT9M8_CB_OFF + 5, cb_sum = RT9M8_CB_OFF + 6, cb_logits = RT9M8_CB_OFF + 7, cb_idx = RT9M8_CB_OFF + 8;
constexpr uint32_t cb_x = RT9M8_CB_OFF + 9, cb_m = RT9M8_CB_OFF + 10, cb_ones = RT9M8_CB_OFF + 11, cb_e = RT9M8_CB_OFF + 12;
constexpr uint32_t cb_g = RT9M8_CB_OFF + 14, cb_gs = RT9M8_CB_OFF + 15, cb_out = RT9M8_CB_OFF + 16, cb_wts = RT9M8_CB_OFF + 17;

#ifndef RT9_K_OUT
#define RT9_K_OUT 9
#endif
constexpr uint32_t K_OUT = RT9_K_OUT;
constexpr uint32_t BF_PAGE = 2048;
constexpr uint32_t FP_PAGE = 4096;
#ifdef RT9_A_BF8
constexpr uint32_t XM_PAGE = 1088;
#else
constexpr uint32_t XM_PAGE = BF_PAGE;
#endif

inline void scan_row32(uint32_t addr_f0, uint32_t addr_f1, uint32_t nt,
                       uint32_t best_key[8], uint32_t best_id[8], uint16_t best_raw[8], uint32_t& kth) {
    constexpr uint32_t K = 8;
    for (uint32_t j = 0; j < K; j++) { best_key[j] = 0; best_id[j] = 0; best_raw[j] = 0; }
    kth = 0;
    auto scan16 = [&](const volatile tt_l1_ptr uint32_t* wp, uint32_t e_base) {
        for (uint32_t i = 0; i < 8; i++) {
            const uint32_t pair = wp[i];
            for (uint32_t h = 0; h < 2; h++) {
                const uint32_t u = h ? (pair >> 16) : (pair & 0xFFFFu);
                const uint32_t key = ((u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u)) + 1;
                if (key <= kth) continue;
                const uint32_t e = e_base + 2 * i + h;
                uint32_t j = K - 1;
                while (j > 0 && key > best_key[j - 1]) {
                    best_key[j] = best_key[j - 1];
                    best_id[j] = best_id[j - 1];
                    best_raw[j] = best_raw[j - 1];
                    j--;
                }
                best_key[j] = key;
                best_id[j] = e;
                best_raw[j] = static_cast<uint16_t>(u);
                kth = best_key[K - 1];
            }
        }
    };
    scan16(reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(addr_f0), nt * 32);
    scan16(reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(addr_f1), nt * 32 + 16);
}

FORCE_INLINE void run_dm(uint32_t rta_base, uint32_t crta_base) {
    constexpr uint32_t ROLE     = get_compile_time_arg_val(RT9M8_DM_CTA_BASE + (0));
    constexpr uint32_t WPAGE    = get_compile_time_arg_val(RT9M8_DM_CTA_BASE + (1));
    constexpr uint32_t KS       = get_compile_time_arg_val(RT9M8_DM_CTA_BASE + (2));  // 8
    constexpr uint32_t M        = get_compile_time_arg_val(RT9M8_DM_CTA_BASE + (3));  // 1..8
    constexpr uint32_t ID_BYTES = get_compile_time_arg_val(RT9M8_DM_CTA_BASE + (4));  // pad32(9*M)*2
    constexpr uint32_t NWT      = get_compile_time_arg_val(RT9M8_DM_CTA_BASE + (5));  // ceil(9*M/32)
    constexpr uint32_t HALF     = 32 / KS;
    constexpr uint32_t XBYTES   = ((M * 32 + 63) / 64) * 64;
    constexpr uint32_t KBYTES   = M * 32;

    constexpr auto xm_a  = TensorAccessorArgs<RT9M8_DM_CTA_BASE + 6>();
    constexpr auto w_a   = TensorAccessorArgs<xm_a.next_compile_time_args_offset()>();
    constexpr auto val_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto idx_a = TensorAccessorArgs<val_a.next_compile_time_args_offset()>();

    const uint32_t xm_addr  = get_common_arg_val<uint32_t>(crta_base + (0));
    const uint32_t w_addr   = get_common_arg_val<uint32_t>(crta_base + (1));
    const uint32_t val_addr = get_common_arg_val<uint32_t>(crta_base + (2));
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(crta_base + (3));
    // Common RTAs:
    //   [4..19] : (x, y) of reducer cores (0, 0) .. (7, 0)
    //   [20..27]: y coord of rows ks = 0..7 (all cores in col nt share x = rx)

    const uint32_t nt = get_arg_val<uint32_t>(rta_base + (0));
    const uint32_t ks = get_arg_val<uint32_t>(rta_base + (1));
    const uint32_t rx = get_arg_val<uint32_t>(rta_base + (2));
    const uint32_t ry = get_arg_val<uint32_t>(rta_base + (3));

    const auto xm = TensorAccessor(xm_a, xm_addr, XM_PAGE);
    const auto ww = TensorAccessor(w_a, w_addr, WPAGE);

    CircularBuffer ckred(cb_kred), clog(cb_logits);
    ckred.reserve_back(KS - 1);
    clog.reserve_back(1);
    const uint32_t kred_l1   = ckred.get_write_ptr();
    const uint32_t logits_l1 = clog.get_write_ptr();

    const uint32_t swap = ks & 1;
    const uint32_t k_base = ks * (2 * HALF);
    const uint32_t my_off = (ROLE ^ swap) ? HALF : 0;
    const uint32_t my_k0  = k_base + my_off;

    if constexpr (ROLE == 0) {
        CircularBuffer ca(cb_a0), cw(cb_w0);
        ca.reserve_back(HALF);
        cw.reserve_back(HALF);
        const uint32_t pa = ca.get_write_ptr();
        const uint32_t pw = cw.get_write_ptr();
        const uint32_t w_base = nt * 64 + my_k0;
        for (uint32_t i = 0; i < HALF; i++) {
            const uint64_t src = xm.get_noc_addr(my_k0 + i);
#ifdef RT9_A_BF8
            noc_async_read(src, pa + i * 1088u, 1088u);
#else
            noc_async_read(src, pa + i * BF_PAGE, XBYTES);
            noc_async_read(src + 512, pa + i * BF_PAGE + 512, XBYTES);
#endif
        }
        for (uint32_t i = 0; i < HALF; i++) {
            const uint32_t ii = (i + nt + ks) & (HALF - 1);
            noc_async_read(ww.get_noc_addr(w_base + ii), pw + ii * WPAGE, WPAGE);
        }
        noc_async_read_barrier();
        ca.push_back(HALF);
        cw.push_back(HALF);

        if (ks == 0 && nt < M) {
            CircularBuffer cones(cb_ones);
            cones.reserve_back(1);
            const uint32_t po = cones.get_write_ptr();
            const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
            for (uint32_t z = 0; z < BF_PAGE; z += 512) noc_async_read(zeros, po + z, 512);
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(po);
            for (uint32_t r = 0; r < 8; r++) {
                o32[r * 8 + 0] = 0x3F803F80u;
                o32[r * 8 + 1] = 0x3F803F80u;
                o32[r * 8 + 2] = 0x3F803F80u;
                o32[r * 8 + 3] = 0x3F803F80u;
            }
            asm volatile("fence" ::: "memory");
            cones.push_back(1);
        }
        if (ks == 0 && nt == 0) {
            CircularBuffer cwts(cb_wts);
            cwts.reserve_back(NWT);
            const uint32_t pwts = cwts.get_write_ptr();
            const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
            for (uint32_t z = 0; z < NWT * FP_PAGE; z += 512) noc_async_read(zeros, pwts + z, 512);
            noc_async_read_barrier();
            cwts.push_back(NWT);
        }
    } else {
        CircularBuffer ca(cb_a1), cw(cb_w1), cp(cb_p);
        ca.reserve_back(HALF);
        cw.reserve_back(HALF);
        const uint32_t pa = ca.get_write_ptr();
        const uint32_t pw = cw.get_write_ptr();
        const uint32_t w_base = nt * 64 + my_k0;
        for (uint32_t i = 0; i < HALF; i++) {
            const uint64_t src = xm.get_noc_addr(my_k0 + i);
#ifdef RT9_A_BF8
            noc_async_read(src, pa + i * 1088u, 1088u);
#else
            noc_async_read(src, pa + i * BF_PAGE, XBYTES);
            noc_async_read(src + 512, pa + i * BF_PAGE + 512, XBYTES);
#endif
        }
        for (uint32_t i = 0; i < HALF; i++) {
            const uint32_t ii = (i + nt + ks) & (HALF - 1);
            noc_async_read(ww.get_noc_addr(w_base + ii), pw + ii * WPAGE, WPAGE);
        }
        noc_async_read_barrier();
        ca.push_back(HALF);
        cw.push_back(HALF);

        if (ks > 0) {
            cp.wait_front(1);
            const uint32_t pp = cp.get_read_ptr();
            const uint32_t slot_off = (ks - 1) * BF_PAGE;
            noc_async_write(pp, get_noc_addr(rx, ry, kred_l1 + slot_off), KBYTES);
            if (nt < 8) {
                noc_async_write(pp + 512, get_noc_addr(rx, ry, kred_l1 + slot_off + 512), KBYTES);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(RT9M8_SEM_OFF + (0))), 1);
            noc_async_atomic_barrier();
            cp.pop_front(1);

            if (nt < 8 && ks < M) {
                volatile tt_l1_ptr uint32_t* sem3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RT9M8_SEM_OFF + (3)));
                noc_semaphore_wait(sem3, 1);
                invalidate_l1_cache();

                uint32_t best_key[8], best_id[8], kth = 0;
                uint16_t best_raw[8];
                scan_row32(logits_l1 + 0, logits_l1 + 32, nt, best_key, best_id, best_raw, kth);

                const uint32_t stg = logits_l1 + 64;
                volatile tt_l1_ptr uint32_t* out_pk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg);
                for (uint32_t j = 0; j < 8; j++) out_pk[j] = (static_cast<uint32_t>(best_raw[j]) << 16) | best_id[j];
                asm volatile("fence" ::: "memory");

                const uint32_t tx = get_common_arg_val<uint32_t>(crta_base + (4 + 2 * ks));
                const uint32_t ty = get_common_arg_val<uint32_t>(crta_base + (5 + 2 * ks));
                noc_async_write(stg, get_noc_addr(tx, ty, logits_l1 + nt * 32), 32);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(tx, ty, get_semaphore(RT9M8_SEM_OFF + (1))), 1);
                noc_async_atomic_barrier();
            }
            return;
        }

        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RT9M8_SEM_OFF + (0)));
        noc_semaphore_wait(sem0, KS - 1);
        ckred.push_back(KS - 1);

        CircularBuffer csum(cb_sum);
        csum.wait_front(1);
        const uint32_t ps = csum.get_read_ptr();

        if (nt == 8) {
            invalidate_l1_cache();
            for (uint32_t t = 0; t < M; t++) {
                const uint32_t tx = get_common_arg_val<uint32_t>(crta_base + (4 + 2 * t));
                const uint32_t ty = get_common_arg_val<uint32_t>(crta_base + (5 + 2 * t));
                noc_async_write(ps + t * 32, get_noc_addr(tx, ty, logits_l1 + 256), 16);
            }
            noc_async_write_barrier();
            for (uint32_t t = 0; t < M; t++) {
                const uint32_t tx = get_common_arg_val<uint32_t>(crta_base + (4 + 2 * t));
                const uint32_t ty = get_common_arg_val<uint32_t>(crta_base + (5 + 2 * t));
                noc_semaphore_inc(get_noc_addr(tx, ty, get_semaphore(RT9M8_SEM_OFF + (1))), 1);
            }
            noc_async_atomic_barrier();
            csum.pop_front(1);
            return;
        }

        for (uint32_t t = 1; t < M; t++) {
            const uint32_t wy = get_common_arg_val<uint32_t>(crta_base + (20 + t));
            noc_async_write(ps + t * 32,       get_noc_addr(rx, wy, logits_l1 + 0),  32);
            noc_async_write(ps + 512 + t * 32, get_noc_addr(rx, wy, logits_l1 + 32), 32);
        }
        noc_async_write_barrier();
        for (uint32_t t = 1; t < M; t++) {
            const uint32_t wy = get_common_arg_val<uint32_t>(crta_base + (20 + t));
            noc_semaphore_inc(get_noc_addr(rx, wy, get_semaphore(RT9M8_SEM_OFF + (3))), 1);
        }
        noc_async_atomic_barrier();

        invalidate_l1_cache();
        uint32_t my_key[8], my_id[8], my_kth = 0;
        uint16_t my_raw[8];
        scan_row32(ps, ps + 512, nt, my_key, my_id, my_raw, my_kth);
        csum.pop_front(1);

        if (nt > 0) {
            const uint32_t stg = logits_l1 + 512;
            volatile tt_l1_ptr uint32_t* out_pk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg);
            for (uint32_t j = 0; j < 8; j++) out_pk[j] = (static_cast<uint32_t>(my_raw[j]) << 16) | my_id[j];
            asm volatile("fence" ::: "memory");
            const uint32_t c0x = get_common_arg_val<uint32_t>(crta_base + (4));
            const uint32_t c0y = get_common_arg_val<uint32_t>(crta_base + (5));
            noc_async_write(stg, get_noc_addr(c0x, c0y, logits_l1 + nt * 32), 32);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(c0x, c0y, get_semaphore(RT9M8_SEM_OFF + (1))), 1);
            noc_async_atomic_barrier();
        }

        if (nt >= M) return;

        CircularBuffer cx(cb_x), cm(cb_m), cg(cb_g), cgs(cb_gs), cout(cb_out);
        cx.reserve_back(1);
        cm.reserve_back(1);
        cg.reserve_back(1);

        volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RT9M8_SEM_OFF + (1)));
        noc_semaphore_wait(sem1, nt == 0 ? 8u : 9u);
        invalidate_l1_cache();

        const uint16_t g_raw = *reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(logits_l1 + 256);
        volatile tt_l1_ptr uint16_t* g16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cg.get_write_ptr());
        g16[0] = g_raw;
        asm volatile("fence" ::: "memory");
        cg.push_back(1);

        if (nt > 0) {
            for (uint32_t j = 0; j < 8; j++) { my_key[j] = 0; my_id[j] = 0; my_raw[j] = 0; }
            my_kth = 0;
        }
        const volatile tt_l1_ptr uint32_t* all_pk = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(logits_l1);
        const uint32_t b_start = (nt == 0) ? 1u : 0u;
        for (uint32_t b = b_start; b < 8; b++) {
            const volatile tt_l1_ptr uint32_t* blk = all_pk + b * 8;
            for (uint32_t i = 0; i < 8; i++) {
                const uint32_t pk = blk[i];
                const uint32_t u = pk >> 16;
                const uint32_t key = ((u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u)) + 1;
                if (key <= my_kth) break;
                const uint32_t e = pk & 0xFFFFu;
                uint32_t j = 7;
                while (j > 0 && key > my_key[j - 1]) {
                    my_key[j] = my_key[j - 1];
                    my_id[j] = my_id[j - 1];
                    my_raw[j] = my_raw[j - 1];
                    j--;
                }
                my_key[j] = key;
                my_id[j] = e;
                my_raw[j] = static_cast<uint16_t>(u);
                my_kth = my_key[7];
            }
        }

        volatile tt_l1_ptr uint16_t* x16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cx.get_write_ptr());
        volatile tt_l1_ptr uint16_t* m16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cm.get_write_ptr());
        const uint16_t mx_raw = my_raw[0];
        for (uint32_t j = 0; j < 8; j++) { x16[j] = my_raw[j]; m16[j] = mx_raw; }
        for (uint32_t j = 8; j < 16; j++) { x16[j] = 0; m16[j] = 0; }
        for (uint32_t j = 0; j < 16; j++) { x16[256 + j] = 0; m16[256 + j] = 0; }
        asm volatile("fence" ::: "memory");
        cx.push_back(1);
        cm.push_back(1);

        cout.wait_front(1);
        cgs.wait_front(1);
        invalidate_l1_cache();
        const uint16_t gsig = *reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cgs.get_read_ptr());
        const volatile tt_l1_ptr uint16_t* v16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cout.get_read_ptr());

        const uint32_t pkt_off = 1024 + nt * 64;
        volatile tt_l1_ptr uint16_t* pkt_id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(logits_l1 + pkt_off);
        volatile tt_l1_ptr uint32_t* pkt_wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(logits_l1 + pkt_off + 24);
        for (uint32_t j = 0; j < 8; j++) {
            pkt_id[j] = static_cast<uint16_t>(my_id[j]);
            pkt_wt[j] = static_cast<uint32_t>(v16[j]) << 16;
        }
        pkt_id[8] = 256u;
        pkt_wt[8] = static_cast<uint32_t>(gsig) << 16;
        asm volatile("fence" ::: "memory");
        cgs.pop_front(1);
        cout.pop_front(1);

        if (nt > 0) {
            const uint32_t c0x = get_common_arg_val<uint32_t>(crta_base + (4));
            const uint32_t c0y = get_common_arg_val<uint32_t>(crta_base + (5));
            noc_async_write(logits_l1 + pkt_off, get_noc_addr(c0x, c0y, logits_l1 + pkt_off), 64);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(c0x, c0y, get_semaphore(RT9M8_SEM_OFF + (2))), 1);
            noc_async_atomic_barrier();
            return;
        }

        CircularBuffer ci(cb_idx), cwts(cb_wts);
        ci.reserve_back(1);
        const uint32_t ip = ci.get_write_ptr();
        volatile tt_l1_ptr uint16_t* iw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ip);
        for (uint32_t i = 0; i < ID_BYTES / 2; i++) iw[i] = 0;

        if constexpr (M > 1) {
            volatile tt_l1_ptr uint32_t* sem2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RT9M8_SEM_OFF + (2)));
            noc_semaphore_wait(sem2, M - 1);
            invalidate_l1_cache();
        }
        cwts.wait_front(NWT);
        const uint32_t wp = cwts.get_read_ptr();

        for (uint32_t t = 0; t < M; t++) {
            const uint32_t po = logits_l1 + 1024 + t * 64;
            const volatile tt_l1_ptr uint16_t* pid = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(po);
            const volatile tt_l1_ptr uint32_t* pwt = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(po + 24);
            for (uint32_t k = 0; k < K_OUT; k++) {
                const uint32_t s = t * K_OUT + k;
                iw[s] = pid[k];
                const uint32_t q = s >> 5, r = s & 31;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wp + q * FP_PAGE + (r >> 4) * 2048 + (r & 15) * 64) = pwt[k];
            }
        }
        asm volatile("fence" ::: "memory");

        const auto idx_acc = TensorAccessor(idx_a, idx_addr, ID_BYTES);
        const auto val_acc = TensorAccessor(val_a, val_addr, FP_PAGE);
        noc_async_write(ip, idx_acc.get_noc_addr(0), ID_BYTES);
        for (uint32_t q = 0; q < NWT; q++) {
            noc_async_write(wp + q * FP_PAGE, val_acc.get_noc_addr(q), FP_PAGE);
        }
        noc_async_write_barrier();
        cwts.pop_front(NWT);
    }
}
#elif defined(COMPILE_FOR_TRISC)
// SPDX-License-Identifier: Apache-2.0
// Q4_RT9_M8 compute (72 cores = 9x8): matmul + 8-row K-red + M-core parallel sigmoid & softmax!



constexpr uint32_t cb_a0 = RT9M8_CB_OFF + 0, cb_a1 = RT9M8_CB_OFF + 1, cb_w0 = RT9M8_CB_OFF + 2, cb_w1 = RT9M8_CB_OFF + 3, cb_p = RT9M8_CB_OFF + 4;
constexpr uint32_t cb_kred = RT9M8_CB_OFF + 5, cb_sum = RT9M8_CB_OFF + 6;
constexpr uint32_t cb_x = RT9M8_CB_OFF + 9, cb_m = RT9M8_CB_OFF + 10, cb_ones = RT9M8_CB_OFF + 11, cb_e = RT9M8_CB_OFF + 12;
constexpr uint32_t cb_g = RT9M8_CB_OFF + 14, cb_gs = RT9M8_CB_OFF + 15, cb_out = RT9M8_CB_OFF + 16;

#define RT9_SIG_R(IDX) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, DST_ACCUM_MODE, 2), IDX, VectorMode::R)))

FORCE_INLINE void run_compute(uint32_t rta_base, uint32_t crta_base) {
    constexpr uint32_t KS   = get_compile_time_arg_val(RT9M8_CP_CTA_BASE + (0));
    constexpr uint32_t M    = get_compile_time_arg_val(RT9M8_CP_CTA_BASE + (1));
    constexpr uint32_t HALF = 32 / KS;
    const uint32_t nt = get_arg_val<uint32_t>(rta_base + (0));
    const uint32_t ks = get_arg_val<uint32_t>(rta_base + (1));

    compute_kernel_hw_startup(cb_w0, cb_a0, cb_p);
    matmul_init(cb_a0, cb_w0, 0);
    CircularBuffer ca0(cb_a0), ca1(cb_a1), cw0(cb_w0), cw1(cb_w1), cp(cb_p);

    ca0.wait_front(HALF); cw0.wait_front(HALF);
    tile_regs_acquire();
    for (uint32_t i = 0; i < HALF; i++) matmul_tiles(cb_a0, cb_w0, i, i, 0);
    ca1.wait_front(HALF); cw1.wait_front(HALF);
    for (uint32_t i = 0; i < HALF; i++) matmul_tiles(cb_a1, cb_w1, i, i, 0);
    ca0.pop_front(HALF); cw0.pop_front(HALF);
    ca1.pop_front(HALF); cw1.pop_front(HALF);

    if (ks > 0) {
        tile_regs_commit();
        tile_regs_wait();
        cp.reserve_back(1);
        pack_reconfig_data_format(cb_p);
        pack_tile(0, cb_p);
        tile_regs_release();
        cp.push_back(1);
        return;
    }

    CircularBuffer ckred(cb_kred), csum(cb_sum);
    ckred.wait_front(KS - 1);
    reconfig_data_format_srca(cb_kred);
    copy_tile_init(cb_kred);
    for (uint32_t j = 0; j < KS - 1; j++) {
        copy_tile(cb_kred, j, 1);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rt9_add_rows07, 0, VectorMode::RC_custom)));
    }
    tile_regs_commit();
    tile_regs_wait();
    csum.reserve_back(1);
    pack_reconfig_data_format(cb_sum);
    pack_tile(0, cb_sum);
    tile_regs_release();
    csum.push_back(1);
    ckred.pop_front(KS - 1);

    if (nt >= M) return;

    CircularBuffer cg(cb_g), cgs(cb_gs), cx(cb_x), cm(cb_m), cones(cb_ones), ce(cb_e), cout(cb_out);

    cg.wait_front(1);
    cgs.reserve_back(1);
    reconfig_data_format_srca(cb_g);
    copy_tile_init(cb_g);
    tile_regs_acquire();
    copy_tile(cb_g, 0, 0);
    sigmoid_tile_init();
    RT9_SIG_R(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_gs);
    tile_regs_release();
    cgs.push_back(1);
    cg.pop_front(1);

    cx.wait_front(1); cm.wait_front(1);
    ce.reserve_back(1);
    reconfig_data_format(cb_x, cb_m);
    sub_tiles_init(cb_x, cb_m);
    tile_regs_acquire();
    sub_tiles(cb_x, cb_m, 0, 0, 0);
    exp_tile_init();
    exp_tile(0, VectorMode::R);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_e);
    tile_regs_release();
    ce.push_back(1);
    cx.pop_front(1); cm.pop_front(1);

    cones.wait_front(1); ce.wait_front(1);
    cout.reserve_back(1);
    reconfig_data_format(cb_e, cb_ones);
    matmul_init(cb_e, cb_ones, 0);
    tile_regs_acquire();
    matmul_tiles(cb_e, cb_ones, 0, 0, 0);
    recip_tile_init();
    recip_tile(0, VectorMode::R);
    copy_tile_init(cb_e);
    copy_tile(cb_e, 0, 1);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rt9_mul_col0_7, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cout.push_back(1);
    ce.pop_front(1); cones.pop_front(1);
}
#endif

}  // namespace stage_rt9m8
