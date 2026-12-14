#pragma once
// Auto-wrapped 100% exact B=1 rt9 stage header (from rt9_dm.cpp, rt9_compute.cpp)
// Preserves all SFPU/LLK/NoC math verbatim; isolated in namespace stage_rt9.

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
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/dataflow/circular_buffer.h"
#endif

#if defined(COMPILE_FOR_TRISC)
#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void rt9_add_row0() {
    sfpi::vFloat a0 = sfpi::dst_reg[0], b0 = sfpi::dst_reg[32]; sfpi::dst_reg[0] = a0 + b0;
    sfpi::vFloat a1 = sfpi::dst_reg[1], b1 = sfpi::dst_reg[33]; sfpi::dst_reg[1] = a1 + b1;
    sfpi::vFloat a8 = sfpi::dst_reg[8], b8 = sfpi::dst_reg[40]; sfpi::dst_reg[8] = a8 + b8;
    sfpi::vFloat a9 = sfpi::dst_reg[9], b9 = sfpi::dst_reg[41]; sfpi::dst_reg[9] = a9 + b9;
}
inline void rt9_mul_col0_7() {
    sfpi::vFloat a0 = sfpi::dst_reg[0], b0 = sfpi::dst_reg[32]; sfpi::dst_reg[0] = a0 * b0;
    sfpi::vFloat a1 = sfpi::dst_reg[1], b1 = sfpi::dst_reg[33]; sfpi::dst_reg[1] = a1 * b1;
}
}
#endif
#endif

#ifndef RT9_DM_CTA_BASE
#define RT9_DM_CTA_BASE 0
#endif
#ifndef RT9_CP_CTA_BASE
#define RT9_CP_CTA_BASE 0
#endif

namespace stage_rt9 {

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Q4_RT9_FUSE v4 (9*KS cores, KS in {4, 8}):
//   Single-program fused Router9 Matmul ([1,2048] @ [2048,288]) + parallel Top-8 + fused Softmax + Sigmoid(col 256).
//   - Dual-NOC 8-bank staggered weight burst (half cores swap bank halves so both NOC 0 & NOC 1 hit all 8 DRAM banks!).
//   - (KS-1)-way K-split fp32 reduction in DST[0] on (nt, 0) via 4-instr sfpi row-0 add.
//   - Parallel local top-8 across reducers nt=0..7 -> 32 B sorted candidates to (0, 0) -> early-exit merge + fused softmax.

#ifndef RT9_CB_OFF
#define RT9_CB_OFF 0
#endif
constexpr uint32_t cb_a0 = RT9_CB_OFF + 0, cb_a1 = RT9_CB_OFF + 1, cb_w0 = RT9_CB_OFF + 2, cb_w1 = RT9_CB_OFF + 3, cb_p = RT9_CB_OFF + 4;
constexpr uint32_t cb_kred = RT9_CB_OFF + 5, cb_sum = RT9_CB_OFF + 6, cb_logits = RT9_CB_OFF + 7, cb_idx = RT9_CB_OFF + 8;
constexpr uint32_t cb_x = RT9_CB_OFF + 9, cb_m = RT9_CB_OFF + 10, cb_ones = RT9_CB_OFF + 11, cb_e = RT9_CB_OFF + 12;
constexpr uint32_t cb_g = RT9_CB_OFF + 14, cb_gs = RT9_CB_OFF + 15, cb_out = RT9_CB_OFF + 16;

constexpr uint32_t BF_PAGE = 2048;

FORCE_INLINE void run_dm(uint32_t rta_base, uint32_t crta_base) {
    constexpr uint32_t ROLE  = get_compile_time_arg_val(RT9_DM_CTA_BASE + (0));
    constexpr uint32_t WPAGE = get_compile_time_arg_val(RT9_DM_CTA_BASE + (1));
    constexpr uint32_t C0X   = get_compile_time_arg_val(RT9_DM_CTA_BASE + (2));
    constexpr uint32_t C0Y   = get_compile_time_arg_val(RT9_DM_CTA_BASE + (3));
    constexpr uint32_t KS    = get_compile_time_arg_val(RT9_DM_CTA_BASE + (4));  // 4 or 8
    constexpr uint32_t HALF  = 32 / KS;                      // tiles per RISC (8 for KS=4, 4 for KS=8)
    constexpr auto xm_a  = TensorAccessorArgs<RT9_DM_CTA_BASE + 5>();
    constexpr auto w_a   = TensorAccessorArgs<xm_a.next_compile_time_args_offset()>();
    constexpr auto val_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto idx_a = TensorAccessorArgs<val_a.next_compile_time_args_offset()>();

    const uint32_t xm_addr  = get_common_arg_val<uint32_t>(crta_base + (0));
    const uint32_t w_addr   = get_common_arg_val<uint32_t>(crta_base + (1));
    const uint32_t val_addr = get_common_arg_val<uint32_t>(crta_base + (2));
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(crta_base + (3));

    const uint32_t nt = get_arg_val<uint32_t>(rta_base + (0));
    const uint32_t ks = get_arg_val<uint32_t>(rta_base + (1));
    const uint32_t rx = get_arg_val<uint32_t>(rta_base + (2));
    const uint32_t ry = get_arg_val<uint32_t>(rta_base + (3));

    const auto xm = TensorAccessor(xm_a, xm_addr, BF_PAGE);
    const auto ww = TensorAccessor(w_a, w_addr, WPAGE);

    CircularBuffer ckred(cb_kred), clog(cb_logits);
    ckred.reserve_back(KS - 1);
    clog.reserve_back(1);
    const uint32_t kred_l1   = ckred.get_write_ptr();
    const uint32_t logits_l1 = clog.get_write_ptr();

    // Swap first/second half on odd ks so BOTH NOC 0 and NOC 1 hit all 8 DRAM banks evenly!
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
            noc_async_read(src, pa + i * BF_PAGE, 64);
            noc_async_read(src + 512, pa + i * BF_PAGE + 512, 64);
        }
        for (uint32_t i = 0; i < HALF; i++) {
            const uint32_t ii = (i + nt + ks) & (HALF - 1);
            noc_async_read(ww.get_noc_addr(w_base + ii), pw + ii * WPAGE, WPAGE);
        }
        noc_async_read_barrier();
        ca.push_back(HALF);
        cw.push_back(HALF);

        if (nt == 0 && ks == 0) {
            CircularBuffer cones(cb_ones);
            cones.reserve_back(1);
            const uint32_t po = cones.get_write_ptr();
            const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
            for (uint32_t z = 0; z < BF_PAGE; z += 512) {
                noc_async_read(zeros, po + z, 512);
            }
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(po);
            for (uint32_t r = 0; r < 8; r++) {
                o32[r * 8 + 0] = 0x3F803F80u;
                o32[r * 8 + 1] = 0x3F803F80u;
                o32[r * 8 + 2] = 0x3F803F80u;
                o32[r * 8 + 3] = 0x3F803F80u;
            }
            asm volatile("" ::: "memory");
            cones.push_back(1);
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
            noc_async_read(src, pa + i * BF_PAGE, 64);
            noc_async_read(src + 512, pa + i * BF_PAGE + 512, 64);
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
            noc_async_write(pp, get_noc_addr(rx, ry, kred_l1 + slot_off), 32);
            if (nt < 8) {
                noc_async_write(pp + 512, get_noc_addr(rx, ry, kred_l1 + slot_off + 512), 32);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(10)), 1);
            noc_async_atomic_barrier();
            cp.pop_front(1);
            return;
        }

        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(10));
        noc_semaphore_wait(sem0, KS - 1);
        ckred.push_back(KS - 1);

        CircularBuffer csum(cb_sum);
        csum.wait_front(1);
        const uint32_t ps = csum.get_read_ptr();

        if (nt == 8) {
            noc_async_write(ps, get_noc_addr(C0X, C0Y, logits_l1 + 8 * 32), 16);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(C0X, C0Y, get_semaphore(11)), 1);
            noc_async_atomic_barrier();
            csum.pop_front(1);
            return;
        }

        invalidate_l1_cache();
        constexpr uint32_t K = 8;
        uint32_t best_key[K], best_id[K];
        uint16_t best_raw[K];
        for (uint32_t j = 0; j < K; j++) {
            best_key[j] = 0;
            best_id[j] = 0;
            best_raw[j] = 0;
        }
        uint32_t kth = 0;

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

        scan16(reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps), nt * 32);
        scan16(reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps + 512), nt * 32 + 16);
        csum.pop_front(1);

        if (nt > 0) {
            volatile tt_l1_ptr uint32_t* out_pk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(logits_l1);
            for (uint32_t j = 0; j < K; j++) {
                out_pk[j] = (static_cast<uint32_t>(best_raw[j]) << 16) | best_id[j];
            }
            asm volatile("" ::: "memory");
            noc_async_write(logits_l1, get_noc_addr(C0X, C0Y, logits_l1 + nt * 32), 32);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(C0X, C0Y, get_semaphore(11)), 1);
            noc_async_atomic_barrier();
            return;
        }

        CircularBuffer ci(cb_idx), cx(cb_x), cm(cb_m), cg(cb_g), cgs(cb_gs), cout(cb_out);
        ci.reserve_back(1);
        cx.reserve_back(1);
        cm.reserve_back(1);
        cg.reserve_back(1);

        volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(11));
        noc_semaphore_wait(sem1, 8);
        invalidate_l1_cache();

        const uint16_t g_raw = *reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(logits_l1 + 8 * 32);
        volatile tt_l1_ptr uint16_t* g16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cg.get_write_ptr());
        g16[0] = g_raw;
        asm volatile("" ::: "memory");
        cg.push_back(1);

        const volatile tt_l1_ptr uint32_t* all_pk = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(logits_l1);
        for (uint32_t t = 1; t < 8; t++) {
            const volatile tt_l1_ptr uint32_t* blk = all_pk + t * 8;
            for (uint32_t i = 0; i < K; i++) {
                const uint32_t pk = blk[i];
                const uint32_t u = pk >> 16;
                const uint32_t key = ((u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u)) + 1;
                if (key <= kth) break;
                const uint32_t e = pk & 0xFFFFu;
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

        volatile tt_l1_ptr uint16_t* x16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cx.get_write_ptr());
        volatile tt_l1_ptr uint16_t* m16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cm.get_write_ptr());
        volatile tt_l1_ptr uint16_t* iw  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ci.get_write_ptr());
        const uint16_t mx_raw = best_raw[0];
        for (uint32_t j = 0; j < K; j++) {
            x16[j] = best_raw[j];
            m16[j] = mx_raw;
            iw[j]  = static_cast<uint16_t>(best_id[j]);
        }
        iw[K] = 256u;
        for (uint32_t j = K; j < 16; j++) {
            x16[j] = 0;
            m16[j] = 0;
        }
        for (uint32_t j = 0; j < 16; j++) {
            x16[256 + j] = 0;
            m16[256 + j] = 0;
        }
        asm volatile("" ::: "memory");
        cx.push_back(1);
        cm.push_back(1);

        const auto idx_acc = TensorAccessor(idx_a, idx_addr, 18);
        const auto val_acc = TensorAccessor(val_a, val_addr, BF_PAGE);
        noc_async_write(ci.get_write_ptr(), idx_acc.get_noc_addr(0), 18);

        cout.wait_front(1);
        cgs.wait_front(1);
        invalidate_l1_cache();
        const uint16_t gsig = *reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cgs.get_read_ptr());
        const uint32_t vptr = cout.get_read_ptr();
        volatile tt_l1_ptr uint16_t* v16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(vptr);
        v16[K] = gsig;
        asm volatile("" ::: "memory");
        noc_async_write(vptr, val_acc.get_noc_addr(0), 64);
        noc_async_write_barrier();
        cgs.pop_front(1);
        cout.pop_front(1);
    }
}
#elif defined(COMPILE_FOR_TRISC)
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Q4_RT9_FUSE v4 compute kernel (9*KS cores, KS in {4, 8}):
//   - All cores: (64/KS)-tile matmul into fp32 DST[0].
//   - Reducer cores (ks == 0): (KS-1)-way K-reduction in-place in fp32 DST[0] (4-instr sfpi row-0 add).
//   - Core (0, 0): overlapped VectorMode::R sigmoid(g) + 2-pass fused softmax -> cb_out.

#ifndef RT9_CB_OFF
#define RT9_CB_OFF 0
#endif
constexpr uint32_t cb_a0 = RT9_CB_OFF + 0, cb_a1 = RT9_CB_OFF + 1, cb_w0 = RT9_CB_OFF + 2, cb_w1 = RT9_CB_OFF + 3, cb_p = RT9_CB_OFF + 4;
constexpr uint32_t cb_kred = RT9_CB_OFF + 5, cb_sum = RT9_CB_OFF + 6;
constexpr uint32_t cb_x = RT9_CB_OFF + 9, cb_m = RT9_CB_OFF + 10, cb_ones = RT9_CB_OFF + 11, cb_e = RT9_CB_OFF + 12;
constexpr uint32_t cb_g = RT9_CB_OFF + 14, cb_gs = RT9_CB_OFF + 15, cb_out = RT9_CB_OFF + 16;

#define RT9_SIG_R(IDX) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, DST_ACCUM_MODE, 2), IDX, VectorMode::R)))

FORCE_INLINE void run_compute(uint32_t rta_base, uint32_t crta_base) {
    constexpr uint32_t KS   = get_compile_time_arg_val(RT9_CP_CTA_BASE + (0));
    constexpr uint32_t HALF = 32 / KS;
    const uint32_t nt = get_arg_val<uint32_t>(rta_base + (0));
    const uint32_t ks = get_arg_val<uint32_t>(rta_base + (1));

    compute_kernel_hw_startup(cb_w0, cb_a0, cb_p);
    matmul_init(cb_a0, cb_w0, 0);
    CircularBuffer ca0(cb_a0), ca1(cb_a1), cw0(cb_w0), cw1(cb_w1), cp(cb_p);

    ca0.wait_front(HALF);
    cw0.wait_front(HALF);
    tile_regs_acquire();
    for (uint32_t i = 0; i < HALF; i++) {
        matmul_tiles(cb_a0, cb_w0, i, i, 0);
    }
    ca1.wait_front(HALF);
    cw1.wait_front(HALF);
    for (uint32_t i = 0; i < HALF; i++) {
        matmul_tiles(cb_a1, cb_w1, i, i, 0);
    }
    ca0.pop_front(HALF);
    cw0.pop_front(HALF);
    ca1.pop_front(HALF);
    cw1.pop_front(HALF);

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
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::rt9_add_row0, 0, VectorMode::RC_custom)));
    }
    tile_regs_commit();
    tile_regs_wait();
    csum.reserve_back(1);
    pack_reconfig_data_format(cb_sum);
    pack_tile(0, cb_sum);
    tile_regs_release();
    csum.push_back(1);
    ckred.pop_front(KS - 1);

    if (nt > 0) return;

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

    cx.wait_front(1);
    cm.wait_front(1);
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
    cx.pop_front(1);
    cm.pop_front(1);

    cones.wait_front(1);
    ce.wait_front(1);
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
    ce.pop_front(1);
    cones.pop_front(1);
}
#endif

}  // namespace stage_rt9
