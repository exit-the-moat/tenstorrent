// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// emmv_bf_compute.cpp: Single-Copy Native BF4/BF8 ExpertMMV Compute (M=1..32, EP=1/2/4).
// Phase 1 (110 cores): A @ W_gu^T (TR=1, bf4 weights) -> SiLU(gate)*up -> row-wise * w[t,u] (BroadcastType::COL) -> mid_w.
// Phase 2 (64 cores):  sum_{u=0..U-1} mid_w[u] @ W_dn[u, ht]^T (TR=1, bf8 or bf4 weights) in single fp32/bf16 DEST + optional sh.
//
// CTAs: [HAS_SH]
// Defines: EMMV_BF_LOFI, EMMV_IT_DN, EMMV_BU_U, EMMV_TP4_V2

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

void kernel_main() {
    constexpr uint32_t HAS_SH = get_compile_time_arg_val(0);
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
