// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// shfuse_bf8_compute.cpp: 1-Program 68-Core Fused BF8 TPShared Compute (SwiGLU + sigmoid gate).
// Supports M=1..32 across ND=1 (IT=16, KS=2), ND=2 (IT=8, KS=4), ND=4 (IT=4, KS=8).
//
// CTAs: [IT, KS, N_KRED_CB]
// Per-core RTA: [is_sg, k_cnt, is_red]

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

constexpr uint32_t cb_x       = 0;
constexpr uint32_t cb_w1      = 1;
constexpr uint32_t cb_p1      = 2;
constexpr uint32_t cb_kred    = 3;
constexpr uint32_t cb_a_out   = 4;
constexpr uint32_t cb_act_all = 5;
constexpr uint32_t cb_w2      = 6;
constexpr uint32_t cb_out     = 16;

void kernel_main() {
    constexpr uint32_t IT        = get_compile_time_arg_val(0);
    constexpr uint32_t KS        = get_compile_time_arg_val(1);
    constexpr uint32_t N_KRED_CB = get_compile_time_arg_val(2);

    const uint32_t is_sg  = get_arg_val<uint32_t>(0);
    const uint32_t k_cnt  = get_arg_val<uint32_t>(1);
    const uint32_t is_red = get_arg_val<uint32_t>(2);

#ifdef SHFUSE_BF8_LOFI
    constexpr MathFidelity MF = MathFidelity::LoFi;
#elif defined(SHFUSE_BF8_HIFI2)
    constexpr MathFidelity MF = MathFidelity::HiFi2;
#else
    constexpr MathFidelity MF = MathFidelity::HiFi4;
#endif

    CircularBuffer cx(cb_x), cw1(cb_w1), cp1(cb_p1), ckred(cb_kred);
    CircularBuffer caout(cb_a_out), cact(cb_act_all), cw2(cb_w2), cout(cb_out);

    compute_kernel_hw_startup(cb_x, cb_w1);

    // =========================================================================
    // PHASE 1: K-split partial matmul x[k_start..+k_cnt] @ W_p1[col, k_start..+k_cnt]
    // =========================================================================
    reconfig_data_format(cb_w1, cb_x);
    mmfb_init<MF, 0>(cb_x, cb_w1, 1, 1, 1);
    tile_regs_acquire();
    for (uint32_t k = 0; k < k_cnt; k += 4u) {
        cx.wait_front(4);
        cw1.wait_front(4);
        mmfb<MF>(cb_x, cb_w1, 0, 0, 0, 1, 1, 1);
        mmfb<MF>(cb_x, cb_w1, 1, 1, 0, 1, 1, 1);
        mmfb<MF>(cb_x, cb_w1, 2, 2, 0, 1, 1, 1);
        mmfb<MF>(cb_x, cb_w1, 3, 3, 0, 1, 1, 1);
        cx.pop_front(4);
        cw1.pop_front(4);
    }
    tile_regs_commit();
    cp1.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(cb_p1);
    pack_tile(0, cb_p1);
    tile_regs_release();
    cp1.push_back(1);

    // =========================================================================
    // PHASE 1 REDUCTION + SwiGLU (R_i) or Sigmoid (S_0) ALL IN FP32 DEST
    // =========================================================================
    if (is_red) {
        cp1.wait_front(1);
        ckred.wait_front(N_KRED_CB);
        reconfig_data_format(cb_p1, cb_p1);
        tile_regs_acquire();
        copy_tile_init(cb_p1);
        copy_tile(cb_p1, 0, 0);

        if (is_sg) {
            for (uint32_t s = 0; s < 3u; s++) {
                copy_tile_init(cb_kred);
                copy_tile(cb_kred, s, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            sigmoid_tile_init();
            sigmoid_tile(0);
        } else {
            for (uint32_t s = 0; s < KS - 1u; s++) {
                copy_tile_init(cb_kred);
                copy_tile(cb_kred, s, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            silu_tile_init();
            silu_tile(0);

            copy_tile_init(cb_kred);
            copy_tile(cb_kred, KS - 1u, 1);
            for (uint32_t s = 1u; s < KS; s++) {
                copy_tile_init(cb_kred);
                copy_tile(cb_kred, KS - 1u + s, 2);
                add_binary_tile_init();
                add_binary_tile(1, 2, 1);
            }
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
        }

        tile_regs_commit();
        caout.reserve_back(1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_a_out);
        pack_tile(0, cb_a_out);
        tile_regs_release();
        caout.push_back(1);
        cp1.pop_front(1);
        ckred.pop_front(N_KRED_CB);
    }

    if (is_sg) {
        return;
    }

    // =========================================================================
    // PHASE 2 (64 spread10 cores): (a[0..IT-1] @ W_p2[:, ht]) * s -> out[ht]
    // =========================================================================
    cact.wait_front(IT + 1u);
    cw2.wait_front(IT);
    reconfig_data_format(cb_w2, cb_act_all);
    mmfb_init<MF, 0>(cb_act_all, cb_w2, 1, 1, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < IT; i++) {
        mmfb<MF>(cb_act_all, cb_w2, i, i, 0, 1, 1, 1);
    }
    reconfig_data_format(cb_act_all, cb_act_all);
    copy_tile_init(cb_act_all);
    copy_tile(cb_act_all, IT, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    cout.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(cb_out);
    pack_tile(0, cb_out);
    tile_regs_release();
    cout.push_back(1);
    cact.pop_front(IT + 1u);
    cw2.pop_front(IT);
}
