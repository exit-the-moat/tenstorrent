// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// firt2b_compute.cpp: Fast bf16-DST (8-tile DST!) Toeplitz-shift 4-tap conv1d + SiLU + optional Q/K L2-norm!
// Interleaved column order (c_real) balances Q/K (with norm) and V (without norm) evenly across all 110 cores!

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x     = 0;  // input X_r (bf16 or bf8_b), 2*W tiles
constexpr uint32_t cb_w     = 1;  // tap weights w0..w3 (bf16), 4*W tiles
constexpr uint32_t cb_shift = 2;  // 9 bf16 tiles: 0=I,1=S1,2=S2,3=S3,4=P1,5=P2,6=P3,7=C_save,8=C_init
constexpr uint32_t cb_xw0   = 3;  // ping-pong buf 0: 4*W bf16 tiles
constexpr uint32_t cb_xw1   = 4;  // ping-pong buf 1: 4*W bf16 tiles
constexpr uint32_t cb_cprev = 5;  // 4 bf16 tiles
constexpr uint32_t cb_silu  = 6;  // 4 bf16 tiles
constexpr uint32_t cb_r     = 7;  // 1 bf16 tile: diag(inv_rms [*scale])
constexpr uint32_t cb_cs    = 9;  // 4 bf16 tiles
constexpr uint32_t cb_out   = 16; // 2*W bf16 tiles
constexpr uint32_t cb_st    = 17; // 4 bf16 tiles

void kernel_main() {
    constexpr uint32_t W          = get_compile_time_arg_val(0); // 4
    constexpr uint32_t HAS_PREV   = get_compile_time_arg_val(1);
    constexpr uint32_t WRITE_ST   = get_compile_time_arg_val(2);
    constexpr uint32_t NORM_QK    = get_compile_time_arg_val(3);
    constexpr uint32_t NK         = get_compile_time_arg_val(4); // 16
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(5);
    constexpr uint32_t EPS_BITS   = get_compile_time_arg_val(6);

    const uint32_t q0 = get_arg_val<uint32_t>(0);
    const uint32_t q1 = get_arg_val<uint32_t>(1);
    const uint32_t v0 = get_arg_val<uint32_t>(2);
    const uint32_t v1 = get_arg_val<uint32_t>(3);
    const uint32_t NR = get_arg_val<uint32_t>(4);

    compute_kernel_hw_startup(cb_x, cb_w, cb_out);

    CircularBuffer cx(cb_x), cw(cb_w), csh(cb_shift), ccp(cb_cprev), csil(cb_silu), cr(cb_r), ccs(cb_cs);
    CircularBuffer cout(cb_out), cst(cb_st);

    csh.wait_front(9);

    // 8-tile DST mode: pack 2 taps (8 tiles!) per DST acquire!
    pack_reconfig_data_format(cb_out); // ALL packed CBs in firt2b are bf16 -> set ONCE!
    auto mul_all_taps = [&](uint32_t src_cb, uint32_t dst_cb, uint32_t ntaps) {
        CircularBuffer cd(dst_cb);
        cd.reserve_back(4 * W);
        reconfig_data_format(src_cb, cb_w);
        mul_tiles_init(src_cb, cb_w);
        for (uint32_t k = 0; k < ntaps; k += 2) {
            const uint32_t kk = (k + 1 < ntaps) ? 2 : 1;
            tile_regs_acquire();
            for (uint32_t t = 0; t < kk; t++) {
                for (uint32_t j = 0; j < W; j++) {
                    mul_tiles(src_cb, cb_w, j, (k + t) * W + j, t * W + j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t t = 0; t < kk; t++) {
                for (uint32_t j = 0; j < W; j++) {
                    pack_tile(t * W + j, dst_cb, (k + t) * W + j);
                }
            }
            tile_regs_release();
        }
        cd.push_back(4 * W);
    };

    uint32_t cur_c = 0xFFFFFFFF;
    uint32_t cur_buf = 0;
    bool has_prv = false;

    auto run_range = [&](uint32_t u0, uint32_t u1) {
        if (has_prv) {
            const uint32_t last_prv = cur_buf ? cb_xw0 : cb_xw1;
            CircularBuffer(last_prv).pop_front(4 * W);
            has_prv = false;
        }
        for (uint32_t u = u0; u < u1; u++) {
            const uint32_t c = u / NR;
            const uint32_t r = u - c * NR;
            const uint32_t cb_cur = cur_buf ? cb_xw1 : cb_xw0;
            const uint32_t cb_prv = cur_buf ? cb_xw0 : cb_xw1;

            if (c != cur_c) {
                if (cur_c != 0xFFFFFFFF) {
                    cw.pop_front(4 * W);
                }
                cw.wait_front(4 * W);
                cur_c = c;
                if (has_prv) {
                    CircularBuffer(cb_prv).pop_front(4 * W);
                    has_prv = false;
                }
            }

            if (r > 0 && !has_prv) {
                cx.wait_front(W);
                mul_all_taps(cb_x, cb_prv, 3);
                cx.pop_front(W);
                CircularBuffer(cb_prv).wait_front(4 * W);
                has_prv = true;
            } else if (r == 0) {
                if (has_prv) {
                    CircularBuffer(cb_prv).pop_front(4 * W);
                    has_prv = false;
                }
                if constexpr (HAS_PREV) {
                    ccs.wait_front(W);
                    ccp.reserve_back(W);
                    reconfig_data_format(cb_cs, cb_shift);
                    matmul_init(cb_shift, cb_cs, 0);
                    pack_reconfig_data_format(cb_cprev);
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < W; j++) {
                        matmul_tiles(cb_shift, cb_cs, 8, j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < W; j++) {
                        pack_tile(j, cb_cprev, j);
                    }
                    tile_regs_release();
                    ccp.push_back(W);
                    ccs.pop_front(W);

                    ccp.wait_front(W);
                    mul_all_taps(cb_cprev, cb_prv, 3);
                    ccp.pop_front(W);
                    CircularBuffer(cb_prv).wait_front(4 * W);
                    has_prv = true;
                }
            }

            cx.wait_front(W);

            if constexpr (WRITE_ST) {
                if (r == NR - 1) {
                    cst.reserve_back(W);
                    reconfig_data_format(cb_x, cb_shift);
                    matmul_init(cb_shift, cb_x, 0);
                    pack_reconfig_data_format(cb_st);
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < W; j++) {
                        matmul_tiles(cb_shift, cb_x, 7, j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < W; j++) {
                        pack_tile(j, cb_st, j);
                    }
                    tile_regs_release();
                    cst.push_back(W);
                }
            }

            mul_all_taps(cb_x, cb_cur, 4);
            cx.pop_front(W);

            CircularBuffer(cb_cur).wait_front(4 * W);
            const bool do_norm = (NORM_QK != 0) && (c < 2 * NK);
            const uint32_t conv_dst = do_norm ? cb_silu : cb_out;
            CircularBuffer(conv_dst).reserve_back(W);

            reconfig_data_format(cb_cur, cb_shift);
            matmul_init(cb_shift, cb_cur, 0);

            tile_regs_acquire();
            for (uint32_t j = 0; j < W; j++) {
                matmul_tiles(cb_shift, cb_cur, 0, 12 + j, j);
                matmul_tiles(cb_shift, cb_cur, 1,  8 + j, j);
                matmul_tiles(cb_shift, cb_cur, 2,  4 + j, j);
                matmul_tiles(cb_shift, cb_cur, 3,  0 + j, j);
                if (has_prv) {
                    matmul_tiles(cb_shift, cb_prv, 4, 8 + j, j);
                    matmul_tiles(cb_shift, cb_prv, 5, 4 + j, j);
                    matmul_tiles(cb_shift, cb_prv, 6, 0 + j, j);
                }
            }
            silu_tile_init();
            for (uint32_t j = 0; j < W; j++) {
                silu_tile(j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < W; j++) {
                pack_tile(j, conv_dst, j);
            }
            tile_regs_release();
            CircularBuffer(conv_dst).push_back(W);

            if constexpr (NORM_QK != 0) {
                if (do_norm) {
                    csil.wait_front(W);
                    cr.reserve_back(1);
                    matmul_init(cb_silu, cb_silu, 1);
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < W; j++) {
                        matmul_tiles(cb_silu, cb_silu, j, j, 0);
                    }
                    copy_tile_init(cb_shift);
                    copy_tile(cb_shift, 0, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    binop_with_scalar_tile_init();
                    add_unary_tile(0, EPS_BITS);
                    rsqrt_tile_init();
                    rsqrt_tile(0);
                    if (c < NK) {
                        binop_with_scalar_tile_init();
                        mul_unary_tile(0, SCALE_BITS);
                    }
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_r, 0);
                    tile_regs_release();
                    cr.push_back(1);

                    cr.wait_front(1);
                    cout.reserve_back(W);
                    matmul_init(cb_r, cb_silu, 0);
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < W; j++) {
                        matmul_tiles(cb_r, cb_silu, 0, j, j);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < W; j++) {
                        pack_tile(j, cb_out, j);
                    }
                    tile_regs_release();
                    cout.push_back(W);
                    cr.pop_front(1);
                    csil.pop_front(W);
                }
            }

            if (has_prv) {
                CircularBuffer(cb_prv).pop_front(4 * W);
            }
            has_prv = true;
            cur_buf ^= 1;
        }
    };

    run_range(q0, q1);
    run_range(v0, v1);

    if (has_prv) {
        const uint32_t last_prv = cur_buf ? cb_xw0 : cb_xw1;
        CircularBuffer(last_prv).pop_front(4 * W);
    }
    if (cur_c != 0xFFFFFFFF) {
        cw.pop_front(4 * W);
    }
    csh.pop_front(9);
}
