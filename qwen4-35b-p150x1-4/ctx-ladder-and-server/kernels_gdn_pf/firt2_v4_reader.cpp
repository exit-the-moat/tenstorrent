// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// firt2_reader.cpp: Zero-untilize/zero-tilize 4-tap causal conv1d + SiLU (+ optional Q/K L2-norm) reader.
// Reads TILE blocks directly from qkvzab [1, T, NQ*32] (bf16 or bf8_b), taps [4, 32, D] (bf16),
// optional TILE conv_state [1, 32, D] (bf16), and 9 constant shift/extract tiles once into L1.
// Units: u = c * NR + r, c in [0, D/128), r in [0, NR), W = 4 tiles = 128 cols (1 full head!).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_shift = 2;

void kernel_main() {
    constexpr uint32_t W        = get_compile_time_arg_val(0); // 4
    constexpr uint32_t NT       = get_compile_time_arg_val(1); // D / 32 (256)
    constexpr uint32_t NQ       = get_compile_time_arg_val(2); // qkvzab col tiles (386)
    constexpr uint32_t TBX      = get_compile_time_arg_val(3); // 2048 (bf16) or 1088 (bf8_b)
    constexpr uint32_t HAS_PREV = get_compile_time_arg_val(4); // 1 if conv_state valid, 0 if zero
    constexpr auto x_a  = TensorAccessorArgs<5>();
    constexpr auto c_a  = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto w_a  = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto sh_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();

    const uint32_t x_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t c_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t w_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t sh_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t q0      = get_arg_val<uint32_t>(0);
    const uint32_t q1      = get_arg_val<uint32_t>(1);
    const uint32_t v0      = get_arg_val<uint32_t>(2);
    const uint32_t v1      = get_arg_val<uint32_t>(3);
    const uint32_t NR      = get_arg_val<uint32_t>(4);

    constexpr uint32_t TB = 2048;
    constexpr uint32_t NSHIFT = 10; // I, S1, S2, S3, P1, P2, P3, C_save, C_init
    const auto xx = TensorAccessor(x_a, x_addr, TBX);
    const auto cs = TensorAccessor(c_a, c_addr, TB);
    const auto wt = TensorAccessor(w_a, w_addr, TB);
    const auto sh = TensorAccessor(sh_a, sh_addr, TB);

    CircularBuffer cx(cb_x), cw(cb_w), csh(cb_shift);

    // Load 9 shift/extract constant tiles once into L1
    csh.reserve_back(NSHIFT);
    const uint32_t shp = csh.get_write_ptr();
    for (uint32_t i = 0; i < NSHIFT; i++) {
        noc_async_read(sh.get_noc_addr(i), shp + i * TB, TB);
    }
    noc_async_read_barrier();
    csh.push_back(NSHIFT);

    auto read_x = [&](uint32_t c, uint32_t r) {
        cx.reserve_back(W);
        const uint32_t p = cx.get_write_ptr();
        const uint32_t base = r * NQ + c * W;
        for (uint32_t j = 0; j < W; j++) {
            noc_async_read(xx.get_noc_addr(base + j), p + j * TBX, TBX);
        }
        noc_async_read_barrier();
        cx.push_back(W);
    };

    auto read_cs = [&](uint32_t c) {
        // Read conv_state [1, 32, D] into cb_cprev_in (bf16!) — Wait: if TBX != TB we use a dedicated cb_cs=9!
        // To stay uniform for BOTH bf16 and bf8_b qkvzab, always push conv_state into cb_cs=9 (bf16)!
        CircularBuffer ccs(9);
        ccs.reserve_back(W);
        const uint32_t p = ccs.get_write_ptr();
        const uint32_t base = c * W;
        for (uint32_t j = 0; j < W; j++) {
            noc_async_read(cs.get_noc_addr(base + j), p + j * TB, TB);
        }
        noc_async_read_barrier();
        ccs.push_back(W);
    };

    uint32_t cur_c = 0xFFFFFFFF;
    auto run_range = [&](uint32_t u0, uint32_t u1) {
        for (uint32_t u = u0; u < u1; u++) {
            const uint32_t c = u / NR;
            const uint32_t r = u - c * NR;

            if (c != cur_c) {
                cw.reserve_back(4 * W);
                const uint32_t p = cw.get_write_ptr();
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t wbase = k * NT + c * W;
                    for (uint32_t j = 0; j < W; j++) {
                        noc_async_read(wt.get_noc_addr(wbase + j), p + (k * W + j) * TB, TB);
                    }
                }
                noc_async_read_barrier();
                cw.push_back(4 * W);
                cur_c = c;
            }

            if (r > 0 && u == u0) {
                read_x(c, r - 1);
            } else if (r == 0 && HAS_PREV) {
                read_cs(c);
            }
            read_x(c, r);
        }
    };
    run_range(q0, q1);
    run_range(v0, v1);
}
