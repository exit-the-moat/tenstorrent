// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// firt2_writer.cpp: Writes W=4 bf16 tiles per unit split into flat Q [1,T,2048], K [1,T,2048], V [1,T,4096],
// plus TILE new_conv [1,32,8192] when r == NR - 1 && WRITE_ST.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16, cb_st = 17;

void kernel_main() {
    constexpr uint32_t W        = get_compile_time_arg_val(0); // 4
    constexpr uint32_t NT       = get_compile_time_arg_val(1); // D/32 (256)
    constexpr uint32_t KT       = get_compile_time_arg_val(2); // qk_dim/32 (64)
    constexpr uint32_t WRITE_ST = get_compile_time_arg_val(3); // 0 or 1
    constexpr auto q_a  = TensorAccessorArgs<4>();
    constexpr auto k_a  = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto v_a  = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto st_a = TensorAccessorArgs<v_a.next_compile_time_args_offset()>();

    const uint32_t q_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t v_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t st_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t q0      = get_arg_val<uint32_t>(0);
    const uint32_t q1      = get_arg_val<uint32_t>(1);
    const uint32_t v0      = get_arg_val<uint32_t>(2);
    const uint32_t v1      = get_arg_val<uint32_t>(3);
    const uint32_t NR      = get_arg_val<uint32_t>(4);

    constexpr uint32_t TB = 2048;
    const auto qq = TensorAccessor(q_a, q_addr, TB);
    const auto kk = TensorAccessor(k_a, k_addr, TB);
    const auto vv = TensorAccessor(v_a, v_addr, TB);
    const auto st = TensorAccessor(st_a, st_addr, TB);

    CircularBuffer cout(cb_out), cst(cb_st);
    constexpr uint32_t VT = NT - 2 * KT;

    auto run_range = [&](uint32_t u0, uint32_t u1) {
        for (uint32_t u = u0; u < u1; u++) {
            const uint32_t c = u / NR;
            const uint32_t r = u - c * NR;

            if constexpr (WRITE_ST) {
                if (r == NR - 1) {
                    cst.wait_front(W);
                    const uint32_t ps = cst.get_read_ptr();
                    const uint32_t sbase = c * W;
                    for (uint32_t j = 0; j < W; j++) {
                        noc_async_write(ps + j * TB, st.get_noc_addr(sbase + j), TB);
                    }
                    noc_async_write_barrier();
                    cst.pop_front(W);
                }
            }

            cout.wait_front(W);
            const uint32_t p = cout.get_read_ptr();
            const uint32_t ct0 = c * W;
            if (ct0 < KT) {
                const uint32_t base = r * KT + ct0;
                for (uint32_t j = 0; j < W; j++) {
                    noc_async_write(p + j * TB, qq.get_noc_addr(base + j), TB);
                }
            } else if (ct0 < 2 * KT) {
                const uint32_t base = r * KT + (ct0 - KT);
                for (uint32_t j = 0; j < W; j++) {
                    noc_async_write(p + j * TB, kk.get_noc_addr(base + j), TB);
                }
            } else {
                const uint32_t base = r * VT + (ct0 - 2 * KT);
                for (uint32_t j = 0; j < W; j++) {
                    noc_async_write(p + j * TB, vv.get_noc_addr(base + j), TB);
                }
            }
            noc_async_write_barrier();
            cout.pop_front(W);
        }
    };
    run_range(q0, q1);
    run_range(v0, v1);
}
