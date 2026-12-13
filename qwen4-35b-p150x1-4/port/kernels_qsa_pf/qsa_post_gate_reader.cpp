// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_post_gate_reader.cpp: 110-core fused o_parts concat + nlp_concat_heads + sigmoid(gate) reader.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t NH        = get_compile_time_arg_val(0);
    constexpr uint32_t F_CT      = get_compile_time_arg_val(1);
    constexpr uint32_t GATE_COL0 = get_compile_time_arg_val(2);
    constexpr uint32_t O_SPLIT   = get_compile_time_arg_val(3);
    constexpr auto f_a  = TensorAccessorArgs<4>();
    constexpr auto o0_a = TensorAccessorArgs<f_a.next_compile_time_args_offset()>();
    constexpr auto o1_a = TensorAccessorArgs<o0_a.next_compile_time_args_offset()>();
    constexpr auto o2_a = TensorAccessorArgs<o1_a.next_compile_time_args_offset()>();
    constexpr auto o3_a = TensorAccessorArgs<o2_a.next_compile_time_args_offset()>();
    constexpr auto o4_a = TensorAccessorArgs<o3_a.next_compile_time_args_offset()>();

    const uint32_t f_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t o0_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t o1_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t o2_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t o3_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t o4_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t Rt_tot  = get_common_arg_val<uint32_t>(6);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    if (nu == 0) return;

    constexpr uint32_t cb_o = 0;
    constexpr uint32_t cb_g = 1;
    const uint32_t pg_o = get_tile_size(cb_o);
    const uint32_t pg_g = get_tile_size(cb_g);

    const auto f_acc  = TensorAccessor(f_a,  f_addr,  pg_g);
    const auto o0_acc = TensorAccessor(o0_a, o0_addr, pg_o);
    const auto o1_acc = TensorAccessor(o1_a, o1_addr, pg_o);
    const auto o2_acc = TensorAccessor(o2_a, o2_addr, pg_o);
    const auto o3_acc = TensorAccessor(o3_a, o3_addr, pg_o);
    const auto o4_acc = TensorAccessor(o4_a, o4_addr, pg_o);

    for (uint32_t i = 0; i < nu; i++) {
        const uint32_t u  = u0 + i;
        const uint32_t rt = u / NH;
        const uint32_t h  = u - rt * NH;

        cb_reserve_back(cb_o, 8);
        cb_reserve_back(cb_g, 8);
        const uint32_t op = get_write_ptr(cb_o);
        const uint32_t gp = get_write_ptr(cb_g);

        const uint32_t g_base = rt * F_CT + GATE_COL0 + h * 8;
        for (uint32_t d = 0; d < 8; d++) {
            noc_async_read_page(g_base + d, f_acc, gp + d * pg_g);
        }

        if constexpr (O_SPLIT == 0) {
            const uint32_t o_base = (h * Rt_tot + rt) * 8;
            for (uint32_t d = 0; d < 8; d++) {
                noc_async_read_page(o_base + d, o0_acc, op + d * pg_o);
            }
        } else if constexpr (O_SPLIT == 2) {
            uint32_t part = 0, lrt = rt, stride = 64;
            if (rt < 64)       { part = 0; lrt = rt;       stride = 64; }
            else if (rt < 160) { part = 1; lrt = rt - 64;  stride = 96; }
            else               { part = 2; lrt = rt - 160; stride = 96; }
            const uint32_t o_base = (h * stride + lrt) * 8;
            if (part == 0)      { for (uint32_t d = 0; d < 8; d++) noc_async_read_page(o_base + d, o0_acc, op + d * pg_o); }
            else if (part == 1) { for (uint32_t d = 0; d < 8; d++) noc_async_read_page(o_base + d, o1_acc, op + d * pg_o); }
            else                { for (uint32_t d = 0; d < 8; d++) noc_async_read_page(o_base + d, o2_acc, op + d * pg_o); }
        } else {
            uint32_t part = 0, lrt = rt, stride = 64;
            if (rt < 64)       { part = 0; lrt = rt;       stride = 64; }
            else if (rt < 112) { part = 1; lrt = rt - 64;  stride = 48; }
            else if (rt < 160) { part = 2; lrt = rt - 112; stride = 48; }
            else if (rt < 208) { part = 3; lrt = rt - 160; stride = 48; }
            else               { part = 4; lrt = rt - 208; stride = 48; }
            const uint32_t o_base = (h * stride + lrt) * 8;
            if (part == 0)      { for (uint32_t d = 0; d < 8; d++) noc_async_read_page(o_base + d, o0_acc, op + d * pg_o); }
            else if (part == 1) { for (uint32_t d = 0; d < 8; d++) noc_async_read_page(o_base + d, o1_acc, op + d * pg_o); }
            else if (part == 2) { for (uint32_t d = 0; d < 8; d++) noc_async_read_page(o_base + d, o2_acc, op + d * pg_o); }
            else if (part == 3) { for (uint32_t d = 0; d < 8; d++) noc_async_read_page(o_base + d, o3_acc, op + d * pg_o); }
            else                { for (uint32_t d = 0; d < 8; d++) noc_async_read_page(o_base + d, o4_acc, op + d * pg_o); }
        }
        noc_async_read_barrier();
        cb_push_back(cb_o, 8);
        cb_push_back(cb_g, 8);
    }
}
