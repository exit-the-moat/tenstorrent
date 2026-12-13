// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_qkv_prep_reader.cpp v2: 110-core 2x-finer half-split (512 units at S=8192 -> 1.07x balance!).
// Unit u in [0 .. 2*Rt): rt = u >> 1, half = u & 1.
//   half=0: V[0], K[0], Q[0..7], qi[0..1]
//   half=1: V[1], K[1], Q[8..15], qi[2..3]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t NH   = get_compile_time_arg_val(0); // 16
    constexpr uint32_t NKV  = get_compile_time_arg_val(1); // 2
    constexpr uint32_t IDXH = get_compile_time_arg_val(2); // 4
    constexpr uint32_t F_CT = get_compile_time_arg_val(3); // 308
    constexpr auto f_a    = TensorAccessorArgs<4>();
    constexpr auto cos_a  = TensorAccessorArgs<f_a.next_compile_time_args_offset()>();
    constexpr auto sin_a  = TensorAccessorArgs<cos_a.next_compile_time_args_offset()>();
    constexpr auto qn_a   = TensorAccessorArgs<sin_a.next_compile_time_args_offset()>();
    constexpr auto kn_a   = TensorAccessorArgs<qn_a.next_compile_time_args_offset()>();
    constexpr auto iqn_a  = TensorAccessorArgs<kn_a.next_compile_time_args_offset()>();
    constexpr auto ones_a = TensorAccessorArgs<iqn_a.next_compile_time_args_offset()>();

    const uint32_t f_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t cos_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t sin_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t qn_addr   = get_common_arg_val<uint32_t>(3);
    const uint32_t kn_addr   = get_common_arg_val<uint32_t>(4);
    const uint32_t iqn_addr  = get_common_arg_val<uint32_t>(5);
    const uint32_t ones_addr = get_common_arg_val<uint32_t>(6);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    if (nu == 0) return;

    constexpr uint32_t cb_in8  = 0;
    constexpr uint32_t cb_in4  = 1;
    constexpr uint32_t cb_cs   = 2;
    constexpr uint32_t cb_qn   = 3;
    constexpr uint32_t cb_kn   = 4;
    constexpr uint32_t cb_iqn  = 5;
    constexpr uint32_t cb_ones = 6;

    const uint32_t pg_f   = get_tile_size(cb_in8);  // 1088
    const uint32_t pg_b16 = get_tile_size(cb_cs);   // 2048

    const auto f_acc    = TensorAccessor(f_a,    f_addr,    pg_f);
    const auto cos_acc  = TensorAccessor(cos_a,  cos_addr,  pg_b16);
    const auto sin_acc  = TensorAccessor(sin_a,  sin_addr,  pg_b16);
    const auto qn_acc   = TensorAccessor(qn_a,   qn_addr,   pg_b16);
    const auto kn_acc   = TensorAccessor(kn_a,   kn_addr,   pg_b16);
    const auto iqn_acc  = TensorAccessor(iqn_a,  iqn_addr,  pg_b16);
    const auto ones_acc = TensorAccessor(ones_a, ones_addr, pg_b16);

    cb_reserve_back(cb_qn, 8);
    cb_reserve_back(cb_kn, 8);
    cb_reserve_back(cb_iqn, 4);
    cb_reserve_back(cb_ones, 1);
    uint32_t qn_p = get_write_ptr(cb_qn);
    uint32_t kn_p = get_write_ptr(cb_kn);
    uint32_t iq_p = get_write_ptr(cb_iqn);
    uint32_t o_p  = get_write_ptr(cb_ones);
    for (uint32_t d = 0; d < 8; d++) {
        noc_async_read_page(d, qn_acc, qn_p + d * pg_b16);
        noc_async_read_page(d, kn_acc, kn_p + d * pg_b16);
    }
    for (uint32_t d = 0; d < 4; d++) noc_async_read_page(d, iqn_acc, iq_p + d * pg_b16);
    noc_async_read_page(0, ones_acc, o_p);
    noc_async_read_barrier();
    cb_push_back(cb_qn, 8);
    cb_push_back(cb_kn, 8);
    cb_push_back(cb_iqn, 4);
    cb_push_back(cb_ones, 1);

    constexpr uint32_t NH_H   = NH >> 1;                    // 8 (ND=1) or 4 (ND=2)
    constexpr uint32_t IDXH_H = IDXH >> 1;                  // 2
    constexpr uint32_t K_COL0  = NH * 8;                    // 128 or 64
    constexpr uint32_t V_COL0  = (NH + NKV) * 8;            // 144 or 72
    constexpr uint32_t QI_COL0 = (2 * NH + 2 * NKV) * 8;    // 288 or 144

    for (uint32_t i = 0; i < nu; i++) {
        const uint32_t u = u0 + i;
        const uint32_t rt = u >> 1;
        const uint32_t half = u & 1u;
        const uint32_t f_row = rt * F_CT;

        cb_reserve_back(cb_cs, 4);
        uint32_t cs_p = get_write_ptr(cb_cs);
        noc_async_read_page(rt * 2 + 0, cos_acc, cs_p + 0 * pg_b16);
        noc_async_read_page(rt * 2 + 1, cos_acc, cs_p + 1 * pg_b16);
        noc_async_read_page(rt * 2 + 0, sin_acc, cs_p + 2 * pg_b16);
        noc_async_read_page(rt * 2 + 1, sin_acc, cs_p + 3 * pg_b16);
        noc_async_read_barrier();
        cb_push_back(cb_cs, 4);

        const uint32_t g0    = (NKV == 1) ? 0u : (half * (NKV >> 1));
        const uint32_t g_cnt = (NKV == 1) ? (half == 0u ? 1u : 0u) : (NKV >> 1);
        for (uint32_t g = g0; g < g0 + g_cnt; g++) {
            cb_reserve_back(cb_in8, 8);
            uint32_t vp = get_write_ptr(cb_in8);
            const uint32_t vc0 = f_row + V_COL0 + g * 8;
            for (uint32_t d = 0; d < 8; d++) noc_async_read_page(vc0 + d, f_acc, vp + d * pg_f);
            noc_async_read_barrier();
            cb_push_back(cb_in8, 8);

            cb_reserve_back(cb_in8, 8);
            uint32_t kp = get_write_ptr(cb_in8);
            const uint32_t kc0 = f_row + K_COL0 + g * 8;
            for (uint32_t d = 0; d < 8; d++) noc_async_read_page(kc0 + d, f_acc, kp + d * pg_f);
            noc_async_read_barrier();
            cb_push_back(cb_in8, 8);
        }

        const uint32_t h0 = half * NH_H;
        for (uint32_t h = h0; h < h0 + NH_H; h++) {
            cb_reserve_back(cb_in8, 8);
            uint32_t qp = get_write_ptr(cb_in8);
            const uint32_t qc0 = f_row + h * 8;
            for (uint32_t d = 0; d < 8; d++) noc_async_read_page(qc0 + d, f_acc, qp + d * pg_f);
            noc_async_read_barrier();
            cb_push_back(cb_in8, 8);
        }

        const uint32_t ih0 = half * IDXH_H;
        for (uint32_t h = ih0; h < ih0 + IDXH_H; h++) {
            cb_reserve_back(cb_in4, 4);
            uint32_t qip = get_write_ptr(cb_in4);
            const uint32_t qic0 = f_row + QI_COL0 + h * 4;
            for (uint32_t d = 0; d < 4; d++) noc_async_read_page(qic0 + d, f_acc, qip + d * pg_f);
            noc_async_read_barrier();
            cb_push_back(cb_in4, 4);
        }
    }
}
