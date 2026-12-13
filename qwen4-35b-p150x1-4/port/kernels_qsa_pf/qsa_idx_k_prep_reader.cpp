// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_idx_k_prep_reader.cpp: 64-core (S/128) fused ki mean4 + RMSNorm + block RoPE reader.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t F_CT    = get_compile_time_arg_val(0); // 308
    constexpr uint32_t KI_COL0 = get_compile_time_arg_val(1); // 304
    constexpr auto f_a    = TensorAccessorArgs<2>();
    constexpr auto bc_a   = TensorAccessorArgs<f_a.next_compile_time_args_offset()>();
    constexpr auto bs_a   = TensorAccessorArgs<bc_a.next_compile_time_args_offset()>();
    constexpr auto avg_a  = TensorAccessorArgs<bs_a.next_compile_time_args_offset()>();
    constexpr auto ikn_a  = TensorAccessorArgs<avg_a.next_compile_time_args_offset()>();
    constexpr auto ones_a = TensorAccessorArgs<ikn_a.next_compile_time_args_offset()>();

    const uint32_t f_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t bc_addr   = get_common_arg_val<uint32_t>(1);
    const uint32_t bs_addr   = get_common_arg_val<uint32_t>(2);
    const uint32_t avg_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t ikn_addr  = get_common_arg_val<uint32_t>(4);
    const uint32_t ones_addr = get_common_arg_val<uint32_t>(5);

    const uint32_t ort0 = get_arg_val<uint32_t>(0);
    const uint32_t nort = get_arg_val<uint32_t>(1);
    if (nort == 0) return;

    constexpr uint32_t cb_ki   = 0;
    constexpr uint32_t cb_cs   = 1;
    constexpr uint32_t cb_avg  = 2;
    constexpr uint32_t cb_ikn  = 3;
    constexpr uint32_t cb_ones = 4;

    const uint32_t pg_f   = get_tile_size(cb_ki);  // 1088
    const uint32_t pg_b16 = get_tile_size(cb_cs);  // 2048

    const auto f_acc    = TensorAccessor(f_a,    f_addr,    pg_f);
    const auto bc_acc   = TensorAccessor(bc_a,   bc_addr,   pg_b16);
    const auto bs_acc   = TensorAccessor(bs_a,   bs_addr,   pg_b16);
    const auto avg_acc  = TensorAccessor(avg_a,  avg_addr,  pg_b16);
    const auto ikn_acc  = TensorAccessor(ikn_a,  ikn_addr,  pg_b16);
    const auto ones_acc = TensorAccessor(ones_a, ones_addr, pg_b16);

    cb_reserve_back(cb_avg, 4);
    cb_reserve_back(cb_ikn, 4);
    cb_reserve_back(cb_ones, 1);
    uint32_t avg_p = get_write_ptr(cb_avg);
    uint32_t ikn_p = get_write_ptr(cb_ikn);
    uint32_t one_p = get_write_ptr(cb_ones);
    for (uint32_t d = 0; d < 4; d++) {
        noc_async_read_page(d, avg_acc, avg_p + d * pg_b16);
        noc_async_read_page(d, ikn_acc, ikn_p + d * pg_b16);
    }
    noc_async_read_page(0, ones_acc, one_p);
    noc_async_read_barrier();
    cb_push_back(cb_avg, 4);
    cb_push_back(cb_ikn, 4);
    cb_push_back(cb_ones, 1);

    for (uint32_t i = 0; i < nort; i++) {
        const uint32_t ort = ort0 + i;
        const uint32_t irt0 = ort << 2;

        cb_reserve_back(cb_ki, 16);
        cb_reserve_back(cb_cs, 4);
        uint32_t kip = get_write_ptr(cb_ki);
        uint32_t csp = get_write_ptr(cb_cs);
        for (uint32_t j = 0; j < 4; j++) {
            const uint32_t row_base = (irt0 + j) * F_CT + KI_COL0;
            for (uint32_t d = 0; d < 4; d++) {
                noc_async_read_page(row_base + d, f_acc, kip + (j * 4 + d) * pg_f);
            }
        }
        noc_async_read_page(ort * 2 + 0, bc_acc, csp + 0 * pg_b16);
        noc_async_read_page(ort * 2 + 1, bc_acc, csp + 1 * pg_b16);
        noc_async_read_page(ort * 2 + 0, bs_acc, csp + 2 * pg_b16);
        noc_async_read_page(ort * 2 + 1, bs_acc, csp + 3 * pg_b16);
        noc_async_read_barrier();
        cb_push_back(cb_ki, 16);
        cb_push_back(cb_cs, 4);
    }
}
