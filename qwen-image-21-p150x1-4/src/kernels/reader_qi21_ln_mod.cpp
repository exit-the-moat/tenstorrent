// SPDX-License-Identifier: Apache-2.0
// Reader v3 for fused Qwen-Image 2.1 (optional addcmul) + LayerNorm + Scale + bf8/bf16 pack.
// Separates tile_y = get_tile_size(cb_y) from tile_bf16 = get_tile_size(cb_x) so y can be bf8 or bf16.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr    = get_arg_val<uint32_t>(0);
    const uint32_t s_addr    = get_arg_val<uint32_t>(1);
    const uint32_t scal_addr = get_arg_val<uint32_t>(2);
    const uint32_t eps_addr  = get_arg_val<uint32_t>(3);
    const uint32_t y_addr    = get_arg_val<uint32_t>(4);
    const uint32_t g_addr    = get_arg_val<uint32_t>(5);
    const uint32_t r_start   = get_arg_val<uint32_t>(6);
    const uint32_t r_end     = get_arg_val<uint32_t>(7);

    constexpr uint32_t Wt         = get_compile_time_arg_val(0);  // 128 for DIM=4096
    constexpr uint32_t DO_ADDCMUL = get_compile_time_arg_val(1);
    constexpr uint32_t CHUNK      = get_compile_time_arg_val(2);

    constexpr auto x_args    = TensorAccessorArgs<3>();
    constexpr auto s_args    = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto scal_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto eps_args  = TensorAccessorArgs<scal_args.next_compile_time_args_offset()>();
    constexpr auto y_args    = TensorAccessorArgs<eps_args.next_compile_time_args_offset()>();
    constexpr auto g_args    = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();

    const auto s_x    = TensorAccessor(x_args,    x_addr);
    const auto s_s    = TensorAccessor(s_args,    s_addr);
    const auto s_scal = TensorAccessor(scal_args, scal_addr);
    const auto s_eps  = TensorAccessor(eps_args,  eps_addr);
    const auto s_y    = TensorAccessor(y_args,    y_addr);
    const auto s_g    = TensorAccessor(g_args,    g_addr);

    constexpr uint32_t cb_x    = 0;
    constexpr uint32_t cb_s    = 1;
    constexpr uint32_t cb_scal = 2;
    constexpr uint32_t cb_eps  = 3;
    constexpr uint32_t cb_y    = 4;
    constexpr uint32_t cb_g    = 5;

    const uint32_t tile_bf16 = get_tile_size(cb_x);
    const uint32_t tile_y    = DO_ADDCMUL ? get_tile_size(cb_y) : tile_bf16;
    if (r_start >= r_end) return;

    // Load s, (g if DO_ADDCMUL), scal, eps ONCE per core into L1!
    cb_reserve_back(cb_s, Wt);
    cb_reserve_back(cb_scal, 1);
    cb_reserve_back(cb_eps, 1);
    uint32_t l1_s = get_write_ptr(cb_s);
    for (uint32_t j = 0; j < Wt; ++j) {
        noc_async_read_page(j, s_s, l1_s + j * tile_bf16);
    }
    if constexpr (DO_ADDCMUL) {
        cb_reserve_back(cb_g, Wt);
        uint32_t l1_g = get_write_ptr(cb_g);
        for (uint32_t j = 0; j < Wt; ++j) {
            noc_async_read_page(j, s_g, l1_g + j * tile_bf16);
        }
    }
    noc_async_read_page(0, s_scal, get_write_ptr(cb_scal));
    noc_async_read_page(0, s_eps,  get_write_ptr(cb_eps));
    noc_async_read_barrier();
    cb_push_back(cb_s, Wt);
    if constexpr (DO_ADDCMUL) {
        cb_push_back(cb_g, Wt);
    }
    cb_push_back(cb_scal, 1);
    cb_push_back(cb_eps, 1);

    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t row_base = r * Wt;
        if constexpr (DO_ADDCMUL) {
            for (uint32_t j = 0; j < Wt; j += CHUNK) {
                cb_reserve_back(cb_x, CHUNK);
                cb_reserve_back(cb_y, CHUNK);
                uint32_t lx = get_write_ptr(cb_x);
                uint32_t ly = get_write_ptr(cb_y);
                for (uint32_t k = 0; k < CHUNK; ++k) {
                    noc_async_read_page(row_base + j + k, s_x, lx + k * tile_bf16);
                    noc_async_read_page(row_base + j + k, s_y, ly + k * tile_y);
                }
                noc_async_read_barrier();
                cb_push_back(cb_x, CHUNK);
                cb_push_back(cb_y, CHUNK);
            }
        } else {
            cb_reserve_back(cb_x, Wt);
            uint32_t lx = get_write_ptr(cb_x);
            for (uint32_t j = 0; j < Wt; ++j) {
                noc_async_read_page(row_base + j, s_x, lx + j * tile_bf16);
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, Wt);
        }
    }
}
