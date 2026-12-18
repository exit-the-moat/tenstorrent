// SPDX-License-Identifier: Apache-2.0
// Streaming 4-tile Reader for fused Qwen-Image 2.1 QKV split + QK RMSNorm + Interleaved RoPE + bf8/bf16 pack.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t qkv_addr  = get_arg_val<uint32_t>(0);
    const uint32_t qn_addr   = get_arg_val<uint32_t>(1);
    const uint32_t kn_addr   = get_arg_val<uint32_t>(2);
    const uint32_t cos_addr  = get_arg_val<uint32_t>(3);
    const uint32_t sin_addr  = get_arg_val<uint32_t>(4);
    const uint32_t tmat_addr = get_arg_val<uint32_t>(5);
    const uint32_t scal_addr = get_arg_val<uint32_t>(6);
    const uint32_t eps_addr  = get_arg_val<uint32_t>(7);
    const uint32_t Ht        = get_arg_val<uint32_t>(8);
    const uint32_t u_start   = get_arg_val<uint32_t>(9);
    const uint32_t u_end     = get_arg_val<uint32_t>(10);

    constexpr uint32_t H_GRP  = get_compile_time_arg_val(0);
    constexpr uint32_t N_GRPS = get_compile_time_arg_val(1);
    constexpr uint32_t NH     = 32;
    constexpr uint32_t Wt     = 4;
    constexpr uint32_t QKV_WT = 3 * NH * Wt;

    constexpr auto qkv_args  = TensorAccessorArgs<2>();
    constexpr auto qn_args   = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto kn_args   = TensorAccessorArgs<qn_args.next_compile_time_args_offset()>();
    constexpr auto cos_args  = TensorAccessorArgs<kn_args.next_compile_time_args_offset()>();
    constexpr auto sin_args  = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto tmat_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto scal_args = TensorAccessorArgs<tmat_args.next_compile_time_args_offset()>();
    constexpr auto eps_args  = TensorAccessorArgs<scal_args.next_compile_time_args_offset()>();

    const auto s_qkv  = TensorAccessor(qkv_args,  qkv_addr);
    const auto s_qn   = TensorAccessor(qn_args,   qn_addr);
    const auto s_kn   = TensorAccessor(kn_args,   kn_addr);
    const auto s_cos  = TensorAccessor(cos_args,  cos_addr);
    const auto s_sin  = TensorAccessor(sin_args,  sin_addr);
    const auto s_tmat = TensorAccessor(tmat_args, tmat_addr);
    const auto s_scal = TensorAccessor(scal_args, scal_addr);
    const auto s_eps  = TensorAccessor(eps_args,  eps_addr);

    constexpr uint32_t cb_x    = 0;
    constexpr uint32_t cb_qn   = 1;
    constexpr uint32_t cb_kn   = 2;
    constexpr uint32_t cb_cos  = 3;
    constexpr uint32_t cb_sin  = 4;
    constexpr uint32_t cb_tmat = 5;
    constexpr uint32_t cb_scal = 6;
    constexpr uint32_t cb_eps  = 7;

    const uint32_t tile_qkv  = get_tile_size(cb_x);
    const uint32_t tile_bf16 = get_tile_size(cb_qn);
    if (u_start >= u_end) return;

    cb_reserve_back(cb_qn, Wt);
    cb_reserve_back(cb_kn, Wt);
    cb_reserve_back(cb_tmat, 1);
    cb_reserve_back(cb_scal, 1);
    cb_reserve_back(cb_eps, 1);

    uint32_t l1_qn = get_write_ptr(cb_qn);
    uint32_t l1_kn = get_write_ptr(cb_kn);
    for (uint32_t j = 0; j < Wt; ++j) {
        noc_async_read_page(j, s_qn, l1_qn + j * tile_bf16);
        noc_async_read_page(j, s_kn, l1_kn + j * tile_bf16);
    }
    noc_async_read_page(0, s_tmat, get_write_ptr(cb_tmat));
    noc_async_read_page(0, s_scal, get_write_ptr(cb_scal));
    noc_async_read_page(0, s_eps,  get_write_ptr(cb_eps));
    noc_async_read_barrier();

    cb_push_back(cb_qn, Wt);
    cb_push_back(cb_kn, Wt);
    cb_push_back(cb_tmat, 1);
    cb_push_back(cb_scal, 1);
    cb_push_back(cb_eps, 1);

    for (uint32_t u = u_start; u < u_end; ++u) {
        const uint32_t s = u / N_GRPS;
        const uint32_t g = u % N_GRPS;
        const uint32_t h0 = g * H_GRP;
        const uint32_t row_base = s * QKV_WT;
        const uint32_t cs_base = s * Wt;

        // Issue cos, sin, and Q[0] together before the first barrier of this unit
        cb_reserve_back(cb_cos, Wt);
        cb_reserve_back(cb_sin, Wt);
        cb_reserve_back(cb_x, Wt);
        uint32_t l1_cos = get_write_ptr(cb_cos);
        uint32_t l1_sin = get_write_ptr(cb_sin);
        uint32_t l1_q0  = get_write_ptr(cb_x);
        const uint32_t q0_base = row_base + h0 * Wt;
        for (uint32_t j = 0; j < Wt; ++j) {
            noc_async_read_page(cs_base + j, s_cos, l1_cos + j * tile_bf16);
            noc_async_read_page(cs_base + j, s_sin, l1_sin + j * tile_bf16);
            noc_async_read_page(q0_base + j, s_qkv, l1_q0  + j * tile_qkv);
        }
        noc_async_read_barrier();
        cb_push_back(cb_cos, Wt);
        cb_push_back(cb_sin, Wt);
        cb_push_back(cb_x, Wt);

        for (uint32_t hi = 0; hi < H_GRP; ++hi) {
            const uint32_t h = h0 + hi;
            if (hi > 0) {
                cb_reserve_back(cb_x, Wt);
                uint32_t l1_q = get_write_ptr(cb_x);
                const uint32_t q_base = row_base + h * Wt;
                for (uint32_t j = 0; j < Wt; ++j) {
                    noc_async_read_page(q_base + j, s_qkv, l1_q + j * tile_qkv);
                }
                noc_async_read_barrier();
                cb_push_back(cb_x, Wt);
            }

            // K
            cb_reserve_back(cb_x, Wt);
            uint32_t l1_k = get_write_ptr(cb_x);
            const uint32_t k_base = row_base + (NH + h) * Wt;
            for (uint32_t j = 0; j < Wt; ++j) {
                noc_async_read_page(k_base + j, s_qkv, l1_k + j * tile_qkv);
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, Wt);

            // V
            cb_reserve_back(cb_x, Wt);
            uint32_t l1_v = get_write_ptr(cb_x);
            const uint32_t v_base = row_base + (2 * NH + h) * Wt;
            for (uint32_t j = 0; j < Wt; ++j) {
                noc_async_read_page(v_base + j, s_qkv, l1_v + j * tile_qkv);
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, Wt);
        }
    }
}
