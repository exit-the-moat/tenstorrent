// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_qkv_prep_writer.cpp v2: 110-core 2x-finer half-split + non-volatile L1 untilize.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void untilize_row_vk(
    const uint32_t* v_tiles_u32,
    const uint32_t* k_tiles_u32,
    uint32_t* row_u32,
    uint32_t lr) {
    const uint32_t f0_off = ((lr >> 4) << 8) + ((lr & 15u) << 3);
    const uint32_t f1_off = f0_off + 128u;
    for (uint32_t d = 0; d < 8; d++) {
        const uint32_t* t = v_tiles_u32 + (d << 9);
        uint32_t* dst = row_u32 + (d << 4);
        const uint32_t* s0 = t + f0_off;
        const uint32_t* s1 = t + f1_off;
        dst[0]=s0[0]; dst[1]=s0[1]; dst[2]=s0[2]; dst[3]=s0[3];
        dst[4]=s0[4]; dst[5]=s0[5]; dst[6]=s0[6]; dst[7]=s0[7];
        dst[8]=s1[0]; dst[9]=s1[1]; dst[10]=s1[2]; dst[11]=s1[3];
        dst[12]=s1[4]; dst[13]=s1[5]; dst[14]=s1[6]; dst[15]=s1[7];
    }
    for (uint32_t d = 0; d < 8; d++) {
        const uint32_t* t = k_tiles_u32 + (d << 9);
        uint32_t* dst = row_u32 + 128u + (d << 4);
        const uint32_t* s0 = t + f0_off;
        const uint32_t* s1 = t + f1_off;
        dst[0]=s0[0]; dst[1]=s0[1]; dst[2]=s0[2]; dst[3]=s0[3];
        dst[4]=s0[4]; dst[5]=s0[5]; dst[6]=s0[6]; dst[7]=s0[7];
        dst[8]=s1[0]; dst[9]=s1[1]; dst[10]=s1[2]; dst[11]=s1[3];
        dst[12]=s1[4]; dst[13]=s1[5]; dst[14]=s1[6]; dst[15]=s1[7];
    }
}

void kernel_main() {
    constexpr uint32_t NH      = get_compile_time_arg_val(0);
    constexpr uint32_t NKV     = get_compile_time_arg_val(1);
    constexpr uint32_t IDXH    = get_compile_time_arg_val(2);
    constexpr uint32_t Q_SPLIT = get_compile_time_arg_val(3);
    constexpr auto k_a   = TensorAccessorArgs<4>();
    constexpr auto v_a   = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto qi_a  = TensorAccessorArgs<v_a.next_compile_time_args_offset()>();
    constexpr auto kv_a  = TensorAccessorArgs<qi_a.next_compile_time_args_offset()>();
    constexpr auto q0_a  = TensorAccessorArgs<kv_a.next_compile_time_args_offset()>();
    constexpr auto q1_a  = TensorAccessorArgs<q0_a.next_compile_time_args_offset()>();
    constexpr auto q2_a  = TensorAccessorArgs<q1_a.next_compile_time_args_offset()>();
    constexpr auto q3_a  = TensorAccessorArgs<q2_a.next_compile_time_args_offset()>();
    constexpr auto q4_a  = TensorAccessorArgs<q3_a.next_compile_time_args_offset()>();

    const uint32_t k_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t v_addr   = get_common_arg_val<uint32_t>(1);
    const uint32_t qi_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t kv_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t q0_addr  = get_common_arg_val<uint32_t>(4);
    const uint32_t q1_addr  = get_common_arg_val<uint32_t>(5);
    const uint32_t q2_addr  = get_common_arg_val<uint32_t>(6);
    const uint32_t q3_addr  = get_common_arg_val<uint32_t>(7);
    const uint32_t q4_addr  = get_common_arg_val<uint32_t>(8);
    const uint32_t Rt_tot   = get_common_arg_val<uint32_t>(9);
    const uint32_t start    = get_common_arg_val<uint32_t>(10);
    const uint32_t valid    = get_common_arg_val<uint32_t>(11);
    const uint32_t max_ctx  = get_common_arg_val<uint32_t>(12);
    const uint32_t slot0    = get_common_arg_val<uint32_t>(13);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    if (nu == 0) return;

    constexpr uint32_t NH_H   = NH >> 1;
    constexpr uint32_t IDXH_H = IDXH >> 1;

    constexpr uint32_t cb_out8  = 16;
    constexpr uint32_t cb_vb16  = 17;
    constexpr uint32_t cb_kb16  = 18;
    constexpr uint32_t cb_qiout = 19;
    constexpr uint32_t cb_row   = 20;

    const uint32_t pg_b8  = get_tile_size(cb_out8);
    const uint32_t pg_b16 = get_tile_size(cb_qiout);

    const auto k_acc  = TensorAccessor(k_a,  k_addr,  pg_b8);
    const auto v_acc  = TensorAccessor(v_a,  v_addr,  pg_b8);
    const auto qi_acc = TensorAccessor(qi_a, qi_addr, pg_b16);
    const auto kv_acc = TensorAccessor(kv_a, kv_addr, 1024);
    const auto q0_acc = TensorAccessor(q0_a, q0_addr, pg_b8);
    const auto q1_acc = TensorAccessor(q1_a, q1_addr, pg_b8);
    const auto q2_acc = TensorAccessor(q2_a, q2_addr, pg_b8);
    const auto q3_acc = TensorAccessor(q3_a, q3_addr, pg_b8);
    const auto q4_acc = TensorAccessor(q4_a, q4_addr, pg_b8);

    const uint32_t row_base = get_write_ptr(cb_row);

    for (uint32_t i = 0; i < nu; i++) {
        const uint32_t u = u0 + i;
        const uint32_t rt = u >> 1;
        const uint32_t half = u & 1u;
        const uint32_t r0 = rt << 5;

        const uint32_t g0    = (NKV == 1) ? 0u : (half * (NKV >> 1));
        const uint32_t g_cnt = (NKV == 1) ? (half == 0u ? 1u : 0u) : (NKV >> 1);
        for (uint32_t g = g0; g < g0 + g_cnt; g++) {
            cb_wait_front(cb_out8, 8);
            const uint32_t vp = get_read_ptr(cb_out8);
            const uint32_t v_base = (g * Rt_tot + rt) * 8;
            for (uint32_t d = 0; d < 8; d++) noc_async_write_page(v_base + d, v_acc, vp + d * pg_b8);
            noc_async_write_barrier();
            cb_pop_front(cb_out8, 8);

            cb_wait_front(cb_out8, 8);
            const uint32_t kp = get_read_ptr(cb_out8);
            const uint32_t k_base = (g * Rt_tot + rt) * 8;
            for (uint32_t d = 0; d < 8; d++) noc_async_write_page(k_base + d, k_acc, kp + d * pg_b8);
            noc_async_write_barrier();
            cb_pop_front(cb_out8, 8);

            cb_wait_front(cb_vb16, 8);
            cb_wait_front(cb_kb16, 8);
            if (r0 < valid) {
                invalidate_l1_cache();
                const uint32_t n_rows = (valid - r0) < 32 ? (valid - r0) : 32;
                const uint32_t* vt = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_vb16));
                const uint32_t* kt = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_kb16));
                const uint32_t kv_batch_base = (slot0 + g) * max_ctx + start + r0;
                for (uint32_t lr = 0; lr < n_rows; lr++) {
                    const uint32_t slot = lr & 3u;
                    const uint32_t raddr = row_base + (slot << 10);
                    untilize_row_vk(vt, kt, reinterpret_cast<uint32_t*>(raddr), lr);
                    noc_async_write(raddr, kv_acc.get_noc_addr(kv_batch_base + lr), 1024);
                    if (slot == 3u) noc_async_write_barrier();
                }
                noc_async_write_barrier();
            }
            cb_pop_front(cb_vb16, 8);
            cb_pop_front(cb_kb16, 8);
        }

        uint32_t q_part = 0, q_rt = rt, q_rt_stride = Rt_tot;
        if constexpr (Q_SPLIT == 1) {
            if (rt < 64)       { q_part = 0; q_rt = rt;       q_rt_stride = 64; }
            else if (rt < 112) { q_part = 1; q_rt = rt - 64;  q_rt_stride = 48; }
            else if (rt < 160) { q_part = 2; q_rt = rt - 112; q_rt_stride = 48; }
            else if (rt < 208) { q_part = 3; q_rt = rt - 160; q_rt_stride = 48; }
            else               { q_part = 4; q_rt = rt - 208; q_rt_stride = 48; }
        } else if constexpr (Q_SPLIT == 2) {
            if (rt < 64)       { q_part = 0; q_rt = rt;       q_rt_stride = 64; }
            else if (rt < 160) { q_part = 1; q_rt = rt - 64;  q_rt_stride = 96; }
            else               { q_part = 2; q_rt = rt - 160; q_rt_stride = 96; }
        }
        const uint32_t h0 = half * NH_H;
        for (uint32_t h = h0; h < h0 + NH_H; h++) {
            cb_wait_front(cb_out8, 8);
            const uint32_t qp = get_read_ptr(cb_out8);
            const uint32_t qb = (h * q_rt_stride + q_rt) * 8;
            if constexpr (Q_SPLIT == 0) {
                for (uint32_t d = 0; d < 8; d++) noc_async_write_page(qb + d, q0_acc, qp + d * pg_b8);
            } else if constexpr (Q_SPLIT == 2) {
                if (q_part == 0)      { for (uint32_t d = 0; d < 8; d++) noc_async_write_page(qb + d, q0_acc, qp + d * pg_b8); }
                else if (q_part == 1) { for (uint32_t d = 0; d < 8; d++) noc_async_write_page(qb + d, q1_acc, qp + d * pg_b8); }
                else                  { for (uint32_t d = 0; d < 8; d++) noc_async_write_page(qb + d, q2_acc, qp + d * pg_b8); }
            } else {
                if (q_part == 0)      { for (uint32_t d = 0; d < 8; d++) noc_async_write_page(qb + d, q0_acc, qp + d * pg_b8); }
                else if (q_part == 1) { for (uint32_t d = 0; d < 8; d++) noc_async_write_page(qb + d, q1_acc, qp + d * pg_b8); }
                else if (q_part == 2) { for (uint32_t d = 0; d < 8; d++) noc_async_write_page(qb + d, q2_acc, qp + d * pg_b8); }
                else if (q_part == 3) { for (uint32_t d = 0; d < 8; d++) noc_async_write_page(qb + d, q3_acc, qp + d * pg_b8); }
                else                  { for (uint32_t d = 0; d < 8; d++) noc_async_write_page(qb + d, q4_acc, qp + d * pg_b8); }
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out8, 8);
        }

        const uint32_t ih0 = half * IDXH_H;
        for (uint32_t h = ih0; h < ih0 + IDXH_H; h++) {
            cb_wait_front(cb_qiout, 4);
            const uint32_t qip = get_read_ptr(cb_qiout);
            const uint32_t qib = (h * Rt_tot + rt) * 4;
            for (uint32_t d = 0; d < 4; d++) noc_async_write_page(qib + d, qi_acc, qip + d * pg_b16);
            noc_async_write_barrier();
            cb_pop_front(cb_qiout, 4);
        }
    }
}
