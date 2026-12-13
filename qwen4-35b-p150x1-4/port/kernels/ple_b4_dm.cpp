// SPDX-License-Identifier: Apache-2.0
// ple_b4_dm.cpp: 64-core on-card B=4 (M=32) PLE history/tap builder (MODE=0) and
// heterogeneous-keep commit/rollback from L1 GDNBatchMeta (MODE=1, PLE_COMMIT=1).
//
// Tensors:
//   gvn, tap0, tap1, tap2: [1, 4, 32, 2048] bf16 TILE (256 tiles; rows b*8..b*8+7 = stream b)
//   cbuf, chist:           [4, 4, 32, 2048] bf16 TILE (1024 tiles; stream b at b*256 + tid)
//   meta (PLE_COMMIT):     [1, 80] uint32 RM in L1 (page_size=320; words 0..3 = keeps[0..3] in 0..8)
//
// Compile-time args:
//   MODE=0: [0, 256, 0, acc(cbuf), acc(gvn), acc(chist), acc(tap0), acc(tap1), acc(tap2)]
//   MODE=1: [1, 256, 0, acc(chist), acc(cbuf), acc(meta)]
// Common runtime args:
//   MODE=0: [cbuf_a, gvn_a, chist_a, tap0_a, tap1_a, tap2_a]
//   MODE=1: [chist_a, cbuf_a, meta_a]
// Per-core runtime args: [t0, nt]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t row_off(uint32_t r) {
    return (r < 16u) ? (r << 5) : (1024u + ((r - 16u) << 5));
}

FORCE_INLINE void copy_row(uint32_t dst_tile, uint32_t dr, uint32_t src_tile, uint32_t sr) {
    const uint32_t doff = row_off(dr);
    const uint32_t soff = row_off(sr);
    volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + doff);
    const volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_tile + soff);
    volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + doff + 512u);
    const volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_tile + soff + 512u);
    #pragma GCC unroll 8
    for (uint32_t w = 0; w < 8; w++) {
        d0[w] = s0[w];
        d1[w] = s1[w];
    }
}

void kernel_main() {
    constexpr uint32_t B_RAW = get_compile_time_arg_val(2);
    constexpr uint32_t B_S = (B_RAW == 0u) ? 4u : B_RAW;
    constexpr uint32_t R_S = 32u / B_S;
    const uint32_t t0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    if (nt == 0) return;

#ifndef PLE_COMMIT
    constexpr auto cb_a = TensorAccessorArgs<3>();
    constexpr auto gv_a = TensorAccessorArgs<cb_a.next_compile_time_args_offset()>();
    constexpr auto ch_a = TensorAccessorArgs<gv_a.next_compile_time_args_offset()>();
    constexpr auto t0_a = TensorAccessorArgs<ch_a.next_compile_time_args_offset()>();
    constexpr auto t1_a = TensorAccessorArgs<t0_a.next_compile_time_args_offset()>();
    constexpr auto t2_a = TensorAccessorArgs<t1_a.next_compile_time_args_offset()>();

    const auto cb  = TensorAccessor(cb_a, get_common_arg_val<uint32_t>(0), 2048);
    const auto gv  = TensorAccessor(gv_a, get_common_arg_val<uint32_t>(1), 2048);
    const auto ch  = TensorAccessor(ch_a, get_common_arg_val<uint32_t>(2), 2048);
    const auto tp0 = TensorAccessor(t0_a, get_common_arg_val<uint32_t>(3), 2048);
    const auto tp1 = TensorAccessor(t1_a, get_common_arg_val<uint32_t>(4), 2048);
    const auto tp2 = TensorAccessor(t2_a, get_common_arg_val<uint32_t>(5), 2048);

    const uint32_t b_ptr = get_write_ptr(0);
    const uint32_t p_cb = b_ptr + 0 * 2048;
    const uint32_t p_gv = b_ptr + 1 * 2048;
    const uint32_t p_ch = b_ptr + 2 * 2048;
    const uint32_t p_t0 = b_ptr + 3 * 2048;
    const uint32_t p_t1 = b_ptr + 4 * 2048;
    const uint32_t p_t2 = b_ptr + 5 * 2048;

    for (uint32_t i = 0; i < nt; i++) {
        const uint32_t tid = t0 + i;
        noc_async_read(gv.get_noc_addr(tid), p_gv, 2048);
        noc_async_read_barrier();

        for (uint32_t s = 0; s < B_S; s++) {
            const uint32_t stid = s * 256u + tid;
            noc_async_read(cb.get_noc_addr(stid), p_cb, 2048);
            noc_async_read_barrier();
            invalidate_l1_cache();

            const uint32_t r0 = s * R_S;
            for (uint32_t r = 0; r < 9; r++) copy_row(p_ch, r, p_cb, r);
            for (uint32_t r = 0; r < R_S; r++) copy_row(p_ch, 9u + r, p_gv, r0 + r);
            for (uint32_t r = 0; r < R_S; r++) {
                copy_row(p_t0, r0 + r, p_ch, r);
                copy_row(p_t1, r0 + r, p_ch, 3u + r);
                copy_row(p_t2, r0 + r, p_ch, 6u + r);
            }
            asm volatile("" ::: "memory");
            noc_async_write(p_ch, ch.get_noc_addr(stid), 2048);
            noc_async_write_barrier();
        }
        noc_async_write(p_t0, tp0.get_noc_addr(tid), 2048);
        noc_async_write(p_t1, tp1.get_noc_addr(tid), 2048);
        noc_async_write(p_t2, tp2.get_noc_addr(tid), 2048);
        noc_async_write_barrier();
    }
#else
    constexpr auto ch_a = TensorAccessorArgs<3>();
    constexpr auto cb_a = TensorAccessorArgs<ch_a.next_compile_time_args_offset()>();
    constexpr auto mt_a = TensorAccessorArgs<cb_a.next_compile_time_args_offset()>();

    const auto ch = TensorAccessor(ch_a, get_common_arg_val<uint32_t>(0), 2048);
    const auto cb = TensorAccessor(cb_a, get_common_arg_val<uint32_t>(1), 2048);
    const auto mt = TensorAccessor(mt_a, get_common_arg_val<uint32_t>(2), 320);

    const uint32_t b_ptr = get_write_ptr(0);
    const uint32_t p_ch = b_ptr + 0 * 2048;
    const uint32_t p_cb = b_ptr + 1 * 2048;
    const uint32_t p_mt = b_ptr + 2 * 2048;

    noc_async_read(mt.get_noc_addr(0), p_mt, 320);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* mt32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_mt);
    uint32_t keeps[B_S];
    for (uint32_t s = 0; s < B_S; s++) keeps[s] = mt32[s];

    for (uint32_t s = 0; s < B_S; s++) {
        const uint32_t kp = keeps[s];
        if (kp == 0) continue;
        for (uint32_t i = 0; i < nt; i++) {
            const uint32_t stid = s * 256u + t0 + i;
            noc_async_read(ch.get_noc_addr(stid), p_ch, 2048);
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t r = 0; r < 9; r++) {
                copy_row(p_cb, r, p_ch, kp + r);
            }
            asm volatile("" ::: "memory");
            noc_async_write(p_cb, cb.get_noc_addr(stid), 2048);
            noc_async_write_barrier();
        }
    }
#endif
}
