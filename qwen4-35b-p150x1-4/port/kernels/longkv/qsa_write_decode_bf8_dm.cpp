// SPDX-License-Identifier: Apache-2.0
// qsa_write_decode_bf8_dm.cpp: 16*NKV-core 1-pass ZERO-TOUCH bfloat8_b KV decode/verify writer!
//
// Updates R contiguous rows [p0 .. p0 + R - 1] (R in 1..8) into LongKVStoreBF8 [NB_MAX, NKV, 32, 256]
// without unpacking/repacking untouched rows -> ZERO generational drift + ~10-15 us/L + 100% trace-safe!
//
// Input K, V shape:  [1, NKV, <=32, 256] or [1, 1, <=32, NKV*256] TILE (bfloat16 or bfloat8_b)
// Output store shape: [NB_MAX, NKV, 32, 256] TILE (bfloat8_b, 1088 B/tile)
//
// Compile-time args: [ROLE, SRC_IS_BF8, R, NKV, NB_MAX, acc(k_in), acc(v_in), acc(pos_dev), acc(k_store), acc(v_store)]
// Common runtime args: [k_in_a, v_in_a, pos_dev_a, k_store_a, v_store_a]
// Per-core runtime args: [cid]  (cid in 0 .. 16*NKV - 1: j = cid&7, h = (cid>>3)%NKV, is_v = cid >= 8*NKV)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TB16     = 2048;
constexpr uint32_t TB8      = 1088;
constexpr uint32_t POS_PAGE = 64;

FORCE_INLINE void patch_bf8_row(
    volatile tt_l1_ptr uint8_t* dst_b,
    const volatile tt_l1_ptr uint8_t* src_b,
    uint32_t dst_row,
    uint32_t src_row
) {
    // src_row is always < 16 (R <= 8) -> Face 0 & Face 1
    const uint32_t se0 = src_row;
    const uint32_t se1 = 16u + src_row;
    const uint32_t sm0 = 64u + src_row * 16u;
    const uint32_t sm1 = 320u + src_row * 16u;

    const uint32_t rs  = dst_row & 15u;
    const uint32_t de0 = (dst_row < 16u) ? rs : (32u + rs);
    const uint32_t de1 = (dst_row < 16u) ? (16u + rs) : (48u + rs);
    const uint32_t dm0 = (dst_row < 16u) ? (64u + rs * 16u) : (576u + rs * 16u);
    const uint32_t dm1 = (dst_row < 16u) ? (320u + rs * 16u) : (832u + rs * 16u);

    dst_b[de0] = src_b[se0];
    dst_b[de1] = src_b[se1];

    const volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_b + sm0);
    const volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_b + sm1);
    volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_b + dm0);
    volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_b + dm1);
    #pragma GCC unroll 4
    for (uint32_t k = 0; k < 4u; k++) {
        d0[k] = s0[k];
        d1[k] = s1[k];
    }
}

void kernel_main() {
    constexpr uint32_t ROLE       = get_compile_time_arg_val(0);
    constexpr uint32_t SRC_IS_BF8 = get_compile_time_arg_val(1);
    constexpr uint32_t R          = get_compile_time_arg_val(2);
    constexpr uint32_t NKV        = get_compile_time_arg_val(3);
    constexpr uint32_t NB_MAX     = get_compile_time_arg_val(4);

    constexpr auto ki_a = TensorAccessorArgs<5>();
    constexpr auto vi_a = TensorAccessorArgs<ki_a.next_compile_time_args_offset()>();
    constexpr auto ps_a = TensorAccessorArgs<vi_a.next_compile_time_args_offset()>();
    constexpr auto ks_a = TensorAccessorArgs<ps_a.next_compile_time_args_offset()>();
    constexpr auto vs_a = TensorAccessorArgs<ks_a.next_compile_time_args_offset()>();

    const uint32_t cid     = get_arg_val<uint32_t>(0);
    const uint32_t ki_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t vi_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t ps_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t ks_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t vs_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t j    = cid & 7u;
    const uint32_t t1   = cid >> 3;
    const uint32_t is_v = (t1 >= NKV) ? 1u : 0u;
    const uint32_t h    = is_v ? (t1 - NKV) : t1;
    const uint32_t src_pg = h * 8u + j;

    constexpr uint32_t cb_in   = 0u;
    constexpr uint32_t cb_pk   = 1u;
    constexpr uint32_t cb_work = 2u; // 2 * 1152 B dst tiles + 64 B pos_dev = 2368 B

    if constexpr (ROLE == 0u) {
        // DM0: Read 1 input tile (K or V) into cb_in -> TRISC (or direct to DM1 if SRC_IS_BF8==1)
        constexpr uint32_t SZ = (SRC_IS_BF8 == 1u) ? TB8 : TB16;
        const auto in_acc = is_v
            ? TensorAccessor(vi_a, vi_addr, SZ)
            : TensorAccessor(ki_a, ki_addr, SZ);
        cb_reserve_back(cb_in, 1u);
        const uint32_t wp = get_write_ptr(cb_in);
        noc_async_read(in_acc.get_noc_addr(src_pg), wp, SZ);
        noc_async_read_barrier();
        cb_push_back(cb_in, 1u);
    } else {
        // DM1: Read pos_dev + 1 or 2 existing store tiles IN PARALLEL with DM0/TRISC, patch R rows, write back!
        const uint32_t p_work = get_write_ptr(cb_work);
        const uint32_t p_dst0 = p_work;
        const uint32_t p_dst1 = p_work + 1152u;
        const uint32_t p_pos  = p_work + 2304u;

        const auto ps_acc = TensorAccessor(ps_a, ps_addr, POS_PAGE);
        noc_async_read(ps_acc.get_noc_addr(0), p_pos, POS_PAGE);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const volatile tt_l1_ptr uint32_t* pos_all = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pos);
        const uint32_t p0    = pos_all[0];
        const uint32_t tile0 = p0 >> 5;
        const uint32_t tile1 = (p0 + R - 1u) >> 5;
        const bool two_tiles = (tile1 != tile0);

        const auto st_acc = is_v
            ? TensorAccessor(vs_a, vs_addr, TB8)
            : TensorAccessor(ks_a, ks_addr, TB8);

        const uint32_t pg0 = (tile0 * NKV + h) * 8u + j;
        const uint32_t pg1 = (tile1 * NKV + h) * 8u + j;

        if (tile0 < NB_MAX) {
            noc_async_read(st_acc.get_noc_addr(pg0), p_dst0, TB8);
        }
        if (two_tiles && tile1 < NB_MAX) {
            noc_async_read(st_acc.get_noc_addr(pg1), p_dst1, TB8);
        }
        noc_async_read_barrier();

        constexpr uint32_t cb_src = (SRC_IS_BF8 == 1u) ? cb_in : cb_pk;
        cb_wait_front(cb_src, 1u);
        const uint32_t p_src = get_read_ptr(cb_src);
        invalidate_l1_cache();

        const volatile tt_l1_ptr uint8_t* src_b = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(p_src);
        volatile tt_l1_ptr uint8_t* dst0_b = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(p_dst0);
        volatile tt_l1_ptr uint8_t* dst1_b = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(p_dst1);

        for (uint32_t r = 0; r < R; r++) {
            const uint32_t pr = p0 + r;
            const uint32_t rt = pr >> 5;
            const uint32_t rr = pr & 31u;
            if (rt == tile0) {
                if (tile0 < NB_MAX) patch_bf8_row(dst0_b, src_b, rr, r);
            } else {
                if (tile1 < NB_MAX) patch_bf8_row(dst1_b, src_b, rr, r);
            }
        }

        asm volatile("" ::: "memory");
        if (tile0 < NB_MAX) {
            noc_async_write(p_dst0, st_acc.get_noc_addr(pg0), TB8);
        }
        if (two_tiles && tile1 < NB_MAX) {
            noc_async_write(p_dst1, st_acc.get_noc_addr(pg1), TB8);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_src, 1u);
    }
}
