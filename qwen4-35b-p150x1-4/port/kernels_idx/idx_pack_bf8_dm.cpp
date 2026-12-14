// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// idx_pack_bf8_dm.cpp: Fast 110-core packer from bfloat8_b TILE [1, 1, N_PAGES*32, 128]
// directly into compact IdxStoreBF8 raw pages [1, 1, MAX_PAGES, 4352] uint8 RM at page_off.
//
// CTAs: [NC] + TensorAccessorArgs(src_tile, dst_pages)
// Common RTAs: [src_addr, dst_addr, n_pages, page_off]
// Per-core RTA: [cid]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"


template <uint32_t OFF, uint32_t PT_B>
FORCE_INLINE const volatile tt_l1_ptr uint32_t* _pt_load_impl(uint32_t p_pt, uint32_t pt_addr) {
    constexpr auto pt_a = TensorAccessorArgs<OFF>();
    const auto pt_acc = TensorAccessor(pt_a, pt_addr, PT_B);
    noc_async_read(pt_acc.get_noc_addr(0), p_pt, PT_B);
    return reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pt);
}
template <uint32_t U, uint32_t OFF, uint32_t PT_B>
FORCE_INLINE const volatile tt_l1_ptr uint32_t* _pt_load(uint32_t p_pt, uint32_t pt_addr) {
    if constexpr (U == 1u) {
        return _pt_load_impl<OFF, PT_B>(p_pt, pt_addr);
    }
    return nullptr;
}

void kernel_main() {
    constexpr uint32_t NC       = get_compile_time_arg_val(0);
    constexpr uint32_t USE_PT   = get_compile_time_arg_val(1);
    constexpr uint32_t PT_BYTES = get_compile_time_arg_val(2);
    constexpr uint32_t TB = 1088u;
    constexpr uint32_t PB = 4u * TB; // 4352 B = 4 bfloat8_b tiles = 32 blocks x 128 dims

    constexpr auto src_a = TensorAccessorArgs<3>();
    constexpr auto dst_a = TensorAccessorArgs<src_a.next_compile_time_args_offset()>();

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t n_pages  = get_common_arg_val<uint32_t>(2);
    const uint32_t page_off = get_common_arg_val<uint32_t>(3);
    const uint32_t pt_addr  = (USE_PT == 1u) ? get_common_arg_val<uint32_t>(4) : 0u;
    const uint32_t cid      = get_arg_val<uint32_t>(0);

    const auto srcT = TensorAccessor(src_a, src_addr, TB);
    const auto dstT = TensorAccessor(dst_a, dst_addr, PB);

    const volatile tt_l1_ptr uint32_t* pt_ptr = nullptr;
    if constexpr (USE_PT == 1u) {
        CircularBuffer c1(1);
        c1.reserve_back(1);
        pt_ptr = _pt_load<USE_PT, dst_a.next_compile_time_args_offset(), PT_BYTES>(c1.get_write_ptr(), pt_addr);
        noc_async_read_barrier();
        invalidate_l1_cache();
    }

    CircularBuffer c0(0);
    c0.reserve_back(1);
    const uint32_t l1 = c0.get_write_ptr();

    for (uint32_t p = cid; p < n_pages; p += NC) {
        const uint32_t t0 = p * 4u;
        noc_async_read(srcT.get_noc_addr(t0),      l1,          TB);
        noc_async_read(srcT.get_noc_addr(t0 + 1u), l1 + TB,     TB);
        noc_async_read(srcT.get_noc_addr(t0 + 2u), l1 + 2u * TB, TB);
        noc_async_read(srcT.get_noc_addr(t0 + 3u), l1 + 3u * TB, TB);
        noc_async_read_barrier();
        const uint32_t log_pg = page_off + p;
        const uint32_t phys_pg = (USE_PT == 1u) ? ((pt_ptr[log_pg >> 3] << 3) | (log_pg & 7u)) : log_pg;
        noc_async_write(l1, dstT.get_noc_addr(phys_pg), PB);
        noc_async_write_barrier();
    }
}
