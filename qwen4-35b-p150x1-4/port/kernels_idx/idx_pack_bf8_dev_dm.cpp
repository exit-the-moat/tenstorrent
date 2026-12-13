// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// idx_pack_bf8_dev_dm.cpp: Trace-safe 1-core decode packer for IdxStoreBF8.
// Reads pos = pos_dev[r_idx], computes pg = pos >> 7 (blk = pos >> 2, pg = blk >> 5),
// and packs the 4 bfloat8_b tiles of src_tile [1, 1, 32, 128] into dst_pages[pg] (4352 B).
//
// CTAs: [R_IDX] + TensorAccessorArgs(src_tile, pos_dev, dst_pages)
// Common RTAs: [src_addr, pos_addr, dst_addr]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t R_IDX = get_compile_time_arg_val(0);
    constexpr uint32_t TB = 1088u;
    constexpr uint32_t PB = 4u * TB; // 4352 B

    constexpr auto src_a = TensorAccessorArgs<1>();
    constexpr auto pos_a = TensorAccessorArgs<src_a.next_compile_time_args_offset()>();
    constexpr auto dst_a = TensorAccessorArgs<pos_a.next_compile_time_args_offset()>();

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t pos_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(2);

    const auto srcT = TensorAccessor(src_a, src_addr, TB);
    const auto posT = TensorAccessor(pos_a, pos_addr, 64u);
    const auto dstT = TensorAccessor(dst_a, dst_addr, PB);

    CircularBuffer c0(0), c1(1);
    c0.reserve_back(1);
    c1.reserve_back(1);
    const uint32_t l1_dat = c0.get_write_ptr();
    const uint32_t l1_pos = c1.get_write_ptr();

    noc_async_read(posT.get_noc_addr(0), l1_pos, 64u);
    noc_async_read(srcT.get_noc_addr(0u), l1_dat,           TB);
    noc_async_read(srcT.get_noc_addr(1u), l1_dat + TB,      TB);
    noc_async_read(srcT.get_noc_addr(2u), l1_dat + 2u * TB, TB);
    noc_async_read(srcT.get_noc_addr(3u), l1_dat + 3u * TB, TB);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t pos = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_pos)[R_IDX];
    const uint32_t pg  = pos >> 7;

    noc_async_write(l1_dat, dstT.get_noc_addr(pg), PB);
    noc_async_write_barrier();
}
