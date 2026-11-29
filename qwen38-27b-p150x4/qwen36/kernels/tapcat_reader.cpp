// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// ep5 tp4d (Exit the Moat, Episode 5; DF_BD_CSTAGE=1): the batched DFlash2 drafter's context input for all streams
// in ONE data-movement program: rows 0..7 of each live stream's tap tensor (bf16 TILE [1, 1, 8, W], the verify's
// output for that stream) into rows 8 i .. 8 i + 7 of the combined input [1, 1, 8 S, W]. Replaces one device copy
// per stream (outside the trace) and the concat of the S per-stream inputs (inside it).
// A bf16 tile = 4 faces of 16 x 16; rows 0..7 are the first 256 bytes of faces 0 and 1. The destination rows
// r0 .. r0 + 7 (r0 = 0, 8, 16 or 24) are 256 bytes at (r0 % 16) * 32 of faces 2 (r0 / 16) and 2 (r0 / 16) + 1.
// Whole 256-byte runs are written (64-byte aligned): no read-modify-write, pure copies.
// The source rows may also be a row group of a larger tensor (the verify's taps of all its streams): source page
// and row are arguments too.
// Runtime args: dst address, nseg, then TC_SEGS x (src address, src first page of the tile row, src r0,
// dst first page of the tile row, dst r0, first tile, tile count).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifndef TC_BATCH
#define TC_BATCH 8
#endif

void kernel_main() {
    constexpr auto sa = TensorAccessorArgs<0>();
    constexpr auto da = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    uint32_t i = 0;
    const uint32_t dst_addr = get_arg_val<uint32_t>(i++);
    const uint32_t nseg = get_arg_val<uint32_t>(i++);
    constexpr uint32_t tb = 2048;
    const auto dst = TensorAccessor(da, dst_addr, tb);
    CircularBuffer cb(0);
    cb.reserve_back(1);
    const uint32_t l1 = cb.get_write_ptr();  // TC_BATCH x [face 0 rows 0..7 | face 1 rows 0..7]
    for (uint32_t s = 0; s < nseg; s++) {
        const uint32_t src_addr = get_arg_val<uint32_t>(i++);
        const uint32_t spage = get_arg_val<uint32_t>(i++);
        const uint32_t sr0 = get_arg_val<uint32_t>(i++);
        const uint32_t dpage = get_arg_val<uint32_t>(i++);
        const uint32_t r0 = get_arg_val<uint32_t>(i++);
        const uint32_t t0 = get_arg_val<uint32_t>(i++);
        const uint32_t tn = get_arg_val<uint32_t>(i++);
        const auto src = TensorAccessor(sa, src_addr, tb);
        const uint32_t d_off = (r0 / 16) * 1024 + (r0 % 16) * 32;
        const uint32_t s_off = (sr0 / 16) * 1024 + (sr0 % 16) * 32;
        for (uint32_t t = t0; t < t0 + tn; t += TC_BATCH) {
            const uint32_t m = t0 + tn - t < TC_BATCH ? t0 + tn - t : TC_BATCH;
            for (uint32_t j = 0; j < m; j++) {
                noc_async_read(src.get_noc_addr(spage + t + j, s_off), l1 + j * 512, 256);
                noc_async_read(src.get_noc_addr(spage + t + j, s_off + 512), l1 + j * 512 + 256, 256);
            }
            noc_async_read_barrier();
            for (uint32_t j = 0; j < m; j++) {
                noc_async_write(l1 + j * 512, dst.get_noc_addr(dpage + t + j, d_off), 256);
                noc_async_write(l1 + j * 512 + 256, dst.get_noc_addr(dpage + t + j, d_off + 512), 256);
            }
            noc_async_write_barrier();
        }
    }
}
