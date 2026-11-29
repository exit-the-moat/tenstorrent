// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// ep5 tp4d (Exit the Moat, Episode 5; DF_DEXP=1): the DFlash2 drafter's dynamic-conv group expansion as a copy.
// The drafter's kernel projection gives 4 x GROUPS coefficients per row (prepare / finish x two offsets); each
// coefficient belongs to GS = 16 consecutive channels. The op chain expands every [rows, GROUPS] part with a one-hot
// matmul [GROUPS, 16 GROUPS] (4 matmuls per projection, 40 per drafter pass). This program writes the same values:
// one job = one tile of the projection (32 groups of one part) -> its 16 output tiles (32 channels each: the
// left 16 columns = group 2 k, the right 16 = group 2 k + 1). Pure copies of bf16 bit patterns.
// A bf16 tile = 4 faces of 16 x 16: row r, columns 0..15 = face 2 (r / 16) at (r % 16) * 32 bytes, columns 16..31
// = the next face.
// Runtime args: projection address, output address, source page, first output page, row count.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr auto pa = TensorAccessorArgs<0>();
    constexpr auto oa = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    const uint32_t proj_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t src_page = get_arg_val<uint32_t>(2);
    const uint32_t dst_page0 = get_arg_val<uint32_t>(3);
    const uint32_t nrows = get_arg_val<uint32_t>(4);
    constexpr uint32_t tb = 2048;
    const auto proj = TensorAccessor(pa, proj_addr, tb);
    const auto out = TensorAccessor(oa, out_addr, tb);
    CircularBuffer cb(0);
    cb.reserve_back(1);
    const uint32_t l1 = cb.get_write_ptr();  // [projection tile][16 output tiles]
    noc_async_read(proj.get_noc_addr(src_page), l1, tb);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* P = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1);
    for (uint32_t k = 0; k < 16; k++) {
        const uint32_t buf = l1 + tb * (1 + k);
        volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
        if (nrows < 32) {
            for (uint32_t w = 0; w < 512; w++) {
                t[w] = 0;
            }
        }
        const uint32_t c = 2 * k;  // the two groups' columns in the projection tile: c, c + 1 (same face)
        for (uint32_t r = 0; r < nrows; r++) {
            const uint32_t f = (r / 16) * 2;
            const uint32_t sp = (f + c / 16) * 256 + (r % 16) * 16 + (c % 16);
            const uint32_t v0 = P[sp], v1 = P[sp + 1];
            const uint32_t w0 = v0 | (v0 << 16), w1 = v1 | (v1 << 16);
            volatile tt_l1_ptr uint32_t* a = t + f * 128 + (r % 16) * 8;
            volatile tt_l1_ptr uint32_t* b = t + (f + 1) * 128 + (r % 16) * 8;
            for (uint32_t w = 0; w < 8; w++) {
                a[w] = w0;
                b[w] = w1;
            }
        }
        noc_async_write(buf, out.get_noc_addr(dst_page0 + k), tb);
    }
    noc_async_write_barrier();
}
