// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// ep5 tp4d (Exit the Moat, Episode 5; DF_BD_CSTAGE=1 / DF_CSTAGE1=1): the DFlash2 drafter's step inputs put together
// on the card from ONE tile of integers. On the card since bring-up:
//   tabA  bf16 ROW_MAJOR [1, 1, positions, 256]: the rope row (cos | sin) of every position (512-byte pages)
// The host uploads per step (the only upload between two steps):
//   post  bf16 TILE [1, 1, 32, 32], integers as bit patterns: bytes 0..255 ring rows (8 int32 per stream),
//         256..319 two integers per stream (mask kernel), 320..383 `off` per stream (the block's first position -
//         p_ctx), 384..447 p_ctx per stream (the first position of this step's context rows), 512..767 the tokens.
// This program builds the graph's inputs for S streams (R = 8 S rows), one job per core, pure copies:
//   mode 3: a tile of the block rope (cos_b / sin_b [1, 1, R, 128]): row 8 i + t = tabA row p_ctx_i + off_i + t
//   mode 4: a tile of the context rope (cos_c / sin_c): row 8 i + lane = tabA row p_ctx_i + (lane - p_ctx_i) % 8
//   mode 5: a tile of the context permutation [1, 1, R, R]: row 8 i + lane has 1.0 at column 8 i + (lane - p_ctx_i) % 8
//   mode 1: the tokens: DS_TOKB bytes from byte 512 of post -> the token tensor
// Runtime args: tabA, post addresses, mode, dst address, dst page, a (first row of the tile), b (mode 3 / 4: byte
// offset of the 32 columns in a tabA row; mode 5: the tile's first column).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr auto aa = TensorAccessorArgs<0>();
    constexpr auto ta = TensorAccessorArgs<aa.next_compile_time_args_offset()>();
    constexpr auto ka = TensorAccessorArgs<ta.next_compile_time_args_offset()>();
    constexpr uint32_t R = DS_R;
    const uint32_t taba_addr = get_arg_val<uint32_t>(0);
    const uint32_t post_addr = get_arg_val<uint32_t>(1);
    const uint32_t mode = get_arg_val<uint32_t>(2);
    const uint32_t dst_addr = get_arg_val<uint32_t>(3);
    const uint32_t dst_page = get_arg_val<uint32_t>(4);
    const uint32_t a = get_arg_val<uint32_t>(5);
    const uint32_t b = get_arg_val<uint32_t>(6);
    const auto post = TensorAccessor(ta, post_addr, 2048);
    CircularBuffer cb(0);
    cb.reserve_back(1);
    const uint32_t l1 = cb.get_write_ptr();  // [tile 2048 B][32 rows x 64 B][128 B]
    if (mode == 1) {
        const auto tok = TensorAccessor(ka, dst_addr, DS_TOKB);
        noc_async_read(post.get_noc_addr(0, 512), l1, 256);
        noc_async_read_barrier();
        noc_async_write(l1, tok.get_noc_addr(0), DS_TOKB);
        noc_async_write_barrier();
        return;
    }
    const auto taba = TensorAccessor(aa, taba_addr, 512);
    const auto dst = TensorAccessor(ta, dst_addr, 2048);
    const uint32_t sc = l1 + 2048, lo = l1 + 4096;
    noc_async_read(post.get_noc_addr(0, 320), lo, 128);  // off[16], p_ctx[16]
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* off = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lo);
    volatile tt_l1_ptr uint32_t* pcx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lo + 64);
    const uint32_t nrows = R - a < 32 ? R - a : 32;
    uint32_t* t = reinterpret_cast<uint32_t*>(l1);
    if (mode == 3 || mode == 4) {
        for (uint32_t rr = 0; rr < nrows; rr++) {
            const uint32_t row = a + rr, i = row / 8, l = row % 8;
            const uint32_t pc = pcx[i];
            const uint32_t pos = mode == 3 ? pc + off[i] + l : pc + ((l + 8 - pc % 8) % 8);
            noc_async_read(taba.get_noc_addr(pos, b), sc + rr * 64, 64);
        }
        noc_async_read_barrier();
        for (uint32_t w = 0; w < 512; w++) {
            t[w] = 0;
        }
        for (uint32_t rr = 0; rr < nrows; rr++) {
            const uint32_t* s = reinterpret_cast<const uint32_t*>(sc + rr * 64);
            const uint32_t f = (rr / 16) * 2;
            uint32_t* x = t + f * 128 + (rr % 16) * 8;
            uint32_t* y = t + (f + 1) * 128 + (rr % 16) * 8;
            for (uint32_t w = 0; w < 8; w++) {
                x[w] = s[w];
                y[w] = s[8 + w];
            }
        }
    } else if (mode == 5) {
        for (uint32_t w = 0; w < 512; w++) {
            t[w] = 0;
        }
        uint16_t* h = reinterpret_cast<uint16_t*>(l1);
        for (uint32_t rr = 0; rr < nrows; rr++) {
            const uint32_t row = a + rr, i = row / 8, l = row % 8;
            const uint32_t col = 8 * i + ((l + 8 - pcx[i] % 8) % 8);
            if (col >= b && col < b + 32) {
                const uint32_t c = col - b;
                h[((rr / 16) * 2 + c / 16) * 256 + (rr % 16) * 16 + (c % 16)] = 0x3F80;  // bf16 1.0
            }
        }
    } else {
        return;
    }
    noc_async_write(l1, dst.get_noc_addr(dst_page), 2048);
    noc_async_write_barrier();
}
