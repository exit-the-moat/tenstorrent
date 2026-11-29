// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// ep5 tp4d (Exit the Moat, Episode 5; DF_BD_CSTAGE=1): the DFlash2 drafter's attention mask written on the card.
// With DF_RING_POS a stream's KV ring holds the context positions lo .. start - 1, position p in lane p % 8 at ring
// row (p / 8) % CTX_ROWS. So key slot (lane, row) holds the latest p <= start - 1 with p = row * 8 + lane modulo
// M = 8 * CTX_ROWS, and query t (position start + t) sees it iff
//     age = ((start - 1) - (row * 8 + lane)) mod M  <=  min(start - 1 - lo, WINDOW - 2 - t).
// The block row (BROW) is always visible, the trash row never. The host uploads two integers per stream
// (A = (start - 1) mod M, thr0 = start - 1 - lo) instead of a [32, 8 * S_LANE] mask per stream.
// Mask tensor: bf16 TILE [streams, 1, 32, 8 * S_LANE]; only query rows 0..7 are written (rows 8..31 are constant,
// set once from the host): 256 bytes at the start of faces 0 and 1 of every tile.
// Runtime args: ctl address, mask address, stream, first tile, tile count.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr int32_t LT = DM_LT;            // tiles per lane (S_LANE / 32)
    constexpr int32_t KT = DM_KT;            // tiles per stream (8 * LT)
    constexpr int32_t CTX_ROWS = DM_CTX_ROWS;
    constexpr int32_t BROW = DM_BROW;
    constexpr int32_t WINDOW = DM_WINDOW;
    constexpr int32_t M = 8 * CTX_ROWS;
    constexpr uint16_t NEG = DM_NEG;
    constexpr auto ca = TensorAccessorArgs<0>();
    constexpr auto ma = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const uint32_t ctl_addr = get_arg_val<uint32_t>(0);
    const uint32_t mask_addr = get_arg_val<uint32_t>(1);
    const uint32_t s = get_arg_val<uint32_t>(2);
    const uint32_t t0 = get_arg_val<uint32_t>(3);
    const uint32_t tn = get_arg_val<uint32_t>(4);
    const auto ctl = TensorAccessor(ca, ctl_addr, DM_CTL_PAGE);  // the integers: 64 bytes at page DM_CTL_ROW
    const auto mk = TensorAccessor(ma, mask_addr, 2048);
    CircularBuffer cb(0);
    cb.reserve_back(1);
    const uint32_t l1 = cb.get_write_ptr();  // [face 0 rows 0..7: 256 B][face 1 rows 0..7: 256 B][ctl: 64 B]
    noc_async_read(ctl.get_noc_addr(DM_CTL_ROW, DM_CTL_OFF), l1 + 512, 64);
    noc_async_read_barrier();
    volatile tt_l1_ptr int32_t* P = reinterpret_cast<volatile tt_l1_ptr int32_t*>(l1 + 512);
    const int32_t A = P[2 * s];
    const int32_t thr0 = P[2 * s + 1];
    volatile tt_l1_ptr uint16_t* b = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1);
    for (uint32_t t = t0; t < t0 + tn; t++) {
        const int32_t lane = (int32_t)t / LT;
        const int32_t r0 = ((int32_t)t % LT) * 32;
        for (int32_t col = 0; col < 32; col++) {
            const int32_t r = r0 + col;
            int32_t age = 0x7fffffff;  // trash row: never visible
            if (r == BROW) {
                age = -0x7fffffff;  // the block: always visible
            } else if (r < CTX_ROWS) {
                age = A - (r * 8 + lane);
                if (age < 0) {
                    age += M;
                }
            }
            const uint32_t o = (col / 16) * 128 + (col % 16);
            for (int32_t q = 0; q < 8; q++) {
                int32_t thr = WINDOW - 2 - q;
                if (thr0 < thr) {
                    thr = thr0;
                }
                b[o + q * 16] = (age <= thr) ? 0 : NEG;
            }
        }
        noc_async_write(l1, mk.get_noc_addr(s * KT + t, 0), 256);
        noc_async_write(l1 + 256, mk.get_noc_addr(s * KT + t, 512), 256);
        noc_async_write_barrier();
    }
}
