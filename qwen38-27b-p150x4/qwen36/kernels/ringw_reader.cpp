// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// ep5 tp4d (Exit the Moat, Episode 5; DF_RINGK=1): the DFlash2 drafter's KV ring write of one layer as ONE
// data-movement program, instead of reshape + pad + to_memory_config + paged_update_cache per source (and, in the
// batched drafter, per stream or head). Per cache user u = (stream, head, lane):
//   ring K row r    <- context K row     ring K row BROW <- block K row
//   ring V row r    <- context V row     ring V row BROW <- block V row
// r is read from the stream's int32 index tensor (the same tensor paged_update_cache took as update_idxs_tensor).
// Sources: bf16 TILE tensors [1, heads, rows, 128], a user's row = row `srow` of the WT tiles from page `spage`.
// Rings: bf16 TILE [users, 1, S_LANE, 128]; a user's block starts at page `dpage`.
// A bf16 row inside a tile = 32 bytes in each of two faces; DRAM is written in 64-byte row pairs (read the pair of
// the destination, replace one row, write it back). A user's four writes run in the op chain's order on one core
// (the trash row and the block row share a pair); different users never share a tile. Pure copies.
// Runtime args: kc, vc, kb, vb, rk, rv, nu, then nu x (spage, srow, dpage, idx_addr, idx_word).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t WT = RW_WT;      // tiles per row (head_dim / 32)
    constexpr uint32_t BROW = RW_BROW;  // the block's ring row
    constexpr auto sa = TensorAccessorArgs<0>();
    constexpr auto ra = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    constexpr auto ia = TensorAccessorArgs<ra.next_compile_time_args_offset()>();
    uint32_t i = 0;
    uint32_t src_addr[4];
    for (uint32_t k = 0; k < 4; k++) {
        src_addr[k] = get_arg_val<uint32_t>(i++);  // kc, vc, kb, vb
    }
    const uint32_t rk_addr = get_arg_val<uint32_t>(i++);
    const uint32_t rv_addr = get_arg_val<uint32_t>(i++);
    const uint32_t nu = get_arg_val<uint32_t>(i++);
    constexpr uint32_t tb = 2048;
    const auto rk = TensorAccessor(ra, rk_addr, tb);
    const auto rv = TensorAccessor(ra, rv_addr, tb);
    CircularBuffer cb(0);
    cb.reserve_back(1);
    const uint32_t l1 = cb.get_write_ptr();  // WT * 2 slots of [dst pair 64 B | src pair 64 B], then 64 B for the index
    const uint32_t lp = l1 + WT * 2 * 128;

    for (uint32_t u = 0; u < nu; u++) {
        const uint32_t spage = get_arg_val<uint32_t>(i++);
        const uint32_t srow = get_arg_val<uint32_t>(i++);
        const uint32_t dpage = get_arg_val<uint32_t>(i++);
        const uint32_t idx_addr = get_arg_val<uint32_t>(i++);
        const uint32_t idx_word = get_arg_val<uint32_t>(i++);
        {
            const auto it = TensorAccessor(ia, idx_addr, RW_IDX_PAGE);
            // the 64-byte run that holds word idx_word (the index tensor's pages are RW_IDX_PAGE bytes)
            noc_async_read(it.get_noc_addr((idx_word * 4) / RW_IDX_PAGE, ((idx_word * 4) % RW_IDX_PAGE) & ~63u), lp, 64);
            noc_async_read_barrier();
        }
        const uint32_t r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lp)[idx_word % 16];
        const uint32_t sp = srow & ~1u;
        const uint32_t s_off = (sp / 16) * 1024 + (sp % 16) * 32;
        const uint32_t s_sel = (srow & 1u) * 32;
        // op chain order: context K, context V, block K, block V
        for (uint32_t k = 0; k < 4; k++) {
            const auto src = TensorAccessor(sa, src_addr[k], tb);
            const auto& dst = (k & 1u) ? rv : rk;
            const uint32_t row = (k < 2) ? r : BROW;
            const uint32_t dp = row % 32 & ~1u;
            const uint32_t d_off = (dp / 16) * 1024 + (dp % 16) * 32;
            const uint32_t d_sel = (row & 1u) * 32;
            const uint32_t dt = dpage + (row / 32) * WT;
            for (uint32_t c = 0; c < WT; c++) {
                for (uint32_t f = 0; f < 2; f++) {
                    const uint32_t slot = l1 + (c * 2 + f) * 128;
                    noc_async_read(dst.get_noc_addr(dt + c, f * 512 + d_off), slot, 64);
                    noc_async_read(src.get_noc_addr(spage + c, f * 512 + s_off), slot + 64, 64);
                }
            }
            noc_async_read_barrier();
            for (uint32_t j = 0; j < WT * 2; j++) {
                volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + j * 128 + d_sel);
                volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + j * 128 + 64 + s_sel);
                for (uint32_t w = 0; w < 8; w++) {
                    d[w] = s[w];
                }
            }
            for (uint32_t c = 0; c < WT; c++) {
                for (uint32_t f = 0; f < 2; f++) {
                    noc_async_write(l1 + (c * 2 + f) * 128, dst.get_noc_addr(dt + c, f * 512 + d_off), 64);
                }
            }
            noc_async_write_barrier();
        }
    }
}
