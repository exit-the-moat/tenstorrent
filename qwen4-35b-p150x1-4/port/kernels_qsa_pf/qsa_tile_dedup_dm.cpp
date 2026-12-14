// SPDX-License-Identifier: Apache-2.0
//
// qsa_tile_dedup_dm.cpp (v3 TURBO): Stage 1 On-Card Tile-Coalesced Union & Exact 32-bit Query Bitmask Builder!
//   Optimizations vs v2:
//     - Single-word uint32_t ht[32768] (128 KB!): packs (key << KEY_SHIFT) | idx -> 1 L1 load per probe instead of 3!
//     - 4-way software-pipelined fast-path hit loop (overlaps 4 L1 loads in RV32 pipeline on ~95% hit path!)
//     - O(n_u) ht_used[] clear between tiles (only ~850 stores instead of 32,768!)
//     - 64 KB batch tb read + single invalidate_l1_cache() + 16-slot pipelined meta writeback

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static constexpr uint32_t HT_SIZE  = 32768u;
static constexpr uint32_t HT_MASK  = HT_SIZE - 1u;
static constexpr uint32_t HT_EMPTY = 0xFFFFFFFFu;

static inline void ht_probe_slow_blk4(
    uint32_t b, uint32_t h, uint32_t bit,
    uint32_t* __restrict__ ht,
    uint16_t* __restrict__ ht_used,
    uint32_t* __restrict__ u_ids,
    uint32_t* __restrict__ u_masks,
    uint32_t& n_u) {
    while (true) {
        const uint32_t v = ht[h];
        if (v == HT_EMPTY) {
            const uint32_t idx = (n_u < 16383u) ? n_u++ : 16382u;
            ht[h] = (b << 14) | idx;
            ht_used[idx] = (uint16_t)h;
            u_ids[idx] = b;
            u_masks[idx] = bit;
            return;
        }
        if ((v >> 14) == b) {
            u_masks[v & 0x3FFFu] |= bit;
            return;
        }
        h = (h + 1u) & HT_MASK;
    }
}

static inline void ht_probe_slow_t32(
    uint32_t p, uint32_t sub, uint32_t h, uint32_t bit,
    uint32_t* __restrict__ ht,
    uint16_t* __restrict__ ht_used,
    uint32_t* __restrict__ u_ids,
    uint32_t* __restrict__ u_masks,
    uint32_t& n_u) {
    while (true) {
        const uint32_t v = ht[h];
        if (v == HT_EMPTY) {
            const uint32_t idx = n_u++;
            ht[h] = (p << 15) | idx;
            ht_used[idx] = (uint16_t)h;
            u_ids[idx] = p;
            uint32_t* mp = u_masks + (idx << 3);
            mp[0] = 0u; mp[1] = 0u; mp[2] = 0u; mp[3] = 0u;
            mp[4] = 0u; mp[5] = 0u; mp[6] = 0u; mp[7] = 0u;
            mp[sub] = bit;
            return;
        }
        if ((v >> 15) == p) {
            u_masks[((v & 0x7FFFu) << 3) + sub] |= bit;
            return;
        }
        h = (h + 1u) & HT_MASK;
    }
}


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
    constexpr uint32_t MODE_TILE32 = get_compile_time_arg_val(0);
    constexpr uint32_t TOPB        = get_compile_time_arg_val(1);  // 512
    constexpr uint32_t MAX_CHUNKS  = get_compile_time_arg_val(2);  // 516 (blk4) or 4100 (tile32)
    constexpr uint32_t CB_HT       = get_compile_time_arg_val(3);  // 164 KB: ht[32768](128K) + ht_used[16448](32.9K)
    constexpr uint32_t CB_U        = get_compile_time_arg_val(4);  // blk4: 132 KB; tile32: 580 KB
    constexpr uint32_t CB_IO       = get_compile_time_arg_val(5);  // 72 KB: tb_tile[64 KB] + meta_ring[4 KB] + cnt[64 B]
    constexpr uint32_t USE_PT      = get_compile_time_arg_val(6);
    constexpr uint32_t PT_BYTES    = get_compile_time_arg_val(7);
    constexpr uint32_t CB_PT       = get_compile_time_arg_val(8);
    constexpr auto tb_a   = TensorAccessorArgs<9>();
    constexpr auto meta_a = TensorAccessorArgs<tb_a.next_compile_time_args_offset()>();
    constexpr auto cnt_a  = TensorAccessorArgs<meta_a.next_compile_time_args_offset()>();

    const uint32_t tb_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t meta_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t cnt_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t start_tok = get_common_arg_val<uint32_t>(3);
    const uint32_t G_tiles   = get_common_arg_val<uint32_t>(4);
    const uint32_t pt_addr   = (USE_PT == 1u) ? get_common_arg_val<uint32_t>(5) : 0u;

    const uint32_t wid       = get_arg_val<uint32_t>(0);
    const uint32_t n_workers = get_arg_val<uint32_t>(1);

    const auto tb_acc   = TensorAccessor(tb_a, tb_addr);
    const auto meta_acc = TensorAccessor(meta_a, meta_addr);
    const auto cnt_acc  = TensorAccessor(cnt_a, cnt_addr);

    constexpr uint32_t TB_ROW_BYTES = TOPB * 4u;

    const uint32_t ht_base = get_write_ptr(CB_HT);
    uint32_t* __restrict__ ht      = reinterpret_cast<uint32_t*>(ht_base);
    uint16_t* __restrict__ ht_used = reinterpret_cast<uint16_t*>(ht_base + HT_SIZE * 4u);

    // Initialize ht to HT_EMPTY ONCE per kernel invocation
    for (uint32_t i = 0; i < HT_SIZE; i += 4u) {
        ht[i + 0u] = HT_EMPTY;
        ht[i + 1u] = HT_EMPTY;
        ht[i + 2u] = HT_EMPTY;
        ht[i + 3u] = HT_EMPTY;
    }

    const uint32_t u_base = get_write_ptr(CB_U);
    uint32_t* __restrict__ u_ids   = reinterpret_cast<uint32_t*>(u_base);
    uint32_t* __restrict__ u_masks = reinterpret_cast<uint32_t*>(u_base + 16448u * 4u);

    const uint32_t io_base  = get_write_ptr(CB_IO);
    const uint32_t tb_buf   = io_base;
    const uint32_t meta_out = io_base + 65536u;
    const uint32_t cnt_out  = io_base + 65536u + 4096u;

    const volatile tt_l1_ptr uint32_t* pt_ptr = nullptr;
    if constexpr (USE_PT == 1u) {
        pt_ptr = _pt_load<USE_PT, cnt_a.next_compile_time_args_offset(), PT_BYTES>(get_write_ptr(CB_PT), pt_addr);
        noc_async_read_barrier();
        invalidate_l1_cache();
    }

    uint32_t prev_n_u = 0;

    for (uint32_t g = wid; g < G_tiles; g += n_workers) {
        const uint32_t tile_tok_base = start_tok + (g << 5);
        const uint32_t b_tile_base   = tile_tok_base >> 2;
        const uint32_t row_base      = g << 5;

        // Issue ALL 32 tb row reads (64 KB) in ONE async burst FIRST (overlaps ht clear!)
        for (uint32_t r = 0; r < 32u; ++r) {
            noc_async_read(tb_acc.get_noc_addr(row_base + r), tb_buf + r * TB_ROW_BYTES, TB_ROW_BYTES);
        }

        // Clear ONLY slots used by previous tile!
        for (uint32_t i = 0; i < prev_n_u; ++i) {
            ht[ht_used[i]] = HT_EMPTY;
        }

        uint32_t n_u = 0;
        if constexpr (MODE_TILE32 == 0) {
            for (uint32_t s = 0; s < 8u; ++s) {
                const uint32_t b = b_tile_base + s;
                uint32_t h = (b * 2654435761u) >> 17;
                while (ht[h] != HT_EMPTY) h = (h + 1u) & HT_MASK;
                ht[h] = (b << 14) | s;
                ht_used[s] = (uint16_t)h;
                u_ids[s] = b;
                u_masks[s] = 0u;
            }
            n_u = 8u;
        } else {
            const uint32_t p0 = b_tile_base >> 3;
            const uint32_t h = (p0 * 2654435761u) >> 17;
            ht[h] = (p0 << 15) | 0u;
            ht_used[0] = (uint16_t)h;
            u_ids[0] = p0;
            for (uint32_t s = 0; s < 8u; ++s) u_masks[s] = 0u;
            n_u = 1u;
        }

        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t* __restrict__ tb_all = reinterpret_cast<const uint32_t*>(tb_buf);

        if constexpr (MODE_TILE32 == 0) {
            for (uint32_t r = 0; r < 32u; ++r) {
                const uint32_t* __restrict__ row_p = tb_all + r * TOPB;
                const uint32_t bit = 1u << r;
                const uint32_t nb  = (tile_tok_base + r + 1u) >> 2;
                for (uint32_t j = 0; j < TOPB; j += 4u) {
                    const uint32_t b0 = row_p[j + 0u];
                    const uint32_t b1 = row_p[j + 1u];
                    const uint32_t b2 = row_p[j + 2u];
                    const uint32_t b3 = row_p[j + 3u];
                    const uint32_t h0 = (b0 * 2654435761u) >> 17;
                    const uint32_t h1 = (b1 * 2654435761u) >> 17;
                    const uint32_t h2 = (b2 * 2654435761u) >> 17;
                    const uint32_t h3 = (b3 * 2654435761u) >> 17;
                    const uint32_t v0 = ht[h0];
                    const uint32_t v1 = ht[h1];
                    const uint32_t v2 = ht[h2];
                    const uint32_t v3 = ht[h3];

                    if (b0 < nb) {
                        if ((v0 >> 14) == b0) u_masks[v0 & 0x3FFFu] |= bit;
                        else ht_probe_slow_blk4(b0, h0, bit, ht, ht_used, u_ids, u_masks, n_u);
                    }
                    if (b1 < nb) {
                        if ((v1 >> 14) == b1) u_masks[v1 & 0x3FFFu] |= bit;
                        else ht_probe_slow_blk4(b1, h1, bit, ht, ht_used, u_ids, u_masks, n_u);
                    }
                    if (b2 < nb) {
                        if ((v2 >> 14) == b2) u_masks[v2 & 0x3FFFu] |= bit;
                        else ht_probe_slow_blk4(b2, h2, bit, ht, ht_used, u_ids, u_masks, n_u);
                    }
                    if (b3 < nb) {
                        if ((v3 >> 14) == b3) u_masks[v3 & 0x3FFFu] |= bit;
                        else ht_probe_slow_blk4(b3, h3, bit, ht, ht_used, u_ids, u_masks, n_u);
                    }
                }
            }
        } else {
            for (uint32_t r = 0; r < 32u; ++r) {
                const uint32_t* __restrict__ row_p = tb_all + r * TOPB;
                const uint32_t bit = 1u << r;
                const uint32_t nb  = (tile_tok_base + r + 1u) >> 2;
                for (uint32_t j = 0; j < TOPB; j += 4u) {
                    const uint32_t b0 = row_p[j + 0u];
                    const uint32_t b1 = row_p[j + 1u];
                    const uint32_t b2 = row_p[j + 2u];
                    const uint32_t b3 = row_p[j + 3u];
                    const uint32_t p0 = b0 >> 3, p1 = b1 >> 3, p2 = b2 >> 3, p3 = b3 >> 3;
                    const uint32_t h0 = (p0 * 2654435761u) >> 17;
                    const uint32_t h1 = (p1 * 2654435761u) >> 17;
                    const uint32_t h2 = (p2 * 2654435761u) >> 17;
                    const uint32_t h3 = (p3 * 2654435761u) >> 17;
                    const uint32_t v0 = ht[h0];
                    const uint32_t v1 = ht[h1];
                    const uint32_t v2 = ht[h2];
                    const uint32_t v3 = ht[h3];

                    if (b0 < nb) {
                        if ((v0 >> 15) == p0) u_masks[((v0 & 0x7FFFu) << 3) + (b0 & 7u)] |= bit;
                        else ht_probe_slow_t32(p0, b0 & 7u, h0, bit, ht, ht_used, u_ids, u_masks, n_u);
                    }
                    if (b1 < nb) {
                        if ((v1 >> 15) == p1) u_masks[((v1 & 0x7FFFu) << 3) + (b1 & 7u)] |= bit;
                        else ht_probe_slow_t32(p1, b1 & 7u, h1, bit, ht, ht_used, u_ids, u_masks, n_u);
                    }
                    if (b2 < nb) {
                        if ((v2 >> 15) == p2) u_masks[((v2 & 0x7FFFu) << 3) + (b2 & 7u)] |= bit;
                        else ht_probe_slow_t32(p2, b2 & 7u, h2, bit, ht, ht_used, u_ids, u_masks, n_u);
                    }
                    if (b3 < nb) {
                        if ((v3 >> 15) == p3) u_masks[((v3 & 0x7FFFu) << 3) + (b3 & 7u)] |= bit;
                        else ht_probe_slow_t32(p3, b3 & 7u, h3, bit, ht, ht_used, u_ids, u_masks, n_u);
                    }
                }
            }
        }

        prev_n_u = n_u;

        // Pad tail & emit chunk metadata pages (16-slot pipelined)
        const uint32_t meta_page_base = g * MAX_CHUNKS;
        uint32_t n_chunks = 0;

        if constexpr (MODE_TILE32 == 0) {
            n_chunks = (n_u + 31u) >> 5;
            const uint32_t n_pad = n_chunks << 5;
            for (uint32_t i = n_u; i < n_pad; ++i) {
                u_ids[i] = 0u;
                u_masks[i] = 0u;
            }
            for (uint32_t c0 = 0; c0 < n_chunks; c0 += 16u) {
                const uint32_t cn = (n_chunks - c0 < 16u) ? (n_chunks - c0) : 16u;
                for (uint32_t ci = 0; ci < cn; ++ci) {
                    const uint32_t c = c0 + ci;
                    const uint32_t slot_addr = meta_out + ci * 256u;
                    volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr);
                    const uint32_t base_i = c << 5;
                    for (uint32_t k = 0; k < 32u; ++k) {
                        const uint32_t uidx = base_i + k;
                        const uint32_t lb = u_ids[uidx];
                        mp[k]       = (USE_PT == 1u && uidx < n_u) ? ((pt_ptr[lb >> 8] << 8) | (lb & 255u)) : lb;
                        mp[32u + k] = u_masks[uidx];
                    }
                    noc_async_write(slot_addr, meta_acc.get_noc_addr(meta_page_base + c), 256u);
                }
                noc_async_write_barrier();
            }
        } else {
            n_chunks = (n_u + 3u) >> 2;
            const uint32_t n_pad = n_chunks << 2;
            for (uint32_t i = n_u; i < n_pad; ++i) {
                u_ids[i] = 0u;
                uint32_t* mp8 = u_masks + (i << 3);
                for (uint32_t s = 0; s < 8u; ++s) mp8[s] = 0u;
            }
            for (uint32_t c0 = 0; c0 < n_chunks; c0 += 16u) {
                const uint32_t cn = (n_chunks - c0 < 16u) ? (n_chunks - c0) : 16u;
                for (uint32_t ci = 0; ci < cn; ++ci) {
                    const uint32_t c = c0 + ci;
                    const uint32_t slot_addr = meta_out + ci * 192u;
                    volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot_addr);
                    const uint32_t base_p = c << 2;
                    for (uint32_t k = 0; k < 4u; ++k) {
                        const uint32_t uidx = base_p + k;
                        const uint32_t lp = u_ids[uidx];
                        mp[k] = (USE_PT == 1u && uidx < n_u) ? ((pt_ptr[lp >> 5] << 5) | (lp & 31u)) : lp;
                    }
                    for (uint32_t k = 4u; k < 16u; ++k) mp[k] = 0u;
                    const uint32_t* sm = u_masks + (base_p << 3);
                    for (uint32_t k = 0; k < 32u; ++k) {
                        mp[16u + k] = sm[k];
                    }
                    noc_async_write(slot_addr, meta_acc.get_noc_addr(meta_page_base + c), 192u);
                }
                noc_async_write_barrier();
            }
        }

        volatile tt_l1_ptr uint32_t* cp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_out);
        cp[0] = n_u;
        cp[1] = n_chunks;
        for (uint32_t k = 2u; k < 16u; ++k) cp[k] = 0u;
        noc_async_write(cnt_out, cnt_acc.get_noc_addr(g), 64u);
        noc_async_write_barrier();
    }
}
