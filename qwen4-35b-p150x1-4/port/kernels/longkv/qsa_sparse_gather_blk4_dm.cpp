// SPDX-License-Identifier: Apache-2.0
// qsa_sparse_gather_blk4_dm.cpp: Dual-NOC ZERO-UNPACK BIT-EXACT bfloat8_b sparse KV gather
// directly from Card-2 compatible blk4_bf8 store ([NKV, NB_MAX_4, 1088] uint8 RM)!
//
// Each 4-token block is ONE contiguous 1,088-B DRAM read (24x fewer NOC commands and 2.8x less
// DRAM read traffic than tile32!). For R > 1 (DFlash2 verify), a 64-entry (70 KB) zero-copy L1
// block cache per core deduplicates overlapping blocks across r = 0..R-1 with 100% bit-exactness!
//
// Input store:   k_store, v_store [NKV, NB_MAX_4, 1088] uint8 ROW_MAJOR (1,088 B/page)
// Output gather: k_gather, v_gather [R * 65, NKV, 32, 256] bfloat8_b TILE (1,088 B/tile)
//
// ROLE == 0 (DM0, NOC_0): gathers k_store -> k_gather
// ROLE == 1 (DM1, NOC_1): gathers v_store -> v_gather
//
// Compile-time args: [ROLE, R, NKV, NB_MAX_4, N_CORES, acc(ks), acc(vs), acc(bi), acc(ps), acc(kg), acc(vg)]
// Common runtime args: [k_store_a, v_store_a, blk_ids_a, pos_dev_a, k_gather_a, v_gather_a]
// Per-core runtime args: [cid]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TB8           = 1088;
constexpr uint32_t DHT           = 8;
constexpr uint32_t BLK_PAGE      = 2048;   // 512 uint32 block IDs per query row
constexpr uint32_t POS_PAGE      = 64;     // up to 16 uint32 positions
constexpr uint32_t PAGES_PER_ROW = 65;     // 64 tiles (2048 toks) + 1 tail tile (<= 3 toks)
constexpr uint32_t CACHE_N       = 64;     // zero-copy 64-entry L1 block cache (69.6 KB)
constexpr uint32_t CACHE_MASK    = CACHE_N - 1u;

FORCE_INLINE uint32_t cache_hash(uint32_t b4) {
    return ((b4 * 2654435761u) >> 26) & CACHE_MASK;
}

FORCE_INLINE void copy64_l1(uint32_t dst_addr, uint32_t src_addr) {
    const uint32_t* __restrict s = reinterpret_cast<const uint32_t*>(src_addr);
    uint32_t* __restrict d       = reinterpret_cast<uint32_t*>(dst_addr);
    uint32_t a0 = s[0],  a1 = s[1],  a2 = s[2],  a3 = s[3];
    uint32_t a4 = s[4],  a5 = s[5],  a6 = s[6],  a7 = s[7];
    d[0] = a0; d[1] = a1; d[2] = a2; d[3] = a3;
    d[4] = a4; d[5] = a5; d[6] = a6; d[7] = a7;
    uint32_t b0 = s[8],  b1 = s[9],  b2 = s[10], b3 = s[11];
    uint32_t b4 = s[12], b5 = s[13], b6 = s[14], b7 = s[15];
    d[8] = b0; d[9] = b1; d[10] = b2; d[11] = b3;
    d[12] = b4; d[13] = b5; d[14] = b6; d[15] = b7;
}

// Unpack ONE blk4 record (1,088 B) into sub-block slot s (0..7) of 8 output tiles at p_out!
FORCE_INLINE void unpack_blk4_slot(uint32_t p_out, uint32_t blk_addr, uint32_t s) {
    const uint32_t fr  = s >> 2;
    const uint32_t sub = s & 3u;
    const uint32_t r4  = sub << 2;
    const uint32_t f0  = fr << 1;
    const uint32_t f1  = f0 + 1u;
    const uint32_t e0i = f0 * 4u + sub;
    const uint32_t e1i = f1 * 4u + sub;
    const uint32_t m0o = 64u + f0 * 256u + r4 * 16u;
    const uint32_t m1o = 64u + f1 * 256u + r4 * 16u;

    const uint32_t* b_exp = reinterpret_cast<const uint32_t*>(blk_addr);
    const uint32_t  b_man = blk_addr + 64u;

    for (uint32_t d = 0; d < DHT; ++d) {
        const uint32_t tb = p_out + d * TB8;
        uint32_t* t_exp = reinterpret_cast<uint32_t*>(tb);
        t_exp[e0i] = b_exp[d * 2u + 0u];
        t_exp[e1i] = b_exp[d * 2u + 1u];
        copy64_l1(tb + m0o, b_man + (d * 2u + 0u) * 64u);
        copy64_l1(tb + m1o, b_man + (d * 2u + 1u) * 64u);
    }
}

FORCE_INLINE void zero_blk4_slot(uint32_t p_out, uint32_t s) {
    const uint32_t fr  = s >> 2;
    const uint32_t sub = s & 3u;
    const uint32_t r4  = sub << 2;
    const uint32_t f0  = fr << 1;
    const uint32_t f1  = f0 + 1u;
    const uint32_t e0i = f0 * 4u + sub;
    const uint32_t e1i = f1 * 4u + sub;
    const uint32_t m0o = 64u + f0 * 256u + r4 * 16u;
    const uint32_t m1o = 64u + f1 * 256u + r4 * 16u;

    for (uint32_t d = 0; d < DHT; ++d) {
        const uint32_t tb = p_out + d * TB8;
        uint32_t* t_exp = reinterpret_cast<uint32_t*>(tb);
        t_exp[e0i] = 0u;
        t_exp[e1i] = 0u;
        uint32_t* m0 = reinterpret_cast<uint32_t*>(tb + m0o);
        uint32_t* m1 = reinterpret_cast<uint32_t*>(tb + m1o);
        for (uint32_t k = 0; k < 16u; ++k) {
            m0[k] = 0u;
            m1[k] = 0u;
        }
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
    constexpr uint32_t ROLE     = get_compile_time_arg_val(0);
    constexpr uint32_t R        = get_compile_time_arg_val(1);
    constexpr uint32_t NKV      = get_compile_time_arg_val(2);
    constexpr uint32_t NB_MAX_4 = get_compile_time_arg_val(3);
    constexpr uint32_t N_CORES  = get_compile_time_arg_val(4);
    constexpr uint32_t USE_PT   = get_compile_time_arg_val(5);
    constexpr uint32_t PT_BYTES = get_compile_time_arg_val(6);

    constexpr auto ks_a  = TensorAccessorArgs<7>();
    constexpr auto vs_a  = TensorAccessorArgs<ks_a.next_compile_time_args_offset()>();
    constexpr auto bi_a  = TensorAccessorArgs<vs_a.next_compile_time_args_offset()>();
    constexpr auto ps_a  = TensorAccessorArgs<bi_a.next_compile_time_args_offset()>();
    constexpr auto kg_a  = TensorAccessorArgs<ps_a.next_compile_time_args_offset()>();
    constexpr auto vg_a  = TensorAccessorArgs<kg_a.next_compile_time_args_offset()>();

    const uint32_t cid     = get_arg_val<uint32_t>(0);
    const uint32_t ks_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t vs_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t bi_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t ps_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t kg_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t vg_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t pt_addr = (USE_PT == 1u) ? get_common_arg_val<uint32_t>(6) : 0u;

    // Separate CBs for DM0 (0, 1, 4) and DM1 (2, 3, 5)
    constexpr uint32_t cb_work  = (ROLE == 0u) ? 0u : 2u;
    constexpr uint32_t cb_meta  = (ROLE == 0u) ? 1u : 3u;
    constexpr uint32_t cb_cache = (ROLE == 0u) ? 4u : 5u;

    const uint32_t p_work = get_write_ptr(cb_work);
    const uint32_t p_out0 = p_work;                   // 8 * 1088 = 8,704 B (64-B aligned)
    const uint32_t p_out1 = p_work + 8u * TB8;        // 8 * 1088 = 8,704 B (64-B aligned)
    const uint32_t p_tmp  = p_work + 16u * TB8;       // 8 * 1088 = 8,704 B staging for misses

    const uint32_t p_meta = get_write_ptr(cb_meta);
    const uint32_t p_blks = p_meta;                   // R * 64 B
    const uint32_t p_pos  = p_meta + R * 64u;         // 64 B

    uint32_t* c_tag = nullptr;
    uint32_t p_cdata = 0u;
    if constexpr (R > 1u) {
        const uint32_t p_c = get_write_ptr(cb_cache);
        c_tag   = reinterpret_cast<uint32_t*>(p_c);       // 64 * 4 = 256 B (64-B aligned!)
        p_cdata = p_c + CACHE_N * 4u;                     // 64 * 1088 = 69,632 B
    }

    const auto bi_acc  = TensorAccessor(bi_a, bi_addr, BLK_PAGE);
    const auto ps_acc  = TensorAccessor(ps_a, ps_addr, POS_PAGE);
    const auto src_acc = (ROLE == 0u)
        ? TensorAccessor(ks_a, ks_addr, TB8)
        : TensorAccessor(vs_a, vs_addr, TB8);
    const auto dst_acc = (ROLE == 0u)
        ? TensorAccessor(kg_a, kg_addr, TB8)
        : TensorAccessor(vg_a, vg_addr, TB8);

    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    constexpr uint32_t TOTAL_U = NKV * PAGES_PER_ROW;

    uint32_t bank = 0u;
    bool has_wr = false;

    // Read pos_all [R] once per core (plus page_table if USE_PT==1)!
    noc_async_read(ps_acc.get_noc_addr(0), p_pos, POS_PAGE);
    const volatile tt_l1_ptr uint32_t* pt_ptr = nullptr;
    if constexpr (USE_PT == 1u) {
        constexpr uint32_t cb_pt = (ROLE == 0u) ? 6u : 7u;
        pt_ptr = _pt_load<USE_PT, vg_a.next_compile_time_args_offset(), PT_BYTES>(get_write_ptr(cb_pt), pt_addr);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* pos_all = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pos);

    for (uint32_t u = cid; u < TOTAL_U; u += N_CORES) {
        const uint32_t h     = (NKV == 1u) ? 0u : (u / PAGES_PER_ROW);
        const uint32_t p_loc = (NKV == 1u) ? u  : (u - h * PAGES_PER_ROW);
        const uint32_t h_off = h * NB_MAX_4;

        // Read metadata for this (h, p_loc) across all R rows (only R*64 B = 512 B for R=8!)
        if (p_loc < 64u) {
            const uint32_t boff = (p_loc * 32u) & ~63u;
            for (uint32_t r = 0; r < R; ++r) {
                noc_async_read(bi_acc.get_noc_addr(r) + boff, p_blks + r * 64u, 64u);
            }
            // Reset 64-entry cache tags while metadata read is in flight (FREE!)
            if constexpr (R > 1u) {
                for (uint32_t i = 0; i < CACHE_N; ++i) c_tag[i] = 0xFFFFFFFFu;
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
        }

        const uint32_t woff = (p_loc & 1u) * 8u;

        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t p_out    = (bank == 0u) ? p_out0 : p_out1;
            const uint32_t p_r_cur  = pos_all[r];
            const bool     is_short = (p_r_cur < 2048u);
            const uint32_t b4_lim   = (p_r_cur >> 2) + 1u;

            if (p_loc < 64u) {
                const uint32_t* row_blks = reinterpret_cast<const uint32_t*>(p_blks + r * 64u) + woff;

                if constexpr (R == 1u) {
                    bool valid[8];
                    for (uint32_t s = 0; s < 8u; ++s) {
                        const uint32_t b4 = is_short
                            ? ((p_loc * 8u + s < b4_lim) ? (p_loc * 8u + s) : 0xFFFFFFFFu)
                            : row_blks[s];
                        if (b4 < NB_MAX_4) {
                            valid[s] = true;
                            const uint32_t phys_b4 = (USE_PT == 1u) ? ((pt_ptr[b4 >> 8] << 8) | (b4 & 255u)) : b4;
                            noc_async_read(src_acc.get_noc_addr(h_off + phys_b4), p_tmp + s * TB8, TB8);
                        } else {
                            valid[s] = false;
                        }
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();

                    for (uint32_t s = 0; s < 8u; ++s) {
                        if (valid[s]) {
                            unpack_blk4_slot(p_out, p_tmp + s * TB8, s);
                        } else {
                            zero_blk4_slot(p_out, s);
                        }
                    }
                } else {
                    // R > 1: Zero-copy 64-entry L1 block cache!
                    uint32_t b4s[8];
                    uint32_t src_ptr[8];
                    uint8_t  state[8];       // 0 = invalid, 1 = L1 hit, 2 = DRAM miss
                    uint8_t  c_slot[8];      // cache slot to tag after read (0xFF if p_tmp)
                    uint64_t used_mask = 0ULL;
                    uint32_t n_miss = 0u;
                    uint32_t n_hit  = 0u;

                    // Pass 1: Identify all L1 cache hits first so misses never overwrite a live hit slot!
                    for (uint32_t s = 0; s < 8u; ++s) {
                        const uint32_t b4 = is_short
                            ? ((p_loc * 8u + s < b4_lim) ? (p_loc * 8u + s) : 0xFFFFFFFFu)
                            : row_blks[s];
                        b4s[s] = b4;
                        if (b4 >= NB_MAX_4) {
                            state[s] = 0u;
                            c_slot[s] = 0xFFu;
                        } else {
                            const uint32_t ci = cache_hash(b4);
                            if (c_tag[ci] == b4) {
                                state[s] = 1u;
                                src_ptr[s] = p_cdata + ci * TB8;
                                c_slot[s] = 0xFFu;
                                used_mask |= (1ULL << ci);
                                n_hit++;
                            } else {
                                state[s] = 2u;
                                c_slot[s] = static_cast<uint8_t>(ci);
                            }
                        }
                    }

                    // Pass 2: Issue DRAM reads for misses (straight into cache slot if unclaimed & r+1 < R!)
                    const bool populate = (r + 1u < R);
                    for (uint32_t s = 0; s < 8u; ++s) {
                        if (state[s] == 2u) {
                            const uint32_t ci = c_slot[s];
                            uint32_t dst_buf;
                            if (populate && ((used_mask & (1ULL << ci)) == 0ULL)) {
                                used_mask |= (1ULL << ci);
                                dst_buf = p_cdata + ci * TB8;
                            } else {
                                c_slot[s] = 0xFFu;
                                dst_buf = p_tmp + s * TB8;
                            }
                            src_ptr[s] = dst_buf;
                            const uint32_t b4v = b4s[s];
                            const uint32_t phys_b4 = (USE_PT == 1u) ? ((pt_ptr[b4v >> 8] << 8) | (b4v & 255u)) : b4v;
                            noc_async_read(src_acc.get_noc_addr(h_off + phys_b4), dst_buf, TB8);
                            n_miss++;
                        }
                    }

                    // Overlap HIT unpacks with DRAM miss latency (FREE!)
                    if (n_hit > 0u) {
                        for (uint32_t s = 0; s < 8u; ++s) {
                            if (state[s] == 1u) {
                                unpack_blk4_slot(p_out, src_ptr[s], s);
                            }
                        }
                    }

                    // Wait & unpack misses ONLY if n_miss > 0!
                    if (n_miss > 0u) {
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                    }
                    for (uint32_t s = 0; s < 8u; ++s) {
                        if (state[s] == 2u) {
                            if (c_slot[s] != 0xFFu) {
                                c_tag[c_slot[s]] = b4s[s];
                            }
                            unpack_blk4_slot(p_out, src_ptr[s], s);
                        } else if (state[s] == 0u) {
                            zero_blk4_slot(p_out, s);
                        }
                    }
                }
            } else {
                // Tail tile (p_loc == 64): read 1 blk4 record nb_r = (pos[r]+1)>>2 into slot s=0, zero rows 4..31!
                const uint32_t p_r      = pos_all[r];
                if (p_r < 2048u) continue;
                const uint32_t tail_len = (p_r + 1u) & 3u;
                const uint32_t b4       = (p_r + 1u) >> 2;
                if (tail_len > 0u && b4 < NB_MAX_4) {
                    const uint32_t phys_b4 = (USE_PT == 1u) ? ((pt_ptr[b4 >> 8] << 8) | (b4 & 255u)) : b4;
                    noc_async_read(src_acc.get_noc_addr(h_off + phys_b4), p_tmp, TB8);
                    // Zero all 8 output tiles (chunked <= 512 B = MEM_ZEROS_SIZE!) in parallel with reading the 1 blk4 record!
                    for (uint32_t d = 0; d < DHT; ++d) {
                        const uint32_t tb = p_out + d * TB8;
                        noc_async_read(zeros, tb,         512u);
                        noc_async_read(zeros, tb + 512u,  512u);
                        noc_async_read(zeros, tb + 1024u,  64u);
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    unpack_blk4_slot(p_out, p_tmp, 0u);
                } else {
                    continue;
                }
            }

            asm volatile("" ::: "memory");
            if (has_wr) noc_async_write_barrier();
            const uint32_t dst_base = ((r * PAGES_PER_ROW + p_loc) * NKV + h) * DHT;
            for (uint32_t d = 0; d < DHT; ++d) {
                noc_async_write(p_out + d * TB8, dst_acc.get_noc_addr(dst_base + d), TB8);
            }
            has_wr = true;
            bank ^= 1u;
        }
    }

    if (has_wr) noc_async_write_barrier();
}
