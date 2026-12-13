// SPDX-License-Identifier: Apache-2.0
// qsa_sparse_gather_bf8_dm.cpp (V2.1): Dual-NOC ZERO-UNPACK BIT-EXACT bfloat8_b sparse KV gather
// with contiguous p_loc slicing (8-11x less metadata DRAM reads) + 512-entry L1 block cache (R > 1)
// using fast 8-register-pipelined L1 copies!
//
// Exploits the exact Blackhole bfloat8_b 1088-B tile layout:
//   - Bytes   0..63  : 64 shared exponents (F0[0..15], F1[16..31], F2[32..47], F3[48..63])
//   - Bytes  64..319 : Face 0 mantissas (4-row block = 64 B, 64-B aligned!)
//   - Bytes 320..575 : Face 1 mantissas (4-row block = 64 B, 64-B aligned!)
//   - Bytes 576..831 : Face 2 mantissas (4-row block = 64 B, 64-B aligned!)
//   - Bytes 832..1087: Face 3 mantissas (4-row block = 64 B, 64-B aligned!)
//
// Core mapping (N_CORES = N_BLKS * NKV * 8; 104 cores for NKV=1, 96 cores for NKV=2):
//   Every core owns a FIXED (h, j) column and a contiguous slice [p_lo .. p_hi) of the 65 output pages
//   across all R rows. For R > 1 (DFlash2 verify), a 512-entry (70 KB) direct-mapped L1 block cache
//   deduplicates overlapping 4-token blocks across rows r = 0..R-1 with 100% bit-exactness for ANY
//   blk_ids ordering!
//
// ROLE == 0 (DM0, NOC_0): gathers k_store -> k_gather
// ROLE == 1 (DM1, NOC_1): gathers v_store -> v_gather
//
// Compile-time args: [ROLE, R, NKV, NB_MAX, N_BLKS, BSTRIDE, acc(ks), acc(vs), acc(bi), acc(ps), acc(kg), acc(vg)]
// Common runtime args: [k_store_a, v_store_a, blk_ids_a, pos_dev_a, k_gather_a, v_gather_a]
// Per-core runtime args: [cid]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TB8           = 1088;
constexpr uint32_t BLK_PAGE      = 2048;   // 512 uint32 block IDs per query row
constexpr uint32_t POS_PAGE      = 64;     // up to 16 uint32 positions
constexpr uint32_t PAGES_PER_ROW = 65;     // 64 tiles (2048 toks) + 1 tail tile (<= 3 toks)
constexpr uint32_t CACHE_N       = 512;    // direct-mapped L1 block cache entries (R > 1)
constexpr uint32_t CACHE_MASK    = CACHE_N - 1u;

FORCE_INLINE uint32_t mant_f0_off(uint32_t sub) {
    return (sub < 4u) ? (64u + sub * 64u) : (576u + (sub - 4u) * 64u);
}
FORCE_INLINE uint32_t mant_f1_off(uint32_t sub) {
    return (sub < 4u) ? (320u + sub * 64u) : (832u + (sub - 4u) * 64u);
}
FORCE_INLINE uint32_t exp_w0_idx(uint32_t sub) {
    return (sub < 4u) ? sub : (8u + (sub - 4u));
}
FORCE_INLINE uint32_t cache_hash(uint32_t b4) {
    return ((b4 * 2654435761u) >> 23) & CACHE_MASK;
}

// Fast 8-register-pipelined 64-B L1->L1 copy (avoids per-word volatile stall on RV32!)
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

void kernel_main() {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t R       = get_compile_time_arg_val(1);
    constexpr uint32_t NKV     = get_compile_time_arg_val(2);
    constexpr uint32_t NB_MAX  = get_compile_time_arg_val(3);
    constexpr uint32_t N_BLKS  = get_compile_time_arg_val(4);
    constexpr uint32_t BSTRIDE = get_compile_time_arg_val(5); // 64-B aligned slice stride per row

    constexpr auto ks_a  = TensorAccessorArgs<6>();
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

    // Fixed (h, j) and contiguous page slice [p_lo, p_hi) for this core
    const uint32_t j     = cid & 7u;
    const uint32_t t1    = cid >> 3;
    const uint32_t h     = (NKV == 1u) ? 0u : (t1 % NKV);
    const uint32_t c_blk = (NKV == 1u) ? t1 : (t1 / NKV);

    constexpr uint32_t BASE_P = PAGES_PER_ROW / N_BLKS;
    constexpr uint32_t REM_P  = PAGES_PER_ROW % N_BLKS;
    const uint32_t p_lo = c_blk * BASE_P + ((c_blk < REM_P) ? c_blk : REM_P);
    const uint32_t p_hi = p_lo + BASE_P + ((c_blk < REM_P) ? 1u : 0u);

    // Separate CBs for DM0 (0, 1, 4) and DM1 (2, 3, 5)
    constexpr uint32_t cb_work  = (ROLE == 0u) ? 0u : 2u;
    constexpr uint32_t cb_meta  = (ROLE == 0u) ? 1u : 3u;
    constexpr uint32_t cb_cache = (ROLE == 0u) ? 4u : 5u;

    const uint32_t p_work = get_write_ptr(cb_work);
    const uint32_t p_out0 = p_work + 0u;      // 1152 B double-buffer slot 0
    const uint32_t p_out1 = p_work + 1152u;   // 1152 B double-buffer slot 1
    const uint32_t p_exp  = p_work + 2304u;   // 8 * 64 B = 512 B exponent staging

    const uint32_t p_meta = get_write_ptr(cb_meta);
    const uint32_t p_blks = p_meta;                   // R * BSTRIDE
    const uint32_t p_pos  = p_meta + R * BSTRIDE;     // 64 B

    const auto bi_acc = TensorAccessor(bi_a, bi_addr, BLK_PAGE);
    const auto ps_acc = TensorAccessor(ps_a, ps_addr, POS_PAGE);

    // Read ONLY this core's 64-B-aligned slice of blk_ids[0..R-1] (8-11x less DRAM traffic!)
    const uint32_t p_hi_blk = (p_hi < 64u) ? p_hi : 64u;
    const uint32_t boff = (p_lo * 32u) & ~63u;
    const uint32_t bend_raw = (p_hi_blk * 32u + 63u) & ~63u;
    const uint32_t bend = (bend_raw < BLK_PAGE) ? bend_raw : BLK_PAGE;
    const uint32_t bsz  = (p_lo < 64u && bend > boff) ? (bend - boff) : 0u;
    const uint32_t boff_w = boff >> 2;

    if (bsz > 0u) {
        for (uint32_t r = 0; r < R; r++) {
            noc_async_read(bi_acc.get_noc_addr(r) + boff, p_blks + r * BSTRIDE, bsz);
        }
    }
    const bool has_tail = (p_hi == PAGES_PER_ROW);
    if (has_tail) {
        noc_async_read(ps_acc.get_noc_addr(0), p_pos, POS_PAGE);
    }

    // While metadata reads are in flight, initialize L1 cache tags for R > 1 (FREE!)
    uint32_t* c_tag = nullptr;
    uint32_t* c_exp = nullptr;
    uint32_t p_cmant = 0u;
    if constexpr (R > 1u) {
        const uint32_t p_c = get_write_ptr(cb_cache);
        c_tag   = reinterpret_cast<uint32_t*>(p_c);
        c_exp   = reinterpret_cast<uint32_t*>(p_c + CACHE_N * 4u);
        p_cmant = p_c + CACHE_N * 12u; // 64-B aligned (512 * 12 = 6144 = 96 * 64)
        for (uint32_t i = 0; i < CACHE_N; i++) {
            c_tag[i] = 0xFFFFFFFFu;
        }
    }

    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint32_t* pos_all = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pos);
    const auto src_acc = (ROLE == 0u)
        ? TensorAccessor(ks_a, ks_addr, TB8)
        : TensorAccessor(vs_a, vs_addr, TB8);
    const auto dst_acc = (ROLE == 0u)
        ? TensorAccessor(kg_a, kg_addr, TB8)
        : TensorAccessor(vg_a, vg_addr, TB8);

    constexpr uint32_t MAX_BLK4 = NB_MAX * 8u;
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);

    uint32_t slot = 0u;
    bool has_pending_write = false;

    for (uint32_t r = 0; r < R; r++) {
        const uint32_t* row_slice = reinterpret_cast<const uint32_t*>(p_blks + r * BSTRIDE);

        for (uint32_t p_loc = p_lo; p_loc < p_hi; p_loc++) {
            const uint32_t p_dst = (slot == 0u) ? p_out0 : p_out1;
            uint32_t* dst_e = reinterpret_cast<uint32_t*>(p_dst);

            if (p_loc < 64u) {
                const uint32_t* row_blks = row_slice + (p_loc * 8u - boff_w);

                if constexpr (R == 1u) {
                    uint32_t subs[8];
                    bool valid[8];
                    for (uint32_t s = 0; s < 8u; s++) {
                        const uint32_t b4 = row_blks[s];
                        if (b4 < MAX_BLK4) {
                            valid[s] = true;
                            const uint32_t src_tile = b4 >> 3;
                            const uint32_t src_sub  = b4 & 7u;
                            subs[s] = src_sub;
                            const uint32_t src_pg = (src_tile * NKV + h) * 8u + j;
                            const uint64_t sa = src_acc.get_noc_addr(src_pg);
                            noc_async_read(sa, p_exp + s * 64u, 64u);
                            noc_async_read(sa + mant_f0_off(src_sub), p_dst + mant_f0_off(s), 64u);
                            noc_async_read(sa + mant_f1_off(src_sub), p_dst + mant_f1_off(s), 64u);
                        } else {
                            valid[s] = false;
                            subs[s] = 0u;
                            noc_async_read(zeros, p_dst + mant_f0_off(s), 64u);
                            noc_async_read(zeros, p_dst + mant_f1_off(s), 64u);
                        }
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();

                    for (uint32_t s = 0; s < 8u; s++) {
                        const uint32_t de0 = exp_w0_idx(s);
                        if (valid[s]) {
                            const uint32_t* es = reinterpret_cast<const uint32_t*>(p_exp + s * 64u);
                            const uint32_t se0 = exp_w0_idx(subs[s]);
                            dst_e[de0]      = es[se0];
                            dst_e[de0 + 4u] = es[se0 + 4u];
                        } else {
                            dst_e[de0]      = 0u;
                            dst_e[de0 + 4u] = 0u;
                        }
                    }
                } else {
                    // R > 1: L1 direct-mapped cache with fast 8-reg-pipelined L1 copies!
                    uint32_t b4s[8];
                    uint32_t subs[8];
                    uint32_t cidx[8];
                    uint8_t  state[8]; // 0 = invalid, 1 = L1 hit, 2 = DRAM miss
                    uint32_t n_miss = 0u;
                    uint32_t n_hit  = 0u;

                    for (uint32_t s = 0; s < 8u; s++) {
                        const uint32_t b4 = row_blks[s];
                        b4s[s] = b4;
                        if (b4 >= MAX_BLK4) {
                            state[s] = 0u;
                            noc_async_read(zeros, p_dst + mant_f0_off(s), 64u);
                            noc_async_read(zeros, p_dst + mant_f1_off(s), 64u);
                            n_miss++;
                            continue;
                        }
                        const uint32_t ci = cache_hash(b4);
                        cidx[s] = ci;
                        if (c_tag[ci] == b4) {
                            state[s] = 1u;
                            n_hit++;
                        } else {
                            state[s] = 2u;
                            const uint32_t src_tile = b4 >> 3;
                            const uint32_t src_sub  = b4 & 7u;
                            subs[s] = src_sub;
                            const uint32_t src_pg = (src_tile * NKV + h) * 8u + j;
                            const uint64_t sa = src_acc.get_noc_addr(src_pg);
                            noc_async_read(sa, p_exp + s * 64u, 64u);
                            noc_async_read(sa + mant_f0_off(src_sub), p_dst + mant_f0_off(s), 64u);
                            noc_async_read(sa + mant_f1_off(src_sub), p_dst + mant_f1_off(s), 64u);
                            n_miss++;
                        }
                    }

                    // Copy all L1 hits while DRAM misses (if any) are in flight!
                    if (n_hit > 0u) {
                        for (uint32_t s = 0; s < 8u; s++) {
                            if (state[s] == 1u) {
                                const uint32_t ci  = cidx[s];
                                const uint32_t de0 = exp_w0_idx(s);
                                dst_e[de0]      = c_exp[ci * 2u];
                                dst_e[de0 + 4u] = c_exp[ci * 2u + 1u];
                                copy64_l1(p_dst + mant_f0_off(s), p_cmant + ci * 128u);
                                copy64_l1(p_dst + mant_f1_off(s), p_cmant + ci * 128u + 64u);
                            }
                        }
                    }

                    // Wait & populate cache ONLY on misses!
                    if (n_miss > 0u) {
                        noc_async_read_barrier();
                        invalidate_l1_cache();
                        const bool populate = (r + 1u < R);
                        for (uint32_t s = 0; s < 8u; s++) {
                            const uint32_t de0 = exp_w0_idx(s);
                            if (state[s] == 2u) {
                                const uint32_t* es = reinterpret_cast<const uint32_t*>(p_exp + s * 64u);
                                const uint32_t se0 = exp_w0_idx(subs[s]);
                                const uint32_t e0 = es[se0];
                                const uint32_t e1 = es[se0 + 4u];
                                dst_e[de0]      = e0;
                                dst_e[de0 + 4u] = e1;
                                if (populate) {
                                    const uint32_t ci = cidx[s];
                                    c_tag[ci]           = b4s[s];
                                    c_exp[ci * 2u]      = e0;
                                    c_exp[ci * 2u + 1u] = e1;
                                    copy64_l1(p_cmant + ci * 128u,       p_dst + mant_f0_off(s));
                                    copy64_l1(p_cmant + ci * 128u + 64u, p_dst + mant_f1_off(s));
                                }
                            } else if (state[s] == 0u) {
                                dst_e[de0]      = 0u;
                                dst_e[de0 + 4u] = 0u;
                            }
                        }
                    }
                }
            } else {
                // Tail tile (p_loc == 64): copy partial 4-token block nb_r = (pos[r] + 1) >> 2 into slot s=0
                const uint32_t p_r      = pos_all[r];
                const uint32_t tail_len = (p_r + 1u) & 3u;
                const uint32_t b4       = (p_r + 1u) >> 2;
                if (tail_len > 0u && b4 < MAX_BLK4) {
                    const uint32_t src_tile = b4 >> 3;
                    const uint32_t src_sub  = b4 & 7u;
                    const uint32_t src_pg   = (src_tile * NKV + h) * 8u + j;
                    const uint64_t sa       = src_acc.get_noc_addr(src_pg);
                    noc_async_read(sa, p_exp, 64u);
                    noc_async_read(sa + mant_f0_off(src_sub), p_dst + 64u,  64u);
                    noc_async_read(sa + mant_f1_off(src_sub), p_dst + 320u, 64u);
                    noc_async_read(zeros, p_dst + 128u, 192u);
                    noc_async_read(zeros, p_dst + 384u, 512u);
                    noc_async_read(zeros, p_dst + 896u, 192u);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    const uint32_t* es = reinterpret_cast<const uint32_t*>(p_exp);
                    const uint32_t se0 = exp_w0_idx(src_sub);
                    for (uint32_t w = 0; w < 16u; w++) dst_e[w] = 0u;
                    dst_e[0] = es[se0];
                    dst_e[4] = es[se0 + 4u];
                } else {
                    continue;
                }
            }

            asm volatile("" ::: "memory");
            if (has_pending_write) {
                noc_async_write_barrier();
            }
            const uint32_t dst_pg = ((r * PAGES_PER_ROW + p_loc) * NKV + h) * 8u + j;
            noc_async_write(p_dst, dst_acc.get_noc_addr(dst_pg), TB8);
            has_pending_write = true;
            slot ^= 1u;
        }
    }

    if (has_pending_write) {
        noc_async_write_barrier();
    }
}
