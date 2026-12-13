// SPDX-License-Identifier: Apache-2.0
//
// qsa_sparse_fa_reader.cpp (v3 TURBO): Stage 2 BRISC Reader with LOCAL L1 NOC HARDWARE SCATTER!
//   - blk4 mantissa scatter (32 KB/chunk = 512 x 64B) runs in NOC WRITE hardware (64 B/cycle = 86 GB/s per core!)
//     via noc_async_write_one_packet_with_state(cur_stg -> cb_k) — ZERO interference with DRAM reads!
//   - CPU exponent copy (only 2 KB!) + 4 mask tiles overlap with local L1 NOC scatter & next-chunk DRAM reads!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline void scatter_blk4_to_tiles_k_noc(uint32_t stg_base, uint32_t cb_k_base, uint32_t mask_cb_base, const uint32_t* __restrict__ masks32, bool is_first_chunk) {
    // 1. Issue 512 x 64B local L1->L1 NOC hardware writes for mantissas (cur_stg -> cb_k in [d=0..7, kt=0..3] order!)
    //    Write state (my_x, my_y, size=64B) is already set ONCE at kernel start!
    constexpr uint32_t TB = 1088u;
    for (uint32_t kt = 0; kt < 4u; ++kt) {
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t blk_man_base = stg_base + (kt * 8u + s) * TB + 64u;
            const uint32_t fr  = s >> 2;
            const uint32_t sub = s & 3u;
            const uint32_t r4  = sub << 2;
            const uint32_t f0  = fr << 1;
            const uint32_t f1  = f0 + 1u;
            const uint32_t m0_off = 64u + f0 * 256u + r4 * 16u;
            const uint32_t m1_off = 64u + f1 * 256u + r4 * 16u;

            for (uint32_t d = 0; d < 8u; ++d) {
                const uint32_t td = cb_k_base + (d * 4u + kt) * TB;
                const uint32_t s_base = blk_man_base + (d * 2u) * 64u;
                noc_async_write_one_packet_with_state(s_base,       td + m0_off);
                noc_async_write_one_packet_with_state(s_base + 64u, td + m1_off);
            }
        }
    }

    // 2. While local L1 NOC hardware transfers the 32 KB of mantissas, copy the 2 KB of exponents on CPU!
    const uint8_t* __restrict__ stg = reinterpret_cast<const uint8_t*>(stg_base);
    uint8_t* __restrict__ dst       = reinterpret_cast<uint8_t*>(cb_k_base);
    for (uint32_t kt = 0; kt < 4u; ++kt) {
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t* __restrict__ b_exp = reinterpret_cast<const uint32_t*>(stg + (kt * 8u + s) * TB);
            const uint32_t fr  = s >> 2;
            const uint32_t sub = s & 3u;
            const uint32_t e0_idx = (fr << 1) * 4u + sub;
            const uint32_t e1_idx = e0_idx + 4u;
            for (uint32_t d = 0; d < 8u; ++d) {
                uint32_t* __restrict__ t_exp = reinterpret_cast<uint32_t*>(dst + (d * 4u + kt) * TB);
                t_exp[e0_idx] = b_exp[d * 2u + 0u];
                t_exp[e1_idx] = b_exp[d * 2u + 1u];
            }
        }
    }

    // 3. Build 4 bf16 mask tiles in parallel with local L1 NOC!
    constexpr uint32_t ZERO2 = 0x00000000u;
    constexpr uint32_t NEGI2 = 0xC61CC61Cu;
    constexpr uint32_t TAIL0 = 0xC61C0000u;
    for (uint32_t kt = 0; kt < 4u; ++kt) {
        uint32_t* __restrict__ tile_u32 = reinterpret_cast<uint32_t*>(mask_cb_base + kt * 2048u);
        const uint32_t* __restrict__ m8 = masks32 + kt * 8u;
        const bool is_causal_tile = (is_first_chunk && kt == 0u);
        for (uint32_t fr = 0; fr < 2u; ++fr) {
            for (uint32_t fc = 0; fc < 2u; ++fc) {
                uint32_t* __restrict__ f_u32 = tile_u32 + (fr * 2u + fc) * 128u;
                const uint32_t s_base = fc * 4u;
                const uint32_t m0 = m8[s_base + 0u], m1 = m8[s_base + 1u];
                const uint32_t m2 = m8[s_base + 2u], m3 = m8[s_base + 3u];
                for (uint32_t rr = 0; rr < 16u; ++rr) {
                    const uint32_t r = fr * 16u + rr;
                    const uint32_t w0 = ((m0 >> r) & 1u) ? ZERO2 : NEGI2;
                    const uint32_t w1 = ((m1 >> r) & 1u) ? ZERO2 : NEGI2;
                    const uint32_t w2 = ((m2 >> r) & 1u) ? ZERO2 : NEGI2;
                    const uint32_t w3 = ((m3 >> r) & 1u) ? ZERO2 : NEGI2;
                    uint32_t* __restrict__ row_p = f_u32 + rr * 8u;
                    row_p[0] = w0; row_p[1] = w0;
                    row_p[2] = w1; row_p[3] = w1;
                    row_p[4] = w2; row_p[5] = w2;
                    row_p[6] = w3; row_p[7] = w3;
                    if (is_causal_tile) {
                        const uint32_t my_s = r >> 2;
                        const uint32_t rem  = r & 3u;
                        if (rem < 3u && my_s >= s_base && my_s < s_base + 4u) {
                            const uint32_t sb = my_s - s_base;
                            if (rem == 0u)      { row_p[sb * 2u] = TAIL0; row_p[sb * 2u + 1u] = NEGI2; }
                            else if (rem == 1u) { row_p[sb * 2u] = ZERO2; row_p[sb * 2u + 1u] = NEGI2; }
                            else                { row_p[sb * 2u] = ZERO2; row_p[sb * 2u + 1u] = TAIL0; }
                        }
                    }
                }
            }
        }
    }
    asm volatile("" ::: "memory");
    // 4. Wait for local L1 mantissa writes to complete!
    noc_async_write_barrier();
}

static inline void build_4_mask_tiles(uint32_t mask_cb_base, const uint32_t* __restrict__ masks32, bool is_first_chunk) {
    constexpr uint32_t ZERO2 = 0x00000000u;
    constexpr uint32_t NEGI2 = 0xC61CC61Cu;
    constexpr uint32_t TAIL0 = 0xC61C0000u;
    for (uint32_t kt = 0; kt < 4u; ++kt) {
        uint32_t* __restrict__ tile_u32 = reinterpret_cast<uint32_t*>(mask_cb_base + kt * 2048u);
        const uint32_t* __restrict__ m8 = masks32 + kt * 8u;
        const bool is_causal_tile = (is_first_chunk && kt == 0u);
        for (uint32_t fr = 0; fr < 2u; ++fr) {
            for (uint32_t fc = 0; fc < 2u; ++fc) {
                uint32_t* __restrict__ f_u32 = tile_u32 + (fr * 2u + fc) * 128u;
                const uint32_t s_base = fc * 4u;
                const uint32_t m0 = m8[s_base + 0u], m1 = m8[s_base + 1u];
                const uint32_t m2 = m8[s_base + 2u], m3 = m8[s_base + 3u];
                for (uint32_t rr = 0; rr < 16u; ++rr) {
                    const uint32_t r = fr * 16u + rr;
                    const uint32_t w0 = ((m0 >> r) & 1u) ? ZERO2 : NEGI2;
                    const uint32_t w1 = ((m1 >> r) & 1u) ? ZERO2 : NEGI2;
                    const uint32_t w2 = ((m2 >> r) & 1u) ? ZERO2 : NEGI2;
                    const uint32_t w3 = ((m3 >> r) & 1u) ? ZERO2 : NEGI2;
                    uint32_t* __restrict__ row_p = f_u32 + rr * 8u;
                    row_p[0] = w0; row_p[1] = w0;
                    row_p[2] = w1; row_p[3] = w1;
                    row_p[4] = w2; row_p[5] = w2;
                    row_p[6] = w3; row_p[7] = w3;
                    if (is_causal_tile) {
                        const uint32_t my_s = r >> 2;
                        const uint32_t rem  = r & 3u;
                        if (rem < 3u && my_s >= s_base && my_s < s_base + 4u) {
                            const uint32_t sb = my_s - s_base;
                            if (rem == 0u)      { row_p[sb * 2u] = TAIL0; row_p[sb * 2u + 1u] = NEGI2; }
                            else if (rem == 1u) { row_p[sb * 2u] = ZERO2; row_p[sb * 2u + 1u] = NEGI2; }
                            else                { row_p[sb * 2u] = ZERO2; row_p[sb * 2u + 1u] = TAIL0; }
                        }
                    }
                }
            }
        }
    }
    asm volatile("" ::: "memory");
}

void kernel_main() {
    constexpr uint32_t MODE_TILE32 = get_compile_time_arg_val(0);
    constexpr uint32_t NH_G        = get_compile_time_arg_val(1);
    constexpr uint32_t NKV         = get_compile_time_arg_val(2);
    constexpr uint32_t NB_MAX_4    = get_compile_time_arg_val(3);
    constexpr uint32_t MAX_CHUNKS  = get_compile_time_arg_val(4);
    constexpr auto q_a    = TensorAccessorArgs<5>();
    constexpr auto k_a    = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto meta_a = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto cnt_a  = TensorAccessorArgs<meta_a.next_compile_time_args_offset()>();

    const uint32_t q_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t meta_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t cnt_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t G_per_kv  = get_common_arg_val<uint32_t>(4);

    const uint32_t cid       = get_arg_val<uint32_t>(0);
    const uint32_t num_cores = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_q      = 0;
    constexpr uint32_t cb_k      = 1;
    constexpr uint32_t cb_mask   = 3;
    constexpr uint32_t cb_scale  = 12;
    constexpr uint32_t cb_zero   = 13;
    constexpr uint32_t cb_ctrl   = 15;
    constexpr uint32_t cb_k_stg  = 16;
    constexpr uint32_t cb_meta_k = 18;

    constexpr uint32_t TB = 1088u;
    constexpr uint32_t DHT = 8u;
    constexpr uint32_t META_BYTES = (MODE_TILE32 == 0) ? 256u : 192u;
    constexpr uint32_t META_BATCH = (MODE_TILE32 == 0) ? 250u : 330u;

    const auto q_acc    = TensorAccessor(q_a, q_addr);
    const auto k_acc    = TensorAccessor(k_a, k_addr);
    const auto meta_acc = TensorAccessor(meta_a, meta_addr);
    const auto cnt_acc  = TensorAccessor(cnt_a, cnt_addr);

    if constexpr (MODE_TILE32 == 0) {
        // Set local L1 write state ONCE (Reader never issues any other noc_async_write!)
        noc_async_write_one_packet_set_state(get_noc_addr(0), 64u);
    }

    {
        cb_reserve_back(cb_scale, 1);
        uint32_t* sp = reinterpret_cast<uint32_t*>(get_write_ptr(cb_scale));
        for (uint32_t i = 0; i < 512u; ++i) sp[i] = 0x3F803F80u;
        asm volatile("" ::: "memory");
        cb_push_back(cb_scale, 1);

        cb_reserve_back(cb_zero, 1);
        uint32_t* zp = reinterpret_cast<uint32_t*>(get_write_ptr(cb_zero));
        for (uint32_t i = 0; i < 512u; ++i) zp[i] = 0x00000000u;
        asm volatile("" ::: "memory");
        cb_push_back(cb_zero, 1);
    }

    const uint32_t meta_buf_base = get_write_ptr(cb_meta_k);
    const uint32_t cnt_buf_addr  = meta_buf_base + META_BATCH * META_BYTES;
    const uint32_t stg0_addr     = (MODE_TILE32 == 0) ? get_write_ptr(cb_k_stg) : 0u;
    const uint32_t stg1_addr     = (MODE_TILE32 == 0) ? (stg0_addr + 32u * TB) : 0u;

    const uint32_t G_total = NKV * G_per_kv;

    for (uint32_t w = cid; w < G_total; w += num_cores) {
        const uint32_t kv_h = w / G_per_kv;
        const uint32_t g    = w - kv_h * G_per_kv;

        noc_async_read(cnt_acc.get_noc_addr(g), cnt_buf_addr, 64u);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t n_chunks = reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(cnt_buf_addr)[1];

        cb_reserve_back(cb_ctrl, 1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctrl))[0] = n_chunks;
        cb_push_back(cb_ctrl, 1);

        cb_reserve_back(cb_q, NH_G * DHT);
        const uint32_t q_l1 = get_write_ptr(cb_q);
        for (uint32_t h = 0; h < NH_G; ++h) {
            const uint32_t h_glob = kv_h * NH_G + h;
            const uint32_t q_tile_base = (h_glob * G_per_kv + g) * DHT;
            for (uint32_t d = 0; d < DHT; ++d) {
                noc_async_read_page(q_tile_base + d, q_acc, q_l1 + (h * DHT + d) * TB);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t t = 0; t < NH_G * DHT; ++t) {
            uint8_t* ep = reinterpret_cast<uint8_t*>(q_l1 + t * TB);
            for (uint32_t i = 0; i < 64u; ++i) {
                const uint8_t e = ep[i];
                ep[i] = (e > 4u) ? (uint8_t)(e - 4u) : 0u;
            }
        }
        asm volatile("" ::: "memory");
        cb_push_back(cb_q, NH_G * DHT);

        const uint32_t meta_page_base = g * MAX_CHUNKS;
        const uint32_t k_head_base    = kv_h * NB_MAX_4;

        uint32_t batch_start = 0;
        while (batch_start < n_chunks) {
            const uint32_t batch_len = (n_chunks - batch_start < META_BATCH) ? (n_chunks - batch_start) : META_BATCH;
            for (uint32_t bi = 0; bi < batch_len; ++bi) {
                noc_async_read(
                    meta_acc.get_noc_addr(meta_page_base + batch_start + bi),
                    meta_buf_base + bi * META_BYTES,
                    META_BYTES);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            if constexpr (MODE_TILE32 == 0) {
                const uint32_t* m0 = reinterpret_cast<const uint32_t*>(meta_buf_base);
                for (uint32_t b = 0; b < 32u; ++b) {
                    noc_async_read(k_acc.get_noc_addr(k_head_base + m0[b]), stg0_addr + b * TB, TB);
                }

                for (uint32_t bi = 0; bi < batch_len; ++bi) {
                    const uint32_t cur_stg = (bi & 1u) ? stg1_addr : stg0_addr;
                    const uint32_t nxt_stg = (bi & 1u) ? stg0_addr : stg1_addr;
                    noc_async_read_barrier();
                    invalidate_l1_cache();

                    if (bi + 1u < batch_len) {
                        const uint32_t* mn = reinterpret_cast<const uint32_t*>(meta_buf_base + (bi + 1u) * META_BYTES);
                        for (uint32_t b = 0; b < 32u; ++b) {
                            noc_async_read(k_acc.get_noc_addr(k_head_base + mn[b]), nxt_stg + b * TB, TB);
                        }
                    }

                    const uint32_t* mc = reinterpret_cast<const uint32_t*>(meta_buf_base + bi * META_BYTES);
                    cb_reserve_back(cb_k, 32);
                    cb_reserve_back(cb_mask, 4);
                    scatter_blk4_to_tiles_k_noc(cur_stg, get_write_ptr(cb_k), get_write_ptr(cb_mask), mc + 32u, (batch_start + bi) == 0u);
                    cb_push_back(cb_k, 32);
                    cb_push_back(cb_mask, 4);
                }
            } else {
                for (uint32_t bi = 0; bi < batch_len; ++bi) {
                    const uint32_t* mc = reinterpret_cast<const uint32_t*>(meta_buf_base + bi * META_BYTES);
                    cb_reserve_back(cb_k, 32);
                    const uint32_t k_l1 = get_write_ptr(cb_k);
                    for (uint32_t kt = 0; kt < 4u; ++kt) {
                        const uint32_t p = mc[kt];
                        const uint32_t tile_base = (k_head_base + p) * DHT;
                        for (uint32_t d = 0; d < DHT; ++d) {
                            noc_async_read_page(tile_base + d, k_acc, k_l1 + (d * 4u + kt) * TB);
                        }
                    }
                    cb_reserve_back(cb_mask, 4);
                    build_4_mask_tiles(get_write_ptr(cb_mask), mc + 16u, (batch_start + bi) == 0u);
                    cb_push_back(cb_mask, 4);

                    noc_async_read_barrier();
                    cb_push_back(cb_k, 32);
                }
            }
            batch_start += batch_len;
        }
    }
}
