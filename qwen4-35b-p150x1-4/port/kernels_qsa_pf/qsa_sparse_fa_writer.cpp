// SPDX-License-Identifier: Apache-2.0
//
// qsa_sparse_fa_writer.cpp (v3 TURBO): Stage 2 NCRISC V-Reader (NOC1) + LOCAL L1 NOC HARDWARE SCATTER + O-Writer!
//   - blk4 mantissa scatter (32 KB/chunk = 512 x 64B) runs in NOC WRITE hardware via noc_async_write_one_packet_with_state!
//   - Re-sets local L1 write state before each tile w (since O writeback at end of tile uses DRAM noc_async_write_page)!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline void scatter_blk4_to_tiles_v_noc(uint32_t stg_base, uint32_t cb_v_base) {
    constexpr uint32_t TB = 1088u;
    // 1. Issue 512 x 64B local L1->L1 NOC hardware writes for mantissas (cur_stg -> cb_v in [kt=0..3, d=0..7] order!)
    for (uint32_t kt = 0; kt < 4u; ++kt) {
        const uint32_t kt_dst = cb_v_base + kt * (8u * TB);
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
                const uint32_t td = kt_dst + d * TB;
                const uint32_t s_base = blk_man_base + (d * 2u) * 64u;
                noc_async_write_one_packet_with_state(s_base,       td + m0_off);
                noc_async_write_one_packet_with_state(s_base + 64u, td + m1_off);
            }
        }
    }

    // 2. While local L1 NOC transfers 32 KB mantissas, copy 2 KB exponents on CPU!
    const uint8_t* __restrict__ stg = reinterpret_cast<const uint8_t*>(stg_base);
    uint8_t* __restrict__ dst       = reinterpret_cast<uint8_t*>(cb_v_base);
    for (uint32_t kt = 0; kt < 4u; ++kt) {
        uint8_t* __restrict__ kt_dst = dst + kt * (8u * TB);
        for (uint32_t s = 0; s < 8u; ++s) {
            const uint32_t* __restrict__ b_exp = reinterpret_cast<const uint32_t*>(stg + (kt * 8u + s) * TB);
            const uint32_t fr  = s >> 2;
            const uint32_t sub = s & 3u;
            const uint32_t e0_idx = (fr << 1) * 4u + sub;
            const uint32_t e1_idx = e0_idx + 4u;
            for (uint32_t d = 0; d < 8u; ++d) {
                uint32_t* __restrict__ t_exp = reinterpret_cast<uint32_t*>(kt_dst + d * TB);
                t_exp[e0_idx] = b_exp[d * 2u + 0u];
                t_exp[e1_idx] = b_exp[d * 2u + 1u];
            }
        }
    }
    asm volatile("" ::: "memory");
    noc_async_write_barrier();
}

void kernel_main() {
    constexpr uint32_t MODE_TILE32 = get_compile_time_arg_val(0);
    constexpr uint32_t NH_G        = get_compile_time_arg_val(1);
    constexpr uint32_t NKV         = get_compile_time_arg_val(2);
    constexpr uint32_t NB_MAX_4    = get_compile_time_arg_val(3);
    constexpr uint32_t MAX_CHUNKS  = get_compile_time_arg_val(4);
    constexpr auto v_a    = TensorAccessorArgs<5>();
    constexpr auto o_a    = TensorAccessorArgs<v_a.next_compile_time_args_offset()>();
    constexpr auto meta_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto cnt_a  = TensorAccessorArgs<meta_a.next_compile_time_args_offset()>();

    const uint32_t v_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t o_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t meta_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t cnt_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t G_per_kv  = get_common_arg_val<uint32_t>(4);

    const uint32_t cid       = get_arg_val<uint32_t>(0);
    const uint32_t num_cores = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_v      = 2;
    constexpr uint32_t cb_out    = 14;
    constexpr uint32_t cb_v_stg  = 17;
    constexpr uint32_t cb_meta_v = 19;

    constexpr uint32_t TB = 1088u;
    constexpr uint32_t DHT = 8u;
    constexpr uint32_t ID_BYTES   = (MODE_TILE32 == 0) ? 128u : 64u;
    constexpr uint32_t META_BATCH = (MODE_TILE32 == 0) ? 120u : 240u;
    constexpr uint32_t OUT_TB     = 2048u;

    const auto v_acc    = TensorAccessor(v_a, v_addr);
    const auto o_acc    = TensorAccessor(o_a, o_addr);
    const auto meta_acc = TensorAccessor(meta_a, meta_addr);
    const auto cnt_acc  = TensorAccessor(cnt_a, cnt_addr);

    const uint32_t meta_buf_base = get_write_ptr(cb_meta_v);
    const uint32_t cnt_buf_addr  = meta_buf_base + META_BATCH * ID_BYTES;
    const uint32_t stg0_addr     = (MODE_TILE32 == 0) ? get_write_ptr(cb_v_stg) : 0u;
    const uint32_t stg1_addr     = (MODE_TILE32 == 0) ? (stg0_addr + 32u * TB) : 0u;

    const uint32_t G_total = NKV * G_per_kv;

    for (uint32_t w = cid; w < G_total; w += num_cores) {
        const uint32_t kv_h = w / G_per_kv;
        const uint32_t g    = w - kv_h * G_per_kv;

        if constexpr (MODE_TILE32 == 0) {
            // Re-establish local L1 64B write state for this tile (O writeback overwrites it!)
            noc_async_write_one_packet_set_state(get_noc_addr(0), 64u);
        }

        noc_async_read(cnt_acc.get_noc_addr(g), cnt_buf_addr, 64u);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t n_chunks = reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(cnt_buf_addr)[1];

        const uint32_t meta_page_base = g * MAX_CHUNKS;
        const uint32_t v_head_base    = kv_h * NB_MAX_4;

        uint32_t batch_start = 0;
        while (batch_start < n_chunks) {
            const uint32_t batch_len = (n_chunks - batch_start < META_BATCH) ? (n_chunks - batch_start) : META_BATCH;
            for (uint32_t bi = 0; bi < batch_len; ++bi) {
                noc_async_read(
                    meta_acc.get_noc_addr(meta_page_base + batch_start + bi),
                    meta_buf_base + bi * ID_BYTES,
                    ID_BYTES);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            if constexpr (MODE_TILE32 == 0) {
                const uint32_t* m0 = reinterpret_cast<const uint32_t*>(meta_buf_base);
                for (uint32_t b = 0; b < 32u; ++b) {
                    noc_async_read(v_acc.get_noc_addr(v_head_base + m0[b]), stg0_addr + b * TB, TB);
                }
                for (uint32_t bi = 0; bi < batch_len; ++bi) {
                    const uint32_t cur_stg = (bi & 1u) ? stg1_addr : stg0_addr;
                    const uint32_t nxt_stg = (bi & 1u) ? stg0_addr : stg1_addr;
                    noc_async_read_barrier();
                    invalidate_l1_cache();

                    if (bi + 1u < batch_len) {
                        const uint32_t* mn = reinterpret_cast<const uint32_t*>(meta_buf_base + (bi + 1u) * ID_BYTES);
                        for (uint32_t b = 0; b < 32u; ++b) {
                            noc_async_read(v_acc.get_noc_addr(v_head_base + mn[b]), nxt_stg + b * TB, TB);
                        }
                    }

                    cb_reserve_back(cb_v, 32);
                    scatter_blk4_to_tiles_v_noc(cur_stg, get_write_ptr(cb_v));
                    cb_push_back(cb_v, 32);
                }
            } else {
                for (uint32_t bi = 0; bi < batch_len; ++bi) {
                    const uint32_t* mc = reinterpret_cast<const uint32_t*>(meta_buf_base + bi * ID_BYTES);
                    cb_reserve_back(cb_v, 32);
                    const uint32_t v_l1 = get_write_ptr(cb_v);
                    for (uint32_t kt = 0; kt < 4u; ++kt) {
                        const uint32_t p = mc[kt];
                        const uint32_t tile_base = (v_head_base + p) * DHT;
                        for (uint32_t d = 0; d < DHT; ++d) {
                            noc_async_read_page(tile_base + d, v_acc, v_l1 + (kt * DHT + d) * TB);
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_v, 32);
                }
            }
            batch_start += batch_len;
        }

        for (uint32_t h = 0; h < NH_G; ++h) {
            cb_wait_front(cb_out, DHT);
            const uint32_t o_l1 = get_read_ptr(cb_out);
            const uint32_t h_glob = kv_h * NH_G + h;
            const uint32_t o_tile_base = (h_glob * G_per_kv + g) * DHT;
            for (uint32_t d = 0; d < DHT; ++d) {
                noc_async_write_page(o_tile_base + d, o_acc, o_l1 + d * OUT_TB);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, DHT);
        }
    }
}
