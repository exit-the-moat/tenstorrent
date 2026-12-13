// SPDX-License-Identifier: Apache-2.0
// qsa_write_prefill_bf8_dm.cpp: 110-core prefill chunk writer into LongKVStoreBF8 [NB_MAX, NKV, 32, 256].
//
// Supports two compile-time modes:
//   SRC_IS_BF8 == 1: Dual-NOC direct 1088-B DMA copy (DM0=K on NOC_0, DM1=V on NOC_1, ZERO TRISC compute!).
//   SRC_IS_BF8 == 0: bf16 -> bf8 streaming pipeline (DM0 reads bf16 K & V into cb_in=0; TRISC packs to cb_out=1;
//                    DM1 writes 1088-B bf8 tiles from cb_out=1 into k_store & v_store).
//
// Input K, V shape:  [1, NKV, NT*32, 256] TILE (bfloat16 or bfloat8_b)
// Output store shape: [NB_MAX, NKV, 32, 256] TILE (bfloat8_b, 1088 B/tile)
//
// Compile-time args: [ROLE, SRC_IS_BF8, NT, NKV, N_CORES, acc(k_in), acc(v_in), acc(k_store), acc(v_store)]
// Common runtime args: [k_in_a, v_in_a, k_store_a, v_store_a, start_tile]
// Per-core runtime args: [cid]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TB16 = 2048;
constexpr uint32_t TB8  = 1088;

void kernel_main() {
    constexpr uint32_t ROLE       = get_compile_time_arg_val(0);
    constexpr uint32_t SRC_IS_BF8 = get_compile_time_arg_val(1);
    constexpr uint32_t NT         = get_compile_time_arg_val(2);
    constexpr uint32_t NKV        = get_compile_time_arg_val(3);
    constexpr uint32_t N_CORES    = get_compile_time_arg_val(4);

    constexpr auto ki_a = TensorAccessorArgs<5>();
    constexpr auto vi_a = TensorAccessorArgs<ki_a.next_compile_time_args_offset()>();
    constexpr auto ks_a = TensorAccessorArgs<vi_a.next_compile_time_args_offset()>();
    constexpr auto vs_a = TensorAccessorArgs<ks_a.next_compile_time_args_offset()>();

    const uint32_t cid        = get_arg_val<uint32_t>(0);
    const uint32_t ki_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t vi_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t ks_addr    = get_common_arg_val<uint32_t>(2);
    const uint32_t vs_addr    = get_common_arg_val<uint32_t>(3);
    const uint32_t start_tile = get_common_arg_val<uint32_t>(4);

    if constexpr (SRC_IS_BF8 == 1u) {
        // Direct Dual-NOC 1088-B copy with 4-tile batch pipelining!
        constexpr uint32_t cb_buf = (ROLE == 0u) ? 0u : 1u;
        const uint32_t base = get_write_ptr(cb_buf);
        const uint32_t stride = 1152u; // 64-B aligned (>= 1088 B)

        const auto src_acc = (ROLE == 0u)
            ? TensorAccessor(ki_a, ki_addr, TB8)
            : TensorAccessor(vi_a, vi_addr, TB8);
        const auto dst_acc = (ROLE == 0u)
            ? TensorAccessor(ks_a, ks_addr, TB8)
            : TensorAccessor(vs_a, vs_addr, TB8);

        constexpr uint32_t N_TILES = NT * NKV * 8u;
        // Double-buffered 2-tile batches (4 slots total in cb_buf: 0,1 and 2,3)
        uint32_t bank = 0u;
        bool has_wr = false;

        uint32_t job = cid;
        while (job < N_TILES) {
            uint32_t jobs[2];
            uint32_t cnt = 0u;
            for (uint32_t k = 0u; k < 2u && job < N_TILES; k++, job += N_CORES) {
                jobs[cnt++] = job;
                const uint32_t j  = job & 7u;
                const uint32_t t1 = job >> 3;
                const uint32_t h  = (NKV == 1u) ? 0u : (t1 % NKV);
                const uint32_t t  = (NKV == 1u) ? t1 : (t1 / NKV);
                const uint32_t src_pg = (h * NT + t) * 8u + j;
                noc_async_read(src_acc.get_noc_addr(src_pg), base + (bank * 2u + k) * stride, TB8);
            }
            noc_async_read_barrier();
            if (has_wr) {
                noc_async_write_barrier();
            }
            for (uint32_t k = 0u; k < cnt; k++) {
                const uint32_t jb = jobs[k];
                const uint32_t j  = jb & 7u;
                const uint32_t t1 = jb >> 3;
                const uint32_t h  = (NKV == 1u) ? 0u : (t1 % NKV);
                const uint32_t t  = (NKV == 1u) ? t1 : (t1 / NKV);
                const uint32_t dst_pg = ((start_tile + t) * NKV + h) * 8u + j;
                noc_async_write(base + (bank * 2u + k) * stride, dst_acc.get_noc_addr(dst_pg), TB8);
            }
            has_wr = true;
            bank ^= 1u;
        }
        if (has_wr) {
            noc_async_write_barrier();
        }
    } else {
        // bf16 -> bf8 pipeline via TRISC copy_tile!
        // Jobs span 2 * NT * NKV * 8 tiles: bit 0 selects K (0) vs V (1), remaining bits select (t, h, j).
        constexpr uint32_t N_HALF  = NT * NKV * 8u;
        constexpr uint32_t N_TOTAL = 2u * N_HALF;
        constexpr uint32_t cb_in   = 0u;
        constexpr uint32_t cb_out  = 1u;

        if constexpr (ROLE == 0u) {
            // DM0: Reader (bf16 K & V -> cb_in)
            const auto ki_acc = TensorAccessor(ki_a, ki_addr, TB16);
            const auto vi_acc = TensorAccessor(vi_a, vi_addr, TB16);
            for (uint32_t job = cid; job < N_TOTAL; job += N_CORES) {
                const uint32_t is_v = job & 1u;
                const uint32_t idx  = job >> 1;
                const uint32_t j    = idx & 7u;
                const uint32_t t1   = idx >> 3;
                const uint32_t h    = (NKV == 1u) ? 0u : (t1 % NKV);
                const uint32_t t    = (NKV == 1u) ? t1 : (t1 / NKV);
                const uint32_t src_pg = (h * NT + t) * 8u + j;

                cb_reserve_back(cb_in, 1u);
                const uint32_t wp = get_write_ptr(cb_in);
                noc_async_read((is_v ? vi_acc : ki_acc).get_noc_addr(src_pg), wp, TB16);
                noc_async_read_barrier();
                cb_push_back(cb_in, 1u);
            }
        } else {
            // DM1: Writer (cb_out bf8 -> k_store / v_store)
            const auto ks_acc = TensorAccessor(ks_a, ks_addr, TB8);
            const auto vs_acc = TensorAccessor(vs_a, vs_addr, TB8);
            for (uint32_t job = cid; job < N_TOTAL; job += N_CORES) {
                const uint32_t is_v = job & 1u;
                const uint32_t idx  = job >> 1;
                const uint32_t j    = idx & 7u;
                const uint32_t t1   = idx >> 3;
                const uint32_t h    = (NKV == 1u) ? 0u : (t1 % NKV);
                const uint32_t t    = (NKV == 1u) ? t1 : (t1 / NKV);
                const uint32_t dst_pg = ((start_tile + t) * NKV + h) * 8u + j;

                cb_wait_front(cb_out, 1u);
                const uint32_t rp = get_read_ptr(cb_out);
                noc_async_write(rp, (is_v ? vs_acc : ks_acc).get_noc_addr(dst_pg), TB8);
                noc_async_write_barrier();
                cb_pop_front(cb_out, 1u);
            }
        }
    }
}
