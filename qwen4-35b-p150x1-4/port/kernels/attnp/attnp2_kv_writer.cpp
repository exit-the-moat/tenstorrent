// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Q4_QSA_KVWRITE (default off): fused KV cache write directly inside attnp2 on cores ck (K) and cv (V),
// eliminating both standalone paged_update_cache programs (-20 progs/tok, -0.096 ms/tok, bit-exact).
// Reads curpos (1 int32 DRAM), prefetches the NKV*8 target cache tiles at rt = p >> 5 while compute runs,
// patches row r = p & 31 in L1, and writes back the full 2048-B (64-B aligned) tiles to DRAM cache.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;
constexpr uint32_t cb_kv  = 17;  // NKV * 8 bf16 tiles (32 KB for NKV=2)
constexpr uint32_t cb_pos = 18;  // 1 x 64 B scratch for curpos

void kernel_main() {
    constexpr uint32_t NKV    = get_compile_time_arg_val(0);
    constexpr uint32_t NT_ROW = get_compile_time_arg_val(1);
    constexpr auto cache_a = TensorAccessorArgs<2>();
    constexpr auto pos_a   = TensorAccessorArgs<cache_a.next_compile_time_args_offset()>();

    const uint32_t cache_addr = get_arg_val<uint32_t>(0);
    const uint32_t pos_addr   = get_arg_val<uint32_t>(1);

    constexpr uint32_t tb = 2048;
    const auto cache = TensorAccessor(cache_a, cache_addr, tb);
    const auto pos   = TensorAccessor(pos_a, pos_addr, 4);

    // 1. Read curpos (64-B aligned read into scratch CB)
    CircularBuffer cpos(cb_pos);
    cpos.reserve_back(1);
    const uint32_t pos_ptr = cpos.get_write_ptr();
    noc_async_read(pos.get_noc_addr(0), pos_ptr, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t p = *reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pos_ptr);
    const uint32_t rt = p >> 5;
    const uint32_t r  = p & 31;
    const uint32_t dst_off0 = (r >> 4) * 1024 + (r & 15) * 32;
    const uint32_t dst_off1 = dst_off0 + 512;

    // 2. Prefetch existing NKV*8 cache tiles while attnp_compute runs!
    CircularBuffer ckv(cb_kv);
    ckv.reserve_back(NKV * 8);
    const uint32_t kv_ptr = ckv.get_write_ptr();
    for (uint32_t h = 0; h < NKV; h++) {
        const uint32_t pg_base = (h * NT_ROW + rt) * 8;
        for (uint32_t t = 0; t < 8; t++) {
            noc_async_read(cache.get_noc_addr(pg_base + t), kv_ptr + (h * 8 + t) * tb, tb);
        }
    }

    // 3. Wait for computed K or V tiles (rows 0..NKV-1 of cb_out) AND prefetched cache tiles
    CircularBuffer co(cb_out);
    co.wait_front(8);
    noc_async_read_barrier();
    invalidate_l1_cache();

    // 4. Patch row r of each (h, t) tile in L1 (1 KB total -> ~0.2 us)
    const uint32_t rp = co.get_read_ptr();
    for (uint32_t h = 0; h < NKV; h++) {
        const uint32_t src_off0 = h * 32;
        const uint32_t src_off1 = 512 + h * 32;
        for (uint32_t t = 0; t < 8; t++) {
            const uint32_t st = rp + t * tb;
            const uint32_t dt = kv_ptr + (h * 8 + t) * tb;
            const volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(st + src_off0);
            const volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(st + src_off1);
            volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dt + dst_off0);
            volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dt + dst_off1);
            for (uint32_t w = 0; w < 8; w++) {
                d0[w] = s0[w];
                d1[w] = s1[w];
            }
        }
    }
    asm volatile("" ::: "memory");

    // 5. Write back full 2048-B (64-B aligned) tiles to DRAM cache
    for (uint32_t h = 0; h < NKV; h++) {
        const uint32_t pg_base = (h * NT_ROW + rt) * 8;
        for (uint32_t t = 0; t < 8; t++) {
            noc_async_write(kv_ptr + (h * 8 + t) * tb, cache.get_noc_addr(pg_base + t), tb);
        }
    }
    noc_async_write_barrier();
    co.pop_front(8);
}
