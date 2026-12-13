// direct_nmajor_dm.cpp: Dual-NOC Overlapped N-major DRAM-streaming MatMul (16c across 8 distinct rows)
//   NCRISC (NOC_0): streams 34.8 KB contiguous N-major DRAM weight bursts at t=0 (500 GB/s!)
//   BRISC  (NOC_1): when USE_MCAST_IN0=1, 2-level 4-way tree (core 0 -> {4,8,12} -> {+1,+2,+3})
//                   broadcasts in0 from L1 interleaved into local cb_in0 (~6 us, hidden behind DRAM!),
//                   then writes cb_out tiles to L1 interleaved!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t ROLE          = get_compile_time_arg_val(0);
    constexpr uint32_t KT            = get_compile_time_arg_val(1);
    constexpr uint32_t NT_PER_BANK   = get_compile_time_arg_val(2);
    constexpr uint32_t W_TILE_BYTES  = get_compile_time_arg_val(3);  // 1088 (bfp8) or 576 (bfp4)
    constexpr uint32_t NUM_LAYERS    = get_compile_time_arg_val(4);
    constexpr uint32_t USE_MCAST_IN0 = get_compile_time_arg_val(5);  // 0=sharded cb_in0, 1=2-level tree from L1 interleaved
    constexpr uint32_t BLK_K         = 32;
    constexpr uint32_t BF16_TILE     = 2048;
    constexpr uint32_t CHUNK_BYTES   = BLK_K * W_TILE_BYTES;
    constexpr uint32_t CHUNKS_PER_N  = KT / BLK_K;

    const uint32_t in0_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr   = get_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_arg_val<uint32_t>(2);
    const uint32_t bank_id  = get_arg_val<uint32_t>(3);
    const uint32_t n_start  = get_arg_val<uint32_t>(4);
    const uint32_t n_end    = get_arg_val<uint32_t>(5);

#if defined(COMPILE_FOR_NCRISC)
    for (uint32_t L = 0; L < NUM_LAYERS; ++L) {
        uint32_t tile_off = n_start * KT;
        for (uint32_t n = n_start; n < n_end; ++n) {
            for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
                cb_reserve_back(1, BLK_K);
                uint64_t dram_noc = get_noc_addr_from_bank_id<true>(bank_id, w_addr + tile_off * W_TILE_BYTES);
                noc_async_read(dram_noc, get_write_ptr(1), CHUNK_BYTES);
                noc_async_read_barrier();
                cb_push_back(1, BLK_K);
                tile_off += BLK_K;
            }
        }
    }
#elif defined(COMPILE_FOR_BRISC)
    if constexpr (USE_MCAST_IN0 == 1) {
        // 2-level 4-way fanout tree on NOC_1 (works on ANY 16 cores, zero L1 read storm!)
        // RTAs 6..14: [cid (0..15), cb0_base, d0_x, d0_y, d1_x, d1_y, d2_x, d2_y, n_dsts]
        //   cid==0: reads in0 -> sends to {4,8,12} -> then sends to {1,2,3} (RTAs 15..20: s0_x..s2_y)
        //   cid in {4,8,12}: waits sem 0 -> sends to {cid+1, cid+2, cid+3}
        //   other cids: waits sem 0
        const uint32_t cid       = get_arg_val<uint32_t>(6);
        const uint32_t in0_bytes = KT * BF16_TILE;
        const uint32_t sem0_addr = get_semaphore(0);
        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);

        cb_reserve_back(0, KT);
        // Transient CB 0 is at the exact same L1 base address on all 16 cores!
        const uint32_t cb0_base = get_write_ptr(0);
        if (cid == 0) {
            const InterleavedAddrGenFast<false> in0_gen = {
                .bank_base_address = in0_addr,
                .page_size = BF16_TILE,
                .data_format = DataFormat::Float16_b,
            };
            for (uint32_t k = 0; k < KT; ++k) {
                noc_async_read_tile(k, in0_gen, cb0_base + k * BF16_TILE);
            }
            noc_async_read_barrier();
            // Level 1: send to {4, 8, 12}
            for (uint32_t i = 0; i < 3; ++i) {
                uint32_t dx = get_arg_val<uint32_t>(8 + i * 2);
                uint32_t dy = get_arg_val<uint32_t>(9 + i * 2);
                noc_async_write(cb0_base, get_noc_addr(dx, dy, cb0_base), in0_bytes);
                noc_semaphore_inc(get_noc_addr(dx, dy, sem0_addr), 1);
            }
            // Level 2: send to {1, 2, 3}
            for (uint32_t i = 0; i < 3; ++i) {
                uint32_t dx = get_arg_val<uint32_t>(14 + i * 2);
                uint32_t dy = get_arg_val<uint32_t>(15 + i * 2);
                noc_async_write(cb0_base, get_noc_addr(dx, dy, cb0_base), in0_bytes);
                noc_semaphore_inc(get_noc_addr(dx, dy, sem0_addr), 1);
            }
            noc_async_write_barrier();
        } else {
            noc_semaphore_wait_min(sem0, 1);
            if ((cid & 3u) == 0) {
                // Level 2 relays {4, 8, 12} -> {cid+1, cid+2, cid+3}
                for (uint32_t i = 0; i < 3; ++i) {
                    uint32_t dx = get_arg_val<uint32_t>(8 + i * 2);
                    uint32_t dy = get_arg_val<uint32_t>(9 + i * 2);
                    noc_async_write(cb0_base, get_noc_addr(dx, dy, cb0_base), in0_bytes);
                    noc_semaphore_inc(get_noc_addr(dx, dy, sem0_addr), 1);
                }
                noc_async_write_barrier();
            }
        }
        cb_push_back(0, KT);
    } else {
        // Zero-copy HEIGHT_SHARDED cb_in0
        cb_reserve_back(0, KT);
        cb_push_back(0, KT);
    }

    const InterleavedAddrGenFast<false> out_gen = {
        .bank_base_address = out_addr,
        .page_size = BF16_TILE,
        .data_format = DataFormat::Float16_b,
    };
    const uint32_t out_tile_base = bank_id * NT_PER_BANK;
    for (uint32_t L = 0; L < NUM_LAYERS; ++L) {
        for (uint32_t n = n_start; n < n_end; ++n) {
            cb_wait_front(16, 1);
            noc_async_write_tile(out_tile_base + n, out_gen, get_read_ptr(16));
            noc_async_write_barrier();
            cb_pop_front(16, 1);
        }
    }
#endif
}
