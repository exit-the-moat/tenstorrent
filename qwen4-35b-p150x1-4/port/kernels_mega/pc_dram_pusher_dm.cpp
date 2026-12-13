// pc_dram_pusher_dm.cpp: 8 dedicated 1-hop DRAM-pusher cores (NO TRISC!)
//   NCRISC (NOC_0): 4-slot (128p) pipelined N-major 34.8 KB DRAM streaming (2 chunks in flight!)
//   BRISC  (NOC_1): non-blocking 34.8 KB push to alternating compute workers w0 / w1!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t ROLE         = get_compile_time_arg_val(0);
    constexpr uint32_t KT           = get_compile_time_arg_val(1);
    constexpr uint32_t NT_PER_BANK  = get_compile_time_arg_val(2);
    constexpr uint32_t BLK_K        = 32;
    constexpr uint32_t BFP8_TILE    = 1088;
    constexpr uint32_t CHUNK_BYTES  = BLK_K * BFP8_TILE;  // 34,816 B
    constexpr uint32_t CHUNKS_PER_N = KT / BLK_K;
    constexpr uint32_t TOTAL_CHUNKS = NT_PER_BANK * CHUNKS_PER_N;

    const uint32_t w_addr  = get_arg_val<uint32_t>(0);
    const uint32_t bank_id = get_arg_val<uint32_t>(1);

#if defined(COMPILE_FOR_NCRISC)
    // Pipelined 4-slot DRAM reader: always keep 2 chunks (69.6 KB) in flight!
    if constexpr (TOTAL_CHUNKS >= 1) {
        cb_reserve_back(0, BLK_K);
        uint64_t dram_noc = get_noc_addr_from_bank_id<true>(bank_id, w_addr);
        noc_async_read(dram_noc, get_write_ptr(0), CHUNK_BYTES);
    }
    for (uint32_t i = 1; i < TOTAL_CHUNKS; ++i) {
        // Issue chunk i BEFORE waiting for chunk i-1 -> 2 chunks in flight!
        uint32_t prev_ptr = get_write_ptr(0);
        noc_async_read_barrier();
        cb_push_back(0, BLK_K);

        cb_reserve_back(0, BLK_K);
        uint64_t dram_noc = get_noc_addr_from_bank_id<true>(bank_id, w_addr + i * CHUNK_BYTES);
        noc_async_read(dram_noc, get_write_ptr(0), CHUNK_BYTES);
        (void)prev_ptr;
    }
    if constexpr (TOTAL_CHUNKS >= 1) {
        noc_async_read_barrier();
        cb_push_back(0, BLK_K);
    }
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t w0_x       = get_arg_val<uint32_t>(2);
    const uint32_t w0_y       = get_arg_val<uint32_t>(3);
    const uint32_t w1_x       = get_arg_val<uint32_t>(4);
    const uint32_t w1_y       = get_arg_val<uint32_t>(5);
    const uint32_t w_cb1_base = get_arg_val<uint32_t>(6);

    const uint32_t sem_data_id = 0;
    volatile tt_l1_ptr uint32_t* free_ptr[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)),
    };
    const uint32_t wx[2] = {w0_x, w1_x};
    const uint32_t wy[2] = {w0_y, w1_y};
    uint32_t sent[2] = {0, 0};

    for (uint32_t n = 0; n < NT_PER_BANK; ++n) {
        uint32_t wi = n & 1u;
        for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
            if (sent[wi] >= 2) {
                noc_semaphore_wait_min(free_ptr[wi], sent[wi] - 1);
            }
            cb_wait_front(0, BLK_K);
            uint32_t l1_src = get_read_ptr(0);
            uint32_t slot = sent[wi] & 1u;
            uint64_t dst_noc = get_noc_addr(wx[wi], wy[wi], w_cb1_base + slot * CHUNK_BYTES);
            noc_async_write(l1_src, dst_noc, CHUNK_BYTES);
            // Only barrier before signalling sem_data (NOC_1 writes are ordered to same dest!)
            uint64_t sem_noc = get_noc_addr(wx[wi], wy[wi], get_semaphore(sem_data_id));
            noc_semaphore_inc(sem_noc, 1);
            noc_async_writes_flushed();
            cb_pop_front(0, BLK_K);
            sent[wi]++;
        }
    }
    noc_async_write_barrier();
#endif
}
