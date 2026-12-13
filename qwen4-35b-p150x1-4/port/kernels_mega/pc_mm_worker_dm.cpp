// pc_mm_worker_dm.cpp: 16 dedicated compute-worker DM kernels (2 per DRAM bank)
//   NCRISC: reads in0 (Kt tiles) once from L1 into cb_in0 (0), then receives BLK_K=32 weight chunks
//           pushed into cb_in1 (1) by its dedicated 1-hop DRAM-pusher core via sem_data (0).
//   BRISC:  writes output tiles from cb_out (16) to L1 interleaved output tensor, and signals
//           sem_free (1 or 2) back to the DRAM-pusher core as cb_in1 slots are consumed.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t ROLE        = get_compile_time_arg_val(0);  // 0=NCRISC, 1=BRISC
    constexpr uint32_t KT          = get_compile_time_arg_val(1);
    constexpr uint32_t NT_PER_BANK = get_compile_time_arg_val(2);
    constexpr uint32_t BLK_K       = 32;
    constexpr uint32_t BF16_TILE   = 2048;
    constexpr uint32_t CHUNKS_PER_N = KT / BLK_K;

    const uint32_t in0_addr  = get_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_arg_val<uint32_t>(1);
    const uint32_t bank_id   = get_arg_val<uint32_t>(2);
    const uint32_t wi        = get_arg_val<uint32_t>(3);  // 0 (even n) or 1 (odd n)
    const uint32_t push_x    = get_arg_val<uint32_t>(4);
    const uint32_t push_y    = get_arg_val<uint32_t>(5);

    // Number of columns assigned to this worker (even or odd n in 0..NT_PER_BANK-1)
    const uint32_t my_n = (NT_PER_BANK + (1u - wi)) >> 1;

#if defined(COMPILE_FOR_NCRISC)
    const InterleavedAddrGenFast<false> in0_gen = {
        .bank_base_address = in0_addr,
        .page_size = BF16_TILE,
        .data_format = DataFormat::Float16_b,
    };
    cb_reserve_back(0, KT);
    uint32_t l1_in0 = get_write_ptr(0);
    for (uint32_t k = 0; k < KT; ++k) {
        noc_async_read_tile(k, in0_gen, l1_in0 + k * BF16_TILE);
    }
    noc_async_read_barrier();
    cb_push_back(0, KT);

    volatile tt_l1_ptr uint32_t* data_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    uint64_t free_noc = get_noc_addr(push_x, push_y, get_semaphore(1 + wi));
    uint32_t recv = 0;

    for (uint32_t ni = 0; ni < my_n; ++ni) {
        for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
            cb_reserve_back(1, BLK_K);
            if (recv >= 2) {
                // Slot freed by TRISC -> notify pusher so it can send the next chunk
                noc_semaphore_inc(free_noc, 1);
            }
            recv++;
            noc_semaphore_wait_min(data_ptr, recv);
            cb_push_back(1, BLK_K);
        }
    }
#elif defined(COMPILE_FOR_BRISC)
    const InterleavedAddrGenFast<false> out_gen = {
        .bank_base_address = out_addr,
        .page_size = BF16_TILE,
        .data_format = DataFormat::Float16_b,
    };
    const uint32_t out_tile_base = bank_id * NT_PER_BANK;
    for (uint32_t ni = 0; ni < my_n; ++ni) {
        uint32_t n = ni * 2u + wi;
        cb_wait_front(16, 1);
        noc_async_write_tile(out_tile_base + n, out_gen, get_read_ptr(16));
        noc_async_write_barrier();
        cb_pop_front(16, 1);
    }
#endif
}
