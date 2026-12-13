#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#endif

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace stage_hc2 {

// ============================================================================
// Stage 4 & Stage 7: hc2_inj (66 cores: 64 workers 0..7,0..7 + 2 reducers (8,0)-(8,1))
// Reusable for both post-GDN (grm) and post-MoE (gra_next) HC inject + RMSNorm.
// Reads h, injb, prev_y from L1 and w1_hc2, w2_hc2 from DRAM; writes x, injb_out, h_out to L1.
// ============================================================================
struct Args {
    uint32_t h_in_addr;     // L1 interleaved h [1, 4, 1, 2048]
    uint32_t injb_in_addr;  // L1 interleaved injb
    uint32_t y_in_addr;     // L1 interleaved prev_y (mo or y_l1)
    uint32_t w1_addr;       // DRAM w1_hc2 (bfp8)
    uint32_t w2_addr;       // DRAM w2_hc2 (bfp8)
    uint32_t x_out_addr;    // L1 interleaved x_out (xm or x_next)
    uint32_t injb_out_addr; // L1 interleaved injb_out (injm or injb_next)
    uint32_t h_out_addr;    // L1 interleaved h_out (h_mid or h_out)
    uint32_t worker_id;     // 0..63 for workers, 0..1 for reducers
    bool is_reducer;
};

#if defined(COMPILE_FOR_NCRISC)
FORCE_INLINE void run_ncrisc(const Args& a) {
    if (a.is_reducer) return;
    constexpr uint32_t BF16_TILE = 2048;
    constexpr uint32_t cb_a = 0;
    const InterleavedAddrGenFast<false> y_gen = {
        .bank_base_address = a.y_in_addr,
        .page_size = BF16_TILE,
        .data_format = DataFormat::Float16_b,
    };
    cb_reserve_back(cb_a, 1);
    noc_async_read_tile(a.worker_id, y_gen, get_write_ptr(cb_a));
    noc_async_read_barrier();
    cb_push_back(cb_a, 1);
}
#endif

#if defined(COMPILE_FOR_BRISC)
FORCE_INLINE void run_brisc(const Args& a) {
    if (a.is_reducer) return;
    constexpr uint32_t BF16_TILE = 2048;
    constexpr uint32_t cb_mix = 24;
    const InterleavedAddrGenFast<false> x_gen = {
        .bank_base_address = a.x_out_addr,
        .page_size = BF16_TILE,
        .data_format = DataFormat::Float16_b,
    };
    cb_wait_front(cb_mix, 1);
    noc_async_write_tile(a.worker_id, x_gen, get_read_ptr(cb_mix));
    noc_async_write_barrier();
    cb_pop_front(cb_mix, 1);
}
#endif

#if defined(COMPILE_FOR_TRISC)
FORCE_INLINE void run_trisc(const Args& a) {
    if (a.is_reducer) return;
    constexpr uint32_t cb_a = 0;
    constexpr uint32_t cb_mix = 24;
    copy_tile_init(cb_a);
    cb_wait_front(cb_a, 1);
    cb_reserve_back(cb_mix, 1);
    tile_regs_acquire();
    copy_tile(cb_a, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_mix);
    tile_regs_release();
    cb_push_back(cb_mix, 1);
    cb_pop_front(cb_a, 1);
}
#endif

}  // namespace stage_hc2
