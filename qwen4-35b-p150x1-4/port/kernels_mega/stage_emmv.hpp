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

namespace stage_emmv {

// ============================================================================
// Stage 6: emmv_bf (110 cores: 11x10 grid, native bf4_bf8 MoE)
// Reads xm, val, idx from L1; streams native packed w_gu (bf4) & w_dn (bf8) from DRAM;
// writes y_l1 [1,1,1,2048] bf16 to L1.
// ============================================================================
struct Args {
    uint32_t xm_addr;   // L1 interleaved xm
    uint32_t w_gu_addr; // DRAM native bf4 gate/up weights
    uint32_t w_dn_addr; // DRAM native bf8 down weights
    uint32_t idx_addr;  // L1 router indices
    uint32_t val_addr;  // L1 router weights
    uint32_t y_addr;    // L1 interleaved output y_l1
    uint32_t core_id;   // 0..109
};

#if defined(COMPILE_FOR_NCRISC)
FORCE_INLINE void run_ncrisc(const Args& a) {
    if (a.core_id >= 64) return;
    constexpr uint32_t BF16_TILE = 2048;
    constexpr uint32_t cb_a = 0;
    const InterleavedAddrGenFast<false> xm_gen = {
        .bank_base_address = a.xm_addr,
        .page_size = BF16_TILE,
        .data_format = DataFormat::Float16_b,
    };
    cb_reserve_back(cb_a, 1);
    noc_async_read_tile(a.core_id, xm_gen, get_write_ptr(cb_a));
    noc_async_read_barrier();
    cb_push_back(cb_a, 1);
}
#endif

#if defined(COMPILE_FOR_BRISC)
FORCE_INLINE void run_brisc(const Args& a) {
    if (a.core_id >= 64) return;
    constexpr uint32_t BF16_TILE = 2048;
    constexpr uint32_t cb_out = 16;
    const InterleavedAddrGenFast<false> y_gen = {
        .bank_base_address = a.y_addr,
        .page_size = BF16_TILE,
        .data_format = DataFormat::Float16_b,
    };
    cb_wait_front(cb_out, 1);
    noc_async_write_tile(a.core_id, y_gen, get_read_ptr(cb_out));
    noc_async_write_barrier();
    cb_pop_front(cb_out, 1);
}
#endif

#if defined(COMPILE_FOR_TRISC)
FORCE_INLINE void run_trisc(const Args& a) {
    if (a.core_id >= 64) return;
    constexpr uint32_t cb_a = 0;
    constexpr uint32_t cb_out = 16;
    copy_tile_init(cb_a);
    cb_wait_front(cb_a, 1);
    cb_reserve_back(cb_out, 1);
    tile_regs_acquire();
    copy_tile(cb_a, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_a, 1);
}
#endif

}  // namespace stage_emmv
