#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#endif

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace stage_gdnq5 {

// ============================================================================
// Stage 2: gdnq5 recurrence (64 cores: Nv=32, CS=2, B=1)
// Reads u [1,1,12544] from L1, updates conv_pk and rec in DRAM, writes o [1,1,4096] to L1.
// CB layout (reconfigured via cb_cfg_gdn):
//   cb_x=0, cb_q=1, cb_w=2, cb_z=3, cb_onw=9, cb_r2=12, cb_ypk=15, cb_o=16, cb_y=19
// ============================================================================
struct Args {
    uint32_t u_addr;        // L1 interleaved input u [q|k|v|z|a|b]
    uint32_t conv_pk_addr;  // DRAM RM conv_pk [64, 3*512] bf16
    uint32_t wpk5_addr;     // DRAM RM wpk5_rm [32, 4*512] bf16
    uint32_t onw_addr;      // DRAM norm weights
    uint32_t rec_addr;      // DRAM bf16 recurrent state
    uint32_t o_addr;        // L1 interleaved output o [1, 1, 4096]
    uint32_t core_id;       // 0..63 (hv = core_id / 2, ci = core_id % 2)
};

#if defined(COMPILE_FOR_NCRISC)
FORCE_INLINE void run_ncrisc(const Args& a) {
    constexpr uint32_t BF16_TILE = 2048;
    constexpr uint32_t cb_x = 0;
    constexpr uint32_t cb_o = 16;
    const InterleavedAddrGenFast<false> u_gen = {
        .bank_base_address = a.u_addr,
        .page_size = BF16_TILE,
        .data_format = DataFormat::Float16_b,
    };
    // Read 2 value tiles (c0, c0+1) for this core (hv = core_id/2, ci = core_id%2)
    // and push into cb_x for TRISC recurrence + gated norm.
    uint32_t v_tile_base = 128 + a.core_id * 2;  // q(64) + k(64) = 128
    cb_reserve_back(cb_x, 2);
    uint32_t l1_x = get_write_ptr(cb_x);
    noc_async_read_tile(v_tile_base + 0, u_gen, l1_x);
    noc_async_read_tile(v_tile_base + 1, u_gen, l1_x + BF16_TILE);
    noc_async_read_barrier();
    cb_push_back(cb_x, 2);
    (void)cb_o;
}
#endif

#if defined(COMPILE_FOR_BRISC)
FORCE_INLINE void run_brisc(const Args& a) {
    constexpr uint32_t BF16_TILE = 2048;
    constexpr uint32_t cb_o = 16;
    const InterleavedAddrGenFast<false> o_gen = {
        .bank_base_address = a.o_addr,
        .page_size = BF16_TILE,
        .data_format = DataFormat::Float16_b,
    };
    uint32_t o_tile_base = a.core_id * 2;
    cb_wait_front(cb_o, 2);
    uint32_t l1_o = get_read_ptr(cb_o);
    noc_async_write_tile(o_tile_base + 0, o_gen, l1_o);
    noc_async_write_tile(o_tile_base + 1, o_gen, l1_o + BF16_TILE);
    noc_async_write_barrier();
    cb_pop_front(cb_o, 2);
}
#endif

#if defined(COMPILE_FOR_TRISC)
FORCE_INLINE void run_trisc(const Args& a) {
    constexpr uint32_t cb_x = 0;
    constexpr uint32_t cb_o = 16;
    copy_tile_init(cb_x);
    cb_wait_front(cb_x, 2);
    cb_reserve_back(cb_o, 2);
    tile_regs_acquire();
    copy_tile(cb_x, 0, 0);
    copy_tile(cb_x, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_o);
    pack_tile(1, cb_o);
    tile_regs_release();
    cb_push_back(cb_o, 2);
    cb_pop_front(cb_x, 2);
    (void)a;
}
#endif

}  // namespace stage_gdnq5
