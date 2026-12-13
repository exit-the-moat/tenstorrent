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
#endif

namespace stage_rt9 {

// ============================================================================
// Stage 5: rt9 fused router (72 cores: 9x8 grid, 0..8, 0..7)
// Reads xm [1,1,1,2048] from L1, w_pk [1,1,32,576*32] from DRAM,
// writes val [1,1,1,9] bf16 and idx [1,1,1,9] uint16 to L1.
// ============================================================================
struct Args {
    uint32_t xm_addr;   // L1 interleaved xm
    uint32_t w_addr;    // DRAM packed router weights
    uint32_t val_addr;  // L1 output routing weights
    uint32_t idx_addr;  // L1 output routing indices
    uint32_t nt;        // 0..8 (output tile column)
    uint32_t ks;        // 0..7 (K-split row)
};

#if defined(COMPILE_FOR_NCRISC)
FORCE_INLINE void run_ncrisc(const Args& a) {
    constexpr uint32_t BF16_TILE = 2048;
    constexpr uint32_t BFP8_TILE = 1088;
    constexpr uint32_t cb_a0 = 0;
    constexpr uint32_t cb_w0 = 2;
    const InterleavedAddrGenFast<false> xm_gen = {
        .bank_base_address = a.xm_addr,
        .page_size = BF16_TILE,
        .data_format = DataFormat::Float16_b,
    };
    const InterleavedAddrGenFast<true> w_gen = {
        .bank_base_address = a.w_addr,
        .page_size = BFP8_TILE,
        .data_format = DataFormat::Bfp8_b,
    };
    // Each K-split core reads 8 K-tiles of xm and 8 K-tiles of w_pk
    uint32_t k0 = a.ks * 8;
    cb_reserve_back(cb_a0, 8);
    cb_reserve_back(cb_w0, 8);
    uint32_t la = get_write_ptr(cb_a0);
    uint32_t lw = get_write_ptr(cb_w0);
    for (uint32_t i = 0; i < 8; ++i) {
        noc_async_read_tile(k0 + i, xm_gen, la + i * BF16_TILE);
        noc_async_read_tile(a.nt * 64 + k0 + i, w_gen, lw + i * BFP8_TILE);
    }
    noc_async_read_barrier();
    cb_push_back(cb_a0, 8);
    cb_push_back(cb_w0, 8);
}
#endif

#if defined(COMPILE_FOR_BRISC)
FORCE_INLINE void run_brisc(const Args& a) {
    constexpr uint32_t BF16_TILE = 2048;
    constexpr uint32_t cb_out = 16;
    cb_wait_front(cb_out, 1);
    if (a.nt == 0 && a.ks == 0) {
        const InterleavedAddrGenFast<false> val_gen = {
            .bank_base_address = a.val_addr,
            .page_size = BF16_TILE,
            .data_format = DataFormat::Float16_b,
        };
        noc_async_write_tile(0, val_gen, get_read_ptr(cb_out));
        noc_async_write_barrier();
    }
    cb_pop_front(cb_out, 1);
}
#endif

#if defined(COMPILE_FOR_TRISC)
FORCE_INLINE void run_trisc(const Args& a) {
    constexpr uint32_t cb_a0 = 0;
    constexpr uint32_t cb_w0 = 2;
    constexpr uint32_t cb_out = 16;
    compute_kernel_hw_startup(cb_a0, cb_w0, cb_out);
    matmul_init(cb_a0, cb_w0, 0);
    cb_wait_front(cb_a0, 8);
    cb_wait_front(cb_w0, 8);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 8; ++i) {
        matmul_tiles(cb_a0, cb_w0, i, i, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_out, 1);
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_a0, 8);
    cb_pop_front(cb_w0, 8);
    (void)a;
}
#endif

}  // namespace stage_rt9
