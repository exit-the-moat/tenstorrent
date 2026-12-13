#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#endif

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#endif

namespace mega_gdn {

// ============================================================================
// High-throughput 8-bank DRAM-sharded MatMul for B=1 (16-core gdn_in & 8-core gdn_out)
//   - N_BLK = 8 contiguous output tiles accumulated in dst[0..7] (fp32_dest_acc_en=False -> 8 DST regs!)
//   - BLK_K = 8 double-buffered in cb_in1=34 (128 pages = 2 * 8 * 8 bfp8 tiles)
//   - 8.70 KB contiguous DRAM bursts per k, power-of-2 tails {8, 4, 2, 1} -> zero wraparound!
//   - gdn_out (8 cores, nt_per_bank=8): ALL 8 output tiles in ONE single linear DRAM pass!
// ============================================================================
struct DramMMArgs {
    uint32_t in0_addr;      // L1 interleaved input tensor address
    uint32_t w_addr;        // DRAM WIDTH_SHARDED weight base address
    uint32_t out_addr;      // L1 interleaved output tensor address
    uint32_t bank_id;       // 0..7
    uint32_t kt;            // K / 32 (64 for gdn_in, 128 for gdn_out)
    uint32_t nt_per_bank;   // total N tiles per DRAM bank (49 for gdn_in, 8 for gdn_out)
    uint32_t n_start;       // start N tile within this bank
    uint32_t n_end;         // end N tile (exclusive) within this bank
    uint32_t cb_in0;        // 35 for gdn_in (64p), 36 for gdn_out (128p)
    uint32_t cb_in1;        // 34 (128p, bfp8)
    uint32_t cb_out;        // 37 (8p, bf16)
};

FORCE_INLINE uint32_t next_pow2_nblk(uint32_t rem) {
    return (rem >= 4u) ? 4u : ((rem >= 2u) ? 2u : 1u);
}

#if defined(COMPILE_FOR_NCRISC)
FORCE_INLINE void run_dram_mm_ncrisc(const DramMMArgs& a) {
    constexpr uint32_t BF16_TILE_BYTES = 2048;
    constexpr uint32_t BFP8_TILE_BYTES = 1088;
    constexpr uint32_t BLK_K = 8;

    const InterleavedAddrGenFast<false> in0_gen = {
        .bank_base_address = a.in0_addr,
        .page_size = BF16_TILE_BYTES,
        .data_format = DataFormat::Float16_b,
    };

    // 1. Read full input row (Kt tiles) into cb_in0 once
    cb_reserve_back(a.cb_in0, a.kt);
    uint32_t l1_in0 = get_write_ptr(a.cb_in0);
    for (uint32_t k = 0; k < a.kt; ++k) {
        noc_async_read_tile(k, in0_gen, l1_in0 + k * BF16_TILE_BYTES);
    }
    noc_async_read_barrier();
    cb_push_back(a.cb_in0, a.kt);

    // 2. Stream weight shard from DRAM bank `bank_id`: 8.7 KB contiguous bursts, double-buffered in 128p cb_in1
    for (uint32_t n0 = a.n_start; n0 < a.n_end; ) {
        uint32_t n_cnt = next_pow2_nblk(a.n_end - n0);
        uint32_t row_bytes = n_cnt * BFP8_TILE_BYTES;
        for (uint32_t k0 = 0; k0 < a.kt; k0 += BLK_K) {
            uint32_t k_cnt = (k0 + BLK_K <= a.kt) ? BLK_K : (a.kt - k0);
            uint32_t blk_tiles = k_cnt * n_cnt;
            cb_reserve_back(a.cb_in1, blk_tiles);
            uint32_t l1_w = get_write_ptr(a.cb_in1);
            for (uint32_t j = 0; j < k_cnt; ++j) {
                uint32_t w_tile_idx = (k0 + j) * a.nt_per_bank + n0;
                uint64_t dram_noc = get_noc_addr_from_bank_id<true>(a.bank_id, a.w_addr + w_tile_idx * BFP8_TILE_BYTES);
                noc_async_read(dram_noc, l1_w + j * row_bytes, row_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(a.cb_in1, blk_tiles);
        }
        n0 += n_cnt;
    }
}
#endif

#if defined(COMPILE_FOR_BRISC)
FORCE_INLINE void run_dram_mm_brisc(const DramMMArgs& a) {
    constexpr uint32_t BF16_TILE_BYTES = 2048;

    const InterleavedAddrGenFast<false> out_gen = {
        .bank_base_address = a.out_addr,
        .page_size = BF16_TILE_BYTES,
        .data_format = DataFormat::Float16_b,
    };

    uint32_t out_tile_base = a.bank_id * a.nt_per_bank;
    for (uint32_t n0 = a.n_start; n0 < a.n_end; ) {
        uint32_t n_cnt = next_pow2_nblk(a.n_end - n0);
        for (uint32_t ni = 0; ni < n_cnt; ++ni) {
            cb_wait_front(a.cb_out, 1);
            noc_async_write_tile(out_tile_base + n0 + ni, out_gen, get_read_ptr(a.cb_out));
            noc_async_write_barrier();
            cb_pop_front(a.cb_out, 1);
        }
        n0 += n_cnt;
    }
}
#endif

#if defined(COMPILE_FOR_TRISC)
FORCE_INLINE void run_dram_mm_trisc(const DramMMArgs& a, bool do_hw_startup = true) {
    constexpr uint32_t BLK_K = 8;

    if (do_hw_startup) {
        compute_kernel_hw_startup(a.cb_in1, a.cb_in0, a.cb_out);
        reconfig_data_format(a.cb_in1, a.cb_in0);
    }
    matmul_init(a.cb_in0, a.cb_in1, 0);
    cb_wait_front(a.cb_in0, a.kt);

    for (uint32_t n0 = a.n_start; n0 < a.n_end; ) {
        uint32_t n_cnt = next_pow2_nblk(a.n_end - n0);
        tile_regs_acquire();
        for (uint32_t k0 = 0; k0 < a.kt; k0 += BLK_K) {
            uint32_t k_cnt = (k0 + BLK_K <= a.kt) ? BLK_K : (a.kt - k0);
            uint32_t blk_tiles = k_cnt * n_cnt;
            cb_wait_front(a.cb_in1, blk_tiles);
            for (uint32_t j = 0; j < k_cnt; ++j) {
                for (uint32_t ni = 0; ni < n_cnt; ++ni) {
                    matmul_tiles(a.cb_in0, a.cb_in1, k0 + j, j * n_cnt + ni, ni);
                }
            }
            cb_pop_front(a.cb_in1, blk_tiles);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(a.cb_out);
        for (uint32_t ni = 0; ni < n_cnt; ++ni) {
            cb_reserve_back(a.cb_out, 1);
            pack_tile(ni, a.cb_out);
            cb_push_back(a.cb_out, 1);
        }
        tile_regs_release();
        n0 += n_cnt;
    }

    cb_pop_front(a.cb_in0, a.kt);
}
#endif

}  // namespace mega_gdn
