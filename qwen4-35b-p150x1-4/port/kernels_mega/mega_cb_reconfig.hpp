#pragma once

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#endif

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#endif

namespace mega_gdn {

// ============================================================================
// Runtime CB interface reconfiguration (adapted from deepseek_v3_b1 kernel_utils.hpp)
// Rewrites local CB FIFO base/size/num_pages/page_size from an L1-sharded
// 264-uint32 per-core reconfig table built by build_cb_reconfig_tensor().
// ============================================================================
template <bool do_read, bool do_write, bool do_write_tile_ptr, bool do_reset_stream_regs>
FORCE_INLINE void reconfig_cbs_for_mask(uint32_t tt_l1_ptr* cb_config, uint32_t mask, uint32_t base_cb) {
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC) || defined(UCK_CHLKC_UNPACK) || defined(UCK_CHLKC_PACK)
    uint32_t cb = base_cb;
    while (mask != 0) {
        if (mask & 1u) {
            uint32_t off = cb * 4;
            uint32_t addr_bytes = cb_config[off + 0];
            uint32_t size_bytes = cb_config[off + 1];
            uint32_t num_pages  = cb_config[off + 2];
            uint32_t page_size  = cb_config[off + 3];
            uint32_t addr_16b   = addr_bytes >> 4;
            uint32_t size_16b   = size_bytes >> 4;
            uint32_t page_16b   = page_size >> 4;

            LocalCBInterface& local_cb = get_local_cb_interface(cb);
            local_cb.fifo_size = size_16b;
            local_cb.fifo_limit = addr_16b + size_16b;
            local_cb.fifo_page_size = page_16b;
            local_cb.fifo_num_pages = num_pages;
            if constexpr (do_read) {
                local_cb.fifo_rd_ptr = addr_16b;
            }
            if constexpr (do_write) {
                local_cb.fifo_wr_ptr = addr_16b;
                if constexpr (do_write_tile_ptr) {
                    local_cb.fifo_wr_tile_ptr = 0;
                }
            }
            if constexpr (do_reset_stream_regs) {
                volatile tt_reg_ptr uint32_t* tiles_received_ptr = get_cb_tiles_received_ptr(cb);
                volatile tt_reg_ptr uint32_t* tiles_acked_ptr = get_cb_tiles_acked_ptr(cb);
                *tiles_received_ptr = 0;
                *tiles_acked_ptr = 0;
            }
        }
        mask >>= 1;
        cb++;
    }
#endif
}

FORCE_INLINE void reconfig_cb_interfaces(uint32_t tt_l1_ptr* cb_config) {
#if defined(COMPILE_FOR_TRISC)
    tensix_sync();
#endif
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC) || defined(UCK_CHLKC_UNPACK) || defined(UCK_CHLKC_PACK)
#if defined(COMPILE_FOR_NCRISC)
    constexpr bool do_read = true, do_write = true, do_write_tile_ptr = false, do_reset_stream_regs = true;
    constexpr uint32_t my_bit = 1u << 0;
#elif defined(COMPILE_FOR_BRISC)
    constexpr bool do_read = true, do_write = true, do_write_tile_ptr = false, do_reset_stream_regs = false;
    constexpr uint32_t my_bit = 1u << 1;
#elif defined(UCK_CHLKC_UNPACK)
    constexpr bool do_read = true, do_write = false, do_write_tile_ptr = false, do_reset_stream_regs = false;
    constexpr uint32_t my_bit = 1u << 2;
#elif defined(UCK_CHLKC_PACK)
    constexpr bool do_read = false, do_write = true, do_write_tile_ptr = true, do_reset_stream_regs = false;
    constexpr uint32_t my_bit = 1u << 3;
#endif
    // Deadlock-free 4-RISC master-follower barrier using cb_config[258..259]:
    // BRISC/UNPACK/PACK reconfig local ptrs -> signal arrive[1/2/3]=1 -> wait done[0]==1.
    // NCRISC waits arrive[1..3]==1 -> reconfig + reset stream regs -> sets done[0]=1.
    volatile uint8_t tt_l1_ptr* arrive = reinterpret_cast<volatile uint8_t tt_l1_ptr*>(&cb_config[258]);
    volatile uint8_t tt_l1_ptr* done   = reinterpret_cast<volatile uint8_t tt_l1_ptr*>(&cb_config[259]);
#if defined(COMPILE_FOR_NCRISC)
    while (arrive[1] == 0 || arrive[2] == 0 || arrive[3] == 0) { invalidate_l1_cache(); }
    reconfig_cbs_for_mask<do_read, do_write, do_write_tile_ptr, do_reset_stream_regs>(cb_config, cb_config[256], 0);
    reconfig_cbs_for_mask<do_read, do_write, do_write_tile_ptr, do_reset_stream_regs>(cb_config, cb_config[257], 32);
    done[0] = 1;
#elif defined(COMPILE_FOR_BRISC)
    reconfig_cbs_for_mask<do_read, do_write, do_write_tile_ptr, do_reset_stream_regs>(cb_config, cb_config[256], 0);
    reconfig_cbs_for_mask<do_read, do_write, do_write_tile_ptr, do_reset_stream_regs>(cb_config, cb_config[257], 32);
    arrive[1] = 1;
    while (done[0] == 0) { invalidate_l1_cache(); }
#elif defined(UCK_CHLKC_UNPACK)
    reconfig_cbs_for_mask<do_read, do_write, do_write_tile_ptr, do_reset_stream_regs>(cb_config, cb_config[256], 0);
    reconfig_cbs_for_mask<do_read, do_write, do_write_tile_ptr, do_reset_stream_regs>(cb_config, cb_config[257], 32);
    arrive[2] = 1;
    while (done[0] == 0) { invalidate_l1_cache(); }
#elif defined(UCK_CHLKC_PACK)
    reconfig_cbs_for_mask<do_read, do_write, do_write_tile_ptr, do_reset_stream_regs>(cb_config, cb_config[256], 0);
    reconfig_cbs_for_mask<do_read, do_write, do_write_tile_ptr, do_reset_stream_regs>(cb_config, cb_config[257], 32);
    arrive[3] = 1;
    while (done[0] == 0) { invalidate_l1_cache(); }
#endif
    (void)my_bit;
#endif
}

// ============================================================================
// Inter-stage NoC barrier on BRISC (uses dedicated global semaphores 8 & 9)
// All 110 cores arrive at coordinator (coord_x, coord_y) on sem_arrive (id=8),
// coordinator multicasts sem_release (id=9) across the full 11x10 grid.
// ============================================================================
#if defined(COMPILE_FOR_BRISC)
FORCE_INLINE void stage_barrier_brisc(
    uint32_t sem_arrive_addr,
    uint32_t sem_release_addr,
    uint32_t coord_noc_x,
    uint32_t coord_noc_y,
    uint32_t mcast_x0,
    uint32_t mcast_y0,
    uint32_t mcast_x1,
    uint32_t mcast_y1,
    uint32_t num_cores,
    bool is_coord,
    uint32_t epoch) {
    noc_async_write_barrier();
    noc_async_read_barrier();

    if (!is_coord) {
        uint64_t coord_sem_noc = get_noc_addr(coord_noc_x, coord_noc_y, sem_arrive_addr);
        noc_semaphore_inc(coord_sem_noc, 1);
        volatile tt_l1_ptr uint32_t* rel_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_release_addr);
        noc_semaphore_wait_min(rel_ptr, epoch);
    } else {
        volatile tt_l1_ptr uint32_t* arrive_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arrive_addr);
        noc_semaphore_wait_min(arrive_ptr, epoch * (num_cores - 1));

        volatile tt_l1_ptr uint32_t* rel_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_release_addr);
        *rel_ptr = epoch;
        // NOC_0 expects (x0<=x1, y0<=y1); NOC_1 (BRISC default in UnifiedKernelDescriptor) expects (x1>=x0, y1>=y0)!
        uint64_t mcast_addr = (noc_index == 0)
            ? get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, sem_release_addr)
            : get_noc_multicast_addr(mcast_x1, mcast_y1, mcast_x0, mcast_y0, sem_release_addr);
        noc_semaphore_set_multicast(sem_release_addr, mcast_addr, num_cores - 1);
        noc_async_write_barrier();
    }
}
#endif

}  // namespace mega_gdn
