// SPDX-License-Identifier: Apache-2.0
// ring_ag4_row0_dm.cpp: 1-packet-per-link Row-0 Ring AllGather for [1, 1, 1, W] -> [1, 4, 1, W] bf16 TILE.
//
// Core assignment (cores (0,0)..(3,0)):
//   core 0: Fwd link 0, tiles 0..NT/2-1   -> writes stage[c0][my_rank], waits c0 gsem==3, unpacks remote t=0..NT/2-1
//   core 1: Fwd link 1, tiles NT/2..NT-1 -> writes stage[c1][my_rank], waits c1 gsem==3, unpacks remote t=NT/2..NT-1
//   core 2: Bwd link 0, tiles 0..NT/2-1   -> writes stage[c0][my_rank], local copy my_rank t=NT/4..NT/2-1
//   core 3: Bwd link 1, tiles NT/2..NT-1 -> writes stage[c1][my_rank], local copy my_rank t=3*NT/4..NT-1
//
// Only row 0 (Face 0 row 0 [0..63] + Face 1 row 0 [512..575] = 128 B/tile) is packed & sent (4 KB total for 32 tiles!).
// Compile-time args:
//   0: ROLE (0 = NCRISC packer + local/remote row0 unpack, 1 = BRISC 1-pkt EDM mcast)
//   1: NT_RANK (tiles per rank, e.g. 64 for W=2048)
//   2+: TensorAccessorArgs(in), TensorAccessorArgs(out)
// Common runtime args: [in_addr, out_addr, gsem_c0_addr, gsem_c1_addr, stage_base_addr, my_rank]
// Per-core runtime args: [core_id, tx_t0, tx_nt, loc_t0, loc_nt, tx_range,
//   (ROLE==1 only: tgt_c_nocx, tgt_c_nocy, my_c_nocx, my_c_nocy, gsem_my_addr, exp_sem, <fabric_args if tx_range>0>)]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#if defined(COMPILE_FOR_BRISC)
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#endif

constexpr uint32_t RANK_STRIDE = 4096u;  // 32 tiles * 128 B

void kernel_main() {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t NT_RANK = get_compile_time_arg_val(1);
    constexpr auto in_args     = TensorAccessorArgs<2>();
    constexpr auto out_args    = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    const uint32_t in_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr   = get_common_arg_val<uint32_t>(1);
    const uint32_t gsem_c0    = get_common_arg_val<uint32_t>(2);
    const uint32_t gsem_c1    = get_common_arg_val<uint32_t>(3);
    const uint32_t stage_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t my_rank    = get_common_arg_val<uint32_t>(5);

    const uint32_t cid      = get_arg_val<uint32_t>(0);
    const uint32_t tx_t0    = get_arg_val<uint32_t>(1);
    const uint32_t tx_nt    = get_arg_val<uint32_t>(2);
    const uint32_t loc_t0   = get_arg_val<uint32_t>(3);
    const uint32_t loc_nt   = get_arg_val<uint32_t>(4);
    const uint32_t tx_range = get_arg_val<uint32_t>(5);

    const auto outT = TensorAccessor(out_args, out_addr, 2048);

#if defined(COMPILE_FOR_NCRISC)
    const auto inT = TensorAccessor(in_args, in_addr, 2048);
    if (tx_range > 0u) {
        cb_reserve_back(0, 1);
        const uint32_t pkt = get_write_ptr(0);
        for (uint32_t k = 0; k < tx_nt; k++) {
            const uint64_t src = inT.get_noc_addr(tx_t0 + k);
            const uint32_t d = pkt + k * 128u;
            noc_async_read(src, d, 64u);
            noc_async_read(src + 512u, d + 64u, 64u);
        }
        noc_async_read_barrier();
        cb_push_back(0, 1);
    }

    // Local copy of my_rank slice (4 cores share NT_RANK tiles in parallel, overlapping with EDM tx!)
    cb_reserve_back(2, 4);
    const uint32_t lbuf = get_write_ptr(2);
    const uint32_t out_base = my_rank * NT_RANK + loc_t0;
    for (uint32_t k = 0; k < loc_nt; k++) {
        const uint64_t src = inT.get_noc_addr(loc_t0 + k);
        const uint32_t d = lbuf + k * 128u;
        noc_async_read(src, d, 64u);
        noc_async_read(src + 512u, d + 64u, 64u);
    }
    noc_async_read_barrier();
    for (uint32_t k = 0; k < loc_nt; k++) {
        const uint64_t dst = outT.get_noc_addr(out_base + k);
        const uint32_t s = lbuf + k * 128u;
        noc_async_write(s, dst, 64u);
        noc_async_write(s + 64u, dst + 512u, 64u);
    }
    noc_async_write_barrier();
    cb_push_back(2, 4);

    // Cores 0 and 1 wait for BRISC remote stage completion via cb 3, then unpack remote ranks' row 0!
    if (cid < 2u) {
        cb_wait_front(3, 1);
        for (uint32_t rk = 0; rk < 4u; rk++) {
            if (rk == my_rank) continue;
            const uint32_t src_base = stage_addr + rk * RANK_STRIDE;
            const uint32_t out_rk = rk * NT_RANK + tx_t0;
            for (uint32_t k = 0; k < tx_nt; k++) {
                const uint64_t dst = outT.get_noc_addr(out_rk + k);
                const uint32_t s = src_base + k * 128u;
                noc_async_write(s, dst, 64u);
                noc_async_write(s + 64u, dst + 512u, 64u);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(3, 1);
    }
#else
    {
        const uint32_t tgt_x   = get_arg_val<uint32_t>(6);
        const uint32_t tgt_y   = get_arg_val<uint32_t>(7);
        const uint32_t my_cx   = get_arg_val<uint32_t>(8);
        const uint32_t my_cy   = get_arg_val<uint32_t>(9);
        const uint32_t gsem_my = (cid == 0u || cid == 2u) ? gsem_c0 : gsem_c1;
        const uint32_t pkt_bytes = tx_nt * 128u;

        if (tx_range > 0u) {
            size_t fa_idx = 10;
            auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fa_idx);
            sender.open_start();

            cb_reserve_back(1, 2);
            const uint32_t hdr_base = get_write_ptr(1);
            volatile tt_l1_ptr uint32_t* hclear = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_base);
            for (uint32_t w = 0; w < 64; w++) hclear[w] = 0u;
            auto* pkt_hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base);
            auto* sem_hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 128u);
            cb_push_back(1, 2);

            const uint64_t dst_noc =
                safe_get_noc_addr(tgt_x, tgt_y, stage_addr + my_rank * RANK_STRIDE, tt::tt_fabric::edm_to_local_chip_noc);
            const uint64_t sem_noc =
                safe_get_noc_addr(tgt_x, tgt_y, gsem_my, tt::tt_fabric::edm_to_local_chip_noc);

            sender.open_finish();

            cb_wait_front(0, 1);
            const uint32_t src = get_read_ptr(0);
            if (tx_range == 1u) {
                tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_write(
                    &sender, pkt_hdr, src, pkt_bytes,
                    tt::tt_fabric::NocUnicastCommandHeader{dst_noc}, 1u);
                noc_async_writes_flushed();
                tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
                    &sender, sem_hdr,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sem_noc, 1u}, 1u);
            } else {
                tt::tt_fabric::linear::experimental::fabric_multicast_noc_unicast_write(
                    &sender, pkt_hdr, src, pkt_bytes,
                    tt::tt_fabric::NocUnicastCommandHeader{dst_noc}, 1u, static_cast<uint8_t>(tx_range));
                noc_async_writes_flushed();
                tt::tt_fabric::linear::experimental::fabric_multicast_noc_unicast_atomic_inc(
                    &sender, sem_hdr,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sem_noc, 1u}, 1u, static_cast<uint8_t>(tx_range));
            }
            cb_pop_front(0, 1);
            sender.close_start();
            if (cid < 2u) {
                volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_my);
                noc_semaphore_wait_min(gsem_ptr, 3u);
                noc_semaphore_inc(get_noc_addr(gsem_my), static_cast<uint32_t>(-3));
                noc_async_atomic_barrier();
                cb_reserve_back(3, 1);
                cb_push_back(3, 1);
            }
            sender.close_finish();
        } else if (cid < 2u) {
            // Rank 3 on Fwd cores (tx_range == 0) still receives all 3 remote ranks!
            volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_my);
            noc_semaphore_wait_min(gsem_ptr, 3u);
            noc_semaphore_inc(get_noc_addr(gsem_my), static_cast<uint32_t>(-3));
            noc_async_atomic_barrier();
            cb_reserve_back(3, 1);
            cb_push_back(3, 1);
        }
        (void)my_cx; (void)my_cy;
    }
#endif
}
