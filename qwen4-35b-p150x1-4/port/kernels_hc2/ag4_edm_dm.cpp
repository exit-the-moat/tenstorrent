// SPDX-License-Identifier: Apache-2.0
// ag4_edm_dm.cpp: Q4_HC2_FUSE_AG4=1 fused 4-core EDM AllGather running on (9,0)..(9,3) inside hc2m8o2.
//
// Reads local [1, 1, M<=8, W] (L1 interleaved OR WIDTH_SHARDED L1), gathers across 4 cards into
// ping-pong L1 ag_buf[slot] ([1, 4, M, W]), barriers across (9,0..3), and hardware-multicasts W_SEM_AG
// to the 64 hc2 workers in rects[0] and rects[1].
//
// Compile-time args:
//   0: ROLE (0 = NCRISC reader + local copy, 1 = BRISC direct-EDM fabric sender + worker notify)
//   1: CHUNK_B (512 for M<=8 half-rows, 1024 for M<=16, 2048 for M>16)
//   2: K_PKT (2 for CHUNK_B=512, 4 for CHUNK_B=1024, 2 for CHUNK_B=2048)
//   3: NT_RANK (tiles per rank, 64 for W=2048)
//   4: W_SEM_AG (local semaphore ID on EDM0 & workers, 3)
//   5+: TensorAccessorArgs(in), TensorAccessorArgs(ag_out)
//
// Common runtime args:
//   [in_addr, out_addr, gsem_addr, my_rank, wa_x0, wa_y0, wa_x1, wa_y1, wb_x0, wb_y0, wb_x1, wb_y1, edm0_x, edm0_y]
// Per-core runtime args:
//   [cid, tx_t0, tx_nt, loc_t0, loc_nt, tx_range, (ROLE==1 only: expected_sem, sem_noc0_x, sem_noc0_y, <fabric_conn_args if tx_range>0>)]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#if defined(COMPILE_FOR_BRISC)
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#endif

void kernel_main() {
    constexpr uint32_t ROLE     = get_compile_time_arg_val(0);
    constexpr uint32_t CHUNK_B  = get_compile_time_arg_val(1);
    constexpr uint32_t K_PKT    = get_compile_time_arg_val(2);
    constexpr uint32_t NT_RANK  = get_compile_time_arg_val(3);
    constexpr uint32_t W_SEM_AG = get_compile_time_arg_val(4);
    constexpr auto in_args      = TensorAccessorArgs<5>();
    constexpr auto out_args     = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    const uint32_t in_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t gsem_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t my_rank   = get_common_arg_val<uint32_t>(3);
    const uint32_t wa_x0     = get_common_arg_val<uint32_t>(4);
    const uint32_t wa_y0     = get_common_arg_val<uint32_t>(5);
    const uint32_t wa_x1     = get_common_arg_val<uint32_t>(6);
    const uint32_t wa_y1     = get_common_arg_val<uint32_t>(7);
    const uint32_t wb_x0     = get_common_arg_val<uint32_t>(8);
    const uint32_t wb_y0     = get_common_arg_val<uint32_t>(9);
    const uint32_t wb_x1     = get_common_arg_val<uint32_t>(10);
    const uint32_t wb_y1     = get_common_arg_val<uint32_t>(11);
    const uint32_t edm0_x    = get_common_arg_val<uint32_t>(12);
    const uint32_t edm0_y    = get_common_arg_val<uint32_t>(13);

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
        for (uint32_t off = 0; off < tx_nt; off += K_PKT) {
            cb_reserve_back(0, 1);
            const uint32_t dst = get_write_ptr(0);
            for (uint32_t k = 0; k < K_PKT; k++) {
                const uint64_t src = inT.get_noc_addr(tx_t0 + off + k);
                if constexpr (CHUNK_B == 512u) {
                    noc_async_read(src, dst + k * 512u, 256u);
                    noc_async_read(src + 512u, dst + k * 512u + 256u, 256u);
                } else {
                    noc_async_read(src, dst + k * CHUNK_B, CHUNK_B);
                }
            }
            noc_async_read_barrier();
            cb_push_back(0, 1);
        }
    }
    cb_reserve_back(2, 4);
    const uint32_t lbuf = get_write_ptr(2);
    const uint32_t out_base = my_rank * NT_RANK + loc_t0;
    for (uint32_t off = 0; off < loc_nt; off += 4) {
        const uint32_t n = (loc_nt - off >= 4u) ? 4u : (loc_nt - off);
        for (uint32_t k = 0; k < n; k++) {
            const uint64_t src = inT.get_noc_addr(loc_t0 + off + k);
            if constexpr (CHUNK_B == 512u) {
                noc_async_read(src, lbuf + k * 2048u, 256u);
                noc_async_read(src + 512u, lbuf + k * 2048u + 512u, 256u);
            } else {
                noc_async_read(src, lbuf + k * 2048u, CHUNK_B);
            }
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < n; k++) {
            const uint64_t dst = outT.get_noc_addr(out_base + off + k);
            if constexpr (CHUNK_B == 512u) {
                noc_async_write(lbuf + k * 2048u, dst, 256u);
                noc_async_write(lbuf + k * 2048u + 512u, dst + 512u, 256u);
            } else {
                noc_async_write(lbuf + k * 2048u, dst, CHUNK_B);
            }
        }
        noc_async_write_barrier();
    }
    // Signal BRISC on this EDM core that local slice writes are committed in L1
    cb_push_back(2, 4);
#else
    {
        const uint32_t expected_sem = get_arg_val<uint32_t>(6);
        const uint32_t sem_noc0_x   = get_arg_val<uint32_t>(7);
        const uint32_t sem_noc0_y   = get_arg_val<uint32_t>(8);

        if (tx_range > 0u) {
            size_t fa_idx = 9;
            auto sender = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(fa_idx);
            sender.open_start();

            cb_reserve_back(1, 2);
            const uint32_t hdr_base = get_write_ptr(1);
            volatile tt_l1_ptr uint32_t* hclear = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdr_base);
            for (uint32_t w = 0; w < 96; w++) hclear[w] = 0u;
            volatile PACKET_HEADER_TYPE* pkt_hdrs[2] = {
                reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base),
                reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 128u),
            };
            auto* sem_hdr = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_base + 256u);
            cb_push_back(1, 2);

            const uint32_t out_slice = my_rank * NT_RANK;
            constexpr uint32_t PKT_BYTES = K_PKT * CHUNK_B;
            constexpr uint8_t NUM_CHUNKS = static_cast<uint8_t>((CHUNK_B == 512u) ? (2u * K_PKT) : K_PKT);
            constexpr uint16_t CHUNK_VAL = static_cast<uint16_t>((CHUNK_B == 512u) ? 256u : CHUNK_B);
            uint16_t chunk_szs[3] = {CHUNK_VAL, CHUNK_VAL, CHUNK_VAL};

            sender.open_finish();

            uint32_t pkt_i = 0;
            for (uint32_t off = 0; off < tx_nt; off += K_PKT, pkt_i++) {
                volatile PACKET_HEADER_TYPE* pkt_hdr = pkt_hdrs[pkt_i & 1u];
                uint64_t dst_noc[4] = {0, 0, 0, 0};
                for (uint32_t k = 0; k < K_PKT; k++) {
                    const uint64_t base_a = tt::tt_fabric::linear::addrgen_detail::get_noc_address(
                        outT, out_slice + tx_t0 + off + k, 0);
                    if constexpr (CHUNK_B == 512u) {
                        dst_noc[2u * k + 0u] = base_a;
                        dst_noc[2u * k + 1u] = base_a + 512u;
                    } else {
                        dst_noc[k] = base_a;
                    }
                }
                cb_wait_front(0, 1);
                const uint32_t src = get_read_ptr(0);
                if (tx_range == 1u) {
                    tt::tt_fabric::linear::experimental::fabric_unicast_noc_scatter_write(
                        &sender,
                        pkt_hdr,
                        src,
                        PKT_BYTES,
                        tt::tt_fabric::NocUnicastScatterCommandHeader(dst_noc, chunk_szs, NUM_CHUNKS),
                        1u);
                } else {
                    tt::tt_fabric::linear::experimental::fabric_multicast_noc_scatter_write(
                        &sender,
                        pkt_hdr,
                        src,
                        PKT_BYTES,
                        tt::tt_fabric::NocUnicastScatterCommandHeader(dst_noc, chunk_szs, NUM_CHUNKS),
                        1u,
                        static_cast<uint8_t>(tx_range));
                }
                noc_async_writes_flushed();
                cb_pop_front(0, 1);
            }

            const uint64_t remote_sem_noc =
                safe_get_noc_addr(sem_noc0_x, sem_noc0_y, gsem_addr, tt::tt_fabric::edm_to_local_chip_noc);
            if (tx_range == 1u) {
                tt::tt_fabric::linear::experimental::fabric_unicast_noc_unicast_atomic_inc(
                    &sender,
                    sem_hdr,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem_noc, 1u},
                    1u);
            } else {
                tt::tt_fabric::linear::experimental::fabric_multicast_noc_unicast_atomic_inc(
                    &sender,
                    sem_hdr,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_sem_noc, 1u},
                    1u,
                    static_cast<uint8_t>(tx_range));
            }

            sender.close_start();
            if (expected_sem > 0u) {
                volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_addr);
                noc_semaphore_wait_min(gsem_ptr, expected_sem);
                noc_semaphore_inc(get_noc_addr(gsem_addr), static_cast<uint32_t>(-static_cast<int32_t>(expected_sem)));
                noc_async_atomic_barrier();
            }
            sender.close_finish();
        } else if (expected_sem > 0u) {
            volatile tt_l1_ptr uint32_t* gsem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem_addr);
            noc_semaphore_wait_min(gsem_ptr, expected_sem);
            noc_semaphore_inc(get_noc_addr(gsem_addr), static_cast<uint32_t>(-static_cast<int32_t>(expected_sem)));
            noc_async_atomic_barrier();
        }

        // Wait for local slice copy on this core before barrier across (9,0..3)
        cb_wait_front(2, 4);
        cb_pop_front(2, 4);

        if (cid > 0u) {
            noc_semaphore_inc(get_noc_addr(edm0_x, edm0_y, get_semaphore(W_SEM_AG)), 1u);
            noc_async_atomic_barrier();
        } else {
            volatile tt_l1_ptr uint32_t* sem_ag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_AG));
            noc_semaphore_wait_min(sem_ag, 3u);

            cb_reserve_back(1, 1);
            const uint32_t one_addr = get_write_ptr(1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = 1u;
            asm volatile("" ::: "memory");

            const uint32_t wa_n = (wa_x1 - wa_x0 + 1u) * (wa_y1 - wa_y0 + 1u);
            const uint32_t wb_n = (wb_x1 - wb_x0 + 1u) * (wb_y1 - wb_y0 + 1u);
            const uint32_t ax0 = (noc_index == 0) ? wa_x0 : wa_x1;
            const uint32_t ay0 = (noc_index == 0) ? wa_y0 : wa_y1;
            const uint32_t ax1 = (noc_index == 0) ? wa_x1 : wa_x0;
            const uint32_t ay1 = (noc_index == 0) ? wa_y1 : wa_y0;
            const uint32_t bx0 = (noc_index == 0) ? wb_x0 : wb_x1;
            const uint32_t by0 = (noc_index == 0) ? wb_y0 : wb_y1;
            const uint32_t bx1 = (noc_index == 0) ? wb_x1 : wb_x0;
            const uint32_t by1 = (noc_index == 0) ? wb_y1 : wb_y0;
            const uint32_t sem_w_addr = get_semaphore(W_SEM_AG);

            noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(ax0, ay0, ax1, ay1, sem_w_addr), wa_n);
            noc_semaphore_set_multicast(one_addr, get_noc_multicast_addr(bx0, by0, bx1, by1, sem_w_addr), wb_n);
            noc_async_write_barrier();
            cb_push_back(1, 1);
        }
    }
#endif
}
