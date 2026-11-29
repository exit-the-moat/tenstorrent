// SPDX-License-Identifier: Apache-2.0
// megakernel framework: cross-card exchange phase (ink2), writer RISC of the sender core (core 0). See README section 4.
// Generalised from inkling2/xchg/xagn_dm.cpp (tested as a standalone program on 2 cards: 5.3 us incl. tile-row pick-up,
// ~2 us for the fabric part; the 4-card path is written but untested).
//
// Contract
//   compile-time at CT0: [N (cards on the 1 x N line), NP (packets per row), PB (bytes per packet), NCONS (consumer
//                         cores to release)] + TensorAccessorArgs(rb) + TensorAccessorArgs(ep)
//   runtime at RT0:      [rb addr, ep addr, global semaphore addr, me (this card's coordinate), staging L1 addr,
//                         has_fwd, fwd fabric args..., has_bwd, bwd fabric args...]
//   staging: this card's partial row (NP * PB bytes) already in L1 at `staging` when the phase starts.
//   rb: persistent ROW_MAJOR receive buffer, 2 * N * NP pages of PB bytes; page (parity * N + sender) * NP + p.
//   ep: persistent epoch counter (one 64-byte page), read and advanced by this phase.
//   After the phase: every peer row of this epoch is in rb slot (epoch & 1, sender), and the first NCONS cores of the
//   program header's NOC list got +1 on SEM_XCH; they read their tiles from rb and fold them into the next phase.
//   The global semaphore counts arrivals and is never reset (monotonic), so a peer one exchange ahead is safe.
//   1 card (N == 1): only the release.
#pragma once
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/operations/ccl/common/kernels/moe_utils.hpp"

constexpr uint32_t SEM_XCH = 13;   // 4-12: BS_SLOTSYNC slot counters

// returns the epoch this exchange used (consumers need its parity: pass it on, e.g. in a word next to SEM_XCH)
template <uint32_t CT0, uint32_t RT0>
inline uint32_t xch_phase(uint32_t hdr_l1, uint32_t epoch_l1) {
    constexpr uint32_t N = get_compile_time_arg_val(CT0 + 0);
    constexpr uint32_t NP = get_compile_time_arg_val(CT0 + 1);
    constexpr uint32_t PB = get_compile_time_arg_val(CT0 + 2);
    constexpr uint32_t NCONS = get_compile_time_arg_val(CT0 + 3);
    constexpr auto r_a = TensorAccessorArgs<CT0 + 4>();
    constexpr auto e_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    const auto rb = TensorAccessor(r_a, get_arg_val<uint32_t>(RT0 + 0), PB);
    const auto ep = TensorAccessor(e_a, get_arg_val<uint32_t>(RT0 + 1), 64);
    const uint32_t gsem = get_arg_val<uint32_t>(RT0 + 2);
    const uint32_t me = get_arg_val<uint32_t>(RT0 + 3);
    const uint32_t staging = get_arg_val<uint32_t>(RT0 + 4);
    noc_async_read(ep.get_noc_addr(0), epoch_l1, 64);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* ev = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(epoch_l1);
    const uint32_t epoch = ev[0];
    if constexpr (N > 1) {
        size_t ai = RT0 + 5;
        auto fc = FabricConnectionManager::build_from_args<
            FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(ai);
        auto* ph = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_l1);
        auto* sh = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr_l1 + 128);
        fc.open_finish();
        const uint32_t slot = epoch & 1;
        for (uint32_t d = 0; d < N; d++) {
            if (d == me) {
                continue;
            }
            auto& conn = d > me ? fc.get_forward_connection() : fc.get_backward_connection();
            const uint8_t hops = d > me ? d - me : me - d;
            fabric_set_unicast_route<false>((tt::tt_fabric::LowLatencyPacketHeader*)ph, hops);
            fabric_set_unicast_route<false>((tt::tt_fabric::LowLatencyPacketHeader*)sh, hops);
            sh->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{get_noc_addr(gsem), 1});
            for (uint32_t p = 0; p < NP; p++) {
                tt::tt_fabric::linear::to_noc_unicast_write(PB, ph, (slot * N + me) * NP + p, rb);
                perform_payload_send<true, true>(conn, staging + p * PB, PB, ph);
            }
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address((uint32_t)sh, sizeof(PACKET_HEADER_TYPE));
        }
        fc.close();
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem);
        while ((int32_t)(*s - (epoch + 1) * (N - 1)) < 0) {
        }
    }
    ev[0] = epoch + 1;
    noc_async_write(epoch_l1, ep.get_noc_addr(0), 64);
    // release the consumers (header NOC list starts at runtime index 3: pairs of x, y)
    for (uint32_t q = 0; q < NCONS; q++) {
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(3 + 2 * q), get_arg_val<uint32_t>(4 + 2 * q), get_semaphore(SEM_XCH)), 1);
    }
    noc_async_write_barrier();
    return epoch;
}
