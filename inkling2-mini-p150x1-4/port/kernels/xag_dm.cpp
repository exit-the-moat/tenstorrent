// SPDX-License-Identifier: Apache-2.0
// ink2 xag: all-gather of one decode row between 2 cards as ONE program with an in-kernel fabric exchange
// (replaces ttnn.all_gather in the agcf TP reduce). One core, writer RISC.
//   x   : [1,1,1,H] bf16 TILE (row 0 of each of HT tiles is data)       out : [1,2,1,H] bf16 TILE (slot s = card s)
//   rb  : ROW_MAJOR receive buffer, 2 slots x NP pages of PB bytes (slot = epoch parity), same address on both cards
//   ep  : ROW_MAJOR uint32 epoch counter (one 64-byte page), persistent; sem: global semaphore, counts arrivals
// Steps: row 0 of x into L1 (HT x 2 pieces of 32 B, each at a 64-byte aligned slot: 128 B per tile; NP x PB = HT x 128), write it to out slot ME and send it into the peer's rb slot
// (epoch & 1) + a fabric atomic inc of the peer's sem; wait until own sem > epoch; scatter the peer row into out
// slot 1-ME; epoch += 1. The semaphore is never reset (monotonic counts), so a peer one exchange ahead is safe.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/operations/ccl/common/kernels/moe_utils.hpp"

void kernel_main() {
    constexpr uint32_t HT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr uint32_t PB = get_compile_time_arg_val(2);
    constexpr auto x_a = TensorAccessorArgs<3>();
    constexpr auto o_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto r_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto e_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
    const auto oo = TensorAccessor(o_a, get_arg_val<uint32_t>(1), 2048);
    const auto rb = TensorAccessor(r_a, get_arg_val<uint32_t>(2), PB);
    const auto ep = TensorAccessor(e_a, get_arg_val<uint32_t>(3), 64);
    const uint32_t sem_addr = get_arg_val<uint32_t>(4);
    const uint32_t me = get_arg_val<uint32_t>(5);
    const uint32_t buf = get_write_ptr(0), hdr = get_write_ptr(1), eb = get_write_ptr(2);
    noc_async_read(ep.get_noc_addr(0), eb, 64);
    for (uint32_t t = 0; t < HT; t++) {
        noc_async_read(xx.get_noc_addr(t, 0), buf + t * 128, 32);
        noc_async_read(xx.get_noc_addr(t, 512), buf + t * 128 + 64, 32);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* ev = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eb);
    const uint32_t epoch = ev[0];
    const uint32_t slot = epoch & 1;
    // own row -> out slot me
    for (uint32_t t = 0; t < HT; t++) {
        noc_async_write(buf + t * 128, oo.get_noc_addr(me * HT + t, 0), 32);
        noc_async_write(buf + t * 128 + 64, oo.get_noc_addr(me * HT + t, 512), 32);
    }
    size_t ai = 6;
    auto fc = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(ai);
    auto* ph = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr);
    auto* sh = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr + 128);
    fabric_set_unicast_route<false>((tt::tt_fabric::LowLatencyPacketHeader*)ph, 1);
    fabric_set_unicast_route<false>((tt::tt_fabric::LowLatencyPacketHeader*)sh, 1);
    sh->to_noc_unicast_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncCommandHeader{get_noc_addr(sem_addr), 1});
    fc.open_finish();
    auto& conn = fc.get_forward_connection();
    for (uint32_t p = 0; p < NP; p++) {
        tt::tt_fabric::linear::to_noc_unicast_write(PB, ph, slot * NP + p, rb);
        perform_payload_send<true, true>(conn, buf + p * PB, PB, ph);
    }
    conn.wait_for_empty_write_slot();
    conn.send_payload_flush_blocking_from_address((uint32_t)sh, sizeof(PACKET_HEADER_TYPE));
    fc.close();
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
    while ((int32_t)(*s - epoch) <= 0) {
    }
    for (uint32_t p = 0; p < NP; p++) {
        noc_async_read(rb.get_noc_addr(slot * NP + p), buf + p * PB, PB);
    }
    noc_async_read_barrier();
    const uint32_t peer = 1 - me;
    for (uint32_t t = 0; t < HT; t++) {
        noc_async_write(buf + t * 128, oo.get_noc_addr(peer * HT + t, 0), 32);
        noc_async_write(buf + t * 128 + 64, oo.get_noc_addr(peer * HT + t, 512), 32);
    }
    ev[0] = epoch + 1;
    noc_async_write(eb, ep.get_noc_addr(0), 64);
    noc_async_write_barrier();
}
