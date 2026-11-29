// SPDX-License-Identifier: Apache-2.0
// ink2 xagn: N-card (1 x N line) all-gather, generalised from xag2: core 0 unicasts the row to every peer over the
// forward (higher coordinate) / backward connection with the hop count, into receive slot (parity, sender); the global
// semaphore counts arrivals: wait until it reaches (epoch + 1) * (N - 1).
// (xag2 text follows) 2-card all-gather of one decode row, one program, NC cores (writer RISC each), in-kernel fabric exchange
// from core 0. Core i owns tiles i*TPC .. i*TPC+TPC-1 of the HT-tile row:
//   1. reads row 0 of its tiles (2 x 32 B per tile, staged at 64-byte aligned slots: 128 B per tile), writes them to
//      out slot ME, and NOC-writes its 128*TPC bytes into core 0's send buffer at offset i*128*TPC; bumps core 0's
//      program semaphore 0.
//   2. core 0 waits for NC-1 bumps, sends the whole row (NP packets of PB bytes) into the peer's receive buffer slot
//      (epoch & 1) + a fabric atomic inc of the peer's global semaphore (counts arrivals, never reset), waits until its
//      own global semaphore > epoch, writes epoch+1, then bumps every core's program semaphore 1.
//   3. every core reads its part of the receive slot and scatters it into out slot 1-ME.
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/operations/ccl/common/kernels/moe_utils.hpp"

void kernel_main() {
    constexpr uint32_t HT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr uint32_t PB = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);
    constexpr uint32_t N = get_compile_time_arg_val(4);
    constexpr uint32_t TPC = HT / NC;
#ifndef XAG_M
#define XAG_M 1
#endif
    // ink2: M rows per tile (row bytes per face); above 16 rows the rows also fill faces 2 / 3: the whole tile (two
    // contiguous 1 KB halves = faces 0+1 and 2+3)
    constexpr bool FULL = XAG_M > 16;
    constexpr uint32_t XM = XAG_M, RB_ = FULL ? 1024 : 32 * XAG_M;
    constexpr uint32_t CH = FULL ? 1024 : (RB_ + 63) / 64 * 64, SLOT = 2 * CH;   // M = 1: 64 / 128 (the old layout)
    constexpr uint32_t F1 = FULL ? 1024 : 512;
    constexpr uint32_t PART = TPC * SLOT;
    constexpr auto x_a = TensorAccessorArgs<5>();
    constexpr auto o_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto r_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto e_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
    const auto oo = TensorAccessor(o_a, get_arg_val<uint32_t>(1), 2048);
    const auto rb = TensorAccessor(r_a, get_arg_val<uint32_t>(2), PB);
    const auto ep = TensorAccessor(e_a, get_arg_val<uint32_t>(3), 64);
    const uint32_t gsem = get_arg_val<uint32_t>(4);
    const uint32_t me = get_arg_val<uint32_t>(5);
    const uint32_t ci = get_arg_val<uint32_t>(6);
    const uint32_t c0x = get_arg_val<uint32_t>(7), c0y = get_arg_val<uint32_t>(8);
    const uint32_t buf = get_write_ptr(0), hdr = get_write_ptr(1), eb = get_write_ptr(2);
    const uint32_t mine = buf + ci * PART;     // own part at the same offset as in core 0's buffer
    const uint32_t t0 = ci * TPC;
    if (ci == 0) {
        noc_async_read(ep.get_noc_addr(0), eb, 64);
    }
    for (uint32_t k = 0; k < TPC; k++) {
        noc_async_read(xx.get_noc_addr(t0 + k, 0), mine + k * SLOT, RB_);
        noc_async_read(xx.get_noc_addr(t0 + k, F1), mine + k * SLOT + CH, RB_);
    }
    noc_async_read_barrier();
    for (uint32_t k = 0; k < TPC; k++) {
        noc_async_write(mine + k * SLOT, oo.get_noc_addr(me * HT + t0 + k, 0), RB_);
        noc_async_write(mine + k * SLOT + CH, oo.get_noc_addr(me * HT + t0 + k, F1), RB_);
    }
    const uint32_t sem_arr = get_semaphore(0), sem_go = get_semaphore(1);
    uint32_t epoch = 0;
    if (ci != 0) {
        noc_async_write(mine, get_noc_addr(c0x, c0y, mine), PART);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c0x, c0y, sem_arr), 1);
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go), 1);
        // epoch: core 0 put it into our go-semaphore neighbour word? simpler: read the counter core 0 already advanced
        noc_async_read(get_noc_addr(c0x, c0y, eb), eb, 64);
        noc_async_read_barrier();
        epoch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eb)[0] - 1;
    } else {
        volatile tt_l1_ptr uint32_t* ev = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(eb);
        epoch = ev[0];
        if constexpr (NC > 1) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), NC - 1);
        }
        size_t ai = 11 + 2 * NC + 2 * get_arg_val<uint32_t>(10 + 2 * NC);   // ink2: after the signal block
        auto fc = FabricConnectionManager::build_from_args<
            FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(ai);
        auto* ph = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr);
        auto* sh = reinterpret_cast<volatile PACKET_HEADER_TYPE*>(hdr + 128);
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
                perform_payload_send<true, true>(conn, buf + p * PB, PB, ph);
            }
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address((uint32_t)sh, sizeof(PACKET_HEADER_TYPE));
        }
        fc.close();
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gsem);
        while ((int32_t)(*s - (epoch + 1) * (N - 1)) < 0) {
        }
        ev[0] = epoch + 1;
        noc_async_write(eb, ep.get_noc_addr(0), 64);
        for (uint32_t q = 1; q < NC; q++) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(9 + 2 * q), get_arg_val<uint32_t>(10 + 2 * q), sem_go), 1);
        }
#ifdef XAG_NOSCAT
        {   // ink2 INK_XC_RB: release the consumers now, increment = 1 + receive slot parity; no scatter below
            noc_async_write_barrier();   // the epoch page
            const uint32_t ssem = get_arg_val<uint32_t>(9 + 2 * NC), sn = get_arg_val<uint32_t>(10 + 2 * NC);
            for (uint32_t q = 0; q < sn; q++) {
                noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(11 + 2 * NC + 2 * q), get_arg_val<uint32_t>(12 + 2 * NC + 2 * q),
                                               get_semaphore(ssem)), 1 + (epoch & 1));
            }
            noc_async_atomic_barrier();
        }
#endif
    }
#ifdef XAG_NOSCAT
    noc_async_write_barrier();
    return;
#endif
    // own part of every peer row: receive slot (parity, d) bytes [ci*PART, ci*PART + PART)
    const uint32_t slot = epoch & 1;
    const uint32_t off = ci * PART;
    for (uint32_t d = 0; d < N; d++) {
        if (d == me) {
            continue;
        }
        uint32_t done = 0;
        while (done < PART) {
            const uint32_t g = off + done, p = g / PB, o = g % PB;
            const uint32_t n = (PB - o) < (PART - done) ? (PB - o) : (PART - done);
            noc_async_read(rb.get_noc_addr((slot * N + d) * NP + p, o), mine + done, n);
            done += n;
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < TPC; k++) {
            noc_async_write(mine + k * SLOT, oo.get_noc_addr(d * HT + t0 + k, 0), RB_);
            noc_async_write(mine + k * SLOT + CH, oo.get_noc_addr(d * HT + t0 + k, F1), RB_);
        }
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
    {   // ink2 INK_FUSE_XC: bump the co-scheduled consumer cores (args 9+2NC = semaphore id, 10+2NC = count, x/y pairs)
        const uint32_t ssem = get_arg_val<uint32_t>(9 + 2 * NC), sn = get_arg_val<uint32_t>(10 + 2 * NC);
        for (uint32_t q = 0; q < sn; q++) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(11 + 2 * NC + 2 * q), get_arg_val<uint32_t>(12 + 2 * NC + 2 * q),
                                           get_semaphore(ssem)), 1);
        }
        noc_async_atomic_barrier();
    }
}
