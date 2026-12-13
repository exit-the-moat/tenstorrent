// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// gdnq5_reader.cpp (v5): compact per-core conv_pk (rows 0..11) + compact wpk5_rm (rows 0..11) + local NOC unpack!
//   - Phase A1: ONLY conv_pk + wpk5_rm + L1 x (uncontended -> ~1.15 us!)
//   - Phase A2: zero cb_y[4..9] (6 tiles -> ~0.42 us, overlaps conv!)
//   - Phase A3: wait cb_ypk -> local L1 NOC unpack 10 active rows -> cb_y[0..9]
//   - Phase B: read z (L1) + onw (DRAM) + update conv_pk (3 x 1024B DRAM writes) — 100% hidden behind delta rule!

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0, cb_q = 1, cb_w = 2, cb_z = 3, cb_onw = 9, cb_r2 = 12, cb_ypk = 15, cb_y = 19;

void kernel_main() {
    constexpr uint32_t NK = get_compile_time_arg_val(0);
    constexpr uint32_t NV = get_compile_time_arg_val(1);
    constexpr uint32_t ZT0 = get_compile_time_arg_val(2);
    constexpr uint32_t CS = get_compile_time_arg_val(3);
    constexpr uint32_t NC = 4 / CS;
    constexpr uint32_t RF = NV / NK;
    constexpr uint32_t NY = 8 + NC;
    constexpr uint32_t KT0 = 4 * NK, VT0 = 8 * NK;

    constexpr auto xa = TensorAccessorArgs<4>();
    constexpr auto cpa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto wpa = TensorAccessorArgs<cpa.next_compile_time_args_offset()>();
    constexpr auto onwa = TensorAccessorArgs<wpa.next_compile_time_args_offset()>();

    uint32_t i = 0;
    const uint32_t core_id = get_arg_val<uint32_t>(i++);
    const uint32_t hv = get_arg_val<uint32_t>(i++);
    const uint32_t ci = get_arg_val<uint32_t>(i++);
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t cp_addr = get_arg_val<uint32_t>(i++);
    const uint32_t wp_addr = get_arg_val<uint32_t>(i++);
    const uint32_t onw_addr = get_arg_val<uint32_t>(i++);

    const uint32_t hk = hv / RF;
    const uint32_t c0 = ci * NC;

    constexpr uint32_t tb = 2048;
    const auto xq = TensorAccessor(xa, x_addr, tb);
    const auto cp = TensorAccessor(cpa, cp_addr, 3072);   // 3 x 1024B per core (Faces 0 & 1 of st1, st2, st3)
    const auto wp = TensorAccessor(wpa, wp_addr, 4096);   // 4 x 1024B per head (Faces 0 & 1 of 4 taps)
    const auto onw = TensorAccessor(onwa, onw_addr, tb);

    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
#ifdef GDNQ_TS
    CircularBuffer cts(27);
    cts.reserve_back(1);
    volatile tt_l1_ptr uint32_t* tsp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cts.get_write_ptr());
#define RTS(k) tsp[k] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)
    RTS(0);
    cts.push_back(1);
#else
#define RTS(k)
#endif

    // ---- Phase A1: ONLY conv_pk + wpk5_rm + L1 x (ZERO contention from onw/rec -> ~1.15 us!)
    CircularBuffer cx(cb_x), cq(cb_q), cw(cb_w), cr2(cb_r2);
    cx.reserve_back(1);
    cq.reserve_back(3);
    cw.reserve_back(4);
    cr2.reserve_back(1);
    const uint32_t px = cx.get_write_ptr(), pq = cq.get_write_ptr(), pw = cw.get_write_ptr();

    for (uint32_t m = 0; m < 3; m++) {
        noc_async_read(cp.get_noc_addr(core_id, m * 1024), pq + m * tb, 1024);
    }
    for (uint32_t t = 0; t < 4; t++) {
        noc_async_read(wp.get_noc_addr(hv, t * 1024), pw + t * tb, 1024);
    }
    for (uint32_t t = 0; t < 4; t++) {
        const uint32_t cq_page = 4 * hk + t;
        const uint32_t ck_page = KT0 + 4 * hk + t;
        for (uint32_t f = 0; f < 2; f++) {
            const uint32_t off = f * 512;
            noc_async_read(xq.get_noc_addr(cq_page, off), px + off + t * 32, 32);
            noc_async_read(xq.get_noc_addr(ck_page, off), px + off + (4 + t) * 32, 32);
        }
    }
    for (uint32_t j = 0; j < NC; j++) {
        const uint32_t cv_page = VT0 + 4 * hv + c0 + j;
        for (uint32_t f = 0; f < 2; f++) {
            const uint32_t off = f * 512;
            noc_async_read(xq.get_noc_addr(cv_page, off), px + off + (8 + c0 + j) * 32, 32);
        }
    }
    noc_async_read_barrier();
    RTS(1);

    // Release Compute (conv) AND Writer (staggered rec DRAM read)!
    cx.push_back(1);
    cq.push_back(3);
    cw.push_back(4);
    cr2.push_back(1);
    RTS(2);

    // ---- Phase A2 (overlaps with Compute's conv + gates!): Zero cb_y[4..9] (6 tiles: k + v)
    CircularBuffer cy(cb_y), cypk(cb_ypk);
    cy.reserve_back(NY);
    const uint32_t py = cy.get_write_ptr();
    const uint32_t py4 = py + 4 * tb;
    for (uint32_t z = 0; z < tb; z += 512) {
        noc_async_read(zeros, py4 + z, 512);
    }
    noc_async_read_barrier();
    noc_async_read(get_noc_addr(py4), py4 + 1 * tb, 1 * tb);
    noc_async_read_barrier();
    noc_async_read(get_noc_addr(py4), py4 + 2 * tb, 2 * tb);
    noc_async_read_barrier();
    noc_async_read(get_noc_addr(py4), py4 + 4 * tb, 2 * tb);
    noc_async_read_barrier();
    RTS(3);

    // ---- Phase A3: Wait for cb_ypk and unpack 10 active rows -> cb_y[0..9] row 0 via fast local L1 NOC reads!
    cypk.wait_front(1);
    const uint32_t pypk = cypk.get_read_ptr();
    for (uint32_t k = 0; k < 8; k++) {
        const uint32_t dst_base = py + k * tb;
        noc_async_read(get_noc_addr(pypk + k * 32), dst_base, 32);
        noc_async_read(get_noc_addr(pypk + 512 + k * 32), dst_base + 512, 32);
    }
    for (uint32_t j = 0; j < NC; j++) {
        const uint32_t row = 8 + c0 + j;
        const uint32_t dst_base = py + (8 + j) * tb;
        noc_async_read(get_noc_addr(pypk + row * 32), dst_base, 32);
        noc_async_read(get_noc_addr(pypk + 512 + row * 32), dst_base + 512, 32);
    }
    noc_async_read_barrier();
    cy.push_back(NY);
    cypk.pop_front(1);
    RTS(4);

    // ---- Phase B (100% hidden behind Compute's delta rule!): read z (L1) + onw (DRAM) + update conv_pk (DRAM)
    CircularBuffer cz(cb_z), conw(cb_onw);
    cz.reserve_back(NC);
    conw.reserve_back(NC);
    const uint32_t pz = cz.get_write_ptr(), ponw = conw.get_write_ptr();
    for (uint32_t k = 0; k < NC; k++) {
        const uint32_t pt = pz + k * tb;
        const uint32_t po = ponw + k * tb;
        for (uint32_t f = 0; f < 2; f++) {
            noc_async_read(xq.get_noc_addr(ZT0 + 4 * hv + c0 + k, f * 512), pt + f * 512, 32);
            noc_async_read(onw.get_noc_addr(c0 + k, f * 512), po + f * 512, 64);
        }
    }
    noc_async_write(pq + 1 * tb, cp.get_noc_addr(core_id, 0), 1024);
    noc_async_write(pq + 2 * tb, cp.get_noc_addr(core_id, 1024), 1024);
    noc_async_write(px, cp.get_noc_addr(core_id, 2048), 1024);
    noc_async_read_barrier();
    cz.push_back(NC);
    conw.push_back(NC);
    noc_async_write_barrier();
    RTS(5);
}
