#pragma once
// Auto-wrapped 100% exact B=1 gdnq5 stage header (from gdn_fast/kernels/gdnq5_{reader,writer,compute}.cpp)
// Preserves all SFPU/LLK/NoC math verbatim; isolated in namespace stage_gdnq5.

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#elif defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#elif defined(COMPILE_FOR_TRISC)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"
#endif

namespace stage_gdnq5 {

#ifndef G5_R_CTA_BASE
#define G5_R_CTA_BASE 0
#endif
#ifndef G5_W_CTA_BASE
#define G5_W_CTA_BASE 0
#endif
#ifndef G5_C_CTA_BASE
#define G5_C_CTA_BASE 0
#endif

#if defined(COMPILE_FOR_NCRISC)
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// gdnq5_reader.cpp (v5): compact per-core conv_pk (rows 0..11) + compact wpk5_rm (rows 0..11) + local NOC unpack!
//   - Phase A1: ONLY conv_pk + wpk5_rm + L1 x (uncontended -> ~1.15 us!)
//   - Phase A2: zero cb_y[4..9] (6 tiles -> ~0.42 us, overlaps conv!)
//   - Phase A3: wait cb_ypk -> local L1 NOC unpack 10 active rows -> cb_y[0..9]
//   - Phase B: read z (L1) + onw (DRAM) + update conv_pk (3 x 1024B DRAM writes) — 100% hidden behind delta rule!


constexpr uint32_t cb_x = 0, cb_q = 1, cb_w = 2, cb_z = 3, cb_onw = 9, cb_r2 = 12, cb_ypk = 15, cb_y = 19;

FORCE_INLINE void run_ncrisc(uint32_t rta_base) {
    constexpr uint32_t NK = get_compile_time_arg_val(G5_R_CTA_BASE + (0));
    constexpr uint32_t NV = get_compile_time_arg_val(G5_R_CTA_BASE + (1));
    constexpr uint32_t ZT0 = get_compile_time_arg_val(G5_R_CTA_BASE + (2));
    constexpr uint32_t CS = get_compile_time_arg_val(G5_R_CTA_BASE + (3));
    constexpr uint32_t NC = 4 / CS;
    constexpr uint32_t RF = NV / NK;
    constexpr uint32_t NY = 8 + NC;
    constexpr uint32_t KT0 = 4 * NK, VT0 = 8 * NK;

    constexpr auto xa = TensorAccessorArgs<G5_R_CTA_BASE + 4>();
    constexpr auto cpa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto wpa = TensorAccessorArgs<cpa.next_compile_time_args_offset()>();
    constexpr auto onwa = TensorAccessorArgs<wpa.next_compile_time_args_offset()>();

    uint32_t i = 0;
    const uint32_t core_id = get_arg_val<uint32_t>(rta_base + (i++));
    const uint32_t hv = get_arg_val<uint32_t>(rta_base + (i++));
    const uint32_t ci = get_arg_val<uint32_t>(rta_base + (i++));
    const uint32_t x_addr = get_arg_val<uint32_t>(rta_base + (i++));
    const uint32_t cp_addr = get_arg_val<uint32_t>(rta_base + (i++));
    const uint32_t wp_addr = get_arg_val<uint32_t>(rta_base + (i++));
    const uint32_t onw_addr = get_arg_val<uint32_t>(rta_base + (i++));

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
#elif defined(COMPILE_FOR_BRISC)
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// gdnq5_writer.cpp: optimized single-token (B=1, CS=2, NC=2, STF32=0) GDN decode writer.
// Key improvements over gdnq4_writer.cpp:
//   - dt_bias and A_neg scalars passed as packed uint32 runtime arg (zero DRAM reads for dtb/aneg!).
//   - Fills only row 0 (face 0 + face 1, 32 bf16s) of cb_a/cb_b/cb_dtb/cb_aneg on RISC-V (zero NOC doubling barriers!).
//   - Immediately prefetches recurrent state rec (8 bf16 tiles) directly into cb_smm on NOC1 in parallel with Reader Phase A!
//     (No cb_sdst copy since STF32=0!)
//   - Peer o exchange sends only row 0 (2 tiles x 2 faces x 64B = 256B instead of 8192B!).
//   - Streams updated state S' to DRAM in 2 pipelined halves (4 + 4 tiles) overlapping with S' half 2 & rms_norm+out!
//   - Supports BOTH interleaved L1 output (OUT_SHARDED=0) AND direct L1 WIDTH_SHARDED opds.amc output (OUT_SHARDED=1)!


constexpr uint32_t cb_a = 4, cb_b = 5, cb_dtb = 6, cb_aneg = 7, cb_scr = 10, cb_r2 = 12, cb_smm = 13, cb_out = 16,
                   cb_state = 17, cb_o = 28, cb_osig = 32, cb_orecv = 33;

inline void fill_row01_bf16(uint32_t base_addr, uint32_t word32) {
    volatile tt_l1_ptr uint32_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_addr);
    volatile tt_l1_ptr uint32_t* f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_addr + 512);
    for (uint32_t w = 0; w < 16; w++) {
        f0[w] = word32;
        f1[w] = word32;
    }
}

FORCE_INLINE void run_brisc(uint32_t rta_base) {
    constexpr uint32_t NV = get_compile_time_arg_val(G5_W_CTA_BASE + (0));
    constexpr uint32_t CS = get_compile_time_arg_val(G5_W_CTA_BASE + (1));
    constexpr uint32_t SEMO = get_compile_time_arg_val(G5_W_CTA_BASE + (2));
    constexpr uint32_t ACOL = get_compile_time_arg_val(G5_W_CTA_BASE + (3));
    constexpr uint32_t BCOL = get_compile_time_arg_val(G5_W_CTA_BASE + (4));
    constexpr uint32_t OUT_SHARDED = get_compile_time_arg_val(G5_W_CTA_BASE + (5));
    constexpr uint32_t NC = 4 / CS;

    constexpr auto reca = TensorAccessorArgs<G5_W_CTA_BASE + 6>();
    constexpr auto outa = TensorAccessorArgs<reca.next_compile_time_args_offset()>();
    constexpr auto xa = TensorAccessorArgs<outa.next_compile_time_args_offset()>();

    uint32_t i = 0;
    const uint32_t hv = get_arg_val<uint32_t>(rta_base + (i++));
    const uint32_t ci = get_arg_val<uint32_t>(rta_base + (i++));
    const uint32_t rec_addr = get_arg_val<uint32_t>(rta_base + (i++));
    const uint32_t out_addr = get_arg_val<uint32_t>(rta_base + (i++));
    const uint32_t x_addr = get_arg_val<uint32_t>(rta_base + (i++));
    const uint32_t dtb_aneg = get_arg_val<uint32_t>(rta_base + (i++));  // low 16 = dt_bias bf16, high 16 = A_neg bf16
    uint32_t peer[2 * (CS > 1 ? CS - 1 : 1)];
    for (uint32_t k = 0; k < 2 * (CS - 1); k++) {
        peer[k] = get_arg_val<uint32_t>(rta_base + (i++));
    }
    const uint32_t sh_x = OUT_SHARDED ? get_arg_val<uint32_t>(rta_base + (i++)) : 0;
    const uint32_t sh_y = OUT_SHARDED ? get_arg_val<uint32_t>(rta_base + (i++)) : 0;
    const uint32_t sh_t0 = OUT_SHARDED ? get_arg_val<uint32_t>(rta_base + (i++)) : 0;

    const uint32_t c0 = ci * NC;
    constexpr uint32_t tb = 2048, to = 4096;
    const auto rec = TensorAccessor(reca, rec_addr, tb);
    const auto xq = TensorAccessor(xa, x_addr, tb);

    CircularBuffer cst(cb_state), cout(cb_out), co(cb_o), cos(cb_osig), cor(cb_orecv);
#ifdef GDNQ_TS
    CircularBuffer cts(27);
    cts.wait_front(1);
    volatile tt_l1_ptr uint32_t* tsp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cts.get_read_ptr());
#define WTS(k) tsp[k] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)
    WTS(48);
#else
#define WTS(k)
#endif

    // ---- Step 1: Gate inputs (a, b from L1 qkvzab; dt_bias, A_neg from RTA) + immediate state prefetch!
    CircularBuffer cdt(cb_dtb), can(cb_aneg), scr(cb_scr), cav(cb_a), cbv(cb_b), csm(cb_smm);
    cdt.reserve_back(1);
    can.reserve_back(1);
    scr.reserve_back(1);
    cav.reserve_back(1);
    cbv.reserve_back(1);
    const uint32_t ps = scr.get_write_ptr();
    const uint32_t ca = ACOL + hv, cbb = BCOL + hv;
    noc_async_read(xq.get_noc_addr(ca / 32, ((ca % 32) / 16) * 512), ps, 32);
    noc_async_read(xq.get_noc_addr(cbb / 32, ((cbb % 32) / 16) * 512), ps + 64, 32);
    // Fill dt_bias and A_neg row 0 while a/b reads are in flight
    const uint32_t dtb16 = dtb_aneg & 0xFFFFu;
    const uint32_t aneg16 = dtb_aneg >> 16;
    fill_row01_bf16(cdt.get_write_ptr(), dtb16 | (dtb16 << 16));
    fill_row01_bf16(can.get_write_ptr(), aneg16 | (aneg16 << 16));
    noc_async_read_barrier();

    volatile tt_l1_ptr uint16_t* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps);
    const uint32_t va = row[ca % 16], vb = row[32 + cbb % 16];
    fill_row01_bf16(cav.get_write_ptr(), va | (va << 16));
    fill_row01_bf16(cbv.get_write_ptr(), vb | (vb << 16));
    cdt.push_back(1);
    can.push_back(1);
    cav.push_back(1);
    cbv.push_back(1);

    // ---- Step 2: Issue zero writes for inactive output rows (L1, no DRAM contention!) while waiting for Reader Phase A1!
    auto out_addr_fn = [&](uint32_t k, uint32_t off) -> uint64_t {
        if constexpr (OUT_SHARDED) {
            return get_noc_addr(sh_x, sh_y, out_addr + (sh_t0 + k) * tb + off);
        } else {
            const auto out = TensorAccessor(outa, out_addr, tb);
            return out.get_noc_addr(4 * hv + c0 + k, off);
        }
    };
    for (uint32_t k = 0; k < NC; k++) {
        noc_async_write(MEM_ZEROS_BASE, out_addr_fn(k, 32), 480);
        noc_async_write(MEM_ZEROS_BASE, out_addr_fn(k, 544), 480);
        noc_async_write(MEM_ZEROS_BASE, out_addr_fn(k, 1024), 512);
        noc_async_write(MEM_ZEROS_BASE, out_addr_fn(k, 1536), 512);
    }

    // Stagger 1 MB rec DRAM read until Reader finishes Phase A1 (cb_r2) -> zero DRAM contention on critical path!
    CircularBuffer cr2(cb_r2);
    cr2.wait_front(1);
    cr2.pop_front(1);

    csm.reserve_back(4 * NC);
    const uint32_t pm = csm.get_write_ptr();
    for (uint32_t ki = 0; ki < 4; ki++) {
        for (uint32_t j = 0; j < NC; j++) {
            noc_async_read(rec.get_noc_addr(hv * 16 + ki * 4 + c0 + j), pm + (ki * NC + j) * tb, tb);
        }
    }
    noc_async_read_barrier();
    csm.push_back(4 * NC);
    WTS(47);

    // ---- Step 3: Peer exchange of o row 0 ONLY (2 tiles x 2 faces x 64B = 256B instead of 8192B!)
    volatile tt_l1_ptr uint32_t* semo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEMO));
    const uint32_t obase = co.get_write_ptr();
    if constexpr (CS > 1) {
        cos.wait_front(1);
        for (uint32_t k = 0; k < CS - 1; k++) {
            const uint32_t px_ = peer[2 * k], py_ = peer[2 * k + 1];
            for (uint32_t j = 0; j < NC; j++) {
                const uint32_t t_addr = obase + (c0 + j) * to;
                noc_async_write(t_addr, get_noc_addr(px_, py_, t_addr), 64);
                noc_async_write(t_addr + 1024, get_noc_addr(px_, py_, t_addr + 1024), 64);
            }
        }
        noc_async_write_barrier();
        for (uint32_t k = 0; k < CS - 1; k++) {
            noc_semaphore_inc(get_noc_addr(peer[2 * k], peer[2 * k + 1], get_semaphore(SEMO)), 1);
        }
        cos.pop_front(1);
        WTS(49);
        noc_semaphore_wait_min(semo, CS - 1);
        cor.reserve_back(1);
        cor.push_back(1);
        WTS(50);
    }

    // ---- Step 4: Pipelined S' DRAM write (2 halves of 2*NC = 4 tiles each!) overlapping with Compute!
    for (uint32_t half = 0; half < 2; half++) {
        cst.wait_front(2 * NC);
        const uint32_t ps_ = cst.get_read_ptr();
        for (uint32_t ki = 0; ki < 2; ki++) {
            for (uint32_t j = 0; j < NC; j++) {
                noc_async_write(ps_ + (ki * NC + j) * tb,
                                rec.get_noc_addr(hv * 16 + (half * 2 + ki) * 4 + c0 + j), tb);
            }
        }
        if (half == 0) {
            // Don't pop yet until write barrier? Wait: cb_state has 8 tiles total (4 + 4), so half 1 uses tiles 4..7!
            // No barrier needed between half 0 and half 1!
            cst.pop_front(2 * NC);
        } else {
            // Wait for cout BEFORE barrier so out writes issue immediately alongside rec writes!
            cout.wait_front(NC);
            WTS(51);
            const uint32_t po = cout.get_read_ptr();
            for (uint32_t k = 0; k < NC; k++) {
                noc_async_write(po + k * tb, out_addr_fn(k, 0), 32);
                noc_async_write(po + k * tb + 512, out_addr_fn(k, 512), 32);
            }
            noc_async_write_barrier();
            cst.pop_front(2 * NC);
            cout.pop_front(NC);
            WTS(52);
        }
    }
#ifdef GDNQ_TS
    WTS(63);
    {
        constexpr auto tsa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
        const auto tsd = TensorAccessor(tsa, get_arg_val<uint32_t>(rta_base + (i)), 2048);
        noc_async_write(cts.get_read_ptr(), tsd.get_noc_addr(get_arg_val<uint32_t>(rta_base + (i + 1))), 2048);
        noc_async_write_barrier();
    }
#endif
}
#elif defined(COMPILE_FOR_TRISC)
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// gdnq5_compute.cpp (v2): optimized single-token (B=1, CS=2, NC=2, STF32=0) GDN decode compute.
// Improvements over v1:
//   - Conv add_binary_tile x 3 + silu_tile run in VectorMode::R (Faces 0 & 1 only -> 2x faster conv SFPU!).
//   - Fuses q@q^T + k@k^T + BOTH scalar_rsqrt_s1 into ONE tile_regs_acquire() (eliminates cb_tmp & 3 acquires!).
//   - Fuses o@o^T + scalar_rsqrt_s1 into ONE tile_regs_acquire() (eliminates cb_tmp completely!).


namespace {

// bf16
constexpr uint32_t cb_x = 0, cb_q = 1, cb_w = 2, cb_z = 3, cb_a = 4, cb_b = 5, cb_dtb = 6, cb_aneg = 7, cb_onw = 9,
                   cb_smm = 13, cb_ypk = 15, cb_out = 16, cb_state = 17, cb_y = 19, cb_osig = 32, cb_orecv = 33;
// fp32
constexpr uint32_t cb_qs = 14, cb_qk = 18, cb_scal = 20, cb_qn = 21, cb_kn = 22, cb_kc = 23, cb_ks = 25, cb_u = 26,
                   cb_o = 28, cb_decay = 30, cb_beta = 31;

// VectorMode::R 6-iteration (Faces 0 & 1, rows 0..11 -> covers all 10 active rows q[0..3], k[4..7], v[8..11]!)
ALWI void add_bin_r6(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary,
                           (APPROX, ckernel::BinaryOp::ADD, 6, true, ckernel::DstRoundingMode::Default),
                           d0, d1, od, VectorMode::R)));
}
ALWI void silu_r6(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_silu, (true, 6), d, VectorMode::R));
}

// Fast row-0 (VectorMode::R, 2 iterations = faces 0 & 1, rows 0-3 ALL 16 cols!) and scalar (VectorMode::None, 1 iter = [0,0]) SFPU helpers.
ALWI void mul_bin_r2(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary_mul,
                           (APPROX, ckernel::BinaryOp::MUL, 2, true), d0, d1, od, VectorMode::R)));
}
ALWI void sub_bin_r2(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary,
                           (APPROX, ckernel::BinaryOp::SUB, 2, true, ckernel::DstRoundingMode::Default),
                           d0, d1, od, VectorMode::R)));
}
ALWI void sigmoid_r2(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_sigmoid, (false, true, 2), d, VectorMode::R));
}
ALWI void mul_unary_s1(uint32_t d, uint32_t p) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_binop_with_scalar, (APPROX, MUL_UNARY, 1, true), d, VectorMode::None, p));
}
ALWI void add_unary_s1(uint32_t d, uint32_t p) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_binop_with_scalar, (APPROX, ADD_UNARY, 1, true), d, VectorMode::None, p));
}
ALWI void rsqrt_s1(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_rsqrt, (APPROX, 1, true, true), d, VectorMode::None));
}
ALWI void softplus_s(uint32_t d, uint32_t b, uint32_t br, uint32_t th) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_softplus, (APPROX, true), d, VectorMode::None, b, br, th));
}
ALWI void exp_s1(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_exponential, (false, true, false, 1, true), d, VectorMode::None,
                         p_sfpu::kCONST_1_FP16B));
}
ALWI void mul_bin_s1(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary_mul,
                           (APPROX, ckernel::BinaryOp::MUL, 1, true), d0, d1, od, VectorMode::None)));
}

ALWI void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

void mm1(uint32_t a, uint32_t a_off, uint32_t b, uint32_t b_off, uint32_t o, uint32_t K, bool tr) {
    CircularBuffer co(o);
    co.reserve_back(1);
    reconfig_data_format<SrcOrder::Reverse>(a, b);
    pack_reconfig_data_format(o);
    matmul_init(a, b, tr ? 1 : 0);
    tile_regs_acquire();
    for (uint32_t ki = 0; ki < K; ki++) {
        matmul_tiles(a, b, a_off + ki, b_off + ki, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, o);
    tile_regs_release();
    co.push_back(1);
}

void bcast_scalar_mul4(uint32_t a, uint32_t a_off, uint32_t scal, uint32_t scal_idx, uint32_t o) {
    CircularBuffer co(o);
    co.reserve_back(4);
    reconfig_data_format(a, scal);
    pack_reconfig_data_format(o);
    mul_tiles_bcast_scalar_init_short(a, scal);
    tile_regs_acquire();
    mul_tiles_bcast_scalar(a, scal, a_off + 0, scal_idx, 0);
    mul_tiles_bcast_scalar(a, scal, a_off + 1, scal_idx, 1);
    mul_tiles_bcast_scalar(a, scal, a_off + 2, scal_idx, 2);
    mul_tiles_bcast_scalar(a, scal, a_off + 3, scal_idx, 3);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, o);
    pack_tile(1, o);
    pack_tile(2, o);
    pack_tile(3, o);
    tile_regs_release();
    co.push_back(4);
}

void transpose_block4(uint32_t in, uint32_t o) {
    CircularBuffer co(o);
    co.reserve_back(4);
    reconfig_data_format_srca(in);
    pack_reconfig_data_format(o);
    transpose_init(in);
    tile_regs_acquire();
    transpose_tile(in, 0, 0);
    transpose_tile(in, 1, 1);
    transpose_tile(in, 2, 2);
    transpose_tile(in, 3, 3);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, o);
    pack_tile(1, o);
    pack_tile(2, o);
    pack_tile(3, o);
    tile_regs_release();
    co.push_back(4);
}

}  // namespace

FORCE_INLINE void run_trisc(uint32_t rta_base) {
    constexpr uint32_t QSCALE = get_compile_time_arg_val(G5_C_CTA_BASE + (0));
    constexpr uint32_t L2_EPS = get_compile_time_arg_val(G5_C_CTA_BASE + (1));
    constexpr uint32_t ONE = get_compile_time_arg_val(G5_C_CTA_BASE + (2));
    constexpr uint32_t INV_V = get_compile_time_arg_val(G5_C_CTA_BASE + (3));
    constexpr uint32_t NORM_EPS = get_compile_time_arg_val(G5_C_CTA_BASE + (4));
    constexpr uint32_t SP_THRESHOLD = get_compile_time_arg_val(G5_C_CTA_BASE + (5));
    constexpr uint32_t CS = get_compile_time_arg_val(G5_C_CTA_BASE + (6));
    constexpr uint32_t NC = 4 / CS;
    static_assert(NC == 2, "gdnq5_compute expects CS=2, NC=2");
    constexpr uint32_t NY = 8 + NC;

    const uint32_t c0 = get_arg_val<uint32_t>(rta_base + (0));

    compute_kernel_hw_startup(cb_q, cb_w, cb_ypk);
    CircularBuffer x(cb_x), q(cb_q), w(cb_w), z(cb_z), a(cb_a), b(cb_b), dtb(cb_dtb), aneg(cb_aneg), onw(cb_onw),
        ypk(cb_ypk), out(cb_out), y(cb_y), smm(cb_smm), qs(cb_qs), st(cb_state), qk(cb_qk), scal(cb_scal), qn(cb_qn),
        kn(cb_kn), kc(cb_kc), ks(cb_ks), u(cb_u), o(cb_o), decay(cb_decay), beta(cb_beta), osig(cb_osig),
        orecv(cb_orecv);

#ifdef GDNQ_TS
    cb_wait_front(27, 1);
    const uint32_t tsa = get_tile_address(27, 0);
#define CTS(k) PACK((reinterpret_cast<volatile uint32_t*>(tsa)[k] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)))
    CTS(16);
#else
#define CTS(k)
#endif

    // ---- Step 1: Conv + SiLU FIRST (immediately at t=1.2us!) so Reader can unpack cb_ypk -> cb_y while we compute gates!
    w.wait_front(4);
    x.wait_front(1);
    q.wait_front(3);
    ypk.reserve_back(1);
    pack_reconfig_data_format(cb_ypk);
    reconfig_data_format(cb_q, cb_w);
    mul_tiles_init(cb_q, cb_w);
    tile_regs_acquire();
    mul_tiles(cb_q, cb_w, 0, 0, 1);
    mul_tiles(cb_q, cb_w, 1, 1, 2);
    mul_tiles(cb_q, cb_w, 2, 2, 3);
    mul_tiles(cb_x, cb_w, 0, 3, 0);
    add_binary_tile_init();
    add_bin_r6(0, 1, 0);
    add_bin_r6(0, 2, 0);
    add_bin_r6(0, 3, 0);
    silu_tile_init();
    silu_r6(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_ypk);
    tile_regs_release();
    ypk.push_back(1);
    x.pop_front(1);
    q.pop_front(3);
    w.pop_front(4);
    CTS(17);

    // ---- Step 2: Gates (decay [0,0] scalar via VectorMode::None, beta row 0 via VectorMode::R) OVERLAPS with Reader's unpack!
    dtb.wait_front(1);
    aneg.wait_front(1);
    a.wait_front(1);
    b.wait_front(1);
    decay.reserve_back(1);
    beta.reserve_back(1);
    reconfig_data_format(cb_a, cb_dtb);
    add_tiles_init(cb_a, cb_dtb);
    tile_regs_acquire();
    add_tiles(cb_a, cb_dtb, 0, 0, 0);
    softplus_tile_init();
    softplus_s(0, ONE, ONE, SP_THRESHOLD);
    copy_in(cb_aneg, 0, 2);
    mul_binary_tile_init();
    mul_bin_s1(0, 2, 0);
    exp_tile_init();
    exp_s1(0);
    copy_in(cb_b, 0, 1);
    sigmoid_tile_init();
    sigmoid_r2(1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_decay);
    pack_tile(0, cb_decay);
    pack_tile(1, cb_beta);
    tile_regs_release();
    decay.push_back(1);
    beta.push_back(1);
    a.pop_front(1);
    b.pop_front(1);
    dtb.pop_front(1);
    aneg.pop_front(1);
    CTS(20);

    // ---- Step 3: Wait for reader's RISC-V unpack (cb_y[0..9])
    y.wait_front(NY);
    CTS(18);

    // ---- Step 4: FUSED q & k L2 norms (dot + rsqrt for BOTH in ONE acquire, ZERO cb_tmp!) + k transpose!
    scal.reserve_back(2);
    reconfig_data_format<SrcOrder::Reverse>(cb_y, cb_y);
    pack_reconfig_data_format(cb_scal);
    matmul_init(cb_y, cb_y, 1);
    tile_regs_acquire();
    for (uint32_t ki = 0; ki < 4; ki++) {
        matmul_tiles(cb_y, cb_y, ki, ki, 0);
        matmul_tiles(cb_y, cb_y, 4 + ki, 4 + ki, 1);
    }
    binop_with_scalar_tile_init();
    add_unary_s1(0, L2_EPS);
    add_unary_s1(1, L2_EPS);
    rsqrt_tile_init();
    rsqrt_s1(0);
    rsqrt_s1(1);
    binop_with_scalar_tile_init();
    mul_unary_s1(0, QSCALE);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_scal);
    pack_tile(1, cb_scal);
    tile_regs_release();
    scal.push_back(2);

    scal.wait_front(2);
    bcast_scalar_mul4(cb_y, 0, cb_scal, 0, cb_qn);
    bcast_scalar_mul4(cb_y, 4, cb_scal, 1, cb_kn);
    scal.pop_front(2);

    qn.wait_front(4);
    kn.wait_front(4);
    transpose_block4(cb_kn, cb_kc);
    kc.wait_front(4);
    CTS(19);

    decay.wait_front(1);
    beta.wait_front(1);
    CTS(20);

    // ---- Step 5: kS, qS (batched all 4 tiles in ONE acquire!) + q . k
    smm.wait_front(4 * NC);
    ks.reserve_back(NC);
    qs.reserve_back(NC);
    reconfig_data_format<SrcOrder::Reverse>(cb_kn, cb_smm);
    pack_reconfig_data_format(cb_ks);
    matmul_init(cb_kn, cb_smm, 0);
    tile_regs_acquire();
    for (uint32_t ki = 0; ki < 4; ki++) {
        matmul_tiles(cb_kn, cb_smm, ki, ki * NC + 0, 0);
        matmul_tiles(cb_kn, cb_smm, ki, ki * NC + 1, 1);
    }
    for (uint32_t ki = 0; ki < 4; ki++) {
        matmul_tiles(cb_qn, cb_smm, ki, ki * NC + 0, 2);
        matmul_tiles(cb_qn, cb_smm, ki, ki * NC + 1, 3);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_ks);
    pack_tile(1, cb_ks);
    pack_tile(2, cb_qs);
    pack_tile(3, cb_qs);
    tile_regs_release();
    ks.push_back(NC);
    qs.push_back(NC);

    mm1(cb_qn, 0, cb_kc, 0, cb_qk, 4, false);
    ks.wait_front(NC);
    qs.wait_front(NC);
    qk.wait_front(1);
    CTS(21);

    // ---- Step 6: u = (v - decay * kS) * beta (both tiles in ONE acquire, FPU decay*kS + r2 SFPU!)
    u.reserve_back(NC);
    pack_reconfig_data_format(cb_u);
    tile_regs_acquire();
    reconfig_data_format(cb_ks, cb_decay);
    mul_tiles_bcast_scalar_init_short(cb_ks, cb_decay);
    mul_tiles_bcast_scalar(cb_ks, cb_decay, 0, 0, 2);
    mul_tiles_bcast_scalar(cb_ks, cb_decay, 1, 0, 3);
    copy_in(cb_y, 8, 0);
    copy_tile(cb_y, 9, 1);
    sub_binary_tile_init();
    sub_bin_r2(0, 2, 0);
    sub_bin_r2(1, 3, 1);
    copy_in(cb_beta, 0, 2);
    mul_binary_tile_init();
    mul_bin_r2(0, 2, 0);
    mul_bin_r2(1, 2, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_u);
    pack_tile(1, cb_u);
    tile_regs_release();
    u.push_back(NC);
    ks.pop_front(NC);
    u.wait_front(NC);
    CTS(22);

    // ---- Step 7: o = (q . k) * u + decay * qS -> PURE FPU accumulating mul_tiles_bcast_scalar (ZERO SFPU!)
    o.reserve_back(4);
    pack_reconfig_data_format(cb_o);
    tile_regs_acquire();
    reconfig_data_format(cb_u, cb_qk);
    mul_tiles_bcast_scalar_init_short(cb_u, cb_qk);
    mul_tiles_bcast_scalar(cb_u, cb_qk, 0, 0, 0);
    mul_tiles_bcast_scalar(cb_u, cb_qk, 1, 0, 1);
    mul_tiles_bcast_scalar(cb_qs, cb_decay, 0, 0, 0);
    mul_tiles_bcast_scalar(cb_qs, cb_decay, 1, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb_o, c0 + 0);
    pack_tile<true>(1, cb_o, c0 + 1);
    tile_regs_release();
    if constexpr (CS > 1) {
        osig.reserve_back(1);
        osig.push_back(1);
    }
    CTS(23);

    // ---- Step 8: S' = decay * S + kcol (x) u (2 halves of 4 tiles, FPU bcast + matmul, pushed 4+4!)
    pack_reconfig_data_format(cb_state);
    for (uint32_t m0 = 0; m0 < 4; m0 += 2) {
        st.reserve_back(4);
        tile_regs_acquire();
        reconfig_data_format(cb_smm, cb_decay);
        mul_tiles_bcast_scalar_init_short(cb_smm, cb_decay);
        mul_tiles_bcast_scalar(cb_smm, cb_decay, (m0 + 0) * NC + 0, 0, 0);
        mul_tiles_bcast_scalar(cb_smm, cb_decay, (m0 + 0) * NC + 1, 0, 1);
        mul_tiles_bcast_scalar(cb_smm, cb_decay, (m0 + 1) * NC + 0, 0, 2);
        mul_tiles_bcast_scalar(cb_smm, cb_decay, (m0 + 1) * NC + 1, 0, 3);
        reconfig_data_format<SrcOrder::Reverse>(cb_kc, cb_u);
        matmul_init(cb_kc, cb_u, 0);
        matmul_tiles(cb_kc, cb_u, m0 + 0, 0, 0);
        matmul_tiles(cb_kc, cb_u, m0 + 0, 1, 1);
        matmul_tiles(cb_kc, cb_u, m0 + 1, 0, 2);
        matmul_tiles(cb_kc, cb_u, m0 + 1, 1, 3);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_state);
        pack_tile(1, cb_state);
        pack_tile(2, cb_state);
        pack_tile(3, cb_state);
        tile_regs_release();
        st.push_back(4);
    }
    smm.pop_front(4 * NC);
    CTS(24);

    if constexpr (CS > 1) {
        orecv.wait_front(1);
        orecv.pop_front(1);
    }
    o.push_back(4);
    u.pop_front(NC);
    qs.pop_front(NC);
    qk.pop_front(1);
    decay.pop_front(1);
    beta.pop_front(1);
    qn.pop_front(4);
    kn.pop_front(4);
    kc.pop_front(4);
    y.pop_front(NY);

    // ---- Step 9: FUSED rms_norm(o) (dot + rsqrt in ONE acquire, ZERO cb_tmp!) + fused out!
    o.wait_front(4);
    scal.reserve_back(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_o, cb_o);
    pack_reconfig_data_format(cb_scal);
    matmul_init(cb_o, cb_o, 1);
    tile_regs_acquire();
    for (uint32_t ki = 0; ki < 4; ki++) {
        matmul_tiles(cb_o, cb_o, ki, ki, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_s1(0, INV_V);
    add_unary_s1(0, NORM_EPS);
    rsqrt_tile_init();
    rsqrt_s1(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_scal);
    tile_regs_release();
    scal.push_back(1);

    scal.wait_front(1);
    z.wait_front(NC);
    onw.wait_front(NC);
    CTS(25);

    out.reserve_back(NC);
    pack_reconfig_data_format(cb_out);
    tile_regs_acquire();
    reconfig_data_format(cb_o, cb_scal);
    mul_tiles_bcast_scalar_init_short(cb_o, cb_scal);
    mul_tiles_bcast_scalar(cb_o, cb_scal, c0 + 0, 0, 0);
    mul_tiles_bcast_scalar(cb_o, cb_scal, c0 + 1, 0, 1);
    copy_in(cb_z, 0, 2);
    copy_tile(cb_z, 1, 3);
    #ifdef GDNQ_SIGMOID_GATE
    sigmoid_tile_init();
    sigmoid_r2(2);
    sigmoid_r2(3);
    #else
    silu_tile_init();
    silu_tile(2);
    silu_tile(3);
    #endif
    mul_binary_tile_init();
    mul_bin_r2(0, 2, 0);
    mul_bin_r2(1, 3, 1);
    copy_in(cb_onw, 0, 2);
    copy_tile(cb_onw, 1, 3);
    mul_binary_tile_init();
    mul_bin_r2(0, 2, 0);
    mul_bin_r2(1, 3, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    pack_tile(1, cb_out);
    tile_regs_release();
    CTS(26);

    out.push_back(NC);
    scal.pop_front(1);
    o.pop_front(4);
    z.pop_front(NC);
    onw.pop_front(NC);
}
#endif

}  // namespace stage_gdnq5
