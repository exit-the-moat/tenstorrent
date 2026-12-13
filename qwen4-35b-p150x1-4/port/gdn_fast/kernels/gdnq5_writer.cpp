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

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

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

void kernel_main() {
    constexpr uint32_t NV = get_compile_time_arg_val(0);
    constexpr uint32_t CS = get_compile_time_arg_val(1);
    constexpr uint32_t SEMO = get_compile_time_arg_val(2);
    constexpr uint32_t ACOL = get_compile_time_arg_val(3);
    constexpr uint32_t BCOL = get_compile_time_arg_val(4);
    constexpr uint32_t OUT_SHARDED = get_compile_time_arg_val(5);
    constexpr uint32_t NC = 4 / CS;

    constexpr auto reca = TensorAccessorArgs<6>();
    constexpr auto outa = TensorAccessorArgs<reca.next_compile_time_args_offset()>();
    constexpr auto xa = TensorAccessorArgs<outa.next_compile_time_args_offset()>();

    uint32_t i = 0;
    const uint32_t hv = get_arg_val<uint32_t>(i++);
    const uint32_t ci = get_arg_val<uint32_t>(i++);
    const uint32_t rec_addr = get_arg_val<uint32_t>(i++);
    const uint32_t out_addr = get_arg_val<uint32_t>(i++);
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t dtb_aneg = get_arg_val<uint32_t>(i++);  // low 16 = dt_bias bf16, high 16 = A_neg bf16
    uint32_t peer[2 * (CS > 1 ? CS - 1 : 1)];
    for (uint32_t k = 0; k < 2 * (CS - 1); k++) {
        peer[k] = get_arg_val<uint32_t>(i++);
    }
    const uint32_t sh_x = OUT_SHARDED ? get_arg_val<uint32_t>(i++) : 0;
    const uint32_t sh_y = OUT_SHARDED ? get_arg_val<uint32_t>(i++) : 0;
    const uint32_t sh_t0 = OUT_SHARDED ? get_arg_val<uint32_t>(i++) : 0;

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
        const auto tsd = TensorAccessor(tsa, get_arg_val<uint32_t>(i), 2048);
        noc_async_write(cts.get_read_ptr(), tsd.get_noc_addr(get_arg_val<uint32_t>(i + 1)), 2048);
        noc_async_write_barrier();
    }
#endif
}
