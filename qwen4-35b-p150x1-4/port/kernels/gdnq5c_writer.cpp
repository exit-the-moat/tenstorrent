// SPDX-License-Identifier: Apache-2.0
// gdnq5c_writer.cpp (v2 RMSALL): Proven-CB chained T-row (T=8, CS=2, NC=2) GDN verify writer.
//   - All a[0..T-1], b[0..T-1] read ONCE; dt_bias/A_neg filled ONCE; rec_base loaded ONCE.
//   - Per tk=0..T-1: scatter o[tk] (cb_ot=24, 256B) into row tk of cb_o (28) on local + peer (NO per-step barrier!)
//                    and stream S[tk] (cb_state=17, 4+4 tiles) to bufs[tk] in DRAM!
//   - After tk=T-1: ONE single peer SEMO sync -> push cb_o(4) -> Compute runs batched RMSNorm+out for all T rows
//                   -> write all T rows of cb_out to L1 out!
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_a = 4, cb_b = 5, cb_dtb = 6, cb_aneg = 7, cb_scr = 10, cb_r2 = 12, cb_smm = 13, cb_out = 16,
                   cb_state = 17, cb_ot = 24, cb_o = 28;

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
    constexpr uint32_t NT = get_compile_time_arg_val(5);  // 8
    constexpr uint32_t NC = 4 / CS;                       // 2

    constexpr auto reca = TensorAccessorArgs<6>();
    constexpr auto outa = TensorAccessorArgs<reca.next_compile_time_args_offset()>();
    constexpr auto xa = TensorAccessorArgs<outa.next_compile_time_args_offset()>();

    uint32_t i = 0;
    const uint32_t hv = get_arg_val<uint32_t>(i++);
    const uint32_t ci = get_arg_val<uint32_t>(i++);
    const uint32_t rec_addr = get_arg_val<uint32_t>(i++);
    const uint32_t out_addr = get_arg_val<uint32_t>(i++);
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t dtb_aneg = get_arg_val<uint32_t>(i++);
    uint32_t peer[2 * (CS > 1 ? CS - 1 : 1)];
    for (uint32_t k = 0; k < 2 * (CS - 1); k++) {
        peer[k] = get_arg_val<uint32_t>(i++);
    }
    const uint32_t buf_off = i;

    const uint32_t c0 = ci * NC;
    constexpr uint32_t tb = 2048, to = 4096;
    const auto rec_base = TensorAccessor(reca, rec_addr, tb);
    const auto out = TensorAccessor(outa, out_addr, tb);
    const auto xq = TensorAccessor(xa, x_addr, tb);

    CircularBuffer cst(cb_state), cout(cb_out), cot(cb_ot), co(cb_o);
    CircularBuffer cdt(cb_dtb), can(cb_aneg), scr(cb_scr), cav(cb_a), cbv(cb_b), csm(cb_smm), cr2(cb_r2);

    // ---- Step 1 (ONCE): Read ALL NT rows of a & b + fill dt_bias & A_neg ----
    cdt.reserve_back(1);
    can.reserve_back(1);
    scr.reserve_back(1);
    const uint32_t ps = scr.get_write_ptr();
    const uint32_t ca = ACOL + hv, cbb = BCOL + hv;
    noc_async_read(xq.get_noc_addr(ca / 32, ((ca % 32) / 16) * 512), ps, NT * 32);
    noc_async_read(xq.get_noc_addr(cbb / 32, ((cbb % 32) / 16) * 512), ps + 512, NT * 32);

    const uint32_t dtb16 = dtb_aneg & 0xFFFFu;
    const uint32_t aneg16 = dtb_aneg >> 16;
    fill_row01_bf16(cdt.get_write_ptr(), dtb16 | (dtb16 << 16));
    fill_row01_bf16(can.get_write_ptr(), aneg16 | (aneg16 << 16));
    noc_async_read_barrier();
    cdt.push_back(1);
    can.push_back(1);

    volatile tt_l1_ptr uint16_t* sa = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps);
    volatile tt_l1_ptr uint16_t* sb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps + 512);
    const uint32_t ao = ca % 16, bo = cbb % 16;
    auto push_ab = [&](uint32_t tk) {
        cav.reserve_back(1);
        cbv.reserve_back(1);
        const uint32_t va = sa[tk * 16 + ao], vb = sb[tk * 16 + bo];
        fill_row01_bf16(cav.get_write_ptr(), va | (va << 16));
        fill_row01_bf16(cbv.get_write_ptr(), vb | (vb << 16));
        cav.push_back(1);
        cbv.push_back(1);
    };
    push_ab(0);
    if constexpr (NT > 1) push_ab(1);  // cb_a/cb_b have 2 slots -> keep Compute fed!

    // Zero inactive output rows NT..31 ONCE while waiting for Reader Phase A1!
    for (uint32_t k = 0; k < NC; k++) {
        const uint32_t page = 4 * hv + c0 + k;
        noc_async_write(MEM_ZEROS_BASE, out.get_noc_addr(page, NT * 32), (16 - NT) * 32);
        noc_async_write(MEM_ZEROS_BASE, out.get_noc_addr(page, 512 + NT * 32), (16 - NT) * 32);
        noc_async_write(MEM_ZEROS_BASE, out.get_noc_addr(page, 1024), 512);
        noc_async_write(MEM_ZEROS_BASE, out.get_noc_addr(page, 1536), 512);
    }

    // Stagger 1 MB rec_base DRAM read until Reader finishes Phase A1
    cr2.wait_front(1);
    cr2.pop_front(1);
    csm.reserve_back(4 * NC);
    const uint32_t pm = csm.get_write_ptr();
    for (uint32_t ki = 0; ki < 4; ki++) {
        for (uint32_t j = 0; j < NC; j++) {
            noc_async_read(rec_base.get_noc_addr(hv * 16 + ki * 4 + c0 + j), pm + (ki * NC + j) * tb, tb);
        }
    }
    noc_async_read_barrier();
    csm.push_back(4 * NC);

    const uint32_t obase = co.get_write_ptr();

    for (uint32_t tk = 0; tk < NT; tk++) {
        // ---- Scatter o[tk] row 0 -> row tk of cb_o on local + peer (ZERO per-step peer barrier!) ----
        cot.wait_front(NC);
        const uint32_t pot = cot.get_read_ptr();
        const uint32_t row_off = tk * 64;  // fp32 row tk in Face 0 and Face 1
        for (uint32_t j = 0; j < NC; j++) {
            const uint32_t src_t = pot + j * to;
            const uint32_t dst_t = obase + (c0 + j) * to;
            volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_t);
            volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_t);
            for (uint32_t w = 0; w < 16; w++) {
                d0[tk * 16 + w] = s0[w];
                d0[256 + tk * 16 + w] = s0[256 + w];
            }
            if constexpr (CS > 1) {
                const uint32_t px_ = peer[0], py_ = peer[1];
                noc_async_write(src_t, get_noc_addr(px_, py_, dst_t + row_off), 64);
                noc_async_write(src_t + 1024, get_noc_addr(px_, py_, dst_t + 1024 + row_off), 64);
            }
        }
        // Keep cb_a / cb_b fed 2 steps ahead!
        if (tk + 2 < NT) {
            push_ab(tk + 2);
        }

        // ---- Stream S[tk] (4 + 4 tiles) to bufs[tk] in DRAM! ----
        const auto rec_dst = TensorAccessor(reca, get_arg_val<uint32_t>(buf_off + tk), tb);
        cst.wait_front(2 * NC);
        const uint32_t ps0 = cst.get_read_ptr();
        for (uint32_t ki = 0; ki < 2; ki++) {
            for (uint32_t j = 0; j < NC; j++) {
                noc_async_write(ps0 + (ki * NC + j) * tb,
                                rec_dst.get_noc_addr(hv * 16 + ki * 4 + c0 + j), tb);
            }
        }
        cst.wait_front(4 * NC);
        const uint32_t ps1 = ps0 + 2 * NC * tb;
        for (uint32_t ki = 0; ki < 2; ki++) {
            for (uint32_t j = 0; j < NC; j++) {
                noc_async_write(ps1 + (ki * NC + j) * tb,
                                rec_dst.get_noc_addr(hv * 16 + (2 + ki) * 4 + c0 + j), tb);
            }
        }
        noc_async_write_barrier();
        cst.pop_front(4 * NC);
        cot.pop_front(NC);
    }

    // ---- ONE single peer sync after tk=NT-1 -> release Compute batched RMSNorm+out! ----
    if constexpr (CS > 1) {
        volatile tt_l1_ptr uint32_t* semo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEMO));
        noc_semaphore_inc(get_noc_addr(peer[0], peer[1], get_semaphore(SEMO)), 1);
        noc_semaphore_wait_min(semo, 1);
        noc_semaphore_set(semo, 0);
    }
    co.reserve_back(4);
    co.push_back(4);

    // ---- Write all NT rows of cb_out -> L1 out! ----
    cout.wait_front(NC);
    const uint32_t po = cout.get_read_ptr();
    for (uint32_t k = 0; k < NC; k++) {
        const uint32_t page = 4 * hv + c0 + k;
        noc_async_write(po + k * tb, out.get_noc_addr(page, 0), NT * 32);
        noc_async_write(po + k * tb + 512, out.get_noc_addr(page, 512), NT * 32);
    }
    noc_async_write_barrier();
    cout.pop_front(NC);
}
