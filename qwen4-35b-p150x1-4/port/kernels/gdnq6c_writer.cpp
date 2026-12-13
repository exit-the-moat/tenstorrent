// SPDX-License-Identifier: Apache-2.0
// gdnq6c_writer.cpp: Pure DRAM state streamer on BRISC (NOC1) for Q4_GDN6C=1.
//   - Packs ALL NT rows of a[0..7], b[0..7], dt_bias, A_neg -> cb_a/cb_b/cb_dtb/cb_aneg ONCE!
//   - Loads rec_base -> cb_smm(8) ONCE after cb_r2 signal (bank-staggered).
//   - Streams S[0..7] directly from 8-slot cb_sn (ZERO wrap, bank-staggered!) -> DRAM bufs[0..7].
//   - ZERO SEMO / o[tk] / out work -> NEVER blocks Compute Phase D behind S[0..6] DRAM writes!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_a = 4, cb_b = 5, cb_dtb = 6, cb_aneg = 7, cb_sn = 8, cb_scr = 10, cb_r2 = 11, cb_smm = 12;
constexpr uint32_t cb_state = 17;

void kernel_main() {
    constexpr uint32_t NV = get_compile_time_arg_val(0);
    constexpr uint32_t CS = get_compile_time_arg_val(1);
    constexpr uint32_t ACOL = get_compile_time_arg_val(2);
    constexpr uint32_t BCOL = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);  // 8
    constexpr uint32_t NC = 4 / CS;                       // 2

    constexpr auto reca = TensorAccessorArgs<5>();
    constexpr auto xa = TensorAccessorArgs<reca.next_compile_time_args_offset()>();
#ifdef GDN6C_DA_TENSOR
    constexpr auto daa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
#endif

    uint32_t i = 0;
    const uint32_t hv = get_arg_val<uint32_t>(i++);
    const uint32_t ci = get_arg_val<uint32_t>(i++);
    const uint32_t rec_addr = get_arg_val<uint32_t>(i++);
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t dtb_aneg_arg = get_arg_val<uint32_t>(i++);
    const uint32_t buf_off = i;

    const uint32_t c0 = ci * NC;
    constexpr uint32_t tb = 2048;
    const auto rec_base = TensorAccessor(reca, rec_addr, tb);
    const auto xq = TensorAccessor(xa, x_addr, tb);

    CircularBuffer cst(cb_state), cdt(cb_dtb), can(cb_aneg), scr(cb_scr), cav(cb_a), cbv(cb_b), csm(cb_smm), cr2(cb_r2);

    // ---- Step 1 (ONCE): Read ALL NT rows of a & b -> unblocks Compute Phase B1 IMMEDIATELY! ----
    cdt.reserve_back(1);
    can.reserve_back(1);
    cav.reserve_back(1);
    cbv.reserve_back(1);
    scr.reserve_back(1);
    const uint32_t ps = scr.get_write_ptr();
    const uint32_t ca = ACOL + hv, cbb = BCOL + hv;
    noc_async_read(xq.get_noc_addr(ca / 32, ((ca % 32) / 16) * 512), ps, NT * 32);
    noc_async_read(xq.get_noc_addr(cbb / 32, ((cbb % 32) / 16) * 512), ps + 512, NT * 32);
#ifdef GDN6C_DA_TENSOR
    const auto dat = TensorAccessor(daa, dtb_aneg_arg, NV * 4);
    noc_async_read(dat.get_noc_addr(0), ps + 1024, NV * 4);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t dtb_aneg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ps + 1024)[hv];
    const uint32_t dtb16 = dtb_aneg & 0xFFFFu;
    const uint32_t aneg16 = dtb_aneg >> 16;
    const uint32_t dtb32 = dtb16 | (dtb16 << 16);
    const uint32_t aneg32 = aneg16 | (aneg16 << 16);
    volatile tt_l1_ptr uint32_t* pdt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cdt.get_write_ptr());
    volatile tt_l1_ptr uint32_t* pan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(can.get_write_ptr());
    for (uint32_t r = 0; r < NT; r++) {
        pdt[r * 8] = dtb32;
        pan[r * 8] = aneg32;
    }
#else
    const uint32_t dtb16 = dtb_aneg_arg & 0xFFFFu;
    const uint32_t aneg16 = dtb_aneg_arg >> 16;
    const uint32_t dtb32 = dtb16 | (dtb16 << 16);
    const uint32_t aneg32 = aneg16 | (aneg16 << 16);
    volatile tt_l1_ptr uint32_t* pdt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cdt.get_write_ptr());
    volatile tt_l1_ptr uint32_t* pan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(can.get_write_ptr());
    for (uint32_t r = 0; r < NT; r++) {
        pdt[r * 8] = dtb32;
        pan[r * 8] = aneg32;
    }
    noc_async_read_barrier();
#endif

    volatile tt_l1_ptr uint16_t* sa = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps);
    volatile tt_l1_ptr uint16_t* sb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps + 512);
    volatile tt_l1_ptr uint32_t* pa = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cav.get_write_ptr());
    volatile tt_l1_ptr uint32_t* pb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbv.get_write_ptr());
    const uint32_t ao = ca % 16, bo = cbb % 16;
    for (uint32_t r = 0; r < NT; r++) {
        const uint32_t va = sa[r * 16 + ao];
        const uint32_t vb = sb[r * 16 + bo];
        pa[r * 8] = va | (va << 16);
        pb[r * 8] = vb | (vb << 16);
    }
    cdt.push_back(1);
    can.push_back(1);
    cav.push_back(1);
    cbv.push_back(1);

    // ---- Step 2: Stagger rec_base DRAM read until Reader finishes Phase 1 ----
    cr2.wait_front(1);
    cr2.pop_front(1);
    csm.reserve_back(4 * NC);
    const uint32_t pm = csm.get_write_ptr();
    const uint32_t j_st = (NC > 1) ? ((hv >> 1) & 1u) : 0u;
    const uint32_t k_st = hv & 1;
    for (uint32_t ki = 0; ki < 4; ki++) {
        const uint32_t kk = ki ^ k_st;
        for (uint32_t j = 0; j < NC; j++) {
            const uint32_t jj = j ^ j_st;
            noc_async_read(rec_base.get_noc_addr(hv * 16 + kk * 4 + c0 + jj), pm + (kk * NC + jj) * tb, tb);
        }
    }
    noc_async_read_barrier();
    csm.push_back(4 * NC);

    // ---- Step 3: Stream ALL S[0..NT-1] from 8-slot cb_sn -> DRAM bufs[tk] (100% decoupled from Phase D!) ----
    const uint32_t sn_base = CircularBuffer(cb_sn).get_write_ptr();
    for (uint32_t tk = 0; tk < NT; tk++) {
        const auto rec_dst = TensorAccessor(reca, get_arg_val<uint32_t>(buf_off + tk), tb);
        const uint32_t ps0 = sn_base + tk * (4 * NC) * tb;
        if constexpr (NC == 1) {
            cst.wait_front(1);
            for (uint32_t ki = 0; ki < 4; ki++) {
                const uint32_t kk = ki ^ k_st;
                noc_async_write(ps0 + kk * tb, rec_dst.get_noc_addr(hv * 16 + kk * 4 + c0), tb);
            }
            cst.pop_front(1);
        } else {
            const uint32_t ps1 = ps0 + 2 * NC * tb;
            cst.wait_front(1);
            for (uint32_t ki = 0; ki < 2; ki++) {
                const uint32_t kk = ki ^ k_st;
                for (uint32_t j = 0; j < NC; j++) {
                    const uint32_t jj = j ^ j_st;
                    noc_async_write(ps0 + (kk * NC + jj) * tb,
                                    rec_dst.get_noc_addr(hv * 16 + kk * 4 + c0 + jj), tb);
                }
            }
            cst.wait_front(2);
            for (uint32_t ki = 0; ki < 2; ki++) {
                const uint32_t kk = ki ^ k_st;
                for (uint32_t j = 0; j < NC; j++) {
                    const uint32_t jj = j ^ j_st;
                    noc_async_write(ps1 + (kk * NC + jj) * tb,
                                    rec_dst.get_noc_addr(hv * 16 + (2 + kk) * 4 + c0 + jj), tb);
                }
            }
            cst.pop_front(2);
        }
    }
    noc_async_write_barrier();
}
