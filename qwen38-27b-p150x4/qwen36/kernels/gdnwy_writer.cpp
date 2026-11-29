// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// ms4: the WY block GDN verify, writer (see gdnwy_reader.cpp). dt_bias / A_neg, the gate inputs of all slots (rows =
// slots, as gdnq4c GDNQ_GATES_ALL), S0 -> base, this block K / U / R / gamma -> blk (page hv * 10 + 0..3 K, 4..7 U column
// tiles, 8 R, 9 gamma), the o column tiles to o_all on every core of the head, the gated output rows.
// GDNWY_COMMIT: S0 -> base only.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

// ep5 tp4mk GDNWY_XWT / GDNWY_OWT (default 0 = rows inside the first 32-row tile row, as before): the widths of the
// shared in-projection and of the gated output in tiles; rows >= 32 address tile row row / 32.
#ifndef GDNWY_XWT
#define GDNWY_XWT 0
#endif
#ifndef GDNWY_OWT
#define GDNWY_OWT 0
#endif
#define XR_ (xrow0_ % 32)
#define OR_ (orow0_ % 32)
#define XPG(pg) ((pg) + (xrow0_ / 32) * (GDNWY_XWT))
#define OPG(pg) ((pg) + (orow0_ / 32) * (GDNWY_OWT))
#define XOFF(f, r) (((XR_ + (r)) / 16) * 1024 + (f) * 512 + ((XR_ + (r)) % 16) * 32)
#define OOFF(f, r) (((OR_ + (r)) / 16) * 1024 + (f) * 512 + ((OR_ + (r)) % 16) * 32)

constexpr uint32_t cb_a = 4, cb_b = 5, cb_dtb = 6, cb_aneg = 7, cb_scr = 10, cb_out = 16, cb_state = 17, cb_u = 26,
                   cb_o = 28, cb_orecv = 33, cb_kn = 43, cb_rm = 47, cb_gam = 48;

#ifdef GDNWY_STAMP
#define WSTAMP(k) stp_[k] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)
#else
#define WSTAMP(k)
#endif

void kernel_main() {
#ifdef GDNWY_STAMP
    volatile tt_l1_ptr uint32_t* stp_ = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(30));
#endif
    WSTAMP(0);
    constexpr uint32_t NV = get_compile_time_arg_val(0);
    constexpr uint32_t CS = get_compile_time_arg_val(1);
    constexpr uint32_t SEMO = get_compile_time_arg_val(2);
    constexpr uint32_t ACOL = get_compile_time_arg_val(3);
    constexpr uint32_t BCOL = get_compile_time_arg_val(4);
    constexpr uint32_t NC = 4 / CS;
    constexpr uint32_t NT = GDNQ_CHAIN;
    constexpr auto basea = TensorAccessorArgs<5>();
    constexpr auto outa = TensorAccessorArgs<basea.next_compile_time_args_offset()>();
    constexpr auto xa = TensorAccessorArgs<outa.next_compile_time_args_offset()>();
    constexpr auto dtba = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto anega = TensorAccessorArgs<dtba.next_compile_time_args_offset()>();
    constexpr auto blka = TensorAccessorArgs<anega.next_compile_time_args_offset()>();

    uint32_t i = 0;
    const uint32_t hv = get_arg_val<uint32_t>(i++);
    const uint32_t ci = get_arg_val<uint32_t>(i++);
    const uint32_t out_addr = get_arg_val<uint32_t>(i++);
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t dtb_addr = get_arg_val<uint32_t>(i++);
    const uint32_t aneg_addr = get_arg_val<uint32_t>(i++);
    const uint32_t base_addr = get_arg_val<uint32_t>(i++);
    const uint32_t blk_addr = get_arg_val<uint32_t>(i++);
    const uint32_t xrow0_ = get_arg_val<uint32_t>(i++);
    const uint32_t orow0_ = get_arg_val<uint32_t>(i++);
    const uint32_t oz0_ = get_arg_val<uint32_t>(i++);
    uint32_t peer[2 * (CS > 1 ? CS - 1 : 1)];
    for (uint32_t k = 0; k < 2 * (CS - 1); k++) {
        peer[k] = get_arg_val<uint32_t>(i++);
    }
    (void)out_addr;
    (void)x_addr;
    (void)dtb_addr;
    (void)aneg_addr;
    (void)xrow0_;
    (void)orow0_;
    (void)oz0_;
    const uint32_t c0 = ci * NC;
    constexpr uint32_t tb = 2048, tf = 4096;
    const auto base = TensorAccessor(basea, base_addr, tf);
    const auto blk = TensorAccessor(blka, blk_addr, tf);
    Noc noc;

#ifndef GDNWY_COMMIT
    const auto out = TensorAccessor(outa, out_addr, tb);
    const auto xq = TensorAccessor(xa, x_addr, tb);
    CircularBuffer cdt(cb_dtb), can(cb_aneg), scr(cb_scr), cav(cb_a), cbv(cb_b);
    {
        const auto dtb = TensorAccessor(dtba, dtb_addr, tb);
        const auto aneg = TensorAccessor(anega, aneg_addr, tb);
        cdt.reserve_back(1);
        can.reserve_back(1);
        noc.async_read(dtb, cdt, tb, {.page_id = hv}, {.offset_bytes = 0});
        noc.async_read(aneg, can, tb, {.page_id = hv}, {.offset_bytes = 0});
        noc.async_read_barrier();
        cdt.push_back(1);
        can.push_back(1);
    }
    // the gate inputs of all slots: slot r value in row r (face 0, columns 0..15) of one a / b tile, zeros elsewhere
    scr.reserve_back(1);
    const uint32_t ps = scr.get_write_ptr();
    const uint32_t ca_ = ACOL + hv, cbb = BCOL + hv;
    {
        cav.reserve_back(1);
        cbv.reserve_back(1);
        const uint32_t ta0 = cav.get_write_ptr(), tb0 = cbv.get_write_ptr();
        for (uint32_t o = 0; o < tb; o += 512) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), ta0 + o, 512);
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), tb0 + o, 512);
        }
        for (uint32_t tk = 0; tk < NT; tk++) {
            noc_async_read(xq.get_noc_addr(XPG(ca_ / 32), XOFF((ca_ % 32) / 16, tk)), ps + tk * 128, 32);
            noc_async_read(xq.get_noc_addr(XPG(cbb / 32), XOFF((cbb % 32) / 16, tk)), ps + tk * 128 + 64, 32);
        }
        noc.async_read_barrier();
        for (uint32_t tk = 0; tk < NT; tk++) {
            volatile tt_l1_ptr uint16_t* row = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps + tk * 128);
            const uint32_t va = row[ca_ % 16], vb = row[32 + cbb % 16];
            volatile tt_l1_ptr uint32_t* ta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ta0 + tk * 32);
            volatile tt_l1_ptr uint32_t* tbp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tb0 + tk * 32);
            const uint32_t wa = va | (va << 16), wb = vb | (vb << 16);
            for (uint32_t w = 0; w < 8; w++) {
                ta[w] = wa;
                tbp[w] = wb;
            }
        }
        cav.push_back(1);
        cbv.push_back(1);
    }
    // output tile rows oz0 .. 31: zeros (nothing depends on them)
    for (uint32_t k = 0; k < NC; k++) {
        const uint32_t pg = OPG(4 * hv + c0 + k);
        const uint32_t oz = oz0_;
        if (oz < 16) {
            for (uint32_t f = 0; f < 2; f++) {
                noc_async_write(MEM_ZEROS_BASE, out.get_noc_addr(pg, f * 512 + oz * 32), (16 - oz) * 32);
            }
            noc_async_write(MEM_ZEROS_BASE, out.get_noc_addr(pg, 1024), 512);
            noc_async_write(MEM_ZEROS_BASE, out.get_noc_addr(pg, 1536), 512);
        } else if (oz < 32) {
            for (uint32_t f = 2; f < 4; f++) {
                noc_async_write(MEM_ZEROS_BASE, out.get_noc_addr(pg, f * 512 + (oz - 16) * 32), (32 - oz) * 32);
            }
        }
    }
    CircularBuffer coall(46);
    coall.reserve_back(4);
    const uint32_t pall = coall.get_write_ptr();  // o_all: the same L1 address on every core of the program
#endif
    WSTAMP(1);
    // ---- S0 -> base (own columns)
    {
        CircularBuffer cst(cb_state);
        cst.wait_front(4 * NC);
        WSTAMP(2);
        const uint32_t pst = cst.get_read_ptr();
        for (uint32_t ki = 0; ki < 4; ki++) {
            for (uint32_t j = 0; j < NC; j++) {
                noc_async_write(pst + (ki * NC + j) * tf, base.get_noc_addr(hv * 16 + ki * 4 + c0 + j), tf);
            }
        }
        noc_async_write_barrier();
        cst.pop_front(4 * NC);
    }
#if defined(GDNWY_QKSHARE) && !defined(GDNWY_COMMIT)
    // ---- ep5 tp4mk: this core's q / k conv tiles (slots 2 ci, 2 ci + 1 of cb 41) to all 4 cores of the head, its v tile
    // to its own slot 8; cb 41 is pushed for the compute when the three peers' tiles are in (semaphore 2)
    {
        static_assert(CS == 4, "GDNWY_QKSHARE: 4 cores per value head");
        CircularBuffer cyo(22), cya(41);
        cya.reserve_back(8 + NC);
        const uint32_t py = cya.get_write_ptr();  // the same L1 address on every core of the program
        cyo.wait_front(3);
        const uint32_t pyo = cyo.get_read_ptr();
        for (uint32_t j = 0; j < 2; j++) {
            const uint32_t d = py + (2 * ci + j) * tb;
            noc_async_write(pyo + j * tb, get_noc_addr(d), tb);
            for (uint32_t k = 0; k < CS - 1; k++) {
                noc_async_write(pyo + j * tb, get_noc_addr(peer[2 * k], peer[2 * k + 1], d), tb);
            }
        }
        noc_async_write(pyo + 2 * tb, get_noc_addr(py + 8 * tb), tb);
        noc_async_write_barrier();
        volatile tt_l1_ptr uint32_t* semy = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
        for (uint32_t k = 0; k < CS - 1; k++) {
            noc_semaphore_inc(get_noc_addr(peer[2 * k], peer[2 * k + 1], get_semaphore(2)), 1);
        }
        noc_semaphore_wait_min(semy, CS - 1);
        cya.push_back(8 + NC);
        cyo.pop_front(3);
    }
#endif
#ifndef GDNWY_COMMIT
    // ---- this block for the next step: K, R, gamma (core ci = 0 of the head), U (own columns)
    {
        CircularBuffer ckn(cb_kn), crm(cb_rm), cgm(cb_gam), cuu(cb_u);
        if (ci == 0) {
            ckn.wait_front(4);
            crm.wait_front(1);
            cgm.wait_front(1);
            for (uint32_t t = 0; t < 4; t++) {
                noc_async_write(ckn.get_read_ptr() + t * tf, blk.get_noc_addr(hv * 10 + t), tf);
            }
            noc_async_write(crm.get_read_ptr(), blk.get_noc_addr(hv * 10 + 8), tf);
            noc_async_write(cgm.get_read_ptr(), blk.get_noc_addr(hv * 10 + 9), tf);
        }
        WSTAMP(3);
        cuu.wait_front(NC);
        WSTAMP(4);
        for (uint32_t j = 0; j < NC; j++) {
            noc_async_write(cuu.get_read_ptr() + j * tf, blk.get_noc_addr(hv * 10 + 4 + c0 + j), tf);
        }
        noc_async_write_barrier();
    }
    // ---- o column tiles -> o_all (this core and the other CS - 1 cores of the head), then release the compute
    {
        CircularBuffer co(cb_o), cor(cb_orecv);
        co.wait_front(NC);
        WSTAMP(5);
        const uint32_t po = co.get_read_ptr();
        for (uint32_t j = 0; j < NC; j++) {
            const uint32_t d = pall + (c0 + j) * tf;
            noc_async_write(po + j * tf, get_noc_addr(d), tf);
            for (uint32_t k = 0; k < CS - 1; k++) {
                noc_async_write(po + j * tf, get_noc_addr(peer[2 * k], peer[2 * k + 1], d), tf);
            }
        }
        noc_async_write_barrier();
        co.pop_front(NC);
        volatile tt_l1_ptr uint32_t* semo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEMO));
        for (uint32_t k = 0; k < CS - 1; k++) {
            noc_semaphore_inc(get_noc_addr(peer[2 * k], peer[2 * k + 1], get_semaphore(SEMO)), 1);
        }
        noc_semaphore_wait_min(semo, CS - 1);
        WSTAMP(6);
        coall.push_back(4);
        cor.reserve_back(1);
        cor.push_back(1);
    }
    // ---- the gated output rows 0 .. NT-1 (rows = slots)
    {
        CircularBuffer cout(cb_out);
        cout.wait_front(NC);
        WSTAMP(7);
        const uint32_t po = cout.get_read_ptr();
        for (uint32_t k = 0; k < NC; k++) {
            for (uint32_t f = 0; f < 2; f++) {
                noc_async_write(po + k * tb + f * 512, out.get_noc_addr(OPG(4 * hv + c0 + k), OOFF(f, 0)), NT * 32);
            }
        }
        noc_async_write_barrier();
        cout.pop_front(NC);
    }
#endif
    noc_async_write_barrier();
#ifdef GDNWY_STAMP
    {
        WSTAMP(8);
        const uint32_t dbg_addr = get_arg_val<uint32_t>(i++);
        const uint32_t dbg_idx = get_arg_val<uint32_t>(i++);
        constexpr auto dbga = TensorAccessorArgs<blka.next_compile_time_args_offset()>();
        const auto dbg = TensorAccessor(dbga, dbg_addr, 64);
        stp_[9] = hv;
        stp_[10] = ci;
        noc_async_write(get_write_ptr(30), dbg.get_noc_addr(dbg_idx), 64);
        noc_async_write_barrier();
    }
#endif
}
