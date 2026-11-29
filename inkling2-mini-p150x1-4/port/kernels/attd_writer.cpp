// SPDX-License-Identifier: Apache-2.0
// ink2: decode attention, writer of core (j, g).
// 1) max exchange: the core's row-max tile (cb_mc) goes to slot j of cb_mx on all J cores of group g (incl. itself),
//    semaphore 1 counts arrivals; once J are in, cb_mx is pushed to the compute.
// 2) COMB = 0: the partial (l, O_0..DT-1: fp32 tiles) into slot j-1 of cb_g / cb_go of the combiner core (0, g) +
//    semaphore 0. COMB = 1: wait for the J-1 partials, push them to the compute, then write rows NG*g .. NG*g+NG-1 of
//    the DT output tiles (bf16, rows = heads) into the output, 2 x 32 B per row.
// Runtime args: g, j, NOC y of the group's row, output address, NOC x of cores 0..J-1 of the group.
#ifndef ATTD_KPG   // ink2 S128: the K / V tile pages (2048 bf16, 1088 BF8 caches); row-level reads stay bf16-only
#define ATTD_KPG 2048
#endif
#ifndef ATTD_VPG
#define ATTD_VPG 2048
#endif
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#ifdef ATTD_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define AZ(n) { DeviceZoneScopedN(n); }
#else
#define AZ(n)
#endif

constexpr uint32_t cb_meta_w = 25, cb_v = 2, cb_mc = 7, cb_l = 10, cb_o = 11, cb_g = 12, cb_mx = 14, cb_out = 16, cb_go = 18;

#ifdef ATTD_VEXACT
#include "bf8row.h"
inline uint32_t vx_eidx(uint32_t r, uint32_t c) { return (((r >> 4) * 2 + (c >> 4)) << 8) + ((r & 15) << 4) + (c & 15); }
inline uint32_t vx_roff(uint32_t r) { return ((r >> 4) * 2) * 512 + (r & 15) * 32; }   // bf16 tile: row r, cols 0-15
constexpr uint32_t VX_PB = 1025, VX_WIN = 1024;   // padding slot of block row 0 (sink tile), ring size
#endif
void kernel_main() {
    constexpr uint32_t DT = get_compile_time_arg_val(0);
    constexpr uint32_t COMB_CT = get_compile_time_arg_val(1);   // 2: runtime flag (j == 0), one binary for all cores
    constexpr uint32_t J = get_compile_time_arg_val(2);
    constexpr uint32_t NG = get_compile_time_arg_val(3);
    constexpr uint32_t STAGE = get_compile_time_arg_val(4);
    constexpr uint32_t CPT = get_compile_time_arg_val(5);
    constexpr uint32_t ST = get_compile_time_arg_val(6);
    constexpr uint32_t SEM0 = get_compile_time_arg_val(7);   // semaphores SEM0 (gather) and SEM0 + 1 (max exchange)
    constexpr auto o_a = TensorAccessorArgs<8>();
    constexpr auto v_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr uint32_t tf = 4096;
    const uint32_t g = get_arg_val<uint32_t>(0), j = get_arg_val<uint32_t>(1);
    const bool COMB = COMB_CT == 2 ? j == 0 : COMB_CT != 0;
    const uint32_t cy = get_arg_val<uint32_t>(2);
    // runtime args: g, j, cy, out, V address (0 = the reader reads V), flash block (S17), -, NOC x of cores 0..J-1 (from 7)
    constexpr uint32_t XA = 7;
#ifdef ATTD_XY   // ink2 S100: peer args = x | y << 16 (a group may span NoC rows)
#define ATTD_PX(t) (get_arg_val<uint32_t>(XA + (t)) & 0xFFFFu)
#define ATTD_PY(t) (get_arg_val<uint32_t>(XA + (t)) >> 16)
#else
#define ATTD_PX(t) get_arg_val<uint32_t>(XA + (t))
#define ATTD_PY(t) cy
#endif
    const uint32_t vaddr = get_arg_val<uint32_t>(4);
    // meta from the reader (S8b chunk skip): nst, JE (active cores of the group), first logical tile, filled data tiles
    CircularBuffer cmw(cb_meta_w);
    AZ("w0");
    cmw.wait_front(1);
    AZ("wmeta");
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cmw.get_read_ptr());
    const uint32_t nst = meta[0], je = meta[1], lst0 = meta[2], nf = meta[3];
#ifdef ATTD_PGRP
    const uint32_t pg_w0 = meta[12], pg_w1 = meta[13];   // S60: only this group's query rows are written
#endif
#ifdef ATTD_VEXACT
    const uint32_t vx_na = meta[4], vx_s[2] = {meta[5], meta[6]}, vx_p0 = meta[7], vxM = meta[8], vx_T[2] = {meta[10], meta[11]};
    uint32_t vx_v0 = 0;
#endif
    cmw.pop_front(1);
    if (nst == 0) {
        return;
    }
    const uint32_t fb = get_arg_val<uint32_t>(5);   // S17: flash block (slot tiles), 0 = off; used when nst > fb
#ifdef ATTD_WAIT
    if (vaddr) {   // S35: V of this step is written by a producer (kvnc): wait args after the signal list
        const uint32_t wi = XA + J + 2 + 2 * get_arg_val<uint32_t>(XA + J + 1);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(wi))),
                               get_arg_val<uint32_t>(wi + 1));
    }
#endif
    if (vaddr && fb && nst > fb) {
        const auto vc = TensorAccessor(v_a, vaddr, ATTD_VPG);
        CircularBuffer cv(cb_v);
        for (uint32_t s0 = 0; s0 < nst; s0 += fb) {
            const uint32_t nb = nst - s0 < fb ? nst - s0 : fb;
            cv.reserve_back(nb * DT);
            const uint32_t v0 = cv.get_write_ptr();
            for (uint32_t s = 0; s < nb; s++) {
                const uint32_t li = lst0 + s0 + s, st = li < nf ? li : ST - 1;
                for (uint32_t d = 0; d < DT; d++) {
                    noc_async_read(vc.get_noc_addr((g * ST + st) * DT + d, 0), v0 + (s * DT + d) * ATTD_VPG, ATTD_VPG);
                }
            }
            noc_async_read_barrier();
            cv.push_back(nb * DT);
        }
    } else if (vaddr) {
        const auto vc = TensorAccessor(v_a, vaddr, ATTD_VPG);
        CircularBuffer cv(cb_v);
        cv.reserve_back(nst * DT);
        const uint32_t v0 = cv.get_write_ptr();
        for (uint32_t s = 0; s < nst; s++) {
            for (uint32_t d = 0; d < DT; d++) {
                const uint32_t li = lst0 + s, st = li < nf ? li : ST - 1;
                noc_async_read(vc.get_noc_addr((g * ST + st) * DT + d, 0), v0 + (s * DT + d) * ATTD_VPG, ATTD_VPG);
            }
        }
#ifdef ATTD_VEXACT
        vx_v0 = v0;
        if (vx_na > 0) {   // S59: the block's V rows from the padding slots (64-byte aligned staging, second half of CB 31)
            const uint32_t sg0 = CircularBuffer(31).get_write_ptr() + 6144;
#if ATTD_VPG == 1088   // ink2 S131: BF8 V: the padding tile once per d
            for (uint32_t d = 0; d < DT; d++)
                noc_async_read(vc.get_noc_addr((g * ST + VX_PB / 32) * DT + d, 0), sg0 + d * 1088, 1088);
#else
            for (uint32_t mm = 0; mm < vxM; mm++) {
                const uint32_t rs = (VX_PB + mm) & 31, al = vx_roff(rs) & ~63u;
                for (uint32_t d = 0; d < DT; d++) {
                    const uint32_t pg = (g * ST + VX_PB / 32) * DT + d, sl = sg0 + (mm * DT + d) * 128;
                    noc_async_read(vc.get_noc_addr(pg, al), sl, 64);
                    noc_async_read(vc.get_noc_addr(pg, al + 512), sl + 64, 64);
                }
            }
#endif
        }
#endif
        noc_async_read_barrier();
        cv.push_back(nst * DT);
    }
    CircularBuffer cmc(cb_mc), cmx(cb_mx), cl(cb_l), co(cb_o), cg(cb_g), cgo(cb_go), cout(cb_out);
    if (STAGE >= 3 && je > 1) {   // S10d: no exchange with one active core per kv head
        cmx.reserve_back(je);
        cmc.wait_front(1);
        const uint32_t src = cmc.get_read_ptr(), dst = cmx.get_write_ptr() + j * tf;
        for (uint32_t t = 0; t < je; t++) {
            noc_async_write(src, get_noc_addr(ATTD_PX(t), ATTD_PY(t), dst), tf);
        }
        noc_async_write_barrier();
        for (uint32_t t = 0; t < je; t++) {
            noc_semaphore_inc(get_noc_addr(ATTD_PX(t), ATTD_PY(t), get_semaphore(SEM0 + 1)), 1);
        }
        noc_async_atomic_barrier();
        cmc.pop_front(1);
        volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM0 + 1));
        noc_semaphore_wait(sem1, je);
        noc_semaphore_set(sem1, 0);
        cmx.push_back(je);
    }
    if constexpr (STAGE < 9) { return; }
#ifdef ATTD_VEXACT
    if (vx_na > 0) {   // S59: V variants in the compute's O order (d, affected tile, query m): rows of block m' <= m new
        CircularBuffer cvs(30);
        const uint32_t sg0 = CircularBuffer(31).get_write_ptr() + 6144;
        for (uint32_t d = 0; d < DT; d++) {
            for (uint32_t a = 0; a < vx_na; a++) {
                for (uint32_t mq = 0; mq < vxM; mq++) {
                    cvs.reserve_back(1);
                    const uint32_t w = cvs.get_write_ptr();
                    noc_async_read(get_noc_addr(vx_v0 + (vx_s[a] * DT + d) * ATTD_VPG), w, ATTD_VPG);
                    noc_async_read_barrier();
#if ATTD_VPG == 1088
                    for (uint32_t mm = 0; mm <= mq; mm++) {
                        const uint32_t slot = (vx_p0 + mm) % VX_WIN;
                        if ((slot >> 5) != vx_T[a]) continue;
                        bf8_row_l1(w, slot & 31, sg0 + d * 1088, (VX_PB + mm) & 31);
                    }
                    if (true) { cvs.push_back(1); continue; }
#endif
                    for (uint32_t mm = 0; mm <= mq; mm++) {
                        const uint32_t slot = (vx_p0 + mm) % VX_WIN;
                        if ((slot >> 5) != vx_T[a]) continue;
                        const uint32_t rs = (VX_PB + mm) & 31, sh = vx_roff(rs) & 63u, dof = vx_roff(slot & 31);
                        const uint32_t sl = sg0 + (mm * DT + d) * 128;
                        noc_async_read(get_noc_addr(sl + sh), w + dof, 32);
                        noc_async_read(get_noc_addr(sl + 64 + sh), w + dof + 512, 32);
                    }
                    noc_async_read_barrier();
                    cvs.push_back(1);
                }
            }
        }
    }
#endif
    const uint32_t cx = ATTD_PX(0);   // combiner = core 0 of the group
    const uint32_t ccy = ATTD_PY(0);
    if (!COMB) {
        const uint32_t dl = cg.get_write_ptr() + (j - 1) * tf;
        const uint32_t dso = cgo.get_write_ptr() + (j - 1) * DT * tf;
        cl.wait_front(1);
        co.wait_front(DT);
        noc_async_write(cl.get_read_ptr(), get_noc_addr(cx, ccy, dl), tf);
        noc_async_write(co.get_read_ptr(), get_noc_addr(cx, ccy, dso), DT * tf);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(cx, ccy, get_semaphore(SEM0)), 1);
        cl.pop_front(1);
        co.pop_front(DT);
        noc_async_atomic_barrier();
    } else {
        const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(3), 2048);
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM0));
        if (je > 1) {
            cg.reserve_back(je - 1);
            cgo.reserve_back((je - 1) * DT);
            noc_semaphore_wait(sem, je - 1);
            noc_semaphore_set(sem, 0);
            cg.push_back(je - 1);
            cgo.push_back((je - 1) * DT);
        }
        AZ("wgath");
        cout.wait_front(DT);
        AZ("wout");
        const uint32_t r0 = cout.get_read_ptr();
        for (uint32_t i = 0; i < NG; i++) {
#ifdef ATTD_PGRP
            if (i < pg_w0 || i >= pg_w1) continue;
#endif
#ifdef ATTD_GROUPT
            const uint32_t h = i;                 // S47: group g's rows 0..NG-1 (NG = M * heads per group) of row-tile g
            const uint32_t opg = g * DT;
#else
            const uint32_t h = NG * g + i;
            const uint32_t opg = 0;
#endif
            const uint32_t ro = h < 16 ? h * 32 : 1024 + (h - 16) * 32;
            const uint32_t rs = CPT ? i * 32 : ro;   // source row in the output tile (i < NG <= 16)
            for (uint32_t d = 0; d < DT; d++) {
                noc_async_write(r0 + d * 2048 + rs, o.get_noc_addr(opg + d, ro), 32);
                noc_async_write(r0 + d * 2048 + rs + 512, o.get_noc_addr(opg + d, ro + 512), 32);
            }
        }
        noc_async_write_barrier();
        cout.pop_front(DT);
        AZ("wdone");
        // megakernel flag: bump semaphore ssem on each consumer core (runtime args after the J core x's: ssem, n, x/y pairs)
        const uint32_t ssem = get_arg_val<uint32_t>(XA + J), ncons = get_arg_val<uint32_t>(XA + J + 1);
        for (uint32_t c = 0; c < ncons; c++) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(XA + J + 2 + 2 * c), get_arg_val<uint32_t>(XA + J + 3 + 2 * c),
                                           get_semaphore(ssem)), 1);
        }
        noc_async_atomic_barrier();
    }
}
