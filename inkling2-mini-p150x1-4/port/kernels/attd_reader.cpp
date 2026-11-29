// SPDX-License-Identifier: Apache-2.0
// ink2: decode attention (one token, GQA), reader of core (j, g): kv head g.
// S8b chunk skip: with a position tensor (int32 [1], absolute pos), only the filled slot tiles are read: data tiles
// 0 .. nf-1 with nf = min(pos / 32 + 1, NRT), plus the sink tile ST-1 when nf < ST (logical index nf). The n logical
// tiles are split evenly over JE = min(J, n) cores (core j: [j n / JE, (j+1) n / JE)); cores j >= JE stay idle. Without
// a position tensor (address 0) all ST tiles are read. The meta (nst, JE, lst0, nf) goes to compute (cb_mc_meta) and
// writer (cb_mw_meta).
// Loads: q (all head rows, DT tiles), ones, E, I, Sel_g (compaction), then K and the bias tiles of the core's tiles.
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

constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_b = 3, cb_one = 4, cb_e = 5, cb_i = 17, cb_sel = 20, cb_pos = 23,
                   cb_meta_c = 24, cb_meta_w = 25;

// S47 ATTD_GROUPT (verify, M queries): q / bias are [1,1,NKV*32,*] with kv group g's rows in row-tile g
#ifdef ATTD_GROUPT
#define ATTD_QPG(d) (g * DT + (d))
#define ATTD_BPG(st) (g * ST + (st))
#else
#define ATTD_QPG(d) (d)
#define ATTD_BPG(st) (st)
#endif
#ifdef ATTD_VEXACT
#include "bf8row.h"
inline uint32_t vx_eidx(uint32_t r, uint32_t c) { return (((r >> 4) * 2 + (c >> 4)) << 8) + ((r & 15) << 4) + (c & 15); }
inline uint32_t vx_roff(uint32_t r) { return ((r >> 4) * 2) * 512 + (r & 15) * 32; }   // bf16 tile: row r, cols 0-15
constexpr uint32_t VX_PB = 1025, VX_WIN = 1024;   // padding slot of block row 0 (sink tile), ring size
#endif
void kernel_main() {
    constexpr uint32_t DT = get_compile_time_arg_val(0);   // head-dim tiles (4)
    constexpr uint32_t ST = get_compile_time_arg_val(1);   // slot tiles of the cache
    constexpr uint32_t J = get_compile_time_arg_val(2);    // max chunks (cores per kv head)
    constexpr uint32_t NRT = get_compile_time_arg_val(3);  // data (ring) tiles before the sink tile
    constexpr auto q_a = TensorAccessorArgs<4>();
    constexpr auto k_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto b_a = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<b_a.next_compile_time_args_offset()>();
    constexpr auto p_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const uint32_t g = get_arg_val<uint32_t>(6), j = get_arg_val<uint32_t>(7);
    const uint32_t sel_addr = get_arg_val<uint32_t>(10);   // 0 = no compaction
    const uint32_t vw = get_arg_val<uint32_t>(11);         // 1 = V is read by the writer
    const uint32_t pos_addr = get_arg_val<uint32_t>(12), pos_page = get_arg_val<uint32_t>(13);
    // fill level
    uint32_t nf = ST, n = ST;
#ifdef ATTD_PGRP
    uint32_t pg_r0 = 0, pg_r1 = 0;   // this launch's query rows (queries pg_r0 .. pg_r1 - 1)
#endif
    if (pos_addr) {
        CircularBuffer cp(cb_pos);
        cp.reserve_back(1);
        const auto pt = TensorAccessor(p_a, pos_addr, pos_page);
        noc_async_read(pt.get_noc_addr(0, 0), cp.get_write_ptr(), pos_page);
        noc_async_read_barrier();
        uint32_t pos = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cp.get_write_ptr())[0];
#ifdef ATTD_PGRP
        {   // S60: this launch's query group (G0: the filled-tile count of query 0, G1: the rest) and its last position
            const uint32_t pg_M = get_arg_val<uint32_t>(21), pg_G = get_arg_val<uint32_t>(23);
            const auto p0t = TensorAccessor(p_a, get_arg_val<uint32_t>(19), get_arg_val<uint32_t>(20));
            noc_async_read(p0t.get_noc_addr(0, 0), cp.get_write_ptr(), get_arg_val<uint32_t>(20));
            noc_async_read_barrier();
            const uint32_t pg_p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cp.get_write_ptr())[0];
            auto nfill = [&](uint32_t pp) -> uint32_t { const uint32_t f = pp / 32 + 1; return f > NRT ? NRT : f; };
            const uint32_t f0 = nfill(pg_p0);
            uint32_t b_ = pg_M;   // first query of group 1
            for (uint32_t mm = 0; mm < pg_M; mm++) {
                if (nfill(pg_p0 + mm) != f0) { b_ = mm; break; }
            }
            pg_r0 = pg_G == 0 ? 0 : b_;
            pg_r1 = pg_G == 0 ? b_ : pg_M;
            pos = pg_r1 > pg_r0 ? pg_p0 + pg_r1 - 1 : pg_p0;
        }
#endif
        nf = pos / 32 + 1;
        if (nf > NRT) {
            nf = NRT;
        }
        n = nf < ST ? nf + 1 : nf;
    }
    AZ("rpos");
    // S8c: at least MINT tiles per active core (few tiles: fewer cores, no exchange / gather hop)
    const uint32_t mint = get_arg_val<uint32_t>(15);
    uint32_t je = n / mint;
    je = je < 1 ? 1 : (je > J ? J : je);
    const uint32_t lst0 = j < je ? j * n / je : 0, lst1 = j < je ? (j + 1) * n / je : 0;
#ifdef ATTD_PGRP
    const uint32_t nst = pg_r1 > pg_r0 ? lst1 - lst0 : 0;   // an empty group: every core idle, nothing written
#else
    const uint32_t nst = lst1 - lst0;
#endif
#ifdef ATTD_VEXACT
    // S59 (verify, local ring): the ring tiles of this core holding block slots (p0 + m) % WIN, m < M (<= 2 tiles)
    const uint32_t vxM = get_arg_val<uint32_t>(21), vxNG = get_arg_val<uint32_t>(22);
    uint32_t vx_na = 0, vx_T[2] = {0, 0}, vx_p0 = 0;
    {
        CircularBuffer cs(31);
        const auto pt = TensorAccessor(p_a, get_arg_val<uint32_t>(19), get_arg_val<uint32_t>(20));
        noc_async_read(pt.get_noc_addr(0, 0), cs.get_write_ptr(), get_arg_val<uint32_t>(20));
        noc_async_read_barrier();
        vx_p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cs.get_write_ptr())[0];
        for (uint32_t mm = 0; mm < vxM; mm++) {
            const uint32_t T = ((vx_p0 + mm) % VX_WIN) >> 5;
            if (T >= lst0 && T < lst0 + nst && T < nf && !(vx_na > 0 && vx_T[0] == T) && !(vx_na > 1 && vx_T[1] == T)) {
                vx_T[vx_na++] = T;
            }
        }
        if (vx_na == 2 && vx_T[1] < vx_T[0]) { const uint32_t t_ = vx_T[0]; vx_T[0] = vx_T[1]; vx_T[1] = t_; }
    }
#endif
    {
        CircularBuffer mc(cb_meta_c), mw(cb_meta_w);
        mc.reserve_back(1);
        mw.reserve_back(1);
        volatile tt_l1_ptr uint32_t* a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mc.get_write_ptr());
        volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mw.get_write_ptr());
        a[0] = nst; a[1] = je; a[2] = lst0; a[3] = nf;
        b[0] = nst; b[1] = je; b[2] = lst0; b[3] = nf;
#ifdef ATTD_VEXACT
        a[4] = vx_na; a[5] = vx_T[0] - lst0; a[6] = vx_T[1] - lst0;
        b[4] = vx_na; b[5] = vx_T[0] - lst0; b[6] = vx_T[1] - lst0; b[7] = vx_p0; b[8] = vxM; b[9] = vxNG;
        b[10] = vx_T[0]; b[11] = vx_T[1];
#endif
#ifdef ATTD_PGRP
        b[12] = pg_r0 * get_arg_val<uint32_t>(22); b[13] = pg_r1 * get_arg_val<uint32_t>(22);   // writer: rows (x NG)
#endif
        mc.push_back(1);
        mw.push_back(1);
    }
    if (nst == 0) {
        return;
    }
    const auto q = TensorAccessor(q_a, get_arg_val<uint32_t>(0), 2048);
    const auto kc = TensorAccessor(k_a, get_arg_val<uint32_t>(1), ATTD_KPG);
#ifdef ATTD_VEXACT
    {   // S59: K_new (the affected ring tiles with the block keys at their ring rows), score masks, query row masks
        CircularBuffer ckn(26), cmk(27), crm(28), cst(31);
        ckn.reserve_back(2 * DT);
        cmk.reserve_back(4);
        crm.reserve_back(vxM);
        const uint32_t kn0 = ckn.get_write_ptr(), mk0 = cmk.get_write_ptr(), rm0 = crm.get_write_ptr(), sg0 = cst.get_write_ptr();
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t o = 0; o < 4 * 4096; o += 512) noc_async_read(zeros, mk0 + o, 512);
        for (uint32_t o = 0; o < vxM * 2048; o += 512) noc_async_read(zeros, rm0 + o, 512);
#ifdef ATTD_K8   // ink2 S131: BF8 K: whole tiles (the padding tile once per d), rows spliced in L1 (bf8row.h)
        for (uint32_t a = 0; a < vx_na; a++)
            for (uint32_t d = 0; d < DT; d++)
                noc_async_read(kc.get_noc_addr((g * ST + vx_T[a]) * DT + d, 0), kn0 + (a * DT + d) * 1088, 1088);
        for (uint32_t d = 0; d < DT; d++)
            noc_async_read(kc.get_noc_addr((g * ST + VX_PB / 32) * DT + d, 0), sg0 + 256 + d * 1088, 1088);
        noc_async_read_barrier();
        for (uint32_t a = 0; a < vx_na; a++)
            for (uint32_t mm = 0; mm < vxM; mm++) {
                const uint32_t slot = (vx_p0 + mm) % VX_WIN;
                if ((slot >> 5) != vx_T[a]) continue;
                for (uint32_t d = 0; d < DT; d++)
                    bf8_row_l1(kn0 + (a * DT + d) * 1088, slot & 31, sg0 + 256 + d * 1088, (VX_PB + mm) & 31);
            }
#else
        for (uint32_t a = 0; a < vx_na; a++) {
            for (uint32_t d = 0; d < DT; d++) {
                noc_async_read(kc.get_noc_addr((g * ST + vx_T[a]) * DT + d, 0), kn0 + (a * DT + d) * 2048, 2048);
            }
        }
        for (uint32_t mm = 0; mm < vxM; mm++) {   // the block keys from the padding rows (64-byte aligned staging)
            const uint32_t rs = (VX_PB + mm) & 31, base = vx_roff(rs), al = base & ~63u;
            for (uint32_t d = 0; d < DT; d++) {
                const uint32_t pg = (g * ST + VX_PB / 32) * DT + d, sl = sg0 + 256 + (mm * DT + d) * 128;
                noc_async_read(kc.get_noc_addr(pg, al), sl, 64);
                noc_async_read(kc.get_noc_addr(pg, al + 512), sl + 64, 64);
            }
        }
        noc_async_read_barrier();
        for (uint32_t a = 0; a < vx_na; a++) {
            for (uint32_t mm = 0; mm < vxM; mm++) {
                const uint32_t slot = (vx_p0 + mm) % VX_WIN;
                if ((slot >> 5) != vx_T[a]) continue;
                const uint32_t rs = (VX_PB + mm) & 31, sh = vx_roff(rs) & 63u, dof = vx_roff(slot & 31);
                for (uint32_t d = 0; d < DT; d++) {
                    const uint32_t sl = sg0 + 256 + (mm * DT + d) * 128, t0 = kn0 + (a * DT + d) * 2048;
                    noc_async_read(get_noc_addr(sl + sh), t0 + dof, 32);
                    noc_async_read(get_noc_addr(sl + 64 + sh), t0 + dof + 512, 32);
                }
            }
        }
#endif
        noc_async_read_barrier();
        constexpr uint32_t ONE32 = 0x3F800000;
        constexpr uint16_t ONE16 = 0x3F80;
        for (uint32_t a = 0; a < vx_na; a++) {   // mk (new-key score columns per query row), nm = 1 - mk
            volatile tt_l1_ptr uint32_t* mk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mk0 + (2 * a) * 4096);
            volatile tt_l1_ptr uint32_t* nm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mk0 + (2 * a + 1) * 4096);
            for (uint32_t i = 0; i < 1024; i++) nm[i] = ONE32;
            for (uint32_t r = 0; r < vxM * vxNG; r++) {
                const uint32_t mq = r / vxNG;
                for (uint32_t mm = 0; mm <= mq; mm++) {
                    const uint32_t slot = (vx_p0 + mm) % VX_WIN;
                    if ((slot >> 5) != vx_T[a]) continue;
                    mk[vx_eidx(r, slot & 31)] = ONE32;
                    nm[vx_eidx(r, slot & 31)] = 0;
                }
            }
        }
        for (uint32_t mq = 0; mq < vxM; mq++) {   // query row masks (rows m*NG .. m*NG+NG-1)
            volatile tt_l1_ptr uint16_t* rm = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rm0 + mq * 2048);
            for (uint32_t r = mq * vxNG; r < (mq + 1) * vxNG; r++)
                for (uint32_t c = 0; c < 32; c++) rm[vx_eidx(r, c)] = ONE16;
        }
        ckn.push_back(2 * DT);
        cmk.push_back(4);
        crm.push_back(vxM);
    }
#endif
    const auto vc = TensorAccessor(k_a, get_arg_val<uint32_t>(2), ATTD_VPG);
    const auto bs = TensorAccessor(b_a, get_arg_val<uint32_t>(3), 2048);
    CircularBuffer cq(cb_q), ck(cb_k), cv(cb_v), cb(cb_b), co(cb_one), ce(cb_e), ci(cb_i), csel(cb_sel);
    cq.reserve_back(DT);
    co.reserve_back(1);
    ce.reserve_back(1);
    ci.reserve_back(1);
#ifndef ATTD_WAIT
    for (uint32_t d = 0; d < DT; d++) {
        noc_async_read(q.get_noc_addr(ATTD_QPG(d), 0), cq.get_write_ptr() + d * 2048, 2048);
    }
#endif
    // S10d: constants from this core's own L1 shard (arg 4): ones, E, I, Sel_g (one shard per core)
    const uint32_t cst = get_arg_val<uint32_t>(4);
#ifdef ATTD_CSRC   // ink2 S85: the constants from another AttD instance's core (args 24 / 25 = its NOC x / y): no L1 shard here
    const uint32_t csx = get_arg_val<uint32_t>(24), csy = get_arg_val<uint32_t>(25);
#define ATTD_CNA(a) get_noc_addr(csx, csy, (a))
#else
#define ATTD_CNA(a) get_noc_addr(a)
#endif
    noc_async_read(ATTD_CNA(cst), co.get_write_ptr(), 2048);
    noc_async_read(ATTD_CNA(cst + 2048), ce.get_write_ptr(), 2048);
    noc_async_read(ATTD_CNA(cst + 4096), ci.get_write_ptr(), 2048);
    if (sel_addr) {
        csel.reserve_back(1);
        noc_async_read(ATTD_CNA(cst + 6144), csel.get_write_ptr(), 2048);
    }
#ifdef ATTD_WAIT
    {   // S35: constants issued; q (q-norm), bias (biasb) and the K row of this step (kvnc) come from producers
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(17))),
                               get_arg_val<uint32_t>(18));
        for (uint32_t d = 0; d < DT; d++) {
            noc_async_read(q.get_noc_addr(ATTD_QPG(d), 0), cq.get_write_ptr() + d * 2048, 2048);
        }
    }
#endif
    // S8c: all bias tiles + the first KB slot tiles of K in the first batch, then K in batches of KB slot tiles
    const uint32_t kb = get_arg_val<uint32_t>(14);
    const uint32_t fb = get_arg_val<uint32_t>(16);   // S17: flash block (slot tiles), 0 = off; used when nst > fb
    if (fb && nst > fb) {
        noc_async_read_barrier();
        cq.push_back(DT);
        co.push_back(1);
        ce.push_back(1);
        ci.push_back(1);
        if (sel_addr) {
            csel.push_back(1);
        }
        for (uint32_t s0 = 0; s0 < nst; s0 += fb) {
            const uint32_t nb = nst - s0 < fb ? nst - s0 : fb;
            cb.reserve_back(nb);
            ck.reserve_back(nb * DT);
            const uint32_t k0 = ck.get_write_ptr(), b0 = cb.get_write_ptr();
            for (uint32_t s = 0; s < nb; s++) {
                const uint32_t li = lst0 + s0 + s, st = li < nf ? li : ST - 1;
                noc_async_read(bs.get_noc_addr(ATTD_BPG(st), 0), b0 + s * 2048, 2048);
                for (uint32_t d = 0; d < DT; d++) {
                    noc_async_read(kc.get_noc_addr((g * ST + st) * DT + d, 0), k0 + (s * DT + d) * ATTD_KPG, ATTD_KPG);
                }
            }
            noc_async_read_barrier();
            cb.push_back(nb);
            ck.push_back(nb * DT);
        }
        return;   // flash blocks: V always comes from the writer
    }
#ifdef ATTD_KRING
    // S57 (verify): K as a ring of 2 batches (kb slot tiles each): reserve / push per batch, the compute pops per slot tile
    cb.reserve_back(nst);
    const uint32_t b0 = cb.get_write_ptr();
#else
    ck.reserve_back(nst * DT);
    cb.reserve_back(nst);
    const uint32_t k0 = ck.get_write_ptr(), b0 = cb.get_write_ptr();
#endif
    for (uint32_t s = 0; s < nst; s++) {
        const uint32_t li = lst0 + s, st = li < nf ? li : ST - 1;
        noc_async_read(bs.get_noc_addr(ATTD_BPG(st), 0), b0 + s * 2048, 2048);
    }
    for (uint32_t s0 = 0; s0 < nst; s0 += kb) {
        const uint32_t s1 = s0 + kb < nst ? s0 + kb : nst;
#ifdef ATTD_KRING
        ck.reserve_back((s1 - s0) * DT);   // pushes are multiples of kb * DT in a 2 kb * DT ring: no batch straddles the wrap
        const uint32_t kq = ck.get_write_ptr();
#endif
        for (uint32_t s = s0; s < s1; s++) {
            const uint32_t li = lst0 + s, st = li < nf ? li : ST - 1;
            for (uint32_t d = 0; d < DT; d++) {
#ifdef ATTD_KRING
                noc_async_read(kc.get_noc_addr((g * ST + st) * DT + d, 0), kq + ((s - s0) * DT + d) * ATTD_KPG, ATTD_KPG);
#else
                noc_async_read(kc.get_noc_addr((g * ST + st) * DT + d, 0), k0 + (s * DT + d) * ATTD_KPG, ATTD_KPG);
#endif
            }
        }
        noc_async_read_barrier();
        if (s0 == 0) {
            cq.push_back(DT);
            co.push_back(1);
            ce.push_back(1);
            ci.push_back(1);
            if (sel_addr) {
                csel.push_back(1);
            }
            cb.push_back(nst);
        }
        ck.push_back((s1 - s0) * DT);
    }
    if (vw) {
        return;   // V is read by the writer (NOC1)
    }
    cv.reserve_back(nst * DT);
    const uint32_t v0 = cv.get_write_ptr();
    for (uint32_t s = 0; s < nst; s++) {
        const uint32_t li = lst0 + s, st = li < nf ? li : ST - 1;
        for (uint32_t d = 0; d < DT; d++) {
            noc_async_read(vc.get_noc_addr((g * ST + st) * DT + d, 0), v0 + (s * DT + d) * ATTD_VPG, ATTD_VPG);
        }
    }
    noc_async_read_barrier();
    cv.push_back(nst * DT);
}
