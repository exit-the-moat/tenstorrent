// SPDX-License-Identifier: Apache-2.0
// ink2: attention bias builder, reader of one core (output tiles t0 .. t0+n of the [NH, slots] bias):
// - r_ext tile: the r tile (heads x 16 rel dims in cols 0-15) with col 16 = the head's sink logit (from the merged
//   projection row y, element S0 + h) and col 17 = 1.0, cols 18-31 zero;
// - the table PT [TBL rows x 32 bf16] (row t = [sqrt(d) P[:, t] | sqrt(d) [t == sink] | -1e30 [t masked] | 0]): the rows
//   of this core's slots read into 64-byte staging slots, then G tiles built with RISC-V word copies: row j of tile t =
//   PT[idx[32 t + j]].
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_r = 0, cb_g = 1, cb_tab = 2, cb_idx = 3, cb_stg = 4, cb_sc = 5, cb_one = 6, cb_e = 7, cb_pos = 23,
                   cb_meta_c = 24, cb_meta_w = 25;

void kernel_main() {
    constexpr uint32_t NH = get_compile_time_arg_val(0);
    constexpr uint32_t TBL = get_compile_time_arg_val(1);
    constexpr uint32_t S0 = get_compile_time_arg_val(2);       // sink element offset in y
    constexpr uint32_t RN = get_compile_time_arg_val(3);       // S7r: raw r rows from y (page RP0) + rscale, normed in the compute
    constexpr uint32_t RP0 = get_compile_time_arg_val(4);
    constexpr uint32_t BLK = get_compile_time_arg_val(5);      // ink2: > 0 = G built in blocks of BLK tiles (CBs per block)
    constexpr uint32_t GIDX = get_compile_time_arg_val(6);     // ink2: > 0 = the global decode index computed here from pos
                                                               // (GIDX = rel_extent): no per-step O(slots) index upload
    constexpr auto r_a = TensorAccessorArgs<7>();
    constexpr auto y_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    constexpr auto p_a = TensorAccessorArgs<y_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<p_a.next_compile_time_args_offset()>();
    constexpr auto q_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();   // position tensor
    const uint32_t r_addr = get_arg_val<uint32_t>(0), y_addr = get_arg_val<uint32_t>(1), p_addr = get_arg_val<uint32_t>(2),
                   i_addr = get_arg_val<uint32_t>(3), nslots = get_arg_val<uint32_t>(6);
    // S8d chunk skip: core j of nc builds logical tiles [j n / je, (j+1) n / je) of the n = nf (+1 sink) filled tiles
    const uint32_t j = get_arg_val<uint32_t>(4), nc = get_arg_val<uint32_t>(5);
    const uint32_t pos_addr = get_arg_val<uint32_t>(9), pos_page = get_arg_val<uint32_t>(10), NRT = get_arg_val<uint32_t>(11);
    const uint32_t STT = nslots / 32;
    uint32_t nf = STT, nn = STT, posv = 0;
    if (pos_addr) {
        CircularBuffer cp(cb_pos);
        cp.reserve_back(1);
        const auto ptp = TensorAccessor(q_a, pos_addr, pos_page);
        noc_async_read(ptp.get_noc_addr(0, 0), cp.get_write_ptr(), pos_page);
        noc_async_read_barrier();
        const uint32_t pos = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cp.get_write_ptr())[0];
        posv = pos;
        nf = pos / 32 + 1;
        if (nf > NRT) {
            nf = NRT;
        }
        nn = nf < STT ? nf + 1 : nf;
    }
    // ink2 GIDX: slot tiles 0 .. f0-1 lie entirely >= GIDX back (index 1024 = the zero table row: bias exactly +0); the
    // writer zero-fills them (split over all cores), the gather / matmul run only over the near tiles f0 .. nf-1 + the sink
    uint32_t f0 = 0;
    if constexpr (GIDX) {
        f0 = posv + 1 >= GIDX + 32 ? (posv + 1 - GIDX) / 32 : 0;
        nn -= f0;
    }
    const uint32_t je = nn < nc ? nn : nc;
    const uint32_t lst0 = j < je ? j * nn / je : 0, n = j < je ? (j + 1) * nn / je - lst0 : 0;
    {
        CircularBuffer mc(cb_meta_c), mw(cb_meta_w);
        mc.reserve_back(1);
        mw.reserve_back(1);
        volatile tt_l1_ptr uint32_t* a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mc.get_write_ptr());
        volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mw.get_write_ptr());
        a[0] = n; a[1] = je; a[2] = lst0; a[3] = nf; a[4] = f0;
        b[0] = n; b[1] = je; b[2] = lst0; b[3] = nf;
        b[4] = f0; b[5] = j * f0 / nc; b[6] = (j + 1) * f0 / nc - j * f0 / nc;   // far zero tiles of this core
        mc.push_back(1);
        mw.push_back(1);
    }
    if (n == 0) {
        return;
    }
    const auto r = TensorAccessor(r_a, r_addr, 2048);
    const auto y = TensorAccessor(y_a, y_addr, 2048);
    const auto pt = TensorAccessor(p_a, p_addr, 64);
    const auto ix = TensorAccessor(i_a, i_addr, nslots * 4);
    // index row of slot tile st -> 32 uint32 at dst: read from the uploaded table, or (GIDX) the decode's _idx rule for a
    // global visit: slot L-1 = sink (1026); j > pos masked (1025); distance < GIDX -> distance, else 1024 (no bias)
    auto idx_tile = [&](uint32_t st, uint32_t dst) {
        if constexpr (GIDX) {
            volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
            for (uint32_t i = 0; i < 32; i++) {
                const uint32_t jj = st * 32 + i;
                w[i] = jj == nslots - 1 ? 1026u : (jj > posv ? 1025u : (posv - jj < GIDX ? posv - jj : 1024u));
            }
        } else {
            noc_async_read(ix.get_noc_addr(0, st * 128), dst, 128);
        }
    };
    const auto sc = TensorAccessor(p_a, get_arg_val<uint32_t>(7), 4096);   // RN: rscale tile (fp32)
    const auto one = TensorAccessor(r_a, get_arg_val<uint32_t>(8), 2048);  // RN: ones tile (bf16)
    CircularBuffer cr(cb_r), cg(cb_g), ct(cb_tab), ci(cb_idx), cs(cb_stg);
    cr.reserve_back(1);
    if constexpr (!BLK) {
        cg.reserve_back(n);
    }
    ct.reserve_back(1);
    ci.reserve_back(1);
    cs.reserve_back(1);
    const uint32_t rp = cr.get_write_ptr(), tp = ct.get_write_ptr(), ip = ci.get_write_ptr(), sp = cs.get_write_ptr();
    const uint64_t zeros0 = get_noc_addr(MEM_ZEROS_BASE);
    uint32_t ep = 0;
    if constexpr (BLK) {   // ink2: r_ext (+ E / rscale / ones) first, then the G tiles block by block (same rows / copies)
        constexpr uint32_t STs = S0 / 32;
        if constexpr (RN) {
            CircularBuffer cs_(cb_sc), co_(cb_one), ce_(cb_e);
            cs_.reserve_back(1);
            co_.reserve_back(1);
            ce_.reserve_back(1);
            ep = ce_.get_write_ptr();
            for (uint32_t o = 0; o < 2048; o += 512) {
                noc_async_read(zeros0, rp + o, 512);
                noc_async_read(zeros0, ep + o, 512);
            }
            noc_async_read(sc.get_noc_addr(0, 0), cs_.get_write_ptr(), 4096);
            noc_async_read(one.get_noc_addr(0, 0), co_.get_write_ptr(), 2048);
#ifdef BB_WAIT
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(12))),
                                   get_arg_val<uint32_t>(13));
#endif
            for (uint32_t h = 0; h < NH; h++) {
                noc_async_read(r.get_noc_addr(RP0 + h / 2, (h % 2) * 512), sp + 128 + h * 64, 64);
            }
        } else {
            noc_async_read(r.get_noc_addr(0, 0), rp, 2048);
        }
        noc_async_read(y.get_noc_addr(STs, 0), sp, 64);
        noc_async_read(y.get_noc_addr(STs, 512), sp + 64, 64);
        noc_async_read_barrier();
        if constexpr (RN) {
            for (uint32_t h = 0; h < NH; h++) {
                const uint32_t d = h < 16 ? h * 32 : 1024 + (h - 16) * 32;
                noc_async_read(get_noc_addr(sp + 128 + h * 64), rp + d, 32);
            }
        } else {
            noc_async_read(zeros0, rp + 512, 512);
            noc_async_read(zeros0, rp + 1536, 512);
        }
        noc_async_read_barrier();
        const uint32_t xp = RN ? ep : rp;
        volatile tt_l1_ptr uint16_t* x16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(xp);
        volatile tt_l1_ptr uint16_t* s16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sp);
        for (uint32_t h = 0; h < NH; h++) {
            const uint32_t base = (h < 16 ? 256 : 768) + (h % 16) * 16;
            x16[base] = s16[h < 16 ? h : 32 + (h - 16)];
            x16[base + 1] = 0x3F80;
        }
        cr.push_back(1);
        if constexpr (RN) {
            CircularBuffer(cb_sc).push_back(1);
            CircularBuffer(cb_one).push_back(1);
            CircularBuffer(cb_e).push_back(1);
        }
        volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ip);
        for (uint32_t k0 = 0; k0 < n; k0 += BLK) {
            const uint32_t nb = n - k0 < BLK ? n - k0 : BLK;
            for (uint32_t k = 0; k < nb; k++) {
                const uint32_t li = lst0 + k0 + k, st = li + f0 < nf ? li + f0 : STT - 1;
                idx_tile(st, ip + k * 128);
            }
            noc_async_read_barrier();
            for (uint32_t q = 0; q < nb * 32; q++) {
                noc_async_read(pt.get_noc_addr(idx[q], 0), tp + q * 64, 64);
            }
            noc_async_read_barrier();
            cg.reserve_back(nb);
            const uint32_t g0 = cg.get_write_ptr();
            for (uint32_t k = 0; k < nb; k++) {
                for (uint32_t j = 0; j < 32; j++) {
                    const uint32_t src = tp + (k * 32 + j) * 64;
                    const uint32_t d0 = g0 + k * 2048 + (j < 16 ? 0 : 1024) + (j % 16) * 32;
                    noc_async_read(get_noc_addr(src), d0, 32);
                    noc_async_read(get_noc_addr(src + 32), d0 + 512, 32);
                }
            }
            noc_async_read_barrier();
            cg.push_back(nb);
        }
        return;
    }
    if constexpr (RN) {   // S10c: all independent reads, one barrier; gather + r rows + sink stores, barrier, push the
                          // r-norm inputs (compute starts); G copies, barrier, push G
        CircularBuffer cs_(cb_sc), co_(cb_one), ce_(cb_e);
        cs_.reserve_back(1);
        co_.reserve_back(1);
        ce_.reserve_back(1);
        const uint32_t ep2 = ce_.get_write_ptr();
        for (uint32_t o = 0; o < 2048; o += 512) {
            noc_async_read(zeros0, rp + o, 512);
            noc_async_read(zeros0, ep2 + o, 512);
        }
        noc_async_read(sc.get_noc_addr(0, 0), cs_.get_write_ptr(), 4096);
        noc_async_read(one.get_noc_addr(0, 0), co_.get_write_ptr(), 2048);
        constexpr uint32_t STs = S0 / 32;
#ifndef BB_WAIT
        for (uint32_t h = 0; h < NH; h++) {
            noc_async_read(r.get_noc_addr(RP0 + h / 2, (h % 2) * 512), sp + 128 + h * 64, 64);
        }
        noc_async_read(y.get_noc_addr(STs, 0), sp, 64);
        noc_async_read(y.get_noc_addr(STs, 512), sp + 64, 64);
#endif
        for (uint32_t k = 0; k < n; k++) {
            const uint32_t li = lst0 + k, st = li + f0 < nf ? li + f0 : STT - 1;
            idx_tile(st, ip + k * 128);
        }
#ifdef BB_WAIT
        {   // S35: static reads issued; r rows and the sink come from the projection row y (a producer)
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(12))),
                                   get_arg_val<uint32_t>(13));
            for (uint32_t h = 0; h < NH; h++) {
                noc_async_read(r.get_noc_addr(RP0 + h / 2, (h % 2) * 512), sp + 128 + h * 64, 64);
            }
            noc_async_read(y.get_noc_addr(STs, 0), sp, 64);
            noc_async_read(y.get_noc_addr(STs, 512), sp + 64, 64);
        }
#endif
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ip);
        for (uint32_t q = 0; q < n * 32; q++) {
            noc_async_read(pt.get_noc_addr(idx[q], 0), tp + q * 64, 64);
        }
        for (uint32_t h = 0; h < NH; h++) {
            const uint32_t d = h < 16 ? h * 32 : 1024 + (h - 16) * 32;
            noc_async_read(get_noc_addr(sp + 128 + h * 64), rp + d, 32);
        }
        volatile tt_l1_ptr uint16_t* e16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ep2);
        volatile tt_l1_ptr uint16_t* s16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sp);
        for (uint32_t h = 0; h < NH; h++) {
            const uint32_t base = (h < 16 ? 256 : 768) + (h % 16) * 16;
            e16[base] = s16[h < 16 ? h : 32 + (h - 16)];
            e16[base + 1] = 0x3F80;
        }
        noc_async_read_barrier();
        cr.push_back(1);
        cs_.push_back(1);
        co_.push_back(1);
        ce_.push_back(1);
        const uint32_t g0 = cg.get_write_ptr();
        for (uint32_t k = 0; k < n; k++) {
            for (uint32_t j = 0; j < 32; j++) {
                const uint32_t src = tp + (k * 32 + j) * 64;
                const uint32_t d0 = g0 + k * 2048 + (j < 16 ? 0 : 1024) + (j % 16) * 32;
                noc_async_read(get_noc_addr(src), d0, 32);
                noc_async_read(get_noc_addr(src + 32), d0 + 512, 32);
            }
        }
        noc_async_read_barrier();
        cg.push_back(n);
        return;
    }
    if constexpr (RN) {   // raw r: head h = face (h % 2) of row 0 of y tile RP0 + h / 2 -> row h, cols 0..15
        for (uint32_t o = 0; o < 2048; o += 512) {
            noc_async_read(zeros0, rp + o, 512);
        }
        CircularBuffer cs_(cb_sc), co_(cb_one), ce_(cb_e);
        cs_.reserve_back(1);
        co_.reserve_back(1);
        ce_.reserve_back(1);
        ep = ce_.get_write_ptr();
        for (uint32_t o = 0; o < 2048; o += 512) {
            noc_async_read(zeros0, ep + o, 512);
        }
        noc_async_read(sc.get_noc_addr(0, 0), cs_.get_write_ptr(), 4096);
        noc_async_read(one.get_noc_addr(0, 0), co_.get_write_ptr(), 2048);
        noc_async_read_barrier();
        for (uint32_t h = 0; h < NH; h++) {
            noc_async_read(r.get_noc_addr(RP0 + h / 2, (h % 2) * 512), sp + 128 + h * 64, 64);
        }
    } else {
        noc_async_read(r.get_noc_addr(0, 0), rp, 2048);
    }
    constexpr uint32_t ST = S0 / 32;                         // the sink values: row 0 of tile ST, cols 0 .. NH-1
    noc_async_read(y.get_noc_addr(ST, 0), sp, 64);
    noc_async_read(y.get_noc_addr(ST, 512), sp + 64, 64);
    for (uint32_t k = 0; k < n; k++) {                                      // this core's slot indices only (per tile)
        const uint32_t li = lst0 + k, st = li + f0 < nf ? li + f0 : STT - 1;
        idx_tile(st, ip + k * 128);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* idx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ip);
    for (uint32_t q = 0; q < n * 32; q++) {                    // the table rows of this core's slots -> staging (64 B each)
        noc_async_read(pt.get_noc_addr(idx[q], 0), tp + q * 64, 64);
    }
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);   // r_ext faces 1 / 3 (cols 16-31) zeroed by the NOC
    const uint32_t xp = RN ? ep : rp;                       // RN: the sink / 1.0 columns go into the separate E tile
    if constexpr (!RN) {
        noc_async_read(zeros, rp + 512, 512);
        noc_async_read(zeros, rp + 1536, 512);
    }
    noc_async_read_barrier();
    if constexpr (RN) {
        for (uint32_t h = 0; h < NH; h++) {
            const uint32_t d = h < 16 ? h * 32 : 1024 + (h - 16) * 32;
            noc_async_read(get_noc_addr(sp + 128 + h * 64), rp + d, 32);
        }
        noc_async_read_barrier();
    }
    // r_ext cols 16 / 17: the head's sink logit and 1.0 (48 stores)
    volatile tt_l1_ptr uint16_t* r16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(xp);
    volatile tt_l1_ptr uint16_t* s16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sp);
    for (uint32_t h = 0; h < NH; h++) {
        const uint32_t base = (h < 16 ? 256 : 768) + (h % 16) * 16;   // face 1 / 3, row h % 16 (uint16 index)
        r16[base] = s16[h < 16 ? h : 32 + (h - 16)];                   // y row 0: cols 0-15 face 0, 16-31 face 1 (staged at +64 B)
        r16[base + 1] = 0x3F80;
    }
    // G tiles: two 32-byte NOC copies per staged row (face 0/2 and face 1/3 of row j)
    const uint32_t g0 = cg.get_write_ptr();
    for (uint32_t k = 0; k < n; k++) {
        for (uint32_t j = 0; j < 32; j++) {
            const uint32_t src = tp + (k * 32 + j) * 64;
            const uint32_t d0 = g0 + k * 2048 + (j < 16 ? 0 : 1024) + (j % 16) * 32;
            noc_async_read(get_noc_addr(src), d0, 32);
            noc_async_read(get_noc_addr(src + 32), d0 + 512, 32);
        }
    }
    noc_async_read_barrier();
    cr.push_back(1);
    cg.push_back(n);
    if constexpr (RN) {
        CircularBuffer(cb_sc).push_back(1);
        CircularBuffer(cb_one).push_back(1);
        CircularBuffer(cb_e).push_back(1);
    }
}
