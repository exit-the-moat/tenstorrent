// SPDX-License-Identifier: Apache-2.0
// ink2-small: LM head logits[n] = x @ head[:, n] with the head stored N-major (head^T [V, H] BF8 TILE: the KT tiles of
// one output tile are consecutive pages). Core: output tiles n0 .. n0 + nn - 1. ROLE 0 (reader): x tiles once, then
// the first KT/2 weight tiles of each output tile; ROLE 1 (writer): the second KT/2, then writes the logit tiles.
// Each RISC reads runs of consecutive pages (all 8 banks per NOC; ExpertMM4 S10 finding).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_w2 = 2, cb_slot = 3, cb_out = 16;

#ifndef LMH_AF
#define LMH_AF 56
#endif
void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t BK = get_compile_time_arg_val(2);   // weight tiles per CB push
    constexpr uint32_t TB = get_compile_time_arg_val(3);   // weight tile bytes (BF8: 1088)
    constexpr auto x_a = TensorAccessorArgs<4>();
    constexpr auto w_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    const uint32_t n0 = get_arg_val<uint32_t>(3), nn = get_arg_val<uint32_t>(4);
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(1), TB);
    constexpr uint32_t HALF = KT / 2;
    if constexpr (ROLE == 0) {
        const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
        CircularBuffer cx(cb_x);
        cx.reserve_back(KT);
        for (uint32_t k = 0; k < KT; k++) {   // row 0 only (face 0 / face 1 halves): the other rows feed unused output rows
            const uint64_t src = xx.get_noc_addr(k);
#if defined(LMH_ROWS) && LMH_ROWS > 1
            noc_async_read(src, cx.get_write_ptr() + k * 2048, 2048);   // S62: all token rows (rows are independent)
#else
            noc_async_read(src, cx.get_write_ptr() + k * 2048, 32);
            noc_async_read(src + 512, cx.get_write_ptr() + k * 2048 + 512, 32);
#endif
        }
        noc_async_read_barrier();
        cx.push_back(KT);
    }
    CircularBuffer cw(ROLE == 0 ? cb_w : cb_w2);
    const uint32_t k0 = ROLE == 0 ? 0 : HALF;
#ifdef LMH_PIPE
    {
        constexpr uint32_t RING = 4;   // the CB holds 4 * BK pages
        const uint32_t base = cw.get_write_ptr();
        uint32_t g = 0;
        for (uint32_t q = 0; q < nn; q++) {
            const uint32_t page0 = (n0 + q) * KT + k0;
            for (uint32_t b = 0; b < HALF; b += BK, g++) {
                cw.reserve_back(2 * BK);   // this block + the one still in flight
                const uint32_t p = base + (g % RING) * BK * TB;
                noc_async_read_set_trid(1 + g % 2);
                for (uint32_t i = 0; i < BK; i++) noc_async_read(ww.get_noc_addr(page0 + b + i), p + i * TB, TB);
                if (g > 0) {
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                    noc_async_read_barrier_with_trid(1 + (g - 1) % 2);
                    cw.push_back(BK);
                }
            }
        }
        noc_async_read_barrier();
        noc_async_read_set_trid(0);
        if (g > 0) cw.push_back(BK);
    }
#elif defined(LMH_OWN)
    {   // one contiguous page run per RISC: reader logit tiles [0, na), writer [na, nn), all KT pages each
        const uint32_t na = (((nn * LMH_AF + 50) / 100) > (nn + 1) / 2 ? ((nn * LMH_AF + 50) / 100) : (nn + 1) / 2);
        const uint32_t qa = ROLE == 0 ? 0 : na, qb = ROLE == 0 ? na : nn;
        (void)k0;
#if defined(LMH_BANK)
        // bsfp4 S24 LMH_BANK: page p of the interleaved head sits in bank p % 8 at offset (p / 8) * TB (TB = 1088 is
        // 64-B aligned), and KT % 8 == 0, so a logit tile's pages kt = b, b + 8, ... are contiguous in bank b: 8 reads
        // of KT / 8 pages (9.8 KB) per tile instead of KT reads of one 1088-B tile. CB position of tile kt:
        // (kt % 8) * (KT / 8) + kt / 8; the compute feeds them in kt order (same sums, bitwise). The next tile's reads
        // are issued before the previous tile's push (2 tiles per CB, trids 1 / 2; the waited trid always has a later
        // command issued after it).
        static_assert(KT % NUM_DRAM_BANKS == 0, "LMH_BANK needs KT % banks == 0");
        constexpr uint32_t J = KT / NUM_DRAM_BANKS;
        const uint32_t base = cw.get_write_ptr();
        uint32_t g = 0;
        for (uint32_t q = qa; q < qb; q++, g++) {
            const uint32_t page0 = (n0 + q) * KT;
            cw.reserve_back(2 * KT);   // this tile + the one still in flight
            const uint32_t p = base + (g % 2) * KT * TB;
            noc_async_read_set_trid(1 + g % 2);
            for (uint32_t b = 0; b < NUM_DRAM_BANKS; b++) noc_async_read(ww.get_noc_addr(page0 + b), p + b * J * TB, J * TB);
            if (g > 0) {
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                noc_async_read_barrier_with_trid(1 + (g - 1) % 2);
                cw.push_back(KT);
            }
        }
        noc_async_read_barrier();
        noc_async_read_set_trid(0);
        if (g > 0) cw.push_back(KT);
#elif defined(LMH_OWNP)
        constexpr uint32_t RING = 4;
        const uint32_t base = cw.get_write_ptr();
        uint32_t g = 0;
        for (uint32_t q = qa; q < qb; q++) {
            const uint32_t page0 = (n0 + q) * KT;
            for (uint32_t b = 0; b < KT; b += BK, g++) {
                cw.reserve_back(2 * BK);
                const uint32_t p = base + (g % RING) * BK * TB;
                noc_async_read_set_trid(1 + g % 2);
                for (uint32_t i = 0; i < BK; i++) noc_async_read(ww.get_noc_addr(page0 + b + i), p + i * TB, TB);
                if (g > 0) {
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                    noc_async_read_barrier_with_trid(1 + (g - 1) % 2);
                    cw.push_back(BK);
                }
            }
        }
        noc_async_read_barrier();
        noc_async_read_set_trid(0);
        if (g > 0) cw.push_back(BK);
#else
        for (uint32_t q = qa; q < qb; q++) {
            const uint32_t page0 = (n0 + q) * KT;
            for (uint32_t b = 0; b < KT; b += BK) {
                cw.reserve_back(BK);
                const uint32_t p = cw.get_write_ptr();
                for (uint32_t i = 0; i < BK; i++) noc_async_read(ww.get_noc_addr(page0 + b + i), p + i * TB, TB);
                noc_async_read_barrier();
                cw.push_back(BK);
            }
        }
#endif
    }
#else
    for (uint32_t q = 0; q < nn; q++) {
        const uint32_t page0 = (n0 + q) * KT + k0;
        for (uint32_t b = 0; b < HALF; b += BK) {
            cw.reserve_back(BK);
            const uint32_t p = cw.get_write_ptr();
            for (uint32_t i = 0; i < BK; i++) noc_async_read(ww.get_noc_addr(page0 + b + i), p + i * TB, TB);
            noc_async_read_barrier();
            cw.push_back(BK);
        }
    }
#endif
    if constexpr (ROLE == 1) {
        const auto oo = TensorAccessor(o_a, get_arg_val<uint32_t>(2), 4096);
        CircularBuffer co(cb_out);
#ifdef LMH_AMAX
        // greedy argmax fused (ink2's amax_reader semantics): order-preserving uint32 keys, ties -> lower column,
        // columns >= VALID skipped; per-core best to core 0's slot array + semaphore 0; core 0 writes the
        // [key, col, 0 ...] page (ROW_MAJOR uint32 [1,1,1,16]) that pickemb reads
        constexpr uint32_t NC = LMH_NC, VALID = LMH_VALID;
#ifndef LMH_ROWS
#define LMH_ROWS 1
#endif
        constexpr uint32_t R = LMH_ROWS;   // S62: one (best, col) per token row
        uint32_t bestv[R], bcolv[R];
        for (uint32_t r = 0; r < R; r++) { bestv[r] = 0; bcolv[r] = 0xFFFFFFFFu; }
#endif
#ifdef LMH_OWN
        const uint32_t na = (((nn * LMH_AF + 50) / 100) > (nn + 1) / 2 ? ((nn * LMH_AF + 50) / 100) : (nn + 1) / 2);
#endif
        for (uint32_t qq = 0; qq < nn; qq++) {
#ifdef LMH_OWN
            const uint32_t nb = nn - na;   // compute order A0 B0 ... A(nb-1) B(nb-1), then A nb .. na-1
            const uint32_t qx = qq < 2 * nb ? (qq % 2 == 0 ? qq / 2 : na + qq / 2) : nb + (qq - 2 * nb);
#else
            const uint32_t qx = qq;
#endif
            co.wait_front(1);
            noc_async_write(co.get_read_ptr(), oo.get_noc_addr(n0 + qx), 4096);
#ifdef LMH_AMAX
            {
                const uint32_t* v = reinterpret_cast<const uint32_t*>(co.get_read_ptr());
                const uint32_t c0 = (n0 + qx) * 32;
                for (uint32_t r = 0; r < R; r++) {
                    const uint32_t rb = ((r >> 4) * 2) * 256 + (r & 15) * 16;   // row r: faces (r/16)*2, +1
                    uint32_t& best = bestv[r];
                    uint32_t& bcol = bcolv[r];
                    for (uint32_t i = 0; i < 32; i++) {
                        const uint32_t col = c0 + i;
                        if (col >= VALID) break;
                        const uint32_t bb = v[rb + (i < 16 ? i : 256 + (i - 16))];   // face (r/16)*2 row r, then face +1
                        const uint32_t key = (bb & 0x80000000u) ? ~bb : (bb | 0x80000000u);
                        if (bcol == 0xFFFFFFFFu || key > best || (key == best && col < bcol)) {
                            best = key;
                            bcol = col;
                        }
                    }
                }
            }
#endif
            noc_async_write_barrier();
            co.pop_front(1);
        }
#ifdef LMH_AMAX
        const uint32_t ao = get_arg_val<uint32_t>(5), j = get_arg_val<uint32_t>(6);
        const uint32_t cnx = get_arg_val<uint32_t>(7), cny = get_arg_val<uint32_t>(8);
        const uint32_t slots = CircularBuffer(cb_slot).get_write_ptr();   // NC x R x 16 B, same address on every core
        volatile tt_l1_ptr uint32_t* sl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots);
        if (j != 0) {
            for (uint32_t r = 0; r < R; r++) {
                sl[(j * R + r) * 4] = bestv[r];
                sl[(j * R + r) * 4 + 1] = bcolv[r];
            }
            noc_async_write(slots + j * R * 16, get_noc_addr(cnx, cny, slots + j * R * 16), R * 16);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(cnx, cny, get_semaphore(0)), 1);
            noc_async_atomic_barrier();
        } else {
            if constexpr (NC > 1) {
                volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
                noc_semaphore_wait(sem, NC - 1);
                noc_semaphore_set(sem, 0);
            }
            const auto out = TensorAccessor(TensorAccessorArgs<o_a.next_compile_time_args_offset()>(), ao, 64);
            for (uint32_t r = 0; r < R; r++) {
                uint32_t& best = bestv[r];
                uint32_t& bcol = bcolv[r];
                for (uint32_t q = 1; q < NC; q++) {
                    const uint32_t key = sl[(q * R + r) * 4], col = sl[(q * R + r) * 4 + 1];
                    if (col == 0xFFFFFFFFu) continue;
                    if (bcol == 0xFFFFFFFFu || key > best || (key == best && col < bcol)) {
                        best = key;
                        bcol = col;
                    }
                }
            }
            for (uint32_t r = 0; r < R; r++) {   // own slot area (row r at r * 64 B) reused for the output pages
                const uint32_t b_ = bestv[r], c_ = bcolv[r];
                for (uint32_t i = 0; i < 16; i++) sl[r * 16 + i] = 0;
                sl[r * 16] = b_;
                sl[r * 16 + 1] = c_;
            }
            for (uint32_t r = 0; r < R; r++) noc_async_write(slots + r * 64, out.get_noc_addr(r), 64);
            noc_async_write_barrier();
        }
#endif
    }
}
