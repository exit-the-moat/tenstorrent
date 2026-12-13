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
#if (defined(LMH_ROWS) && LMH_ROWS > 1) || (defined(LMH_ROW0) && LMH_ROW0 > 0)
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
#ifndef LMH_NOOUT
        const auto oo = TensorAccessor(o_a, get_arg_val<uint32_t>(2), 4096);
#endif
        CircularBuffer co(cb_out);
#ifndef LMH_ROWS
#define LMH_ROWS 1
#endif
#ifndef LMH_ROW0
#define LMH_ROW0 0
#endif
#if defined(LMH_AMAX) || defined(LMH_TOPK)
        constexpr uint32_t NC = LMH_NC, VALID = LMH_VALID;
        constexpr uint32_t R = LMH_ROWS, ROW0 = LMH_ROW0;
#endif
#ifdef LMH_AMAX
        // greedy argmax fused (ink-ep's amax_reader semantics): order-preserving uint32 keys, ties -> lower column,
        // columns >= VALID skipped; per-core best to core 0's slot array + semaphore 0; core 0 writes the
        // [key, col, 0 ...] page (ROW_MAJOR uint32 [1,1,1,16]) that pickemb reads
        uint32_t bestv[R], bcolv[R];
        for (uint32_t r = 0; r < R; r++) { bestv[r] = 0; bcolv[r] = 0xFFFFFFFFu; }
#elif defined(LMH_TOPK)
        // exact tie-breaking top-K (value desc, id asc) per row on-card -> [vals_f32[TK], ids_u32[TK]]
        constexpr uint32_t TK = LMH_TOPK;
        uint32_t tk[R][TK], tc[R][TK];
#ifdef LMH_TOPK_FAST
        for (uint32_t r = 0; r < R; r++) {
            for (uint32_t k = 0; k < TK; k++) { tk[r][k] = 0; tc[r][k] = 0xFFFFFFFFu; }
        }
        auto heap_offer = [](uint32_t* hk, uint32_t* hc, uint32_t key, uint32_t col) __attribute__((noinline)) {
            const uint32_t rk = hk[0], rc = hc[0];
            if (rc != 0xFFFFFFFFu && (key < rk || (key == rk && col >= rc))) return;
            uint32_t p = 0;
            while (true) {
                const uint32_t l = (p << 1) + 1;
                if (l >= TK) break;
                uint32_t w = l;
                const uint32_t rch = l + 1;
                if (rch < TK) {
                    const uint32_t lk = hk[l], lc = hc[l], rk2 = hk[rch], rc2 = hc[rch];
                    if (lc != 0xFFFFFFFFu && (rc2 == 0xFFFFFFFFu || rk2 < lk || (rk2 == lk && rc2 > lc))) w = rch;
                }
                const uint32_t wk = hk[w], wc = hc[w];
                if (wc == 0xFFFFFFFFu || wk < key || (wk == key && wc > col)) {
                    hk[p] = wk; hc[p] = wc;
                    p = w;
                } else {
                    break;
                }
            }
            hk[p] = key; hc[p] = col;
        };
#else
        uint32_t mnk[R], mnc[R], mni[R];
        for (uint32_t r = 0; r < R; r++) {
            for (uint32_t k = 0; k < TK; k++) { tk[r][k] = 0; tc[r][k] = 0xFFFFFFFFu; }
            mnk[r] = 0; mnc[r] = 0xFFFFFFFFu; mni[r] = 0;
        }
        auto topk_offer = [&](uint32_t r, uint32_t key, uint32_t col) {
            if (mnc[r] != 0xFFFFFFFFu && (key < mnk[r] || (key == mnk[r] && col >= mnc[r]))) return;
            const uint32_t idx = mni[r];
            tk[r][idx] = key;
            tc[r][idx] = col;
            uint32_t wk = tk[r][0], wc = tc[r][0], wi = 0;
            for (uint32_t k = 1; k < TK; k++) {
                const uint32_t ck = tk[r][k], cc = tc[r][k];
                if (wc != 0xFFFFFFFFu && (cc == 0xFFFFFFFFu || ck < wk || (ck == wk && cc > wc))) {
                    wk = ck; wc = cc; wi = k;
                }
            }
            mnk[r] = wk; mnc[r] = wc; mni[r] = wi;
        };
#endif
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
#ifndef LMH_NOOUT
            noc_async_write(co.get_read_ptr(), oo.get_noc_addr(n0 + qx), 4096);
#endif
#ifdef LMH_AMAX
            {
                const uint32_t* v = reinterpret_cast<const uint32_t*>(co.get_read_ptr());
                const uint32_t c0 = (n0 + qx) * 32;
                const uint32_t lim = (c0 + 32 <= VALID) ? 32 : (c0 < VALID ? VALID - c0 : 0);
                const uint32_t lim0 = lim < 16 ? lim : 16;
                const uint32_t lim1 = lim > 16 ? lim - 16 : 0;
                for (uint32_t r = 0; r < R; r++) {
                    const uint32_t rr = ROW0 + r;
                    const uint32_t* f0 = v + ((rr >> 4) * 2) * 256 + (rr & 15) * 16;
                    const uint32_t* f1 = f0 + 256;
                    uint32_t best = bestv[r], bcol = bcolv[r];
                    for (uint32_t i = 0; i < lim0; i++) {
                        const uint32_t bb = f0[i];
                        const uint32_t key = (bb & 0x80000000u) ? ~bb : (bb | 0x80000000u);
                        if (key > best || (key == best && (c0 + i) < bcol) || bcol == 0xFFFFFFFFu) {
                            best = key; bcol = c0 + i;
                        }
                    }
                    for (uint32_t i = 0; i < lim1; i++) {
                        const uint32_t bb = f1[i];
                        const uint32_t key = (bb & 0x80000000u) ? ~bb : (bb | 0x80000000u);
                        if (key > best || (key == best && (c0 + 16 + i) < bcol) || bcol == 0xFFFFFFFFu) {
                            best = key; bcol = c0 + 16 + i;
                        }
                    }
                    bestv[r] = best; bcolv[r] = bcol;
                }
            }
#elif defined(LMH_TOPK)
            {
                const uint32_t* v = reinterpret_cast<const uint32_t*>(co.get_read_ptr());
                const uint32_t c0 = (n0 + qx) * 32;
                const uint32_t lim = (c0 + 32 <= VALID) ? 32 : (c0 < VALID ? VALID - c0 : 0);
                const uint32_t lim0 = lim < 16 ? lim : 16;
                const uint32_t lim1 = lim > 16 ? lim - 16 : 0;
#ifdef LMH_TOPK_FAST
                for (uint32_t r = 0; r < R; r++) {
                    const uint32_t rr = ROW0 + r;
                    const uint32_t* f0 = v + ((rr >> 4) * 2) * 256 + (rr & 15) * 16;
                    const uint32_t* f1 = f0 + 256;
                    uint32_t* hk = tk[r];
                    uint32_t* hc = tc[r];
                    uint32_t mk = hk[0];
                    for (uint32_t i = 0; i < lim0; i++) {
                        const uint32_t bb = f0[i];
                        const uint32_t key = bb ^ (((uint32_t)((int32_t)bb >> 31)) | 0x80000000u);
                        if (__builtin_expect(key >= mk, 0)) {
                            heap_offer(hk, hc, key, c0 + i);
                            mk = hk[0];
                        }
                    }
                    for (uint32_t i = 0; i < lim1; i++) {
                        const uint32_t bb = f1[i];
                        const uint32_t key = bb ^ (((uint32_t)((int32_t)bb >> 31)) | 0x80000000u);
                        if (__builtin_expect(key >= mk, 0)) {
                            heap_offer(hk, hc, key, c0 + 16 + i);
                            mk = hk[0];
                        }
                    }
                }
#else
                for (uint32_t r = 0; r < R; r++) {
                    const uint32_t rr = ROW0 + r;
                    const uint32_t* f0 = v + ((rr >> 4) * 2) * 256 + (rr & 15) * 16;
                    const uint32_t* f1 = f0 + 256;
                    uint32_t mk = mnk[r], mc = mnc[r];
                    for (uint32_t i = 0; i < lim0; i++) {
                        const uint32_t bb = f0[i];
                        const uint32_t key = (bb & 0x80000000u) ? ~bb : (bb | 0x80000000u);
                        if (key > mk || mc == 0xFFFFFFFFu || (key == mk && (c0 + i) < mc)) {
                            topk_offer(r, key, c0 + i);
                            mk = mnk[r]; mc = mnc[r];
                        }
                    }
                    for (uint32_t i = 0; i < lim1; i++) {
                        const uint32_t bb = f1[i];
                        const uint32_t key = (bb & 0x80000000u) ? ~bb : (bb | 0x80000000u);
                        if (key > mk || mc == 0xFFFFFFFFu || (key == mk && (c0 + 16 + i) < mc)) {
                            topk_offer(r, key, c0 + 16 + i);
                            mk = mnk[r]; mc = mnc[r];
                        }
                    }
                }
#endif
            }
#endif
#ifndef LMH_NOOUT
            noc_async_write_barrier();
#endif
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
#elif defined(LMH_TOPK)
        const uint32_t ao = get_arg_val<uint32_t>(5), j = get_arg_val<uint32_t>(6);
        const uint32_t cnx = get_arg_val<uint32_t>(7), cny = get_arg_val<uint32_t>(8);
        constexpr uint32_t STRIDE_U32 = R * TK * 2;
        constexpr uint32_t STRIDE_B = STRIDE_U32 * 4;
        const uint32_t slots = CircularBuffer(cb_slot).get_write_ptr();
        volatile tt_l1_ptr uint32_t* sl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots);
        auto merge_slot = [&](uint32_t slot_idx) {
            uint32_t off = slot_idx * STRIDE_U32;
            for (uint32_t r = 0; r < R; r++) {
#ifdef LMH_TOPK_FAST
                uint32_t* hk = tk[r];
                uint32_t* hc = tc[r];
                uint32_t mk = hk[0];
                for (uint32_t k = 0; k < TK; k++) {
                    const uint32_t key = sl[off++];
                    const uint32_t col = sl[off++];
                    if (col == 0xFFFFFFFFu) continue;
                    if (key >= mk) {
                        heap_offer(hk, hc, key, col);
                        mk = hk[0];
                    }
                }
#else
                uint32_t mk = mnk[r], mc = mnc[r];
                for (uint32_t k = 0; k < TK; k++) {
                    const uint32_t key = sl[off++];
                    const uint32_t col = sl[off++];
                    if (col == 0xFFFFFFFFu) continue;
                    if (key > mk || mc == 0xFFFFFFFFu || (key == mk && col < mc)) {
                        topk_offer(r, key, col);
                        mk = mnk[r]; mc = mnc[r];
                    }
                }
#endif
            }
        };
        auto pack_slot = [&](uint32_t slot_idx) {
            uint32_t off = slot_idx * STRIDE_U32;
            for (uint32_t r = 0; r < R; r++) {
                for (uint32_t k = 0; k < TK; k++) {
                    sl[off++] = tk[r][k];
                    sl[off++] = tc[r][k];
                }
            }
        };
#ifdef LMH_TREE_G
        constexpr uint32_t G = LMH_TREE_G;
        constexpr uint32_t NL = (NC + G - 1) / G;
        const uint32_t lx = get_arg_val<uint32_t>(9), ly = get_arg_val<uint32_t>(10);
        const uint32_t g_id = j / G, g_off = j % G;
        const uint32_t g_sz = ((g_id + 1) * G <= NC) ? G : (NC - g_id * G);
#ifdef LMH_TOPK_FAST
        constexpr uint32_t ROW_U32 = TK * 2;
        constexpr uint32_t ROW_B = ROW_U32 * 4;
        const uint32_t s2_src_base = slots + G * STRIDE_B;
        const uint32_t s2_dst_base = s2_src_base + R * ROW_B;
        if (g_off != 0) {
            pack_slot(g_off);
            noc_async_write(slots + g_off * STRIDE_B, get_noc_addr(lx, ly, slots + g_off * STRIDE_B), STRIDE_B);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(lx, ly, get_semaphore(0)), 1);
            noc_async_atomic_barrier();
        } else {
            if (g_sz > 1) {
                volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
                noc_semaphore_wait(sem0, g_sz - 1);
                noc_semaphore_set(sem0, 0);
                for (uint32_t q = 1; q < g_sz; q++) merge_slot(q);
            }
            volatile tt_l1_ptr uint32_t* src_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s2_src_base);
            for (uint32_t r = 0; r < R; r++) {
                uint32_t off = r * ROW_U32;
                for (uint32_t k = 0; k < TK; k++) {
                    src_p[off++] = tk[r][k];
                    src_p[off++] = tc[r][k];
                }
                const uint32_t rx = get_common_arg_val<uint32_t>(2 * r);
                const uint32_t ry = get_common_arg_val<uint32_t>(2 * r + 1);
                noc_async_write(s2_src_base + r * ROW_B, get_noc_addr(rx, ry, s2_dst_base + g_id * ROW_B), ROW_B);
            }
            noc_async_write_barrier();
            for (uint32_t r = 0; r < R; r++) {
                const uint32_t rx = get_common_arg_val<uint32_t>(2 * r);
                const uint32_t ry = get_common_arg_val<uint32_t>(2 * r + 1);
                noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(1)), 1);
            }
            noc_async_atomic_barrier();
        }
        if (j < R) {
            volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
            noc_semaphore_wait(sem1, NL);
            noc_semaphore_set(sem1, 0);
            uint32_t fk[TK], fc[TK];
            for (uint32_t k = 0; k < TK; k++) { fk[k] = 0; fc[k] = 0xFFFFFFFFu; }
            volatile tt_l1_ptr uint32_t* dst_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s2_dst_base);
            uint32_t mk = 0;
            for (uint32_t q = 0; q < NL; q++) {
                uint32_t off = q * ROW_U32;
                for (uint32_t k = 0; k < TK; k++) {
                    const uint32_t key = dst_p[off++];
                    const uint32_t col = dst_p[off++];
                    if (col == 0xFFFFFFFFu) continue;
                    if (key >= mk) {
                        heap_offer(fk, fc, key, col);
                        mk = fk[0];
                    }
                }
            }
            for (uint32_t a = 0; a < TK; a++) {
                uint32_t bi = a;
                for (uint32_t b = a + 1; b < TK; b++) {
                    if (fc[b] != 0xFFFFFFFFu &&
                        (fc[bi] == 0xFFFFFFFFu || fk[b] > fk[bi] ||
                         (fk[b] == fk[bi] && fc[b] < fc[bi]))) {
                        bi = b;
                    }
                }
                if (bi != a) {
                    uint32_t tk_ = fk[a]; fk[a] = fk[bi]; fk[bi] = tk_;
                    uint32_t tc_ = fc[a]; fc[a] = fc[bi]; fc[bi] = tc_;
                }
            }
            for (uint32_t k = 0; k < TK; k++) {
                const uint32_t key = fk[k];
                const uint32_t f32_bits = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
                dst_p[k] = f32_bits;
                dst_p[TK + k] = fc[k];
            }
            const auto out = TensorAccessor(TensorAccessorArgs<o_a.next_compile_time_args_offset()>(), ao, ROW_B);
            noc_async_write(s2_dst_base, out.get_noc_addr(j), ROW_B);
            noc_async_write_barrier();
        }
#else
        if (g_off != 0) {
            pack_slot(g_off);
            noc_async_write(slots + g_off * STRIDE_B, get_noc_addr(lx, ly, slots + g_off * STRIDE_B), STRIDE_B);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(lx, ly, get_semaphore(0)), 1);
            noc_async_atomic_barrier();
        } else {
            if (g_sz > 1) {
                volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
                noc_semaphore_wait(sem0, g_sz - 1);
                noc_semaphore_set(sem0, 0);
                for (uint32_t q = 1; q < g_sz; q++) merge_slot(q);
            }
            if (j != 0) {
                const uint32_t s2 = G + g_id;
                pack_slot(s2);
                noc_async_write(slots + s2 * STRIDE_B, get_noc_addr(cnx, cny, slots + s2 * STRIDE_B), STRIDE_B);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(cnx, cny, get_semaphore(1)), 1);
                noc_async_atomic_barrier();
            } else {
                if constexpr (NL > 1) {
                    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
                    noc_semaphore_wait(sem1, NL - 1);
                    noc_semaphore_set(sem1, 0);
                    for (uint32_t q = 1; q < NL; q++) merge_slot(G + q);
                }
                constexpr uint32_t PAGE_B = TK * 8;
                const auto out = TensorAccessor(TensorAccessorArgs<o_a.next_compile_time_args_offset()>(), ao, PAGE_B);
                for (uint32_t r = 0; r < R; r++) {
                    for (uint32_t a = 0; a < TK; a++) {
                        uint32_t bi = a;
                        for (uint32_t b = a + 1; b < TK; b++) {
                            if (tc[r][b] != 0xFFFFFFFFu &&
                                (tc[r][bi] == 0xFFFFFFFFu || tk[r][b] > tk[r][bi] ||
                                 (tk[r][b] == tk[r][bi] && tc[r][b] < tc[r][bi]))) {
                                bi = b;
                            }
                        }
                        if (bi != a) {
                            uint32_t tk_ = tk[r][a]; tk[r][a] = tk[r][bi]; tk[r][bi] = tk_;
                            uint32_t tc_ = tc[r][a]; tc[r][a] = tc[r][bi]; tc[r][bi] = tc_;
                        }
                    }
                    const uint32_t row_off = r * TK * 2;
                    for (uint32_t k = 0; k < TK; k++) {
                        const uint32_t key = tk[r][k];
                        const uint32_t f32_bits = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
                        sl[row_off + k] = f32_bits;
                        sl[row_off + TK + k] = tc[r][k];
                    }
                }
                for (uint32_t r = 0; r < R; r++) noc_async_write(slots + r * PAGE_B, out.get_noc_addr(r), PAGE_B);
                noc_async_write_barrier();
            }
        }
#endif
#else
        if (j != 0) {
            pack_slot(j);
            noc_async_write(slots + j * STRIDE_B, get_noc_addr(cnx, cny, slots + j * STRIDE_B), STRIDE_B);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(cnx, cny, get_semaphore(0)), 1);
            noc_async_atomic_barrier();
        } else {
            if constexpr (NC > 1) {
                volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
                noc_semaphore_wait(sem, NC - 1);
                noc_semaphore_set(sem, 0);
            }
            for (uint32_t q = 1; q < NC; q++) merge_slot(q);
            constexpr uint32_t PAGE_B = TK * 8;
            const auto out = TensorAccessor(TensorAccessorArgs<o_a.next_compile_time_args_offset()>(), ao, PAGE_B);
            for (uint32_t r = 0; r < R; r++) {
                for (uint32_t a = 0; a < TK; a++) {
                    uint32_t bi = a;
                    for (uint32_t b = a + 1; b < TK; b++) {
                        if (tc[r][b] != 0xFFFFFFFFu &&
                            (tc[r][bi] == 0xFFFFFFFFu || tk[r][b] > tk[r][bi] ||
                             (tk[r][b] == tk[r][bi] && tc[r][b] < tc[r][bi]))) {
                            bi = b;
                        }
                    }
                    if (bi != a) {
                        uint32_t tk_ = tk[r][a]; tk[r][a] = tk[r][bi]; tk[r][bi] = tk_;
                        uint32_t tc_ = tc[r][a]; tc[r][a] = tc[r][bi]; tc[r][bi] = tc_;
                    }
                }
                const uint32_t row_off = r * TK * 2;
                for (uint32_t k = 0; k < TK; k++) {
                    const uint32_t key = tk[r][k];
                    const uint32_t f32_bits = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
                    sl[row_off + k] = f32_bits;
                    sl[row_off + TK + k] = tc[r][k];
                }
            }
            for (uint32_t r = 0; r < R; r++) noc_async_write(slots + r * PAGE_B, out.get_noc_addr(r), PAGE_B);
            noc_async_write_barrier();
        }
#endif
#endif
    }
}
