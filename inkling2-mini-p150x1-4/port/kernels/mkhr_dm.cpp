// SPDX-License-Identifier: Apache-2.0
// ink2: DSpark Markov step head for S stream rows at once (from mkh_dm.cpp). One Markov step of S streams:
//   logits[s, n] = x[s] @ Wcat[:, n], x row s = [latent_s (256) | 1, 0 x 31 | one-hot (stream s, row i) over S tiles]
//   KT = 9 + S tiles: k tiles 0..8 from Wf (N-major, KTW = 10 tiles per n: [fold_w^T; fold_b; 0; unused]),
//   k tile 9 + t from the BASE tensor [32 S, V] TILE, tile (t, n) = page t * NT + n (stream t's 32-row block, its rows
//   0..6 = the draft's base logits). x row s has its one-hot only in tile 9 + s, so row s adds stream s's base row i.
//   Fused greedy argmax per row over the first VALID columns; output page (= the Markov step) of the amax tensor
//   [1,1,8,16] uint32: words 2 s / 2 s + 1 = key / column of stream s (S <= 8).
// ROLE 0 (reader): the S rows of x (full tiles), then logit tiles [0, na); ROLE 1 (writer): tiles [na, nn) + argmax.
// Runtime args: 0 x, 1 Wf, 2 (unused), 3 n0, 4 nn, 5 amax pages, 6 core index j, 7/8 core 0 noc x/y, 9 base, 10 page.
// Defines: LMH_NC, LMH_VALID, MKR_S (rows), MKR_NT (tiles per base row block = V / 32).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_w2 = 2, cb_slot = 3, cb_out = 16;
constexpr uint32_t KTW = 10;

#ifndef LMH_AF
#define LMH_AF 56
#endif
void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t BK = get_compile_time_arg_val(2);
    constexpr uint32_t TB = get_compile_time_arg_val(3);
    constexpr auto x_a = TensorAccessorArgs<4>();
    constexpr auto w_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto am_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto b_a = TensorAccessorArgs<am_a.next_compile_time_args_offset()>();
    constexpr uint32_t NC = LMH_NC, VALID = LMH_VALID, S = MKR_S, NT = MKR_NT;
    const uint32_t n0 = get_arg_val<uint32_t>(3), nn = get_arg_val<uint32_t>(4);
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(1), TB);
    const auto bb = TensorAccessor(b_a, get_arg_val<uint32_t>(9), TB);
    if constexpr (ROLE == 0) {
        const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
        CircularBuffer cx(cb_x);
        cx.reserve_back(KT);
        for (uint32_t k = 0; k < KT; k++) {
            noc_async_read(xx.get_noc_addr(k), cx.get_write_ptr() + k * 2048, 2048);
        }
        noc_async_read_barrier();
        cx.push_back(KT);
    }
    CircularBuffer cw(ROLE == 0 ? cb_w : cb_w2);
    const uint32_t na = (((nn * LMH_AF + 50) / 100) > (nn + 1) / 2 ? ((nn * LMH_AF + 50) / 100) : (nn + 1) / 2);
    const uint32_t qa = ROLE == 0 ? 0 : na, qb = ROLE == 0 ? na : nn;
    for (uint32_t q = qa; q < qb; q++) {
        const uint32_t page0 = (n0 + q) * KTW;
        for (uint32_t b = 0; b < KT; b += BK) {
            cw.reserve_back(BK);
            const uint32_t p = cw.get_write_ptr();
            for (uint32_t i = 0; i < BK; i++) {
                const uint32_t kk = b + i;
                if (kk >= 9) noc_async_read(bb.get_noc_addr((kk - 9) * NT + n0 + q), p + i * TB, TB);
                else noc_async_read(ww.get_noc_addr(page0 + kk), p + i * TB, TB);
            }
            noc_async_read_barrier();
            cw.push_back(BK);
        }
    }
    if constexpr (ROLE == 1) {
        CircularBuffer co(cb_out);
        uint32_t best[S], bcol[S];
        for (uint32_t r = 0; r < S; r++) {
            best[r] = 0;
            bcol[r] = 0xFFFFFFFFu;
        }
        const uint32_t nb = nn - na;
        for (uint32_t qq = 0; qq < nn; qq++) {
            const uint32_t qx = qq < 2 * nb ? (qq % 2 == 0 ? qq / 2 : na + qq / 2) : nb + (qq - 2 * nb);
            co.wait_front(1);
            const uint32_t* v = reinterpret_cast<const uint32_t*>(co.get_read_ptr());
            const uint32_t c0 = (n0 + qx) * 32;
            for (uint32_t r = 0; r < S; r++) {
                for (uint32_t i = 0; i < 32; i++) {
                    const uint32_t col = c0 + i;
                    if (col >= VALID) break;
                    const uint32_t bt = v[i < 16 ? r * 16 + i : 256 + r * 16 + (i - 16)];
                    const uint32_t key = (bt & 0x80000000u) ? ~bt : (bt | 0x80000000u);
                    if (bcol[r] == 0xFFFFFFFFu || key > best[r] || (key == best[r] && col < bcol[r])) {
                        best[r] = key;
                        bcol[r] = col;
                    }
                }
            }
            co.pop_front(1);
        }
        const uint32_t ao = get_arg_val<uint32_t>(5), j = get_arg_val<uint32_t>(6);
        const uint32_t cnx = get_arg_val<uint32_t>(7), cny = get_arg_val<uint32_t>(8);
        const uint32_t slots = CircularBuffer(cb_slot).get_write_ptr();
        volatile tt_l1_ptr uint32_t* sl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots);
        if (j != 0) {
            for (uint32_t r = 0; r < S; r++) {
                sl[j * 16 + 2 * r] = best[r];
                sl[j * 16 + 2 * r + 1] = bcol[r];
            }
            noc_async_write(slots + j * 64, get_noc_addr(cnx, cny, slots + j * 64), 64);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(cnx, cny, get_semaphore(0)), 1);
            noc_async_atomic_barrier();
        } else {
            if constexpr (NC > 1) {
                volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
                noc_semaphore_wait(sem, NC - 1);
                noc_semaphore_set(sem, 0);
            }
            for (uint32_t q = 1; q < NC; q++) {
                for (uint32_t r = 0; r < S; r++) {
                    const uint32_t key = sl[q * 16 + 2 * r], col = sl[q * 16 + 2 * r + 1];
                    if (col == 0xFFFFFFFFu) continue;
                    if (bcol[r] == 0xFFFFFFFFu || key > best[r] || (key == best[r] && col < bcol[r])) {
                        best[r] = key;
                        bcol[r] = col;
                    }
                }
            }
            for (uint32_t i = 0; i < 16; i++) sl[i] = 0;
            for (uint32_t r = 0; r < S; r++) {
                sl[2 * r] = best[r];
                sl[2 * r + 1] = bcol[r];
            }
            const auto out = TensorAccessor(am_a, ao, 64);
            noc_async_write(slots, out.get_noc_addr(get_arg_val<uint32_t>(10)), 64);   // page = the Markov step
            noc_async_write_barrier();
        }
    }
}
