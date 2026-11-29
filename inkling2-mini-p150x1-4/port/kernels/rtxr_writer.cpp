// SPDX-License-Identifier: Apache-2.0
// ink2 S83 / S86 (M <= 32): Route8XR writer, the router logits + top-8 for M token rows in ONE program, rows in the tile (from ink2's
// rtx_writer.cpp). Every core (j, q): the activation tiles x_k with all M token rows (x [1, 1, M, H] bf16 in L1), its
// partial logit tile (rows = tokens) -> rows 4 t + j of part tile q on the selector (core 0), one semaphore increment.
// The selector's compute sums the KQ parts, sigmoid, + bias on rows 0 .. 4 M - 1 (the one-token packed layout once per
// token). Then token t's top-K runs on core t (t < M): it copies rows 4 t .. 4 t + 3 of the selector's s / sel tiles
// into rows 0..3 of a local staging pair (exactly the one-token packed sel tile), scans experts 0 .. E/2 - 1 here and
// E/2 .. on its reader (RTX_SPLIT), merges, renormalises and writes slots K t .. of ids / w. Every row bitwise vs the
// one-token Route8X (same matmul row, same sum / sigmoid / bias ops per element, same scan and merge).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0, cb_p = 3, cb_l = 4, cb_s = 16, cb_sel = 17, cb_w = 18, cb_ids = 19, cb_top = 21,
                   cb_stg = 24;
constexpr uint32_t SEM = 0, SEM_RDY = 1, SEM_DONE = 2, SEM_STG = 3;

inline uint32_t key(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }

inline volatile tt_l1_ptr uint32_t* row0(uint32_t base, uint32_t e) {   // packed: expert e at row e/32, column e%32
    const uint32_t j = e >> 5, c = e & 31;
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + (c >> 4) * 1024 + j * 64 + (c & 15) * 4);
}

union FU { float f; uint32_t u; };

template <uint32_t K>
inline void topk_rows(uint32_t selb, uint32_t j0, uint32_t j1, uint32_t* keys, uint32_t* ids) {
    uint32_t thr = 0;
    for (uint32_t j = j0; j < j1; j++) {
        for (uint32_t h = 0; h < 2; h++) {
            const uint32_t* rp = reinterpret_cast<const uint32_t*>(selb + h * 1024 + j * 64);
            uint32_t v[16];
#pragma GCC unroll 16
            for (uint32_t c = 0; c < 16; c++) v[c] = key(rp[c]);
            for (uint32_t c = 0; c < 16; c++) {
                const uint32_t kv = v[c];
                if (kv <= thr) continue;
                const uint32_t e = 32 * j + 16 * h + c;
                uint32_t p = K - 1;
                while (p > 0 && kv > keys[p - 1]) {
                    keys[p] = keys[p - 1];
                    ids[p] = ids[p - 1];
                    p--;
                }
                keys[p] = kv;
                ids[p] = e;
                thr = keys[K - 1];
            }
        }
    }
}

// byte offset of (row r, column half h) in an fp32 tile: rows 0-15 faces 0 / 1, rows 16-31 faces 2 / 3
inline uint32_t roff32(uint32_t r, uint32_t h) { return (r < 16 ? 0 : 2048) + h * 1024 + (r & 15) * 64; }

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t ET = get_compile_time_arg_val(1);
    constexpr uint32_t CH = get_compile_time_arg_val(2);
    constexpr uint32_t E = get_compile_time_arg_val(3);
    constexpr uint32_t K = get_compile_time_arg_val(4);
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(5);
    constexpr uint32_t KQ = get_compile_time_arg_val(6);
    constexpr uint32_t M = get_compile_time_arg_val(7);
    constexpr auto x_a = TensorAccessorArgs<8>();
    constexpr auto i_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto w_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
    const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
    const uint32_t j = get_arg_val<uint32_t>(3), sel = get_arg_val<uint32_t>(4);
    const uint32_t n0x = get_arg_val<uint32_t>(5), n0y = get_arg_val<uint32_t>(6), kb = get_arg_val<uint32_t>(7);
    const uint32_t slot = get_arg_val<uint32_t>(8), nslots = get_arg_val<uint32_t>(9);
    const uint32_t me = get_arg_val<uint32_t>(10);     // this core's scan index (>= nscan: no scan)
    const uint32_t nscan = get_arg_val<uint32_t>(11);  // scan cores: tokens me, me + nscan, ...
    // args 12 ..: NOC x / y of the scan cores 0 .. nscan-1 (selector only)
    constexpr uint32_t ST = (M + 7) / 8;               // selector tiles: token t at rows 4 (t % 8) .. of tile t / 8
    CircularBuffer cx(cb_x), cp(cb_p), cl(cb_l);
    if (me < nscan) {   // the merge flag of the reader (cleared before the reader can set it: it waits for SEM_STG first)
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(cb_top).get_write_ptr())[2 * K] = 0;
    }
    for (uint32_t k0 = 0; k0 < KT; k0 += CH) {   // rows 0 .. M-1 are the tokens
        cx.reserve_back(CH);
        const uint32_t p = cx.get_write_ptr();
        for (uint32_t k = 0; k < CH; k++) {
            if constexpr (M <= 16) {   // rows 0 .. M-1 of faces 0 / 1 (bf16 rows of 32 B; rows >= M stay stale)
                noc_async_read(xx.get_noc_addr(kb + k0 + k), p + k * 2048, M * 32);
                noc_async_read(xx.get_noc_addr(kb + k0 + k) + 512, p + k * 2048 + 512, M * 32);
            } else {
                noc_async_read(xx.get_noc_addr(kb + k0 + k), p + k * 2048, 2048);
            }
        }
        noc_async_read_barrier();
        cx.push_back(CH);
    }
    const uint32_t lb = cl.get_write_ptr();   // same local address on every core
    cp.wait_front(1);
    const uint32_t pp = cp.get_read_ptr();
    for (uint32_t t = 0; t < M; t++) {   // partial row t -> row 4 (t % 8) + j of part tile (t / 8, q) on the selector
        const uint32_t r = 4 * (t % 8) + j, u = t / 8;
        for (uint32_t h = 0; h < 2; h++) {
            noc_async_write(pp + roff32(t, h), get_noc_addr(n0x, n0y, lb + (u * KQ + slot % KQ) * 4096 + roff32(r, h)), 64);
        }
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(n0x, n0y, get_semaphore(SEM)), 1);
    noc_async_atomic_barrier();
    cp.pop_front(1);
    CircularBuffer cs(cb_s), csel(cb_sel);
    if (sel) {
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM));
        cl.reserve_back(KQ * ST);
        noc_semaphore_wait(sem, nslots);
        noc_semaphore_set(sem, 0);
        cl.push_back(KQ * ST);
        cs.wait_front(ST);
        csel.wait_front(ST);
        for (uint32_t c = 0; c < nscan; c++) {   // release the scan cores (the s / sel tiles are final)
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(12 + 2 * c), get_arg_val<uint32_t>(13 + 2 * c),
                                           get_semaphore(SEM_RDY)), 1);
        }
        noc_async_atomic_barrier();
    }
    if (me < nscan) {
        {
            volatile tt_l1_ptr uint32_t* rdy = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_RDY));
            noc_semaphore_wait(rdy, 1);
            noc_semaphore_set(rdy, 0);
        }
        const uint32_t sb_r = cs.get_read_ptr(), selb_r = csel.get_read_ptr();   // the selector addresses (same layout)
        CircularBuffer cg(cb_stg);
        const uint32_t stg = cg.get_write_ptr();
        const auto ido = TensorAccessor(i_a, get_arg_val<uint32_t>(1), K * 2);
        const auto wo = TensorAccessor(w_a, get_arg_val<uint32_t>(2), 4096);
        CircularBuffer cw(cb_w), ci(cb_ids);
        cw.reserve_back(1);
        ci.reserve_back(1);
        const uint32_t wb = cw.get_write_ptr(), ib = ci.get_write_ptr();
        uint32_t round = 0;
        for (uint32_t tok = me; tok < M; tok += nscan, round++) {
            // token tok: its rows of s / sel -> rows 0..3 of the local staging pair (s at +0, sel at +4096)
            const uint32_t u = tok / 8;
            for (uint32_t e = 0; e < ET; e++) {
                const uint32_t r = 4 * (tok % 8) + e;
                for (uint32_t h = 0; h < 2; h++) {
                    noc_async_read(get_noc_addr(n0x, n0y, sb_r + u * 4096 + roff32(r, h)), stg + roff32(e, h), 64);
                    noc_async_read(get_noc_addr(n0x, n0y, selb_r + u * 4096 + roff32(r, h)), stg + 4096 + roff32(e, h), 64);
                }
            }
            noc_async_read_barrier();
            noc_semaphore_inc(get_noc_addr(n0x, n0y, get_semaphore(SEM_DONE)), 1);   // the selector may pop its tiles
            noc_async_atomic_barrier();
            {   // hand the staged rows to the reader (second half of the scan): SEM_STG = rounds staged (a program
                // semaphore, reset at every launch, so a replay never sees a stale count)
                asm volatile("fence" ::: "memory");
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_STG)) = round + 1;
            }
            const uint32_t sb = stg, selb = stg + 4096;
            uint32_t ids[K], keys[K];
            for (uint32_t k = 0; k < K; k++) keys[k] = ids[k] = 0;
            topk_rows<K>(selb, 0, E / 64, keys, ids);
            {   // merge the top-K of the reader (experts E/2 .., higher ids: strict '>' keeps ours on ties)
                volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(cb_top).get_write_ptr());
                while (o[2 * K] == 0) {
                }
                o[2 * K] = 0;
                for (uint32_t q = 0; q < K; q++) {
                    const uint32_t kv = o[q], e = o[K + q];
                    if (kv <= keys[K - 1]) break;
                    uint32_t p = K - 1;
                    while (p > 0 && kv > keys[p - 1]) {
                        keys[p] = keys[p - 1];
                        ids[p] = ids[p - 1];
                        p--;
                    }
                    keys[p] = kv;
                    ids[p] = e;
                }
            }
            FU sum, sc, t;
            sum.f = 0.0f;
            float sv[K];
            for (uint32_t k = 0; k < K; k++) {
                t.u = *row0(sb, ids[k]);
                sv[k] = t.f;
                sum.f += t.f;
            }
            sc.u = SCALE_BITS;
            const float inv = sc.f / (sum.f + 1e-20f);
            volatile tt_l1_ptr uint16_t* ip = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ib);
            for (uint32_t k = 0; k < K; k++) {
                t.f = sv[k] * inv;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wb + k * 64) = t.u;
                ip[k] = static_cast<uint16_t>(ids[k]);
            }
            noc_async_write(ib, ido.get_noc_addr(0, tok * K * 2), K * 2);   // elements K t ..
            noc_async_write(wb, wo.get_noc_addr((tok * K) / 32, (((tok * K) % 32) >= 16 ? 2048 : 0) + ((tok * K) % 16) * 64), K * 64);
            noc_async_write_barrier();
        }
    }
    if (sel) {   // every token's rows are copied: the selector tiles may go
        volatile tt_l1_ptr uint32_t* dn = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_DONE));
        noc_semaphore_wait(dn, M);
        noc_semaphore_set(dn, 0);
        cs.pop_front(ST);
        csel.pop_front(ST);
    }
}
