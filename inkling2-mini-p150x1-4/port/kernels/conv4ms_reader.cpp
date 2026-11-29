// SPDX-License-Identifier: Apache-2.0
// ink2 S105 Conv4MS reader: Conv4M (bsfp4 S54 conv4m_reader) for S streams x R tokens in ONE tile per 32 channels.
// Stream s's token t is tile row s R + t (stream-major, as the shared 32-row activations); every stream has its own row
// buffer E_s (rows 0..R+2: h3, h2, h1, x_0..x_{R-1}, deferred commit: history = old E_s rows c_s..c_s+2, c_s = cidx_s[0]).
// The operand tiles get row s R + t = token (s, t)'s one-token operands, so the UNCHANGED elementwise compute
// (conv4r_compute, all rows) gives every row bitwise equal to the one-stream Conv4M (and the one-token conv steps):
//   x rows 0..SR-1 = the shared x rows xrb..xrb+SR-1; E_s new rows 0..2 = old E_s rows c_s..c_s+2, rows 3.. = x rows of s
//   (fp32, bf16 << 16 exact); H1 / H2 / H3 row sR+t = E_s new rows t+2 / t+1 / t; taps row 0 replicated over SR rows;
//   MODE 1: cb 8 = residual rows arb..arb+SR-1.
// runtime args: i0, n, x, -, -, t0, t1, t2, t3, xp0, res, xrb, arb, then S E addresses, then S cidx addresses.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_h1 = 1, cb_h2 = 2, cb_h3 = 3, cb_t0 = 4, cb_8 = 8, cb_e = 19, cb_c = 20;

inline uint32_t roff(uint32_t r, uint32_t ROW, uint32_t FACE) { return (r >> 4) * 2 * FACE + (r & 15) * ROW; }

// rows rb .. rb+N-1 of a tile (any face) -> local rows 0 .. N-1 (any face)
template <typename A>
inline void read_rows32(const A& acc, uint32_t page, uint32_t rb, uint32_t N, uint32_t ROW, uint32_t FACE, uint32_t dst) {
    for (uint32_t h = 0; h < 2; h++) {
        for (uint32_t r = 0; r < N;) {
            const uint32_t sr = rb + r, dr = r;
            uint32_t seg = N - r;
            if (seg > 16 - (sr & 15)) seg = 16 - (sr & 15);
            if (seg > 16 - (dr & 15)) seg = 16 - (dr & 15);
            noc_async_read(acc.get_noc_addr(page, roff(sr, ROW, FACE) + h * FACE), dst + roff(dr, ROW, FACE) + h * FACE, seg * ROW);
            r += seg;
        }
    }
}

inline void zero_cb(uint32_t cb, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    const uint32_t p = CircularBuffer(cb).get_write_ptr();
    for (uint32_t o = 0; o < bytes; o += 512) noc_async_read(zeros, p + o, bytes - o < 512 ? bytes - o : 512);
}
// fp32 tile row sr -> row dr (any faces)
inline void row32(uint32_t src, uint32_t sr, uint32_t dst, uint32_t dr) {
    noc_async_read(get_noc_addr(src + roff(sr, 64, 1024)), dst + roff(dr, 64, 1024), 64);
    noc_async_read(get_noc_addr(src + roff(sr, 64, 1024) + 1024), dst + roff(dr, 64, 1024) + 1024, 64);
}

// N contiguous fp32 rows sr.. -> dr.. (local, split at the 16-row face boundaries of both tiles)
inline void rows32(uint32_t src, uint32_t sr, uint32_t dst, uint32_t dr, uint32_t N) {
    for (uint32_t r = 0; r < N;) {
        uint32_t seg = N - r;
        if (seg > 16 - ((sr + r) & 15)) seg = 16 - ((sr + r) & 15);
        if (seg > 16 - ((dr + r) & 15)) seg = 16 - ((dr + r) & 15);
        for (uint32_t h = 0; h < 2; h++)
            noc_async_read(get_noc_addr(src + roff(sr + r, 64, 1024) + h * 1024), dst + roff(dr + r, 64, 1024) + h * 1024, seg * 64);
        r += seg;
    }
}

void kernel_main() {
    constexpr uint32_t X_F32 = get_compile_time_arg_val(0);
    constexpr uint32_t R = get_compile_time_arg_val(1);
    constexpr uint32_t MODE = get_compile_time_arg_val(2);   // 0 static (cr), 1 res
    constexpr uint32_t R_F32 = get_compile_time_arg_val(3);
    constexpr uint32_t S = get_compile_time_arg_val(4);
    constexpr uint32_t SR = S * R;
    constexpr auto x_a = TensorAccessorArgs<5>();
    constexpr auto e_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto c_a = TensorAccessorArgs<e_a.next_compile_time_args_offset()>();
    constexpr auto t0_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto t1_a = TensorAccessorArgs<t0_a.next_compile_time_args_offset()>();
    constexpr auto t2_a = TensorAccessorArgs<t1_a.next_compile_time_args_offset()>();
    constexpr auto t3_a = TensorAccessorArgs<t2_a.next_compile_time_args_offset()>();
    constexpr auto r_a = TensorAccessorArgs<t3_a.next_compile_time_args_offset()>();
    constexpr uint32_t XTB = X_F32 ? 4096 : 2048, XFACE = X_F32 ? 1024 : 512, XROW = X_F32 ? 64 : 32;
    constexpr uint32_t RTB = R_F32 ? 4096 : 2048, RFACE = R_F32 ? 1024 : 512, RROW = R_F32 ? 64 : 32;
    const uint32_t i0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto x = TensorAccessor(x_a, get_arg_val<uint32_t>(2), XTB);
    const auto t0 = TensorAccessor(t0_a, get_arg_val<uint32_t>(5), 4096);
    const auto t1 = TensorAccessor(t1_a, get_arg_val<uint32_t>(6), 4096);
    const auto t2 = TensorAccessor(t2_a, get_arg_val<uint32_t>(7), 4096);
    const auto t3 = TensorAccessor(t3_a, get_arg_val<uint32_t>(8), 4096);
    const uint32_t xp0 = get_arg_val<uint32_t>(9);
    const auto rr = TensorAccessor(r_a, get_arg_val<uint32_t>(10), RTB);
    const uint32_t xrb = get_arg_val<uint32_t>(11), arb = get_arg_val<uint32_t>(12);
    constexpr uint32_t EA = 13, CA = 13 + S;
    CircularBuffer cbc(cb_c);
    cbc.reserve_back(1);
    const uint32_t cp = cbc.get_write_ptr();
    for (uint32_t s = 0; s < S; s++) {
        const auto cc = TensorAccessor(c_a, get_arg_val<uint32_t>(CA + s), 64);
        noc_async_read(cc.get_noc_addr(0), cp + s * 64, 64);
    }
    if constexpr (SR < 32) {   // SR = 32: every row of x / H / taps / res is written below (no zero fill)
        zero_cb(cb_x, n * XTB);
        for (uint32_t c = cb_h1; c <= cb_t0 + 3; c++) zero_cb(c, n * 4096);
        if constexpr (MODE == 1) zero_cb(cb_8, n * RTB);
    }
    zero_cb(cb_e, n * S * 4096);
    noc_async_read_barrier();
    for (uint32_t c = cb_x; c <= cb_t0 + 3; c++) CircularBuffer(c).reserve_back(n);
    CircularBuffer ce(cb_e);
    ce.reserve_back(n * S);
    const uint32_t bx = CircularBuffer(cb_x).get_write_ptr(), be = ce.get_write_ptr();
    uint32_t bt[4];
    for (uint32_t q = 0; q < 4; q++) bt[q] = CircularBuffer(cb_t0 + q).get_write_ptr();
    const decltype(t0)* tq[4] = {&t0, &t1, &t2, &t3};
    uint32_t b8 = 0;
    if constexpr (MODE == 1) {
        CircularBuffer(cb_8).reserve_back(n);
        b8 = CircularBuffer(cb_8).get_write_ptr();
    }
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t t = i0 + k;
        read_rows32(x, xp0 + t, xrb, SR, XROW, XFACE, bx + k * XTB);
        for (uint32_t s = 0; s < S; s++) {   // E_s new rows 0..2 = old E_s rows c_s..c_s+2
            const auto ee = TensorAccessor(e_a, get_arg_val<uint32_t>(EA + s), 4096);
            const uint32_t c0 = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cp + s * 64);
            const uint32_t eb = be + (k * S + s) * 4096;
            for (uint32_t h = 0; h < 2; h++)   // c0 + 2 < 16: one 3-row piece per face half
                noc_async_read(ee.get_noc_addr(t, c0 * 64 + h * 1024), eb + h * 1024, 3 * 64);
        }
        for (uint32_t q = 0; q < 4; q++) {
            noc_async_read(tq[q]->get_noc_addr(t, 0), bt[q] + k * 4096, 64);
            noc_async_read(tq[q]->get_noc_addr(t, 1024), bt[q] + k * 4096 + 1024, 64);
        }
        if constexpr (MODE == 1) read_rows32(rr, t, arb, SR, RROW, RFACE, b8 + k * RTB);
    }
    noc_async_read_barrier();
    for (uint32_t w = 1; w < SR; w *= 2) {   // tap row 0 replicated by doubling: rows 0..w-1 -> w..2w-1
        const uint32_t cnt = (2 * w <= SR ? w : SR - w);
        for (uint32_t k = 0; k < n; k++)
            for (uint32_t q = 0; q < 4; q++) rows32(bt[q] + k * 4096, 0, bt[q] + k * 4096, w, cnt);
        noc_async_read_barrier();
    }
    asm volatile("" ::: "memory");
    for (uint32_t k = 0; k < n; k++) {   // E_s rows 3..R+2 = stream s's x rows (fp32)
        for (uint32_t s = 0; s < S; s++) {
            const uint32_t eb = be + (k * S + s) * 4096;
            if constexpr (X_F32) {
                rows32(bx + k * 4096, s * R, eb, 3, R);
            } else {
                const uint32_t* xs = reinterpret_cast<const uint32_t*>(bx + k * 2048);   // two bf16 per word
                uint32_t* ed = reinterpret_cast<uint32_t*>(eb);
                for (uint32_t f = 0; f < 2; f++)
                    for (uint32_t r = 0; r < R; r++) {
                        const uint32_t xr = s * R + r, xo = ((xr >> 4) * 512 + f * 256 + (xr & 15) * 16) / 2;
                        const uint32_t er = 3 + r, eo = (er >> 4) * 512 + f * 256 + (er & 15) * 16;
                        for (uint32_t w = 0; w < 8; w++) {
                            const uint32_t v = xs[xo + w];
                            ed[eo + 2 * w] = v << 16;
                            ed[eo + 2 * w + 1] = v & 0xFFFF0000u;
                        }
                    }
            }
        }
    }
    asm volatile("fence" ::: "memory");
    noc_async_read_barrier();
    const uint32_t bh[3] = {CircularBuffer(cb_h1).get_write_ptr(), CircularBuffer(cb_h2).get_write_ptr(),
                            CircularBuffer(cb_h3).get_write_ptr()};
    for (uint32_t k = 0; k < n; k++)
        for (uint32_t s = 0; s < S; s++)
            for (uint32_t j = 0; j < 3; j++)   // H1 = E[t+2], H2 = E[t+1], H3 = E[t]: R contiguous rows per stream
                rows32(be + (k * S + s) * 4096, 2 - j, bh[j] + k * 4096, s * R, R);
    noc_async_read_barrier();
    for (uint32_t c = cb_x; c <= cb_t0 + 3; c++) CircularBuffer(c).push_back(n);
    if constexpr (MODE == 1) CircularBuffer(cb_8).push_back(n);
    ce.push_back(n * S);
}
