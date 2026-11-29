// SPDX-License-Identifier: Apache-2.0
// bsfp4 S54/S55 Conv4M reader: the 4-tap causal short conv for the M tokens of a verify pass, with the deferred commit of
// ink2's 13.3b. The row buffer E = [h3, h2, h1, x_0 .. x_{M-1}] (fp32, rows 0 .. M+2 of one tile per 32 channels) is
// written by every pass; the next pass takes its history from E rows (c, c+1, c+2), c = the previous pass's accepted
// count (uint32 at cidx[0], a device value). In place: this core reads its old E rows before its writer rewrites them.
// The reader builds every operand tile with row t = token t's one-token operands, so the UNCHANGED one-token compute
// kernels (conv4_compute / conv4r_compute (C4R_NOROWS) / conv4d_compute; elementwise SFPU) give rows that are bitwise
// equal to M sequential one-token steps:
//   x rows 0..M-1; E_new rows 0..2 = E_old rows c..c+2, rows 3.. = x in fp32 (bf16 << 16, exact; RISC stores);
//   H1 / H2 / H3 row t = E_new rows t+2 / t+1 / t; taps T0..T3 row 0 replicated over rows 0..M-1;
//   MODE 1 (res): cb 8 = residual rows 0..M-1 ([1,1,M,C] bf16 / fp32); MODE 2 (dyn): cb 8..11 = D_lag row t = the head
//   scalar d_t[head * 4 + lag] of dsmall row t ([1,1,M,32] bf16), as conv4d_reader.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_h1 = 1, cb_h2 = 2, cb_h3 = 3, cb_t0 = 4, cb_8 = 8, cb_stg = 12, cb_e = 19, cb_c = 20;


// ink2 S89 (batched 8x4: stream-major rows in shared 32-row tensors): M rows starting at row rb of a tile (rows may cross
// row 16: faces 0/1 -> 2/3) into local rows 0 .. M-1 of faces 0 / 1 (local rows < 16: M + 3 <= 16)
template <typename A>
inline void read_rows(const A& acc, uint32_t page, uint32_t rb, uint32_t M, uint32_t ROW, uint32_t FACE, uint32_t dst) {
    for (uint32_t h = 0; h < 2; h++) {
        for (uint32_t r = 0; r < M;) {
            const uint32_t sr = rb + r, seg = (M - r) < (16 - (sr & 15)) ? (M - r) : (16 - (sr & 15));
            noc_async_read(acc.get_noc_addr(page, (sr >> 4) * 2 * FACE + h * FACE + (sr & 15) * ROW), dst + h * FACE + r * ROW, seg * ROW);
            r += seg;
        }
    }
}

inline void zero_cb(uint32_t cb, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    const uint32_t p = CircularBuffer(cb).get_write_ptr();
    for (uint32_t o = 0; o < bytes; o += 512) noc_async_read(zeros, p + o, bytes - o < 512 ? bytes - o : 512);
}
// fp32 tile row r (< 16): face 0 at r * 64, face 1 at 1024 + r * 64
inline void row32(uint32_t src, uint32_t sr, uint32_t dst, uint32_t dr) {
    noc_async_read(get_noc_addr(src + sr * 64), dst + dr * 64, 64);
    noc_async_read(get_noc_addr(src + 1024 + sr * 64), dst + 1024 + dr * 64, 64);
}

void kernel_main() {
    constexpr uint32_t X_F32 = get_compile_time_arg_val(0);
    constexpr uint32_t M = get_compile_time_arg_val(1);
    constexpr uint32_t MODE = get_compile_time_arg_val(2);   // 0 static, 1 res, 2 dyn
    constexpr uint32_t R_F32 = get_compile_time_arg_val(3);  // res row dtype (MODE 1)
    constexpr auto x_a = TensorAccessorArgs<4>();
    constexpr auto e_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto c_a = TensorAccessorArgs<e_a.next_compile_time_args_offset()>();
    constexpr auto t0_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto t1_a = TensorAccessorArgs<t0_a.next_compile_time_args_offset()>();
    constexpr auto t2_a = TensorAccessorArgs<t1_a.next_compile_time_args_offset()>();
    constexpr auto t3_a = TensorAccessorArgs<t2_a.next_compile_time_args_offset()>();
    constexpr auto r_a = TensorAccessorArgs<t3_a.next_compile_time_args_offset()>();   // res (MODE 1) / dsmall (MODE 2) / x (unused)
    constexpr uint32_t XTB = X_F32 ? 4096 : 2048, XFACE = X_F32 ? 1024 : 512, XROW = X_F32 ? 64 : 32;
    constexpr uint32_t RTB = R_F32 ? 4096 : 2048, RFACE = R_F32 ? 1024 : 512, RROW = R_F32 ? 64 : 32;
    const uint32_t i0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto x = TensorAccessor(x_a, get_arg_val<uint32_t>(2), XTB);
    const auto ee = TensorAccessor(e_a, get_arg_val<uint32_t>(3), 4096);
    const auto cc = TensorAccessor(c_a, get_arg_val<uint32_t>(4), 64);
    const auto t0 = TensorAccessor(t0_a, get_arg_val<uint32_t>(5), 4096);
    const auto t1 = TensorAccessor(t1_a, get_arg_val<uint32_t>(6), 4096);
    const auto t2 = TensorAccessor(t2_a, get_arg_val<uint32_t>(7), 4096);
    const auto t3 = TensorAccessor(t3_a, get_arg_val<uint32_t>(8), 4096);
    const uint32_t xp0 = get_arg_val<uint32_t>(9);
    const uint32_t xrb = get_arg_val<uint32_t>(11);   // S72 / S89: first x row (e.g. the v rows M.. of kv2, + the stream's row base)
    const uint32_t arb = get_arg_val<uint32_t>(12);   // S89: first row of res / dsmall (the stream's row base)
    const auto rr = TensorAccessor(r_a, get_arg_val<uint32_t>(10), MODE == 1 ? RTB : 2048);
    CircularBuffer cbc(cb_c);
    cbc.reserve_back(1);
    const uint32_t cp = cbc.get_write_ptr();
    noc_async_read(cc.get_noc_addr(0), cp, 64);
    zero_cb(cb_x, n * XTB);
    for (uint32_t c = cb_h1; c <= cb_t0 + 3; c++) zero_cb(c, n * 4096);
    if constexpr (MODE == 1) zero_cb(cb_8, n * RTB);
    if constexpr (MODE == 2)
        for (uint32_t q = 0; q < 4; q++) zero_cb(cb_8 + q, n * 4096);
    zero_cb(cb_e, n * 4096);
    noc_async_read_barrier();
    const uint32_t c0 = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cp);   // accepted count of the previous pass
    for (uint32_t c = cb_x; c <= cb_t0 + 3; c++) CircularBuffer(c).reserve_back(n);
    CircularBuffer ce(cb_e);
    ce.reserve_back(n);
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
        const uint32_t t = i0 + k, o = k * 4096;
        read_rows(x, xp0 + t, xrb, M, XROW, XFACE, bx + k * XTB);   // rows xrb .. xrb+M-1 -> 0 .. M-1
        for (uint32_t r = 0; r < 3; r++) {   // new E rows 0..2 = old E rows c..c+2 (h3, h2, h1 after the accepted prefix)
            noc_async_read(ee.get_noc_addr(t, (c0 + r) * 64), be + o + r * 64, 64);
            noc_async_read(ee.get_noc_addr(t, 1024 + (c0 + r) * 64), be + o + 1024 + r * 64, 64);
        }
        for (uint32_t q = 0; q < 4; q++) {   // tap row 0 -> row 0, replicated below
            noc_async_read(tq[q]->get_noc_addr(t, 0), bt[q] + o, 64);
            noc_async_read(tq[q]->get_noc_addr(t, 1024), bt[q] + o + 1024, 64);
        }
        if constexpr (MODE == 1) {   // residual rows 0..M-1
            read_rows(rr, t, arb, M, RROW, RFACE, b8 + k * RTB);
        }
    }
    uint32_t sp = 0;
    if constexpr (MODE == 2) {   // dsmall rows 0..M-1 (one tile, cols = head * 4 + lag)
        CircularBuffer stg(cb_stg);
        stg.reserve_back(1);
        sp = stg.get_write_ptr();
        read_rows(rr, 0, arb, M, 32, 512, sp);
    }
    noc_async_read_barrier();
    for (uint32_t k = 0; k < n; k++)
        for (uint32_t q = 0; q < 4; q++)
            for (uint32_t r = 1; r < M; r++) row32(bt[q] + k * 4096, 0, bt[q] + k * 4096, r);
    // E rows 3..M+2 = x (fp32): bf16 -> fp32 is exact (<< 16)
    for (uint32_t k = 0; k < n; k++) {
        if constexpr (X_F32) {
            for (uint32_t r = 0; r < M; r++) row32(bx + k * 4096, r, be + k * 4096, 3 + r);
        } else {
            volatile tt_l1_ptr uint16_t* xs = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(bx + k * 2048);
            volatile tt_l1_ptr uint32_t* ed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(be + k * 4096);
            for (uint32_t f = 0; f < 2; f++)
                for (uint32_t r = 0; r < M; r++)
                    for (uint32_t w = 0; w < 16; w++)
                        ed[f * 256 + (3 + r) * 16 + w] = static_cast<uint32_t>(xs[f * 256 + r * 16 + w]) << 16;
        }
    }
    if constexpr (MODE == 2) {   // D_lag tiles: row t = d_t[head * 4 + lag], head = tile / 4 (128 channels per head)
        volatile tt_l1_ptr uint16_t* d16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sp);
        for (uint32_t lag = 0; lag < 4; lag++) {
            CircularBuffer cd(cb_8 + lag);
            cd.reserve_back(n);
            volatile tt_l1_ptr uint32_t* dw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cd.get_write_ptr());
            for (uint32_t k = 0; k < n; k++) {
                const uint32_t c = ((i0 + k) / 4) * 4 + lag;
                for (uint32_t r = 0; r < M; r++) {
                    const uint32_t v = static_cast<uint32_t>(d16[(c < 16 ? c : 256 + (c - 16)) + 16 * r]) << 16;
                    for (uint32_t w = 0; w < 16; w++) {
                        dw[k * 1024 + r * 16 + w] = v;         // face 0 row r
                        dw[k * 1024 + 256 + r * 16 + w] = v;   // face 1 row r
                    }
                }
            }
            cd.push_back(n);
        }
    }
    asm volatile("fence" ::: "memory");
    noc_async_read_barrier();
    const uint32_t bh[3] = {CircularBuffer(cb_h1).get_write_ptr(), CircularBuffer(cb_h2).get_write_ptr(),
                            CircularBuffer(cb_h3).get_write_ptr()};
    for (uint32_t k = 0; k < n; k++)
        for (uint32_t r = 0; r < M; r++)
            for (uint32_t j = 0; j < 3; j++) row32(be + k * 4096, r + 2 - j, bh[j] + k * 4096, r);   // H1 = E[t+2], H2 = E[t+1], H3 = E[t]
    noc_async_read_barrier();
    for (uint32_t c = cb_x; c <= cb_t0 + 3; c++) CircularBuffer(c).push_back(n);
    if constexpr (MODE == 1) CircularBuffer(cb_8).push_back(n);
    ce.push_back(n);
}
