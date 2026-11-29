// SPDX-License-Identifier: Apache-2.0
// ink2 S124 ConvPF reader: the 4-tap causal conv of a prefill chunk (hidden-state convs, C channels), one channel tile c
// at a time (all row tiles of a channel on one core, in order: the history is read at t = 0 and rewritten at the end).
//   - per channel: its 8 diag tiles (taps split hi + lo, lags 0..3) into cb_w;
//   - per row tile t: [x_t, x_{t-1}, x_{t-2}, x_{t-3}] (row-shifted tiles) into cb_in. A shifted tile's rows come from
//     tile t and t - 1 (or, at t = 0, from the history rows x_{-1..-3}: the halo of the previous shard on a row split),
//     moved as 8 aligned local NOC copies (face-row runs);
//   - after the last row tile (if UPD): the history rows x_{n-1}, x_{n-2}, x_{n-3} (fp32 = bf16 << 16) of this channel.
// n: word 1 of the chunk-params tensor, or the runtime override (n_ovr > 0, e.g. a row shard's valid rows).
// Runtime args: x, diag, h1, h2, h3, cp, n_ovr, nch, channels (x CMAX).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in = 0, cb_w = 1, cb_st = 2, cb_cp = 3;

// face (f) row (hr) byte offset in a bf16 tile
inline uint32_t fro(uint32_t f, uint32_t hr) { return f * 512 + hr * 32; }

// dst = rows of the global row sequence shifted by k (row r <- r - k), from cur (tile t) and prev (tile t - 1)
inline void shift_tile(uint32_t cur, uint32_t prev, uint32_t dst, uint32_t k) {
    for (uint32_t fc = 0; fc < 2; fc++) {
        // top half (faces fc): rows k..15 <- cur top rows 0..15-k; rows 0..k-1 <- prev bottom rows 16-k..15
        noc_async_read(get_noc_addr(cur + fro(fc, 0)), dst + fro(fc, k), (16 - k) * 32);
        noc_async_read(get_noc_addr(prev + fro(2 + fc, 16 - k)), dst + fro(fc, 0), k * 32);
        // bottom half (faces 2 + fc): rows k..15 <- cur bottom rows 0..15-k; rows 0..k-1 <- cur top rows 16-k..15
        noc_async_read(get_noc_addr(cur + fro(2 + fc, 0)), dst + fro(2 + fc, k), (16 - k) * 32);
        noc_async_read(get_noc_addr(cur + fro(fc, 16 - k)), dst + fro(2 + fc, 0), k * 32);
    }
}

inline uint32_t r16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }   // byte offset of row r, face col 0

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);    // row tiles
    constexpr uint32_t XW = get_compile_time_arg_val(1);    // channel tiles of x (C / 32)
    constexpr uint32_t UPD = get_compile_time_arg_val(2);   // write the history back
    constexpr uint32_t DYN = get_compile_time_arg_val(3);   // S132: the global visits' dynamic conv (per-token taps per head)
    constexpr uint32_t NW = DYN ? 9 : 8;                    // diag tiles per channel (DYN: + the identity for the + x term)
    constexpr uint32_t CMAX = 4;
    constexpr auto x_a = TensorAccessorArgs<4>();
    constexpr auto w_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto h_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto p_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto y_a = TensorAccessorArgs<p_a.next_compile_time_args_offset()>();   // DYN: the taps [1,1,M,32] (h*4+lag)
    const auto x = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
    const auto wd = TensorAccessor(w_a, get_arg_val<uint32_t>(1), 2048);
    const auto cpa = TensorAccessor(p_a, get_arg_val<uint32_t>(5), 64);
    const uint32_t n_ovr = get_arg_val<uint32_t>(6), nch = get_arg_val<uint32_t>(7);
    const auto dyt = TensorAccessor(y_a, get_arg_val<uint32_t>(8 + CMAX), 2048);
    CircularBuffer ci(cb_in), cw(cb_w), cs(cb_st), cc(cb_cp), cy(4);
    uint32_t dy0 = 0;
    if constexpr (DYN) {   // the 4 dynamic diag tiles (one per lag): zeroed once, the CB holds exactly 4
        cy.reserve_back(4);
        dy0 = cy.get_write_ptr();
        for (uint32_t o = 0; o < 4 * 2048; o += MEM_ZEROS_SIZE) noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dy0 + o, MEM_ZEROS_SIZE);
        noc_async_read_barrier();
    }
    cs.reserve_back(1);
    const uint32_t st = cs.get_write_ptr();   // staging: 2 x tiles (ping-pong) + 1 history tile + 1 scratch
    cc.reserve_back(1);
    const uint32_t cpl = cc.get_write_ptr();
    uint32_t n = n_ovr;
    if (n == 0) {
        noc_async_read(cpa.get_noc_addr(0, 0), cpl, 64);
        noc_async_read_barrier();
        n = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cpl)[1];
    }
    for (uint32_t ci_ = 0; ci_ < nch; ci_++) {
        const uint32_t c = get_arg_val<uint32_t>(8 + ci_);
        cw.reserve_back(NW);
        const uint32_t w0 = cw.get_write_ptr();
        for (uint32_t i = 0; i < NW; i++) noc_async_read(wd.get_noc_addr(c * NW + i, 0), w0 + i * 2048, 2048);
        // the history tile: rows 29, 30, 31 = x_{-3}, x_{-2}, x_{-1} (bf16 from the fp32 rows); the rest unused
        const uint32_t ht = st + 2 * 2048;
        for (uint32_t j = 1; j <= 3; j++) {
            const auto hh = TensorAccessor(h_a, get_arg_val<uint32_t>(1 + j), 4096);
            noc_async_read(hh.get_noc_addr(c, 0), cpl, 64);          // face 0 row 0 (16 fp32)
            noc_async_read(hh.get_noc_addr(c, 1024), cpl + 64, 64);  // face 1 row 0
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* hf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cpl);
            volatile tt_l1_ptr uint16_t* hb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ht);
            const uint32_t r = 32 - j, o = r16(r) / 2;
            for (uint32_t w = 0; w < 16; w++) {
                hb[o + w] = static_cast<uint16_t>(hf[w] >> 16);
                hb[o + 256 + w] = static_cast<uint16_t>(hf[16 + w] >> 16);
            }
        }
        noc_async_read_barrier();
        cw.push_back(NW);
        uint32_t prev = ht;
        for (uint32_t t = 0; t < MT; t++) {
            const uint32_t cur = st + (t & 1) * 2048;
            noc_async_read(x.get_noc_addr(t * XW + c, 0), cur, 2048);
            noc_async_read_barrier();
            ci.reserve_back(4);
            const uint32_t d0 = ci.get_write_ptr();
            noc_async_read(get_noc_addr(cur), d0, 2048);
            for (uint32_t k = 1; k <= 3; k++) shift_tile(cur, prev, d0 + k * 2048, k);
            if constexpr (DYN) {   // diag(dyn[token, head, lag]) for the 32 tokens of tile t; head = c / 4 (128 channels)
                const uint32_t sc = st + 3 * 2048;
                noc_async_read(dyt.get_noc_addr(t, 0), sc, 2048);
                noc_async_read_barrier();
                if (ci_ > 0 || t > 0) cy.reserve_back(4);   // the previous diagonals are consumed (same slots)
                volatile tt_l1_ptr uint16_t* D = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sc);
                const uint32_t hh = c / 4;
                for (uint32_t lag = 0; lag < 4; lag++) {
                    volatile tt_l1_ptr uint16_t* T = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dy0 + lag * 2048);
                    const uint32_t col = hh * 4 + lag;
                    for (uint32_t i = 0; i < 32; i++) {
                        const uint32_t si = ((i >= 16 ? 2 : 0) + (col >= 16 ? 1 : 0)) * 256 + (i & 15) * 16 + (col & 15);
                        const uint32_t di = ((i >= 16 ? 2 : 0) + (i >= 16 ? 1 : 0)) * 256 + (i & 15) * 16 + (i & 15);
                        T[di] = D[si];
                    }
                }
                asm volatile("fence" ::: "memory");
                cy.push_back(4);
            }
            noc_async_read_barrier();
            ci.push_back(4);
            prev = cur;
        }
        if (UPD) {   // the new history: rows n-1, n-2, n-3 of this channel
            const uint32_t sc = st + 3 * 2048;
            for (uint32_t j = 1; j <= 3; j++) {
                const uint32_t r = n - j;
                const auto hh = TensorAccessor(h_a, get_arg_val<uint32_t>(1 + j), 4096);
                noc_async_read(x.get_noc_addr((r / 32) * XW + c, 0), sc, 2048);
                noc_async_read_barrier();
                volatile tt_l1_ptr uint16_t* xs = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sc);
                volatile tt_l1_ptr uint32_t* hb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cpl);
                const uint32_t o = r16(r % 32) / 2;
                for (uint32_t w = 0; w < 16; w++) {
                    hb[w] = static_cast<uint32_t>(xs[o + w]) << 16;
                    hb[16 + w] = static_cast<uint32_t>(xs[o + 256 + w]) << 16;
                }
                asm volatile("fence" ::: "memory");
                noc_async_write(cpl, hh.get_noc_addr(c, 0), 64);
                noc_async_write(cpl + 64, hh.get_noc_addr(c, 1024), 64);
                noc_async_write_barrier();
            }
        }
    }
}
