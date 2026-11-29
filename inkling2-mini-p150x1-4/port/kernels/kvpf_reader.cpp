// SPDX-License-Identifier: Apache-2.0
// ink2 S113 KVPF reader: the local k (or v) side of a PREFILL chunk, one job per (head h, row tile t) of the chunk's M rows.
// The compute is bsfp4's kvncmf_compute.cpp (the decode kvnc's packed sequence, unchanged): per 4 tokens one packed tile
// per input, packed row 4c + k = channel tile c of token r = 32t + 4q + k:
//   x (bf16, the projection rows), h1 / h2 / h3 = x_{r-1} / x_{r-2} / x_{r-3} (fp32: bf16 << 16, exact; before the chunk:
//   the conv history hist_1..3), T0..T3 = the host-packed tap tiles of head h.
// Staging per job: xf = 35 fp32 rows x 128 channels (rows 0..2 = tokens 32t-3..32t-1, rows 3..34 = the job's tokens), row-major.
// Runtime args: x, xp0 (first channel page of this kind), XW (x row width in tiles), ones, tpack, h1, h2, h3 (hist), njobs,
// jobs (h << 8 | t, up to 8).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_h1 = 1, cb_t0 = 4, cb_ones = 8, cb_xst = 20, cb_xf = 21;
constexpr uint32_t A_NJ = 8, A_JOBS = 9;

inline uint32_t row16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }   // bf16 tile row (cols 0-15)
inline uint32_t row32(uint32_t r) { return r < 16 ? r * 64 : 2048 + (r - 16) * 64; }   // fp32 tile row (cols 0-15)

void kernel_main() {
    constexpr auto x_a = TensorAccessorArgs<0>();
    constexpr auto t_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<t_a.next_compile_time_args_offset()>();
    constexpr auto h_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
    const uint32_t xp0 = get_arg_val<uint32_t>(1), XW = get_arg_val<uint32_t>(2);
    const auto one = TensorAccessor(o_a, get_arg_val<uint32_t>(3), 2048);
    const auto tp = TensorAccessor(t_a, get_arg_val<uint32_t>(4), 4096);
    const uint32_t nj = get_arg_val<uint32_t>(A_NJ);
    CircularBuffer cx(cb_x), co(cb_ones), cxs(cb_xst), cf(cb_xf);
    co.reserve_back(1);
    noc_async_read(one.get_noc_addr(0, 0), co.get_write_ptr(), 2048);
    cxs.reserve_back(8);
    const uint32_t xs0 = cxs.get_write_ptr();          // 4 x tiles of row tile t, 4 of row tile t-1 (bf16)
    cf.reserve_back(1);
    const uint32_t xf0 = cf.get_write_ptr();           // 35 x 128 fp32, row-major (512 B per row)
    noc_async_read_barrier();
    co.push_back(1);
    for (uint32_t ji = 0; ji < nj; ji++) {
        const uint32_t jb = get_arg_val<uint32_t>(A_JOBS + ji), h = jb >> 8, t = jb & 0xFF;
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t ch = xp0 + h * 4 + c;
            noc_async_read(x.get_noc_addr(t * XW + ch, 0), xs0 + c * 2048, 2048);
            if (t > 0) noc_async_read(x.get_noc_addr((t - 1) * XW + ch, 0), xs0 + (4 + c) * 2048, 2048);
        }
        if (t == 0) {   // rows 0..2 of xf = the history x_{-3}, x_{-2}, x_{-1} (fp32 rows, row 0 of the hist tiles)
            for (uint32_t j = 0; j < 3; j++) {
                const auto hh = TensorAccessor(h_a, get_arg_val<uint32_t>(5 + j), 4096);   // h1 = x_{-1}, h2, h3
                const uint32_t dst = xf0 + (2 - j) * 512;
                for (uint32_t c = 0; c < 4; c++) {
                    const uint32_t ch = h * 4 + c;
                    noc_async_read(hh.get_noc_addr(ch, 0), dst + c * 128, 64);
                    noc_async_read(hh.get_noc_addr(ch, 1024), dst + c * 128 + 64, 64);
                }
            }
        }
        noc_async_read_barrier();
        {   // bf16 tiles -> fp32 rows (<< 16): rows 3..34 from row tile t, rows 0..2 from row tile t-1 (rows 29..31)
            volatile tt_l1_ptr uint16_t* xs = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(xs0);
            volatile tt_l1_ptr uint32_t* xf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xf0);
            for (uint32_t c = 0; c < 4; c++)
                for (uint32_t r = (t > 0 ? 0u : 3u); r < 35; r++) {
                    const uint32_t tile = r < 3 ? 4 + c : c, tr = r < 3 ? 29 + r : r - 3;
                    for (uint32_t f = 0; f < 2; f++) {
                        const uint32_t gs = tile * 1024 + row16(tr) / 2 + f * 256;
                        for (uint32_t w = 0; w < 16; w++) xf[r * 128 + c * 32 + f * 16 + w] = static_cast<uint32_t>(xs[gs + w]) << 16;
                    }
                }
        }
        asm volatile("fence" ::: "memory");
        for (uint32_t q = 0; q < 8; q++) {   // packed inputs per 4 tokens
            uint32_t fb[7];
            for (uint32_t i = 0; i < 7; i++) {
                CircularBuffer cb(cb_h1 + i);
                cb.reserve_back(1);
                fb[i] = cb.get_write_ptr();
            }
            cx.reserve_back(1);
            const uint32_t px = cx.get_write_ptr();
            for (uint32_t i = 0; i < 4; i++) noc_async_read(tp.get_noc_addr(h * 4 + i, 0), fb[3 + i], 4096);
            for (uint32_t c = 0; c < 4; c++) {
                const uint32_t rho = 4 * c, gr = 4 * q;   // packed rows 4c .. 4c+3 <- tile rows 4q .. 4q+3 (no face crossing)
                const uint32_t xsrc = xs0 + c * 2048 + row16(gr);
                noc_async_read(get_noc_addr(xsrc), px + row16(rho), 128);
                noc_async_read(get_noc_addr(xsrc + 512), px + row16(rho) + 512, 128);
                for (uint32_t j = 0; j < 3; j++) {   // h_{j+1} row of token 4q + k = xf row 4q + k + 2 - j
                    for (uint32_t k = 0; k < 4; k++) {
                        const uint32_t src = xf0 + (4 * q + k + 2 - j) * 512 + c * 128;
                        noc_async_read(get_noc_addr(src), fb[j] + row32(rho + k), 64);
                        noc_async_read(get_noc_addr(src + 64), fb[j] + row32(rho + k) + 1024, 64);
                    }
                }
            }
            noc_async_read_barrier();
            cx.push_back(1);
            for (uint32_t i = 0; i < 7; i++) CircularBuffer(cb_h1 + i).push_back(1);
        }
    }
}
