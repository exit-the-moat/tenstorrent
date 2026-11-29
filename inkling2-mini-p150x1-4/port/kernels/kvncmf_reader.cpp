// SPDX-License-Identifier: Apache-2.0
// bsfp4 S92 KVNC-M reader: the fused local k (or v) step of a verify pass for S streams x R tokens (R <= 13), one job.
// This core owns whole (stream s, head h) pairs (all R tokens: the in-place row buffer E_s is touched by its owner only).
// Per pair:
//  - E_new tile per channel tile ch = h*4 + c (fp32, the Conv4M row buffer): rows 0..2 = old E_s rows c0..c0+2
//    (c0 = stream s's accepted count, cidx_s[0]), rows 3..R+2 = x rows of the stream (bf16 -> fp32 exact, << 16);
//    pushed to the writer (cb_e) once the old rows are read (in place);
//  - per chunk of 4 tokens r = 4q + k: one packed tile per input as the decode kvnc (KVNC_PACK): packed row 4c + k =
//    x_r (bf16), h1 / h2 / h3 = E_new rows r+2 / r+1 / r (fp32), T0..T3 = the tap rows of ch (fp32).
// Runtime args: x, xp0 (first page of x), xr0 (first row of x: stream-major rows xr0 + s*R + r), ones, t0..t3, npairs,
// pairs (s << 8 | h, up to 8), then per stream (up to 8): E_s, cidx_s.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_h1 = 1, cb_t0 = 4, cb_ones = 8, cb_e = 19, cb_xst = 20, cb_scr = 21;
constexpr uint32_t A_NP = 8, A_PAIRS = 9, A_STREAMS = 17;

inline uint32_t row16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }   // bf16 row offset (cols 0-15)
inline uint32_t row32(uint32_t r) { return r < 16 ? r * 64 : 2048 + (r - 16) * 64; }   // fp32 row offset (cols 0-15)

void kernel_main() {
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr auto x_a = TensorAccessorArgs<1>();
    constexpr auto e_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto c_a = TensorAccessorArgs<e_a.next_compile_time_args_offset()>();
    constexpr auto t_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<t_a.next_compile_time_args_offset()>();
    static_assert(R + 3 <= 16, "E rows must stay in the top faces");
    constexpr uint32_t NQ = (R + 3) / 4;   // chunks of 4 tokens per pair
    const auto x = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
    const uint32_t xp0 = get_arg_val<uint32_t>(1), xr0 = get_arg_val<uint32_t>(2);
    const auto one = TensorAccessor(o_a, get_arg_val<uint32_t>(3), 2048);
    const uint32_t npairs = get_arg_val<uint32_t>(A_NP);
    CircularBuffer cx(cb_x), co(cb_ones), ce(cb_e), cxs(cb_xst), cs(cb_scr);
    co.reserve_back(1);
    noc_async_read(one.get_noc_addr(0, 0), co.get_write_ptr(), 2048);
    cs.reserve_back(1);
    const uint32_t scr = cs.get_write_ptr();
    cxs.reserve_back(4);
    const uint32_t xs0 = cxs.get_write_ptr();
    noc_async_read_barrier();
    co.push_back(1);
    for (uint32_t pi = 0; pi < npairs; pi++) {
        const uint32_t pr = get_arg_val<uint32_t>(A_PAIRS + pi), s = pr >> 8, h = pr & 0xFF;
        const auto ee = TensorAccessor(e_a, get_arg_val<uint32_t>(A_STREAMS + 2 * s), 4096);
        const auto ci = TensorAccessor(c_a, get_arg_val<uint32_t>(A_STREAMS + 2 * s + 1), 64);
        noc_async_read(ci.get_noc_addr(0, 0), scr, 64);
        noc_async_read_barrier();
        const uint32_t c0 = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
        // E_new tiles (fp32) and the stream's x tiles (bf16, staging) of the head's 4 channel tiles
        ce.reserve_back(4);
        const uint32_t e0 = ce.get_write_ptr();
        {   // zero first (as Conv4M: rows > R+2 and faces 2 / 3 of the new E tiles are zero)
            const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
            for (uint32_t z = 0; z < 4 * 4096; z += 512) noc_async_read(zeros, e0 + z, 512);
            noc_async_read_barrier();
        }
        const uint32_t g0 = xr0 + s * R;   // the stream's first x row
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t ch = h * 4 + c, eb = e0 + c * 4096;
            for (uint32_t r = 0; r < 3; r++) {   // rows 0..2 = old rows c0..c0+2 (h3, h2, h1 after the accepted prefix)
                noc_async_read(ee.get_noc_addr(ch, (c0 + r) * 64), eb + r * 64, 64);
                noc_async_read(ee.get_noc_addr(ch, 1024 + (c0 + r) * 64), eb + 1024 + r * 64, 64);
            }
            noc_async_read(x.get_noc_addr(xp0 + ch, 0), xs0 + c * 2048, 2048);   // whole x tile (rows of every stream)
        }
        noc_async_read_barrier();
        for (uint32_t c = 0; c < 4; c++) {   // E rows 3..R+2 = x rows g0..g0+R-1 (bf16 -> fp32: << 16)
            volatile tt_l1_ptr uint16_t* xs = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(xs0 + c * 2048);
            volatile tt_l1_ptr uint32_t* ed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(e0 + c * 4096);
            for (uint32_t f = 0; f < 2; f++)
                for (uint32_t r = 0; r < R; r++) {
                    const uint32_t gs = row16(g0 + r) / 2 + f * 256;   // uint16 index of the x row (face f)
                    for (uint32_t w = 0; w < 16; w++) ed[f * 256 + (3 + r) * 16 + w] = static_cast<uint32_t>(xs[gs + w]) << 16;
                }
        }
        asm volatile("fence" ::: "memory");
        // packed inputs per chunk of 4 tokens
        for (uint32_t q = 0; q < NQ; q++) {
            uint32_t fb[7];
            for (uint32_t i = 0; i < 7; i++) {
                CircularBuffer cb(cb_h1 + i);
                cb.reserve_back(1);
                fb[i] = cb.get_write_ptr();
            }
            cx.reserve_back(1);
            const uint32_t px = cx.get_write_ptr();
            {   // taps: the host-packed tile (h, i): rows 4c + k = the tap row of channel tile h*4 + c, for every k
                const auto tp = TensorAccessor(t_a, get_arg_val<uint32_t>(4), 4096);
                for (uint32_t i = 0; i < 4; i++) noc_async_read(tp.get_noc_addr(h * 4 + i, 0), fb[3 + i], 4096);
            }
            const uint32_t nk = R - 4 * q < 4 ? R - 4 * q : 4;   // tokens in this chunk
            for (uint32_t c = 0; c < 4; c++) {
                const uint32_t eb = e0 + c * 4096, rho = 4 * c;   // packed rows 4c .. 4c + nk - 1 (faces 0 / 1)
                // x rows g0 + 4q .. (bf16; split where the rows cross into faces 2 / 3)
                for (uint32_t k = 0; k < nk;) {
                    const uint32_t gr = g0 + 4 * q + k;
                    uint32_t run = nk - k;
                    if (gr < 16 && gr + run > 16) run = 16 - gr;
                    const uint32_t xsrc = xs0 + c * 2048 + row16(gr);
                    noc_async_read(get_noc_addr(xsrc), px + row16(rho + k), 32 * run);
                    noc_async_read(get_noc_addr(xsrc + 512), px + row16(rho + k) + 512, 32 * run);
                    k += run;
                }
                // h1 / h2 / h3 = E_new rows r+2 / r+1 / r: nk consecutive rows (E rows <= R+2 < 16: faces 0 / 1)
                for (uint32_t j = 0; j < 3; j++) {
                    const uint32_t er = 4 * q + 2 - j;
                    noc_async_read(get_noc_addr(eb + er * 64), fb[j] + row32(rho), 64 * nk);
                    noc_async_read(get_noc_addr(eb + 1024 + er * 64), fb[j] + row32(rho) + 1024, 64 * nk);
                }
            }
            noc_async_read_barrier();
            cx.push_back(1);
            for (uint32_t i = 0; i < 7; i++) CircularBuffer(cb_h1 + i).push_back(1);
        }
        ce.push_back(4);   // the writer rewrites E_s's tiles of this head (its old rows are read)
    }
}
