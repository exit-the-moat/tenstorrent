// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// ep5 tp4d (Exit the Moat, Episode 5; DF_DCONV=1): one application of the DFlash2 drafter's dynamic conv as ONE
// program,   out = x * (E(c0) + b0) + prev(x) * (E(c1) + b1),
// instead of two one-hot expansion matmuls (or one copy program), two base adds, a row-shift matmul, two multiplies
// and an add, each a program of its own over the whole [rows, H] tensor. Reader of the tiles t0 .. t0 + tn - 1 of
// one core (tile t = tile row t / WT, channel tile t % WT). Per tile it fills six input pages for the compute kernel:
//   x     the tile of x
//   prev  x shifted down one row inside every 8-row block (row 0 of a block = 0): the block-diagonal shift matrix
//   c0/c1 the two coefficient tiles: columns 0..15 = group 2 k of the kernel projection, 16..31 = group 2 k + 1
//         (k = channel tile % 16), read from the projection tile that holds them; part = 2 A + o
//   b0/b1 the tiles of the two base tensors (stored with the base row in all 32 rows)
// Pure copies; the math (three adds, two multiplies, each packed to bf16 as the ops were) is dconv_compute.cpp.
// Runtime args: x, projection, base 0, base 1 addresses, t0, tn.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

// rows n .. 31 of a bf16 tile at p <- 0 (n = 8, 16 or 24; NOC copies from the zero region)
inline void zero_rows(uint32_t p, uint32_t n) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    if (n < 16) {
        noc_async_read(zeros, p + n * 32, (16 - n) * 32);
        noc_async_read(zeros, p + 512 + n * 32, (16 - n) * 32);
        noc_async_read(zeros, p + 1024, 512);
        noc_async_read(zeros, p + 1536, 512);
    } else if (n < 32) {
        noc_async_read(zeros, p + 1024 + (n - 16) * 32, (32 - n) * 32);
        noc_async_read(zeros, p + 1536 + (n - 16) * 32, (32 - n) * 32);
    }
}

constexpr uint32_t cb_x = 0, cb_p = 1, cb_c0 = 2, cb_b0 = 3, cb_c1 = 4, cb_b1 = 5, cb_s = 6;

void kernel_main() {
    constexpr uint32_t A = DC_A;    // 0 = prepare, 1 = finish
    constexpr uint32_t PT = DC_PT;  // projection tiles per part (GROUPS / 32)
    constexpr uint32_t WT = DC_WT;  // channel tiles (H / 32)
    constexpr uint32_t R = DC_R;    // rows
    constexpr auto ta = TensorAccessorArgs<0>();
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_arg_val<uint32_t>(1);
    const uint32_t b0_addr = get_arg_val<uint32_t>(2);
    const uint32_t b1_addr = get_arg_val<uint32_t>(3);
    const uint32_t t0 = get_arg_val<uint32_t>(4);
    const uint32_t tn = get_arg_val<uint32_t>(5);
    constexpr uint32_t tb = 2048;
    const auto x = TensorAccessor(ta, x_addr, tb);
    const auto proj = TensorAccessor(ta, p_addr, tb);
    const auto b0 = TensorAccessor(ta, b0_addr, tb);
    const auto b1 = TensorAccessor(ta, b1_addr, tb);
    CircularBuffer cx(cb_x), cp(cb_p), cc0(cb_c0), cb0(cb_b0), cc1(cb_c1), cb1(cb_b1), cs(cb_s);
    cs.reserve_back(1);
    const uint32_t s = cs.get_write_ptr();  // the two projection tiles in use (one per offset)
    uint32_t have[2] = {0xffffffffu, 0xffffffffu};
    for (uint32_t t = t0; t < t0 + tn; t++) {
        const uint32_t tr = t / WT, ct = t % WT;
        const uint32_t nrows = R - 32 * tr < 32 ? R - 32 * tr : 32;
        cx.reserve_back(1);
        cp.reserve_back(1);
        cc0.reserve_back(1);
        cb0.reserve_back(1);
        cc1.reserve_back(1);
        cb1.reserve_back(1);
        const uint32_t px = cx.get_write_ptr(), pp = cp.get_write_ptr();
        const uint32_t pc[2] = {cc0.get_write_ptr(), cc1.get_write_ptr()};
        noc_async_read(x.get_noc_addr(t), px, tb);
        noc_async_read(b0.get_noc_addr(ct), cb0.get_write_ptr(), tb);
        noc_async_read(b1.get_noc_addr(ct), cb1.get_write_ptr(), tb);
        for (uint32_t o = 0; o < 2; o++) {
            const uint32_t page = tr * 4 * PT + (2 * A + o) * PT + ct / 16;
            if (have[o] != page) {
                noc_async_read(proj.get_noc_addr(page), s + o * tb, tb);
                have[o] = page;
            }
        }
        zero_rows(pp, nrows);  // the padding rows of the pages built here
        zero_rows(pc[0], nrows);
        zero_rows(pc[1], nrows);
        noc_async_read_barrier();
        const uint32_t lim = nrows;
        // prev: row r <- row r - 1 of x, 0 at the first row of every 8-row block
        for (uint32_t r = 0; r < lim; r++) {
            for (uint32_t f = 0; f < 2; f++) {
                uint32_t* d = reinterpret_cast<uint32_t*>(pp + ((r / 16) * 2 + f) * 512 + (r % 16) * 32);
                if (r % 8 == 0) {
                    for (uint32_t w = 0; w < 8; w++) {
                        d[w] = 0;
                    }
                } else {
                    const uint32_t q = r - 1;
                    const uint32_t* a = reinterpret_cast<const uint32_t*>(px + ((q / 16) * 2 + f) * 512 + (q % 16) * 32);
                    for (uint32_t w = 0; w < 8; w++) {
                        d[w] = a[w];
                    }
                }
            }
        }
        // the coefficient tiles: every group value over its 16 channels
        const uint32_t c = 2 * (ct % 16);
        for (uint32_t o = 0; o < 2; o++) {
            const uint16_t* P = reinterpret_cast<const uint16_t*>(s + o * tb);
            uint32_t* q = reinterpret_cast<uint32_t*>(pc[o]);
            for (uint32_t r = 0; r < lim; r++) {
                const uint32_t f = (r / 16) * 2;
                uint32_t w0 = 0, w1 = 0;
                if (r < nrows) {
                    const uint32_t sp = (f + c / 16) * 256 + (r % 16) * 16 + (c % 16);
                    const uint32_t v0 = P[sp], v1 = P[sp + 1];
                    w0 = v0 | (v0 << 16);
                    w1 = v1 | (v1 << 16);
                }
                uint32_t* a = q + f * 128 + (r % 16) * 8;
                uint32_t* b = q + (f + 1) * 128 + (r % 16) * 8;
                for (uint32_t w = 0; w < 8; w++) {
                    a[w] = w0;
                    b[w] = w1;
                }
            }
        }
        cx.push_back(1);
        cp.push_back(1);
        cc0.push_back(1);
        cb0.push_back(1);
        cc1.push_back(1);
        cb1.push_back(1);
    }
}
