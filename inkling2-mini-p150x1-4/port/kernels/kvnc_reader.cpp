// SPDX-License-Identifier: Apache-2.0
// ink2: fused k (or v) step for one token: short conv + head norm + cache write, reader of one core (one job). All rows
// are mapped from the flat layout (channel tile h*NT + c, row 0) into the heads-as-rows layout (tile c, row h):
// x (bf16, page offset XP0; 64-byte staging + 32-byte copies), the histories h1..h3 and taps T0..T3 (fp32, 64-byte
// reads straight into place), plus an all-ones tile.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0, cb_h1 = 1, cb_t0 = 4, cb_ones = 8, cb_stg = 9;

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);    // tiles per head (head dim / 32)
    constexpr uint32_t NHH = get_compile_time_arg_val(1);   // heads (rows)
    constexpr auto x_a = TensorAccessorArgs<2>();
    constexpr auto f_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();   // fp32 flat rows
    constexpr auto o_a = TensorAccessorArgs<f_a.next_compile_time_args_offset()>();   // bf16 ones
    const auto x = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
    const uint32_t xp0 = get_arg_val<uint32_t>(1);
    const uint32_t xr = get_arg_val<uint32_t>(14) * 32;   // ink2: byte offset of x's row within a face row block (row 0 = 0)
    const auto one = TensorAccessor(o_a, get_arg_val<uint32_t>(2), 2048);
    const uint32_t hb = get_arg_val<uint32_t>(10), he = get_arg_val<uint32_t>(11);   // this core's heads [hb, he)
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    CircularBuffer cx(cb_x), cs(cb_stg), co(cb_ones);
    cx.reserve_back(NT);
    cs.reserve_back(1);
    co.reserve_back(1);
    const uint32_t x0 = cx.get_write_ptr(), st = cs.get_write_ptr();
    uint32_t fb[7];
    for (uint32_t i = 0; i < 7; i++) {                        // h1, h2, h3 (cb 1..3), T0..T3 (cb 4..7)
        CircularBuffer c(cb_h1 + i);
        c.reserve_back(NT);
        fb[i] = c.get_write_ptr();
    }
#if defined(KVNC_PACK)
    (void)zeros;   // packed: no zero fill needed (row / lane independent)
#elif defined(KVNC_OLDZERO)
    for (uint32_t o = 0; o < NT * 2048; o += 512) {
        noc_async_read(zeros, x0 + o, 512);
    }
    for (uint32_t i = 0; i < 7; i++)
        for (uint32_t o = 0; o < NT * 4096; o += 512) noc_async_read(zeros, fb[i] + o, 512);
#else
    {   // one zeroed tile (cb 1's first), then one local read per tile
        for (uint32_t o = 0; o < 4096; o += 512) noc_async_read(zeros, fb[0] + o, 512);
        noc_async_read_barrier();
        const uint64_t zt = get_noc_addr(fb[0]);
        for (uint32_t c = 0; c < NT; c++) noc_async_read(zt, x0 + c * 2048, 2048);
        for (uint32_t i = 0; i < 7; i++)
            for (uint32_t c = (i == 0 ? 1 : 0); c < NT; c++) noc_async_read(zt, fb[i] + c * 4096, 4096);
    }
#endif
    noc_async_read_barrier();
#ifdef KVNC_PACK
    // packed: one head (hb); flat tile hb*NT + c, row 0 -> row c of the single tile of each CB
#ifdef KVNC_TPACK
    {   // S31: taps T0..T3 = tiles hb*4 + 0..3 of the prebuilt tap tensor (arg 6); only h1..h3 row by row below
        const auto tp = TensorAccessor(f_a, get_arg_val<uint32_t>(6), 4096);
        for (uint32_t i = 0; i < 4; i++) {
            noc_async_read(tp.get_noc_addr(hb * 4 + i, 0), fb[3 + i], 4096);
        }
    }
    constexpr uint32_t NF = 3;
#else
    constexpr uint32_t NF = 7;
#endif
    for (uint32_t c = 0; c < NT; c++) {
        const uint32_t t = hb * NT + c, rf = 4 * c < 16 ? 4 * c * 64 : 2048 + (4 * c - 16) * 64;
        for (uint32_t i = 0; i < NF; i++) {
            const auto f = TensorAccessor(f_a, get_arg_val<uint32_t>(3 + i), 4096);
            noc_async_read(f.get_noc_addr(t, 0), fb[i] + rf, 64);
            noc_async_read(f.get_noc_addr(t, 1024), fb[i] + rf + 1024, 64);
        }
    }
    if (false)
#endif
    // the conv histories / taps first (they do not depend on this step's projection) ...
    for (uint32_t h = hb; h < he; h++) {
        const uint32_t rf = h < 16 ? h * 64 : 2048 + (h - 16) * 64;      // fp32 row h (face 0 / 2)
        for (uint32_t c = 0; c < NT; c++) {
            const uint32_t t = h * NT + c;
            for (uint32_t i = 0; i < 7; i++) {
                const auto f = TensorAccessor(f_a, get_arg_val<uint32_t>(3 + i), 4096);
                noc_async_read(f.get_noc_addr(t, 0), fb[i] + c * 4096 + rf, 64);
                noc_async_read(f.get_noc_addr(t, 1024), fb[i] + c * 4096 + rf + 1024, 64);
            }
        }
    }
    // ... then kv: with a producer flag (megakernel pairing, args 12 / 13 = semaphore id / count, 0 = none) wait for it
    const uint32_t wsem = get_arg_val<uint32_t>(12), wn = get_arg_val<uint32_t>(13);
    if (wn) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(wsem)), wn);
    }
#ifdef KVNC_PACK
    // packed rows 4c sit at 64-byte aligned L1 offsets (128c, 512 + 128c): read the 32-byte row halves straight in
    for (uint32_t c = 0; c < NT; c++) {
        const uint32_t t = hb * NT + c, rb = 4 * c < 16 ? 4 * c * 32 : 1024 + (4 * c - 16) * 32;
        if (xr == 0) {
            noc_async_read(x.get_noc_addr(xp0 + t, 0), x0 + rb, 32);
            noc_async_read(x.get_noc_addr(xp0 + t, 512), x0 + rb + 512, 32);
        } else {   // ink2: row 1: a 32-byte DRAM read at offset 32 into a 64-aligned slot is wrong; stage rows 0-1, copy row 1
            noc_async_read(x.get_noc_addr(xp0 + t, 0), st + c * 128, 64);
            noc_async_read(x.get_noc_addr(xp0 + t, 512), st + c * 128 + 64, 64);
        }
    }
    if (xr) {
        noc_async_read_barrier();
        for (uint32_t c = 0; c < NT; c++) {
            const uint32_t rb = 4 * c < 16 ? 4 * c * 32 : 1024 + (4 * c - 16) * 32;
            noc_async_read(get_noc_addr(st + c * 128 + xr), x0 + rb, 32);
            noc_async_read(get_noc_addr(st + c * 128 + 64 + xr), x0 + rb + 512, 32);
        }
    }
    noc_async_read(one.get_noc_addr(0, 0), co.get_write_ptr(), 2048);
    noc_async_read_barrier();
    if (false)
#endif
    for (uint32_t h = hb; h < he; h++) {
        for (uint32_t c = 0; c < NT; c++) {
            const uint32_t t = h * NT + c;
            noc_async_read(x.get_noc_addr(xp0 + t, 0), st + t * 128, 64);
            noc_async_read(x.get_noc_addr(xp0 + t, 512), st + t * 128 + 64, 64);
        }
    }
#ifndef KVNC_PACK
    noc_async_read(one.get_noc_addr(0, 0), co.get_write_ptr(), 2048);
    noc_async_read_barrier();
#endif
#ifdef KVNC_PACK
    if (false)
#endif
    for (uint32_t h = hb; h < he; h++) {
        const uint32_t rb = h < 16 ? h * 32 : 1024 + (h - 16) * 32;
        for (uint32_t c = 0; c < NT; c++) {
            const uint32_t t = h * NT + c;
            noc_async_read(get_noc_addr(st + t * 128 + xr), x0 + c * 2048 + rb, 32);
            noc_async_read(get_noc_addr(st + t * 128 + 64 + xr), x0 + c * 2048 + rb + 512, 32);
        }
    }
    noc_async_read_barrier();
#ifdef KVNC_PACK
    constexpr uint32_t NPUSH = 1;
#else
    constexpr uint32_t NPUSH = NT;
#endif
    cx.push_back(NPUSH);
    for (uint32_t i = 0; i < 7; i++) {
        CircularBuffer(cb_h1 + i).push_back(NPUSH);
    }
    co.push_back(1);
}
