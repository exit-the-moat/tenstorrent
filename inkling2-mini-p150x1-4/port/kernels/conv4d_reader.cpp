// SPDX-License-Identifier: Apache-2.0
// ink2 conv4d: the conv4 reader + dynamic taps (Inkling global k / v): D tiles (cb 8..11, lag 0..3) get row 0 = the
// head scalar d[h*4 + lag] of the small projection row d [1,1,1,32] (bf16), h = tile / 4 (128 channels per head).
// ink2 (Exit the Moat, Inkling-2-Mini decode): fused 4-tap causal short conv, one-token step. Reader of one core:
// for each of its tiles (one tile = 32 channels; only row 0 holds data) it reads row 0 of x (bf16 or fp32), of the
// three history rows h1 = x_{t-1}, h2, h3 (fp32) and of the four tap rows T0..T3 (fp32; T3 weights the current
// token) into CB slots whose other rows were zeroed once at start. Row 0 = face 0 row 0 + face 1 row 0.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0, cb_h1 = 1, cb_h2 = 2, cb_h3 = 3, cb_t0 = 4, cb_t1 = 5, cb_t2 = 6, cb_t3 = 7, cb_d0 = 8,
                   cb_stg = 12;

inline void zero_cb(uint32_t cb, uint32_t bytes) {
    CircularBuffer c(cb);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    const uint32_t p = c.get_write_ptr();
    for (uint32_t o = 0; o < bytes; o += 512) {
        noc_async_read(zeros, p + o, 512);
    }
}

template <typename A>
inline void read_row0(const A& src, uint32_t tile, uint32_t cb, uint32_t face, uint32_t row) {
    CircularBuffer c(cb);
    c.reserve_back(1);
    const uint32_t p = c.get_write_ptr();
    noc_async_read(src.get_noc_addr(tile, 0), p, row);
    noc_async_read(src.get_noc_addr(tile, face), p + face, row);
}

void kernel_main() {
    constexpr uint32_t X_F32 = get_compile_time_arg_val(0);
    constexpr auto x_a = TensorAccessorArgs<1>();
    constexpr auto h1_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto h2_a = TensorAccessorArgs<h1_a.next_compile_time_args_offset()>();
    constexpr auto h3_a = TensorAccessorArgs<h2_a.next_compile_time_args_offset()>();
    constexpr auto t0_a = TensorAccessorArgs<h3_a.next_compile_time_args_offset()>();
    constexpr auto t1_a = TensorAccessorArgs<t0_a.next_compile_time_args_offset()>();
    constexpr auto t2_a = TensorAccessorArgs<t1_a.next_compile_time_args_offset()>();
    constexpr auto t3_a = TensorAccessorArgs<t2_a.next_compile_time_args_offset()>();
    constexpr auto d_a = TensorAccessorArgs<t3_a.next_compile_time_args_offset()>();
    constexpr uint32_t XTB = X_F32 ? 4096 : 2048, XFACE = X_F32 ? 1024 : 512, XROW = X_F32 ? 64 : 32;
    const uint32_t i0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto x = TensorAccessor(x_a, get_arg_val<uint32_t>(2), XTB);
    const auto h1 = TensorAccessor(h1_a, get_arg_val<uint32_t>(3), 4096);
    const auto h2 = TensorAccessor(h2_a, get_arg_val<uint32_t>(4), 4096);
    const auto h3 = TensorAccessor(h3_a, get_arg_val<uint32_t>(5), 4096);
    const auto t0 = TensorAccessor(t0_a, get_arg_val<uint32_t>(6), 4096);
    const auto t1 = TensorAccessor(t1_a, get_arg_val<uint32_t>(7), 4096);
    const auto t2 = TensorAccessor(t2_a, get_arg_val<uint32_t>(8), 4096);
    const auto t3 = TensorAccessor(t3_a, get_arg_val<uint32_t>(9), 4096);
    const uint32_t xp0 = get_arg_val<uint32_t>(10);
    const auto dd = TensorAccessor(d_a, get_arg_val<uint32_t>(11), 2048);  // first page of x (x may be a slice of a merged projection row)
    const uint32_t xr = get_arg_val<uint32_t>(12), dpg = get_arg_val<uint32_t>(13);   // ink2: row of x / dsmall (0 | 1), dsmall page
    // ink2 v2: every CB holds all n tiles of this core; zero once, issue every row read, one barrier, push all
#ifdef C4D_OLDZERO
    zero_cb(cb_x, n * XTB);
    for (uint32_t c = cb_h1; c <= cb_t3 + 4; c++) {
        zero_cb(c, n * 4096);
    }
#else
    {   // one zeroed tile (h1's first), then one local read per CB tile (S10a)
        const uint32_t z0 = CircularBuffer(cb_h1).get_write_ptr();
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t o = 0; o < 4096; o += 512) {
            noc_async_read(zeros, z0 + o, 512);
        }
        noc_async_read_barrier();
        const uint64_t zt = get_noc_addr(z0);
        const uint32_t bx0 = CircularBuffer(cb_x).get_write_ptr();
        for (uint32_t k = 0; k < n; k++) {
            noc_async_read(zt, bx0 + k * XTB, XTB);
        }
        for (uint32_t c = cb_h1; c <= cb_t3 + 4; c++) {
            const uint32_t p = CircularBuffer(c).get_write_ptr();
            for (uint32_t k = (c == cb_h1 ? 1 : 0); k < n; k++) {
                noc_async_read(zt, p + k * 4096, 4096);
            }
        }
    }
#endif
    noc_async_read_barrier();
    CircularBuffer stg(cb_stg);
    stg.reserve_back(1);
    const uint32_t sp = stg.get_write_ptr();
    noc_async_read(dd.get_noc_addr(dpg, 0), sp, 64);
    noc_async_read(dd.get_noc_addr(dpg, 512), sp + 64, 64);
    for (uint32_t c = cb_x; c <= cb_t3; c++) {
        CircularBuffer(c).reserve_back(n);
    }
    const uint32_t bx = CircularBuffer(cb_x).get_write_ptr();
    uint32_t b[8];
    for (uint32_t c = cb_h1; c <= cb_t3; c++) {
        b[c] = CircularBuffer(c).get_write_ptr();
    }
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t t = i0 + k;
        noc_async_read(x.get_noc_addr(xp0 + t, xr * XROW), bx + k * XTB, XROW);
        noc_async_read(x.get_noc_addr(xp0 + t, XFACE + xr * XROW), bx + k * XTB + XFACE, XROW);
        const uint32_t o = k * 4096;
        noc_async_read(h1.get_noc_addr(t, 0), b[1] + o, 64);
        noc_async_read(h1.get_noc_addr(t, 1024), b[1] + o + 1024, 64);
        noc_async_read(h2.get_noc_addr(t, 0), b[2] + o, 64);
        noc_async_read(h2.get_noc_addr(t, 1024), b[2] + o + 1024, 64);
        noc_async_read(h3.get_noc_addr(t, 0), b[3] + o, 64);
        noc_async_read(h3.get_noc_addr(t, 1024), b[3] + o + 1024, 64);
        noc_async_read(t0.get_noc_addr(t, 0), b[4] + o, 64);
        noc_async_read(t0.get_noc_addr(t, 1024), b[4] + o + 1024, 64);
        noc_async_read(t1.get_noc_addr(t, 0), b[5] + o, 64);
        noc_async_read(t1.get_noc_addr(t, 1024), b[5] + o + 1024, 64);
        noc_async_read(t2.get_noc_addr(t, 0), b[6] + o, 64);
        noc_async_read(t2.get_noc_addr(t, 1024), b[6] + o + 1024, 64);
        noc_async_read(t3.get_noc_addr(t, 0), b[7] + o, 64);
        noc_async_read(t3.get_noc_addr(t, 1024), b[7] + o + 1024, 64);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* d16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(sp);
    for (uint32_t lag = 0; lag < 4; lag++) {
        CircularBuffer cd(cb_d0 + lag);
        cd.reserve_back(n);
        volatile tt_l1_ptr uint32_t* dw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cd.get_write_ptr());
        for (uint32_t k = 0; k < n; k++) {
            const uint32_t c = ((i0 + k) / 4) * 4 + lag;               // head of this tile, lag
            const uint32_t v = static_cast<uint32_t>(d16[(c < 16 ? c : 32 + (c - 16)) + 16 * xr]) << 16;
            for (uint32_t w = 0; w < 16; w++) {
                dw[k * 1024 + w] = v;                                    // face 0 row 0
                dw[k * 1024 + 256 + w] = v;                              // face 1 row 0
            }
        }
        cd.push_back(n);
    }
    for (uint32_t c = cb_x; c <= cb_t3; c++) {
        CircularBuffer(c).push_back(n);
    }
}
