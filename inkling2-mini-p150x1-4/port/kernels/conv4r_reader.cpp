// SPDX-License-Identifier: Apache-2.0
// ink2 conv4r: conv4 reader + an optional residual row (cb 8; RES = 1 bf16, 2 fp32).
// ink2 (Exit the Moat, Inkling-2-Mini decode): fused 4-tap causal short conv, one-token step. Reader of one core:
// for each of its tiles (one tile = 32 channels; only row 0 holds data) it reads row 0 of x (bf16 or fp32), of the
// three history rows h1 = x_{t-1}, h2, h3 (fp32) and of the four tap rows T0..T3 (fp32; T3 weights the current
// token) into CB slots whose other rows were zeroed once at start. Row 0 = face 0 row 0 + face 1 row 0.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0, cb_h1 = 1, cb_h2 = 2, cb_h3 = 3, cb_t0 = 4, cb_t1 = 5, cb_t2 = 6, cb_t3 = 7;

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
    constexpr uint32_t RES = get_compile_time_arg_val(t3_a.next_compile_time_args_offset());
    constexpr auto r_a = TensorAccessorArgs<t3_a.next_compile_time_args_offset() + 1>();
    constexpr uint32_t RTB = RES == 2 ? 4096 : 2048, RFACE = RES == 2 ? 1024 : 512, RROW = RES == 2 ? 64 : 32;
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
    const auto rs = TensorAccessor(r_a, get_arg_val<uint32_t>(11), RTB);  // first page of x (x may be a slice of a merged projection row)
    // ink2 v2: every CB holds all n tiles of this core; zero once, issue every row read, one barrier, push all
#ifdef C4R_OLDZERO
    zero_cb(cb_x, n * XTB);
    for (uint32_t c = cb_h1; c <= cb_t3; c++) {
        zero_cb(c, n * 4096);
    }
    if constexpr (RES) {
        zero_cb(8, n * RTB);
    }
#else
    {   // one zeroed tile (h1's first), then one local read per CB tile
        const uint32_t z0 = CircularBuffer(cb_h1).get_write_ptr();
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t o = 0; o < 4096; o += 512) noc_async_read(zeros, z0 + o, 512);
        noc_async_read_barrier();
        const uint64_t zt = get_noc_addr(z0);
        const uint32_t bx0 = CircularBuffer(cb_x).get_write_ptr();
        for (uint32_t k = 0; k < n; k++) noc_async_read(zt, bx0 + k * XTB, XTB);
        for (uint32_t c = cb_h1; c <= cb_t3; c++) {
            const uint32_t p = CircularBuffer(c).get_write_ptr();
            for (uint32_t k = (c == cb_h1 ? 1 : 0); k < n; k++) noc_async_read(zt, p + k * 4096, 4096);
        }
        if constexpr (RES) {
            const uint32_t p = CircularBuffer(8).get_write_ptr();
            for (uint32_t k = 0; k < n; k++) noc_async_read(zt, p + k * RTB, RTB);
        }
    }
#endif
    noc_async_read_barrier();
    for (uint32_t c = cb_x; c <= cb_t3; c++) {
        CircularBuffer(c).reserve_back(n);
    }
    uint32_t br = 0;
    if constexpr (RES) {
        CircularBuffer(8).reserve_back(n);
        br = CircularBuffer(8).get_write_ptr();
    }
    const uint32_t bx = CircularBuffer(cb_x).get_write_ptr();
    uint32_t b[8];
    for (uint32_t c = cb_h1; c <= cb_t3; c++) {
        b[c] = CircularBuffer(c).get_write_ptr();
    }
    // histories, taps and the residual first (not produced in this step) ...
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t t = i0 + k;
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
        if constexpr (RES) {
            noc_async_read(rs.get_noc_addr(t, 0), br + k * RTB, RROW);
            noc_async_read(rs.get_noc_addr(t, RFACE), br + k * RTB + RFACE, RROW);
        }
    }
    // ... then x: with a producer flag (args 12 / 13 = semaphore id / count, 0 = none) wait until x is written
    if (get_arg_val<uint32_t>(13)) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(12))),
                               get_arg_val<uint32_t>(13));
    }
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t t = i0 + k;
        noc_async_read(x.get_noc_addr(xp0 + t, 0), bx + k * XTB, XROW);
        noc_async_read(x.get_noc_addr(xp0 + t, XFACE), bx + k * XTB + XFACE, XROW);
    }
    noc_async_read_barrier();
    for (uint32_t c = cb_x; c <= cb_t3; c++) {
        CircularBuffer(c).push_back(n);
    }
    if constexpr (RES) {
        CircularBuffer(8).push_back(n);
    }
}
