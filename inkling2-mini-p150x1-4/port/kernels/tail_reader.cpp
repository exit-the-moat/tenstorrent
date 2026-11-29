// SPDX-License-Identifier: Apache-2.0
// ink2-small: MoE tail in one program (combine + MLP short conv + residual add), reader. Per H tile t of this core:
//  the packed slot tile D_t (row s = row 0 of tile t of slot s of d [1,K,1,H] bf16, rest 0; as comb8p), the weight
//  tile W (row 0 = w_0..w_{K-1}), conv history h1..h3 and taps T0..T3 (row 0, fp32), residual row (fp32).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_d = 0, cb_w = 1, cb_tmp = 2, cb_stg = 3, cb_h1 = 4, cb_t0 = 7, cb_r = 11;

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t HT = get_compile_time_arg_val(1);
    constexpr auto d_a = TensorAccessorArgs<2>();
    constexpr auto w_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto h1_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto h2_a = TensorAccessorArgs<h1_a.next_compile_time_args_offset()>();
    constexpr auto h3_a = TensorAccessorArgs<h2_a.next_compile_time_args_offset()>();
    constexpr auto t0_a = TensorAccessorArgs<h3_a.next_compile_time_args_offset()>();
    constexpr auto t1_a = TensorAccessorArgs<t0_a.next_compile_time_args_offset()>();
    constexpr auto t2_a = TensorAccessorArgs<t1_a.next_compile_time_args_offset()>();
    constexpr auto t3_a = TensorAccessorArgs<t2_a.next_compile_time_args_offset()>();
    constexpr auto r_a = TensorAccessorArgs<t3_a.next_compile_time_args_offset()>();
    const uint32_t i0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto dd = TensorAccessor(d_a, get_arg_val<uint32_t>(2), 2048);
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(3), 4096);
    const auto h1 = TensorAccessor(h1_a, get_arg_val<uint32_t>(4), 4096);
    const auto h2 = TensorAccessor(h2_a, get_arg_val<uint32_t>(5), 4096);
    const auto h3 = TensorAccessor(h3_a, get_arg_val<uint32_t>(6), 4096);
    const auto t0 = TensorAccessor(t0_a, get_arg_val<uint32_t>(7), 4096);
    const auto t1 = TensorAccessor(t1_a, get_arg_val<uint32_t>(8), 4096);
    const auto t2 = TensorAccessor(t2_a, get_arg_val<uint32_t>(9), 4096);
    const auto t3 = TensorAccessor(t3_a, get_arg_val<uint32_t>(10), 4096);
    const auto rr = TensorAccessor(r_a, get_arg_val<uint32_t>(11), 4096);
    CircularBuffer cd(cb_d), cw(cb_w), ct(cb_tmp), cs(cb_stg);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    ct.reserve_back(1);
    cw.reserve_back(1);
    cd.reserve_back(n);
    cs.reserve_back(1);
    for (uint32_t c = cb_h1; c <= cb_r; c++) CircularBuffer(c).reserve_back(n);
    const uint32_t tp = ct.get_write_ptr(), wp = cw.get_write_ptr(), dp = cd.get_write_ptr(), stg = cs.get_write_ptr();
    uint32_t b[12];
    for (uint32_t c = cb_h1; c <= cb_r; c++) b[c] = CircularBuffer(c).get_write_ptr();
    // remote reads go to staging / row 0 only after the zero fills landed (one barrier between)
    for (uint32_t o = 0; o < 4096; o += 512) noc_async_read(zeros, wp + o, 512);
    noc_async_read_barrier();   // wp is the zero template now (its K weights are written by the RISC below)
    for (uint32_t i = 0; i < n; i++) noc_async_read(get_noc_addr(wp), dp + i * 2048, 2048);
    for (uint32_t c = cb_h1; c <= cb_r; c++)
        for (uint32_t i = 0; i < n; i++) noc_async_read(get_noc_addr(wp), b[c] + i * 4096, 4096);
    noc_async_read(ww.get_noc_addr(0, 0), tp, 1024);
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t s = 0; s < K; s++) {
            const uint32_t pg = s * HT + i0 + i, sp = stg + (i * K + s) * 128;
            noc_async_read(dd.get_noc_addr(pg, 0), sp, 64);
            noc_async_read(dd.get_noc_addr(pg, 512), sp + 64, 64);
        }
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t t = i0 + i, o = i * 4096;
#define ROW0(acc, c)                                                \
    noc_async_read(acc.get_noc_addr(t, 0), b[c] + o, 64);           \
    noc_async_read(acc.get_noc_addr(t, 1024), b[c] + o + 1024, 64);
        ROW0(h1, 4) ROW0(h2, 5) ROW0(h3, 6) ROW0(t0, 7) ROW0(t1, 8) ROW0(t2, 9) ROW0(t3, 10) ROW0(rr, 11)
#undef ROW0
        for (uint32_t s = 0; s < K; s++) {
            const uint32_t sp = stg + (i * K + s) * 128, ro = s * 32;
            noc_async_read(get_noc_addr(sp), dp + i * 2048 + ro, 32);
            noc_async_read(get_noc_addr(sp + 64), dp + i * 2048 + 512 + ro, 32);
        }
    }
    volatile tt_l1_ptr uint32_t* wv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wp);
    for (uint32_t k = 0; k < K; k++) wv[k] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tp + k * 64);
    noc_async_read_barrier();
    cw.push_back(1);
    cd.push_back(n);
    for (uint32_t c = cb_h1; c <= cb_r; c++) CircularBuffer(c).push_back(n);
}
