// SPDX-License-Identifier: Apache-2.0
// ink2-small: MoE tail (combine + MLP conv4 + residual add) as a phase of the persistent MoE program (emm4x_dm.cpp):
// the logic of tail_reader.cpp / conv4_writer.cpp with CB ids outside the ExpertMM4 set and the 8 fp32 row inputs
// (h1, h2, h3, T0..T3, resid) in ONE CB (TH, tile k of input q at page q*n + k).
#pragma once
constexpr uint32_t TD = 12, TW = 13, TT = 14, TS = 15, TH = 17, TO = 20, TXF = 21, TSC = 22;

// compile-time args at CT0: [K, HT, accessors d, w, h1, h2, h3, t0, t1, t2, t3, r]; runtime at RT0:
// [i0, n, addr d, w, h1, h2, h3, t0, t1, t2, t3, r]
template <uint32_t CT0, uint32_t RT0>
inline void tail_reader_phase() {
    constexpr uint32_t K = get_compile_time_arg_val(CT0);
    constexpr uint32_t HT = get_compile_time_arg_val(CT0 + 1);
    constexpr auto d_a = TensorAccessorArgs<CT0 + 2>();
    constexpr auto w_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto h1_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto h2_a = TensorAccessorArgs<h1_a.next_compile_time_args_offset()>();
    constexpr auto h3_a = TensorAccessorArgs<h2_a.next_compile_time_args_offset()>();
    constexpr auto t0_a = TensorAccessorArgs<h3_a.next_compile_time_args_offset()>();
    constexpr auto t1_a = TensorAccessorArgs<t0_a.next_compile_time_args_offset()>();
    constexpr auto t2_a = TensorAccessorArgs<t1_a.next_compile_time_args_offset()>();
    constexpr auto t3_a = TensorAccessorArgs<t2_a.next_compile_time_args_offset()>();
    constexpr auto r_a = TensorAccessorArgs<t3_a.next_compile_time_args_offset()>();
    const uint32_t i0 = get_arg_val<uint32_t>(RT0), n = get_arg_val<uint32_t>(RT0 + 1);
    const auto dd = TensorAccessor(d_a, get_arg_val<uint32_t>(RT0 + 2), 2048);
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(RT0 + 3), 4096);
    const auto h1 = TensorAccessor(h1_a, get_arg_val<uint32_t>(RT0 + 4), 4096);
    const auto h2 = TensorAccessor(h2_a, get_arg_val<uint32_t>(RT0 + 5), 4096);
    const auto h3 = TensorAccessor(h3_a, get_arg_val<uint32_t>(RT0 + 6), 4096);
    const auto t0 = TensorAccessor(t0_a, get_arg_val<uint32_t>(RT0 + 7), 4096);
    const auto t1 = TensorAccessor(t1_a, get_arg_val<uint32_t>(RT0 + 8), 4096);
    const auto t2 = TensorAccessor(t2_a, get_arg_val<uint32_t>(RT0 + 9), 4096);
    const auto t3 = TensorAccessor(t3_a, get_arg_val<uint32_t>(RT0 + 10), 4096);
    const auto rr = TensorAccessor(r_a, get_arg_val<uint32_t>(RT0 + 11), 4096);
    CircularBuffer cd(TD), cw(TW), ct(TT), cs(TS), chh(TH);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    ct.reserve_back(1);
    cw.reserve_back(1);
    cd.reserve_back(n);
    cs.reserve_back(1);
    chh.reserve_back(8 * n);
    const uint32_t tp = ct.get_write_ptr(), wp = cw.get_write_ptr(), dp = cd.get_write_ptr(), stg = cs.get_write_ptr();
    const uint32_t hb = chh.get_write_ptr();
    for (uint32_t o = 0; o < 4096; o += 512) noc_async_read(zeros, wp + o, 512);
    for (uint32_t o = 0; o < n * 2048; o += 512) noc_async_read(zeros, dp + o, 512);
    for (uint32_t o = 0; o < 8 * n * 4096; o += 512) noc_async_read(zeros, hb + o, 512);
    noc_async_read(ww.get_noc_addr(0, 0), tp, 1024);
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t s = 0; s < K; s++) {
#ifdef BS_TAILP_R
            if (s < BS_TP_S0 || s >= BS_TP_S1) continue;   // ink2: the other cards' slots stay zero (as Comb8PEP)
#endif
            const uint32_t pg = s * HT + i0 + i, sp = stg + (i * K + s) * 128;
            noc_async_read(dd.get_noc_addr(pg, 0), sp, 64);
            noc_async_read(dd.get_noc_addr(pg, 512), sp + 64, 64);
        }
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t t = i0 + i;
#define ROW0(acc, q)                                                                           \
    noc_async_read(acc.get_noc_addr(t, 0), hb + ((q) * n + i) * 4096, 64);                      \
    noc_async_read(acc.get_noc_addr(t, 1024), hb + ((q) * n + i) * 4096 + 1024, 64);
#ifndef BS_TAILP_R
        ROW0(h1, 0) ROW0(h2, 1) ROW0(h3, 2) ROW0(t0, 3) ROW0(t1, 4) ROW0(t2, 5) ROW0(t3, 6) ROW0(rr, 7)
#else
        ROW0(t3, 6)   // ink2 BS_TAILP: T3 = the ones row (NOC), the rest stays zero -> the tail conv returns x
#endif
#undef ROW0
        for (uint32_t s = 0; s < K; s++) {
#ifdef BS_TAILP_R
            if (s < BS_TP_S0 || s >= BS_TP_S1) continue;
#endif
            const uint32_t sp = stg + (i * K + s) * 128, ro = s * 32;
            noc_async_read(get_noc_addr(sp), dp + i * 2048 + ro, 32);
            noc_async_read(get_noc_addr(sp + 64), dp + i * 2048 + 512 + ro, 32);
        }
    }
    volatile tt_l1_ptr uint32_t* wv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wp);
    for (uint32_t k = 0; k < K; k++) wv[k] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tp + k * 64);
#ifdef BS_TAILP_R
    for (uint32_t k = 0; k < K; k++)
        if (k < BS_TP_S0 || k >= BS_TP_S1) wv[k] = 0;
#endif
    noc_async_read_barrier();
    cw.push_back(1);
    cd.push_back(n);
    chh.push_back(8 * n);
}

// compile-time at CT0: [accessors out, h1, h2, h3]; runtime at RT0: [i0, n, addr out, h1, h2, h3] (out bf16)
template <uint32_t CT0, uint32_t RT0>
inline void tail_writer_phase() {
    constexpr auto o_a = TensorAccessorArgs<CT0>();
    constexpr auto h1_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto h2_a = TensorAccessorArgs<h1_a.next_compile_time_args_offset()>();
    constexpr auto h3_a = TensorAccessorArgs<h2_a.next_compile_time_args_offset()>();
    constexpr uint32_t OTB = 2048;
    const uint32_t i0 = get_arg_val<uint32_t>(RT0), n = get_arg_val<uint32_t>(RT0 + 1);
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(RT0 + 2), OTB);
    const auto h1 = TensorAccessor(h1_a, get_arg_val<uint32_t>(RT0 + 3), 4096);
    const auto h2 = TensorAccessor(h2_a, get_arg_val<uint32_t>(RT0 + 4), 4096);
    const auto h3 = TensorAccessor(h3_a, get_arg_val<uint32_t>(RT0 + 5), 4096);
    CircularBuffer co(TO), cx(TXF), cs(TSC);
#ifdef BS_TAILP_W
    {   // ink2: the partial row only (no conv state)
        co.wait_front(n);
        const uint32_t op0 = co.get_read_ptr();
        for (uint32_t k = 0; k < n; k++) noc_async_write(op0 + k * OTB, o.get_noc_addr(i0 + k, 0), OTB);
        noc_async_write_barrier();
        co.pop_front(n);
        return;
    }
#endif
    cs.reserve_back(1);
    const uint32_t s = cs.get_write_ptr();
    co.wait_front(n);
    cx.wait_front(n);
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t t = i0 + k, sp = s + k * 256;
        noc_async_read(h2.get_noc_addr(t, 0), sp, 64);
        noc_async_read(h2.get_noc_addr(t, 1024), sp + 64, 64);
        noc_async_read(h1.get_noc_addr(t, 0), sp + 128, 64);
        noc_async_read(h1.get_noc_addr(t, 1024), sp + 192, 64);
    }
    noc_async_read_barrier();
    const uint32_t xp = cx.get_read_ptr(), op = co.get_read_ptr();
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t t = i0 + k, sp = s + k * 256;
        noc_async_write(sp, h3.get_noc_addr(t, 0), 64);
        noc_async_write(sp + 64, h3.get_noc_addr(t, 1024), 64);
        noc_async_write(sp + 128, h2.get_noc_addr(t, 0), 64);
        noc_async_write(sp + 192, h2.get_noc_addr(t, 1024), 64);
        noc_async_write(xp + k * 4096, h1.get_noc_addr(t, 0), 64);
        noc_async_write(xp + k * 4096 + 1024, h1.get_noc_addr(t, 1024), 64);
        noc_async_write(op + k * OTB, o.get_noc_addr(t, 0), OTB);
    }
    noc_async_write_barrier();
    co.pop_front(n);
    cx.pop_front(n);
}
