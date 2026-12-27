// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// PFL_PLE_FAST: 110-core fused PLE gate+rms_norm reader.
// Work unit u = j * MT + mt (4 * MT units: 256 @ C=2048, 512 @ C=4096).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_h = 0, cb_k = 1, cb_vr = 2, cb_wkq = 3, cb_wc = 4, cb_ones = 5;

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);  // 64
    constexpr auto h_a    = TensorAccessorArgs<2>();
    constexpr auto kr_a   = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto vr_a   = TensorAccessorArgs<kr_a.next_compile_time_args_offset()>();
    constexpr auto wkq_a  = TensorAccessorArgs<vr_a.next_compile_time_args_offset()>();
    constexpr auto wc_a   = TensorAccessorArgs<wkq_a.next_compile_time_args_offset()>();
    constexpr auto one_a  = TensorAccessorArgs<wc_a.next_compile_time_args_offset()>();

    const uint32_t h_addr   = get_arg_val<uint32_t>(0);
    const uint32_t kr_addr  = get_arg_val<uint32_t>(1);
    const uint32_t vr_addr  = get_arg_val<uint32_t>(2);
    const uint32_t wkq_addr = get_arg_val<uint32_t>(3);
    const uint32_t wc_addr  = get_arg_val<uint32_t>(4);
    const uint32_t one_addr = get_arg_val<uint32_t>(5);
    const uint32_t u0       = get_arg_val<uint32_t>(6);
    const uint32_t u1       = get_arg_val<uint32_t>(7);

    constexpr uint32_t TB = 2048;
    constexpr uint32_t B = 8;
    const auto ht   = TensorAccessor(h_a,   h_addr,   TB);
    const auto krt  = TensorAccessor(kr_a,  kr_addr,  TB);
    const auto vrt  = TensorAccessor(vr_a,  vr_addr,  TB);
    const auto wkqt = TensorAccessor(wkq_a, wkq_addr, TB);
    const auto wct  = TensorAccessor(wc_a,  wc_addr,  TB);
    const auto onet = TensorAccessor(one_a, one_addr, TB);

    CircularBuffer ch(cb_h), ck(cb_k), cvr(cb_vr), cwkq(cb_wkq), cwc(cb_wc), cones(cb_ones);

    // Load ones tile once
    cones.reserve_back(1);
    noc_async_read(onet.get_noc_addr(0, 0), cones.get_write_ptr(), TB);
    noc_async_read_barrier();
    cones.push_back(1);

    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t j  = u / MT;
        const uint32_t mt = u - j * MT;

        const uint32_t h_base  = (j * MT + mt) * NT;
        const uint32_t kr_base = (mt * 4 + j) * NT;
        const uint32_t vr_base = mt * NT;
        const uint32_t w_base  = j * NT;

        // Pass 1: stream h, kr, vr, wkq in 8-tile bursts (vr kept in 64-tile cb_vr for Pass 2!)
        cvr.reserve_back(NT);
        const uint32_t pvr0 = cvr.get_write_ptr();
        for (uint32_t b = 0; b < NT; b += B) {
            ch.reserve_back(B);
            ck.reserve_back(B);
            cwkq.reserve_back(B);
            const uint32_t ph = ch.get_write_ptr();
            const uint32_t pk = ck.get_write_ptr();
            const uint32_t pw = cwkq.get_write_ptr();
            for (uint32_t i = 0; i < B; i++) {
                const uint32_t c = b + i;
                noc_async_read(ht.get_noc_addr(h_base + c, 0), ph + i * TB, TB);
                noc_async_read(krt.get_noc_addr(kr_base + c, 0), pk + i * TB, TB);
                noc_async_read(vrt.get_noc_addr(vr_base + c, 0), pvr0 + c * TB, TB);
                noc_async_read(wkqt.get_noc_addr(w_base + c, 0), pw + i * TB, TB);
            }
            noc_async_read_barrier();
            ch.push_back(B);
            ck.push_back(B);
            cwkq.push_back(B);
        }
        cvr.push_back(NT);

        // Pass 2: stream wc in 8-tile bursts
        for (uint32_t b = 0; b < NT; b += B) {
            cwc.reserve_back(B);
            const uint32_t pwc = cwc.get_write_ptr();
            for (uint32_t i = 0; i < B; i++) {
                noc_async_read(wct.get_noc_addr(w_base + b + i, 0), pwc + i * TB, TB);
            }
            noc_async_read_barrier();
            cwc.push_back(B);
        }
    }
}
