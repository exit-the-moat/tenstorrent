// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// p3_hc: 110-core fused prefill HC pre (with optional fused inject h_new = h_prev + inj_v * o_prev).
// Distributes all 4*MT independent (r, j) units across ALL 110 cores for BOTH FUSE_INJ=0 and FUSE_INJ=1!
// Batched 16-tile DRAM read bursts (1-pass L1-resident h/h_new).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in = 0, cb_w = 1, cb_ones = 2, cb_o = 3, cb_l = 4, cb_sel = 5, cb_hrow = 7;
constexpr uint32_t TB = 2048;

void kernel_main() {
    constexpr uint32_t NT       = get_compile_time_arg_val(0); // 64 (H / 32)
    constexpr uint32_t KS       = get_compile_time_arg_val(1); // MT * NT
    constexpr uint32_t FUSE_INJ = get_compile_time_arg_val(2);
    constexpr auto h_a          = TensorAccessorArgs<3>();
    constexpr auto w_a          = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto o_a          = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto l_a          = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();

    const uint32_t h_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t l_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t u0     = get_arg_val<uint32_t>(0);
    const uint32_t u1     = get_arg_val<uint32_t>(1);

    const auto hh = TensorAccessor(h_a, h_addr, TB);
    const auto ww = TensorAccessor(w_a, w_addr, TB);
    CircularBuffer cin(cb_in), cw(cb_w), c1(cb_ones), chrow(cb_hrow);

    // Build cb_ones (all 1.0 bf16) locally in L1
    c1.reserve_back(1);
    uint32_t* o32 = reinterpret_cast<uint32_t*>(c1.get_write_ptr());
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < 512; i++) o32[i] = 0x3F803F80u;
    asm volatile("" ::: "memory");
    c1.push_back(1);

    if constexpr (FUSE_INJ == 1) {
        // Build 4 selector tiles S_0..S_3 locally in L1
        CircularBuffer csel(cb_sel);
        csel.reserve_back(4);
        const uint32_t sbase = csel.get_write_ptr();
        uint32_t* sp = reinterpret_cast<uint32_t*>(sbase);
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 4 * 512; i++) sp[i] = 0;
        for (uint32_t j = 0; j < 4; j++) {
            uint32_t* tj = reinterpret_cast<uint32_t*>(sbase + j * TB);
            const uint32_t r0 = j * 8;
            #pragma GCC unroll 8
            for (uint32_t i = 0; i < 8; i++) {
                tj[r0 + i] = 0x3F803F80u;
                tj[128 + r0 + i] = 0x3F803F80u;
            }
        }
        asm volatile("" ::: "memory");
        csel.push_back(4);

        const auto oo = TensorAccessor(o_a, o_addr, TB);
        const auto ll = TensorAccessor(l_a, l_addr, TB);
        CircularBuffer co(cb_o), cl(cb_l);

        // Process contiguous (r, j) units u = r*4 + j across ALL 110 cores!
        // Cache o_in[r] and inj_v[r] across consecutive j of the same row r (avoids re-reading o_in!).
        uint32_t last_r = 0xFFFFFFFFu;
        for (uint32_t u = u0; u < u1; u++) {
            const uint32_t r = u >> 2;
            const uint32_t j = u & 3;
            const uint32_t hbase = j * KS + r * NT;
            const bool new_r = (r != last_r);
            last_r = r;

            if (new_r) {
                cl.reserve_back(1);
                noc_async_read(ll.get_noc_addr(r), cl.get_write_ptr(), TB);
                noc_async_read_barrier();
                cl.push_back(1);

                for (uint32_t b = 0; b < NT; b += 16) {
                    co.reserve_back(16);
                    const uint32_t po = co.get_write_ptr();
                    for (uint32_t k = 0; k < 16; k++) {
                        noc_async_read(oo.get_noc_addr(r * NT + b + k), po + k * TB, TB);
                    }
                    noc_async_read_barrier();
                    co.push_back(16);
                }
            }

            // Stream h_prev in 16-tile bursts into 32-tile double-buffered cb_in
            for (uint32_t b = 0; b < NT; b += 16) {
                cin.reserve_back(16);
                const uint32_t pin = cin.get_write_ptr();
                for (uint32_t k = 0; k < 16; k++) {
                    noc_async_read(hh.get_noc_addr(hbase + b + k), pin + k * TB, TB);
                }
                noc_async_read_barrier();
                cin.push_back(16);
            }
            // Stream nw[j, 0..NT-1] in 16-tile bursts into 32-tile double-buffered cb_w
            for (uint32_t b = 0; b < NT; b += 16) {
                cw.reserve_back(16);
                const uint32_t pw = cw.get_write_ptr();
                for (uint32_t k = 0; k < 16; k++) {
                    noc_async_read(ww.get_noc_addr(j * NT + b + k), pw + k * TB, TB);
                }
                noc_async_read_barrier();
                cw.push_back(16);
            }
        }
    } else {
        for (uint32_t u = u0; u < u1; u++) {
            const uint32_t r = u >> 2;
            const uint32_t j = u & 3;
            const uint32_t hbase = j * KS + r * NT;
            for (uint32_t b = 0; b < NT; b += 16) {
                chrow.reserve_back(16);
                const uint32_t ph = chrow.get_write_ptr();
                for (uint32_t k = 0; k < 16; k++) {
                    noc_async_read(hh.get_noc_addr(hbase + b + k), ph + k * TB, TB);
                }
                noc_async_read_barrier();
                chrow.push_back(16);
            }
            for (uint32_t b = 0; b < NT; b += 16) {
                cw.reserve_back(16);
                const uint32_t pw = cw.get_write_ptr();
                for (uint32_t k = 0; k < 16; k++) {
                    noc_async_read(ww.get_noc_addr(j * NT + b + k), pw + k * TB, TB);
                }
                noc_async_read_barrier();
                cw.push_back(16);
            }
        }
    }
}
