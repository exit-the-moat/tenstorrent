// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// p3_hc: 110-core pipelined standalone prefill inject reader: h_new = h + inj_v * out.
// Work units u in [u0, u1): r = u >> 1, half = u & 1 (32 col tiles/unit). Keeps out[r, half] in L1 across all 4 streams!
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in = 0, cb_o = 1, cb_l = 2, cb_sel = 3;
constexpr uint32_t TB = 2048;

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0); // 64
    constexpr uint32_t KS = get_compile_time_arg_val(1); // MT * NT
    constexpr auto h_a    = TensorAccessorArgs<2>();
    constexpr auto o_a    = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto l_a    = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();

    const uint32_t h_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t l_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t u0     = get_arg_val<uint32_t>(0);
    const uint32_t u1     = get_arg_val<uint32_t>(1);

    const auto hh = TensorAccessor(h_a, h_addr, TB);
    const auto oo = TensorAccessor(o_a, o_addr, TB);
    const auto ll = TensorAccessor(l_a, l_addr, TB);
    CircularBuffer cin(cb_in), co(cb_o), cl(cb_l), csel(cb_sel);
    constexpr uint32_t HALF_NT = NT / 2;

    // Build 4 selector tiles S_0..S_3 locally in L1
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

    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t r = u >> 1;
        const uint32_t half = u & 1;
        const uint32_t t0 = half * HALF_NT;

        cl.reserve_back(1);
        noc_async_read(ll.get_noc_addr(r), cl.get_write_ptr(), TB);
        noc_async_read_barrier();
        cl.push_back(1);

        // Read HALF_NT (32) tiles of out into L1-resident cb_o in 2 bursts of 16
        for (uint32_t b = 0; b < HALF_NT; b += 16) {
            co.reserve_back(16);
            const uint32_t po = co.get_write_ptr();
            for (uint32_t k = 0; k < 16; k++) {
                noc_async_read(oo.get_noc_addr(r * NT + t0 + b + k), po + k * TB, TB);
            }
            noc_async_read_barrier();
            co.push_back(16);
        }

        for (uint32_t j = 0; j < 4; j++) {
            const uint32_t hbase = j * KS + r * NT + t0;
            for (uint32_t b = 0; b < HALF_NT; b += 8) {
                cin.reserve_back(8);
                const uint32_t pin = cin.get_write_ptr();
                for (uint32_t k = 0; k < 8; k++) {
                    noc_async_read(hh.get_noc_addr(hbase + b + k), pin + k * TB, TB);
                }
                noc_async_read_barrier();
                cin.push_back(8);
            }
        }
    }
}
