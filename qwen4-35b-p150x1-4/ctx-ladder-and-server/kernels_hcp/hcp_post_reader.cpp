// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// p3_hc: 110-core pipelined prefill HC post reader.
// Work units u in [u0, u1): r = u >> 1, half = u & 1 (t0 = half * 32, 32 col tiles per unit).
// COMBINE == 1: half == 0 also reads l[r] (1 tile -> compact 128 KB inj_v output).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_g = 0, cb_h = 1, cb_l = 2;
constexpr uint32_t TB = 2048;

void kernel_main() {
    constexpr uint32_t NT       = get_compile_time_arg_val(0); // 64
    constexpr uint32_t COMBINE  = get_compile_time_arg_val(1); // 0=none, 1=compact inj_v
    constexpr uint32_t L_STRIDE = get_compile_time_arg_val(2); // tile cols of l/zl tensor (e.g. 9 for zl, 1 for sliced l)
    constexpr uint32_t L_COL    = get_compile_time_arg_val(3); // col offset of l (e.g. 8 for zl, 0 for sliced l)
    constexpr auto g_a          = TensorAccessorArgs<4>();
    constexpr auto h_a          = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto l_a          = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();

    const uint32_t g_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t h_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t l_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t u0     = get_arg_val<uint32_t>(0);
    const uint32_t u1     = get_arg_val<uint32_t>(1);

    const auto gg = TensorAccessor(g_a, g_addr, TB);
    const auto hh = TensorAccessor(h_a, h_addr, TB);
    CircularBuffer cg(cb_g), ch(cb_h);
    constexpr uint32_t HALF_NT = NT / 2;

    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t r = u >> 1;
        const uint32_t half = u & 1;
        const uint32_t t0 = half * HALF_NT;
        const uint32_t gbase = r * 4 * NT;

        if constexpr (COMBINE == 1) {
            if (half == 0) {
                const auto ll = TensorAccessor(l_a, l_addr, TB);
                CircularBuffer cl(cb_l);
                cl.reserve_back(1);
                noc_async_read(ll.get_noc_addr(r * L_STRIDE + L_COL), cl.get_write_ptr(), TB);
                noc_async_read_barrier();
                cl.push_back(1);
            }
        }

        // Stream 2 col tiles per burst (8 tiles of g + 8 tiles of h = 32 KB in flight!)
        for (uint32_t i = 0; i < HALF_NT; i += 2) {
            cg.reserve_back(8);
            ch.reserve_back(8);
            const uint32_t pg = cg.get_write_ptr();
            const uint32_t ph = ch.get_write_ptr();
            for (uint32_t d = 0; d < 2; d++) {
                const uint32_t t = t0 + i + d;
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t p = gbase + k * NT + t;
                    noc_async_read(gg.get_noc_addr(p), pg + (d * 4 + k) * TB, TB);
                    noc_async_read(hh.get_noc_addr(p), ph + (d * 4 + k) * TB, TB);
                }
            }
            noc_async_read_barrier();
            cg.push_back(8);
            ch.push_back(8);
        }
    }
}
