// SPDX-License-Identifier: Apache-2.0
// ink2 S144 SumNP (prefill copy of ink2's SumN, any M): out = sum of the NX parts; part s tile t = page s*TT + t
// (TT = all M/32 x H/32 tiles of a part), out pages OPG bytes (bf16 2048 / fp32 4096). Original header:
// ink2 SumN: out[1,1,M,H] fp32 = sum over s < NX of g[0, s] (g = the M-row AGX output [1,NX,M,H] bf16 TILE; tile t of
// part s = page s*HT + t), the decode conv4n sum (fp32 SFPU adds in part order) as one program. ROLE 0 reads the NX
// tiles of each own column tile, ROLE 1 writes the fp32 tiles. Core i: tiles i*per .. i*per + per - 1.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_out = 16;

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NX = get_compile_time_arg_val(1);
    constexpr uint32_t TT = get_compile_time_arg_val(2);   // tiles per part
    constexpr uint32_t OPG = get_compile_time_arg_val(3);  // out page bytes
    constexpr auto g_a = TensorAccessorArgs<4>();
    constexpr auto o_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    const uint32_t i0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    if constexpr (ROLE == 0) {
        const auto g = TensorAccessor(g_a, get_arg_val<uint32_t>(2), 2048);
        CircularBuffer c(cb_x);
        for (uint32_t k = 0; k < n; k++) {
            c.reserve_back(NX);
            const uint32_t p = c.get_write_ptr();
            for (uint32_t s = 0; s < NX; s++) noc_async_read(g.get_noc_addr(s * TT + i0 + k), p + s * 2048, 2048);
            noc_async_read_barrier();
            c.push_back(NX);
        }
    } else {
        const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(3), OPG);
        CircularBuffer c(cb_out);
        for (uint32_t k = 0; k < n; k++) {
            c.wait_front(1);
            noc_async_write(c.get_read_ptr(), o.get_noc_addr(i0 + k), OPG);
            noc_async_write_barrier();
            c.pop_front(1);
        }
    }
}
