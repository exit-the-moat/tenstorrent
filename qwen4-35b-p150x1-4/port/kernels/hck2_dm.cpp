// SPDX-License-Identifier: Apache-2.0
// pb17b HCK2 (Q4_HCK2): sum of the S diagonal blocks of the re-laid HC mm1 product.
// g = matmul output [32, S*HT] bf16 TILE (row-tile 0). Activation row s holds chunk s of hn, so the wanted partial of
// chunk s is ROW s of tile column s*HT + t. Part s = that row, copied into ROW 0 of a fresh tile (face 0 = cols 0-15,
// face 1 = cols 16-31; a bf16 16x16 face row is 32 B). The compute kernel then sums the parts in order (fp32 dest).
// Derived from kernels/sumn_dm.cpp (inkling2/spec_ep, SumN): same role split, the reader gathers rows, not tiles.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_out = 16;

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NX = get_compile_time_arg_val(1);
    constexpr uint32_t HT = get_compile_time_arg_val(2);
    constexpr auto g_a = TensorAccessorArgs<3>();
    constexpr auto o_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    const uint32_t i0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    if constexpr (ROLE == 0) {
        const auto g = TensorAccessor(g_a, get_arg_val<uint32_t>(2), 2048);
        CircularBuffer c(cb_x);
        for (uint32_t k = 0; k < n; k++) {
            c.reserve_back(NX);
            const uint32_t p = c.get_write_ptr();
            for (uint32_t s = 0; s < NX; s++) {
                const uint64_t a = g.get_noc_addr(s * HT + i0 + k);
                noc_async_read(a + s * 32, p + s * 2048, 32);
                noc_async_read(a + 512 + s * 32, p + s * 2048 + 512, 32);
            }
            noc_async_read_barrier();
            c.push_back(NX);
        }
    } else {
        const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(3), 2048);
        CircularBuffer c(cb_out);
        for (uint32_t k = 0; k < n; k++) {
            c.wait_front(1);
            noc_async_write(c.get_read_ptr(), o.get_noc_addr(i0 + k), 2048);
            noc_async_write_barrier();
            c.pop_front(1);
        }
    }
}
