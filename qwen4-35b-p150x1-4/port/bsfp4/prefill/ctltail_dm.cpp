// SPDX-License-Identifier: Apache-2.0
// bsfp4 CTL tail: out = x - tanh(F) x + tanh(G) mm (Prefill.controller after the gate matmul FG = h @ [Fw | Gw]).
// Jobs = output tiles t (r = t / HT, j = t % HT), consecutive per core. Reader: F (r, j), G (r, HT + j) of FG [M, 2H],
// x (r, j), mm (r, j) (all fp32) into cb 0 (4 tiles per job). Writer: cb 16 -> out tile t.
// Compile args: role, HT, accessors FG, x (shared by mm, out). Runtime args: nj, t0, FG, x, mm, out.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t HT = get_compile_time_arg_val(1);
    constexpr auto f_a = TensorAccessorArgs<2>();
    constexpr auto x_a = TensorAccessorArgs<f_a.next_compile_time_args_offset()>();
    const uint32_t nj = get_arg_val<uint32_t>(0), t0 = get_arg_val<uint32_t>(1);
    if (ROLE == 0) {
        const auto fg = TensorAccessor(f_a, get_arg_val<uint32_t>(2), 4096);
        const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(3), 4096);
        const auto mm = TensorAccessor(x_a, get_arg_val<uint32_t>(4), 4096);
        CircularBuffer c0(0);
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t t = t0 + q, r = t / HT, j = t % HT;
            c0.reserve_back(4);
            const uint32_t a = c0.get_write_ptr();
            noc_async_read(fg.get_noc_addr(r * 2 * HT + j, 0), a, 4096);
            noc_async_read(fg.get_noc_addr(r * 2 * HT + HT + j, 0), a + 4096, 4096);
            noc_async_read(xx.get_noc_addr(t, 0), a + 8192, 4096);
            noc_async_read(mm.get_noc_addr(t, 0), a + 12288, 4096);
            noc_async_read_barrier();
            c0.push_back(4);
        }
    } else {
        const auto out = TensorAccessor(x_a, get_arg_val<uint32_t>(5), 4096);
        CircularBuffer co(16);
        for (uint32_t q = 0; q < nj; q++) {
            co.wait_front(1);
            noc_async_write(co.get_read_ptr(), out.get_noc_addr(t0 + q, 0), 4096);
            noc_async_write_barrier();
            co.pop_front(1);
        }
    }
}
