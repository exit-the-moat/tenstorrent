// SPDX-License-Identifier: Apache-2.0
// bsfp4 KSUM: y [1,1,M,H] fp32 = sum over k < K of ob [1,1,K M,H] fp32 (k-major rows), one program (was 7 slices + 7 adds).
// Jobs = output tiles t (row tile r = t / HT, column j = t % HT), consecutive per core. Reader: the K tiles
// (k MT + r) HT + j into cb 0; writer: cb 16 -> y tile t. Compile args: role, K, MT, HT, accessors ob, y.
// Runtime args: nj, t0, ob, y.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t MT = get_compile_time_arg_val(2);
    constexpr uint32_t HT = get_compile_time_arg_val(3);
    constexpr auto o_a = TensorAccessorArgs<4>();
    constexpr auto y_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const uint32_t nj = get_arg_val<uint32_t>(0), t0 = get_arg_val<uint32_t>(1);
    if (ROLE == 0) {
        const auto ob = TensorAccessor(o_a, get_arg_val<uint32_t>(2), 4096);
        CircularBuffer c0(0);
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t t = t0 + q, r = t / HT, j = t % HT;
            c0.reserve_back(K);
            uint32_t a = c0.get_write_ptr();
            for (uint32_t k = 0; k < K; k++, a += 4096) noc_async_read(ob.get_noc_addr((k * MT + r) * HT + j, 0), a, 4096);
            noc_async_read_barrier();
            c0.push_back(K);
        }
    } else {
        const auto y = TensorAccessor(y_a, get_arg_val<uint32_t>(3), 4096);
        CircularBuffer co(16);
        for (uint32_t q = 0; q < nj; q++) {
            co.wait_front(1);
            noc_async_write(co.get_read_ptr(), y.get_noc_addr(t0 + q, 0), 4096);
            noc_async_write_barrier();
            co.pop_front(1);
        }
    }
}
