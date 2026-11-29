// SPDX-License-Identifier: Apache-2.0
// bsfp4 S60 HNormM row writer: ink2's hnorm_rwriter.cpp (rows [hb, he) of the NT output tiles, two 32-byte writes per row
// and tile; the last core of a job also writes the zero padding rows) with a first output page (arg 3): job g writes
// tiles page0 + c of a shared tensor, e.g. row-tile g of ink2's AttD-M q / bias layout [1, 1, NKV * 32, HD].
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr auto o_a = TensorAccessorArgs<1>();
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(0), 2048);
    const uint32_t hb = get_arg_val<uint32_t>(1), he = get_arg_val<uint32_t>(2), pg0 = get_arg_val<uint32_t>(3);
    CircularBuffer co(cb_out);
    co.wait_front(NT);
    const uint32_t o0 = co.get_read_ptr();
    for (uint32_t h = hb; h < he; h++) {
        const uint32_t r = h < 16 ? h * 32 : 1024 + (h - 16) * 32;
        for (uint32_t c = 0; c < NT; c++) {
            noc_async_write(o0 + c * 2048 + r, o.get_noc_addr(pg0 + c, r), 32);
            noc_async_write(o0 + c * 2048 + r + 512, o.get_noc_addr(pg0 + c, r + 512), 32);
        }
    }
    noc_async_write_barrier();
    co.pop_front(NT);
}
