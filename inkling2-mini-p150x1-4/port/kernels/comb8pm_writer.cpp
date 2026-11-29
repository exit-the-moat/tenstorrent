// SPDX-License-Identifier: Apache-2.0
// ink2 S68: M-row combine writer: row 0 of each combined tile nt -> row t of the y [1,1,32,H] bf16 tile nt (two 32-byte
// face-row pieces). runtime: [t, t0, n, y].
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr auto o_a = TensorAccessorArgs<0>();
    const uint32_t t = get_arg_val<uint32_t>(0), t0 = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2);
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(3), 2048);
    const uint32_t ro = t < 16 ? t * 32 : 1024 + (t - 16) * 32;
    CircularBuffer co(cb_out);
    for (uint32_t i = 0; i < n; i++) {
        co.wait_front(1);
        const uint32_t src = co.get_read_ptr();
        noc_async_write(src, o.get_noc_addr(t0 + i, ro), 32);
        noc_async_write(src + 512, o.get_noc_addr(t0 + i, ro + 512), 32);
        noc_async_write_barrier();
        co.pop_front(1);
    }
}
