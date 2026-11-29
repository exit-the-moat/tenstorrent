// SPDX-License-Identifier: Apache-2.0
// ink2: per-head norm, row writer (one job split over several cores): rows [hb, he) of the NT output tiles (bf16, rows =
// heads) into the shared output tensor, two 32-byte writes per row (cols 0-15 / 16-31); the last core also writes the
// padding rows he..31 (zero: their inputs were zero-filled).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16;

inline void hn_signal() {
#ifdef HN_SIG
    // S35: bump semaphore ssem on each consumer core (args 3.. = ssem, n, NOC x / y pairs) once the rows have landed
    const uint32_t ssem = get_arg_val<uint32_t>(3), sn = get_arg_val<uint32_t>(4);
    for (uint32_t c = 0; c < sn; c++) {
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(5 + 2 * c), get_arg_val<uint32_t>(6 + 2 * c), get_semaphore(ssem)), 1);
    }
    noc_async_atomic_barrier();
#endif
}

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr auto o_a = TensorAccessorArgs<1>();
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(0), 2048);
    const uint32_t hb = get_arg_val<uint32_t>(1), he = get_arg_val<uint32_t>(2);
    CircularBuffer co(cb_out);
#ifdef HN_PACK
    {
    co.wait_front(1);
    const uint32_t o0 = co.get_read_ptr();
    for (uint32_t h = hb; h < he; h++) {   // packed row 4c + (h - hb) -> tile c, row h; padding (h >= heads) from row 16
        const uint32_t r = h < 16 ? h * 32 : 1024 + (h - 16) * 32;
        for (uint32_t c = 0; c < NT; c++) {
            const uint32_t k = h - hb, pr = k < 4 ? 4 * c + k : 16, s = pr < 16 ? pr * 32 : 1024 + (pr - 16) * 32;
            noc_async_write(o0 + s, o.get_noc_addr(c, r), 32);
            noc_async_write(o0 + s + 512, o.get_noc_addr(c, r + 512), 32);
        }
    }
    noc_async_write_barrier();
    hn_signal();
    co.pop_front(1);
    return;
    }
#endif
    co.wait_front(NT);
    const uint32_t o0 = co.get_read_ptr();
    for (uint32_t h = hb; h < he; h++) {
        const uint32_t r = h < 16 ? h * 32 : 1024 + (h - 16) * 32;
        for (uint32_t c = 0; c < NT; c++) {
            noc_async_write(o0 + c * 2048 + r, o.get_noc_addr(c, r), 32);
            noc_async_write(o0 + c * 2048 + r + 512, o.get_noc_addr(c, r + 512), 32);
        }
    }
    noc_async_write_barrier();
    hn_signal();
    co.pop_front(NT);
}
