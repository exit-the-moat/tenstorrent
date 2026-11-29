// SPDX-License-Identifier: Apache-2.0
// ink2: loop-controller merge, reader. For output tile t (of HT): row 0 of fg tile t (forget logits), of fg tile
// HT + t (gain logits), of x tile t and of m tile t (all fp32, 64-byte aligned rows) into zeroed CB slots.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_f = 0, cb_g = 1, cb_x = 2, cb_m = 3;

template <typename A>
inline void row0(const A& src, uint32_t page, uint32_t cb) {
    CircularBuffer c(cb);
    c.reserve_back(1);
    noc_async_read(src.get_noc_addr(page, 0), c.get_write_ptr(), 64);
    noc_async_read(src.get_noc_addr(page, 1024), c.get_write_ptr() + 1024, 64);
}

void kernel_main() {
    constexpr uint32_t HT = get_compile_time_arg_val(0);
    constexpr auto fg_a = TensorAccessorArgs<1>();
    constexpr auto x_a = TensorAccessorArgs<fg_a.next_compile_time_args_offset()>();
    constexpr auto m_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    const uint32_t t0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto fg = TensorAccessor(fg_a, get_arg_val<uint32_t>(2), 4096);
    const auto x = TensorAccessor(x_a, get_arg_val<uint32_t>(3), 4096);
    const auto m = TensorAccessor(m_a, get_arg_val<uint32_t>(4), 4096);
    {
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t c = cb_f; c <= cb_m; c++) {
            const uint32_t p = CircularBuffer(c).get_write_ptr();
            for (uint32_t o = 0; o < 2 * 4096; o += 512) {
                noc_async_read(zeros, p + o, 512);
            }
        }
        noc_async_read_barrier();
    }
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t t = t0 + i;
        row0(fg, t, cb_f);
        row0(fg, HT + t, cb_g);
        row0(x, t, cb_x);
        row0(m, t, cb_m);
        noc_async_read_barrier();
        for (uint32_t c = cb_f; c <= cb_m; c++) {
            CircularBuffer(c).push_back(1);
        }
    }
}
