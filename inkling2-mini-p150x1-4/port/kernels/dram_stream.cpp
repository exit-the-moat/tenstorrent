// SPDX-License-Identifier: Apache-2.0
// ink2: DRAM streaming read benchmark. Pages j0 + RISC + 2*k*stride (k < n) of an interleaved buffer are read into an
// L1 scratch ring, B reads in flight per barrier; nothing is computed. Used as reader (RISC 0) and writer (RISC 1).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t PAGE = get_compile_time_arg_val(0);
    constexpr uint32_t B = get_compile_time_arg_val(1);
    constexpr uint32_t CB = get_compile_time_arg_val(2);
    constexpr auto s_a = TensorAccessorArgs<3>();
    const uint32_t addr = get_arg_val<uint32_t>(0), j0 = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2),
                   stride = get_arg_val<uint32_t>(3);
    const auto s = TensorAccessor(s_a, addr, PAGE);
    CircularBuffer c(CB);
    const uint32_t buf = c.get_write_ptr();
    uint32_t j = j0;
    for (uint32_t k = 0; k < n; k += B) {
        const uint32_t m = (n - k) < B ? (n - k) : B;
        for (uint32_t b = 0; b < m; b++) {
            noc_async_read(s.get_noc_addr(j), buf + b * PAGE, PAGE);
            j += stride;
        }
        noc_async_read_barrier();
    }
}
