// SPDX-License-Identifier: Apache-2.0
// ink2: stack N one-row bf16 tensors [1,1,1,H] into the rows of [1,1,N,H] (N <= 16), reader + builder: for each of its
// output tiles t, row 0 of source i tile t -> row i (64-byte aligned DRAM reads into staging, 32-byte L1 copies).
// The writer (comb8_writer) writes the built tiles. Replaces untilize x N + concat + tilize.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16, cb_stg = 1;

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr auto s_a = TensorAccessorArgs<1>();
    const uint32_t t0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    CircularBuffer co(cb_out), cs(cb_stg);
    co.reserve_back(n);
    cs.reserve_back(1);
    const uint32_t ob = co.get_write_ptr(), stg = cs.get_write_ptr();
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < n * 2048; o += 512) {
        noc_async_read(zeros, ob + o, 512);
    }
    for (uint32_t i = 0; i < N; i++) {
        const auto s = TensorAccessor(s_a, get_arg_val<uint32_t>(2 + i), 2048);
        for (uint32_t k = 0; k < n; k++) {
            const uint32_t sp = stg + (i * n + k) * 128;
            noc_async_read(s.get_noc_addr(t0 + k, 0), sp, 64);
            noc_async_read(s.get_noc_addr(t0 + k, 512), sp + 64, 64);
        }
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < N; i++) {
        for (uint32_t k = 0; k < n; k++) {
            const uint32_t sp = stg + (i * n + k) * 128, d = ob + k * 2048 + i * 32;
            noc_async_read(get_noc_addr(sp), d, 32);
            noc_async_read(get_noc_addr(sp + 64), d + 512, 32);
        }
    }
    noc_async_read_barrier();
    co.push_back(n);
}
