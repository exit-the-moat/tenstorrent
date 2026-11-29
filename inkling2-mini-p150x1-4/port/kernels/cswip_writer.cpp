// SPDX-License-Identifier: Apache-2.0
// ink2: capped SwiGLU, packed variant, writer: unpacks row s of packed output tile t into row 0 of output page
// (s * IT + t) of a [1, S, 1, IT*32] bf16 tensor (only row 0 of each output tile is written: the down-projection
// ExpertMM and everything after it read row 0 only; matmul rows are independent).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16, cb_stg2 = 3;

void kernel_main() {
    constexpr uint32_t IT = get_compile_time_arg_val(0);
    constexpr uint32_t S = get_compile_time_arg_val(1);
    constexpr auto o_a = TensorAccessorArgs<2>();
    const uint32_t t0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(2), 2048);
    CircularBuffer co(cb_out), cs(cb_stg2);
    cs.reserve_back(1);
    const uint32_t stg = cs.get_write_ptr();  // n * S * 128 bytes, 64-byte aligned pieces
    co.wait_front(n);
    const uint32_t ob = co.get_read_ptr();
    for (uint32_t k = 0; k < n; k++) {
        for (uint32_t s = 0; s < S; s++) {
            const uint32_t sp = stg + (k * S + s) * 128;
            noc_async_read(get_noc_addr(ob + k * 2048 + s * 32), sp, 32);
            noc_async_read(get_noc_addr(ob + k * 2048 + 512 + s * 32), sp + 64, 32);
        }
    }
    noc_async_read_barrier();
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t t = t0 + k;
        for (uint32_t s = 0; s < S; s++) {
            const uint32_t sp = stg + (k * S + s) * 128, pg = s * IT + t;
            noc_async_write(sp, o.get_noc_addr(pg, 0), 32);
            noc_async_write(sp + 64, o.get_noc_addr(pg, 512), 32);
        }
    }
    noc_async_write_barrier();
    co.pop_front(n);
}
