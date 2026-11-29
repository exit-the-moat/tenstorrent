// SPDX-License-Identifier: Apache-2.0
// ink2: Inkling block attention-residual read, writer: unpacks the K x P packed fp32 output tiles into the output
// [1,1,K,H] (output tile c, row j = packed tile (j, c / 32) row c % 32), each tile built in L1 and written whole.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16, cb_build = 9;

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t HT = get_compile_time_arg_val(1);
    constexpr uint32_t P = (HT + 31) / 32;
    constexpr auto o_a = TensorAccessorArgs<2>();
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(0), 4096);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    CircularBuffer co(cb_out), cb(cb_build);
    cb.reserve_back(2);
    const uint32_t b0 = cb.get_write_ptr();
    for (uint32_t q = 0; q < 2 * 4096; q += 512) {
        noc_async_read(zeros, b0 + q, 512);
    }
    noc_async_read_barrier();
    co.wait_front(K * P);
    const uint32_t ob = co.get_read_ptr();
    for (uint32_t c = 0; c < HT; c++) {
        const uint32_t bt = b0 + (c & 1) * 4096;
        const uint32_t r = c % 32, ro = r < 16 ? r * 64 : 2048 + (r - 16) * 64;
        for (uint32_t j = 0; j < K; j++) {
            const uint32_t pt = ob + (j * P + c / 32) * 4096;
            const uint32_t to = j < 16 ? j * 64 : 2048 + (j - 16) * 64;
            noc_async_read(get_noc_addr(pt + ro), bt + to, 64);
            noc_async_read(get_noc_addr(pt + 1024 + ro), bt + 1024 + to, 64);
        }
        noc_async_read_barrier();
        noc_async_write(bt, o.get_noc_addr(c, 0), 4096);
        noc_async_writes_flushed();
    }
    noc_async_write_barrier();
    co.pop_front(K * P);
}
