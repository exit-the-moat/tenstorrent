// SPDX-License-Identifier: Apache-2.0
// ink2 dsk: one decode row x a DRAM width-sharded weight (shard b = the columns of DRAM bank b, row-major tiles in the
// shard), K split over the C cores of each bank group: core c of group b reads the K-slab [c*KS, (c+1)*KS) x all NTB
// columns of shard b = ONE contiguous block of KS*NTB tiles, computes fp32 partials for all NTB columns, and the group
// reduces them: output tile nl is owned by core nl % C (row 0 of the other cores' partials is sent to it over the NOC).
// Reader: row 0 of the KS activation tiles (cb_x; other rows don't matter: matmul rows are independent) + the slab.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1;

void kernel_main() {
    constexpr uint32_t KS = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t NTB = get_compile_time_arg_val(2);
    constexpr uint32_t WTB = get_compile_time_arg_val(3);
    constexpr uint32_t CHUNK = get_compile_time_arg_val(4);   // tiles per read
    constexpr auto x_a = TensorAccessorArgs<5>();
    constexpr auto w_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(1), WTB);
    const uint32_t k0 = get_arg_val<uint32_t>(2), nl_base = get_arg_val<uint32_t>(3);
    CircularBuffer cx(cb_x), cw(cb_w);
    cw.reserve_back(KS * NTB);
    const uint32_t wb = cw.get_write_ptr();
    // the slab is contiguous inside the bank shard: tiles (k0, 0) .. (k0 + KS - 1, NTB - 1)
    const uint64_t src = ww.get_noc_addr(k0 * NT + nl_base);
    constexpr uint32_t TOT = KS * NTB;
    for (uint32_t t = 0; t < TOT; t += CHUNK) {
        const uint32_t n = (TOT - t) < CHUNK ? (TOT - t) : CHUNK;
        noc_async_read(src + t * WTB, wb + t * WTB, n * WTB);
    }
    cx.reserve_back(KS);
    const uint32_t xb = cx.get_write_ptr();
    for (uint32_t k = 0; k < KS; k++) {
        noc_async_read(xx.get_noc_addr(k0 + k, 0), xb + k * 2048, 32);
        noc_async_read(xx.get_noc_addr(k0 + k, 512), xb + k * 2048 + 512, 32);
    }
    noc_async_read_barrier();
    cx.push_back(KS);
    cw.push_back(KS * NTB);
}
