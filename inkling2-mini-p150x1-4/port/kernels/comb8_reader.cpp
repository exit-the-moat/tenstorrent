// SPDX-License-Identifier: Apache-2.0
// ink2: weighted combine of the K routed expert outputs, reader. Builds K weight tiles once (w_k in all 32 columns of
// row 0; w from a [1,1,K,1] fp32 tile, row k column 0), then for each of its output tiles t reads row 0 of the K slot
// tiles of d [1,K,1,H] (bf16; slot s = tile row s) into zeroed CB slots.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_d = 0, cb_w = 1, cb_tmp = 2;

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t HT = get_compile_time_arg_val(1);
    constexpr auto d_a = TensorAccessorArgs<2>();
    constexpr auto w_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    const uint32_t t0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto dd = TensorAccessor(d_a, get_arg_val<uint32_t>(2), 2048);
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(3), 4096);
    CircularBuffer cd(cb_d), cw(cb_w), ct(cb_tmp);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    // weight tiles
    ct.reserve_back(1);
    const uint32_t tp = ct.get_write_ptr();
    noc_async_read(ww.get_noc_addr(0, 0), tp, 1024);  // face 0 holds rows 0..15, column 0 = w
    cw.reserve_back(K);
    const uint32_t wp = cw.get_write_ptr();
    for (uint32_t o = 0; o < K * 4096; o += 512) {
        noc_async_read(zeros, wp + o, 512);
    }
    noc_async_read_barrier();
    for (uint32_t k = 0; k < K; k++) {
        const uint32_t v = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tp + k * 64);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wp + k * 4096);
        for (uint32_t c = 0; c < 16; c++) {
            p[c] = v;          // face 0 row 0
            p[256 + c] = v;    // face 1 row 0
        }
    }
    cw.push_back(K);
    // slot rows
    for (uint32_t o = 0; o < 2 * K * 2048; o += 512) {
        noc_async_read(zeros, cd.get_write_ptr() + o, 512);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t t = t0 + i;
        cd.reserve_back(K);
        const uint32_t p = cd.get_write_ptr();
        for (uint32_t s = 0; s < K; s++) {
            noc_async_read(dd.get_noc_addr(s * HT + t, 0), p + s * 2048, 32);
            noc_async_read(dd.get_noc_addr(s * HT + t, 512), p + s * 2048 + 512, 32);
        }
        noc_async_read_barrier();
        cd.push_back(K);
    }
}
