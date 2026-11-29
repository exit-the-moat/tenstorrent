// SPDX-License-Identifier: Apache-2.0
// ink2: comb8p_reader for slot expert parallelism: only slots S0..S1-1 (this card's) are read; the other slot rows
// and weights stay zero (zero-filled CBs), so stale rows of d never enter the sum.
// ink2: weighted combine of the K routed expert rows as one matmul per output tile, reader. Builds the weight tile
// W (fp32, row 0 = w_0..w_{K-1}, rest 0; w from a [1,1,K,1] fp32 tile) and, per output tile t, packs row 0 of the K
// slot tiles of d [1,K,1,H] (bf16) into rows 0..K-1 of one tile. out_t = W @ D_t (row 0 = sum_k w_k d_k, rows 1.. = 0).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_d = 0, cb_w = 1, cb_tmp = 2, cb_stg = 3;

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t HT = get_compile_time_arg_val(1);
    constexpr uint32_t S0 = get_compile_time_arg_val(2);
    constexpr uint32_t S1 = get_compile_time_arg_val(3);
    constexpr auto d_a = TensorAccessorArgs<4>();
    constexpr auto w_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    const uint32_t t0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto dd = TensorAccessor(d_a, get_arg_val<uint32_t>(2), 2048);
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(3), 4096);
    CircularBuffer cd(cb_d), cw(cb_w), ct(cb_tmp), cs(cb_stg);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    ct.reserve_back(1);
    cw.reserve_back(1);
    cd.reserve_back(n);
    cs.reserve_back(1);
    const uint32_t tp = ct.get_write_ptr(), wp = cw.get_write_ptr(), dp = cd.get_write_ptr(), stg = cs.get_write_ptr();
    noc_async_read(ww.get_noc_addr(0, 0), tp, 1024);
    for (uint32_t o = 0; o < 4096; o += 512) {
        noc_async_read(zeros, wp + o, 512);
    }
    for (uint32_t o = 0; o < n * 2048; o += 512) {
        noc_async_read(zeros, dp + o, 512);
    }
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t s = S0; s < S1; s++) {
            const uint32_t pg = s * HT + t0 + i, sp = stg + (i * K + s) * 128;
            noc_async_read(dd.get_noc_addr(pg, 0), sp, 64);
            noc_async_read(dd.get_noc_addr(pg, 512), sp + 64, 64);
        }
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* wv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wp);
    for (uint32_t k = S0; k < S1; k++) {
        wv[k] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tp + k * 64);  // row 0, column k (face 0)
    }
    cw.push_back(1);
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t s = S0; s < S1; s++) {
            const uint32_t sp = stg + (i * K + s) * 128, ro = s * 32;
            noc_async_read(get_noc_addr(sp), dp + i * 2048 + ro, 32);
            noc_async_read(get_noc_addr(sp + 64), dp + i * 2048 + 512 + ro, 32);
        }
    }
    noc_async_read_barrier();
    cd.push_back(n);
}
