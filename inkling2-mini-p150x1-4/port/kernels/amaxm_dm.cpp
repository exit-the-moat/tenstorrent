// SPDX-License-Identifier: Apache-2.0
// bsfp4 S101: merge of N vocab-shard argmax pages (the DSpark Markov head split over N cards / N vocab slices).
// Input q (q < N): page pb_q + i of an amax tensor [.., 16] uint32 (words 2 s / 2 s + 1 = key / local column of stream
// s, column 0xFFFFFFFF = no valid column), shard q covers global columns [q VQ, (q + 1) VQ). Output: page i of the out
// amax, words 2 s / 2 s + 1 = the best key / its GLOBAL column (ties: the lowest global column, as the 1-card head).
// One core, reader RISC. Compile-time: [N, S, VQ] + accessor (inputs, all the same layout) + accessor (out).
// Runtime: [out addr, page i, then N x (input addr, page base)].
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0), S = get_compile_time_arg_val(1), VQ = get_compile_time_arg_val(2);
    constexpr auto in_a = TensorAccessorArgs<3>();
    constexpr auto out_a = TensorAccessorArgs<in_a.next_compile_time_args_offset()>();
    const uint32_t oaddr = get_arg_val<uint32_t>(0), pg = get_arg_val<uint32_t>(1);
    CircularBuffer cb(0);
    const uint32_t l1 = (cb.get_write_ptr() + 63) & ~63u;   // 64 B aligned (DRAM reads)
    for (uint32_t q = 0; q < N; q++) {
        const auto in = TensorAccessor(in_a, get_arg_val<uint32_t>(2 + 2 * q), 64);
        noc_async_read(in.get_noc_addr(get_arg_val<uint32_t>(3 + 2 * q) + pg), l1 + q * 64, 64);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + N * 64);
    for (uint32_t i = 0; i < 16; i++) o[i] = 0;
    for (uint32_t r = 0; r < S; r++) {
        uint32_t best = 0, bcol = 0xFFFFFFFFu;
        for (uint32_t q = 0; q < N; q++) {
            const uint32_t key = p[q * 16 + 2 * r], col = p[q * 16 + 2 * r + 1];
            if (col == 0xFFFFFFFFu) continue;
            const uint32_t g = q * VQ + col;
            if (bcol == 0xFFFFFFFFu || key > best || (key == best && g < bcol)) {
                best = key;
                bcol = g;
            }
        }
        o[2 * r] = best;
        o[2 * r + 1] = bcol;
    }
    const auto out = TensorAccessor(out_a, oaddr, 64);
    noc_async_write(l1 + N * 64, out.get_noc_addr(pg), 64);
    noc_async_write_barrier();
}
