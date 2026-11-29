// SPDX-License-Identifier: Apache-2.0
// ink2: Inkling block attention-residual read, one core, reader. Packs the row-0 chunks of every source row
// [1,1,1,H] (HT = H/32 chunks; chunk c -> packed tile c / 32, row c % 32) into P = ceil(HT/32) tiles per source
// (format of the source: bf16 or fp32), and the k query rows of q [1,1,k,H] (fp32) into P packed tiles per query.
// DRAM reads stay 64-byte aligned: each 64-byte piece is staged and the needed 32 / 64 bytes are copied inside L1.
// Plus an all-ones bf16 tile for the row sums.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_q = 6, cb_ones = 7, cb_stg = 8;

inline uint32_t rowoff(uint32_t r, uint32_t rowb, uint32_t faceb) {  // byte offset of row r in face 0 / 2
    return r < 16 ? r * rowb : 2 * faceb + (r - 16) * rowb;
}

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);    // sources
    constexpr uint32_t K = get_compile_time_arg_val(1);    // queries
    constexpr uint32_t HT = get_compile_time_arg_val(2);   // chunks
    constexpr uint32_t P = (HT + 31) / 32;
    constexpr uint32_t F32MASK = get_compile_time_arg_val(3);  // bit i: source i is fp32
    constexpr auto q_a = TensorAccessorArgs<4>();
    constexpr auto o_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto s0_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const auto q = TensorAccessor(q_a, get_arg_val<uint32_t>(0), 4096);
    const auto one = TensorAccessor(o_a, get_arg_val<uint32_t>(1), 2048);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    CircularBuffer cs(cb_stg);
    cs.reserve_back(1);
    const uint32_t stg = cs.get_write_ptr();  // 4 x 64 bytes
    // sources (all sources share one accessor layout: interleaved TILE rows)
    for (uint32_t i = 0; i < N; i++) {
        const bool f32 = (F32MASK >> i) & 1;
        const uint32_t tb = f32 ? 4096 : 2048, faceb = f32 ? 1024 : 512, rowb = f32 ? 64 : 32;
        const auto s = TensorAccessor(s0_a, get_arg_val<uint32_t>(2 + i), tb);
        CircularBuffer c(i);
        c.reserve_back(P);
        const uint32_t base = c.get_write_ptr();
        for (uint32_t o = 0; o < P * tb; o += 512) {
            noc_async_read(zeros, base + o, 512);
        }
        noc_async_read_barrier();
        for (uint32_t ch = 0; ch < HT; ch++) {
            const uint32_t pt = base + (ch / 32) * tb, ro = rowoff(ch % 32, rowb, faceb);
            noc_async_read(s.get_noc_addr(ch, 0), stg, 64);
            noc_async_read(s.get_noc_addr(ch, faceb), stg + 64, 64);
            noc_async_read_barrier();
            noc_async_read(get_noc_addr(stg), pt + ro, rowb);
            noc_async_read(get_noc_addr(stg + 64), pt + faceb + ro, rowb);
        }
        noc_async_read_barrier();
        c.push_back(P);
    }
    // queries: row j of q tile ch -> packed tile (j, ch / 32) row ch % 32 (fp32, 64-byte aligned both sides)
    CircularBuffer cq(cb_q);
    cq.reserve_back(K * P);
    const uint32_t qb = cq.get_write_ptr();
    for (uint32_t o = 0; o < K * P * 4096; o += 512) {
        noc_async_read(zeros, qb + o, 512);
    }
    noc_async_read_barrier();
    for (uint32_t ch = 0; ch < HT; ch++) {
        const uint32_t ro = rowoff(ch % 32, 64, 1024);
        for (uint32_t j = 0; j < K; j++) {
            const uint32_t pt = qb + (j * P + ch / 32) * 4096;
            const uint32_t so = j < 16 ? j * 64 : 2048 + (j - 16) * 64;
            noc_async_read(q.get_noc_addr(ch, so), pt + ro, 64);
            noc_async_read(q.get_noc_addr(ch, so + 1024), pt + 1024 + ro, 64);
        }
    }
    CircularBuffer co(cb_ones);
    co.reserve_back(1);
    noc_async_read(one.get_noc_addr(0, 0), co.get_write_ptr(), 2048);
    noc_async_read_barrier();
    cq.push_back(K * P);
    co.push_back(1);
}
