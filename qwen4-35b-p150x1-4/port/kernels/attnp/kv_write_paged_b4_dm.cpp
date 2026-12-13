// SPDX-License-Identifier: Apache-2.0
// kv_write_paged_b4_dm.cpp: Race-free batched paged-KV cache writer for B streams x R draft tokens
// writing directly into a global shared PagedKVPool [num_blocks, NKV, BLOCK_SIZE, 256] TILE bf16!
//
// Each core handles a disjoint (is_v, h, j) slice for streams b in [b_start, b_end).
// Reads write_plan [B, 4] int32 RM: {p0, phys_blk0, phys_blk1, valid} per stream b.
// Handles all 3 cases seamlessly: same 32-row tile, cross 32-row tile within block, and cross-block boundary!
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_buf = 0, cb_plan = 1;
constexpr uint32_t TB = 2048;

constexpr uint32_t rowoff(uint32_t r, uint32_t c) { return (r >> 4) * 1024 + c * 512 + (r & 15) * 32; }

void kernel_main() {
    constexpr uint32_t B          = get_compile_time_arg_val(0);
    constexpr uint32_t R          = get_compile_time_arg_val(1);
    constexpr uint32_t NKV        = get_compile_time_arg_val(2);
    constexpr uint32_t BLOCK_SIZE = get_compile_time_arg_val(3);  // multiple of 32 (e.g. 64 or 128)
    constexpr auto ksrc_a  = TensorAccessorArgs<4>();
    constexpr auto vsrc_a  = TensorAccessorArgs<ksrc_a.next_compile_time_args_offset()>();
    constexpr auto kpool_a = TensorAccessorArgs<vsrc_a.next_compile_time_args_offset()>();
    constexpr auto vpool_a = TensorAccessorArgs<kpool_a.next_compile_time_args_offset()>();
    constexpr auto plan_a  = TensorAccessorArgs<vpool_a.next_compile_time_args_offset()>();

    constexpr uint32_t BT = BLOCK_SIZE >> 5;
    constexpr uint32_t PLAN_BYTES = B * 16;  // 4 uint32 per stream (64 B for B=4)

    const uint32_t ksrc_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t vsrc_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t kpool_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t vpool_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t plan_addr  = get_common_arg_val<uint32_t>(4);

    const uint32_t is_v    = get_arg_val<uint32_t>(0);
    const uint32_t h       = get_arg_val<uint32_t>(1);
    const uint32_t j       = get_arg_val<uint32_t>(2);
    const uint32_t b_start = get_arg_val<uint32_t>(3);
    const uint32_t b_end   = get_arg_val<uint32_t>(4);

    CircularBuffer cbuf(cb_buf), cplan(cb_plan);
    cbuf.reserve_back(2);
    cplan.reserve_back(1);
    const uint32_t p_buf  = cbuf.get_write_ptr();
    const uint32_t p_plan = cplan.get_write_ptr();

    // Read full write_plan (64 B for B=4, 1 DRAM read)
    const auto plan_t = TensorAccessor(plan_a, plan_addr, PLAN_BYTES);
    noc_async_read(plan_t.get_noc_addr(0), p_plan, PLAN_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* pl = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_plan);

    const uint32_t src_off0 = rowoff(h, 0), src_off1 = rowoff(h, 1);

    auto run_write = [&](const auto& src, const auto& dst) {
        for (uint32_t b = b_start; b < b_end; b++) {
            const uint32_t valid = pl[b * 4 + 3];
            if (valid == 0) continue;
            const uint32_t p0        = pl[b * 4 + 0];
            const uint32_t phys_blk0 = pl[b * 4 + 1];
            const uint32_t phys_blk1 = pl[b * 4 + 2];

            const uint32_t off0 = p0 % BLOCK_SIZE;
            const uint32_t off1 = (p0 + R - 1) % BLOCK_SIZE;
            const uint32_t tb0  = off0 >> 5;
            const uint32_t tb1  = off1 >> 5;
            const uint32_t page0 = ((phys_blk0 * NKV + h) * BT + tb0) * 8 + j;
            const uint32_t page1 = ((phys_blk1 * NKV + h) * BT + tb1) * 8 + j;
            const bool two_tiles = (page1 != page0);

            noc_async_read(dst.get_noc_addr(page0), p_buf, TB);
            if (two_tiles) {
                noc_async_read(dst.get_noc_addr(page1), p_buf + TB, TB);
            }
            noc_async_read_barrier();

            const uint32_t t0_tile = p0 >> 5;
            for (uint32_t r = 0; r < R; r++) {
                const uint32_t pos  = p0 + r;
                const uint32_t slot = ((pos >> 5) == t0_tile) ? 0u : 1u;
                const uint32_t row  = pos & 31u;
                const uint32_t spg  = (b * R + r) * 8 + j;
                noc_async_read(src.get_noc_addr(spg, src_off0), p_buf + slot * TB + rowoff(row, 0), 32);
                noc_async_read(src.get_noc_addr(spg, src_off1), p_buf + slot * TB + rowoff(row, 1), 32);
            }
            noc_async_read_barrier();

            noc_async_write(p_buf, dst.get_noc_addr(page0), TB);
            if (two_tiles) {
                noc_async_write(p_buf + TB, dst.get_noc_addr(page1), TB);
            }
            noc_async_write_barrier();
        }
    };

    if (is_v == 0) {
        const auto src = TensorAccessor(ksrc_a, ksrc_addr, TB);
        const auto dst = TensorAccessor(kpool_a, kpool_addr, TB);
        run_write(src, dst);
    } else {
        const auto src = TensorAccessor(vsrc_a, vsrc_addr, TB);
        const auto dst = TensorAccessor(vpool_a, vpool_addr, TB);
        run_write(src, dst);
    }
}
