// SPDX-License-Identifier: Apache-2.0
// kv_write_r8_dm.cpp: 32-core race-free R-row paged KV cache writer for QSAFusedVerify (R <= 16).
// Core cid in 0..31: is_v = cid >> 4 (0=K, 1=V), h = (cid >> 3) & 1, j = cid & 7.
// Reads p0 from curpos[0] (int32), loads touched 32-row DRAM tile(s) (1 tile same-page, 2 tiles cross-page),
// scatters R rows from L1 k8/v8 [1, R, NKV, 256] into the tile(s), and writes back to DRAM [NB, NKV, 32, 256].
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_buf = 0, cb_pos = 1;
constexpr uint32_t TB = 2048;

constexpr uint32_t rowoff(uint32_t r, uint32_t c) { return (r >> 4) * 1024 + c * 512 + (r & 15) * 32; }

void kernel_main() {
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t NKV = get_compile_time_arg_val(1);
    constexpr auto ksrc_a = TensorAccessorArgs<2>();
    constexpr auto vsrc_a = TensorAccessorArgs<ksrc_a.next_compile_time_args_offset()>();
    constexpr auto kdst_a = TensorAccessorArgs<vsrc_a.next_compile_time_args_offset()>();
    constexpr auto vdst_a = TensorAccessorArgs<kdst_a.next_compile_time_args_offset()>();
    constexpr auto pos_a  = TensorAccessorArgs<vdst_a.next_compile_time_args_offset()>();

    const uint32_t ksrc_addr = get_arg_val<uint32_t>(0);
    const uint32_t vsrc_addr = get_arg_val<uint32_t>(1);
    const uint32_t kdst_addr = get_arg_val<uint32_t>(2);
    const uint32_t vdst_addr = get_arg_val<uint32_t>(3);
    const uint32_t pos_addr  = get_arg_val<uint32_t>(4);
    const uint32_t cid       = get_arg_val<uint32_t>(5);

    const uint32_t is_v = (NKV == 1) ? (cid >> 3) : (cid >> 4);
    const uint32_t h    = (NKV == 1) ? 0u : ((cid >> 3) & 1u);
    const uint32_t j    = cid & 7u;

    CircularBuffer cbuf(cb_buf), cpos(cb_pos);
    cbuf.reserve_back(2);
    cpos.reserve_back(1);
    const uint32_t p_buf = cbuf.get_write_ptr();
    const uint32_t p_pos = cpos.get_write_ptr();

    // Read curpos[0] (row 0 position p0). curpos is [R] int32 RM -> page size = R * 4 B.
    const auto pos_t = TensorAccessor(pos_a, pos_addr, R * 4);
    noc_async_read(pos_t.get_noc_addr(0), p_pos, R * 4);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t p0 = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_pos);
    const uint32_t blk0 = p0 >> 5;
    const uint32_t blk1 = (p0 + R - 1) >> 5;
    const uint32_t page0 = (blk0 * NKV + h) * 8 + j;
    const uint32_t page1 = (blk1 * NKV + h) * 8 + j;

    if (is_v == 0) {
        const auto src = TensorAccessor(ksrc_a, ksrc_addr, TB);
        const auto dst = TensorAccessor(kdst_a, kdst_addr, TB);
        noc_async_read(dst.get_noc_addr(page0), p_buf, TB);
        if (blk1 != blk0) {
            noc_async_read(dst.get_noc_addr(page1), p_buf + TB, TB);
        }
        noc_async_read_barrier();
        const uint32_t src_off0 = rowoff(h, 0), src_off1 = rowoff(h, 1);
        for (uint32_t r = 0; r < R; r++) {
            const uint32_t pos = p0 + r;
            const uint32_t slot = ((pos >> 5) == blk0) ? 0u : 1u;
            const uint32_t row = pos & 31u;
            const uint32_t spg = r * 8 + j;
            noc_async_read(src.get_noc_addr(spg, src_off0), p_buf + slot * TB + rowoff(row, 0), 32);
            noc_async_read(src.get_noc_addr(spg, src_off1), p_buf + slot * TB + rowoff(row, 1), 32);
        }
        noc_async_read_barrier();
        noc_async_write(p_buf, dst.get_noc_addr(page0), TB);
        if (blk1 != blk0) {
            noc_async_write(p_buf + TB, dst.get_noc_addr(page1), TB);
        }
        noc_async_write_barrier();
    } else {
        const auto src = TensorAccessor(vsrc_a, vsrc_addr, TB);
        const auto dst = TensorAccessor(vdst_a, vdst_addr, TB);
        noc_async_read(dst.get_noc_addr(page0), p_buf, TB);
        if (blk1 != blk0) {
            noc_async_read(dst.get_noc_addr(page1), p_buf + TB, TB);
        }
        noc_async_read_barrier();
        const uint32_t src_off0 = rowoff(h, 0), src_off1 = rowoff(h, 1);
        for (uint32_t r = 0; r < R; r++) {
            const uint32_t pos = p0 + r;
            const uint32_t slot = ((pos >> 5) == blk0) ? 0u : 1u;
            const uint32_t row = pos & 31u;
            const uint32_t spg = r * 8 + j;
            noc_async_read(src.get_noc_addr(spg, src_off0), p_buf + slot * TB + rowoff(row, 0), 32);
            noc_async_read(src.get_noc_addr(spg, src_off1), p_buf + slot * TB + rowoff(row, 1), 32);
        }
        noc_async_read_barrier();
        noc_async_write(p_buf, dst.get_noc_addr(page0), TB);
        if (blk1 != blk0) {
            noc_async_write(p_buf + TB, dst.get_noc_addr(page1), TB);
        }
        noc_async_write_barrier();
    }
}
