// SPDX-License-Identifier: Apache-2.0
// df2_kv_append_dm.cpp: 16-core race-free trace-safe incremental KV appender for DFlash2 context KV cache.
// Core cid in 0..15: is_v = cid >> 3 (0=K, 1=V), h = (cid >> 2) & 1, j = cid & 3 (HD=128 = 4 tiles).
// Reads (L0, keep) from device int32[2] pos_t, scatters `keep` rows (1..8) from L1 k8/v8 [1,2,8,128]
// into DRAM kv_buf [1,2,MAXC,128] at positions L0..L0+keep-1.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_buf = 0, cb_pos = 1;
constexpr uint32_t TB = 2048;

constexpr uint32_t rowoff(uint32_t r, uint32_t c) { return (r >> 4) * 1024 + c * 512 + (r & 15) * 32; }

void kernel_main() {
    constexpr uint32_t NT_H = get_compile_time_arg_val(0);  // MAXC / 32
    constexpr auto ksrc_a = TensorAccessorArgs<1>();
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

    const uint32_t is_v = cid >> 3;
    const uint32_t h    = (cid >> 2) & 1u;
    const uint32_t j    = cid & 3u;

    CircularBuffer cbuf(cb_buf), cpos(cb_pos);
    cbuf.reserve_back(2);
    cpos.reserve_back(1);
    const uint32_t p_buf = cbuf.get_write_ptr();
    const uint32_t p_pos = cpos.get_write_ptr();

    const auto pt = TensorAccessor(pos_a, pos_addr, 64);
    noc_async_read(pt.get_noc_addr(0), p_pos, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* pv = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pos);
    const uint32_t L0   = pv[0];
    const uint32_t keep = pv[1];

    const uint32_t blk0  = L0 >> 5;
    const uint32_t blk1  = (L0 + keep - 1) >> 5;
    const uint32_t page0 = (h * NT_H + blk0) * 4 + j;
    const uint32_t page1 = (h * NT_H + blk1) * 4 + j;
    const uint32_t spg   = h * 4 + j;

    if (is_v == 0) {
        const auto src = TensorAccessor(ksrc_a, ksrc_addr, TB);
        const auto dst = TensorAccessor(kdst_a, kdst_addr, TB);
        noc_async_read(dst.get_noc_addr(page0), p_buf, TB);
        if (blk1 != blk0) noc_async_read(dst.get_noc_addr(page1), p_buf + TB, TB);
        noc_async_read_barrier();
        for (uint32_t r = 0; r < keep; r++) {
            const uint32_t pos  = L0 + r;
            const uint32_t slot = ((pos >> 5) == blk0) ? 0u : 1u;
            const uint32_t row  = pos & 31u;
            noc_async_read(src.get_noc_addr(spg, rowoff(r, 0)), p_buf + slot * TB + rowoff(row, 0), 32);
            noc_async_read(src.get_noc_addr(spg, rowoff(r, 1)), p_buf + slot * TB + rowoff(row, 1), 32);
        }
        noc_async_read_barrier();
        noc_async_write(p_buf, dst.get_noc_addr(page0), TB);
        if (blk1 != blk0) noc_async_write(p_buf + TB, dst.get_noc_addr(page1), TB);
        noc_async_write_barrier();
    } else {
        const auto src = TensorAccessor(vsrc_a, vsrc_addr, TB);
        const auto dst = TensorAccessor(vdst_a, vdst_addr, TB);
        noc_async_read(dst.get_noc_addr(page0), p_buf, TB);
        if (blk1 != blk0) noc_async_read(dst.get_noc_addr(page1), p_buf + TB, TB);
        noc_async_read_barrier();
        for (uint32_t r = 0; r < keep; r++) {
            const uint32_t pos  = L0 + r;
            const uint32_t slot = ((pos >> 5) == blk0) ? 0u : 1u;
            const uint32_t row  = pos & 31u;
            noc_async_read(src.get_noc_addr(spg, rowoff(r, 0)), p_buf + slot * TB + rowoff(row, 0), 32);
            noc_async_read(src.get_noc_addr(spg, rowoff(r, 1)), p_buf + slot * TB + rowoff(row, 1), 32);
        }
        noc_async_read_barrier();
        noc_async_write(p_buf, dst.get_noc_addr(page0), TB);
        if (blk1 != blk0) noc_async_write(p_buf + TB, dst.get_noc_addr(page1), TB);
        noc_async_write_barrier();
    }
}
