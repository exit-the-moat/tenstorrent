// SPDX-License-Identifier: Apache-2.0
// attn lane: one TILE row write (raw-key ring, compressed-key cache), position from the device metadata row.
// src [1,1,1,WT*32] TILE (row 0 is the row to write), dst [1,1,blocks*32, WT*32] TILE,
// meta uint32 [1,1,1,32] ROW_MAJOR. Compile args: WT (32-wide tiles per row), MW (meta word = absolute row), accessors.
// Runtime args: src, dst, meta. One core: per tile two 32-B reads (the row's top-face halves at row16(0) = 0 and +512),
// each landing on a 64-B-aligned L1 slot (a noc_async_read into a 32-B offset drops the data, measured), then 2 x 32-B
// writes at the dst row offset (row16). 32-B writes touch one half of a tile face row, so no other row changes.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

inline uint32_t row16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t MW = get_compile_time_arg_val(1);
    constexpr auto sa = TensorAccessorArgs<2>();
    constexpr auto da = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    constexpr auto pa = TensorAccessorArgs<da.next_compile_time_args_offset()>();

    const auto src = TensorAccessor(sa, get_arg_val<uint32_t>(0), 2048);
    const auto dst = TensorAccessor(da, get_arg_val<uint32_t>(1), 2048);
    const auto prm = TensorAccessor(pa, get_arg_val<uint32_t>(2), 128);

    CircularBuffer cs(0), cm(1);
    cm.reserve_back(1);
    cs.reserve_back(WT);
    const uint32_t lm = cm.get_write_ptr();
    const uint32_t ls = cs.get_write_ptr();
    noc_async_read(prm.get_noc_addr(0, 0), lm, 128);
    for (uint32_t c = 0; c < WT; c++) {
        noc_async_read(src.get_noc_addr(c, 0), ls + c * 128, 32);
        noc_async_read(src.get_noc_addr(c, 512), ls + c * 128 + 64, 32);
    }
    noc_async_read_barrier();
    const uint32_t row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lm)[MW];
    const uint32_t blk = row / 32, r = row % 32, o = row16(r);
    for (uint32_t c = 0; c < WT; c++) {
        const uint32_t ti = blk * WT + c;
        const uint32_t s = ls + c * 128;
        noc_async_write(s, dst.get_noc_addr(ti, o), 32);
        noc_async_write(s + 64, dst.get_noc_addr(ti, o + 512), 32);
    }
    noc_async_write_barrier();
    cs.push_back(WT);
}
