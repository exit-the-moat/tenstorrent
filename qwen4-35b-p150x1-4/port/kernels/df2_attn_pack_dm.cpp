// SPDX-License-Identifier: Apache-2.0
// df2_attn_pack_dm.cpp: 64-core direct pack oc_dr [B, 16, 8, 128] DRAM -> oc_flat [1, 1, 32*NT_M, 2048] L1.
// Core c (0..63) owns head h = c >> 2, col-tile tc = c & 3 across NT_M row-tiles.
// Direct 256-B aligned NOC scatter-reads land in exact 32x32 TILE_LAYOUT (ZERO scalar copy!).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifndef DF2_BLOCK_SZ
#define DF2_BLOCK_SZ 8u
#endif
constexpr uint32_t cb_buf = 0;

void kernel_main() {
    constexpr uint32_t NT_M = get_compile_time_arg_val(0);
    constexpr auto ia = TensorAccessorArgs<1>();
    constexpr auto oa = TensorAccessorArgs<ia.next_compile_time_args_offset()>();

    const uint32_t c = get_arg_val<uint32_t>(0);
    const auto inp = TensorAccessor(ia, get_common_arg_val<uint32_t>(0), 2048);
    const auto out = TensorAccessor(oa, get_common_arg_val<uint32_t>(1), 2048);

    const uint32_t h  = c >> 2;
    const uint32_t tc = c & 3;
    CircularBuffer cb(cb_buf);
    const uint32_t p = cb.get_write_ptr();

    for (uint32_t tm = 0; tm < NT_M; tm++) {
        constexpr uint32_t BSZ = DF2_BLOCK_SZ;
        constexpr uint32_t S_HALF = 16u / BSZ;
        constexpr uint32_t S_PER_T = 32u / BSZ;
        constexpr uint32_t ROW_BYTES = BSZ * 32u;
        for (uint32_t s = 0; s < S_PER_T; s++) {
            const uint32_t b = tm * S_PER_T + s;
            const uint32_t tid = (b * 16 + h) * 4 + tc;
            const uint32_t dst_f0 = p + (s / S_HALF) * 1024u + (s % S_HALF) * ROW_BYTES;
            const uint32_t dst_f1 = dst_f0 + 512;
            noc_async_read(inp.get_noc_addr(tid, 0),   dst_f0, ROW_BYTES);
            noc_async_read(inp.get_noc_addr(tid, 512), dst_f1, ROW_BYTES);
        }
        noc_async_read_barrier();
        noc_async_write(p, out.get_noc_addr(tm * 64 + c), 2048);
        noc_async_write_barrier();
    }
}
