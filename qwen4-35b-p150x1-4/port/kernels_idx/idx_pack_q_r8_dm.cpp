// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// idx_pack_q_r8_dm.cpp: 4-core on-card trace-safe packer [1, 4, R<=8, 128] bf16 TILE
// -> [1, 1, 32, 128] bf16 TILE where head h (0..3), row r (0..R-1) sits at row h*8 + r!
//
// CTAs: TensorAccessorArgs(q_in, q_out)
// Common RTAs: [qin_addr, qout_addr]
// Per-core RTA: [k_tile] (0..3)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t TB = 2048u;
    constexpr auto in_a  = TensorAccessorArgs<0>();
    constexpr auto out_a = TensorAccessorArgs<in_a.next_compile_time_args_offset()>();

    const uint32_t in_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t k        = get_arg_val<uint32_t>(0);

    const auto inT  = TensorAccessor(in_a,  in_addr,  TB);
    const auto outT = TensorAccessor(out_a, out_addr, TB);

    CircularBuffer c0(0);
    c0.reserve_back(1);
    const uint32_t dst_base = c0.get_write_ptr();

    // Read only Face 0 (bytes 0..255 = rows 0..7, cols 0..15) and Face 1 (bytes 512..767 = rows 0..7, cols 16..31)
    // of each head h=0..3 for K-tile k, placing directly into destination tile faces!
    //   h=0 -> Face 0 rows 0..7  (dst + 0),    Face 1 rows 0..7  (dst + 512)
    //   h=1 -> Face 0 rows 8..15 (dst + 256),  Face 1 rows 8..15 (dst + 768)
    //   h=2 -> Face 2 rows 0..7  (dst + 1024), Face 3 rows 0..7  (dst + 1536)
    //   h=3 -> Face 2 rows 8..15 (dst + 1280), Face 3 rows 8..15 (dst + 1792)
    static constexpr uint32_t f0_off[4] = {0u, 256u, 1024u, 1280u};
    static constexpr uint32_t f1_off[4] = {512u, 768u, 1536u, 1792u};

    for (uint32_t h = 0; h < 4u; h++) {
        const uint64_t ta = inT.get_noc_addr(h * 4u + k);
        noc_async_read(ta,        dst_base + f0_off[h], 256u);
        noc_async_read(ta + 512u, dst_base + f1_off[h], 256u);
    }
    noc_async_read_barrier();
    noc_async_write(dst_base, outT.get_noc_addr(k), TB);
    noc_async_write_barrier();
}
