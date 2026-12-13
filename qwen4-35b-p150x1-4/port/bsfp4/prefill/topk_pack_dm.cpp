// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused 64-110 core topk_pack (BRISC-only): reads TILE uint16 ix [1,1,C,8] + TILE bf16 vals [1,1,C,8]
// and packs (uint32(ix) << 16) | bf16_bits(val) into large-page ROW_MAJOR [NP, TILES_PER_PAGE * 256] uint32.
// Eliminates 2x to_layout(RM), 655k tiny 16-byte DRAM page D2H reads, and combines ix+vals into 1 D2H!
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_ix = 0, cb_val = 1, cb_out = 2;
constexpr uint32_t TB = 2048;

void kernel_main() {
    constexpr uint32_t TPP = get_compile_time_arg_val(0); // tiles per output page (4 -> 4096 B page, or 1 -> 1024 B page)
    constexpr auto ix_a    = TensorAccessorArgs<1>();
    constexpr auto vl_a    = TensorAccessorArgs<ix_a.next_compile_time_args_offset()>();
    constexpr auto out_a   = TensorAccessorArgs<vl_a.next_compile_time_args_offset()>();

    const uint32_t ix_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t vl_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t p0       = get_arg_val<uint32_t>(0);
    const uint32_t p1       = get_arg_val<uint32_t>(1);

    constexpr uint32_t PAGE_B = TPP * 32 * 8 * 4;
    const auto ix  = TensorAccessor(ix_a, ix_addr, TB);
    const auto vl  = TensorAccessor(vl_a, vl_addr, TB);
    const auto out = TensorAccessor(out_a, out_addr, PAGE_B);

    CircularBuffer cix(cb_ix), cvl(cb_val), cout(cb_out);
    cix.reserve_back(TPP);
    cvl.reserve_back(TPP);
    cout.reserve_back(1);
    const uint32_t ix_l1  = cix.get_write_ptr();
    const uint32_t vl_l1  = cvl.get_write_ptr();
    const uint32_t out_l1 = cout.get_write_ptr();

    for (uint32_t p = p0; p < p1; p++) {
        const uint32_t t_base = p * TPP;
        for (uint32_t t = 0; t < TPP; t++) {
            noc_async_read(ix.get_noc_addr(t_base + t), ix_l1 + t * TB, TB);
            noc_async_read(vl.get_noc_addr(t_base + t), vl_l1 + t * TB, TB);
        }
        noc_async_read_barrier();

        volatile tt_l1_ptr uint16_t* ip = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ix_l1);
        volatile tt_l1_ptr uint16_t* vp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(vl_l1);
        volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);

        for (uint32_t t = 0; t < TPP; t++) {
            const uint32_t tile_off = t * 1024;
            const uint32_t row_off  = t * 32 * 8;
            // Face 0: rows 0..15, cols 0..7
            for (uint32_t r = 0; r < 16; r++) {
                const uint32_t src = tile_off + r * 16;
                const uint32_t dst = row_off + r * 8;
                #pragma GCC unroll 8
                for (uint32_t k = 0; k < 8; k++) {
                    op[dst + k] = (static_cast<uint32_t>(ip[src + k]) << 16) | static_cast<uint32_t>(vp[src + k]);
                }
            }
            // Face 2: rows 16..31, cols 0..7 (offset +512 elements in 32x32 tile)
            for (uint32_t r = 0; r < 16; r++) {
                const uint32_t src = tile_off + 512 + r * 16;
                const uint32_t dst = row_off + (16 + r) * 8;
                #pragma GCC unroll 8
                for (uint32_t k = 0; k < 8; k++) {
                    op[dst + k] = (static_cast<uint32_t>(ip[src + k]) << 16) | static_cast<uint32_t>(vp[src + k]);
                }
            }
        }
        noc_async_write(out_l1, out.get_noc_addr(p), PAGE_B);
        noc_async_write_barrier();
    }
}
