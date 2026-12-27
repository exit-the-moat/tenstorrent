// SPDX-License-Identifier: Apache-2.0
// ple_u8_tilize_reader.cpp: Read raw u8 PLE rows [C, H] (packed as bf16 [C, H/2], 2048 B/row),
// decode u8 -> bf16 via 256-entry L1 LUT into 16-tile RM strips for hardware tilize_block!
// CTAs: [NT, HT_BLK] + acc(raw_u8, lut_dev)
// Common RTAs: [raw_addr, lut_addr, valid]
// Per-core RTA: [mt0, mt1]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in  = 0;
constexpr uint32_t cb_lut = 1;
constexpr uint32_t cb_raw = 2;

void kernel_main() {
    constexpr uint32_t NT     = get_compile_time_arg_val(0); // 64
    constexpr uint32_t HT_BLK = get_compile_time_arg_val(1); // 16
    constexpr auto raw_a = TensorAccessorArgs<2>();
    constexpr auto lut_a = TensorAccessorArgs<raw_a.next_compile_time_args_offset()>();

    const uint32_t raw_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t lut_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t valid    = get_common_arg_val<uint32_t>(2);

    const uint32_t mt0 = get_arg_val<uint32_t>(0);
    const uint32_t mt1 = get_arg_val<uint32_t>(1);
    if (mt0 >= mt1) return;

    constexpr uint32_t ROW_B = NT * 32;        // 2048 B raw u8 per row
    constexpr uint32_t BLK_E = HT_BLK * 32;    // 512 elems per strip
    constexpr uint32_t NSTRIPS = NT / HT_BLK;  // 4

    const auto rawT = TensorAccessor(raw_a, raw_addr, ROW_B);
    const auto lutT = TensorAccessor(lut_a, lut_addr, 512);

    CircularBuffer cin(cb_in), clut(cb_lut), craw(cb_raw);

    // Load 256-entry bf16 LUT (512 B) once into L1
    clut.reserve_back(1);
    const uint32_t lut_l1 = clut.get_write_ptr();
    noc_async_read(lutT.get_noc_addr(0), lut_l1, 512);
    noc_async_read_barrier();
    asm volatile("fence" ::: "memory");
    const uint16_t* lut = reinterpret_cast<const uint16_t*>(lut_l1);

    craw.reserve_back(1);
    const uint32_t raw_l1 = craw.get_write_ptr();

    for (uint32_t mt = mt0; mt < mt1; mt++) {
        const uint32_t rbase = mt * 32;
        for (uint32_t r = 0; r < 32; r++) {
            const uint32_t row = rbase + r;
            if (row < valid) {
                noc_async_read(rawT.get_noc_addr(row), raw_l1 + r * ROW_B, ROW_B);
            }
        }
        noc_async_read_barrier();
        asm volatile("fence" ::: "memory");

        for (uint32_t blk = 0; blk < NSTRIPS; blk++) {
            cin.reserve_back(HT_BLK);
            const uint32_t dst_base = cin.get_write_ptr();
            const uint32_t src_off = blk * BLK_E;
            for (uint32_t r = 0; r < 32; r++) {
                uint32_t* d32 = reinterpret_cast<uint32_t*>(dst_base + r * (BLK_E * 2));
                if (rbase + r < valid) {
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(raw_l1 + r * ROW_B + src_off);
                    #pragma GCC unroll 8
                    for (uint32_t j = 0; j < BLK_E / 4; j++) {
                        uint32_t w = s32[j];
                        uint32_t v0 = static_cast<uint32_t>(lut[w & 0xFFu])
                                    | (static_cast<uint32_t>(lut[(w >> 8) & 0xFFu]) << 16);
                        uint32_t v1 = static_cast<uint32_t>(lut[(w >> 16) & 0xFFu])
                                    | (static_cast<uint32_t>(lut[w >> 24]) << 16);
                        d32[2 * j]     = v0;
                        d32[2 * j + 1] = v1;
                    }
                } else {
                    #pragma GCC unroll 8
                    for (uint32_t j = 0; j < BLK_E / 2; j++) d32[j] = 0u;
                }
            }
            asm volatile("fence" ::: "memory");
            cin.push_back(HT_BLK);
        }
    }
}
