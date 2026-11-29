// SPDX-License-Identifier: Apache-2.0
// ink2 S129: one row of a BF8 (Bfp8_b) source tile in L1 into one row of a BF8 cache tile in DRAM. Bfp8_b: 64 B of
// exponents (one per face row, face-major) then 4 x 256 B of mantissas (16 B per face row). The two mantissa pieces
// are 16-B writes; the two exponent bytes are a read-modify-write of the 64-B exponent section (one row per tile and
// step is written, so no other writer touches it meanwhile). scr: 64 B of L1 scratch.
#pragma once
#include "api/dataflow/dataflow_api.h"

template <typename Acc>
inline void kv_row8(uint32_t src, uint32_t srow, const Acc& cache, uint32_t page, uint32_t drow, uint32_t scr) {
    const uint32_t sa = srow < 16 ? 0 : 2, shr = srow & 15, fa = drow < 16 ? 0 : 2, dhr = drow & 15;
    noc_async_read(cache.get_noc_addr(page, 0), scr, 64);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint8_t* e = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(scr);
    volatile tt_l1_ptr uint8_t* s = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
    for (uint32_t fc = 0; fc < 2; fc++) {
        e[(fa + fc) * 16 + dhr] = s[(sa + fc) * 16 + shr];
        noc_async_write(src + 64 + (sa + fc) * 256 + shr * 16, cache.get_noc_addr(page, 64 + (fa + fc) * 256 + dhr * 16), 16);
    }
    asm volatile("fence" ::: "memory");
    noc_async_write(scr, cache.get_noc_addr(page, 0), 64);
    noc_async_write_barrier();
}
