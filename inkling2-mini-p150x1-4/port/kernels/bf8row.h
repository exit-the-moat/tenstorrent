// SPDX-License-Identifier: Apache-2.0
// ink2 S131: copy row srow of a BF8 (Bfp8_b) tile in L1 to row drow of another BF8 tile in L1 (both 1088 B: 64 B of
// exponents, one per face row, face-major; then 4 x 256 B of mantissas, 16 B per face row). A row spans two faces.
#pragma once
#include <stdint.h>

inline void bf8_row_l1(uint32_t dst, uint32_t drow, uint32_t src, uint32_t srow) {
    const uint32_t sa = srow < 16 ? 0 : 2, shr = srow & 15, fa = drow < 16 ? 0 : 2, dhr = drow & 15;
    volatile tt_l1_ptr uint8_t* de = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
    volatile tt_l1_ptr uint8_t* se = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
    for (uint32_t fc = 0; fc < 2; fc++) {
        de[(fa + fc) * 16 + dhr] = se[(sa + fc) * 16 + shr];
        volatile tt_l1_ptr uint32_t* dm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + 64 + (fa + fc) * 256 + dhr * 16);
        volatile tt_l1_ptr uint32_t* sm = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + 64 + (sa + fc) * 256 + shr * 16);
        for (uint32_t i = 0; i < 4; i++) dm[i] = sm[i];
    }
}
