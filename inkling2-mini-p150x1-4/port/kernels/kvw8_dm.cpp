// SPDX-License-Identifier: Apache-2.0
// ink2 S126 KVW8: the prefill cache write for BF8 (Bfp8_b) K / V caches. The chunk's rows, already BF8 (new8 =
// typecast(new)), go as whole tiles into the cache tile slots: local = ring slot (p0 / 32 + t) % CST, global = p0 / 32 + t.
// Partial tiles are row merges in L1 (Bfp8_b: 64 B of exponents, one per face row, then 4 x 256 B of mantissas,
// 16 B per face row):
//   - the chunk's last tile (rows < n % 32 new): the other rows keep the cache's;
//   - local and n > WIN: the first written tile T0 and the last tile share a ring slot; the last tile's job writes
//     rows < n % 32 from the last tile and the rest from T0 (T0's own job is skipped).
// p0 / n from the chunk-params tensor (trace-safe); tile jobs cover all chunk tiles; out-of-range ones are skipped.
// Runtime args: new8, cache, cp, njobs, jobs (h << 8 | t) x JMAX.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a = 0, cb_cp = 1;
constexpr uint32_t PG = 1088;

inline void merge_rows(uint32_t dst, uint32_t src, uint32_t r0, uint32_t r1) {   // rows [r0, r1) of src into dst
    volatile tt_l1_ptr uint8_t* d = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
    volatile tt_l1_ptr uint8_t* s = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
    for (uint32_t r = r0; r < r1; r++) {
        const uint32_t hr = r & 15, f0 = r < 16 ? 0 : 2;
        for (uint32_t f = f0; f < f0 + 2; f++) {
            d[f * 16 + hr] = s[f * 16 + hr];
            const uint32_t m = 64 + f * 256 + hr * 16;
            for (uint32_t b = 0; b < 16; b++) d[m + b] = s[m + b];
        }
    }
}

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);   // chunk row tiles (new8 rows / 32)
    constexpr uint32_t LT = get_compile_time_arg_val(1);   // cache row tiles per head
    constexpr uint32_t CST = get_compile_time_arg_val(2);  // ring slot tiles (WIN / 32)
    constexpr uint32_t LOC = get_compile_time_arg_val(3);
    constexpr uint32_t JMAX = 16;
    constexpr auto n_a = TensorAccessorArgs<4>();
    constexpr auto c_a = TensorAccessorArgs<n_a.next_compile_time_args_offset()>();
    constexpr auto p_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    const auto nw = TensorAccessor(n_a, get_arg_val<uint32_t>(0), PG);
    const auto ca = TensorAccessor(c_a, get_arg_val<uint32_t>(1), PG);
    const auto cpa = TensorAccessor(p_a, get_arg_val<uint32_t>(2), 64);
    const uint32_t nj = get_arg_val<uint32_t>(3);
    CircularBuffer cA(cb_a), cP(cb_cp);
    cA.reserve_back(1);
    const uint32_t A = cA.get_write_ptr(), B = A + PG;   // two scratch tiles
    cP.reserve_back(1);
    const uint32_t cpl = cP.get_write_ptr();
    noc_async_read(cpa.get_noc_addr(0, 0), cpl, 64);
    noc_async_read_barrier();
    const uint32_t p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cpl)[0];
    const uint32_t n = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cpl)[1];
    const bool wrap = LOC && n > CST * 32;
    const uint32_t T0 = wrap ? (n - CST * 32) / 32 : 0, lastt = (n - 1) / 32, nr = n % 32;
    for (uint32_t ji = 0; ji < nj; ji++) {
        const uint32_t jb = get_arg_val<uint32_t>(4 + ji), h = jb >> 8, t = jb & 0xFF;
        if (t < T0 || t > lastt) continue;
        if (wrap && nr != 0 && t == T0) continue;   // merged by the last tile's job (same ring slot)
        const uint32_t sl = LOC ? (p0 / 32 + t) % CST : p0 / 32 + t;
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t dp = (h * LT + sl) * 4 + c, sp = (h * MT + t) * 4 + c;
            if (t == lastt && nr != 0) {
                // base: the cache's tile (or, wrapping, the first tile T0's rows), then rows < nr from this tile
                if (wrap) {
                    noc_async_read(nw.get_noc_addr((h * MT + T0) * 4 + c, 0), A, PG);
                } else {
                    noc_async_read(ca.get_noc_addr(dp, 0), A, PG);
                }
                noc_async_read(nw.get_noc_addr(sp, 0), B, PG);
                noc_async_read_barrier();
                merge_rows(A, B, 0, nr);
                asm volatile("fence" ::: "memory");
                noc_async_write(A, ca.get_noc_addr(dp, 0), PG);
            } else {
                noc_async_read(nw.get_noc_addr(sp, 0), A, PG);
                noc_async_read_barrier();
                noc_async_write(A, ca.get_noc_addr(dp, 0), PG);
            }
            noc_async_write_barrier();
        }
    }
}
