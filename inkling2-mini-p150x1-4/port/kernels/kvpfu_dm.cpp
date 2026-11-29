// SPDX-License-Identifier: Apache-2.0
// ink2 S113 KVPF update (after the chunk's KVPF program): the ring cache rows and the conv history of one kind (k or v).
// - ring: kb row tile KO + t -> cache slot tile (S0 + t) % CST for the chunk's last WIN rows (t from T0); the tile holding
//   the last valid row n-1 is written row by row (rows < n % 32 only: the other slots keep older keys of the window);
// - history: hist_j row 0 = x_{n-j} (fp32, bf16 << 16) for every channel tile of this kind (j = 1, 2, 3).
// S118 trace-safe: p0 and n come from the chunk-params tensor (uint32 [1,1,1,16]: word 0 p0, 1 n; bsfp4's layout), the
// tile jobs cover every chunk tile t < MT and the kernel skips t outside [T0, last valid tile]: the runtime args depend
// on M only, so one captured chunk replays at any p0 (and a shorter last chunk).
// Runtime args: kb, cache, x, xp0, XW, h1, h2, h3, cp, ntj, tile jobs (h << 8 | t) x 16, nhj, hist jobs (channel tile).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a = 0, cb_b = 1;
// S127: KVPF_BF8 = kb / cache are Bfp8_b (partial tiles merged row-wise in L1: exponent byte + 16 B mantissas per face row)
#ifdef KVPF_BF8
constexpr uint32_t PG = 1088;
inline void merge_rows8(uint32_t dst, uint32_t src, uint32_t r0, uint32_t r1) {
    volatile tt_l1_ptr uint8_t* d = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(dst);
    volatile tt_l1_ptr uint8_t* s = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
    for (uint32_t r = r0; r < r1; r++) {
        const uint32_t hr = r & 15, f0 = r < 16 ? 0 : 2;
        for (uint32_t f = f0; f < f0 + 2; f++) {
            d[f * 16 + hr] = s[f * 16 + hr];
            for (uint32_t b = 0; b < 16; b++) d[64 + f * 256 + hr * 16 + b] = s[64 + f * 256 + hr * 16 + b];
        }
    }
}
#else
constexpr uint32_t PG = 2048;
#endif

inline uint32_t row16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }

void kernel_main() {
    const uint32_t ST = get_arg_val<uint32_t>(35);   // kb row tiles per head (ink2 S148: runtime, not compile args)
    const uint32_t KO = get_arg_val<uint32_t>(36);
    constexpr uint32_t CST = get_compile_time_arg_val(2);  // cache slot tiles per head (ring: WIN / 32)
    constexpr uint32_t LT = get_compile_time_arg_val(3);   // cache row tiles per head (allocated)
    constexpr auto k_a = TensorAccessorArgs<4>();
    constexpr auto c_a = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto x_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto h_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto p_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    const auto kb = TensorAccessor(k_a, get_arg_val<uint32_t>(0), PG);
    const auto cache = TensorAccessor(c_a, get_arg_val<uint32_t>(1), PG);
    const auto x = TensorAccessor(x_a, get_arg_val<uint32_t>(2), 2048);
    const uint32_t xp0 = get_arg_val<uint32_t>(3), XW = get_arg_val<uint32_t>(4);
    const auto cpa = TensorAccessor(p_a, get_arg_val<uint32_t>(8), 64);
    const uint32_t ntj = get_arg_val<uint32_t>(9);
    CircularBuffer ca(cb_a), cb(cb_b);
    ca.reserve_back(1);
    cb.reserve_back(1);
    const uint32_t la = ca.get_write_ptr(), lb = cb.get_write_ptr();
    noc_async_read(cpa.get_noc_addr(0, 0), lb, 64);
    noc_async_read_barrier();
    const uint32_t p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lb)[0];
    const uint32_t n = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lb)[1];
    const uint32_t S0 = (p0 / 32) % CST, T0 = n > CST * 32 ? (n - CST * 32) / 32 : 0;
    const uint32_t lastt = (n - 1) / 32, nr = n % 32;
    for (uint32_t i = 0; i < ntj; i++) {
        const uint32_t jb = get_arg_val<uint32_t>(10 + i), h = jb >> 8, t = jb & 0xFF;
        if (t < T0 || t > lastt) continue;
        const uint32_t sl = (S0 + t) % CST;
        for (uint32_t c = 0; c < 4; c++) {
            noc_async_read(kb.get_noc_addr((h * ST + KO + t) * 4 + c, 0), la, PG);
            noc_async_read_barrier();
            const uint32_t ti = (h * LT + sl) * 4 + c;
            const bool head_part = (t == T0) && (n > CST * 32) && nr != 0 && t != lastt;   // rows < nr are older than the window
            if ((t == lastt && nr != 0) || head_part) {   // partial tile: rows 0 .. nr-1 (last) / nr .. 31 (first)
#ifdef KVPF_BF8
                const uint32_t lc = la + PG;   // the cache tile, merged in L1 and written whole
                noc_async_read(cache.get_noc_addr(ti, 0), lc, PG);
                noc_async_read_barrier();
                merge_rows8(lc, la, head_part ? nr : 0, head_part ? 32 : nr);
                asm volatile("fence" ::: "memory");
                noc_async_write(lc, cache.get_noc_addr(ti, 0), PG);
#else
                for (uint32_t r = head_part ? nr : 0; r < (head_part ? 32 : nr); r++) {
                    noc_async_write(la + row16(r), cache.get_noc_addr(ti, row16(r)), 32);
                    noc_async_write(la + row16(r) + 512, cache.get_noc_addr(ti, row16(r) + 512), 32);
                }
#endif
            } else {
                noc_async_write(la, cache.get_noc_addr(ti, 0), PG);
            }
            noc_async_write_barrier();
        }
    }
    const uint32_t nhj = get_arg_val<uint32_t>(10 + 16);   // fixed-length lists (16 tile jobs, 8 hist jobs)
    for (uint32_t i = 0; i < nhj; i++) {
        const uint32_t ch = get_arg_val<uint32_t>(11 + 16 + i);
        for (uint32_t j = 1; j <= 3; j++) {
            const uint32_t r = n - j;
            const auto hh = TensorAccessor(h_a, get_arg_val<uint32_t>(4 + j), 4096);
            noc_async_read(x.get_noc_addr((r / 32) * XW + xp0 + ch, 0), la, 2048);
            noc_async_read_barrier();
            volatile tt_l1_ptr uint16_t* xs = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(la);
            volatile tt_l1_ptr uint32_t* hb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lb);
            for (uint32_t f = 0; f < 2; f++)
                for (uint32_t w = 0; w < 16; w++) hb[f * 16 + w] = static_cast<uint32_t>(xs[row16(r % 32) / 2 + f * 256 + w]) << 16;
            asm volatile("fence" ::: "memory");
            noc_async_write(lb, hh.get_noc_addr(ch, 0), 64);
            noc_async_write(lb + 64, hh.get_noc_addr(ch, 1024), 64);
            noc_async_write_barrier();
        }
    }
}
