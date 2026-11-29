// SPDX-License-Identifier: Apache-2.0
// ink2 S113 KVPF writer: per job (head h, row tile t) the 8 packed normed tiles (packed row 4c + k = channel tile c of
// token 32t + 4q + k) -> 4 tiles of the SDPA key / value buffer kb [1, NKV, ST, 128] at row tile KO + t (the chunk's
// rows after the ring slots and the sink block), assembled in L1 and written whole; the compute's x copy is dropped.
// Also the ring part of kb: cache tiles (h, s) -> kb tiles (h, s) for s = t, t + NT, ... < AT (the ring slots before the
// chunk; this program only reads the cache: the ring update runs after it).
// Runtime args: kb, cache, njobs, jobs (h << 8 | t, up to 8).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16, cb_xf = 11, cb_stg = 22, cb_cp = 23;
// S127: KVPF_BF8 = kb / cache are Bfp8_b (1088-B tiles: 64 B exponents, one per face row, then 4 x 256 B mantissas)
#ifdef KVPF_BF8
constexpr uint32_t PG = 1088;
#else
constexpr uint32_t PG = 2048;
#endif

inline uint32_t row16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }

void kernel_main() {
    // ink2 S148: the geometry (ST, KO, AT, CO, NF, FO) is in runtime args 19..24 (one compile per (M, dtype), not per chunk)
    const uint32_t ST = get_arg_val<uint32_t>(19);   // kb row tiles per head
    const uint32_t KO = get_arg_val<uint32_t>(20);   // first chunk row tile in kb
    const uint32_t AT = get_arg_val<uint32_t>(21);   // ring slot tiles copied from the cache
    constexpr uint32_t NT = get_compile_time_arg_val(3);   // row tiles of the chunk
    constexpr uint32_t CST = get_compile_time_arg_val(4);  // cache slot tiles per head
    const uint32_t CO = get_arg_val<uint32_t>(22);   // S133 global: the band's first cache tile (Bs / 32)
    const uint32_t NF = get_arg_val<uint32_t>(23);   // S133 global: far cache tiles 0 .. NF-1 ...
    const uint32_t FO = get_arg_val<uint32_t>(24);   // ... into kb tiles FO .. FO+NF-1 (after the pad)
    constexpr auto k_a = TensorAccessorArgs<8>();
    constexpr auto c_a = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    const auto kb = TensorAccessor(k_a, get_arg_val<uint32_t>(0), PG);
    const auto cache = TensorAccessor(c_a, get_arg_val<uint32_t>(1), PG);
    const uint32_t nj = get_arg_val<uint32_t>(2);
    CircularBuffer co(cb_out), cxf(cb_xf), cs(cb_stg), cc(cb_cp);
    cs.reserve_back(4);
    const uint32_t s0 = cs.get_write_ptr();
    cc.reserve_back(1);
    const uint32_t cp = cc.get_write_ptr();
    for (uint32_t ji = 0; ji < nj; ji++) {
        const uint32_t jb = get_arg_val<uint32_t>(3 + ji), h = jb >> 8, t = jb & 0xFF;
        if (t == 0) {   // ink2 S142: the head's sink tile and pad tiles zeroed every build (not only at allocation): a kb made
                        // after a trace capture can lie in trace scratch, and replays between two builds overwrite it
            for (uint32_t o = 0; o < PG; o += MEM_ZEROS_SIZE)
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), cp + o, PG - o < MEM_ZEROS_SIZE ? PG - o : MEM_ZEROS_SIZE);
            noc_async_read_barrier();
            for (uint32_t s = KO + NT; s <= FO; s++) {   // s == FO stands for the sink tile KO - 1
                const uint32_t kt = s == FO ? KO - 1 : s;
                if (s == FO && KO == 0) continue;
                for (uint32_t c = 0; c < 4; c++) noc_async_write(cp, kb.get_noc_addr((h * ST + kt) * 4 + c, 0), PG);
            }
            noc_async_write_barrier();
        }
        for (uint32_t s = NF ? t : 0xFFFFFFFFu; s < NF; s += NT) {   // S133 global: the far cache tiles -> kb after the pad
            for (uint32_t c = 0; c < 4; c++) {
                noc_async_read(cache.get_noc_addr((h * CST + s) * 4 + c, 0), cp, PG);
                noc_async_read_barrier();
                noc_async_write(cp, kb.get_noc_addr((h * ST + FO + s) * 4 + c, 0), PG);
                noc_async_write_barrier();
            }
        }
        for (uint32_t s = t; s < AT; s += NT) {   // ring slots (global: the band from CO) -> kb
            for (uint32_t c = 0; c < 4; c++) {
                noc_async_read(cache.get_noc_addr((h * CST + CO + s) * 4 + c, 0), cp, PG);
                noc_async_read_barrier();
                noc_async_write(cp, kb.get_noc_addr((h * ST + s) * 4 + c, 0), PG);
                noc_async_write_barrier();
            }
        }
        for (uint32_t q = 0; q < 8; q++) {
            co.wait_front(1);
            const uint32_t o0 = co.get_read_ptr();
#ifdef KVPF_BF8
            for (uint32_t c = 0; c < 4; c++) {   // packed rows 4c .. 4c+3 (top faces) -> tile c rows 4q .. 4q+3
                const uint32_t dt = s0 + c * PG, fd = q < 4 ? 0 : 2, hd = (4 * q) & 15, hs = 4 * c;
                for (uint32_t fc = 0; fc < 2; fc++) {
                    noc_async_write(o0 + 64 + fc * 256 + hs * 16, get_noc_addr(dt + 64 + (fd + fc) * 256 + hd * 16), 64);
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dt + (fd + fc) * 16 + hd) =
                        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(o0 + fc * 16 + hs);   // 4 exponent bytes
                }
            }
#else
            for (uint32_t c = 0; c < 4; c++) {   // packed rows 4c .. 4c+3 -> tile c rows 4q .. 4q+3
                const uint32_t dst = s0 + c * 2048 + row16(4 * q), src = o0 + row16(4 * c);
                noc_async_write(src, get_noc_addr(dst), 128);
                noc_async_write(src + 512, get_noc_addr(dst + 512), 128);
            }
#endif
            noc_async_write_barrier();
            co.pop_front(1);
            cxf.wait_front(1);
            cxf.pop_front(1);
        }
        asm volatile("fence" ::: "memory");
        for (uint32_t c = 0; c < 4; c++) noc_async_write(s0 + c * PG, kb.get_noc_addr((h * ST + KO + t) * 4 + c, 0), PG);
        noc_async_write_barrier();
    }
}
