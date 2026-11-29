// SPDX-License-Identifier: Apache-2.0
// bsfp4 S92 KVNC-M writer (see kvncmf_reader.cpp): per owned pair (stream s, head h) and chunk of 4 tokens, the packed
// normed tile (packed row 4c + k = channel tile c of token r = 4q + k) -> KV cache_s [1, NH, SLOTS, 128] at slot
// pos_s + r ((pos_s + r) % WIN when WIN > 0), row slot % 32 of cache tile (h, slot / 32, c) (as hnormm_pcwriter.cpp);
// the compute's x copy (cb 11) is dropped; then the pair's 4 E_new tiles -> E_s tiles h*4 + c (in place: this core's
// reader has read the old rows before it pushed them).
// Runtime args: npairs, pairs (s << 8 | h, up to 8), then per stream (up to 8): cache_s, pos_s, E_s.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifdef HN_BF8   // ink2 S130: BF8 cache rows (kvrow8.h); cb 23 = 64 B scratch (each core owns whole pairs: no shared tiles)
#include "kvrow8.h"
constexpr uint32_t OPG = 1088;
#else
constexpr uint32_t OPG = 2048;
#endif
constexpr uint32_t cb_out = 16, cb_xf = 11, cb_e = 19, cb_scr = 22;
constexpr uint32_t A_PAIRS = 1, A_STREAMS = 9;

inline uint32_t rowoff16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }

void kernel_main() {
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t ST = get_compile_time_arg_val(1);    // slot tiles (SLOTS / 32)
    constexpr uint32_t WIN = get_compile_time_arg_val(2);
    constexpr auto c_a = TensorAccessorArgs<3>();
    constexpr auto p_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto e_a = TensorAccessorArgs<p_a.next_compile_time_args_offset()>();
    constexpr uint32_t NQ = (R + 3) / 4;
    const uint32_t npairs = get_arg_val<uint32_t>(0);
    CircularBuffer co(cb_out), cxf(cb_xf), ce(cb_e), cs(cb_scr);
    cs.reserve_back(1);
    const uint32_t pp = cs.get_write_ptr();
#ifdef HN_BF8
    CircularBuffer c23(23);
    c23.reserve_back(1);
    const uint32_t scr8 = c23.get_write_ptr();
#endif
    for (uint32_t pi = 0; pi < npairs; pi++) {
        const uint32_t pr = get_arg_val<uint32_t>(A_PAIRS + pi), s = pr >> 8, h = pr & 0xFF;
        const auto cache = TensorAccessor(c_a, get_arg_val<uint32_t>(A_STREAMS + 3 * s), OPG);
        const auto pt = TensorAccessor(p_a, get_arg_val<uint32_t>(A_STREAMS + 3 * s + 1), 4);
        const auto ee = TensorAccessor(e_a, get_arg_val<uint32_t>(A_STREAMS + 3 * s + 2), 4096);
        noc_async_read(pt.get_noc_addr(0, 0), pp, 32);
        noc_async_read_barrier();
        const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pp);
        for (uint32_t q = 0; q < NQ; q++) {
            co.wait_front(1);
            const uint32_t o0 = co.get_read_ptr();
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t r = 4 * q + k;
                if (r >= R) break;
                uint32_t sl = pos + r;
                if constexpr (WIN > 0) sl = sl % WIN;
                const uint32_t f0 = rowoff16(sl % 32), rt = sl / 32;
#ifdef HN_BF8
                (void)f0;
                for (uint32_t c = 0; c < 4; c++) kv_row8(o0, 4 * c + k, cache, (h * ST + rt) * 4 + c, sl % 32, scr8);
                continue;
#endif
                for (uint32_t c = 0; c < 4; c++) {
                    const uint32_t src = o0 + rowoff16(4 * c + k), ti = (h * ST + rt) * 4 + c;
                    noc_async_write(src, cache.get_noc_addr(ti, f0), 32);
                    noc_async_write(src + 512, cache.get_noc_addr(ti, f0 + 512), 32);
                }
            }
            noc_async_write_barrier();
            co.pop_front(1);
            cxf.wait_front(1);
            cxf.pop_front(1);
        }
        ce.wait_front(4);
        const uint32_t e0 = ce.get_read_ptr();
        for (uint32_t c = 0; c < 4; c++) noc_async_write(e0 + c * 4096, ee.get_noc_addr(h * 4 + c, 0), 4096);
        noc_async_write_barrier();
        ce.pop_front(4);
    }
}
