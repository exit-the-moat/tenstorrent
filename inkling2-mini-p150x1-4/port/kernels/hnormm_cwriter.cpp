// SPDX-License-Identifier: Apache-2.0
// bsfp4 S57 HNormM cache writer (hnorm_cwriter.cpp for M tokens): output row q of this core's job = (token t, head h)
// (runtime args 2 .. 33: t << 8 | h, 0xFFFF = not this core's row) goes into the KV cache [1, NH, SLOTS, NT * 32] at
// slot s = pos + t (WIN > 0: (pos + t) % WIN, the local ring; pos read from the device position tensor as the decode
// writer does): row s % 32 of cache tile (h, s / 32, c), two 32-byte writes per row and tile.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifdef HN_BF8   // ink2 S130: BF8 cache rows (kvrow8.h); cb 6 = 64 B scratch. One core per job (the host forces split 1):
#include "kvrow8.h"   // rows of one cache tile share its exponent section, so one writer owns the tile.
constexpr uint32_t OPG = 1088;
#else
constexpr uint32_t OPG = 2048;
#endif
constexpr uint32_t cb_out = 16, cb_pos = 5;

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t ST = get_compile_time_arg_val(1);   // slot tiles (SLOTS / 32)
    constexpr uint32_t WIN = get_compile_time_arg_val(2);
    constexpr auto c_a = TensorAccessorArgs<3>();
    constexpr auto p_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    const auto cache = TensorAccessor(c_a, get_arg_val<uint32_t>(0), OPG == 1088 ? 1088 : 2048);
    const auto pt = TensorAccessor(p_a, get_arg_val<uint32_t>(1), 4);
    CircularBuffer co(cb_out), cp(cb_pos);
    cp.reserve_back(1);
    const uint32_t pp = cp.get_write_ptr();
    noc_async_read(pt.get_noc_addr(0, 0), pp, 32);
    noc_async_read_barrier();
    const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pp);
    co.wait_front(NT);
    const uint32_t o0 = co.get_read_ptr();
#ifdef HN_BF8
    CircularBuffer c6(6);
    c6.reserve_back(1);
    const uint32_t scr8 = c6.get_write_ptr();
#endif
    for (uint32_t q = 0; q < 32; q++) {
        const uint32_t e = get_arg_val<uint32_t>(2 + q);
        if (e == 0xFFFFu) continue;
        const uint32_t t = e >> 8, h = e & 0xFF;
        uint32_t s = pos + t;
        if constexpr (WIN > 0) s = s % WIN;
        const uint32_t r = s % 32, rt = s / 32;
        const uint32_t f0 = r < 16 ? r * 32 : 1024 + (r - 16) * 32;
        const uint32_t s0 = q < 16 ? q * 32 : 1024 + (q - 16) * 32;   // row q of the output tile
#ifdef HN_BF8
        (void)f0; (void)s0;
        for (uint32_t c = 0; c < NT; c++) kv_row8(o0 + c * OPG, q, cache, (h * ST + rt) * NT + c, r, scr8);
#else
        for (uint32_t c = 0; c < NT; c++) {
            const uint32_t ti = (h * ST + rt) * NT + c;
            noc_async_write(o0 + c * 2048 + s0, cache.get_noc_addr(ti, f0), 32);
            noc_async_write(o0 + c * 2048 + s0 + 512, cache.get_noc_addr(ti, f0 + 512), 32);
        }
#endif
    }
    noc_async_write_barrier();
    co.pop_front(NT);
}
