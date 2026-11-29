// SPDX-License-Identifier: Apache-2.0
// ink2 S63 packed KV cache writer: the packed output tile of hnorm_compute.cpp (HN_PACK; packed row 4c + k = part c of
// entry k = (token t_k, head h_k), as hnormm_preader.cpp packs it) -> KV cache [1, NH, SLOTS, 128] at slot s = pos + t_k
// ((pos + t_k) % WIN when WIN > 0, the local ring; pos from the device position tensor, as hnormm_cwriter.cpp):
// row s % 32 of cache tile (h_k, s / 32, c), two 32-byte writes (faces 0/1 and 2/3) per row and tile.
// Runtime args: cache, pos tensor, 4 entries (t << 8 | h, 0xFFFF = empty).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifdef HN_BF8   // ink2 S130: BF8 cache rows (kvrow8.h); cb 6 = 64 B scratch; the host puts each head's tokens on one core
#include "kvrow8.h"
constexpr uint32_t OPG = 1088;
#else
constexpr uint32_t OPG = 2048;
#endif
constexpr uint32_t cb_out = 16, cb_pos = 5;

inline uint32_t rowoff16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }

void kernel_main() {
    constexpr uint32_t ST = get_compile_time_arg_val(0);   // slot tiles (SLOTS / 32)
    constexpr uint32_t WIN = get_compile_time_arg_val(1);
    constexpr auto c_a = TensorAccessorArgs<2>();
    constexpr auto p_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    const auto cache = TensorAccessor(c_a, get_arg_val<uint32_t>(0), OPG);
    const auto pt = TensorAccessor(p_a, get_arg_val<uint32_t>(1), 4);
    CircularBuffer co(cb_out), cp(cb_pos);
    cp.reserve_back(1);
    const uint32_t pp = cp.get_write_ptr();
    noc_async_read(pt.get_noc_addr(0, 0), pp, 32);
    noc_async_read_barrier();
    const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pp);
    co.wait_front(1);
    const uint32_t o0 = co.get_read_ptr();
#ifdef HN_CHAIN   // ink2 S136: M > 4 in BF8: the cores of one head write in chunk order (shared cache tiles)
    volatile tt_l1_ptr uint32_t* csem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(HN_CHAIN));
    if (get_arg_val<uint32_t>(6)) {
        noc_semaphore_wait(csem, 1);
        noc_semaphore_set(csem, 0);
    }
#endif
#ifdef HN_BF8
    CircularBuffer c6(6);
    c6.reserve_back(1);
    const uint32_t scr8 = c6.get_write_ptr();
#endif
    for (uint32_t k = 0; k < 4; k++) {
        const uint32_t e = get_arg_val<uint32_t>(2 + k);
        if (e == 0xFFFFu) continue;
        const uint32_t t = e >> 8, h = e & 0xFF;
        uint32_t s = pos + t;
        if constexpr (WIN > 0) s = s % WIN;
        const uint32_t f0 = rowoff16(s % 32), rt = s / 32;
#ifdef HN_BF8
        (void)f0;
        for (uint32_t c = 0; c < 4; c++) kv_row8(o0, 4 * c + k, cache, (h * ST + rt) * 4 + c, s % 32, scr8);
        continue;
#endif
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t src = o0 + rowoff16(4 * c + k), ti = (h * ST + rt) * 4 + c;
            noc_async_write(src, cache.get_noc_addr(ti, f0), 32);
            noc_async_write(src + 512, cache.get_noc_addr(ti, f0 + 512), 32);
        }
    }
    noc_async_write_barrier();
#ifdef HN_CHAIN
    {
        const uint32_t sx = get_arg_val<uint32_t>(7), sy = get_arg_val<uint32_t>(8);
        if (sx != 0xFFFFu) {
            noc_semaphore_inc(get_noc_addr(sx, sy, get_semaphore(HN_CHAIN)), 1);
            noc_async_atomic_barrier();
        }
    }
#endif
    co.pop_front(1);
}
