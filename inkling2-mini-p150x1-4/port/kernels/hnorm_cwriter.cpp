// SPDX-License-Identifier: Apache-2.0
// ink2: per-head norm, cache writer: the NT output tiles (rows = the NHh heads of one token) go straight into the KV
// cache [1, NHh, SLOTS, NT * 32] at slot pos (read from the device position tensor): row h of output tile c -> row
// pos % 32 of cache tile (h, pos / 32, c), two 32-byte writes per row (cols 0-15 and 16-31). Replaces the L1 shard +
// paged_update_cache.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16, cb_pos = 5;
#ifdef HN_BF8   // ink2 S129: BF8 cache rows (kvrow8.h); cb 6 = 64 B scratch
#include "kvrow8.h"
constexpr uint32_t CPG = 1088, OPG = 1088;
#else
constexpr uint32_t CPG = 2048, OPG = 2048;
#endif

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t NHH = get_compile_time_arg_val(1);
    constexpr uint32_t ST = get_compile_time_arg_val(2);        // slot tiles (SLOTS / 32)
    constexpr auto c_a = TensorAccessorArgs<3>();
    constexpr auto p_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    const auto cache = TensorAccessor(c_a, get_arg_val<uint32_t>(0), CPG);
    const auto pt = TensorAccessor(p_a, get_arg_val<uint32_t>(1), 4);
    CircularBuffer co(cb_out), cp(cb_pos);
    cp.reserve_back(1);
    const uint32_t pp = cp.get_write_ptr();
    noc_async_read(pt.get_noc_addr(0, 0), pp, 32);
    noc_async_read_barrier();
    const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pp);
    const uint32_t r = pos % 32, rt = pos / 32;
    const uint32_t f0 = r < 16 ? r * 32 : 1024 + (r - 16) * 32;    // face 0 / 2 row offset in the cache tile
    co.wait_front(NT);
    const uint32_t o0 = co.get_read_ptr();
#ifdef HN_BF8
    CircularBuffer c6(6);
    c6.reserve_back(1);
    const uint32_t scr8 = c6.get_write_ptr();
    for (uint32_t h = 0; h < NHH; h++)
        for (uint32_t c = 0; c < NT; c++) kv_row8(o0 + c * OPG, h, cache, (h * ST + rt) * NT + c, r, scr8);
#else
    for (uint32_t h = 0; h < NHH; h++) {
        const uint32_t s0 = h < 16 ? h * 32 : 1024 + (h - 16) * 32;  // row h of the output tile
        for (uint32_t c = 0; c < NT; c++) {
            const uint32_t t = (h * ST + rt) * NT + c;
            noc_async_write(o0 + c * 2048 + s0, cache.get_noc_addr(t, f0), 32);
            noc_async_write(o0 + c * 2048 + s0 + 512, cache.get_noc_addr(t, f0 + 512), 32);
        }
    }
#endif
    noc_async_write_barrier();
    co.pop_front(NT);
}
