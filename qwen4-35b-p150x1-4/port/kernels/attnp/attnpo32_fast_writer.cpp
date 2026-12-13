// SPDX-License-Identifier: Apache-2.0
// attnpo32_fast_writer.cpp: 64-core (4 row-chunks x 2 head-groups x 8 col-tiles) post-SDPA writer for M=32!
// Each core handles R_CHUNK=8 rows (r0 in {0, 8, 16, 24}) x H_CHUNK=8 heads (h0 in {0, 8}) x 1 col-tile j,
// writing strictly disjoint 256-B aligned slices (f_off0, f_off1) into out [1, 32, NH*256] (L1 / wod.amc).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16, cb_build = 2;

constexpr uint32_t rowoff(uint32_t r, uint32_t c) { return (r >> 4) * 1024 + c * 512 + (r & 15) * 32; }

void kernel_main() {
    constexpr uint32_t R_CHUNK = get_compile_time_arg_val(0);  // 8
    constexpr uint32_t H_CHUNK = get_compile_time_arg_val(1);  // 8 (or NH)
    constexpr auto o_a = TensorAccessorArgs<2>();
    const uint32_t j      = get_arg_val<uint32_t>(0);
    const uint32_t r0     = get_arg_val<uint32_t>(1);  // 0, 8, 16, or 24
    const uint32_t h0     = get_arg_val<uint32_t>(2);  // 0 or 8
    const uint32_t o_addr = get_arg_val<uint32_t>(3);

    constexpr uint32_t tb = 2048;
    constexpr uint32_t RB = R_CHUNK * 32;  // 256 B per face
    const uint32_t f_off0 = (r0 >> 4) * 1024 + (r0 & 15) * 32;  // 0, 256, 1024, or 1280
    const uint32_t f_off1 = f_off0 + 512;

    const auto o = TensorAccessor(o_a, o_addr, tb);
    CircularBuffer co(cb_out), cb(cb_build);
    cb.reserve_back(H_CHUNK);
    const uint32_t b0 = cb.get_write_ptr();

    for (uint32_t r = 0; r < R_CHUNK; r++) {
        co.wait_front(1);
        const uint32_t src = co.get_read_ptr();
        const uint32_t doff0 = r * 32;
        const uint32_t doff1 = 512 + r * 32;
        for (uint32_t hi = 0; hi < H_CHUNK; hi++) {
            const uint32_t h = h0 + hi;
            noc_async_read(get_noc_addr(src + rowoff(h, 0)), b0 + hi * tb + doff0, 32);
            noc_async_read(get_noc_addr(src + rowoff(h, 1)), b0 + hi * tb + doff1, 32);
        }
        noc_async_read_barrier();
        co.pop_front(1);
    }

    for (uint32_t hi = 0; hi < H_CHUNK; hi++) {
        const uint32_t h = h0 + hi;
        const uint64_t dst = o.get_noc_addr(8 * h + j, 0);
        noc_async_write(b0 + hi * tb,       dst + f_off0, RB);
        noc_async_write(b0 + hi * tb + 512, dst + f_off1, RB);
    }
    noc_async_write_barrier();
}
