// SPDX-License-Identifier: Apache-2.0
// ink2 S114 BiasPF reader: per job (head h, query tile qt) the R tile = rows of raug [1, M, NH, 32] (token qt*32 + i,
// head h: [r (16) | sink | 1 | 0...]) gathered into one bf16 tile (row i); once per core the reversed-distance table
// Prev [1, 1, 32, XT*32] (XT tiles, see ink_biaspf.py). The token tiles are read whole (64-B aligned DRAM reads) into a
// staging CB, then the head row is copied locally. Runtime args: raug, prev, njobs, jobs (h << 8 | qt).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_r = 0, cb_p = 1, cb_stg = 2;

inline uint32_t row16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }

void kernel_main() {
    constexpr uint32_t XT = get_compile_time_arg_val(0);
    constexpr auto a_a = TensorAccessorArgs<1>();
    constexpr auto p_a = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    const auto ra = TensorAccessor(a_a, get_arg_val<uint32_t>(0), 2048);
    const auto pv = TensorAccessor(p_a, get_arg_val<uint32_t>(1), 2048);
    const uint32_t nj = get_arg_val<uint32_t>(2);
    CircularBuffer cr(cb_r), cp(cb_p), cs(cb_stg);
    cp.reserve_back(XT);
    for (uint32_t x = 0; x < XT; x++) noc_async_read(pv.get_noc_addr(x, 0), cp.get_write_ptr() + x * 2048, 2048);
    cs.reserve_back(1);
    const uint32_t stg = cs.get_write_ptr();   // 32 token tiles
    noc_async_read_barrier();
    cp.push_back(XT);
    uint32_t cur_qt = 0xFFFFFFFFu;
    for (uint32_t ji = 0; ji < nj; ji++) {
        const uint32_t jb = get_arg_val<uint32_t>(3 + ji), h = jb >> 8, qt = jb & 0xFF;
        if (qt != cur_qt) {   // jobs are sorted by qt: the 32 token tiles of this query tile
            for (uint32_t i = 0; i < 32; i++) noc_async_read(ra.get_noc_addr(qt * 32 + i, 0), stg + i * 2048, 2048);
            noc_async_read_barrier();
            cur_qt = qt;
        }
        cr.reserve_back(1);
        const uint32_t d0 = cr.get_write_ptr();
        for (uint32_t i = 0; i < 32; i++) {   // token i's row h -> row i
            noc_async_read(get_noc_addr(stg + i * 2048 + row16(h)), d0 + row16(i), 32);
            noc_async_read(get_noc_addr(stg + i * 2048 + row16(h) + 512), d0 + row16(i) + 512, 32);
        }
        noc_async_read_barrier();
        cr.push_back(1);
    }
}
