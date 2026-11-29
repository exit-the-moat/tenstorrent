// SPDX-License-Identifier: Apache-2.0
// bsfp4 S61 SGateM reader: the attention output gate + head flatten for the M tokens of a verify pass. o = ink2's AttD-M
// output [1, 1, NKV * 32, 128] bf16 (kv group g = row-tile g, row m * NG + j = token m, q head h = g * NG + j); g = the
// M-row gate logits [1, 1, M, NH * 128] bf16. Output tile j (head h = j / HT, part c = j % HT) gets in row t the row
// t * NG + h % NG of o tile (h / NG) * HT + c, and the gate tile j rows 0..M-1 as they are; the slots' other rows stay
// zero. The compute (sgate_compute.cpp) is elementwise, so row t is bitwise the one-token sgate of token t.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_o = 0, cb_g = 1, cb_stg = 2;

inline uint32_t rowoff16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }   // bf16 row r, face 0 / 2

void kernel_main() {
    constexpr uint32_t HT = get_compile_time_arg_val(0);
    constexpr uint32_t M = get_compile_time_arg_val(1);
    constexpr uint32_t NG = get_compile_time_arg_val(2);
    constexpr auto o_a = TensorAccessorArgs<3>();
    constexpr auto g_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const uint32_t j0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(2), 2048);
    const auto g = TensorAccessor(g_a, get_arg_val<uint32_t>(3), 2048);
    const uint32_t gp0 = get_arg_val<uint32_t>(4);
    CircularBuffer co(cb_o), cg(cb_g), cs(cb_stg);
    cs.reserve_back(1);
    const uint32_t stg = cs.get_write_ptr();   // one whole o tile (2 KB)
    {
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t q = 0; q < 2 * 2048; q += 512) {
            noc_async_read(zeros, co.get_write_ptr() + q, 512);
            noc_async_read(zeros, cg.get_write_ptr() + q, 512);
        }
        noc_async_read_barrier();
    }
    const uint32_t grb = get_arg_val<uint32_t>(5);   // S89: first gate row (stream row base)
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t j = j0 + k, h = j / HT, c = j % HT, gg = h / NG, jj = h % NG;
        co.reserve_back(1);
        cg.reserve_back(1);
        noc_async_read(o.get_noc_addr(gg * HT + c, 0), stg, 2048);
        for (uint32_t hh = 0; hh < 2; hh++) {   // gate rows grb .. grb+M-1 -> rows 0..M-1 (S89: rows may cross 16)
            for (uint32_t r = 0; r < M;) {
                const uint32_t sr = grb + r, seg = (M - r) < (16 - (sr & 15)) ? (M - r) : (16 - (sr & 15));
                noc_async_read(g.get_noc_addr(gp0 + j, (sr >> 4) * 1024 + hh * 512 + (sr & 15) * 32), cg.get_write_ptr() + rowoff16(r) + hh * 512, seg * 32);
                r += seg;
            }
        }
        noc_async_read_barrier();
        for (uint32_t t = 0; t < M; t++) {
            const uint32_t s = rowoff16(t * NG + jj), d = rowoff16(t);
            noc_async_read(get_noc_addr(stg + s), co.get_write_ptr() + d, 32);
            noc_async_read(get_noc_addr(stg + s + 512), co.get_write_ptr() + d + 512, 32);
        }
        noc_async_read_barrier();
        co.push_back(1);
        cg.push_back(1);
    }
}
