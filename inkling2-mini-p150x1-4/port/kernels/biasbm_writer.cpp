// SPDX-License-Identifier: Apache-2.0
// bsfp4 S62 BiasBM writer: ink2's biasb_writer.cpp (the core's logical tiles, chunk-skip meta from the reader) with the
// rows scattered into ink2's AttD-M bias layout [1, 1, NKV * 32, slots]: row h (q head h) of bias tile st -> row-tile
// h / NG, slot tile st, row BBM_T * NG + h % NG (two 32-byte writes per row).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16, cb_meta_w = 25;

inline uint32_t rowoff16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }

void kernel_main() {
    constexpr uint32_t ST = get_compile_time_arg_val(0);
    constexpr uint32_t NH = get_compile_time_arg_val(1);
    constexpr uint32_t NG = get_compile_time_arg_val(2);
    constexpr uint32_t T = get_compile_time_arg_val(3);
    constexpr auto o_a = TensorAccessorArgs<4>();
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(0), 2048);
    CircularBuffer cm(cb_meta_w), co(cb_out);
    cm.wait_front(1);
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cm.get_read_ptr());
    const uint32_t nst = meta[0], lst0 = meta[2], nf = meta[3];
    cm.pop_front(1);
    for (uint32_t s = 0; s < nst; s++) {
        const uint32_t li = lst0 + s, st = li < nf ? li : ST - 1;
        co.wait_front(1);
        const uint32_t src = co.get_read_ptr();
        for (uint32_t h = 0; h < NH; h++) {
            const uint32_t sr = rowoff16(h), dr = rowoff16(T * NG + h % NG);
            const uint64_t dst = o.get_noc_addr((h / NG) * ST + st, dr);
            noc_async_write(src + sr, dst, 32);
            noc_async_write(src + sr + 512, dst + 512, 32);
        }
        noc_async_write_barrier();
        co.pop_front(1);
    }
}
