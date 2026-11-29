// SPDX-License-Identifier: Apache-2.0
// ink2 S51 (verify, local ring commit): copy the c accepted k / v rows of a pass from the padding slots
// PB + i (i < c, in the sink tile of the [1, NKV, LL, 128] ring cache) into their ring slots (p0 + i) % WIN.
// c and p0 come from device int32 pages (trace-safe). One job = one kv head; reader RISC: K, writer RISC: V.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

#ifdef KVC_BF8   // ink2 S136: BF8 caches (1088-byte tiles): rows by kvrow8.h (one core per head, rows in order: no race)
#include "kvrow8.h"
#endif

void kernel_main() {
    constexpr uint32_t CB = get_compile_time_arg_val(0);
    constexpr uint32_t PB = get_compile_time_arg_val(1);    // first padding slot (1025)
    constexpr uint32_t WIN = get_compile_time_arg_val(2);
    constexpr uint32_t ST = get_compile_time_arg_val(3);    // slot tiles of the cache
    constexpr auto c_a = TensorAccessorArgs<4>();
    constexpr auto i_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    const uint32_t h = get_arg_val<uint32_t>(0), cache = get_arg_val<uint32_t>(1);
    const uint32_t ca = get_arg_val<uint32_t>(2), cb_ = get_arg_val<uint32_t>(3), pa = get_arg_val<uint32_t>(4), pb = get_arg_val<uint32_t>(5);
#ifdef KVC_BF8
    constexpr uint32_t tb = 1088;
#else
    constexpr uint32_t tb = 2048;
#endif
    const uint32_t buf = CircularBuffer(CB).get_write_ptr();
    const auto cc = TensorAccessor(c_a, cache, tb);
    {
        const auto cv = TensorAccessor(i_a, ca, cb_);
        const auto pv = TensorAccessor(i_a, pa, pb);
        noc_async_read(cv.get_noc_addr(0, 0), buf + 4 * tb, cb_);
        noc_async_read(pv.get_noc_addr(0, 0), buf + 4 * tb + 64, pb);
    }
    constexpr uint32_t pt = PB / 32;
    for (uint32_t t = 0; t < 4; t++) noc_async_read(cc.get_noc_addr((h * ST + pt) * 4 + t, 0), buf + t * tb, tb);
    noc_async_read_barrier();
    const uint32_t c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + 4 * tb)[0];
    const uint32_t p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf + 4 * tb + 64)[0];
    for (uint32_t i = 0; i < c; i++) {
        const uint32_t r = (PB + i) & 31, s = (p0 + i) % WIN, rs = s & 31;
#ifdef KVC_BF8
        for (uint32_t t = 0; t < 4; t++) kv_row8(buf + t * tb, r, cc, (h * ST + (s >> 5)) * 4 + t, rs, buf + 4 * tb + 128);
        continue;
#endif
        const uint32_t so = ((r >> 4) * 2) * 512 + (r & 15) * 32, dof = ((rs >> 4) * 2) * 512 + (rs & 15) * 32;
        for (uint32_t t = 0; t < 4; t++) {
            const uint32_t pg = (h * ST + (s >> 5)) * 4 + t;
            noc_async_write(buf + t * tb + so, cc.get_noc_addr(pg, dof), 32);
            noc_async_write(buf + t * tb + so + 512, cc.get_noc_addr(pg, dof + 512), 32);
        }
    }
    noc_async_write_barrier();
}
