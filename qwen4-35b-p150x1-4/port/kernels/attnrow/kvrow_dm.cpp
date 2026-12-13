// SPDX-License-Identifier: Apache-2.0
// attn lane: decode KV row write into the ROW_MAJOR [V | K] cache, position from the device metadata row.
// Reads the k and v TILE rows directly (no concat / to_layout on the device): src k [1,NKV,1,HD] TILE, v the same
// shape; dst cache [slots,1,T,512] ROW_MAJOR; meta uint32 [1,1,1,32] ROW_MAJOR.
// Compile args: NKV, T (cache rows per slot), SLOT (first cache slot = session*NKV), MW (meta word = row p), NT (HD/32
// tiles per row), then the tensor accessors. Runtime args: k, v, dst, meta.
// One core. The valid row of a TILE tensor ([1,NKV,1,HD], one row) sits in the tile's top face row 0: 16 elements
// (32 B) at byte 0 and the next 16 at +512. Each 32-B chunk is read into its own 64-B-aligned L1 slot (a read into a
// 32-B offset drops the data, measured), then written 32 B at a time into the cache row (v at bytes c*64 / +32, k at
// 512 + c*64 / +32). Bit-identical to the 32-row window slab write (only row p changes; every other row already holds
// its value).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t NKV = get_compile_time_arg_val(0);
    constexpr uint32_t T = get_compile_time_arg_val(1);
    constexpr uint32_t SLOT = get_compile_time_arg_val(2);
    constexpr uint32_t MW = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);
    constexpr auto ka = TensorAccessorArgs<5>();
    constexpr auto va = TensorAccessorArgs<ka.next_compile_time_args_offset()>();
    constexpr auto da = TensorAccessorArgs<va.next_compile_time_args_offset()>();
    constexpr auto pa = TensorAccessorArgs<da.next_compile_time_args_offset()>();

    const auto kt = TensorAccessor(ka, get_arg_val<uint32_t>(0), 2048);
    const auto vt = TensorAccessor(va, get_arg_val<uint32_t>(1), 2048);
    const auto dst = TensorAccessor(da, get_arg_val<uint32_t>(2), 1024);
    const auto prm = TensorAccessor(pa, get_arg_val<uint32_t>(3), 128);

    CircularBuffer cr(0), cm(1);
    cm.reserve_back(1);
    cr.reserve_back(NKV);
    const uint32_t lm = cm.get_write_ptr();
    noc_async_read(prm.get_noc_addr(0, 0), lm, 128);
    noc_async_read_barrier();
    const uint32_t p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lm)[MW];

    const uint32_t l1 = cr.get_write_ptr();
    for (uint32_t h = 0; h < NKV; h++) {
        const uint32_t base = l1 + h * 2048;
        for (uint32_t c = 0; c < NT; c++) {
            const uint32_t ti = h * NT + c;
            const uint32_t s = base + c * 256;
            noc_async_read(vt.get_noc_addr(ti, 0), s, 32);
            noc_async_read(vt.get_noc_addr(ti, 512), s + 64, 32);
            noc_async_read(kt.get_noc_addr(ti, 0), s + 128, 32);
            noc_async_read(kt.get_noc_addr(ti, 512), s + 192, 32);
        }
    }
    noc_async_read_barrier();
    for (uint32_t h = 0; h < NKV; h++) {
        const uint64_t d0 = dst.get_noc_addr((SLOT + h) * T + p, 0);
        const uint32_t base = l1 + h * 2048;
        for (uint32_t c = 0; c < NT; c++) {
            const uint32_t s = base + c * 256;
            noc_async_write(s, d0 + c * 64, 32);
            noc_async_write(s + 64, d0 + c * 64 + 32, 32);
            noc_async_write(s + 128, d0 + 512 + c * 64, 32);
            noc_async_write(s + 192, d0 + 512 + c * 64 + 32, 32);
        }
    }
    noc_async_write_barrier();
    cr.push_back(NKV);
}
