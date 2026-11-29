// SPDX-License-Identifier: Apache-2.0
// ink2: fused k (or v) step, writer: (1) the normed head rows (bf16, heads-as-rows tiles) into the KV cache at slot pos
// (as hnorm_cwriter); (2) the conv history shift in the flat layout (flat tile t = h*NT + c, row 0): h3 <- h2, h2 <- h1
// (re-read from DRAM after the compute is done, so the reader's reads are over) and h1 <- x (fp32 rows of cb 11).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_xf = 11, cb_out = 16, cb_pos = 15, cb_scr = 17;
#ifdef KVNC_BF8   // ink2 S129: BF8 cache rows (kvrow8.h); needs KVNC_PACK; cb 19 = 64 B scratch
#include "kvrow8.h"
constexpr uint32_t CPG = 1088;
#else
constexpr uint32_t CPG = 2048;
#endif

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t NHH = get_compile_time_arg_val(1);
    constexpr uint32_t ST = get_compile_time_arg_val(2);
    constexpr auto c_a = TensorAccessorArgs<3>();
    constexpr auto p_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto h_a = TensorAccessorArgs<p_a.next_compile_time_args_offset()>();
    const auto cache = TensorAccessor(c_a, get_arg_val<uint32_t>(0), CPG);
    const auto pt = TensorAccessor(p_a, get_arg_val<uint32_t>(1), 4);
    const auto h1 = TensorAccessor(h_a, get_arg_val<uint32_t>(2), 4096);
    const auto h2 = TensorAccessor(h_a, get_arg_val<uint32_t>(3), 4096);
    const auto h3 = TensorAccessor(h_a, get_arg_val<uint32_t>(4), 4096);
    const uint32_t hb = get_arg_val<uint32_t>(5), he = get_arg_val<uint32_t>(6);
    CircularBuffer co(cb_out), cp(cb_pos), cx(cb_xf), cs(cb_scr);
    cp.reserve_back(1);
    cs.reserve_back(1);
    const uint32_t pp = cp.get_write_ptr(), sp = cs.get_write_ptr();
    noc_async_read(pt.get_noc_addr(0, 0), pp, 32);
    noc_async_read_barrier();
    const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pp);
    const uint32_t r = pos % 32, rt = pos / 32;
    const uint32_t f0 = r < 16 ? r * 32 : 1024 + (r - 16) * 32;
#ifdef KVNC_PACK
    constexpr uint32_t NW = 1;
#else
    constexpr uint32_t NW = NT;
#endif
#ifdef KVNC_PACK
    {   // history shift from the reader's packed rows (fp32 row 4c of cb 1 = h1, cb 2 = h2), early
        CircularBuffer c1(1), c2(2);
        c1.wait_front(1);
        c2.wait_front(1);
        const uint32_t a1 = c1.get_read_ptr(), a2 = c2.get_read_ptr();
        for (uint32_t c = 0; c < NT; c++) {
            const uint32_t t = hb * NT + c, rr = 4 * c < 16 ? 4 * c * 64 : 2048 + (4 * c - 16) * 64;
            noc_async_write(a2 + rr, h3.get_noc_addr(t, 0), 64);
            noc_async_write(a2 + rr + 1024, h3.get_noc_addr(t, 1024), 64);
            noc_async_write(a1 + rr, h2.get_noc_addr(t, 0), 64);
            noc_async_write(a1 + rr + 1024, h2.get_noc_addr(t, 1024), 64);
        }
    }
#endif
    co.wait_front(NW);
    const uint32_t o0 = co.get_read_ptr();
#ifdef KVNC_PACK
#ifdef KVNC_BF8
    {
        CircularBuffer c19(19);
        c19.reserve_back(1);
        const uint32_t scr8 = c19.get_write_ptr();
        for (uint32_t c = 0; c < NT; c++) kv_row8(o0, 4 * c, cache, (hb * ST + rt) * NT + c, r, scr8);
    }
#else
    for (uint32_t c = 0; c < NT; c++) {   // packed row c -> cache tile c of head hb, row pos
        const uint32_t s0 = 4 * c < 16 ? 4 * c * 32 : 1024 + (4 * c - 16) * 32, t = (hb * ST + rt) * NT + c;
        noc_async_write(o0 + s0, cache.get_noc_addr(t, f0), 32);
        noc_async_write(o0 + s0 + 512, cache.get_noc_addr(t, f0 + 512), 32);
    }
#endif
#else
    for (uint32_t h = hb; h < he; h++) {
        const uint32_t s0 = h < 16 ? h * 32 : 1024 + (h - 16) * 32;
        for (uint32_t c = 0; c < NT; c++) {
            const uint32_t t = (h * ST + rt) * NT + c;
            noc_async_write(o0 + c * 2048 + s0, cache.get_noc_addr(t, f0), 32);
            noc_async_write(o0 + c * 2048 + s0 + 512, cache.get_noc_addr(t, f0 + 512), 32);
        }
    }
#endif
#ifdef KVNC_SIG
    {   // S35: the cache rows are what the consumer (AttD) reads: signal as soon as they have landed
        noc_async_write_barrier();
        const uint32_t ssem = get_arg_val<uint32_t>(7), sn = get_arg_val<uint32_t>(8);
        for (uint32_t c = 0; c < sn; c++) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(9 + 2 * c), get_arg_val<uint32_t>(10 + 2 * c), get_semaphore(ssem)), 1);
        }
        noc_async_atomic_barrier();
    }
#endif
#ifdef KVNC_PACK
    cx.wait_front(NW);
    {
        const uint32_t x0 = cx.get_read_ptr();
        for (uint32_t c = 0; c < NT; c++) {
            const uint32_t t = hb * NT + c, xr = 4 * c < 16 ? 4 * c * 64 : 2048 + (4 * c - 16) * 64;   // packed x row c
            noc_async_write(x0 + xr, h1.get_noc_addr(t, 0), 64);
            noc_async_write(x0 + xr + 1024, h1.get_noc_addr(t, 1024), 64);
        }
    }
    noc_async_write_barrier();
    co.pop_front(NW);
    cx.pop_front(NW);
    (void)sp;
    return;
#endif
    // history shift (the compute has consumed every input: the reader's reads of h1 / h2 are done)
    for (uint32_t t = hb * NT; t < he * NT; t++) {
        noc_async_read(h2.get_noc_addr(t, 0), sp + t * 256, 64);
        noc_async_read(h2.get_noc_addr(t, 1024), sp + t * 256 + 64, 64);
        noc_async_read(h1.get_noc_addr(t, 0), sp + t * 256 + 128, 64);
        noc_async_read(h1.get_noc_addr(t, 1024), sp + t * 256 + 192, 64);
    }
    cx.wait_front(NW);
    const uint32_t x0 = cx.get_read_ptr();
    noc_async_read_barrier();
    for (uint32_t h = hb; h < he; h++) {
        const uint32_t rf = h < 16 ? h * 64 : 2048 + (h - 16) * 64;
        for (uint32_t c = 0; c < NT; c++) {
            const uint32_t t = h * NT + c, s = sp + t * 256;
            noc_async_write(s, h3.get_noc_addr(t, 0), 64);
            noc_async_write(s + 64, h3.get_noc_addr(t, 1024), 64);
            noc_async_write(s + 128, h2.get_noc_addr(t, 0), 64);
            noc_async_write(s + 192, h2.get_noc_addr(t, 1024), 64);
#ifdef KVNC_PACK
            const uint32_t xr = 4 * c < 16 ? 4 * c * 64 : 2048 + (4 * c - 16) * 64;   // packed x row c
            noc_async_write(x0 + xr, h1.get_noc_addr(t, 0), 64);
            noc_async_write(x0 + xr + 1024, h1.get_noc_addr(t, 1024), 64);
            (void)rf;
#else
            noc_async_write(x0 + c * 4096 + rf, h1.get_noc_addr(t, 0), 64);
            noc_async_write(x0 + c * 4096 + rf + 1024, h1.get_noc_addr(t, 1024), 64);
#endif
        }
    }
    noc_async_write_barrier();
    co.pop_front(NW);
    cx.pop_front(NW);
}
