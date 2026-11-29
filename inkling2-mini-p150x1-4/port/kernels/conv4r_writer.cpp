// SPDX-License-Identifier: Apache-2.0
// ink2: conv4r writer = conv4_writer + the megakernel signal after the writes.
// ink2: fused 4-tap causal short conv, writer: the output tile (fp32, whole tile; rows 1..31 are zero), and the
// history shift on row 0 only: h3 <- h2, h2 <- h1, h1 <- x (fp32). It reads h1 / h2 row 0 itself, after the compute
// has consumed this tile (so the reader's reads of the same rows are done), before overwriting them.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16, cb_xf = 17, cb_scr = 18;

void kernel_main() {
    constexpr uint32_t OTB = get_compile_time_arg_val(0);  // output tile bytes (4096 fp32 / 2048 bf16)
    constexpr auto o_a = TensorAccessorArgs<1>();
    constexpr auto h1_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto h2_a = TensorAccessorArgs<h1_a.next_compile_time_args_offset()>();
    constexpr auto h3_a = TensorAccessorArgs<h2_a.next_compile_time_args_offset()>();
    const uint32_t i0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(2), OTB);
    const auto h1 = TensorAccessor(h1_a, get_arg_val<uint32_t>(3), 4096);
    const auto h2 = TensorAccessor(h2_a, get_arg_val<uint32_t>(4), 4096);
    const auto h3 = TensorAccessor(h3_a, get_arg_val<uint32_t>(5), 4096);
    CircularBuffer co(cb_out), cx(cb_xf), cs(cb_scr);
    // ink2 v2: wait for all n tiles (so the reader's reads of h1 / h2 are done), shift reads in one burst, then writes
    cs.reserve_back(1);
    const uint32_t s = cs.get_write_ptr();
    co.wait_front(n);
    cx.wait_front(n);
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t t = i0 + k, sp = s + k * 256;
        noc_async_read(h2.get_noc_addr(t, 0), sp, 64);
        noc_async_read(h2.get_noc_addr(t, 1024), sp + 64, 64);
        noc_async_read(h1.get_noc_addr(t, 0), sp + 128, 64);
        noc_async_read(h1.get_noc_addr(t, 1024), sp + 192, 64);
    }
    noc_async_read_barrier();
    const uint32_t xp = cx.get_read_ptr(), op = co.get_read_ptr();
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t t = i0 + k, sp = s + k * 256;
        noc_async_write(sp, h3.get_noc_addr(t, 0), 64);
        noc_async_write(sp + 64, h3.get_noc_addr(t, 1024), 64);
        noc_async_write(sp + 128, h2.get_noc_addr(t, 0), 64);
        noc_async_write(sp + 192, h2.get_noc_addr(t, 1024), 64);
        noc_async_write(xp + k * 4096, h1.get_noc_addr(t, 0), 64);
        noc_async_write(xp + k * 4096 + 1024, h1.get_noc_addr(t, 1024), 64);
        noc_async_write(op + k * OTB, o.get_noc_addr(t, 0), OTB);
    }
    noc_async_write_barrier();
    co.pop_front(n);
    cx.pop_front(n);
    // megakernel flag (args 6 = semaphore id, 7 = consumer count, then x/y pairs): bump it on each consumer core
    const uint32_t ssem = get_arg_val<uint32_t>(6), ncons = get_arg_val<uint32_t>(7);
    for (uint32_t c = 0; c < ncons; c++) {
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(8 + 2 * c), get_arg_val<uint32_t>(9 + 2 * c), get_semaphore(ssem)), 1);
    }
    noc_async_atomic_barrier();
}
