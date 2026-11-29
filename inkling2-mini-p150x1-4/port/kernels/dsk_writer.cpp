// SPDX-License-Identifier: Apache-2.0
// ink2 dsk writer: sends row 0 of this core's fp32 partials of every tile owned by another group core q (owner of
// nl = nl % C) into q's cb_recv slot (me * NOWN + o) (2 x 64 B: face 0 and face 1 row 0), then bumps q's semaphore 0;
// waits for C - 1 bumps on its own (if it owns tiles), hands cb_recv to the compute, and writes the owned bf16 tiles to
// out tile nl_base + nl.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_part = 2, cb_recv = 3, cb_out = 16;

void kernel_main() {
    constexpr uint32_t NTB = get_compile_time_arg_val(0);
    constexpr uint32_t C = get_compile_time_arg_val(1);
    constexpr uint32_t NOWN = get_compile_time_arg_val(2);
    constexpr auto o_a = TensorAccessorArgs<3>();
    const auto oo = TensorAccessor(o_a, get_arg_val<uint32_t>(0), 2048);
    const uint32_t nl_base = get_arg_val<uint32_t>(1), me = get_arg_val<uint32_t>(2);
    // runtime 3.. : C (x, y) NOC pairs of the group
    CircularBuffer cp(cb_part), cr(cb_recv), co(cb_out);
    const uint32_t recv_base = cr.get_write_ptr();   // same address on every core (fresh program)
    const uint32_t sem = get_semaphore(0);
    cp.wait_front(NTB);
    const uint32_t pb = cp.get_read_ptr();
    for (uint32_t q = 0; q < C; q++) {
        if (q == me || q >= NTB) {
            continue;
        }
        const uint32_t qx = get_arg_val<uint32_t>(3 + 2 * q), qy = get_arg_val<uint32_t>(4 + 2 * q);
        uint32_t o = 0;
        for (uint32_t nl = q; nl < NTB; nl += C, o++) {
            const uint32_t dst = recv_base + (me * NOWN + o) * 4096;
            noc_async_write(pb + nl * 4096, get_noc_addr(qx, qy, dst), 64);
            noc_async_write(pb + nl * 4096 + 1024, get_noc_addr(qx, qy, dst + 1024), 64);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(qx, qy, sem), 1);
    }
    if (me >= NTB) {
        noc_async_atomic_barrier();
        return;
    }
    cr.reserve_back(C * NOWN);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), C - 1);
    cr.push_back(C * NOWN);
    for (uint32_t nl = me; nl < NTB; nl += C) {
        co.wait_front(1);
        noc_async_write(co.get_read_ptr(), oo.get_noc_addr(nl_base + nl), 2048);
        noc_async_write_barrier();
        co.pop_front(1);
    }
    noc_async_atomic_barrier();
}
