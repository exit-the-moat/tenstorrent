// SPDX-License-Identifier: Apache-2.0
// ink2 dsr compute-core data movement. ROLE 0: activation row 0 (cb 0), ones row (cb 3), zero the packed tiles (cb 4),
// then the weight-row handshake with the reader core: per K row kk, reserve the CB slot, tell the reader it is free
// (its semaphore 1 + c_local), wait for the reader's "filled" bump (own semaphore 5), push. ROLE 1: the group reduction
// and the output writes (as dsk2): row 0 of each partial into row `me` of its owner's packed tile, owner waits C.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KS = get_compile_time_arg_val(1);
    constexpr uint32_t NTB = get_compile_time_arg_val(2);
    constexpr uint32_t C = get_compile_time_arg_val(3);
    constexpr uint32_t NOWN = get_compile_time_arg_val(4);
    constexpr auto x_a = TensorAccessorArgs<5>();
    constexpr auto o_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto n_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const uint32_t k0 = get_arg_val<uint32_t>(3), nl_base = get_arg_val<uint32_t>(4), me = get_arg_val<uint32_t>(5);
    const uint32_t rx = get_arg_val<uint32_t>(6), ry = get_arg_val<uint32_t>(7), cl = get_arg_val<uint32_t>(8);
    // runtime 9..: C (x, y) NOC pairs of the group's compute cores
    if constexpr (ROLE == 0) {
        const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
        const auto ones = TensorAccessor(n_a, get_arg_val<uint32_t>(2), 2048);
        CircularBuffer cx(0), cn(3), cpk(4), cw(1);
        cx.reserve_back(KS);
        const uint32_t xb = cx.get_write_ptr();
        for (uint32_t k = 0; k < KS; k++) {
            noc_async_read(xx.get_noc_addr(k0 + k, 0), xb + k * 2048, 32);
            noc_async_read(xx.get_noc_addr(k0 + k, 512), xb + k * 2048 + 512, 32);
        }
        cn.reserve_back(1);
        noc_async_read(ones.get_noc_addr(0), cn.get_write_ptr(), 2048);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        const uint32_t pk = cpk.get_write_ptr();
        for (uint32_t o = 0; o < NOWN * 4096; o += 512) {
            noc_async_read(zeros, pk + o, 512);
        }
        noc_async_read_barrier();
        cx.push_back(KS);
        cn.push_back(1);
        noc_inline_dw_write(get_noc_addr(rx, ry, get_semaphore(6 + cl)), cw.get_write_ptr());   // mailbox for the reader
        const uint64_t rsem = get_noc_addr(rx, ry, get_semaphore(1 + cl));
        volatile tt_l1_ptr uint32_t* filled = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
        for (uint32_t kk = 0; kk < KS; kk++) {
            cw.reserve_back(NTB);
            noc_semaphore_inc(rsem, 1);
            noc_semaphore_wait_min(filled, kk + 1);
            cw.push_back(NTB);
        }
        noc_async_atomic_barrier();
        return;
    }
    CircularBuffer cp(5), cpk(4), co(16);
    const uint32_t sem = get_semaphore(0);
    const uint32_t pk_base = cpk.get_write_ptr();
    cp.wait_front(NTB);
    const uint32_t pb = cp.get_read_ptr();
    for (uint32_t q = 0; q < C && q < NTB; q++) {
        const uint32_t qx = get_arg_val<uint32_t>(9 + 2 * q), qy = get_arg_val<uint32_t>(10 + 2 * q);
        uint32_t o = 0;
        for (uint32_t nl = q; nl < NTB; nl += C, o++) {
            const uint32_t dst = pk_base + o * 4096 + me * 64;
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
    cpk.reserve_back(NOWN);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), C);
    cpk.push_back(NOWN);
    const auto oo = TensorAccessor(o_a, get_arg_val<uint32_t>(1), 2048);
    for (uint32_t nl = me; nl < NTB; nl += C) {
        co.wait_front(1);
        noc_async_write(co.get_read_ptr(), oo.get_noc_addr(nl_base + nl), 2048);
        noc_async_write_barrier();
        co.pop_front(1);
    }
    noc_async_atomic_barrier();
}
