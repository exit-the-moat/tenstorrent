// SPDX-License-Identifier: Apache-2.0
// ink2: fused attention-residual read, writer of core k: sends this core's partial score tile (fp32, whole tile) into
// slot k of the gather CB of every core (+ semaphore increment there), waits for all NC partials, then writes its PER
// output tiles. SPLIT = 0: one output [1,1,K,H] (rows 0..K-1 of each tile). SPLIT = 1: K outputs [1,1,1,H], row j of
// each tile moved to row 0 of a zeroed tile (64-byte copies of faces 0 / 1) and written to output j.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_p = 6, cb_g = 7, cb_x = 12, cb_out = 16;
constexpr uint32_t SEM = 0;

void kernel_main() {
    constexpr uint32_t PER = get_compile_time_arg_val(0);
    constexpr uint32_t NC = get_compile_time_arg_val(1);
    constexpr uint32_t K = get_compile_time_arg_val(2);
    constexpr uint32_t SPLIT = get_compile_time_arg_val(3);
    constexpr auto o_a = TensorAccessorArgs<4>();
    const uint32_t k = get_arg_val<uint32_t>(0);
    const uint32_t c0 = k * PER;
    constexpr uint32_t tf = 4096;
    CircularBuffer cp(cb_p), cg(cb_g), co(cb_out), cx(cb_x);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM));
    cg.reserve_back(NC);
    const uint32_t g0 = cg.get_write_ptr();
    cp.wait_front(1);
    const uint32_t p0 = cp.get_read_ptr();
    for (uint32_t j = 0; j < NC; j++) {
        const uint32_t nx = get_arg_val<uint32_t>(1 + 2 * j), ny = get_arg_val<uint32_t>(2 + 2 * j);
        noc_async_write(p0, get_noc_addr(nx, ny, g0 + k * tf), tf);
    }
    noc_async_write_barrier();
    for (uint32_t j = 0; j < NC; j++) {
        const uint32_t nx = get_arg_val<uint32_t>(1 + 2 * j), ny = get_arg_val<uint32_t>(2 + 2 * j);
        noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(SEM)), 1);
    }
    cp.pop_front(1);
    uint32_t x0 = 0;
    if constexpr (SPLIT) {  // zero the scratch tiles while the partials come in
        cx.reserve_back(K * PER);
        x0 = cx.get_write_ptr();
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t o = 0; o < K * PER * tf; o += 512) {
            noc_async_read(zeros, x0 + o, 512);
        }
    }
    noc_semaphore_wait(sem, NC);
    noc_semaphore_set(sem, 0);
    cg.push_back(NC);
    co.wait_front(PER);
    const uint32_t r0 = co.get_read_ptr();
    if constexpr (!SPLIT) {
        const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(1 + 2 * NC), tf);
        for (uint32_t t = 0; t < PER; t++) {
            noc_async_write(r0 + t * tf, o.get_noc_addr(c0 + t, 0), tf);
        }
    } else {
        noc_async_read_barrier();  // zero fill done
        for (uint32_t j = 0; j < K; j++) {
            for (uint32_t t = 0; t < PER; t++) {
                const uint32_t src = r0 + t * tf + j * 64, dst = x0 + (j * PER + t) * tf;
                noc_async_read(get_noc_addr(src), dst, 64);
                noc_async_read(get_noc_addr(src + 1024), dst + 1024, 64);
            }
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < K; j++) {
            const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(1 + 2 * NC + j), tf);
            for (uint32_t t = 0; t < PER; t++) {
                noc_async_write(x0 + (j * PER + t) * tf, o.get_noc_addr(c0 + t, 0), tf);
            }
        }
    }
    noc_async_write_barrier();
    co.pop_front(PER);
    noc_async_atomic_barrier();
}
