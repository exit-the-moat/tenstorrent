// SPDX-License-Identifier: Apache-2.0
// ink2-small: global barrier test (the emm4x phase barrier): ROUNDS x (every core increments the arrival semaphore of
// core 0; core 0 waits for NCORE, resets, increments the release semaphore of every core; every core waits for its
// release). Each core writes its round counter to out[me] at the end (expect ROUNDS).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t SEM_ARR = 0, SEM_REL = 1, SEM_ROW = 2;

void kernel_main() {
    constexpr uint32_t NCORE = get_compile_time_arg_val(0);
    constexpr uint32_t ROUNDS = get_compile_time_arg_val(1);
    constexpr uint32_t ROWW = get_compile_time_arg_val(2);
    constexpr auto o_a = TensorAccessorArgs<3>();
    const uint32_t cx = get_arg_val<uint32_t>(0), cy = get_arg_val<uint32_t>(1), me = get_arg_val<uint32_t>(2);
    const uint32_t o_addr = get_arg_val<uint32_t>(3 + 2 * NCORE), scratch = CircularBuffer(0).get_write_ptr();
    volatile tt_l1_ptr uint32_t* arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ARR));
    volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REL));
    uint32_t r = 0;
    for (; r < ROUNDS; r++) {
#if GBAR_TREE >= 2
        {   // arrival tree: row members -> row leader (SEM_ROW), row leaders -> core 0
            const uint32_t lead = me - me % ROWW;
            const uint32_t lx = get_arg_val<uint32_t>(3 + 2 * lead), ly = get_arg_val<uint32_t>(4 + 2 * lead);
            if (me != lead) {
                noc_semaphore_inc(get_noc_addr(lx, ly, get_semaphore(SEM_ROW)), 1);
                noc_async_atomic_barrier();
            } else {
                volatile tt_l1_ptr uint32_t* rw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ROW));
                const uint32_t nrow = (NCORE - lead < ROWW ? NCORE - lead : ROWW) - 1;
                noc_semaphore_wait(rw, nrow);
                noc_semaphore_set(rw, 0);
                noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(SEM_ARR)), 1);
                noc_async_atomic_barrier();
            }
        }
        constexpr uint32_t NARR = (NCORE + ROWW - 1) / ROWW;
#else
        noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(SEM_ARR)), 1);
        noc_async_atomic_barrier();
        constexpr uint32_t NARR = NCORE;
#endif
        if (me == 0) {
            noc_semaphore_wait(arr, NARR);
            noc_semaphore_set(arr, 0);
#if GBAR_TREE
            for (uint32_t i = 0; i < NCORE; i += ROWW) {   // release the row leaders; they release their rows
#else
            for (uint32_t i = 0; i < NCORE; i++) {
#endif
                const uint32_t x = get_arg_val<uint32_t>(3 + 2 * i), y = get_arg_val<uint32_t>(4 + 2 * i);
                noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(SEM_REL)), 1);
            }
            noc_async_atomic_barrier();
        }
        noc_semaphore_wait(rel, 1);
        noc_semaphore_set(rel, 0);
#if GBAR_TREE
        if (me % ROWW == 0) {
            for (uint32_t i = me + 1; i < me + ROWW && i < NCORE; i++) {
                const uint32_t x = get_arg_val<uint32_t>(3 + 2 * i), y = get_arg_val<uint32_t>(4 + 2 * i);
                noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(SEM_REL)), 1);
            }
            noc_async_atomic_barrier();
        }
#endif
    }
    volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    for (uint32_t i = 0; i < 8; i++) sp[i] = 0;
    sp[0] = r;
    const auto o = TensorAccessor(o_a, o_addr, 32);
    noc_async_write(scratch, o.get_noc_addr(me), 32);
    noc_async_write_barrier();
}
