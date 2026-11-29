// SPDX-License-Identifier: Apache-2.0
// ink2 dsr reader core (weight-stream role): reads whole K rows of its DRAM bank shard (one row = NTB contiguous
// tiles) and forwards each to the compute core that owns it (K-slab per compute core, KS rows each).
// ROLE 0 (RISC0): DRAM -> local ring (cb 6, 3 slots of NTB tiles). ROLE 1 (RISC1): ring -> compute core c's weight
// CB slot (kk % 2), after c's DM signalled the slot free (semaphore 1 + c_local on this core), then bumps c's
// semaphore 5 (filled). Rows go round robin over the NCL compute cores this reader serves.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KS = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t NTB = get_compile_time_arg_val(3);
    constexpr uint32_t NCL = get_compile_time_arg_val(4);    // compute cores served by this reader
    constexpr uint32_t WTB = 1088;
#ifndef RDB
#define RDB 2
#endif
    constexpr uint32_t RB = NTB * WTB;
    constexpr auto w_a = TensorAccessorArgs<5>();
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(0), WTB);
    const uint32_t nl_base = get_arg_val<uint32_t>(1), c0 = get_arg_val<uint32_t>(2);   // first compute core index (K-slab)
    // runtime 3..: NCL (x, y) NOC pairs of the served compute cores
    CircularBuffer ring(6);
    if constexpr (ROLE == 0) {
        // RDB rows per barrier (several rows in flight); the ring holds 2 * RDB rows
        constexpr uint32_t TOT = KS * NCL;
        for (uint32_t i0 = 0; i0 < TOT; i0 += RDB) {
            const uint32_t n = (TOT - i0) < RDB ? (TOT - i0) : RDB;
            ring.reserve_back(n * NTB);
            const uint32_t wp = ring.get_write_ptr();
            for (uint32_t i = 0; i < n; i++) {
                const uint32_t kk = (i0 + i) / NCL, c = (i0 + i) % NCL;
                const uint32_t k = (c0 + c) * KS + kk;
                noc_async_read(ww.get_noc_addr(k * NT + nl_base), wp + i * RB, RB);
            }
            noc_async_read_barrier();
            ring.push_back(n * NTB);
        }
    } else {
        uint32_t cwb[NCL];   // each compute core posts its weight CB address into semaphore 6 + c on this core
        for (uint32_t c = 0; c < NCL; c++) {
            volatile tt_l1_ptr uint32_t* mb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6 + c));
            while (*mb == 0) {
            }
            cwb[c] = *mb;
        }
        for (uint32_t kk = 0; kk < KS; kk++) {
            for (uint32_t c = 0; c < NCL; c++) {
                const uint32_t cx = get_arg_val<uint32_t>(3 + 2 * c), cy = get_arg_val<uint32_t>(4 + 2 * c);
                ring.wait_front(NTB);
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1 + c)), kk + 1);
                noc_async_write(ring.get_read_ptr(), get_noc_addr(cx, cy, cwb[c] + (kk & 1) * RB), RB);
                noc_async_write_barrier();
                noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(5)), 1);
                ring.pop_front(NTB);
            }
        }
        noc_async_atomic_barrier();
    }
}
