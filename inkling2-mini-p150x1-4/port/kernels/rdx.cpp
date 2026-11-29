// SPDX-License-Identifier: Apache-2.0
// bsfp4 DRAM pattern bench (expert weight reads), one kernel for both RISCs. Jobs of JB bytes; a RISC reads the jobs
// listed by (j0, nj, jstep). MODE 0: ExpertMM4-like, job j = pages j*PJ .. j*PJ+PJ-1 of the interleaved 2 KB-page
// tensor (consecutive pages = consecutive banks), this RISC reads every other page (PAR = 0/1 of 2) or all (PAR = 2).
// MODE 1: bank-contiguous, job j = PJ pages inside bank j % 8 (pages b, b+8, ... are contiguous bank memory), read
// in chunks of CH pages. D reads in flight (issue D, plain barrier).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);
    constexpr uint32_t PJ = get_compile_time_arg_val(1);     // pages per job
    constexpr uint32_t CH = get_compile_time_arg_val(2);     // pages per read (MODE 1)
    constexpr uint32_t D = get_compile_time_arg_val(3);
    constexpr uint32_t PAR = get_compile_time_arg_val(4);
    constexpr auto t_a = TensorAccessorArgs<5>();
    constexpr uint32_t PG = 2048, NB = 8;
    const uint32_t addr = get_arg_val<uint32_t>(0), j0 = get_arg_val<uint32_t>(1), nj = get_arg_val<uint32_t>(2);
    const uint32_t jstep = get_arg_val<uint32_t>(3), par = get_arg_val<uint32_t>(4);
    const auto t = TensorAccessor(t_a, addr, PG);
    CircularBuffer cb(0);
    const uint32_t buf = cb.get_write_ptr();
    uint32_t inflight = 0;
    for (uint32_t q = 0; q < nj; q++) {
        const uint32_t j = j0 + q * jstep;
        if constexpr (MODE == 0) {
            for (uint32_t k = (PAR == 2 ? 0 : par); k < PJ; k += (PAR == 2 ? 1 : 2)) {
                noc_async_read(t.get_noc_addr(j * PJ + k), buf + (inflight % D) * PG, PG);
                if (++inflight % D == 0) noc_async_read_barrier();
            }
        } else {
            const uint32_t b = j % NB, m = (j / NB) * PJ;
            for (uint32_t c = 0; c < PJ; c += CH) {
                const uint32_t n = PJ - c < CH ? PJ - c : CH;
                noc_async_read(t.get_noc_addr(b + NB * (m + c)), buf + (inflight % D) * CH * PG, n * PG);
                if (++inflight % D == 0) noc_async_read_barrier();
            }
        }
    }
    noc_async_read_barrier();
}
