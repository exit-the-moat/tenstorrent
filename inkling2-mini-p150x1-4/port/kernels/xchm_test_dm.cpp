// SPDX-License-Identifier: Apache-2.0
// ink2: N-card check of megakernel/xch_dm.hpp. Core 0 runs xch_phase (its partial row = the L1-sharded staging
// tensor, different per card); consumer cores 0..NCONS-1 wait on SEM_XCH, then write 1000 + ci and the epoch into out.
// Runtime: [c0x, c0y, ci] + NOC pairs (NCONS) + [out addr] + xch args (RT0 = 4 + 2 * NCONS).
#include "api/dataflow/dataflow_api.h"
#include "xch_dm.hpp"

void kernel_main() {
    constexpr uint32_t NCONS = get_compile_time_arg_val(3);
    constexpr auto r_a = TensorAccessorArgs<4>();
    constexpr auto e_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<e_a.next_compile_time_args_offset()>();
    constexpr uint32_t RT0 = 4 + 2 * NCONS;
    const uint32_t ci = get_arg_val<uint32_t>(2);
    const auto out = TensorAccessor(o_a, get_arg_val<uint32_t>(3 + 2 * NCONS), 64);
    const uint32_t buf = get_write_ptr(0);
    volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    uint32_t epoch = 0xFFFFFFFFu;
    if (ci == 0) {
        epoch = xch_phase<0, RT0>(get_write_ptr(1), get_write_ptr(2));
    }
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_XCH)), 1);
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_XCH)), 0);
    for (uint32_t i = 0; i < 16; i++) {
        v[i] = 0;
    }
    v[0] = 1000 + ci;
    v[1] = epoch;
    noc_async_write(buf, out.get_noc_addr(ci), 64);
    noc_async_write_barrier();
}
