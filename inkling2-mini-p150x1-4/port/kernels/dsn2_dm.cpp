// SPDX-License-Identifier: Apache-2.0
// ink2 dsn2: one decode row x a DRAM width-sharded weight, column strips of <= 4 tiles per core inside one bank
// shard (no K split, no reduction: the whole K accumulates in DEST). Both data-movement RISCs stream the strip: K-row
// blocks of RB rows (each row = ntl contiguous tiles in the bank shard = one read), even blocks by ROLE 0 into cb 1,
// odd blocks by ROLE 1 into cb 2, so two blocks are in flight per core. ROLE 0 also reads row 0 of the activation;
// ROLE 1 writes the output tiles at the end.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t RB = get_compile_time_arg_val(3);
    constexpr uint32_t WTB = get_compile_time_arg_val(4);
    constexpr auto x_a = TensorAccessorArgs<5>();
    constexpr auto w_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    const uint32_t nl0 = get_arg_val<uint32_t>(3), ntl = get_arg_val<uint32_t>(4);
    if (ntl == 0) {
        return;
    }
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(1), WTB);
    if constexpr (ROLE == 0) {
        const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
        CircularBuffer cx(0);
        cx.reserve_back(KT);
        const uint32_t xb = cx.get_write_ptr();
        for (uint32_t k = 0; k < KT; k++) {
            noc_async_read(xx.get_noc_addr(k, 0), xb + k * 2048, 32);
            noc_async_read(xx.get_noc_addr(k, 512), xb + k * 2048 + 512, 32);
        }
        noc_async_read_barrier();
        cx.push_back(KT);
    }
    CircularBuffer cw(ROLE == 0 ? 1 : 2);
    constexpr uint32_t NBLK = KT / RB;
    for (uint32_t blk = ROLE; blk < NBLK; blk += 2) {
        cw.reserve_back(RB * ntl);
        const uint32_t wb = cw.get_write_ptr();
        for (uint32_t r = 0; r < RB; r++) {
#ifndef DSN_NOREAD
            noc_async_read(ww.get_noc_addr((blk * RB + r) * NT + nl0), wb + r * ntl * WTB, ntl * WTB);
#endif
        }
        noc_async_read_barrier();
        cw.push_back(RB * ntl);
    }
    if constexpr (ROLE == 1) {
        const auto oo = TensorAccessor(o_a, get_arg_val<uint32_t>(2), 2048);
        CircularBuffer co(16);
        co.wait_front(ntl);
        const uint32_t b = co.get_read_ptr();
        for (uint32_t j = 0; j < ntl; j++) {
            noc_async_write(b + j * 2048, oo.get_noc_addr(nl0 + j), 2048);
        }
        noc_async_write_barrier();
        co.pop_front(ntl);
    }
}
