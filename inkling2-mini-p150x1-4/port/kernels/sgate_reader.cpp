// SPDX-License-Identifier: Apache-2.0
// ink2: attention output gate + head flatten, reader. o: sdpa output [1,1,NH,128] bf16 TILE (row h = head h, 4 tiles
// across the head dim); g: gate logits [1,1,1,NH*128] bf16 TILE (row 0). For output tile j (head h = j / 4, part c =
// j % 4) it moves row h of o tile c into row 0 of a zeroed slot, and row 0 of g tile j into another.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_o = 0, cb_g = 1, cb_stg = 2;

void kernel_main() {
    constexpr uint32_t HT = get_compile_time_arg_val(0);  // tiles per head (head_dim / 32)
    constexpr auto o_a = TensorAccessorArgs<1>();
    constexpr auto g_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const uint32_t j0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(2), 2048);
    const auto g = TensorAccessor(g_a, get_arg_val<uint32_t>(3), 2048);
    const uint32_t gp0 = get_arg_val<uint32_t>(4);  // first page of g (g may be a slice of a merged projection row)
    CircularBuffer co(cb_o), cg(cb_g), cs(cb_stg);
    cs.reserve_back(1);
    const uint32_t stg = cs.get_write_ptr();  // 128 bytes: two 64-byte aligned DRAM rows pairs
    {
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t q = 0; q < 2 * 2048; q += 512) {
            noc_async_read(zeros, co.get_write_ptr() + q, 512);
            noc_async_read(zeros, cg.get_write_ptr() + q, 512);
        }
        noc_async_read_barrier();
    }
#ifdef SG_EARLY
    // bsfp4 S33 SG_EARLY (only with a wait): the gate rows do not depend on the producer of o: read them before the wait
    const bool early = n <= 2;
    if (early) {
        cg.reserve_back(n);
        for (uint32_t k = 0; k < n; k++) {
            noc_async_read(g.get_noc_addr(gp0 + j0 + k, 0), cg.get_write_ptr() + k * 2048, 32);
            noc_async_read(g.get_noc_addr(gp0 + j0 + k, 512), cg.get_write_ptr() + k * 2048 + 512, 32);
        }
        noc_async_read_barrier();
        cg.push_back(n);
    }
#else
    constexpr bool early = false;
#endif
    // megakernel flag (args 5 / 6 = semaphore id / count, 0 = none): wait until the producer of o (AttD) has written it
    if (get_arg_val<uint32_t>(6)) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(5))),
                               get_arg_val<uint32_t>(6));
    }
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t j = j0 + k, h = j / HT, c = j % HT;
        const uint32_t f0 = h < 16 ? h * 32 : 1024 + (h - 16) * 32;  // face 0 / 2 row
        co.reserve_back(1);
        if (!early) cg.reserve_back(1);
        // DRAM reads of 32 bytes need 64-byte aligned addresses: read the aligned row pair, then copy in L1
        const uint32_t fa = f0 & ~63u, fo = f0 & 32u;
        noc_async_read(o.get_noc_addr(c, fa), stg, 64);
        noc_async_read(o.get_noc_addr(c, fa + 512), stg + 64, 64);
        noc_async_read_barrier();
        noc_async_read(get_noc_addr(stg + fo), co.get_write_ptr(), 32);
        noc_async_read(get_noc_addr(stg + 64 + fo), co.get_write_ptr() + 512, 32);
        if (!early) {
            noc_async_read(g.get_noc_addr(gp0 + j, 0), cg.get_write_ptr(), 32);
            noc_async_read(g.get_noc_addr(gp0 + j, 512), cg.get_write_ptr() + 512, 32);
        }
        noc_async_read_barrier();
        co.push_back(1);
        if (!early) cg.push_back(1);
    }
}
