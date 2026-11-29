// SPDX-License-Identifier: Apache-2.0
// ink2: attention bias builder, writer (S8d chunk skip): the core's nst output tiles, logical tiles lst0 .. lst0+nst-1,
// logical li -> physical tile li (li < nf) or the sink tile ST-1 (li == nf). Meta (nst, -, lst0, nf) from the reader.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16, cb_meta_w = 25;

void kernel_main() {
    constexpr uint32_t ST = get_compile_time_arg_val(0);
    constexpr auto o_a = TensorAccessorArgs<1>();
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(0), 2048);
    CircularBuffer cm(cb_meta_w), co(cb_out);
    cm.wait_front(1);
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cm.get_read_ptr());
    const uint32_t nst = meta[0], lst0 = meta[2], nf = meta[3];
#ifdef BB_GIDX
    const uint32_t f0 = meta[4], fz0 = meta[5], fzn = meta[6];
#else
    constexpr uint32_t f0 = 0, fz0 = 0, fzn = 0;
#endif
    cm.pop_front(1);
    for (uint32_t s = 0; s < nst; s++) {
        const uint32_t li = lst0 + s, st = li + f0 < nf ? li + f0 : ST - 1;
        co.wait_front(1);
        noc_async_write(co.get_read_ptr(), o.get_noc_addr(st, 0), 2048);
        noc_async_write_barrier();
        co.pop_front(1);
    }
#ifdef BB_GIDX
    if (fzn) {   // ink2: the far tiles fz0 .. fz0+fzn-1: a +0 tile (bitwise the matmul of a zero table row)
        CircularBuffer cz(26);
        const uint32_t zp = cz.get_write_ptr();
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t b_ = 0; b_ < 2048; b_ += 512) {
            noc_async_read(zeros, zp + b_, 512);
        }
        noc_async_read_barrier();
        for (uint32_t t = 0; t < fzn; t++) {
            noc_async_write(zp, o.get_noc_addr(fz0 + t, 0), 2048);
        }
        noc_async_write_barrier();
    }
#endif
#ifdef BB_SIG
    {   // S35: args 1.. = ssem, n, NOC x / y pairs of the consumer cores
        const uint32_t ssem = get_arg_val<uint32_t>(1), sn = get_arg_val<uint32_t>(2);
        for (uint32_t c = 0; c < sn; c++) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(3 + 2 * c), get_arg_val<uint32_t>(4 + 2 * c), get_semaphore(ssem)), 1);
        }
        noc_async_atomic_barrier();
    }
#endif
}
