// flash2 (Flash-Next, fused HC mix, FLASH_HC_FUSED): reader of the pre step on core (stream j, chunk c).
// Reads this core's PER tiles of stream j of the hyper state h [1, 4, M, H] (pages j * NT + c * PER + i), the same
// tiles of the row-replicated norm weight NW [1, 4, 32, H] and one all-ones tile.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_ones = 2;

void kernel_main() {
    constexpr uint32_t PER = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr auto h_a = TensorAccessorArgs<2>();
    constexpr auto w_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    const uint32_t h_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t o_addr = get_arg_val<uint32_t>(2);
    const uint32_t j = get_arg_val<uint32_t>(3);
    const uint32_t c = get_arg_val<uint32_t>(4);
    constexpr uint32_t tb = 2048;
    const auto h = TensorAccessor(h_a, h_addr, tb);
    const auto w = TensorAccessor(w_a, w_addr, tb);
    const auto one = TensorAccessor(o_a, o_addr, tb);
    CircularBuffer cx(cb_x), cw(cb_w), co(cb_ones);
    const uint32_t p0 = j * NT + c * PER;
    cx.reserve_back(PER);
    const uint32_t px = cx.get_write_ptr();
    for (uint32_t i = 0; i < PER; i++) {
        noc_async_read(h.get_noc_addr(p0 + i, 0), px + i * tb, tb);
    }
    co.reserve_back(1);
    noc_async_read(one.get_noc_addr(0, 0), co.get_write_ptr(), tb);
    noc_async_read_barrier();
    co.push_back(1);
    cx.push_back(PER);
    cw.reserve_back(PER);
    const uint32_t pw = cw.get_write_ptr();
    for (uint32_t i = 0; i < PER; i++) {
        noc_async_read(w.get_noc_addr(p0 + i, 0), pw + i * tb, tb);
    }
    noc_async_read_barrier();
    cw.push_back(PER);
}
