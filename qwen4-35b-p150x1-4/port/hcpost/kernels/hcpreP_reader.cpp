// hcpre (row-parallel prefill, PFL_HC_PRE): reader of one core = one tile row r (32 rows), all 4 streams.
// h [1, 4, M, H]: page (j * KS + r * NT + c), KS = MT * NT. nw32 [1, 4, 32, H]: page (j * NT + c). ones: page 0.
// Per stream j: pass A reads h(j, c) for all c (the sums of squares); pass B reads h(j, c) and w(j, c) again.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_ones = 2;

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t KS = get_compile_time_arg_val(1);
    constexpr auto h_a = TensorAccessorArgs<2>();
    constexpr auto w_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    const uint32_t h_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t o_addr = get_arg_val<uint32_t>(2);
    const uint32_t rbase = get_arg_val<uint32_t>(3);     // r * NT
    constexpr uint32_t tb = 2048;
    const auto h = TensorAccessor(h_a, h_addr, tb);
    const auto w = TensorAccessor(w_a, w_addr, tb);
    const auto o = TensorAccessor(o_a, o_addr, tb);
    CircularBuffer cx(cb_x), cw(cb_w), co(cb_ones);
    co.reserve_back(1);
    noc_async_read(o.get_noc_addr(0, 0), co.get_write_ptr(), tb);
    noc_async_read_barrier();
    co.push_back(1);
    for (uint32_t j = 0; j < 4; j++) {
        for (uint32_t c = 0; c < NT; c++) {
            cx.reserve_back(1);
            noc_async_read(h.get_noc_addr(j * KS + rbase + c, 0), cx.get_write_ptr(), tb);
            noc_async_read_barrier();
            cx.push_back(1);
        }
        for (uint32_t c = 0; c < NT; c++) {
            cx.reserve_back(1);
            cw.reserve_back(1);
            noc_async_read(h.get_noc_addr(j * KS + rbase + c, 0), cx.get_write_ptr(), tb);
            noc_async_read(w.get_noc_addr(j * NT + c, 0), cw.get_write_ptr(), tb);
            noc_async_read_barrier();
            cx.push_back(1);
            cw.push_back(1);
        }
    }
}