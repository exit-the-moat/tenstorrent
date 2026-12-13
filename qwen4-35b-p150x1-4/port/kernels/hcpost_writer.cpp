// flash2 (Flash-Next, fused HC mix): writer of the post step: mixed tile t -> out page t; COMB: the 4 inject tiles
// (every column = the row's inject weight of stream j) -> injb [1, 4, M, H] pages j*NT + t for this core's tiles.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16, cb_inj = 17;

void kernel_main() {
    constexpr uint32_t TPC = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t COMB = get_compile_time_arg_val(2);
    constexpr auto o_a = TensorAccessorArgs<3>();
    constexpr auto i_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t i_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0 = get_arg_val<uint32_t>(2);
    constexpr uint32_t tb = 2048;
    const auto o = TensorAccessor(o_a, o_addr, tb);
    CircularBuffer co(cb_out), ci(cb_inj);
    if constexpr (COMB) {
        const auto ib = TensorAccessor(i_a, i_addr, tb);
        ci.wait_front(4);
        const uint32_t pi = ci.get_read_ptr();
        for (uint32_t i = 0; i < TPC; i++) {
            for (uint32_t k = 0; k < 4; k++) {
                noc_async_write(pi + k * tb, ib.get_noc_addr(k * NT + t0 + i, 0), tb);
            }
        }
    }
    for (uint32_t i = 0; i < TPC; i++) {
        co.wait_front(1);
        noc_async_write(co.get_read_ptr(), o.get_noc_addr(t0 + i, 0), tb);
        noc_async_write_barrier();
        co.pop_front(1);
    }
    if constexpr (COMB) {
        noc_async_write_barrier();
        ci.pop_front(4);
    }
}
