// hcpre (row-parallel prefill, PFL_HC_PRE): writer of one core = one tile row r. hn [1, 1, M, 4H] flat: page
// (r * 4 + j) * NT + c for stream j, column tile c.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr auto o_a = TensorAccessorArgs<1>();
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t r = get_arg_val<uint32_t>(1);
    constexpr uint32_t tb = 2048;
    const auto o = TensorAccessor(o_a, o_addr, tb);
    CircularBuffer co(cb_out);
    for (uint32_t j = 0; j < 4; j++) {
        for (uint32_t c = 0; c < NT; c++) {
            co.wait_front(1);
            noc_async_write(co.get_read_ptr(), o.get_noc_addr((r * 4 + j) * NT + c, 0), tb);
            noc_async_write_barrier();
            co.pop_front(1);
        }
    }
}