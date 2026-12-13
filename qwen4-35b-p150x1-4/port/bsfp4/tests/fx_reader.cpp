#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t PG = get_compile_time_arg_val(1);
    constexpr auto a_a = TensorAccessorArgs<2>();
    const auto a = TensorAccessor(a_a, get_arg_val<uint32_t>(0), PG);
    CircularBuffer ci(0);
    for (uint32_t i = 0; i < N; i++) {
        ci.reserve_back(1);
        noc_async_read(a.get_noc_addr(i), ci.get_write_ptr(), PG);
        noc_async_read_barrier();
        ci.push_back(1);
    }
}
