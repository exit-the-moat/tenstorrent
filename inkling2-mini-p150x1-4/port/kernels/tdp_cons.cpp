#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr auto f_a = TensorAccessorArgs<0>();
    const auto ff = TensorAccessor(f_a, get_arg_val<uint32_t>(0), 64);
    const uint32_t sid = get_arg_val<uint32_t>(1), cnt = get_arg_val<uint32_t>(2);
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sid)), cnt);
    const uint32_t b = get_write_ptr(0);
    volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b);
    v[0] = 0xC0FFEE; v[1] = cnt;
    noc_async_write(b, ff.get_noc_addr(0), 64);
    noc_async_write_barrier();
}
