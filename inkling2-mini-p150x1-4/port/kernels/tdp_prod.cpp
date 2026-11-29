#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t spin = get_arg_val<uint32_t>(0), sid = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2);
    for (volatile uint32_t i = 0; i < spin; i = i + 1) {}
    for (uint32_t c = 0; c < n; c++) noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(3 + 2 * c), get_arg_val<uint32_t>(4 + 2 * c), get_semaphore(sid)), 1);
    noc_async_atomic_barrier();
}
