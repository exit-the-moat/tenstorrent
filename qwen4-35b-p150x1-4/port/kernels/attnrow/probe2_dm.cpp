// attn lane probe3: is it the DRAM read offset or the L1 destination offset that loses data?
// Sequential read->barrier->write per test into its own dst page. dst [1,1,8,1024] ROW_MAJOR. Runtime args: src, dst.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr auto sa = TensorAccessorArgs<0>();
    constexpr auto da = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(sa, get_arg_val<uint32_t>(0), 2048);
    const auto dst = TensorAccessor(da, get_arg_val<uint32_t>(1), 2048);

    CircularBuffer cs(0);
    cs.reserve_back(8);
    const uint32_t ls = cs.get_write_ptr();
    // (read_off -> l1_offset), size; dst page = index
    const uint32_t off8[8] = {0, 512, 512, 512, 512, 512, 0, 512};
    const uint32_t l1o[8] = {0, 32, 64, 128, 2048, 4096, 96, 32};
    const uint32_t szs[8] = {32, 32, 32, 32, 32, 32, 32, 64};
    for (uint32_t i = 0; i < 8; i++) {
        noc_async_read(src.get_noc_addr(0, off8[i]), ls + l1o[i], szs[i]);
        noc_async_read_barrier();
        noc_async_write(ls + l1o[i], dst.get_noc_addr(i, 0), szs[i]);
        noc_async_write_barrier();
    }
    cs.push_back(8);
}
