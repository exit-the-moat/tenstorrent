// attn lane probe: copy tile 0 of a TILE tensor to an RM tensor whole (2048 B) so the host can see the raw page order.
// src [1,1,1,WT*32] TILE, dst [1,1,1,1024] ROW_MAJOR bf16. Compile args WT, accessors. Runtime: src, dst.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr auto sa = TensorAccessorArgs<1>();
    constexpr auto da = TensorAccessorArgs<sa.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(sa, get_arg_val<uint32_t>(0), 2048);
    const auto dst = TensorAccessor(da, get_arg_val<uint32_t>(1), 2048);

    CircularBuffer cs(0);
    cs.reserve_back(1);
    const uint32_t ls = cs.get_write_ptr();
    noc_async_read(src.get_noc_addr(0, 0), ls, 2048);
    noc_async_read_barrier();
    noc_async_write(ls, dst.get_noc_addr(0, 0), 2048);
    noc_async_write_barrier();
    cs.push_back(1);
}
