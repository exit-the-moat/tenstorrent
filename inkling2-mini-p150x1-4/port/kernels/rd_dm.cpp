// ink2 rdbench: read [off, off + bytes) of one DRAM bank shard (base = page 0 of the shard) in CH-byte reads,
// Q per barrier, into an L1 ring of Q * CH bytes.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    constexpr uint32_t CH = get_compile_time_arg_val(0);
    constexpr uint32_t Q = get_compile_time_arg_val(1);
    constexpr auto w_a = TensorAccessorArgs<2>();
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(0), 1088);
    const uint32_t page = get_arg_val<uint32_t>(1), off = get_arg_val<uint32_t>(2), bytes = get_arg_val<uint32_t>(3);
    if (bytes == 0) return;
    const uint64_t src = ww.get_noc_addr(page) + off;
    const uint32_t buf = get_write_ptr(0);
    uint32_t q = 0;
    for (uint32_t t = 0; t < bytes; t += CH) {
        const uint32_t n = (bytes - t) < CH ? (bytes - t) : CH;
        noc_async_read(src + t, buf + q * CH, n);
        if (++q == Q) { noc_async_read_barrier(); q = 0; }
    }
    noc_async_read_barrier();
}
