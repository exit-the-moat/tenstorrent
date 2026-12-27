// ab_bg_f32_writer.cpp: Write fp32 beta [1, T, 32] and g [1, T, 32] tiles to DRAM.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_beta = 16, cb_g = 17;

void kernel_main() {
    constexpr auto b_a = TensorAccessorArgs<0>();
    constexpr auto g_a = TensorAccessorArgs<b_a.next_compile_time_args_offset()>();

    const uint32_t b_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t r0     = get_arg_val<uint32_t>(0);
    const uint32_t r1     = get_arg_val<uint32_t>(1);

    constexpr uint32_t TB_F32 = 4096;
    const auto bo = TensorAccessor(b_a, b_addr, TB_F32);
    const auto go = TensorAccessor(g_a, g_addr, TB_F32);
    CircularBuffer cbeta(cb_beta), cg(cb_g);

    for (uint32_t r = r0; r < r1; r++) {
        cbeta.wait_front(1);
        noc_async_write(cbeta.get_read_ptr(), bo.get_noc_addr(r), TB_F32);
        noc_async_write_barrier();
        cbeta.pop_front(1);

        cg.wait_front(1);
        noc_async_write(cg.get_read_ptr(), go.get_noc_addr(r), TB_F32);
        noc_async_write_barrier();
        cg.pop_front(1);
    }
}
