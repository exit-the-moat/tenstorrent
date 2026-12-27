// ab_bg_reader.cpp: Read a, b column tiles in-place from qkvzab [1, T, NQ*32],
// plus constant 1-tile dt_bias (CB 2) and A_neg (CB 3).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_a = 0, cb_b = 1, cb_dtb = 2, cb_aneg = 3;

void kernel_main() {
    constexpr uint32_t NQ   = get_compile_time_arg_val(0);
    constexpr uint32_t AOFF = get_compile_time_arg_val(1);
    constexpr uint32_t BOFF = get_compile_time_arg_val(2);
    constexpr auto q_a = TensorAccessorArgs<3>();
    constexpr auto d_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto n_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();

    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t d_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t n_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t r0     = get_arg_val<uint32_t>(0);
    const uint32_t r1     = get_arg_val<uint32_t>(1);

    constexpr uint32_t tb = 2048;
    const auto q   = TensorAccessor(q_a, q_addr, tb);
    const auto dtb = TensorAccessor(d_a, d_addr, tb);
    const auto ang = TensorAccessor(n_a, n_addr, tb);

    CircularBuffer ca(cb_a), cb(cb_b), cd(cb_dtb), cn(cb_aneg);
    if (r0 < r1) {
        cd.reserve_back(1);
        cn.reserve_back(1);
        noc_async_read(dtb.get_noc_addr(0, 0), cd.get_write_ptr(), tb);
        noc_async_read(ang.get_noc_addr(0, 0), cn.get_write_ptr(), tb);
        noc_async_read_barrier();
        cd.push_back(1);
        cn.push_back(1);
    }
    for (uint32_t r = r0; r < r1; r++) {
        ca.reserve_back(1);
        cb.reserve_back(1);
        noc_async_read(q.get_noc_addr(r * NQ + AOFF, 0), ca.get_write_ptr(), tb);
        noc_async_read(q.get_noc_addr(r * NQ + BOFF, 0), cb.get_write_ptr(), tb);
        noc_async_read_barrier();
        ca.push_back(1);
        cb.push_back(1);
    }
}
