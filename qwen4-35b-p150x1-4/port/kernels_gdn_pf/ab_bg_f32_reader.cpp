// ab_bg_f32_reader.cpp: Read a, b column tiles in-place from qkvzab [1, T, NQ*32] (bf16 or bf8_b),
// plus constant 1-tile dt_bias (CB 2) and A_neg (CB 3) and optional valid_mask tile (CB 5).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a = 0, cb_b = 1, cb_dtb = 2, cb_aneg = 3, cb_vmask = 5;

void kernel_main() {
    constexpr uint32_t NQ       = get_compile_time_arg_val(0);
    constexpr uint32_t AOFF     = get_compile_time_arg_val(1);
    constexpr uint32_t BOFF     = get_compile_time_arg_val(2);
    constexpr uint32_t TBQ      = get_compile_time_arg_val(3); // 2048 (bf16) or 1088 (bf8_b)
    constexpr uint32_t HAS_MASK = get_compile_time_arg_val(4); // 0 or 1 (partial chunk)
    constexpr auto q_a = TensorAccessorArgs<5>();
    constexpr auto d_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto n_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto m_a = TensorAccessorArgs<n_a.next_compile_time_args_offset()>();

    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t d_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t n_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t m_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t r0     = get_arg_val<uint32_t>(0);
    const uint32_t r1     = get_arg_val<uint32_t>(1);

    constexpr uint32_t TB_BF  = 2048;
    constexpr uint32_t TB_F32 = 4096;
    const auto q   = TensorAccessor(q_a, q_addr, TBQ);
    const auto dtb = TensorAccessor(d_a, d_addr, TB_BF);
    const auto ang = TensorAccessor(n_a, n_addr, TB_BF);
    const auto msk = TensorAccessor(m_a, m_addr, TB_F32);

    CircularBuffer ca(cb_a), cb(cb_b), cd(cb_dtb), cn(cb_aneg), cm(cb_vmask);
    if (r0 < r1) {
        cd.reserve_back(1);
        cn.reserve_back(1);
        noc_async_read(dtb.get_noc_addr(0), cd.get_write_ptr(), TB_BF);
        noc_async_read(ang.get_noc_addr(0), cn.get_write_ptr(), TB_BF);
        noc_async_read_barrier();
        cd.push_back(1);
        cn.push_back(1);
    }
    for (uint32_t r = r0; r < r1; r++) {
        ca.reserve_back(1);
        cb.reserve_back(1);
        noc_async_read(q.get_noc_addr(r * NQ + AOFF), ca.get_write_ptr(), TBQ);
        noc_async_read(q.get_noc_addr(r * NQ + BOFF), cb.get_write_ptr(), TBQ);
        if constexpr (HAS_MASK) {
            cm.reserve_back(1);
            noc_async_read(msk.get_noc_addr(r), cm.get_write_ptr(), TB_F32);
        }
        noc_async_read_barrier();
        ca.push_back(1);
        cb.push_back(1);
        if constexpr (HAS_MASK) {
            cm.push_back(1);
        }
    }
}
