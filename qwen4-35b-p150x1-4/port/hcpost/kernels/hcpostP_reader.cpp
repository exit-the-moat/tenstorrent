// hcpost (row-parallel prefill, PFL_HC_KERNEL): reader of one core = one tile row r (32 rows), all NT column tiles.
// g and hn are flat [1, 1, M, 4H]: page (r*4 + k) * NT + t = row tile r, stream k, column tile t (gbase = r*4*NT).
// COMB: l [1, 1, M, 32] page r, selectors s pages 0..3.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_g = 0, cb_h = 1, cb_l = 2, cb_s = 3;

void kernel_main() {
    constexpr uint32_t TPC = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t COMB = get_compile_time_arg_val(2);
    constexpr auto g_a = TensorAccessorArgs<3>();
    constexpr auto h_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto l_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto s_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();
    const uint32_t g_addr = get_arg_val<uint32_t>(0);
    const uint32_t h_addr = get_arg_val<uint32_t>(1);
    const uint32_t l_addr = get_arg_val<uint32_t>(2);
    const uint32_t s_addr = get_arg_val<uint32_t>(3);
    const uint32_t t0 = get_arg_val<uint32_t>(4);
    const uint32_t gbase = get_arg_val<uint32_t>(5);
    const uint32_t lrow = get_arg_val<uint32_t>(6);
    constexpr uint32_t tb = 2048;
    const auto g = TensorAccessor(g_a, g_addr, tb);
    const auto h = TensorAccessor(h_a, h_addr, tb);
    CircularBuffer cg(cb_g), ch(cb_h), cl(cb_l), cs(cb_s);
    if constexpr (COMB) {
        const auto l = TensorAccessor(l_a, l_addr, tb);
        const auto s = TensorAccessor(s_a, s_addr, tb);
        cl.reserve_back(1);
        cs.reserve_back(4);
        noc_async_read(l.get_noc_addr(lrow, 0), cl.get_write_ptr(), tb);
        for (uint32_t k = 0; k < 4; k++) {
            noc_async_read(s.get_noc_addr(k, 0), cs.get_write_ptr() + k * tb, tb);
        }
        noc_async_read_barrier();
        cl.push_back(1);
        cs.push_back(4);
    }
    for (uint32_t i = 0; i < TPC; i++) {
        const uint32_t t = t0 + i;
        cg.reserve_back(4);
        ch.reserve_back(4);
        const uint32_t pg = cg.get_write_ptr(), ph = ch.get_write_ptr();
        for (uint32_t k = 0; k < 4; k++) {
            noc_async_read(g.get_noc_addr(gbase + k * NT + t, 0), pg + k * tb, tb);
            noc_async_read(h.get_noc_addr(gbase + k * NT + t, 0), ph + k * tb, tb);
        }
        noc_async_read_barrier();
        cg.push_back(4);
        ch.push_back(4);
    }
}