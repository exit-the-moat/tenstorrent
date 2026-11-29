// SPDX-License-Identifier: Apache-2.0
// ink2: greedy feedback on the card, one core. g = the all-gathered per-card argmax pages (ROW_MAJOR uint32
// [1,1,1,16*N]: card c's [key, global col] at words 16c, 16c+1); picks the largest key (ties -> lower column), then
// copies embedding row `token` of the table (ROW_MAJOR bf16 [V, H], one page per row) into emb (ROW_MAJOR bf16
// [1,1,1,H], the next step's input) and writes [token, key] into row `pos` of the token history hist
// (ROW_MAJOR uint32 [1,1,T,16]); pos = the absolute position of this step (int32, ROW_MAJOR [1]).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_g = 0, cb_row = 1, cb_p = 2;

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t ROWB = get_compile_time_arg_val(1);   // H * 2 bytes
    constexpr uint32_t T = get_compile_time_arg_val(2);
    constexpr auto g_a = TensorAccessorArgs<3>();
    constexpr auto t_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto e_a = TensorAccessorArgs<t_a.next_compile_time_args_offset()>();
    constexpr auto p_a = TensorAccessorArgs<e_a.next_compile_time_args_offset()>();
    constexpr auto h_a = TensorAccessorArgs<p_a.next_compile_time_args_offset()>();
    const auto g = TensorAccessor(g_a, get_arg_val<uint32_t>(0), 64 * N);
    const auto tb = TensorAccessor(t_a, get_arg_val<uint32_t>(1), ROWB);
    const auto em = TensorAccessor(e_a, get_arg_val<uint32_t>(2), ROWB);
    const auto ps = TensorAccessor(p_a, get_arg_val<uint32_t>(3), 4);
    const auto hs = TensorAccessor(h_a, get_arg_val<uint32_t>(4), 64);
    const uint32_t gb = CircularBuffer(cb_g).get_write_ptr(), rb = CircularBuffer(cb_row).get_write_ptr();
    const uint32_t pb = CircularBuffer(cb_p).get_write_ptr();
    noc_async_read(g.get_noc_addr(0), gb, 64 * N);
    noc_async_read(ps.get_noc_addr(0), pb, 4);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* gv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gb);
    uint32_t best = gv[0], tok = gv[1];
    for (uint32_t c = 1; c < N; c++) {
        const uint32_t key = gv[16 * c], col = gv[16 * c + 1];
        if (key > best || (key == best && col < tok)) {
            best = key;
            tok = col;
        }
    }
    noc_async_read(tb.get_noc_addr(tok), rb, ROWB);
    noc_async_read_barrier();
    noc_async_write(rb, em.get_noc_addr(0), ROWB);
    const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pb);
    volatile tt_l1_ptr uint32_t* hv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pb + 64);
    for (uint32_t i = 0; i < 16; i++) {
        hv[i] = 0;
    }
    hv[0] = tok;
    hv[1] = best;
    hv[2] = pos;
    noc_async_write(pb + 64, hs.get_noc_addr(pos < T ? pos : T - 1), 64);
    noc_async_write_barrier();
}
