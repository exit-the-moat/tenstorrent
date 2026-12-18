// SPDX-License-Identifier: Apache-2.0
// Streaming 4-tile Writer using noc_async_writes_flushed() for full pipeline overlap!
// Supports PACK_KV=0 (separate q_out, k_out, v_out [1, NH, S, 128]) and
// PACK_KV=1 (q_out [1, NH, S, 128] + packed kv_out [1, 2*NH, S, 128] with K at 0..NH-1 and V at NH..2*NH-1).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t q_addr  = get_arg_val<uint32_t>(0);
    const uint32_t k_addr  = get_arg_val<uint32_t>(1);
    const uint32_t v_addr  = get_arg_val<uint32_t>(2);
    const uint32_t Ht      = get_arg_val<uint32_t>(3);
    const uint32_t u_start = get_arg_val<uint32_t>(4);
    const uint32_t u_end   = get_arg_val<uint32_t>(5);

    constexpr uint32_t H_GRP   = get_compile_time_arg_val(0);
    constexpr uint32_t N_GRPS  = get_compile_time_arg_val(1);
    constexpr uint32_t PACK_KV = get_compile_time_arg_val(2);
    constexpr uint32_t NH      = 32;
    constexpr uint32_t Wt      = 4;

    constexpr auto q_args = TensorAccessorArgs<3>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<
        PACK_KV ? q_args.next_compile_time_args_offset() : k_args.next_compile_time_args_offset()>();

    const auto d_q = TensorAccessor(q_args, q_addr);
    const auto d_k = TensorAccessor(k_args, k_addr);
    const auto d_v = TensorAccessor(v_args, v_addr);

    constexpr uint32_t cb_out = 16;
    const uint32_t tile_bytes = get_tile_size(cb_out);

    for (uint32_t u = u_start; u < u_end; ++u) {
        const uint32_t s = u / N_GRPS;
        const uint32_t g = u % N_GRPS;
        const uint32_t h0 = g * H_GRP;

        for (uint32_t hi = 0; hi < H_GRP; ++hi) {
            const uint32_t h = h0 + hi;
            const uint32_t out_base = (h * Ht + s) * Wt;
            const uint32_t v_base   = PACK_KV ? ((NH + h) * Ht + s) * Wt : out_base;

            // Q
            cb_wait_front(cb_out, Wt);
            uint32_t l1_q = get_read_ptr(cb_out);
            for (uint32_t j = 0; j < Wt; ++j) {
                noc_async_write_page(out_base + j, d_q, l1_q + j * tile_bytes);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, Wt);

            // K
            cb_wait_front(cb_out, Wt);
            uint32_t l1_k = get_read_ptr(cb_out);
            for (uint32_t j = 0; j < Wt; ++j) {
                noc_async_write_page(out_base + j, d_k, l1_k + j * tile_bytes);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, Wt);

            // V
            cb_wait_front(cb_out, Wt);
            uint32_t l1_v = get_read_ptr(cb_out);
            for (uint32_t j = 0; j < Wt; ++j) {
                noc_async_write_page(v_base + j, d_v, l1_v + j * tile_bytes);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, Wt);
        }
    }
    noc_async_write_barrier();
}
