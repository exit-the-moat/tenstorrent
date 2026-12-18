// SPDX-License-Identifier: Apache-2.0
// Writer v3 for fused Qwen-Image 2.1 (optional addcmul) + LayerNorm + Scale + bf8/bf16 pack.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t res_addr = get_arg_val<uint32_t>(1);
    const uint32_t r_start  = get_arg_val<uint32_t>(2);
    const uint32_t r_end    = get_arg_val<uint32_t>(3);

    constexpr uint32_t Wt         = get_compile_time_arg_val(0);
    constexpr uint32_t DO_ADDCMUL = get_compile_time_arg_val(1);
    constexpr uint32_t CHUNK      = get_compile_time_arg_val(2);

    constexpr auto out_args = TensorAccessorArgs<3>();
    constexpr auto res_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const auto d_out = TensorAccessor(out_args, out_addr);
    const auto d_res = TensorAccessor(res_args, res_addr);

    constexpr uint32_t cb_out   = 16;
    constexpr uint32_t cb_res_w = 18;

    const uint32_t out_bytes = get_tile_size(cb_out);

    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t row_base = r * Wt;
        if constexpr (DO_ADDCMUL) {
            const uint32_t rw_bytes = get_tile_size(cb_res_w);
            for (uint32_t j = 0; j < Wt; j += CHUNK) {
                cb_wait_front(cb_res_w, CHUNK);
                uint32_t lr = get_read_ptr(cb_res_w);
                for (uint32_t k = 0; k < CHUNK; ++k) {
                    noc_async_write_page(row_base + j + k, d_res, lr + k * rw_bytes);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_res_w, CHUNK);
            }
        }
        for (uint32_t j = 0; j < Wt; j += CHUNK) {
            cb_wait_front(cb_out, CHUNK);
            uint32_t lo = get_read_ptr(cb_out);
            for (uint32_t k = 0; k < CHUNK; ++k) {
                noc_async_write_page(row_base + j + k, d_out, lo + k * out_bytes);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, CHUNK);
        }
    }
    noc_async_write_barrier();
}
