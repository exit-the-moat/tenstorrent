// SPDX-License-Identifier: Apache-2.0
// 110-core B=128 block mean-pool writer: gathers row 0 of 32 consecutive blocks into 4 TILE_LAYOUT bf16 tiles.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t NH        = get_compile_time_arg_val(0);
    constexpr uint32_t NUM_CORES = get_compile_time_arg_val(1);
    constexpr auto out_a         = TensorAccessorArgs<2>();

    const uint32_t out_addr      = get_common_arg_val<uint32_t>(0);
    const uint32_t n_blocks      = get_common_arg_val<uint32_t>(1);
    const uint32_t out_ht        = get_common_arg_val<uint32_t>(2);

    const uint32_t cid           = get_arg_val<uint32_t>(0);

    constexpr uint32_t DHT       = 4u;
    constexpr uint32_t OUT_TB    = 2048u;  // bfloat16 tile bytes
    constexpr uint32_t cb_tmp    = 16;
    constexpr uint32_t cb_out    = 17;

    const auto out_acc = TensorAccessor(out_a, out_addr);
    const uint32_t total_units = NH * out_ht;

    for (uint32_t u = cid; u < total_units; u += NUM_CORES) {
        const uint32_t h = u / out_ht;
        const uint32_t ot = u % out_ht;
        const uint32_t b_start = ot * 32u;
        const uint32_t b_rem = (b_start < n_blocks) ? (n_blocks - b_start) : 0u;
        const uint32_t b_cnt = (b_rem < 32u) ? b_rem : 32u;

        cb_reserve_back(cb_out, 4);
        uint32_t out_l1 = get_write_ptr(cb_out);
        uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out_l1);
        if (b_cnt < 32u) {
            for (uint32_t i = 0; i < 4u * 512u; ++i) {
                out_u32[i] = 0u;
            }
        }

        for (uint32_t bi = 0; bi < b_cnt; ++bi) {
            cb_wait_front(cb_tmp, 4);
            const uint32_t* tmp_u32 = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_tmp));
            const uint32_t dst_f0 = (bi < 16u) ? (bi * 8u) : (256u + (bi - 16u) * 8u);
            const uint32_t dst_f1 = dst_f0 + 128u;
            for (uint32_t d = 0; d < DHT; ++d) {
                const uint32_t* src_t = tmp_u32 + d * 512u;
                uint32_t* dst_t = out_u32 + d * 512u;
                for (uint32_t k = 0; k < 8u; ++k) {
                    dst_t[dst_f0 + k] = src_t[k];
                    dst_t[dst_f1 + k] = src_t[128u + k];
                }
            }
            cb_pop_front(cb_tmp, 4);
        }

        asm volatile("" ::: "memory");
        const uint32_t base_tid = (h * out_ht + ot) * DHT;
        for (uint32_t d = 0; d < DHT; ++d) {
            noc_async_write_page(base_tid + d, out_acc, out_l1 + d * OUT_TB);
        }
        noc_async_write_barrier();
        cb_push_back(cb_out, 4);
        cb_pop_front(cb_out, 4);
    }
}
