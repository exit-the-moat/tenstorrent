// SPDX-License-Identifier: Apache-2.0
// 110-core B=128 block mean-pool reader for [1, C, S, 128] bfloat8_b TILE tensors.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void fill_const_bf16_tile(uint16_t* dst, uint16_t val) {
    for (uint32_t i = 0; i < 1024u; ++i) {
        dst[i] = val;
    }
}

void kernel_main() {
    constexpr uint32_t NH          = get_compile_time_arg_val(0);
    constexpr uint32_t NUM_CORES   = get_compile_time_arg_val(1);
    constexpr uint32_t SCALE_BF16  = get_compile_time_arg_val(2);
    constexpr uint32_t HEAD_OFF    = get_compile_time_arg_val(3);
    constexpr auto x_a             = TensorAccessorArgs<4>();

    const uint32_t x_addr          = get_common_arg_val<uint32_t>(0);
    const uint32_t s_stride_t      = get_common_arg_val<uint32_t>(1);  // padded_shape[2] / 32
    const uint32_t n_blocks        = get_common_arg_val<uint32_t>(2);  // floor(logical_s / 128)
    const uint32_t out_ht          = get_common_arg_val<uint32_t>(3);  // ceil(n_blocks / 32)

    const uint32_t cid             = get_arg_val<uint32_t>(0);

    constexpr uint32_t DHT         = 4u;
    constexpr uint32_t TB          = 1088u;  // bfloat8_b tile bytes
    constexpr uint32_t cb_in       = 0;
    constexpr uint32_t cb_scaler   = 1;

    cb_reserve_back(cb_scaler, 1);
    fill_const_bf16_tile(reinterpret_cast<uint16_t*>(get_write_ptr(cb_scaler)), static_cast<uint16_t>(SCALE_BF16));
    asm volatile("" ::: "memory");
    cb_push_back(cb_scaler, 1);

    const auto x_acc = TensorAccessor(x_a, x_addr);
    const uint32_t total_units = NH * out_ht;

    for (uint32_t u = cid; u < total_units; u += NUM_CORES) {
        const uint32_t h = u / out_ht;
        const uint32_t ot = u % out_ht;
        const uint32_t b_start = ot * 32u;
        const uint32_t b_rem = (b_start < n_blocks) ? (n_blocks - b_start) : 0u;
        const uint32_t b_cnt = (b_rem < 32u) ? b_rem : 32u;
        const uint32_t h_base_t = (HEAD_OFF + h) * s_stride_t;

        for (uint32_t bi = 0; bi < b_cnt; ++bi) {
            const uint32_t t0 = (b_start + bi) * 4u;
            cb_reserve_back(cb_in, 16);
            uint32_t ptr = get_write_ptr(cb_in);
            for (uint32_t d = 0; d < DHT; ++d) {
                for (uint32_t st = 0; st < 4u; ++st) {
                    const uint32_t tid = (h_base_t + t0 + st) * DHT + d;
                    noc_async_read_page(tid, x_acc, ptr);
                    ptr += TB;
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_in, 16);
        }
    }
}
