// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_idx_k_prep_writer.cpp: writes pooled+normed+roped index keys directly into self.kc.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto kc_a = TensorAccessorArgs<0>();

    const uint32_t kc_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t kc_rt_base = get_common_arg_val<uint32_t>(1);

    const uint32_t ort0 = get_arg_val<uint32_t>(0);
    const uint32_t nort = get_arg_val<uint32_t>(1);
    if (nort == 0) return;

    constexpr uint32_t cb_out = 16;
    const uint32_t pg = get_tile_size(cb_out); // 2048
    const auto kc_acc = TensorAccessor(kc_a, kc_addr, pg);

    for (uint32_t i = 0; i < nort; i++) {
        const uint32_t ort = ort0 + i;
        cb_wait_front(cb_out, 4);
        const uint32_t p = get_read_ptr(cb_out);
        const uint32_t tbase = (kc_rt_base + ort) * 4;
        for (uint32_t d = 0; d < 4; d++) {
            noc_async_write_page(tbase + d, kc_acc, p + d * pg);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, 4);
    }
}
