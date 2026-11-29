// SPDX-License-Identifier: Apache-2.0
// bsfp4 S70 HNormMP writer: the packed output tile (hnorm_compute.cpp HN_PACK; packed row 4c + k = part c of entry k)
// -> output row R_k of the [1, 1, R, 128] bf16 TILE tensor (tile row R_k / 32, row R_k % 32, tile column c).
// Runtime args: out, 4 output rows (0xFFFF = empty).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16;

inline uint32_t rowoff16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }

void kernel_main() {
    constexpr auto o_a = TensorAccessorArgs<0>();
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(0), 2048);
    CircularBuffer co(cb_out);
    co.wait_front(1);
    const uint32_t o0 = co.get_read_ptr();
    for (uint32_t k = 0; k < 4; k++) {
        const uint32_t R = get_arg_val<uint32_t>(1 + k);
        if (R == 0xFFFFu) continue;
        const uint32_t tr = R / 32, r = rowoff16(R % 32);
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t s = rowoff16(4 * c + k);
            noc_async_write(o0 + s, o.get_noc_addr(tr * 4 + c, r), 32);
            noc_async_write(o0 + s + 512, o.get_noc_addr(tr * 4 + c, r + 512), 32);
        }
    }
    noc_async_write_barrier();
    co.pop_front(1);
}
