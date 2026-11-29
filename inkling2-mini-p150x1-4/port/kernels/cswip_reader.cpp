// SPDX-License-Identifier: Apache-2.0
// ink2: capped SwiGLU, packed variant, reader. y [1, S, 1, 2*IT*32] bf16 (slot s = tile row s; gate tiles 0..IT-1,
// up tiles IT..2IT-1; only row 0 holds data). For each of its intermediate tiles t it packs row 0 of the S gate
// tiles (s, t) into rows 0..S-1 of one tile, and the same for up: S x fewer SFPU tiles than one tile per slot.
// 64-byte aligned DRAM reads into staging, then 32-byte copies inside L1.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_g = 0, cb_u = 1, cb_stg = 2;

void kernel_main() {
    constexpr uint32_t IT = get_compile_time_arg_val(0);
    constexpr uint32_t S = get_compile_time_arg_val(1);  // slots (<= 16)
    constexpr auto y_a = TensorAccessorArgs<2>();
    const uint32_t t0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto y = TensorAccessor(y_a, get_arg_val<uint32_t>(2), 2048);
    CircularBuffer cg(cb_g), cu(cb_u), cs(cb_stg);
    cg.reserve_back(n);
    cu.reserve_back(n);
    cs.reserve_back(1);
    const uint32_t gb = cg.get_write_ptr(), ub = cu.get_write_ptr(), stg = cs.get_write_ptr();
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < n * 2048; o += 512) {
        noc_async_read(zeros, gb + o, 512);
        noc_async_read(zeros, ub + o, 512);
    }
    // staging: per (tile, slot, gate/up): 2 x 64 bytes (row 0-1 of face 0, of face 1)
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t t = t0 + k;
        for (uint32_t s = 0; s < S; s++) {
            const uint32_t pg = s * 2 * IT + t, sp = stg + ((k * S + s) * 2) * 128;
            noc_async_read(y.get_noc_addr(pg, 0), sp, 64);
            noc_async_read(y.get_noc_addr(pg, 512), sp + 64, 64);
            noc_async_read(y.get_noc_addr(pg + IT, 0), sp + 128, 64);
            noc_async_read(y.get_noc_addr(pg + IT, 512), sp + 192, 64);
        }
    }
    noc_async_read_barrier();
    for (uint32_t k = 0; k < n; k++) {
        for (uint32_t s = 0; s < S; s++) {
            const uint32_t sp = stg + ((k * S + s) * 2) * 128, ro = s * 32;
            noc_async_read(get_noc_addr(sp), gb + k * 2048 + ro, 32);
            noc_async_read(get_noc_addr(sp + 64), gb + k * 2048 + 512 + ro, 32);
            noc_async_read(get_noc_addr(sp + 128), ub + k * 2048 + ro, 32);
            noc_async_read(get_noc_addr(sp + 192), ub + k * 2048 + 512 + ro, 32);
        }
    }
    noc_async_read_barrier();
    cg.push_back(n);
    cu.push_back(n);
}
