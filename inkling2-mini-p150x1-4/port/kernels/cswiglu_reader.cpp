// SPDX-License-Identifier: Apache-2.0
// ink2: Inkling capped SwiGLU over the k routed slots, reader. Input y [1, S, 1, 2*IT*32] (slot s = tile row s; gate
// tiles 0..IT-1, up tiles IT..2IT-1; only row 0 holds data). For each job (slot s, tile t) it reads row 0 of the gate
// tile and of the up tile into zeroed CB slots.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_g = 0, cb_u = 1;

void kernel_main() {
    constexpr uint32_t IT = get_compile_time_arg_val(0);  // tiles of the intermediate per slot (gate or up)
    constexpr uint32_t Y_F32 = get_compile_time_arg_val(1);
    constexpr auto y_a = TensorAccessorArgs<2>();
    constexpr uint32_t FULL = get_compile_time_arg_val(y_a.next_compile_time_args_offset());   // S27: whole tiles (prefill)
    constexpr uint32_t TB = Y_F32 ? 4096 : 2048, FACE = Y_F32 ? 1024 : 512, ROW = Y_F32 ? 64 : 32;
    const uint32_t j0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto y = TensorAccessor(y_a, get_arg_val<uint32_t>(2), TB);
    CircularBuffer cg(cb_g), cu(cb_u);
    if constexpr (FULL) {   // S27: every row holds a token: whole gate / up tiles, no zero fill
        for (uint32_t k = 0; k < n; k++) {
            const uint32_t j = j0 + k, s = j / IT, t = j % IT;
            const uint32_t pg = s * 2 * IT + t, pu = pg + IT;
            cg.reserve_back(1);
            cu.reserve_back(1);
            noc_async_read(y.get_noc_addr(pg, 0), cg.get_write_ptr(), TB);
            noc_async_read(y.get_noc_addr(pu, 0), cu.get_write_ptr(), TB);
            noc_async_read_barrier();
            cg.push_back(1);
            cu.push_back(1);
        }
        return;
    }
    {
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t o = 0; o < 2 * TB; o += 512) {
            noc_async_read(zeros, cg.get_write_ptr() + o, 512);
            noc_async_read(zeros, cu.get_write_ptr() + o, 512);
        }
        noc_async_read_barrier();
    }
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t j = j0 + k, s = j / IT, t = j % IT;
        const uint32_t pg = s * 2 * IT + t, pu = pg + IT;
        cg.reserve_back(1);
        cu.reserve_back(1);
        noc_async_read(y.get_noc_addr(pg, 0), cg.get_write_ptr(), ROW);
        noc_async_read(y.get_noc_addr(pg, FACE), cg.get_write_ptr() + FACE, ROW);
        noc_async_read(y.get_noc_addr(pu, 0), cu.get_write_ptr(), ROW);
        noc_async_read(y.get_noc_addr(pu, FACE), cu.get_write_ptr() + FACE, ROW);
        noc_async_read_barrier();
        cg.push_back(1);
        cu.push_back(1);
    }
}
