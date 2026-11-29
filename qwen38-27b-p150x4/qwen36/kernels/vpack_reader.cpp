// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// ep5 tp4d (Exit the Moat, Episode 5; DF_VREAD1=1): the DFlash2 verify's result as ONE tensor for one device read.
// Three fp32 TILE columns [1, 1, R, 1] (the pass's shard argmax id, its logit, its input token) -> columns 0, 1, 2 of
// an fp32 TILE tensor [1, 1, R, 3]. Bit copies (ttnn.concat of fp32 tensors loses bits: it passes a 16-bit format).
// An fp32 tile = 4 faces of 16 x 16 floats; row r, column k = face 2 (r / 16), word (r % 16) * 16 + k.
// One job = one tile row. Runtime args: column 0, 1, 2 addresses, out address, tile row.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr auto ta = TensorAccessorArgs<0>();
    constexpr uint32_t tb = 4096;
    const uint32_t tr = get_arg_val<uint32_t>(4);
    CircularBuffer cb(0);
    cb.reserve_back(1);
    const uint32_t l1 = cb.get_write_ptr();  // [3 source tiles][out tile]
    for (uint32_t k = 0; k < 3; k++) {
        const auto src = TensorAccessor(ta, get_arg_val<uint32_t>(k), tb);
        noc_async_read(src.get_noc_addr(tr), l1 + k * tb, tb);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + 3 * tb);
    for (uint32_t w = 0; w < 1024; w++) {
        o[w] = 0;
    }
    for (uint32_t k = 0; k < 3; k++) {
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + k * tb);
        for (uint32_t r = 0; r < 32; r++) {
            const uint32_t w = (r / 16) * 2 * 256 + (r % 16) * 16;
            o[w + k] = s[w];
        }
    }
    const auto out = TensorAccessor(ta, get_arg_val<uint32_t>(3), tb);
    noc_async_write(l1 + 3 * tb, out.get_noc_addr(tr), tb);
    noc_async_write_barrier();
}
