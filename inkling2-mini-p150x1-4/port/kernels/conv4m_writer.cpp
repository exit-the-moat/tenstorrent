// SPDX-License-Identifier: Apache-2.0
// bsfp4 S54 Conv4M writer: the output tiles (rows 0..M-1 = the M tokens) and the new E tiles (rows 0..M+2), after the
// reader has read this core's old E rows (it pushes cb_e only then); the compute's x copy (cb 17) is dropped.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16, cb_xf = 17, cb_e = 19;

void kernel_main() {
    constexpr uint32_t OTB = get_compile_time_arg_val(0);
#ifndef CONV4M_M
#define CONV4M_M 1
#endif
    constexpr uint32_t CM = CONV4M_M;   // token rows (S89)
    constexpr auto o_a = TensorAccessorArgs<1>();
    constexpr auto e_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const uint32_t i0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(2), OTB);
    const auto ee = TensorAccessor(e_a, get_arg_val<uint32_t>(3), 4096);
    CircularBuffer co(cb_out), ce(cb_e);
    co.wait_front(n);
    ce.wait_front(n);
    const uint32_t op = co.get_read_ptr(), ep = ce.get_read_ptr();
    const uint32_t orb = get_arg_val<uint32_t>(4);   // ink2 S89: 0xFFFFFFFF = whole tiles; else rows orb .. orb+M-1 only
    constexpr uint32_t OROW = OTB / 64, OFACE = OTB / 4;
    for (uint32_t k = 0; k < n; k++) {
        if (orb == 0xFFFFFFFFu) {
            noc_async_write(op + k * OTB, o.get_noc_addr(i0 + k, 0), OTB);
        } else {   // local rows 0 .. M-1 (faces 0 / 1) -> rows orb .. of the shared tile (other streams' rows untouched)
            for (uint32_t h = 0; h < 2; h++) {
                for (uint32_t r = 0; r < CM;) {
                    const uint32_t dr = orb + r, seg = (CM - r) < (16 - (dr & 15)) ? (CM - r) : (16 - (dr & 15));
                    noc_async_write(op + k * OTB + h * OFACE + r * OROW, o.get_noc_addr(i0 + k, (dr >> 4) * 2 * OFACE + h * OFACE + (dr & 15) * OROW), seg * OROW);
                    r += seg;
                }
            }
        }
        noc_async_write(ep + k * 4096, ee.get_noc_addr(i0 + k, 0), 4096);
    }
    noc_async_write_barrier();
    co.pop_front(n);
    ce.pop_front(n);
    CircularBuffer cx(cb_xf);   // the one-token compute's x copy (the reader built E from x itself)
    cx.wait_front(n);
    cx.pop_front(n);
}
