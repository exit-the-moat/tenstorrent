// SPDX-License-Identifier: Apache-2.0
// ink2 S105 Conv4MS writer: the output tiles (rows orb .. orb+SR-1 of the shared tile, or whole tiles) and every
// stream's new E_s tile, after the reader has read this core's old E rows; the compute's x copy (cb 17) is dropped.
// runtime args: i0, n, out, orb (0xFFFFFFFF = whole tiles), then S E addresses.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_out = 16, cb_xf = 17, cb_e = 19;

inline uint32_t roff(uint32_t r, uint32_t ROW, uint32_t FACE) { return (r >> 4) * 2 * FACE + (r & 15) * ROW; }

void kernel_main() {
    constexpr uint32_t OTB = get_compile_time_arg_val(0);
    constexpr uint32_t S = get_compile_time_arg_val(1);
    constexpr uint32_t SR = get_compile_time_arg_val(2);
    constexpr auto o_a = TensorAccessorArgs<3>();
    constexpr auto e_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const uint32_t i0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(2), OTB);
    const uint32_t orb = get_arg_val<uint32_t>(3);
    CircularBuffer co(cb_out), ce(cb_e);
    co.wait_front(n);
    ce.wait_front(n * S);
    const uint32_t op = co.get_read_ptr(), ep = ce.get_read_ptr();
    constexpr uint32_t OROW = OTB / 64, OFACE = OTB / 4;
    for (uint32_t k = 0; k < n; k++) {
        if (orb == 0xFFFFFFFFu) {
            noc_async_write(op + k * OTB, o.get_noc_addr(i0 + k, 0), OTB);
        } else {
            for (uint32_t h = 0; h < 2; h++) {
                for (uint32_t r = 0; r < SR;) {
                    const uint32_t dr = orb + r;
                    uint32_t seg = SR - r;
                    if (seg > 16 - (dr & 15)) seg = 16 - (dr & 15);
                    if (seg > 16 - (r & 15)) seg = 16 - (r & 15);
                    noc_async_write(op + k * OTB + roff(r, OROW, OFACE) + h * OFACE, o.get_noc_addr(i0 + k, roff(dr, OROW, OFACE) + h * OFACE), seg * OROW);
                    r += seg;
                }
            }
        }
        for (uint32_t s = 0; s < S; s++) {
            const auto ee = TensorAccessor(e_a, get_arg_val<uint32_t>(4 + s), 4096);
            noc_async_write(ep + (k * S + s) * 4096, ee.get_noc_addr(i0 + k, 0), 4096);
        }
    }
    noc_async_write_barrier();
    co.pop_front(n);
    ce.pop_front(n * S);
    CircularBuffer cx(cb_xf);
    cx.wait_front(n);
    cx.pop_front(n);
}
