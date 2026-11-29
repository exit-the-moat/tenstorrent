// SPDX-License-Identifier: Apache-2.0
// ink2: multi-core argmax over one fp32 logits row lg [1,1,1,V] TILE (row 0 of every tile holds 32 columns:
// face 0 row 0 = columns 0..15, face 1 row 0 = columns 16..31). Data-movement only (one RISC per core).
// Core j scans tiles t0..t0+nt-1 and keeps (key, col): key = order-preserving uint32 image of the fp32 value
// (negative: ~bits, else bits | 0x80000000), ties -> lower column; columns >= VALID are skipped (padded vocab).
// Cores j > 0 write their pair into slot j of the central core's slot array and bump its semaphore 0; the central
// core (j = 0) merges and writes [key, COL0 + col, 0 ...] to out (ROW_MAJOR uint32 [1,1,1,16], one 64-byte page).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0, cb_slot = 1;

void kernel_main() {
    constexpr uint32_t NC = get_compile_time_arg_val(0);
    constexpr uint32_t VALID = get_compile_time_arg_val(1);
    constexpr uint32_t COL0 = get_compile_time_arg_val(2);
    constexpr auto lg_a = TensorAccessorArgs<3>();
    constexpr auto o_a = TensorAccessorArgs<lg_a.next_compile_time_args_offset()>();
    const uint32_t lg_addr = get_arg_val<uint32_t>(0), o_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0 = get_arg_val<uint32_t>(2), nt = get_arg_val<uint32_t>(3), j = get_arg_val<uint32_t>(4);
    const uint32_t cnx = get_arg_val<uint32_t>(5), cny = get_arg_val<uint32_t>(6);
    const auto lg = TensorAccessor(lg_a, lg_addr, 4096);
    const uint32_t buf = CircularBuffer(cb_x).get_write_ptr();
    const uint32_t slots = CircularBuffer(cb_slot).get_write_ptr();   // NC x 16 bytes (same address on every core)
    for (uint32_t k = 0; k < nt; k++) {
        noc_async_read(lg.get_noc_addr(t0 + k, 0), buf + k * 128, 64);
        noc_async_read(lg.get_noc_addr(t0 + k, 1024), buf + k * 128 + 64, 64);
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* v = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    uint32_t best = 0, bcol = 0xFFFFFFFFu;
    for (uint32_t k = 0; k < nt; k++) {
        const uint32_t c0 = (t0 + k) * 32;
        for (uint32_t i = 0; i < 32; i++) {
            const uint32_t col = c0 + i;
            if (col >= VALID) {
                break;
            }
            const uint32_t b = v[k * 32 + i];
            const uint32_t key = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
            if (key > best || bcol == 0xFFFFFFFFu) {
                best = key;
                bcol = col;
            }
        }
    }
    volatile tt_l1_ptr uint32_t* sl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots);
    if (j != 0) {
        sl[j * 4] = best;
        sl[j * 4 + 1] = bcol;
        noc_async_write(slots + j * 16, get_noc_addr(cnx, cny, slots + j * 16), 16);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(cnx, cny, get_semaphore(0)), 1);
        return;
    }
    if constexpr (NC > 1) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), NC - 1);
    }
    for (uint32_t q = 1; q < NC; q++) {
        const uint32_t key = sl[q * 4], col = sl[q * 4 + 1];
        if (col == 0xFFFFFFFFu) {
            continue;
        }
        if (bcol == 0xFFFFFFFFu || key > best || (key == best && col < bcol)) {
            best = key;
            bcol = col;
        }
    }
    // output page: 16 words in this core's x buffer (reused)
    for (uint32_t i = 0; i < 16; i++) {
        v[i] = 0;
    }
    v[0] = best;
    v[1] = COL0 + bcol;
    const auto out = TensorAccessor(o_a, o_addr, 64);
    noc_async_write(buf, out.get_noc_addr(0), 64);
    noc_async_write_barrier();
}
