// SPDX-License-Identifier: Apache-2.0
// moecomb_dm.cpp: Fused K-slot weighted gather-combine from y_rm [N, H] bf16 RM -> out [1, 1, C, H] bf16 TILE.
// Replaces 8x slice + 8x embedding + 8x slice + 8x multiply + 7x add (~35 ops/layer) with one 110-core program.
// Job = (tr, st) where tr in [0, C/32), st in [0, HT/HT_BLK).
// CTAs: [ROLE, HT, HT_BLK, K, NC] + TensorAccessorArgs(y_rm, back, wt, out)
// Common RTAs: [y_addr, back_addr, wt_addr, out_addr, njobs]; Per-core RTA: [core_id]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_rm = 0, cb_w = 1, cb_back = 2, cb_wt = 3, cb_out = 16;

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t HT_ = get_compile_time_arg_val(1);
    constexpr uint32_t HT_BLK = get_compile_time_arg_val(2);
    constexpr uint32_t KK = get_compile_time_arg_val(3);
    constexpr uint32_t NC = get_compile_time_arg_val(4);
    constexpr uint32_t NSTRIPS = HT_ / HT_BLK;
    constexpr uint32_t ROW_BYTES = HT_ * 64;
    constexpr uint32_t STRIP_BYTES = HT_BLK * 64;
    constexpr uint32_t BACK_BYTES = 32 * KK * 4;
    constexpr uint32_t WT_BYTES = 32 * KK * 2;

    constexpr auto y_a = TensorAccessorArgs<5>();
    constexpr auto b_a = TensorAccessorArgs<y_a.next_compile_time_args_offset()>();
    constexpr auto w_a = TensorAccessorArgs<b_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();

    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t njobs = get_common_arg_val<uint32_t>(4);
    const uint32_t me = get_arg_val<uint32_t>(0);

    const uint32_t per = njobs / NC;
    const uint32_t rem = njobs - per * NC;
    const uint32_t nj = per + (me < rem ? 1u : 0u);
    const uint32_t j0 = me * per + (me < rem ? me : rem);
    if (nj == 0) return;

    if constexpr (ROLE == 0) {
        const auto y_acc = TensorAccessor(y_a, y_addr, ROW_BYTES);
        const auto b_acc = TensorAccessor(b_a, b_addr, BACK_BYTES);
        const auto w_acc = TensorAccessor(w_a, w_addr, WT_BYTES);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        CircularBuffer crm(cb_rm), cw(cb_w), cbk(cb_back), cwt(cb_wt);
        cbk.reserve_back(1);
        cwt.reserve_back(1);
        const uint32_t bk_l1 = cbk.get_write_ptr();
        const uint32_t wt_l1 = cwt.get_write_ptr();
        volatile tt_l1_ptr uint32_t* bk_buf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bk_l1);
        volatile tt_l1_ptr uint16_t* wt_buf = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(wt_l1);
        uint32_t prev_tr = 0xFFFFFFFFu;
        for (uint32_t j = j0; j < j0 + nj; j++) {
            const uint32_t tr = j / NSTRIPS;
            const uint32_t st = j % NSTRIPS;
            const uint32_t col_off = st * STRIP_BYTES;
            if (tr != prev_tr) {
                noc_async_read(b_acc.get_noc_addr(tr), bk_l1, BACK_BYTES);
                noc_async_read(w_acc.get_noc_addr(tr), wt_l1, WT_BYTES);
                noc_async_read_barrier();
                asm volatile("fence" ::: "memory");
                prev_tr = tr;
            }
            // Push K weight tiles (col 0 populated across all 4 faces for BroadcastType::COL)
            cw.reserve_back(KK);
            const uint32_t w_base = cw.get_write_ptr();
            for (uint32_t k = 0; k < KK; k++) {
                volatile tt_l1_ptr uint16_t* tw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(w_base + k * 2048);
                for (uint32_t r = 0; r < 16; r++) {
                    const uint16_t w0 = wt_buf[r * KK + k];
                    const uint16_t w1 = wt_buf[(r + 16) * KK + k];
                    tw[r * 16] = w0;
                    tw[256 + r * 16] = w0;
                    tw[512 + r * 16] = w1;
                    tw[768 + r * 16] = w1;
                }
            }
            asm volatile("fence" ::: "memory");
            cw.push_back(KK);
            // Stream K strips of 32 x STRIP_BYTES
            for (uint32_t k = 0; k < KK; k++) {
                crm.reserve_back(HT_BLK);
                const uint32_t dst = crm.get_write_ptr();
                for (uint32_t r = 0; r < 32; r++) {
                    const uint32_t row = bk_buf[r * KK + k];
                    if (row == 0xFFFFFFFFu) {
                        for (uint32_t z = 0; z < STRIP_BYTES; z += 512) {
                            noc_async_read(zeros, dst + r * STRIP_BYTES + z, 512);
                        }
                    } else {
                        noc_async_read(y_acc.get_noc_addr(row, col_off), dst + r * STRIP_BYTES, STRIP_BYTES);
                    }
                }
                noc_async_read_barrier();
                crm.push_back(HT_BLK);
            }
        }
    } else {
        const auto o_acc = TensorAccessor(o_a, o_addr, 2048);
        CircularBuffer cout(cb_out);
        for (uint32_t j = j0; j < j0 + nj; j++) {
            const uint32_t tr = j / NSTRIPS;
            const uint32_t st = j % NSTRIPS;
            const uint32_t base_tile = tr * HT_ + st * HT_BLK;
            for (uint32_t g = 0; g < HT_BLK; g += 4) {
                cout.wait_front(4);
                const uint32_t src = cout.get_read_ptr();
                for (uint32_t u = 0; u < 4; u++) {
                    noc_async_write(src + u * 2048, o_acc.get_noc_addr(base_tile + g + u), 2048);
                }
                noc_async_writes_flushed();
                cout.pop_front(4);
            }
        }
        noc_async_write_barrier();
    }
}
