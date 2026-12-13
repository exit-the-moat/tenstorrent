// SPDX-License-Identifier: Apache-2.0
// moecomb_v5_dm.cpp: Fast EP2/ND1 fused weighted gather-combine:
//   - Zeroes cb_rm ONCE at startup -> NEVER issues noc_async_read(zeros) for 0xFFFFFFFF slots!
//   - Compacts each token row's active (non-0xFFFFFFFF) slots to [0 .. n_r-1] once per tr ->
//     computes exact k_max = max_r n_r (on EP2: avg ~5-6 vs 8; padding rows = 0!), passed via cb_ctl!
//   - Double-buffered cb_w (2*K) so NCRISC overlaps job j+1 DRAM reads with job j Phase-2 ELWMUL!
// CTAs: [ROLE, HT, HT_BLK, K, NC] + TensorAccessorArgs(y_rm, back, wt, out)
// Common RTAs: [y_addr, back_addr, wt_addr, out_addr, njobs]; Per-core RTA: [core_id]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_rm = 0, cb_w = 1, cb_back = 2, cb_wt = 3, cb_ctl = 4, cb_out = 16;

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
        CircularBuffer crm(cb_rm), cw(cb_w), cbk(cb_back), cwt(cb_wt), cctl(cb_ctl);

        // Zero entire double-buffered cb_rm ONCE at startup so untouched rows are always finite (0.0 -> finite * 0 = 0)!
        {
            const uint32_t rm_base = crm.get_write_ptr();
            const uint32_t rm_bytes = 2u * HT_BLK * 2048u;
            for (uint32_t z = 0; z < rm_bytes; z += 512u) {
                noc_async_read(zeros, rm_base + z, 512u);
            }
            noc_async_read_barrier();
        }

        cbk.reserve_back(1);
        cwt.reserve_back(1);
        const uint32_t bk_l1 = cbk.get_write_ptr();
        const uint32_t wt_l1 = cwt.get_write_ptr();
        volatile tt_l1_ptr uint32_t* bk_buf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bk_l1);
        volatile tt_l1_ptr uint16_t* wt_buf = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(wt_l1);

        // Compacted per-tr arrays in stack (32 * 8 = 256 entries: 1 KB + 512 B)
        uint32_t c_row[32 * KK];
        uint16_t c_wt[32 * KK];
        uint32_t k_max = KK;
        uint32_t prev_tr = 0xFFFFFFFFu;

        for (uint32_t j = j0; j < j0 + nj; j++) {
            const uint32_t tr = j / NSTRIPS;
            const uint32_t st = j - tr * NSTRIPS;
            const uint32_t col_off = st * STRIP_BYTES;

            if (tr != prev_tr) {
                noc_async_read(b_acc.get_noc_addr(tr), bk_l1, BACK_BYTES);
                noc_async_read(w_acc.get_noc_addr(tr), wt_l1, WT_BYTES);
                noc_async_read_barrier();
                asm volatile("fence" ::: "memory");
                // Compact valid (non-0xFFFFFFFF) entries to [0 .. n_r-1] per row!
                k_max = 0;
                for (uint32_t r = 0; r < 32; r++) {
                    const uint32_t rb = r * KK;
                    uint32_t nr = 0;
                    for (uint32_t k = 0; k < KK; k++) {
                        const uint32_t rv = bk_buf[rb + k];
                        if (rv != 0xFFFFFFFFu) {
                            c_row[rb + nr] = rv;
                            c_wt[rb + nr] = wt_buf[rb + k];
                            nr++;
                        }
                    }
                    if (nr > k_max) k_max = nr;
                    for (uint32_t k = nr; k < KK; k++) {
                        c_row[rb + k] = 0xFFFFFFFFu;
                        c_wt[rb + k] = 0;
                    }
                }
                prev_tr = tr;
            }

            // Send k_max to TRISC via cb_ctl
            cctl.reserve_back(1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cctl.get_write_ptr()) = k_max;
            asm volatile("fence" ::: "memory");
            cctl.push_back(1);

            if (k_max == 0) continue;

            // Always reserve/push fixed stride KK on cb_w (size 2*KK) so ring pointer NEVER wraps mid-job!
            cw.reserve_back(KK);
            const uint32_t w_base = cw.get_write_ptr();
            for (uint32_t k = 0; k < k_max; k++) {
                volatile tt_l1_ptr uint16_t* tw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(w_base + k * 2048);
                for (uint32_t r = 0; r < 16; r++) {
                    const uint16_t w0 = c_wt[r * KK + k];
                    const uint16_t w1 = c_wt[(r + 16) * KK + k];
                    tw[r * 16] = w0;
                    tw[256 + r * 16] = w0;
                    tw[512 + r * 16] = w1;
                    tw[768 + r * 16] = w1;
                }
            }
            asm volatile("fence" ::: "memory");
            cw.push_back(KK);

            // Stream ONLY k_max strips, skipping 0xFFFFFFFF rows completely (ZERO MEM_ZEROS reads!)
            for (uint32_t k = 0; k < k_max; k++) {
                crm.reserve_back(HT_BLK);
                const uint32_t dst = crm.get_write_ptr();
                for (uint32_t r = 0; r < 32; r++) {
                    const uint32_t row = c_row[r * KK + k];
                    if (row != 0xFFFFFFFFu) {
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
            const uint32_t st = j - tr * NSTRIPS;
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
