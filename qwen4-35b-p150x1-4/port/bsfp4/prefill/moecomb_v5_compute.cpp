// SPDX-License-Identifier: Apache-2.0
// moecomb_v5_compute.cpp: Variable k_max tilize + HiFi2 fp32-DEST ELWMUL+COL combine (2x faster FPU, exact bf16*bf16!).
// CTAs: [HT, HT_BLK, K, NC]; Common RTA: [njobs]; Per-core RTA: [core_id]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tilize.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_rm = 0, cb_w = 1, cb_ctl = 4, cb_tile = 24, cb_out = 16;

inline uint32_t read_kmax() {
    uint32_t v = 0;
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_ctl).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        v = p[0];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, v);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, v);
    }));
    MATH(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    PACK(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    return v;
}

void kernel_main() {
    constexpr uint32_t HT_BLK = get_compile_time_arg_val(1);
    constexpr uint32_t KK = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);

    const uint32_t njobs = get_common_arg_val<uint32_t>(0);
    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t per = njobs / NC;
    const uint32_t rem = njobs - per * NC;
    const uint32_t nj = per + (me < rem ? 1u : 0u);
    if (nj == 0) return;

    CircularBuffer crm(cb_rm), cw(cb_w), cctl(cb_ctl), ct(cb_tile), cout(cb_out);
    compute_kernel_hw_startup(cb_rm, cb_tile);

    for (uint32_t j = 0; j < nj; j++) {
        cctl.wait_front(1);
        const uint32_t k_max = read_kmax();
        cctl.pop_front(1);

        if (k_max == 0) {
            pack_reconfig_data_format(cb_out);
            for (uint32_t g = 0; g < HT_BLK; g += 4) {
                tile_regs_acquire();
                tile_regs_commit();
                cout.reserve_back(4);
                tile_regs_wait();
                pack_tile(0, cb_out);
                pack_tile(1, cb_out);
                pack_tile(2, cb_out);
                pack_tile(3, cb_out);
                tile_regs_release();
                cout.push_back(4);
            }
            continue;
        }

        // Phase 1: Tilize ONLY k_max active strips into cb_tile (always aligned to base by padding KK - k_max!)
        tilize_init(cb_rm, HT_BLK, cb_tile);
        for (uint32_t k = 0; k < k_max; k++) {
            crm.wait_front(HT_BLK);
            ct.reserve_back(HT_BLK);
            tilize_block(cb_rm, HT_BLK, cb_tile);
            ct.push_back(HT_BLK);
            crm.pop_front(HT_BLK);
        }
        tilize_uninit(cb_rm, cb_tile);

        // Phase 2: Weighted sum over k=0..k_max-1 directly in fp32 DEST via HiFi2 ELWMUL+COL acc_to_dest=1
        ct.wait_front(k_max * HT_BLK);
        cw.wait_front(KK);
        UNPACK((llk_unpack_AB_init<BroadcastType::COL>(cb_tile, cb_w)));
        MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MathFidelity::HiFi2>(
            cb_tile, cb_w, 1)));
        pack_reconfig_data_format(cb_out);
        for (uint32_t g = 0; g < HT_BLK; g += 4) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < k_max; k++) {
                for (uint32_t u = 0; u < 4; u++) {
                    UNPACK((llk_unpack_AB<BroadcastType::COL>(cb_tile, cb_w, k * HT_BLK + g + u, k)));
                    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::COL, true, MathFidelity::HiFi2>(
                        cb_tile, cb_w, u, false)));
                }
            }
            tile_regs_commit();
            cout.reserve_back(4);
            tile_regs_wait();
            pack_tile(0, cb_out);
            pack_tile(1, cb_out);
            pack_tile(2, cb_out);
            pack_tile(3, cb_out);
            tile_regs_release();
            cout.push_back(4);
        }
        ct.pop_front(k_max * HT_BLK);
        cw.pop_front(KK);
        if (k_max < KK) {
            // Re-align cb_tile fifo_rd/wr_ptr back to base (zero data movement, prevents wrap-around!)
            const uint32_t pad = (KK - k_max) * HT_BLK;
            ct.reserve_back(pad);
            ct.push_back(pad);
            ct.wait_front(pad);
            ct.pop_front(pad);
        }
    }
}
