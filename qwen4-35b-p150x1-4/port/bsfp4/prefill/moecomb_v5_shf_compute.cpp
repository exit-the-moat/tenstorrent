// SPDX-License-Identifier: Apache-2.0
// moecomb_v5_shf_compute.cpp: Variable k_max tilize + fp32-DEST ELWMUL+COL combine + fused sh_o * sigmoid(sh_g) add!
// CTAs: [HT, HT_BLK, K, NC]; Common RTA: [njobs]; Per-core RTA: [core_id]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_rm = 0, cb_w = 1, cb_ctl = 4, cb_sho = 5, cb_shg = 6, cb_shgw = 7, cb_tile = 24, cb_out = 16;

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
#ifdef PFG_TOPO_RTA
    const uint32_t lo_w = get_arg_val<uint32_t>(1);
    const uint32_t hi_w = get_arg_val<uint32_t>(2);
    const uint32_t wtot = get_arg_val<uint32_t>(3);
    const uint32_t j0 = (njobs * lo_w) / wtot;
    const uint32_t nj = (njobs * hi_w) / wtot - j0;
#else
    const uint32_t per = njobs / NC;
    const uint32_t rem = njobs - per * NC;
    const uint32_t nj = per + (me < rem ? 1u : 0u);
#endif
    if (nj == 0) return;

    CircularBuffer crm(cb_rm), cw(cb_w), cctl(cb_ctl), csho(cb_sho), cshg(cb_shg), cshgw(cb_shgw), ct(cb_tile), cout(cb_out);
    compute_kernel_hw_startup(cb_rm, cb_tile);

    for (uint32_t j = 0; j < nj; j++) {
        // Compute cb_shgw = sigmoid(cb_shg) (1 tile -> 0.05 us!)
        cshg.wait_front(1);
        cshgw.reserve_back(1);
        copy_tile_init(cb_shg);
        pack_reconfig_data_format(cb_shgw);
        tile_regs_acquire();
        copy_tile(cb_shg, 0, 0);
        sigmoid_tile_init();
        sigmoid_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_shgw);
        tile_regs_release();
        cshgw.push_back(1);
        cshg.pop_front(1);

        cctl.wait_front(1);
        const uint32_t k_max = read_kmax();
        cctl.pop_front(1);

        // Phase 1: Tilize ONLY k_max active strips into cb_tile
        if (k_max > 0) {
            tilize_init(cb_rm, HT_BLK, cb_tile);
            for (uint32_t k = 0; k < k_max; k++) {
                crm.wait_front(HT_BLK);
                ct.reserve_back(HT_BLK);
                tilize_block(cb_rm, HT_BLK, cb_tile);
                ct.push_back(HT_BLK);
                crm.pop_front(HT_BLK);
            }
            tilize_uninit(cb_rm, cb_tile);
        }

        // Phase 2: Accumulate sh_o * sigmoid(sh_g) + sum_{k<k_max} y_tile[k] * w[k] in fp32 DEST!
        cshgw.wait_front(1);
        csho.wait_front(HT_BLK);
        if (k_max > 0) {
            ct.wait_front(k_max * HT_BLK);
            cw.wait_front(KK);
        }
#ifdef MOECOMB_LOFI
        constexpr MathFidelity MF = MathFidelity::LoFi;
#else
        constexpr MathFidelity MF = MathFidelity::HiFi2;
#endif
#ifdef MOECOMB_SHO_BF8
        reconfig_data_format(cb_sho, cb_shgw);
#endif
        UNPACK((llk_unpack_AB_init<BroadcastType::COL>(cb_sho, cb_shgw)));
        MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MF>(
            cb_sho, cb_shgw, 1)));
        pack_reconfig_data_format(cb_out);
#ifdef MOECOMB_BF16_DEST
        constexpr uint32_t DSTEP = 8;
#else
        constexpr uint32_t DSTEP = 4;
#endif
        for (uint32_t g = 0; g < HT_BLK; g += DSTEP) {
            tile_regs_acquire();
#ifdef MOECOMB_SHO_BF8
            if (k_max > 0 && g > 0) reconfig_data_format(cb_sho, cb_shgw);
#endif
            for (uint32_t u = 0; u < DSTEP; u++) {
                UNPACK((llk_unpack_AB<BroadcastType::COL>(cb_sho, cb_shgw, g + u, 0)));
                MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::COL, true, MF>(
                    cb_sho, cb_shgw, u, false)));
            }
            if (k_max > 0) {
#ifdef MOECOMB_SHO_BF8
                reconfig_data_format(cb_tile, cb_w);
#endif
                for (uint32_t k = 0; k < k_max; k++) {
                    for (uint32_t u = 0; u < DSTEP; u++) {
                        UNPACK((llk_unpack_AB<BroadcastType::COL>(cb_tile, cb_w, k * HT_BLK + g + u, k)));
                        MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::COL, true, MF>(
                            cb_tile, cb_w, u, false)));
                    }
                }
            }
            tile_regs_commit();
            cout.reserve_back(DSTEP);
            tile_regs_wait();
            for (uint32_t u = 0; u < DSTEP; u++) {
                pack_tile(u, cb_out);
            }
            tile_regs_release();
            cout.push_back(DSTEP);
        }
#ifdef MOECOMB_SHO_BF8
        if (k_max == 0) reconfig_data_format(cb_shg, cb_shg);
#endif
        csho.pop_front(HT_BLK);
        cshgw.pop_front(1);
        if (k_max > 0) {
            ct.pop_front(k_max * HT_BLK);
            cw.pop_front(KK);
            if (k_max < KK) {
                const uint32_t pad = (KK - k_max) * HT_BLK;
                ct.reserve_back(pad);
                ct.push_back(pad);
                ct.wait_front(pad);
                ct.pop_front(pad);
            }
        }
    }
}
