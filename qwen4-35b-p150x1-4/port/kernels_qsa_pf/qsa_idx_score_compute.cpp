// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_idx_score_compute.cpp v2: 110-core balanced, 2 col-tiles per DEST acquire (all 8 DEST regs!).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_qi  = 0;
constexpr uint32_t cb_kc  = 1;
constexpr uint32_t cb_out = 16;

void kernel_main() {
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(0);

    const uint32_t start_m = get_common_arg_val<uint32_t>(0);
    const uint32_t Ct      = get_common_arg_val<uint32_t>(1);

    const uint32_t nrt = get_arg_val<uint32_t>(0);
    if (nrt == 0) return;

    compute_kernel_hw_startup(cb_qi, cb_kc, cb_out);
    matmul_init(cb_qi, cb_kc, /*transpose=*/1);
    CircularBuffer cqi(cb_qi), ckc(cb_kc), cout(cb_out);

    for (uint32_t i = 0; i < nrt; i++) {
#ifdef QSA_IDX_SP2
        const uint32_t packed = get_arg_val<uint32_t>(1 + i);
        const uint32_t lt    = packed & 0xFFu;
        const uint32_t ct_lo = (packed >> 8) & 0xFFu;
        const uint32_t ct_hi = (packed >> 16) & 0xFFu;
        // For start_m % 128 == 0, ct_act(2*lt) == ct_act(2*lt + 1) for all lt!
        const uint32_t rt    = (lt << 1);
#else
        const uint32_t rt    = get_arg_val<uint32_t>(1 + i);
        const uint32_t ct_lo = 0u;
        const uint32_t ct_hi = Ct;
#endif
        const uint32_t max_p = start_m + (rt << 5) + 31u;
        const uint32_t max_nb = (max_p + 1u) >> 2;
        uint32_t ct_act = (max_nb + 31u) >> 5;
        if (ct_act > Ct) ct_act = Ct;
        const uint32_t ct_end = (ct_hi < ct_act) ? ct_hi : ct_act;
        if (ct_lo >= ct_end) continue;
        const uint32_t ct_pairs = (ct_end - ct_lo + 1u) >> 1;

        cqi.wait_front(16);
        for (uint32_t cp = 0; cp < ct_pairs; cp++) {
            ckc.wait_front(8);
            cout.reserve_back(2);

            tile_regs_acquire();
            for (uint32_t h = 0; h < 4; h++) {
                for (uint32_t k = 0; k < 4; k++) {
                    matmul_tiles(cb_qi, cb_kc, h * 4 + k, k, h);
                    matmul_tiles(cb_qi, cb_kc, h * 4 + k, 4 + k, 4 + h);
                }
            }
            relu_tile_init();
            for (uint32_t d = 0; d < 8; d++) relu_tile(d);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(2, 3, 2);
            add_binary_tile(0, 2, 0);
            add_binary_tile(4, 5, 4);
            add_binary_tile(6, 7, 6);
            add_binary_tile(4, 6, 4);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, SCALE_BITS);
            mul_unary_tile(4, SCALE_BITS);
            tile_regs_commit();

            tile_regs_wait();
            pack_tile(0, cb_out, 0);
            pack_tile(4, cb_out, 1);
            tile_regs_release();

            cout.push_back(2);
            ckc.pop_front(8);
        }
        cqi.pop_front(16);
    }
}
