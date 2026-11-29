// SPDX-License-Identifier: Apache-2.0
// ink2 conv4d: dynamic taps: out = (x*(S3+D0) + h1*(S2+D1) + h2*(S1+D2) + h3*(S0+D3) + x) / 3 (Inkling global k / v
// sconv, same op order as the reference), S = static rows (t3 = lag 0), D = the expanded head scalars (cb 8..11).
// ink2: fused 4-tap causal short conv, compute: out = x*T3 + h1*T2 + h2*T1 + h3*T0 in fp32 on the SFPU (taps arrive
// pre-scaled by the caller, e.g. 1/sqrt(5) with +1 folded into T3), plus x copied to an fp32 tile (the new h1).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_h1 = 1, cb_h2 = 2, cb_h3 = 3, cb_t0 = 4, cb_t1 = 5, cb_t2 = 6, cb_t3 = 7, cb_out = 16,
                   cb_xf = 17;

uint32_t g_k = 0;  // tile index within the CBs (all n tiles are resident)
inline void copy_in(uint32_t cb, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, g_k, dst);
}

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_h1, cb_h1, cb_out);
    for (uint32_t c = cb_x; c <= cb_t3 + 4; c++) {
        CircularBuffer(c).wait_front(n);
    }
    constexpr uint32_t cb_d0 = 8;
    const uint32_t seq[4] = {cb_x, cb_h1, cb_h2, cb_h3};
    const uint32_t tap[4] = {cb_t3, cb_t2, cb_t1, cb_t0};
    for (uint32_t k = 0; k < n; k++) {
        g_k = k;
        CircularBuffer(cb_out).reserve_back(1);
        CircularBuffer(cb_xf).reserve_back(1);
        tile_regs_acquire();
        for (uint32_t lag = 0; lag < 4; lag++) {
            const uint32_t a = lag == 0 ? 0 : 1;
            copy_in(seq[lag], a);
            copy_in(tap[lag], 2);
            copy_in(cb_d0 + lag, 3);
            add_binary_tile_init();
            add_binary_tile(2, 3, 2);
            mul_binary_tile_init();
            mul_binary_tile(a, 2, a);
            if (lag) {
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
        }
        copy_in(cb_x, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x3EAAAAABu);                                  // 1 / 3 (fp32)
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        pack_reconfig_data_format(cb_xf);
        pack_tile(1, cb_xf);
        tile_regs_release();
        CircularBuffer(cb_out).push_back(1);
        CircularBuffer(cb_xf).push_back(1);
    }
    for (uint32_t c = cb_x; c <= cb_t3 + 4; c++) {
        CircularBuffer(c).pop_front(n);
    }
}
