// SPDX-License-Identifier: Apache-2.0
// ink2 S124 ConvPF compute: out_t = sum_k x_{t-k} (*) w_{3-k} per channel, as 8 accumulating tile matmuls
// x_{t-k} @ diag(hi_k) + x_{t-k} @ diag(lo_k) (w = hi + lo, both bf16: the bf16 x bf16 products are exact at HiFi4,
// fp32 dest), packed bf16. Runtime args: number of channel tiles of this core.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in = 0, cb_w = 1, cb_out = 16;

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t DYN = get_compile_time_arg_val(1);    // S132: + diag(dyn_k) @ x_{t-k} + x @ I, then * C3
    constexpr uint32_t C3 = get_compile_time_arg_val(2);     // fp32 bits of 1/3
    constexpr uint32_t NW = DYN ? 9 : 8;
    const uint32_t nch = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_in, cb_w, cb_out);
    reconfig_data_format<SrcOrder::Reverse>(cb_in, cb_w);
    pack_reconfig_data_format(cb_out);
    matmul_init(cb_in, cb_w, 0);
    if constexpr (DYN) binop_with_scalar_tile_init();
    CircularBuffer ci(cb_in), cw(cb_w), co(cb_out), cy(4);
    for (uint32_t c = 0; c < nch; c++) {
        cw.wait_front(NW);
        for (uint32_t t = 0; t < MT; t++) {
            ci.wait_front(4);
            co.reserve_back(1);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) {
                matmul_tiles(cb_in, cb_w, k, 2 * k, 0);
                matmul_tiles(cb_in, cb_w, k, 2 * k + 1, 0);
            }
            if constexpr (DYN) {
                cy.wait_front(4);
                for (uint32_t k = 0; k < 4; k++) matmul_tiles(4, cb_in, k, k, 0);   // rows scaled by the token's tap
                matmul_tiles(cb_in, cb_w, 0, 8, 0);                                 // + x (identity)
                cy.pop_front(4);
                mul_unary_tile(0, C3);                                              // / 3 (fp32, as the eager op)
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            co.push_back(1);
            ci.pop_front(4);
        }
        cw.pop_front(NW);
    }
}
