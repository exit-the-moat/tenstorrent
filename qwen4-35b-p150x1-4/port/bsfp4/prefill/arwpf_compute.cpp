// SPDX-License-Identifier: Apache-2.0
// bsfp4 ARES-PF program B compute: out_k[rt, j] = sum_s D[rt, s * NK + k] @ R_s[rt, j] (a diagonal weight tile times the
// source tile scales each row by its softmax weight; HiFi4, fp32 DEST accumulation over s). Compile args: KT, NS, NK.
// Runtime args: nj, j0.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_d = 0, cb_r = 1, cb_o = 16;

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NS = get_compile_time_arg_val(1);
    constexpr uint32_t NK = get_compile_time_arg_val(2);
    const uint32_t nj = get_arg_val<uint32_t>(0), j0 = get_arg_val<uint32_t>(1);
    CircularBuffer cd(cb_d), cr(cb_r), co(cb_o);
    compute_kernel_hw_startup(cb_d, cb_r, cb_o);
    if (nj == 0) return;
    reconfig_data_format(cb_r, cb_d);   // srcA <- in1 (R), srcB <- in0 (D)
    matmul_init(cb_d, cb_r);
    pack_reconfig_data_format(cb_o);
    uint32_t cur = 0xFFFFFFFF;
    for (uint32_t q = 0; q < nj; q++) {
        const uint32_t g = j0 + q, rt = g / KT;
        if (rt != cur) {
            if (cur != 0xFFFFFFFF) cd.pop_front(2 * NS * NK);
            cd.wait_front(2 * NS * NK);
            cur = rt;
        }
        cr.wait_front(NS);
        for (uint32_t k = 0; k < NK; k++) {
            tile_regs_acquire();
            for (uint32_t s = 0; s < NS; s++) {   // D_hi and D_lo
                matmul_tiles(cb_d, cb_r, 2 * (s * NK + k), s, 0);
                matmul_tiles(cb_d, cb_r, 2 * (s * NK + k) + 1, s, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            co.reserve_back(1);
            pack_tile(0, cb_o);
            co.push_back(1);
            tile_regs_release();
        }
        cr.pop_front(NS);
    }
    cd.pop_front(2 * NS * NK);
}
