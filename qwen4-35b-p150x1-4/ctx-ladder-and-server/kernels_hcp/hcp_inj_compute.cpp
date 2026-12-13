// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// p3_hc: 110-core pipelined standalone prefill inject compute: h_new = h + inj_v * out.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in = 0, cb_o = 1, cb_l = 2, cb_sel = 3, cb_injb = 4, cb_tmp = 5, cb_out = 16;

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    const uint32_t u0     = get_arg_val<uint32_t>(0);
    const uint32_t u1     = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_l, cb_sel, cb_injb);
    CircularBuffer cin(cb_in), co(cb_o), cl(cb_l), csel(cb_sel), cinjb(cb_injb), ctmp(cb_tmp), cout(cb_out);
    constexpr uint32_t HALF_NT = NT / 2;

    csel.wait_front(4);
    for (uint32_t u = u0; u < u1; u++) {
        cl.wait_front(1);
        cinjb.reserve_back(4);
        matmul_init(cb_l, cb_sel, 0);
        pack_reconfig_data_format(cb_injb);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; j++) matmul_tiles(cb_l, cb_sel, 0, j, j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_injb);
        tile_regs_release();
        cinjb.push_back(4);
        cl.pop_front(1);

        co.wait_front(HALF_NT);
        cinjb.wait_front(4);
        for (uint32_t j = 0; j < 4; j++) {
            for (uint32_t b = 0; b < HALF_NT; b += 8) {
                ctmp.reserve_back(8);
                mul_tiles_init(cb_o, cb_injb);
                pack_reconfig_data_format(cb_tmp);
                for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_o, cb_injb, b + k0 + k, j, k);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_tmp);
                    tile_regs_release();
                }
                ctmp.push_back(8);

                cin.wait_front(8);
                ctmp.wait_front(8);
                cout.reserve_back(8);
                add_tiles_init(cb_in, cb_tmp, false);
                pack_reconfig_data_format(cb_out);
                for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < 4; k++) add_tiles(cb_in, cb_tmp, k0 + k, k0 + k, k);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_out);
                    tile_regs_release();
                }
                cout.push_back(8);
                cin.pop_front(8);
                ctmp.pop_front(8);
            }
        }
        cinjb.pop_front(4);
        co.pop_front(HALF_NT);
    }
    csel.pop_front(4);
}
