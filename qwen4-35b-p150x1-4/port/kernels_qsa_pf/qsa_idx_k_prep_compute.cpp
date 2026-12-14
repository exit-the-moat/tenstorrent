// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_idx_k_prep_compute.cpp: FPU mean4 (via 4 sparse 0.25 matrices M0..M3) + RMSNorm(ikn) + ROT=64 block RoPE.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_ki   = 0;
constexpr uint32_t cb_cs   = 1;
constexpr uint32_t cb_avg  = 2;
constexpr uint32_t cb_ikn  = 3;
constexpr uint32_t cb_ones = 4;
constexpr uint32_t cb_pool = 5;
constexpr uint32_t cb_sq   = 6;
constexpr uint32_t cb_r    = 7;
constexpr uint32_t cb_xw   = 8;
constexpr uint32_t cb_tmp  = 9;
constexpr uint32_t cb_out  = 16;

void kernel_main() {
    constexpr uint32_t INV128   = get_compile_time_arg_val(0);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(1);
    const uint32_t nort = get_arg_val<uint32_t>(0);
    if (nort == 0) return;

    compute_kernel_hw_startup(cb_avg, cb_ki, cb_out);
    CircularBuffer cki(cb_ki), ccs(cb_cs), cavg(cb_avg), cikn(cb_ikn), c1(cb_ones);
    CircularBuffer cpool(cb_pool), csq(cb_sq), cr(cb_r), cxw(cb_xw), ctmp(cb_tmp), cout(cb_out);

    cavg.wait_front(4);
    cikn.wait_front(4);
    c1.wait_front(1);

    for (uint32_t i = 0; i < nort; i++) {
        cki.wait_front(16);
        cpool.reserve_back(4);
        reconfig_data_format(cb_ki, cb_avg);
        matmul_init(cb_avg, cb_ki, 0);
        pack_reconfig_data_format(cb_pool);
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; d++) {
            for (uint32_t j = 0; j < 4; j++) {
                matmul_tiles(cb_avg, cb_ki, j, j * 4 + d, d);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; d++) pack_tile(d, cb_pool, d);
        tile_regs_release();
        cpool.push_back(4);
        cki.pop_front(16);

        cpool.wait_front(4);
        csq.reserve_back(4);
        reconfig_data_format(cb_pool, cb_pool);
        mul_tiles_init(cb_pool, cb_pool);
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; d++) mul_tiles(cb_pool, cb_pool, d, d, d);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; d++) pack_tile(d, cb_sq, d);
        tile_regs_release();
        csq.push_back(4);

        csq.wait_front(4);
        cr.reserve_back(1);
        matmul_init(cb_sq, cb_ones, 0);
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; d++) matmul_tiles(cb_sq, cb_ones, d, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV128);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_r, 0);
        tile_regs_release();
        cr.push_back(1);
        csq.pop_front(4);

        cr.wait_front(1);
        csq.reserve_back(4);
        mul_tiles_init(cb_pool, cb_r);
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; d++) mul_tiles(cb_pool, cb_r, d, 0, d);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; d++) pack_tile(d, cb_sq, d);
        tile_regs_release();
        csq.push_back(4);
        cr.pop_front(1);
        cpool.pop_front(4);

        csq.wait_front(4);
        cxw.reserve_back(4);
        mul_tiles_init(cb_sq, cb_ikn);
        tile_regs_acquire();
        for (uint32_t d = 0; d < 4; d++) mul_tiles(cb_sq, cb_ikn, d, d, d);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; d++) pack_tile(d, cb_xw, d);
        tile_regs_release();
        cxw.push_back(4);
        csq.pop_front(4);

        ccs.wait_front(4);
        cxw.wait_front(4);
        ctmp.reserve_back(4);
        mul_tiles_init(cb_xw, cb_cs);
        tile_regs_acquire();
        mul_tiles(cb_xw, cb_cs, 0, 0, 0);
        mul_tiles(cb_xw, cb_cs, 1, 2, 1);
        mul_tiles(cb_xw, cb_cs, 1, 1, 2);
        mul_tiles(cb_xw, cb_cs, 0, 3, 3);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_tmp, j);
        tile_regs_release();
        ctmp.push_back(4);
        ccs.pop_front(4);

        ctmp.wait_front(4);
        cout.reserve_back(4);
        tile_regs_acquire();
        sub_tiles_init(cb_tmp, cb_tmp);
        sub_tiles(cb_tmp, cb_tmp, 0, 1, 0);
        add_tiles_init(cb_tmp, cb_tmp);
        add_tiles(cb_tmp, cb_tmp, 2, 3, 1);
        copy_tile_init(cb_xw);
        copy_tile(cb_xw, 2, 2);
        copy_tile(cb_xw, 3, 3);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < 4; d++) pack_tile(d, cb_out, d);
        tile_regs_release();
        cout.push_back(4);
        ctmp.pop_front(4);
        cxw.pop_front(4);
    }

    cavg.pop_front(4);
    cikn.pop_front(4);
    c1.pop_front(1);
}
