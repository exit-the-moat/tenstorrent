// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_qkv_prep_compute.cpp v2: 2x-finer half-split + direct out-of-order pack for non-rotary d=2..DT-1!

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

constexpr uint32_t cb_in8   = 0;
constexpr uint32_t cb_in4   = 1;
constexpr uint32_t cb_cs    = 2;
constexpr uint32_t cb_qn    = 3;
constexpr uint32_t cb_kn    = 4;
constexpr uint32_t cb_iqn   = 5;
constexpr uint32_t cb_ones  = 6;
constexpr uint32_t cb_sq8   = 7;
constexpr uint32_t cb_sq4   = 8;
constexpr uint32_t cb_r     = 9;
constexpr uint32_t cb_rot   = 10;
constexpr uint32_t cb_tmp4  = 11;
constexpr uint32_t cb_out8  = 16;
constexpr uint32_t cb_vb16  = 17;
constexpr uint32_t cb_kb16  = 18;
constexpr uint32_t cb_qiout = 19;

template <uint32_t DT, uint32_t INV_N_BITS, uint32_t EPS_BITS, bool ALSO_KB16>
FORCE_INLINE void norm_rope_head(
    uint32_t cb_in,
    uint32_t cb_w,
    uint32_t cb_sq,
    uint32_t cb_out) {
    CircularBuffer cin(cb_in), csq(cb_sq), cr(cb_r), crot(cb_rot), ctmp(cb_tmp4), cout(cb_out);

    cin.wait_front(DT);
    csq.reserve_back(DT);
    reconfig_data_format(cb_in, cb_in);
    mul_tiles_init(cb_in, cb_in);
    pack_reconfig_data_format(cb_sq);
    tile_regs_acquire();
    for (uint32_t d = 0; d < DT; d++) mul_tiles(cb_in, cb_in, d, d, d);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < DT; d++) pack_tile(d, cb_sq, d);
    tile_regs_release();
    csq.push_back(DT);

    csq.wait_front(DT);
    cr.reserve_back(1);
    reconfig_data_format(cb_ones, cb_sq);
    matmul_init(cb_sq, cb_ones, 0);
    tile_regs_acquire();
    for (uint32_t d = 0; d < DT; d++) matmul_tiles(cb_sq, cb_ones, d, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_N_BITS);
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_r, 0);
    tile_regs_release();
    cr.push_back(1);
    csq.pop_front(DT);

    cr.wait_front(1);
    csq.reserve_back(DT);
    reconfig_data_format(cb_in, cb_r);
    mul_tiles_init(cb_in, cb_r);
    tile_regs_acquire();
    for (uint32_t d = 0; d < DT; d++) mul_tiles(cb_in, cb_r, d, 0, d);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < DT; d++) pack_tile(d, cb_sq, d);
    tile_regs_release();
    csq.push_back(DT);
    cr.pop_front(1);
    cin.pop_front(DT);

    csq.wait_front(DT);
    crot.reserve_back(2);
    cout.reserve_back(DT);
    if constexpr (ALSO_KB16) cb_reserve_back(cb_kb16, DT);
    reconfig_data_format(cb_sq, cb_w);
    mul_tiles_init(cb_sq, cb_w);
    tile_regs_acquire();
    for (uint32_t d = 0; d < DT; d++) mul_tiles(cb_sq, cb_w, d, d, d);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rot, 0);
    pack_tile(1, cb_rot, 1);
    pack_reconfig_data_format(cb_out);
    for (uint32_t d = 2; d < DT; d++) pack_tile<true>(d, cb_out, d);
    if constexpr (ALSO_KB16) {
        pack_reconfig_data_format(cb_kb16);
        for (uint32_t d = 2; d < DT; d++) pack_tile<true>(d, cb_kb16, d);
    }
    tile_regs_release();
    crot.push_back(2);
    csq.pop_front(DT);

    crot.wait_front(2);
    ctmp.reserve_back(4);
    mul_tiles_init(cb_rot, cb_cs);
    pack_reconfig_data_format(cb_tmp4);
    tile_regs_acquire();
    mul_tiles(cb_rot, cb_cs, 0, 0, 0);
    mul_tiles(cb_rot, cb_cs, 1, 2, 1);
    mul_tiles(cb_rot, cb_cs, 1, 1, 2);
    mul_tiles(cb_rot, cb_cs, 0, 3, 3);
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_tmp4, j);
    tile_regs_release();
    ctmp.push_back(4);
    crot.pop_front(2);

    ctmp.wait_front(4);
    tile_regs_acquire();
    sub_tiles_init(cb_tmp4, cb_tmp4);
    sub_tiles(cb_tmp4, cb_tmp4, 0, 1, 0);
    add_tiles_init(cb_tmp4, cb_tmp4);
    add_tiles(cb_tmp4, cb_tmp4, 2, 3, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_out);
    pack_tile<true>(0, cb_out, 0);
    pack_tile<true>(1, cb_out, 1);
    if constexpr (ALSO_KB16) {
        pack_reconfig_data_format(cb_kb16);
        pack_tile<true>(0, cb_kb16, 0);
        pack_tile<true>(1, cb_kb16, 1);
    }
    tile_regs_release();
    cout.push_back(DT);
    if constexpr (ALSO_KB16) cb_push_back(cb_kb16, DT);
    ctmp.pop_front(4);
}

void kernel_main() {
    constexpr uint32_t NH       = get_compile_time_arg_val(0);
    constexpr uint32_t NKV      = get_compile_time_arg_val(1);
    constexpr uint32_t IDXH     = get_compile_time_arg_val(2);
    constexpr uint32_t INV256   = get_compile_time_arg_val(3);
    constexpr uint32_t INV128   = get_compile_time_arg_val(4);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(5);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    if (nu == 0) return;

    constexpr uint32_t NH_H   = NH >> 1;
    constexpr uint32_t IDXH_H = IDXH >> 1;

    compute_kernel_hw_startup(cb_in8, cb_in8, cb_out8);
    CircularBuffer cin8(cb_in8), ccs(cb_cs), cqn(cb_qn), ckn(cb_kn), ciqn(cb_iqn), c1(cb_ones);
    CircularBuffer cout8(cb_out8), cvb16(cb_vb16);

    cqn.wait_front(8);
    ckn.wait_front(8);
    ciqn.wait_front(4);
    c1.wait_front(1);

    for (uint32_t i = 0; i < nu; i++) {
        const uint32_t half = (u0 + i) & 1u;
        const uint32_t g_cnt = (NKV == 1) ? (half == 0u ? 1u : 0u) : (NKV >> 1);
        ccs.wait_front(4);

        for (uint32_t g = 0; g < g_cnt; g++) {
            cin8.wait_front(8);
            cout8.reserve_back(8);
            cvb16.reserve_back(8);
            reconfig_data_format_srca(cb_in8);
            copy_tile_init(cb_in8);
            tile_regs_acquire();
            for (uint32_t d = 0; d < 8; d++) copy_tile(cb_in8, d, d);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_out8);
            for (uint32_t d = 0; d < 8; d++) pack_tile(d, cb_out8, d);
            pack_reconfig_data_format(cb_vb16);
            for (uint32_t d = 0; d < 8; d++) pack_tile(d, cb_vb16, d);
            tile_regs_release();
            cout8.push_back(8);
            cvb16.push_back(8);
            cin8.pop_front(8);

            norm_rope_head<8, INV256, EPS_BITS, true>(cb_in8, cb_kn, cb_sq8, cb_out8);
        }

        for (uint32_t h = 0; h < NH_H; h++) {
            norm_rope_head<8, INV256, EPS_BITS, false>(cb_in8, cb_qn, cb_sq8, cb_out8);
        }

        for (uint32_t h = 0; h < IDXH_H; h++) {
            norm_rope_head<4, INV128, EPS_BITS, false>(cb_in4, cb_iqn, cb_sq4, cb_qiout);
        }

        ccs.pop_front(4);
    }

    cqn.pop_front(8);
    ckn.pop_front(8);
    ciqn.pop_front(4);
    c1.pop_front(1);
}
