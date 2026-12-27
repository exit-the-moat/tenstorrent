// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// p3_hc: 110-core fused prefill HC pre compute (4 tiles/DST, hoisted inits, 16-tile bursts, row-cached o_in).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_in = 0, cb_w = 1, cb_ones = 2, cb_o = 3, cb_l = 4, cb_sel = 5, cb_injb = 6;
constexpr uint32_t cb_hrow = 7, cb_sq = 8, cb_r = 9;
constexpr uint32_t cb_out = 16, cb_hw = 17;

template <uint32_t NT>
static FORCE_INLINE void norm_row_in_l1(
    uint32_t INV_N, uint32_t EPS_BITS,
    CircularBuffer& chrow, CircularBuffer& csq, CircularBuffer& c1,
    CircularBuffer& cr, CircularBuffer& cw, CircularBuffer& cout,
    bool already_ready) {

    // Pass A1: sq[0..NT-1] = hrow^2 (4 tiles/DST; overlaps with 16-tile reader bursts when !already_ready)
    mul_tiles_init(cb_hrow, cb_hrow);
    pack_reconfig_data_format(cb_sq);
    for (uint32_t b = 0; b < NT; b += 16) {
        if (!already_ready) chrow.wait_front(b + 16);
        csq.reserve_back(16);
        for (uint32_t c = b; c < b + 16; c += 4) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hrow, cb_hrow, c + k, c + k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
            tile_regs_release();
        }
        csq.push_back(16);
    }

    // Pass A2: ONE DST acquire for sum(sq) @ ones -> mul(1/H) -> add(eps) -> rsqrt -> cb_r
    csq.wait_front(NT);
    cr.reserve_back(1);
    matmul_init(cb_sq, cb_ones, 0);
    pack_reconfig_data_format(cb_r);
    tile_regs_acquire();
    for (uint32_t c = 0; c < NT; c++) matmul_tiles(cb_sq, cb_ones, c, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_N);
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_r);
    tile_regs_release();
    cr.push_back(1);
    csq.pop_front(NT);

    // Pass B1: y[0..NT-1] = hrow * r into cb_sq (ONE hoisted mul_tiles_init!)
    cr.wait_front(1);
    csq.reserve_back(NT);
    mul_tiles_init(cb_hrow, cb_r);
    pack_reconfig_data_format(cb_sq);
    for (uint32_t c = 0; c < NT; c += 4) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hrow, cb_r, c + k, 0, k);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
        tile_regs_release();
    }
    csq.push_back(NT);
    cr.pop_front(1);
    chrow.pop_front(NT);

    // Pass B2: out[0..NT-1] = y * nw in 16-tile bursts (ONE hoisted mul_tiles_init!)
    csq.wait_front(NT);
    mul_tiles_init(cb_sq, cb_w);
    pack_reconfig_data_format(cb_out);
    for (uint32_t b = 0; b < NT; b += 16) {
        cw.wait_front(16);
        cout.reserve_back(16);
        for (uint32_t k0 = 0; k0 < 16; k0 += 4) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_sq, cb_w, b + k0 + k, k0 + k, k);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_out);
            tile_regs_release();
        }
        cout.push_back(16);
        cw.pop_front(16);
    }
    csq.pop_front(NT);
}

void kernel_main() {
    constexpr uint32_t NT       = get_compile_time_arg_val(0);
    constexpr uint32_t INV_N    = get_compile_time_arg_val(1);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(2);
    constexpr uint32_t FUSE_INJ = get_compile_time_arg_val(3);
    constexpr uint32_t WRITE_H  = get_compile_time_arg_val(4);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t u1 = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_hrow, cb_ones, cb_sq);
    CircularBuffer c1(cb_ones), chrow(cb_hrow), csq(cb_sq), cr(cb_r), cw(cb_w), cout(cb_out);
    c1.wait_front(1);

    if constexpr (FUSE_INJ == 1) {
        CircularBuffer cin(cb_in), co(cb_o), cl(cb_l), csel(cb_sel), cinjb(cb_injb), chw(cb_hw);
        csel.wait_front(4);
        uint32_t last_r = 0xFFFFFFFFu;
        for (uint32_t u = u0; u < u1; u++) {
            const uint32_t r = u >> 2;
            const uint32_t j = u & 3;
            const bool new_r = (r != last_r);
            const bool last_of_r = (u + 1 == u1) || (((u + 1) >> 2) != r);
            last_r = r;

            if (new_r) {
                cl.wait_front(1);
                cinjb.reserve_back(4);
                matmul_init(cb_l, cb_sel, 0);
                pack_reconfig_data_format(cb_injb);
                tile_regs_acquire();
                for (uint32_t s = 0; s < 4; s++) matmul_tiles(cb_l, cb_sel, 0, s, s);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t s = 0; s < 4; s++) pack_tile(s, cb_injb);
                tile_regs_release();
                cinjb.push_back(4);
                cl.pop_front(1);
                co.wait_front(NT);
                cinjb.wait_front(4);
            }

            // Phase 0a: cb_sq[0..NT-1] = o_in[r] * inj_b[j] (ONE hoisted mul_tiles_init!)
            csq.reserve_back(NT);
            mul_tiles_init(cb_o, cb_injb);
            pack_reconfig_data_format(cb_sq);
            for (uint32_t c = 0; c < NT; c += 4) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_o, cb_injb, c + k, j, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
                tile_regs_release();
            }
            csq.push_back(NT);

            // Phase 0b: h_new = h_prev + cb_sq in 16-tile bursts (ONE hoisted add_tiles_init!)
            csq.wait_front(NT);
            add_tiles_init(cb_in, cb_sq, false);
            pack_reconfig_data_format(cb_hrow);
            for (uint32_t b = 0; b < NT; b += 16) {
                cin.wait_front(16);
                chrow.reserve_back(16);
                if constexpr (WRITE_H == 1) chw.reserve_back(16);
                for (uint32_t k0 = 0; k0 < 16; k0 += 4) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < 4; k++) add_tiles(cb_in, cb_sq, k0 + k, b + k0 + k, k);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hrow);
                    if constexpr (WRITE_H == 1) {
                        for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hw);
                    }
                    tile_regs_release();
                }
                chrow.push_back(16);
                if constexpr (WRITE_H == 1) chw.push_back(16);
                cin.pop_front(16);
            }
            csq.pop_front(NT);

            chrow.wait_front(NT);
            norm_row_in_l1<NT>(INV_N, EPS_BITS, chrow, csq, c1, cr, cw, cout, true);

            if (last_of_r) {
                cinjb.pop_front(4);
                co.pop_front(NT);
            }
        }
        csel.pop_front(4);
    } else {
        for (uint32_t u = u0; u < u1; u++) {
            norm_row_in_l1<NT>(INV_N, EPS_BITS, chrow, csq, c1, cr, cw, cout, false);
        }
    }
    c1.pop_front(1);
}
