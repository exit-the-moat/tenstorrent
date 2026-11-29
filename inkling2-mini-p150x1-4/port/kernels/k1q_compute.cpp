// SPDX-License-Identifier: Apache-2.0
// bsfp4 K1a compute: per job (row tile, head), CT tiles: x_c = y_c * S_c (SFPU fp32); s = sum_c (x_c * x_c) @ J
// (the row sum of squares in every column, FPU HiFi4 fp32 DEST); fac = min(thr * rsqrt(s), 1) (Inkling2 L2Clip,
// INK_L2R form); out_c = bf16(x_c * fac). cb_s / cb_x / cb_f / cb_one unpack straight to DEST in fp32.
// Compile args: CT, THR bits. Runtime args: nj.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {
inline void tf32_split() {   // tile 0 = x -> tile 0 = hi (low 13 mantissa bits cleared: exact in tf32), tile 1 = x - hi
#pragma GCC unroll 8
    for (int i = 0; i < 32; i++) {
        sfpi::vFloat x = sfpi::dst_reg[i];
        sfpi::vUInt xb = sfpi::as<sfpi::vUInt>(x);
        xb = xb & 0xFFFFE000;
        sfpi::vFloat hi = sfpi::as<sfpi::vFloat>(xb);
        sfpi::dst_reg[i] = hi;
        sfpi::dst_reg[32 + i] = x - hi;
    }
}
}  // namespace ckernel::sfpu
#endif
inline void split_at(uint32_t d) { MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::tf32_split, d, VectorMode::RC_custom))); }

constexpr uint32_t cb_y = 0, cb_s = 1, cb_j = 2, cb_one = 3, cb_o = 16, cb_x = 24, cb_sq = 25, cb_f = 26;

inline void cp(uint32_t cb, uint32_t i, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, dst);
}

void kernel_main() {
    constexpr uint32_t CT = get_compile_time_arg_val(0);
    constexpr uint32_t THR = get_compile_time_arg_val(1);
    const uint32_t nj = get_arg_val<uint32_t>(0);
    CircularBuffer cy(cb_y), cs(cb_s), cj(cb_j), cn(cb_one), co(cb_o), cx(cb_x), csq(cb_sq), cf(cb_f);
    compute_kernel_hw_startup(cb_y, cb_s, cb_o);
    if (nj == 0) return;
    cj.wait_front(1);
    cn.wait_front(1);
    for (uint32_t q = 0; q < nj; q++) {
        cy.wait_front(CT);
        cs.wait_front(CT);
        cx.reserve_back(CT);
        csq.reserve_back(2 * CT);
        for (uint32_t c = 0; c < CT; c++) {
            tile_regs_acquire();
            cp(cb_y, c, 0);
            cp(cb_s, c, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);      // x
            mul_binary_tile(0, 0, 1);      // x * x
            split_at(1);                   // x * x = hi + lo (dst 1, 2): both exact in the matmul's tf32 operands
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_x);
            pack_tile<true>(0, cb_x, c);
            pack_reconfig_data_format(cb_sq);
            pack_tile<true>(1, cb_sq, 2 * c);
            pack_tile<true>(2, cb_sq, 2 * c + 1);
            tile_regs_release();
        }
        cx.push_back(CT);
        csq.push_back(2 * CT);
        cy.pop_front(CT);
        cs.pop_front(CT);
        csq.wait_front(2 * CT);
        tile_regs_acquire();                // s = sum_c sq_c @ J; fac = min(thr * rsqrt(s), 1)
        reconfig_data_format(cb_j, cb_sq);
        matmul_init(cb_sq, cb_j);
        for (uint32_t c = 0; c < 2 * CT; c++) matmul_tiles(cb_sq, cb_j, c, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, THR);
        cp(cb_one, 0, 1);
        binary_min_tile_init();
        binary_min_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        cf.reserve_back(1);
        pack_reconfig_data_format(cb_f);
        pack_tile(0, cb_f);
        cf.push_back(1);
        tile_regs_release();
        csq.pop_front(2 * CT);
        cx.wait_front(CT);
        cf.wait_front(1);
#ifdef K1_TAU   // global visits: q = bf16(bf16(clip) * tau) (the eager double rounding), tau rows in cb 4
        CircularBuffer ctau(4), cb_(27);
        ctau.wait_front(1);
#endif
        for (uint32_t c = 0; c < CT; c++) {
            tile_regs_acquire();
            cp(cb_x, c, 0);
            cp(cb_f, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
#ifdef K1_TAU
            tile_regs_commit();
            tile_regs_wait();
            cb_.reserve_back(1);
            pack_reconfig_data_format(27);
            pack_tile(0, 27);
            cb_.push_back(1);
            tile_regs_release();
            cb_.wait_front(1);
            tile_regs_acquire();
            cp(27, 0, 0);
            cp(4, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            cb_.pop_front(1);
#endif
            tile_regs_commit();
            tile_regs_wait();
            co.reserve_back(1);
            pack_reconfig_data_format(cb_o);
            pack_tile(0, cb_o);
            co.push_back(1);
            tile_regs_release();
        }
        cx.pop_front(CT);
        cf.pop_front(1);
#ifdef K1_TAU
        ctau.pop_front(1);
#endif
    }
}
