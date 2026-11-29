// SPDX-License-Identifier: Apache-2.0
// bsfp4 RMSK compute: pass 1: acc = sum_c x_c * x_c (SFPU fp32, elementwise), s = acc @ J (the row sum in every
// column), fac = rsqrt(s / H + eps); pass 2: out_c = bf16(x_c * fac [* w_c]) (the eager op order).
// cb_x unpacks to DEST in fp32 when x is fp32 (exact; bf16 copies are exact anyway); cb_w / cb_acc / cb_f in fp32.
// Compile args: KT, HAS_W, INVH bits, EPS bits. Runtime args: nr.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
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

constexpr uint32_t cb_x = 0, cb_w = 1, cb_j = 2, cb_o = 16, cb_acc = 24, cb_f = 25;

inline void cp(uint32_t cb, uint32_t i, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, dst);
}

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_W = get_compile_time_arg_val(1);
    constexpr uint32_t INVH = get_compile_time_arg_val(2);
    constexpr uint32_t EPSB = get_compile_time_arg_val(3);
    const uint32_t nr = get_arg_val<uint32_t>(0);
    CircularBuffer cx(cb_x), cw(cb_w), cj(cb_j), co(cb_o), ca(cb_acc), cf(cb_f);
    compute_kernel_hw_startup(cb_x, cb_j, cb_o);
    if (nr == 0) return;
    cj.wait_front(1);
    for (uint32_t t = 0; t < nr; t++) {
        tile_regs_acquire();   // pass 1
        for (uint32_t c = 0; c < KT; c += 2) {
            cx.wait_front(2);
            for (uint32_t i = 0; i < 2; i++) {
                if (c + i == 0) {
                    cp(cb_x, 0, 0);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 0, 0);
                } else {
                    cp(cb_x, i, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(1, 1, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                }
            }
            cx.pop_front(2);
        }
        split_at(0);   // acc = hi + lo (dst 0, 1): exact through the tf32 matmul
        tile_regs_commit();
        tile_regs_wait();
        ca.reserve_back(2);
        pack_reconfig_data_format(cb_acc);
        pack_tile(0, cb_acc);
        pack_tile(1, cb_acc);
        ca.push_back(2);
        tile_regs_release();
        ca.wait_front(2);
        tile_regs_acquire();
        reconfig_data_format(cb_j, cb_acc);
        matmul_init(cb_acc, cb_j);
        matmul_tiles(cb_acc, cb_j, 0, 0, 0);
        matmul_tiles(cb_acc, cb_j, 1, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INVH);
        add_unary_tile(0, EPSB);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cf.reserve_back(1);
        pack_reconfig_data_format(cb_f);
        pack_tile(0, cb_f);
        cf.push_back(1);
        tile_regs_release();
        ca.pop_front(2);
        cf.wait_front(1);
        for (uint32_t c = 0; c < KT; c += 2) {   // pass 2
            cx.wait_front(2);
            if (HAS_W) cw.wait_front(2);
            for (uint32_t i = 0; i < 2; i++) {
                tile_regs_acquire();
                cp(cb_x, i, 0);
                cp(cb_f, 0, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                if (HAS_W) {
                    cp(cb_w, i, 1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                co.reserve_back(1);
                pack_reconfig_data_format(cb_o);
                pack_tile(0, cb_o);
                co.push_back(1);
                tile_regs_release();
            }
            cx.pop_front(2);
            if (HAS_W) cw.pop_front(2);
        }
        cf.pop_front(1);
    }
}
