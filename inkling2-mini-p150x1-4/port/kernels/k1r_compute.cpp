// SPDX-License-Identifier: Apache-2.0
// bsfp4 K1r compute, per token tile: x = T * R (R = rscale in rows h < NH, cols 0..15, else 0; SFPU fp32);
// s = (x * x) @ J (the row sum in every column, FPU); fac = min(thr * rsqrt(s), 1) (rows past NH: rsqrt(0) = inf -> 1);
// out = bf16(x * fac + SK) (SK: sink at col 16, 1 at col 17; the other columns of x * fac there are exact zeros).
// cb_t (bf16) copies exactly; cb_r / cb_one / cb_sk / cb_f unpack to DEST in fp32; cb_sq feeds the matmul.
// Compile args: THR bits. Runtime args: ntok.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#ifdef K1R_TAU
#include "api/compute/eltwise_unary/typecast.h"
#endif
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

constexpr uint32_t cb_t = 1, cb_sk = 2, cb_r = 3, cb_j = 4, cb_one = 5, cb_o = 16, cb_x = 24, cb_sq = 25, cb_f = 26;

inline void cp(uint32_t cb, uint32_t i, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, dst);
}

void kernel_main() {
    constexpr uint32_t THR = get_compile_time_arg_val(0);
    const uint32_t ntok = get_arg_val<uint32_t>(0);
    CircularBuffer ct(cb_t), ck(cb_sk), cr(cb_r), cj(cb_j), cn(cb_one), co(cb_o), cx(cb_x), csq(cb_sq), cf(cb_f);
    compute_kernel_hw_startup(cb_t, cb_r, cb_o);
    if (ntok == 0) return;
    cr.wait_front(1);
    cj.wait_front(1);
    cn.wait_front(1);
    for (uint32_t q = 0; q < ntok; q++) {
        ct.wait_front(1);
        tile_regs_acquire();
        cp(cb_t, 0, 0);
        cp(cb_r, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);   // x
        mul_binary_tile(0, 0, 1);   // x * x
        split_at(1);                // hi + lo in dst 1, 2 (exact through the tf32 matmul)
        tile_regs_commit();
        tile_regs_wait();
        cx.reserve_back(1);
        csq.reserve_back(2);
        pack_reconfig_data_format(cb_x);
        pack_tile(0, cb_x);
        pack_reconfig_data_format(cb_sq);
        pack_tile(1, cb_sq);
        pack_tile(2, cb_sq);
        cx.push_back(1);
        csq.push_back(2);
        tile_regs_release();
        ct.pop_front(1);
        csq.wait_front(2);
        tile_regs_acquire();
        reconfig_data_format(cb_j, cb_sq);
        matmul_init(cb_sq, cb_j);
        matmul_tiles(cb_sq, cb_j, 0, 0, 0);
        matmul_tiles(cb_sq, cb_j, 1, 0, 0);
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
        csq.pop_front(2);
        cx.wait_front(1);
        cf.wait_front(1);
        ck.wait_front(1);
        tile_regs_acquire();
        cp(cb_x, 0, 0);
        cp(cb_f, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
#ifdef K1R_TAU   // ink2 S147: global: bf16(bf16(clip) * tau) as the eager chain (two roundings, SFPU typecast = ttnn.typecast)
        typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
        CircularBuffer(6).wait_front(1);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, read_tile_value(6, 0, 0));
        CircularBuffer(6).pop_front(1);
        typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
#endif
        cp(cb_sk, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        co.reserve_back(1);
        pack_reconfig_data_format(cb_o);
        pack_tile(0, cb_o);
        co.push_back(1);
        tile_regs_release();
        cx.pop_front(1);
        cf.pop_front(1);
        ck.pop_front(1);
    }
}
