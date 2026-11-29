// SPDX-License-Identifier: Apache-2.0
// bsfp4 S92 KVNC-M compute: ink2's decode kvnc_compute.cpp (KVNC_PACK, KVNC_RIT 8, KVNC_NTP 4) unchanged per packed tile,
// looped over this core's packed tiles (runtime arg 0). A packed tile holds 4 entries (token r, head h) of one stream at
// rows 4c + k (k = entry, c = channel tile of the head), so every entry gets exactly the decode's one-head sequence:
// conv_c = x*T3 + h1*T2 + h2*T1 + h3*T0 (fp32 SFPU), rounded to bf16, the head norm (MODE 0 L2 clip, MODE 1 RMS) of the
// rounded rows by row sums (matmul with ones) + the fixed SFPU sum over c, out = x' * f (bf16).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_h1 = 1, cb_h2 = 2, cb_h3 = 3, cb_t0 = 4, cb_t1 = 5, cb_t2 = 6, cb_t3 = 7, cb_ones = 8,
                   cb_r = 10, cb_xf = 11, cb_xs = 12, cb_sq = 13, cb_f = 14, cb_out = 16;

#define KV_MUL(A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, 8, DST_ACCUM_MODE), A, B, O, VectorMode::R)))
#define KV_ADD(A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary, (APPROX, ckernel::BinaryOp::ADD, 8, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), A, B, O, VectorMode::R)))
#define KVNC_NTP 4

#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <int N>
inline void kvm_rowsum() {   // packed rows 4c (SFPU loads 4 rows x 8 columns: dst_reg[2c] even / [2c+1] odd columns)
    sfpi::vFloat a = sfpi::dst_reg[0], b = sfpi::dst_reg[1];   // ((r0 + r4) + r8) + r12, as the NT matmul accumulations
#pragma GCC unroll 4
    for (int i = 1; i < N; i++) { a = a + sfpi::dst_reg[2 * i]; b = b + sfpi::dst_reg[2 * i + 1]; }
    sfpi::dst_reg[0] = a;
    sfpi::dst_reg[1] = b;
}
template <int N>
inline void kvm_bcast() {   // rows 0..3 -> rows 4..15
#pragma GCC unroll 6
    for (int i = 2; i < 8; i++) { sfpi::vFloat v = sfpi::dst_reg[i & 1]; sfpi::dst_reg[i] = v; }
}
}  // namespace ckernel::sfpu
#endif

inline void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

inline void mac(uint32_t a, uint32_t b, uint32_t t) {   // dst0 += a[t] * b[t]
    copy_in(a, t, 1);
    copy_in(b, t, 2);
    mul_binary_tile_init();
    KV_MUL(1, 2, 1);
    add_binary_tile_init();
    KV_ADD(0, 1, 0);
}

void kernel_main() {
    constexpr uint32_t NT = 1;   // one packed tile in flight
    constexpr uint32_t MODE = get_compile_time_arg_val(1);
    constexpr uint32_t P0 = get_compile_time_arg_val(2);
    constexpr uint32_t P1 = get_compile_time_arg_val(3);
    constexpr uint32_t ONE_BITS = 0x3f800000;
    const uint32_t npt = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_x, cb_x, cb_out);
    CircularBuffer(cb_ones).wait_front(1);
    CircularBuffer r(cb_r), xf(cb_xf), xs(cb_xs), sq(cb_sq), f(cb_f), out(cb_out);
    for (uint32_t p = 0; p < npt; p++) {
        for (uint32_t c = cb_x; c <= cb_t3; c++) CircularBuffer(c).wait_front(NT);
        // conv, rounded to bf16; x as fp32
        r.reserve_back(NT);
        xf.reserve_back(NT);
        tile_regs_acquire();
        copy_in(cb_x, 0, 0);
        copy_in(cb_x, 0, 3);
        copy_in(cb_t3, 0, 1);
        mul_binary_tile_init();
        KV_MUL(0, 1, 0);
        mac(cb_h1, cb_t2, 0);
        mac(cb_h2, cb_t1, 0);
        mac(cb_h3, cb_t0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_r);
        pack_tile(0, cb_r);
        pack_reconfig_data_format(cb_xf);
        pack_tile(3, cb_xf);
        tile_regs_release();
        r.push_back(NT);
        xf.push_back(NT);
        // x' (rounded conv, fp32) and its squares
        r.wait_front(NT);
        xs.reserve_back(NT);
        sq.reserve_back(NT);
        tile_regs_acquire();
        copy_in(cb_r, 0, 0);
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(0, 1);
        mul_binary_tile_init();
        KV_MUL(1, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_xs);
        pack_tile(0, cb_xs);
        pack_reconfig_data_format(cb_sq);
        pack_tile(1, cb_sq);
        tile_regs_release();
        xs.push_back(NT);
        sq.push_back(NT);
        r.pop_front(NT);
        // factor
        sq.wait_front(NT);
        f.reserve_back(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_ones);
        pack_reconfig_data_format(cb_f);
        matmul_init(cb_sq, cb_ones, 0);
        tile_regs_acquire();
        matmul_tiles(cb_sq, cb_ones, 0, 0, 0);   // row 4c + k = sum of entry k's tile-c squares
        add_binary_tile_init();
        MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, kvm_rowsum, (KVNC_NTP), 0, VectorMode::R)));
#define FR_U(FN, T, ...) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, T, 0, VectorMode::R, ##__VA_ARGS__)))
        if constexpr (MODE == 0) {
            rsqrt_tile_init();
            FR_U(calculate_rsqrt, (APPROX, 2, DST_ACCUM_MODE, false));
            binop_with_scalar_tile_init();
            FR_U(calculate_binop_with_scalar, (APPROX, MUL_UNARY, 2, DST_ACCUM_MODE), P0);
            relu_max_tile_init();
            FR_U(_relu_max_, (sfpi::vFloat, APPROX, 2, uint32_t), ONE_BITS);
        } else {
            binop_with_scalar_tile_init();
            FR_U(calculate_binop_with_scalar, (APPROX, MUL_UNARY, 2, DST_ACCUM_MODE), P0);
            FR_U(calculate_binop_with_scalar, (APPROX, ADD_UNARY, 2, DST_ACCUM_MODE), P1);
            rsqrt_tile_init();
            FR_U(calculate_rsqrt, (APPROX, 2, DST_ACCUM_MODE, false));
        }
        add_binary_tile_init();
        FR_U(kvm_bcast, (KVNC_NTP));
#undef FR_U
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_f);
        tile_regs_release();
        f.push_back(1);
        sq.pop_front(NT);
        // out = x' * f
        f.wait_front(1);
        xs.wait_front(NT);
        out.reserve_back(NT);
        tile_regs_acquire();
        copy_in(cb_xs, 0, 0);
        copy_in(cb_f, 0, 1);
        mul_binary_tile_init();
        KV_MUL(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(NT);
        xs.pop_front(NT);
        f.pop_front(1);
        for (uint32_t c = cb_x; c <= cb_t3; c++) CircularBuffer(c).pop_front(NT);
    }
    CircularBuffer(cb_ones).pop_front(1);
}
