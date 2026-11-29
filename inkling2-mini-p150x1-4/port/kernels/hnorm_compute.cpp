// SPDX-License-Identifier: Apache-2.0
// ink2: per-head norm, compute. X' = X (* S) (* M) in fp32 (SFPU); R = (X' * X') @ ones summed over the NT tiles
// (every column of R carries its row's sum of squares); then per row
//   MODE 0 (L2 clip):  f = min(1, THR * rsqrt(R))          (Inkling2 ScaledL2Clip / L2Clip, eps dropped)
//   MODE 1 (RMS):      f = rsqrt(R * INV_W + EPS)          (unweighted RMSNorm)
// and out_j = X'_j * f (fp32 SFPU), packed to the output format.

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

constexpr uint32_t cb_x = 0, cb_s = 1, cb_ones = 2, cb_m = 3, cb_out = 16, cb_xs = 24, cb_sq = 25, cb_f = 26;

#ifdef HN_PACK
#define HN_MUL(A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, 8, DST_ACCUM_MODE), A, B, O, VectorMode::R)))
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <int N>
inline void hn_rowsum() {   // packed rows 4c + k: per lane row k, ((s0 + s1) + s2) + s3 over c; broadcast to rows 0..15
    sfpi::vFloat a = sfpi::dst_reg[0], b = sfpi::dst_reg[1];
#pragma GCC unroll 4
    for (int i = 1; i < N; i++) { a = a + sfpi::dst_reg[2 * i]; b = b + sfpi::dst_reg[2 * i + 1]; }
    sfpi::dst_reg[0] = a;
    sfpi::dst_reg[1] = b;
}
template <int N>
inline void hn_bcast() {   // rows 0..3 -> rows 4..15
#pragma GCC unroll 6
    for (int i = 2; i < 8; i++) { sfpi::vFloat v = sfpi::dst_reg[i & 1]; sfpi::dst_reg[i] = v; }
}
}  // namespace ckernel::sfpu
#endif
#elif defined(HN_RIT)
#define HN_MUL(A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, HN_RIT, DST_ACCUM_MODE), A, B, O, VectorMode::R)))
#else
#define HN_MUL(A, B, O) mul_binary_tile(A, B, O)
#endif

inline void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

void kernel_main() {
#ifdef HN_PACK
    constexpr uint32_t NT = 1;   // tiles in flight (the head tiles packed into rows)
#else
    constexpr uint32_t NT = get_compile_time_arg_val(0);
#endif
    constexpr uint32_t HAS_S = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_M = get_compile_time_arg_val(2);
    constexpr uint32_t MODE = get_compile_time_arg_val(3);
    constexpr uint32_t P0 = get_compile_time_arg_val(4);  // MODE 0: THR bits; MODE 1: INV_W bits
    constexpr uint32_t P1 = get_compile_time_arg_val(5);  // MODE 1: EPS bits
    constexpr uint32_t ONE_BITS = 0x3f800000;
    compute_kernel_hw_startup(cb_x, cb_x, cb_out);
    CircularBuffer x(cb_x), s(cb_s), ones(cb_ones), m(cb_m), out(cb_out), xs(cb_xs), sq(cb_sq), f(cb_f);
    x.wait_front(NT);
    if constexpr (HAS_S) {
        s.wait_front(NT);
    }
    if constexpr (HAS_M) {
        m.wait_front(1);
    }
    ones.wait_front(1);
    // X' and its squares
    xs.reserve_back(NT);
    sq.reserve_back(NT);
    for (uint32_t j = 0; j < NT; j++) {
        tile_regs_acquire();
        copy_in(cb_x, j, 0);
        if constexpr (HAS_S) {
            copy_in(cb_s, j, 1);
            mul_binary_tile_init();
            HN_MUL(0, 1, 0);
        }
        if constexpr (HAS_M) {
            copy_in(cb_m, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
        }
        copy_dest_values_init();
        copy_dest_values<DataFormat::Float32>(0, 1);  // dst1 = dst0
        mul_binary_tile_init();
        HN_MUL(1, 1, 1);  // dst1 = X'^2
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_xs);
        pack_tile(0, cb_xs);
        pack_reconfig_data_format(cb_sq);
        pack_tile(1, cb_sq);
        tile_regs_release();
    }
    xs.push_back(NT);
    sq.push_back(NT);
    sq.wait_front(NT);
    // row sums -> factor
    f.reserve_back(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_ones);
    pack_reconfig_data_format(cb_f);
    matmul_init(cb_sq, cb_ones, 0);
    tile_regs_acquire();
    for (uint32_t j = 0; j < NT; j++) {
        matmul_tiles(cb_sq, cb_ones, j, 0, 0);
    }
#ifdef HN_PACK
    add_binary_tile_init();
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, hn_rowsum, (HN_NTP), 0, VectorMode::R)));
#endif
#ifdef HN_PACK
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
    FR_U(hn_bcast, (HN_NTP));
#elif defined(HN_RIT)
#define FRI_U(FN, T, ...) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, T, 0, VectorMode::R, ##__VA_ARGS__)))
    if constexpr (MODE == 0) {
        rsqrt_tile_init();
        FRI_U(calculate_rsqrt, (APPROX, HN_RIT, DST_ACCUM_MODE, false));
        binop_with_scalar_tile_init();
        FRI_U(calculate_binop_with_scalar, (APPROX, MUL_UNARY, HN_RIT, DST_ACCUM_MODE), P0);
        relu_max_tile_init();
        FRI_U(_relu_max_, (sfpi::vFloat, APPROX, HN_RIT, uint32_t), ONE_BITS);
    } else {
        binop_with_scalar_tile_init();
        FRI_U(calculate_binop_with_scalar, (APPROX, MUL_UNARY, HN_RIT, DST_ACCUM_MODE), P0);
        FRI_U(calculate_binop_with_scalar, (APPROX, ADD_UNARY, HN_RIT, DST_ACCUM_MODE), P1);
        rsqrt_tile_init();
        FRI_U(calculate_rsqrt, (APPROX, HN_RIT, DST_ACCUM_MODE, false));
    }
#else
    if constexpr (MODE == 0) {
        rsqrt_tile_init();
        rsqrt_tile(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, P0);
        relu_max_tile_init();
        relu_max_tile(0, ONE_BITS);
    } else {
        binop_with_scalar_tile_init();
        mul_unary_tile(0, P0);
        add_unary_tile(0, P1);
        rsqrt_tile_init();
        rsqrt_tile(0);
    }
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_f);
    tile_regs_release();
    f.push_back(1);
    sq.pop_front(NT);
    // out = X' * f
    f.wait_front(1);
    xs.wait_front(NT);
    out.reserve_back(NT);
    for (uint32_t j = 0; j < NT; j++) {
        tile_regs_acquire();
        copy_in(cb_xs, j, 0);
        copy_in(cb_f, 0, 1);
        mul_binary_tile_init();
        HN_MUL(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    out.push_back(NT);
    xs.pop_front(NT);
    f.pop_front(1);
    x.pop_front(NT);
    if constexpr (HAS_S) {
        s.pop_front(NT);
    }
    if constexpr (HAS_M) {
        m.pop_front(1);
    }
    ones.pop_front(1);
}
