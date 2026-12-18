// SPDX-License-Identifier: Apache-2.0
// Compute kernel for 110-core FusedQi21Swiglu: silu(gate) * up over interleaved (gate=2p, up=2p+1) pairs.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"

#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "ckernel_sfpu_sigmoid.h"

namespace ckernel::sfpu {

sfpi_inline sfpi::vFloat qi21_swiglu_recip(sfpi::vFloat denominator) {
#if defined(ARCH_BLACKHOLE) || defined(ARCH_QUASAR)
    return sfpi::approx_recip(denominator);
#else
    return sfpu_reciprocal_iter<1>(denominator);
#endif
}

template <bool FAST_SCHRAUDOLPH, bool FP32_ACC, int ITERATIONS = 8>
inline void calculate_qi21_swiglu(const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx) {
    constexpr uint dst_tile_size = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile_idx * dst_tile_size];
        sfpi::vFloat up   = sfpi::dst_reg[up_tile_idx * dst_tile_size];
        sfpi::vFloat result;
        if constexpr (FAST_SCHRAUDOLPH && !FP32_ACC) {
            sfpi::vFloat xlog2 = sfpi::clamp(gate * -1.4426950216293334961f + 126.9570f, 0.0f, 255.0f);
            sfpi::vFloat exp_neg_gate = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));
            result = up * (gate * qi21_swiglu_recip(1.0f + exp_neg_gate));
        } else {
            sfpi::vFloat silu = gate * _sfpu_sigmoid_<FP32_ACC>(gate);
            if constexpr (!FP32_ACC) {
                silu = sfpi::convert<sfpi::vFloat16b>(silu, sfpi::RoundMode::Nearest);
                result = sfpi::convert<sfpi::vFloat16b>(silu * up, sfpi::RoundMode::Nearest);
            } else {
                result = silu * up;
            }
        }
        sfpi::dst_reg[out_tile_idx * dst_tile_size] = result;
        sfpi::dst_reg++;
    }
}

inline void qi21_swiglu_init() {
    sigmoid_init</*APPROXIMATION_MODE=*/false>();
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

void kernel_main() {
    const uint32_t num_out_tiles = get_arg_val<uint32_t>(0);
    constexpr uint32_t CHUNK           = get_compile_time_arg_val(0);
    constexpr bool     FAST_SCHRAUDOLPH = get_compile_time_arg_val(1) != 0;

    if (num_out_tiles == 0) return;

    constexpr uint32_t cb_in  = 0;
    constexpr uint32_t cb_out = 16;

    init_sfpu(cb_in, cb_out);
    MATH((llk_math_eltwise_binary_sfpu_init<::SfpuType::unused>(ckernel::sfpu::qi21_swiglu_init)));
    copy_tile_to_dst_init_short(cb_in);

    for (uint32_t t = 0; t < num_out_tiles; t += CHUNK) {
        const uint32_t cnt = (t + CHUNK <= num_out_tiles) ? CHUNK : (num_out_tiles - t);
        const uint32_t in_cnt = cnt * 2u;

        cb_wait_front(cb_in, in_cnt);
        cb_reserve_back(cb_out, cnt);

        tile_regs_acquire();
        for (uint32_t k = 0; k < in_cnt; ++k) {
            copy_tile(cb_in, k, k);
        }
        for (uint32_t p = 0; p < cnt; ++p) {
            MATH((SFPU_BINARY_CALL(
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                calculate_qi21_swiglu,
                (FAST_SCHRAUDOLPH, DST_ACCUM_MODE, 8 /* ITERATIONS */),
                2u * p,
                2u * p + 1u,
                p,
                VectorMode::RC)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t p = 0; p < cnt; ++p) {
            pack_tile(p, cb_out);
        }
        tile_regs_release();

        cb_pop_front(cb_in, in_cnt);
        cb_push_back(cb_out, cnt);
    }
}
