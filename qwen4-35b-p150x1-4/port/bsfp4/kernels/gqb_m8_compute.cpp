// SPDX-License-Identifier: Apache-2.0
// gqb_m8_compute.cpp: 110-core dense M<=8 bsfp4 GEMM compute (Q4_DF2_GQB_M8=1, HiFi2, bfp8_b cb_dec, bfloat4_b cb_sel).
//   Measured vs GqbLin row-0 exact bsfp4 ref: PCC=0.999991.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {
inline void bs_lutmac_init() {
    TTI_SFPLUTFP32(12, 6);
    constexpr uint32_t simple_bits = 0;
    constexpr uint32_t mad_bits = 0x00 | 0x40 | (0 << 3) | (4 + 0);
    constexpr uint32_t round_bits = 0;
    constexpr uint32_t store_bits = 0x00 | 0x40 | (2 << 3) | 3;
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
    TTI_SFPCONFIG(0, 4, 0);
    TTI_SFPCONFIG(0x110, 8, 1);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
}
inline void bs_lut4_prep() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(2.0f, 4.0f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(-2.0f, -8.0f);
}
inline void bs_lut4_run() {
#pragma GCC unroll 64
    for (int s = 0; s < 128; s++) {
        TTI_SFPLOADMACRO((0 << 2) | 3, 0, ADDR_MOD_6, 0);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
}
inline void bsd_gout_rows07() {
    sfpi::vFloat ghi = sfpi::dst_reg[32];
    sfpi::vFloat glo = sfpi::dst_reg[33];
    sfpi::vFloat g = ghi + glo;
#pragma GCC unroll 4
    for (int s = 0; s < 4; s++) {
        sfpi::dst_reg[s] = sfpi::dst_reg[s] * g;
        sfpi::dst_reg[8 + s] = sfpi::dst_reg[8 + s] * g;
    }
}
}  // namespace ckernel::sfpu
#endif

constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_sel = 8, cb_out = 16;
constexpr uint32_t cb_dec = 24, cb_sb = 25, cb_sx = 26, cb_wd = 27;

template <MathFidelity F, uint32_t TR = 0>
inline void mmf_init(uint32_t in0, uint32_t in1) {
    state_configure(in1, in0, __builtin_LINE());
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, TR)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, TR)));
}
template <MathFidelity F>
inline void mmf(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst)));
}
template <MathFidelity F, uint32_t TR = 0>
inline void mmfb_init(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t rt, uint32_t kt) {
    state_configure(in1, in0, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, TR, ct, rt, kt)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, TR, ct, rt)));
}
template <MathFidelity F>
inline void mmfb(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct, uint32_t rt, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, rt, kt)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, ct, rt)));
}
inline void mul_lofi_init(uint32_t in0, uint32_t in1) {
    state_configure(in1, in0, __builtin_LINE());
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::LoFi>(in0, in1, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(in0, in1)));
}
inline void mul_lofi(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst) {
    UNPACK((llk_unpack_AB<BroadcastType::NONE>(in0, in1, i0, i1)));
    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::LoFi, EltwiseBinaryReuseDestType::NONE>(in0, in1, dst, true)));
}
inline void forced_exp(uint32_t on) {
    UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
    if (on) UNPACK((cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(128)));
    UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(on)));
    UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));
}

void kernel_main() {
    constexpr uint32_t KT     = get_compile_time_arg_val(0);
    constexpr uint32_t NT_ACT = get_compile_time_arg_val(1);
    constexpr uint32_t NC     = get_compile_time_arg_val(2);
    constexpr uint32_t NSO    = KT / 16;
    constexpr MathFidelity MM_FID = MathFidelity::HiFi2;

    const uint32_t me   = get_arg_val<uint32_t>(0);
    const uint32_t base = NT_ACT / NC;
    const uint32_t rem  = NT_ACT % NC;
    const uint32_t nj   = base + (me < rem ? 1 : 0);
    if (nj == 0) return;

    compute_kernel_hw_startup(cb_w, cb_a, cb_dec);
    abs_tile_init();
    MATH((ckernel::sfpu::bs_lutmac_init()));

    CircularBuffer cw(cb_w), cs(cb_s), ca(cb_a), cg(cb_g), csl(cb_sel), co(cb_out);
    CircularBuffer cd(cb_dec), csb(cb_sb), csx(cb_sx), cwd(cb_wd);

    for (uint32_t ji = 0; ji < nj; ji++) {
        // 1. Copy FP8 scales -> cb_sb (bfp8_b)
        cs.wait_front(NSO);
        csb.reserve_back(NSO);
        pack_reconfig_data_format(cb_sb);
        reconfig_data_format_srca(cb_s);
        copy_tile_init(cb_s);
        tile_regs_acquire();
        for (uint32_t o = 0; o < NSO; o++) copy_tile(cb_s, o, o);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t o = 0; o < NSO; o++) pack_tile(o, cb_sb);
        tile_regs_release();
        csb.push_back(NSO);
        cs.pop_front(NSO);

        // 2. Decode KT bsfp4 tiles -> cb_dec (bfp8_b)
        csb.wait_front(NSO);
        cd.reserve_back(KT);
        pack_reconfig_data_format(cb_wd);
        for (uint32_t sb_i = 0; sb_i < NSO; sb_i++) {
            cwd.reserve_back(16);
            reconfig_data_format_srca(cb_w);
            copy_tile_init(cb_w);
            forced_exp(1);
            MATH((ckernel::sfpu::bs_lut4_prep()));
            for (uint32_t s0 = 0; s0 < 16; s0 += 4) {
                cw.wait_front(4);
                tile_regs_acquire();
                copy_tile(cb_w, 0, 0); copy_tile(cb_w, 1, 1); copy_tile(cb_w, 2, 2); copy_tile(cb_w, 3, 3);
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_lut4_run, 0, VectorMode::RC_custom)));
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_wd); pack_tile(1, cb_wd); pack_tile(2, cb_wd); pack_tile(3, cb_wd);
                tile_regs_release();
                cw.pop_front(4);
            }
            forced_exp(0);
            cwd.push_back(16);

            if (ji == 0 && sb_i == 0) csl.wait_front(16);
            csx.reserve_back(16);
            reconfig_data_format(cb_sel, cb_sb);
            mmfb_init<MathFidelity::LoFi, 1>(cb_sb, cb_sel, 4, 1, 1);
            for (uint32_t s0 = 0; s0 < 16; s0 += 4) {
                tile_regs_acquire();
                mmfb<MathFidelity::LoFi>(cb_sb, cb_sel, sb_i, s0, 0, 4, 1, 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_sx); pack_tile(1, cb_sx); pack_tile(2, cb_sx); pack_tile(3, cb_sx);
                tile_regs_release();
            }
            csx.push_back(16);

            csx.wait_front(16);
            cwd.wait_front(16);
            reconfig_data_format(cb_sx, cb_wd);
            mul_lofi_init(cb_wd, cb_sx);
            for (uint32_t s0 = 0; s0 < 16; s0 += 4) {
                tile_regs_acquire();
                mul_lofi(cb_wd, cb_sx, s0 + 0, s0 + 0, 0);
                mul_lofi(cb_wd, cb_sx, s0 + 1, s0 + 1, 1);
                mul_lofi(cb_wd, cb_sx, s0 + 2, s0 + 2, 2);
                mul_lofi(cb_wd, cb_sx, s0 + 3, s0 + 3, 3);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_dec); pack_tile(1, cb_dec); pack_tile(2, cb_dec); pack_tile(3, cb_dec);
                tile_regs_release();
            }
            csx.pop_front(16);
            cwd.pop_front(16);
        }
        cd.push_back(KT);
        csb.pop_front(NSO);

        // 3. Matmul A @ W_dec^T (HiFi2) + scale by g (rows 0..7) -> cb_out (bf16)!
        cd.wait_front(KT);
        cg.wait_front(1);
        if (ji == 0) ca.wait_front(KT);
        reconfig_data_format(cb_dec, cb_a);
        mmf_init<MM_FID, 1>(cb_a, cb_dec);
        tile_regs_acquire();
#pragma GCC unroll 4
        for (uint32_t k = 0; k < KT; k++) mmf<MM_FID>(cb_a, cb_dec, k, k, 0);
        reconfig_data_format_srca(cb_g);
        copy_tile_init(cb_g);
        copy_tile(cb_g, 0, 1);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout_rows07, 0, VectorMode::RC_custom)));
        tile_regs_commit();
        co.reserve_back(1);
        pack_reconfig_data_format(cb_out);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);

        cd.pop_front(KT);
        cg.pop_front(1);
    }
    csl.pop_front(16);
    ca.pop_front(KT);
}
