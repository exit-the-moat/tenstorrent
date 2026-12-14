// SPDX-License-Identifier: Apache-2.0
// bsfp4 S50 PFX v3 (from pfx_compute.cpp v1): the decoded weights stay transposed (W^T = V^T * Sx^T * g, bf16), the
// scale expansion Sx^T = S^T @ Sel_u^T is a LoFi matmul (exact: E4M3 scales, 0/1 Sel), no per-tile transposes; the
// matmul is out^T = sum_k W^T_k @ A_k^T (A transposed by the unpacker) at HiFi2, transposed once per job in DEST.
// Not bitwise vs the BF8 stack path (bf16 weights, other operand order): tolerance gate.
// v1 header: bsfp4 S40 prefill expert matmul from the bsfp4 codes, compute: per job (s, nt) the BsDec decode of column nt of
// expert e (D2 forced exponent + LUT -> V^T, scale transpose, Sx = Sel @ S, V = transpose, W = (V Sx) g, packed BF8
// precise into cb_dec, exactly bsdec_compute.cpp) then out = sum_k A_s[k] @ W[k] in k order at HiFi2 (ExpertMM v2's
// accumulation), packed bf16. The kernel's fidelity (HiFi4) is BsDec's; the matmul runs at the fixed HiFi2.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/eltwise_binary.h"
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
inline void bs_lut4_mac() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(2.0f, 4.0f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(-2.0f, -8.0f);
#pragma GCC unroll 128
    for (int s = 0; s < 128; s++) {
        TTI_SFPLOADMACRO((0 << 2) | 3, 0, ADDR_MOD_6, 0);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
}
inline void bs_lut2_mac() {   // bs_lut4_mac on DEST tiles 0-1 only (64 entries)
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(2.0f, 4.0f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(-2.0f, -8.0f);
#pragma GCC unroll 64
    for (int s = 0; s < 64; s++) {
        TTI_SFPLOADMACRO((0 << 2) | 3, 0, ADDR_MOD_6, 0);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
}
inline void bsd_zero23() {
#pragma GCC unroll 64
    for (int s = 0; s < 64; s++) sfpi::dst_reg[64 + s] = 0.0f;
}
inline void bsd_mul0213() {   // W^T tiles 0 / 1 = V^T * Sx^T (tiles 2 / 3)
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) {
        sfpi::dst_reg[s] = sfpi::dst_reg[s] * sfpi::dst_reg[64 + s];
        sfpi::dst_reg[32 + s] = sfpi::dst_reg[32 + s] * sfpi::dst_reg[96 + s];
    }
}
inline void bsd_zero1() {
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) sfpi::dst_reg[32 + s] = 0.0f;
}
inline void bsd_mul01() {   // W^T = V^T * Sx^T (g later, once per job)
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) sfpi::dst_reg[s] = sfpi::dst_reg[s] * sfpi::dst_reg[32 + s];
}
inline void bsd_gout() {    // out tile (tile 0) *= g (tile 1, first entry)
    sfpi::vFloat g = sfpi::dst_reg[32];
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) sfpi::dst_reg[s] = sfpi::dst_reg[s] * g;
}
inline void bsd_one1() {
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) sfpi::dst_reg[32 + s] = 1.0f;
}
inline void bsd_apply() {
    sfpi::vFloat g = sfpi::dst_reg[64];
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) {
        sfpi::vFloat v = sfpi::dst_reg[s] * sfpi::dst_reg[32 + s];
        sfpi::dst_reg[s] = v * g;
    }
}
}  // namespace ckernel::sfpu
#endif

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

#ifdef BS_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define BZ(n) DeviceZoneScopedN(n)
#else
#define BZ(n)
#endif
constexpr uint32_t cb_sx = 27;   // S52 PFX3_FPUMUL: Sx^T tiles (bf16) for the FPU multiply
constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_sel = 7, cb_out = 16, cb_v = 24, cb_sb = 25, cb_dec = 26;

inline void forced_exp(uint32_t on) {
    UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
    if (on) {
        UNPACK((cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(128)));
    }
    UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(on)));
    UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));
}

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t NSO = (KT + 15) / 16;
    const uint32_t nj = get_arg_val<uint32_t>(0), j0 = get_arg_val<uint32_t>(1);
    if (nj == 0) return;
    CircularBuffer cw(cb_w), cs(cb_s), cg(cb_g), cl(cb_sel), co(cb_out), cv(cb_v), csb(cb_sb), cd(cb_dec), ca(cb_a);
    compute_kernel_hw_startup(cb_w, cb_v);
    MATH((ckernel::sfpu::bs_lutmac_init()));
    cl.wait_front(16);
    for (uint32_t q = 0; q < nj; q++) {
        const uint32_t job = j0 + q;
        if (q == 0 || (job - 1) / NT != job / NT) {
            if (q > 0) ca.pop_front(KT);
            ca.wait_front(KT);
        }
#ifdef PFX3_FUSE
        // ---- S50b PFX3_FUSE: scales first (FP8 -> bf16), then per 2 K tiles: Sx^T (LoFi Sel matmul) into DEST 2 / 3,
        // the codes into DEST 0 / 1 (forced exponent) + LUT, W^T = V^T * Sx^T, packed bf16 (no cb_v round trip)
        {BZ("SC");
        cs.wait_front(NSO);
        csb.reserve_back(NSO);
        pack_reconfig_data_format(cb_sb);
        reconfig_data_format_srca(cb_s);
        copy_tile_init(cb_s);
        for (uint32_t o = 0; o < NSO; o++) {
            tile_regs_acquire();
            copy_tile(cb_s, o, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sb);
            tile_regs_release();
        }
        csb.push_back(NSO);
        cs.pop_front(NSO);
        csb.wait_front(NSO);
        cg.wait_front(1);
        cd.reserve_back(KT);
        pack_reconfig_data_format(cb_dec);
#ifdef PFX3_KEEPFE
        forced_exp(1);   // S52: on for the whole loop (the bf16 Sel / scale unpacks have no shared exponent)
#endif
        for (uint32_t c0 = 0; c0 < KT; c0 += 4) {   // the reader pushes blocks of BT = 4 code tiles
            cw.wait_front(4);
            for (uint32_t i = 0; i < 4; i += 2) {
                const uint32_t kt = c0 + i;
#ifdef PFX3_FPUMUL
                // S52: Sx^T (LoFi Sel matmuls into a DEST section that its last pack cleared) -> cb_sx, then V^T in DEST
                // (codes + LUT) times Sx^T on the FPU (dest reuse into srcA; exact: E2M1 x E4M3), no SFPU multiply
                CircularBuffer csx(cb_sx);
                tile_regs_acquire();
                reconfig_data_format(cb_sel, cb_sb);
                mmf_init<MathFidelity::LoFi, 1>(cb_sb, cb_sel);
                mmf<MathFidelity::LoFi>(cb_sb, cb_sel, kt / 16, kt % 16, 0);
                mmf<MathFidelity::LoFi>(cb_sb, cb_sel, (kt + 1) / 16, (kt + 1) % 16, 1);
                tile_regs_commit();
                csx.reserve_back(2);
                tile_regs_wait();
                pack_tile(0, cb_sx);
                pack_tile(1, cb_sx);
                tile_regs_release();
                csx.push_back(2);
                tile_regs_acquire();
                reconfig_data_format_srca(cb_w);
                copy_tile_init(cb_w);
                copy_tile(cb_w, i, 0);
                copy_tile(cb_w, i + 1, 1);
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_lut2_mac, 0, VectorMode::RC_custom)));
                csx.wait_front(2);
                reconfig_data_format_srcb(cb_sx);
                mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx);
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx, 0, 0);
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx, 1, 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_dec);
                pack_tile(1, cb_dec);
                tile_regs_release();
                csx.pop_front(2);
                continue;
#endif
                tile_regs_acquire();
#ifndef PFX3_X_NOZERO
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_zero23, 0, VectorMode::RC_custom)));
#endif
#ifndef PFX3_X_NOMM
                reconfig_data_format(cb_sel, cb_sb);
                mmf_init<MathFidelity::LoFi, 1>(cb_sb, cb_sel);
                mmf<MathFidelity::LoFi>(cb_sb, cb_sel, kt / 16, kt % 16, 2);
                mmf<MathFidelity::LoFi>(cb_sb, cb_sel, (kt + 1) / 16, (kt + 1) % 16, 3);
#endif
                reconfig_data_format_srca(cb_w);
                copy_tile_init(cb_w);
#ifndef PFX3_KEEPFE
                forced_exp(1);
#endif
                copy_tile(cb_w, i, 0);
                copy_tile(cb_w, i + 1, 1);
#ifndef PFX3_KEEPFE
                forced_exp(0);
#endif
#ifndef PFX3_X_NOLUT
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_lut2_mac, 0, VectorMode::RC_custom)));
#endif
#ifndef PFX3_X_NOMUL
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_mul0213, 0, VectorMode::RC_custom)));
#endif
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_dec);
                pack_tile(1, cb_dec);
                tile_regs_release();
            }
            cw.pop_front(4);
        }
#ifdef PFX3_KEEPFE
        forced_exp(0);
#endif
        cd.push_back(KT);
        csb.pop_front(NSO);
        }
#else
        // ---- decode column nt of expert e (bsdec_compute.cpp, output into cb_dec)
        {BZ("D2");
        reconfig_data_format_srca(cb_w);
        pack_reconfig_data_format(cb_v);
        copy_tile_init(cb_w);
        forced_exp(1);
        for (uint32_t c0 = 0; c0 < KT; c0 += 4) {
            cw.wait_front(4);
            cv.reserve_back(4);
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; i++) copy_tile(cb_w, i, i);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_lut4_mac, 0, VectorMode::RC_custom)));
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 4; i++) pack_tile(i, cb_v);
            tile_regs_release();
            cv.push_back(4);
            cw.pop_front(4);
        }
        forced_exp(0);
        }
        {BZ("SC");
        // ---- W^T[n, k] = V^T * (S^T @ Sel_u^T) * g, per K tile, bf16 into cb_dec
        cs.wait_front(NSO);   // FP8 scale tiles -> bf16 (cb_sb, no transpose): FP8 as a matmul operand reads zeros
        csb.reserve_back(NSO);
        pack_reconfig_data_format(cb_sb);
        reconfig_data_format_srca(cb_s);
        copy_tile_init(cb_s);
        for (uint32_t o = 0; o < NSO; o++) {
            tile_regs_acquire();
            copy_tile(cb_s, o, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sb);
            tile_regs_release();
        }
        csb.push_back(NSO);
        cs.pop_front(NSO);
        csb.wait_front(NSO);
        cv.wait_front(KT);
        cg.wait_front(1);
        cd.reserve_back(KT);
        pack_reconfig_data_format(cb_dec);
        for (uint32_t kt = 0; kt < KT; kt++) {
            tile_regs_acquire();
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_zero1, 0, VectorMode::RC_custom)));
#ifdef PFX3_NOSCALE
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_one1, 0, VectorMode::RC_custom)));
#else
            reconfig_data_format(cb_sel, cb_sb);
            mmf_init<MathFidelity::LoFi, 1>(cb_sb, cb_sel);
            mmf<MathFidelity::LoFi>(cb_sb, cb_sel, kt / 16, kt % 16, 1);
#endif
            reconfig_data_format_srca(cb_v);
            copy_tile_init(cb_v);
            copy_tile(cb_v, kt, 0);
#ifdef PFX3_GKT
            reconfig_data_format_srca(cb_g);
            copy_tile_init(cb_g);
            copy_tile(cb_g, 0, 2);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_apply, 0, VectorMode::RC_custom)));
#else
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_mul01, 0, VectorMode::RC_custom)));
#endif
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_dec);
            tile_regs_release();
        }
        cd.push_back(KT);
        cv.pop_front(KT);
        csb.pop_front(NSO);
#ifdef PFX3_GKT
        cg.pop_front(1);
#endif
        }
#endif
        {BZ("MM");
        // ---- out^T = sum_k W^T_k @ A_k^T (k ascending, HiFi2), then out = (out^T)^T in DEST
        cd.wait_front(KT);
        reconfig_data_format(cb_a, cb_dec);
        pack_reconfig_data_format(cb_out);
#ifdef PFX3_HIFI4
        constexpr MathFidelity MF = MathFidelity::HiFi4;
#elif defined(PFX3_HIFI3)
        constexpr MathFidelity MF = MathFidelity::HiFi3;
#else
        constexpr MathFidelity MF = MathFidelity::HiFi2;
#endif
        mmf_init<MF, 1>(cb_dec, cb_a);
        co.reserve_back(1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; k++) mmf<MF>(cb_dec, cb_a, k, k, 0);
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(0);
#ifndef PFX3_GKT
        reconfig_data_format_srca(cb_g);
        copy_tile_init(cb_g);
        copy_tile(cb_g, 0, 1);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout, 0, VectorMode::RC_custom)));
        cg.pop_front(1);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);
        cd.pop_front(KT);
        }
    }
    ca.pop_front(KT);
}
