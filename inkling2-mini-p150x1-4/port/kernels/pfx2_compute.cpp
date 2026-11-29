// SPDX-License-Identifier: Apache-2.0
// bsfp4 S40 prefill expert matmul from the bsfp4 codes, compute: per job (s, nt) the BsDec decode of column nt of
// expert e (D2 forced exponent + LUT -> V^T, scale transpose, Sx = Sel @ S, V = transpose, W = (V Sx) g, packed BF8
// precise into cb_dec, exactly bsdec_compute.cpp) then out = sum_k A_s[k] @ W[k] in k order at HiFi2 (ExpertMM v2's
// accumulation), packed bf16. The kernel's fidelity (HiFi4) is BsDec's; the matmul runs at the fixed HiFi2.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose_wh.h"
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
inline void bsd_zero1() {
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) sfpi::dst_reg[32 + s] = 0.0f;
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

template <MathFidelity F>
inline void mmf_init(uint32_t in0, uint32_t in1) {
    state_configure(in1, in0, __builtin_LINE());
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, 0)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0)));
}
template <MathFidelity F>
inline void mmf(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst)));
}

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
    const uint32_t nj = get_arg_val<uint32_t>(0);
    if (nj == 0) return;
    CircularBuffer cw(cb_w), cs(cb_s), cg(cb_g), cl(cb_sel), co(cb_out), cv(cb_v), csb(cb_sb), cd(cb_dec), ca(cb_a);
    compute_kernel_hw_startup(cb_w, cb_v);
    MATH((ckernel::sfpu::bs_lutmac_init()));
    cl.wait_front(16);
    uint32_t held = 0;
    for (uint32_t q = 0; q < nj; q++) {
        const uint32_t meta = get_arg_val<uint32_t>(1 + q), cnt = meta & 0xff;
        if (meta >> 8) {   // a new group: the previous group's activation tiles out, this group's in
            if (held) ca.pop_front(held);
            ca.wait_front(PFX_RMAX * KT);   // one whole group per CB fill
            held = PFX_RMAX * KT;
        }
        // ---- decode column nt of expert e (bsdec_compute.cpp, output into cb_dec)
        reconfig_data_format_srca(cb_w);
        pack_reconfig_data_format(cb_v);
        copy_init(cb_w);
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
        cs.wait_front(NSO);
        csb.reserve_back(NSO);
        pack_reconfig_data_format(cb_sb);
        transpose_wh_init_short(cb_s);
        reconfig_data_format_srca(cb_s);
        for (uint32_t o = 0; o < NSO; o++) {
            tile_regs_acquire();
            transpose_wh_tile(cb_s, o, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sb);
            tile_regs_release();
        }
        csb.push_back(NSO);
        cs.pop_front(NSO);
        cv.wait_front(KT);
        csb.wait_front(NSO);
        cg.wait_front(1);
        cd.reserve_back(KT);
        pack_reconfig_data_format(cb_dec);
        for (uint32_t kt = 0; kt < KT; kt++) {
            tile_regs_acquire();
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_zero1, 0, VectorMode::RC_custom)));
            reconfig_data_format(cb_sb, cb_sel);
            matmul_init(cb_sel, cb_sb, 0);
            matmul_tiles(cb_sel, cb_sb, kt % 16, kt / 16, 1);
            reconfig_data_format_srca(cb_v);
            transpose_wh_init_short(cb_v);
            transpose_wh_tile(cb_v, kt, 0);
            reconfig_data_format_srca(cb_g);
            copy_init(cb_g);
            copy_tile(cb_g, 0, 2);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_apply, 0, VectorMode::RC_custom)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_dec);
            tile_regs_release();
        }
        cd.push_back(KT);
        cv.pop_front(KT);
        csb.pop_front(NSO);
        cg.pop_front(1);
        // ---- out = sum_k A[k] @ W[k] (ExpertMM v2 order: k ascending, one DEST accumulation, HiFi2)
        cd.wait_front(KT);
        reconfig_data_format(cb_dec, cb_a);
        pack_reconfig_data_format(cb_out);
        mmf_init<MathFidelity::HiFi2>(cb_a, cb_dec);
        for (uint32_t i = 0; i < cnt; i++) {   // every slot of the group against the one decoded column
            co.reserve_back(1);
            tile_regs_acquire();
            for (uint32_t k = 0; k < KT; k++) mmf<MathFidelity::HiFi2>(cb_a, cb_dec, i * KT + k, k, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            co.push_back(1);
        }
        cd.pop_front(KT);
    }
    if (held) ca.pop_front(held);
}
