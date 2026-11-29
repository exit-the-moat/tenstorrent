// SPDX-License-Identifier: Apache-2.0
// bsfp4 BsDec compute, per job (u, nt):
//  D2: code tiles (Bfp4 mantissas, forced shared exponent 128 -> +-c/2) -> DEST, SFPU LUT -> E2M1 values (exact),
//      packed bf16 -> cb_v (V^T tiles, the SWAP code layout)
//  S : per octet of 16 K tiles the FP8 scale tile image (S^T: rows n, columns group) transposed -> S [group, n], bf16
//  W : per K tile kt: Sx = Sel_{kt%16} @ S_{kt/16} (rows 0-15 <- group 2t, rows 16-31 <- group 2t+1; exact),
//      V = transpose(V^T tile kt), W = (V * Sx) * g_hi + (V * Sx) * g_lo (SFPU fp32), packed BF8 -> cb_out.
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
inline void bs_lut4_mac() {   // 4 tiles from DEST 0 (as emm4_compute.cpp)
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
inline void bsd_zero1() {   // DEST tile 1 = 0 (the Sx matmul accumulates)
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) sfpi::dst_reg[32 + s] = 0.0f;
}
inline void bsd_apply() {   // tile 0 = (V * Sx) * g; Sx = tile 1, g = tile 2 rows 0-3 (fp32, every lane)
    sfpi::vFloat g = sfpi::dst_reg[64];
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) {
        sfpi::vFloat v = sfpi::dst_reg[s] * sfpi::dst_reg[32 + s];
#ifdef BSD_BF16RNE   // round to bf16 first (RNE), as the host conversion fp32 -> bf16 -> BF8 does
        sfpi::vUInt u = sfpi::as<sfpi::vUInt>(v * g);
        u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
        sfpi::dst_reg[s] = sfpi::as<sfpi::vFloat>(u);
#else
        sfpi::dst_reg[s] = v * g;
#endif
    }
}
}  // namespace ckernel::sfpu
#endif

constexpr uint32_t cb_w = 0, cb_s = 1, cb_g = 3, cb_sel = 7, cb_out = 16, cb_v = 24, cb_sb = 25;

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
    constexpr uint32_t NSO = (KT + 15) / 16;
    const uint32_t nj = get_arg_val<uint32_t>(0);
    if (nj == 0) return;
    CircularBuffer cw(cb_w), cs(cb_s), cg(cb_g), cl(cb_sel), co(cb_out), cv(cb_v), csb(cb_sb);
    compute_kernel_hw_startup(cb_w, cb_v);
    MATH((ckernel::sfpu::bs_lutmac_init()));
    cl.wait_front(16);
    for (uint32_t q = 0; q < nj; q++) {
        // D2: codes -> E2M1 (V^T tiles, bf16)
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
        // S: scale tiles transposed -> S [group, n] (bf16)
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
        // W
        cv.wait_front(KT);
        csb.wait_front(NSO);
        cg.wait_front(1);
        pack_reconfig_data_format(cb_out);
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
            co.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            co.push_back(1);
        }
        cv.pop_front(KT);
        csb.pop_front(NSO);
        cg.pop_front(1);
    }
}
