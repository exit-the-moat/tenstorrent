// SPDX-License-Identifier: Apache-2.0
// bsfp4 ExpertMM4 compute: per job y[n] = g * sum_k x_k * V(code[k, n]) * S[k / 16, n] (one output N tile).
//  D2: code tiles (Bfp4 pages without exponent section; unpacker 0 forces the shared exponent 128, so it yields
//      x = +-c/2) -> DEST, SFPU SFPLUTFP32 maps c/2 -> the E2M1 value (exact), packed bf16 -> cb_dec
//  D1: the job's scale tiles (FP8_E4M3, 32 groups x 32 n per 16 K tiles) -> bf16 cb_sb
//  M : per octet of 16 K tiles: matmul with the group-split activation tiles (cb_a) -> P[group, n] in DEST;
//      SFPU Z += P * S; at the end the column sums of Z times g (bf16 hi + lo, cb_g) go to row 0 of the output tile.
// DEST is not cleared between sections: the P tiles and Z are zeroed explicitly.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/transpose_dest.h"
#include "api/dataflow/circular_buffer.h"
#ifdef BS_ACT
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#endif
#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {
// E2M1 magnitude from |x| = c/2 (SFPLUTFP32 breakpoints 0.5 1 1.5 2 3): x on [0,2), 2x-2 on [2,3), 4x-8 above; sign kept
inline void bs_lut4() {
    sfpi::vLut16ss s01(1.0f, 1.0f), s23(1.0f, 1.0f), s45(2.0f, 4.0f);
    sfpi::vLut16ii i01(0.0f, 0.0f), i23(0.0f, 0.0f), i45(-2.0f, -8.0f);
#pragma GCC unroll 128
    for (int s = 0; s < 128; s++) {
        sfpi::vFloat x = sfpi::dst_reg[s];
        sfpi::dst_reg[s] = sfpi::lut(x, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Retain);
    }
}
#ifndef BS_NOLUTMAC
// SFPLOADMACRO version of bs_lut4: one issue per 32 values (load t0, LUT on the MAD unit t1, store t2), LREG3 as VD
// (SFPLUTFP32 reads LREG3); table in LREG0-2 / 4-6 as before.
inline void bs_lutmac_init() {
    TTI_SFPLUTFP32(12, 6);  // instruction template 0 = sfplutfp32 (FP16 6-entry table, sign retained)
    constexpr uint32_t simple_bits = 0;
    constexpr uint32_t mad_bits = 0x00 | 0x40 | (0 << 3) | (4 + 0);
    constexpr uint32_t round_bits = 0;
    constexpr uint32_t store_bits = 0x00 | 0x40 | (2 << 3) | 3;  // the LUT (MAD unit) has 2 cycles latency
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
    TTI_SFPCONFIG(0, 4, 0);          // macro 0
    TTI_SFPCONFIG(0x110, 8, 1);      // misc: UsesLoadMod0ForStore, WaitForElapsedInstructions (macro 0)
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
#endif
inline void bs_zero013() {
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) {
        sfpi::dst_reg[s] = 0.0f;
        sfpi::dst_reg[32 + s] = 0.0f;
        sfpi::dst_reg[96 + s] = 0.0f;
    }
}
template <int TP>
inline void bs_sapply() {  // Z (tile 3) += P (tile TP) * S (tile 2); P = 0
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) {
        sfpi::vFloat p = sfpi::dst_reg[32 * TP + s];
        sfpi::vFloat sc = sfpi::dst_reg[64 + s];
        sfpi::vFloat z = sfpi::dst_reg[96 + s];
        sfpi::dst_reg[96 + s] = p * sc + z;
#ifndef BS_ZA
        sfpi::dst_reg[32 * TP + s] = 0.0f;
#endif
    }
}
inline void bs_sapply_rt(uint32_t tp) {
    if (tp) {
        bs_sapply<1>();
    } else {
        bs_sapply<0>();
    }
}
template <int HP>
inline sfpi::vFloat bs_colacc() {
    constexpr int h = HP >> 1, p = HP & 1;
    sfpi::vFloat a = sfpi::dst_reg[96 + 8 * h + p];
#pragma GCC unroll 8
    for (int k = 1; k < 8; k++) {
        const int f = h + 2 * (k >> 2), q = k & 3;
        a += sfpi::dst_reg[96 + 8 * f + 2 * q + p];
    }
    return a;
}
// column sums of Z (tile 3) x g (tile 2: slot 0 = g_hi, slot 1 = g_lo) -> row 0 of tile 0 (zero)
inline void bs_final() {
    sfpi::vFloat a0 = bs_colacc<0>(), a1 = bs_colacc<1>(), a2 = bs_colacc<2>(), a3 = bs_colacc<3>();
    sfpi::subvec_transp(a0, a1, a2, a3);
    sfpi::vFloat r = (a0 + a1) + (a2 + a3);
    sfpi::vFloat ghi = sfpi::dst_reg[64], glo = sfpi::dst_reg[65];
    r = r * ghi + r * glo;
    sfpi::vFloat z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
    sfpi::subvec_transp(r, z1, z2, z3);
    sfpi::dst_reg[0] = r;
    sfpi::dst_reg[1] = z1;
    sfpi::dst_reg[8] = z2;
    sfpi::dst_reg[9] = z3;
}
}  // namespace ckernel::sfpu
#endif

#ifdef BS_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define BZ(n) DeviceZoneScopedN(n)
#else
#define BZ(n)
#endif
constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_w2 = 4, cb_out = 16, cb_dec = 24, cb_sb = 25, cb_gt = 26;

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t SHARED = get_compile_time_arg_val(2);
    constexpr uint32_t BT = get_compile_time_arg_val(3);
    constexpr uint32_t SWAP = get_compile_time_arg_val(4);  // transposed V / S tiles: P^T = V^T (srcB) x X^T (srcA, unpacker transpose)
    constexpr uint32_t NSO = (KT + 15) / 16;
    const uint32_t nj = get_arg_val<uint32_t>(0);
    const uint32_t j0 = get_arg_val<uint32_t>(1);
#ifdef BS_SLIMRT
    const uint32_t nslot = get_common_arg_val<uint32_t>(0);
#else
    const uint32_t nslot = get_arg_val<uint32_t>(2);   // slots per A row (AROW: cb_a keyed by row = slot / nslot)
#endif
    CircularBuffer cw(cb_w), cw2(cb_w2), cs(cb_s), ca(cb_a), cg(cb_g), co(cb_out), cd(cb_dec), csb(cb_sb);
    compute_kernel_hw_startup(cb_w, cb_dec);
#ifdef BS_HS
    {   // tell both data-movement kernels the compute is up (their first pushes may only come now)
        CircularBuffer r0(10), r1(11);
        r0.reserve_back(1);
        r0.push_back(1);
        r1.reserve_back(1);
        r1.push_back(1);
    }
#endif
#ifdef BS_NOL1ACC
    PACK((llk_pack_reconfig_l1_acc(0)));
#endif
#ifdef BS_CDELAY
    for (volatile uint32_t d = 0; d < BS_CDELAY; d = d + 1) {
    }
#endif
#ifdef BS_FORCEON
    UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
    UNPACK((cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(128)));
    UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(1)));
    UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));
#endif
    abs_tile_init();
#ifndef BS_NOLUTMAC
    MATH((ckernel::sfpu::bs_lutmac_init()));
#endif
    uint32_t cur_slot = 0xFFFFFFFFu;
    for (uint32_t q = 0; q < nj; q++) {
        const uint32_t slot = (j0 + q) / NT;
        // D2: codes -> E2M1 values
        {BZ("D2");
        reconfig_data_format_srca(cb_w);
        copy_init(cb_w);
#ifndef BS_FORCEON
        UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
        UNPACK((cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(128)));
        UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(1)));
        UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));  // the forced exponent must be in place before the first copy
#endif
        uint32_t blk = 0;
        for (uint32_t c0 = 0; c0 < KT; c0 += BT, blk++) {
#ifdef BS_ALTBLK
            const bool odd = blk & 1;  // even blocks from the reader (cb_w), odd ones from the writer (cb_w2)
#else
#ifdef BS_JOBALT
            const bool odd = q & 1;                      // whole jobs alternate between the reader and the writer
#else
            const bool odd = blk >= (KT / BT + 1) / 2;   // first half of the job from the reader, second from the writer
#endif
#endif
            CircularBuffer& wq = odd ? cw2 : cw;
            const uint32_t qcb = odd ? cb_w2 : cb_w;
            wq.wait_front(BT);
            for (uint32_t i0 = 0; i0 < BT; i0 += 4) {
                cd.reserve_back(4);
#ifdef BS_SKIP_D2
                cd.push_back(4); continue;
#endif
                tile_regs_acquire();
#ifndef BS_NO_COPY
                for (uint32_t i = 0; i < 4; i++) copy_tile(qcb, i0 + i, i);
#endif
#ifndef BS_NO_LUT
#ifndef BS_NOLUTMAC
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_lut4_mac, 0, VectorMode::RC_custom)));
#else
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_lut4, 0, VectorMode::RC_custom)));
#endif
#endif
                tile_regs_commit();
                tile_regs_wait();
#ifndef BS_NO_PACK
#ifdef BS_DEC8
                if (i0 == 0 && c0 == 0) pack_reconfig_data_format(cb_dec);
#endif
                for (uint32_t i = 0; i < 4; i++) pack_tile(i, cb_dec);
#endif
                tile_regs_release();
                cd.push_back(4);
            }
            wq.pop_front(BT);
        }
        UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
#ifndef BS_FORCEON
        UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(0)));
        UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));
#endif
        }
        // D1: scales FP8 -> bf16
        {BZ("D1");
        cs.wait_front(NSO);
#ifdef BS_SKIP_D1
        csb.reserve_back(NSO); csb.push_back(NSO); cs.pop_front(NSO);
        if (false)
#endif
        {
        reconfig_data_format_srca(cb_s);
        copy_init(cb_s);
        for (uint32_t c0 = 0; c0 < NSO; c0 += 4) {
            const uint32_t nn = NSO - c0 < 4 ? NSO - c0 : 4;
            csb.reserve_back(nn);
            tile_regs_acquire();
            for (uint32_t i = 0; i < nn; i++) copy_tile(cb_s, c0 + i, i);
            tile_regs_commit();
            tile_regs_wait();
#ifdef BS_DEC8
            if (c0 == 0) pack_reconfig_data_format(cb_sb);
#endif
            for (uint32_t i = 0; i < nn; i++) pack_tile(i, cb_sb);
            tile_regs_release();
            csb.push_back(nn);
        }
        cs.pop_front(NSO);
        }
        }
        // M
        BZ("M");
        // cb_a key: a shared gate_up A is built once per A row (slot / nslot; row 0 for the plain call), the down A once
        // per slot (it holds one row per slot). SHARED with one row: the key never changes after the first job.
        const uint32_t akey = SHARED ? slot / nslot : slot;
        if (akey != cur_slot) {
            if (cur_slot != 0xFFFFFFFFu) {
                ca.pop_front(KT);
            }
            ca.wait_front(KT);
            cur_slot = akey;
        }
        if constexpr (SWAP) {
            reconfig_data_format(cb_a, cb_dec);
        } else {
            reconfig_data_format(cb_dec, cb_a);
        }
        cd.wait_front(KT);
        csb.wait_front(NSO);
        cg.wait_front(1);
#ifdef BS_SKIP_M
        co.reserve_back(1); co.push_back(1); cd.pop_front(KT); csb.pop_front(NSO); cg.pop_front(1); continue;
#endif
        tile_regs_acquire();
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_zero013, 0, VectorMode::RC_custom)));
        for (uint32_t o = 0; o < NSO; o++) {
            const uint32_t tp = o & 1, k0 = 16 * o, nk = KT - k0 < 16 ? KT - k0 : 16;
#ifndef BS_NO_MM
            if constexpr (SWAP) {
                matmul_init(cb_dec, cb_a, 1);
                for (uint32_t k = 0; k < nk; k++) matmul_tiles(cb_dec, cb_a, k0 + k, k0 + k, tp);
            } else {
                matmul_init(cb_a, cb_dec);
                for (uint32_t k = 0; k < nk; k++) matmul_tiles(cb_a, cb_dec, k0 + k, k0 + k, tp);
            }
#endif
            copy_init(cb_sb);
            copy_tile(cb_sb, o, 2);
#ifndef BS_NO_SAPPLY
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_sapply_rt, 0, VectorMode::RC_custom, tp)));
#endif
#ifdef BS_ZA   // S95: P (tile tp) cleared by 4 ZEROACC after the SFPU instead of 32 SFPU stores (bitwise)
            MATH(({
                TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
                for (uint32_t f = 0; f < 4; f++) TT_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_3, get_dest_index_in_faces(tp, f));
            }));
#endif
        }
        if constexpr (SWAP) {  // Z^T -> Z, then the column sums as before
            transpose_dest_init<true, true>();
            transpose_dest<true, true>(3);
        }
        copy_init(cb_g);
        copy_tile(cb_g, 0, 2);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_final, 0, VectorMode::RC_custom)));
#ifdef BS_ACT
        if ((q & 1) == 0) {   // gate row: park it (bf16, as the unfused y)
            CircularBuffer cgt(cb_gt);
            tile_regs_commit();
            cgt.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_gt);
            tile_regs_release();
            cgt.push_back(1);
        } else {              // up row in dst0 (fp32): a = tanh(g / 4) sigmoid(g) tanh(u / 25)
            CircularBuffer cgt(cb_gt);
            cgt.wait_front(1);
            reconfig_data_format_srca(cb_gt);
            copy_init(cb_gt);
            copy_tile(cb_gt, 0, 1);
            copy_tile(cb_gt, 0, 2);
#if defined(BS_ROWACT) && !defined(BS_SILU)
            // (ink-ep) only row 0 of the tile carries the 32 outputs: the same SFPU functions on the first 2 iterations
            // (rows 0-3) of faces 0 and 1 (VectorMode::R, ITERATIONS 2; 1 is too few) instead of 4 faces x 8: bitwise
            // identical row 0, 4.3 -> ~0.8 us per (gate, up) pair (emm4x 117.6 -> 109.7 us, layer 7, device 0)
#define BS_AR_U(FN, T, IDX, ...) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, T, IDX, VectorMode::R, ##__VA_ARGS__)))
#define BS_AR_MUL(A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, 2, DST_ACCUM_MODE), A, B, O, VectorMode::R)))
            binop_with_scalar_tile_init();
            BS_AR_U(calculate_binop_with_scalar, (APPROX, MUL_UNARY, 2, DST_ACCUM_MODE), 1, 0x3E800000u);   // 0.25
            BS_AR_U(calculate_binop_with_scalar, (APPROX, MUL_UNARY, 2, DST_ACCUM_MODE), 0, 0x3D23D70Au);   // 0.04
            tanh_tile_init();
            BS_AR_U(calculate_tanh, (false, DST_ACCUM_MODE, 2), 1);
            BS_AR_U(calculate_tanh, (false, DST_ACCUM_MODE, 2), 0);
            sigmoid_tile_init();
            BS_AR_U(calculate_sigmoid, (false, DST_ACCUM_MODE, 2), 2);
            mul_binary_tile_init();
            BS_AR_MUL(1, 2, 1);
            BS_AR_MUL(1, 0, 1);
#endif
#if !defined(BS_ROWACT) && !defined(BS_SILU)   // (no #else: mk_emm4x.py pairs the first #else after the act ifdef)
            binop_with_scalar_tile_init();
            mul_unary_tile(1, 0x3E800000u);   // 0.25
            mul_unary_tile(0, 0x3D23D70Au);   // 0.04
            tanh_tile_init();
            tanh_tile(1);
            tanh_tile(0);
            sigmoid_tile_init();
            sigmoid_tile(2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            mul_binary_tile(1, 0, 1);
#endif
#ifdef BS_SILU   // Qwen4: standard SwiGLU, silu(g) * u (dst1 = g, dst2 = g, dst0 = u)
            sigmoid_tile_init();
            sigmoid_tile(2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            mul_binary_tile(1, 0, 1);
#endif
            tile_regs_commit();
            co.reserve_back(1);
            tile_regs_wait();
            pack_tile(1, cb_out);
            tile_regs_release();
            co.push_back(1);
            cgt.pop_front(1);
            abs_tile_init();   // restore the decode's SFPU state (address modes, load macro)
#ifndef BS_NOLUTMAC
            MATH((ckernel::sfpu::bs_lutmac_init()));
#endif
        }
#else
        tile_regs_commit();
        co.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);
#endif
        cd.pop_front(KT);
        csb.pop_front(NSO);
        cg.pop_front(1);
    }
    if (cur_slot != 0xFFFFFFFFu) {
        ca.pop_front(KT);
    }
}
