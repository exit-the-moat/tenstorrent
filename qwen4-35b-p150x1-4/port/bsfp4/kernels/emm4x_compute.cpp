// SPDX-License-Identifier: Apache-2.0
// ink-ep: tailp header rev 1 (headers are not part of the JIT cache key: bump this line when tailp_*.hpp change)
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
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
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
inline void bs_zadd() {   // Z (tile 3) += tile 0 (a helper's partial, fp32), tile 0 = 0 (the output tile starts zero)
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) {
        sfpi::vFloat z = sfpi::dst_reg[96 + s];
        sfpi::vFloat h = sfpi::dst_reg[s];
        sfpi::dst_reg[96 + s] = z + h;
        sfpi::dst_reg[s] = 0.0f;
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
inline void bs_fma_row0() {  // dst0 += dst1 * dst2 on rows 0-3 of faces 0 and 1 (exact fp32 FMA; 2 vec regs per face cover all 16 cols of row 0)
    sfpi::dst_reg[0] = sfpi::dst_reg[32] * sfpi::dst_reg[64] + sfpi::dst_reg[0];
    sfpi::dst_reg[1] = sfpi::dst_reg[33] * sfpi::dst_reg[65] + sfpi::dst_reg[1];
    sfpi::dst_reg[8] = sfpi::dst_reg[40] * sfpi::dst_reg[72] + sfpi::dst_reg[8];
    sfpi::dst_reg[9] = sfpi::dst_reg[41] * sfpi::dst_reg[73] + sfpi::dst_reg[9];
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
constexpr uint32_t cb_zr = 28, cb_zs = 29;   // bsfp4 S31 K-split

#include "tailp_compute.hpp"

template <uint32_t CT0, uint32_t RT0, uint32_t ACTP, uint32_t CBD>
inline void emm4_phase() {
    constexpr uint32_t KT = get_compile_time_arg_val(CT0 + 0);
    constexpr uint32_t NT = get_compile_time_arg_val(CT0 + 1);
    constexpr uint32_t SHARED = get_compile_time_arg_val(CT0 + 2);
    constexpr uint32_t BT = get_compile_time_arg_val(CT0 + 3);
    constexpr uint32_t SWAP = get_compile_time_arg_val(CT0 + 4);  // transposed V / S tiles: P^T = V^T (srcB) x X^T (srcA, unpacker transpose)
    constexpr uint32_t NSO = (KT + 15) / 16;
    const uint32_t nj = get_arg_val<uint32_t>(RT0 + 0);
    const uint32_t j0 = get_arg_val<uint32_t>(RT0 + 1);
#ifdef BS_SLIMRT
    const uint32_t kjb = 0, kst = 0;
#else
    const uint32_t kjb = get_arg_val<uint32_t>(RT0 + 2), kst = get_arg_val<uint32_t>(RT0 + 3);   // S31: unit base, task stride
#endif
#ifdef BS_KS1
    constexpr uint32_t KS = ACTP ? BS_KS1 : BS_KS2;   // bsfp4 S31: K parts per unit (see mk_ksplit.py)
#else
    constexpr uint32_t KS = 1;
#endif
    constexpr uint32_t SUBS = ACTP ? 2 : 1;            // sub-jobs per task (gate, up)
    CircularBuffer cw(cb_w), cw2(cb_w2), cs(cb_s), ca(cb_a), cg(cb_g), co(cb_out), cd(CBD), csb(cb_sb);
    compute_kernel_hw_startup(cb_w, CBD);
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
    for (uint32_t q = 0; q < (KS > 1 ? nj * SUBS : nj); q++) {
        const uint32_t kv = j0 + (q / SUBS) * kst, kp = KS > 1 ? kv % KS : 0, ku = kv / KS;
        const uint32_t slot = KS > 1 ? (ACTP ? kjb + 2 * ku + (q & 1) : kjb + ku) / NT : (j0 + q) / NT;
        const uint32_t pb0 = KS > 1 ? kp * (KT / BT) / KS : 0, nbp = KS > 1 ? (kp + 1) * (KT / BT) / KS - pb0 : KT / BT;
        const uint32_t pk0 = pb0 * BT, pk1 = (pb0 + nbp) * BT, pkn = pk1 - pk0;
        // D2: codes -> E2M1 values
        {BZ("D2");
        reconfig_data_format_srca(cb_w);
        copy_tile_init(cb_w);
#ifndef BS_FORCEON
        UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
        UNPACK((cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(128)));
        UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(1)));
        UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));  // the forced exponent must be in place before the first copy
#endif
        uint32_t blk = 0;
        for (uint32_t c0 = pk0; c0 < pk1; c0 += BT, blk++) {
#ifdef BS_ALTBLK
            const bool odd = blk & 1;  // even blocks from the reader (cb_w), odd ones from the writer (cb_w2)
#else
#ifdef BS_JOBALT
            const bool odd = q & 1;                      // whole jobs alternate between the reader and the writer
#else
            const bool odd = blk >= (nbp + 1) / 2;   // first half of the job (part) from the reader, second from the writer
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
                if (i0 == 0 && c0 == 0) pack_reconfig_data_format(CBD);
#endif
                for (uint32_t i = 0; i < 4; i++) pack_tile(i, CBD);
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
        copy_tile_init(cb_s);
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
        if (slot != cur_slot) {
            if (cur_slot != 0xFFFFFFFFu && !SHARED) {
                ca.pop_front(KT);
            }
            if (cur_slot == 0xFFFFFFFFu || !SHARED) {
                ca.wait_front(KT);
            }
            cur_slot = slot;
        }
        if constexpr (SWAP) {
            reconfig_data_format(cb_a, CBD);
        } else {
            reconfig_data_format(CBD, cb_a);
        }
        cd.wait_front(pkn);
        csb.wait_front(NSO);
        cg.wait_front(1);
#ifdef BS_SKIP_M
        co.reserve_back(1); co.push_back(1); cd.pop_front(pkn); csb.pop_front(NSO); cg.pop_front(1); continue;
#endif
        tile_regs_acquire();
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_zero013, 0, VectorMode::RC_custom)));
        for (uint32_t o = 0; o < NSO; o++) {
            const uint32_t tp = o & 1, k0 = 16 * o, nk = KT - k0 < 16 ? KT - k0 : 16;
#ifndef BS_NO_MM
            if constexpr (SWAP) {
                matmul_init(CBD, cb_a, 1);
                for (uint32_t kk = (k0 > pk0 ? k0 : pk0); kk < (k0 + nk < pk1 ? k0 + nk : pk1); kk++) matmul_tiles(CBD, cb_a, kk - pk0, kk, tp);
            } else {
                matmul_init(cb_a, CBD);
                for (uint32_t kk = (k0 > pk0 ? k0 : pk0); kk < (k0 + nk < pk1 ? k0 + nk : pk1); kk++) matmul_tiles(cb_a, CBD, kk, kk - pk0, tp);
            }
#endif
            copy_tile_init(cb_sb);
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
        if constexpr (KS > 1) {
            if (kp + 1 < KS) {   // helper: Z^T (fp32) -> cb_zs (the writer sends it to the owner); no sums / output
                CircularBuffer czs(cb_zs);
                tile_regs_commit();
                czs.reserve_back(1);
                tile_regs_wait();
                pack_reconfig_data_format(cb_zs);
                pack_tile(3, cb_zs);
                pack_reconfig_data_format(CBD);
                tile_regs_release();
                czs.push_back(1);
                cd.pop_front(pkn);
                csb.pop_front(NSO);
                cg.pop_front(1);
                continue;
            }
            CircularBuffer czr(cb_zr);   // owner: + the helpers' partials (part order), exact fp32 adds
            czr.wait_front(KS - 1);
            reconfig_data_format_srca(cb_zr);
            copy_tile_init(cb_zr);
            for (uint32_t h = 0; h < KS - 1; h++) {
                copy_tile(cb_zr, h, 0);
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_zadd, 0, VectorMode::RC_custom)));
            }
            czr.pop_front(KS - 1);
            reconfig_data_format_srca(cb_g);
        }
        if constexpr (SWAP) {  // Z^T -> Z, then the column sums as before
            transpose_dest_init<true, true>();
            transpose_dest<true, true>(3);
        }
        copy_tile_init(cb_g);
        copy_tile(cb_g, 0, 2);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_final, 0, VectorMode::RC_custom)));
        if constexpr (ACTP) {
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
            copy_tile_init(cb_gt);
            copy_tile(cb_gt, 0, 1);
            copy_tile(cb_gt, 0, 2);
#if defined(BS_ROWACT) && !defined(BS_SILU)
            // (ink-ep) only row 0 of the tile carries the 32 outputs: the same SFPU functions on the first 2 iterations
            // (rows 0-3) of faces 0 and 1 (VectorMode::R, ITERATIONS 2; 1 is too few) instead of 4 faces x 8: bitwise
            // identical row 0, 4.3 -> ~0.8 us per (gate, up) pair (emm4x 117.6 -> 109.7 us, layer 7, device 0)
#define BS_AR_U(FN, T, IDX, ...) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, T, IDX, VectorMode::R, ##__VA_ARGS__)))
#define BS_AR_MUL(A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, 2, DST_ACCUM_MODE), A, B, O, VectorMode::R)))
            binop_with_scalar_tile_init();
            BS_AR_U(calculate_binop_with_scalar, (APPROX, MUL_UNARY, 2), 1, 0x3E800000u);   // 0.25
            BS_AR_U(calculate_binop_with_scalar, (APPROX, MUL_UNARY, 2), 0, 0x3D23D70Au);   // 0.04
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
#ifdef BS_SILU   // Qwen4 SwiGLU: silu(g) * u (pb12c fix, as emm4_compute.cpp)
#if defined(BS_ROWACT) && defined(BS_ROW_SILU)
#define BS_AR_U2(FN, T, IDX, ...) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, T, IDX, VectorMode::R, ##__VA_ARGS__)))
#define BS_AR_MUL2(A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, 2, DST_ACCUM_MODE), A, B, O, VectorMode::R)))
            sigmoid_tile_init();
            BS_AR_U2(calculate_sigmoid, (false, DST_ACCUM_MODE, 2), 2);
            mul_binary_tile_init();
            BS_AR_MUL2(1, 2, 1);
            BS_AR_MUL2(1, 0, 1);
#else
            sigmoid_tile_init();
            sigmoid_tile(2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            mul_binary_tile(1, 0, 1);
#endif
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
        } else {
        tile_regs_commit();
        co.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);
        }

        cd.pop_front(pkn);
        csb.pop_front(NSO);
        cg.pop_front(1);
    }
    if (cur_slot != 0xFFFFFFFFu) {
        ca.pop_front(KT);
    }
}


// two phases (gate_up + act, down); compile-time args [phase-1 (5), phase-2 (5)], runtime [nj1, j01, nj2, j02]
inline void cb_rewind(uint32_t cb) {
#ifndef TRISC_MATH   // the math thread has no CB interface
    LocalCBInterface& i = get_local_cb_interface(cb);
    i.fifo_rd_ptr = i.fifo_wr_ptr = i.fifo_limit - i.fifo_size;
    i.fifo_wr_tile_ptr = 0;
#endif
}

#ifdef TRISC_PACK
inline void cb_drain4() {
    for (uint32_t c : (const uint32_t[]){24u, cb_sb, cb_out, cb_gt}) cb_reserve_back(c, get_local_cb_interface(c).fifo_num_pages);
#ifdef BS_KS1
    cb_reserve_back(cb_zs, get_local_cb_interface(cb_zs).fifo_num_pages);
#endif
}
#endif

constexpr uint32_t QT_V = 12, QT_SH = 13, QT_D = 14, QT_H = 15, QT_INJ = 17, QT_PART = 18, QT_OUT = 20;

template <uint32_t K, uint32_t HAS_SH>
inline void q4_tail_compute_phase() {
    CircularBuffer cv(QT_V), csh(QT_SH), cd(QT_D), ch(QT_H), cinj(QT_INJ), cpart(QT_PART), cout(QT_OUT);
    cv.wait_front(K + HAS_SH);
    if constexpr (HAS_SH) csh.wait_front(1);
    reconfig_data_format(QT_D, QT_V);
    mul_tiles_bcast_scalar_init_short(QT_D, QT_V);
    cpart.reserve_back(1);
    tile_regs_acquire();
    if constexpr (HAS_SH) {
        mul_tiles_bcast_scalar(QT_SH, QT_V, 0, K, 0);
    }
    cd.wait_front(K);
    for (uint32_t j = 0; j < K; j++) {
        mul_tiles_bcast_scalar(QT_D, QT_V, j, j, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(QT_PART);
    pack_tile(0, QT_PART);
    tile_regs_release();
    cpart.push_back(1);
    cd.pop_front(K);
    if constexpr (HAS_SH) csh.pop_front(1);
    cv.pop_front(K + HAS_SH);

    cpart.wait_front(1);
    ch.wait_front(4);
    cinj.wait_front(4);
    reconfig_data_format_srca(QT_H);
    copy_tile_init(QT_H);
    for (uint32_t s = 0; s < 4; s++) {
        cout.reserve_back(1);
        tile_regs_acquire();
        copy_tile(QT_H, s, 0);
        copy_tile(QT_INJ, s, 1);
        copy_tile(QT_PART, 0, 2);
#ifdef BS_Q4TAIL_ROW0
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_fma_row0, 0, VectorMode::RC_custom)));
#else
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, QT_OUT);
        tile_regs_release();
        cout.push_back(1);
    }
    cpart.pop_front(1);
    ch.pop_front(4);
    cinj.pop_front(4);
}

void kernel_main() {
    emm4_phase<0, 0, 1, 24>();
    // produced CBs (packer) empty, then all pointers back to the CB starts (see emm4x_dm.cpp)
    PACK((cb_drain4()));
    for (uint32_t c : (const uint32_t[]){cb_w, cb_s, cb_g, cb_a, cb_w2, cb_out, 24u, 27u, cb_sb, cb_gt}) cb_rewind(c);
#ifdef BS_KS1
    cb_rewind(cb_zr);
    cb_rewind(cb_zs);
#endif
#ifdef BS_SLIMRT
    emm4_phase<5, 2, 0, 27>();
#else
    emm4_phase<5, 4, 0, 27>();
#endif
    if constexpr (get_compile_time_arg_val(10) == 2) {   // Q4 TAIL (Combine + Inject)
        const uint32_t tn = get_arg_val<uint32_t>(4);
        if (tn) q4_tail_compute_phase<get_compile_time_arg_val(11), get_compile_time_arg_val(12)>();
    } else if constexpr (get_compile_time_arg_val(10) == 1) {   // Inkling TAIL
        const uint32_t tn = get_arg_val<uint32_t>(8);
        if (tn) tail_compute_phase(tn);
    }
}
