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
#include "api/compute/eltwise_binary.h"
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
        sfpi::dst_reg[32 * TP + s] = 0.0f;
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
}  // namespace ckernel::sfpu
#endif

#ifdef BS_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define BZ(n) DeviceZoneScopedN(n)
#else
#define BZ(n)
#endif
// ---- bsfp4 S44 ExpertMMV compute (verify pass, M tokens): the helpers above are emm4x_compute.cpp's (lines 1-132) ----
// Per job (touched expert u, N tile or gate/up pair): D2 + D1 of the job's sub-jobs once (cb_dec holds NSUB x KT tiles,
// cb_sb NSUB x NSO), then the M pass once per routed slot of u with that slot's activation (cb_a, KT tiles, alternating
// between two buffers): the same instruction sequence as the 1-token emm4x per (slot, tile), so every row is bitwise.
// Loop counts come from the reader's control page (cb_ctl: [nj, R_0 .. R_nj-1]); UNPACK reads it and hands each value
// to MATH and PACK through the TRISC mailboxes (a CB wait is UNPACK-only).

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// bsfp4 S45 token pairs (PK = 2, transposed DEST): P^T (tile 0) holds token 0 in columns 0-15 (faces 0, 2) and token 1
// in columns 16-31 (faces 1, 3), the groups of sub-octet h; Z_j (tile 2 + j) column block h += P^T block j * S^T block h,
// the 1-token sapply's MAD per element at the 1-token positions (block = face column half). P = 0 afterwards.
template <int H>
inline void bs_sapply2() {
#if defined(BS_SA2_EMPTY)   // S91 probe: the call overhead only (numerics wrong)
#elif defined(BS_SA2_HOIST)   // S91: one scale load per (i, vf) for both tokens (the same element), same MADs
#pragma GCC unroll 8
    for (int i = 0; i < 8; i++) {
#pragma GCC unroll 2
        for (int vf = 0; vf < 2; vf++) {
            const int dst = 8 * (2 * vf + H) + i;
            sfpi::vFloat sc = sfpi::dst_reg[32 + dst];
#pragma GCC unroll 2
            for (int j = 0; j < 2; j++) {
                const int src = 8 * (2 * vf + j) + i;
                sfpi::vFloat p = sfpi::dst_reg[src];
                sfpi::vFloat z = sfpi::dst_reg[64 + 32 * j + dst];
                sfpi::dst_reg[64 + 32 * j + dst] = p * sc + z;
#ifndef BS_SA2_NOZ
                sfpi::dst_reg[src] = 0.0f;
#endif
            }
        }
    }
#else
#pragma GCC unroll 8
    for (int i = 0; i < 8; i++) {
#pragma GCC unroll 2
        for (int vf = 0; vf < 2; vf++) {
#pragma GCC unroll 2
            for (int j = 0; j < 2; j++) {
                const int src = 8 * (2 * vf + j) + i, dst = 8 * (2 * vf + H) + i;
                sfpi::vFloat p = sfpi::dst_reg[src];
                sfpi::vFloat sc = sfpi::dst_reg[32 + dst];
                sfpi::vFloat z = sfpi::dst_reg[64 + 32 * j + dst];
                sfpi::dst_reg[64 + 32 * j + dst] = p * sc + z;
#ifndef BS_SA2_NOZ
                sfpi::dst_reg[src] = 0.0f;
#endif
            }
        }
    }
#endif
}
template <int H>
inline void bs_sapply2_n1() {
#pragma GCC unroll 8
    for (int i = 0; i < 8; i++) {
#pragma GCC unroll 2
        for (int vf = 0; vf < 2; vf++) {
            const int dst = 8 * (2 * vf + H) + i;
            sfpi::vFloat sc = sfpi::dst_reg[32 + dst];
            const int src = 8 * (2 * vf) + i;
            sfpi::vFloat p = sfpi::dst_reg[src];
            sfpi::vFloat z = sfpi::dst_reg[64 + dst];
            sfpi::dst_reg[64 + dst] = p * sc + z;
        }
    }
}
inline void bs_sapply2_rt_n(uint32_t h, uint32_t n) {
    if (n == 1) {
        if (h) bs_sapply2_n1<1>();
        else bs_sapply2_n1<0>();
    } else {
        if (h) bs_sapply2<1>();
        else bs_sapply2<0>();
    }
}
inline void bs_sapply2_rt(uint32_t h) {
    if (h) {
        bs_sapply2<1>();
    } else {
        bs_sapply2<0>();
    }
}
inline void bs_zero023() {
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) {
        sfpi::dst_reg[s] = 0.0f;
        sfpi::dst_reg[64 + s] = 0.0f;
        sfpi::dst_reg[96 + s] = 0.0f;
    }
}
inline void bs_zero02() {
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) {
        sfpi::dst_reg[s] = 0.0f;
        sfpi::dst_reg[64 + s] = 0.0f;
    }
}
inline void bs_copy_row0_2to3() {
    sfpi::vFloat v0 = sfpi::dst_reg[64 + 0];
    sfpi::vFloat v1 = sfpi::dst_reg[64 + 1];
    sfpi::vFloat v2 = sfpi::dst_reg[64 + 8];
    sfpi::vFloat v3 = sfpi::dst_reg[64 + 9];
    sfpi::dst_reg[96 + 0] = v0;
    sfpi::dst_reg[96 + 1] = v1;
    sfpi::dst_reg[96 + 8] = v2;
    sfpi::dst_reg[96 + 9] = v3;
}
template <int ZT, int HP>
inline sfpi::vFloat bs_colacc_t() {
    constexpr int h = HP >> 1, p = HP & 1;
    sfpi::vFloat a = sfpi::dst_reg[32 * ZT + 8 * h + p];
#pragma GCC unroll 8
    for (int k = 1; k < 8; k++) {
        const int f = h + 2 * (k >> 2), q = k & 3;
        a += sfpi::dst_reg[32 * ZT + 8 * f + 2 * q + p];
    }
    return a;
}
// bs_final on Z tile ZT with g in tile 1; the row goes to row 0 of tile ZT (the rest of ZT zeroed, as tile 0 there)
template <int ZT>
inline void bs_final_t() {
    sfpi::vFloat a0 = bs_colacc_t<ZT, 0>(), a1 = bs_colacc_t<ZT, 1>(), a2 = bs_colacc_t<ZT, 2>(), a3 = bs_colacc_t<ZT, 3>();
    sfpi::subvec_transp(a0, a1, a2, a3);
    sfpi::vFloat r = (a0 + a1) + (a2 + a3);
    sfpi::vFloat ghi = sfpi::dst_reg[32], glo = sfpi::dst_reg[33];
    r = r * ghi + r * glo;
    sfpi::vFloat z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
    sfpi::subvec_transp(r, z1, z2, z3);
#ifndef EMMV_FASTFIN
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) sfpi::dst_reg[32 * ZT + s] = 0.0f;
#endif
    sfpi::dst_reg[32 * ZT + 0] = r;
    sfpi::dst_reg[32 * ZT + 1] = z1;
    sfpi::dst_reg[32 * ZT + 8] = z2;
    sfpi::dst_reg[32 * ZT + 9] = z3;
}
inline void bs_final_rt(uint32_t zt) {
    if (zt == 3) {
        bs_final_t<3>();
    } else {
        bs_final_t<2>();
    }
}
}  // namespace ckernel::sfpu
#endif
#ifdef BS_MZ
#define MZ(n) DeviceZoneScopedN(n)
#else
#define MZ(n)
#endif
constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_ctl = 5, cb_out = 16, cb_dec = 24, cb_sb = 25, cb_gt = 26;

inline uint32_t ctl_get(uint32_t idx) {
    uint32_t v = 0;
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_ctl).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        v = p[idx];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, v);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, v);
    }));
    MATH(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    PACK(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    return v;
}

template <uint32_t KT, uint32_t BT>
inline void dec_sub(CircularBuffer& cw, CircularBuffer& cd, CircularBuffer& cs, CircularBuffer& csb) {
    constexpr uint32_t NSO = (KT + 15) / 16;
#ifdef BS_NODEC   // S99 probe (timing only): codes / scales consumed, no decode math (cb_dec / cb_sb pushed as is)
    for (uint32_t c0 = 0; c0 < KT; c0 += BT) {
        cw.wait_front(BT);
        for (uint32_t i0 = 0; i0 < BT; i0 += 4) { cd.reserve_back(4); cd.push_back(4); }
        cw.pop_front(BT);
    }
    cs.wait_front(NSO);
    csb.reserve_back(NSO);
    csb.push_back(NSO);
    cs.pop_front(NSO);
    return;
#endif
    {BZ("D2");
    reconfig_data_format_srca(cb_w);
    copy_tile_init(cb_w);
#ifndef BS_FORCEON
    UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
    UNPACK((cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(128)));
    UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(1)));
    UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));
#endif
    for (uint32_t c0 = 0; c0 < KT; c0 += BT) {
        cw.wait_front(BT);
        for (uint32_t i0 = 0; i0 < BT; i0 += 4) {
            cd.reserve_back(4);
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; i++) copy_tile(cb_w, i0 + i, i);
#ifndef BS_NOLUTMAC
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_lut4_mac, 0, VectorMode::RC_custom)));
#else
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_lut4, 0, VectorMode::RC_custom)));
#endif
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < 4; i++) pack_tile(i, cb_dec);
            tile_regs_release();
            cd.push_back(4);
        }
        cw.pop_front(BT);
    }
    UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
#ifndef BS_FORCEON
    UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(0)));
    UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));
#endif
    }
    {BZ("D1");
    cs.wait_front(NSO);
    reconfig_data_format_srca(cb_s);
    copy_tile_init(cb_s);
    for (uint32_t c0 = 0; c0 < NSO; c0 += 4) {
        const uint32_t nn = NSO - c0 < 4 ? NSO - c0 : 4;
        csb.reserve_back(nn);
        tile_regs_acquire();
        for (uint32_t i = 0; i < nn; i++) copy_tile(cb_s, c0 + i, i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < nn; i++) pack_tile(i, cb_sb);
        tile_regs_release();
        csb.push_back(nn);
    }
    cs.pop_front(NSO);
    }
}

// the M pass of sub-job sb (decoded tiles at sb * KT, scale tiles at sb * NSO, g tile sb); leaves the row in DEST tile 0
// inside an acquired section (the caller commits / packs)
template <uint32_t KT, uint32_t SWAP>
inline void mpass(uint32_t sb, uint32_t ao) {
    constexpr uint32_t NSO = (KT + 15) / 16;
    if constexpr (SWAP) {
        reconfig_data_format(cb_a, cb_dec);
    } else {
        reconfig_data_format(cb_dec, cb_a);
    }
    tile_regs_acquire();
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_zero013, 0, VectorMode::RC_custom)));
    {MZ("Mmm");
    for (uint32_t o = 0; o < NSO; o++) {
        const uint32_t tp = o & 1, k0 = 16 * o, nk = KT - k0 < 16 ? KT - k0 : 16;
#ifndef BS_NO_MM
        if constexpr (SWAP) {
            matmul_init(cb_dec, cb_a, 1);
            for (uint32_t kk = k0; kk < k0 + nk; kk++) matmul_tiles(cb_dec, cb_a, sb * KT + kk, ao + kk, tp);
        } else {
            matmul_init(cb_a, cb_dec);
            for (uint32_t kk = k0; kk < k0 + nk; kk++) matmul_tiles(cb_a, cb_dec, ao + kk, sb * KT + kk, tp);
        }
#endif
        copy_tile_init(cb_sb);
        copy_tile(cb_sb, sb * NSO + o, 2);
#ifndef BS_NO_SAPPLY
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_sapply_rt, 0, VectorMode::RC_custom, tp)));
#endif
    }
    }
    {MZ("Mfin");
    if constexpr (SWAP) {
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(3);
    }
    copy_tile_init(cb_g);
    copy_tile(cb_g, sb, 2);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_final, 0, VectorMode::RC_custom)));
    }
}


#ifndef BS_MMT   // S95 probe: BS_MMT=0 drops the in1 transpose (timing only, numerics wrong)
#define BS_MMT 1
#endif
// PK = 2: one M pass for n <= 2 slots packed in one activation tile (rows 16 j + ...), finals into tiles 2 + j
template <uint32_t KT, uint32_t SWAP, bool ACQ = true>
inline void mpass2(uint32_t sb, uint32_t n, uint32_t ao) {
    static_assert(SWAP, "token pairs need the transposed (SWAP) layout");
#ifdef BS_NOPASS
    if constexpr (ACQ) tile_regs_acquire();
    return;
#endif
    constexpr uint32_t NSO = (KT + 15) / 16;
    reconfig_data_format(cb_a, cb_dec);
    if constexpr (ACQ) tile_regs_acquire();
#if defined(EMMV_N1ZERO) || defined(EMMV_N1_INREG)
    if (n == 1) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_zero02, 0, VectorMode::RC_custom)));
    } else {
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_zero023, 0, VectorMode::RC_custom)));
    }
#else
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_zero023, 0, VectorMode::RC_custom)));
#endif
    for (uint32_t o = 0; o < NSO; o++) {
        copy_tile_init(cb_sb);
        copy_tile(cb_sb, sb * NSO + o, 1);
        for (uint32_t h = 0; h < 2; h++) {
            const uint32_t k0 = 16 * o + 8 * h, k1 = k0 + 8 < KT ? k0 + 8 : KT;
#ifndef BS_NO_MM2
            if (k0 < k1) {
#ifdef BS_MMI1   // S91: one matmul init per octet (the SFPU call in between leaves the matmul MOP / unpacker state alone)
                if (h == 0) matmul_init(cb_dec, cb_a, BS_MMT);
#else
                matmul_init(cb_dec, cb_a, BS_MMT);
#endif
                for (uint32_t kk = k0; kk < k1; kk++) matmul_tiles(cb_dec, cb_a, sb * KT + kk, ao + kk, 0);
            }
#endif
#ifndef BS_NO_SA2
            #ifdef EMMV_N1FAST
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_sapply2_rt_n, 0, VectorMode::RC_custom, h, n)));
#else
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_sapply2_rt, 0, VectorMode::RC_custom, h)));
#endif
#endif
#ifdef BS_SA2_ZA   // S94 probe: P = 0 by 4 ZEROACC (faces of tile 0) after the SFPU, instead of 32 SFPU stores (with BS_SA2_NOZ)
            MATH(({
                TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
                for (uint32_t f = 0; f < 4; f++) TT_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_3, get_dest_index_in_faces(0, f));
            }));
#endif
        }
    }
    transpose_dest_init<true, true>();
    for (uint32_t j = 0; j < n; j++) transpose_dest<true, true>(2 + j);
    copy_tile_init(cb_g);
    copy_tile(cb_g, sb, 1);
    for (uint32_t j = 0; j < n; j++)
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_final_rt, 0, VectorMode::RC_custom, 2 + j)));
}

// compile-time args: [BT, SWAP, PK, M, FUSED, KT1, ACT1, KT2, COMB]: phase 1 (KT1, ACT1), and with FUSED phase 2 (KT2, down)
// after the CB rewind (S49: gate_up + act and down in one program)
template <uint32_t KT, uint32_t ACT>
inline void cphase() {
    constexpr uint32_t BT = get_compile_time_arg_val(0);
    constexpr uint32_t SWAP = get_compile_time_arg_val(1);
    constexpr uint32_t PK = get_compile_time_arg_val(2);   // slots per M pass (1, or 2 = token pairs)
    constexpr uint32_t M = get_compile_time_arg_val(3);
#ifndef EMMV_RMAX
#define EMMV_RMAX 8
#endif
    constexpr uint32_t RM_ = M < EMMV_RMAX ? M : EMMV_RMAX;   // S90: slots per run of an expert
    constexpr uint32_t PMAX = (RM_ + PK - 1) / PK;   // pass buffers per activation set (one set per run of an expert)
    constexpr uint32_t NSUB = ACT ? 2 : 1;
    constexpr uint32_t NSO = (KT + 15) / 16;
    CircularBuffer cw(cb_w), cs(cb_s), ca(cb_a), cg(cb_g), co(cb_out), cd(cb_dec), csb(cb_sb), cgt(cb_gt), cct(cb_ctl);
    cct.wait_front(1);
    const uint32_t nj = ctl_get(0);
    for (uint32_t j = 0; j < nj; j++) {
        const uint32_t cw_ = ctl_get(1 + j), R = cw_ & 255;
#if defined(EMMV_GSEQ) && defined(BS_ROWACT)
#define BS_AR_U(FN, T, IDX, ...) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, T, IDX, VectorMode::R, ##__VA_ARGS__)))
#define BS_AR_MUL(A, B, O) MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, 2, DST_ACCUM_MODE), A, B, O, VectorMode::R)))
#endif
#ifdef EMMV_GSEQ   // S97: gate sub-job (all passes, rows parked in cb_gt), then the up sub-job + act: cb_dec holds one sub-job
        if constexpr (ACT && PK == 2) {
            if (cw_ & 256) ca.wait_front(PMAX * KT);
            for (uint32_t sb = 0; sb < 2; sb++) {
                dec_sub<KT, BT>(cw, cd, cs, csb);
                cd.wait_front(KT);
                csb.wait_front(NSO);
                cg.wait_front(1);
                for (uint32_t r = 0; r < R; r += 2) {
                    const uint32_t n = R - r < 2 ? R - r : 2;
                    mpass2<KT, SWAP>(0, n, (r / 2) * KT);
                    if (sb == 0) {   // gate rows -> cb_gt (bf16, as emm4x), one record of 2 pages per pass
                        tile_regs_commit();
                        cgt.reserve_back(2);
                        tile_regs_wait();
                        for (uint32_t t = 0; t < n; t++) pack_tile(2 + t, cb_gt);
                        tile_regs_release();
                        cgt.push_back(2);
                    } else {
                        cgt.wait_front(2);
#ifdef EMMV_FASTSILU
                        reconfig_data_format_srca(cb_gt);
                        copy_tile_init(cb_gt);
                        for (uint32_t t = 0; t < n; t++) copy_tile(cb_gt, t, t);
                        silu_tile_init();
                        for (uint32_t t = 0; t < n; t++)
                            MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, 2), t, VectorMode::R)));
                        mul_binary_tile_init();
                        for (uint32_t t = 0; t < n; t++)
                            BS_AR_MUL(t, 2 + t, 2 + t);
#else
                        for (uint32_t t = 0; t < n; t++) {
                            const uint32_t zt = 2 + t;
                            reconfig_data_format_srca(cb_gt);
                            copy_tile_init(cb_gt);
                            copy_tile(cb_gt, t, 0);
                            silu_tile_init();
                            MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, 2), 0, VectorMode::R)));
                            mul_binary_tile_init();
                            BS_AR_MUL(0, zt, zt);
                        }
#endif
                        tile_regs_commit();
                        co.reserve_back(2);
                        tile_regs_wait();
                        for (uint32_t t = 0; t < n; t++) pack_tile(2 + t, cb_out);
                        tile_regs_release();
                        co.push_back(2);
                        cgt.pop_front(2);
                    }
                    abs_tile_init();   // the decode's SFPU state back
#ifndef BS_NOLUTMAC
                    MATH((ckernel::sfpu::bs_lutmac_init()));
#endif
                }
                cd.pop_front(KT);
                csb.pop_front(NSO);
                cg.pop_front(1);
            }
            if (cw_ & 512) ca.pop_front(PMAX * KT);
            continue;
        }
#endif
        for (uint32_t sb = 0; sb < NSUB; sb++) dec_sub<KT, BT>(cw, cd, cs, csb);
        cd.wait_front(NSUB * KT);
        csb.wait_front(NSUB * NSO);
        cg.wait_front(NSUB);
        if (cw_ & 256) ca.wait_front(PMAX * KT);
        if constexpr (PK == 1) {
        for (uint32_t r = 0; r < R; r++) {
            {BZ("M");
            if constexpr (ACT) {
                mpass<KT, SWAP>(0, r * KT);   // gate row: park it (bf16, as emm4x)
                tile_regs_commit();
                cgt.reserve_back(1);
                tile_regs_wait();
                pack_tile(0, cb_gt);
                tile_regs_release();
                cgt.push_back(1);
                mpass<KT, SWAP>(1, r * KT);   // up row in dst0 (fp32): a = tanh(g / 4) sigmoid(g) tanh(u / 25)
                {MZ("Mact");
                cgt.wait_front(1);
                reconfig_data_format_srca(cb_gt);
                copy_tile_init(cb_gt);
                copy_tile(cb_gt, 0, 1);
                copy_tile(cb_gt, 0, 2);
#ifdef BS_ROWACT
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
#ifndef BS_ROWACT
                binop_with_scalar_tile_init();
                mul_unary_tile(1, 0x3E800000u);
                mul_unary_tile(0, 0x3D23D70Au);
                tanh_tile_init();
                tanh_tile(1);
                tanh_tile(0);
                sigmoid_tile_init();
                sigmoid_tile(2);
                mul_binary_tile_init();
                mul_binary_tile(1, 2, 1);
                mul_binary_tile(1, 0, 1);
#endif
                }
                {MZ("Mpk");
                tile_regs_commit();
                co.reserve_back(1);
                tile_regs_wait();
                pack_tile(1, cb_out);
                tile_regs_release();
                co.push_back(1);
                }
                cgt.pop_front(1);
                abs_tile_init();   // restore the decode's SFPU state (as emm4x after each act)
#ifndef BS_NOLUTMAC
                MATH((ckernel::sfpu::bs_lutmac_init()));
#endif
            } else {
                mpass<KT, SWAP>(0, r * KT);
                tile_regs_commit();
                co.reserve_back(1);
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                co.push_back(1);
            }
            }
        }
        } else {
        for (uint32_t r = 0; r < R; r += 2) {
            {BZ("M");
            const uint32_t n = R - r < 2 ? R - r : 2;
            if constexpr (ACT) {
#ifdef EMMV_N1_INREG
                if (n == 1) {
                    mpass2<KT, SWAP, true>(0, 1, (r / 2) * KT);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_copy_row0_2to3, 0, VectorMode::RC_custom)));
                    mpass2<KT, SWAP, false>(1, 1, (r / 2) * KT);
                    silu_tile_init();
                    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, 2), 3, VectorMode::R)));
                    mul_binary_tile_init();
                    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul, (APPROX, ckernel::BinaryOp::MUL, 2, DST_ACCUM_MODE), 3, 2, 2, VectorMode::R)));
                    tile_regs_commit();
                    co.reserve_back(2);
                    tile_regs_wait();
                    pack_tile(2, cb_out);
                    tile_regs_release();
                    co.push_back(2);
                    continue;
                }
#endif
                mpass2<KT, SWAP>(0, n, (r / 2) * KT);   // gate rows -> cb_gt (bf16, as emm4x)
                tile_regs_commit();
                cgt.reserve_back(2);   // always whole records of 2 pages (no wrap inside a record)
                tile_regs_wait();
                for (uint32_t t = 0; t < n; t++) pack_tile(2 + t, cb_gt);
                tile_regs_release();
                cgt.push_back(2);
                mpass2<KT, SWAP>(1, n, (r / 2) * KT);   // up rows in tiles 2 + t (fp32)
                cgt.wait_front(2);
#ifdef EMMV_FASTSILU
                reconfig_data_format_srca(cb_gt);
                copy_tile_init(cb_gt);
                copy_tile(cb_gt, 0, 0);
                if (n > 1) copy_tile(cb_gt, 1, 1);
                silu_tile_init();
                BS_AR_U(calculate_silu, (DST_ACCUM_MODE, 2), 0);
                if (n > 1) BS_AR_U(calculate_silu, (DST_ACCUM_MODE, 2), 1);
                mul_binary_tile_init();
                BS_AR_MUL(0, 2, 2);
                if (n > 1) BS_AR_MUL(1, 3, 3);
#elif defined(BS_SILU)
                for (uint32_t t = 0; t < n; t++) {
                    const uint32_t zt = 2 + t;
                    reconfig_data_format_srca(cb_gt);
                    copy_tile_init(cb_gt);
                    copy_tile(cb_gt, t, 0);
                    copy_tile(cb_gt, t, 1);
                    sigmoid_tile_init();
                    BS_AR_U(calculate_sigmoid, (false, DST_ACCUM_MODE, 2), 1);
                    mul_binary_tile_init();
                    BS_AR_MUL(0, 1, 0);
                    BS_AR_MUL(0, zt, zt);
                }
#else
                cgt.wait_front(2);
                for (uint32_t t = 0; t < n; t++) {
                    const uint32_t zt = 2 + t;
                    reconfig_data_format_srca(cb_gt);
                    copy_tile_init(cb_gt);
                    copy_tile(cb_gt, t, 0);
                    copy_tile(cb_gt, t, 1);
                    // emm4x's act with gate copies in tiles 0 / 1 (there 1 / 2) and the up row in tile zt (there 0)
#ifdef BS_ROWACT
                    binop_with_scalar_tile_init();
                    BS_AR_U(calculate_binop_with_scalar, (APPROX, MUL_UNARY, 2), 0, 0x3E800000u);
                    BS_AR_U(calculate_binop_with_scalar, (APPROX, MUL_UNARY, 2), zt, 0x3D23D70Au);
                    tanh_tile_init();
                    BS_AR_U(calculate_tanh, (false, DST_ACCUM_MODE, 2), 0);
                    BS_AR_U(calculate_tanh, (false, DST_ACCUM_MODE, 2), zt);
                    sigmoid_tile_init();
                    BS_AR_U(calculate_sigmoid, (false, DST_ACCUM_MODE, 2), 1);
                    mul_binary_tile_init();
                    BS_AR_MUL(0, 1, 0);
                    BS_AR_MUL(0, zt, zt);
#endif
#ifndef BS_ROWACT
                    binop_with_scalar_tile_init();
                    mul_unary_tile(0, 0x3E800000u);
                    mul_unary_tile(zt, 0x3D23D70Au);
                    tanh_tile_init();
                    tanh_tile(0);
                    tanh_tile(zt);
                    sigmoid_tile_init();
                    sigmoid_tile(1);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    mul_binary_tile(0, zt, zt);
#endif
                }
#endif
                tile_regs_commit();
                co.reserve_back(2);
                tile_regs_wait();
                for (uint32_t t = 0; t < n; t++) pack_tile(2 + t, cb_out);
                tile_regs_release();
                co.push_back(2);
                cgt.pop_front(2);
            } else {
                mpass2<KT, SWAP>(0, n, (r / 2) * KT);
                tile_regs_commit();
                co.reserve_back(2);
                tile_regs_wait();
                for (uint32_t t = 0; t < n; t++) pack_tile(2 + t, cb_out);
                tile_regs_release();
                co.push_back(2);
            }
#ifndef EMMV_HOIST_LUT
            abs_tile_init();
#ifndef BS_NOLUTMAC
            MATH((ckernel::sfpu::bs_lutmac_init()));
#endif
#endif
            }
        }
#ifdef EMMV_HOIST_LUT
        abs_tile_init();
#ifndef BS_NOLUTMAC
        MATH((ckernel::sfpu::bs_lutmac_init()));
#endif
#endif
        }
        if (cw_ & 512) ca.pop_front(PMAX * KT);
        cd.pop_front(NSUB * KT);
        csb.pop_front(NSUB * NSO);
        cg.pop_front(NSUB);
    }
    cct.pop_front(1);
}

inline void cb_rewind(uint32_t cb) {
#ifndef TRISC_MATH   // the math thread has no CB interface
    LocalCBInterface& i = get_local_cb_interface(cb);
    i.fifo_rd_ptr = i.fifo_wr_ptr = i.fifo_limit - i.fifo_size;
    i.fifo_wr_tile_ptr = 0;
#endif
}

// S51 combine (tailp_compute.hpp's combine per token): y_t = TW_t @ TD_t at HiFi4 -> bf16 (cb 14)
inline void mm_init_hf4(uint32_t in0, uint32_t in1) {
    state_configure(in1, in0, __builtin_LINE());
    MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE>(in0, in1, 0)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0)));
}
inline void mm_hf4(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1)));
    MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE>(dst)));
}
inline void ccombine(uint32_t n) {
    constexpr uint32_t CD = 12, CW = 13, CY = 14;
    compute_kernel_hw_startup(CW, CD, CY);   // as the tail phase
    CircularBuffer cd(CD), cw(CW), cy(CY);
    for (uint32_t t = 0; t < n; t++) {
        cw.wait_front(1);
        cd.wait_front(1);
        reconfig_data_format<SrcOrder::Reverse>(CW, CD);
        mm_init_hf4(CW, CD);
        cy.reserve_back(1);
        tile_regs_acquire();
        mm_hf4(CW, CD, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(CY);
        pack_tile(0, CY);
        tile_regs_release();
        cy.push_back(1);
        cd.pop_front(1);
        cw.pop_front(1);
    }
#ifdef EMMV_TAIL_INJ
    {
        constexpr uint32_t CYS = 17, CH = 19, CI = 20, CHO = 21;
        CircularBuffer cys(CYS), ch(CH), ci(CI), cho(CHO);
        cys.wait_front(1);
        ch.wait_front(4);
        ci.wait_front(4);
        for (uint32_t s = 0; s < 4; s++) {
            tile_regs_acquire();
            reconfig_data_format(CI, CYS);
            mul_tiles_init(CI, CYS);
            mul_tiles(CI, CYS, s, 0, 0);
            reconfig_data_format_srca(CH);
            copy_tile_init(CH);
            copy_tile(CH, s, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            cho.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, CHO);
            tile_regs_release();
            cho.push_back(1);
        }
        ch.pop_front(4);
        ci.pop_front(4);
        cys.pop_front(1);
    }
#endif
}

void kernel_main() {
    constexpr uint32_t FUSED = get_compile_time_arg_val(4);
    constexpr uint32_t KT1 = get_compile_time_arg_val(5), ACT1 = get_compile_time_arg_val(6), KT2 = get_compile_time_arg_val(7);
    compute_kernel_hw_startup(cb_w, cb_dec);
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
    cphase<KT1, ACT1>();
    if constexpr (FUSED) {
        // produced CBs drained (the packer: all pages free = the consumers are done), then every pointer back to the start
        PACK(({
            for (uint32_t c : (const uint32_t[]){cb_dec, cb_sb, cb_gt, cb_out}) cb_reserve_back(c, get_local_cb_interface(c).fifo_num_pages);
        }));
        for (uint32_t c : (const uint32_t[]){cb_w, cb_s, cb_a, cb_g, cb_ctl, cb_out, cb_dec, cb_sb, cb_gt}) cb_rewind(c);
        cphase<KT2, 0>();
    }
    if constexpr (get_compile_time_arg_val(8)) {   // S51 COMB: runtime arg 0 = tokens to combine on this core (0: none)
        const uint32_t nc_ = get_arg_val<uint32_t>(0);
        if (nc_) ccombine(nc_);
    }
}
