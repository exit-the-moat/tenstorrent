// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// p4_hc v5: Single-Pass L1-Resident Prefill HC Compute (SyncHalf fp32 DST[0..3] strictly!).
// - Phase 1: optional fused inject + 16-tile chunked fp32 RMSNorm*nw -> cb_hn (256 tiles = 512 KB resident in L1)
// - Phase 2: 4-wide matmul_block on wd (32 chunks) + 4-chunk wi -> fp32 L1-acc cb_zl + exact silu/iv
// - Phase 3: 8-col batched 4-wide matmul_block on w2_pk + 6-entry SFPLUTFP32 LUT sigmoid -> g*hn -> 4-tile DST sum -> cb_mix
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w1a   = 0;
constexpr uint32_t cb_w1b   = 1;
constexpr uint32_t cb_hn    = 2;
constexpr uint32_t cb_hupd  = 3;
constexpr uint32_t cb_nw    = 4;
constexpr uint32_t cb_ones  = 6;
constexpr uint32_t cb_sq    = 7;
constexpr uint32_t cb_r     = 8;
constexpr uint32_t cb_zl    = 9;
constexpr uint32_t cb_z     = 10;
constexpr uint32_t cb_g4      = 11;
constexpr uint32_t cb_mix   = 16;
constexpr uint32_t cb_iv    = 17;
constexpr uint32_t cb_r_acc = 18;
constexpr uint32_t cb_h_in  = 20;
constexpr uint32_t cb_o     = 21;
constexpr uint32_t cb_l     = 22;
constexpr uint32_t cb_sel   = 23;
constexpr uint32_t cb_injb  = 24;
constexpr uint32_t cb_hw    = 25;

constexpr uint32_t W_CAP    = 64;

// 1-ULP bf16 sigmoid on fp32 DST (exp_21f_bf16 + 1-step NR recip, ~3x fewer SFPU ops than fp32 sigmoid!)
ALWI void sigmoid_tile_bf16fast(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, false, 8), idst, VectorMode::RC));
}

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// SIG_MODE == 3: 6-entry SFPLUTFP32 TABLE1 hardware LUT for 0.25 * sigmoid(x) = 0.125 * tanh(0.5 * x) + 0.125
// Breakpoints |0.5*x| = 0.5, 1.0, 1.5, 2.0, 3.0 -> |x| = 1, 2, 3, 4, 6; folds 0.25 factor at zero extra cycles!
template <int DUMMY = 0>
inline void sig6_lut_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(0.12023926f, 0.072021484f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.024108887f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(0.035888672f, 0.012054443f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.060241699f, 0.096008301f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(0.0048828125f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(0.11035156f, 0.125f);
}

template <int DUMMY = 0>
inline void calculate_sig6_lut() {
    sfpi::vLut16ss s01 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut16ss s23 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut16ss s45 = sfpi::l_reg[sfpi::LRegs::LReg2];
    sfpi::vLut16ii i01 = sfpi::l_reg[sfpi::LRegs::LReg4];
    sfpi::vLut16ii i23 = sfpi::l_reg[sfpi::LRegs::LReg5];
    sfpi::vLut16ii i45 = sfpi::l_reg[sfpi::LRegs::LReg6];
    #pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat u = sfpi::dst_reg[0] * 0.5f;
        sfpi::dst_reg[0] = sfpi::lut(u, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Retain) + 0.125f;
        sfpi::dst_reg++;
    }
    sfpi::l_reg[sfpi::LRegs::LReg0] = s01;
    sfpi::l_reg[sfpi::LRegs::LReg1] = s23;
    sfpi::l_reg[sfpi::LRegs::LReg2] = s45;
    sfpi::l_reg[sfpi::LRegs::LReg4] = i01;
    sfpi::l_reg[sfpi::LRegs::LReg5] = i23;
    sfpi::l_reg[sfpi::LRegs::LReg6] = i45;
}

// SIG_MODE == 4: Branchless Sollya 6-degree pipelined x2 polynomial for 0.5 + 0.5 * tanh(0.5 * x)
// Zero exp, zero reciprocal, 2 datums in lockstep -> max err < 0.0005 (PCC > 0.99995!)
template <int DUMMY = 0>
inline void sig6_poly_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = 5.876733921468257904052734375e-3f;
    sfpi::vConstFloatPrgm1 = -6.6649019718170166015625e-2f;
    sfpi::vConstFloatPrgm2 = 0.281917631626129150390625f;
}

template <int DUMMY = 0>
inline void calculate_sig6_poly() {
    sfpi::vFloat c1 = 0.999004364013671875f;
    #pragma GCC unroll 4
    for (int d = 0; d < 8; d += 2) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::vFloat a0 = sfpi::abs(x0) * 0.5f;
        sfpi::vFloat a1 = sfpi::abs(x1) * 0.5f;

        sfpi::vFloat r0 = sfpi::vConstFloatPrgm0;
        sfpi::vFloat r1 = sfpi::vConstFloatPrgm0;
        r0 = r0 * a0 + sfpi::vConstFloatPrgm1;
        r1 = r1 * a1 + sfpi::vConstFloatPrgm1;
        r0 = r0 * a0 + sfpi::vConstFloatPrgm2;
        r1 = r1 * a1 + sfpi::vConstFloatPrgm2;
        sfpi::vFloat c3 = -0.4890659749507904052734375f;
        r0 = r0 * a0 + c3;
        r1 = r1 * a1 + c3;
        sfpi::vFloat c2 = 3.0897438526153564453125e-2f;
        r0 = r0 * a0 + c2;
        r1 = r1 * a1 + c2;
        r0 = r0 * a0 + c1;
        r1 = r1 * a1 + c1;
        r0 = r0 * a0;
        r1 = r1 * a1;

        r0 = sfpi::copysgn(sfpi::min(r0, 1.0f), x0) * 0.125f + 0.125f;
        r1 = sfpi::copysgn(sfpi::min(r1, 1.0f), x1) * 0.125f + 0.125f;
        sfpi::dst_reg[0] = r0;
        sfpi::dst_reg[1] = r1;
        sfpi::dst_reg += 2;
    }
}

}  // namespace ckernel::sfpu
#endif

ALWI void sig6_lut_tile_init() {
    MATH(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sig6_lut_init, (0)));
}
ALWI void sig6_lut_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sig6_lut, (0), idst, VectorMode::RC));
}
ALWI void sig6_poly_tile_init() {
    MATH(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sig6_poly_init, (0)));
}
ALWI void sig6_poly_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sig6_poly, (0), idst, VectorMode::RC));
}

void kernel_main() {
    constexpr uint32_t NT         = get_compile_time_arg_val(0);   // 64
    constexpr uint32_t MT         = get_compile_time_arg_val(1);   // M / 32
    constexpr uint32_t NC         = get_compile_time_arg_val(2);   // GX * GY
    constexpr uint32_t NITERS     = get_compile_time_arg_val(3);   // ceil(MT / NC)
    constexpr uint32_t COMBINE    = get_compile_time_arg_val(4);   // 0 or 1
    constexpr uint32_t FUSE_INJ   = get_compile_time_arg_val(5);   // 0 or 1
    constexpr uint32_t WRITE_H    = get_compile_time_arg_val(6);   // 0 or 1
    constexpr uint32_t INV_N      = get_compile_time_arg_val(7);   // float bits(1.0 / 2048)
    constexpr uint32_t EPS_BITS   = get_compile_time_arg_val(8);   // float bits(EPS)
    constexpr uint32_t Q_BITS     = get_compile_time_arg_val(9);   // float bits(0.25)
    constexpr uint32_t TWO_BITS   = get_compile_time_arg_val(10);  // float bits(2.0)
    constexpr uint32_t SIG_MODE   = get_compile_time_arg_val(11);  // 0=fp32, 1=bf16fast, 2=3-lut, 3=6-lut (default), 4=sollya6 poly

    constexpr uint32_t NT1 = COMBINE ? 9 : 8;
    const uint32_t cid = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_hupd, cb_ones, cb_sq);
    CircularBuffer c1(cb_ones), chn(cb_hn), chupd(cb_hupd), cnw(cb_nw), csq(cb_sq);
    CircularBuffer cr(cb_r), cr_acc(cb_r_acc), czl(cb_zl), cz(cb_z);
    CircularBuffer cg4(cb_g4), cmix(cb_mix);

    c1.wait_front(1);
    if constexpr (FUSE_INJ == 1) {
        cb_wait_front(cb_sel, 4);
    }

    for (uint32_t it = 0; it < NITERS; it++) {
        if (it * NC + cid >= MT) break;

        // ==================== PHASE 1: Optional Inject + RMSNorm*nw -> cb_hn[0..255] ====================
        if constexpr (FUSE_INJ == 1) {
            CircularBuffer cl(cb_l), cinjb(cb_injb), co(cb_o);
            cl.wait_front(1);
            cinjb.reserve_back(4);
            matmul_init(cb_l, cb_sel, 0);
            pack_reconfig_data_format(cb_injb);
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; j++) matmul_tiles(cb_l, cb_sel, 0, j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_injb);
            tile_regs_release();
            cinjb.push_back(4);
            cl.pop_front(1);

            cinjb.wait_front(4);
            co.wait_front(NT);
        }

        for (uint32_t s = 0; s < 4; s++) {
            if constexpr (FUSE_INJ == 1) {
                CircularBuffer ch_in(cb_h_in), chw(cb_hw);
                for (uint32_t b = 0; b < NT; b += 8) {
                    csq.reserve_back(8);
                    mul_tiles_init(cb_o, cb_injb);
                    pack_reconfig_data_format(cb_sq);
                    for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_o, cb_injb, b + k0 + k, s, k);
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
                        tile_regs_release();
                    }
                    csq.push_back(8);
                    csq.wait_front(8);

                    ch_in.wait_front(8);
                    chupd.reserve_back(8);
                    if constexpr (WRITE_H == 1) chw.reserve_back(8);
                    add_tiles_init(cb_h_in, cb_sq);
                    pack_reconfig_data_format(cb_hupd);
                    for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < 4; k++) add_tiles(cb_h_in, cb_sq, k0 + k, k0 + k, k);
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hupd);
                        if constexpr (WRITE_H == 1) {
                            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hw);
                        }
                        tile_regs_release();
                    }
                    chupd.push_back(8);
                    if constexpr (WRITE_H == 1) chw.push_back(8);
                    ch_in.pop_front(8);
                    csq.pop_front(8);
                }
                chupd.wait_front(NT);
            }

            // RMSNorm Pass A: 4 chunks of 16 tiles -> fp32 sum(h_upd^2) in cb_r_acc
            cr_acc.reserve_back(1);
            for (uint32_t ch = 0; ch < 4; ch++) {
                const uint32_t b = ch * 16;
                if constexpr (FUSE_INJ == 0) {
                    chupd.wait_front(b + 16);
                }
                csq.reserve_back(16);
                mul_tiles_init(cb_hupd, cb_hupd);
                pack_reconfig_data_format(cb_sq);
                for (uint32_t k0 = 0; k0 < 16; k0 += 4) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hupd, cb_hupd, b + k0 + k, b + k0 + k, k);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
                    tile_regs_release();
                }
                csq.push_back(16);
                csq.wait_front(16);

                matmul_init(cb_sq, cb_ones, 0);
                pack_reconfig_data_format(cb_r_acc);
                tile_regs_acquire();
                for (uint32_t i = 0; i < 16; i++) matmul_tiles(cb_sq, cb_ones, i, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_l1_acc(ch > 0 ? 1 : 0);
                pack_tile<true>(0, cb_r_acc, 0);
                if (ch > 0) pack_reconfig_l1_acc(0);
                tile_regs_release();
                csq.pop_front(16);
            }
            cr_acc.push_back(1);
            cr_acc.wait_front(1);

            // cb_r = rsqrt(cb_r_acc * (1/H) + EPS)
            cr.reserve_back(1);
            reconfig_data_format_srca(cb_r_acc);
            copy_tile_to_dst_init_short(cb_r_acc);
            pack_reconfig_data_format(cb_r);
            tile_regs_acquire();
            copy_tile(cb_r_acc, 0, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, INV_N);
            add_unary_tile(0, EPS_BITS);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_r);
            tile_regs_release();
            cr.push_back(1);
            cr_acc.pop_front(1);

            // RMSNorm Pass B: hn[s, 0..63] = (h_upd * r) * nw[s] in 8-tile bursts -> cb_hn
            cr.wait_front(1);
            reconfig_data_format(cb_hupd, cb_r);
            for (uint32_t b = 0; b < NT; b += 8) {
                csq.reserve_back(8);
                mul_tiles_init(cb_hupd, cb_r);
                pack_reconfig_data_format(cb_sq);
                for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hupd, cb_r, b + k0 + k, 0, k);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
                    tile_regs_release();
                }
                csq.push_back(8);
                csq.wait_front(8);

                cnw.wait_front(8);
                chn.reserve_back(8);
                mul_bcast_rows_init(cb_sq, cb_nw);
                pack_reconfig_data_format(cb_hn);
                for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < 4; k++) mul_tiles_bcast_rows(cb_sq, cb_nw, k0 + k, k0 + k, k);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hn);
                    tile_regs_release();
                }
                chn.push_back(8);
                cnw.pop_front(8);
                csq.pop_front(8);
            }
            cr.pop_front(1);
            chupd.pop_front(NT);
        }

        if constexpr (FUSE_INJ == 1) {
            cb_pop_front(cb_injb, 4);
            cb_pop_front(cb_o, NT);
        }

        chn.wait_front(4 * NT);

        // ==================== PHASE 2: mm1 with 4-wide matmul_block on wd (32 chunks) + 4-chunk wi ====================
        czl.reserve_back(NT1);
        reconfig_data_format(cb_w1a, cb_hn);
        matmul_block_init(cb_hn, cb_w1a, 0, 4, 1, 1);
        pack_reconfig_data_format(cb_zl);
        for (uint32_t c = 0; c < 32; c++) {
            const uint32_t cb_w = (c & 1) ? cb_w1b : cb_w1a;
            cb_wait_front(cb_w, W_CAP);
            for (uint32_t n0 = 0; n0 < 8; n0 += 4) {
                tile_regs_acquire();
                for (uint32_t dk = 0; dk < 8; dk++) {
                    matmul_block(cb_hn, cb_w, c * 8 + dk, dk * 8 + n0, 0, 0, 4, 1, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                if (n0 == 0) pack_reconfig_l1_acc(c > 0 ? 1 : 0);
                for (uint32_t j = 0; j < 4; j++) pack_tile<true>(j, cb_zl, n0 + j);
                tile_regs_release();
            }
            cb_pop_front(cb_w, W_CAP);
        }
        pack_reconfig_l1_acc(0);

        if constexpr (COMBINE == 1) {
            matmul_init(cb_hn, cb_w1a, 0);
            for (uint32_t c = 0; c < 4; c++) {
                const uint32_t cb_w = (c & 1) ? cb_w1b : cb_w1a;
                cb_wait_front(cb_w, W_CAP);
                tile_regs_acquire();
                for (uint32_t dk = 0; dk < 64; dk++) {
                    matmul_tiles(cb_hn, cb_w, c * 64 + dk, dk, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_l1_acc(c > 0 ? 1 : 0);
                pack_tile<true>(0, cb_zl, 8);
                tile_regs_release();
                cb_pop_front(cb_w, W_CAP);
            }
            pack_reconfig_l1_acc(0);
        }
        czl.push_back(NT1);
        czl.wait_front(NT1);

        // ==================== PHASE 2b: exact silu(zl[0..7]) + exact iv(zl[8]) ====================
        cz.reserve_back(8);
        reconfig_data_format_srca(cb_zl);
        copy_tile_to_dst_init_short(cb_zl);
        pack_reconfig_data_format(cb_z);
        for (uint32_t b = 0; b < 8; b += 4) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; j++) copy_tile(cb_zl, b + j, j);
            silu_tile_init();
            for (uint32_t j = 0; j < 4; j++) silu_tile(j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_z);
            tile_regs_release();
        }
        cz.push_back(8);

        if constexpr (COMBINE == 1) {
            CircularBuffer civ(cb_iv);
            civ.reserve_back(1);
            copy_tile_to_dst_init_short(cb_zl);
            pack_reconfig_data_format(cb_iv);
            tile_regs_acquire();
            copy_tile(cb_zl, 8, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, Q_BITS);
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::RC, false>(0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, TWO_BITS);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_iv);
            tile_regs_release();
            civ.push_back(1);
        }
        czl.pop_front(NT1);

        // ==================== PHASE 3: 8-col batched mm2 (4-wide matmul_block!) + sigmoid + g*hn + 4-tile sum ====================
        cz.wait_front(8);
        for (uint32_t kb = 0; kb < NT; kb += 8) {
            // Step 3a: 8 col tiles (4 chunks: w1a, w1b, w1a, w1b) -> 32 tiles in cb_g4
            cg4.reserve_back(32);
            reconfig_data_format(cb_w1a, cb_z);
            matmul_block_init(cb_z, cb_w1a, 0, 4, 1, 1);
            pack_reconfig_data_format(cb_g4);
            if constexpr (SIG_MODE == 2) sigmoid_tile_init<true>();
            else if constexpr (SIG_MODE == 3) sig6_lut_tile_init();
            else if constexpr (SIG_MODE == 4) sig6_poly_tile_init();
            else sigmoid_tile_init<false>();

            auto run_mm2_sig = [&](uint32_t cb_w) {
                cb_wait_front(cb_w, W_CAP);
                for (uint32_t dk = 0; dk < 2; dk++) {
                    tile_regs_acquire();
                    for (uint32_t r = 0; r < 8; r++) {
                        matmul_block(cb_z, cb_w, r, dk * 32 + r * 4, 0, 0, 4, 1, 1);
                    }
                    for (uint32_t s = 0; s < 4; s++) {
                        if constexpr (SIG_MODE == 3) sig6_lut_tile(s);
                        else if constexpr (SIG_MODE == 4) sig6_poly_tile(s);
                        else {
                            if constexpr (SIG_MODE == 0) sigmoid_tile<VectorMode::RC, false>(s);
                            else if constexpr (SIG_MODE == 1) sigmoid_tile_bf16fast(s);
                            else sigmoid_tile<VectorMode::RC, true>(s);
                            binop_with_scalar_tile_init();
                            mul_unary_tile(s, Q_BITS);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t s = 0; s < 4; s++) pack_tile(s, cb_g4);
                    tile_regs_release();
                }
                cb_pop_front(cb_w, W_CAP);
            };
            run_mm2_sig(cb_w1a);
            run_mm2_sig(cb_w1b);
            run_mm2_sig(cb_w1a);
            run_mm2_sig(cb_w1b);
            cg4.push_back(32);

            // Step 3b: direct bf16 L1-acc sum_{s=0..3} (0.25*g_s)*hn_s straight into cb_mix!
            cg4.wait_front(32);
            reconfig_data_format(cb_g4, cb_hn);
            mul_tiles_init(cb_g4, cb_hn);
            pack_reconfig_data_format(cb_mix);
            for (uint32_t h2 = 0; h2 < 2; h2++) {
                const uint32_t g_off = h2 * 16;
                const uint32_t k_off = kb + h2 * 4;
                cmix.reserve_back(4);
                for (uint32_t s = 0; s < 4; s++) {
                    tile_regs_acquire();
                    for (uint32_t dk = 0; dk < 4; dk++) {
                        mul_tiles(cb_g4, cb_hn, g_off + dk * 4 + s, s * NT + k_off + dk, dk);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_l1_acc(s > 0 ? 1 : 0);
                    for (uint32_t dk = 0; dk < 4; dk++) pack_tile<true>(dk, cb_mix, dk);
                    tile_regs_release();
                }
                pack_reconfig_l1_acc(0);
                cmix.push_back(4);
            }
            cg4.pop_front(32);
        }
        cz.pop_front(8);
        chn.pop_front(4 * NT);
    }

    if constexpr (FUSE_INJ == 1) {
        cb_pop_front(cb_sel, 4);
    }
    c1.pop_front(1);
}
