// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// p4_hc S=2, BATCH=2: Half-Width (d=1024, NT_H=32) + 2-Row Weight-Reuse Prefill HC Compute (SyncHalf fp32 DST[0..3]).
// - Phase 1: stream-by-stream inject + RMSNorm (64 KB cb_hupd) -> cb_hn (512 KB = up to 2 rows resident in L1!)
// - Phase 2: 2-row weight-reused 4-wide matmul_block on wd_h (16 chunks) + wi_h (2 chunks) -> cb_zl + partner add -> cb_z/cb_iv
// - Phase 3: 4-col batched 2-row weight-reused mm2 + folded 0.25*sig6_lut + fp32 L1-acc g*hn -> cb_mix!
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w1a     = 0;
constexpr uint32_t cb_w1b     = 1;
constexpr uint32_t cb_hn      = 2;
constexpr uint32_t cb_hupd    = 3;
constexpr uint32_t cb_nw      = 4;
constexpr uint32_t cb_ones    = 6;
constexpr uint32_t cb_sq      = 7;
constexpr uint32_t cb_r       = 8;
constexpr uint32_t cb_zl      = 9;
constexpr uint32_t cb_z       = 10;
constexpr uint32_t cb_g4      = 11;
constexpr uint32_t cb_r_peer  = 13;
constexpr uint32_t cb_zl_peer = 14;
constexpr uint32_t cb_mix     = 16;
constexpr uint32_t cb_iv      = 17;
constexpr uint32_t cb_r_part  = 18;
constexpr uint32_t cb_h_in    = 20;
constexpr uint32_t cb_o       = 21;
constexpr uint32_t cb_l       = 22;
constexpr uint32_t cb_sel     = 23;
constexpr uint32_t cb_injb    = 24;
constexpr uint32_t cb_hw      = 25;
constexpr uint32_t cb_sh_g    = 26;
constexpr uint32_t cb_sh_o    = 27;
constexpr uint32_t cb_ex      = 28;
constexpr uint32_t cb_sh_gsig = 29;

constexpr uint32_t NT_H       = 32;
constexpr uint32_t W_CAP      = 64;

#ifdef TRISC_MATH
namespace ckernel::sfpu {

// SIG_MODE == 3: 6-entry SFPLUTFP32 TABLE1 hardware LUT for 0.25 * sigmoid(x) = 0.125 * tanh(0.5 * x) + 0.125
template <int DUMMY = 0>
inline void sig6_lut_q_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(0.12023926f, 0.072021484f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.024108887f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(0.035888672f, 0.012054443f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.060241699f, 0.096008301f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(0.0048828125f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(0.11035156f, 0.125f);
}

template <int DUMMY = 0>
inline void calculate_sig6_lut_q() {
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

// SIG_MODE == 4: Branchless Sollya 6-deg pipelined x2 polynomial for 0.125 + 0.125 * tanh(0.5 * x)
template <int DUMMY = 0>
inline void sig6_poly_q_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpi::vConstFloatPrgm0 = 5.876733921468257904052734375e-3f;
    sfpi::vConstFloatPrgm1 = -6.6649019718170166015625e-2f;
    sfpi::vConstFloatPrgm2 = 0.281917631626129150390625f;
}

template <int DUMMY = 0>
inline void calculate_sig6_poly_q() {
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

ALWI void sig6_lut_q_tile_init() {
    MATH(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sig6_lut_q_init, (0)));
}
ALWI void sig6_lut_q_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sig6_lut_q, (0), idst, VectorMode::RC));
}
ALWI void sig6_poly_q_tile_init() {
    MATH(SFPU_UNARY_INIT_FN(sigmoid, sfpu::sig6_poly_q_init, (0)));
}
ALWI void sig6_poly_q_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sig6_poly_q, (0), idst, VectorMode::RC));
}

void kernel_main() {
    constexpr uint32_t MT       = get_compile_time_arg_val(0);   // M / 32
    constexpr uint32_t NP       = get_compile_time_arg_val(1);   // 55
    constexpr uint32_t NITERS   = get_compile_time_arg_val(2);   // ceil(MT / NP)
    constexpr uint32_t COMBINE  = get_compile_time_arg_val(3);   // 0 or 1
    constexpr uint32_t FUSE_INJ = get_compile_time_arg_val(4);   // 0 or 1
    constexpr uint32_t WRITE_H  = get_compile_time_arg_val(5);   // 0 or 1
    constexpr uint32_t INV_N    = get_compile_time_arg_val(6);   // float bits(1.0 / 2048)
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(7);   // float bits(EPS)
    constexpr uint32_t Q_BITS   = get_compile_time_arg_val(8);   // float bits(0.25)
    constexpr uint32_t TWO_BITS = get_compile_time_arg_val(9);   // float bits(2.0)
    constexpr uint32_t SIG_MODE = get_compile_time_arg_val(10);  // 3=6-lut (default), 4=sollya6, 0=exact fp32
    constexpr uint32_t FUSE_SH  = get_compile_time_arg_val(11);  // 0=off, 1=sh_gate, 2=sh_gate+ex

    constexpr uint32_t NT1   = COMBINE ? 9 : 8;
    constexpr uint32_t WAVES = (NITERS + 1) / 2;
    const uint32_t pid    = get_arg_val<uint32_t>(0);
    const uint32_t h_half = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_hupd, cb_ones, cb_sq);
    CircularBuffer c1(cb_ones), chn(cb_hn), chupd(cb_hupd), cnw(cb_nw), csq(cb_sq);
    CircularBuffer cr(cb_r), cr_part(cb_r_part), cr_peer(cb_r_peer);
    CircularBuffer czl(cb_zl), czl_peer(cb_zl_peer), cz(cb_z);
    CircularBuffer cg4(cb_g4), cmix(cb_mix);

    c1.wait_front(1);
    if constexpr (FUSE_INJ == 1) {
        cb_wait_front(cb_sel, 4);
    }

    for (uint32_t w = 0; w < WAVES; w++) {
        const uint32_t it0 = w * 2;
        const uint32_t b_max = (it0 + 1 < NITERS) ? 2 : 1;
        const uint32_t r0 = it0 * NP + pid;
        const uint32_t r1 = (it0 + 1) * NP + pid;
        const uint32_t b_cnt = (r0 < MT ? 1u : 0u) + ((b_max == 2 && r1 < MT) ? 1u : 0u);
        if (b_cnt == 0) break;

        // ==================== PHASE 1: b_cnt rows x 4 streams -> cb_hn (b_cnt * 128 tiles) ====================
        for (uint32_t bi = 0; bi < b_cnt; bi++) {
            if constexpr (FUSE_INJ == 1) {
                CircularBuffer cl(cb_l), cinjb(cb_injb), co(cb_o);
                cl.wait_front(1);
                cinjb.reserve_back(4);
                reconfig_data_format(cb_sel, cb_l);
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

                if constexpr (FUSE_SH > 0) {
                    CircularBuffer cg(cb_sh_g), cgs(cb_sh_gsig), csho(cb_sh_o), cex(cb_ex);
                    cg.wait_front(1);
                    cgs.reserve_back(1);
                    reconfig_data_format_srca(cb_sh_g);
                    copy_tile_to_dst_init_short(cb_sh_g);
                    pack_reconfig_data_format(cb_sh_gsig);
                    tile_regs_acquire();
                    copy_tile(cb_sh_g, 0, 0);
                    sigmoid_tile_init();
                    sigmoid_tile(0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_sh_gsig);
                    tile_regs_release();
                    cgs.push_back(1);
                    cg.pop_front(1);

                    cgs.wait_front(1);
                    co.reserve_back(NT_H);
                    reconfig_data_format(cb_sh_o, cb_sh_gsig);
                    for (uint32_t b = 0; b < NT_H; b += 8) {
                        csho.wait_front(8);
                        if constexpr (FUSE_SH == 1) {
                            mul_bcast_cols_init(cb_sh_o, cb_sh_gsig);
                            pack_reconfig_data_format(cb_o);
                            for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < 4; k++) {
                                    mul_tiles_bcast_cols(cb_sh_o, cb_sh_gsig, k0 + k, 0, k);
                                }
                                tile_regs_commit();
                                tile_regs_wait();
                                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_o);
                                tile_regs_release();
                            }
                            csho.pop_front(8);
                        } else {
                            csq.reserve_back(8);
                            mul_bcast_cols_init(cb_sh_o, cb_sh_gsig);
                            pack_reconfig_data_format(cb_sq);
                            for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < 4; k++) {
                                    mul_tiles_bcast_cols(cb_sh_o, cb_sh_gsig, k0 + k, 0, k);
                                }
                                tile_regs_commit();
                                tile_regs_wait();
                                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
                                tile_regs_release();
                            }
                            csq.push_back(8);
                            csho.pop_front(8);

                            csq.wait_front(8);
                            cex.wait_front(8);
                            add_tiles_init(cb_sq, cb_ex);
                            pack_reconfig_data_format(cb_o);
                            for (uint32_t k0 = 0; k0 < 8; k0 += 4) {
                                tile_regs_acquire();
                                for (uint32_t k = 0; k < 4; k++) {
                                    add_tiles(cb_sq, cb_ex, k0 + k, k0 + k, k);
                                }
                                tile_regs_commit();
                                tile_regs_wait();
                                for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_o);
                                tile_regs_release();
                            }
                            csq.pop_front(8);
                            cex.pop_front(8);
                        }
                    }
                    co.push_back(NT_H);
                    cgs.pop_front(1);
                }

                cinjb.wait_front(4);
                co.wait_front(NT_H);
            }

            for (uint32_t s = 0; s < 4; s++) {
                if constexpr (FUSE_INJ == 1) {
                    CircularBuffer ch_in(cb_h_in), chw(cb_hw);
                    reconfig_data_format(cb_o, cb_injb);
                    for (uint32_t b = 0; b < NT_H; b += 8) {
                        csq.reserve_back(8);
#ifdef HC1P_O_BF8
                        reconfig_data_format(cb_o, cb_injb);
#endif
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
#ifdef HC1P_O_BF8
                        reconfig_data_format(cb_h_in, cb_sq);
#endif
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
                    chupd.wait_front(NT_H);
                }

                // RMSNorm Pass A: 2 chunks of 16 tiles -> fp32 partial sum(h_upd^2) into cb_r_part[0]
                cr_part.reserve_back(1);
                for (uint32_t ch = 0; ch < 2; ch++) {
                    const uint32_t b = ch * 16;
                    if constexpr (FUSE_INJ == 0) {
                        chupd.wait_front(b + 16);
                    }
                    csq.reserve_back(16);
                    if (ch == 0) reconfig_data_format(cb_hupd, cb_hupd);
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
                    pack_reconfig_data_format(cb_r_part);
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < 16; i++) matmul_tiles(cb_sq, cb_ones, i, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_l1_acc(ch > 0 ? 1 : 0);
                    pack_tile<true>(0, cb_r_part, 0);
                    if (ch > 0) pack_reconfig_l1_acc(0);
                    tile_regs_release();
                    csq.pop_front(16);
                }
                cr_part.push_back(1);

                // Exchange 1 Reduce (1 fp32 tile): cb_r = rsqrt((part + peer) * INV_N + EPS)
                cr_part.wait_front(1);
                cr_peer.wait_front(1);
                cr.reserve_back(1);
                reconfig_data_format_srca(cb_r_part);
                copy_tile_to_dst_init_short(cb_r_part);
                pack_reconfig_data_format(cb_r);
                tile_regs_acquire();
                copy_tile(cb_r_part, 0, 0);
                copy_tile(cb_r_peer, 0, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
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
                cr_part.pop_front(1);
                cr_peer.pop_front(1);

                // RMSNorm Pass B: 2 bursts of 16 tiles -> cb_hn (2x fewer init/reconfig calls!)
                cr.wait_front(1);
                reconfig_data_format(cb_hupd, cb_r);
                for (uint32_t b = 0; b < NT_H; b += 16) {
                    csq.reserve_back(16);
                    mul_tiles_init(cb_hupd, cb_r);
                    pack_reconfig_data_format(cb_sq);
                    for (uint32_t k0 = 0; k0 < 16; k0 += 4) {
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hupd, cb_r, b + k0 + k, 0, k);
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
                        tile_regs_release();
                    }
                    csq.push_back(16);
                    csq.wait_front(16);

                    cnw.wait_front(16);
                    chn.reserve_back(16);
                    mul_bcast_rows_init(cb_sq, cb_nw);
                    pack_reconfig_data_format(cb_hn);
                    for (uint32_t k0 = 0; k0 < 16; k0 += 4) {
                        tile_regs_acquire();
                        for (uint32_t k = 0; k < 4; k++) mul_tiles_bcast_rows(cb_sq, cb_nw, k0 + k, k0 + k, k);
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hn);
                        tile_regs_release();
                    }
                    chn.push_back(16);
                    cnw.pop_front(16);
                    csq.pop_front(16);
                }
                cr.pop_front(1);
                chupd.pop_front(NT_H);
            }

            if constexpr (FUSE_INJ == 1) {
                cb_pop_front(cb_injb, 4);
                cb_pop_front(cb_o, NT_H);
            }
        }
        chn.wait_front(b_cnt * 4 * NT_H);

        // ==================== PHASE 2: 2-row weight-reused mm1 on wd_h (16 chunks) + wi_h (2 chunks) ====================
        czl.reserve_back(b_cnt * NT1);
        reconfig_data_format(cb_w1a, cb_hn);
        matmul_block_init(cb_hn, cb_w1a, 0, 4, 1, 1);
        pack_reconfig_data_format(cb_zl);
        for (uint32_t c = 0; c < 16; c++) {
            const uint32_t cb_w = (c & 1) ? cb_w1b : cb_w1a;
            cb_wait_front(cb_w, W_CAP);
            pack_reconfig_l1_acc(c > 0 ? 1 : 0);
            for (uint32_t bi = 0; bi < b_cnt; bi++) {
                const uint32_t hn_off = bi * (4 * NT_H);
                const uint32_t zl_off = bi * NT1;
                for (uint32_t n0 = 0; n0 < 8; n0 += 4) {
                    tile_regs_acquire();
                    for (uint32_t dk = 0; dk < 8; dk++) {
                        matmul_block(cb_hn, cb_w, hn_off + c * 8 + dk, dk * 8 + n0, 0, 0, 4, 1, 1);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < 4; j++) pack_tile<true>(j, cb_zl, zl_off + n0 + j);
                    tile_regs_release();
                }
            }
            cb_pop_front(cb_w, W_CAP);
        }
        pack_reconfig_l1_acc(0);

        if constexpr (COMBINE == 1) {
            matmul_init(cb_hn, cb_w1a, 0);
            for (uint32_t c = 0; c < 2; c++) {
                const uint32_t cb_w = (c & 1) ? cb_w1b : cb_w1a;
                cb_wait_front(cb_w, W_CAP);
                pack_reconfig_l1_acc(c > 0 ? 1 : 0);
                for (uint32_t bi = 0; bi < b_cnt; bi++) {
                    const uint32_t hn_off = bi * (4 * NT_H);
                    tile_regs_acquire();
                    for (uint32_t dk = 0; dk < 64; dk++) {
                        matmul_tiles(cb_hn, cb_w, hn_off + c * 64 + dk, dk, 0);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile<true>(0, cb_zl, bi * NT1 + 8);
                    tile_regs_release();
                }
                cb_pop_front(cb_w, W_CAP);
            }
            pack_reconfig_l1_acc(0);
        }
        czl.push_back(b_cnt * NT1);

        // ==================== EXCHANGE 2 REDUCE: silu(zl + zl_peer) -> cb_z (+ iv on half 0) ====================
        czl.wait_front(b_cnt * NT1);
        czl_peer.wait_front(b_cnt * NT1);
        cz.reserve_back(b_cnt * 8);
        reconfig_data_format_srca(cb_zl);
        copy_tile_to_dst_init_short(cb_zl);
        pack_reconfig_data_format(cb_z);
        for (uint32_t bi = 0; bi < b_cnt; bi++) {
            const uint32_t z0 = bi * NT1;
            for (uint32_t b = 0; b < 8; b += 2) {
                tile_regs_acquire();
                copy_tile(cb_zl, z0 + b + 0, 0);
                copy_tile(cb_zl, z0 + b + 1, 1);
                copy_tile(cb_zl_peer, z0 + b + 0, 2);
                copy_tile(cb_zl_peer, z0 + b + 1, 3);
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                add_binary_tile(1, 3, 1);
                silu_tile_init();
                silu_tile(0);
                silu_tile(1);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_z);
                pack_tile(1, cb_z);
                tile_regs_release();
            }
        }
        cz.push_back(b_cnt * 8);

        if constexpr (COMBINE == 1) {
            if (h_half == 0) {
                CircularBuffer civ(cb_iv);
                civ.reserve_back(b_cnt);
                copy_tile_to_dst_init_short(cb_zl);
                pack_reconfig_data_format(cb_iv);
                for (uint32_t bi = 0; bi < b_cnt; bi++) {
                    tile_regs_acquire();
                    copy_tile(cb_zl, bi * NT1 + 8, 0);
                    copy_tile(cb_zl_peer, bi * NT1 + 8, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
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
                }
                civ.push_back(b_cnt);
            }
        }
        czl.pop_front(b_cnt * NT1);
        czl_peer.pop_front(b_cnt * NT1);

        // ==================== PHASE 3: 4-col batched 2-row weight-reused mm2 + 0.25*sig6_lut + fp32 L1-acc ====================
        cz.wait_front(b_cnt * 8);
        for (uint32_t kb_b = 0; kb_b < NT_H; kb_b += 4) {
            cg4.reserve_back(b_cnt * 16);
            reconfig_data_format(cb_w1a, cb_z);
            matmul_block_init(cb_z, cb_w1a, 0, 4, 1, 1);
            pack_reconfig_data_format(cb_g4);
            if constexpr (SIG_MODE == 3) sig6_lut_q_tile_init();
            else if constexpr (SIG_MODE == 4) sig6_poly_q_tile_init();
            else sigmoid_tile_init<false>();

            auto run_mm2_chunk = [&](uint32_t cb_w, uint32_t col_off) {
                cb_wait_front(cb_w, W_CAP);
                for (uint32_t bi = 0; bi < b_cnt; bi++) {
                    const uint32_t z_off = bi * 8;
                    const uint32_t g_base = bi * 16 + col_off;
                    for (uint32_t dk = 0; dk < 2; dk++) {
                        tile_regs_acquire();
                        for (uint32_t r = 0; r < 8; r++) {
                            matmul_block(cb_z, cb_w, z_off + r, dk * 32 + r * 4, 0, 0, 4, 1, 1);
                        }
                        for (uint32_t s = 0; s < 4; s++) {
                            if constexpr (SIG_MODE == 3) sig6_lut_q_tile(s);
                            else if constexpr (SIG_MODE == 4) sig6_poly_q_tile(s);
                            else {
                                sigmoid_tile<VectorMode::RC, false>(s);
                                binop_with_scalar_tile_init();
                                mul_unary_tile(s, Q_BITS);
                            }
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t s = 0; s < 4; s++) pack_tile<true>(s, cb_g4, g_base + dk * 4 + s);
                        tile_regs_release();
                    }
                }
                cb_pop_front(cb_w, W_CAP);
            };
            run_mm2_chunk(cb_w1a, 0);
            run_mm2_chunk(cb_w1b, 8);
            cg4.push_back(b_cnt * 16);

            // Direct sum_{s=0..3} (0.25*g_s)*hn_s straight into cb_mix
            cg4.wait_front(b_cnt * 16);
#ifdef HC1P_MIX_BF8
            reconfig_data_format(cb_g4, cb_hn);
            UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(cb_g4, cb_hn)));
            MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::HiFi2>(cb_g4, cb_hn, 1)));
            pack_reconfig_data_format(cb_mix);
            for (uint32_t bi = 0; bi < b_cnt; bi++) {
                const uint32_t g_off = bi * 16;
                const uint32_t hn_base = bi * (4 * NT_H) + kb_b;
                cmix.reserve_back(4);
                tile_regs_acquire();
                for (uint32_t s = 0; s < 4; s++) {
                    for (uint32_t dk = 0; dk < 4; dk++) {
                        UNPACK((llk_unpack_AB<BroadcastType::NONE>(cb_g4, cb_hn, g_off + dk * 4 + s, hn_base + s * NT_H + dk)));
                        MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, true, MathFidelity::HiFi2>(cb_g4, cb_hn, dk, false)));
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t dk = 0; dk < 4; dk++) pack_tile(dk, cb_mix);
                tile_regs_release();
                cmix.push_back(4);
            }
#else
            reconfig_data_format(cb_g4, cb_hn);
            mul_tiles_init(cb_g4, cb_hn);
            pack_reconfig_data_format(cb_mix);
            for (uint32_t bi = 0; bi < b_cnt; bi++) {
                const uint32_t g_off = bi * 16;
                const uint32_t hn_base = bi * (4 * NT_H) + kb_b;
                cmix.reserve_back(4);
                for (uint32_t s = 0; s < 4; s++) {
                    tile_regs_acquire();
                    for (uint32_t dk = 0; dk < 4; dk++) {
                        mul_tiles(cb_g4, cb_hn, g_off + dk * 4 + s, hn_base + s * NT_H + dk, dk);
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
#endif
            cg4.pop_front(b_cnt * 16);
        }
        cz.pop_front(b_cnt * 8);
        chn.pop_front(b_cnt * 4 * NT_H);
    }

    if constexpr (FUSE_INJ == 1) {
        cb_pop_front(cb_sel, 4);
    }
    c1.pop_front(1);
}
