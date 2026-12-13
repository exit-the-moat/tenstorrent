// SPDX-License-Identifier: Apache-2.0
// gdnq6c_bt_compute.cpp: High-batch (B=1..64, R=8) 110-core CS=1 (NC=4) multi-item GDN verify compute
// with 1-shot Rank-K Fused Lazy-Commit (Phase C0: S_0 = D_tot * S_prev + K_scaled @ U_mat -> cb_sn[0..15]),
// tk=NT-1 Step-4 skip (12.5% free compute savings!), and amortized one-time cones/onw!
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

namespace {

constexpr uint32_t cb_ones = 0, cb_q = 1, cb_w = 2, cb_z = 3, cb_a = 4, cb_b = 5, cb_dtb = 6, cb_aneg = 7, cb_sn = 8,
                   cb_onw = 9, cb_smm = 12, cb_ypk = 13, cb_y = 14, cb_qn8 = 15, cb_out = 16, cb_state = 17,
                   cb_kn8 = 18, cb_kqn = 19, cb_vrow = 20, cb_kc = 21, cb_dq = 22, cb_gates8 = 23, cb_ot = 24,
                   cb_kqs = 25, cb_u = 26, cb_scal = 27, cb_o = 28, cb_tmp = 29, cb_c0 = 30, cb_beta = 31;

ALWI void add_bin_r6(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary,
                           (APPROX, ckernel::BinaryOp::ADD, 6, true, ckernel::DstRoundingMode::Default),
                           d0, d1, od, VectorMode::R)));
}
ALWI void silu_r6(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_silu, (true, 6), d, VectorMode::R));
}
ALWI void add_bin_r4(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary,
                           (APPROX, ckernel::BinaryOp::ADD, 4, true, ckernel::DstRoundingMode::Default),
                           d0, d1, od, VectorMode::R)));
}
ALWI void mul_bin_r4(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary_mul,
                           (APPROX, ckernel::BinaryOp::MUL, 4, true), d0, d1, od, VectorMode::R)));
}
ALWI void mul_unary_r4(uint32_t d, uint32_t p) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_binop_with_scalar, (APPROX, MUL_UNARY, 4, true), d, VectorMode::R, p));
}
ALWI void add_unary_r4(uint32_t d, uint32_t p) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_binop_with_scalar, (APPROX, ADD_UNARY, 4, true), d, VectorMode::R, p));
}
ALWI void rsqrt_r4(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_rsqrt, (APPROX, 4, true, true), d, VectorMode::R));
}
ALWI void sigmoid_r4(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_sigmoid, (false, true, 4), d, VectorMode::R));
}
ALWI void softplus_r(uint32_t d, uint32_t b, uint32_t br, uint32_t th) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_softplus, (APPROX, true), d, VectorMode::R, b, br, th));
}
ALWI void exp_r4(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_exponential, (false, true, false, 4, true), d, VectorMode::R,
                         p_sfpu::kCONST_1_FP16B));
}
ALWI void mul_bin_r2(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary_mul,
                           (APPROX, ckernel::BinaryOp::MUL, 2, true), d0, d1, od, VectorMode::R)));
}
ALWI void sub_bin_r2(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary,
                           (APPROX, ckernel::BinaryOp::SUB, 2, true, ckernel::DstRoundingMode::Default),
                           d0, d1, od, VectorMode::R)));
}

ALWI void copy_in(uint32_t cb, uint32_t idx, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, idx, dst);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t QSCALE   = get_compile_time_arg_val(0);
    constexpr uint32_t L2_EPS   = get_compile_time_arg_val(1);
    constexpr uint32_t ONE_F32  = get_compile_time_arg_val(2);
    constexpr uint32_t INV_V    = get_compile_time_arg_val(3);
    constexpr uint32_t NORM_EPS = get_compile_time_arg_val(4);
    constexpr uint32_t SP_TH    = get_compile_time_arg_val(5);
    constexpr uint32_t NT       = get_compile_time_arg_val(6);  // 8
    constexpr uint32_t NC       = 4;
    constexpr uint32_t NY       = 8 + NC;                       // 12

    const uint32_t n_items = get_arg_val<uint32_t>(0);

    CircularBuffer cones(cb_ones), q(cb_q), w(cb_w), z(cb_z), a(cb_a), b(cb_b), dtb(cb_dtb), aneg(cb_aneg);
    CircularBuffer sn(cb_sn), onw(cb_onw), smm(cb_smm), ypk(cb_ypk), y(cb_y), qn8(cb_qn8), out(cb_out), st(cb_state);
    CircularBuffer kn8(cb_kn8), kqn(cb_kqn), vrow(cb_vrow), kc(cb_kc), dq(cb_dq), g8(cb_gates8), ot(cb_ot);
    CircularBuffer kqs(cb_kqs), u(cb_u), scal(cb_scal), o(cb_o), tmp(cb_tmp), c0(cb_c0), bet(cb_beta);

    // Wait ONCE for core-constant cb_ones and cb_onw (amortized across all items!)
    cones.wait_front(1);
    onw.wait_front(NC);

    for (uint32_t it = 0; it < n_items; it++) {
        binary_op_init_common(cb_a, cb_dtb, cb_gates8);
        // =====================================================================
        // Phase B1: ONE batched 8-row Gates pass -> cb_gates8[0..1]
        // =====================================================================
        a.wait_front(1);
        b.wait_front(1);
        dtb.wait_front(1);
        aneg.wait_front(1);
        g8.reserve_back(2);
        reconfig_data_format(cb_a, cb_dtb);
        pack_reconfig_data_format(cb_gates8);
        add_tiles_init(cb_a, cb_dtb);
        tile_regs_acquire();
        add_tiles(cb_a, cb_dtb, 0, 0, 0);
        softplus_tile_init();
        softplus_r(0, ONE_F32, ONE_F32, SP_TH);
        copy_in(cb_aneg, 0, 1);
        mul_binary_tile_init();
        mul_bin_r4(0, 1, 0);
        exp_tile_init();
        exp_r4(0);
        copy_in(cb_b, 0, 1);
        sigmoid_tile_init();
        sigmoid_r4(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_gates8);
        pack_tile(1, cb_gates8);
        tile_regs_release();
        g8.push_back(2);
        a.pop_front(1);
        b.pop_front(1);
        dtb.pop_front(1);
        aneg.pop_front(1);

        // =====================================================================
        // Phase A: Back-to-back NT Conv+SiLU (ALL 12 rows: Q[0..3], K[4..7], V[8..11]!)
        // =====================================================================
        w.wait_front(4);
        reconfig_data_format(cb_q, cb_w);
        pack_reconfig_data_format(cb_ypk);
        mul_tiles_init(cb_q, cb_w);
        for (uint32_t tk = 0; tk < NT; tk++) {
            q.wait_front(4 + tk);
            ypk.reserve_back(1);
            tile_regs_acquire();
            mul_tiles(cb_q, cb_w, tk + 0, 0, 0);
            mul_tiles(cb_q, cb_w, tk + 1, 1, 1);
            mul_tiles(cb_q, cb_w, tk + 2, 2, 2);
            mul_tiles(cb_q, cb_w, tk + 3, 3, 3);
            add_binary_tile_init();
            add_bin_r6(0, 1, 0);
            add_bin_r6(2, 3, 2);
            add_bin_r6(0, 2, 0);
            silu_tile_init();
            silu_r6(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_ypk);
            tile_regs_release();
            ypk.push_back(1);
        }
        q.pop_front(3 + NT);
        w.pop_front(4);

        // =====================================================================
        // Phase B2: ONE batched 8-row L2-norm (Q8 -> QN8, K8 -> KN8) + ONE qk8 pass
        // =====================================================================
        y.wait_front(NY);

        tmp.reserve_back(4);
        reconfig_data_format(cb_y, cb_y);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_y, cb_y);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_y, cb_y, c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_tmp);
        tile_regs_release();
        tmp.push_back(4);

        tmp.wait_front(4);
        scal.reserve_back(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_ones);
        pack_reconfig_data_format(cb_scal);
        matmul_init(cb_tmp, cb_ones, 0);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) matmul_tiles(cb_tmp, cb_ones, c, 0, 0);
        binop_with_scalar_tile_init();
        add_unary_r4(0, L2_EPS);
        rsqrt_tile_init();
        rsqrt_r4(0);
        binop_with_scalar_tile_init();
        mul_unary_r4(0, QSCALE);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_scal);
        tile_regs_release();
        tmp.pop_front(4);
        scal.push_back(1);

        tmp.reserve_back(4);
        reconfig_data_format(cb_y, cb_y);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_y, cb_y);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_y, cb_y, 4 + c, 4 + c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_tmp);
        tile_regs_release();
        tmp.push_back(4);

        tmp.wait_front(4);
        scal.reserve_back(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_ones);
        pack_reconfig_data_format(cb_scal);
        matmul_init(cb_tmp, cb_ones, 0);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) matmul_tiles(cb_tmp, cb_ones, c, 0, 0);
        binop_with_scalar_tile_init();
        add_unary_r4(0, L2_EPS);
        rsqrt_tile_init();
        rsqrt_r4(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_scal);
        tile_regs_release();
        tmp.pop_front(4);
        scal.push_back(1);

        scal.wait_front(2);
        qn8.reserve_back(4);
        kn8.reserve_back(4);
        reconfig_data_format(cb_y, cb_scal);
        pack_reconfig_data_format(cb_qn8);
        mul_tiles_init(cb_y, cb_scal);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_y, cb_scal, c, 0, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_qn8);
        tile_regs_release();
        qn8.push_back(4);

        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_y, cb_scal, 4 + c, 1, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_kn8);
        tile_regs_release();
        kn8.push_back(4);
        scal.pop_front(2);
        y.pop_front(NY);

        qn8.wait_front(4);
        kn8.wait_front(4);
        tmp.reserve_back(4);
        reconfig_data_format(cb_qn8, cb_kn8);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_qn8, cb_kn8);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) mul_tiles(cb_qn8, cb_kn8, c, c, c);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < 4; c++) pack_tile(c, cb_tmp);
        tile_regs_release();
        tmp.push_back(4);

        tmp.wait_front(4);
        g8.reserve_back(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_ones);
        pack_reconfig_data_format(cb_gates8);
        matmul_init(cb_tmp, cb_ones, 0);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4; c++) matmul_tiles(cb_tmp, cb_ones, c, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_gates8);
        tile_regs_release();
        tmp.pop_front(4);
        g8.push_back(1);

        // =====================================================================
        // Phase C0: ZERO-soft-float 1-Shot Rank-K Fused Lazy-Commit:
        //   1) U_scaled[0..3] = U_in[0..3] * bcast_cols(g[0..7]) -> cb_tmp[0..3] (auto-masks j >= kp!)
        //   2) S_0            = D_tot * S_prev + K_T[0..3] @ U_scaled[0..3] -> cb_sn[0..15]
        // =====================================================================
        smm.wait_front(16);
        c0.wait_front(10);

        tmp.reserve_back(4);
        reconfig_data_format(cb_c0, cb_c0);
        pack_reconfig_data_format(cb_tmp);
        mul_bcast_cols_init(cb_c0, cb_c0);
        tile_regs_acquire();
        for (uint32_t col = 0; col < 4; col++) mul_tiles_bcast_cols(cb_c0, cb_c0, 4 + col, 9, col);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t col = 0; col < 4; col++) pack_tile(col, cb_tmp);
        tile_regs_release();
        tmp.push_back(4);

        tmp.wait_front(4);
        sn.reserve_back(16);
        pack_reconfig_data_format(cb_sn);
        for (uint32_t ki = 0; ki < 4; ki++) {
            tile_regs_acquire();
            reconfig_data_format(cb_smm, cb_c0);
            mul_tiles_bcast_scalar_init_short(cb_smm, cb_c0);
            for (uint32_t j = 0; j < 4; j++) mul_tiles_bcast_scalar(cb_smm, cb_c0, ki * 4 + j, 8, j);
            reconfig_data_format<SrcOrder::Reverse>(cb_c0, cb_tmp);
            matmul_init(cb_c0, cb_tmp, 0);
            for (uint32_t j = 0; j < 4; j++) matmul_tiles(cb_c0, cb_tmp, ki, j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_sn);
            tile_regs_release();
        }
        sn.push_back(16);
        st.reserve_back(1);
        st.push_back(1);  // Wake Writer to write S_0 -> base_rec on NOC1 (overlaps Phase C1!)
        tmp.pop_front(4);
        smm.pop_front(16);
        c0.pop_front(10);

        // =====================================================================
        // Phase C1: Streamlined NC=4 recurrent delta loop (tk = 0..NT-1, skip Step 4 at tk=NT-1!)
        // =====================================================================
        for (uint32_t tk = 0; tk < NT; tk++) {
            sn.wait_front(16);

            // 1) Fused [kS; qS] = cb_kqn @ S (ALL 4 cols in ONE acquire!)
            kqn.wait_front(4);
            kqs.reserve_back(4);
            reconfig_data_format<SrcOrder::Reverse>(cb_kqn, cb_sn);
            pack_reconfig_data_format(cb_kqs);
            matmul_init(cb_kqn, cb_sn, 0);
            tile_regs_acquire();
            for (uint32_t ki = 0; ki < 4; ki++) {
                for (uint32_t j = 0; j < 4; j++) {
                    matmul_tiles(cb_kqn, cb_sn, ki, ki * 4 + j, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_kqs);
            tile_regs_release();
            kqs.push_back(4);
            kqn.pop_front(4);

            // 2) u = (v - decay * kS) * beta (2 batches of 2 cols -> cb_u[4]!)
            kqs.wait_front(4);
            vrow.wait_front(4);
            dq.wait_front(3);
            bet.wait_front(1);
            u.reserve_back(4);
            pack_reconfig_data_format(cb_u);
            for (uint32_t j0 = 0; j0 < 4; j0 += 2) {
                tile_regs_acquire();
                reconfig_data_format(cb_kqs, cb_dq);
                mul_tiles_bcast_scalar_init_short(cb_kqs, cb_dq);
                mul_tiles_bcast_scalar(cb_kqs, cb_dq, j0 + 0, 0, 2);
                mul_tiles_bcast_scalar(cb_kqs, cb_dq, j0 + 1, 0, 3);
                copy_in(cb_vrow, j0 + 0, 0);
                copy_tile(cb_vrow, j0 + 1, 1);
                sub_binary_tile_init();
                sub_bin_r2(0, 2, 0);
                sub_bin_r2(1, 3, 1);
                copy_in(cb_beta, 0, 2);
                mul_binary_tile_init();
                mul_bin_r2(0, 2, 0);
                mul_bin_r2(1, 2, 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_u);
                pack_tile(1, cb_u);
                tile_regs_release();
            }
            u.push_back(4);
            vrow.pop_front(4);
            bet.pop_front(1);

            // 3) o = qk * u + shift_decay @ kqs (ALL 4 cols in ONE acquire!)
            u.wait_front(4);
            ot.reserve_back(4);
            pack_reconfig_data_format(cb_ot);
            tile_regs_acquire();
            reconfig_data_format(cb_u, cb_dq);
            mul_tiles_bcast_scalar_init_short(cb_u, cb_dq);
            for (uint32_t j = 0; j < 4; j++) mul_tiles_bcast_scalar(cb_u, cb_dq, j, 1, j);
            reconfig_data_format<SrcOrder::Reverse>(cb_dq, cb_kqs);
            matmul_init(cb_dq, cb_kqs, 0);
            for (uint32_t j = 0; j < 4; j++) matmul_tiles(cb_dq, cb_kqs, 2, j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_ot);
            tile_regs_release();
            ot.push_back(4);
            kqs.pop_front(4);

            // 4) S' = decay * S + kc @ u -> cb_sn (SKIP on tk == NT - 1!)
            kc.wait_front(4);
            if (tk < NT - 1) {
                sn.reserve_back(16);
                pack_reconfig_data_format(cb_sn);
                for (uint32_t ki = 0; ki < 4; ki++) {
                    tile_regs_acquire();
                    reconfig_data_format(cb_sn, cb_dq);
                    mul_tiles_bcast_scalar_init_short(cb_sn, cb_dq);
                    for (uint32_t j = 0; j < 4; j++) mul_tiles_bcast_scalar(cb_sn, cb_dq, ki * 4 + j, 0, j);
                    reconfig_data_format<SrcOrder::Reverse>(cb_kc, cb_u);
                    matmul_init(cb_kc, cb_u, 0);
                    for (uint32_t j = 0; j < 4; j++) matmul_tiles(cb_kc, cb_u, ki, j, j);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_sn);
                    tile_regs_release();
                }
                sn.push_back(16);
            }
            sn.pop_front(16);
            u.pop_front(4);
            kc.pop_front(4);
            dq.pop_front(3);
        }
        // Signal Writer that all 8 u[0..7] tiles are finalized in cb_u (overlaps Phase D!)
        st.reserve_back(1);
        st.push_back(1);

        // =====================================================================
        // Phase D: Batched RMSNorm + gate(z) * onw -> cb_out[0..3]
        // =====================================================================
        o.wait_front(4);
        z.wait_front(4);

        tmp.reserve_back(4);
        reconfig_data_format(cb_o, cb_o);
        pack_reconfig_data_format(cb_tmp);
        mul_tiles_init(cb_o, cb_o);
        tile_regs_acquire();
        for (uint32_t ki = 0; ki < 4; ki++) mul_tiles(cb_o, cb_o, ki, ki, ki);
        add_binary_tile_init();
        add_bin_r4(0, 1, 0);
        add_bin_r4(2, 3, 2);
        add_bin_r4(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_tmp);
        tile_regs_release();
        tmp.push_back(4);

        tmp.wait_front(4);
        scal.reserve_back(2);
        reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_ones);
        pack_reconfig_data_format(cb_scal);
        matmul_init(cb_tmp, cb_ones, 0);
        tile_regs_acquire();
        matmul_tiles(cb_tmp, cb_ones, 0, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_r4(0, INV_V);
        add_unary_r4(0, NORM_EPS);
        rsqrt_tile_init();
        rsqrt_r4(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_scal);
        tile_regs_release();
        tmp.pop_front(4);
        scal.push_back(2);

        scal.wait_front(2);
        out.reserve_back(4);
        pack_reconfig_data_format(cb_out);
        for (uint32_t j0 = 0; j0 < 4; j0 += 2) {
            tile_regs_acquire();
            reconfig_data_format(cb_o, cb_scal);
            mul_tiles_init(cb_o, cb_scal);
            mul_tiles(cb_o, cb_scal, j0 + 0, 0, 0);
            mul_tiles(cb_o, cb_scal, j0 + 1, 0, 1);
            copy_in(cb_z, j0 + 0, 2);
            copy_tile(cb_z, j0 + 1, 3);
#ifdef GDNQ_SIGMOID_GATE
            sigmoid_tile_init();
            sigmoid_r4(2);
            sigmoid_r4(3);
#else
            silu_tile_init();
            silu_tile(2);
            silu_tile(3);
#endif
            mul_binary_tile_init();
            mul_bin_r4(0, 2, 0);
            mul_bin_r4(1, 3, 1);
            copy_in(cb_onw, j0 + 0, 2);
            copy_tile(cb_onw, j0 + 1, 3);
            mul_binary_tile_init();
            mul_bin_r4(0, 2, 0);
            mul_bin_r4(1, 3, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            pack_tile(1, cb_out);
            tile_regs_release();
        }
        out.push_back(4);
        scal.pop_front(2);
        o.pop_front(4);
        z.pop_front(4);
    }

    cones.pop_front(1);
    onw.pop_front(NC);
}
