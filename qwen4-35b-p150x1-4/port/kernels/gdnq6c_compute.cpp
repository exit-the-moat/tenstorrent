// SPDX-License-Identifier: Apache-2.0
// gdnq6c_compute.cpp: Batched-prepass chained T-row (T=8, CS=2, NC=2) GDN verify compute!
//   - Phase A: Back-to-back 8x Conv+SiLU -> cb_ypk (overlaps Reader fast L1 unpack into 8-row Q8/K8/V8!).
//   - Phase B: ONE batched 8-row Gates pass (decay8, beta8) + ONE batched 8-row L2-norm (QN8, KN8) + ONE qk8 pass!
//              (Eliminates 7x Gates, 7x L2-norm, 8x qk matmul, and ALL 32 transpose_tiles!)
//   - Phase C: Streamlined 4-block recurrent delta loop (tk=0..7):
//              1) Fused kS|qS = cb_kqn @ S (8 matmuls instead of 16 -> reads S ONCE!)
//              2) u = (v - decay * kS) * beta
//              3) o = qk * u + shift_decay @ kqs (ONE acquire block!)
//              4) S' = decay * S + kc @ u -> cb_state & cb_sn
//   - Phase D: ONE batched Stage-4 RMSNorm + sigmoid(z) * onw -> cb_out!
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
                   cb_kqs = 25, cb_u = 26, cb_scal = 27, cb_o = 28, cb_tmp = 29, cb_beta = 31;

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

ALWI void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t QSCALE = get_compile_time_arg_val(0);
    constexpr uint32_t L2_EPS = get_compile_time_arg_val(1);
    constexpr uint32_t ONE = get_compile_time_arg_val(2);
    constexpr uint32_t INV_V = get_compile_time_arg_val(3);
    constexpr uint32_t NORM_EPS = get_compile_time_arg_val(4);
    constexpr uint32_t SP_THRESHOLD = get_compile_time_arg_val(5);
    constexpr uint32_t CS = get_compile_time_arg_val(6);
    constexpr uint32_t NT = get_compile_time_arg_val(7);
    constexpr uint32_t NC = 4 / CS;
    constexpr uint32_t NY = 8 + NC;
    const uint32_t c0 = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_q, cb_w, cb_ypk);
    CircularBuffer cones(cb_ones), q(cb_q), w(cb_w), z(cb_z), a(cb_a), b(cb_b), dtb(cb_dtb), aneg(cb_aneg),
        sn(cb_sn), onw(cb_onw), smm(cb_smm), ypk(cb_ypk), y(cb_y), qn8(cb_qn8), out(cb_out), st(cb_state),
        kn8(cb_kn8), kqn(cb_kqn), vrow(cb_vrow), kc(cb_kc), dq(cb_dq), g8(cb_gates8), ot(cb_ot), kqs(cb_kqs),
        u(cb_u), scal(cb_scal), o(cb_o), tmp(cb_tmp), bet(cb_beta);

    // =========================================================================
    // Phase B1 (MOVED FIRST! Hidden 100% behind Reader P1_read!): 8-row Gates!
    // =========================================================================
    a.wait_front(1);
    b.wait_front(1);
    dtb.wait_front(1);
    aneg.wait_front(1);
    g8.reserve_back(2);
    reconfig_data_format(cb_a, cb_dtb);
    add_tiles_init(cb_a, cb_dtb);
    tile_regs_acquire();
    add_tiles(cb_a, cb_dtb, 0, 0, 0);
    softplus_tile_init();
    softplus_r(0, ONE, ONE, SP_THRESHOLD);
    copy_in(cb_aneg, 0, 2);
    mul_binary_tile_init();
    mul_bin_r4(0, 2, 0);
    exp_tile_init();
    exp_r4(0);
    copy_in(cb_b, 0, 1);
    sigmoid_tile_init();
    sigmoid_r4(1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_gates8);
    pack_tile(0, cb_gates8);
    pack_tile(1, cb_gates8);
    tile_regs_release();
    g8.push_back(2);
    a.pop_front(1);
    b.pop_front(1);
    dtb.pop_front(1);
    aneg.pop_front(1);

    w.wait_front(4);

    // =========================================================================
    // Phase A: Back-to-back Conv + SiLU for ALL NT rows (overlaps Reader unpack!)
    // =========================================================================
    pack_reconfig_data_format(cb_ypk);
    reconfig_data_format(cb_q, cb_w);
    mul_tiles_init(cb_q, cb_w);
    for (uint32_t tk = 0; tk < NT; tk++) {
        q.wait_front(4 + tk);
        ypk.reserve_back(1);
        tile_regs_acquire();
        mul_tiles(cb_q, cb_w, tk + 0, 0, 1);
        mul_tiles(cb_q, cb_w, tk + 1, 1, 2);
        mul_tiles(cb_q, cb_w, tk + 2, 2, 3);
        mul_tiles(cb_q, cb_w, tk + 3, 3, 0);
        add_binary_tile_init();
        add_bin_r6(0, 1, 0);
        add_bin_r6(0, 2, 0);
        add_bin_r6(0, 3, 0);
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

    // =========================================================================
    // Phase B2: ONE batched 8-row L2-norm (Q8 -> QN8, K8 -> KN8) + ONE qk8 pass!
    // =========================================================================
    y.wait_front(NY);

    // B2.1: tmp[0..3] = Q8[0..3]^2, then scal[0] = rsqrt(sum_c tmp[c] @ ones + L2_EPS) * QSCALE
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

    cones.wait_front(1);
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

    // B2.2: tmp[0..3] = K8[0..3]^2, then scal[1] = rsqrt(sum_c tmp[c] @ ones + L2_EPS)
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

    // B2.3: QN8[0..3] = Q8[0..3] * scal[0], KN8[0..3] = K8[0..3] * scal[1] (fp32!)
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

    // B2.4: qk8 = sum_{c=0..3} (QN8[c] * KN8[c]) @ ones -> cb_gates8[2]!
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
    g8.push_back(1);  // Release Reader Phase 4 (now 3 tiles in cb_gates8)!

    // =========================================================================
    // Phase C: Streamlined 4-block recurrent delta loop (tk = 0..NT-1)
    // =========================================================================
    for (uint32_t tk = 0; tk < NT; tk++) {
        const uint32_t cb_sin = (tk == 0) ? cb_smm : cb_sn;
        if (tk == 0) {
            smm.wait_front(4 * NC);
        } else {
            sn.wait_front(4 * NC);
        }

        // 1) Fused [kS; qS] = cb_kqn @ S (8 matmuls instead of 16 -> reads S ONCE!)
        kqn.wait_front(4);
        kqs.reserve_back(NC);
        reconfig_data_format<SrcOrder::Reverse>(cb_kqn, cb_sin);
        pack_reconfig_data_format(cb_kqs);
        matmul_init(cb_kqn, cb_sin, 0);
        tile_regs_acquire();
        for (uint32_t ki = 0; ki < 4; ki++) {
            matmul_tiles(cb_kqn, cb_sin, ki, ki * NC + 0, 0);
            if constexpr (NC > 1) matmul_tiles(cb_kqn, cb_sin, ki, ki * NC + 1, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_kqs);
        if constexpr (NC > 1) pack_tile(1, cb_kqs);
        tile_regs_release();
        kqs.push_back(NC);
        kqn.pop_front(4);

        // 2) u = (v - decay * kS) * beta (row 0)
        kqs.wait_front(NC);
        vrow.wait_front(NC);
        dq.wait_front(3);
        bet.wait_front(1);
        u.reserve_back(NC);
        pack_reconfig_data_format(cb_u);
        tile_regs_acquire();
        reconfig_data_format(cb_kqs, cb_dq);
        mul_tiles_bcast_scalar_init_short(cb_kqs, cb_dq);
        mul_tiles_bcast_scalar(cb_kqs, cb_dq, 0, 0, 2);
        if constexpr (NC > 1) mul_tiles_bcast_scalar(cb_kqs, cb_dq, 1, 0, 3);
        copy_in(cb_vrow, 0, 0);
        if constexpr (NC > 1) copy_tile(cb_vrow, 1, 1);
        sub_binary_tile_init();
        sub_bin_r2(0, 2, 0);
        if constexpr (NC > 1) sub_bin_r2(1, 3, 1);
        copy_in(cb_beta, 0, 2);
        mul_binary_tile_init();
        mul_bin_r2(0, 2, 0);
        if constexpr (NC > 1) mul_bin_r2(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_u);
        if constexpr (NC > 1) pack_tile(1, cb_u);
        tile_regs_release();
        u.push_back(NC);
        vrow.pop_front(NC);
        bet.pop_front(1);

        // 3) o[tk] = qk * u + shift_decay @ kqs (ONE acquire block! row 0 = o[tk]!)
        u.wait_front(NC);
        ot.reserve_back(NC);
        pack_reconfig_data_format(cb_ot);
        tile_regs_acquire();
        reconfig_data_format(cb_u, cb_dq);
        mul_tiles_bcast_scalar_init_short(cb_u, cb_dq);
        mul_tiles_bcast_scalar(cb_u, cb_dq, 0, 1, 0);
        if constexpr (NC > 1) mul_tiles_bcast_scalar(cb_u, cb_dq, 1, 1, 1);
        reconfig_data_format<SrcOrder::Reverse>(cb_dq, cb_kqs);
        matmul_init(cb_dq, cb_kqs, 0);
        matmul_tiles(cb_dq, cb_kqs, 2, 0, 0);
        if constexpr (NC > 1) matmul_tiles(cb_dq, cb_kqs, 2, 1, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ot);
        if constexpr (NC > 1) pack_tile(1, cb_ot);
        tile_regs_release();
        ot.push_back(NC);
        kqs.pop_front(NC);

        // 4) S' = decay * S + kc @ u -> cb_sn ONCE (8-slot L1), signal Writer via 0-pack cb_state!
        kc.wait_front(4);
        pack_reconfig_data_format(cb_sn);
        if constexpr (NC == 1) {
            st.reserve_back(1);
            sn.reserve_back(4);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_sin);
            mul_tiles_bcast_scalar_init_short(cb_sin, cb_dq);
            for (uint32_t ki = 0; ki < 4; ki++) mul_tiles_bcast_scalar(cb_sin, cb_dq, ki, 0, ki);
            reconfig_data_format_srca(cb_kc);
            matmul_init(cb_kc, cb_u, 0);
            for (uint32_t ki = 0; ki < 4; ki++) matmul_tiles(cb_kc, cb_u, ki, 0, ki);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < 4; d++) pack_tile(d, cb_sn);
            tile_regs_release();
            sn.push_back(4);
            st.push_back(1);
        } else {
            for (uint32_t m0 = 0; m0 < 4; m0 += 2) {
                st.reserve_back(1);
                sn.reserve_back(4);
                tile_regs_acquire();
                reconfig_data_format_srca(cb_sin);
                mul_tiles_bcast_scalar_init_short(cb_sin, cb_dq);
                mul_tiles_bcast_scalar(cb_sin, cb_dq, (m0 + 0) * NC + 0, 0, 0);
                mul_tiles_bcast_scalar(cb_sin, cb_dq, (m0 + 0) * NC + 1, 0, 1);
                mul_tiles_bcast_scalar(cb_sin, cb_dq, (m0 + 1) * NC + 0, 0, 2);
                mul_tiles_bcast_scalar(cb_sin, cb_dq, (m0 + 1) * NC + 1, 0, 3);
                reconfig_data_format_srca(cb_kc);
                matmul_init(cb_kc, cb_u, 0);
                matmul_tiles(cb_kc, cb_u, m0 + 0, 0, 0);
                matmul_tiles(cb_kc, cb_u, m0 + 0, 1, 1);
                matmul_tiles(cb_kc, cb_u, m0 + 1, 0, 2);
                matmul_tiles(cb_kc, cb_u, m0 + 1, 1, 3);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < 4; d++) {
                    pack_tile(d, cb_sn);
                }
                tile_regs_release();
                sn.push_back(4);
                st.push_back(1);
            }
        }
        if (tk == 0) {
            smm.pop_front(4 * NC);
        } else {
            sn.pop_front(4 * NC);
        }
        u.pop_front(NC);
        kc.pop_front(4);
        dq.pop_front(3);
    }
    sn.pop_front(4 * NC);

    // =========================================================================
    // Phase D (ONCE for ALL NT rows!): Batched RMSNorm + sigmoid(z) * onw -> cb_out!
    // =========================================================================
    o.wait_front(4);
    z.wait_front(NC);
    onw.wait_front(NC);

    tmp.reserve_back(1);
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
    tmp.push_back(1);

    tmp.wait_front(1);
    scal.reserve_back(1);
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
    tmp.pop_front(1);
    scal.push_back(1);

    scal.wait_front(1);
    out.reserve_back(NC);
    pack_reconfig_data_format(cb_out);
    tile_regs_acquire();
    reconfig_data_format(cb_o, cb_scal);
    mul_tiles_init(cb_o, cb_scal);
    mul_tiles(cb_o, cb_scal, c0 + 0, 0, 0);
    if constexpr (NC > 1) mul_tiles(cb_o, cb_scal, c0 + 1, 0, 1);
    copy_in(cb_z, 0, 2);
    if constexpr (NC > 1) copy_tile(cb_z, 1, 3);
#ifdef GDNQ_SIGMOID_GATE
    sigmoid_tile_init();
    sigmoid_r4(2);
    if constexpr (NC > 1) sigmoid_r4(3);
#else
    silu_tile_init();
    silu_tile(2);
    if constexpr (NC > 1) silu_tile(3);
#endif
    mul_binary_tile_init();
    mul_bin_r4(0, 2, 0);
    if constexpr (NC > 1) mul_bin_r4(1, 3, 1);
    copy_in(cb_onw, 0, 2);
    if constexpr (NC > 1) copy_tile(cb_onw, 1, 3);
    mul_binary_tile_init();
    mul_bin_r4(0, 2, 0);
    if constexpr (NC > 1) mul_bin_r4(1, 3, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    if constexpr (NC > 1) pack_tile(1, cb_out);
    tile_regs_release();

    out.push_back(NC);
    scal.pop_front(1);
    cones.pop_front(1);
    o.pop_front(4);
    z.pop_front(NC);
    onw.pop_front(NC);
}
