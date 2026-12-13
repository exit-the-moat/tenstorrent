// SPDX-License-Identifier: Apache-2.0
// gdnq5c_compute.cpp (v2 RMSALL): Proven-CB chained T-row (T=8, CS=2, NC=2) GDN verify compute.
//   - Zero per-step peer barriers and zero per-step rms_norm inside the tk=0..NT-1 loop!
//   - o[tk] pushed to double-buffered cb_ot=24 (Writer scatters into cb_o=28 rows 0..NT-1 in background!).
//   - After tk=NT-1: ONE batched RMSNorm + sigmoid(z) * onw on all NT rows of cb_o=28 -> cb_out=16!
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

namespace {

// ALL CBs strictly in 0..31!
constexpr uint32_t cb_ones = 0, cb_q = 1, cb_w = 2, cb_z = 3, cb_a = 4, cb_b = 5, cb_dtb = 6, cb_aneg = 7, cb_sn = 8,
                   cb_onw = 9, cb_tmp = 11, cb_smm = 13, cb_ypk = 15, cb_out = 16, cb_state = 17, cb_y = 19;
constexpr uint32_t cb_qs = 14, cb_qk = 18, cb_scal = 20, cb_qn = 21, cb_kn = 22, cb_kc = 23, cb_ot = 24, cb_ks = 25,
                   cb_u = 26, cb_o = 28, cb_decay = 30, cb_beta = 31;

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
ALWI void mul_bin_r2(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary_mul,
                           (APPROX, ckernel::BinaryOp::MUL, 2, true), d0, d1, od, VectorMode::R)));
}
ALWI void sub_bin_r2(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary,
                           (APPROX, ckernel::BinaryOp::SUB, 2, true, ckernel::DstRoundingMode::Default),
                           d0, d1, od, VectorMode::R)));
}
ALWI void sigmoid_r2(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_sigmoid, (false, true, 2), d, VectorMode::R));
}
ALWI void mul_unary_s1(uint32_t d, uint32_t p) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_binop_with_scalar, (APPROX, MUL_UNARY, 1, true), d, VectorMode::None, p));
}
ALWI void add_unary_s1(uint32_t d, uint32_t p) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_binop_with_scalar, (APPROX, ADD_UNARY, 1, true), d, VectorMode::None, p));
}
ALWI void rsqrt_s1(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_rsqrt, (APPROX, 1, true, true), d, VectorMode::None));
}
ALWI void softplus_s(uint32_t d, uint32_t b, uint32_t br, uint32_t th) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_softplus, (APPROX, true), d, VectorMode::None, b, br, th));
}
ALWI void exp_s1(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_exponential, (false, true, false, 1, true), d, VectorMode::None,
                         p_sfpu::kCONST_1_FP16B));
}
ALWI void mul_bin_s1(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary_mul,
                           (APPROX, ckernel::BinaryOp::MUL, 1, true), d0, d1, od, VectorMode::None)));
}

ALWI void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

void mm1(uint32_t a, uint32_t a_off, uint32_t b, uint32_t b_off, uint32_t o, uint32_t K, bool tr) {
    CircularBuffer co(o);
    co.reserve_back(1);
    reconfig_data_format<SrcOrder::Reverse>(a, b);
    pack_reconfig_data_format(o);
    matmul_init(a, b, tr ? 1 : 0);
    tile_regs_acquire();
    for (uint32_t ki = 0; ki < K; ki++) {
        matmul_tiles(a, b, a_off + ki, b_off + ki, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, o);
    tile_regs_release();
    co.push_back(1);
}

void bcast_scalar_mul4(uint32_t a, uint32_t a_off, uint32_t scal, uint32_t scal_idx, uint32_t o) {
    CircularBuffer co(o);
    co.reserve_back(4);
    reconfig_data_format(a, scal);
    pack_reconfig_data_format(o);
    mul_tiles_bcast_scalar_init_short(a, scal);
    tile_regs_acquire();
    mul_tiles_bcast_scalar(a, scal, a_off + 0, scal_idx, 0);
    mul_tiles_bcast_scalar(a, scal, a_off + 1, scal_idx, 1);
    mul_tiles_bcast_scalar(a, scal, a_off + 2, scal_idx, 2);
    mul_tiles_bcast_scalar(a, scal, a_off + 3, scal_idx, 3);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, o);
    pack_tile(1, o);
    pack_tile(2, o);
    pack_tile(3, o);
    tile_regs_release();
    co.push_back(4);
}

void transpose_block4(uint32_t a, uint32_t o) {
    CircularBuffer co(o);
    co.reserve_back(4);
    reconfig_data_format_srca(a);
    pack_reconfig_data_format(o);
    transpose_init(a);
    tile_regs_acquire();
    for (uint32_t ki = 0; ki < 4; ki++) {
        transpose_tile(a, ki, ki);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t ki = 0; ki < 4; ki++) {
        pack_tile(ki, o);
    }
    tile_regs_release();
    co.push_back(4);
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
        sn(cb_sn), onw(cb_onw), tmp(cb_tmp), ypk(cb_ypk), out(cb_out), y(cb_y), smm(cb_smm), qs(cb_qs), st(cb_state),
        qk(cb_qk), scal(cb_scal), qn(cb_qn), kn(cb_kn), kc(cb_kc), ot(cb_ot), ks(cb_ks), u(cb_u), o(cb_o),
        decay(cb_decay), beta(cb_beta);

    w.wait_front(4);
    dtb.wait_front(1);
    aneg.wait_front(1);

    for (uint32_t tk = 0; tk < NT; tk++) {
        // ---- Step 1: Conv + SiLU on cb_q[tk .. tk+3] x cb_w[0..3] ----
        q.wait_front(4 + tk);
        ypk.reserve_back(1);
        pack_reconfig_data_format(cb_ypk);
        reconfig_data_format(cb_q, cb_w);
        mul_tiles_init(cb_q, cb_w);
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

        // ---- Step 2: Gates (overlaps with Reader's unpack!) ----
        a.wait_front(1);
        b.wait_front(1);
        decay.reserve_back(1);
        beta.reserve_back(1);
        reconfig_data_format(cb_a, cb_dtb);
        add_tiles_init(cb_a, cb_dtb);
        tile_regs_acquire();
        add_tiles(cb_a, cb_dtb, 0, 0, 0);
        softplus_tile_init();
        softplus_s(0, ONE, ONE, SP_THRESHOLD);
        copy_in(cb_aneg, 0, 2);
        mul_binary_tile_init();
        mul_bin_s1(0, 2, 0);
        exp_tile_init();
        exp_s1(0);
        copy_in(cb_b, 0, 1);
        sigmoid_tile_init();
        sigmoid_r2(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_decay);
        pack_tile(0, cb_decay);
        pack_tile(1, cb_beta);
        tile_regs_release();
        decay.push_back(1);
        beta.push_back(1);
        a.pop_front(1);
        b.pop_front(1);

        // ---- Step 3 & 4: Wait cb_y, FUSED q & k L2 norms + kT ----
        y.wait_front(NY);
        scal.reserve_back(2);
        reconfig_data_format<SrcOrder::Reverse>(cb_y, cb_y);
        pack_reconfig_data_format(cb_scal);
        matmul_init(cb_y, cb_y, 1);
        tile_regs_acquire();
        for (uint32_t ki = 0; ki < 4; ki++) {
            matmul_tiles(cb_y, cb_y, ki, ki, 0);
            matmul_tiles(cb_y, cb_y, 4 + ki, 4 + ki, 1);
        }
        binop_with_scalar_tile_init();
        add_unary_s1(0, L2_EPS);
        add_unary_s1(1, L2_EPS);
        rsqrt_tile_init();
        rsqrt_s1(0);
        rsqrt_s1(1);
        binop_with_scalar_tile_init();
        mul_unary_s1(0, QSCALE);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_scal);
        pack_tile(1, cb_scal);
        tile_regs_release();
        scal.push_back(2);

        scal.wait_front(2);
        bcast_scalar_mul4(cb_y, 0, cb_scal, 0, cb_qn);
        bcast_scalar_mul4(cb_y, 4, cb_scal, 1, cb_kn);
        scal.pop_front(2);

        qn.wait_front(4);
        kn.wait_front(4);
        transpose_block4(cb_kn, cb_kc);
        kc.wait_front(4);
        decay.wait_front(1);
        beta.wait_front(1);

        // ---- Step 5: kS, qS + q.k ----
        const uint32_t cb_sin = (tk == 0) ? cb_smm : cb_sn;
        if (tk == 0) {
            smm.wait_front(4 * NC);
        } else {
            sn.wait_front(4 * NC);
        }
        ks.reserve_back(NC);
        qs.reserve_back(NC);
        reconfig_data_format<SrcOrder::Reverse>(cb_kn, cb_sin);
        pack_reconfig_data_format(cb_ks);
        matmul_init(cb_kn, cb_sin, 0);
        tile_regs_acquire();
        for (uint32_t ki = 0; ki < 4; ki++) {
            matmul_tiles(cb_kn, cb_sin, ki, ki * NC + 0, 0);
            matmul_tiles(cb_kn, cb_sin, ki, ki * NC + 1, 1);
        }
        for (uint32_t ki = 0; ki < 4; ki++) {
            matmul_tiles(cb_qn, cb_sin, ki, ki * NC + 0, 2);
            matmul_tiles(cb_qn, cb_sin, ki, ki * NC + 1, 3);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ks);
        pack_tile(1, cb_ks);
        pack_tile(2, cb_qs);
        pack_tile(3, cb_qs);
        tile_regs_release();
        ks.push_back(NC);
        qs.push_back(NC);

        mm1(cb_qn, 0, cb_kc, 0, cb_qk, 4, false);
        ks.wait_front(NC);
        qs.wait_front(NC);
        qk.wait_front(1);

        // ---- Step 6: u = (v - decay * kS) * beta ----
        u.reserve_back(NC);
        pack_reconfig_data_format(cb_u);
        tile_regs_acquire();
        reconfig_data_format(cb_ks, cb_decay);
        mul_tiles_bcast_scalar_init_short(cb_ks, cb_decay);
        mul_tiles_bcast_scalar(cb_ks, cb_decay, 0, 0, 2);
        mul_tiles_bcast_scalar(cb_ks, cb_decay, 1, 0, 3);
        copy_in(cb_y, 8, 0);
        copy_tile(cb_y, 9, 1);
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
        u.push_back(NC);
        ks.pop_front(NC);
        u.wait_front(NC);

        // ---- Step 7: o[tk] = (q.k)*u + decay*qS -> cb_ot (Writer scatters into cb_o[tk], ZERO peer wait!) ----
        ot.reserve_back(NC);
        pack_reconfig_data_format(cb_ot);
        tile_regs_acquire();
        reconfig_data_format(cb_u, cb_qk);
        mul_tiles_bcast_scalar_init_short(cb_u, cb_qk);
        mul_tiles_bcast_scalar(cb_u, cb_qk, 0, 0, 0);
        mul_tiles_bcast_scalar(cb_u, cb_qk, 1, 0, 1);
        mul_tiles_bcast_scalar(cb_qs, cb_decay, 0, 0, 0);
        mul_tiles_bcast_scalar(cb_qs, cb_decay, 1, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ot);
        pack_tile(1, cb_ot);
        tile_regs_release();
        ot.push_back(NC);

        // ---- Step 8: S' = decay * S + kcol (x) u -> cb_state (DRAM bufs[tk]) + cb_sn (L1 tk+1) ----
        pack_reconfig_data_format(cb_state);
        for (uint32_t m0 = 0; m0 < 4; m0 += 2) {
            st.reserve_back(4);
            if (tk + 1 < NT) sn.reserve_back(4);
            tile_regs_acquire();
            reconfig_data_format(cb_sin, cb_decay);
            mul_tiles_bcast_scalar_init_short(cb_sin, cb_decay);
            mul_tiles_bcast_scalar(cb_sin, cb_decay, (m0 + 0) * NC + 0, 0, 0);
            mul_tiles_bcast_scalar(cb_sin, cb_decay, (m0 + 0) * NC + 1, 0, 1);
            mul_tiles_bcast_scalar(cb_sin, cb_decay, (m0 + 1) * NC + 0, 0, 2);
            mul_tiles_bcast_scalar(cb_sin, cb_decay, (m0 + 1) * NC + 1, 0, 3);
            reconfig_data_format<SrcOrder::Reverse>(cb_kc, cb_u);
            matmul_init(cb_kc, cb_u, 0);
            matmul_tiles(cb_kc, cb_u, m0 + 0, 0, 0);
            matmul_tiles(cb_kc, cb_u, m0 + 0, 1, 1);
            matmul_tiles(cb_kc, cb_u, m0 + 1, 0, 2);
            matmul_tiles(cb_kc, cb_u, m0 + 1, 1, 3);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < 4; d++) {
                pack_tile(d, cb_state);
                if (tk + 1 < NT) pack_tile(d, cb_sn);
            }
            tile_regs_release();
            st.push_back(4);
            if (tk + 1 < NT) sn.push_back(4);
        }
        if (tk == 0) {
            smm.pop_front(4 * NC);
        } else {
            sn.pop_front(4 * NC);
        }

        u.pop_front(NC);
        qs.pop_front(NC);
        qk.pop_front(1);
        decay.pop_front(1);
        beta.pop_front(1);
        qn.pop_front(4);
        kn.pop_front(4);
        kc.pop_front(4);
        y.pop_front(NY);
    }

    q.pop_front(3 + NT);
    w.pop_front(4);
    dtb.pop_front(1);
    aneg.pop_front(1);

    // ---- Stage 4 (ONCE for ALL NT rows!): Batched RMSNorm + sigmoid(z) * onw -> cb_out! ----
    o.wait_front(4);
    cones.wait_front(1);
    z.wait_front(NC);
    onw.wait_front(NC);

    // 1) sum_{ki=0..3} o[ki]^2 -> cb_tmp[0]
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

    // 2) row-sum via matmul_tiles(cb_tmp, cb_ones) -> mean * INV_V + NORM_EPS -> rsqrt -> row-broadcast scale!
    tmp.wait_front(1);
    tmp.reserve_back(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_tmp, cb_ones);
    pack_reconfig_data_format(cb_tmp);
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
    pack_tile(0, cb_tmp);
    tile_regs_release();
    tmp.pop_front(1);
    tmp.push_back(1);

    // 3) out[j] = o[c0+j] * scale * sigmoid(z[j]) * onw[j] for ALL NT rows at once!
    tmp.wait_front(1);
    out.reserve_back(NC);
    pack_reconfig_data_format(cb_out);
    tile_regs_acquire();
    reconfig_data_format(cb_o, cb_tmp);
    mul_tiles_init(cb_o, cb_tmp);
    mul_tiles(cb_o, cb_tmp, c0 + 0, 0, 0);
    mul_tiles(cb_o, cb_tmp, c0 + 1, 0, 1);
    copy_in(cb_z, 0, 2);
    copy_tile(cb_z, 1, 3);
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
    copy_in(cb_onw, 0, 2);
    copy_tile(cb_onw, 1, 3);
    mul_binary_tile_init();
    mul_bin_r4(0, 2, 0);
    mul_bin_r4(1, 3, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    pack_tile(1, cb_out);
    tile_regs_release();

    out.push_back(NC);
    tmp.pop_front(1);
    cones.pop_front(1);
    o.pop_front(4);
    z.pop_front(NC);
    onw.pop_front(NC);
}
