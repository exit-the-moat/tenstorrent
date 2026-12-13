// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// gdnq5_compute.cpp (v2): optimized single-token (B=1, CS=2, NC=2, STF32=0) GDN decode compute.
// Improvements over v1:
//   - Conv add_binary_tile x 3 + silu_tile run in VectorMode::R (Faces 0 & 1 only -> 2x faster conv SFPU!).
//   - Fuses q@q^T + k@k^T + BOTH scalar_rsqrt_s1 into ONE tile_regs_acquire() (eliminates cb_tmp & 3 acquires!).
//   - Fuses o@o^T + scalar_rsqrt_s1 into ONE tile_regs_acquire() (eliminates cb_tmp completely!).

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

// bf16
constexpr uint32_t cb_x = 0, cb_q = 1, cb_w = 2, cb_z = 3, cb_a = 4, cb_b = 5, cb_dtb = 6, cb_aneg = 7, cb_onw = 9,
                   cb_smm = 13, cb_ypk = 15, cb_out = 16, cb_state = 17, cb_y = 19, cb_osig = 32, cb_orecv = 33;
// fp32
constexpr uint32_t cb_qs = 14, cb_qk = 18, cb_scal = 20, cb_qn = 21, cb_kn = 22, cb_kc = 23, cb_ks = 25, cb_u = 26,
                   cb_o = 28, cb_decay = 30, cb_beta = 31;

// VectorMode::R 6-iteration (Faces 0 & 1, rows 0..11 -> covers all 10 active rows q[0..3], k[4..7], v[8..11]!)
ALWI void add_bin_r6(uint32_t d0, uint32_t d1, uint32_t od) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, true, calculate_sfpu_binary,
                           (APPROX, ckernel::BinaryOp::ADD, 6, true, ckernel::DstRoundingMode::Default),
                           d0, d1, od, VectorMode::R)));
}
ALWI void silu_r6(uint32_t d) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_silu, (true, 6), d, VectorMode::R));
}

// Fast row-0 (VectorMode::R, 2 iterations = faces 0 & 1, rows 0-3 ALL 16 cols!) and scalar (VectorMode::None, 1 iter = [0,0]) SFPU helpers.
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

void transpose_block4(uint32_t in, uint32_t o) {
    CircularBuffer co(o);
    co.reserve_back(4);
    reconfig_data_format_srca(in);
    pack_reconfig_data_format(o);
    transpose_init(in);
    tile_regs_acquire();
    transpose_tile(in, 0, 0);
    transpose_tile(in, 1, 1);
    transpose_tile(in, 2, 2);
    transpose_tile(in, 3, 3);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, o);
    pack_tile(1, o);
    pack_tile(2, o);
    pack_tile(3, o);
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
    constexpr uint32_t NC = 4 / CS;
    static_assert(NC == 2, "gdnq5_compute expects CS=2, NC=2");
    constexpr uint32_t NY = 8 + NC;

    const uint32_t c0 = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_q, cb_w, cb_ypk);
    CircularBuffer x(cb_x), q(cb_q), w(cb_w), z(cb_z), a(cb_a), b(cb_b), dtb(cb_dtb), aneg(cb_aneg), onw(cb_onw),
        ypk(cb_ypk), out(cb_out), y(cb_y), smm(cb_smm), qs(cb_qs), st(cb_state), qk(cb_qk), scal(cb_scal), qn(cb_qn),
        kn(cb_kn), kc(cb_kc), ks(cb_ks), u(cb_u), o(cb_o), decay(cb_decay), beta(cb_beta), osig(cb_osig),
        orecv(cb_orecv);

#ifdef GDNQ_TS
    cb_wait_front(27, 1);
    const uint32_t tsa = get_tile_address(27, 0);
#define CTS(k) PACK((reinterpret_cast<volatile uint32_t*>(tsa)[k] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L)))
    CTS(16);
#else
#define CTS(k)
#endif

    // ---- Step 1: Conv + SiLU FIRST (immediately at t=1.2us!) so Reader can unpack cb_ypk -> cb_y while we compute gates!
    w.wait_front(4);
    x.wait_front(1);
    q.wait_front(3);
    ypk.reserve_back(1);
    pack_reconfig_data_format(cb_ypk);
    reconfig_data_format(cb_q, cb_w);
    mul_tiles_init(cb_q, cb_w);
    tile_regs_acquire();
    mul_tiles(cb_q, cb_w, 0, 0, 1);
    mul_tiles(cb_q, cb_w, 1, 1, 2);
    mul_tiles(cb_q, cb_w, 2, 2, 3);
    mul_tiles(cb_x, cb_w, 0, 3, 0);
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
    x.pop_front(1);
    q.pop_front(3);
    w.pop_front(4);
    CTS(17);

    // ---- Step 2: Gates (decay [0,0] scalar via VectorMode::None, beta row 0 via VectorMode::R) OVERLAPS with Reader's unpack!
    dtb.wait_front(1);
    aneg.wait_front(1);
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
    dtb.pop_front(1);
    aneg.pop_front(1);
    CTS(20);

    // ---- Step 3: Wait for reader's RISC-V unpack (cb_y[0..9])
    y.wait_front(NY);
    CTS(18);

    // ---- Step 4: FUSED q & k L2 norms (dot + rsqrt for BOTH in ONE acquire, ZERO cb_tmp!) + k transpose!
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
    CTS(19);

    decay.wait_front(1);
    beta.wait_front(1);
    CTS(20);

    // ---- Step 5: kS, qS (batched all 4 tiles in ONE acquire!) + q . k
    smm.wait_front(4 * NC);
    ks.reserve_back(NC);
    qs.reserve_back(NC);
    reconfig_data_format<SrcOrder::Reverse>(cb_kn, cb_smm);
    pack_reconfig_data_format(cb_ks);
    matmul_init(cb_kn, cb_smm, 0);
    tile_regs_acquire();
    for (uint32_t ki = 0; ki < 4; ki++) {
        matmul_tiles(cb_kn, cb_smm, ki, ki * NC + 0, 0);
        matmul_tiles(cb_kn, cb_smm, ki, ki * NC + 1, 1);
    }
    for (uint32_t ki = 0; ki < 4; ki++) {
        matmul_tiles(cb_qn, cb_smm, ki, ki * NC + 0, 2);
        matmul_tiles(cb_qn, cb_smm, ki, ki * NC + 1, 3);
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
    CTS(21);

    // ---- Step 6: u = (v - decay * kS) * beta (both tiles in ONE acquire, FPU decay*kS + r2 SFPU!)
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
    CTS(22);

    // ---- Step 7: o = (q . k) * u + decay * qS -> PURE FPU accumulating mul_tiles_bcast_scalar (ZERO SFPU!)
    o.reserve_back(4);
    pack_reconfig_data_format(cb_o);
    tile_regs_acquire();
    reconfig_data_format(cb_u, cb_qk);
    mul_tiles_bcast_scalar_init_short(cb_u, cb_qk);
    mul_tiles_bcast_scalar(cb_u, cb_qk, 0, 0, 0);
    mul_tiles_bcast_scalar(cb_u, cb_qk, 1, 0, 1);
    mul_tiles_bcast_scalar(cb_qs, cb_decay, 0, 0, 0);
    mul_tiles_bcast_scalar(cb_qs, cb_decay, 1, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb_o, c0 + 0);
    pack_tile<true>(1, cb_o, c0 + 1);
    tile_regs_release();
    if constexpr (CS > 1) {
        osig.reserve_back(1);
        osig.push_back(1);
    }
    CTS(23);

    // ---- Step 8: S' = decay * S + kcol (x) u (2 halves of 4 tiles, FPU bcast + matmul, pushed 4+4!)
    pack_reconfig_data_format(cb_state);
    for (uint32_t m0 = 0; m0 < 4; m0 += 2) {
        st.reserve_back(4);
        tile_regs_acquire();
        reconfig_data_format(cb_smm, cb_decay);
        mul_tiles_bcast_scalar_init_short(cb_smm, cb_decay);
        mul_tiles_bcast_scalar(cb_smm, cb_decay, (m0 + 0) * NC + 0, 0, 0);
        mul_tiles_bcast_scalar(cb_smm, cb_decay, (m0 + 0) * NC + 1, 0, 1);
        mul_tiles_bcast_scalar(cb_smm, cb_decay, (m0 + 1) * NC + 0, 0, 2);
        mul_tiles_bcast_scalar(cb_smm, cb_decay, (m0 + 1) * NC + 1, 0, 3);
        reconfig_data_format<SrcOrder::Reverse>(cb_kc, cb_u);
        matmul_init(cb_kc, cb_u, 0);
        matmul_tiles(cb_kc, cb_u, m0 + 0, 0, 0);
        matmul_tiles(cb_kc, cb_u, m0 + 0, 1, 1);
        matmul_tiles(cb_kc, cb_u, m0 + 1, 0, 2);
        matmul_tiles(cb_kc, cb_u, m0 + 1, 1, 3);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_state);
        pack_tile(1, cb_state);
        pack_tile(2, cb_state);
        pack_tile(3, cb_state);
        tile_regs_release();
        st.push_back(4);
    }
    smm.pop_front(4 * NC);
    CTS(24);

    if constexpr (CS > 1) {
        orecv.wait_front(1);
        orecv.pop_front(1);
    }
    o.push_back(4);
    u.pop_front(NC);
    qs.pop_front(NC);
    qk.pop_front(1);
    decay.pop_front(1);
    beta.pop_front(1);
    qn.pop_front(4);
    kn.pop_front(4);
    kc.pop_front(4);
    y.pop_front(NY);

    // ---- Step 9: FUSED rms_norm(o) (dot + rsqrt in ONE acquire, ZERO cb_tmp!) + fused out!
    o.wait_front(4);
    scal.reserve_back(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_o, cb_o);
    pack_reconfig_data_format(cb_scal);
    matmul_init(cb_o, cb_o, 1);
    tile_regs_acquire();
    for (uint32_t ki = 0; ki < 4; ki++) {
        matmul_tiles(cb_o, cb_o, ki, ki, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_s1(0, INV_V);
    add_unary_s1(0, NORM_EPS);
    rsqrt_tile_init();
    rsqrt_s1(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_scal);
    tile_regs_release();
    scal.push_back(1);

    scal.wait_front(1);
    z.wait_front(NC);
    onw.wait_front(NC);
    CTS(25);

    out.reserve_back(NC);
    pack_reconfig_data_format(cb_out);
    tile_regs_acquire();
    reconfig_data_format(cb_o, cb_scal);
    mul_tiles_bcast_scalar_init_short(cb_o, cb_scal);
    mul_tiles_bcast_scalar(cb_o, cb_scal, c0 + 0, 0, 0);
    mul_tiles_bcast_scalar(cb_o, cb_scal, c0 + 1, 0, 1);
    copy_in(cb_z, 0, 2);
    copy_tile(cb_z, 1, 3);
    #ifdef GDNQ_SIGMOID_GATE
    sigmoid_tile_init();
    sigmoid_r2(2);
    sigmoid_r2(3);
    #else
    silu_tile_init();
    silu_tile(2);
    silu_tile(3);
    #endif
    mul_binary_tile_init();
    mul_bin_r2(0, 2, 0);
    mul_bin_r2(1, 3, 1);
    copy_in(cb_onw, 0, 2);
    copy_tile(cb_onw, 1, 3);
    mul_binary_tile_init();
    mul_bin_r2(0, 2, 0);
    mul_bin_r2(1, 3, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    pack_tile(1, cb_out);
    tile_regs_release();
    CTS(26);

    out.push_back(NC);
    scal.pop_front(1);
    o.pop_front(4);
    z.pop_front(NC);
    onw.pop_front(NC);
}
