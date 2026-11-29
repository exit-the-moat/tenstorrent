// SPDX-License-Identifier: Apache-2.0
// ink2: attention-residual read with the source rms inside (ARes4), compute of core k:
//   P = sum_t A_t A_t^T (rows 0..K-1 x cols 8+i: q_j . x_i; diagonal (8+i, 8+i): sum x_i^2), partial over this core's
//   columns -> writer exchanges P between the NC cores -> G = sum of the NC partials.
//   R = rsqrt(diag(G) / H + eps) broadcast to every row (ones @ (G * Dm));  S = G * R + mask;  E = exp(S);
//   C = E / (E @ ones) * rowmask * R  (= softmax weight w_ji times rinv_i);  out_t = C @ A_t (fp32).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/copy_dest_values.h"
#include "api/dataflow/circular_buffer.h"
#include "tools/profiler/kernel_profiler.hpp"
#ifdef A4_ZONES
#define ZN(n) DeviceZoneScopedN(n)
#else
#define ZN(n)
#endif

constexpr uint32_t cb_a = 1, cb_m = 3, cb_r = 4, cb_one = 5, cb_p = 6, cb_g = 7, cb_e = 8, cb_v = 9, cb_z = 10, cb_c = 11,
                   cb_zi = 18, cb_dm = 13, cb_rv = 14, cb_ec = 15, cb_out = 16, cb_pm = 17, cb_c2 = 19;


#ifdef A4_RC
constexpr VectorMode VM = VectorMode::RC;
#else
constexpr VectorMode VM = VectorMode::None;   // face 0 only (one SFPU pass, no face loop): G, R, E, C live in face 0
#endif
inline void vmul(uint32_t a, uint32_t b, uint32_t o) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul,
                           (APPROX, ckernel::BinaryOp::MUL, 8, DST_ACCUM_MODE), a, b, o, VM)));
}
inline void vadd(uint32_t a, uint32_t b, uint32_t o) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary,
                           (APPROX, ckernel::BinaryOp::ADD, 8, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default), a, b, o, VM)));
}
inline void vexp(uint32_t i) { exp_tile<false, false, InputClamping::ClampToNegative, 8>(i, VM); }
inline void vrsqrt(uint32_t i) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, 8, DST_ACCUM_MODE, false), i, VM));
}
inline void vrecip(uint32_t i) { recip_tile(i, VM); }
inline void vsmul(uint32_t i, uint32_t prm) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar, (APPROX, MUL_UNARY, 8, DST_ACCUM_MODE), i, VM, prm));
}
inline void vsadd(uint32_t i, uint32_t prm) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar, (APPROX, ADD_UNARY, 8, DST_ACCUM_MODE), i, VM, prm));
}

inline void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

inline void pack_to(uint32_t cb, uint32_t dst = 0) {
    CircularBuffer c(cb);
    c.reserve_back(1);
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    c.push_back(1);
}

void kernel_main() {
    constexpr uint32_t PER = get_compile_time_arg_val(0);
    constexpr uint32_t NC = get_compile_time_arg_val(1);
    constexpr uint32_t INVH = get_compile_time_arg_val(2);   // fp32 bits of 1 / H
    constexpr uint32_t EPSB = get_compile_time_arg_val(3);    // fp32 bits of eps
    constexpr uint32_t HAS32 = get_compile_time_arg_val(4);   // fp32 sources in A32 (cb 20)
    constexpr uint32_t NORM = get_compile_time_arg_val(5);    // weighted RMSNorm of the output rows, bf16 out
    constexpr uint32_t SPLITK = get_compile_time_arg_val(6);  // > 0: one output per query row (row j -> row 0)
    // S22 UNI (with HAS32): A16 and A32 have disjoint non-zero rows, so Af = A16 + A32 (FPU add, fp32 cb 27) gives
    // G = Af Af^T in one matmul set and out = C @ Af in one set (the fp32 operands are TF32 in the matmul either way)
    constexpr uint32_t UNI = get_compile_time_arg_val(7) && HAS32;
    constexpr uint32_t CB_AF = 27;
    compute_kernel_hw_startup(cb_a, cb_a, cb_p);
    CircularBuffer a(cb_a), m(cb_m), r(cb_r), one(cb_one), g(cb_g), dm(cb_dm);
    a.wait_front(PER);
    {ZN("C1part");
    // partial Gram / scores
    if constexpr (UNI) {
        CircularBuffer(20).wait_front(PER);
        reconfig_data_format(cb_a, 20);
        add_tiles_init(cb_a, 20);
        for (uint32_t t0 = 0; t0 < PER; t0 += 4) {
            const uint32_t nb = PER - t0 < 4 ? PER - t0 : 4;
            CircularBuffer(CB_AF).reserve_back(nb);
            tile_regs_acquire();
            for (uint32_t i = 0; i < nb; i++) {
                add_tiles(cb_a, 20, t0 + i, t0 + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(CB_AF);
            for (uint32_t i = 0; i < nb; i++) {
                pack_tile(i, CB_AF);
            }
            tile_regs_release();
            CircularBuffer(CB_AF).push_back(nb);
        }
        CircularBuffer(CB_AF).wait_front(PER);
        reconfig_data_format<SrcOrder::Reverse>(CB_AF, CB_AF);
        matmul_init(CB_AF, CB_AF, 1);
        tile_regs_acquire();
        for (uint32_t t = 0; t < PER; t++) {
            matmul_tiles(CB_AF, CB_AF, t, t, 0);
        }
    } else {
    reconfig_data_format<SrcOrder::Reverse>(cb_a, cb_a);
    matmul_init(cb_a, cb_a, 1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < PER; t++) {
        matmul_tiles(cb_a, cb_a, t, t, 0);
    }
    if constexpr (HAS32) {   // + A16 A32^T (q . fp32 sources) + A32 A32^T (fp32 squared norms): disjoint entries
        CircularBuffer(20).wait_front(PER);
        reconfig_data_format<SrcOrder::Reverse>(cb_a, 20);
        matmul_init(cb_a, 20, 1);
        for (uint32_t t = 0; t < PER; t++) {
            matmul_tiles(cb_a, 20, t, t, 0);
        }
        reconfig_data_format<SrcOrder::Reverse>(20, 20);
        matmul_init(20, 20, 1);
        for (uint32_t t = 0; t < PER; t++) {
            matmul_tiles(20, 20, t, t, 0);
        }
        if constexpr (NORM) {   // + A32 A16^T: the full (symmetric) source Gram matrix for the output norms
            reconfig_data_format<SrcOrder::Reverse>(20, cb_a);
            matmul_init(20, cb_a, 1);
            for (uint32_t t = 0; t < PER; t++) {
                matmul_tiles(20, cb_a, t, t, 0);
            }
        }
    }
    }   // S22: end of the two-set path
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_p);
    tile_regs_release();
    }
    {ZN("C2gsum");
    // G = sum of the gathered partials (fp32, SFPU adds: exact order-independent up to fp32 rounding)
    g.wait_front(NC);
    dm.wait_front(1);
    tile_regs_acquire();
    copy_in(cb_g, 0, 0);
    add_binary_tile_init();
    for (uint32_t j = 1; j < NC; j++) {
        copy_tile(cb_g, j, 1);
        vadd(0, 1, 0);
    }
    copy_tile(cb_dm, 0, 1);
    mul_binary_tile_init();
    vmul(0, 1, 1);                 // dst1 = G * Dm (diagonal entries only)
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_e, 0);                         // cb_e: G (copy-read)
    if constexpr (NORM) {
        pack_to(22, 0);                       // cb 22: G (matmul input)
    }
    pack_to(cb_v, 1);                         // cb_v: G * Dm
    tile_regs_release();
    g.pop_front(NC);
    }
    {ZN("A4rexp");
    // R = rsqrt(ones @ (G * Dm) / H + eps) (dst0), E = exp(G * R + mask) (dst1), one acquire
    one.wait_front(1);
    CircularBuffer(cb_v).wait_front(1);
    CircularBuffer(cb_e).wait_front(1);
    m.wait_front(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_one, cb_v);
    matmul_init(cb_one, cb_v, 0);
    tile_regs_acquire();
    matmul_tiles(cb_one, cb_v, 0, 0, 0);
    binop_with_scalar_tile_init();
    vsmul(0, INVH);
    vsadd(0, EPSB);
    rsqrt_tile_init();
    vrsqrt(0);
    copy_in(cb_e, 0, 1);
    mul_binary_tile_init();
    vmul(1, 0, 1);
    copy_tile(cb_m, 0, 2);
    add_binary_tile_init();
    vadd(1, 2, 1);
    exp_tile_init<false>();
    vexp(1);
#ifdef A4_ZRED
    // S33: Z = rowsum(E) in DST (even columns = source columns), Zinv, C' = E * Zinv * rowmask * R: no A4zcoef stage
    constexpr uint32_t TINYB = 0x0DA24260;   // 1e-30f: keeps the masked (E = 0) columns finite, exact for real Z
    r.wait_front(1);
    copy_dest_values_init();
    copy_dest_values<DataFormat::Float32>(1, 2);
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(2);
    binop_with_scalar_tile_init();
    vsadd(2, TINYB);
    recip_tile_init();
    vrecip(2);
    mul_binary_tile_init();
    vmul(1, 2, 1);
    copy_in(cb_r, 0, 2);
    mul_binary_tile_init();
    vmul(1, 2, 1);
    vmul(1, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_c2, 1);                        // C' (rows 2j+1)
    tile_regs_release();
#else
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_rv, 0);                        // R (copy-read)
    pack_to(cb_z, 1);                         // E (matmul input)
    pack_to(cb_ec, 1);                        // E (copy-read, exact)
    tile_regs_release();
#endif
    CircularBuffer(cb_v).pop_front(1);
    CircularBuffer(cb_e).pop_front(1);
    m.pop_front(1);
    }
#ifdef A4_ZRED
    if constexpr (!NORM) {
        one.pop_front(1);   // the norm needs the ones tile once more
    }
#else
    {ZN("A4zcoef");
    // Zinv = 1 / (E @ ones) (dst0);  C' = E * Zinv * rowmask * R (dst1), one acquire
    CircularBuffer(cb_z).wait_front(1);
    CircularBuffer(cb_ec).wait_front(1);
    CircularBuffer(cb_rv).wait_front(1);
    r.wait_front(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_z, cb_one);
    matmul_init(cb_z, cb_one, 0);
    tile_regs_acquire();
    matmul_tiles(cb_z, cb_one, 0, 0, 0);
    recip_tile_init();
    vrecip(0);
    copy_in(cb_ec, 0, 1);
    mul_binary_tile_init();
    vmul(1, 0, 1);
    copy_tile(cb_r, 0, 2);
    vmul(1, 2, 1);
    copy_tile(cb_rv, 0, 2);
    vmul(1, 2, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_c2, 1);                        // C' (rows 2j+1)
    tile_regs_release();
    if constexpr (!NORM) {
        one.pop_front(1);   // the norm needs the ones tile once more
    }
    CircularBuffer(cb_z).pop_front(1);
    }
#endif
    {ZN("C6coef");
    // C = Pm @ C': row j <- row 2j+1 (Pm exact 0 / 1 bf16)
    CircularBuffer(cb_pm).wait_front(1);
    CircularBuffer(cb_c2).wait_front(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_pm, cb_c2);
    matmul_init(cb_pm, cb_c2, 0);
    tile_regs_acquire();
    matmul_tiles(cb_pm, cb_c2, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_c, 0);
    tile_regs_release();
    CircularBuffer(cb_c2).pop_front(1);
    CircularBuffer(cb_pm).pop_front(1);
    if constexpr (NORM) {
        // ss_j = sum_c (C G)[j, c] C[j, c] = |out_j|^2;  C <- C * rsqrt(ss_j / H + eps)  (row broadcast)
        CircularBuffer(cb_c).wait_front(1);
        CircularBuffer(22).wait_front(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_c, 22);
        matmul_init(cb_c, 22, 0);
        tile_regs_acquire();
        matmul_tiles(cb_c, 22, 0, 0, 0);
        copy_in(cb_c, 0, 1);
        mul_binary_tile_init();
        vmul(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(23, 0);
        tile_regs_release();
        CircularBuffer(22).pop_front(1);
        CircularBuffer(23).wait_front(1);
        CircularBuffer(cb_one).wait_front(1);
        reconfig_data_format<SrcOrder::Reverse>(23, cb_one);
        matmul_init(23, cb_one, 0);
        tile_regs_acquire();
        matmul_tiles(23, cb_one, 0, 0, 0);
        binop_with_scalar_tile_init();
        vsmul(0, INVH);
        vsadd(0, EPSB);
        rsqrt_tile_init();
        vrsqrt(0);
        copy_in(cb_c, 0, 1);
        mul_binary_tile_init();
        vmul(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(24, 0);                       // cb 24: C_n
        tile_regs_release();
        CircularBuffer(23).pop_front(1);
        CircularBuffer(cb_c).pop_front(1);
        CircularBuffer(cb_one).pop_front(1);
    }
#ifndef A4_ZRED
    CircularBuffer(cb_ec).pop_front(1);
    CircularBuffer(cb_rv).pop_front(1);
#endif
    r.pop_front(1);
    dm.pop_front(1);
    }
    {ZN("C7out");
    // out_t = C @ A_t
    constexpr uint32_t CC = NORM ? 24 : cb_c;
    constexpr uint32_t NJ = SPLITK ? SPLITK : 1;
    constexpr uint32_t IN0 = SPLITK ? 26 : CC;
    CircularBuffer c(CC), out(cb_out);
    c.wait_front(1);
    if constexpr (SPLITK) {   // C_j = Sel_j @ C: row j -> row 0
        CircularBuffer(25).wait_front(4);
        reconfig_data_format<SrcOrder::Reverse>(25, CC);
        matmul_init(25, CC, 0);
        for (uint32_t j = 0; j < SPLITK; j++) {
            tile_regs_acquire();
            matmul_tiles(25, CC, j, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(26, 0);
            tile_regs_release();
        }
        CircularBuffer(26).wait_front(SPLITK);
    }
    if constexpr (NORM) {
        CircularBuffer(21).wait_front(NJ * PER);
    }
    // batches of up to 4 output tiles per acquire (fp32 dst half): the A16 (+ A32) matmuls, then (norm) * W tile on the FPU
    // with the dst tile as SrcA (dest reuse), one pack burst; output tiles j-major (split: one output per j)
    constexpr uint32_t BT = 4;
    for (uint32_t j = 0; j < NJ; j++) {
        const uint32_t ti = SPLITK ? j : 0;
        for (uint32_t t0 = 0; t0 < PER; t0 += BT) {
            const uint32_t nb = PER - t0 < BT ? PER - t0 : BT;
            out.reserve_back(nb);
            tile_regs_acquire();
            constexpr uint32_t AO = UNI ? CB_AF : cb_a;
            reconfig_data_format<SrcOrder::Reverse>(IN0, AO);
            matmul_init(IN0, AO, 0);
            for (uint32_t i = 0; i < nb; i++) {
                matmul_tiles(IN0, AO, ti, t0 + i, i);
            }
            if constexpr (HAS32 && !UNI) {
                reconfig_data_format<SrcOrder::Reverse>(IN0, 20);
                matmul_init(IN0, 20, 0);
                for (uint32_t i = 0; i < nb; i++) {
                    matmul_tiles(IN0, 20, ti, t0 + i, i);
                }
            }
            if constexpr (NORM) {   // * W tile (j, t): w_j at row 0 (split) / row j = 0 (k = 1)
                reconfig_data_format_srcb(21);
                mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(21);
                for (uint32_t i = 0; i < nb; i++) {
                    mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(21, j * PER + t0 + i, i);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_out);
            for (uint32_t i = 0; i < nb; i++) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
            out.push_back(nb);
        }
    }
    if constexpr (SPLITK) {
        CircularBuffer(26).pop_front(SPLITK);
        CircularBuffer(25).pop_front(4);
    }
    c.pop_front(1);
    a.pop_front(PER);
    if constexpr (NORM) {
        CircularBuffer(21).pop_front(NJ * PER);
    }
    if constexpr (HAS32) {
        CircularBuffer(20).pop_front(PER);
    }
    if constexpr (UNI) {
        CircularBuffer(CB_AF).pop_front(PER);
    }
    }
}
