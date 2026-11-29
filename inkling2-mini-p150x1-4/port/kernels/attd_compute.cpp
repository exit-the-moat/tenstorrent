// SPDX-License-Identifier: Apache-2.0
// ink2: decode attention, compute of core (j, g) (rows = all heads; only the NG rows of kv head g are used):
//   s_t = (q @ K_t^T + bias_t @ I) * scale (bias folded into the matmul accumulation, scale on the SFPU; fp32 dst)
//   m = rowmax_t s_t (FPU reduce), exchanged between the J cores of the group (writer): M = max_j m_j, broadcast to all
//   columns (M @ E); a shift only, its precision does not matter.  p_t = exp(s_t - M) (SFPU fp32, packed bf16);
//   l = sum_t p_t @ ones (row sums in every column);  O_d = sum_t p_t @ V_{t,d}.
// COMB = 0: (l, O) go to the writer (to the combiner core). COMB = 1 (core j = 0): with the J-1 gathered partials (all
//   on the common shift M, so no rescaling), D = diag(1 / sum_j l_j) (= I / L), out_d = D @ sum_j O_jd (one matmul
//   chain), packed bf16.
// CBs read by copy_tile are fp32 with UnpackToDestFp32 (mb, l, g, sc, mx); matmul inputs never are (mm, o, go, dj).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#ifdef ATTD_VEXACT
#include "api/compute/eltwise_binary.h"
#endif
#include "api/compute/binary_max_min.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"
#ifdef ATTD_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define AZ(n) { DeviceZoneScopedN(n); }
#else
#define AZ(n)
#endif

constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_b = 3, cb_one = 4, cb_e = 5, cb_sr = 6, cb_mc = 7, cb_mb = 8,
                   cb_p = 9, cb_l = 10, cb_o = 11, cb_g = 12, cb_sc = 13, cb_mx = 14, cb_mm = 15, cb_out = 16,
                   cb_i = 17, cb_go = 18, cb_dj = 19, cb_sel = 20, cb_qg = 21, cb_bg = 22, cb_meta = 24,
                   cb_mt = 26, cb_mbo = 27, cb_al = 28, cb_oa = 29;   // S17 flash blocks

inline void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

inline void pack_n(uint32_t cb, uint32_t n) {
    CircularBuffer c(cb);
    c.reserve_back(n);
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < n; i++) {
        pack_tile(i, cb);
    }
    c.push_back(n);
}

void kernel_main() {
    constexpr uint32_t DT = get_compile_time_arg_val(0);
    constexpr uint32_t COMB_CT = get_compile_time_arg_val(1);   // 2: runtime flag (arg 0), one binary for all cores
    const bool COMB = COMB_CT == 2 ? get_arg_val<uint32_t>(0) != 0 : COMB_CT != 0;
    constexpr uint32_t J = get_compile_time_arg_val(2);
    constexpr uint32_t SCALE = get_compile_time_arg_val(3);
    constexpr uint32_t STAGE = get_compile_time_arg_val(4);   // profiling: stop after stage (9 = full)
    constexpr bool EXA = get_compile_time_arg_val(5) != 0;      // approximate exp
    // CPT = 1: the NG query rows of group g are compacted into rows 0..NG-1 (q_g = Sel_g q, b_g = Sel_g b), so the
    // per-element SFPU work (scale, sub, exp) runs in VectorMode::R with IT iterations per face (rows 0..3) only.
    constexpr uint32_t CPT = get_compile_time_arg_val(6);
    constexpr int IT = get_compile_time_arg_val(7);
    constexpr VectorMode VM = CPT ? VectorMode::R : VectorMode::RC;
    constexpr uint32_t QCB = CPT == 1 ? cb_qg : cb_q, BCB = CPT == 1 ? cb_bg : cb_b;   // CPT 2: inputs already grouped (timing probe)
    constexpr uint32_t EB = 3;                                // score tiles per exp acquire (dst 3 holds m)
    // S17: FB > 0 = a core with more than FB slot tiles runs them in blocks of FB with a running max (flash decode):
    //   mb = max(mbo, rowmax(s_blk) @ E); al = exp(mbo - mb); l = al*l + p@ones; O = al*O + p@V (fp32, SFPU scaling).
    //   At the end the core's max goes through the usual exchange and (l, O) are rescaled by exp(m_j - M), so the
    //   combiner (and cores without blocks) are unchanged. FB = 0 or nst <= FB: the one-block code below, unchanged.
    constexpr uint32_t FB = get_compile_time_arg_val(8);
    compute_kernel_hw_startup(cb_q, cb_k, cb_sr);
    // meta from the reader (S8b chunk skip): nst (0 = idle core), JE = active cores of the group
    AZ("c0");
    CircularBuffer(cb_meta).wait_front(1);
    AZ("cmeta");
    const uint32_t nst = read_tile_value(cb_meta, 0, 0);
    const uint32_t JE = read_tile_value(cb_meta, 0, 1);
#ifdef ATTD_VEXACT
    const uint32_t vx_na = read_tile_value(cb_meta, 0, 4), vx_s0 = read_tile_value(cb_meta, 0, 5), vx_s1 = read_tile_value(cb_meta, 0, 6);
    const uint32_t vxM = get_arg_val<uint32_t>(1);
    auto vx_aff = [&](uint32_t s_) -> int { return (vx_na > 0 && s_ == vx_s0) ? 0 : ((vx_na > 1 && s_ == vx_s1) ? 1 : -1); };
#endif
    CircularBuffer(cb_meta).pop_front(1);
    if (nst == 0) {
        return;
    }
    CircularBuffer q(cb_q), k(cb_k), v(cb_v), b(cb_b), one(cb_one), e(cb_e), ci(cb_i);
    q.wait_front(DT);
    one.wait_front(1);
    e.wait_front(1);
    ci.wait_front(1);
    if (FB && nst > FB) {
        CircularBuffer sr(cb_sr), sc(cb_sc), pp(cb_p), mt(cb_mt), mb(cb_mb), mo(cb_mbo), al(cb_al), cl(cb_l), oa(cb_oa);
        if constexpr (CPT == 1) {
            CircularBuffer sel(cb_sel);
            sel.wait_front(1);
            reconfig_data_format<SrcOrder::Reverse>(cb_sel, cb_q);
            matmul_init(cb_sel, cb_q, 0);
#ifndef ATTD_NOCBATCH
            for (uint32_t d0 = 0; d0 < DT; d0 += 4) {   // 4 tiles per acquire
                const uint32_t nd = DT - d0 < 4 ? DT - d0 : 4;
                tile_regs_acquire();
                for (uint32_t d = 0; d < nd; d++) matmul_tiles(cb_sel, cb_q, 0, d0 + d, d);
                tile_regs_commit();
                tile_regs_wait();
                pack_n(cb_qg, nd);
                tile_regs_release();
            }
#else
            for (uint32_t d = 0; d < DT; d++) {
                tile_regs_acquire();
                matmul_tiles(cb_sel, cb_q, 0, d, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_n(cb_qg, 1);
                tile_regs_release();
            }
#endif
            CircularBuffer(cb_qg).wait_front(DT);
        }
        for (uint32_t s0 = 0; s0 < nst; s0 += FB) {
            const uint32_t nb = nst - s0 < FB ? nst - s0 : FB;
            const bool first = s0 == 0;
            b.wait_front(nb);
            if constexpr (CPT == 1) {
                reconfig_data_format<SrcOrder::Reverse>(cb_sel, cb_b);
                matmul_init(cb_sel, cb_b, 0);
#ifndef ATTD_NOCBATCH
                for (uint32_t s0 = 0; s0 < nb; s0 += 4) {
                    const uint32_t ns_ = nb - s0 < 4 ? nb - s0 : 4;
                    tile_regs_acquire();
                    for (uint32_t s = 0; s < ns_; s++) matmul_tiles(cb_sel, cb_b, 0, s0 + s, s);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_n(cb_bg, ns_);
                    tile_regs_release();
                }
#else
                for (uint32_t s = 0; s < nb; s++) {
                    tile_regs_acquire();
                    matmul_tiles(cb_sel, cb_b, 0, s, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_n(cb_bg, 1);
                    tile_regs_release();
                }
#endif
                CircularBuffer(cb_bg).wait_front(nb);
            }
            // scores of the block
            reconfig_data_format<SrcOrder::Reverse>(QCB, cb_k);
            matmul_init(QCB, cb_k, 1);
            binop_with_scalar_tile_init();
            k.wait_front(nb * DT);
            for (uint32_t s = 0; s < nb; s++) {
                tile_regs_acquire();
                for (uint32_t d = 0; d < DT; d++) {
                    matmul_tiles(QCB, cb_k, d, s * DT + d, 0);
                }
#ifdef ATTD_K8   // ink2 S128: BF8 K: srcA back to the bf16 identity for the bias term (and to K after)
                reconfig_data_format_srca(cb_k, cb_i);
#endif
                matmul_tiles(BCB, cb_i, s, 0, 0);
#ifdef ATTD_K8
                reconfig_data_format_srca(cb_i, cb_k);
#endif
                MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar,
                                     (APPROX, MUL_UNARY, IT, DST_ACCUM_MODE), 0, VM, SCALE));
                tile_regs_commit();
                tile_regs_wait();
                pack_n(cb_sr, 1);
                pack_n(cb_sc, 1);
                tile_regs_release();
            }
            k.pop_front(nb * DT);
            b.pop_front(nb);
            if constexpr (CPT == 1) {
                CircularBuffer(cb_bg).pop_front(nb);
            }
            // block row max (column 0)
            sr.wait_front(nb);
            tile_regs_acquire();
            reconfig_data_format(cb_sr, cb_one);
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sr, cb_one, cb_mt);
            for (uint32_t s = 0; s < nb; s++) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sr, cb_one, s, 0, 0);
            }
            reduce_uninit();
            tile_regs_commit();
            tile_regs_wait();
            pack_n(cb_mt, 1);
            tile_regs_release();
            sr.pop_front(nb);
            // running max, broadcast to all columns: mb = max(m_blk @ E, mbo)
            mt.wait_front(1);
            tile_regs_acquire();
            reconfig_data_format<SrcOrder::Reverse>(cb_mt, cb_e);
            matmul_init(cb_mt, cb_e, 0);
            matmul_tiles(cb_mt, cb_e, 0, 0, 0);
            if (!first) {
                copy_in(cb_mbo, 0, 1);
                binary_max_tile_init();
                binary_max_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_n(cb_mb, 1);
            tile_regs_release();
            mt.pop_front(1);
            mb.wait_front(1);
            if (!first) {   // al = exp(mbo - mb)
                tile_regs_acquire();
                copy_in(cb_mbo, 0, 0);
                copy_in(cb_mb, 0, 1);
                sub_binary_tile_init();
                sub_binary_tile(0, 1, 0);
                exp_tile_init<false>();
                exp_tile<false>(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_n(cb_al, 1);
                tile_regs_release();
                mo.pop_front(1);
                al.wait_front(1);
            }
            // p = exp(s - mb)
            sc.wait_front(nb);
            reconfig_data_format_srca(cb_sc);
            copy_tile_to_dst_init_short(cb_sc);
            sub_binary_tile_init();
            exp_tile_init<EXA>();
            for (uint32_t s = 0; s < nb; s += EB) {
                const uint32_t n = nb - s < EB ? nb - s : EB;
                tile_regs_acquire();
                copy_tile(cb_mb, 0, EB);
                for (uint32_t i = 0; i < n; i++) {
                    copy_tile(cb_sc, s + i, i);
                    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary,
                                           (APPROX, ckernel::BinaryOp::SUB, IT, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
                                           i, EB, i, VM)));
                    exp_tile<EXA, false, InputClamping::ClampToNegative, IT>(i, VM);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_n(cb_p, n);
                tile_regs_release();
            }
            sc.pop_front(nb);
            // l = al * l + p @ ones
            pp.wait_front(nb);
            tile_regs_acquire();
            reconfig_data_format<SrcOrder::Reverse>(cb_p, cb_one);
            matmul_init(cb_p, cb_one, 0);
            for (uint32_t s = 0; s < nb; s++) {
                matmul_tiles(cb_p, cb_one, s, 0, 0);
            }
            if (!first) {
                cl.wait_front(1);
                copy_in(cb_l, 0, 1);
                copy_in(cb_al, 0, 2);
                mul_binary_tile_init();
                mul_binary_tile(1, 2, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                cl.pop_front(1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_n(cb_l, 1);
            tile_regs_release();
            // O_d = al * O_d + p @ V_d (accumulator cb_oa, fp32 copy reads)
            v.wait_front(nb * DT);
            for (uint32_t d = 0; d < DT; d++) {
                tile_regs_acquire();
                reconfig_data_format<SrcOrder::Reverse>(cb_p, cb_v);
                matmul_init(cb_p, cb_v, 0);
                for (uint32_t s = 0; s < nb; s++) {
                    matmul_tiles(cb_p, cb_v, s, s * DT + d, 0);
                }
                if (!first) {
                    oa.wait_front(1);
                    copy_in(cb_oa, 0, 1);
                    copy_in(cb_al, 0, 2);
                    mul_binary_tile_init();
                    mul_binary_tile(1, 2, 1);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                    oa.pop_front(1);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_n(cb_oa, 1);
                tile_regs_release();
            }
            v.pop_front(nb * DT);
            pp.pop_front(nb);
            if (!first) {
                al.pop_front(1);
            }
            // mbo = mb
            tile_regs_acquire();
            copy_in(cb_mb, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_n(cb_mbo, 1);
            tile_regs_release();
            mb.pop_front(1);
            mo.wait_front(1);
        }
        if constexpr (CPT == 1) {
            CircularBuffer(cb_qg).pop_front(DT);
        }
        if (JE > 1) {
            // the local max to the group (any column-0 tile works for the max and the @E below)
            tile_regs_acquire();
            copy_in(cb_mbo, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_n(cb_mc, 1);
            tile_regs_release();
            CircularBuffer mx(cb_mx);
            mx.wait_front(JE);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_mx);
            copy_tile_to_dst_init_short(cb_mx);
            copy_tile(cb_mx, 0, 0);
            binary_max_tile_init();
            for (uint32_t j = 1; j < JE; j++) {
                copy_tile(cb_mx, j, 1);
                binary_max_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_n(cb_mm, 1);
            tile_regs_release();
            mx.pop_front(JE);
            CircularBuffer(cb_mm).wait_front(1);
            tile_regs_acquire();
            reconfig_data_format<SrcOrder::Reverse>(cb_mm, cb_e);
            matmul_init(cb_mm, cb_e, 0);
            matmul_tiles(cb_mm, cb_e, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_n(cb_mb, 1);
            tile_regs_release();
            CircularBuffer(cb_mm).pop_front(1);
            mb.wait_front(1);
            // al = exp(m_j - M): (l, O) onto the group's common shift
            tile_regs_acquire();
            copy_in(cb_mbo, 0, 0);
            copy_in(cb_mb, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            exp_tile_init<false>();
            exp_tile<false>(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_n(cb_al, 1);
            tile_regs_release();
            mb.pop_front(1);
            al.wait_front(1);
            cl.wait_front(1);
            tile_regs_acquire();
            copy_in(cb_l, 0, 0);
            copy_in(cb_al, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            cl.pop_front(1);
            tile_regs_wait();
            pack_n(cb_l, 1);
            tile_regs_release();
        }
        for (uint32_t d = 0; d < DT; d++) {   // O -> cb_o (fp32), scaled when the group has several cores
            oa.wait_front(1);
            tile_regs_acquire();
            copy_in(cb_oa, 0, 0);
            if (JE > 1) {
                copy_in(cb_al, 0, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            oa.pop_front(1);
            tile_regs_wait();
            pack_n(cb_o, 1);
            tile_regs_release();
        }
        if (JE > 1) {
            al.pop_front(1);
        }
        mo.pop_front(1);
    } else {
    b.wait_front(nst);   // K arrives in batches (S8c): waited per slot tile in the score loop
    if constexpr (STAGE == 0) { k.wait_front(nst * DT); return; }
    if constexpr (CPT == 1) {
        CircularBuffer sel(cb_sel);
        sel.wait_front(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_sel, cb_q);
        matmul_init(cb_sel, cb_q, 0);
#ifndef ATTD_NOCBATCH
        for (uint32_t d0 = 0; d0 < DT; d0 += 4) {
            const uint32_t nd = DT - d0 < 4 ? DT - d0 : 4;
            tile_regs_acquire();
            for (uint32_t d = 0; d < nd; d++) matmul_tiles(cb_sel, cb_q, 0, d0 + d, d);
            tile_regs_commit();
            tile_regs_wait();
            pack_n(cb_qg, nd);
            tile_regs_release();
        }
#else
        for (uint32_t d = 0; d < DT; d++) {
            tile_regs_acquire();
            matmul_tiles(cb_sel, cb_q, 0, d, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_n(cb_qg, 1);
            tile_regs_release();
        }
#endif
#ifndef ATTD_NOCBATCH
        for (uint32_t s0 = 0; s0 < nst; s0 += 4) {
            const uint32_t ns_ = nst - s0 < 4 ? nst - s0 : 4;
            tile_regs_acquire();
            for (uint32_t s = 0; s < ns_; s++) matmul_tiles(cb_sel, cb_b, 0, s0 + s, s);
            tile_regs_commit();
            tile_regs_wait();
            pack_n(cb_bg, ns_);
            tile_regs_release();
        }
#else
        for (uint32_t s = 0; s < nst; s++) {
            tile_regs_acquire();
            matmul_tiles(cb_sel, cb_b, 0, s, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_n(cb_bg, 1);
            tile_regs_release();
        }
#endif
        CircularBuffer(cb_qg).wait_front(DT);
        CircularBuffer(cb_bg).wait_front(nst);
    }
    AZ("csc");
    // scores: q K^T + b I, * scale; packed twice (cb_sr for the FPU max, cb_sc for the SFPU exp pass)
    reconfig_data_format<SrcOrder::Reverse>(QCB, cb_k);
    matmul_init(QCB, cb_k, 1);
    binop_with_scalar_tile_init();
    for (uint32_t s = 0; s < nst; s++) {
#ifdef ATTD_KRING
        k.wait_front(DT);   // S57: K ring, one slot tile at the front
        tile_regs_acquire();
        for (uint32_t d = 0; d < DT; d++) {
            matmul_tiles(QCB, cb_k, d, d, 0);
        }
#else
        k.wait_front((s + 1) * DT);
        tile_regs_acquire();
        for (uint32_t d = 0; d < DT; d++) {
            matmul_tiles(QCB, cb_k, d, s * DT + d, 0);
        }
#endif
#ifdef ATTD_K8   // ink2 S128: BF8 K: srcA to the bf16 identity for the bias term, back to K after
        reconfig_data_format_srca(cb_k, cb_i);
#endif
        matmul_tiles(BCB, cb_i, s, 0, 0);   // I is symmetric: the transposed in1 does not matter
#ifdef ATTD_K8
        reconfig_data_format_srca(cb_i, cb_k);
#endif
#ifdef ATTD_VEXACT
        const int va = vx_aff(s);
        if (va >= 0) {   // S59: scores against K_new (block keys at their ring rows), exact 0/1 select per (row, column)
            CircularBuffer(26).wait_front(2 * DT);
            CircularBuffer(27).wait_front(4);
            for (uint32_t d = 0; d < DT; d++) {
                matmul_tiles(QCB, 26, d, va * DT + d, 1);
            }
#ifdef ATTD_K8   // ink2 S131: srcA from BF8 K (and K_new, CB 26 in K's format) to the bf16 identity
            reconfig_data_format_srca(cb_k, cb_i);
#endif
            matmul_tiles(BCB, cb_i, s, 0, 1);
            reconfig_data_format_srca(27);
            copy_tile_to_dst_init_short(27);
            copy_tile(27, 2 * va, 2);
            copy_tile(27, 2 * va + 1, 3);
            mul_binary_tile_init();
            mul_binary_tile(0, 3, 0);
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            binop_with_scalar_tile_init();
        }
#endif
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar,
                             (APPROX, MUL_UNARY, IT, DST_ACCUM_MODE), 0, VM, SCALE));
        tile_regs_commit();
        tile_regs_wait();
        pack_n(cb_sr, 1);
        pack_n(cb_sc, 1);
        tile_regs_release();
#ifdef ATTD_KRING
        k.pop_front(DT);
#endif
#ifdef ATTD_VEXACT
        if (va >= 0) {
            reconfig_data_format<SrcOrder::Reverse>(QCB, cb_k);
            matmul_init(QCB, cb_k, 1);
            binop_with_scalar_tile_init();
        }
#endif
    }
#ifndef ATTD_KRING
    k.pop_front(nst * DT);
#endif
    b.pop_front(nst);
    if constexpr (CPT == 1) {
        CircularBuffer(cb_qg).pop_front(DT);
        CircularBuffer(cb_bg).pop_front(nst);
    }
    if constexpr (STAGE <= 2) { return; }
    AZ("cmax");
    // own row max (column 0) -> cb_mc (the writer sends it to the J cores of the group) -> global M = max_j m_j
    CircularBuffer(cb_sr).wait_front(nst);
    tile_regs_acquire();
    reconfig_data_format(cb_sr, cb_one);
    reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sr, cb_one, cb_mc);
    for (uint32_t s = 0; s < nst; s++) {
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sr, cb_one, s, 0, 0);
    }
    reduce_uninit();
    tile_regs_commit();
    tile_regs_wait();
    pack_n(JE == 1 ? cb_mm : cb_mc, 1);   // S10d: one active core per kv head -> its own max is M (no exchange)
    tile_regs_release();
    CircularBuffer(cb_sr).pop_front(nst);
    if (JE > 1) {
    CircularBuffer mx(cb_mx);
    mx.wait_front(JE);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_mx);
    copy_tile_to_dst_init_short(cb_mx);
    copy_tile(cb_mx, 0, 0);
    binary_max_tile_init();
    for (uint32_t j = 1; j < JE; j++) {
        copy_tile(cb_mx, j, 1);
        binary_max_tile(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_n(cb_mm, 1);
    tile_regs_release();
    mx.pop_front(JE);
    }
    CircularBuffer(cb_mm).wait_front(1);
    tile_regs_acquire();
    reconfig_data_format<SrcOrder::Reverse>(cb_mm, cb_e);
    matmul_init(cb_mm, cb_e, 0);
    matmul_tiles(cb_mm, cb_e, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_n(cb_mb, 1);
    tile_regs_release();
    CircularBuffer(cb_mm).pop_front(1);
    if constexpr (STAGE == 3) { return; }
    AZ("cexp");
    // p = exp(s - M), EB tiles per acquire
    CircularBuffer(cb_mb).wait_front(1);
    CircularBuffer(cb_sc).wait_front(nst);
    reconfig_data_format_srca(cb_sc);
    copy_tile_to_dst_init_short(cb_sc);
    sub_binary_tile_init();
    exp_tile_init<EXA>();
    for (uint32_t s = 0; s < nst; s += EB) {
        const uint32_t n = nst - s < EB ? nst - s : EB;
        tile_regs_acquire();
        copy_tile(cb_mb, 0, EB);
        for (uint32_t i = 0; i < n; i++) {
            copy_tile(cb_sc, s + i, i);
            MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary,
                                   (APPROX, ckernel::BinaryOp::SUB, IT, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
                                   i, EB, i, VM)));
            exp_tile<EXA, false, InputClamping::ClampToNegative, IT>(i, VM);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_n(cb_p, n);
        tile_regs_release();
    }
    CircularBuffer(cb_sc).pop_front(nst);
    CircularBuffer(cb_mb).pop_front(1);
#ifdef ATTD_VEXACT
    if (vx_na > 0) {   // S59: p of the affected tiles split per query row (exact: x * 1 / x * 0)
        CircularBuffer(cb_p).wait_front(nst);
        CircularBuffer(28).wait_front(vxM);
        reconfig_data_format(cb_p, 28);
        mul_tiles_init(cb_p, 28);
        for (uint32_t a = 0; a < vx_na; a++) {
            const uint32_t sa = a == 0 ? vx_s0 : vx_s1;
            for (uint32_t mq = 0; mq < vxM; mq++) {
                tile_regs_acquire();
                mul_tiles(cb_p, 28, sa, mq, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_n(29, 1);
                tile_regs_release();
            }
        }
        CircularBuffer(29).wait_front(vx_na * vxM);
    }
#endif
    if constexpr (STAGE == 4) { return; }
    AZ("clo");
    // l and O
    CircularBuffer(cb_p).wait_front(nst);
    tile_regs_acquire();
    reconfig_data_format<SrcOrder::Reverse>(cb_p, cb_one);
    matmul_init(cb_p, cb_one, 0);
    for (uint32_t s = 0; s < nst; s++) {
        matmul_tiles(cb_p, cb_one, s, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_n(cb_l, 1);
    tile_regs_release();
    v.wait_front(nst * DT);
    reconfig_data_format<SrcOrder::Reverse>(cb_p, cb_v);
    matmul_init(cb_p, cb_v, 0);
    for (uint32_t d = 0; d < DT; d++) {
        tile_regs_acquire();
        for (uint32_t s = 0; s < nst; s++) {
#ifdef ATTD_VEXACT
            const int va = vx_aff(s);
            if (va >= 0) {   // S59: per query m its own V tile (block rows m' <= m new), its p rows only
                for (uint32_t mq = 0; mq < vxM; mq++) {
                    CircularBuffer(30).wait_front(1);
                    matmul_tiles(29, 30, va * vxM + mq, 0, 0);
                    CircularBuffer(30).pop_front(1);
                }
                continue;
            }
#endif
            matmul_tiles(cb_p, cb_v, s, s * DT + d, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_n(cb_o, 1);
        tile_regs_release();
    }
    v.pop_front(nst * DT);
    CircularBuffer(cb_p).pop_front(nst);
#ifdef ATTD_VEXACT
    if (vx_na > 0) {
        CircularBuffer(29).pop_front(vx_na * vxM);
        CircularBuffer(28).pop_front(vxM);
    }
    CircularBuffer(26).wait_front(2 * DT);
    CircularBuffer(27).wait_front(4);
    CircularBuffer(26).pop_front(2 * DT);
    CircularBuffer(27).pop_front(4);
#endif
    if constexpr (STAGE == 5) { return; }
    }   // S17: end of the one-block path
    AZ("cend");
    if (COMB) {
        // own partial: cb_l, cb_o; gathered j >= 1: cb_g (l) at j-1, cb_go (O_0..DT-1) at DT(j-1). All on scale M.
        CircularBuffer(cb_l).wait_front(1);
        CircularBuffer(cb_o).wait_front(DT);
        CircularBuffer g(cb_g), go(cb_go);
        if (JE > 1) {
            g.wait_front(JE - 1);
            go.wait_front((JE - 1) * DT);
        }
        // D = I / sum_j l_j
        tile_regs_acquire();
        copy_in(cb_l, 0, 0);
        add_binary_tile_init();
        for (uint32_t j = 1; j < JE; j++) {
            copy_tile(cb_g, j - 1, 1);
            add_binary_tile(0, 1, 0);
        }
        recip_tile_init();
        recip_tile(0);
        copy_in(cb_i, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_n(cb_dj, 1);
        tile_regs_release();
        CircularBuffer(cb_dj).wait_front(1);
        // out_d = D @ sum_j O_jd
        reconfig_data_format<SrcOrder::Reverse>(cb_dj, cb_o);
        matmul_init(cb_dj, cb_o, 0);
        for (uint32_t d = 0; d < DT; d++) {
            tile_regs_acquire();
            matmul_tiles(cb_dj, cb_o, 0, d, 0);
            for (uint32_t j = 1; j < JE; j++) {
                matmul_tiles(cb_dj, cb_go, 0, (j - 1) * DT + d, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_n(cb_out, 1);
            tile_regs_release();
        }
        CircularBuffer(cb_dj).pop_front(1);
        if (JE > 1) {
            g.pop_front(JE - 1);
            go.pop_front((JE - 1) * DT);
        }
        CircularBuffer(cb_l).pop_front(1);
        CircularBuffer(cb_o).pop_front(DT);
    }
}
