// SPDX-License-Identifier: Apache-2.0
// ink2 S137 FPA (flash prefill attention), compute. Per job (query tile, kv group; NG heads) and block of <= KB key
// tiles (the reader's list, masked tiles never come), per head (the state tiles of the NG heads rotate in their CBs):
//   s = (q K^T + bias') * scale, bias' = sum_{c<16} diag(r_c / scale) T[dv][c] + I T[dv][16] (COMP), I sink' (SINK),
//   + I pm' (the partial chunk tile); all in the matmul accumulation (in1 tiles stored transposed: one transpose init)
//   then AttD's flash block (S17): block row max, mb = max(m_blk @ E, m), al = exp(m - mb), p = exp(s - mb),
//   l = al l + p @ ones, O_d = al O_d + p @ V_d. Last: out_d = O_d / l (SFPU), bf16.
// fp32 CBs read by copy_tile use UnpackToDestFp32 (sc, mt? no: mt is a matmul input; mb, mbo, al, l, oa).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

#ifdef FPA_EXA   // S143 probe: approximate exp for p (opt-in, numerics change)
constexpr bool FPA_EXA_B = true;
#else
constexpr bool FPA_EXA_B = false;
#endif
constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_tab = 3, cb_dg = 4, cb_sk = 5, cb_pm = 6, cb_meta = 7, cb_one = 8,
                   cb_e = 9, cb_out = 16, cb_sr = 17, cb_sc = 18, cb_p = 19, cb_mt = 20, cb_mb = 21, cb_mbo = 22,
                   cb_al = 23, cb_l = 24, cb_oa = 25;

inline void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

inline void pack_n(uint32_t cb, uint32_t n) {
    CircularBuffer c(cb);
    c.reserve_back(n);
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < n; i++) pack_tile(i, cb);
    c.push_back(n);
}

void kernel_main() {
    constexpr uint32_t NG = get_compile_time_arg_val(0);
    constexpr uint32_t DT = get_compile_time_arg_val(1);
    constexpr uint32_t KB = get_compile_time_arg_val(2);
    constexpr uint32_t SCALE = get_compile_time_arg_val(3);
    constexpr uint32_t NDV = get_compile_time_arg_val(4);
    constexpr uint32_t NSPL = get_compile_time_arg_val(5);   // S143: > 1 = write the partials (O fp32, l, m), no O / l
    constexpr int IT = 8;
    constexpr VectorMode VM = VectorMode::RC;
    constexpr uint32_t EB = 3;
    const uint32_t nj = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_q, cb_k, cb_sr);
    CircularBuffer cq(cb_q), ck(cb_k), cv(cb_v), cd(cb_dg), cs(cb_sk), cm(cb_pm), cme(cb_meta), sr(cb_sr), sc(cb_sc), pp(cb_p),
        mt(cb_mt), mb(cb_mb), mo(cb_mbo), al(cb_al), cl(cb_l), oa(cb_oa);
    CircularBuffer(cb_one).wait_front(1);
    CircularBuffer(cb_e).wait_front(1);
    for (uint32_t j = 0; j < nj; j++) {
#ifdef FPA_REINIT
        if (j > 0) compute_kernel_hw_startup(cb_q, cb_k, cb_sr);
#endif
        cme.wait_front(1);
        const uint32_t nk = read_tile_value(cb_meta, 0, 0);
        cq.wait_front(NG * DT);
        cd.wait_front(NG * 17);
        cs.wait_front(NG);
        bool haspm = false;
        for (uint32_t b = 0; b < nk; b += KB) {
            const uint32_t nb = nk - b < KB ? nk - b : KB;
            const bool first = b == 0;
            ck.wait_front(KB * DT);
            CircularBuffer(cb_tab).wait_front(KB * 17);
            bool blkpm = false;
            for (uint32_t s = 0; s < nb; s++)
                if (read_tile_value(cb_meta, 0, 1 + b + s) & 4) blkpm = true;
            if (blkpm) {
                cm.wait_front(1);
                haspm = true;
            }
            for (uint32_t hh = 0; hh < NG; hh++) {
                // scores
                reconfig_data_format<SrcOrder::Reverse>(cb_q, cb_k);
                matmul_init(cb_q, cb_k, 1);
                binop_with_scalar_tile_init();
                for (uint32_t s = 0; s < nb; s++) {
                    const uint32_t e = read_tile_value(cb_meta, 0, 1 + b + s), kd = e & 3, dv = (e >> 8) & 0xFFF;
                    tile_regs_acquire();
                    for (uint32_t d = 0; d < DT; d++) matmul_tiles(cb_q, cb_k, hh * DT + d, s * DT + d, 0);
                    if (kd == 0) {   // COMP: the Toeplitz bias
                        reconfig_data_format_srca(cb_k, cb_tab);
                        const uint32_t nc = (dv == 0 || dv == NDV - 1) ? 17 : 16;   // S139: zero mask tile skipped
                        for (uint32_t c = 0; c < nc; c++) matmul_tiles(cb_dg, cb_tab, hh * 17 + c, s * 17 + c, 0);
                        reconfig_data_format_srca(cb_tab, cb_k);
                    } else if (kd == 2) {   // SINK
                        reconfig_data_format_srca(cb_k, cb_sk);
                        matmul_tiles(cb_dg, cb_sk, hh * 17 + 16, hh, 0);
                        reconfig_data_format_srca(cb_sk, cb_k);
                    }
                    if (e & 4) {   // the partial chunk tile
                        reconfig_data_format_srca(cb_k, cb_pm);
                        matmul_tiles(cb_dg, cb_pm, hh * 17 + 16, 0, 0);
                        reconfig_data_format_srca(cb_pm, cb_k);
                    }
                    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar,
                                         (APPROX, MUL_UNARY, IT, DST_ACCUM_MODE), 0, VM, SCALE));
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_n(cb_sr, 1);
                    pack_n(cb_sc, 1);
                    tile_regs_release();
                }
                if (nb < KB) {   // keep every block KB tiles: indexed tiles never straddle the ring end
                    sr.reserve_back(KB - nb);
                    sr.push_back(KB - nb);
                    sc.reserve_back(KB - nb);
                    sc.push_back(KB - nb);
                }
                // block row max (column 0)
                sr.wait_front(KB);
                tile_regs_acquire();
                reconfig_data_format(cb_sr, cb_one);
                reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sr, cb_one, cb_mt);
                for (uint32_t s = 0; s < nb; s++) reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_sr, cb_one, s, 0, 0);
                reduce_uninit();
                tile_regs_commit();
                tile_regs_wait();
                pack_n(cb_mt, 1);
                tile_regs_release();
                sr.pop_front(KB);
                // mb = max(m_blk @ E, m)
                mt.wait_front(1);
                tile_regs_acquire();
                reconfig_data_format<SrcOrder::Reverse>(cb_mt, cb_e);
                matmul_init(cb_mt, cb_e, 0);
                matmul_tiles(cb_mt, cb_e, 0, 0, 0);
                if (!first) {
                    mo.wait_front(1);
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
                if (!first) {   // al = exp(m - mb)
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
                sc.wait_front(KB);
                reconfig_data_format_srca(cb_sc);
                copy_tile_to_dst_init_short(cb_sc);
                sub_binary_tile_init();
                exp_tile_init<FPA_EXA_B>();
                for (uint32_t s = 0; s < nb; s += EB) {
                    const uint32_t m_ = nb - s < EB ? nb - s : EB;
                    tile_regs_acquire();
                    copy_tile(cb_mb, 0, EB);
                    for (uint32_t i = 0; i < m_; i++) {
                        copy_tile(cb_sc, s + i, i);
                        MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary,
                                               (APPROX, ckernel::BinaryOp::SUB, IT, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
                                               i, EB, i, VM)));
                        exp_tile<FPA_EXA_B, false, InputClamping::ClampToNegative, IT>(i, VM);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < m_; i++) {   // one tile per reserve: no pack straddles the ring end
                        pp.reserve_back(1);
                        pack_reconfig_data_format(cb_p);
                        pack_tile(i, cb_p);
                        pp.push_back(1);
                    }
                    tile_regs_release();
                }
                sc.pop_front(KB);
                if (nb < KB) {
                    pp.reserve_back(KB - nb);
                    pp.push_back(KB - nb);
                }
                // l = al l + p @ ones
                pp.wait_front(KB);
                tile_regs_acquire();
                reconfig_data_format<SrcOrder::Reverse>(cb_p, cb_one);
                matmul_init(cb_p, cb_one, 0);
                for (uint32_t s = 0; s < nb; s++) matmul_tiles(cb_p, cb_one, s, 0, 0);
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
                // O_d = al O_d + p @ V_d
                cv.wait_front(KB * DT);
                for (uint32_t d = 0; d < DT; d++) {
                    tile_regs_acquire();
                    reconfig_data_format<SrcOrder::Reverse>(cb_p, cb_v);
                    matmul_init(cb_p, cb_v, 0);
                    for (uint32_t s = 0; s < nb; s++) matmul_tiles(cb_p, cb_v, s, s * DT + d, 0);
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
                pp.pop_front(KB);
                if (!first) al.pop_front(1);
                // m = mb
                tile_regs_acquire();
                copy_in(cb_mb, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_n(cb_mbo, 1);
                tile_regs_release();
                mb.pop_front(1);
            }
            ck.pop_front(KB * DT);
            CircularBuffer(cb_tab).pop_front(KB * 17);
            cv.pop_front(KB * DT);
        }
        if constexpr (NSPL > 1) {   // S143: the partial state per head: DT O tiles, l, m (fp32; the combine merges the parts)
            for (uint32_t hh = 0; hh < NG; hh++) {
                for (uint32_t d = 0; d < DT; d++) {
                    oa.wait_front(1);
                    tile_regs_acquire();
                    copy_in(cb_oa, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_n(cb_out, 1);
                    tile_regs_release();
                    oa.pop_front(1);
                }
                for (uint32_t c_ = 0; c_ < 2; c_++) {
                    const uint32_t cbx = c_ == 0 ? cb_l : cb_mbo;
                    CircularBuffer(cbx).wait_front(1);
                    tile_regs_acquire();
                    copy_in(cbx, 0, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_n(cb_out, 1);
                    tile_regs_release();
                    CircularBuffer(cbx).pop_front(1);
                }
            }
        }
        // out_d = O_d / l per head
        for (uint32_t hh = 0; hh < (NSPL > 1 ? 0 : NG); hh++) {
            cl.wait_front(1);
            for (uint32_t d = 0; d < DT; d++) {
                oa.wait_front(1);
                tile_regs_acquire();
                copy_in(cb_l, 0, 1);
                recip_tile_init();
                recip_tile(1);
                copy_in(cb_oa, 0, 0);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_n(cb_out, 1);
                tile_regs_release();
                oa.pop_front(1);
            }
            cl.pop_front(1);
            mo.wait_front(1);
            mo.pop_front(1);
        }
        if (haspm) cm.pop_front(1);
        cq.pop_front(NG * DT);
        cd.pop_front(NG * 17);
        cs.pop_front(NG);
        cme.pop_front(1);
    }
}
