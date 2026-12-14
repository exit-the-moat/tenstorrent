// SPDX-License-Identifier: Apache-2.0
// bsfp4 ARES-PF program A compute: per row tile, the NS score tiles S_s = sum_j R_s[rt, j] @ qm[j] (HiFi4, fp32 DEST),
// softmax over s per (row, k) (max, exp, sum, reciprocal on the SFPU, fp32), then per s and k the diagonal weight tile
// D = (W_s @ E_k) * I (E_k: row k = 1 broadcasts W_s[:, k] to every column; * I keeps the diagonal). Matmul operands
// are tf32, so W and D go through it as hi + lo pairs (tf32_split): ~2^-21 relative, near the eager fp32 ops.
// cb_sc / cb_mx / cb_ex / cb_rz / cb_i (fp32 identity) unpack straight to DEST in fp32 (exact copies); cb_w feeds the matmul (tf32 weights).
// Compile args: KT, NS, NK. Runtime args: nrt.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {
inline void tf32_split() {   // tile 0 = x -> tile 0 = hi (x with the low 13 mantissa bits cleared: exact in tf32), tile 1 = x - hi
#pragma GCC unroll 8
    for (int i = 0; i < 32; i++) {
        sfpi::vFloat x = sfpi::dst_reg[i];
        sfpi::vUInt xb = sfpi::as<sfpi::vUInt>(x);
        xb = xb & 0xFFFFE000;
        sfpi::vFloat hi = sfpi::as<sfpi::vFloat>(xb);
        sfpi::dst_reg[i] = hi;
        sfpi::dst_reg[32 + i] = x - hi;
    }
}
}  // namespace ckernel::sfpu
#endif

constexpr uint32_t cb_r = 0, cb_q = 1, cb_e = 2, cb_i = 3, cb_d = 16, cb_sc = 24, cb_mx = 25, cb_ex = 26, cb_rz = 27,
                   cb_w = 28;

inline void pack1(uint32_t cb) {
    CircularBuffer c(cb);
    tile_regs_commit();
    tile_regs_wait();
    c.reserve_back(1);
    pack_reconfig_data_format(cb);
    pack_tile(0, cb);
    c.push_back(1);
    tile_regs_release();
}

inline void pack2(uint32_t cb) {
    CircularBuffer c(cb);
    tile_regs_commit();
    tile_regs_wait();
    c.reserve_back(2);
    pack_reconfig_data_format(cb);
    pack_tile(0, cb);
    pack_tile(1, cb);
    c.push_back(2);
    tile_regs_release();
}

inline void split01() { MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::tf32_split, 0, VectorMode::RC_custom))); }

inline void cp(uint32_t cb, uint32_t i, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_init(cb);
    copy_tile(cb, i, dst);
}

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NS = get_compile_time_arg_val(1);
    constexpr uint32_t NK = get_compile_time_arg_val(2);
    const uint32_t nrt = get_arg_val<uint32_t>(0);
    CircularBuffer cr(cb_r), cq(cb_q), ce(cb_e), ci(cb_i), csc(cb_sc), cmx(cb_mx), cex(cb_ex), crz(cb_rz), cw(cb_w);
    compute_kernel_hw_startup(cb_r, cb_q, cb_sc);
    if (nrt == 0) return;
    cq.wait_front(KT);
    ce.wait_front(NK);
    ci.wait_front(1);
    for (uint32_t t = 0; t < nrt; t++) {
        for (uint32_t s = 0; s < NS; s++) {   // scores
            tile_regs_acquire();
            reconfig_data_format(cb_q, cb_r);   // srcA <- in1, srcB <- in0
            matmul_init(cb_r, cb_q);
            for (uint32_t j = 0; j < KT; j += 2) {
                cr.wait_front(2);
                matmul_tiles(cb_r, cb_q, 0, j, 0);
                matmul_tiles(cb_r, cb_q, 1, j + 1, 0);
                cr.pop_front(2);
            }
            pack1(cb_sc);
        }
        csc.wait_front(NS);
        tile_regs_acquire();   // max over s
        cp(cb_sc, 0, 0);
        for (uint32_t s = 1; s < NS; s++) {
            cp(cb_sc, s, 1);
            binary_max_tile_init();
            binary_max_tile(0, 1, 0);
        }
        pack1(cb_mx);
        cmx.wait_front(1);
        for (uint32_t s = 0; s < NS; s++) {   // e_s = exp(S_s - max)
            tile_regs_acquire();
            cp(cb_sc, s, 0);
            cp(cb_mx, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            exp_tile_init();
            exp_tile(0);
            pack1(cb_ex);
        }
        csc.pop_front(NS);
        cmx.pop_front(1);
        cex.wait_front(NS);
        tile_regs_acquire();   // 1 / sum_s e_s
        cp(cb_ex, 0, 0);
        for (uint32_t s = 1; s < NS; s++) {
            cp(cb_ex, s, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        recip_tile_init();
        recip_tile(0);
        pack1(cb_rz);
        crz.wait_front(1);
        for (uint32_t s = 0; s < NS; s++) {
            tile_regs_acquire();   // W_s = e_s / z
            cp(cb_ex, s, 0);
            cp(cb_rz, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            split01();   // W = hi + lo, both exact in tf32 (the matmul's srcA)
            pack2(cb_w);
            cw.wait_front(2);
            for (uint32_t k = 0; k < NK; k++) {
                tile_regs_acquire();   // D = (W_s @ E_k) * I, written as D_hi + D_lo (program B's srcA is tf32 too)
                reconfig_data_format(cb_e, cb_w);
                matmul_init(cb_w, cb_e);
                matmul_tiles(cb_w, cb_e, 0, k, 0);
                matmul_tiles(cb_w, cb_e, 1, k, 0);
                cp(cb_i, 0, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                split01();
                pack2(cb_d);
            }
            cw.pop_front(2);
        }
        cex.pop_front(NS);
        crz.pop_front(1);
    }
}
