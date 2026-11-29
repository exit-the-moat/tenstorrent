// SPDX-License-Identifier: Apache-2.0
// ink2: attention-residual read with the source norms inside (ares3 v2), compute of core k:
//   C = sum_t A16 S16^T (+ A16 S32^T + A32 S16^T + A32 S32^T with fp32 sources): rows 0..K-1 = partial scores q . s,
//   rows 16+i = partial Gram s_i . s_j  -> writer (one tile);
//   Cs = sum of the NC gathered C (SFPU fp32); inv = rsqrt(diag(G) / H + eps) as a row vector (ones @ (Cs * eye16));
//   E = exp(Cs * inv * rowmask + mask) (|scores| <= |q| <= 68: no max shift); W = E / rowsum(E) * rowmask * inv;
//   NORM (K = 1): ss = W G W^T (from the Gram block: no second exchange), W *= rsqrt(ss / H + eps_n);
//   out_t = W S_t (fp32), NORM: * w_t and bf16.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a16 = 0, cb_s16 = 1, cb_m = 3, cb_r = 4, cb_one = 5, cb_p = 6, cb_g = 7, cb_e = 8, cb_ec = 9,
                   cb_z = 10, cb_w = 11, cb_a32 = 12, cb_s32 = 13, cb_eye = 14, cb_wt = 15, cb_out = 16, cb_ps = 17,
                   cb_inv = 18, cb_wc = 19, cb_t = 20, cb_ws = 21, cb_x = 22, cb_dd = 23, cb_sh = 24, cb_pm = 26;

inline void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

inline void mm(uint32_t a, uint32_t b, uint32_t ta, uint32_t tb, uint32_t transpose) {
    reconfig_data_format<SrcOrder::Reverse>(a, b);
    matmul_init(a, b, transpose);
    matmul_tiles(a, b, ta, tb, 0);
}

inline void pack_to(uint32_t cb, uint32_t dst = 0) {
    CircularBuffer c(cb);
    c.reserve_back(1);
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    c.push_back(1);
}

inline void mul_in(uint32_t cb, uint32_t dst) {   // dst0 *= cb tile 0 (via dst)
    copy_in(cb, 0, dst);
    mul_binary_tile_init();
    mul_binary_tile(0, dst, 0);
}

void kernel_main() {
    constexpr uint32_t PER = get_compile_time_arg_val(0);
    constexpr uint32_t NC = get_compile_time_arg_val(1);
    constexpr uint32_t N16 = get_compile_time_arg_val(2);
    constexpr uint32_t N32 = get_compile_time_arg_val(3);
    constexpr uint32_t NORM = get_compile_time_arg_val(4);
    constexpr uint32_t INV_H = get_compile_time_arg_val(5);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(6);
    constexpr uint32_t NEPS_BITS = get_compile_time_arg_val(7);
    compute_kernel_hw_startup(cb_a16, cb_s16, cb_p);
    CircularBuffer a16(cb_a16), s16(cb_s16), a32(cb_a32), s32(cb_s32), one(cb_one), g(cb_g);
    a16.wait_front(PER);
    s16.wait_front(PER);
    a32.wait_front(PER);
    s32.wait_front(PER);
    // partial scores + Gram in one tile
    tile_regs_acquire();
    for (uint32_t t = 0; t < PER; t++) {
        if constexpr (N16) { mm(cb_a16, cb_s16, t, t, 1); }
        if constexpr (N32) {
            mm(cb_a16, cb_s32, t, t, 1);
            mm(cb_a32, cb_s32, t, t, 1);
            if constexpr (N16) { mm(cb_a32, cb_s16, t, t, 1); }
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_p);
    tile_regs_release();
    a16.pop_front(PER);
    a32.pop_front(PER);
    // gathered sum -> Cs (cb_ps) and the Gram diagonal (cb_dd)
    g.wait_front(NC);
    CircularBuffer(cb_eye).wait_front(1);
    tile_regs_acquire();
    copy_in(cb_g, 0, 0);
    for (uint32_t j = 1; j < NC; j++) {
        copy_in(cb_g, j, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    copy_in(cb_eye, 0, 2);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_ps, 0);
    if constexpr (NORM) {
        pack_to(cb_pm, 0);                                           // the same tile for the matmul below
    }
    pack_to(cb_dd, 2);
    tile_regs_release();
    g.pop_front(NC);
    // inv (row vector)
    one.wait_front(1);
    CircularBuffer(cb_dd).wait_front(1);
    tile_regs_acquire();
    mm(cb_one, cb_dd, 0, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_H);
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_inv);
    tile_regs_release();
    CircularBuffer(cb_dd).pop_front(1);
    // E = exp(Cs * inv * rowmask + mask)
    CircularBuffer(cb_ps).wait_front(1);
    CircularBuffer(cb_inv).wait_front(1);
    CircularBuffer(cb_m).wait_front(1);
    CircularBuffer(cb_r).wait_front(1);
    tile_regs_acquire();
    copy_in(cb_ps, 0, 0);
    mul_in(cb_inv, 1);
    mul_in(cb_r, 1);
    copy_in(cb_m, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    exp_tile_init<false>();
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_e);
    pack_to(cb_ec);
    tile_regs_release();
    CircularBuffer(cb_m).pop_front(1);
    // 1 / rowsum(E)
    CircularBuffer(cb_e).wait_front(1);
    tile_regs_acquire();
    mm(cb_e, cb_one, 0, 0, 0);
    recip_tile_init();
    recip_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_z);
    tile_regs_release();
    CircularBuffer(cb_e).pop_front(1);
    // W = E / Z * rowmask * inv
    CircularBuffer(cb_z).wait_front(1);
    CircularBuffer(cb_ec).wait_front(1);
    tile_regs_acquire();
    copy_in(cb_ec, 0, 0);
    mul_in(cb_z, 1);
    mul_in(cb_r, 1);
    mul_in(cb_inv, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb_w);
    if constexpr (NORM) {
        pack_to(cb_wc);
    }
    tile_regs_release();
    CircularBuffer(cb_z).pop_front(1);
    CircularBuffer(cb_ec).pop_front(1);
    CircularBuffer(cb_inv).pop_front(1);
    CircularBuffer(cb_r).pop_front(1);
    uint32_t cb_wf = cb_w;
    if constexpr (NORM) {
        // ss = W G W^T: Ws = W @ shift (W into columns 16..), T = Ws @ Cs (row 0: sum_i W_i G_ij), ss = (T * W) @ ones
        CircularBuffer(cb_w).wait_front(1);
        CircularBuffer(cb_sh).wait_front(1);
        tile_regs_acquire();
        mm(cb_w, cb_sh, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(cb_ws);
        tile_regs_release();
        CircularBuffer(cb_ws).wait_front(1);
        tile_regs_acquire();
        CircularBuffer(cb_pm).wait_front(1);
        mm(cb_ws, cb_pm, 0, 0, 0);
        mul_in(cb_wc, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(cb_t);
        tile_regs_release();
        CircularBuffer(cb_ws).pop_front(1);
        CircularBuffer(cb_pm).pop_front(1);
        CircularBuffer(cb_t).wait_front(1);
        tile_regs_acquire();
        mm(cb_t, cb_one, 0, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_H);
        add_unary_tile(0, NEPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        mul_in(cb_wc, 1);                                            // W * rinv (row 0)
        tile_regs_commit();
        tile_regs_wait();
        pack_to(cb_x);
        tile_regs_release();
        CircularBuffer(cb_t).pop_front(1);
        CircularBuffer(cb_wc).pop_front(1);
        CircularBuffer(cb_w).pop_front(1);
        CircularBuffer(cb_sh).pop_front(1);
        cb_wf = cb_x;
        CircularBuffer(cb_wt).wait_front(PER);
    }
    CircularBuffer(cb_ps).pop_front(1);
    // out_t = W S_t (NORM: * w_t)
    CircularBuffer(cb_wf).wait_front(1);
    for (uint32_t t = 0; t < PER; t++) {
        tile_regs_acquire();
        if constexpr (N16) { mm(cb_wf, cb_s16, 0, t, 0); }
        if constexpr (N32) { mm(cb_wf, cb_s32, 0, t, 0); }
        if constexpr (NORM) {
            copy_in(cb_wt, t, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(cb_out);
        tile_regs_release();
    }
    CircularBuffer(cb_wf).pop_front(1);
    if constexpr (NORM) {
        CircularBuffer(cb_wt).pop_front(PER);
    }
    s16.pop_front(PER);
    s32.pop_front(PER);
    one.pop_front(1);
    CircularBuffer(cb_eye).pop_front(1);
}
