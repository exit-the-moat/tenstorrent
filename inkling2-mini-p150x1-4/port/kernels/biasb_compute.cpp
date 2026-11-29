// SPDX-License-Identifier: Apache-2.0
// ink2: attention bias builder, compute: bias tile t = r_ext @ G_t^T (heads x slots, fp32 dest, HiFi4), packed bf16.
// RN (S7r): r_ext = bf16(L2clip(r * rscale)) + E (the sink / 1.0 columns), the hnorm L2 clip done here:
// f = min(1, THR * rsqrt(sum (r s)^2)) per head (row), as kernels/hnorm_compute.cpp MODE 0.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_r = 0, cb_g = 1, cb_sc = 5, cb_one = 6, cb_e = 7, cb_xs = 8, cb_sq = 9, cb_f = 10, cb_rn = 11,
                   cb_rext = 12, cb_out = 16;


// faces 0 / 2 (columns 0-15: the r rows) only
constexpr VectorMode VMC = VectorMode::C;
inline void cmul(uint32_t a, uint32_t b, uint32_t o) {
    MATH((SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul,
                           (APPROX, ckernel::BinaryOp::MUL, 8, DST_ACCUM_MODE), a, b, o, VMC)));
}
inline void crsqrt(uint32_t i) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, 8, DST_ACCUM_MODE, false), i, VMC));
}
inline void csmul(uint32_t i, uint32_t prm) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_binop_with_scalar, (APPROX, MUL_UNARY, 8, DST_ACCUM_MODE), i, VMC, prm));
}
inline void crelu_max(uint32_t i, uint32_t prm) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, _relu_max_, (sfpi::vFloat, APPROX, 8, uint32_t), i, VMC, prm));
}

inline void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

inline void pack_to(uint32_t cb, uint32_t dst) {
    CircularBuffer c(cb);
    c.reserve_back(1);
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    c.push_back(1);
}

void kernel_main() {
    // S8d: tile count from the reader's meta (0 = idle core)
    CircularBuffer(24).wait_front(1);
    const uint32_t n = read_tile_value(24, 0, 0);
    CircularBuffer(24).pop_front(1);
    if (n == 0) {
        return;
    }
    constexpr uint32_t RN = get_compile_time_arg_val(0);
    constexpr uint32_t THR = get_compile_time_arg_val(1);
    constexpr uint32_t ONE_BITS = 0x3f800000;
    compute_kernel_hw_startup(cb_r, cb_g, cb_out);
    CircularBuffer r(cb_r), g(cb_g), out(cb_out);
    r.wait_front(1);
    uint32_t cb_a = cb_r;
    if constexpr (RN) {
        CircularBuffer(cb_sc).wait_front(1);
        CircularBuffer(cb_one).wait_front(1);
        CircularBuffer(cb_e).wait_front(1);
#ifdef BB_OLDRN
#error "old r-norm chain removed in S10c"
#endif
        // A: xs = r * rscale, sq = xs^2 (faces 0 / 2)
        tile_regs_acquire();
        copy_in(cb_r, 0, 0);
        copy_in(cb_sc, 0, 1);
        mul_binary_tile_init();
        cmul(0, 1, 0);
        cmul(0, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(cb_sq, 1);
        tile_regs_release();
        // B: f = max(1, thr * rsqrt(rowsum sq)) (dst0), xs again (dst1), rn = xs * f, r_ext = rn + E (full tile)
        CircularBuffer(cb_sq).wait_front(1);
        tile_regs_acquire();
        reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_one);
        matmul_init(cb_sq, cb_one, 0);
        matmul_tiles(cb_sq, cb_one, 0, 0, 0);
        rsqrt_tile_init();
        crsqrt(0);
        binop_with_scalar_tile_init();
        csmul(0, THR);
        relu_max_tile_init();
        crelu_max(0, ONE_BITS);
        copy_in(cb_r, 0, 1);
        copy_in(cb_sc, 0, 2);
        mul_binary_tile_init();
        cmul(1, 2, 1);
        cmul(1, 0, 1);
        copy_in(cb_e, 0, 2);
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(cb_rext, 1);
        tile_regs_release();
        CircularBuffer(cb_sq).pop_front(1);
        CircularBuffer(cb_rext).wait_front(1);
        cb_a = cb_rext;
    }
    constexpr uint32_t BLK = get_compile_time_arg_val(2);   // ink2: G arrives in blocks of BLK tiles
    if constexpr (BLK) {
        reconfig_data_format<SrcOrder::Reverse>(cb_a, cb_g);
        pack_reconfig_data_format(cb_out);
        matmul_init(cb_a, cb_g, 1);
        for (uint32_t k0 = 0; k0 < n; k0 += BLK) {
            const uint32_t nb = n - k0 < BLK ? n - k0 : BLK;
            g.wait_front(nb);
            for (uint32_t t = 0; t < nb; t++) {
                out.reserve_back(1);
                tile_regs_acquire();
                matmul_tiles(cb_a, cb_g, 0, t, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                out.push_back(1);
            }
            g.pop_front(nb);
        }
        r.pop_front(1);
        return;
    }
    g.wait_front(n);
    reconfig_data_format<SrcOrder::Reverse>(cb_a, cb_g);
    pack_reconfig_data_format(cb_out);
    matmul_init(cb_a, cb_g, 1);
    for (uint32_t t = 0; t < n; t++) {
        out.reserve_back(1);
        tile_regs_acquire();
        matmul_tiles(cb_a, cb_g, 0, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
    }
    g.pop_front(n);
    r.pop_front(1);
}
