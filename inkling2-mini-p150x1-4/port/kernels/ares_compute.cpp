// SPDX-License-Identifier: Apache-2.0
// ink2: Inkling block attention-residual read, compute, on packed tiles X_ip (source i, part p) and Q_jp:
//   S_i  = sum(X_i^2)          D_ji = sum(Q_j * X_i)        (sums: (Y @ ones) then ones @ (.), every entry = total)
//   r_i  = rsqrt(S_i / H + eps)       L_ji = D_ji * r_i / sqrt(H)
//   w_ji = softmax_i(L_ji)            out_jp = sum_i (w_ji r_i) X_ip       (= softmax(q . rms(src)) . rms(src))
// All elementwise math fp32 on the SFPU; the sums use the FPU matmul with fp32 accumulation.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_q = 6, cb_ones = 7, cb_out = 16, cb_y = 24, cb_r = 25, cb_s = 26, cb_d = 27, cb_rr = 28, cb_m = 29,
                   cb_e = 30, cb_c = 31;

inline void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

inline void pack_to(uint32_t dst, uint32_t cb) {
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
}

// total of sum over the P packed tiles of (A_p * B_p) -> one tile in cb_out_t (every entry = the total)
template <uint32_t P>
inline void dot_total(uint32_t ca, uint32_t a0, uint32_t cbb, uint32_t b0, uint32_t cb_out_t) {
    CircularBuffer y(cb_y), r(cb_r);
    y.reserve_back(P);
    for (uint32_t p = 0; p < P; p++) {
        tile_regs_acquire();
        copy_in(ca, a0 + p, 0);
        copy_in(cbb, b0 + p, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_y);
        tile_regs_release();
    }
    y.push_back(P);
    y.wait_front(P);
    r.reserve_back(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_y, cb_ones);
    matmul_init(cb_y, cb_ones, 0);
    tile_regs_acquire();
    for (uint32_t p = 0; p < P; p++) {
        matmul_tiles(cb_y, cb_ones, p, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_r);
    tile_regs_release();
    r.push_back(1);
    y.pop_front(P);
    r.wait_front(1);
    CircularBuffer o(cb_out_t);
    o.reserve_back(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_ones, cb_r);
    matmul_init(cb_ones, cb_r, 0);
    tile_regs_acquire();
    matmul_tiles(cb_ones, cb_r, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_out_t);
    tile_regs_release();
    o.push_back(1);
    r.pop_front(1);
}

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t HT = get_compile_time_arg_val(2);
    constexpr uint32_t P = (HT + 31) / 32;
    constexpr uint32_t INV_H = get_compile_time_arg_val(3);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(4);
    constexpr uint32_t INV_SQRT_H = get_compile_time_arg_val(5);
    compute_kernel_hw_startup(cb_y, cb_ones, cb_out);
    CircularBuffer ones(cb_ones), q(cb_q), s(cb_s), dd(cb_d), rr(cb_rr), m(cb_m), e(cb_e), cc(cb_c), out(cb_out);
    ones.wait_front(1);
    for (uint32_t i = 0; i < N; i++) {
        CircularBuffer(i).wait_front(P);
    }
    q.wait_front(K * P);
    // S_i and r_i
    for (uint32_t i = 0; i < N; i++) {
        dot_total<P>(i, 0, i, 0, cb_s);
    }
    s.wait_front(N);
    rr.reserve_back(N);
    for (uint32_t i = 0; i < N; i++) {
        tile_regs_acquire();
        copy_in(cb_s, i, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INV_H);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_rr);
        tile_regs_release();
    }
    rr.push_back(N);
    s.pop_front(N);
    rr.wait_front(N);
    for (uint32_t j = 0; j < K; j++) {
        // D_ji
        for (uint32_t i = 0; i < N; i++) {
            dot_total<P>(cb_q, j * P, i, 0, cb_d);
        }
        dd.wait_front(N);
        // L_ji = D_ji * r_i / sqrt(H); m = max_i L_ji
        e.reserve_back(N);
        for (uint32_t i = 0; i < N; i++) {
            tile_regs_acquire();
            copy_in(cb_d, i, 0);
            copy_in(cb_rr, i, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, INV_SQRT_H);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_e);
            tile_regs_release();
        }
        e.push_back(N);
        dd.pop_front(N);
        e.wait_front(N);
        m.reserve_back(1);
        tile_regs_acquire();
        copy_in(cb_e, 0, 0);
        for (uint32_t i = 1; i < N; i++) {
            copy_in(cb_e, i, 1);
            binary_max_tile_init();
            binary_max_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_m);
        tile_regs_release();
        m.push_back(1);
        m.wait_front(1);
        // ex_i = exp(L_ji - m) -> cb_c (temporarily), sum -> recip
        cc.reserve_back(N);
        for (uint32_t i = 0; i < N; i++) {
            tile_regs_acquire();
            copy_in(cb_e, i, 0);
            copy_in(cb_m, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            exp_tile_init();
            exp_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_c);
            tile_regs_release();
        }
        cc.push_back(N);
        e.pop_front(N);
        m.pop_front(1);
        cc.wait_front(N);
        m.reserve_back(1);
        tile_regs_acquire();
        copy_in(cb_c, 0, 0);
        for (uint32_t i = 1; i < N; i++) {
            copy_in(cb_c, i, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        recip_tile_init();
        recip_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_m);
        tile_regs_release();
        m.push_back(1);
        m.wait_front(1);
        // coef_i = ex_i / sum * r_i -> cb_e
        e.reserve_back(N);
        for (uint32_t i = 0; i < N; i++) {
            tile_regs_acquire();
            copy_in(cb_c, i, 0);
            copy_in(cb_m, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            copy_in(cb_rr, i, 1);
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_e);
            tile_regs_release();
        }
        e.push_back(N);
        cc.pop_front(N);
        m.pop_front(1);
        e.wait_front(N);
        // out_jp = sum_i coef_i * X_ip
        out.reserve_back(P);
        for (uint32_t p = 0; p < P; p++) {
            tile_regs_acquire();
            copy_in(cb_e, 0, 0);
            copy_in(0, p, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            for (uint32_t i = 1; i < N; i++) {
                copy_in(cb_e, i, 1);
                copy_in(i, p, 2);
                mul_binary_tile_init();
                mul_binary_tile(1, 2, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_out);
            tile_regs_release();
        }
        out.push_back(P);
        e.pop_front(N);
    }
    rr.pop_front(N);
    q.pop_front(K * P);
    for (uint32_t i = 0; i < N; i++) {
        CircularBuffer(i).pop_front(P);
    }
    ones.pop_front(1);
}
