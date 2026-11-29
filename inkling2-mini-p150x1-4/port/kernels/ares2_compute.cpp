// SPDX-License-Identifier: Apache-2.0
// ink2: fused attention-residual read, compute of core k:
//   P = sum_t Q_t S_t^T (HiFi4, fp32 dest: exact products of the bf16 inputs), to the writer;
//   scores = sum of the NC gathered partials (SFPU fp32 adds) + mask (0 valid, -1e30 elsewhere; |score| <= |q| <= 68,
//   so exp needs no max shift), E = exp(scores), Z = E @ ones (row sums), W = E * (1 / Z) * rowmask;
//   out_t = W S_t (fp32, rows 0..k-1).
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
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_q = 0, cb_s = 1, cb_m = 3, cb_r = 4, cb_one = 5, cb_p = 6, cb_g = 7, cb_e = 8, cb_ec = 9,
                   cb_z = 10, cb_w = 11, cb_out = 16;

inline void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

void kernel_main() {
    constexpr uint32_t PER = get_compile_time_arg_val(0);
    constexpr uint32_t NC = get_compile_time_arg_val(1);
    compute_kernel_hw_startup(cb_q, cb_s, cb_p);
    CircularBuffer q(cb_q), s(cb_s), m(cb_m), r(cb_r), one(cb_one), p(cb_p), g(cb_g), e(cb_e), ec(cb_ec), z(cb_z),
        w(cb_w), out(cb_out);
    q.wait_front(PER);
    s.wait_front(PER);
    // partial scores
    p.reserve_back(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_q, cb_s);
    pack_reconfig_data_format(cb_p);
    matmul_init(cb_q, cb_s, 1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < PER; t++) {
        matmul_tiles(cb_q, cb_s, t, t, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_p);
    tile_regs_release();
    p.push_back(1);
    q.pop_front(PER);
    // gathered scores -> E
    g.wait_front(NC);
    m.wait_front(1);
    e.reserve_back(1);
    ec.reserve_back(1);
    tile_regs_acquire();
    copy_in(cb_g, 0, 0);
    for (uint32_t j = 1; j < NC; j++) {
        copy_in(cb_g, j, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    copy_in(cb_m, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    exp_tile_init<false>();
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_e);
    pack_tile(0, cb_e);
    pack_reconfig_data_format(cb_ec);
    pack_tile(0, cb_ec);
    tile_regs_release();
    e.push_back(1);
    ec.push_back(1);
    g.pop_front(NC);
    m.pop_front(1);
    // Z = E @ ones, 1 / Z
    one.wait_front(1);
    e.wait_front(1);
    z.reserve_back(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_e, cb_one);
    pack_reconfig_data_format(cb_z);
    matmul_init(cb_e, cb_one, 0);
    tile_regs_acquire();
    matmul_tiles(cb_e, cb_one, 0, 0, 0);
    recip_tile_init();
    recip_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_z);
    tile_regs_release();
    z.push_back(1);
    e.pop_front(1);
    one.pop_front(1);
    // W = E * (1/Z) * rowmask
    z.wait_front(1);
    ec.wait_front(1);
    r.wait_front(1);
    w.reserve_back(1);
    tile_regs_acquire();
    copy_in(cb_ec, 0, 0);
    copy_in(cb_z, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    copy_in(cb_r, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_w);
    pack_tile(0, cb_w);
    tile_regs_release();
    w.push_back(1);
    z.pop_front(1);
    ec.pop_front(1);
    r.pop_front(1);
    // out_t = W S_t
    w.wait_front(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_w, cb_s);
    pack_reconfig_data_format(cb_out);
    matmul_init(cb_w, cb_s, 0);
    for (uint32_t t = 0; t < PER; t++) {
        out.reserve_back(1);
        tile_regs_acquire();
        matmul_tiles(cb_w, cb_s, 0, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
    }
    w.pop_front(1);
    s.pop_front(PER);
}
