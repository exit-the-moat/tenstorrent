// flash2 (Flash-Next, fused HC mix): compute of the pre step on core (stream j, chunk c): hn = rms_norm(h_j) * nw_j
// for the PER tiles of this core (rows = verify rows, M <= 16).
//   sq_i = x_i * x_i (fp32); T = sum_i sq_i @ ones (every column = this core's row sums of squares, fp32) -> writer,
//   which gathers the NCH partial tiles of the stream into cb_g; S = sum_k g_k; r = rsqrt(S / H + eps) (fp32);
//   y_i = x_i * r rounded to bf16 (as ttnn.rms_norm's output), out_i = y_i * w_i rounded to bf16 (as ttnn.multiply).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_ones = 2, cb_g = 7, cb_out = 16, cb_sq = 24, cb_y = 25, cb_r = 26, cb_t = 27;

inline void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

void kernel_main() {
    constexpr uint32_t PER = get_compile_time_arg_val(0);
    constexpr uint32_t NCH = get_compile_time_arg_val(1);
    constexpr uint32_t INV_N = get_compile_time_arg_val(2);
    constexpr uint32_t NORM_EPS_BITS = get_compile_time_arg_val(3);
    compute_kernel_hw_startup(cb_x, cb_x, cb_out);
    CircularBuffer x(cb_x), w(cb_w), ones(cb_ones), g(cb_g), out(cb_out), sq(cb_sq), y(cb_y), r(cb_r), t(cb_t);
    x.wait_front(PER);
    // squares (exact in fp32)
    sq.reserve_back(PER);
    reconfig_data_format(cb_x, cb_x);
    pack_reconfig_data_format(cb_sq);
    mul_tiles_init(cb_x, cb_x);
    for (uint32_t i = 0; i < PER; i++) {
        tile_regs_acquire();
        mul_tiles(cb_x, cb_x, i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    sq.push_back(PER);
    // row sums of the squares of this core's tiles, in every column
    ones.wait_front(1);
    sq.wait_front(PER);
    t.reserve_back(1);
    reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_ones);
    pack_reconfig_data_format(cb_t);
    matmul_init(cb_sq, cb_ones, 0);
    tile_regs_acquire();
    for (uint32_t i = 0; i < PER; i++) {
        matmul_tiles(cb_sq, cb_ones, i, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_t);
    tile_regs_release();
    t.push_back(1);
    sq.pop_front(PER);
    // total over the stream's NCH cores, then r = rsqrt(mean + eps)
    g.wait_front(NCH);
    r.reserve_back(1);
    pack_reconfig_data_format(cb_r);
    tile_regs_acquire();
    copy_in(cb_g, 0, 0);
    for (uint32_t k = 1; k < NCH; k++) {
        copy_in(cb_g, k, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_N);
    add_unary_tile(0, NORM_EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_r);
    tile_regs_release();
    r.push_back(1);
    g.pop_front(NCH);
    // y = x * r (bf16), out = y * w (bf16)
    r.wait_front(1);
    y.reserve_back(PER);
    pack_reconfig_data_format(cb_y);
    for (uint32_t i = 0; i < PER; i++) {
        tile_regs_acquire();
        copy_in(cb_x, i, 0);
        copy_in(cb_r, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_y);
        tile_regs_release();
    }
    y.push_back(PER);
    r.pop_front(1);
    x.pop_front(PER);
    w.wait_front(PER);
    y.wait_front(PER);
    out.reserve_back(PER);
    reconfig_data_format(cb_y, cb_w);
    pack_reconfig_data_format(cb_out);
    mul_tiles_init(cb_y, cb_w);
    for (uint32_t i = 0; i < PER; i++) {
        tile_regs_acquire();
        mul_tiles(cb_y, cb_w, i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    out.push_back(PER);
    y.pop_front(PER);
    w.pop_front(PER);
    ones.pop_front(1);
}
