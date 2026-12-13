// hcpre (row-parallel prefill, PFL_HC_PRE): compute of one core (tile row r, all streams). Per stream j:
//   pass A: sq = x * x (fp32, one tile at a time into cb_sq, NT tiles); t = sum_c sq_c @ ones (every column = the
//   row sums of squares over the stream's H, fp32); r = rsqrt(t / H + eps) (fp32).
//   pass B: y = x * r (bf16, as ttnn.rms_norm's output), out = y * w (bf16, as ttnn.multiply). Tiles in column order.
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

constexpr uint32_t cb_x = 0, cb_w = 1, cb_ones = 2, cb_out = 16, cb_sq = 24, cb_y = 25, cb_r = 26, cb_t = 27;

inline void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t INV_N = get_compile_time_arg_val(1);
    constexpr uint32_t NORM_EPS_BITS = get_compile_time_arg_val(2);
    compute_kernel_hw_startup(cb_x, cb_x, cb_out);
    CircularBuffer x(cb_x), w(cb_w), ones(cb_ones), out(cb_out), sq(cb_sq), y(cb_y), r(cb_r), t(cb_t);
    ones.wait_front(1);
    for (uint32_t j = 0; j < 4; j++) {
        // pass A: squares, then the row sums (matmul with ones, accumulated over the NT column tiles)
        sq.reserve_back(NT);
        reconfig_data_format(cb_x, cb_x);
        pack_reconfig_data_format(cb_sq);
        mul_tiles_init(cb_x, cb_x);
        for (uint32_t c = 0; c < NT; c++) {
            x.wait_front(1);
            tile_regs_acquire();
            mul_tiles(cb_x, cb_x, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sq);
            tile_regs_release();
            x.pop_front(1);
        }
        sq.push_back(NT);
        sq.wait_front(NT);
        t.reserve_back(1);
        reconfig_data_format<SrcOrder::Reverse>(cb_sq, cb_ones);
        pack_reconfig_data_format(cb_t);
        matmul_init(cb_sq, cb_ones, 0);
        tile_regs_acquire();
        for (uint32_t c = 0; c < NT; c++) {
            matmul_tiles(cb_sq, cb_ones, c, 0, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_t);
        tile_regs_release();
        t.push_back(1);
        sq.pop_front(NT);
        // r = rsqrt(t / H + eps)
        r.reserve_back(1);
        t.wait_front(1);
        pack_reconfig_data_format(cb_r);
        tile_regs_acquire();
        copy_in(cb_t, 0, 0);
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
        t.pop_front(1);
        // pass B: y = x * r (bf16), out = y * w (bf16)
        r.wait_front(1);
        for (uint32_t c = 0; c < NT; c++) {
            x.wait_front(1);
            y.reserve_back(1);
            pack_reconfig_data_format(cb_y);
            tile_regs_acquire();
            copy_in(cb_x, 0, 0);
            copy_in(cb_r, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_y);
            tile_regs_release();
            y.push_back(1);
            x.pop_front(1);

            w.wait_front(1);
            y.wait_front(1);
            out.reserve_back(1);
            reconfig_data_format(cb_y, cb_w);
            pack_reconfig_data_format(cb_out);
            mul_tiles_init(cb_y, cb_w);
            tile_regs_acquire();
            mul_tiles(cb_y, cb_w, 0, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            out.push_back(1);
            y.pop_front(1);
            w.pop_front(1);
        }
        r.pop_front(1);
    }
    ones.pop_front(1);
}