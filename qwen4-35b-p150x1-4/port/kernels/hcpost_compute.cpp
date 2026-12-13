// flash2 (Flash-Next, fused HC mix): compute of the post step.
//   COMB: v = 2 * sigmoid(l / 4) (bf16 after the sigmoid, as the ttnn chain), inj_j = v @ S_j (every column = column j
//   of v, exact) -> cb_inj (4 tiles, written by the writer as the [1, 4, M, H] broadcast).
//   per tile t: p_j = g_j * hn_j (bf16, as ttnn.multiply), mixed = (p_0 + p_1 + p_2 + p_3) / 4 (fp32 sum, bf16 out).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_g = 0, cb_h = 1, cb_l = 2, cb_s = 3, cb_out = 16, cb_inj = 17, cb_p = 24, cb_v = 25;

inline void copy_in(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, tile, dst);
}

void kernel_main() {
    constexpr uint32_t TPC = get_compile_time_arg_val(0);
    constexpr uint32_t COMB = get_compile_time_arg_val(1);
    constexpr uint32_t QUARTER = get_compile_time_arg_val(2);
    constexpr uint32_t TWO = get_compile_time_arg_val(3);
    compute_kernel_hw_startup(cb_g, cb_h, cb_out);
    CircularBuffer g(cb_g), h(cb_h), l(cb_l), s(cb_s), out(cb_out), inj(cb_inj), p(cb_p), v(cb_v);
    if constexpr (COMB) {
        l.wait_front(1);
        v.reserve_back(1);
        pack_reconfig_data_format(cb_v);
        tile_regs_acquire();
        copy_in(cb_l, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, QUARTER);
        sigmoid_tile_init();
        sigmoid_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_v);  // bf16, as ttnn.sigmoid's output
        tile_regs_release();
        v.push_back(1);
        v.wait_front(1);
        v.reserve_back(1);
        tile_regs_acquire();
        copy_in(cb_v, 0, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, TWO);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_v);
        tile_regs_release();
        v.push_back(1);
        v.pop_front(1);
        v.wait_front(1);
        s.wait_front(4);
        inj.reserve_back(4);
        reconfig_data_format<SrcOrder::Reverse>(cb_v, cb_s);
        pack_reconfig_data_format(cb_inj);
        matmul_init(cb_v, cb_s, 0);
        for (uint32_t k = 0; k < 4; k++) {
            tile_regs_acquire();
            matmul_tiles(cb_v, cb_s, 0, k, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_inj);
            tile_regs_release();
        }
        inj.push_back(4);
        v.pop_front(1);
        s.pop_front(4);
        l.pop_front(1);
    }
    for (uint32_t i = 0; i < TPC; i++) {
        g.wait_front(4);
        h.wait_front(4);
        p.reserve_back(4);
        reconfig_data_format(cb_g, cb_h);
        pack_reconfig_data_format(cb_p);
        mul_tiles_init(cb_g, cb_h);
        for (uint32_t k = 0; k < 4; k++) {
            tile_regs_acquire();
            mul_tiles(cb_g, cb_h, k, k, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_p);
            tile_regs_release();
        }
        p.push_back(4);
        g.pop_front(4);
        h.pop_front(4);
        p.wait_front(4);
        out.reserve_back(1);
        pack_reconfig_data_format(cb_out);
        tile_regs_acquire();
        copy_in(cb_p, 0, 0);
        for (uint32_t k = 1; k < 4; k++) {
            copy_in(cb_p, k, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, QUARTER);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
        p.pop_front(4);
    }
}
