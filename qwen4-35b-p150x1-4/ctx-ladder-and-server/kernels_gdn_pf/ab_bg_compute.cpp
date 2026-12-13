// ab_bg_compute.cpp: beta = sigmoid(b), g = A_neg * softplus(a + dt_bias).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a = 0, cb_b = 1, cb_dtb = 2, cb_aneg = 3, cb_sp = 4, cb_beta = 16, cb_g = 17;
static constexpr uint32_t ONE_F32 = 0x3F800000u;
static constexpr uint32_t SP_THR  = 0x41A00000u;  // 20.0f

void kernel_main() {
    const uint32_t nr = get_arg_val<uint32_t>(0);
    if (nr == 0) return;

    compute_kernel_hw_startup(cb_a, cb_dtb, cb_beta);
    CircularBuffer ca(cb_a), cb(cb_b), cd(cb_dtb), cn(cb_aneg), csp(cb_sp), cbeta(cb_beta), cg(cb_g);
    cd.wait_front(1);
    cn.wait_front(1);

    for (uint32_t i = 0; i < nr; i++) {
        // 1. beta = sigmoid(b)
        cb.wait_front(1);
        cbeta.reserve_back(1);
        tile_regs_acquire();
        copy_tile_init(cb_b);
        copy_tile(cb_b, 0, 0);
        sigmoid_tile_init();
        sigmoid_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_beta);
        tile_regs_release();
        cbeta.push_back(1);
        cb.pop_front(1);

        // 2. sp = softplus(a + dt_bias)
        ca.wait_front(1);
        csp.reserve_back(1);
        tile_regs_acquire();
        add_tiles_init(cb_a, cb_dtb);
        add_tiles(cb_a, cb_dtb, 0, 0, 0);
        softplus_tile_init();
        softplus_tile(0, ONE_F32, ONE_F32, SP_THR);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sp);
        tile_regs_release();
        csp.push_back(1);
        ca.pop_front(1);

        // 3. g = sp * A_neg
        csp.wait_front(1);
        cg.reserve_back(1);
        tile_regs_acquire();
        mul_tiles_init(cb_sp, cb_aneg);
        mul_tiles(cb_sp, cb_aneg, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_g);
        tile_regs_release();
        cg.push_back(1);
        csp.pop_front(1);
    }
    cd.pop_front(1);
    cn.pop_front(1);
}
