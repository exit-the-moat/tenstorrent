// ab_bg_f32_compute.cpp: beta = sigmoid(b) [fp32], g = A_neg * softplus(a + dt_bias) [fp32],
// optionally multiplied by valid_mask [fp32] for padded partial chunks!
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a = 0, cb_b = 1, cb_dtb = 2, cb_aneg = 3, cb_sp = 4, cb_vmask = 5;
constexpr uint32_t cb_beta = 16, cb_g = 17;
static constexpr uint32_t ONE_F32 = 0x3F800000u;
static constexpr uint32_t SP_THR  = 0x41A00000u;  // 20.0f

void kernel_main() {
    constexpr uint32_t HAS_MASK = get_compile_time_arg_val(0);
    const uint32_t nr = get_arg_val<uint32_t>(0);
    if (nr == 0) return;

    compute_kernel_hw_startup(cb_a, cb_dtb, cb_beta);
    CircularBuffer ca(cb_a), cb(cb_b), cd(cb_dtb), cn(cb_aneg), csp(cb_sp), cm(cb_vmask);
    CircularBuffer cbeta(cb_beta), cg(cb_g);
    cd.wait_front(1);
    cn.wait_front(1);

    for (uint32_t i = 0; i < nr; i++) {
        if constexpr (HAS_MASK) {
            cm.wait_front(1);
        }

        // 1. beta = sigmoid(b) [* mask] -> fp32
        cb.wait_front(1);
        cbeta.reserve_back(1);
        reconfig_data_format_srca(cb_b);
        copy_tile_init(cb_b);
        pack_reconfig_data_format(cb_beta);
        tile_regs_acquire();
        copy_tile(cb_b, 0, 0);
        sigmoid_tile_init();
        sigmoid_tile(0);
        if constexpr (HAS_MASK) {
            reconfig_data_format_srca(cb_vmask);
            copy_tile_init(cb_vmask);
            copy_tile(cb_vmask, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_beta, 0);
        tile_regs_release();
        cbeta.push_back(1);
        cb.pop_front(1);

        // 2. sp = softplus(a + dt_bias) -> fp32
        ca.wait_front(1);
        csp.reserve_back(1);
        reconfig_data_format(cb_a, cb_dtb);
        add_tiles_init(cb_a, cb_dtb);
        tile_regs_acquire();
        add_tiles(cb_a, cb_dtb, 0, 0, 0);
        softplus_tile_init();
        softplus_tile(0, ONE_F32, ONE_F32, SP_THR);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sp, 0);
        tile_regs_release();
        csp.push_back(1);
        ca.pop_front(1);

        // 3. g = sp * A_neg [* mask] -> fp32
        csp.wait_front(1);
        cg.reserve_back(1);
        reconfig_data_format(cb_sp, cb_aneg);
        mul_tiles_init(cb_sp, cb_aneg);
        tile_regs_acquire();
        mul_tiles(cb_sp, cb_aneg, 0, 0, 0);
        if constexpr (HAS_MASK) {
            reconfig_data_format_srca(cb_vmask);
            copy_tile_init(cb_vmask);
            copy_tile(cb_vmask, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_g, 0);
        tile_regs_release();
        cg.push_back(1);
        csp.pop_front(1);

        if constexpr (HAS_MASK) {
            cm.pop_front(1);
        }
    }
    cd.pop_front(1);
    cn.pop_front(1);
}
