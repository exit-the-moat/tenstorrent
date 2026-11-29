// SPDX-License-Identifier: Apache-2.0
// bsfp4 S35 on-card prefill routing, compute: s = sigmoid(logits), sel = s + bias (fp32 tiles, the decode rtx sequence)
#include <cstdint>
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t ET = get_compile_time_arg_val(0);
    const uint32_t nr = get_arg_val<uint32_t>(0);
    if (nr == 0) return;
    constexpr uint32_t cb_l = 0, cb_b = 1, cb_s = 16, cb_sel = 17;
    compute_kernel_hw_startup(cb_l, cb_s);
    CircularBuffer cl(cb_l), cb(cb_b), cs(cb_s), csel(cb_sel);
    cb.wait_front(ET);
    for (uint32_t r = 0; r < nr; r++) {
        cl.wait_front(ET);
        cs.reserve_back(ET);
        csel.reserve_back(ET);
        for (uint32_t e = 0; e < ET; e++) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_l);
            copy_tile_to_dst_init_short(cb_l);
            copy_tile(cb_l, e, 0);
            sigmoid_tile_init();
            sigmoid_tile(0);
            reconfig_data_format_srca(cb_b);
            copy_tile_to_dst_init_short(cb_b);
            copy_tile(cb_b, e, 1);
            add_binary_tile_init();
            add_binary_tile(1, 0, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_s);
            pack_tile(0, cb_s);
            pack_reconfig_data_format(cb_sel);
            pack_tile(1, cb_sel);
            tile_regs_release();
        }
        cs.push_back(ET);
        csel.push_back(ET);
        cl.pop_front(ET);
    }
    cb.pop_front(ET);
}
