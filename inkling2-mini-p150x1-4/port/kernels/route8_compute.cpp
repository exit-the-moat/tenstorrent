// SPDX-License-Identifier: Apache-2.0
// ink2: Inkling router selection, compute: s = sigmoid(logits) (fp32, accurate), sel = s + bias; both to the writer.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_l = 0, cb_b = 1, cb_s = 16, cb_sel = 17;

void kernel_main() {
    constexpr uint32_t ET = get_compile_time_arg_val(0);
    compute_kernel_hw_startup(cb_l, cb_l, cb_s);
    CircularBuffer l(cb_l), b(cb_b), s(cb_s), sel(cb_sel);
    l.wait_front(ET);
    b.wait_front(ET);
    s.reserve_back(ET);
    sel.reserve_back(ET);
    for (uint32_t j = 0; j < ET; j++) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_l);
        copy_tile_to_dst_init_short(cb_l);
        copy_tile(cb_l, j, 0);
        sigmoid_tile_init();
        sigmoid_tile(0);
        reconfig_data_format_srca(cb_b);
        copy_tile_to_dst_init_short(cb_b);
        copy_tile(cb_b, j, 1);
        add_binary_tile_init();
        add_binary_tile(1, 0, 1);  // dst1 = bias + s
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_s);
        pack_tile(0, cb_s);
        pack_reconfig_data_format(cb_sel);
        pack_tile(1, cb_sel);
        tile_regs_release();
    }
    s.push_back(ET);
    sel.push_back(ET);
    l.pop_front(ET);
    b.pop_front(ET);
}
