// SPDX-License-Identifier: Apache-2.0
// ink2: weighted combine as a matmul per output tile, compute: out_t = W @ D_t (fp32 accumulation).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_d = 0, cb_w = 1, cb_out = 16;

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_w, cb_d, cb_out);
    CircularBuffer cd(cb_d), cw(cb_w), out(cb_out);
    cw.wait_front(1);
    cd.wait_front(n);
    reconfig_data_format<SrcOrder::Reverse>(cb_w, cb_d);
    pack_reconfig_data_format(cb_out);
    matmul_init(cb_w, cb_d, 0);
    for (uint32_t i = 0; i < n; i++) {
        out.reserve_back(1);
        tile_regs_acquire();
        matmul_tiles(cb_w, cb_d, 0, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
    }
    cd.pop_front(n);
    cw.pop_front(1);
}
