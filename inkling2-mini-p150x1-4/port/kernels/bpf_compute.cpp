// SPDX-License-Identifier: Apache-2.0
// ink2 S114 BiasPF compute: per job the table Tab = R (32 x 32 bf16: [r | sink | 1 | 0]) @ Prev (32 x XT*32 bf16) in
// fp32, packed bf16 (as ink_prefill's tbl = raug @ paug in bf16), XT output tiles per job.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_r = 0, cb_p = 1, cb_tab = 16;

void kernel_main() {
    constexpr uint32_t XT = get_compile_time_arg_val(0);
    constexpr uint32_t BT = 4;
    const uint32_t nj = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_r, cb_p, cb_tab);
    reconfig_data_format<SrcOrder::Reverse>(cb_r, cb_p);
    pack_reconfig_data_format(cb_tab);
    matmul_init(cb_r, cb_p, 0);
    CircularBuffer cp(cb_p), cr(cb_r), ct(cb_tab);
    cp.wait_front(XT);
    for (uint32_t j = 0; j < nj; j++) {
        cr.wait_front(1);
        ct.reserve_back(XT);
        for (uint32_t x0 = 0; x0 < XT; x0 += BT) {
            const uint32_t nb = XT - x0 < BT ? XT - x0 : BT;
            tile_regs_acquire();
            for (uint32_t i = 0; i < nb; i++) matmul_tiles(cb_r, cb_p, 0, x0 + i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < nb; i++) pack_tile(i, cb_tab);
            tile_regs_release();
        }
        ct.push_back(XT);
        cr.pop_front(1);
    }
    cp.pop_front(XT);
}
