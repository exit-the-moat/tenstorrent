// SPDX-License-Identifier: Apache-2.0
// ink2 S120 BiasT compute: per group and COMPUTED key tile, per head: bias = sum_c diag(r_c) @ T[dv][c] (c = 0..15) +
// I @ mask[dv] (c = 16), 17 accumulating tile matmuls in fp32 dest (HiFi4: the bf16 x bf16 products are exact), packed
// bf16. Runtime args: ngroups, the number of COMPUTED key tiles of each group x GMAX (shape-level, from the host).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_t = 1, cb_dg = 5, cb_out = 16;

void kernel_main() {
    constexpr uint32_t HB = get_compile_time_arg_val(0);
    const uint32_t ng = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_dg, cb_t, cb_out);
    reconfig_data_format<SrcOrder::Reverse>(cb_dg, cb_t);
    pack_reconfig_data_format(cb_out);
    matmul_init(cb_dg, cb_t, 0);
    CircularBuffer cd(cb_dg), ct(cb_t), co(cb_out);
    for (uint32_t g = 0; g < ng; g++) {
        CircularBuffer cn(10);   // S130: the count comes from the reader (computed from p0: trace-safe)
        cn.wait_front(1);
        const uint32_t cnt = read_tile_value(10, 0, 0);
        cn.pop_front(1);
        cd.wait_front(HB * 17);
        for (uint32_t k = 0; k < cnt; k++) {
            ct.wait_front(17);
            for (uint32_t hh = 0; hh < HB; hh++) {
                co.reserve_back(1);
                tile_regs_acquire();
                for (uint32_t c = 0; c < 17; c++) matmul_tiles(cb_dg, cb_t, hh * 17 + c, c, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                co.push_back(1);
            }
            ct.pop_front(17);
        }
        cd.pop_front(HB * 17);
    }
}
