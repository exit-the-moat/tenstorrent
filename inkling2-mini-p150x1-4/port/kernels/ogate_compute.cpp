// SPDX-License-Identifier: Apache-2.0
// ink2 S146 OGate compute: out = bf16(o * sigmoid(g)) in fp32 dest: o, g unpacked bf16 -> fp32 (exact), sigmoid_tile
// (as ttnn.sigmoid: RC, not approximate), mul_binary_tile, then the SFPU typecast fp32 -> bf16 (as ttnn.typecast), so the
// pack of the already-rounded value is exact: bitwise the chain bf(multiply(f32(o), sigmoid(f32(g)))).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 1, 16);
    CircularBuffer co(0), cg(1), cw(16);
    for (uint32_t k = 0; k < n; k++) {
        co.wait_front(1);
        cg.wait_front(1);
        cw.reserve_back(1);
        tile_regs_acquire();
        reconfig_data_format_srca(0);
        copy_tile_to_dst_init_short(0);
        copy_tile(0, 0, 0);
        reconfig_data_format_srca(1);
        copy_tile_to_dst_init_short(1);
        copy_tile(1, 0, 1);
        sigmoid_tile_init();
        sigmoid_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
#ifndef OG_NOTC
        typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b>(0);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(16);
        pack_tile(0, 16);
        tile_regs_release();
        cw.push_back(1);
        co.pop_front(1);
        cg.pop_front(1);
    }
}
