// SPDX-License-Identifier: Apache-2.0
// bsfp4 KSUM compute: acc = tile 0; acc = acc + tile k for k = 1 .. K-1 (SFPU fp32 adds in the eager order: bitwise equal
// to combine_k's slice + add chain). cb 0 unpacks to DEST in fp32. Compile args: K. Runtime args: nj.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    const uint32_t nj = get_arg_val<uint32_t>(0);
    CircularBuffer c0(0), co(16);
    compute_kernel_hw_startup(0, 16);
    if (nj == 0) return;
    pack_reconfig_data_format(16);
    for (uint32_t q = 0; q < nj; q++) {
        c0.wait_front(K);
        tile_regs_acquire();
        copy_tile_init(0);
        copy_tile(0, 0, 0);
        for (uint32_t k = 1; k < K; k++) {
            copy_tile_init(0);
            copy_tile(0, k, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        co.reserve_back(1);
        pack_tile(0, 16);
        co.push_back(1);
        tile_regs_release();
        c0.pop_front(K);
    }
}
