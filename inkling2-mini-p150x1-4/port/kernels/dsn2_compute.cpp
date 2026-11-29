// SPDX-License-Identifier: Apache-2.0
// ink2 dsn2 compute: the core's ntl (<= 4) output tiles accumulate x[k] @ W[k, strip] over all KT rows in DEST (fp32),
// weight blocks alternating between cb 1 (even) and cb 2 (odd); then pack.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t RB = get_compile_time_arg_val(1);
    const uint32_t ntl = get_arg_val<uint32_t>(0);
    if (ntl == 0) {
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1, 0);
    CircularBuffer cx(0), c1(1), c2(2), co(16);
    cx.wait_front(KT);
    tile_regs_acquire();
    constexpr uint32_t NBLK = KT / RB;
    for (uint32_t blk = 0; blk < NBLK; blk++) {
        const uint32_t cb = (blk & 1) ? 2 : 1;
        CircularBuffer cw(cb);
        cw.wait_front(RB * ntl);
        for (uint32_t r = 0; r < RB; r++) {
            for (uint32_t j = 0; j < ntl; j++) {
#ifndef DSN_NOMM
                matmul_tiles(0, cb, blk * RB + r, r * ntl + j, j);
#endif
            }
        }
        cw.pop_front(RB * ntl);
    }
    tile_regs_commit();
    co.reserve_back(ntl);
    tile_regs_wait();
    for (uint32_t j = 0; j < ntl; j++) {
        pack_tile(j, 16);
    }
    tile_regs_release();
    co.push_back(ntl);
    cx.pop_front(KT);
}
