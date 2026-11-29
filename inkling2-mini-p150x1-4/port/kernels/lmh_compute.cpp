// SPDX-License-Identifier: Apache-2.0
// ink2-small: LM head compute: per output tile n, dst = sum_k x_k @ W(k, n)
// (tile (k, n) of head as stored); fp32 accumulation in DEST), the first KT/2 weight tiles from cb_w, the rest from cb_w2.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_w2 = 2, cb_out = 16;

#ifndef LMH_AF
#define LMH_AF 56
#endif
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t BK = get_compile_time_arg_val(1);
    const uint32_t nn = get_arg_val<uint32_t>(0);
    constexpr uint32_t HALF = KT / 2;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
    CircularBuffer cx(cb_x), cw(cb_w), cw2(cb_w2), co(cb_out);
    cx.wait_front(KT);
    reconfig_data_format(cb_w, cb_x);
    pack_reconfig_data_format(cb_out);
    matmul_init(cb_x, cb_w, 0);
#ifdef LMH_OWN
    const uint32_t nb = nn - (((nn * LMH_AF + 50) / 100) > (nn + 1) / 2 ? ((nn * LMH_AF + 50) / 100) : (nn + 1) / 2);
    for (uint32_t m = 0; m < nn; m++) {   // A0, B0, ..., A(nb-1), B(nb-1), then the remaining A (cb_w = reader)
        const bool fromB = m < 2 * nb && m % 2 == 1;
        tile_regs_acquire();
#ifdef LMH_BANK
        {
            constexpr uint32_t J = KT / 8;
            CircularBuffer& c = fromB ? cw2 : cw;
            const uint32_t cid = fromB ? cb_w2 : cb_w;
            c.wait_front(KT);
#ifndef LMH_NOMM
            for (uint32_t k = 0; k < KT; k++) matmul_tiles(cb_x, cid, k, (k % 8) * J + k / 8, 0);
#endif
            c.pop_front(KT);
        }
        if (false)
#endif
        for (uint32_t b = 0; b < KT; b += BK) {
            CircularBuffer& c = fromB ? cw2 : cw;
            const uint32_t cid = fromB ? cb_w2 : cb_w;
            c.wait_front(BK);
#ifndef LMH_NOMM
            for (uint32_t i = 0; i < BK; i++) matmul_tiles(cb_x, cid, b + i, i, 0);
#endif
            c.pop_front(BK);
        }
        tile_regs_commit();
        co.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);
    }
    if (false)
#endif
    for (uint32_t q = 0; q < nn; q++) {
        tile_regs_acquire();
        for (uint32_t b = 0; b < KT; b += BK) {
            const bool hi = b >= HALF;
            CircularBuffer& c = hi ? cw2 : cw;
            const uint32_t cid = hi ? cb_w2 : cb_w;
            c.wait_front(BK);
#ifndef LMH_NOMM
            for (uint32_t i = 0; i < BK; i++) matmul_tiles(cb_x, cid, b + i, i, 0);
#endif
            c.pop_front(BK);
        }
        tile_regs_commit();
        co.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);
    }
}
