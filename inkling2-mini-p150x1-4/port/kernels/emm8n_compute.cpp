// SPDX-License-Identifier: Apache-2.0
// ink2-small: BF8 expert matmul on N-major weights (emm8n_dm.cpp), compute: per job out = sum_k a_k @ W(k, nt) of the
// slot's expert (fp32 accumulation in DEST), first KT/2 weight tiles from cb_w, the rest from cb_w2; bf16 out.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_w2 = 2, cb_out = 16;

#ifndef EMM8N_AF
#define EMM8N_AF 56
#endif
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t BK = get_compile_time_arg_val(1);
    constexpr uint32_t SHARED = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    const uint32_t nj = get_arg_val<uint32_t>(0), j0 = get_arg_val<uint32_t>(1);
    if (nj == 0) return;
    constexpr uint32_t HALF = KT / 2;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
    CircularBuffer cx(cb_x), cw(cb_w), cw2(cb_w2), co(cb_out);
    reconfig_data_format(cb_w, cb_x);
    pack_reconfig_data_format(cb_out);
    matmul_init(cb_x, cb_w, 0);
    uint32_t cur = 0xFFFFFFFFu;
#ifdef EMM8N_OWN
    {
        const uint32_t na = (((nj * EMM8N_AF + 50) / 100) > (nj + 1) / 2 ? ((nj * EMM8N_AF + 50) / 100) : (nj + 1) / 2), nb = nj - na;
        CircularBuffer cx2(5);
        uint32_t curA = 0xFFFFFFFFu, curB = 0xFFFFFFFFu;
        for (uint32_t m = 0; m < nj; m++) {
            const bool fromB = m < 2 * nb && m % 2 == 1;
            const uint32_t q = m < 2 * nb ? (fromB ? na + m / 2 : m / 2) : nb + (m - 2 * nb);
            const uint32_t slot = (j0 + q) / NT;
            uint32_t xid = cb_x;
            if (SHARED) {
                if (m == 0) cx.wait_front(KT);
            } else if (fromB) {
                xid = 5;
                if (slot != curB) {
                    if (curB != 0xFFFFFFFFu) cx2.pop_front(KT);
                    cx2.wait_front(KT);
                    curB = slot;
                }
            } else if (slot != curA) {
                if (curA != 0xFFFFFFFFu) cx.pop_front(KT);
                cx.wait_front(KT);
                curA = slot;
            }
            CircularBuffer& c = fromB ? cw2 : cw;
            const uint32_t cid = fromB ? cb_w2 : cb_w;
            tile_regs_acquire();
            for (uint32_t b = 0; b < KT; b += BK) {
                c.wait_front(BK);
                for (uint32_t i = 0; i < BK; i++) matmul_tiles(xid, cid, b + i, i, 0);
                c.pop_front(BK);
            }
            tile_regs_commit();
            co.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            co.push_back(1);
        }
        if (!SHARED && curB != 0xFFFFFFFFu) cx2.pop_front(KT);
        cx.pop_front(KT);
        return;
    }
#endif
    for (uint32_t q = 0; q < nj; q++) {
        const uint32_t slot = (j0 + q) / NT;
        if (SHARED ? q == 0 : slot != cur) {
            if (!SHARED && cur != 0xFFFFFFFFu) cx.pop_front(KT);
            cx.wait_front(KT);
            cur = slot;
        }
        tile_regs_acquire();
        for (uint32_t b = 0; b < KT; b += BK) {
            const bool hi = b >= HALF;
            CircularBuffer& c = hi ? cw2 : cw;
            const uint32_t cid = hi ? cb_w2 : cb_w;
            c.wait_front(BK);
            for (uint32_t i = 0; i < BK; i++) matmul_tiles(cb_x, cid, b + i, i, 0);
            c.pop_front(BK);
        }
        tile_regs_commit();
        co.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);
    }
    cx.pop_front(KT);
}
