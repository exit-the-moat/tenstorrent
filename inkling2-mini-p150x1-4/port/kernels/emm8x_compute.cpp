// SPDX-License-Identifier: Apache-2.0
// ink2 emm8x compute (see emm8x_dm.cpp): per job out = sum_k a_k @ W(k, nt) in fp32 DEST (k = 0 .. KT-1 in order: the
// first KT/2 weight tiles from cb_w, the rest from cb_w2), packed bf16. Phase 1 (ACTP): the gate (even job) and up (odd
// job) tiles are packed bf16 as emm8n does, then the capped SwiGLU exactly as cswip_compute (bf16 inputs, fp32 SFPU):
// a = (tanh(g * GS) * sigmoid(g)) * tanh(u * US) -> bf16: bitwise the same as emm8n + cswip.
// compile-time args: [KT1, BK1, SHARED1, ACTP1, KT2, BK2, SHARED2, ACTP2, GS bits, US bits]; runtime [nj1, j01, nj2, j02].
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_w2 = 2, cb_out = 16, cb_gt = 17, cb_ut = 18;

inline void cb_rewind(uint32_t cb) {
#ifndef TRISC_MATH
    LocalCBInterface& i = get_local_cb_interface(cb);
    i.fifo_rd_ptr = i.fifo_wr_ptr = i.fifo_limit - i.fifo_size;
    i.fifo_wr_tile_ptr = 0;
#endif
}

template <uint32_t P>
inline void phase(uint32_t nj, uint32_t j0) {
    constexpr uint32_t B = 4 * P;
    constexpr uint32_t KT = get_compile_time_arg_val(B + 0);
    constexpr uint32_t BK = get_compile_time_arg_val(B + 1);
    constexpr uint32_t SHARED = get_compile_time_arg_val(B + 2);
    constexpr uint32_t ACTP = get_compile_time_arg_val(B + 3);
    constexpr uint32_t GS = get_compile_time_arg_val(8), US = get_compile_time_arg_val(9);
    constexpr uint32_t HALF = KT / 2;
    CircularBuffer cx(cb_x), cw(cb_w), cw2(cb_w2), co(cb_out), cg(cb_gt), cu(cb_ut);
    (void)j0;
    uint32_t cur = 0xFFFFFFFFu, curslot = 0;
    for (uint32_t q = 0; q < nj; q++) {
        // activation: shared (phase 1: once); else a new slot every time the DM pushes one (jobs of a slot are
        // contiguous on a core in phase 2): the slot changes when (j0 + q) / NT changes -> the DM pushed KT new pages
        if (SHARED ? q == 0 : true) {
            if (SHARED) {
                cx.wait_front(KT);
            }
        }
        if constexpr (!SHARED) {
            const uint32_t slot = get_arg_val<uint32_t>(4 + q);   // per job slot (host-computed, phase 2 only)
            if (cur == 0xFFFFFFFFu || slot != curslot) {
                if (cur != 0xFFFFFFFFu) cx.pop_front(KT);
                cx.wait_front(KT);
                cur = 1;
                curslot = slot;
            }
        }
        reconfig_data_format(cb_w, cb_x);
        pack_reconfig_data_format(cb_out);
        matmul_init(cb_x, cb_w, 0);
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
        if constexpr (ACTP) {
            const bool up = q & 1;
            CircularBuffer& t = up ? cu : cg;
            const uint32_t tid = up ? cb_ut : cb_gt;
            t.reserve_back(1);
            tile_regs_wait();
            pack_reconfig_data_format(tid);
            pack_tile(0, tid);
            tile_regs_release();
            t.push_back(1);
            if (up) {   // cswip_compute's sequence on the two bf16 tiles
                cg.wait_front(1);
                cu.wait_front(1);
                co.reserve_back(1);
                tile_regs_acquire();
                reconfig_data_format_srca(cb_gt);
                copy_tile_to_dst_init_short(cb_gt);
                copy_tile(cb_gt, 0, 0);
                copy_tile_to_dst_init_short(cb_gt);
                copy_tile(cb_gt, 0, 1);
                reconfig_data_format_srca(cb_ut);
                copy_tile_to_dst_init_short(cb_ut);
                copy_tile(cb_ut, 0, 2);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, GS);
                mul_unary_tile(2, US);
                tanh_tile_init();
                tanh_tile(0);
                tanh_tile(2);
                sigmoid_tile_init();
                sigmoid_tile(1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                mul_binary_tile(0, 2, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                pack_tile(0, cb_out);
                tile_regs_release();
                co.push_back(1);
                cg.pop_front(1);
                cu.pop_front(1);
            }
        } else {
            co.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            co.push_back(1);
        }
    }
    if (SHARED ? nj > 0 : cur != 0xFFFFFFFFu) cx.pop_front(KT);
}

void kernel_main() {
    const uint32_t nj1 = get_arg_val<uint32_t>(0), j01 = get_arg_val<uint32_t>(1);
    const uint32_t nj2 = get_arg_val<uint32_t>(2), j02 = get_arg_val<uint32_t>(3);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
    phase<0>(nj1, j01);
#ifdef TRISC_PACK
    for (uint32_t c : (const uint32_t[]){cb_out, cb_gt, cb_ut}) cb_reserve_back(c, get_local_cb_interface(c).fifo_num_pages);
#endif
    for (uint32_t c : (const uint32_t[]){cb_x, cb_w, cb_w2, cb_out, cb_gt, cb_ut}) cb_rewind(c);
    phase<1>(nj2, j02);
}
