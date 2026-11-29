// SPDX-License-Identifier: Apache-2.0
// ink2 S68 emm8xm compute (see emm8xm_dm.cpp): ink2's emm8x compute per job, unchanged instruction sequence (so every
// activation row gets the one-token result bitwise): out = sum_k a_k @ W(k, nt) in fp32 DEST, the first KT/2 weight
// tiles from cb_w, the rest from cb_w2, packed bf16; phase 1: gate (even sub-job) / up (odd) packed bf16, then the
// capped SwiGLU as cswip_compute. The activation (KT tiles) changes with the job's expert u. Loop counts and the per-job u
// come from the DM's control page (cb_ctl: [n1, u x n1, n2, u x n2]); UNPACK reads it and hands each value to MATH and
// PACK through the TRISC mailboxes (bsfp4 emmv_compute's ctl_get).
// compile-time args: [KT1, BK1, KT2, BK2, GS bits, US bits].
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

constexpr uint32_t cb_x = 0, cb_w = 1, cb_w2 = 2, cb_ctl = 5, cb_out = 16, cb_gt = 17, cb_ut = 18;

inline void cb_rewind(uint32_t cb) {
#ifndef TRISC_MATH
    LocalCBInterface& i = get_local_cb_interface(cb);
    i.fifo_rd_ptr = i.fifo_wr_ptr = i.fifo_limit - i.fifo_size;
    i.fifo_wr_tile_ptr = 0;
#endif
}

inline uint32_t ctl_get(uint32_t idx) {
    uint32_t v = 0;
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_ctl).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        v = p[idx];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, v);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, v);
    }));
    MATH(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    PACK(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    return v;
}

inline void mm_job(uint32_t KT, uint32_t BK) {
    CircularBuffer cw(cb_w), cw2(cb_w2);
    const uint32_t HALF = KT / 2;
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
}

template <uint32_t P>
inline uint32_t phase(uint32_t o) {
    constexpr uint32_t KT = get_compile_time_arg_val(P ? 2 : 0);
    constexpr uint32_t BK = get_compile_time_arg_val(P ? 3 : 1);
    constexpr uint32_t GS = get_compile_time_arg_val(4), US = get_compile_time_arg_val(5);
    CircularBuffer cx(cb_x), co(cb_out), cg(cb_gt), cu(cb_ut);
    const uint32_t nj = ctl_get(o++);
    uint32_t cur = 0xFFFFFFFFu;
    for (uint32_t q = 0; q < nj; q++) {
        const uint32_t u = ctl_get(o++);
        if (u != cur) {
            if (cur != 0xFFFFFFFFu) cx.pop_front(KT);
            cx.wait_front(KT);
            cur = u;
        }
        if constexpr (P == 0) {
            for (uint32_t up = 0; up < 2; up++) {   // gate then up, packed bf16 as emm8n
                mm_job(KT, BK);
                CircularBuffer& t = up ? cu : cg;
                const uint32_t tid = up ? cb_ut : cb_gt;
                t.reserve_back(1);
                tile_regs_wait();
                pack_reconfig_data_format(tid);
                pack_tile(0, tid);
                tile_regs_release();
                t.push_back(1);
            }
            cg.wait_front(1);   // cswip_compute's sequence on the two bf16 tiles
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
        } else {
            mm_job(KT, BK);
            co.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            co.push_back(1);
        }
    }
    if (cur != 0xFFFFFFFFu) cx.pop_front(KT);
    return o;
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_out);
    CircularBuffer cc(cb_ctl);
    cc.wait_front(1);
    uint32_t o = phase<0>(0);
#ifdef TRISC_PACK
    for (uint32_t c : (const uint32_t[]){cb_out, cb_gt, cb_ut}) cb_reserve_back(c, get_local_cb_interface(c).fifo_num_pages);
#endif
    for (uint32_t c : (const uint32_t[]){cb_x, cb_w, cb_w2, cb_out, cb_gt, cb_ut}) cb_rewind(c);
    phase<1>(o);
    cc.pop_front(1);
}
