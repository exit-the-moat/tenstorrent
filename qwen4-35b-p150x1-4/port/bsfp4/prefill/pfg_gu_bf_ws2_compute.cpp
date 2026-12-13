// SPDX-License-Identifier: Apache-2.0
// pfg_gu_bf_ws2_compute.cpp: ZERO-decode 8-DEST 2x4 block matmul + SwiGLU (hoisted reconfig!)
// CTAs: [KT, NT, GT_BLK, CMAX]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tilize.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

template <MathFidelity F, uint32_t TR = 0>
inline void mmfb_init(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t rt, uint32_t kt) {
    state_configure(in1, in0, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, TR, ct, rt, kt)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, TR, ct, rt)));
}
template <MathFidelity F>
inline void mmfb(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct, uint32_t rt, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, rt, kt)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, ct, rt)));
}

constexpr uint32_t cb_w = 0, cb_a = 2, cb_ctl = 5, cb_out = 16, cb_rm = 29;

inline uint32_t ctl_pop_word(CircularBuffer& cct) {
    cct.wait_front(1);
    uint32_t v = 0;
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_ctl).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        v = p[0];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, v);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, v);
    }));
    MATH(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    PACK(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    cct.pop_front(1);
    return v;
}

#ifdef PFG_HIFI2
constexpr MathFidelity MF = MathFidelity::HiFi2;
#else
constexpr MathFidelity MF = MathFidelity::LoFi;
#endif

void kernel_main() {
    constexpr uint32_t KT      = get_compile_time_arg_val(0);
    constexpr uint32_t GT_BLK  = get_compile_time_arg_val(2);
    constexpr uint32_t CMAX    = get_compile_time_arg_val(3);
    constexpr uint32_t NSTRIPS = KT / GT_BLK;
    constexpr uint32_t PAIR_T  = 2 * KT;
    constexpr uint32_t RBLK    = 4;  // 2x4 = 8/8 DEST!

    CircularBuffer cct(cb_ctl), cw(cb_w), ca(cb_a), co(cb_out), crm(cb_rm);
    compute_kernel_hw_startup(cb_a, cb_w);

    while (true) {
        const uint32_t mt = ctl_pop_word(cct);
        if (mt == 0) break;

        const uint32_t c  = (mt >> 12) & 15;
        const uint32_t pg = ((mt >> 28) & 15) + 1;

        reconfig_data_format_srca(cb_rm);
        pack_reconfig_data_format(cb_a);
        tilize_init(cb_rm, GT_BLK, cb_a);
        const uint32_t total_s = c * NSTRIPS;
        for (uint32_t s = 0; s < total_s; s++) {
            crm.wait_front(GT_BLK);
            ca.reserve_back(GT_BLK);
            tilize_block(cb_rm, GT_BLK, cb_a);
            ca.push_back(GT_BLK);
            crm.pop_front(GT_BLK);
        }
        if (c < CMAX) {
            ca.reserve_back((CMAX - c) * KT);
            ca.push_back((CMAX - c) * KT);
        }
        tilize_uninit(cb_rm, cb_a);
        ca.wait_front(CMAX * KT);

        reconfig_data_format(cb_w, cb_a);
        pack_reconfig_data_format(cb_out);
        for (uint32_t dp = 0; dp < pg; dp++) {
            cw.wait_front(PAIR_T);
            for (uint32_t r0 = 0; r0 < c; r0 += RBLK) {
                const uint32_t b = (c - r0) < RBLK ? (c - r0) : RBLK;
                const uint32_t abase = r0 * KT;
                mmfb_init<MF, 1>(cb_a, cb_w, 2, b, KT);
                tile_regs_acquire();
                for (uint32_t k = 0; k < KT; k++) {
                    mmfb<MF>(cb_a, cb_w, abase + k, 2 * k, 0, 2, b, KT);
                }
                silu_tile_init();
                for (uint32_t j = 0; j < b; j++) silu_tile(2 * j);
                mul_binary_tile_init();
                for (uint32_t j = 0; j < b; j++) mul_binary_tile(2 * j, 2 * j + 1, 2 * j);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < b; j++) {
                    co.reserve_back(1);
                    pack_tile(2 * j, cb_out);
                    co.push_back(1);
                }
                tile_regs_release();
            }
            cw.pop_front(PAIR_T);
        }
        ca.pop_front(CMAX * KT);
    }
}
