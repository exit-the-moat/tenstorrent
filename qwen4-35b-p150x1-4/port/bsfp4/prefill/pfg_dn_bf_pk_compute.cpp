// SPDX-License-Identifier: Apache-2.0
// pfg_dn_rm_bf_compute.cpp: ZERO-decode 8-DEST (fp32_dest_acc_en=False!) 1x8 block matmul + pack_untilize<8, SW>!
// CTAs: [KT, NT, SW, CMAX]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack_untilize.h"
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

constexpr uint32_t cb_w = 0, cb_a = 2, cb_ctl = 5, cb_out = 16, cb_strip = 28;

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

#ifdef PFG_HIFI2
constexpr MathFidelity MF = MathFidelity::HiFi2;
#else
constexpr MathFidelity MF = MathFidelity::LoFi;
#endif

void kernel_main() {
    constexpr uint32_t KT   = get_compile_time_arg_val(0);
    constexpr uint32_t SW   = get_compile_time_arg_val(2);
    constexpr uint32_t CMAX = get_compile_time_arg_val(3);
    constexpr uint32_t RBLK = 8;
    constexpr uint32_t UBLK = (SW >= 8) ? 8 : 4;

    CircularBuffer cct(cb_ctl);
    cct.wait_front(1);
    const uint32_t nj = ctl_get(0);
    if (nj == 0) {
        cct.pop_front(1);
        return;
    }
    CircularBuffer cw(cb_w), ca(cb_a), co(cb_out), cst(cb_strip);
    compute_kernel_hw_startup(cb_a, cb_w);

    bool have_a = false;
    for (uint32_t q = 0; q < nj; q++) {
        const uint32_t mt = ctl_get(1 + q);
        const uint32_t c = (mt >> 12) & 15;
        if ((mt >> 30) & 1) {
            if (have_a) ca.pop_front(CMAX * KT);
            have_a = false;
        }
        if (!have_a) {
            ca.wait_front(CMAX * KT);
            have_a = true;
        }

        cst.reserve_back(CMAX * SW);
        pack_reconfig_data_format(cb_strip);
        reconfig_data_format(cb_w, cb_a);
        for (uint32_t dp = 0; dp < SW; dp++) {
            cw.wait_front(KT);
            for (uint32_t r0 = 0; r0 < c; r0 += RBLK) {
                const uint32_t b = (c - r0) < RBLK ? (c - r0) : RBLK;
                const uint32_t abase = r0 * KT;
                mmfb_init<MF, 1>(cb_a, cb_w, 1, b, KT);
                tile_regs_acquire();
                for (uint32_t k = 0; k < KT; k++) mmfb<MF>(cb_a, cb_w, abase + k, k, 0, 1, b, KT);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < b; j++) pack_tile<true>(j, cb_strip, (r0 + j) * SW + dp);
                tile_regs_release();
            }
            cw.pop_front(KT);
        }
        cst.push_back(CMAX * SW);

        reconfig_data_format_srca(cb_strip);
        pack_reconfig_data_format(cb_out);
        pack_untilize_init<UBLK, SW>(cb_strip, cb_out);
        for (uint32_t r = 0; r < c; r++) {
            co.reserve_back(SW);
            for (uint32_t b = 0; b < SW / UBLK; b++) {
                cst.wait_front(UBLK);
                pack_untilize_block<UBLK, SW>(cb_strip, 1, cb_out, b);
                cst.pop_front(UBLK);
            }
            co.push_back(SW);
        }
        if (c < CMAX) {
            cst.wait_front((CMAX - c) * SW);
            cst.pop_front((CMAX - c) * SW);
        }
        pack_untilize_uninit(cb_out);
    }
    if (have_a) ca.pop_front(CMAX * KT);
    cct.pop_front(1);
}
