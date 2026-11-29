// SPDX-License-Identifier: Apache-2.0
// ink2-small: MoE tail as a phase of the persistent MoE program, compute (tail_compute.cpp logic, CB ids as
// tailp_dm.hpp: the 8 fp32 row inputs in TH, input q tile k at page q*n + k).
#pragma once
#include "api/compute/matmul.h"
constexpr uint32_t TD = 12, TW = 13, TH = 17, TXB = 18, TMO = 19, TO = 20, TXF = 21;

// the program's fidelity is the experts' (HiFi2); the combine runs at HiFi4 like the standalone tail (bitwise same)
inline void mm_init_hf4(uint32_t in0, uint32_t in1) {
    state_configure(in1, in0, __builtin_LINE());
    MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE>(in0, in1, 0)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0)));
}
inline void mm_hf4(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1)));
    MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE>(dst)));
}

inline void tcp(uint32_t cb, uint32_t t, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
    copy_tile(cb, t, dst);
}

inline void tail_compute_phase(uint32_t n) {
    // H tile k: h1 = TH[k], h2 = TH[n+k], h3 = TH[2n+k], T0..T3 = TH[3n+k..6n+k], resid = TH[7n+k]
    compute_kernel_hw_startup(TW, TD, TXB);
    CircularBuffer cd(TD), cw(TW), chh(TH), cxb(TXB), cmo(TMO), co(TO), cxf(TXF);
    cw.wait_front(1);
    cd.wait_front(n);
#ifdef BS_TAILP_C
    for (uint32_t k = 0; k < n; k++) {   // ink2: the combine only (-> TXB as the full tail), then copied to TO
        reconfig_data_format<SrcOrder::Reverse>(TW, TD);
        mm_init_hf4(TW, TD);
        cxb.reserve_back(1);
        tile_regs_acquire();
        mm_hf4(TW, TD, 0, k, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(TXB);
        pack_tile(0, TXB);
        tile_regs_release();
        cxb.push_back(1);

        cxb.wait_front(1);
        co.reserve_back(1);
        tile_regs_acquire();
        tcp(TXB, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(TO);
        pack_tile(0, TO);
        tile_regs_release();
        co.push_back(1);
        cxb.pop_front(1);
    }
    chh.wait_front(8 * n);
    chh.pop_front(8 * n);
    cd.pop_front(n);
    cw.pop_front(1);
    return;
#endif
    chh.wait_front(8 * n);
    for (uint32_t k = 0; k < n; k++) {
        reconfig_data_format<SrcOrder::Reverse>(TW, TD);
        mm_init_hf4(TW, TD);
        cxb.reserve_back(1);
        tile_regs_acquire();
        mm_hf4(TW, TD, 0, k, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(TXB);
        pack_tile(0, TXB);
        tile_regs_release();
        cxb.push_back(1);

        cxb.wait_front(1);
        cmo.reserve_back(1);
        cxf.reserve_back(1);
        tile_regs_acquire();
        tcp(TXB, 0, 0);
        tcp(TXB, 0, 3);
        tcp(TH, 6 * n + k, 1);   // T3 (current)
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        for (uint32_t lag = 1; lag <= 3; lag++) {   // h_lag * T_{3-lag}
            tcp(TH, (lag - 1) * n + k, 1);
            tcp(TH, (3 + 3 - lag) * n + k, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(TMO);
        pack_tile(0, TMO);
        pack_reconfig_data_format(TXF);
        pack_tile(3, TXF);
        tile_regs_release();
        cmo.push_back(1);
        cxf.push_back(1);
        cxb.pop_front(1);

        cmo.wait_front(1);
        co.reserve_back(1);
        tile_regs_acquire();
        tcp(TMO, 0, 0);
        tcp(TH, 7 * n + k, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(TO);
        pack_tile(0, TO);
        tile_regs_release();
        co.push_back(1);
        cmo.pop_front(1);
    }
    cd.pop_front(n);
    cw.pop_front(1);
    chh.pop_front(8 * n);
}
