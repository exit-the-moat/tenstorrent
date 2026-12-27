// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// gdn_turbo_scan_rx.cpp: Lean receiver reader for GdnTurboFused (NP=2 or 4, NS=1 or 2, NBUF=NP).
// Loads initial state S slice [KT, VT] at v_off (or zeroes in L1 when HAS_INIT_STATE=0) + eye once,
// then streams the 7 hand-off CBs from NP producers and credits them upon cb_done!

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#ifdef GDN_TURBO_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define TURBO_ZONE(name) DeviceZoneScopedN(name)
#else
#define TURBO_ZONE(name)
#endif

constexpr uint32_t cb_Tinv = 13, cb_vbeta = 14, cb_nkd = 18, cb_qdecay = 19;
constexpr uint32_t cb_intra = 20, cb_dl = 22, cb_kdec_t = 24;
constexpr uint32_t cb_S = 0, cb_eye = 3, cb_done = 25;

void kernel_main() {
    constexpr uint32_t KT             = get_compile_time_arg_val(0); // 4
    constexpr uint32_t VT             = get_compile_time_arg_val(1); // local V tiles (4 or 2)
    constexpr uint32_t HAS_INIT_STATE = get_compile_time_arg_val(2); // 0 or 1
    constexpr uint32_t SEM_CREDIT     = get_compile_time_arg_val(3); // 0
    constexpr uint32_t SEM_VALID0     = get_compile_time_arg_val(4); // 1 (valid[p] = SEM_VALID0 + p)
    constexpr uint32_t NP             = get_compile_time_arg_val(5); // 2 or 4 (power of 2)
    constexpr uint32_t VT_FULL        = get_compile_time_arg_val(6); // full head V tiles (4)
    constexpr auto s0_a = TensorAccessorArgs<7>();
    constexpr auto ct_a = TensorAccessorArgs<s0_a.next_compile_time_args_offset()>();

    const uint32_t s0_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ct_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t NC    = get_arg_val<uint32_t>(0);
    const uint32_t h     = get_arg_val<uint32_t>(1);
    const uint32_t v_off = get_arg_val<uint32_t>(2);

    constexpr uint32_t TB_F32 = 4096;
    constexpr uint32_t KV     = KT * VT;

    const auto s0 = TensorAccessor(s0_a, s0_addr, TB_F32);
    const auto ct = TensorAccessor(ct_a, ct_addr, TB_F32);

    CircularBuffer cS(cb_S), ceye(cb_eye), cdone(cb_done);
    CircularBuffer cvb(cb_vbeta), ctinv(cb_Tinv), cnkd(cb_nkd), cintra(cb_intra);
    CircularBuffer cqd(cb_qdecay), ckdt(cb_kdec_t), cdl(cb_dl);

    ceye.reserve_back(1);
    noc_async_read(ct.get_noc_addr(0), ceye.get_write_ptr(), TB_F32);
    cS.reserve_back(KV);
    const uint32_t sp = cS.get_write_ptr();
    if constexpr (HAS_INIT_STATE) {
        const uint32_t s_base = h * KT * VT_FULL + v_off;
        for (uint32_t kt = 0; kt < KT; kt++) {
            for (uint32_t vt = 0; vt < VT; vt++) {
                noc_async_read(s0.get_noc_addr(s_base + kt * VT_FULL + vt),
                               sp + (kt * VT + vt) * TB_F32, TB_F32);
            }
        }
    } else {
        uint32_t* s32 = reinterpret_cast<uint32_t*>(sp);
        for (uint32_t i = 0; i < KV * 1024; i++) s32[i] = 0u;
    }
    noc_async_read_barrier();
    ceye.push_back(1);
    cS.push_back(KV);

    volatile tt_l1_ptr uint32_t* valid[NP];
    uint64_t prod_cred[NP];
    const uint32_t sem_cred_l1 = get_semaphore(SEM_CREDIT);
    for (uint32_t p = 0; p < NP; p++) {
        valid[p] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_VALID0 + p));
        const uint32_t px = get_arg_val<uint32_t>(3 + 2 * p);
        const uint32_t py = get_arg_val<uint32_t>(4 + 2 * p);
        prod_cred[p] = get_noc_addr(px, py, sem_cred_l1);
    }

    constexpr uint32_t MASK = NP - 1u;
    for (uint32_t c = 0; c < NC; c++) {
        const uint32_t s = c & MASK;
        {
            TURBO_ZONE("rx_wait_valid");
            noc_semaphore_wait(valid[s], 1);
            noc_semaphore_set(valid[s], 0);
        }
        cvb.reserve_back(VT);    cvb.push_back(VT);
        ctinv.reserve_back(1);   ctinv.push_back(1);
        cnkd.reserve_back(KT);   cnkd.push_back(KT);
        cintra.reserve_back(1);  cintra.push_back(1);
        cqd.reserve_back(KT);    cqd.push_back(KT);
        ckdt.reserve_back(KT);   ckdt.push_back(KT);
        cdl.reserve_back(1);     cdl.push_back(1);

        if (c >= 1) {
            const uint32_t d = c - 1;
            {
                TURBO_ZONE("rx_wait_done");
                cdone.wait_front(1);
                cdone.pop_front(1);
            }
            if (d + NP < NC) {
                noc_semaphore_inc(prod_cred[d & MASK], 1);
            }
        }
    }
    if (NC >= 1) {
        cdone.wait_front(1);
        cdone.pop_front(1);
    }
    noc_async_atomic_barrier();
}
