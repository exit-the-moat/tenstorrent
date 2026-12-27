// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// gdn_turbo_prep_tx.cpp: Producer NoC writer for GdnTurboFused (NP=2 or 4, NS=1 or 2, NBUF=NP).
// Producer p in [0..NP-1] owns chunks c = p, p+NP, ... and writes to receiver(s)' slot p!
// When NS=2 (HV=16 TP=2), V tiles [0..VT/2-1] go to rcv0 and [VT/2..VT-1] go to rcv1.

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

void kernel_main() {
    constexpr uint32_t KT         = get_compile_time_arg_val(0); // 4
    constexpr uint32_t VT         = get_compile_time_arg_val(1); // 4 (full head)
    constexpr uint32_t SEM_CREDIT = get_compile_time_arg_val(2); // 0 (init=NS)
    constexpr uint32_t SEM_VALID0 = get_compile_time_arg_val(3); // 1 (init=0), valid[p] = SEM_VALID0 + p
    constexpr uint32_t NS         = get_compile_time_arg_val(4); // 1 or 2 scan cores per head
    constexpr uint32_t VT_S       = VT / NS;

    const uint32_t NC     = get_arg_val<uint32_t>(0);
    const uint32_t NP     = get_arg_val<uint32_t>(1);
    const uint32_t p      = get_arg_val<uint32_t>(2); // 0..NP-1 -> receiver slot p!
    const uint32_t rcv0_x = get_arg_val<uint32_t>(3);
    const uint32_t rcv0_y = get_arg_val<uint32_t>(4);
    uint32_t rcv1_x = 0, rcv1_y = 0;
    if constexpr (NS == 2) {
        rcv1_x = get_arg_val<uint32_t>(5);
        rcv1_y = get_arg_val<uint32_t>(6);
    }

    constexpr uint32_t TB = 4096;
    const uint32_t sem_credit_addr = get_semaphore(SEM_CREDIT);
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_credit_addr);
    const uint32_t rcv_valid_l1 = get_semaphore(SEM_VALID0 + p);
    const uint64_t rcv0_valid_noc = get_noc_addr(rcv0_x, rcv0_y, rcv_valid_l1);
    const uint64_t rcv1_valid_noc = (NS == 2) ? get_noc_addr(rcv1_x, rcv1_y, rcv_valid_l1) : 0ull;

    // Union-declared hand-off CB bases are identical on producer & receiver!
    const uint32_t dst_vbeta  = get_read_ptr(cb_vbeta)  + p * VT_S * TB;
    const uint32_t dst_Tinv   = get_read_ptr(cb_Tinv)   + p * 1  * TB;
    const uint32_t dst_nkd    = get_read_ptr(cb_nkd)    + p * KT * TB;
    const uint32_t dst_intra  = get_read_ptr(cb_intra)  + p * 1  * TB;
    const uint32_t dst_qdecay = get_read_ptr(cb_qdecay) + p * KT * TB;
    const uint32_t dst_kdec_t = get_read_ptr(cb_kdec_t) + p * KT * TB;
    const uint32_t dst_dl     = get_read_ptr(cb_dl)     + p * 1  * TB;

    CircularBuffer cvb(cb_vbeta), ctinv(cb_Tinv), cnkd(cb_nkd), cintra(cb_intra);
    CircularBuffer cqd(cb_qdecay), ckdt(cb_kdec_t), cdl(cb_dl);

    for (uint32_t c = p; c < NC; c += NP) {
        {
            TURBO_ZONE("tx_wait_cb");
            cvb.wait_front(VT);
            ctinv.wait_front(1);
            cnkd.wait_front(KT);
            cintra.wait_front(1);
            cqd.wait_front(KT);
            ckdt.wait_front(KT);
            cdl.wait_front(1);
        }
        {
            TURBO_ZONE("tx_wait_credit");
            noc_semaphore_wait(credit, NS);
            noc_semaphore_set(credit, 0);
        }
        {
            TURBO_ZONE("tx_send");
            const uint32_t p_vb    = cvb.get_read_ptr();
            const uint32_t p_tinv  = ctinv.get_read_ptr();
            const uint32_t p_nkd   = cnkd.get_read_ptr();
            const uint32_t p_intra = cintra.get_read_ptr();
            const uint32_t p_qd    = cqd.get_read_ptr();
            const uint32_t p_kdt   = ckdt.get_read_ptr();
            const uint32_t p_dl    = cdl.get_read_ptr();

            noc_async_write(p_vb,    get_noc_addr(rcv0_x, rcv0_y, dst_vbeta),  VT_S * TB);
            noc_async_write(p_tinv,  get_noc_addr(rcv0_x, rcv0_y, dst_Tinv),   1    * TB);
            noc_async_write(p_nkd,   get_noc_addr(rcv0_x, rcv0_y, dst_nkd),    KT   * TB);
            noc_async_write(p_intra, get_noc_addr(rcv0_x, rcv0_y, dst_intra),  1    * TB);
            noc_async_write(p_qd,    get_noc_addr(rcv0_x, rcv0_y, dst_qdecay), KT   * TB);
            noc_async_write(p_kdt,   get_noc_addr(rcv0_x, rcv0_y, dst_kdec_t), KT   * TB);
            noc_async_write(p_dl,    get_noc_addr(rcv0_x, rcv0_y, dst_dl),     1    * TB);
            if constexpr (NS == 2) {
                noc_async_write(p_vb + VT_S * TB, get_noc_addr(rcv1_x, rcv1_y, dst_vbeta),  VT_S * TB);
                noc_async_write(p_tinv,           get_noc_addr(rcv1_x, rcv1_y, dst_Tinv),   1    * TB);
                noc_async_write(p_nkd,            get_noc_addr(rcv1_x, rcv1_y, dst_nkd),    KT   * TB);
                noc_async_write(p_intra,          get_noc_addr(rcv1_x, rcv1_y, dst_intra),  1    * TB);
                noc_async_write(p_qd,             get_noc_addr(rcv1_x, rcv1_y, dst_qdecay), KT   * TB);
                noc_async_write(p_kdt,            get_noc_addr(rcv1_x, rcv1_y, dst_kdec_t), KT   * TB);
                noc_async_write(p_dl,             get_noc_addr(rcv1_x, rcv1_y, dst_dl),     1    * TB);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(rcv0_valid_noc, 1);
            if constexpr (NS == 2) {
                noc_semaphore_inc(rcv1_valid_noc, 1);
            }
        }
        cvb.pop_front(VT);
        ctinv.pop_front(1);
        cnkd.pop_front(KT);
        cintra.pop_front(1);
        cqd.pop_front(KT);
        ckdt.pop_front(KT);
        cdl.pop_front(1);
    }
    noc_async_atomic_barrier();
}
