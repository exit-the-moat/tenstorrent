// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_idx_score_reader.cpp v2: 110-core balanced (greedy rt-list!) fused QSA indexer score reader.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t IDXH = get_compile_time_arg_val(0);
    constexpr auto qi_a = TensorAccessorArgs<1>();
    constexpr auto kc_a = TensorAccessorArgs<qi_a.next_compile_time_args_offset()>();
#ifdef QSA_IDX_SP2
    constexpr auto cd_a = TensorAccessorArgs<kc_a.next_compile_time_args_offset()>();
#endif

    const uint32_t qi_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t kc_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t qi_rt_tot  = get_common_arg_val<uint32_t>(2);
    const uint32_t qi_rt_off  = get_common_arg_val<uint32_t>(3);
    const uint32_t kc_rt_base = get_common_arg_val<uint32_t>(4);
    const uint32_t start_m    = get_common_arg_val<uint32_t>(5);
    const uint32_t Ct         = get_common_arg_val<uint32_t>(6);

    const uint32_t nrt = get_arg_val<uint32_t>(0);
    if (nrt == 0) return;

    constexpr uint32_t cb_qi = 0;
    constexpr uint32_t cb_kc = 1;
    const uint32_t pg = get_tile_size(cb_qi);

    const auto qi_acc = TensorAccessor(qi_a, qi_addr, pg);
    const auto kc_acc = TensorAccessor(kc_a, kc_addr, pg);

#ifdef QSA_IDX_SP2
    const auto cd_acc = TensorAccessor(cd_a, get_common_arg_val<uint32_t>(7), 64);
    cb_reserve_back(20, 1);
    const uint32_t cd_l1 = get_write_ptr(20);
    noc_async_read(cd_acc.get_noc_addr(0), cd_l1, 64);
    noc_async_read_barrier();
    asm volatile("fence" ::: "memory");
    const uint32_t card = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cd_l1);
#endif

    for (uint32_t i = 0; i < nrt; i++) {
#ifdef QSA_IDX_SP2
        const uint32_t packed = get_arg_val<uint32_t>(1 + i);
        const uint32_t lt    = packed & 0xFFu;
        const uint32_t ct_lo = (packed >> 8) & 0xFFu;
        const uint32_t ct_hi = (packed >> 16) & 0xFFu;
        const uint32_t rt    = (lt << 1) + card;
#else
        const uint32_t rt    = get_arg_val<uint32_t>(1 + i);
        const uint32_t ct_lo = 0u;
        const uint32_t ct_hi = Ct;
#endif
        const uint32_t max_p = start_m + (rt << 5) + 31u;
        const uint32_t max_nb = (max_p + 1u) >> 2;
        uint32_t ct_act = (max_nb + 31u) >> 5;
        if (ct_act > Ct) ct_act = Ct;
        const uint32_t ct_end = (ct_hi < ct_act) ? ct_hi : ct_act;
        if (ct_lo >= ct_end) continue;
        const uint32_t ct_pairs = (ct_end - ct_lo + 1u) >> 1;

        cb_reserve_back(cb_qi, IDXH * 4);
        const uint32_t qip = get_write_ptr(cb_qi);
        for (uint32_t h = 0; h < IDXH; h++) {
            const uint32_t base = (h * qi_rt_tot + qi_rt_off + rt) * 4;
            for (uint32_t k = 0; k < 4; k++) {
                noc_async_read_page(base + k, qi_acc, qip + (h * 4 + k) * pg);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_qi, IDXH * 4);

        for (uint32_t cp = 0; cp < ct_pairs; cp++) {
            const uint32_t ct0 = ct_lo + (cp << 1);
            const uint32_t ct1 = (ct0 + 1u < ct_end) ? (ct0 + 1u) : ct0;
            cb_reserve_back(cb_kc, 8);
            const uint32_t kcp = get_write_ptr(cb_kc);
            const uint32_t b0 = (kc_rt_base + ct0) * 4;
            const uint32_t b1 = (kc_rt_base + ct1) * 4;
            for (uint32_t k = 0; k < 4; k++) noc_async_read_page(b0 + k, kc_acc, kcp + k * pg);
            for (uint32_t k = 0; k < 4; k++) noc_async_read_page(b1 + k, kc_acc, kcp + (4 + k) * pg);
            noc_async_read_barrier();
            cb_push_back(cb_kc, 8);
        }
    }
}
