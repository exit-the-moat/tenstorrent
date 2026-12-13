// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_idx_score_writer.cpp v2: 110-core balanced rt-list + 2-tile pop + non-volatile L1 untilize.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static constexpr uint16_t NEG_INF_BF16 = 0xFF80u;
static constexpr uint32_t NEG_INF_PAIR = 0xFF80FF80u;

FORCE_INLINE void untilize_tile_to_buf(
    const uint32_t* t_u32,
    uint32_t* buf_u32,
    uint32_t sub_ct,
    uint32_t r0_global,
    uint32_t b0_col,
    bool check_causal) {
    const uint32_t col_u32_off = sub_ct << 4;
    for (uint32_t lr = 0; lr < 32; lr++) {
        const uint32_t f0_off = ((lr >> 4) << 8) + ((lr & 15u) << 3);
        const uint32_t f1_off = f0_off + 128u;
        uint32_t* dst = buf_u32 + (lr << 6) + col_u32_off;
        const uint32_t* s0 = t_u32 + f0_off;
        const uint32_t* s1 = t_u32 + f1_off;
        dst[0] = s0[0]; dst[1] = s0[1]; dst[2] = s0[2]; dst[3] = s0[3];
        dst[4] = s0[4]; dst[5] = s0[5]; dst[6] = s0[6]; dst[7] = s0[7];
        dst[8] = s1[0]; dst[9] = s1[1]; dst[10] = s1[2]; dst[11] = s1[3];
        dst[12] = s1[4]; dst[13] = s1[5]; dst[14] = s1[6]; dst[15] = s1[7];

        if (check_causal) {
            const uint32_t p = r0_global + lr;
            const uint32_t nb_p = (p + 1u) >> 2;
            if (b0_col + 32u > nb_p) {
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst);
                const uint32_t c_start = (nb_p > b0_col) ? (nb_p - b0_col) : 0u;
                for (uint32_t lc = c_start; lc < 32u; lc++) {
                    dst16[lc] = NEG_INF_BF16;
                }
            }
        }
    }
}

void kernel_main() {
    constexpr auto sc_a = TensorAccessorArgs<0>();
#ifdef QSA_IDX_SP2
    constexpr auto cd_a = TensorAccessorArgs<sc_a.next_compile_time_args_offset()>();
#endif

    const uint32_t sc_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start_m = get_common_arg_val<uint32_t>(1);
    const uint32_t Ct      = get_common_arg_val<uint32_t>(2);

    const uint32_t nrt = get_arg_val<uint32_t>(0);
    if (nrt == 0) return;

    constexpr uint32_t cb_out = 16;
    constexpr uint32_t cb_buf = 17;
    const uint32_t row_bytes = Ct << 6;
    const auto sc_acc = TensorAccessor(sc_a, sc_addr, row_bytes);

#ifdef QSA_IDX_SP2
    const auto cd_acc = TensorAccessor(cd_a, get_common_arg_val<uint32_t>(3), 64);
    cb_reserve_back(21, 1);
    const uint32_t cd_l1 = get_write_ptr(21);
    noc_async_read(cd_acc.get_noc_addr(0), cd_l1, 64);
    noc_async_read_barrier();
    asm volatile("fence" ::: "memory");
    const uint32_t card = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cd_l1);
#endif

    const uint32_t buf0 = get_write_ptr(cb_buf);
    const uint32_t buf1 = buf0 + 8192u;
    const uint32_t ninf_row = buf1 + 8192u;
    {
        uint32_t* np = reinterpret_cast<uint32_t*>(ninf_row);
        for (uint32_t i = 0; i < 64u; i++) np[i] = NEG_INF_PAIR;
    }

    uint32_t bsel = 0;
    for (uint32_t i = 0; i < nrt; i++) {
#ifdef QSA_IDX_SP2
        const uint32_t packed = get_arg_val<uint32_t>(1 + i);
        const uint32_t lt    = packed & 0xFFu;
        const uint32_t ct_lo = (packed >> 8) & 0xFFu;
        const uint32_t ct_hi = (packed >> 16) & 0xFFu;
        const uint32_t g_rt  = (lt << 1) + card;
        const uint32_t r0    = lt << 5;
        const uint32_t r0_global = start_m + (g_rt << 5);
#else
        const uint32_t rt    = get_arg_val<uint32_t>(1 + i);
        const uint32_t ct_lo = 0u;
        const uint32_t ct_hi = Ct;
        const uint32_t r0    = rt << 5;
        const uint32_t r0_global = start_m + r0;
#endif
        const uint32_t max_nb = (r0_global + 32u) >> 2;
        uint32_t ct_act = (max_nb + 31u) >> 5;
        if (ct_act > Ct) ct_act = Ct;

        for (uint32_t ct0 = ct_lo; ct0 < ct_hi; ct0 += 4) {
            const uint32_t n_ct = (ct_hi - ct0) < 4u ? (ct_hi - ct0) : 4u;
            const uint32_t chunk_bytes = n_ct << 6;
            const uint32_t byte_off = ct0 << 6;

            if (ct0 >= ct_act) {
                for (uint32_t lr = 0; lr < 32; lr++) {
                    noc_async_write(ninf_row, sc_acc.get_noc_addr(r0 + lr, byte_off), chunk_bytes);
                }
                noc_async_write_barrier();
            } else {
                const uint32_t baddr = (bsel & 1u) ? buf1 : buf0;
                uint32_t* bu32 = reinterpret_cast<uint32_t*>(baddr);
                for (uint32_t sub = 0; sub < n_ct; sub += 2) {
                    const uint32_t ct = ct0 + sub;
                    if (ct < ct_act) {
                        cb_wait_front(cb_out, 2);
                        invalidate_l1_cache();
                        const uint32_t rptr = get_read_ptr(cb_out);
                        const uint32_t* t0 = reinterpret_cast<const uint32_t*>(rptr);
                        const uint32_t* t1 = reinterpret_cast<const uint32_t*>(rptr + 2048u);
                        const uint32_t b0_col = ct << 5;
                        const bool m0 = ((b0_col + 32u) > ((r0_global + 1u) >> 2));
                        untilize_tile_to_buf(t0, bu32, sub, r0_global, b0_col, m0);
                        if (sub + 1u < n_ct) {
                            if (ct + 1u < ct_act) {
                                const uint32_t b1_col = (ct + 1u) << 5;
                                const bool m1 = ((b1_col + 32u) > ((r0_global + 1u) >> 2));
                                untilize_tile_to_buf(t1, bu32, sub + 1u, r0_global, b1_col, m1);
                            } else {
                                const uint32_t col_off = (sub + 1u) << 4;
                                for (uint32_t lr = 0; lr < 32; lr++) {
                                    uint32_t* dst = bu32 + (lr << 6) + col_off;
                                    for (uint32_t j = 0; j < 16; j++) dst[j] = NEG_INF_PAIR;
                                }
                            }
                        }
                        cb_pop_front(cb_out, 2);
                    } else {
                        for (uint32_t s = sub; s < sub + 2 && s < n_ct; s++) {
                            const uint32_t col_off = s << 4;
                            for (uint32_t lr = 0; lr < 32; lr++) {
                                uint32_t* dst = bu32 + (lr << 6) + col_off;
                                for (uint32_t j = 0; j < 16; j++) dst[j] = NEG_INF_PAIR;
                            }
                        }
                    }
                }
                noc_async_write_barrier();
                for (uint32_t lr = 0; lr < 32; lr++) {
                    noc_async_write(baddr + (lr << 8), sc_acc.get_noc_addr(r0 + lr, byte_off), chunk_bytes);
                }
                bsel ^= 1u;
            }
        }
        noc_async_write_barrier();
    }
}
