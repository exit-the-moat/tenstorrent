// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// blk2mask_b4_dm.cpp v2: 96-110 core dual-DM bfloat4_b mask builder (general shapes).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static constexpr uint32_t PAIR_LUT[4] = {
    0xFFFFFFFFu,
    0xFFFF0000u,
    0x0000FFFFu,
    0x00000000u,
};

FORCE_INLINE void fill_tile_b4(
    uint8_t* tile_u8,
    const uint32_t* bm,
    uint32_t r0_global,
    uint32_t ct,
    uint32_t b_lo,
    uint32_t bm_w) {
    const uint32_t c0 = ct << 5;
    const uint32_t rel_b0 = (ct << 3) - b_lo;
    const uint32_t w_idx0 = rel_b0 >> 5;
    const uint32_t sh0 = rel_b0 & 31u;
    const uint32_t sh1 = sh0 + 4u;

    uint8_t* exps = tile_u8;
    uint32_t* nib_u32 = reinterpret_cast<uint32_t*>(tile_u8 + 64);

    for (uint32_t fh = 0; fh < 2; fh++) {
        const uint32_t r_base = fh << 4;
        const uint32_t f0 = fh << 1;
        const uint32_t f1 = f0 + 1u;
        uint8_t* e0 = exps + (f0 << 4);
        uint8_t* e1 = exps + (f1 << 4);
        uint32_t* d0_base = nib_u32 + (f0 << 5);
        uint32_t* d1_base = nib_u32 + (f1 << 5);

        for (uint32_t lr = 0; lr < 16; lr++) {
            const uint32_t ri = r_base + lr;
            const uint32_t word = bm[ri * bm_w + w_idx0];
            const uint32_t m0 = (word >> sh0) & 0xFu;
            const uint32_t m1 = (word >> sh1) & 0xFu;
            e0[lr] = (m0 == 0xFu) ? 0x00u : 0x9Du;
            e1[lr] = (m1 == 0xFu) ? 0x00u : 0x9Du;
            uint32_t* d0 = d0_base + (lr << 1);
            uint32_t* d1 = d1_base + (lr << 1);
            d0[0] = PAIR_LUT[m0 & 3u];
            d0[1] = PAIR_LUT[m0 >> 2];
            d1[0] = PAIR_LUT[m1 & 3u];
            d1[1] = PAIR_LUT[m1 >> 2];
        }
    }

    if (c0 + 31u >= r0_global) {
        uint8_t* nib_u8 = tile_u8 + 64;
        for (uint32_t ri = 0; ri < 32; ri++) {
            const uint32_t p = r0_global + ri;
            const uint32_t t_lo = ((p + 1u) >> 2) << 2;
            if (t_lo <= p && p >= c0 && t_lo <= c0 + 31u) {
                const uint32_t fh = ri >> 4;
                const uint32_t lr = ri & 15u;
                for (uint32_t col = t_lo; col <= p; col++) {
                    if (col >= c0 && col < c0 + 32u) {
                        const uint32_t lc = col - c0;
                        const uint32_t fc = lc >> 4;
                        const uint32_t lc16 = lc & 15u;
                        const uint32_t face = (fh << 1) + fc;
                        const uint32_t boff = (face << 7) + (lr << 3) + (lc16 >> 1);
                        uint8_t cur = nib_u8[boff];
                        if ((lc16 & 1u) == 0u) cur &= 0xF0u;
                        else                   cur &= 0x0Fu;
                        nib_u8[boff] = cur;
                    }
                }
            }
        }
    }
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t TOPB = get_compile_time_arg_val(1);
    constexpr uint32_t BM_W = get_compile_time_arg_val(2);
    constexpr auto tb_a  = TensorAccessorArgs<3>();
    constexpr auto out_a = TensorAccessorArgs<tb_a.next_compile_time_args_offset()>();

    const uint32_t tb_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t start    = get_common_arg_val<uint32_t>(2);
    const uint32_t tb_row0  = get_common_arg_val<uint32_t>(3);
    const uint32_t Ct       = get_common_arg_val<uint32_t>(4);

    const uint32_t rt0   = get_arg_val<uint32_t>(0);
    const uint32_t nrt   = get_arg_val<uint32_t>(1);
    const uint32_t ct_lo = get_arg_val<uint32_t>(2);
    const uint32_t ct_hi = get_arg_val<uint32_t>(3);
    const uint32_t my_x  = get_arg_val<uint32_t>(4);
    const uint32_t my_y  = get_arg_val<uint32_t>(5);
    if (nrt == 0 || ct_lo >= ct_hi) return;

    constexpr uint32_t TILE_B4 = 576;

    const uint32_t bm_addr = get_write_ptr(1);
    uint32_t* bm = reinterpret_cast<uint32_t*>(bm_addr);
    const uint32_t my_sem_id   = ROLE == 0 ? 0 : 1;
    const uint32_t peer_sem_id = ROLE == 0 ? 1 : 0;
    volatile tt_l1_ptr uint32_t* peer_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(peer_sem_id));

    const auto tb  = TensorAccessor(tb_a,  tb_addr,  TOPB * 4);
    const auto out = TensorAccessor(out_a, out_addr, TILE_B4);

    const uint32_t tb_base = get_write_ptr(0) + (ROLE * 16u) * (TOPB * 4u);
    const uint32_t tbase = get_write_ptr(ROLE == 0 ? 2 : 3);
    const uint32_t full_mask_addr = tbase + 4u * TILE_B4;
    {
        uint32_t* fm = reinterpret_cast<uint32_t*>(full_mask_addr);
        for (uint32_t i = 0; i < 16; i++) fm[i] = 0x9D9D9D9Du;
        for (uint32_t i = 16; i < 144; i++) fm[i] = 0xFFFFFFFFu;
    }

    const uint32_t ri_lo = ROLE * 16u;
    const uint32_t b_lo = ((ct_lo << 3) & ~31u);
    const uint32_t b_hi = (ct_hi << 3);
    const uint32_t b_span = b_hi - b_lo;
    const uint32_t active_w = (b_span + 31u) >> 5;

    for (uint32_t rti = 0; rti < nrt; rti++) {
        const uint32_t rt = rt0 + rti;
        const uint32_t r0 = rt << 5;
        const uint32_t r0_global = start + r0;

        const bool need_bm = ((ct_lo << 5) <= (r0_global + 31u));
        if (need_bm) {
            for (uint32_t k = 0; k < 16; k++) {
                noc_async_read(tb.get_noc_addr(tb_row0 + r0 + ri_lo + k), tb_base + k * (TOPB * 4u), TOPB * 4u);
            }
            for (uint32_t k = 0; k < 16; k++) {
                uint32_t* rbm = bm + (ri_lo + k) * BM_W;
                for (uint32_t w = 0; w < active_w; w++) rbm[w] = 0u;
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            for (uint32_t k = 0; k < 16; k++) {
                const uint32_t ri = ri_lo + k;
                const uint32_t p = r0_global + ri;
                const uint32_t nb_p = (p + 1u) >> 2;
                uint32_t* row_bm = bm + ri * BM_W;
                if (nb_p <= TOPB) {
                    const uint32_t lim = (nb_p < b_hi) ? nb_p : b_hi;
                    if (lim > b_lo) {
                        const uint32_t cnt = lim - b_lo;
                        const uint32_t full_w = cnt >> 5;
                        for (uint32_t w = 0; w < full_w; w++) row_bm[w] = 0xFFFFFFFFu;
                        const uint32_t rem = cnt & 31u;
                        if (rem) row_bm[full_w] = (1u << rem) - 1u;
                    }
                } else {
                    const uint32_t* ids = reinterpret_cast<const uint32_t*>(tb_base + k * (TOPB * 4u));
                    const uint32_t hi_eff = (nb_p < b_hi) ? nb_p : b_hi;
                    if (hi_eff > b_lo) {
                        const uint32_t sp = hi_eff - b_lo;
                        for (uint32_t i = 0; i < TOPB; i += 4) {
                            uint32_t d0 = ids[i]     - b_lo;
                            uint32_t d1 = ids[i + 1] - b_lo;
                            uint32_t d2 = ids[i + 2] - b_lo;
                            uint32_t d3 = ids[i + 3] - b_lo;
                            if (d0 < sp) row_bm[d0 >> 5] |= (1u << (d0 & 31u));
                            if (d1 < sp) row_bm[d1 >> 5] |= (1u << (d1 & 31u));
                            if (d2 < sp) row_bm[d2 >> 5] |= (1u << (d2 & 31u));
                            if (d3 < sp) row_bm[d3 >> 5] |= (1u << (d3 & 31u));
                        }
                    }
                }
            }
            noc_semaphore_inc(get_noc_addr(my_x, my_y, get_semaphore(my_sem_id)), 1);
            noc_async_atomic_barrier();
            noc_semaphore_wait(peer_sem, 1);
            noc_semaphore_set(peer_sem, 0);
            invalidate_l1_cache();
        }

        const uint32_t tile_row_off = rt * Ct;
        uint32_t slot = 0;
        for (uint32_t ct = ct_lo + ROLE; ct < ct_hi; ct += 2) {
            if ((ct << 5) > r0_global + 31u) {
                noc_async_write(full_mask_addr, out.get_noc_addr(tile_row_off + ct), TILE_B4);
            } else {
                const uint32_t addr = tbase + slot * TILE_B4;
                fill_tile_b4(reinterpret_cast<uint8_t*>(addr), bm, r0_global, ct, b_lo, BM_W);
                noc_async_write(addr, out.get_noc_addr(tile_row_off + ct), TILE_B4);
                slot = (slot + 1u) & 3u;
                if (slot == 0) noc_async_write_barrier();
            }
        }
        noc_async_write_barrier();

        if (need_bm && rti + 1 < nrt) {
            noc_semaphore_inc(get_noc_addr(my_x, my_y, get_semaphore(my_sem_id)), 1);
            noc_async_atomic_barrier();
            noc_semaphore_wait(peer_sem, 1);
            noc_semaphore_set(peer_sem, 0);
        }
    }
}
