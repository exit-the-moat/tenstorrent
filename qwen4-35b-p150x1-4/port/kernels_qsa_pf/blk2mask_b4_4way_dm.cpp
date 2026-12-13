// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// blk2mask_b4_4way_dm.cpp: Fast 110-core dual-DM bfloat4_b mask builder (4-tile-per-bm-word + 8-slot flushed ring!).
// Supports BOTH unsharded tb_all (SP_PARITY=0) and 2-card even/odd all_gathered tb_all (SP_PARITY=1).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static constexpr uint32_t PAIR_LUT[4] = {
    0xFFFFFFFFu,
    0xFFFF0000u,
    0x0000FFFFu,
    0x00000000u,
};

FORCE_INLINE void patch_causal_diag(uint8_t* tile_u8, uint32_t r0_global, uint32_t c0) {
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

// Fill 4 consecutive ct tiles (4*w .. 4*w+3) from ONE pass over bm[0..31][w] (4x fewer bm loads!)
FORCE_INLINE void fill_4tiles_b4(
    uint8_t* __restrict__ t0,
    uint8_t* __restrict__ t1,
    uint8_t* __restrict__ t2,
    uint8_t* __restrict__ t3,
    const uint32_t* __restrict__ bm_col,
    uint32_t bm_w) {
    uint8_t* e0 = t0; uint32_t* n0 = reinterpret_cast<uint32_t*>(t0 + 64);
    uint8_t* e1 = t1; uint32_t* n1 = reinterpret_cast<uint32_t*>(t1 + 64);
    uint8_t* e2 = t2; uint32_t* n2 = reinterpret_cast<uint32_t*>(t2 + 64);
    uint8_t* e3 = t3; uint32_t* n3 = reinterpret_cast<uint32_t*>(t3 + 64);

    for (uint32_t fh = 0; fh < 2; fh++) {
        const uint32_t r_base = fh << 4;
        const uint32_t f0 = fh << 1;
        const uint32_t f1 = f0 + 1u;
        const uint32_t eo0 = f0 << 4, eo1 = f1 << 4;
        const uint32_t no0 = f0 << 5, no1 = f1 << 5;
        for (uint32_t lr = 0; lr < 16; lr++) {
            const uint32_t w = bm_col[(r_base + lr) * bm_w];
            const uint32_t l2 = lr << 1;
            // Tile 0 (bits 0..7)
            {
                const uint32_t m0 = w & 0xFu, m1 = (w >> 4) & 0xFu;
                e0[eo0 + lr] = (m0 == 0xFu) ? 0x00u : 0x9Du;
                e0[eo1 + lr] = (m1 == 0xFu) ? 0x00u : 0x9Du;
                n0[no0 + l2] = PAIR_LUT[m0 & 3u]; n0[no0 + l2 + 1] = PAIR_LUT[m0 >> 2];
                n0[no1 + l2] = PAIR_LUT[m1 & 3u]; n0[no1 + l2 + 1] = PAIR_LUT[m1 >> 2];
            }
            // Tile 1 (bits 8..15)
            {
                const uint32_t m0 = (w >> 8) & 0xFu, m1 = (w >> 12) & 0xFu;
                e1[eo0 + lr] = (m0 == 0xFu) ? 0x00u : 0x9Du;
                e1[eo1 + lr] = (m1 == 0xFu) ? 0x00u : 0x9Du;
                n1[no0 + l2] = PAIR_LUT[m0 & 3u]; n1[no0 + l2 + 1] = PAIR_LUT[m0 >> 2];
                n1[no1 + l2] = PAIR_LUT[m1 & 3u]; n1[no1 + l2 + 1] = PAIR_LUT[m1 >> 2];
            }
            // Tile 2 (bits 16..23)
            {
                const uint32_t m0 = (w >> 16) & 0xFu, m1 = (w >> 20) & 0xFu;
                e2[eo0 + lr] = (m0 == 0xFu) ? 0x00u : 0x9Du;
                e2[eo1 + lr] = (m1 == 0xFu) ? 0x00u : 0x9Du;
                n2[no0 + l2] = PAIR_LUT[m0 & 3u]; n2[no0 + l2 + 1] = PAIR_LUT[m0 >> 2];
                n2[no1 + l2] = PAIR_LUT[m1 & 3u]; n2[no1 + l2 + 1] = PAIR_LUT[m1 >> 2];
            }
            // Tile 3 (bits 24..31)
            {
                const uint32_t m0 = (w >> 24) & 0xFu, m1 = (w >> 28) & 0xFu;
                e3[eo0 + lr] = (m0 == 0xFu) ? 0x00u : 0x9Du;
                e3[eo1 + lr] = (m1 == 0xFu) ? 0x00u : 0x9Du;
                n3[no0 + l2] = PAIR_LUT[m0 & 3u]; n3[no0 + l2 + 1] = PAIR_LUT[m0 >> 2];
                n3[no1 + l2] = PAIR_LUT[m1 & 3u]; n3[no1 + l2 + 1] = PAIR_LUT[m1 >> 2];
            }
        }
    }
}

void kernel_main() {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t TOPB    = get_compile_time_arg_val(1);
    constexpr uint32_t BM_W    = get_compile_time_arg_val(2);
    constexpr uint32_t TWO_WAY = get_compile_time_arg_val(3);
#ifdef BLK2MASK_SP_PARITY
    constexpr uint32_t SP_PARITY = 1u;
#else
    constexpr uint32_t SP_PARITY = 0u;
#endif
    constexpr auto tb_a = TensorAccessorArgs<4>();
    constexpr auto m0_a = TensorAccessorArgs<tb_a.next_compile_time_args_offset()>();
    constexpr auto m1_a = TensorAccessorArgs<m0_a.next_compile_time_args_offset()>();
    constexpr auto m2_a = TensorAccessorArgs<m1_a.next_compile_time_args_offset()>();
    constexpr auto m3_a = TensorAccessorArgs<m2_a.next_compile_time_args_offset()>();

    const uint32_t tb_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t m0_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t m1_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t m2_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t m3_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t n_items = get_arg_val<uint32_t>(0);
    const uint32_t my_x    = get_arg_val<uint32_t>(1);
    const uint32_t my_y    = get_arg_val<uint32_t>(2);
    if (n_items == 0) return;

    constexpr uint32_t TILE_B4 = 576;
    const uint32_t bm_addr = get_write_ptr(1);
    uint32_t* bm = reinterpret_cast<uint32_t*>(bm_addr);
    const uint32_t my_sem_id   = ROLE == 0 ? 0 : 1;
    const uint32_t peer_sem_id = ROLE == 0 ? 1 : 0;
    volatile tt_l1_ptr uint32_t* peer_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(peer_sem_id));

    const auto tb = TensorAccessor(tb_a, tb_addr, TOPB * 4);
    const auto m0 = TensorAccessor(m0_a, m0_addr, TILE_B4);
    const auto m1 = TensorAccessor(m1_a, m1_addr, TILE_B4);
    const auto m2 = TensorAccessor(m2_a, m2_addr, TILE_B4);
    const auto m3 = TensorAccessor(m3_a, m3_addr, TILE_B4);

    const uint32_t tb_base = get_write_ptr(0) + (ROLE * 16u) * (TOPB * 4u);
    const uint32_t tbase = get_write_ptr(ROLE == 0 ? 2 : 3);
    // 2 groups of 4 tiles (8 tiles) for double-buffered 4-tile-per-bm-word writes + 1 full_mask tile!
    const uint32_t full_mask_addr = tbase + 8u * TILE_B4;
    {
        uint32_t* fm = reinterpret_cast<uint32_t*>(full_mask_addr);
        for (uint32_t i = 0; i < 16; i++) fm[i] = 0x9D9D9D9Du;
        for (uint32_t i = 16; i < 144; i++) fm[i] = 0xFFFFFFFFu;
    }

    const uint32_t ri_lo = ROLE * 16u;

    for (uint32_t idx = 0; idx < n_items; idx++) {
        const uint32_t g_rt = get_arg_val<uint32_t>(3 + idx);
        const uint32_t sub  = (TWO_WAY == 1u) ? (g_rt / 96u) : (g_rt / 48u);
        const uint32_t lrt  = (TWO_WAY == 1u) ? (g_rt - sub * 96u) : (g_rt - sub * 48u);
        const uint32_t Ct   = (TWO_WAY == 1u) ? (160u + sub * 96u) : (112u + sub * 48u);
        const uint32_t tb_rt = (SP_PARITY == 1u) ? ((g_rt & 1u) ? (96u + (g_rt >> 1)) : (g_rt >> 1)) : g_rt;
        const uint32_t r0_tb = tb_rt << 5;
        const uint32_t r0_global = 2048u + (g_rt << 5);

        const uint32_t nb_max_w = (((r0_global + 32u) >> 2) + 31u) >> 5;
        const uint32_t active_w = nb_max_w < BM_W ? nb_max_w : BM_W;

        for (uint32_t k = 0; k < 16; k++) {
            noc_async_read(tb.get_noc_addr(r0_tb + ri_lo + k), tb_base + k * (TOPB * 4u), TOPB * 4u);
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
            const uint32_t* ids = reinterpret_cast<const uint32_t*>(tb_base + k * (TOPB * 4u));
            for (uint32_t i = 0; i < TOPB; i += 4) {
                uint32_t b0 = ids[i];
                uint32_t b1 = ids[i + 1];
                uint32_t b2 = ids[i + 2];
                uint32_t b3 = ids[i + 3];
                if (b0 < nb_p) row_bm[b0 >> 5] |= (1u << (b0 & 31u));
                if (b1 < nb_p) row_bm[b1 >> 5] |= (1u << (b1 & 31u));
                if (b2 < nb_p) row_bm[b2 >> 5] |= (1u << (b2 & 31u));
                if (b3 < nb_p) row_bm[b3 >> 5] |= (1u << (b3 & 31u));
            }
        }

        noc_semaphore_inc(get_noc_addr(my_x, my_y, get_semaphore(my_sem_id)), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(peer_sem, 1);
        noc_semaphore_set(peer_sem, 0);
        invalidate_l1_cache();

        const uint32_t tile_row_off = lrt * Ct;
        const uint32_t n_words = Ct >> 2;  // Ct is always a multiple of 16 (112, 160, 208, 256)
        uint32_t buf_sel = 0;
        for (uint32_t w = ROLE; w < n_words; w += 2) {
            const uint32_t ct0 = w << 2;
            const uint32_t c0  = ct0 << 5;
            if (c0 > r0_global + 31u) {
                for (uint32_t d = 0; d < 4; d++) {
                    uint64_t dst_noc;
                    if (sub == 0)      dst_noc = m0.get_noc_addr(tile_row_off + ct0 + d);
                    else if (sub == 1) dst_noc = m1.get_noc_addr(tile_row_off + ct0 + d);
                    else if (sub == 2) dst_noc = m2.get_noc_addr(tile_row_off + ct0 + d);
                    else               dst_noc = m3.get_noc_addr(tile_row_off + ct0 + d);
                    noc_async_write(full_mask_addr, dst_noc, TILE_B4);
                }
            } else {
                const uint32_t base = tbase + (buf_sel * 4u) * TILE_B4;
                uint8_t* p0 = reinterpret_cast<uint8_t*>(base);
                uint8_t* p1 = p0 + TILE_B4;
                uint8_t* p2 = p1 + TILE_B4;
                uint8_t* p3 = p2 + TILE_B4;
                fill_4tiles_b4(p0, p1, p2, p3, bm + w, BM_W);
                for (uint32_t d = 0; d < 4; d++) {
                    const uint32_t cd = (ct0 + d) << 5;
                    uint64_t dst_noc;
                    if (sub == 0)      dst_noc = m0.get_noc_addr(tile_row_off + ct0 + d);
                    else if (sub == 1) dst_noc = m1.get_noc_addr(tile_row_off + ct0 + d);
                    else if (sub == 2) dst_noc = m2.get_noc_addr(tile_row_off + ct0 + d);
                    else               dst_noc = m3.get_noc_addr(tile_row_off + ct0 + d);
                    if (cd > r0_global + 31u) {
                        noc_async_write(full_mask_addr, dst_noc, TILE_B4);
                    } else {
                        if (cd + 31u >= r0_global) patch_causal_diag(p0 + d * TILE_B4, r0_global, cd);
                        noc_async_write(base + d * TILE_B4, dst_noc, TILE_B4);
                    }
                }
                noc_async_writes_flushed();
                buf_sel ^= 1u;
            }
        }
        noc_async_write_barrier();

        if (idx + 1 < n_items) {
            noc_semaphore_inc(get_noc_addr(my_x, my_y, get_semaphore(my_sem_id)), 1);
            noc_async_atomic_barrier();
            noc_semaphore_wait(peer_sem, 1);
            noc_semaphore_set(peer_sem, 0);
        }
    }
}
