// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_idx_prefill_bf8_dm.cpp (v6): 110-core 1-Pass 8k-Chunk bfloat8_b QSA Indexer with
// Hardware SFPU 32-Bit Hit Bitmask + 1-Load Zero-Skip + De Bruijn ctz + 2-Pass Relative-Hist Compact!
//
// CTAs: [ROLE, N_WAVES, TOPK_OUT] + TensorAccessorArgs(q_idx, k_pages, eye_bf8, out_blk)
// Common RTAs: [q_addr, k_addr, eye_addr, out_addr, start_pos, S_T, nb_end]  (7 uint32s)
// Per-core RTA: [cid, x, y, is_ldr, ldr_x, ldr_y, row_x0, row_y0, row_x1, row_y1]  (10 uint32s)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_q    = 0;  // 16 tiles bf16 (32 KB)
constexpr uint32_t cb_k    = 1;  // 16 tiles bf8 (2x 8-tile ping-pong, 17408 B)
constexpr uint32_t cb_ctl  = 2;  // 1 page 64 B
constexpr uint32_t cb_val  = 3;  // 1 page 64 B
constexpr uint32_t cb_buf  = 4;  // 1 page 458752 B (32x CAP=2048 sc/bk + 64 KB out_all/tie_bk)
constexpr uint32_t cb_eye  = 5;  // 1 tile bf8 (1088 B, eye[0..15, 0] = 1.0f)
constexpr uint32_t cb_th   = 6;  // 1 tile bf16 (2048 B, col 0 = live per-row thresh_bf16[r])
constexpr uint32_t cb_sc   = 16; // 32 tiles bf16 (2x 16-tile double buffer)
constexpr uint32_t cb_mask = 17; // 32 tiles bf16 (2x 16-tile double buffer)

constexpr uint32_t SEM_K_RDY0 = 0;
constexpr uint32_t SEM_K_RDY1 = 1;
constexpr uint32_t SEM_K_VAL0 = 2;
constexpr uint32_t SEM_K_VAL1 = 3;

constexpr uint32_t FIRST_CAP = 1024u;
constexpr uint32_t CAP       = 2048u;
constexpr uint32_t CAP_SH    = 11u;

// Fused De Bruijn ctz32 -> actual column index col_idx = (bit&16) | ((bit&7)<<1) | ((bit>>3)&1)!
static constexpr uint8_t DEBRUIJN_COL[32] = {
    0,  2, 25,  4, 27, 13, 17,  6, 29, 28, 24, 15, 19, 18,  8,  1,
   31, 23, 11, 30, 26, 22, 16, 14, 21,  9, 20, 12,  7, 10,  5,  3
};

static inline uint32_t fast_ctz_col(uint32_t v) {
    return DEBRUIJN_COL[((v & static_cast<uint32_t>(-static_cast<int32_t>(v))) * 0x077CB531u) >> 27];
}

static inline uint16_t raw_to_key(uint32_t raw16) {
    return (raw16 >= 0x7F80u) ? 1u : static_cast<uint16_t>(raw16 + 1u);
}

// Ultra-fast 2-pass exact top-K compaction exploiting invariant sc[i] >= th_hint:
//   Pass 1: 1-pass relative 256-bucket histogram over delta = sc[i] - th_hint (2 scores per 32-bit load!)
//           (exact 2-byte fallback only when >= K_OUT elements exceed th_hint + 255, e.g. first compact)
//   Pass 2: 1-pass zero-swap partition into [0..w) + tie_bk[0..need_eq) -> [w..K_OUT)!
static inline uint16_t compact_fast(
    uint16_t* sc, uint32_t* bk, uint32_t n, uint32_t K_OUT, uint16_t th_hint, uint32_t* tie_bk
) {
    uint32_t hist32[128];
    for (uint32_t b = 0; b < 128u; b++) hist32[b] = 0u;
    uint16_t* hist = reinterpret_cast<uint16_t*>(hist32);

    const uint32_t base = static_cast<uint32_t>(th_hint);
    const uint32_t n2 = n & ~1u;
    const uint32_t* sc32 = reinterpret_cast<const uint32_t*>(sc);
    for (uint32_t i = 0; i < n2; i += 2u) {
        const uint32_t w = sc32[i >> 1];
        uint32_t d0 = (w & 0xFFFFu) - base;
        if (d0 > 255u) d0 = 255u;
        hist[d0]++;
        uint32_t d1 = (w >> 16) - base;
        if (d1 > 255u) d1 = 255u;
        hist[d1]++;
    }
    if (n2 < n) {
        uint32_t d = static_cast<uint32_t>(sc[n2]) - base;
        if (d > 255u) d = 255u;
        hist[d]++;
    }

    uint16_t cut_key = 0u;
    uint32_t need_eq = 0u;
    if (__builtin_expect(hist[255] < K_OUT, 1)) {
        uint32_t acc = hist[255];
        for (int32_t b = 254; b >= 0; b--) {
            if (acc + hist[b] >= K_OUT) {
                cut_key = static_cast<uint16_t>(base + static_cast<uint32_t>(b));
                need_eq = K_OUT - acc;
                break;
            }
            acc += hist[b];
        }
    } else {
        // Rare fallback (only first compaction when base==0): exact 2-byte radix threshold
        uint32_t hhi32[66];
        for (uint32_t b = 0; b < 66u; b++) hhi32[b] = 0u;
        uint16_t* hhi = reinterpret_cast<uint16_t*>(hhi32);
        for (uint32_t i = 0; i < n2; i += 2u) {
            const uint32_t w = sc32[i >> 1];
            hhi[(w & 0xFFFFu) >> 8]++;
            hhi[(w >> 16) >> 8]++;
        }
        if (n2 < n) hhi[sc[n2] >> 8]++;
        uint32_t acc = 0u, hi_cut = 0u;
        for (int32_t b = 128; b >= 0; b--) {
            if (acc + hhi[b] >= K_OUT) { hi_cut = static_cast<uint32_t>(b); break; }
            acc += hhi[b];
        }
        const uint32_t need_hi = K_OUT - acc;
        for (uint32_t b = 0; b < 128u; b++) hist32[b] = 0u;
        for (uint32_t i = 0; i < n; i++) {
            const uint16_t k = sc[i];
            if ((static_cast<uint32_t>(k) >> 8) == hi_cut) hist[k & 0xFFu]++;
        }
        uint32_t acc2 = 0u, lo_cut = 0u;
        for (int32_t b = 255; b >= 0; b--) {
            if (acc2 + hist[b] >= need_hi) { lo_cut = static_cast<uint32_t>(b); break; }
            acc2 += hist[b];
        }
        cut_key = static_cast<uint16_t>((hi_cut << 8) | lo_cut);
        need_eq = need_hi - acc2;
    }

    // Single-pass zero-swap partition (2 scores per 32-bit load)!
    uint32_t w = 0u, nt = 0u;
    for (uint32_t i = 0; i < n2; i += 2u) {
        const uint32_t wp = sc32[i >> 1];
        const uint16_t k0 = static_cast<uint16_t>(wp & 0xFFFFu);
        if (k0 > cut_key) {
            sc[w] = k0; bk[w] = bk[i]; w++;
        } else if (k0 == cut_key && nt < need_eq) {
            tie_bk[nt++] = bk[i];
        }
        const uint16_t k1 = static_cast<uint16_t>(wp >> 16);
        if (k1 > cut_key) {
            sc[w] = k1; bk[w] = bk[i + 1u]; w++;
        } else if (k1 == cut_key && nt < need_eq) {
            tie_bk[nt++] = bk[i + 1u];
        }
    }
    if (n2 < n) {
        const uint16_t k = sc[n2];
        if (k > cut_key) {
            sc[w] = k; bk[w] = bk[n2]; w++;
        } else if (k == cut_key && nt < need_eq) {
            tie_bk[nt++] = bk[n2];
        }
    }
    for (uint32_t j = 0; j < need_eq; j++) {
        sc[w + j] = cut_key;
        bk[w + j] = tie_bk[j];
    }
    return cut_key;
}


template <uint32_t OFF, uint32_t PT_B>
FORCE_INLINE const volatile tt_l1_ptr uint32_t* _pt_load_impl(uint32_t p_pt, uint32_t pt_addr) {
    constexpr auto pt_a = TensorAccessorArgs<OFF>();
    const auto pt_acc = TensorAccessor(pt_a, pt_addr, PT_B);
    noc_async_read(pt_acc.get_noc_addr(0), p_pt, PT_B);
    return reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pt);
}
template <uint32_t U, uint32_t OFF, uint32_t PT_B>
FORCE_INLINE const volatile tt_l1_ptr uint32_t* _pt_load(uint32_t p_pt, uint32_t pt_addr) {
    if constexpr (U == 1u) {
        return _pt_load_impl<OFF, PT_B>(p_pt, pt_addr);
    }
    return nullptr;
}

void kernel_main() {
    constexpr uint32_t ROLE     = get_compile_time_arg_val(0);
    constexpr uint32_t N_WAVES  = get_compile_time_arg_val(1);
    constexpr uint32_t TOPK_OUT = get_compile_time_arg_val(2);
    constexpr uint32_t SP_N     = get_compile_time_arg_val(3);

    constexpr uint32_t TB_BF16 = 2048u;
    constexpr uint32_t TB_BF8  = 1088u;
    constexpr uint32_t PB_K    = 4352u;
    constexpr uint32_t NC      = 110u;

    constexpr uint32_t USE_PT   = get_compile_time_arg_val(4);
    constexpr uint32_t PT_BYTES = get_compile_time_arg_val(5);
    constexpr auto q_a    = TensorAccessorArgs<6>();
    constexpr auto k_a    = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto eye_a  = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto out_a  = TensorAccessorArgs<eye_a.next_compile_time_args_offset()>();
    constexpr auto card_a = TensorAccessorArgs<out_a.next_compile_time_args_offset()>();

    const uint32_t q_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t eye_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t start_pos = get_common_arg_val<uint32_t>(4);
    const uint32_t S_T       = get_common_arg_val<uint32_t>(5);
    const uint32_t nb_end    = get_common_arg_val<uint32_t>(6);
    const uint32_t card_addr = get_common_arg_val<uint32_t>(7);
    const uint32_t pt_addr   = (USE_PT == 1u) ? get_common_arg_val<uint32_t>(8) : 0u;

    const uint32_t cid    = get_arg_val<uint32_t>(0);
    const uint32_t x      = get_arg_val<uint32_t>(1);
    const uint32_t y      = get_arg_val<uint32_t>(2);
    const uint32_t is_ldr = get_arg_val<uint32_t>(3);
    const uint32_t ldr_x  = get_arg_val<uint32_t>(4);
    const uint32_t ldr_y  = get_arg_val<uint32_t>(5);
    const uint32_t row_x0 = get_arg_val<uint32_t>(6);
    const uint32_t row_y0 = get_arg_val<uint32_t>(7);
    const uint32_t row_x1 = get_arg_val<uint32_t>(8);
    const uint32_t row_y1 = get_arg_val<uint32_t>(9);

    const uint32_t Ct_max = (nb_end + 31u) >> 5;

    if constexpr (ROLE == 0) {
        const auto qT   = TensorAccessor(q_a, q_addr, TB_BF16);
        const auto kT   = TensorAccessor(k_a, k_addr, PB_K);
        const auto eyeT = TensorAccessor(eye_a, eye_addr, TB_BF8);
        CircularBuffer cq(cb_q), ck(cb_k), cctl(cb_ctl), cval(cb_val), ceye(cb_eye);

        ceye.reserve_back(1);
        noc_async_read(eyeT.get_noc_addr(0), ceye.get_write_ptr(), TB_BF8);
        const volatile tt_l1_ptr uint32_t* pt_ptr = nullptr;
        if constexpr (USE_PT == 1u) {
            CircularBuffer cpt(7);
            cpt.reserve_back(1);
            pt_ptr = _pt_load<USE_PT, card_a.next_compile_time_args_offset(), PT_BYTES>(cpt.get_write_ptr(), pt_addr);
        }
        noc_async_read_barrier();
        if constexpr (USE_PT == 1u) invalidate_l1_cache();
        ceye.push_back(1);

        cval.reserve_back(1);
        const uint32_t val_l1 = cval.get_write_ptr();
        uint32_t card_id = 0u;
        if constexpr (SP_N > 1u) {
            const auto cardT = TensorAccessor(card_a, card_addr, 64u);
            noc_async_read(cardT.get_noc_addr(0), val_l1, 64u);
            noc_async_read_barrier();
            invalidate_l1_cache();
            card_id = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(val_l1);
        }
        const uint32_t my_start_pos = start_pos + card_id * (S_T << 5);
        const uint32_t S_T_FULL     = S_T * SP_N;
        const uint32_t q_rt_off     = card_id * S_T;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(val_l1) = 1u;
        asm volatile("fence" ::: "memory");

        uint32_t g_iter = 0u;
        for (uint32_t w = 0; w < N_WAVES; w++) {
            const uint32_t w_base = w * NC;
            if (w_base >= S_T) {
                cctl.reserve_back(1);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cctl.get_write_ptr()) = 0u;
                asm volatile("fence" ::: "memory");
                cctl.push_back(1);
                continue;
            }
            const uint32_t rem_st = S_T - w_base;
            uint32_t P = (rem_st < NC) ? (NC / rem_st) : 1u;
            if (P > 32u) P = 32u;
            const uint32_t active_cores = (P > 1u) ? (P * rem_st) : rem_st;
            const uint32_t row_c0 = y * 11u;
            if (row_c0 >= active_cores) {
                cctl.reserve_back(1);
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cctl.get_write_ptr()) = 0u;
                asm volatile("fence" ::: "memory");
                cctl.push_back(1);
                continue;
            }
            const uint32_t row_rt_max = (P > 1u)
                ? (S_T - 1u)
                : ((w_base + row_c0 + 10u < S_T) ? (w_base + row_c0 + 10u) : (S_T - 1u));
            const uint32_t max_nb_row = (my_start_pos + (row_rt_max << 5) + 32u) >> 2;
            uint32_t ct_row = (max_nb_row + 31u) >> 5;
            if (ct_row > Ct_max) ct_row = Ct_max;
            const uint32_t ct_pairs = (ct_row + 1u) >> 1;

            const uint32_t active = (cid < active_cores) ? 1u : 0u;
            const uint32_t rt = (P > 1u) ? (w_base + (cid % rem_st)) : (w_base + cid);

            cctl.reserve_back(1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cctl.get_write_ptr()) = (active << 31) | ct_pairs;
            asm volatile("fence" ::: "memory");
            cctl.push_back(1);
            if (ct_pairs == 0u) continue;

            if (active) {
                cq.reserve_back(16);
                const uint32_t q_l1 = cq.get_write_ptr();
                for (uint32_t h = 0; h < 4u; h++) {
                    const uint32_t t_base = (h * S_T_FULL + q_rt_off + rt) * 4u;
                    for (uint32_t k = 0; k < 4u; k++) {
                        noc_async_read(qT.get_noc_addr(t_base + k), q_l1 + (h * 4u + k) * TB_BF16, TB_BF16);
                    }
                }
                noc_async_read_barrier();
                cq.push_back(16);
            }

            for (uint32_t cp = 0; cp < ct_pairs; cp++) {
                const uint32_t slot = (g_iter++) & 1u;
                const uint32_t sem_rdy_id = slot ? SEM_K_RDY1 : SEM_K_RDY0;
                const uint32_t sem_val_id = slot ? SEM_K_VAL1 : SEM_K_VAL0;
                ck.reserve_back(8);
                const uint32_t k_l1 = ck.get_write_ptr();

                if (is_ldr) {
                    const uint32_t bt0 = cp << 1;
                    const uint32_t bt1 = (bt0 + 1u < Ct_max) ? (bt0 + 1u) : bt0;
                    const uint32_t phys_bt0 = (USE_PT == 1u) ? ((pt_ptr[bt0 >> 3] << 3) | (bt0 & 7u)) : bt0;
                    const uint32_t phys_bt1 = (USE_PT == 1u) ? ((pt_ptr[bt1 >> 3] << 3) | (bt1 & 7u)) : bt1;
                    noc_async_read(kT.get_noc_addr(phys_bt0), k_l1,        PB_K);
                    noc_async_read(kT.get_noc_addr(phys_bt1), k_l1 + PB_K, PB_K);
                    noc_async_read_barrier();

                    volatile tt_l1_ptr uint32_t* rdy_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rdy_id));
                    noc_semaphore_wait(rdy_p, 10u);
                    noc_semaphore_set(rdy_p, 0u);
                    asm volatile("fence" ::: "memory");

                    const uint64_t mc_k = get_noc_multicast_addr(row_x0, row_y0, row_x1, row_y1, k_l1);
                    noc_async_write_multicast(k_l1, mc_k, 2u * PB_K, 10u, false);
                    noc_async_write_barrier();

                    const uint64_t mc_s = get_noc_multicast_addr(row_x0, row_y0, row_x1, row_y1, get_semaphore(sem_val_id));
                    noc_semaphore_set_multicast(val_l1, mc_s, 10u, false);
                    noc_async_write_barrier();
                } else {
                    noc_semaphore_inc(get_noc_addr(ldr_x, ldr_y, get_semaphore(sem_rdy_id)), 1u);
                    noc_async_atomic_barrier();
                    volatile tt_l1_ptr uint32_t* val_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_val_id));
                    noc_semaphore_wait(val_p, 1u);
                    noc_semaphore_set(val_p, 0u);
                    asm volatile("fence" ::: "memory");
                }
                ck.push_back(8);
            }
        }
    } else {
        // =====================================================================
        // ROLE 1 (BRISC, NOC_1):
        //   SFPU 32-Bit Hit Bitmask + 1-Load Zero-Skip + 2-Pass Relative-Hist Compact!
        // =====================================================================
        const auto outT = TensorAccessor(out_a, out_addr, TOPK_OUT * 4u);
        CircularBuffer cbuf(cb_buf), cth(cb_th), csc(cb_sc), cmask(cb_mask);
        cbuf.reserve_back(1);
        const uint32_t buf_base = cbuf.get_write_ptr();
        uint32_t card_id = 0u;
        if constexpr (SP_N > 1u) {
            const auto cardT = TensorAccessor(card_a, card_addr, 64u);
            noc_async_read(cardT.get_noc_addr(0), buf_base, 64u);
            noc_async_read_barrier();
            invalidate_l1_cache();
            card_id = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf_base);
        }
        const uint32_t my_start_pos = start_pos + card_id * (S_T << 5);
        // sc_all:  32 * 2048 * 2 = 131,072 B (at +0)
        // bk_all:  32 * 2048 * 4 = 262,144 B (at +131,072)
        // out_all: 32 *  512 * 4 =  65,536 B (at +393,216, also scratch tie_bk[512] during scan!)
        // Total = 458,752 B exact!
        uint16_t* sc_all = reinterpret_cast<uint16_t*>(buf_base);
        uint32_t* bk_all = reinterpret_cast<uint32_t*>(buf_base + 131072u);
        const uint32_t out_all_l1 = buf_base + 393216u;
        uint32_t* tie_bk = reinterpret_cast<uint32_t*>(out_all_l1);

        for (uint32_t w = 0; w < N_WAVES; w++) {
            const uint32_t w_base = w * NC;
            if (w_base >= S_T) continue;
            const uint32_t rem_st = S_T - w_base;
            uint32_t P = (rem_st < NC) ? (NC / rem_st) : 1u;
            if (P > 32u) P = 32u;
            const uint32_t active_cores = (P > 1u) ? (P * rem_st) : rem_st;
            if (cid >= active_cores) continue;

            const uint32_t sub_id  = (P > 1u) ? (cid / rem_st) : 0u;
            const uint32_t rt      = (P > 1u) ? (w_base + (cid % rem_st)) : (w_base + cid);
            const uint32_t r_begin = (P > 1u) ? ((sub_id * 32u) / P) : 0u;
            const uint32_t r_end   = (P > 1u) ? (((sub_id + 1u) * 32u) / P) : 32u;

            const uint32_t row_c0 = y * 11u;
            const uint32_t row_rt_max = (P > 1u)
                ? (S_T - 1u)
                : ((w_base + row_c0 + 10u < S_T) ? (w_base + row_c0 + 10u) : (S_T - 1u));
            const uint32_t max_nb_row = (my_start_pos + (row_rt_max << 5) + 32u) >> 2;
            uint32_t ct_row = (max_nb_row + 31u) >> 5;
            if (ct_row > Ct_max) ct_row = Ct_max;
            const uint32_t ct_pairs = (ct_row + 1u) >> 1;
            if (ct_pairs == 0u) continue;

            cth.reserve_back(1);
            const uint32_t th_l1 = cth.get_write_ptr();
            volatile tt_l1_ptr uint32_t* th_z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(th_l1);
            for (uint32_t i = 0; i < TB_BF16 / 4u; i++) th_z[i] = 0u;
            volatile tt_l1_ptr uint16_t* th_ptr = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(th_l1);
            for (uint32_t r = 0; r < 32u; r++) {
                const uint32_t rm_off = ((r >> 4) << 10) + ((r & 15u) << 5);
                th_ptr[rm_off >> 1] = (r >= r_begin && r < r_end) ? 0xBF80u : 0x7F7Fu;
            }
            asm volatile("fence" ::: "memory");
            cth.push_back(1);

            uint32_t vlen[32];
            uint32_t cnt[32];
            uint16_t thresh[32];
            for (uint32_t r = r_begin; r < r_end; r++) {
                uint32_t vr = (my_start_pos + (rt << 5) + r + 1u) >> 2;
                if (vr > nb_end) vr = nb_end;
                vlen[r]   = vr;
                cnt[r]    = 0u;
                thresh[r] = 0u;
            }

            for (uint32_t cp0 = 0; cp0 < ct_pairs; cp0 += 8u) {
                const uint32_t np = (ct_pairs - cp0 < 8u) ? (ct_pairs - cp0) : 8u;
                const uint32_t nt = np << 1;
                csc.wait_front(16);
                cmask.wait_front(16);
                invalidate_l1_cache();
                const uint32_t sc_base   = csc.get_read_ptr();
                const uint32_t mask_base = cmask.get_read_ptr();
                const uint32_t bt_batch0 = cp0 << 1;
                const uint32_t b_batch0  = bt_batch0 << 5;
                uint32_t any_th_upd = 0u;

                for (uint32_t r = r_begin; r < r_end; r++) {
                    const uint32_t vr = vlen[r];
                    if (b_batch0 >= vr) continue;

                    const uint32_t fpair  = (r >> 4) << 10;
                    const uint32_t roff   = (r & 15u) << 5;
                    const uint32_t rm_off = fpair + roff;
                    uint16_t* sc_r = sc_all + (r << CAP_SH);
                    uint32_t* bk_r = bk_all + (r << CAP_SH);
                    uint32_t c = cnt[r];
                    uint16_t th = thresh[r];
                    const uint16_t th_start = th;
                    uint32_t cap_now = (th == 0u) ? FIRST_CAP : CAP;

                    for (uint32_t ti = 0; ti < nt; ti++) {
                        const uint32_t bt = bt_batch0 + ti;
                        if (bt >= ct_row) break;
                        const uint32_t b_base = bt << 5;
                        if (b_base >= vr) break;
                        const uint32_t rem = vr - b_base;
                        const uint32_t lim = (rem >= 32u) ? 32u : rem;
                        const uint32_t sc_tile = sc_base + ti * TB_BF16;

                        if (th == 0u && lim == 32u) {
                            const uint16_t* f0_16 = reinterpret_cast<const uint16_t*>(sc_tile + rm_off);
                            const uint16_t* f1_16 = reinterpret_cast<const uint16_t*>(sc_tile + rm_off + 512u);
                            for (uint32_t j = 0; j < 16u; j++) {
                                sc_r[c + j] = raw_to_key(f0_16[j]);
                                bk_r[c + j] = b_base + j;
                            }
                            for (uint32_t j = 0; j < 16u; j++) {
                                sc_r[c + 16u + j] = raw_to_key(f1_16[j]);
                                bk_r[c + 16u + j] = b_base + 16u + j;
                            }
                            c += 32u;
                            if (c == FIRST_CAP) {
                                th = compact_fast(sc_r, bk_r, FIRST_CAP, TOPK_OUT, 0u, tie_bk);
                                c = TOPK_OUT;
                                cap_now = CAP;
                            }
                            continue;
                        }

                        // 1-LOAD ZERO-SKIP! col 0 is 0x0000 iff ALL 32 columns <= thresh!
                        const uint32_t m_addr = mask_base + ti * TB_BF16 + rm_off;
                        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(m_addr);
                        if (__builtin_expect((w0 & 0xFFFFu) == 0u, 1)) continue;

                        const uint32_t* m32 = reinterpret_cast<const uint32_t*>(m_addr);
                        uint32_t bm = (w0 & 0xFFu)
                                    | ((m32[1] & 0xFFu) << 8)
                                    | ((m32[2] & 0xFFu) << 16)
                                    | ((m32[3] & 0xFFu) << 24);

                        while (bm) {
                            const uint32_t col_idx = fast_ctz_col(bm);
                            bm &= bm - 1u;
                            if (__builtin_expect(col_idx >= lim, 0)) continue;
                            const uint32_t sc_off = rm_off + ((col_idx & 16u) << 5) + ((col_idx & 15u) << 1);
                            const uint16_t k = raw_to_key(*reinterpret_cast<const uint16_t*>(sc_tile + sc_off));
                            if (k > th) {
                                sc_r[c] = k;
                                bk_r[c] = b_base + col_idx;
                                c++;
                                if (__builtin_expect(c == cap_now, 0)) {
                                    th = compact_fast(sc_r, bk_r, cap_now, TOPK_OUT, th, tie_bk);
                                    c = TOPK_OUT;
                                    cap_now = CAP;
                                }
                            }
                        }
                    }
                    cnt[r] = c;
                    if (th != th_start) {
                        thresh[r] = th;
                        th_ptr[rm_off >> 1] = static_cast<uint16_t>(th - 1u);
                        any_th_upd = 1u;
                    }
                }
                if (any_th_upd) {
                    asm volatile("fence" ::: "memory");
                }
                csc.pop_front(16);
                cmask.pop_front(16);
            }

            // Final compact (only if c > TOPK_OUT) + pipelined DMA write of [r_begin..r_end) with 1 barrier!
            for (uint32_t r = r_begin; r < r_end; r++) {
                uint32_t c = cnt[r];
                if (c > TOPK_OUT) {
                    compact_fast(sc_all + (r << CAP_SH), bk_all + (r << CAP_SH), c, TOPK_OUT, thresh[r], tie_bk);
                    cnt[r] = TOPK_OUT;
                }
            }
            for (uint32_t r = r_begin; r < r_end; r++) {
                const uint32_t* bk_r = bk_all + (r << CAP_SH);
                const uint32_t c = cnt[r];
                volatile tt_l1_ptr uint32_t* out_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_all_l1 + r * TOPK_OUT * 4u);
                for (uint32_t k = 0; k < c; k++) out_b[k] = bk_r[k];
                for (uint32_t k = c; k < TOPK_OUT; k++) out_b[k] = 0xFFFFFFFFu;
            }
            asm volatile("fence" ::: "memory");
            for (uint32_t r = r_begin; r < r_end; r++) {
                noc_async_write(out_all_l1 + r * TOPK_OUT * 4u, outT.get_noc_addr((rt << 5) + r), TOPK_OUT * 4u);
            }
            noc_async_write_barrier();
        }
    }
}
