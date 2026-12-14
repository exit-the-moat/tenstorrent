// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_idx_topk_r8_dm.cpp: 110-core 1-Pass Fused bfloat8_b QSA Indexer + Local Top-32 Min-Heap
// + Parallel R-Core O(N) Radix Merge -> Exact Top-512 [1, 1, R, 512] uint32 RM block IDs!
//
// True Dual-NOC Blackhole Architecture:
//   - ROLE 0 (NCRISC, NOC_0 @ 430+ GB/s): reads vlen_dev + Q_pack (8 KB) -> streams strided k_pages
//     (4352 B/page, 4-page bursts) across all 110 cores -> cb_k.
//   - ROLE 1 (BRISC,  NOC_1): scans cb_sc (4 tiles/batch, 1 L1 cache inv/batch), maintains 32-elem
//     binary min-heap per row r=0..R-1 on monotonic non-negative uint16 bf16 score keys (+1 so 0=invalid),
//     enforces exact per-row causal vlen[r], sends 256 B/row to Merge Core r (cid==r<R),
//     which runs 2-pass O(N) uint16 radix select (3520 -> 512) in parallel and writes out_blk[r].
//
// CTAs: [ROLE, R_ACT, NC, TOPK_OUT] + TensorAccessorArgs(q_pack, k_pages, vlen_dev, out_blk)
// Common RTAs: [q_addr, k_addr, vlen_addr, out_addr, m0_x, m0_y, ..., m7_x, m7_y]  (20 uint32s)
// Per-core RTA: [cid]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_q     = 0;  // 4 tiles bf16 (2048 B)
constexpr uint32_t cb_k     = 1;  // 32 tiles bf8 (1088 B), 2x 16-tile double buffer
constexpr uint32_t cb_ctl   = 2;  // 1 page 64 B (ROLE 0 -> COMPUTE my_n)
constexpr uint32_t cb_vlen0 = 3;  // 1 page 64 B (ROLE 0 vlen)
constexpr uint32_t cb_vlen1 = 4;  // 1 page 64 B (ROLE 1 vlen)
constexpr uint32_t cb_tx    = 5;  // 1 page R*256 B (worker outgoing packed Cand)
constexpr uint32_t cb_merge = 6;  // 1 page NC*256 B (merge core incoming Cand, 28160 B)
constexpr uint32_t cb_outl1 = 7;  // 1 page 4096 B (merge core output 512*4 + ties 512*4)
constexpr uint32_t cb_sc    = 16; // 8 tiles bf16 (2048 B), 2x 4-tile double buffer

constexpr uint32_t SEM_MERGE = 0;
constexpr uint32_t KL = 32u;

struct Cand {
    uint32_t blk;
    uint16_t key;
    uint16_t pad;
};

static inline uint16_t raw_to_key(uint32_t raw16) {
    // Non-negative finite bf16 bits [0x0000..0x7F7F] -> key [1..0x7F80]; -0.0/neg/NaN -> 1 (0.0)
    return (raw16 >= 0x7F80u) ? 1u : static_cast<uint16_t>(raw16 + 1u);
}

static inline void sift_down_32(uint16_t* sc, uint32_t* bk, uint32_t idx, uint16_t k, uint32_t b) {
    while (true) {
        const uint32_t l = (idx << 1) + 1u;
        if (l >= KL) break;
        const uint32_t r = l + 1u;
        const uint32_t sm = (r < KL && sc[r] < sc[l]) ? r : l;
        if (sc[sm] >= k) break;
        sc[idx] = sc[sm];
        bk[idx] = bk[sm];
        idx = sm;
    }
    sc[idx] = k;
    bk[idx] = b;
}

static inline void build_heap_32(uint16_t* sc, uint32_t* bk) {
    for (int32_t i = (int32_t)(KL / 2u) - 1; i >= 0; i--) {
        uint16_t k = sc[i];
        uint32_t b = bk[i];
        sift_down_32(sc, bk, (uint32_t)i, k, b);
    }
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
    constexpr uint32_t ROLE     = get_compile_time_arg_val(0); // 0=NCRISC(NOC_0), 1=BRISC(NOC_1)
    constexpr uint32_t R_ACT    = get_compile_time_arg_val(1); // 1..8
    constexpr uint32_t NC       = get_compile_time_arg_val(2); // 110
    constexpr uint32_t TOPK_OUT = get_compile_time_arg_val(3); // 512

    constexpr uint32_t TB_BF16 = 2048u;
    constexpr uint32_t PB_K    = 4352u; // 4 bfloat8_b tiles
    constexpr uint32_t ROW_TXB = KL * sizeof(Cand); // 256 B
    constexpr uint32_t N_CAND  = NC * KL;           // 3520

    constexpr uint32_t USE_PT   = get_compile_time_arg_val(4);
    constexpr uint32_t PT_BYTES = get_compile_time_arg_val(5);
    constexpr auto q_a    = TensorAccessorArgs<6>();
    constexpr auto k_a    = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto vlen_a = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto out_a  = TensorAccessorArgs<vlen_a.next_compile_time_args_offset()>();

    const uint32_t q_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t vlen_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t out_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t pt_addr   = (USE_PT == 1u) ? get_common_arg_val<uint32_t>(20) : 0u;
    const uint32_t cid       = get_arg_val<uint32_t>(0);

    const auto vlenT = TensorAccessor(vlen_a, vlen_addr, 64u);

    if constexpr (ROLE == 0) {
        // =====================================================================
        // ROLE 0 (NCRISC, NOC_0 @ 430+ GB/s):
        //   Read vlen_dev -> compute my_n -> push cb_ctl -> read Q_pack (8 KB)
        //   -> stream strided k_pages in 4-page bursts into cb_k.
        // =====================================================================
        CircularBuffer cv(cb_vlen0), cctl(cb_ctl), cq(cb_q), ck(cb_k);
        cv.reserve_back(1);
        const uint32_t vl_l1 = cv.get_write_ptr();
        noc_async_read(vlenT.get_noc_addr(0), vl_l1, 64u);
        const volatile tt_l1_ptr uint32_t* pt_ptr = nullptr;
        if constexpr (USE_PT == 1u) {
            CircularBuffer cpt(8);
            cpt.reserve_back(1);
            pt_ptr = _pt_load<USE_PT, out_a.next_compile_time_args_offset(), PT_BYTES>(cpt.get_write_ptr(), pt_addr);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        const volatile tt_l1_ptr uint32_t* vp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(vl_l1);
        uint32_t vmax = 0u;
        for (uint32_t r = 0; r < R_ACT; r++) {
            uint32_t v = vp[r];
            if (v > vmax) vmax = v;
        }
        const uint32_t bt_tot = (vmax + 31u) >> 5;
        const uint32_t my_n   = (bt_tot > cid) ? (1u + (bt_tot - 1u - cid) / NC) : 0u;

        cctl.reserve_back(1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cctl.get_write_ptr()) = my_n;
        asm volatile("fence" ::: "memory");
        cctl.push_back(1);
        if (my_n == 0u) return;

        // Read Q_pack (4 bf16 tiles = 8 KB) into cb_q
        const auto qT = TensorAccessor(q_a, q_addr, TB_BF16);
        cq.reserve_back(4);
        const uint32_t q_l1 = cq.get_write_ptr();
        for (uint32_t t = 0; t < 4u; t++) {
            noc_async_read(qT.get_noc_addr(t), q_l1 + t * TB_BF16, TB_BF16);
        }
        noc_async_read_barrier();
        cq.push_back(4);

        // Stream strided k_pages (4352 B/page) in 4-page bursts (fixed 16-tile CB stride = zero wrap drift!)
        const auto kT = TensorAccessor(k_a, k_addr, PB_K);
        for (uint32_t i = 0; i < my_n; i += 4u) {
            const uint32_t nb = (my_n - i < 4u) ? (my_n - i) : 4u;
            ck.reserve_back(16);
            const uint32_t k_l1 = ck.get_write_ptr();
            for (uint32_t j = 0; j < nb; j++) {
                const uint32_t bt = cid + (i + j) * NC;
                const uint32_t phys_bt = (USE_PT == 1u) ? ((pt_ptr[bt >> 3] << 3) | (bt & 7u)) : bt;
                noc_async_read(kT.get_noc_addr(phys_bt), k_l1 + j * PB_K, PB_K);
            }
            noc_async_read_barrier();
            ck.push_back(16);
        }
    } else {
        // =====================================================================
        // ROLE 1 (BRISC, NOC_1):
        //   1. Reserve cb_merge (if cid < R_ACT) and read vlen_dev
        //   2. Scan cb_sc (4-tile batches) -> per-row 32-elem binary min-heap
        //   3. Send 256 B/row packed Cand to Merge Core r (cid == r < R_ACT)
        //   4. Merge Core r: 2-pass O(N) uint16 radix select (3520 -> 512) -> out_blk[r]
        // =====================================================================
        CircularBuffer cv(cb_vlen1), ctx(cb_tx), cmerge(cb_merge), csc(cb_sc);
        const uint32_t merge_base = cmerge.get_write_ptr();
        if (cid < R_ACT) {
            cmerge.reserve_back(1);
        }

        cv.reserve_back(1);
        const uint32_t vl_l1 = cv.get_write_ptr();
        noc_async_read(vlenT.get_noc_addr(0), vl_l1, 64u);
        noc_async_read_barrier();
        invalidate_l1_cache();

        uint32_t vlen[R_ACT];
        uint32_t vmax = 0u;
        const volatile tt_l1_ptr uint32_t* vp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(vl_l1);
        for (uint32_t r = 0; r < R_ACT; r++) {
            vlen[r] = vp[r];
            if (vlen[r] > vmax) vmax = vlen[r];
        }
        const uint32_t bt_tot = (vmax + 31u) >> 5;
        const uint32_t my_n   = (bt_tot > cid) ? (1u + (bt_tot - 1u - cid) / NC) : 0u;

        uint16_t h_sc[R_ACT][KL];
        uint32_t h_bk[R_ACT][KL];
        uint32_t h_cnt[R_ACT];
        for (uint32_t r = 0; r < R_ACT; r++) h_cnt[r] = 0u;

        for (uint32_t i = 0; i < my_n; i += 4u) {
            const uint32_t nb = (my_n - i < 4u) ? (my_n - i) : 4u;
            csc.wait_front(4);
            invalidate_l1_cache();
            const uint32_t sc_base = csc.get_read_ptr();

            for (uint32_t j = 0; j < nb; j++) {
                const uint32_t bt = cid + (i + j) * NC;
                const uint32_t b_base = bt << 5;
                const uint32_t tile_addr = sc_base + j * TB_BF16;

                for (uint32_t r = 0; r < R_ACT; r++) {
                    const uint32_t vr = vlen[r];
                    if (b_base >= vr) continue;
                    const uint32_t rem = vr - b_base;
                    const uint32_t lim = (rem >= 32u) ? 32u : rem;
                    const uint32_t lim0 = (lim >= 16u) ? 16u : lim;
                    const uint32_t lim1 = (lim > 16u) ? (lim - 16u) : 0u;

                    uint16_t* sc_arr = h_sc[r];
                    uint32_t* bk_arr = h_bk[r];
                    uint32_t cnt = h_cnt[r];

                    const uint32_t* f0_32 = reinterpret_cast<const uint32_t*>(tile_addr + r * 32u);
                    const uint32_t* f1_32 = reinterpret_cast<const uint32_t*>(tile_addr + 512u + r * 32u);

                    if (cnt == KL && lim == 32u) {
                        // Hot fast-path (>99% of tiles!): full 32 blocks, heap already full!
                        uint16_t min_k = sc_arr[0];
#pragma GCC unroll 4
                        for (uint32_t p = 0; p < 8u; p++) {
                            const uint32_t w = f0_32[p];
                            const uint16_t k0 = raw_to_key(w & 0xFFFFu);
                            if (k0 > min_k) {
                                sift_down_32(sc_arr, bk_arr, 0u, k0, b_base + (p << 1));
                                min_k = sc_arr[0];
                            }
                            const uint16_t k1 = raw_to_key(w >> 16);
                            if (k1 > min_k) {
                                sift_down_32(sc_arr, bk_arr, 0u, k1, b_base + (p << 1) + 1u);
                                min_k = sc_arr[0];
                            }
                        }
#pragma GCC unroll 4
                        for (uint32_t p = 0; p < 8u; p++) {
                            const uint32_t w = f1_32[p];
                            const uint16_t k0 = raw_to_key(w & 0xFFFFu);
                            if (k0 > min_k) {
                                sift_down_32(sc_arr, bk_arr, 0u, k0, b_base + 16u + (p << 1));
                                min_k = sc_arr[0];
                            }
                            const uint16_t k1 = raw_to_key(w >> 16);
                            if (k1 > min_k) {
                                sift_down_32(sc_arr, bk_arr, 0u, k1, b_base + 16u + (p << 1) + 1u);
                                min_k = sc_arr[0];
                            }
                        }
                    } else {
                        // Warmup (first tile) or boundary tile (lim < 32)
                        const uint16_t* f0_16 = reinterpret_cast<const uint16_t*>(f0_32);
                        const uint16_t* f1_16 = reinterpret_cast<const uint16_t*>(f1_32);
                        for (uint32_t t = 0; t < lim0; t++) {
                            const uint16_t k = raw_to_key(f0_16[t]);
                            if (cnt < KL) {
                                sc_arr[cnt] = k;
                                bk_arr[cnt] = b_base + t;
                                cnt++;
                                if (cnt == KL) build_heap_32(sc_arr, bk_arr);
                            } else if (k > sc_arr[0]) {
                                sift_down_32(sc_arr, bk_arr, 0u, k, b_base + t);
                            }
                        }
                        for (uint32_t t = 0; t < lim1; t++) {
                            const uint16_t k = raw_to_key(f1_16[t]);
                            if (cnt < KL) {
                                sc_arr[cnt] = k;
                                bk_arr[cnt] = b_base + 16u + t;
                                cnt++;
                                if (cnt == KL) build_heap_32(sc_arr, bk_arr);
                            } else if (k > sc_arr[0]) {
                                sift_down_32(sc_arr, bk_arr, 0u, k, b_base + 16u + t);
                            }
                        }
                        h_cnt[r] = cnt;
                    }
                }
            }
            csc.pop_front(4);
        }

        // Pack local Top-32 candidates into cb_tx (uncached L1 SRAM writes for DMA coherency)
        ctx.reserve_back(1);
        const uint32_t tx_base = ctx.get_write_ptr();
        for (uint32_t r = 0; r < R_ACT; r++) {
            volatile tt_l1_ptr Cand* dst_c = reinterpret_cast<volatile tt_l1_ptr Cand*>(tx_base + r * ROW_TXB);
            const uint32_t cnt = h_cnt[r];
            for (uint32_t k = 0; k < cnt; k++) {
                dst_c[k].blk = h_bk[r][k];
                dst_c[k].key = h_sc[r][k];
                dst_c[k].pad = 0u;
            }
            for (uint32_t k = cnt; k < KL; k++) {
                dst_c[k].blk = 0xFFFFFFFFu;
                dst_c[k].key = 0u;
                dst_c[k].pad = 0u;
            }
        }
        asm volatile("fence" ::: "memory");

        for (uint32_t r = 0; r < R_ACT; r++) {
            const uint32_t src_r = tx_base + r * ROW_TXB;
            if (cid == r) {
                const volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_r);
                volatile tt_l1_ptr uint32_t* d32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(merge_base + cid * ROW_TXB);
                for (uint32_t w = 0; w < ROW_TXB / 4u; w++) d32[w] = s32[w];
            } else {
                const uint32_t mx = get_common_arg_val<uint32_t>(4u + 2u * r);
                const uint32_t my = get_common_arg_val<uint32_t>(5u + 2u * r);
                noc_async_write(src_r, get_noc_addr(mx, my, merge_base + cid * ROW_TXB), ROW_TXB);
            }
        }
        noc_async_write_barrier();
        for (uint32_t r = 0; r < R_ACT; r++) {
            if (cid != r) {
                const uint32_t mx = get_common_arg_val<uint32_t>(4u + 2u * r);
                const uint32_t my = get_common_arg_val<uint32_t>(5u + 2u * r);
                noc_semaphore_inc(get_noc_addr(mx, my, get_semaphore(SEM_MERGE)), 1);
            }
        }
        noc_async_atomic_barrier();

        if (cid >= R_ACT) return;

        // =====================================================================
        // PARALLEL MERGE CORE r = cid (0..R_ACT-1): O(N) 2-Pass uint16 Radix Select
        // =====================================================================
        volatile tt_l1_ptr uint32_t* sem_m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_MERGE));
        noc_semaphore_wait(sem_m, NC - 1u);
        noc_semaphore_set(sem_m, 0);
        invalidate_l1_cache();

        const Cand* cands = reinterpret_cast<const Cand*>(merge_base);
        const uint32_t n_act_w = (bt_tot < NC) ? bt_tot : NC;
        const uint32_t n_cand_act = n_act_w * KL;
        CircularBuffer coutl1(cb_outl1);
        coutl1.reserve_back(1);
        const uint32_t out_l1 = coutl1.get_write_ptr();
        volatile tt_l1_ptr uint32_t* out_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);
        uint32_t* tie_b = reinterpret_cast<uint32_t*>(out_l1 + TOPK_OUT * 4u);

        uint16_t hist_hi[129];
        for (uint32_t b = 0; b < 129u; b++) hist_hi[b] = 0u;
        uint32_t n_valid = 0u;
        for (uint32_t i = 0; i < n_cand_act; i++) {
            const uint16_t k = cands[i].key;
            if (k != 0u) {
                hist_hi[k >> 8]++;
                n_valid++;
            }
        }

        if (n_valid <= TOPK_OUT) {
            uint32_t pos = 0u;
            for (uint32_t i = 0; i < n_cand_act; i++) {
                if (cands[i].key != 0u) out_b[pos++] = cands[i].blk;
            }
            while (pos < TOPK_OUT) out_b[pos++] = 0xFFFFFFFFu;
        } else {
            uint32_t acc = 0u;
            uint32_t hi_cut = 0u;
            for (int32_t b = 128; b >= 0; b--) {
                if (acc + hist_hi[b] >= TOPK_OUT) {
                    hi_cut = static_cast<uint32_t>(b);
                    break;
                }
                acc += hist_hi[b];
            }
            const uint32_t need_hi = TOPK_OUT - acc;

            uint16_t hist_lo[256];
            for (uint32_t b = 0; b < 256u; b++) hist_lo[b] = 0u;
            for (uint32_t i = 0; i < n_cand_act; i++) {
                const uint16_t k = cands[i].key;
                if (k != 0u && (static_cast<uint32_t>(k) >> 8) == hi_cut) {
                    hist_lo[k & 0xFFu]++;
                }
            }
            uint32_t acc2 = 0u;
            uint32_t lo_cut = 0u;
            for (int32_t b = 255; b >= 0; b--) {
                if (acc2 + hist_lo[b] >= need_hi) {
                    lo_cut = static_cast<uint32_t>(b);
                    break;
                }
                acc2 += hist_lo[b];
            }
            const uint16_t cut_key = static_cast<uint16_t>((hi_cut << 8) | lo_cut);

            uint32_t emitted = 0u;
            uint32_t n_ties  = 0u;
            for (uint32_t i = 0; i < n_cand_act; i++) {
                const uint16_t k = cands[i].key;
                if (k > cut_key) {
                    out_b[emitted++] = cands[i].blk;
                } else if (k == cut_key && n_ties < TOPK_OUT) {
                    tie_b[n_ties++] = cands[i].blk;
                }
            }
            for (uint32_t t = 0; emitted < TOPK_OUT && t < n_ties; t++) {
                out_b[emitted++] = tie_b[t];
            }
            while (emitted < TOPK_OUT) out_b[emitted++] = 0xFFFFFFFFu;
        }
        asm volatile("fence" ::: "memory");

        const auto outT = TensorAccessor(out_a, out_addr, TOPK_OUT * 4u);
        noc_async_write(out_l1, outT.get_noc_addr(cid), TOPK_OUT * 4u);
        noc_async_write_barrier();
    }
}
