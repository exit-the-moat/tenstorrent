// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// p4_hc S=2, BATCH=2: Half-Width (d=1024, NT_H=32) + 2-Row Weight-Reuse Single-Pass L1-Resident Prefill HC DM.
// - 110 cores = 55 vertical partner pairs across 4 pairwise-disjoint 2x2 quadrants:
//     * Half 0 (k=0..31):  Q0 [0..5, 0..4] (30c) + Q1 [6..10, 0..4] (25c)
//     * Half 1 (k=32..63): Q2 [0..5, 5..9] (30c) + Q3 [6..10, 5..9] (25c)
// - Blackhole NOC_CMD_PATH_RESERVE safe: NOC_0 (+X,+Y) leader at (min_x, min_y); NOC_1 (-X,-Y) leader at (max_x, max_y).
// - Dynamic buffer addresses passed via common_runtime_args (static per-core RuntimeArgs cached once in Python!).
// - BATCH=2 waves reuse every 64-tile w1_h/w2_h multicast chunk across 2 rows (C=4096: 2 waves, C=8192: 3 waves!).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w1a     = 0;
constexpr uint32_t cb_w1b     = 1;
constexpr uint32_t cb_hupd    = 3;
constexpr uint32_t cb_nw      = 4;
constexpr uint32_t cb_nw_rm   = 5;
constexpr uint32_t cb_ones    = 6;
constexpr uint32_t cb_zl      = 9;
constexpr uint32_t cb_r_peer  = 13;
constexpr uint32_t cb_zl_peer = 14;
constexpr uint32_t cb_mix     = 16;
constexpr uint32_t cb_iv      = 17;
constexpr uint32_t cb_r_part  = 18;
constexpr uint32_t cb_h_in    = 20;
constexpr uint32_t cb_o       = 21;
constexpr uint32_t cb_l       = 22;
constexpr uint32_t cb_sel     = 23;
constexpr uint32_t cb_hw      = 25;
constexpr uint32_t cb_sh_g    = 26;
constexpr uint32_t cb_sh_o    = 27;
constexpr uint32_t cb_ex      = 28;

constexpr uint32_t TB      = 2048;          // bf16 tile bytes
constexpr uint32_t TB32    = 4096;          // fp32 tile bytes
constexpr uint32_t TB8     = 1088;          // bf8 tile bytes
constexpr uint32_t NT_FULL = 64;            // full H/32
constexpr uint32_t NT_H    = 32;            // half-width tiles per core
constexpr uint32_t W_CAP   = 64;            // exact chunk size for wd_h, wi_h, AND w2_h
constexpr uint32_t W_BYTES = W_CAP * TB8;   // 69,632 B (64-B aligned)

template <typename AccT>
static FORCE_INLINE void mcast_chunk(
    const bool is_leader,
    const bool active,
    const uint32_t q_nc,
    CircularBuffer& cw,
    const AccT& w_acc,
    const uint32_t page_start,
    const uint32_t w_base,
    const uint64_t mcast_w_addr,
    const uint64_t leader_rdy_noc_addr,
    volatile tt_l1_ptr uint32_t* rdy_ptr,
    const uint32_t val_l1_addr,
    volatile tt_l1_ptr uint32_t* val_ptr,
    const uint64_t mcast_val_addr,
    uint32_t& seq) {
    seq++;
    if (is_leader) {
        if (active) cw.reserve_back(W_CAP);
        for (uint32_t i = 0; i < W_CAP; i++) {
            noc_async_read(w_acc.get_noc_addr(page_start + i), w_base + i * TB8, TB8);
        }
        noc_async_read_barrier();
        if (q_nc > 1) {
            noc_semaphore_set(val_ptr, seq);
            asm volatile("" ::: "memory");
            noc_semaphore_wait_min(rdy_ptr, seq * (q_nc - 1));
            noc_async_write_multicast(w_base, mcast_w_addr, W_BYTES, q_nc - 1);
            noc_async_writes_flushed();
            noc_semaphore_set_multicast(val_l1_addr, mcast_val_addr, q_nc - 1);
            noc_async_write_barrier();
        }
        if (active) cw.push_back(W_CAP);
    } else {
        if (active) cw.reserve_back(W_CAP);
        noc_semaphore_inc(leader_rdy_noc_addr, 1);
        noc_semaphore_wait_min(val_ptr, seq);
        if (active) cw.push_back(W_CAP);
    }
}

static FORCE_INLINE void partner_exchange(
    CircularBuffer& c_part,
    CircularBuffer& c_peer,
    const uint32_t ntiles,
    const uint64_t partner_peer_noc,
    const uint64_t partner_prdy_noc,
    const uint64_t partner_pval_noc,
    volatile tt_l1_ptr uint32_t* prdy_ptr,
    volatile tt_l1_ptr uint32_t* pval_ptr,
    uint32_t& pseq) {
    pseq++;
    c_peer.reserve_back(ntiles);
    noc_semaphore_inc(partner_prdy_noc, 1);
    c_part.wait_front(ntiles);
    noc_semaphore_wait_min(prdy_ptr, pseq);
    noc_async_write(c_part.get_read_ptr(), partner_peer_noc, ntiles * TB32);
    noc_async_writes_flushed();
    noc_semaphore_inc(partner_pval_noc, 1);
    noc_semaphore_wait_min(pval_ptr, pseq);
    noc_async_write_barrier();
    c_peer.push_back(ntiles);
}

void kernel_main() {
    constexpr uint32_t ROLE      = get_compile_time_arg_val(0);
    constexpr uint32_t MT        = get_compile_time_arg_val(1);  // M / 32
    constexpr uint32_t NP        = get_compile_time_arg_val(2);  // number of pairs (55 on 11x10)
    constexpr uint32_t NITERS    = get_compile_time_arg_val(3);  // ceil(MT / NP)
    constexpr uint32_t COMBINE   = get_compile_time_arg_val(4);  // 0 or 1
    constexpr uint32_t FUSE_INJ  = get_compile_time_arg_val(5);  // 0 or 1
    constexpr uint32_t WRITE_H   = get_compile_time_arg_val(6);  // 0 or 1
    constexpr uint32_t SEM_RDY   = get_compile_time_arg_val(7);
    constexpr uint32_t SEM_VAL   = get_compile_time_arg_val(8);
    constexpr uint32_t SEM_PRDY  = get_compile_time_arg_val(9);
    constexpr uint32_t SEM_PVAL  = get_compile_time_arg_val(10);
    constexpr uint32_t FUSE_SH   = get_compile_time_arg_val(11);  // 0=off, 1=sh_gate, 2=sh_gate+ex
    constexpr uint32_t NT_Y      = get_compile_time_arg_val(12);
    constexpr uint32_t GATE_COL  = get_compile_time_arg_val(13);

    constexpr uint32_t KS         = MT * NT_FULL;
    constexpr uint32_t NT1        = COMBINE ? 9 : 8;
    constexpr uint32_t W1_NCHUNKS = COMBINE ? 18 : 16;
    constexpr uint32_t W2_NCHUNKS = 16;
    constexpr uint32_t WAVES      = (NITERS + 1) / 2;

    const uint32_t pid       = get_arg_val<uint32_t>(0);
    const uint32_t h_half    = get_arg_val<uint32_t>(1);  // 0 or 1
    const uint32_t is_min_u  = get_arg_val<uint32_t>(2);
    const uint32_t is_max_u  = get_arg_val<uint32_t>(3);
    const uint32_t pair_qid  = get_arg_val<uint32_t>(4);  // 0 or 1
    const uint32_t q_nc      = get_arg_val<uint32_t>(5);
    const uint32_t min_x     = get_arg_val<uint32_t>(6);
    const uint32_t min_y     = get_arg_val<uint32_t>(7);
    const uint32_t max_x     = get_arg_val<uint32_t>(8);
    const uint32_t max_y     = get_arg_val<uint32_t>(9);
    const uint32_t part_x    = get_arg_val<uint32_t>(10);
    const uint32_t part_y    = get_arg_val<uint32_t>(11);

    const bool is_leader     = (noc_index == 0) ? (is_min_u != 0) : (is_max_u != 0);
    const uint32_t leader_x  = (noc_index == 0) ? min_x : max_x;
    const uint32_t leader_y  = (noc_index == 0) ? min_y : max_y;
    const uint32_t MC_X0     = (noc_index == 0) ? min_x : max_x;
    const uint32_t MC_Y0     = (noc_index == 0) ? min_y : max_y;
    const uint32_t MC_X1     = (noc_index == 0) ? max_x : min_x;
    const uint32_t MC_Y1     = (noc_index == 0) ? max_y : min_y;

    const uint32_t half_off  = h_half * NT_H;                       // 0 or 32
    const uint32_t w1_base_p = h_half * (W1_NCHUNKS * W_CAP);
    const uint32_t w2_base_p = h_half * (W2_NCHUNKS * W_CAP);

    const uint32_t rdy_l1_addr = get_semaphore(SEM_RDY);
    const uint32_t val_l1_addr = get_semaphore(SEM_VAL);
    volatile tt_l1_ptr uint32_t* rdy_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rdy_l1_addr);
    volatile tt_l1_ptr uint32_t* val_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(val_l1_addr);
    const uint64_t leader_rdy_noc_addr = get_noc_addr(leader_x, leader_y, rdy_l1_addr);
    const uint64_t mcast_val_addr = get_noc_multicast_addr(MC_X0, MC_Y0, MC_X1, MC_Y1, val_l1_addr);

    uint32_t seq = 0;

    if constexpr (ROLE == 0) {
        constexpr auto h_a  = TensorAccessorArgs<14>();
        constexpr auto nw_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
        constexpr auto w1_a = TensorAccessorArgs<nw_a.next_compile_time_args_offset()>();
        constexpr auto w2_a = TensorAccessorArgs<w1_a.next_compile_time_args_offset()>();
        constexpr auto o_a  = TensorAccessorArgs<w2_a.next_compile_time_args_offset()>();
        constexpr auto l_a  = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
        constexpr auto y_a  = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();
        constexpr auto ex_a = TensorAccessorArgs<y_a.next_compile_time_args_offset()>();

        const uint32_t h_addr  = get_common_arg_val<uint32_t>(0);
        const uint32_t nw_addr = get_common_arg_val<uint32_t>(1);
        const uint32_t w1_addr = get_common_arg_val<uint32_t>(2);
        const uint32_t w2_addr = get_common_arg_val<uint32_t>(3);
        const uint32_t o_addr  = get_common_arg_val<uint32_t>(4);
        const uint32_t l_addr  = get_common_arg_val<uint32_t>(5);
        const uint32_t y_addr  = get_common_arg_val<uint32_t>(6);
        const uint32_t ex_addr = get_common_arg_val<uint32_t>(7);

        const auto hh  = TensorAccessor(h_a, h_addr, TB);
        const auto nww = TensorAccessor(nw_a, nw_addr, 4096);
        const auto w1  = TensorAccessor(w1_a, w1_addr, TB8);
        const auto w2  = TensorAccessor(w2_a, w2_addr, TB8);

        CircularBuffer cw1a(cb_w1a), chupd(cb_hupd), cnw(cb_nw), cnw_rm(cb_nw_rm), c1(cb_ones);
        CircularBuffer cr_part(cb_r_part), cr_peer(cb_r_peer), czl(cb_zl), czl_peer(cb_zl_peer);

        const uint32_t w_base = cw1a.get_write_ptr();
        const uint64_t mcast_w_addr = get_noc_multicast_addr(MC_X0, MC_Y0, MC_X1, MC_Y1, w_base);

        const uint32_t prdy_l1_addr = get_semaphore(SEM_PRDY);
        const uint32_t pval_l1_addr = get_semaphore(SEM_PVAL);
        volatile tt_l1_ptr uint32_t* prdy_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(prdy_l1_addr);
        volatile tt_l1_ptr uint32_t* pval_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pval_l1_addr);
        const uint64_t partner_prdy_noc   = get_noc_addr(part_x, part_y, prdy_l1_addr);
        const uint64_t partner_pval_noc   = get_noc_addr(part_x, part_y, pval_l1_addr);
        const uint64_t partner_r_peer_noc = get_noc_addr(part_x, part_y, cr_peer.get_write_ptr());
        const uint64_t partner_z_peer_noc = get_noc_addr(part_x, part_y, czl_peer.get_write_ptr());
        uint32_t pseq = 0;

        cnw_rm.reserve_back(1);
        const uint32_t nw_rm_base = cnw_rm.get_write_ptr();
        for (uint32_t s = 0; s < 4; s++) {
            noc_async_read(nww.get_noc_addr(s), nw_rm_base + s * 4096, 4096);
        }

        c1.reserve_back(1);
        uint32_t* o32 = reinterpret_cast<uint32_t*>(c1.get_write_ptr());
        #pragma GCC unroll 8
        for (uint32_t i = 0; i < 512; i++) o32[i] = 0x3F803F80u;
        asm volatile("" ::: "memory");
        c1.push_back(1);

        if constexpr (FUSE_INJ == 1) {
            CircularBuffer csel(cb_sel);
            csel.reserve_back(4);
            const uint32_t sbase = csel.get_write_ptr();
            uint32_t* sp = reinterpret_cast<uint32_t*>(sbase);
            #pragma GCC unroll 8
            for (uint32_t i = 0; i < 4 * 512; i++) sp[i] = 0;
            for (uint32_t j = 0; j < 4; j++) {
                uint32_t* tj = reinterpret_cast<uint32_t*>(sbase + j * TB);
                const uint32_t r0 = j * 8;
                #pragma GCC unroll 8
                for (uint32_t i = 0; i < 8; i++) {
                    tj[r0 + i] = 0x3F803F80u;
                    tj[128 + r0 + i] = 0x3F803F80u;
                }
            }
            asm volatile("" ::: "memory");
            csel.push_back(4);
        }

        noc_async_read_barrier();
        cnw_rm.push_back(1);

        auto push_nw_half = [&](uint32_t s, uint32_t b0) {
            const uint32_t* src_s = reinterpret_cast<const uint32_t*>(nw_rm_base + s * 4096);
            for (uint32_t b = b0; b < b0 + 16; b += 8) {
                cnw.reserve_back(8);
                const uint32_t wb = cnw.get_write_ptr();
                for (uint32_t k = 0; k < 8; k++) {
                    uint32_t* dst = reinterpret_cast<uint32_t*>(wb + k * TB);
                    const uint32_t* src = src_s + (half_off + b + k) * 16;
                    #pragma GCC unroll 8
                    for (uint32_t i = 0; i < 8; i++) {
                        uint32_t v0 = src[i];
                        uint32_t v1 = src[8 + i];
                        dst[i]       = v0;
                        dst[128 + i] = v1;
                        dst[256 + i] = v0;
                        dst[384 + i] = v1;
                    }
                }
                asm volatile("" ::: "memory");
                cnw.push_back(8);
            }
        };

        for (uint32_t w = 0; w < WAVES; w++) {
            const uint32_t it0 = w * 2;
            if (it0 * NP + pair_qid >= MT) break;
            const uint32_t b_max = (it0 + 1 < NITERS) ? 2 : 1;
            const uint32_t r0 = it0 * NP + pid;
            const uint32_t r1 = (it0 + 1) * NP + pid;
            const uint32_t b_cnt = (r0 < MT ? 1u : 0u) + ((b_max == 2 && r1 < MT) ? 1u : 0u);
            const bool active_any = (b_cnt > 0);

            // ---------------- PHASE 1: Stream & norm b_cnt rows (1 stream at a time -> 64 KB cb_hupd!) ----------------
            for (uint32_t bi = 0; bi < b_cnt; bi++) {
                const uint32_t r = (it0 + bi) * NP + pid;
                if constexpr (FUSE_INJ == 1) {
#ifdef HC1P_O_BF8
                    constexpr uint32_t TB_O = TB8;
#else
                    constexpr uint32_t TB_O = TB;
#endif
                    const auto oo = TensorAccessor(o_a, o_addr, TB_O);
                    const auto ll = TensorAccessor(l_a, l_addr, TB);
                    CircularBuffer ch_in(cb_h_in), co(cb_o), cl(cb_l);

                    if constexpr (FUSE_SH > 0) {
                        const auto yy = TensorAccessor(y_a, y_addr, TB);
                        const auto ex = TensorAccessor(ex_a, ex_addr, TB);
                        CircularBuffer cg(cb_sh_g), csho(cb_sh_o), cex(cb_ex);

                        cl.reserve_back(1);
                        cg.reserve_back(1);
                        noc_async_read(ll.get_noc_addr(r), cl.get_write_ptr(), TB);
                        noc_async_read(yy.get_noc_addr(r * NT_Y + GATE_COL), cg.get_write_ptr(), TB);
                        noc_async_read_barrier();
                        cl.push_back(1);
                        cg.push_back(1);

                        const uint32_t rot8 = (pid + h_half * 4) & 7;
                        for (uint32_t b = 0; b < NT_H; b += 8) {
                            csho.reserve_back(8);
                            const uint32_t po = csho.get_write_ptr();
                            if constexpr (FUSE_SH == 2) {
                                cex.reserve_back(8);
                                const uint32_t pe = cex.get_write_ptr();
                                for (uint32_t kk = 0; kk < 8; kk++) {
                                    const uint32_t k = (kk + rot8) & 7;
                                    const uint32_t tid = r * NT_FULL + half_off + b + k;
                                    noc_async_read(oo.get_noc_addr(tid), po + k * TB, TB);
                                    noc_async_read(ex.get_noc_addr(tid), pe + k * TB, TB);
                                }
                                noc_async_read_barrier();
                                csho.push_back(8);
                                cex.push_back(8);
                            } else {
                                for (uint32_t kk = 0; kk < 8; kk++) {
                                    const uint32_t k = (kk + rot8) & 7;
                                    noc_async_read(oo.get_noc_addr(r * NT_FULL + half_off + b + k), po + k * TB, TB);
                                }
                                noc_async_read_barrier();
                                csho.push_back(8);
                            }
                        }
                    } else {
                        cl.reserve_back(1);
                        noc_async_read(ll.get_noc_addr(r), cl.get_write_ptr(), TB);
                        noc_async_read_barrier();
                        cl.push_back(1);

                        for (uint32_t b = 0; b < NT_H; b += 16) {
                            co.reserve_back(16);
                            const uint32_t po = co.get_write_ptr();
                            const uint32_t rot16 = (pid + h_half * 8) & 15;
                            for (uint32_t kk = 0; kk < 16; kk++) {
                                const uint32_t k = (kk + rot16) & 15;
                                noc_async_read(oo.get_noc_addr(r * NT_FULL + half_off + b + k), po + k * TB_O, TB_O);
                            }
                            noc_async_read_barrier();
                            co.push_back(16);
                        }
                    }

                    for (uint32_t s = 0; s < 4; s++) {
                        const uint32_t hbase = s * KS + r * NT_FULL + half_off;
                        const uint32_t rot8 = (pid + h_half * 4 + s * 2) & 7;
                        for (uint32_t b = 0; b < NT_H; b += 8) {
                            ch_in.reserve_back(8);
                            const uint32_t ph = ch_in.get_write_ptr();
                            for (uint32_t kk = 0; kk < 8; kk++) {
                                const uint32_t k = (kk + rot8) & 7;
                                noc_async_read(hh.get_noc_addr(hbase + b + k), ph + k * TB, TB);
                            }
                            noc_async_read_barrier();
                            ch_in.push_back(8);
                        }
                        // Overlap first 16 tiles of nw[s] expansion with TRISC Pass A!
                        push_nw_half(s, 0);
                        partner_exchange(
                            cr_part, cr_peer, 1,
                            partner_r_peer_noc, partner_prdy_noc, partner_pval_noc, prdy_ptr, pval_ptr, pseq);
                        push_nw_half(s, 16);
                    }
                } else {
                    for (uint32_t s = 0; s < 4; s++) {
                        const uint32_t hbase = s * KS + r * NT_FULL + half_off;
                        const uint32_t rot16 = (pid + h_half * 8 + s * 4) & 15;
                        for (uint32_t b = 0; b < NT_H; b += 16) {
                            chupd.reserve_back(16);
                            const uint32_t ph = chupd.get_write_ptr();
                            for (uint32_t kk = 0; kk < 16; kk++) {
                                const uint32_t k = (kk + rot16) & 15;
                                noc_async_read(hh.get_noc_addr(hbase + b + k), ph + k * TB, TB);
                            }
                            noc_async_read_barrier();
                            chupd.push_back(16);
                        }
                        // Overlap first 16 tiles of nw[s] expansion with TRISC Pass A!
                        push_nw_half(s, 0);
                        partner_exchange(
                            cr_part, cr_peer, 1,
                            partner_r_peer_noc, partner_prdy_noc, partner_pval_noc, prdy_ptr, pval_ptr, pseq);
                        push_nw_half(s, 16);
                    }
                }
            }

            // ---------------- PHASE 2: w1_h even chunks (reused across b_cnt rows!) -> cb_w1a ----------------
            for (uint32_t c = 0; c < W1_NCHUNKS; c += 2) {
                mcast_chunk(
                    is_leader, active_any, q_nc, cw1a, w1, w1_base_p + c * W_CAP,
                    w_base, mcast_w_addr, leader_rdy_noc_addr, rdy_ptr, val_l1_addr, val_ptr, mcast_val_addr, seq);
            }

            // Exchange 2: b_cnt * NT1 fp32 tiles (36 KB or 72 KB) partial zl between partners in 1 write!
            if (active_any) {
                partner_exchange(
                    czl, czl_peer, b_cnt * NT1,
                    partner_z_peer_noc, partner_prdy_noc, partner_pval_noc, prdy_ptr, pval_ptr, pseq);
            }

            // ---------------- PHASE 3: w2_h even chunks (reused across b_cnt rows!) -> cb_w1a ----------------
            for (uint32_t kb = 0; kb < W2_NCHUNKS; kb += 2) {
                mcast_chunk(
                    is_leader, active_any, q_nc, cw1a, w2, w2_base_p + kb * W_CAP,
                    w_base, mcast_w_addr, leader_rdy_noc_addr, rdy_ptr, val_l1_addr, val_ptr, mcast_val_addr, seq);
            }
        }
        noc_async_atomic_barrier();
        noc_async_write_barrier();
    } else {
        // ROLE == 1: BRISC / NOC_1
        constexpr auto w1_a  = TensorAccessorArgs<14>();
        constexpr auto w2_a  = TensorAccessorArgs<w1_a.next_compile_time_args_offset()>();
        constexpr auto mix_a = TensorAccessorArgs<w2_a.next_compile_time_args_offset()>();
        constexpr auto iv_a  = TensorAccessorArgs<mix_a.next_compile_time_args_offset()>();
        constexpr auto ho_a  = TensorAccessorArgs<iv_a.next_compile_time_args_offset()>();

        const uint32_t w1_addr  = get_common_arg_val<uint32_t>(0);
        const uint32_t w2_addr  = get_common_arg_val<uint32_t>(1);
        const uint32_t mix_addr = get_common_arg_val<uint32_t>(2);
        const uint32_t iv_addr  = get_common_arg_val<uint32_t>(3);
        const uint32_t ho_addr  = get_common_arg_val<uint32_t>(4);

        const auto w1  = TensorAccessor(w1_a, w1_addr, TB8);
        const auto w2  = TensorAccessor(w2_a, w2_addr, TB8);
#ifdef HC1P_MIX_BF8
        constexpr uint32_t TB_MIX = TB8;
#else
        constexpr uint32_t TB_MIX = TB;
#endif
        const auto mmx = TensorAccessor(mix_a, mix_addr, TB_MIX);

        CircularBuffer cw1b(cb_w1b), cmix(cb_mix);
        const uint32_t w_base = cw1b.get_write_ptr();
        const uint64_t mcast_w_addr = get_noc_multicast_addr(MC_X0, MC_Y0, MC_X1, MC_Y1, w_base);

        for (uint32_t w = 0; w < WAVES; w++) {
            const uint32_t it0 = w * 2;
            if (it0 * NP + pair_qid >= MT) break;
            const uint32_t b_max = (it0 + 1 < NITERS) ? 2 : 1;
            const uint32_t r0 = it0 * NP + pid;
            const uint32_t r1 = (it0 + 1) * NP + pid;
            const uint32_t b_cnt = (r0 < MT ? 1u : 0u) + ((b_max == 2 && r1 < MT) ? 1u : 0u);
            const bool active_any = (b_cnt > 0);

            // ---------------- PHASE 1: Write half-width hout for b_cnt rows on NOC 1 ----------------
            if constexpr (FUSE_INJ == 1 && WRITE_H == 1) {
                if (active_any) {
                    const auto hho = TensorAccessor(ho_a, ho_addr, TB);
                    CircularBuffer chw(cb_hw);
                    for (uint32_t bi = 0; bi < b_cnt; bi++) {
                        const uint32_t r = (it0 + bi) * NP + pid;
                        for (uint32_t s = 0; s < 4; s++) {
                            const uint32_t hbase = s * KS + r * NT_FULL + half_off;
                            const uint32_t rot8 = (pid + h_half * 4 + s * 2) & 7;
                            for (uint32_t b = 0; b < NT_H; b += 8) {
                                chw.wait_front(8);
                                const uint32_t pw = chw.get_read_ptr();
                                for (uint32_t kk = 0; kk < 8; kk++) {
                                    const uint32_t k = (kk + rot8) & 7;
                                    noc_async_write(pw + k * TB, hho.get_noc_addr(hbase + b + k), TB);
                                }
                                noc_async_writes_flushed();
                                chw.pop_front(8);
                            }
                        }
                    }
                }
            }

            // ---------------- PHASE 2: w1_h odd chunks -> cb_w1b ----------------
            for (uint32_t c = 1; c < W1_NCHUNKS; c += 2) {
                mcast_chunk(
                    is_leader, active_any, q_nc, cw1b, w1, w1_base_p + c * W_CAP,
                    w_base, mcast_w_addr, leader_rdy_noc_addr, rdy_ptr, val_l1_addr, val_ptr, mcast_val_addr, seq);
            }

            // ---------------- PHASE 3: w2_h odd chunks + 4-col mix write per row ----------------
            for (uint32_t kb = 1; kb < W2_NCHUNKS; kb += 2) {
                mcast_chunk(
                    is_leader, active_any, q_nc, cw1b, w2, w2_base_p + kb * W_CAP,
                    w_base, mcast_w_addr, leader_rdy_noc_addr, rdy_ptr, val_l1_addr, val_ptr, mcast_val_addr, seq);
                if (active_any) {
                    const uint32_t kb_b = (kb - 1) * 2;  // 0, 4, 8, ..., 28
                    for (uint32_t bi = 0; bi < b_cnt; bi++) {
                        const uint32_t r = (it0 + bi) * NP + pid;
                        cmix.wait_front(4);
                        const uint32_t pm = cmix.get_read_ptr();
                        for (uint32_t i = 0; i < 4; i++) {
                            noc_async_write(pm + i * TB_MIX, mmx.get_noc_addr(r * NT_FULL + half_off + kb_b + i), TB_MIX);
                        }
                        noc_async_writes_flushed();
                        cmix.pop_front(4);
                    }
                }
            }

            if constexpr (COMBINE == 1) {
                if (active_any && h_half == 0) {
                    const auto iiv = TensorAccessor(iv_a, iv_addr, TB);
                    CircularBuffer civ(cb_iv);
                    civ.wait_front(b_cnt);
                    const uint32_t piv = civ.get_read_ptr();
                    for (uint32_t bi = 0; bi < b_cnt; bi++) {
                        const uint32_t r = (it0 + bi) * NP + pid;
                        noc_async_write(piv + bi * TB, iiv.get_noc_addr(r), TB);
                    }
                    noc_async_writes_flushed();
                    civ.pop_front(b_cnt);
                }
            }
        }
        noc_async_atomic_barrier();
        noc_async_write_barrier();
    }
}
