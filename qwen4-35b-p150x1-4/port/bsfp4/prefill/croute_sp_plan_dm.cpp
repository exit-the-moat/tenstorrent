// SPDX-License-Identifier: Apache-2.0
// croute_sp_plan_dm.cpp: SP-Router Stage 2 — ZERO top-8/softmax planner with NG=64 parallel owner cores!
// Upgrades:
//   1. Reads gathered pk_all [1, 1, 4*MT, 48] uint32 RM (4 * 192 B = 768 B per 32-row tile).
//   2. NG=64 owner cores (4 experts/owner = only 2 local experts on EP2 -> 2x faster Phase B2!).
//   3. Remainder tiles (rem = MT % nact) placed on NON-OWNER cores (me >= nact - rem) so owner cores
//      NEVER suffer extra Phase 1/B1 tiles before Phase B2!
//
// CTAs: [NC, MAX_NR, GIDX_SLOTS, GRP_BUF_U32] + acc(pk_all, cxy, gidx, back, wt, cnt)
// Common RTAs: [pk_addr, cxy_addr, gidx_addr, back_addr, wt_addr, cnt_addr,
//               MT, valid, nact, c0_noc_x, c0_noc_y]
// Per-core RTA: [me]
// Semaphores: id 0..4 (all initial_value = 0)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t E = 256, K = 8, NG = 64, EPG = 4; // 64 owner cores x 4 experts each = 256!
#ifndef CROUTE_EP_N
#define CROUTE_EP_N 1
#endif

void kernel_main() {
    constexpr uint32_t NC          = get_compile_time_arg_val(0);
    constexpr uint32_t MAX_NR      = get_compile_time_arg_val(1);
    constexpr uint32_t GIDX_SLOTS  = get_compile_time_arg_val(2);
    constexpr uint32_t GRP_BUF_U32 = get_compile_time_arg_val(3);

    constexpr auto pk_a = TensorAccessorArgs<4>();
    constexpr auto xy_a = TensorAccessorArgs<pk_a.next_compile_time_args_offset()>();
    constexpr auto gi_a = TensorAccessorArgs<xy_a.next_compile_time_args_offset()>();
    constexpr auto bk_a = TensorAccessorArgs<gi_a.next_compile_time_args_offset()>();
    constexpr auto wt_a = TensorAccessorArgs<bk_a.next_compile_time_args_offset()>();
    constexpr auto cn_a = TensorAccessorArgs<wt_a.next_compile_time_args_offset()>();

    const uint32_t pk_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t xy_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t gi_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t bk_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t wt_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t cn_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t MT      = get_common_arg_val<uint32_t>(6);
    const uint32_t valid   = get_common_arg_val<uint32_t>(7);
    const uint32_t nact    = get_common_arg_val<uint32_t>(8);
    const uint32_t c0_x    = get_common_arg_val<uint32_t>(9);
    const uint32_t c0_y    = get_common_arg_val<uint32_t>(10);
    const uint32_t me      = get_arg_val<uint32_t>(0);

    const uint32_t nwork = nact > NG ? nact : NG;
    if (me >= nwork) return;

    // Place extra rem tiles on HIGH core IDs (non-owners me >= nact - rem) to keep owners light!
    const uint32_t per   = MT / nact;
    const uint32_t rem   = MT - per * nact;
    const uint32_t split = nact - rem;
    const uint32_t r0    = (me < nact) ? (me * per + (me > split ? (me - split) : 0u)) : 0u;
    const uint32_t nr    = (me < nact) ? (per + (me >= split ? 1u : 0u)) : 0u;

    // CB 0: pk_in (MAX_NR * 768 B)
    // CB 1: st_l1 (4096 B): wt_buf0[512]@0, bk_buf[1024]@512, lcnt[512]@1536, cxy_buf[512]@2560, wt_buf1[512]@3072
    // CB 2: lids_l1 (MAX_NR * 256 B)
    // CB 3: bs_l1 (4096 B): pkg_in[NG * 32 B = 2048 B]@0, ss_in[16 B]@2048, lcnt_pad[NG * 16 B = 1024 B]@2560
    // CB 4: bkt_l1 (MAX_NR * 256 * 4 + 1024 B)
    // CB 5: gi_l1 ((GRP_BUF_U32 + GIDX_SLOTS * 32) * 4 B)
    // CB 6: sc_l1 (12288 B): all_lc[NC * 16 B = 1760 B]@0, send_pkg[NC * 32 B = 3520 B]@2048,
    //       cnt_out[1152 B]@8192, sstart_c0[1024 B]@10240, g_cnt_send[16 B]@11264
    CircularBuffer c_pk(0), c_st(1), c_lids(2), c_bs(3), c_bkt(4), c_gi(5), c_sc(6);

    const uint32_t pk_l1   = c_pk.get_write_ptr();
    const uint32_t st_l1   = c_st.get_write_ptr();
    const uint32_t lids_l1 = c_lids.get_write_ptr();
    const uint32_t bs_l1   = c_bs.get_write_ptr();
    const uint32_t bkt_l1  = c_bkt.get_write_ptr();
    const uint32_t gi_l1   = c_gi.get_write_ptr();
    const uint32_t sc_l1   = c_sc.get_write_ptr();

    uint16_t* wt_bufs[2] = {
        reinterpret_cast<uint16_t*>(st_l1),
        reinterpret_cast<uint16_t*>(st_l1 + 3072),
    };
    const uint32_t wt_addrs[2] = { st_l1, st_l1 + 3072 };
    uint32_t* bk_buf   = reinterpret_cast<uint32_t*>(st_l1 + 512);
    uint16_t* lcnt_b   = reinterpret_cast<uint16_t*>(st_l1 + 1536);
    uint32_t* cxy_buf  = reinterpret_cast<uint32_t*>(st_l1 + 2560);

    const auto pkT = TensorAccessor(pk_a, pk_addr, 192);
    const auto xyT = TensorAccessor(xy_a, xy_addr, 512);
    const auto bkT = TensorAccessor(bk_a, bk_addr, 1024);
    const auto wtT = TensorAccessor(wt_a, wt_addr, 512);

    // Burst-read cxy + all nr * 4 octet pages (192 B each)
    noc_async_read(xyT.get_noc_addr(0), st_l1 + 2560, 512);
    if (nr > 0) {
        for (uint32_t r = 0; r < nr; r++) {
            const uint32_t oc0 = (r0 + r) << 2;
            const uint32_t dst = pk_l1 + r * 768;
            noc_async_read(pkT.get_noc_addr(oc0),     dst,       192);
            noc_async_read(pkT.get_noc_addr(oc0 + 1), dst + 192, 192);
            noc_async_read(pkT.get_noc_addr(oc0 + 2), dst + 384, 192);
            noc_async_read(pkT.get_noc_addr(oc0 + 3), dst + 576, 192);
        }
    }
    noc_async_read_barrier();
    asm volatile("fence" ::: "memory");
    const uint32_t my_card = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st_l1 + 2560)[127];

    // =========================================================================
    // PHASE 1: Unpack lids + EP-filter wt + count lcnt + write wt_dev
    // =========================================================================
    uint32_t gcnt_loc[NG];
    if (nr > 0) {
        uint32_t* lcnt32 = reinterpret_cast<uint32_t*>(lcnt_b);
        for (uint32_t e2 = 0; e2 < E / 2; e2++) lcnt32[e2] = 0;
        uint8_t* lids = reinterpret_cast<uint8_t*>(lids_l1);

        for (uint32_t r = 0; r < nr; r++) {
            const uint32_t rt   = r0 + r;
            const uint32_t slot = r & 1;
            uint16_t* wbuf      = wt_bufs[slot];
            uint8_t*  rlids     = lids + r * 256;

            for (uint32_t q = 0; q < 4; q++) {
                const uint32_t pbase = pk_l1 + r * 768 + q * 192;
                const uint32_t* src_e32 = reinterpret_cast<const uint32_t*>(pbase);
                uint32_t*       dst_e32 = reinterpret_cast<uint32_t*>(rlids + q * 64);
                for (uint32_t w = 0; w < 16; w++) dst_e32[w] = src_e32[w];

                const uint8_t*  src_e = reinterpret_cast<const uint8_t*>(pbase);
                const uint16_t* src_w = reinterpret_cast<const uint16_t*>(pbase + 64);
                uint16_t*       dst_w = wbuf + q * 64;
                const uint32_t  m_base = rt * 32 + q * 8;

                for (uint32_t i = 0; i < 8; i++) {
                    const uint32_t m = m_base + i;
                    uint16_t* wr = dst_w + i * K;
                    if (m >= valid) {
                        uint32_t* w32 = reinterpret_cast<uint32_t*>(wr);
                        w32[0] = 0; w32[1] = 0; w32[2] = 0; w32[3] = 0;
                        continue;
                    }
                    const uint8_t*  er = src_e + i * K;
                    const uint16_t* sw = src_w + i * K;
#pragma GCC unroll 8
                    for (uint32_t k = 0; k < K; k++) {
                        const uint32_t eid = er[k];
#if CROUTE_EP_N > 1
                        if ((eid % CROUTE_EP_N) != my_card) {
                            wr[k] = 0;
                            continue;
                        }
#endif
                        wr[k] = sw[k];
                        lcnt_b[eid]++;
                    }
                }
            }
            if (r >= 2) noc_async_writes_flushed();
            noc_async_write(wt_addrs[slot], wtT.get_noc_addr(rt), 512);
        }

        // Pack 4 uint16 counts into 16 B-aligned slots (L1 NOC 16B alignment!) and scatter to 64 owners
        uint16_t* lcnt_pad = reinterpret_cast<uint16_t*>(bs_l1 + 2560);
        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t e0 = g << 2;
            uint32_t gc = 0;
            uint16_t* dp = lcnt_pad + g * 8;
            for (uint32_t j = 0; j < EPG; j++) {
                const uint16_t c = lcnt_b[e0 + j];
                dp[j] = c;
                gc += c;
            }
            gcnt_loc[g] = gc;
        }
        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t xy = cxy_buf[g];
            noc_async_write(bs_l1 + 2560 + g * 16, get_noc_addr(xy & 0xFFFFu, xy >> 16, sc_l1 + me * 16), 16);
        }
        noc_async_write_barrier();
        const uint32_t sem0_l1 = get_semaphore(0);
        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t xy = cxy_buf[g];
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFFu, xy >> 16, sem0_l1), 1);
        }
        noc_async_atomic_barrier();
    }

    // =========================================================================
    // 64-CORE PARALLEL PREFIX SCAN (4 experts/owner -> 2 local experts on EP2!)
    // =========================================================================
    uint32_t my_gcnt[EPG] = {0, 0, 0, 0};
    uint32_t my_gtot = 0;
    if (me < NG) {
        volatile tt_l1_ptr uint32_t* sem0_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_wait(sem0_ptr, nact);
        asm volatile("fence" ::: "memory");

        const uint16_t* all_lc = reinterpret_cast<const uint16_t*>(sc_l1);
        uint32_t* send_pkg     = reinterpret_cast<uint32_t*>(sc_l1 + 2048); // 8 u32 = 32 B per worker (16B-aligned!)
        uint32_t* g_cnt_send   = reinterpret_cast<uint32_t*>(sc_l1 + 11264);

        uint32_t run[EPG] = {0, 0, 0, 0};
        uint32_t gtot = 0;
        for (uint32_t m = 0; m < nact; m++) {
            const uint16_t* lc = all_lc + m * 8;
            uint32_t* pm = send_pkg + m * 8;
            uint32_t gc = 0;
#if CROUTE_EP_N == 2
            for (uint32_t j = my_card; j < EPG; j += 2) {
                const uint32_t c = lc[j];
                pm[j] = run[j];
                run[j] += c;
                gc += c;
            }
#else
            for (uint32_t j = 0; j < EPG; j++) {
                const uint32_t c = lc[j];
                pm[j] = run[j];
                run[j] += c;
                gc += c;
            }
#endif
            pm[4] = gtot;
            gtot += (gc + 3u) & ~3u;
        }
        my_gtot = gtot;
        for (uint32_t j = 0; j < EPG; j++) {
            my_gcnt[j] = run[j];
            g_cnt_send[j] = run[j];
        }

        noc_async_write(sc_l1 + 11264, get_noc_addr(c0_x, c0_y, sc_l1 + 8192 + me * 16), 16);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, get_semaphore(1)), 1);
        noc_async_atomic_barrier();
    }

    if (me == 0) {
        volatile tt_l1_ptr uint32_t* sem1_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        noc_semaphore_wait(sem1_ptr, NG);
        asm volatile("fence" ::: "memory");

        uint32_t* cnt_out   = reinterpret_cast<uint32_t*>(sc_l1 + 8192);
        uint32_t* sstart_c0 = reinterpret_cast<uint32_t*>(sc_l1 + 10240);
        uint32_t nslot = 0;
        for (uint32_t e = 0; e < E; e++) {
            sstart_c0[e] = nslot;
            nslot += (cnt_out[e] + 31u) >> 5;
        }
        cnt_out[E] = nslot;
        for (uint32_t j = 1; j < 32; j++) cnt_out[E + j] = 0;

        const auto cnT = TensorAccessor(cn_a, cn_addr, (E + 32) * 4);
        noc_async_write(sc_l1 + 8192, cnT.get_noc_addr(0), (E + 32) * 4);

        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t xy = cxy_buf[g];
            noc_async_write(sc_l1 + 10240 + g * 16, get_noc_addr(xy & 0xFFFFu, xy >> 16, bs_l1 + 2048), 16);
        }
        noc_async_write_barrier();

        const uint32_t sem2_l1 = get_semaphore(2);
        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t xy = cxy_buf[g];
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFFu, xy >> 16, sem2_l1), 1);
        }
        noc_async_atomic_barrier();
    }

    uint32_t my_sstart0 = 0;
    if (me < NG) {
        volatile tt_l1_ptr uint32_t* sem2_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
        noc_semaphore_wait(sem2_ptr, 1);
        asm volatile("fence" ::: "memory");

        volatile tt_l1_ptr uint32_t* ss_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bs_l1 + 2048);
        uint32_t base_off[EPG];
        my_sstart0 = ss_ptr[0];
#if CROUTE_EP_N == 2
        for (uint32_t j = my_card; j < EPG; j += 2) base_off[j] = ss_ptr[j] << 5;
#else
        for (uint32_t j = 0; j < EPG; j++) base_off[j] = ss_ptr[j] << 5;
#endif

        uint32_t* send_pkg = reinterpret_cast<uint32_t*>(sc_l1 + 2048);
        for (uint32_t m = 0; m < nact; m++) {
            uint32_t* pm = send_pkg + m * 8;
#if CROUTE_EP_N == 2
            for (uint32_t j = my_card; j < EPG; j += 2) pm[j] += base_off[j];
#else
            for (uint32_t j = 0; j < EPG; j++) pm[j] += base_off[j];
#endif
            const uint32_t xy = cxy_buf[m];
            noc_async_write(sc_l1 + 2048 + m * 32, get_noc_addr(xy & 0xFFFFu, xy >> 16, bs_l1 + me * 32), 32);
        }
        noc_async_write_barrier();

        const uint32_t sem3_l1 = get_semaphore(3);
        for (uint32_t m = 0; m < nact; m++) {
            const uint32_t xy = cxy_buf[m];
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFFu, xy >> 16, sem3_l1), 1);
        }
        noc_async_atomic_barrier();
    }

    // =========================================================================
    // PHASE B1: Emit back_dev & scatter per-group token buckets to 64 owners
    // =========================================================================
    if (nr > 0) {
        volatile tt_l1_ptr uint32_t* sem3_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
        noc_semaphore_wait(sem3_ptr, NG);
        asm volatile("fence" ::: "memory");

        volatile tt_l1_ptr uint32_t* pkg_in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bs_l1);
        uint32_t cur_base[E];
        uint32_t dst_goff[NG];
        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t e0 = g << 2;
            volatile tt_l1_ptr uint32_t* pg = pkg_in + g * 8;
#if CROUTE_EP_N == 2
            for (uint32_t j = my_card; j < EPG; j += 2) cur_base[e0 + j] = pg[j];
#else
            for (uint32_t j = 0; j < EPG; j++) cur_base[e0 + j] = pg[j];
#endif
            dst_goff[g] = pg[4];
        }

        uint32_t bkt_off[NG], bkt_cur[NG], bkt_pad[NG];
        uint32_t acc = 0;
        for (uint32_t g = 0; g < NG; g++) {
            bkt_off[g] = acc;
            bkt_cur[g] = acc;
            const uint32_t pd = (gcnt_loc[g] + 3u) & ~3u;
            bkt_pad[g] = pd;
            acc += pd;
        }
        uint32_t* bkt_buf = reinterpret_cast<uint32_t*>(bkt_l1);
        const uint8_t* lids = reinterpret_cast<const uint8_t*>(lids_l1);

        for (uint32_t r = 0; r < nr; r++) {
            const uint32_t rt = r0 + r;
            const uint8_t* r_lids = lids + r * 256;
            for (uint32_t i = 0; i < 32; i++) {
                const uint32_t m = rt * 32 + i;
                uint32_t* brow = bk_buf + i * K;
                if (m >= valid) {
                    for (uint32_t k = 0; k < K; k++) brow[k] = 0xFFFFFFFFu;
                } else {
                    const uint8_t* erow = r_lids + i * K;
                    for (uint32_t k = 0; k < K; k++) {
                        const uint32_t eid = erow[k];
#if CROUTE_EP_N > 1
                        if ((eid % CROUTE_EP_N) != my_card) {
                            brow[k] = 0xFFFFFFFFu;
                            continue;
                        }
#endif
                        brow[k] = cur_base[eid]++;
                        bkt_buf[bkt_cur[eid >> 2]++] = m | ((eid & 3u) << 24);
                    }
                }
            }
            noc_async_write(st_l1 + 512, bkT.get_noc_addr(rt), 1024);
            noc_async_writes_flushed();
        }

        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t pd = bkt_pad[g];
            if (pd == 0) continue;
            const uint32_t end = bkt_off[g] + pd;
            for (uint32_t p = bkt_cur[g]; p < end; p++) bkt_buf[p] = 0xFFFFFFFFu;
            const uint32_t xy = cxy_buf[g];
            noc_async_write(bkt_l1 + (bkt_off[g] << 2), get_noc_addr(xy & 0xFFFFu, xy >> 16, gi_l1 + (dst_goff[g] << 2)), pd << 2);
        }
        noc_async_write_barrier();

        const uint32_t sem4_l1 = get_semaphore(4);
        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t xy = cxy_buf[g];
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFFu, xy >> 16, sem4_l1), 1);
        }
        noc_async_atomic_barrier();
    }

    // =========================================================================
    // PHASE B2: 64 owner cores pack & write gidx_dev (only 2 local experts each on EP2!)
    // =========================================================================
    if (me < NG) {
        volatile tt_l1_ptr uint32_t* sem4_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
        noc_semaphore_wait(sem4_ptr, nact);
        asm volatile("fence" ::: "memory");

        uint32_t loc_cur[EPG], loc_end[EPG];
        uint32_t tot_slots = 0;
        for (uint32_t j = 0; j < EPG; j++) {
            const uint32_t ns = (my_gcnt[j] + 31u) >> 5;
            loc_cur[j] = tot_slots << 5;
            loc_end[j] = (tot_slots + ns) << 5;
            tot_slots += ns;
        }
        uint32_t* out_buf = reinterpret_cast<uint32_t*>(gi_l1 + (GRP_BUF_U32 << 2));
        const volatile tt_l1_ptr uint32_t* in_buf = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(gi_l1);
        for (uint32_t i = 0; i < my_gtot; i++) {
            const uint32_t v = in_buf[i];
            if (v == 0xFFFFFFFFu) continue;
            const uint32_t j = v >> 24;
            out_buf[loc_cur[j]++] = v & 0x00FFFFFFu;
        }
        for (uint32_t j = 0; j < EPG; j++) {
            for (uint32_t p = loc_cur[j]; p < loc_end[j]; p++) out_buf[p] = 0xFFFFFFFFu;
        }

        const auto giT = TensorAccessor(gi_a, gi_addr, 128);
        const uint32_t out_l1 = gi_l1 + (GRP_BUF_U32 << 2);
        for (uint32_t s = 0; s < tot_slots; s++) {
            noc_async_write(out_l1 + (s << 7), giT.get_noc_addr(my_sstart0 + s), 128);
        }
    }
    noc_async_write_barrier();
}
