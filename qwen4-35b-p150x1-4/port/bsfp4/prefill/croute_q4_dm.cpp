// SPDX-License-Identifier: Apache-2.0
// croute_q4_dm.cpp: Ultra-fast 220-thread (BRISC+NCRISC) on-card MoE routing + 32-core parallel planner.
// Pure RV32IM integer bf16 top-8 + LUT softmax + 32-core parallel prefix scan + 32-group 16-B scatter.
// Eliminates ttnn.topk, topk_pack, D2H, CPU moe_plan_packed, 4x H2D, and ALL host-device syncs!
//
// CTAs: [ROLE, NC, MAX_NR, GIDX_SLOTS, GRP_BUF_U32] + acc(lgd, cxy, gidx, back, wt, cnt)
// Common RTAs: [lgd_addr, cxy_addr, gidx_addr, back_addr, wt_addr, cnt_addr,
//               MT, valid, nact, c0_noc_x, c0_noc_y]
// Per-core RTA: [me]
// Semaphores: id 0..4 (all initial_value = 0)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t E = 256, ET = 8, K = 8, NG = 32;
#ifndef CROUTE_EP_N
#define CROUTE_EP_N 1
#endif

static const uint32_t EXP_HI[16] = {
    65536, 24109, 8869, 3263, 1200, 442, 162, 60, 22, 8, 3, 1, 0, 0, 0, 0
};

static const uint16_t EXP_LO[256] = {
    65535, 65280, 65026, 64772, 64520, 64268, 64018, 63768, 63520, 63272, 63025, 62780, 62535, 62291, 62048, 61806,
    61565, 61325, 61086, 60848, 60611, 60375, 60139, 59905, 59671, 59439, 59207, 58976, 58746, 58517, 58289, 58062,
    57835, 57610, 57385, 57162, 56939, 56717, 56496, 56275, 56056, 55837, 55620, 55403, 55187, 54972, 54757, 54544,
    54331, 54119, 53908, 53698, 53489, 53280, 53073, 52866, 52660, 52454, 52250, 52046, 51843, 51641, 51440, 51239,
    51039, 50841, 50642, 50445, 50248, 50052, 49857, 49663, 49469, 49276, 49084, 48893, 48702, 48512, 48323, 48135,
    47947, 47760, 47574, 47389, 47204, 47020, 46836, 46654, 46472, 46291, 46110, 45931, 45752, 45573, 45395, 45218,
    45042, 44867, 44692, 44517, 44344, 44171, 43999, 43827, 43656, 43486, 43317, 43148, 42980, 42812, 42645, 42479,
    42313, 42148, 41984, 41820, 41657, 41495, 41333, 41172, 41011, 40851, 40692, 40534, 40376, 40218, 40061, 39905,
    39750, 39595, 39440, 39286, 39133, 38981, 38829, 38677, 38527, 38376, 38227, 38078, 37929, 37781, 37634, 37487,
    37341, 37196, 37051, 36906, 36762, 36619, 36476, 36334, 36192, 36051, 35911, 35771, 35631, 35492, 35354, 35216,
    35079, 34942, 34806, 34670, 34535, 34400, 34266, 34133, 34000, 33867, 33735, 33604, 33473, 33342, 33212, 33083,
    32954, 32825, 32697, 32570, 32443, 32316, 32190, 32065, 31940, 31815, 31691, 31568, 31445, 31322, 31200, 31078,
    30957, 30836, 30716, 30596, 30477, 30358, 30240, 30122, 30005, 29888, 29771, 29655, 29539, 29424, 29310, 29195,
    29081, 28968, 28855, 28743, 28631, 28519, 28408, 28297, 28187, 28077, 27967, 27858, 27750, 27642, 27534, 27426,
    27319, 27213, 27107, 27001, 26896, 26791, 26687, 26583, 26479, 26376, 26273, 26170, 26068, 25967, 25866, 25765,
    25664, 25564, 25465, 25365, 25266, 25168, 25070, 24972, 24875, 24778, 24681, 24585, 24489, 24394, 24298, 24204,
};

// Branchless order-preserving uint16 key for bf16 (3 RV32 instructions)
inline uint32_t bf16_order_key(uint32_t b) {
    const int32_t s = static_cast<int32_t>(static_cast<int16_t>(b));
    return (b ^ (static_cast<uint32_t>(s >> 15) & 0x7FFFu) ^ 0x8000u) & 0xFFFFu;
}

inline int32_t bf16_to_q8(uint32_t b) {
    int32_t exp = static_cast<int32_t>((b >> 7) & 0xFFu) - 127;
    if (exp < -8) return 0;
    if (exp > 14) return (b & 0x8000u) ? -0x400000 : 0x400000;
    int32_t m = 128 | static_cast<int32_t>(b & 0x7Fu);
    int32_t v = (exp >= -1) ? (m << (exp + 1)) : (m >> (-1 - exp));
    return (b & 0x8000u) ? -v : v;
}

inline uint16_t q15_to_bf16(uint32_t q) {
    if (q == 0) return 0;
    int32_t bit = 31 - __builtin_clz(q);
    int32_t exp = bit - 15 + 127;
    uint32_t mant = (bit >= 8) ? ((q + (1u << (bit - 8))) >> (bit - 7))
                  : (bit == 7) ? q
                               : (q << (7 - bit));
    if (mant >= 256u) {
        mant >>= 1;
        exp++;
    }
    return static_cast<uint16_t>((exp << 7) | (mant & 0x7Fu));
}

inline void process_half_tile(
    uint32_t lg_l1, uint32_t rt, uint32_t i_start, uint32_t valid, uint32_t my_card,
    uint16_t* wt_buf, uint8_t* r_lids, uint16_t* lcnt_buf) {
    const uint32_t i_end = i_start + 16;
    for (uint32_t i = i_start; i < i_end; i++) {
        const uint32_t m = rt * 32 + i;
        uint16_t* wrow = wt_buf + i * K;
        uint8_t*  erow = r_lids + i * K;
        if (m >= valid) {
            uint32_t* w32 = reinterpret_cast<uint32_t*>(wrow);
            w32[0] = 0; w32[1] = 0; w32[2] = 0; w32[3] = 0;
            uint32_t* e32 = reinterpret_cast<uint32_t*>(erow);
            e32[0] = 0; e32[1] = 0;
            continue;
        }

        uint32_t keys[K], raws[K], ids[K];
        for (uint32_t k = 0; k < K; k++) { keys[k] = 0; raws[k] = 0; ids[k] = 0; }
        uint32_t thr = 0;

        const uint32_t fo = ((i >> 4) << 10) + ((i & 15) << 5);
        for (uint32_t et = 0; et < ET; et++) {
            const uint32_t tbase = lg_l1 + (et << 11) + fo;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(tbase);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(tbase + 512);
            const uint32_t e0 = et << 5;
            for (uint32_t c2 = 0; c2 < 8; c2++) {
                const uint32_t pair = p0[c2];
                const uint32_t rv0 = pair & 0xFFFFu;
                const uint32_t kv0 = bf16_order_key(rv0);
                if (__builtin_expect(kv0 > thr, 0)) {
                    uint32_t p = K - 1;
                    while (p > 0 && kv0 > keys[p - 1]) {
                        keys[p] = keys[p - 1]; raws[p] = raws[p - 1]; ids[p] = ids[p - 1]; p--;
                    }
                    keys[p] = kv0; raws[p] = rv0; ids[p] = e0 + (c2 << 1);
                    thr = keys[K - 1];
                }
                const uint32_t rv1 = pair >> 16;
                const uint32_t kv1 = bf16_order_key(rv1);
                if (__builtin_expect(kv1 > thr, 0)) {
                    uint32_t p = K - 1;
                    while (p > 0 && kv1 > keys[p - 1]) {
                        keys[p] = keys[p - 1]; raws[p] = raws[p - 1]; ids[p] = ids[p - 1]; p--;
                    }
                    keys[p] = kv1; raws[p] = rv1; ids[p] = e0 + (c2 << 1) + 1u;
                    thr = keys[K - 1];
                }
            }
            const uint32_t e1 = e0 + 16;
            for (uint32_t c2 = 0; c2 < 8; c2++) {
                const uint32_t pair = p1[c2];
                const uint32_t rv0 = pair & 0xFFFFu;
                const uint32_t kv0 = bf16_order_key(rv0);
                if (__builtin_expect(kv0 > thr, 0)) {
                    uint32_t p = K - 1;
                    while (p > 0 && kv0 > keys[p - 1]) {
                        keys[p] = keys[p - 1]; raws[p] = raws[p - 1]; ids[p] = ids[p - 1]; p--;
                    }
                    keys[p] = kv0; raws[p] = rv0; ids[p] = e1 + (c2 << 1);
                    thr = keys[K - 1];
                }
                const uint32_t rv1 = pair >> 16;
                const uint32_t kv1 = bf16_order_key(rv1);
                if (__builtin_expect(kv1 > thr, 0)) {
                    uint32_t p = K - 1;
                    while (p > 0 && kv1 > keys[p - 1]) {
                        keys[p] = keys[p - 1]; raws[p] = raws[p - 1]; ids[p] = ids[p - 1]; p--;
                    }
                    keys[p] = kv1; raws[p] = rv1; ids[p] = e1 + (c2 << 1) + 1u;
                    thr = keys[K - 1];
                }
            }
        }

        const int32_t qmax = bf16_to_q8(raws[0]);
        uint32_t ex[K];
        uint32_t sum = 0;
        for (uint32_t k = 0; k < K; k++) {
            const int32_t diff = qmax - bf16_to_q8(raws[k]);
            uint32_t ev = 0;
            if (diff < 4096) {
                const uint32_t d = diff < 0 ? 0u : static_cast<uint32_t>(diff);
                ev = (EXP_HI[d >> 8] * static_cast<uint32_t>(EXP_LO[d & 0xFFu])) >> 16;
            }
            ex[k] = ev;
            sum += ev;
        }
        if (sum == 0) sum = 1;
        const uint32_t half_s = sum >> 1;
        for (uint32_t k = 0; k < K; k++) {
            const uint32_t eid = ids[k];
            erow[k] = static_cast<uint8_t>(eid);
#if CROUTE_EP_N > 1
            if ((eid % CROUTE_EP_N) != my_card) {
                wrow[k] = 0;
                continue;
            }
#endif
            const uint32_t q15 = ((ex[k] << 15) + half_s) / sum;
            wrow[k] = q15_to_bf16(q15);
            lcnt_buf[eid]++;
        }
    }
}

void kernel_main() {
    constexpr uint32_t ROLE        = get_compile_time_arg_val(0);
    constexpr uint32_t NC          = get_compile_time_arg_val(1);
    constexpr uint32_t MAX_NR      = get_compile_time_arg_val(2);
    constexpr uint32_t GIDX_SLOTS  = get_compile_time_arg_val(3);
    constexpr uint32_t GRP_BUF_U32 = get_compile_time_arg_val(4);

    constexpr auto lg_a  = TensorAccessorArgs<5>();
    constexpr auto xy_a  = TensorAccessorArgs<lg_a.next_compile_time_args_offset()>();
    constexpr auto gi_a  = TensorAccessorArgs<xy_a.next_compile_time_args_offset()>();
    constexpr auto bk_a  = TensorAccessorArgs<gi_a.next_compile_time_args_offset()>();
    constexpr auto wt_a  = TensorAccessorArgs<bk_a.next_compile_time_args_offset()>();
    constexpr auto cn_a  = TensorAccessorArgs<wt_a.next_compile_time_args_offset()>();

    const uint32_t lg_addr = get_common_arg_val<uint32_t>(0);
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

    const uint32_t per = MT / nact;
    const uint32_t rem = MT - per * nact;
    const uint32_t r0  = (me < nact) ? (me * per + (me < rem ? me : rem)) : 0u;
    const uint32_t nr  = (me < nact) ? (per + (me < rem ? 1u : 0u)) : 0u;

    // CBs (all identical L1 base across all NC cores!):
    //   cb 0 : lgd tile buffer (ET = 8 tiles = 16 KB)
    //   cb 1 : st_l1 (4096 B): wt_buf[512], bk_buf[1024], lcnt_b[512], lcnt_n[512], cxy_buf[512]
    //   cb 2 : lids_l1 (max(256, MAX_NR * 256) B)
    //   cb 3 : bs_l1 (2048 B): recv_pkg[32 * 48 B = 1536 B] + my_sstart[32 B at +1536]
    //   cb 4 : bkt_l1 (Phase-B1 local bucket staging, <= 4096 B)
    //   cb 5 : gi_l1 (Phase-B2 grp_buf + gidx_loc, ~528 KB)
    //   cb 6 : scan_l1 (12288 B):
    //            [0 .. NC*16-1]          : all_lcnt_g [NC * 8] uint16 (1760 B, padded to 2048 B)
    //            [2048 .. 2048+NC*48-1]  : send_pkg   [NC * 12] uint32 (5280 B, padded to 6144 B)
    //            [8192 .. 8192+2048-1]   : c0_cnt_out [288] uint32 (Core 0 gathers 32 x 32 B here!)
    //            [10240 .. 10240+1024-1] : c0_sstart  [256] uint32 (Core 0)
    //            [11264 .. 11264+64-1]   : g_cnt_send [8] uint32 (32 B, owner cores)
    //   cb 7 : ndone_cb (1 page = 64 B, NCRISC -> BRISC handshake)
    CircularBuffer c_lg(0), c_st(1), c_lids(2), c_bs(3), c_bkt(4), c_gi(5), c_sc(6), c_nd(7);

    // Compute exact shared L1 pointers directly from CB base addresses
    const uint32_t st_l1   = c_st.get_write_ptr();
    const uint32_t lids_l1 = c_lids.get_write_ptr();

    if constexpr (ROLE == 1) {
        // NCRISC: helper thread for Phase A rows 16..31!
        if (nr == 0) return;
        uint16_t* wt_buf   = reinterpret_cast<uint16_t*>(st_l1);
        uint16_t* lcnt_n   = reinterpret_cast<uint16_t*>(st_l1 + 2048);
        uint32_t* lcnt_n32 = reinterpret_cast<uint32_t*>(lcnt_n);
        for (uint32_t e2 = 0; e2 < E / 2; e2++) lcnt_n32[e2] = 0;
        uint8_t* lids = reinterpret_cast<uint8_t*>(lids_l1);

        for (uint32_t r = 0; r < nr; r++) {
            c_lg.wait_front(ET);
            const uint32_t lg_l1 = c_lg.get_read_ptr();
            const uint32_t my_card = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st_l1 + 2560)[127];
            process_half_tile(lg_l1, r0 + r, 16, valid, my_card, wt_buf, lids + r * 256, lcnt_n);
            asm volatile("fence" ::: "memory");
            c_lg.pop_front(ET);
            c_nd.reserve_back(1);
            c_nd.push_back(1);
        }
        return;
    }

    // =========================================================================
    // ROLE == 0 (BRISC)
    // =========================================================================
    const uint32_t bs_l1  = c_bs.get_write_ptr();
    const uint32_t bkt_l1 = c_bkt.get_write_ptr();
    const uint32_t gi_l1  = c_gi.get_write_ptr();
    const uint32_t sc_l1  = c_sc.get_write_ptr();

    uint16_t* wt_buf   = reinterpret_cast<uint16_t*>(st_l1);
    uint32_t* bk_buf   = reinterpret_cast<uint32_t*>(st_l1 + 512);
    uint16_t* lcnt_b   = reinterpret_cast<uint16_t*>(st_l1 + 1536);
    uint16_t* lcnt_n   = reinterpret_cast<uint16_t*>(st_l1 + 2048);
    uint32_t* cxy_buf  = reinterpret_cast<uint32_t*>(st_l1 + 2560);

    const auto lgT = TensorAccessor(lg_a, lg_addr, 2048);
    const auto xyT = TensorAccessor(xy_a, xy_addr, 512);
    const auto wtT = TensorAccessor(wt_a, wt_addr, 512);
    const auto bkT = TensorAccessor(bk_a, bk_addr, 1024);

    // Every working core reads core_xy table (512 B, slot 127 = my_card) once at startup
    noc_async_read(xyT.get_noc_addr(0), st_l1 + 2560, 512);
    noc_async_read_barrier();
    asm volatile("fence" ::: "memory");
    const uint32_t my_card = cxy_buf[127];

    // =========================================================================
    // PHASE A (BRISC rows 0..15 overlapped with NCRISC rows 16..31!)
    // =========================================================================
    uint32_t gcnt_loc[NG];
    if (nr > 0) {
        uint32_t* lcnt_b32 = reinterpret_cast<uint32_t*>(lcnt_b);
        for (uint32_t e2 = 0; e2 < E / 2; e2++) lcnt_b32[e2] = 0;
        uint8_t* lids = reinterpret_cast<uint8_t*>(lids_l1);

        for (uint32_t r = 0; r < nr; r++) {
            const uint32_t rt = r0 + r;
            c_lg.reserve_back(ET);
            const uint32_t lg_l1 = c_lg.get_write_ptr();
            for (uint32_t et = 0; et < ET; et++) {
                noc_async_read(lgT.get_noc_addr(rt * ET + et), lg_l1 + et * 2048, 2048);
            }
            noc_async_read_barrier();
            c_lg.push_back(ET); // Wake NCRISC for rows 16..31!

            // BRISC computes rows 0..15 in parallel with NCRISC rows 16..31!
            process_half_tile(lg_l1, rt, 0, valid, my_card, wt_buf, lids + r * 256, lcnt_b);

            // Wait for NCRISC to finish rows 16..31 before writing wt page & reusing lg_l1!
            c_nd.wait_front(1);
            c_nd.pop_front(1);
            asm volatile("fence" ::: "memory");

            noc_async_write(st_l1, wtT.get_noc_addr(rt), 512);
            noc_async_writes_flushed();
        }

        // Merge lcnt_b + lcnt_n -> lcnt_b AND compute gcnt_loc[0..31], then scatter 16 B to each owner core 0..31!
        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t e0 = g << 3;
            uint32_t gc = 0;
            for (uint32_t j = 0; j < 8; j++) {
                const uint32_t c = static_cast<uint32_t>(lcnt_b[e0 + j]) + static_cast<uint32_t>(lcnt_n[e0 + j]);
                lcnt_b[e0 + j] = static_cast<uint16_t>(c);
                gc += c;
            }
            gcnt_loc[g] = gc;
        }
        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t xy = cxy_buf[g];
            const uint64_t dst = get_noc_addr(xy & 0xFFFFu, xy >> 16, sc_l1 + me * 16);
            noc_async_write(st_l1 + 1536 + g * 16, dst, 16);
        }
        noc_async_write_barrier();
        const uint32_t sem0_l1 = get_semaphore(0);
        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t xy = cxy_buf[g];
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFFu, xy >> 16, sem0_l1), 1);
        }
        noc_async_atomic_barrier();
    } else {
        noc_async_read_barrier(); // ensure cxy_buf ready for cores nact..31
    }

    // =========================================================================
    // 32-CORE PARALLEL PREFIX SCAN (owners 0..31 scan ONLY nact x 8 = 880 uint16s!)
    // =========================================================================
    uint32_t my_gcnt[8];
    uint32_t my_gtot = 0;
    if (me < NG) {
        volatile tt_l1_ptr uint32_t* sem0_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_wait(sem0_ptr, nact);
        asm volatile("fence" ::: "memory");

        const uint16_t* all_lc = reinterpret_cast<const uint16_t*>(sc_l1);
        uint32_t* send_pkg     = reinterpret_cast<uint32_t*>(sc_l1 + 2048); // nact * 12 uint32s (48 B/core)
        uint32_t* g_cnt_send   = reinterpret_cast<uint32_t*>(sc_l1 + 11264);

        uint32_t run[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t gtot = 0;
        for (uint32_t m = 0; m < nact; m++) {
            const uint16_t* lc = all_lc + m * 8;
            uint32_t* pm = send_pkg + m * 12;
            uint32_t gc = 0;
            for (uint32_t j = 0; j < 8; j++) {
                const uint32_t c = lc[j];
                pm[j] = run[j];
                run[j] += c;
                gc += c;
            }
            pm[8] = gtot;
            gtot += (gc + 3u) & ~3u;
        }
        my_gtot = gtot;
        for (uint32_t j = 0; j < 8; j++) {
            my_gcnt[j] = run[j];
            g_cnt_send[j] = run[j];
        }

        // Send 32 B of global counts to Core 0 (c0_cnt_out at sc_l1 + 8192 + me*32) + bump sem1!
        noc_async_write(sc_l1 + 11264, get_noc_addr(c0_x, c0_y, sc_l1 + 8192 + me * 32), 32);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, get_semaphore(1)), 1);
        noc_async_atomic_barrier();
    }

    // CORE 0: Tiny 256-iter global slot_start scan (~2 us!) -> write cnt to DRAM + push 32 B sstart to cores 0..31!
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
            noc_async_write(sc_l1 + 10240 + g * 32, get_noc_addr(xy & 0xFFFFu, xy >> 16, bs_l1 + 1536), 32);
        }
        noc_async_write_barrier();

        const uint32_t sem2_l1 = get_semaphore(2);
        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t xy = cxy_buf[g];
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFFu, xy >> 16, sem2_l1), 1);
        }
        noc_async_atomic_barrier();
    }

    // OWNERS 0..31: Wait sem2 == 1, add (my_sstart[j]<<5) to send_pkg[m][0..7], push 48 B to each active core m + bump sem3!
    uint32_t my_sstart0 = 0;
    if (me < NG) {
        volatile tt_l1_ptr uint32_t* sem2_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
        noc_semaphore_wait(sem2_ptr, 1);
        asm volatile("fence" ::: "memory");

        volatile tt_l1_ptr uint32_t* ss_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bs_l1 + 1536);
        uint32_t base_off[8];
        my_sstart0 = ss_ptr[0];
        for (uint32_t j = 0; j < 8; j++) base_off[j] = ss_ptr[j] << 5;

        uint32_t* send_pkg = reinterpret_cast<uint32_t*>(sc_l1 + 2048);
        for (uint32_t m = 0; m < nact; m++) {
            uint32_t* pm = send_pkg + m * 12;
            for (uint32_t j = 0; j < 8; j++) pm[j] += base_off[j];
            const uint32_t xy = cxy_buf[m];
            noc_async_write(sc_l1 + 2048 + m * 48, get_noc_addr(xy & 0xFFFFu, xy >> 16, bs_l1 + me * 48), 48);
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
    // PHASE B1: Active cores wait sem3 == 32, write back (DRAM) + 16-B scatter to owners 0..31 -> bump sem4!
    // =========================================================================
    if (nr > 0) {
        volatile tt_l1_ptr uint32_t* sem3_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
        noc_semaphore_wait(sem3_ptr, NG);
        asm volatile("fence" ::: "memory");

        volatile tt_l1_ptr uint32_t* pkg_in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bs_l1);
        uint32_t cur_base[E];
        uint32_t dst_goff[NG];
        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t e0 = g << 3;
            volatile tt_l1_ptr uint32_t* pg = pkg_in + g * 12;
            for (uint32_t j = 0; j < 8; j++) cur_base[e0 + j] = pg[j];
            dst_goff[g] = pg[8];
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
                        bkt_buf[bkt_cur[eid >> 3]++] = m | ((eid & 7u) << 24);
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
    // PHASE B2: Owner cores 0..31 wait sem4 == nact, build & write 128-B gidx pages!
    // =========================================================================
    if (me < NG) {
        volatile tt_l1_ptr uint32_t* sem4_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
        noc_semaphore_wait(sem4_ptr, nact);
        asm volatile("fence" ::: "memory");

        uint32_t my_slots = 0;
        uint32_t pos[8];
        for (uint32_t j = 0; j < 8; j++) {
            pos[j] = my_slots << 5;
            my_slots += (my_gcnt[j] + 31u) >> 5;
        }
        if (my_slots > 0) {
            const uint32_t gidx_off = GRP_BUF_U32 << 2;
            uint32_t* gidx_loc = reinterpret_cast<uint32_t*>(gi_l1 + gidx_off);
            const uint32_t total_u32 = my_slots << 5;
            for (uint32_t j = 0; j < total_u32; j++) gidx_loc[j] = 0xFFFFFFFFu;

            const uint32_t* grp_buf = reinterpret_cast<const uint32_t*>(gi_l1);
            for (uint32_t i = 0; i < my_gtot; i++) {
                const uint32_t v = grp_buf[i];
                if (v != 0xFFFFFFFFu) {
                    gidx_loc[pos[v >> 24]++] = v & 0xFFFFFFu;
                }
            }

            const auto giT = TensorAccessor(gi_a, gi_addr, 128);
            for (uint32_t s = 0; s < my_slots; s++) {
                noc_async_write(gi_l1 + gidx_off + (s << 7), giT.get_noc_addr(my_sstart0 + s), 128);
            }
        }
    }

    noc_async_write_barrier();
}
