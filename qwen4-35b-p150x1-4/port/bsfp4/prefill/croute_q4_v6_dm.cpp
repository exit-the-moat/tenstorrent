// SPDX-License-Identifier: Apache-2.0
// croute_q4_v5_dm.cpp: Ultra-fast V5 220-thread on-card MoE routing + 32-core parallel planner!
// Upgrades over V4:
//   1. 5-instruction signed int32 top-16 order-preserving bf16 key (2.2x fewer RV32 ops/logit in hot loop!).
//   2. Double-buffered c_lg (2 * ET = 16 tiles) + double-buffered wt_buf (2 * 512 B) overlapping DRAM reads/writes behind top-8!
//   3. EP2 non-local expert skip (j = my_card; j < 8; j += 2) in lcnt merge, 32-core scan, and owner base_off!
// CTAs: [ROLE, NC, MAX_NR, GIDX_SLOTS, GRP_BUF_U32] + acc(lgd, cxy, gidx, back, wt, cnt)
// Common RTAs: [lgd_addr, cxy_addr, gidx_addr, back_addr, wt_addr, cnt_addr,
//               MT, valid, nact, c0_noc_x, c0_noc_y]
// Per-core RTA: [me]
// Semaphores: id 0..4 (all initial_value = 0)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t E = 256, ET = 8, K = 8, NG = 64, EPG = 4;
#ifndef CROUTE_EP_N
#define CROUTE_EP_N 1
#endif
#ifndef LG_STRIDE
#define LG_STRIDE ET
#endif
#ifndef LG_COL0
#define LG_COL0 0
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

// 3-instruction signed int32 order-preserving key for bf16 already in upper 16 bits!
// Matches bf16_order_key ordering identically for all finite/inf bf16 values.
static inline int32_t bf16_hi_key(int32_t x_hi) {
    return x_hi ^ ((x_hi >> 31) & 0x7FFF0000);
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

static inline void topk_insert(int32_t kv, uint32_t rv, uint32_t eid, int32_t* keys, uint32_t* raws, uint32_t* ids, int32_t& thr) {
    uint32_t p = K - 1;
    while (p > 0 && kv > keys[p - 1]) {
        keys[p] = keys[p - 1];
        raws[p] = raws[p - 1];
        ids[p]  = ids[p - 1];
        p--;
    }
    keys[p] = kv;
    raws[p] = rv;
    ids[p]  = eid;
    thr = keys[K - 1];
}

inline void process_rows(
    uint32_t lg_l1, uint32_t rt, uint32_t i_start, uint32_t i_end, uint32_t valid, uint32_t my_card,
    uint16_t* wt_buf, uint8_t* r_lids, uint16_t* lcnt_buf) {
    constexpr int32_t MIN_KEY = static_cast<int32_t>(0x80000000u);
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

        int32_t keys[K] = {MIN_KEY, MIN_KEY, MIN_KEY, MIN_KEY, MIN_KEY, MIN_KEY, MIN_KEY, MIN_KEY};
        uint32_t raws[K] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t ids[K]  = {0, 0, 0, 0, 0, 0, 0, 0};
        int32_t thr = MIN_KEY;

        const uint32_t fo = ((i >> 4) << 10) + ((i & 15) << 5);
        for (uint32_t et = 0; et < ET; et++) {
            const uint32_t tbase = lg_l1 + (et << 11) + fo;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(tbase);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(tbase + 512);
            const uint32_t e0 = et << 5;
#pragma GCC unroll 8
            for (uint32_t c2 = 0; c2 < 8; c2++) {
                const uint32_t pair = p0[c2];
                const int32_t kv0 = bf16_hi_key(static_cast<int32_t>(pair << 16));
                if (__builtin_expect(kv0 > thr, 0)) {
                    topk_insert(kv0, pair & 0xFFFFu, e0 + (c2 << 1), keys, raws, ids, thr);
                }
                const int32_t kv1 = bf16_hi_key(static_cast<int32_t>(pair & 0xFFFF0000u));
                if (__builtin_expect(kv1 > thr, 0)) {
                    topk_insert(kv1, pair >> 16, e0 + (c2 << 1) + 1u, keys, raws, ids, thr);
                }
            }
            const uint32_t e1 = e0 + 16;
#pragma GCC unroll 8
            for (uint32_t c2 = 0; c2 < 8; c2++) {
                const uint32_t pair = p1[c2];
                const int32_t kv0 = bf16_hi_key(static_cast<int32_t>(pair << 16));
                if (__builtin_expect(kv0 > thr, 0)) {
                    topk_insert(kv0, pair & 0xFFFFu, e1 + (c2 << 1), keys, raws, ids, thr);
                }
                const int32_t kv1 = bf16_hi_key(static_cast<int32_t>(pair & 0xFFFF0000u));
                if (__builtin_expect(kv1 > thr, 0)) {
                    topk_insert(kv1, pair >> 16, e1 + (c2 << 1) + 1u, keys, raws, ids, thr);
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
        const uint32_t inv_s = 0x40000000u / sum;
        for (uint32_t k = 0; k < K; k++) {
            const uint32_t eid = ids[k];
            erow[k] = static_cast<uint8_t>(eid);
#if CROUTE_EP_N > 1
            if ((eid % CROUTE_EP_N) != my_card) {
                wrow[k] = 0;
                continue;
            }
#endif
            const uint32_t q15 = (ex[k] * inv_s + 0x4000u) >> 15;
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

    const uint32_t per   = MT / nact;
    const uint32_t rem   = MT - per * nact;
    const uint32_t split = nact - rem;
    const uint32_t r0    = (me < nact) ? (me * per + (me > split ? (me - split) : 0u)) : 0u;
    const uint32_t nr    = (me < nact) ? (per + (me >= split ? 1u : 0u)) : 0u;

    // CB 0: double-buffered lgd (2 * ET = 16 tiles = 32 KB)
    // CB 1: st_l1 (6144 B): wt_buf0[512]@0, bk_buf[1024]@512, lcnt_b@1536, lcnt_n@2048,
    //       cxy_buf@2560, wt_buf1@3072, lcnt_t0@3584, lcnt_t1@4096, lcnt_t2@4608, mbox@5120
    CircularBuffer c_lg(0), c_st(1), c_lids(2), c_bs(3), c_bkt(4), c_gi(5), c_sc(6), c_init_n(7), c_init_t(8);

    const uint32_t st_l1   = c_st.get_write_ptr();
    const uint32_t lids_l1 = c_lids.get_write_ptr();
    volatile tt_l1_ptr uint32_t* mbox = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st_l1 + 5120);

    if constexpr (ROLE == 1) {
        if (nr == 0) return;
        c_init_n.wait_front(1);
        c_init_n.pop_front(1);
        uint16_t* wt_bufs[2] = {
            reinterpret_cast<uint16_t*>(st_l1),
            reinterpret_cast<uint16_t*>(st_l1 + 3072),
        };
        uint16_t* lcnt_n   = reinterpret_cast<uint16_t*>(st_l1 + 2048);
        uint32_t* lcnt_n32 = reinterpret_cast<uint32_t*>(lcnt_n);
        for (uint32_t e2 = 0; e2 < E / 2; e2++) lcnt_n32[e2] = 0;
        uint8_t* lids = reinterpret_cast<uint8_t*>(lids_l1);
        const uint32_t my_card = mbox[7];

        for (uint32_t r = 0; r < nr; r++) {
            const uint32_t want = r + 1u;
            while (mbox[0] < want) {}
            asm volatile("fence" ::: "memory");
            const uint32_t lg_l1 = mbox[6];
            process_rows(lg_l1, r0 + r, 6, 12, valid, my_card, wt_bufs[r & 1], lids + r * 256, lcnt_n);
            asm volatile("fence" ::: "memory");
            mbox[1] = want;
        }
        return;
    }

    const uint32_t bs_l1  = c_bs.get_write_ptr();
    const uint32_t bkt_l1 = c_bkt.get_write_ptr();
    const uint32_t gi_l1  = c_gi.get_write_ptr();
    const uint32_t sc_l1  = c_sc.get_write_ptr();

    uint16_t* wt_bufs[2] = {
        reinterpret_cast<uint16_t*>(st_l1),
        reinterpret_cast<uint16_t*>(st_l1 + 3072),
    };
    const uint32_t wt_addrs[2] = {st_l1, st_l1 + 3072};
    uint32_t* bk_buf   = reinterpret_cast<uint32_t*>(st_l1 + 512);
    uint16_t* lcnt_b   = reinterpret_cast<uint16_t*>(st_l1 + 1536);
    volatile tt_l1_ptr uint16_t* lcnt_n   = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(st_l1 + 2048);
    volatile tt_l1_ptr uint16_t* lcnt_t0  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(st_l1 + 3584);
    volatile tt_l1_ptr uint16_t* lcnt_t1  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(st_l1 + 4096);
    volatile tt_l1_ptr uint16_t* lcnt_t2  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(st_l1 + 4608);
    uint32_t* cxy_buf  = reinterpret_cast<uint32_t*>(st_l1 + 2560);

    const auto lgT = TensorAccessor(lg_a, lg_addr, 2048);
    const auto xyT = TensorAccessor(xy_a, xy_addr, 512);
    const auto wtT = TensorAccessor(wt_a, wt_addr, 512);
    const auto bkT = TensorAccessor(bk_a, bk_addr, 1024);

    noc_async_read(xyT.get_noc_addr(0), st_l1 + 2560, 512);
    noc_async_read_barrier();
    asm volatile("fence" ::: "memory");
    const uint32_t my_card = cxy_buf[127];

    // =========================================================================
    // PHASE A (550-thread BRISC+NCRISC+TRISC0+TRISC1+TRISC2 + double-buffered c_lg!)
    // =========================================================================
    uint32_t gcnt_loc[NG];
    if (nr > 0) {
        for (uint32_t m = 0; m < 8; m++) mbox[m] = 0;
        mbox[7] = my_card;
        asm volatile("fence" ::: "memory");
        c_init_n.reserve_back(1); c_init_n.push_back(1);
        c_init_t.reserve_back(1); c_init_t.push_back(1);

        uint32_t* lcnt_b32 = reinterpret_cast<uint32_t*>(lcnt_b);
        for (uint32_t e2 = 0; e2 < E / 2; e2++) lcnt_b32[e2] = 0;
        uint8_t* lids = reinterpret_cast<uint8_t*>(lids_l1);

        const uint32_t lg_base = c_lg.get_write_ptr();
        const uint32_t lg_bufs[2] = {lg_base, lg_base + ET * 2048u};

        // Fetch r = 0 first
        uint32_t cur_lg = lg_bufs[0];
        for (uint32_t et = 0; et < ET; et++) {
            noc_async_read(lgT.get_noc_addr(r0 * LG_STRIDE + LG_COL0 + et), cur_lg + et * 2048, 2048);
        }
        noc_async_read_barrier();

        for (uint32_t r = 0; r < nr; r++) {
            const uint32_t rt = r0 + r;
            const uint32_t slot = r & 1;
            const uint32_t want = r + 1u;

            // Release all 4 helpers (NCRISC + TRISC0 + TRISC1 + TRISC2) on cur_lg!
            mbox[6] = cur_lg;
            asm volatile("fence" ::: "memory");
            mbox[0] = want;

            // Issue async DRAM reads for r + 1 into the OTHER slot while all 5 threads compute r!
            const uint32_t nxt_lg = lg_bufs[slot ^ 1];
            if (r + 1 < nr) {
                const uint32_t rt1 = r0 + r + 1;
                for (uint32_t et = 0; et < ET; et++) {
                    noc_async_read(lgT.get_noc_addr(rt1 * LG_STRIDE + LG_COL0 + et), nxt_lg + et * 2048, 2048);
                }
            }

            // BRISC computes rows 0..5 while 4 helpers compute rows 6..31 & r+1 reads fly!
            process_rows(cur_lg, rt, 0, 6, valid, my_card, wt_bufs[slot], lids + r * 256, lcnt_b);

            // Wait for all 4 helpers on tile r -> fire wt write!
            while (mbox[1] < want || mbox[2] < want || mbox[3] < want || mbox[4] < want) {}
            asm volatile("fence" ::: "memory");
            noc_async_write(wt_addrs[slot], wtT.get_noc_addr(rt), 512);

            if (r + 1 < nr) {
                noc_async_read_barrier();
                cur_lg = nxt_lg;
                if (r >= 1) noc_async_writes_flushed();
            }
        }

        // Merge all 5 thread histograms -> 16B-aligned lcnt_pad @ bs_l1+2560 & scatter to NG=64 owners!
        uint16_t* lcnt_pad = reinterpret_cast<uint16_t*>(bs_l1 + 2560);
        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t e0 = g << 2;
            uint16_t* dp = lcnt_pad + g * 8;
            uint32_t gc = 0;
#if CROUTE_EP_N == 2
            for (uint32_t j = my_card; j < EPG; j += 2) {
                const uint32_t c = static_cast<uint32_t>(lcnt_b[e0 + j]) + static_cast<uint32_t>(lcnt_n[e0 + j])
                                 + static_cast<uint32_t>(lcnt_t0[e0 + j]) + static_cast<uint32_t>(lcnt_t1[e0 + j])
                                 + static_cast<uint32_t>(lcnt_t2[e0 + j]);
                dp[j] = static_cast<uint16_t>(c);
                gc += c;
            }
#else
            for (uint32_t j = 0; j < EPG; j++) {
                const uint32_t c = static_cast<uint32_t>(lcnt_b[e0 + j]) + static_cast<uint32_t>(lcnt_n[e0 + j])
                                 + static_cast<uint32_t>(lcnt_t0[e0 + j]) + static_cast<uint32_t>(lcnt_t1[e0 + j])
                                 + static_cast<uint32_t>(lcnt_t2[e0 + j]);
                dp[j] = static_cast<uint16_t>(c);
                gc += c;
            }
#endif
            gcnt_loc[g] = gc;
        }
        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t xy = cxy_buf[g];
            const uint64_t dst = get_noc_addr(xy & 0xFFFFu, xy >> 16, sc_l1 + me * 16);
            noc_async_write(bs_l1 + 2560 + g * 16, dst, 16);
        }
        noc_async_write_barrier();
        const uint32_t sem0_l1 = get_semaphore(0);
        for (uint32_t g = 0; g < NG; g++) {
            const uint32_t xy = cxy_buf[g];
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFFu, xy >> 16, sem0_l1), 1);
        }
        noc_async_atomic_barrier();
    } else {
        noc_async_read_barrier();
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
        uint32_t* send_pkg     = reinterpret_cast<uint32_t*>(sc_l1 + 2048);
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
    // PHASE B1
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

        uint32_t* bk_bufs[2] = {
            reinterpret_cast<uint32_t*>(st_l1 + 512),
            reinterpret_cast<uint32_t*>(st_l1 + 3584),
        };
        const uint32_t bk_addrs[2] = {st_l1 + 512, st_l1 + 3584};
        for (uint32_t r = 0; r < nr; r++) {
            const uint32_t rt = r0 + r;
            const uint32_t bslot = r & 1;
            uint32_t* bk_cur = bk_bufs[bslot];
            if (r >= 2) noc_async_writes_flushed();
            const uint8_t* r_lids = lids + r * 256;
            for (uint32_t i = 0; i < 32; i++) {
                const uint32_t m = rt * 32 + i;
                uint32_t* brow = bk_cur + i * K;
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
            noc_async_write(bk_addrs[bslot], bkT.get_noc_addr(rt), 1024);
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
    // PHASE B2 (64 owner cores, only 2 local experts each on EP2!)
    // =========================================================================
    if (me < NG) {
        volatile tt_l1_ptr uint32_t* sem4_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
        noc_semaphore_wait(sem4_ptr, nact);
        asm volatile("fence" ::: "memory");

        uint32_t my_slots = 0;
        uint32_t pos[EPG], pend[EPG];
        for (uint32_t j = 0; j < EPG; j++) {
            const uint32_t ns = (my_gcnt[j] + 31u) >> 5;
            pos[j] = my_slots << 5;
            pend[j] = (my_slots + ns) << 5;
            my_slots += ns;
        }
        if (my_slots > 0) {
            const uint32_t gidx_off = GRP_BUF_U32 << 2;
            uint32_t* gidx_loc = reinterpret_cast<uint32_t*>(gi_l1 + gidx_off);
            const volatile tt_l1_ptr uint32_t* grp_buf = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(gi_l1);
            for (uint32_t i = 0; i < my_gtot; i++) {
                const uint32_t v = grp_buf[i];
                if (v != 0xFFFFFFFFu) {
                    gidx_loc[pos[v >> 24]++] = v & 0xFFFFFFu;
                }
            }
            for (uint32_t j = 0; j < EPG; j++) {
                for (uint32_t p = pos[j]; p < pend[j]; p++) gidx_loc[p] = 0xFFFFFFFFu;
            }

            const auto giT = TensorAccessor(gi_a, gi_addr, 128);
            for (uint32_t s = 0; s < my_slots; s++) {
                noc_async_write(gi_l1 + gidx_off + (s << 7), giT.get_noc_addr(my_sstart0 + s), 128);
            }
        }
    }

    noc_async_write_barrier();
}
