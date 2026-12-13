// SPDX-License-Identifier: Apache-2.0
// croute_q4_v6_compute.cpp: 330-thread TRISC0+TRISC1+TRISC2 Phase-A helper for 550-thread croute_q4_v6!
// Runs rows [12..18] on UNPACK (TRISC0), [19..25] on MATH (TRISC1), [26..31] on PACK (TRISC2) in parallel
// with BRISC [0..5] and NCRISC [6..11] -> 2.29x more RV32 threads on Phase A!
// CTAs: [NC]; Common RTAs: [MT, valid, nact]; Per-core RTA: [me]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t E = 256, ET = 8, K = 8;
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

static inline int32_t bf16_hi_key(int32_t x_hi) {
    return x_hi ^ ((x_hi >> 31) & 0x7FFF0000);
}

static inline int32_t bf16_to_q8(uint32_t b) {
    int32_t exp = static_cast<int32_t>((b >> 7) & 0xFFu) - 127;
    if (exp < -8) return 0;
    if (exp > 14) return (b & 0x8000u) ? -0x400000 : 0x400000;
    int32_t m = 128 | static_cast<int32_t>(b & 0x7Fu);
    int32_t v = (exp >= -1) ? (m << (exp + 1)) : (m >> (-1 - exp));
    return (b & 0x8000u) ? -v : v;
}

static inline uint16_t q15_to_bf16(uint32_t q) {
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

static inline void process_rows(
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

static inline void run_worker(
    uint32_t st_l1, uint32_t lids_l1, uint32_t r0, uint32_t nr, uint32_t valid,
    uint32_t i_start, uint32_t i_end, uint32_t lcnt_off, uint32_t done_idx) {
    uint16_t* wt_bufs[2] = {
        reinterpret_cast<uint16_t*>(st_l1),
        reinterpret_cast<uint16_t*>(st_l1 + 3072),
    };
    uint16_t* lcnt = reinterpret_cast<uint16_t*>(st_l1 + lcnt_off);
    uint32_t* lcnt32 = reinterpret_cast<uint32_t*>(lcnt);
    for (uint32_t e2 = 0; e2 < E / 2; e2++) lcnt32[e2] = 0;
    uint8_t* lids = reinterpret_cast<uint8_t*>(lids_l1);
    volatile tt_l1_ptr uint32_t* mbox = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st_l1 + 5120);
    const uint32_t my_card = mbox[7];

    for (uint32_t r = 0; r < nr; r++) {
        const uint32_t want = r + 1u;
        while (mbox[0] < want) {}
        asm volatile("fence" ::: "memory");
        const uint32_t lg_l1 = mbox[6];
        process_rows(lg_l1, r0 + r, i_start, i_end, valid, my_card, wt_bufs[r & 1], lids + r * 256, lcnt);
        asm volatile("fence" ::: "memory");
        mbox[done_idx] = want;
    }
}

void kernel_main() {
    const uint32_t MT    = get_common_arg_val<uint32_t>(0);
    const uint32_t valid = get_common_arg_val<uint32_t>(1);
    const uint32_t nact  = get_common_arg_val<uint32_t>(2);
    const uint32_t me    = get_arg_val<uint32_t>(0);

    if (me >= nact) return;
    const uint32_t per   = MT / nact;
    const uint32_t rem   = MT - per * nact;
    const uint32_t split = nact - rem;
    const uint32_t r0    = me * per + (me > split ? (me - split) : 0u);
    const uint32_t nr    = per + (me >= split ? 1u : 0u);
    if (nr == 0) return;

    cb_wait_front(8, 1);
    cb_pop_front(8, 1);
    uint32_t st_l1 = 0, lids_l1 = 0;
    UNPACK(({
        st_l1   = get_local_cb_interface(1).fifo_rd_ptr << 4;
        lids_l1 = get_local_cb_interface(2).fifo_rd_ptr << 4;
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, st_l1);
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, lids_l1);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, st_l1);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, lids_l1);
        run_worker(st_l1, lids_l1, r0, nr, valid, 12, 19, 3584, 2);
    }));
    MATH(({
        st_l1   = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        lids_l1 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        run_worker(st_l1, lids_l1, r0, nr, valid, 19, 26, 4096, 3);
    }));
    PACK(({
        st_l1   = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        lids_l1 = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        run_worker(st_l1, lids_l1, r0, nr, valid, 26, 32, 4608, 4);
    }));
}
