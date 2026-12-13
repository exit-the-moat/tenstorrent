// SPDX-License-Identifier: Apache-2.0
// croute_sp_top8_dm.cpp: SP-Router Stage 1 — 220-thread 8-row octet top-8 + softmax renorm!
// Runs on sharded lgd_sp [1, 1, C_sp, 256] (C_sp = C/2 = 4096 -> NOCT = 512 8-row octets across 110 cores = max 20 rows/RISC!).
// Writes pk_sp [1, 1, NOCT, 48] uint32 RM (192 B/page, 64B-aligned: 64 B uint8 lids + 128 B bf16 wt; 96 KB total!).
//
// CTAs: [ROLE, NC] + acc(lgd_sp, cxy, pk_sp)
// Common RTAs: [lgd_addr, cxy_addr, pk_addr, NOCT, C_sp, valid]
// Per-core RTA: [me]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t ET = 8, K = 8;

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

// Process 4 rows [i_start .. i_start + 3] of an 8-row octet buffer (ET * 512 B: per et, 256 B faceA + 256 B faceB).
// Writes lids into pk_base + i*8 (64 B total) and wt into pk_base + 64 + i*16 (128 B total).
inline void process_4rows(
    uint32_t lg_l1, uint32_t row_base, uint32_t i_start, uint32_t valid, uint32_t pk_base) {
    constexpr int32_t MIN_KEY = static_cast<int32_t>(0x80000000u);
    uint8_t*  lids_out = reinterpret_cast<uint8_t*>(pk_base);
    uint16_t* wt_out   = reinterpret_cast<uint16_t*>(pk_base + 64);
    for (uint32_t i = i_start; i < i_start + 4; i++) {
        const uint32_t m = row_base + i;
        uint8_t*  erow = lids_out + i * K;
        uint16_t* wrow = wt_out + i * K;
        if (m >= valid) {
            uint32_t* e32 = reinterpret_cast<uint32_t*>(erow);
            e32[0] = 0; e32[1] = 0;
            uint32_t* w32 = reinterpret_cast<uint32_t*>(wrow);
            w32[0] = 0; w32[1] = 0; w32[2] = 0; w32[3] = 0;
            continue;
        }

        int32_t  keys[K] = {MIN_KEY, MIN_KEY, MIN_KEY, MIN_KEY, MIN_KEY, MIN_KEY, MIN_KEY, MIN_KEY};
        uint32_t raws[K] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t ids[K]  = {0, 0, 0, 0, 0, 0, 0, 0};
        int32_t  thr = MIN_KEY;

        const uint32_t fo = i << 5; // 32 B per row inside the 256 B half-face
        for (uint32_t et = 0; et < ET; et++) {
            const uint32_t tbase = lg_l1 + (et << 9) + fo;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(tbase);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(tbase + 256);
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
        const uint32_t half_s = sum >> 1;
        for (uint32_t k = 0; k < K; k++) {
            erow[k] = static_cast<uint8_t>(ids[k]);
            const uint32_t q15 = ((ex[k] << 15) + half_s) / sum;
            wrow[k] = q15_to_bf16(q15);
        }
    }
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NC   = get_compile_time_arg_val(1);

    constexpr auto lg_a = TensorAccessorArgs<2>();
    constexpr auto xy_a = TensorAccessorArgs<lg_a.next_compile_time_args_offset()>();
    constexpr auto pk_a = TensorAccessorArgs<xy_a.next_compile_time_args_offset()>();

    const uint32_t lg_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t xy_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t pk_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t NOCT    = get_common_arg_val<uint32_t>(3);
    const uint32_t C_sp    = get_common_arg_val<uint32_t>(4);
    const uint32_t valid   = get_common_arg_val<uint32_t>(5);
    const uint32_t me      = get_arg_val<uint32_t>(0);

    const uint32_t nact = NOCT < NC ? NOCT : NC;
    if (me >= nact) return;

    const uint32_t per = NOCT / nact;
    const uint32_t rem = NOCT - per * nact;
    const uint32_t o0  = me * per + (me < rem ? me : rem);
    const uint32_t no  = per + (me < rem ? 1u : 0u);

    // CB 0: double-buffered octets (2 * 4096 B, page = 4096 B)
    // CB 1: scratch (2048 B): pk_buf0[192] @ +0, pk_buf1[192] @ +256, cxy_buf[512] @ +1024
    // CB 2: nd signal (2 pages of 16 B)
    CircularBuffer c_lg(0), c_st(1), c_nd(2);
    const uint32_t st_l1 = c_st.get_write_ptr();
    const uint32_t pk_addrs[2] = { st_l1, st_l1 + 256 };

    if constexpr (ROLE == 1) {
        for (uint32_t r = 0; r < no; r++) {
            c_lg.wait_front(1);
            const uint32_t lg_l1 = c_lg.get_read_ptr();
            const uint32_t my_card = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st_l1 + 1024)[127];
            const uint32_t row_base = my_card * C_sp + (o0 + r) * 8;
            process_4rows(lg_l1, row_base, 4, valid, pk_addrs[r & 1]);
            asm volatile("fence" ::: "memory");
            c_lg.pop_front(1);
            c_nd.reserve_back(1);
            c_nd.push_back(1);
        }
        return;
    }

    const auto lgT = TensorAccessor(lg_a, lg_addr, 2048);
    const auto xyT = TensorAccessor(xy_a, xy_addr, 512);
    const auto pkT = TensorAccessor(pk_a, pk_addr, 192);

    auto read_octet = [&](uint32_t oc, uint32_t dst_l1) {
        const uint32_t rt   = oc >> 2;
        const uint32_t q    = oc & 3u;
        const uint32_t f0   = ((q >> 1) << 10) + ((q & 1u) << 8); // face 0/2 + 0/256
        const uint32_t f1   = f0 + 512;                           // face 1/3 + 0/256
        for (uint32_t et = 0; et < ET; et++) {
            const uint32_t tid = rt * ET + et;
            noc_async_read(lgT.get_noc_addr(tid, f0), dst_l1 + (et << 9),       256);
            noc_async_read(lgT.get_noc_addr(tid, f1), dst_l1 + (et << 9) + 256, 256);
        }
    };

    noc_async_read(xyT.get_noc_addr(0), st_l1 + 1024, 512);
    c_lg.reserve_back(1);
    uint32_t cur_lg = c_lg.get_write_ptr();
    read_octet(o0, cur_lg);
    noc_async_read_barrier();
    asm volatile("fence" ::: "memory");
    const uint32_t my_card = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st_l1 + 1024)[127];
    c_lg.push_back(1);

    for (uint32_t r = 0; r < no; r++) {
        const uint32_t oc = o0 + r;
        const uint32_t slot = r & 1;

        uint32_t nxt_lg = 0;
        if (r + 1 < no) {
            c_lg.reserve_back(1);
            nxt_lg = c_lg.get_write_ptr();
            read_octet(oc + 1, nxt_lg);
        }

        const uint32_t row_base = my_card * C_sp + oc * 8;
        process_4rows(cur_lg, row_base, 0, valid, pk_addrs[slot]);

        c_nd.wait_front(1);
        c_nd.pop_front(1);
        asm volatile("fence" ::: "memory");
        noc_async_write(pk_addrs[slot], pkT.get_noc_addr(oc), 192);

        if (r + 1 < no) {
            noc_async_read_barrier();
            c_lg.push_back(1);
            cur_lg = nxt_lg;
            if (r >= 1) noc_async_writes_flushed();
        }
    }
    noc_async_write_barrier();
}
