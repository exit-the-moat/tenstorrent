// SPDX-License-Identifier: Apache-2.0
// pfg_gu_bf_ws2_dm.cpp: Multi-tile packed native BF4/BF8 Direct-Gather pfg_gu
// with GT_BLK=32/64 full-row reads + LPT hot/tail split + self-resetting INCR_GET work-stealing!
// CTAs: [ROLE, KT, NT, WTB, PT, GT_BLK, CMAX, PG_HOT, PG_MID, PG_TAIL, HOT_C, TAIL_N] + acc(w_raw, x_rm, mid, cnt, gidx)
// Common RTAs: [w_addr, x_addr, o_addr, cnt_addr, gidx_addr, ctr_x, ctr_y]; Per-core RTA: [me]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w = 0, cb_a = 2, cb_ctl = 5, cb_ctl_b = 7, cb_tbl = 6, cb_out = 16;
constexpr uint32_t cb_rm = 29, cb_gidx = 30;

FORCE_INLINE uint32_t atomic_fetch_add_u32(uint64_t ctr_noc_addr, uint32_t ret_l1_addr) {
    noc_fast_atomic_increment<noc_mode, true>(
        noc_index,
        write_at_cmd_buf,
        ctr_noc_addr,
        NOC_UNICAST_WRITE_VC,
        1 /*incr*/,
        31 /*wrap*/,
        false /*linked*/,
        false /*posted*/,
        ret_l1_addr);
    noc_async_atomic_barrier();
    asm volatile("fence" ::: "memory");
    return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ret_l1_addr);
}

FORCE_INLINE void push_ctl_word(CircularBuffer& cb, uint32_t val) {
    cb.reserve_back(1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb.get_write_ptr()) = val;
    asm volatile("fence" ::: "memory");
    cb.push_back(1);
}

void kernel_main() {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t KT      = get_compile_time_arg_val(1);
    constexpr uint32_t NT      = get_compile_time_arg_val(2);
    constexpr uint32_t WTB     = get_compile_time_arg_val(3);  // 576 (bf4) or 1088 (bf8)
    constexpr uint32_t PT      = get_compile_time_arg_val(4);  // 8 (bf4) or 4 (bf8)
    constexpr uint32_t GT_BLK  = get_compile_time_arg_val(5);  // 16, 32, or 64
    constexpr uint32_t CMAX    = get_compile_time_arg_val(6);
    constexpr uint32_t PG_HOT  = get_compile_time_arg_val(7);  // e.g. 8
    constexpr uint32_t PG_MID  = get_compile_time_arg_val(8);  // e.g. 16 (whole expert!)
    constexpr uint32_t PG_TAIL = get_compile_time_arg_val(9);  // e.g. 4 (tail filler!)
    constexpr uint32_t HOT_C   = get_compile_time_arg_val(10); // c >= HOT_C uses PG_HOT
    constexpr uint32_t TAIL_N  = get_compile_time_arg_val(11); // last TAIL_N smallest chunks use PG_TAIL

    constexpr uint32_t NP          = NT / 2;
    constexpr uint32_t PAIR_T      = 2 * KT;
    constexpr uint32_t NPAGES      = PAIR_T / PT;
    constexpr uint32_t PAGE_BYTES  = PT * WTB;
    constexpr uint32_t NSTRIPS     = KT / GT_BLK;
    constexpr uint32_t ROW_BYTES   = KT * 64;
    constexpr uint32_t STRIP_BYTES = GT_BLK * 64;

    constexpr auto w_a = TensorAccessorArgs<12>();
    constexpr auto x_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto t_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<t_a.next_compile_time_args_offset()>();

    if constexpr (ROLE == 0) {
        constexpr uint32_t E = 256, NC = PFG_NC;
        const auto cn = TensorAccessor(t_a, get_common_arg_val<uint32_t>(3), (E + 32) * 4);
        CircularBuffer csc(9), ctb(cb_tbl);
        csc.reserve_back(1);
        ctb.reserve_back(1);
        uint32_t* cnt = reinterpret_cast<uint32_t*>(csc.get_write_ptr());
        noc_async_read(cn.get_noc_addr(0), reinterpret_cast<uint32_t>(cnt), (E + 32) * 4);
        noc_async_read_barrier();
        asm volatile("fence" ::: "memory");

        const uint32_t tbl_base = ctb.get_write_ptr();
        const uint32_t ret_l1   = tbl_base;
        const uint32_t zero_l1  = tbl_base + 16;
        volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1);
        zp[0] = 0; zp[1] = 0; zp[2] = 0; zp[3] = 0;
        uint32_t* jobs = reinterpret_cast<uint32_t*>(tbl_base + 64);

        uint32_t bucket_cnt[CMAX + 1];
        for (uint32_t k = 0; k <= CMAX; k++) bucket_cnt[k] = 0;
        uint32_t n_chunks = 0;
        for (uint32_t e = 0; e < E; e++) {
            if (cnt[e] == 0) continue;
            const uint32_t ng = (cnt[e] + 31) >> 5;
            for (uint32_t g0 = 0; g0 < ng; g0 += CMAX) {
                const uint32_t c = ng - g0 < CMAX ? ng - g0 : CMAX;
                bucket_cnt[c]++;
                n_chunks++;
            }
        }
        uint32_t bucket_off[CMAX + 1];
        uint32_t acc_o = 0;
        for (uint32_t k = CMAX; k >= 1; k--) {
            bucket_off[k] = acc_o;
            acc_o += bucket_cnt[k];
        }
        uint32_t* chunks = jobs + 3072;
        uint32_t gs = 0;
        for (uint32_t e = 0; e < E; e++) {
            if (cnt[e] == 0) continue;
            const uint32_t ng = (cnt[e] + 31) >> 5;
            const uint32_t e_loc = e / PFG_EP_N;
            for (uint32_t g0 = 0; g0 < ng; g0 += CMAX) {
                const uint32_t c = ng - g0 < CMAX ? ng - g0 : CMAX;
                const uint32_t a = gs + g0;
                chunks[bucket_off[c]++] = a | (c << 12) | (e_loc << 16);
            }
            gs += ng;
        }
        const uint32_t tail_start = (n_chunks > TAIL_N) ? (n_chunks - TAIL_N) : 0;
        uint32_t nj = 0;
        for (uint32_t idx = 0; idx < n_chunks; idx++) {
            const uint32_t ck = chunks[idx];
            const uint32_t c  = (ck >> 12) & 15;
            const uint32_t pg = (idx >= tail_start) ? PG_TAIL : ((c >= HOT_C) ? PG_HOT : PG_MID);
            for (uint32_t p0 = 0; p0 < NP; p0 += pg) {
                const uint32_t cur_pg = (NP - p0) < pg ? (NP - p0) : pg;
                jobs[nj++] = ck | (p0 << 24) | ((cur_pg - 1) << 28);
            }
        }
        asm volatile("fence" ::: "memory");

        const uint32_t ctr_x  = get_common_arg_val<uint32_t>(5);
        const uint32_t ctr_y  = get_common_arg_val<uint32_t>(6);
        const uint32_t sem_l1 = get_semaphore(0);
        const uint64_t ctr_addr = get_noc_addr(ctr_x, ctr_y, sem_l1);

        const auto ww = TensorAccessor(w_a, get_common_arg_val<uint32_t>(0), PAGE_BYTES);
        CircularBuffer cw(cb_w), cct(cb_ctl), ccb(cb_ctl_b);

        while (true) {
            const uint32_t j = atomic_fetch_add_u32(ctr_addr, ret_l1);
            if (j >= nj) {
                push_ctl_word(ccb, 0);
                push_ctl_word(cct, 0);
                if (j == nj + NC - 1) {
                    noc_async_write(zero_l1, ctr_addr, 16);
                    noc_async_write_barrier();
                }
                break;
            }
            const uint32_t mt = jobs[j];
            push_ctl_word(ccb, mt);
            push_ctl_word(cct, mt);

            const uint32_t e_loc = (mt >> 16) & 255;
            const uint32_t p0    = (mt >> 24) & 15;
            const uint32_t pg    = ((mt >> 28) & 15) + 1;
            for (uint32_t dp = 0; dp < pg; dp++) {
                const uint32_t pg0 = (e_loc * NP + p0 + dp) * NPAGES;
                cw.reserve_back(PAIR_T);
                const uint32_t wp = cw.get_write_ptr();
                for (uint32_t k = 0; k < NPAGES; k++) {
                    noc_async_read(ww.get_noc_addr(pg0 + k), wp + k * PAGE_BYTES, PAGE_BYTES);
                }
                noc_async_read_barrier();
                cw.push_back(PAIR_T);
            }
        }
    } else {
#ifdef PFG_BFP8_OUT
        constexpr uint32_t OTB = 1088;
#else
        constexpr uint32_t OTB = 2048;
#endif
        const auto xx = TensorAccessor(x_a, get_common_arg_val<uint32_t>(1), ROW_BYTES);
        const auto oo = TensorAccessor(o_a, get_common_arg_val<uint32_t>(2), OTB);
        const auto gi = TensorAccessor(i_a, get_common_arg_val<uint32_t>(4), 128);
        CircularBuffer ccb(cb_ctl_b), co(cb_out), crm(cb_rm), cgi(cb_gidx);

        cgi.reserve_back(CMAX);
        const uint32_t gi_l1 = cgi.get_write_ptr();
        volatile tt_l1_ptr uint32_t* idx_buf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gi_l1);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        const uint32_t o_base = co.get_read_ptr();
        constexpr uint32_t O_RING = 2 * CMAX;
        uint32_t o_idx = 0;

        while (true) {
            ccb.wait_front(1);
            const uint32_t mt = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ccb.get_read_ptr());
            ccb.pop_front(1);
            if (mt == 0) break;

            const uint32_t a  = mt & 4095;
            const uint32_t c  = (mt >> 12) & 15;
            const uint32_t p0 = (mt >> 24) & 15;
            const uint32_t pg = ((mt >> 28) & 15) + 1;

            for (uint32_t r = 0; r < c; r++) {
                noc_async_read(gi.get_noc_addr(a + r), gi_l1 + r * 128, 128);
            }
            noc_async_read_barrier();
            asm volatile("fence" ::: "memory");

            for (uint32_t r = 0; r < c; r++) {
                volatile tt_l1_ptr uint32_t* ridx = idx_buf + r * 32;
                for (uint32_t st = 0; st < NSTRIPS; st++) {
                    crm.reserve_back(GT_BLK);
                    const uint32_t dst = crm.get_write_ptr();
                    const uint32_t col_off = st * STRIP_BYTES;
                    for (uint32_t row = 0; row < 32; row++) {
                        const uint32_t tok = ridx[row];
                        if (tok == 0xFFFFFFFFu) {
                            for (uint32_t z = 0; z < STRIP_BYTES; z += 512) {
                                noc_async_read(zeros, dst + row * STRIP_BYTES + z, 512);
                            }
                        } else {
                            noc_async_read(xx.get_noc_addr(tok, col_off), dst + row * STRIP_BYTES, STRIP_BYTES);
                        }
                    }
                    noc_async_read_barrier();
                    crm.push_back(GT_BLK);
                }
            }

            for (uint32_t dp = 0; dp < pg; dp++) {
                co.wait_front(c);
                for (uint32_t r = 0; r < c; r++) {
                    const uint32_t src = o_base + ((o_idx + r) % O_RING) * OTB;
                    noc_async_write(src, oo.get_noc_addr((a + r) * NP + p0 + dp), OTB);
                }
                noc_async_writes_flushed();
                co.pop_front(c);
                o_idx += c;
            }
        }
        noc_async_write_barrier();
    }
}
