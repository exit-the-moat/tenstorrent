// SPDX-License-Identifier: Apache-2.0
// bs2bf_dm.cpp: Ultra-fast 110-core on-device bsfp4 -> multi-tile packed native BF4/BF8 converter!
// When BS2BF_RN4=1: TRISC outputs exact bfloat16 tiles into cb_out, and BRISC packs exact
// Round-to-Nearest-Even bfloat4_b (bit-for-bit identical to ttnn.from_torch(..., bfloat4_b)!)
// bypassing Blackhole's truncating hardware bfp4 packer!
// CTAs: [ROLE, KT, NT, BT, SPG, GOFF, ACT, WTB, PT, NC, EP_N] + acc(codes, scales, sel, gt, cxy, dst_raw)
// Common RTAs: [codes_addr, scales_addr, sel_addr, gt_addr, cxy_addr, dst_addr]; Per-core RTA: [me]
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w = 0, cb_s = 1, cb_g = 3, cb_sel = 7, cb_out = 16, cb_sc = 9, cb_pk = 17;

#ifdef BS2BF_RN4
FORCE_INLINE uint32_t bf16_to_bfp4_rn(uint32_t b, uint32_t shared_exp) {
    const uint32_t exp = (b >> 7) & 0xFFu;
    const uint32_t d   = shared_exp - exp;
    if (exp == 0 || d > 3u) return 0u;
    const uint32_t s     = d + 5u;
    const uint32_t man   = 0x80u | (b & 0x7Fu);
    const uint32_t half  = 1u << (s - 1u);
    const uint32_t q_raw = (man + half - 1u + ((man >> s) & 1u)) >> s;
    const uint32_t q     = (q_raw > 7u) ? 7u : q_raw;
    return q ? (((b >> 12) & 8u) | q) : 0u;
}

FORCE_INLINE void pack_bf16_tile_to_bfp4_rn(const uint32_t* src32, uint8_t* dst) {
    uint8_t* exp_out  = dst;
    uint32_t* man_out = reinterpret_cast<uint32_t*>(dst + 64);
    for (uint32_t r = 0; r < 64; r++) {
        const uint32_t* row32 = src32 + r * 8;
        uint32_t p0 = row32[0], p1 = row32[1], p2 = row32[2], p3 = row32[3];
        uint32_t p4 = row32[4], p5 = row32[5], p6 = row32[6], p7 = row32[7];
        uint32_t emax = 0, e;
        #define CHK_PAIR(p) \
            e = ((p) >> 7) & 0xFFu; if (e > emax) emax = e; \
            e = ((p) >> 23) & 0xFFu; if (e > emax) emax = e;
        CHK_PAIR(p0); CHK_PAIR(p1); CHK_PAIR(p2); CHK_PAIR(p3);
        CHK_PAIR(p4); CHK_PAIR(p5); CHK_PAIR(p6); CHK_PAIR(p7);
        #undef CHK_PAIR
        exp_out[r] = static_cast<uint8_t>(emax);
        if (emax == 0) {
            man_out[2 * r]     = 0;
            man_out[2 * r + 1] = 0;
        } else {
            uint32_t w0 = (bf16_to_bfp4_rn(p0 & 0xFFFFu, emax))
                        | (bf16_to_bfp4_rn(p0 >> 16,     emax) << 4)
                        | (bf16_to_bfp4_rn(p1 & 0xFFFFu, emax) << 8)
                        | (bf16_to_bfp4_rn(p1 >> 16,     emax) << 12)
                        | (bf16_to_bfp4_rn(p2 & 0xFFFFu, emax) << 16)
                        | (bf16_to_bfp4_rn(p2 >> 16,     emax) << 20)
                        | (bf16_to_bfp4_rn(p3 & 0xFFFFu, emax) << 24)
                        | (bf16_to_bfp4_rn(p3 >> 16,     emax) << 28);
            uint32_t w1 = (bf16_to_bfp4_rn(p4 & 0xFFFFu, emax))
                        | (bf16_to_bfp4_rn(p4 >> 16,     emax) << 4)
                        | (bf16_to_bfp4_rn(p5 & 0xFFFFu, emax) << 8)
                        | (bf16_to_bfp4_rn(p5 >> 16,     emax) << 12)
                        | (bf16_to_bfp4_rn(p6 & 0xFFFFu, emax) << 16)
                        | (bf16_to_bfp4_rn(p6 >> 16,     emax) << 20)
                        | (bf16_to_bfp4_rn(p7 & 0xFFFFu, emax) << 24)
                        | (bf16_to_bfp4_rn(p7 >> 16,     emax) << 28);
            man_out[2 * r]     = w0;
            man_out[2 * r + 1] = w1;
        }
    }
}
#endif

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT   = get_compile_time_arg_val(1);
    constexpr uint32_t NT   = get_compile_time_arg_val(2);
    constexpr uint32_t BT   = get_compile_time_arg_val(3);
    constexpr uint32_t SPG  = get_compile_time_arg_val(4);
    constexpr uint32_t GOFF = get_compile_time_arg_val(5);
    constexpr uint32_t ACT  = get_compile_time_arg_val(6);
    constexpr uint32_t WTB  = get_compile_time_arg_val(7);   // 576 (bf4) or 1088 (bf8)
    constexpr uint32_t PT   = get_compile_time_arg_val(8);   // 8 (bf4) or 4 (bf8)
    constexpr uint32_t NC   = get_compile_time_arg_val(9);
    constexpr uint32_t EP_N = get_compile_time_arg_val(10);

    constexpr uint32_t E          = 256;
    constexpr uint32_t E_LOC      = E / EP_N;
    constexpr uint32_t NCOL       = ACT ? 2 : 1;
    constexpr uint32_t NJ_PER_E   = ACT ? (NT / 2) : NT;
    constexpr uint32_t NJ_TOT     = E_LOC * NJ_PER_E;
    constexpr uint32_t NB         = KT / BT;
    constexpr uint32_t NSO        = (KT + 15) / 16;
    constexpr uint32_t OUT_TILES  = NCOL * KT;
    constexpr uint32_t NPAGES     = OUT_TILES / PT;
    constexpr uint32_t PAGE_BYTES = PT * WTB;

    constexpr auto c_a = TensorAccessorArgs<11>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto l_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();
    constexpr auto x_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();

    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t j0 = (me * NJ_TOT) / NC;
    const uint32_t j1 = ((me + 1) * NJ_TOT) / NC;
    if (j0 >= j1) return;

    uint32_t card = 0;
    if constexpr (EP_N > 1) {
        const auto cx = TensorAccessor(x_a, get_common_arg_val<uint32_t>(4), 512);
        CircularBuffer csc(ROLE == 0 ? cb_sc : 10);
        csc.reserve_back(1);
        volatile tt_l1_ptr uint32_t* buf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(csc.get_write_ptr());
        noc_async_read(cx.get_noc_addr(0), reinterpret_cast<uint32_t>(buf), 512);
        noc_async_read_barrier();
        asm volatile("fence" ::: "memory");
        card = buf[127];
    }

    if constexpr (ROLE == 0) {
        const auto cc = TensorAccessor(c_a, get_common_arg_val<uint32_t>(0), BT * 512);
        CircularBuffer cw(cb_w);
        constexpr uint32_t BATCH = (NB >= 4) ? 4 : NB;
        for (uint32_t j = j0; j < j1; j++) {
            const uint32_t e_loc = j / NJ_PER_E;
            const uint32_t p     = j % NJ_PER_E;
            const uint32_t e     = e_loc * EP_N + card;
            for (uint32_t col = 0; col < NCOL; col++) {
                const uint32_t nt = col ? (NT / 2 + p) : p;
                const uint32_t page0 = (e * NT + nt) * NB;
                for (uint32_t i0 = 0; i0 < NB; i0 += BATCH) {
                    cw.reserve_back(BT * BATCH);
                    const uint32_t wp = cw.get_write_ptr();
                    for (uint32_t b = 0; b < BATCH; b++) {
                        noc_async_read(cc.get_noc_addr(page0 + i0 + b), wp + b * BT * 512, BT * 512);
                    }
                    noc_async_read_barrier();
                    cw.push_back(BT * BATCH);
                }
            }
        }
    } else {
        const auto ss = TensorAccessor(s_a, get_common_arg_val<uint32_t>(1), SPG);
        const auto sl = TensorAccessor(l_a, get_common_arg_val<uint32_t>(2), 2048);
        const auto gt = TensorAccessor(g_a, get_common_arg_val<uint32_t>(3), 256);
        const auto oo = TensorAccessor(o_a, get_common_arg_val<uint32_t>(5), PAGE_BYTES);
        CircularBuffer cl(cb_sel), cs(cb_s), cg(cb_g), co(cb_out);
#ifdef BS2BF_RN4
        CircularBuffer cpk(cb_pk);
        cpk.reserve_back(2);
        const uint32_t pk_base = cpk.get_write_ptr();
        uint32_t pk_slot = 0;
#endif

        cl.reserve_back(16);
        for (uint32_t t = 0; t < 16; t++) {
            noc_async_read(sl.get_noc_addr(t), cl.get_write_ptr() + t * 2048, 2048);
        }
        noc_async_read_barrier();
        cl.push_back(16);

        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t j = j0; j <= j1; j++) {
            if (j < j1) {
                const uint32_t e_loc = j / NJ_PER_E;
                const uint32_t p     = j % NJ_PER_E;
                const uint32_t e     = e_loc * EP_N + card;
                cs.reserve_back(NCOL * NSO);
                const uint32_t sp0 = cs.get_write_ptr();
                for (uint32_t col = 0; col < NCOL; col++) {
                    const uint32_t nt = col ? (NT / 2 + p) : p;
                    const uint32_t sp = sp0 + col * NSO * 1024;
                    noc_async_read(ss.get_noc_addr(e * NT + nt), sp, GOFF);
                    for (uint32_t z = GOFF; z < NSO * 1024; z += 512) {
                        const uint32_t len = (NSO * 1024 - z) < 512 ? (NSO * 1024 - z) : 512;
                        noc_async_read(zeros, sp + z, len);
                    }
                }
                cg.reserve_back(1);
                noc_async_read(gt.get_noc_addr(e), cg.get_write_ptr(), 256);
                noc_async_read_barrier();
                cs.push_back(NCOL * NSO);
                cg.push_back(1);
            }
            if (j > j0) {
                const uint32_t jp = j - 1;
                const uint32_t pg0 = jp * NPAGES;
                co.wait_front(OUT_TILES);
                const uint32_t rp = co.get_read_ptr();
#ifdef BS2BF_RN4
                for (uint32_t k = 0; k < NPAGES; k++) {
                    const uint32_t dst_l1 = pk_base + pk_slot * PAGE_BYTES;
                    for (uint32_t t = 0; t < PT; t++) {
                        const uint32_t* src_tile = reinterpret_cast<const uint32_t*>(rp + (k * PT + t) * 2048);
                        pack_bf16_tile_to_bfp4_rn(src_tile, reinterpret_cast<uint8_t*>(dst_l1 + t * WTB));
                    }
                    asm volatile("fence" ::: "memory");
                    noc_async_write(dst_l1, oo.get_noc_addr(pg0 + k), PAGE_BYTES);
                    noc_async_writes_flushed();
                    pk_slot ^= 1u;
                }
#else
                for (uint32_t k = 0; k < NPAGES; k++) {
                    noc_async_write(rp + k * PAGE_BYTES, oo.get_noc_addr(pg0 + k), PAGE_BYTES);
                }
                noc_async_writes_flushed();
#endif
                co.pop_front(OUT_TILES);
            }
        }
        noc_async_write_barrier();
    }
}
