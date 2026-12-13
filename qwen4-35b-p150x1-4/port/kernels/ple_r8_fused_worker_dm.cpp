// SPDX-License-Identifier: Apache-2.0
// ple_r8_fused_worker_dm.cpp: Q4_DEV_PLE_FUSE=1 R=8 worker data movement (64 workers on (0,0)..(7,7)).
// Stream s = m >> 4 (0..3), chunk c = m & 15 (0..15), owns tiles t0..t0+3 (t0 = 4*c).
// Expects fused pkv [1, 1, 8, 10240] bf16 TILE (WIDTH_SHARDED L1 or interleaved):
//   tiles s*64 + t0..+3 = pk[s], tiles 256 + t0..+3 = pv.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_pk    = 0;   // 4 bf16
constexpr uint32_t cb_hr    = 1;   // 4 bf16
constexpr uint32_t cb_pv    = 2;   // 4 bf16
constexpr uint32_t cb_gk    = 3;   // 4 bf16
constexpr uint32_t cb_gq    = 4;   // 4 bf16
constexpr uint32_t cb_gc    = 5;   // 4 bf16
constexpr uint32_t cb_w0    = 6;   // 4 bf16
constexpr uint32_t cb_w1    = 7;   // 4 bf16
constexpr uint32_t cb_w2    = 8;   // 4 bf16
constexpr uint32_t cb_w3    = 9;   // 4 bf16
constexpr uint32_t cb_c0    = 10;  // 4 bf16
constexpr uint32_t cb_c3    = 11;  // 4 bf16
constexpr uint32_t cb_c6    = 12;  // 4 bf16
constexpr uint32_t cb_one   = 13;  // 1 bf16 (col 0 = 1.0 for row sum)
constexpr uint32_t cb_p1    = 14;  // 3 fp32 (sp, sh, sv)
constexpr uint32_t cb_sc1   = 15;  // 2 bf16 (rsqrt_pk, rsqrt_hr broadcast rows 0..7)
constexpr uint32_t cb_p2    = 16;  // 1 fp32 (dot)
constexpr uint32_t cb_sc2   = 17;  // 2 bf16 (gsig, gvn_scale broadcast rows 0..7)
constexpr uint32_t cb_gvn   = 18;  // 4 bf16
constexpr uint32_t cb_out   = 19;  // 4 bf16
constexpr uint32_t cb_r1    = 20;  // 1 fp32 (shared L1 inbox / non-aliasing pack buffer)
constexpr uint32_t cb_r2    = 21;  // 1 fp32 (shared L1 inbox / non-aliasing pack buffer)
constexpr uint32_t cb_cbuf  = 22;  // 4 bf16 (cbuf history rows 0..8)
constexpr uint32_t cb_chist = 25;  // 4 bf16 (scratch for chist rows 0..16)

constexpr uint32_t BF_PAGE = 2048;
constexpr uint32_t F32_PAGE = 4096;

FORCE_INLINE uint32_t row_off(uint32_t r) {
    return (r < 16u) ? (r << 5) : (1024u + ((r - 16u) << 5));
}

FORCE_INLINE void copy_row(uint32_t dst_tile, uint32_t dr, uint32_t src_tile, uint32_t sr) {
    const uint32_t doff = row_off(dr);
    const uint32_t soff = row_off(sr);
    volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + doff);
    const volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_tile + soff);
    volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + doff + 512u);
    const volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_tile + soff + 512u);
    for (uint32_t w = 0; w < 8; w++) {
        d0[w] = s0[w];
        d1[w] = s1[w];
    }
}

template <typename Acc>
inline void read_rows8_4(const Acc& acc, uint32_t page0, uint32_t dst) {
    for (uint32_t k = 0; k < 4; k++) {
        const uint64_t src = acc.get_noc_addr(page0 + k);
        noc_async_read(src, dst + k * BF_PAGE, 256);
        noc_async_read(src + 512, dst + k * BF_PAGE + 512, 256);
    }
}

template <typename Acc>
inline void read_full_4(const Acc& acc, uint32_t page0, uint32_t dst) {
    for (uint32_t k = 0; k < 4; k++) {
        noc_async_read(acc.get_noc_addr(page0 + k), dst + k * BF_PAGE, BF_PAGE);
    }
}

template <typename Acc>
inline void write_full_4(const Acc& acc, uint32_t page0, uint32_t src) {
    for (uint32_t k = 0; k < 4; k++) {
        noc_async_write(src + k * BF_PAGE, acc.get_noc_addr(page0 + k), BF_PAGE);
    }
}

template <typename Acc>
inline void write_rows8_4(const Acc& acc, uint32_t page0, uint32_t src) {
    for (uint32_t k = 0; k < 4; k++) {
        const uint64_t dst = acc.get_noc_addr(page0 + k);
        noc_async_write(src + k * BF_PAGE, dst, 256);
        noc_async_write(src + k * BF_PAGE + 512, dst + 512, 256);
    }
}

inline void fill_rows8_bcast(uint32_t ptr, const volatile tt_l1_ptr uint16_t* row_vals, uint32_t stride_u16) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ptr);
    for (uint32_t r = 0; r < 8; r++) {
        const uint16_t v = row_vals[r * stride_u16];
        const uint32_t vp = (uint32_t(v) << 16) | uint32_t(v);
        const uint32_t ro = r * 8u;
        for (uint32_t i = 0; i < 8; i++) {
            p[ro + i] = vp;
            p[128u + ro + i] = vp;
        }
    }
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr auto pkv_a   = TensorAccessorArgs<1>();
    constexpr auto hr_a    = TensorAccessorArgs<pkv_a.next_compile_time_args_offset()>();
    constexpr auto w_a     = TensorAccessorArgs<hr_a.next_compile_time_args_offset()>();
    constexpr auto cb_a    = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto chist_a = TensorAccessorArgs<cb_a.next_compile_time_args_offset()>();
    constexpr auto out_a   = TensorAccessorArgs<chist_a.next_compile_time_args_offset()>();

    const uint32_t pkv_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t hr_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t w_addr     = get_common_arg_val<uint32_t>(2);
    const uint32_t cb_addr    = get_common_arg_val<uint32_t>(3);
    const uint32_t chist_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t out_addr   = get_common_arg_val<uint32_t>(5);

    const uint32_t m  = get_arg_val<uint32_t>(0);
    const uint32_t rx = get_arg_val<uint32_t>(1);
    const uint32_t ry = get_arg_val<uint32_t>(2);

    const uint32_t s = m >> 4;
    const uint32_t c = m & 15;
    const uint32_t t0 = 4 * c;
    const uint32_t s_pg = s * 64 + t0;

    CircularBuffer cr1(cb_r1), cr2(cb_r2);
    cr1.reserve_back(1);
    cr2.reserve_back(1);
    const uint32_t r1_base = cr1.get_write_ptr();
    const uint32_t r2_base = cr2.get_write_ptr();

    if constexpr (ROLE == 0) {
        const auto pkvT = TensorAccessor(pkv_a, pkv_addr, BF_PAGE);
        const auto hrT  = TensorAccessor(hr_a,  hr_addr,  BF_PAGE);
        const auto wT   = TensorAccessor(w_a,   w_addr,   BF_PAGE);

        CircularBuffer cpk(cb_pk), chr(cb_hr), cpv(cb_pv), cone(cb_one);
        cpk.reserve_back(4); chr.reserve_back(4); cpv.reserve_back(4); cone.reserve_back(1);
        read_rows8_4(pkvT, s_pg,     cpk.get_write_ptr());
        read_rows8_4(hrT,  s_pg,     chr.get_write_ptr());
        read_rows8_4(pkvT, 256 + t0, cpv.get_write_ptr());

        const uint32_t p1z = cone.get_write_ptr();
        const uint64_t z0 = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t z = 0; z < BF_PAGE; z += 512) noc_async_read(z0, p1z + z, 512);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint16_t* o16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p1z);
        for (uint32_t r = 0; r < 16; r++) {
            o16[r * 16] = 0x3F80u;
            o16[512 + r * 16] = 0x3F80u;
        }
        asm volatile("" ::: "memory");
        cone.push_back(1);
        cpk.push_back(4); chr.push_back(4); cpv.push_back(4);

        // Prefetch gk, gq, gc while Stage-1 runs
        CircularBuffer cgk(cb_gk), cgq(cb_gq), cgc(cb_gc);
        cgk.reserve_back(4); cgq.reserve_back(4); cgc.reserve_back(4);
        read_rows8_4(wT, (0 * 4 + s) * 64 + t0, cgk.get_write_ptr());
        read_rows8_4(wT, (1 * 4 + s) * 64 + t0, cgq.get_write_ptr());
        read_rows8_4(wT, (2 * 4 + s) * 64 + t0, cgc.get_write_ptr());
        noc_async_read_barrier();
        cgk.push_back(4); cgq.push_back(4); cgc.push_back(4);

        // Wait Stage-1 broadcast [rsqrt_pk[0..7], rsqrt_hr[0..7]] in r1_base (8 rows x 32 B)
        CircularBuffer csc1(cb_sc1);
        csc1.reserve_back(2);
        volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        noc_semaphore_wait(sem1, 1);
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint16_t* sc1 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(r1_base);
        fill_rows8_bcast(csc1.get_write_ptr(), sc1 + 0, 16u);
        fill_rows8_bcast(csc1.get_write_ptr() + BF_PAGE, sc1 + 1, 16u);
        asm volatile("" ::: "memory");
        csc1.push_back(2);

        // Prefetch w0..w3 + cbuf while Stage-2 runs; also prepare cb_c0 (rows 0..7 = cbuf[0..7])
        const auto cbT = TensorAccessor(cb_a, cb_addr, BF_PAGE);
        CircularBuffer cw0(cb_w0), cw1(cb_w1), cw2(cb_w2), cw3(cb_w3), ccb(cb_cbuf), cc0(cb_c0);
        cw0.reserve_back(4); cw1.reserve_back(4); cw2.reserve_back(4); cw3.reserve_back(4);
        ccb.reserve_back(4); cc0.reserve_back(4);
        read_rows8_4(wT, (3 * 4 + s) * 64 + t0, cw0.get_write_ptr());
        read_rows8_4(wT, (4 * 4 + s) * 64 + t0, cw1.get_write_ptr());
        read_rows8_4(wT, (5 * 4 + s) * 64 + t0, cw2.get_write_ptr());
        read_rows8_4(wT, (6 * 4 + s) * 64 + t0, cw3.get_write_ptr());
        read_full_4(cbT, s_pg, ccb.get_write_ptr());
        noc_async_read_barrier();
        const uint32_t pcb = ccb.get_write_ptr();
        const uint32_t pc0 = cc0.get_write_ptr();
        for (uint32_t k = 0; k < 4; k++) {
            for (uint32_t r = 0; r < 8; r++) {
                copy_row(pc0 + k * BF_PAGE, r, pcb + k * BF_PAGE, r);
            }
        }
        asm volatile("" ::: "memory");
        cw0.push_back(4); cw1.push_back(4); cw2.push_back(4); cw3.push_back(4);
        ccb.push_back(4); cc0.push_back(4);

        // Wait Stage-2 broadcast [gsig[0..7], gvn_scale[0..7]] in r2_base (8 rows x 32 B)
        CircularBuffer csc2(cb_sc2);
        csc2.reserve_back(2);
        volatile tt_l1_ptr uint32_t* sem3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
        noc_semaphore_wait(sem3, 1);
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint16_t* sc2 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(r2_base);
        fill_rows8_bcast(csc2.get_write_ptr(), sc2 + 0, 16u);
        fill_rows8_bcast(csc2.get_write_ptr() + BF_PAGE, sc2 + 1, 16u);
        asm volatile("" ::: "memory");
        csc2.push_back(2);
    } else {
        CircularBuffer cp1(cb_p1), cp2(cb_p2), ccb(cb_cbuf), cgvn(cb_gvn), cc3(cb_c3), cc6(cb_c6), cch(cb_chist), cout(cb_out);

        // Stage 1: pack 8 rows of (sp, sh, sv) [8 * 16 B = 128 B] into non-aliasing r1_base -> reducer r1_base + c * 128
        cp1.wait_front(3);
        invalidate_l1_cache();
        const uint32_t p1 = cp1.get_read_ptr();
        const volatile tt_l1_ptr uint32_t* t_sp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p1 + 0 * F32_PAGE);
        const volatile tt_l1_ptr uint32_t* t_sh = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p1 + 1 * F32_PAGE);
        const volatile tt_l1_ptr uint32_t* t_sv = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p1 + 2 * F32_PAGE);
        volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(r1_base);
        for (uint32_t r = 0; r < 8; r++) {
            d1[r * 4 + 0] = t_sp[r * 16u];
            d1[r * 4 + 1] = t_sh[r * 16u];
            d1[r * 4 + 2] = t_sv[r * 16u];
            d1[r * 4 + 3] = 0u;
        }
        asm volatile("" ::: "memory");
        noc_async_write(r1_base, get_noc_addr(rx, ry, r1_base + c * 128u), 128u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(0)), 1);
        noc_async_atomic_barrier();
        cp1.pop_front(3);

        // Stage 2: pack 8 rows of dot [8 * 4 B = 32 B] into non-aliasing r2_base -> reducer r2_base + c * 32
        cp2.wait_front(1);
        invalidate_l1_cache();
        const uint32_t p2 = cp2.get_read_ptr();
        const volatile tt_l1_ptr uint32_t* t_d = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p2);
        volatile tt_l1_ptr uint32_t* d2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(r2_base);
        for (uint32_t r = 0; r < 8; r++) {
            d2[r] = t_d[r * 16u];
        }
        asm volatile("" ::: "memory");
        noc_async_write(r2_base, get_noc_addr(rx, ry, r2_base + c * 32u), 32u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(2)), 1);
        noc_async_atomic_barrier();
        cp2.pop_front(1);

        // Stage 3: wait cb_gvn (4 tiles) & cb_cbuf (4 tiles) -> build cb_c3, cb_c6 & write chist DRAM
        cgvn.wait_front(4);
        ccb.wait_front(4);
        invalidate_l1_cache();
        cc3.reserve_back(4); cc6.reserve_back(4); cch.reserve_back(4);
        const uint32_t pgv = cgvn.get_read_ptr();
        const uint32_t pcb = ccb.get_read_ptr();
        const uint32_t pc3 = cc3.get_write_ptr();
        const uint32_t pc6 = cc6.get_write_ptr();
        const uint32_t pch = cch.get_write_ptr();

        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t kb = k * BF_PAGE;
            for (uint32_t r = 0; r < 9; r++) copy_row(pch + kb, r, pcb + kb, r);
            for (uint32_t r = 0; r < 8; r++) copy_row(pch + kb, 9 + r, pgv + kb, r);
            for (uint32_t r = 0; r < 8; r++) {
                copy_row(pc3 + kb, r, pch + kb, 3 + r);
                copy_row(pc6 + kb, r, pch + kb, 6 + r);
            }
        }
        asm volatile("" ::: "memory");
        cc3.push_back(4);
        cc6.push_back(4);

        const auto chistT = TensorAccessor(chist_a, chist_addr, BF_PAGE);
        const auto outT   = TensorAccessor(out_a, out_addr, BF_PAGE);
        write_full_4(chistT, s_pg, pch);
        cgvn.pop_front(4);
        ccb.pop_front(4);

        cout.wait_front(4);
        write_rows8_4(outT, s_pg, cout.get_read_ptr());
        noc_async_write_barrier();
        cch.push_back(4);
        cch.wait_front(4);
        cch.pop_front(4);
        cout.pop_front(4);
    }
}
