// SPDX-License-Identifier: Apache-2.0
// ink2: attention-residual read with the source rms inside (ARes4), reader of core k (tiles c0 .. c0+PER-1 of H):
// A_t = the zero-padded query tile (rows 0..K-1, pre-scaled bf16) with the raw bf16 source rows x_i placed at rows 8+i
// (64-byte aligned DRAM row reads into a staging area, then 32-byte L1 copies). Plus the constant tiles: score mask,
// row mask, diagonal mask (rows/cols 8..15), ones.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_a32 = 20, cb_a = 1, cb_m = 3, cb_r = 4, cb_one = 5, cb_dm = 13, cb_pm = 17;

// S53 A4_SROW (verify, M rows): the token row read from [1,1,32,H] sources (bf16 odd rows via 64-byte aligned staging)
#ifndef A4_SROW
#define A4_SROW 0
#endif
#ifdef A4_RTROW   // S67: the token row as a runtime arg (one kernel binary for all M parts of ARes4M): locals in kernel_main
#define A4CE
#else
constexpr uint32_t A4R = A4_SROW;
constexpr uint32_t A4O32 = ((A4R >> 4) * 2) * 1024 + (A4R & 15) * 64;
constexpr uint32_t A4O16 = ((A4R >> 4) * 2) * 512 + (A4R & 15) * 32;
constexpr bool A4ODD = (A4O16 % 64) != 0;
#define A4CE constexpr
#endif
void kernel_main() {
#ifdef A4_RTROW
    const uint32_t A4R = get_arg_val<uint32_t>(A4_RTROW);
    const uint32_t A4O32 = ((A4R >> 4) * 2) * 1024 + (A4R & 15) * 64;
    const uint32_t A4O16 = ((A4R >> 4) * 2) * 512 + (A4R & 15) * 32;
    const bool A4ODD = (A4O16 % 64) != 0;
#endif
    constexpr uint32_t PER = get_compile_time_arg_val(0);
    const uint32_t NSRC = get_arg_val<uint32_t>(7);    // S10e: runtime (compile-time slot 1 unused)
    const uint32_t MASK32 = get_arg_val<uint32_t>(8);  // bit i: source i is fp32 (runtime, slot 2 unused)
    constexpr uint32_t NORMK = get_compile_time_arg_val(3);    // > 0: weighted norm of the K output rows (weights in args)
    constexpr uint32_t SPLITK = get_compile_time_arg_val(4);   // > 0: split output, Sel_j tiles from the constant shard
    constexpr auto q_a = TensorAccessorArgs<5>();
    constexpr auto s_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto m_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<m_a.next_compile_time_args_offset()>();
    const uint32_t k = get_arg_val<uint32_t>(0);
    const uint32_t q_addr = get_arg_val<uint32_t>(1), m_addr = get_arg_val<uint32_t>(2), r_addr = get_arg_val<uint32_t>(3),
                   one_addr = get_arg_val<uint32_t>(4), dm_addr = get_arg_val<uint32_t>(5), pm_addr = get_arg_val<uint32_t>(6);
    const uint32_t c0 = k * PER;
    constexpr uint32_t tb = 2048, tf = 4096;
    const auto q = TensorAccessor(q_a, q_addr, tb);
    CircularBuffer ca(cb_a), cm(cb_m), cr(cb_r), co(cb_one), cd(cb_dm), cp(cb_pm);
    ca.reserve_back(PER);
    cp.reserve_back(1);
    cm.reserve_back(1);
    cr.reserve_back(1);
    co.reserve_back(1);
    cd.reserve_back(1);
    const uint32_t a0 = ca.get_write_ptr();
    uint32_t a32 = 0;
    if (MASK32 != 0) {   // A32 = zero tiles (local fill, covered by the barrier below)
        CircularBuffer c32(cb_a32);
        c32.reserve_back(PER);
        a32 = c32.get_write_ptr();
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);   // one zero tile, then local copies (S10b)
        for (uint32_t o = 0; o < tf; o += 512) {
            noc_async_read(zeros, a32 + o, 512);
        }
        noc_async_read_barrier();
        for (uint32_t u = 1; u < PER; u++) {
            noc_async_read(get_noc_addr(a32), a32 + u * tf, tf);
        }
    }
    for (uint32_t t = 0; t < PER; t++) {
        noc_async_read(q.get_noc_addr(c0 + t, 0), a0 + t * tb, tb);   // query tile: q_j at row 2j+1, all other rows zero
    }
    // constants from this core's own L1 shard: fp32 [mask, rowmask, Dm] at m_addr, bf16 [ones, Pm] at one_addr
#ifdef A4_CDRAM
    {   // S32: mask (arg 2), rowmask (arg 3), Dm (arg 5): fp32 DRAM tiles, whole-tile reads
        const auto mm = TensorAccessor(m_a, m_addr, tf);   // S32b: this core's copies, pages 3k .. 3k + 2
        noc_async_read(mm.get_noc_addr(3 * k, 0), cm.get_write_ptr(), tf);
        noc_async_read(mm.get_noc_addr(3 * k + 1, 0), cr.get_write_ptr(), tf);
        noc_async_read(mm.get_noc_addr(3 * k + 2, 0), cd.get_write_ptr(), tf);
    }
#else
    noc_async_read(get_noc_addr(m_addr), cm.get_write_ptr(), tf);
    noc_async_read(get_noc_addr(m_addr + tf), cr.get_write_ptr(), tf);
    noc_async_read(get_noc_addr(m_addr + 2 * tf), cd.get_write_ptr(), tf);
#endif
    noc_async_read(get_noc_addr(one_addr), co.get_write_ptr(), tb);
    noc_async_read(get_noc_addr(one_addr + tb), cp.get_write_ptr(), tb);
    if constexpr (SPLITK > 0) {   // Sel_0..3 (row 0 <- row j) after ones, Pm in the bf16 shard
        CircularBuffer cs(25);
        cs.reserve_back(4);
        noc_async_read(get_noc_addr(one_addr + 2 * tb), cs.get_write_ptr(), 4 * tb);
    }
    noc_async_read_barrier();                                    // the query tiles land before the source rows go in
    const uint32_t NH = (NSRC + 1) / 2;                      // sources NH.. are read by the writer RISC
    volatile tt_l1_ptr uint32_t* f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* f2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    *f1 = 1;
    const uint32_t a4stg = A4ODD ? CircularBuffer(29).get_write_ptr() : 0;
    for (uint32_t i = 0; i < NH; i++) {   // source i -> row 2i of A16 (bf16, 32-byte rows) or A32 (fp32, 64-byte rows)
        if ((MASK32 >> i) & 1) {
            const auto s = TensorAccessor(s_a, get_arg_val<uint32_t>(9 + i), tf);
            for (uint32_t t = 0; t < PER; t++) {
                const uint32_t d = a32 + t * tf + (2 * i) * 64;
                noc_async_read(s.get_noc_addr(c0 + t, A4O32), d, 64);
                noc_async_read(s.get_noc_addr(c0 + t, A4O32 + 1024), d + 1024, 64);
            }
        } else {
            const auto s = TensorAccessor(s_a, get_arg_val<uint32_t>(9 + i), tb);
            for (uint32_t t = 0; t < PER; t++) {
                const uint32_t d = a0 + t * tb + (2 * i) * 32;
                if A4CE (A4ODD) {
                    const uint32_t sg = a4stg + (i * PER + t) * 128;
                    noc_async_read(s.get_noc_addr(c0 + t, A4O16 - 32), sg, 64);
                    noc_async_read(s.get_noc_addr(c0 + t, A4O16 + 512 - 32), sg + 64, 64);
                } else {
                    noc_async_read(s.get_noc_addr(c0 + t, A4O16), d, 32);
                    noc_async_read(s.get_noc_addr(c0 + t, A4O16 + 512), d + 512, 32);
                }
            }
        }
    }
    noc_async_read_barrier();
    if A4CE (A4ODD) {   // S53: the staged odd rows into place
        for (uint32_t i = 0; i < NH; i++) {
            if ((MASK32 >> i) & 1) continue;
            for (uint32_t t = 0; t < PER; t++) {
                const uint32_t d = a0 + t * 2048 + (2 * i) * 32, sg = a4stg + (i * PER + t) * 128;
                noc_async_read(get_noc_addr(sg + 32), d, 32);
                noc_async_read(get_noc_addr(sg + 96), d + 512, 32);
            }
        }
        noc_async_read_barrier();
    }
    if (NSRC > NH) {
        noc_semaphore_wait(f2, 1);
    }
    ca.push_back(PER);
    cm.push_back(1);
    cr.push_back(1);
    co.push_back(1);
    cd.push_back(1);
    cp.push_back(1);
    if (MASK32 != 0) {
        CircularBuffer(cb_a32).push_back(PER);
    }
    if constexpr (SPLITK > 0) {
        CircularBuffer(25).push_back(4);
    }
    // S21: the norm weights (needed only by the output stage) after A and the constants are pushed
    if constexpr (NORMK > 0) {   // W tiles (NORMK x PER): one zero tile, local copies, then w_j into row 0 of tiles (j, t)
        CircularBuffer cw(21);
        cw.reserve_back(NORMK * PER);
        const uint32_t w0 = cw.get_write_ptr();
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t o = 0; o < tf; o += 512) {
            noc_async_read(zeros, w0 + o, 512);
        }
        noc_async_read_barrier();
        for (uint32_t u = 1; u < NORMK * PER; u++) {
            noc_async_read(get_noc_addr(w0), w0 + u * tf, tf);
        }
        noc_async_read_barrier();   // the zero copies land before the weight rows go in
        for (uint32_t j = 0; j < NORMK; j++) {
            const auto w = TensorAccessor(m_a, get_arg_val<uint32_t>(9 + 8 + j)   /* 8 source slots (padded) */, tf);
            for (uint32_t t = 0; t < PER; t++) {
                const uint32_t d = w0 + (j * PER + t) * tf;   // row 0 of tile (j, t)
                noc_async_read(w.get_noc_addr(c0 + t, 0), d, 64);
                noc_async_read(w.get_noc_addr(c0 + t, 1024), d + 1024, 64);
            }
        }
        noc_async_read_barrier();
        cw.push_back(NORMK * PER);
    }
}
