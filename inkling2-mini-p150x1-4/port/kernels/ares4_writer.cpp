// SPDX-License-Identifier: Apache-2.0
// ink2: ARes4 writer = ares2_writer + optional profiler zones (A4_ZONES).
// ink2: fused attention-residual read, writer of core k: sends this core's partial score tile (fp32, whole tile) into
// slot k of the gather CB of every core (+ semaphore increment there), waits for all NC partials, then writes its PER
// output tiles. SPLIT = 0: one output [1,1,K,H] (rows 0..K-1 of each tile). SPLIT = 1: K outputs [1,1,1,H], row j of
// each tile moved to row 0 of a zeroed tile (64-byte copies of faces 0 / 1) and written to output j.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "tools/profiler/kernel_profiler.hpp"
#ifdef A4_ZONES
#define ZN(n) DeviceZoneScopedN(n)
#else
#define ZN(n)
#endif

constexpr uint32_t cb_a = 1, cb_p = 6, cb_g = 7, cb_x = 12, cb_out = 16;
constexpr uint32_t SEM = 0;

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
    constexpr uint32_t NC = get_compile_time_arg_val(1);
    constexpr uint32_t K = get_compile_time_arg_val(2);
    constexpr uint32_t SPLIT = get_compile_time_arg_val(3);
    constexpr uint32_t SB0 = 1 + 2 * get_compile_time_arg_val(1) + (get_compile_time_arg_val(3) ? get_compile_time_arg_val(2) : 1);
    const uint32_t NSRC = get_arg_val<uint32_t>(SB0), MASK32 = get_arg_val<uint32_t>(SB0 + 1);   // S10e: runtime
    constexpr uint32_t OB = get_compile_time_arg_val(6);   // output tile bytes: 4096 fp32, 2048 bf16 (norm)
    constexpr uint32_t RB = OB / 64, FO = OB / 4;           // row bytes in a face, face offset of faces 1
    constexpr auto o_a = TensorAccessorArgs<7>();
    constexpr auto s_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const uint32_t k = get_arg_val<uint32_t>(0);
    const uint32_t c0 = k * PER;
    constexpr uint32_t tf = 4096;
    CircularBuffer cp(cb_p), cg(cb_g), co(cb_out), cx(cb_x);
    {   // the second half of the source rows into A (rows 2i), once the reader's query tiles have landed
        const uint32_t NH = (NSRC + 1) / 2;
        constexpr uint32_t tb = 2048;
        if (NSRC > NH) {
            constexpr uint32_t SB = SB0 + 2;   // runtime args: n, mask, then the source addresses after the outputs
            volatile tt_l1_ptr uint32_t* f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
            volatile tt_l1_ptr uint32_t* f2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
            const uint32_t a0 = CircularBuffer(cb_a).get_write_ptr(), a32 = CircularBuffer(20).get_write_ptr();
            noc_semaphore_wait(f1, 1);
            const uint32_t a4stg = A4ODD ? CircularBuffer(29).get_write_ptr() : 0;
            {   // ink2 INK_FUSE_CRA: the last source is produced by a co-scheduled program: wait for its WC bumps
                const uint32_t WC = get_arg_val<uint32_t>(SB0 + 7);
                if (WC) {
                    volatile tt_l1_ptr uint32_t* fw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(SB0 + 6)));
                    noc_semaphore_wait(fw, WC);
                }
            }
            for (uint32_t i = NH; i < NSRC; i++) {
                if ((MASK32 >> i) & 1) {
                    const auto s = TensorAccessor(s_a, get_arg_val<uint32_t>(SB + i - NH), tf);
                    for (uint32_t t = 0; t < PER; t++) {
                        const uint32_t d = a32 + t * tf + (2 * i) * 64;
                        noc_async_read(s.get_noc_addr(c0 + t, A4O32), d, 64);
                        noc_async_read(s.get_noc_addr(c0 + t, A4O32 + 1024), d + 1024, 64);
                    }
                } else {
                    const auto s = TensorAccessor(s_a, get_arg_val<uint32_t>(SB + i - NH), tb);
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
                for (uint32_t i = NH; i < NSRC; i++) {
                    if ((MASK32 >> i) & 1) continue;
                    for (uint32_t t = 0; t < PER; t++) {
                        const uint32_t d = a0 + t * 2048 + (2 * i) * 32, sg = a4stg + (i * PER + t) * 128;
                        noc_async_read(get_noc_addr(sg + 32), d, 32);
                        noc_async_read(get_noc_addr(sg + 96), d + 512, 32);
                    }
                }
                noc_async_read_barrier();
            }
            *f2 = 1;
        }
    }
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM));
    cg.reserve_back(NC);
    const uint32_t g0 = cg.get_write_ptr();
    {   // faces 1-3 of every gather slot stay zero (the peers write face 0 only)
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
#ifdef A4_OLDZERO
        for (uint32_t j = 0; j < NC; j++) {
            for (uint32_t o = 1024; o < tf; o += 512) {
                noc_async_read(zeros, g0 + j * tf + o, 512);
            }
        }
#else
        for (uint32_t o = 1024; o < tf; o += 512) noc_async_read(zeros, g0 + o, 512);
        noc_async_read_barrier();
        for (uint32_t j = 1; j < NC; j++) noc_async_read(get_noc_addr(g0 + 1024), g0 + j * tf + 1024, tf - 1024);
#endif
    }
    {ZN("W0waitp");
    cp.wait_front(1);
    }
    const uint32_t p0 = cp.get_read_ptr();
    for (uint32_t j = 0; j < NC; j++) {
        const uint32_t nx = get_arg_val<uint32_t>(1 + 2 * j), ny = get_arg_val<uint32_t>(2 + 2 * j);
        noc_async_write(p0, get_noc_addr(nx, ny, g0 + k * tf), 1024);   // face 0 holds everything used
    }
    noc_async_write_barrier();
    for (uint32_t j = 0; j < NC; j++) {
        const uint32_t nx = get_arg_val<uint32_t>(1 + 2 * j), ny = get_arg_val<uint32_t>(2 + 2 * j);
        noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(SEM)), 1);
    }
    cp.pop_front(1);
    {ZN("W2waitg");
    noc_semaphore_wait(sem, NC);
    }
    noc_semaphore_set(sem, 0);
    noc_async_read_barrier();   // the zeroed faces
    cg.push_back(NC);
    constexpr uint32_t NOUT = SPLIT ? K : 1;
    const uint32_t r0 = co.get_read_ptr();
    for (uint32_t j = 0; j < NOUT; j++) {   // each tile as soon as it is packed (the CB holds all NOUT * PER: no wrap)
        const auto o = TensorAccessor(o_a, get_arg_val<uint32_t>(1 + 2 * NC + j), OB);
        for (uint32_t t = 0; t < PER; t++) {
            co.wait_front(j * PER + t + 1);
#if defined(A4_OROW) || defined(A4_RTROW)
            {   // S53 (verify): row 0 of the tile -> row A4_OROW of the [1,1,32,H] output (two face-row pieces)
                const uint32_t OR_ = A4R, ofb = ((OR_ >> 4) * 2) * FO + (OR_ & 15) * RB;
                const uint32_t src = r0 + (j * PER + t) * OB;
                noc_async_write(src, o.get_noc_addr(c0 + t, ofb), RB);
                noc_async_write(src + FO, o.get_noc_addr(c0 + t, ofb + FO), RB);
            }
#else
            noc_async_write(r0 + (j * PER + t) * OB, o.get_noc_addr(c0 + t, 0), OB);
#endif
        }
    }
    noc_async_write_barrier();
    co.pop_front(NOUT * PER);
    {   // ink2 INK_FUSE_CRR: the output's consumer is co-scheduled: bump its cores
        const uint32_t ssem = get_arg_val<uint32_t>(SB0 + 8), sn = get_arg_val<uint32_t>(SB0 + 9);
        for (uint32_t c = 0; c < sn; c++)
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(SB0 + 10 + 2 * c), get_arg_val<uint32_t>(SB0 + 11 + 2 * c), get_semaphore(ssem)), 1);
    }
    noc_async_atomic_barrier();
}
