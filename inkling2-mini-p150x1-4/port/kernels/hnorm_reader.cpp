// SPDX-License-Identifier: Apache-2.0
// ink2: per-head norm of one token's heads (rows = heads, <= 32; NT tiles across the head dim), reader.
// FLAT = 0: X is [1,1,R,W] TILE (rows = heads): NT whole tiles.
// FLAT = 1: X is a flat bf16 row [1,1,1,*] (a projection output); head h's W values start at element E0 + h*W.
//   W = 128 (NT = 4): head h, part c = row 0 of tile E0/32 + 4h + c -> packed tile c, row h.
//   W = 16 (NT = 1):  head h = face (h % 2) of row 0 of tile E0/32 + h/2 -> packed tile 0, row h, columns 0..15.
//   (64-byte aligned DRAM reads into a staging slot, then 32-byte copies inside L1.)
// Optionally NT tiles of a per-head scale (fp32), a column mask tile (bf16, W % 32 != 0), an all-ones tile (bf16).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_x = 0, cb_s = 1, cb_ones = 2, cb_m = 3, cb_stg = 4;

inline uint32_t rowoff16(uint32_t r) { return r < 16 ? r * 32 : 1024 + (r - 16) * 32; }  // bf16 row r, face 0 / 2

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t X_F32 = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_S = get_compile_time_arg_val(2);
    constexpr uint32_t HAS_M = get_compile_time_arg_val(3);
    constexpr uint32_t FLAT = get_compile_time_arg_val(4);
    constexpr uint32_t NH = get_compile_time_arg_val(5);
    constexpr uint32_t W = get_compile_time_arg_val(6);
    constexpr auto x_a = TensorAccessorArgs<7>();
    constexpr auto s_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto m_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr uint32_t XTB = X_F32 ? 4096 : 2048;
    const auto x = TensorAccessor(x_a, get_arg_val<uint32_t>(0), XTB);
    const auto s = TensorAccessor(s_a, get_arg_val<uint32_t>(1), 4096);
    const auto one = TensorAccessor(o_a, get_arg_val<uint32_t>(2), 2048);
    const auto m = TensorAccessor(m_a, get_arg_val<uint32_t>(3), 2048);
    const uint32_t p0 = get_arg_val<uint32_t>(4);  // FLAT: first page (E0 / 32)
    const uint32_t hb = get_arg_val<uint32_t>(5), he = get_arg_val<uint32_t>(6);  // FLAT: this core's heads [hb, he)
    CircularBuffer cx(cb_x), cs(cb_s), co(cb_ones), cm(cb_m);
    cx.reserve_back(NT);
    const uint32_t xb = cx.get_write_ptr();
#ifdef HN_PACK
    {   // packed: head k = h - hb, tile c -> row 4c + k of one tile (x and scale); zero fill by one zeroed fp32 tile
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        cs.reserve_back(NT);
        const uint32_t sb = cs.get_write_ptr();
#ifdef HN_SPACK
        // S30: the core's prebuilt scale tile (page = core index, arg 7); the x tile zeroed straight from MEM_ZEROS
        noc_async_read(s.get_noc_addr(get_arg_val<uint32_t>(7), 0), sb, 4096);
        for (uint32_t o = 0; o < 2048; o += 512) noc_async_read(zeros, xb + o, 512);
        CircularBuffer cst(cb_stg);
        cst.reserve_back(1);
        const uint32_t stg = cst.get_write_ptr();
        noc_async_read_barrier();
#else
        for (uint32_t o = 0; o < 4096; o += 512) noc_async_read(zeros, sb + o, 512);
        CircularBuffer cst(cb_stg);
        cst.reserve_back(1);
        const uint32_t stg = cst.get_write_ptr();
        noc_async_read_barrier();
        noc_async_read(get_noc_addr(sb), xb, 2048);
#endif
#ifdef HN_WAIT
        {   // S35: the static loads are issued; the projection row x comes from a producer in the same program
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(8))),
                                   get_arg_val<uint32_t>(9));
        }
#endif
        for (uint32_t h = hb; h < he; h++) {
            const uint32_t sr = h < 16 ? h * 64 : 2048 + (h - 16) * 64;            // fp32 scale row h of tile c
            for (uint32_t c = 0; c < 4; c++) {
                const uint32_t pg = p0 + 4 * h + c, sp = stg + ((h - hb) * 4 + c) * 128;
                noc_async_read(x.get_noc_addr(pg, 0), sp, 64);
                noc_async_read(x.get_noc_addr(pg, 512), sp + 64, 64);
#ifdef HN_SPACK
                if constexpr (false) {
#else
                if constexpr (HAS_S) {
#endif
                    const uint32_t r = 4 * c + (h - hb);
                    noc_async_read(s.get_noc_addr(c, sr), sb + r * 64, 64);
                    noc_async_read(s.get_noc_addr(c, sr + 1024), sb + r * 64 + 1024, 64);
                }
            }
        }
        noc_async_read_barrier();
        for (uint32_t h = hb; h < he; h++) {
            for (uint32_t c = 0; c < 4; c++) {
                const uint32_t sp = stg + ((h - hb) * 4 + c) * 128, dst = xb + rowoff16(4 * c + (h - hb));
                noc_async_read(get_noc_addr(sp), dst, 32);
                noc_async_read(get_noc_addr(sp + 64), dst + 512, 32);
            }
        }
        co.reserve_back(1);
        noc_async_read(one.get_noc_addr(0, 0), co.get_write_ptr(), 2048);
        noc_async_read_barrier();
        cx.push_back(1);
        if constexpr (HAS_S) {
            cs.push_back(1);
        }
        co.push_back(1);
        return;
    }
#endif
    if constexpr (FLAT == 0) {
        for (uint32_t j = 0; j < NT; j++) {
            noc_async_read(x.get_noc_addr(j, 0), xb + j * XTB, XTB);
        }
    } else {
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t o = 0; o < NT * 2048; o += 512) {
            noc_async_read(zeros, xb + o, 512);
        }
        CircularBuffer cst(cb_stg);
        cst.reserve_back(1);
        const uint32_t stg = cst.get_write_ptr();
        noc_async_read_barrier();
        // all aligned staging reads first (128 bytes per piece), one barrier, then all the L1 copies
        for (uint32_t h = hb; h < he; h++) {
            if constexpr (W == 128) {
                for (uint32_t c = 0; c < 4; c++) {
                    const uint32_t pg = p0 + 4 * h + c, sp = stg + (h * 4 + c) * 128;
                    noc_async_read(x.get_noc_addr(pg, 0), sp, 64);
                    noc_async_read(x.get_noc_addr(pg, 512), sp + 64, 64);
                }
            } else {
                noc_async_read(x.get_noc_addr(p0 + h / 2, (h % 2) * 512), stg + h * 128, 64);
            }
        }
        noc_async_read_barrier();
        for (uint32_t h = hb; h < he; h++) {
            if constexpr (W == 128) {
                for (uint32_t c = 0; c < 4; c++) {
                    const uint32_t sp = stg + (h * 4 + c) * 128, dst = xb + c * 2048 + rowoff16(h);
                    noc_async_read(get_noc_addr(sp), dst, 32);
                    noc_async_read(get_noc_addr(sp + 64), dst + 512, 32);
                }
            } else {
                noc_async_read(get_noc_addr(stg + h * 128), xb + rowoff16(h), 32);
            }
        }
    }
    if constexpr (HAS_S) {
        cs.reserve_back(NT);
        for (uint32_t j = 0; j < NT; j++) {
            noc_async_read(s.get_noc_addr(j, 0), cs.get_write_ptr() + j * 4096, 4096);
        }
    }
    co.reserve_back(1);
    noc_async_read(one.get_noc_addr(0, 0), co.get_write_ptr(), 2048);
    if constexpr (HAS_M) {
        cm.reserve_back(1);
        noc_async_read(m.get_noc_addr(0, 0), cm.get_write_ptr(), 2048);
    }
    noc_async_read_barrier();
    cx.push_back(NT);
    if constexpr (HAS_S) {
        cs.push_back(NT);
    }
    co.push_back(1);
    if constexpr (HAS_M) {
        cm.push_back(1);
    }
}
