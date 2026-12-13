// SPDX-License-Identifier: Apache-2.0
// df2_append_fused_dm.cpp: 20-core 5-layer fused DFlash2 incremental KV appender!
// Replaces 5 layers x (4 slices + 2 concats + rms_norm + rope + df2_kv_append_dm = 45 ops) with ONE ~20 us op!
// Core cid in 0..19:
//   0..9  : K head (L = cid >> 1, h = cid & 1) -> RMSNorm(kn_all[L]) + HD=128 HF RoPE -> splice keep rows into k_buf[L]
//   10..19: V head (L = (cid-10)>>1, h = (cid-10)&1) -> bypass compute -> splice keep rows into v_buf[L]
//
// Compile-time args:
//   0: ROLE (0 = NCRISC reader, 1 = BRISC writer)
//   1: NT_H (tile rows per head in k_buf/v_buf, e.g. 25 for MAXC+8=776)
//   2+: TensorAccessorArgs(kv_all, cos, sin, kn_all, pos_d, dst_sample)
// Common runtime args: [kv_all_a, cos_a, sin_a, kn_all_a, pos_a]
// Per-core runtime args: [cid, L, h, dst_addr]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_c = 1, cb_s = 2, cb_g = 3, cb_ones = 4, cb_v = 5, cb_dst = 6, cb_pos = 7, cb_out = 16;
constexpr uint32_t TB = 2048;

FORCE_INLINE constexpr uint32_t rowoff(uint32_t r, uint32_t f) {
    return ((r >> 4) << 10) + (f << 9) + ((r & 15u) << 5);
}

FORCE_INLINE void bcast_row0_to_rows07(uint32_t tile_addr) {
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr);
    for (uint32_t r = 1; r < 8; r++) {
        const uint32_t ro = r << 3;
        for (uint32_t w = 0; w < 8; w++) {
            t[ro + w]       = t[w];
            t[128 + ro + w] = t[128 + w];
        }
    }
}

void kernel_main() {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t NT_H    = get_compile_time_arg_val(1);
    constexpr uint32_t NKV_LOC = get_compile_time_arg_val(2);

    constexpr auto kv_a  = TensorAccessorArgs<3>();
    constexpr auto cos_a = TensorAccessorArgs<kv_a.next_compile_time_args_offset()>();
    constexpr auto sin_a = TensorAccessorArgs<cos_a.next_compile_time_args_offset()>();
    constexpr auto kn_a  = TensorAccessorArgs<sin_a.next_compile_time_args_offset()>();
    constexpr auto pos_a = TensorAccessorArgs<kn_a.next_compile_time_args_offset()>();
    constexpr auto dst_a = TensorAccessorArgs<pos_a.next_compile_time_args_offset()>();

    const uint32_t cid      = get_arg_val<uint32_t>(0);
    const uint32_t L        = get_arg_val<uint32_t>(1);
    const uint32_t h        = get_arg_val<uint32_t>(2);
    const uint32_t dst_addr = get_arg_val<uint32_t>(3);

    if constexpr (ROLE == 0) {
        const auto kv = TensorAccessor(kv_a, get_common_arg_val<uint32_t>(0), TB);
        if (cid >= 5 * NKV_LOC) {
            CircularBuffer cv(cb_v);
            cv.reserve_back(4);
            const uint32_t p = cv.get_write_ptr();
            for (uint32_t c = 0; c < 4; c++) {
                noc_async_read(kv.get_noc_addr(cid * 4 + c), p + c * TB, TB);
            }
            noc_async_read_barrier();
            cv.push_back(4);
            return;
        }

        const auto cos_t = TensorAccessor(cos_a, get_common_arg_val<uint32_t>(1), TB);
        const auto sin_t = TensorAccessor(sin_a, get_common_arg_val<uint32_t>(2), TB);
        const auto kn_t  = TensorAccessor(kn_a,  get_common_arg_val<uint32_t>(3), TB);

        CircularBuffer cx(cb_x), cc(cb_c), cs(cb_s), cg(cb_g), c1(cb_ones);
        cx.reserve_back(4);
        cc.reserve_back(4);
        cs.reserve_back(4);
        cg.reserve_back(4);
        c1.reserve_back(1);

        const uint32_t px = cx.get_write_ptr();
        const uint32_t pc = cc.get_write_ptr();
        const uint32_t ps = cs.get_write_ptr();
        const uint32_t pg = cg.get_write_ptr();
        const uint32_t p1 = c1.get_write_ptr();

        for (uint32_t c = 0; c < 4; c++) {
            noc_async_read(kv.get_noc_addr(cid * 4 + c), px + c * TB, TB);
            noc_async_read(cos_t.get_noc_addr(c), pc + c * TB, TB);
            noc_async_read(sin_t.get_noc_addr(c), ps + c * TB, TB);
            noc_async_read(kn_t.get_noc_addr(L * 4 + c), pg + c * TB, TB);
        }

        volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1);
        for (uint32_t w = 0; w < 512; w++) o32[w] = 0x3C003C00u;  // 1/128 in bf16
        c1.push_back(1);

        noc_async_read_barrier();
        for (uint32_t c = 0; c < 4; c++) bcast_row0_to_rows07(pg + c * TB);
        cx.push_back(4);
        cc.push_back(4);
        cs.push_back(4);
        cg.push_back(4);
    } else {
        const auto pt  = TensorAccessor(pos_a, get_common_arg_val<uint32_t>(4), 64);
        const auto dst = TensorAccessor(dst_a, dst_addr, TB);

        CircularBuffer cpos(cb_pos), cdst(cb_dst);
        cpos.reserve_back(1);
        cdst.reserve_back(8);
        const uint32_t p_pos = cpos.get_write_ptr();
        const uint32_t p_dst = cdst.get_write_ptr();

        // Read (L0, keep) and prefetch destination DRAM tiles WHILE Compute runs RMSNorm+RoPE!
        noc_async_read(pt.get_noc_addr(0), p_pos, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* pv = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pos);
        const uint32_t L0   = pv[0];
        const uint32_t keep = pv[1];

        const uint32_t blk0 = L0 >> 5;
        const uint32_t blk1 = (L0 + keep - 1) >> 5;
        const uint32_t p0_base = (h * NT_H + blk0) * 4;
        const uint32_t p1_base = (h * NT_H + blk1) * 4;

        for (uint32_t c = 0; c < 4; c++) {
            noc_async_read(dst.get_noc_addr(p0_base + c), p_dst + c * TB, TB);
        }
        if (blk1 != blk0) {
            for (uint32_t c = 0; c < 4; c++) {
                noc_async_read(dst.get_noc_addr(p1_base + c), p_dst + (4 + c) * TB, TB);
            }
        }
        noc_async_read_barrier();

        const uint32_t src_cb = (cid < 5 * NKV_LOC) ? cb_out : cb_v;
        CircularBuffer csrc(src_cb);
        csrc.wait_front(4);
        const uint32_t p_src = csrc.get_read_ptr();

        // Splice keep rows (0..keep-1) into destination tiles in L1 (exact bf16 copy)
        for (uint32_t r = 0; r < keep; r++) {
            const uint32_t pos = L0 + r;
            const uint32_t blk_off = ((pos >> 5) == blk0) ? 0u : 4u;
            const uint32_t drow = pos & 31u;
            const uint32_t so0 = rowoff(r, 0), so1 = rowoff(r, 1);
            const uint32_t do0 = rowoff(drow, 0), do1 = rowoff(drow, 1);
            for (uint32_t c = 0; c < 4; c++) {
                const volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_src + c * TB + so0);
                const volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_src + c * TB + so1);
                volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_dst + (blk_off + c) * TB + do0);
                volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_dst + (blk_off + c) * TB + do1);
                for (uint32_t w = 0; w < 8; w++) {
                    d0[w] = s0[w];
                    d1[w] = s1[w];
                }
            }
        }
        csrc.pop_front(4);

        for (uint32_t c = 0; c < 4; c++) {
            noc_async_write(p_dst + c * TB, dst.get_noc_addr(p0_base + c), TB);
        }
        if (blk1 != blk0) {
            for (uint32_t c = 0; c < 4; c++) {
                noc_async_write(p_dst + (4 + c) * TB, dst.get_noc_addr(p1_base + c), TB);
            }
        }
        noc_async_write_barrier();
    }
}
