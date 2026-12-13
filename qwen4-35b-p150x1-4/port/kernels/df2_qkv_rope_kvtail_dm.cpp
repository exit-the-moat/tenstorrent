// SPDX-License-Identifier: Apache-2.0
// df2_qkv_rope_kvtail_dm.cpp: 20-core fused DFlash2 QKV head-split + RMSNorm + HD=128 HF RoPE + direct KV-tail write!
// Replaces 10 ops/layer (nlp_create_qkv_heads + 2x rms_norm + 2x rope + 2x slice + 3x to_dram + 2x kv_concat = 169 us/L)
// with ONE ~15 us/L op (-0.77 ms/step across 5 drafter layers!).
//
// Core assignment (20 cores, cid = 0..19):
//   0..15: Q head h = cid      (qkv tiles [cid*4..+3] -> RMSNorm(qn)+RoPE -> q_dr [1,16,8,128] DRAM)
//  16..17: K head h = cid - 16 (qkv tiles [cid*4..+3] -> RMSNorm(kn)+RoPE -> k_buf tile-row NT_H-1 DRAM)
//  18..19: V head h = cid - 18 (qkv tiles [cid*4..+3] -> direct bypass    -> v_buf tile-row NT_H-1 DRAM)
//
// Compile-time args:
//   0: ROLE (0 = NCRISC reader, 1 = BRISC writer)
//   1: NT_H (tile rows per head in k_buf/v_buf = (MAXC+8+31)/32 = 25)
//   2+: TensorAccessorArgs(qkv, cos, sin, qn, kn, q_dr, k_buf, v_buf)
// Common runtime args: [qkv_a, cos_a, sin_a, qn_a, kn_a, qdr_a, kb_a, vb_a]
// Per-core runtime args: [cid]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_c = 1, cb_s = 2, cb_g = 3, cb_ones = 4, cb_v = 5, cb_out = 16;

// Broadcast row 0 (Face 0 & Face 1) of a bf16 tile into rows 1..7 so plain mul_tiles works on all 8 rows!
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

// Zero rows 8..31 of a bf16 tile (Face 0/1 rows 8..15 + Face 2/3 all rows) to match ttnn.concat padding!
FORCE_INLINE void zero_rows8_31(uint32_t tile_addr) {
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr);
    for (uint32_t w = 64; w < 128; w++) t[w] = 0;
    for (uint32_t w = 192; w < 512; w++) t[w] = 0;
}

void kernel_main() {
    constexpr uint32_t ROLE    = get_compile_time_arg_val(0);
    constexpr uint32_t NT_H    = get_compile_time_arg_val(1);
    constexpr uint32_t NH_LOC  = get_compile_time_arg_val(2);
    constexpr uint32_t NKV_LOC = get_compile_time_arg_val(3);

    constexpr auto qkv_a = TensorAccessorArgs<4>();
    constexpr auto cos_a = TensorAccessorArgs<qkv_a.next_compile_time_args_offset()>();
    constexpr auto sin_a = TensorAccessorArgs<cos_a.next_compile_time_args_offset()>();
    constexpr auto qn_a  = TensorAccessorArgs<sin_a.next_compile_time_args_offset()>();
    constexpr auto kn_a  = TensorAccessorArgs<qn_a.next_compile_time_args_offset()>();
    constexpr auto qdr_a = TensorAccessorArgs<kn_a.next_compile_time_args_offset()>();
    constexpr auto kb_a  = TensorAccessorArgs<qdr_a.next_compile_time_args_offset()>();
    constexpr auto vb_a  = TensorAccessorArgs<kb_a.next_compile_time_args_offset()>();

    const uint32_t cid = get_arg_val<uint32_t>(0);

    if constexpr (ROLE == 0) {
        const auto qkv = TensorAccessor(qkv_a, get_common_arg_val<uint32_t>(0), 2048);
        if (cid >= NH_LOC + NKV_LOC) {
            // V heads: direct L1 -> bypass CB -> Writer -> v_buf tail
            CircularBuffer cv(cb_v);
            cv.reserve_back(4);
            const uint32_t p = cv.get_write_ptr();
            for (uint32_t c = 0; c < 4; c++) {
                noc_async_read(qkv.get_noc_addr(cid * 4 + c), p + c * 2048, 2048);
            }
            noc_async_read_barrier();
            cv.push_back(4);
            return;
        }

        const auto cos_t = TensorAccessor(cos_a, get_common_arg_val<uint32_t>(1), 2048);
        const auto sin_t = TensorAccessor(sin_a, get_common_arg_val<uint32_t>(2), 2048);
        const auto qn_t  = TensorAccessor(qn_a,  get_common_arg_val<uint32_t>(3), 2048);
        const auto kn_t  = TensorAccessor(kn_a,  get_common_arg_val<uint32_t>(4), 2048);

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

        // Issue all 16 tile reads in flight
        for (uint32_t c = 0; c < 4; c++) {
            noc_async_read(qkv.get_noc_addr(cid * 4 + c), px + c * 2048, 2048);
            noc_async_read(cos_t.get_noc_addr(c), pc + c * 2048, 2048);
            noc_async_read(sin_t.get_noc_addr(c), ps + c * 2048, 2048);
            noc_async_read(cid < NH_LOC ? qn_t.get_noc_addr(c) : kn_t.get_noc_addr(c), pg + c * 2048, 2048);
        }

        // While reads are in flight, fill cb_ones with 1/128 (0x3C00 in bf16) across all 32x32 entries
        volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1);
        for (uint32_t w = 0; w < 512; w++) {
            o32[w] = 0x3C003C00u;
        }
        c1.push_back(1);

        noc_async_read_barrier();
        for (uint32_t c = 0; c < 4; c++) {
            bcast_row0_to_rows07(pg + c * 2048);
        }
        cx.push_back(4);
        cc.push_back(4);
        cs.push_back(4);
        cg.push_back(4);
    } else {
        const auto qdr = TensorAccessor(qdr_a, get_common_arg_val<uint32_t>(5), 2048);
        const auto kb  = TensorAccessor(kb_a,  get_common_arg_val<uint32_t>(6), 2048);
        const auto vb  = TensorAccessor(vb_a,  get_common_arg_val<uint32_t>(7), 2048);

        if (cid >= NH_LOC + NKV_LOC) {
            const uint32_t h = cid - (NH_LOC + NKV_LOC);
            const uint32_t t0 = (h * NT_H + (NT_H - 1)) * 4;
            CircularBuffer cv(cb_v);
            cv.wait_front(4);
            const uint32_t p = cv.get_read_ptr();
            for (uint32_t c = 0; c < 4; c++) {
                zero_rows8_31(p + c * 2048);
                noc_async_write(p + c * 2048, vb.get_noc_addr(t0 + c), 2048);
            }
            noc_async_write_barrier();
            cv.pop_front(4);
        } else {
            CircularBuffer co(cb_out);
            co.wait_front(4);
            const uint32_t p = co.get_read_ptr();
            if (cid < NH_LOC) {
                for (uint32_t c = 0; c < 4; c++) {
                    noc_async_write(p + c * 2048, qdr.get_noc_addr(cid * 4 + c), 2048);
                }
            } else {
                const uint32_t h = cid - NH_LOC;
                const uint32_t t0 = (h * NT_H + (NT_H - 1)) * 4;
                for (uint32_t c = 0; c < 4; c++) {
                    zero_rows8_31(p + c * 2048);
                    noc_async_write(p + c * 2048, kb.get_noc_addr(t0 + c), 2048);
                }
            }
            noc_async_write_barrier();
            co.pop_front(4);
        }
    }
}
