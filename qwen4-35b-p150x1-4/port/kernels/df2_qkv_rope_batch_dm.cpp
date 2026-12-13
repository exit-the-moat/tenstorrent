// SPDX-License-Identifier: Apache-2.0
// df2_qkv_rope_batch_dm.cpp: 20-core batched DFlash2 QKV head-split + RMSNorm + HD=128 HF RoPE + KV-tail scatter
// for B = 4 * NT_M streams (M = 32 * NT_M rows, BLOCK=8 per stream).
//
// Core assignment (20 cores, cid = 0..19):
//   0..15: Q head h = cid      -> q_dr  [B, 16, 8, 128] DRAM
//  16..17: K head h = cid - 16 -> k_buf [B,  2, MAXC+8, 128] DRAM (tail tile-row NT_H-1)
//  18..19: V head h = cid - 18 -> v_buf [B,  2, MAXC+8, 128] DRAM (tail tile-row NT_H-1)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifndef DF2_BLOCK_SZ
#define DF2_BLOCK_SZ 8u
#endif
constexpr uint32_t cb_x = 0, cb_c = 1, cb_s = 2, cb_g = 3, cb_ones = 4, cb_v = 5, cb_wscr = 6, cb_out = 16;

FORCE_INLINE void bcast_row0_to_all32(uint32_t tile_addr) {
    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr);
    for (uint32_t r = 0; r < 16; r++) {
        const uint32_t ro = r << 3;
        for (uint32_t w = 0; w < 8; w++) {
            const uint32_t v0 = t[w];
            const uint32_t v1 = t[128 + w];
            if (r > 0) {
                t[ro + w]       = v0;
                t[128 + ro + w] = v1;
            }
            t[256 + ro + w] = v0;
            t[384 + ro + w] = v1;
        }
    }
}

FORCE_INLINE void extract_stream8_to_rows07(uint32_t src_tile, uint32_t dst_tile, uint32_t s) {
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_tile);
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);
    constexpr uint32_t BSZ = DF2_BLOCK_SZ;
    constexpr uint32_t S_HALF = 16u / BSZ;
    constexpr uint32_t NW = BSZ * 8u;
    const uint32_t half_off = (s / S_HALF) * 256u;
    const uint32_t row_off  = (s % S_HALF) * NW;
    const uint32_t sf0 = half_off + row_off;
    const uint32_t sf1 = half_off + 128u + row_off;
    for (uint32_t w = 0; w < NW; w++) {
        dst[w]       = src[sf0 + w];
        dst[128 + w] = src[sf1 + w];
    }
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NT_H = get_compile_time_arg_val(1);
    constexpr uint32_t NT_M = get_compile_time_arg_val(2);

    constexpr auto qkv_a = TensorAccessorArgs<3>();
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
        if (cid >= 18) {
            CircularBuffer cv(cb_v);
            for (uint32_t tm = 0; tm < NT_M; tm++) {
                cv.reserve_back(4);
                const uint32_t p = cv.get_write_ptr();
                const uint32_t base = tm * 80 + cid * 4;
                for (uint32_t c = 0; c < 4; c++) {
                    noc_async_read(qkv.get_noc_addr(base + c), p + c * 2048, 2048);
                }
                noc_async_read_barrier();
                cv.push_back(4);
            }
            return;
        }

        const auto cos_t = TensorAccessor(cos_a, get_common_arg_val<uint32_t>(1), 2048);
        const auto sin_t = TensorAccessor(sin_a, get_common_arg_val<uint32_t>(2), 2048);
        const auto qn_t  = TensorAccessor(qn_a,  get_common_arg_val<uint32_t>(3), 2048);
        const auto kn_t  = TensorAccessor(kn_a,  get_common_arg_val<uint32_t>(4), 2048);

        CircularBuffer cx(cb_x), cc(cb_c), cs(cb_s), cg(cb_g), c1(cb_ones);

        // Read gamma once + fill ones (1/128) once for all NT_M row-tiles
        cg.reserve_back(4);
        c1.reserve_back(1);
        const uint32_t pg = cg.get_write_ptr();
        const uint32_t p1 = c1.get_write_ptr();
        for (uint32_t c = 0; c < 4; c++) {
            noc_async_read(cid < 16 ? qn_t.get_noc_addr(c) : kn_t.get_noc_addr(c), pg + c * 2048, 2048);
        }
        volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1);
        for (uint32_t w = 0; w < 512; w++) o32[w] = 0x3C003C00u;
        c1.push_back(1);
        noc_async_read_barrier();
        for (uint32_t c = 0; c < 4; c++) bcast_row0_to_all32(pg + c * 2048);
        cg.push_back(4);

        for (uint32_t tm = 0; tm < NT_M; tm++) {
            cx.reserve_back(4);
            cc.reserve_back(4);
            cs.reserve_back(4);
            const uint32_t px = cx.get_write_ptr();
            const uint32_t pc = cc.get_write_ptr();
            const uint32_t ps = cs.get_write_ptr();
            const uint32_t base = tm * 80 + cid * 4;
            const uint32_t cs0  = tm * 4;
            for (uint32_t c = 0; c < 4; c++) {
                noc_async_read(qkv.get_noc_addr(base + c), px + c * 2048, 2048);
                noc_async_read(cos_t.get_noc_addr(cs0 + c), pc + c * 2048, 2048);
                noc_async_read(sin_t.get_noc_addr(cs0 + c), ps + c * 2048, 2048);
            }
            noc_async_read_barrier();
            cx.push_back(4);
            cc.push_back(4);
            cs.push_back(4);
        }
    } else {
        const auto qdr = TensorAccessor(qdr_a, get_common_arg_val<uint32_t>(5), 2048);
        const auto kb  = TensorAccessor(kb_a,  get_common_arg_val<uint32_t>(6), 2048);
        const auto vb  = TensorAccessor(vb_a,  get_common_arg_val<uint32_t>(7), 2048);

        // Pre-zero rows 8..31 of 4-tile write scratch once
        CircularBuffer cw(cb_wscr);
        const uint32_t pw = cw.get_write_ptr();
        for (uint32_t c = 0; c < 4; c++) {
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pw + c * 2048);
            constexpr uint32_t NW = DF2_BLOCK_SZ * 8u;
            for (uint32_t w = NW; w < 128; w++) t[w] = 0;
            for (uint32_t w = 128 + NW; w < 512; w++) t[w] = 0;
        }

        if (cid >= 18) {
            const uint32_t h = cid - 18;
            CircularBuffer cv(cb_v);
            for (uint32_t tm = 0; tm < NT_M; tm++) {
                cv.wait_front(4);
                const uint32_t p = cv.get_read_ptr();
                constexpr uint32_t S_PER_T = 32u / DF2_BLOCK_SZ;
                for (uint32_t s = 0; s < S_PER_T; s++) {
                    const uint32_t b = tm * S_PER_T + s;
                    const uint32_t t0 = ((b * 2 + h) * NT_H + (NT_H - 1)) * 4;
                    for (uint32_t c = 0; c < 4; c++) {
                        extract_stream8_to_rows07(p + c * 2048, pw + c * 2048, s);
                        noc_async_write(pw + c * 2048, vb.get_noc_addr(t0 + c), 2048);
                    }
                    noc_async_write_barrier();
                }
                cv.pop_front(4);
            }
        } else {
            CircularBuffer co(cb_out);
            for (uint32_t tm = 0; tm < NT_M; tm++) {
                co.wait_front(4);
                const uint32_t p = co.get_read_ptr();
                constexpr uint32_t S_PER_T = 32u / DF2_BLOCK_SZ;
                for (uint32_t s = 0; s < S_PER_T; s++) {
                    const uint32_t b = tm * S_PER_T + s;
                    if (cid < 16) {
                        const uint32_t t0 = (b * 16 + cid) * 4;
                        for (uint32_t c = 0; c < 4; c++) {
                            extract_stream8_to_rows07(p + c * 2048, pw + c * 2048, s);
                            noc_async_write(pw + c * 2048, qdr.get_noc_addr(t0 + c), 2048);
                        }
                    } else {
                        const uint32_t h = cid - 16;
                        const uint32_t t0 = ((b * 2 + h) * NT_H + (NT_H - 1)) * 4;
                        for (uint32_t c = 0; c < 4; c++) {
                            extract_stream8_to_rows07(p + c * 2048, pw + c * 2048, s);
                            noc_async_write(pw + c * 2048, kb.get_noc_addr(t0 + c), 2048);
                        }
                    }
                    noc_async_write_barrier();
                }
                co.pop_front(4);
            }
        }
    }
}
