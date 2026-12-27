// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// PFL_PLE_FAST: 110-core fused PLE dilated-3 4-tap conv + silu + residual add reader.
// Uses contiguous L1-to-L1 NOC DMA shifts in tile-face layout (ZERO scalar word loops, ZERO RM conversions!)
// and writes the 9 updated history rows newcb[j, 0..8, nt*32..nt*32+31] (64-B aligned DRAM writes).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_taps = 0, cb_cw = 1, cb_h = 2, cb_vr = 3, cb_gate = 4, cb_scratch = 5;

static FORCE_INLINE void shift_tile_dma(
    uint32_t dst, uint32_t src, uint32_t hist_l, uint32_t hist_r, uint32_t s) {
    // s in {3, 6, 9}; every offset and length is a multiple of 32 bytes (16-B L1 aligned).
    const uint32_t sb  = s * 32u;
    const uint32_t rsb = (16u - s) * 32u;
    const uint32_t h_off = (9u - s) * 32u;
    // Face 0 & 1 rows 0..s-1 from hist_l / hist_r
    noc_async_read(get_noc_addr(hist_l + h_off), dst, sb);
    noc_async_read(get_noc_addr(hist_r + h_off), dst + 512u, sb);
    // Face 0 & 1 rows s..15 from src Face 0 & 1 rows 0..15-s
    noc_async_read(get_noc_addr(src),        dst + sb,        rsb);
    noc_async_read(get_noc_addr(src + 512u), dst + 512u + sb, rsb);
    // Face 2 & 3 rows 0..s-1 from src Face 0 & 1 rows 16-s..15
    noc_async_read(get_noc_addr(src + rsb),        dst + 1024u, sb);
    noc_async_read(get_noc_addr(src + 512u + rsb), dst + 1536u, sb);
    // Face 2 & 3 rows s..15 from src Face 2 & 3 rows 0..15-s
    noc_async_read(get_noc_addr(src + 1024u), dst + 1024u + sb, rsb);
    noc_async_read(get_noc_addr(src + 1536u), dst + 1536u + sb, rsb);
}

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);  // 64
    constexpr uint32_t RB = get_compile_time_arg_val(2);  // 4096 (2048 * 2 bytes)
    constexpr auto h_a     = TensorAccessorArgs<3>();
    constexpr auto gvn_a   = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto vr_a    = TensorAccessorArgs<gvn_a.next_compile_time_args_offset()>();
    constexpr auto gate_a  = TensorAccessorArgs<vr_a.next_compile_time_args_offset()>();
    constexpr auto cw_a    = TensorAccessorArgs<gate_a.next_compile_time_args_offset()>();
    constexpr auto cbt_a   = TensorAccessorArgs<cw_a.next_compile_time_args_offset()>();
    constexpr auto newcb_a = TensorAccessorArgs<cbt_a.next_compile_time_args_offset()>();

    const uint32_t h_addr     = get_common_arg_val<uint32_t>(0);
    const uint32_t gvn_addr   = get_common_arg_val<uint32_t>(1);
    const uint32_t vr_addr    = get_common_arg_val<uint32_t>(2);
    const uint32_t gate_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t cw_addr    = get_common_arg_val<uint32_t>(4);
    const uint32_t cbt_addr   = get_common_arg_val<uint32_t>(5);
    const uint32_t newcb_addr = get_common_arg_val<uint32_t>(6);
    const uint32_t valid      = get_common_arg_val<uint32_t>(7);
    const uint32_t u0         = get_arg_val<uint32_t>(0);
    const uint32_t u1         = get_arg_val<uint32_t>(1);

    constexpr uint32_t TB = 2048;
    const auto ht     = TensorAccessor(h_a,     h_addr,     TB);
    const auto gvnt   = TensorAccessor(gvn_a,   gvn_addr,   TB);
    const auto vrt    = TensorAccessor(vr_a,    vr_addr,    TB);
    const auto gatet  = TensorAccessor(gate_a,  gate_addr,  TB);
    const auto cwt    = TensorAccessor(cw_a,    cw_addr,    TB);
    const auto cbtt   = TensorAccessor(cbt_a,   cbt_addr,   RB);
    const auto newcbt = TensorAccessor(newcb_a, newcb_addr, RB);

    CircularBuffer ctaps(cb_taps), ccw(cb_cw), ch(cb_h), cvr(cb_vr), cgate(cb_gate), cscr(cb_scratch);

    // Scratch layout (1 tile = 2048 B, 64-B aligned):
    //   hist_l:   bytes 0..287     (9 x 32 B)
    //   hist_r:   bytes 320..607   (9 x 32 B)
    //   newcb:    bytes 640..1215  (9 x 64 B)
    //   cbt_tmp:  bytes 1280..1855 (9 x 64 B)
    cscr.reserve_back(1);
    const uint32_t scr_base   = cscr.get_write_ptr();
    const uint32_t hist_l     = scr_base;
    const uint32_t hist_r     = scr_base + 320u;
    const uint32_t newcb_base = scr_base + 640u;
    const uint32_t cbt_tmp    = scr_base + 1280u;

    for (uint32_t u = u0; u < u1; u++) {
        const uint32_t j  = u / NT;
        const uint32_t nt = u - j * NT;
        const uint32_t col_off = nt * 64u;

        // 1) Load 4 conv weight tiles cw[j, 0..3, nt] + initial 9 history rows
        ccw.reserve_back(4);
        const uint32_t pcw = ccw.get_write_ptr();
        for (uint32_t k = 0; k < 4; k++) {
            noc_async_read(cwt.get_noc_addr((j * 4 + k) * NT + nt, 0), pcw + k * TB, TB);
        }
        for (uint32_t r = 0; r < 9; r++) {
            noc_async_read(cbtt.get_noc_addr(j * 9 + r, col_off), cbt_tmp + r * 64u, 64u);
        }
        noc_async_read_barrier();
        ccw.push_back(4);

        // Split cbt_tmp [9 x 64 B] into contiguous hist_l [9 x 32 B] and hist_r [9 x 32 B]
        for (uint32_t r = 0; r < 9; r++) {
            noc_async_read(get_noc_addr(cbt_tmp + r * 64u),       hist_l + r * 32u, 32u);
            noc_async_read(get_noc_addr(cbt_tmp + r * 64u + 32u), hist_r + r * 32u, 32u);
            if (valid + r < 9u) {
                noc_async_read(get_noc_addr(cbt_tmp + (valid + r) * 64u), newcb_base + r * 64u, 64u);
            }
        }
        noc_async_read_barrier();

        // 2) Stream mt = 0 .. MT-1
        for (uint32_t mt = 0; mt < MT; mt++) {
            ctaps.reserve_back(4);
            ch.reserve_back(1);
            cvr.reserve_back(1);
            cgate.reserve_back(1);

            const uint32_t pt0 = ctaps.get_write_ptr();
            const uint32_t pt1 = pt0 + TB;
            const uint32_t pt2 = pt0 + 2u * TB;
            const uint32_t pt3 = pt0 + 3u * TB;  // tap3 = current gvn tile!

            const uint32_t jmt = j * MT + mt;
            noc_async_read(gvnt.get_noc_addr(jmt * NT + nt, 0), pt3, TB);
            noc_async_read(ht.get_noc_addr(jmt * NT + nt, 0), ch.get_write_ptr(), TB);
            noc_async_read(vrt.get_noc_addr(mt * NT + nt, 0), cvr.get_write_ptr(), TB);
            noc_async_read(gatet.get_noc_addr(jmt, 0), cgate.get_write_ptr(), TB);
            noc_async_read_barrier();

            // Build tap0 (shift -9), tap1 (shift -6), tap2 (shift -3) via contiguous L1 NOC DMA
            shift_tile_dma(pt0, pt3, hist_l, hist_r, 9u);
            shift_tile_dma(pt1, pt3, hist_l, hist_r, 6u);
            shift_tile_dma(pt2, pt3, hist_l, hist_r, 3u);
            noc_async_read_barrier();

            // Capture any newcb rows falling in [mt*32, (mt+1)*32)
            const uint32_t row_start = mt * 32u;
            const uint32_t row_end   = row_start + 32u;
            for (uint32_t r = 0; r < 9; r++) {
                if (valid + r >= 9u) {
                    const uint32_t gr = valid + r - 9u;
                    if (gr >= row_start && gr < row_end) {
                        const uint32_t lr = gr - row_start;
                        const uint32_t loff = ((lr & 16u) << 6) + ((lr & 15u) << 5);
                        noc_async_read(get_noc_addr(pt3 + loff),        newcb_base + r * 64u,       32u);
                        noc_async_read(get_noc_addr(pt3 + loff + 512u), newcb_base + r * 64u + 32u, 32u);
                    }
                }
            }

            // Update hist_l / hist_r = Face 2 & 3 rows 7..15 of pt3 (2 contiguous 288 B DMAs!)
            noc_async_read(get_noc_addr(pt3 + 1024u + 7u * 32u), hist_l, 9u * 32u);
            noc_async_read(get_noc_addr(pt3 + 1536u + 7u * 32u), hist_r, 9u * 32u);
            noc_async_read_barrier();

            ctaps.push_back(4);
            ch.push_back(1);
            cvr.push_back(1);
            cgate.push_back(1);
        }

        // Write updated 9 history rows to newcb[j, 0..8, col_off..col_off+63]
        for (uint32_t r = 0; r < 9; r++) {
            noc_async_write(newcb_base + r * 64u, newcbt.get_noc_addr(j * 9 + r, col_off), 64u);
        }
        noc_async_write_barrier();
    }
}
