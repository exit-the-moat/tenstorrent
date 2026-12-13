// SPDX-License-Identifier: Apache-2.0
// df2_gconv_reader.cpp: 64-core fused DFlash2 grouped_conv (BLOCK=8, H=2048, TAPS=2, GROUPS=128, GS=16).
// Core c (0..63) owns tile c (32 cols = groups g0=2c in Face 0, g1=2c+1 in Face 1).
// Reads x[c], proj[d0_tile & d1_tile], base_pk[c] (128 B = tap0[32], tap1[32]), and optional res[c].
// Packs rows 0..7 into cb_x0, cb_x1 (shifted down by 1 row), cb_b0, cb_d0, cb_b1, cb_d1, cb_res.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x0 = 0, cb_x1 = 1, cb_b0 = 2, cb_d0 = 3, cb_b1 = 4, cb_d1 = 5, cb_res = 6, cb_scr = 7;

void kernel_main() {
    constexpr uint32_t SIDE = get_compile_time_arg_val(0);     // 0 = input side (tiles 0..7), 1 = output side (tiles 8..15)
    constexpr uint32_t HAS_RES = get_compile_time_arg_val(1);  // 1 = also read residual tile into cb_res
    constexpr uint32_t BLOCK = get_compile_time_arg_val(2);    // 8
    constexpr uint32_t SUM_ND = get_compile_time_arg_val(3);   // 1 or 4 (TP4 AG slices)
    constexpr auto xa = TensorAccessorArgs<4>();
    constexpr auto pa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ba = TensorAccessorArgs<pa.next_compile_time_args_offset()>();

    const uint32_t c = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_arg_val<uint32_t>(1);
    const uint32_t p_addr = get_arg_val<uint32_t>(2);
    const uint32_t b_addr = get_arg_val<uint32_t>(3);
    const uint32_t r_addr = HAS_RES ? get_arg_val<uint32_t>(4) : 0;

    constexpr uint32_t tb = 2048;
    const auto xx = TensorAccessor(xa, x_addr, tb);
    const auto pp = TensorAccessor(pa, p_addr, tb);
    const auto bb = TensorAccessor(ba, b_addr, 128);

    CircularBuffer cx0(cb_x0), cx1(cb_x1), cb0(cb_b0), cd0(cb_d0), cb1(cb_b1), cd1(cb_d1), cscr(cb_scr);
    cx0.reserve_back(SUM_ND);
    cx1.reserve_back(SUM_ND);
    cb0.reserve_back(1);
    cd0.reserve_back(1);
    cb1.reserve_back(1);
    cd1.reserve_back(1);
    cscr.reserve_back(1);

    const uint32_t px0 = cx0.get_write_ptr();
    const uint32_t pscr = cscr.get_write_ptr();  // layout: [0..255]=d0 f, [256..511]=d1 f, [512..639]=base_pk[c]

    // Group pair (g0, g1) = (2*c, 2*c+1) within 128-col strip: tile dt = c >> 4, col0 = (2*c)&31, face = col0 >> 4
    const uint32_t dt = c >> 4;
    const uint32_t col0 = (c << 1) & 31;
    const uint32_t face_off = (col0 >> 4) * 512;
    const uint32_t col_in_face = col0 & 15;  // even: 0, 2, ..., 14

    // Issue all reads in one burst (x tile(s), proj d0/d1 faces, base_pk row, optional res tile)
    if constexpr (SUM_ND > 1) {
        for (uint32_t rk = 0; rk < SUM_ND; rk++) {
            noc_async_read(xx.get_noc_addr(rk * 64 + c), px0 + rk * tb, tb);
        }
    } else {
        noc_async_read(xx.get_noc_addr(c), px0, tb);
    }
    noc_async_read(pp.get_noc_addr(SIDE * 8 + dt, face_off), pscr, BLOCK * 32);
    noc_async_read(pp.get_noc_addr(SIDE * 8 + 4 + dt, face_off), pscr + 256, BLOCK * 32);
    noc_async_read(bb.get_noc_addr(c), pscr + 512, 128);

    if constexpr (HAS_RES) {
        constexpr auto ra = TensorAccessorArgs<ba.next_compile_time_args_offset()>();
        CircularBuffer cres(cb_res);
        cres.reserve_back(1);
        const auto rr = TensorAccessor(ra, r_addr, tb);
        noc_async_read(rr.get_noc_addr(c), cres.get_write_ptr(), tb);
    }
    noc_async_read_barrier();

    cx0.push_back(SUM_ND);
    if constexpr (HAS_RES) {
        CircularBuffer(cb_res).push_back(1);
    }

    // Build shifted x in cb_x1: row 0 = 0, rows 1..BLOCK-1 = x[0..BLOCK-2] (Face 0 & Face 1)
    const uint32_t px1 = cx1.get_write_ptr();
    for (uint32_t rk = 0; rk < SUM_ND; rk++) {
        volatile tt_l1_ptr uint32_t* x0_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(px0 + rk * tb);
        volatile tt_l1_ptr uint32_t* x0_f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(px0 + rk * tb + 512);
        volatile tt_l1_ptr uint32_t* x1_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(px1 + rk * tb);
        volatile tt_l1_ptr uint32_t* x1_f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(px1 + rk * tb + 512);
        for (uint32_t w = 0; w < 8; w++) {
            x1_f0[w] = 0;
            x1_f1[w] = 0;
        }
        for (uint32_t t = 1; t < BLOCK; t++) {
            const uint32_t dst_w = t * 8, src_w = (t - 1) * 8;
            for (uint32_t w = 0; w < 8; w++) {
                x1_f0[dst_w + w] = x0_f0[src_w + w];
                x1_f1[dst_w + w] = x0_f1[src_w + w];
            }
        }
    }
    cx1.push_back(SUM_ND);

    // Broadcast base0 / base1 across rows 0..BLOCK-1 (Face 0 = cols 0..15, Face 1 = cols 16..31)
    volatile tt_l1_ptr uint32_t* bp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pscr + 512);
    volatile tt_l1_ptr uint32_t* b0_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb0.get_write_ptr());
    volatile tt_l1_ptr uint32_t* b0_f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb0.get_write_ptr() + 512);
    volatile tt_l1_ptr uint32_t* b1_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb1.get_write_ptr());
    volatile tt_l1_ptr uint32_t* b1_f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb1.get_write_ptr() + 512);
    for (uint32_t t = 0; t < BLOCK; t++) {
        const uint32_t off = t * 8;
        for (uint32_t w = 0; w < 8; w++) {
            b0_f0[off + w] = bp[w];
            b0_f1[off + w] = bp[8 + w];
            b1_f0[off + w] = bp[16 + w];
            b1_f1[off + w] = bp[24 + w];
        }
    }
    cb0.push_back(1);
    cb1.push_back(1);

    // Broadcast d0[t, g0/g1] and d1[t, g0/g1] across 16 cols of Face 0 / Face 1 for rows 0..BLOCK-1
    volatile tt_l1_ptr uint16_t* s_d0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pscr);
    volatile tt_l1_ptr uint16_t* s_d1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pscr + 256);
    volatile tt_l1_ptr uint32_t* d0_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cd0.get_write_ptr());
    volatile tt_l1_ptr uint32_t* d0_f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cd0.get_write_ptr() + 512);
    volatile tt_l1_ptr uint32_t* d1_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cd1.get_write_ptr());
    volatile tt_l1_ptr uint32_t* d1_f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cd1.get_write_ptr() + 512);
    for (uint32_t t = 0; t < BLOCK; t++) {
        const uint32_t idx = t * 16 + col_in_face;
        const uint32_t v00 = s_d0[idx], v01 = s_d0[idx + 1];
        const uint32_t v10 = s_d1[idx], v11 = s_d1[idx + 1];
        const uint32_t w00 = v00 | (v00 << 16), w01 = v01 | (v01 << 16);
        const uint32_t w10 = v10 | (v10 << 16), w11 = v11 | (v11 << 16);
        const uint32_t off = t * 8;
        for (uint32_t w = 0; w < 8; w++) {
            d0_f0[off + w] = w00;
            d0_f1[off + w] = w01;
            d1_f0[off + w] = w10;
            d1_f1[off + w] = w11;
        }
    }
    cd0.push_back(1);
    cd1.push_back(1);
}
