// SPDX-License-Identifier: Apache-2.0
// df2_gconv_batch_reader.cpp: 64-core batched DFlash2 grouped_conv for M = 32 * NT_M (B = 4 * NT_M streams, BLOCK=8/stream).
// Core c (0..63) owns col-tile c across all NT_M row-tiles.
// Inside each 32-row tile, there are 4 independent 8-token streams:
//   stream 0: Face 0/1 rows 0..7   (row 0 shifted = 0, rows 1..7 = x[0..6])
//   stream 1: Face 0/1 rows 8..15  (row 8 shifted = 0, rows 9..15 = x[8..14])
//   stream 2: Face 2/3 rows 0..7   (row 0 shifted = 0, rows 1..7 = x[0..6])
//   stream 3: Face 2/3 rows 8..15  (row 8 shifted = 0, rows 9..15 = x[8..14])
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifndef DF2_BLOCK_SZ
#define DF2_BLOCK_SZ 8u
#endif
constexpr uint32_t cb_x0 = 0, cb_x1 = 1, cb_b0 = 2, cb_d0 = 3, cb_b1 = 4, cb_d1 = 5, cb_res = 6, cb_scr = 7;

void kernel_main() {
    constexpr uint32_t SIDE    = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_RES = get_compile_time_arg_val(1);
    constexpr uint32_t NT_M    = get_compile_time_arg_val(2);
    constexpr auto xa = TensorAccessorArgs<3>();
    constexpr auto pa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ba = TensorAccessorArgs<pa.next_compile_time_args_offset()>();

    const uint32_t c      = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t r_addr = HAS_RES ? get_common_arg_val<uint32_t>(3) : 0;

    constexpr uint32_t tb = 2048;
    const auto xx = TensorAccessor(xa, x_addr, tb);
    const auto pp = TensorAccessor(pa, p_addr, tb);
    const auto bb = TensorAccessor(ba, b_addr, 128);

    CircularBuffer cx0(cb_x0), cx1(cb_x1), cb0(cb_b0), cd0(cb_d0), cb1(cb_b1), cd1(cb_d1), cscr(cb_scr);
    cscr.reserve_back(1);
    const uint32_t pscr = cscr.get_write_ptr();
    // scratch layout (2560 B): [0..511]=d0_top, [512..1023]=d0_bot, [1024..1535]=d1_top, [1536..2047]=d1_bot, [2048..2175]=base_pk

    // Read base_pk[c] ONCE and broadcast across all 4 faces (32 rows) of cb_b0 / cb_b1
    cb0.reserve_back(1);
    cb1.reserve_back(1);
    noc_async_read(bb.get_noc_addr(c), pscr + 2048, 128);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* bp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pscr + 2048);
    volatile tt_l1_ptr uint32_t* b0_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb0.get_write_ptr());
    volatile tt_l1_ptr uint32_t* b0_f1 = b0_f0 + 128;
    volatile tt_l1_ptr uint32_t* b0_f2 = b0_f0 + 256;
    volatile tt_l1_ptr uint32_t* b0_f3 = b0_f0 + 384;
    volatile tt_l1_ptr uint32_t* b1_f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb1.get_write_ptr());
    volatile tt_l1_ptr uint32_t* b1_f1 = b1_f0 + 128;
    volatile tt_l1_ptr uint32_t* b1_f2 = b1_f0 + 256;
    volatile tt_l1_ptr uint32_t* b1_f3 = b1_f0 + 384;
    for (uint32_t t = 0; t < 16; t++) {
        const uint32_t off = t * 8;
        for (uint32_t w = 0; w < 8; w++) {
            const uint32_t v00 = bp[w], v01 = bp[8 + w], v10 = bp[16 + w], v11 = bp[24 + w];
            b0_f0[off + w] = v00; b0_f2[off + w] = v00;
            b0_f1[off + w] = v01; b0_f3[off + w] = v01;
            b1_f0[off + w] = v10; b1_f2[off + w] = v10;
            b1_f1[off + w] = v11; b1_f3[off + w] = v11;
        }
    }
    cb0.push_back(1);
    cb1.push_back(1);

    const uint32_t dt = c >> 4;
    const uint32_t col0 = (c << 1) & 31;
    const uint32_t face_off = (col0 >> 4) * 512;
    const uint32_t col_in_face = col0 & 15;

    for (uint32_t tm = 0; tm < NT_M; tm++) {
        cx0.reserve_back(1);
        cx1.reserve_back(1);
        cd0.reserve_back(1);
        cd1.reserve_back(1);

        const uint32_t px0 = cx0.get_write_ptr();
        const uint32_t x_tid = tm * 64 + c;
        const uint32_t p0_tid = tm * 16 + SIDE * 8 + dt;
        const uint32_t p1_tid = tm * 16 + SIDE * 8 + 4 + dt;

        noc_async_read(xx.get_noc_addr(x_tid), px0, tb);
        noc_async_read(pp.get_noc_addr(p0_tid, face_off),        pscr,        512);
        noc_async_read(pp.get_noc_addr(p0_tid, face_off + 1024), pscr + 512,  512);
        noc_async_read(pp.get_noc_addr(p1_tid, face_off),        pscr + 1024, 512);
        noc_async_read(pp.get_noc_addr(p1_tid, face_off + 1024), pscr + 1536, 512);

        if constexpr (HAS_RES) {
            constexpr auto ra = TensorAccessorArgs<ba.next_compile_time_args_offset()>();
            CircularBuffer cres(cb_res);
            cres.reserve_back(1);
            const auto rr = TensorAccessor(ra, r_addr, tb);
            noc_async_read(rr.get_noc_addr(x_tid), cres.get_write_ptr(), tb);
        }
        noc_async_read_barrier();

        cx0.push_back(1);
        if constexpr (HAS_RES) {
            CircularBuffer(cb_res).push_back(1);
        }

        // Shift x independently per 8-row stream inside the 32x32 tile
        const uint32_t px1 = cx1.get_write_ptr();
        volatile tt_l1_ptr uint32_t* x0_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(px0);
        volatile tt_l1_ptr uint32_t* x1_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(px1);
        for (uint32_t half = 0; half < 2; half++) {
            const uint32_t f0 = half * 256;
            const uint32_t f1 = f0 + 128;
            constexpr uint32_t BSZ = DF2_BLOCK_SZ;
            constexpr uint32_t SUBS = 16u / BSZ;
            for (uint32_t sub = 0; sub < SUBS; sub++) {
                const uint32_t r0 = sub * (BSZ * 8u);
                for (uint32_t w = 0; w < 8; w++) {
                    x1_u[f0 + r0 + w] = 0;
                    x1_u[f1 + r0 + w] = 0;
                }
                for (uint32_t t = 1; t < BSZ; t++) {
                    const uint32_t dst_w = r0 + t * 8, src_w = r0 + (t - 1) * 8;
                    for (uint32_t w = 0; w < 8; w++) {
                        x1_u[f0 + dst_w + w] = x0_u[f0 + src_w + w];
                        x1_u[f1 + dst_w + w] = x0_u[f1 + src_w + w];
                    }
                }
            }
        }
        cx1.push_back(1);

        // Broadcast d0 / d1 across cols for all 32 rows (top 16 -> Face 0/1, bot 16 -> Face 2/3)
        volatile tt_l1_ptr uint32_t* d0_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cd0.get_write_ptr());
        volatile tt_l1_ptr uint32_t* d1_u = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cd1.get_write_ptr());
        for (uint32_t half = 0; half < 2; half++) {
            volatile tt_l1_ptr uint16_t* s_d0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pscr + half * 512);
            volatile tt_l1_ptr uint16_t* s_d1 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pscr + 1024 + half * 512);
            const uint32_t f0 = half * 256;
            const uint32_t f1 = f0 + 128;
            for (uint32_t t = 0; t < 16; t++) {
                const uint32_t idx = t * 16 + col_in_face;
                const uint32_t v00 = s_d0[idx], v01 = s_d0[idx + 1];
                const uint32_t v10 = s_d1[idx], v11 = s_d1[idx + 1];
                const uint32_t w00 = v00 | (v00 << 16), w01 = v01 | (v01 << 16);
                const uint32_t w10 = v10 | (v10 << 16), w11 = v11 | (v11 << 16);
                const uint32_t off = t * 8;
                for (uint32_t w = 0; w < 8; w++) {
                    d0_u[f0 + off + w] = w00;
                    d0_u[f1 + off + w] = w01;
                    d1_u[f0 + off + w] = w10;
                    d1_u[f1 + off + w] = w11;
                }
            }
        }
        cd0.push_back(1);
        cd1.push_back(1);
    }
}
