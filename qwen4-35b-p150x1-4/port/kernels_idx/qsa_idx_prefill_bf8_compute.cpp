// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_idx_prefill_bf8_compute.cpp (v4): 110-core 1-pass 8k-chunk bfloat8_b QSA Indexer Compute
// with ZERO-SWITCH HARDWARE SFPU 32-BIT HIT BITMASK!
//
// Key breakthroughs:
//   1. ZERO reconfig_data_format, ZERO reduce_init, ZERO matmul_init restore across the entire 1M scan!
//   2. Reads BRISC's live per-row threshold vector cb_th (bf16) via matmul_tiles(cb_th, cb_eye_bf8, 0, 0, 4)
//      in 16 FPU cycles, automatically broadcasting thresh[r] to cols 0..7 of DEST[4]!
//   3. Computes exact 32-bit hit bitmask (score[r, c] > thresh[r]) in 32-wide SFPU SIMD using
//      4-byte packing + single 3-stage subvec_shflror1 OR-reduce, encoded as normal bf16
//      (0x0000 if 0 else 0x3F00 | mask8) into cols 0..3 of DEST[1] -> packed to cb_mask!
//   4. BRISC skips all 32 blocks in 3 cycles when (mw0 | mw1) == 0 and jumps directly to hits via ctz!
//
// CTAs: [N_WAVES]

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Runs with VectorMode::C (Face 0+1 for rows 0..15, then Face 2+3 for rows 16..31).
// DEST[0] = score [32,32] (>= 0.0f), DEST[4] = thresh[r] broadcast to cols 0..7, DEST[1] = out mask cols 0..3.
inline void qsa_mask_d0_th4_to_d1() {
    sfpi::vInt col = (sfpi::vConstTileId >> 1) & 7;
    sfpi::vUInt bit_w = 1u;
    v_if(col >= 4)       { bit_w = bit_w << 4; } v_endif;
    v_if((col & 2) != 0) { bit_w = bit_w << 2; } v_endif;
    v_if((col & 1) != 0) { bit_w = bit_w << 1; } v_endif;

#pragma GCC unroll 4
    for (int rb = 0; rb < 8; rb += 2) {
        const int f0 = rb;          // cols 0..7
        const int f1 = rb + 1;      // cols 8..15
        const int f2 = 8 + rb;      // cols 16..23
        const int f3 = 9 + rb;      // cols 24..31

        sfpi::vUInt comb = 0u;
        {
            const sfpi::vFloat th = sfpi::dst_reg[128 + f0]; // DEST[4]
            sfpi::vFloat s = sfpi::dst_reg[f3];
            v_if(s > th) { comb = bit_w; } v_endif;
            comb = comb << 8;
            s = sfpi::dst_reg[f2];
            v_if(s > th) { comb = comb | bit_w; } v_endif;
            comb = comb << 8;
            s = sfpi::dst_reg[f1];
            v_if(s > th) { comb = comb | bit_w; } v_endif;
            comb = comb << 8;
            s = sfpi::dst_reg[f0];
            v_if(s > th) { comb = comb | bit_w; } v_endif;
        }

        // 3-stage OR-reduce across all 8 columns within each 4-row sub-vector!
        sfpi::vUInt r = sfpi::vUInt(sfpi::subvec_shflror1(comb));
        comb = comb | r;
        r = sfpi::vUInt(sfpi::subvec_shflror1(comb));
        r = sfpi::vUInt(sfpi::subvec_shflror1(r));
        comb = comb | r;
        r = sfpi::vUInt(sfpi::subvec_shflror1(comb));
        r = sfpi::vUInt(sfpi::subvec_shflror1(r));
        r = sfpi::vUInt(sfpi::subvec_shflror1(r));
        r = sfpi::vUInt(sfpi::subvec_shflror1(r));
        comb = comb | r;

        // Place 4 byte masks into lanes col=0..3, encoded as 0x0000 or (0x3F00 | byte) << 16.
        // In col=0, ALWAYS encode 0x3F00 | (comb & 0xFF) whenever comb != 0 so BRISC skips all 32
        // blocks with ONE single 16-bit load (m16[0] == 0)!
        r = 0u;
        v_if(col == 0) {
            v_if(comb != 0u) { r = ((comb & 0xFFu) | 0x3F00u) << 16; } v_endif;
        } v_endif;
        v_if(col == 1) {
            r = (comb >> 8) & 0xFFu;
            v_if(r != 0u) { r = (r | 0x3F00u) << 16; } v_endif;
        } v_endif;
        v_if(col == 2) {
            r = (comb >> 16) & 0xFFu;
            v_if(r != 0u) { r = (r | 0x3F00u) << 16; } v_endif;
        } v_endif;
        v_if(col == 3) {
            r = (comb >> 24) & 0xFFu;
            v_if(r != 0u) { r = (r | 0x3F00u) << 16; } v_endif;
        } v_endif;

        sfpi::dst_reg[32 + f0] = sfpi::as<sfpi::vFloat>(r); // DEST[1] cols 0,2,4,6
    }
}
} // namespace ckernel::sfpu
#endif

constexpr uint32_t cb_q    = 0;
constexpr uint32_t cb_k    = 1;
constexpr uint32_t cb_ctl  = 2;
constexpr uint32_t cb_eye  = 5;  // 1 tile bf8 (eye[0..7, 0] = 1.0f)
constexpr uint32_t cb_th   = 6;  // 1 tile bf16 (col 0 = live per-row thresh_bf16[r])
constexpr uint32_t cb_sc   = 16; // 32 tiles bf16 (2x 16-tile double buffer)
constexpr uint32_t cb_mask = 17; // 32 tiles bf16 (2x 16-tile double buffer)

inline uint32_t ctl_pop_word(CircularBuffer& cct) {
    cct.wait_front(1);
    uint32_t v = 0;
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_ctl).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        v = p[0];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, v);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, v);
    }));
    MATH(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    PACK(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    cct.pop_front(1);
    return v;
}

void kernel_main() {
    constexpr uint32_t N_WAVES = get_compile_time_arg_val(0);

    CircularBuffer cq(cb_q), ck(cb_k), cctl(cb_ctl), ceye(cb_eye), cth(cb_th);
    CircularBuffer csc(cb_sc), cmask(cb_mask);

    // Matmul maps in0 (cb_q/cb_th, bf16) -> SrcB and in1 (cb_k/cb_eye, bf8) -> SrcA!
    compute_kernel_hw_startup(cb_k, cb_q, cb_sc);
    matmul_init(cb_q, cb_k, /*transpose=*/1);

    ceye.wait_front(1);

    for (uint32_t w = 0; w < N_WAVES; w++) {
        const uint32_t ctl      = ctl_pop_word(cctl);
        const uint32_t active   = ctl >> 31;
        const uint32_t ct_pairs = ctl & 0x7FFFFFFFu;
        if (ct_pairs == 0u) continue;

        if (!active) {
            for (uint32_t cp = 0; cp < ct_pairs; cp++) {
                ck.wait_front(8);
                ck.pop_front(8);
            }
            continue;
        }

        cq.wait_front(16);
        cth.wait_front(1);

        for (uint32_t cp0 = 0; cp0 < ct_pairs; cp0 += 8u) {
            const uint32_t np = (ct_pairs - cp0 < 8u) ? (ct_pairs - cp0) : 8u;

            // Fixed-stride reserves (16 score tiles + 16 mask tiles) -> zero CB wrap drift!
            csc.reserve_back(16);
            cmask.reserve_back(16);
            for (uint32_t p = 0; p < np; p++) {
                ck.wait_front(8);
                for (uint32_t t = 0; t < 2u; t++) {
                    const uint32_t k_off = t * 4u;
                    tile_regs_acquire();
                    // Load live per-row thresh[r] into DEST[4] cols 0..7 in 16 FPU cycles!
                    matmul_tiles(cb_th, cb_eye, 0, 0, 4);
                    for (uint32_t h = 0; h < 4u; h++) {
                        for (uint32_t k = 0; k < 4u; k++) {
                            matmul_tiles(cb_q, cb_k, h * 4u + k, k_off + k, h);
                        }
                    }
                    relu_tile_init();
                    relu_tile(0);
                    relu_tile(1);
                    relu_tile(2);
                    relu_tile(3);
                    add_binary_tile_init();
                    add_binary_tile(0, 1, 0);
                    add_binary_tile(2, 3, 2);
                    add_binary_tile(0, 2, 0);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::qsa_mask_d0_th4_to_d1, 0, VectorMode::C)));
                    tile_regs_commit();

                    tile_regs_wait();
                    pack_tile(0, cb_sc);
                    pack_tile(1, cb_mask);
                    tile_regs_release();
                }
                ck.pop_front(8);
            }
            csc.push_back(16);
            cmask.push_back(16);
        }

        cth.pop_front(1);
        cq.pop_front(16);
    }
    ceye.pop_front(1);
}
