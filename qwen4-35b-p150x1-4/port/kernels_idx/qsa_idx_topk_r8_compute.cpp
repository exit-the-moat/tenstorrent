// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_idx_topk_r8_compute.cpp: 110-core 1-pass R=1..8 bfloat8_b QSA Indexer Compute.
// Q_pack [1, 1, 32, 128] bf16 (4 tiles: rows h*8 + r for head h=0..3, draft row r=0..R-1)
// K_pages [bt, 4352 B] = 4 bfloat8_b tiles [32, 128] (32 compressed key blocks per key-tile).
// Computes 4 key-tiles (128 blocks) per tile_regs_acquire() in fp32 DEST (4 regs) or bf16 DEST:
//   matmul(Q_pack, K_bt^T) -> SFPU ReLU + 4-head sum + 1/sqrt(128) scale -> cb_sc (bf16).
// Output Face 0 rows 0..7 = score[r=0..7, b=0..15]; Face 1 rows 0..7 = score[r=0..7, b=16..31].

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
inline void qsa_relu_sum4_r8() {
    sfpi::vFloat zero = 0.0f;
    sfpi::vFloat sc   = 0.08838834764831845f; // 1.0f / sqrt(128.0f)
#pragma GCC unroll 4
    for (int s = 0; s < 4; s++) {
        // Face 0 (cols 0..15): rows 0..7 (H0), 8..15 (H1), Face 2 rows 0..7 (H2), 8..15 (H3)
        sfpi::vFloat a0 = sfpi::dst_reg[s];      v_if(a0 < zero) { a0 = zero; } v_endif;
        sfpi::vFloat a1 = sfpi::dst_reg[4 + s];  v_if(a1 < zero) { a1 = zero; } v_endif;
        sfpi::vFloat a2 = sfpi::dst_reg[16 + s]; v_if(a2 < zero) { a2 = zero; } v_endif;
        sfpi::vFloat a3 = sfpi::dst_reg[20 + s]; v_if(a3 < zero) { a3 = zero; } v_endif;
        sfpi::dst_reg[s] = ((a0 + a1) + (a2 + a3)) * sc + zero;

        // Face 1 (cols 16..31): rows 0..7 (H0), 8..15 (H1), Face 3 rows 0..7 (H2), 8..15 (H3)
        sfpi::vFloat b0 = sfpi::dst_reg[8 + s];  v_if(b0 < zero) { b0 = zero; } v_endif;
        sfpi::vFloat b1 = sfpi::dst_reg[12 + s]; v_if(b1 < zero) { b1 = zero; } v_endif;
        sfpi::vFloat b2 = sfpi::dst_reg[24 + s]; v_if(b2 < zero) { b2 = zero; } v_endif;
        sfpi::vFloat b3 = sfpi::dst_reg[28 + s]; v_if(b3 < zero) { b3 = zero; } v_endif;
        sfpi::dst_reg[8 + s] = ((b0 + b1) + (b2 + b3)) * sc + zero;
    }
}
} // namespace ckernel::sfpu
#endif

constexpr uint32_t cb_q   = 0;
constexpr uint32_t cb_k   = 1;
constexpr uint32_t cb_ctl = 2;
constexpr uint32_t cb_sc  = 16;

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
    CircularBuffer cq(cb_q), ck(cb_k), cctl(cb_ctl), csc(cb_sc);
    // Matmul maps in0 (cb_q, bf16) -> SrcB and in1 (cb_k, bf8) -> SrcA!
    compute_kernel_hw_startup(cb_k, cb_q, cb_sc);
    matmul_init(cb_q, cb_k, /*transpose=*/1);

    const uint32_t my_n = ctl_pop_word(cctl);
    if (my_n == 0u) return;

    cq.wait_front(4);
    for (uint32_t i = 0; i < my_n; i += 4u) {
        const uint32_t nb = (my_n - i < 4u) ? (my_n - i) : 4u;
        ck.wait_front(16);
        csc.reserve_back(4);

        tile_regs_acquire();
        for (uint32_t j = 0; j < nb; j++) {
            const uint32_t kb = j * 4u;
            matmul_tiles(cb_q, cb_k, 0, kb,     j);
            matmul_tiles(cb_q, cb_k, 1, kb + 1, j);
            matmul_tiles(cb_q, cb_k, 2, kb + 2, j);
            matmul_tiles(cb_q, cb_k, 3, kb + 3, j);
        }
        for (uint32_t j = 0; j < nb; j++) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::qsa_relu_sum4_r8, j, VectorMode::RC_custom)));
        }
        tile_regs_commit();

        tile_regs_wait();
        for (uint32_t j = 0; j < nb; j++) {
            pack_tile(j, cb_sc, j);
        }
        tile_regs_release();

        csc.push_back(4);
        ck.pop_front(16);
    }
    cq.pop_front(4);
}
