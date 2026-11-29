// SPDX-License-Identifier: Apache-2.0
// ink2 dsk compute: (1) fp32 partials for the NTB columns over this core's KS rows, packed to cb_part (subblocks of
// SB tiles accumulated in DEST); (2) after the writer has collected the other cores' row-0 partials of the tiles this
// core owns (cb_recv, slot q * NOWN + o), the fp32 sum (SFPU adds) of the own partial and the C - 1 received ones,
// packed bf16 to cb_out.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_part = 2, cb_recv = 3, cb_out = 16;

void kernel_main() {
    constexpr uint32_t KS = get_compile_time_arg_val(0);
    constexpr uint32_t NTB = get_compile_time_arg_val(1);
    constexpr uint32_t SB = get_compile_time_arg_val(2);
    constexpr uint32_t C = get_compile_time_arg_val(3);
    constexpr uint32_t NOWN = get_compile_time_arg_val(4);
    const uint32_t me = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_part);
    matmul_init(cb_x, cb_w, 0);
    CircularBuffer cx(cb_x), cw(cb_w), cp(cb_part), cr(cb_recv), co(cb_out);
    cx.wait_front(KS);
    cw.wait_front(KS * NTB);
    cp.reserve_back(NTB);
    for (uint32_t s0 = 0; s0 < NTB; s0 += SB) {
        const uint32_t w = (NTB - s0) < SB ? (NTB - s0) : SB;
        tile_regs_acquire();
        for (uint32_t k = 0; k < KS; k++) {
            for (uint32_t j = 0; j < w; j++) {
                matmul_tiles(cb_x, cb_w, k, k * NTB + s0 + j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < w; j++) {
            pack_tile<true>(j, cb_part, s0 + j);
        }
        tile_regs_release();
    }
    cp.push_back(NTB);
    cx.pop_front(KS);
    cw.pop_front(KS * NTB);
    // reduction of the owned tiles nl = me + o * C
    uint32_t nown = 0;
    for (uint32_t nl = me; nl < NTB; nl += C) {
        nown++;
    }
    if (nown == 0) {
        return;
    }
    cp.wait_front(NTB);
    cr.wait_front(C * NOWN);
    pack_reconfig_data_format(cb_out);
    for (uint32_t o = 0; o < nown; o++) {
        const uint32_t nl = me + o * C;
        co.reserve_back(1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_part);
        copy_tile_to_dst_init_short(cb_part);
        copy_tile(cb_part, nl, 0);
        for (uint32_t q = 0; q < C; q++) {
            if (q == me) {
                continue;
            }
            reconfig_data_format_srca(cb_recv);
            copy_tile_to_dst_init_short(cb_recv);
            copy_tile(cb_recv, q * NOWN + o, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);
    }
}
