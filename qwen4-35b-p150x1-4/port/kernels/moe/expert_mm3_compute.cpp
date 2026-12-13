// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// drama3 port10: ExpertMM v3 compute (kernels/expert_mm3_reader.cpp): the unique-expert count U from the reader
// (cb 6), then per job the K-tile products accumulate in one DST tile (fp32) as the weight blocks stream in; A is
// held per slot run of NTC jobs (non-shared) or for the whole call (shared).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/cb_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a = 0, cb_w = 1, cb_w2 = 4, cb_cnt = 6, cb_out = 16;


// P4: job range [jlo, jhi) over the unique slot index u (EP per card). Full range (0, 256) = unchanged.
// Returns the slot runs of this core and the first u of the run (u = first + sl * SG).
inline uint32_t slot_run(uint32_t U, uint32_t s0, uint32_t SG, uint32_t jlo, uint32_t jhi, uint32_t& first) {
    uint32_t f = s0;
    if (jlo > s0) {
        f = s0 + ((jlo - s0 + SG - 1) / SG) * SG;
    }
    first = f;
    const uint32_t end = U < jhi ? U : jhi;
    return end > f ? (end - f + SG - 1) / SG : 0;
}

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB = get_compile_time_arg_val(1);
    constexpr uint32_t SHARED_A = get_compile_time_arg_val(2);
    constexpr uint32_t NTC = get_compile_time_arg_val(3);
    const uint32_t s0 = get_arg_val<uint32_t>(0);
    const uint32_t SG = get_arg_val<uint32_t>(1);
    const uint32_t jlo = get_arg_val<uint32_t>(2);
    const uint32_t jhi = get_arg_val<uint32_t>(3);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_w, cb_out);  // as ttnn's bmm.cpp: in1 -> srcA, in0 -> srcB
    CircularBuffer ca(cb_a), cw(cb_w), cw2(cb_w2), cc(cb_cnt), co(cb_out);
    cc.wait_front(1);
    const uint32_t U = read_tile_value(cb_cnt, 0, 0);
    cc.pop_front(1);
    uint32_t sf;
    const uint32_t nsl = slot_run(U, s0, SG, jlo, jhi, sf);
    matmul_init(cb_a, cb_w);
    if constexpr (SHARED_A) {
        ca.wait_front(KT);
    }
    for (uint32_t sl = 0; sl < nsl; sl++) {
        if constexpr (!SHARED_A) {
            ca.wait_front(KT);
        }
        for (uint32_t t = 0; t < NTC; t++) {
            tile_regs_acquire();
            for (uint32_t k0 = 0; k0 < KT; k0 += KB) {
                cw.wait_front(KB / 2);
                cw2.wait_front(KB / 2);
                for (uint32_t k = 0; k < KB / 2; k++) {  // even K tiles from the reader, odd ones from the writer
                    matmul_tiles(cb_a, cb_w, k0 + 2 * k, k, 0);
                    matmul_tiles(cb_a, cb_w2, k0 + 2 * k + 1, k, 0);
                }
                cw.pop_front(KB / 2);
                cw2.pop_front(KB / 2);
            }
            tile_regs_commit();
            co.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            co.push_back(1);
        }
        if constexpr (!SHARED_A) {
            ca.pop_front(KT);
        }
    }
    if constexpr (SHARED_A) {
        ca.pop_front(KT);
    }
}
