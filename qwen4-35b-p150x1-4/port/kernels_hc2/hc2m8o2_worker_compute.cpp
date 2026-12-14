// SPDX-License-Identifier: Apache-2.0
// hc2m8_opt v2 worker compute:
//   - Computes hmr = hm * rb RIGHT AFTER mm1 (100% hidden during zl_wait!)
//   - Starts mm2 k=0..3 on zl[0..3] as soon as SEM_ZLA arrives, then k=4..7 on zl[4..7] + sigmoid!
//   - Phase 2b is ONLY 1 pass (p2 = g * hmr)!
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a = 0, cb_n = 1, cb_ones = 2, cb_w1a = 3, cb_w1b = 4;
constexpr uint32_t cb_hm = 5, cb_sq = 6, cb_p1 = 7;
constexpr uint32_t cb_zl = 16, cb_rb = 17, cb_w2a = 18, cb_w2b = 19;
constexpr uint32_t cb_hmr = 20, cb_g = 21, cb_p2 = 22, cb_rp = 23, cb_mix = 24;
constexpr uint32_t cb_o = 26, cb_injs = 27, cb_hnew = 28, cb_hw = 29;

ALWI void sigmoid_rows07_tile(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sigmoid, (false, DST_ACCUM_MODE, 4), idst, VectorMode::R));
}

void kernel_main() {
    constexpr uint32_t FUSE_INJ = get_compile_time_arg_val(0);
    constexpr uint32_t WRITE_H  = get_compile_time_arg_val(1);
    const uint32_t m = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_a, cb_n, cb_hm);
    CircularBuffer ca(cb_a), cn(cb_n), c1(cb_ones), cw1a(cb_w1a), cw1b(cb_w1b);
    CircularBuffer chm(cb_hm), csq(cb_sq), cp1(cb_p1);

    constexpr uint32_t cb_hcur = (FUSE_INJ >= 1) ? cb_hnew : cb_a;
    if constexpr (FUSE_INJ >= 1) {
        CircularBuffer co(cb_o), cinjs(cb_injs), chn(cb_hnew);
        ca.wait_front(4);
        if constexpr (FUSE_INJ >= 2) {
            constexpr uint32_t NO = 4u * FUSE_INJ;
            co.wait_front(NO);
            chm.reserve_back(4);
            pack_reconfig_data_format(cb_hm);
            add_tiles_init(cb_o, cb_o, FUSE_INJ > 2);
            tile_regs_acquire();
            for (uint32_t p = 0; p < FUSE_INJ; p += 2) {
                for (uint32_t k = 0; k < 4; k++) add_tiles(cb_o, cb_o, p * 4 + k, (p + 1) * 4 + k, k);
            }
            tile_regs_commit(); tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hm);
            tile_regs_release();
            chm.push_back(4);
            co.pop_front(NO);

            chm.wait_front(4); cinjs.wait_front(1);
            csq.reserve_back(4);
            pack_reconfig_data_format(cb_sq);
            mul_tiles_init(cb_hm, cb_injs);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hm, cb_injs, k, 0, k);
            tile_regs_commit(); tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
            tile_regs_release();
            csq.push_back(4);
            chm.pop_front(4); cinjs.pop_front(1);
        } else {
            co.wait_front(4); cinjs.wait_front(1);
            csq.reserve_back(4);
            pack_reconfig_data_format(cb_sq);
            mul_tiles_init(cb_o, cb_injs);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_o, cb_injs, k, 0, k);
            tile_regs_commit(); tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
            tile_regs_release();
            csq.push_back(4); co.pop_front(4); cinjs.pop_front(1);
        }

        csq.wait_front(4); chn.reserve_back(4);
        if constexpr (WRITE_H == 1) CircularBuffer(cb_hw).reserve_back(4);
        add_tiles_init(cb_a, cb_sq, false);
        pack_reconfig_data_format(cb_hnew);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; k++) add_tiles(cb_a, cb_sq, k, k, k);
        tile_regs_commit(); tile_regs_wait();
        for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hnew);
        if constexpr (WRITE_H == 1) for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hw);
        tile_regs_release();
        chn.push_back(4);
        if constexpr (WRITE_H == 1) CircularBuffer(cb_hw).push_back(4);
        ca.pop_front(4); csq.pop_front(4);
    }

    // Phase 1a: hm = h * nw, sq = h * h
    CircularBuffer ch(cb_hcur);
    ch.wait_front(4); cn.wait_front(4);
    {
        chm.reserve_back(4);
        pack_reconfig_data_format(cb_hm);
        mul_tiles_init(cb_hcur, cb_n);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hcur, cb_n, k, k, k);
        tile_regs_commit(); tile_regs_wait();
        for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_hm);
        tile_regs_release();
        chm.push_back(4);

        csq.reserve_back(4);
        mul_tiles_init(cb_hcur, cb_hcur);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; k++) mul_tiles(cb_hcur, cb_hcur, k, k, k);
        tile_regs_commit(); tile_regs_wait();
        for (uint32_t k = 0; k < 4; k++) pack_tile(k, cb_sq);
        tile_regs_release();
        csq.push_back(4);
    }
    ch.pop_front(4); cn.pop_front(4);

    // Phase 1b: ss = sq @ ones -> push IMMEDIATELY!
    csq.wait_front(4); c1.wait_front(1);
    {
        cp1.reserve_back(1);
        reconfig_data_format(cb_ones, cb_sq);
        matmul_init(cb_sq, cb_ones, 0);
        pack_reconfig_data_format(cb_p1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_sq, cb_ones, k, 0, 0);
        tile_regs_commit(); tile_regs_wait();
        pack_tile(0, cb_p1);
        tile_regs_release();
        cp1.push_back(1);
    }
    csq.pop_front(4); c1.pop_front(1);

    // Phase 1c: mm1 (nt=5..8 on cw1b -> push 4; nt=0..3 on cw1a -> push 4; nt=4 -> push 1)
    chm.wait_front(4); cw1b.wait_front(16);
    {
        cp1.reserve_back(4);
        reconfig_data_format(cb_w1b, cb_hm);
        matmul_init(cb_hm, cb_w1b, 0);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; j++)
            for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm, cb_w1b, k, j * 4 + k, j);
        tile_regs_commit(); tile_regs_wait();
        for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p1);
        tile_regs_release();
        cp1.push_back(4);
    }
    cw1b.pop_front(16);

    cw1a.wait_front(20);
    {
        cp1.reserve_back(4);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; j++)
            for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm, cb_w1a, k, j * 4 + k, j);
        tile_regs_commit(); tile_regs_wait();
        for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p1);
        tile_regs_release();
        cp1.push_back(4);

        cp1.reserve_back(1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_hm, cb_w1a, k, 16 + k, 0);
        tile_regs_commit(); tile_regs_wait();
        pack_tile(0, cb_p1);
        tile_regs_release();
        cp1.push_back(1);
    }
    cw1a.pop_front(20);

    // HIDDEN IN zl_wait: hmr[0..3] = hm[0..3] * rb (cb_rb ALREADY ready from early rq multicast!)
    CircularBuffer crb(cb_rb), chmr(cb_hmr);
    crb.wait_front(1);
    {
        chmr.reserve_back(4);
        reconfig_data_format(cb_rb, cb_hm);
        mul_tiles_init(cb_hm, cb_rb);
        pack_reconfig_data_format(cb_hmr);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; j++) mul_tiles(cb_hm, cb_rb, j, 0, j);
        tile_regs_commit(); tile_regs_wait();
        for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_hmr);
        tile_regs_release();
        chmr.push_back(4);
    }
    chm.pop_front(4); crb.pop_front(1);

    // Phase 2a: Pipelined mm2! Start k=0..3 on zl[0..3] as soon as SEM_ZLA arrives, then wait zl[4..7] for k=4..7 + sigmoid!
    CircularBuffer cz(cb_zl), cw2a(cb_w2a), cw2b(cb_w2b), cg(cb_g);
    cw2a.wait_front(16); cw2b.wait_front(16);
    cz.wait_front(4);  // zl[0..3] from SR_A[0]
    {
        cg.reserve_back(4);
        reconfig_data_format(cb_w2a, cb_zl);
        matmul_init(cb_zl, cb_w2a, 0);
        pack_reconfig_data_format(cb_g);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 2; j++)
            for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_zl, cb_w2a, k, j * 8 + k, j);
        for (uint32_t j = 0; j < 2; j++)
            for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_zl, cb_w2b, k, j * 8 + k, 2 + j);
        cz.wait_front(9);  // zl[4..7] from SR_B[0]
        for (uint32_t j = 0; j < 2; j++)
            for (uint32_t k = 4; k < 8; k++) matmul_tiles(cb_zl, cb_w2a, k, j * 8 + k, j);
        for (uint32_t j = 0; j < 2; j++)
            for (uint32_t k = 4; k < 8; k++) matmul_tiles(cb_zl, cb_w2b, k, j * 8 + k, 2 + j);
        sigmoid_tile_init();
        for (uint32_t j = 0; j < 4; j++) sigmoid_rows07_tile(j);
        tile_regs_commit(); tile_regs_wait();
        for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_g);
        tile_regs_release();
        cg.push_back(4);
    }
    cz.pop_front(9); cw2a.pop_front(16); cw2b.pop_front(16);

    // Phase 2b: ONLY 1 pass! p2[0..3] = g[0..3] * hmr[0..3] (hmr ALREADY computed!)
    CircularBuffer cp2(cb_p2);
    cg.wait_front(4); chmr.wait_front(4);
    {
        cp2.reserve_back(4);
        reconfig_data_format(cb_hmr, cb_g);
        mul_tiles_init(cb_g, cb_hmr);
        pack_reconfig_data_format(cb_p2);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; j++) mul_tiles(cb_g, cb_hmr, j, j, j);
        tile_regs_commit(); tile_regs_wait();
        for (uint32_t j = 0; j < 4; j++) pack_tile(j, cb_p2);
        tile_regs_release();
        cp2.push_back(4);
    }
    cg.pop_front(4); chmr.pop_front(4);

    // Phase 2c: Combiners (m < 16)
    if (m < 16) {
        CircularBuffer crp(cb_rp), cm(cb_mix);
        cp2.wait_front(4); crp.wait_front(12);
        {
            cm.reserve_back(4);
            reconfig_data_format(cb_rp, cb_p2);
            add_tiles_init(cb_p2, cb_rp, true);
            pack_reconfig_data_format(cb_mix);
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; i++) add_tiles(cb_p2, cb_rp, i, i, i);
            for (uint32_t i = 0; i < 4; i++) add_tiles(cb_rp, cb_rp, 4 + i, 8 + i, i);
            tile_regs_commit(); tile_regs_wait();
            for (uint32_t i = 0; i < 4; i++) pack_tile(i, cb_mix);
            tile_regs_release();
            cm.push_back(4);
        }
        cp2.pop_front(4); crp.pop_front(12);
    }
}
