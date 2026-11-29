// SPDX-License-Identifier: Apache-2.0
// ink2 dsk2 compute: K-outer over the slab's chunks (cb 1 / cb 2 alternating), for each chunk and each subblock of SB
// columns the RK-row matmul in DEST, packed into the fp32 partial tiles (cb 5) with packer L1 accumulation from the
// second chunk on. Then, on owner cores, out = ones_row (cb 3) @ packed rows (cb 4: row r = core r's partial row 0),
// bf16 to cb 16.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

#ifndef DSK_M
#define DSK_M 1
#endif

void kernel_main() {
    constexpr uint32_t KS = get_compile_time_arg_val(0);
    constexpr uint32_t NTB = get_compile_time_arg_val(1);
    constexpr uint32_t RK = get_compile_time_arg_val(2);
    constexpr uint32_t SB = get_compile_time_arg_val(3);
    constexpr uint32_t C = get_compile_time_arg_val(4);
    constexpr uint32_t NOWN = get_compile_time_arg_val(5);
    const uint32_t me = get_arg_val<uint32_t>(0);
    constexpr uint32_t NCH = KS / RK, CHT = RK * NTB;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 5);
    matmul_init(0, 1, 0);
    CircularBuffer cx(0), cp(5);
    cx.wait_front(KS);
    cp.reserve_back(NTB);
    for (uint32_t ch = 0; ch < NCH; ch++) {
#ifdef DSK_ONECB
        constexpr uint32_t cb = 1;   // dsr: rows arrive from the reader core in one CB
#elif defined(DSK_HALVES)
        const uint32_t cb = (ch < NCH / 2) ? 1 : 2;
#else
        const uint32_t cb = (ch & 1) ? 2 : 1;
#endif
        CircularBuffer cw(cb);
        cw.wait_front(CHT);
        pack_reconfig_l1_acc(ch == 0 ? 0 : 1);
        for (uint32_t s0 = 0; s0 < NTB; s0 += SB) {
            const uint32_t w = (NTB - s0) < SB ? (NTB - s0) : SB;
            tile_regs_acquire();
            for (uint32_t r = 0; r < RK; r++) {
                for (uint32_t j = 0; j < w; j++) {
#ifndef DSN_NOMM
                    matmul_tiles(0, cb, ch * RK + r, r * NTB + s0 + j, j);
#endif
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < w; j++) {
                pack_tile<true>(j, 5, s0 + j);
            }
            tile_regs_release();
        }
        cw.pop_front(CHT);
    }
    pack_reconfig_l1_acc(0);
    cp.push_back(NTB);
    cx.pop_front(KS);
    if (me >= NTB) {
        return;
    }
    // owner: sum of the C partial rows of each owned tile
    CircularBuffer cn(3), cpk(4), co(16);
    cn.wait_front(DSK_M);
    cpk.wait_front(NOWN * DSK_M);
    reconfig_data_format<SrcOrder::Reverse>(3, 4);
    pack_reconfig_data_format(16);
    matmul_init(3, 4, 0);
    uint32_t o = 0;
    for (uint32_t nl = me; nl < NTB; nl += C, o++) {
        co.reserve_back(1);
        tile_regs_acquire();
        for (uint32_t mm = 0; mm < DSK_M; mm++) matmul_tiles(3, 4, mm, o * DSK_M + mm, 0);   // ones_mm @ packed_mm -> row mm
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        co.push_back(1);
    }
}
