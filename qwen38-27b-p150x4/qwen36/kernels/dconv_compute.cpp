// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// ep5 tp4d (DF_DCONV=1): the math of one dynamic-conv application per tile (inputs from dconv_reader.cpp):
//   d0 = c0 + b0,  d1 = c1 + b1,  m0 = x * d0,  m1 = prev * d1,  out = m0 + m1
// Every step is the op ttnn runs for bf16 tensors and is packed to a bf16 page before the next one reads it: the
// same roundings as the five separate ops. ttnn.add = the FPU add_tiles. ttnn.multiply is NOT the FPU mul_tiles: for
// bf16 it runs on the SFPU (both operands copied to DST with UnpackToDestFp32, mul_binary_tile, packed to bf16);
// the first version of this kernel used mul_tiles and differed in the last bit.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_p = 1, cb_c0 = 2, cb_b0 = 3, cb_c1 = 4, cb_b1 = 5, cb_out = 16, cb_d0 = 24, cb_d1 = 25,
                   cb_m0 = 26, cb_m1 = 27;

inline void add_one(uint32_t a, uint32_t b, uint32_t o) {
    CircularBuffer out(o);
    out.reserve_back(1);
    reconfig_data_format(a, b);
    pack_reconfig_data_format(o);
    add_tiles_init(a, b);
    tile_regs_acquire();
    add_tiles(a, b, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, o);
    tile_regs_release();
    out.push_back(1);
}

inline void mul_one(uint32_t a, uint32_t b, uint32_t o) {  // as eltwise_binary_sfpu_no_bcast.cpp
    CircularBuffer out(o);
    out.reserve_back(1);
    pack_reconfig_data_format(o);
    tile_regs_acquire();
    copy_tile_to_dst_init_short_with_dt(b, a);
    copy_tile(a, 0, 0);
    copy_tile_to_dst_init_short_with_dt(a, b);
    copy_tile(b, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, o);
    tile_regs_release();
    out.push_back(1);
}

void kernel_main() {
#ifdef DC_RTN
    const uint32_t TN = get_arg_val<uint32_t>(0);  // DF_DCONV_NC: this core's tile count
#else
    constexpr uint32_t TN = get_compile_time_arg_val(0);  // tiles per core
#endif
    compute_kernel_hw_startup(cb_x, cb_p, cb_out);
    CircularBuffer x(cb_x), p(cb_p), c0(cb_c0), b0(cb_b0), c1(cb_c1), b1(cb_b1), d0(cb_d0), d1(cb_d1), m0(cb_m0),
        m1(cb_m1);
    for (uint32_t i = 0; i < TN; i++) {
        x.wait_front(1);
        p.wait_front(1);
        c0.wait_front(1);
        b0.wait_front(1);
        c1.wait_front(1);
        b1.wait_front(1);
        add_one(cb_c0, cb_b0, cb_d0);
        add_one(cb_c1, cb_b1, cb_d1);
        d0.wait_front(1);
        d1.wait_front(1);
        mul_one(cb_x, cb_d0, cb_m0);
        mul_one(cb_p, cb_d1, cb_m1);
        m0.wait_front(1);
        m1.wait_front(1);
        add_one(cb_m0, cb_m1, cb_out);
        x.pop_front(1);
        p.pop_front(1);
        c0.pop_front(1);
        b0.pop_front(1);
        c1.pop_front(1);
        b1.pop_front(1);
        d0.pop_front(1);
        d1.pop_front(1);
        m0.pop_front(1);
        m1.pop_front(1);
    }
}
