// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// long_qkv_pre_writer.cpp: Direct L1 output writer for fused Long-Ctx Q/K/V/gate/qi/ki pre-SDPA!
//   WROLE == 0 (Q, gate): writes heads [h0, h0+hs) of 8 tiles to pg0=8*b of q_dec/gpk [1, R, NH, 256] L1.
//   WROLE == 1 (K, V):    writes NKV heads of row `b` into row `b` of [1, NKV, R, 256] L1 tiles h*8 + j.
//   WROLE == 2 (QI):      writes 4 heads of row `b` directly into row h*8 + b of qi_packed [1, 1, 32, 128] L1!
//   WROLE == 3 (KI):      writes row 0 of 4 tiles directly into row `b` of ki_out [1, 1, R, 128] L1!
//
// Compile-time args: [WROLE, acc(dst)]
// Per-core runtime args: [d_addr, pg0_or_b, h0_or_nkv, hs_or_R, last_flag]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_out = 16;

constexpr uint32_t rowoff(uint32_t r, uint32_t c) {
    return (r >> 4) * 1024u + c * 512u + (r & 15u) * 32u;
}

void kernel_main() {
    constexpr uint32_t WROLE = get_compile_time_arg_val(0);
    constexpr auto d_a = TensorAccessorArgs<1>();
    const uint32_t d_addr = get_arg_val<uint32_t>(0);
    const uint32_t arg1   = get_arg_val<uint32_t>(1);
    const uint32_t arg2   = get_arg_val<uint32_t>(2);
    const uint32_t arg3   = get_arg_val<uint32_t>(3);
    const uint32_t arg4   = get_arg_val<uint32_t>(4);

    constexpr uint32_t tb = 2048u;
    constexpr uint32_t NT = (WROLE >= 2u) ? 4u : 8u;
    const auto d = TensorAccessor(d_a, d_addr, tb);
    CircularBuffer co(cb_out);
    co.wait_front(NT);
    const uint32_t rp = co.get_read_ptr();

    if constexpr (WROLE == 0u) {
        // Q / gate -> [1, R, NH, 256] L1 (pg0 = 8 * b)
        const uint32_t pg0 = arg1, h0 = arg2, hs = arg3, last = arg4;
        for (uint32_t t = 0; t < 8u; t++) {
            for (uint32_t f = 0; f < 2u; f++) {
                noc_async_write(rp + t * tb + f * 512u + h0 * 32u, d.get_noc_addr(pg0 + t, f * 512u + h0 * 32u), hs * 32u);
            }
            if (last) {
                noc_async_write(rp + t * tb + 1024u, d.get_noc_addr(pg0 + t, 1024u), 1024u);
            }
        }
    } else if constexpr (WROLE == 1u) {
        // K / V -> [1, NKV, R, 256] L1 (row `b` of tile h*8 + t)
        const uint32_t b = arg1, nkv = arg2, R = arg3;
        for (uint32_t h = 0; h < nkv; h++) {
            for (uint32_t t = 0; t < 8u; t++) {
                noc_async_write(rp + t * tb + h * 32u,          d.get_noc_addr(h * 8u + t, b * 32u),          32u);
                noc_async_write(rp + t * tb + 512u + h * 32u,   d.get_noc_addr(h * 8u + t, 512u + b * 32u),   32u);
            }
        }
        if (b == 0u && R < 16u) {
            const uint32_t rem0 = (16u - R) * 32u;
            for (uint32_t h = 0; h < nkv; h++) {
                for (uint32_t t = 0; t < 8u; t++) {
                    const uint32_t pg = h * 8u + t;
                    noc_async_write(MEM_ZEROS_BASE, d.get_noc_addr(pg, R * 32u),        rem0);
                    noc_async_write(MEM_ZEROS_BASE, d.get_noc_addr(pg, 512u + R * 32u), rem0);
                    noc_async_write(MEM_ZEROS_BASE, d.get_noc_addr(pg, 1024u),          512u);
                    noc_async_write(MEM_ZEROS_BASE, d.get_noc_addr(pg, 1536u),          512u);
                }
            }
        }
    } else if constexpr (WROLE == 2u) {
        // QI -> [1, 1, 32, 128] L1 packed (head h, row b -> row h*8 + b)
        const uint32_t b = arg1, R = arg3;
        static constexpr uint32_t f0_off[4] = {0u, 256u, 1024u, 1280u};
        static constexpr uint32_t f1_off[4] = {512u, 768u, 1536u, 1792u};
        for (uint32_t t = 0; t < 4u; t++) {
            for (uint32_t h = 0; h < 4u; h++) {
                noc_async_write(rp + t * tb + h * 32u,        d.get_noc_addr(t, f0_off[h] + b * 32u), 32u);
                noc_async_write(rp + t * tb + 512u + h * 32u, d.get_noc_addr(t, f1_off[h] + b * 32u), 32u);
            }
        }
        if (b == 0u && R < 8u) {
            const uint32_t zbytes = (8u - R) * 32u;
            for (uint32_t t = 0; t < 4u; t++) {
                for (uint32_t h = 0; h < 4u; h++) {
                    noc_async_write(MEM_ZEROS_BASE, d.get_noc_addr(t, f0_off[h] + R * 32u), zbytes);
                    noc_async_write(MEM_ZEROS_BASE, d.get_noc_addr(t, f1_off[h] + R * 32u), zbytes);
                }
            }
        }
    } else {
        // KI -> [1, 1, R, 128] L1 (row `b` of tile t=0..3)
        const uint32_t b = arg1, R = arg3;
        for (uint32_t t = 0; t < 4u; t++) {
            noc_async_write(rp + t * tb,        d.get_noc_addr(t, b * 32u),        32u);
            noc_async_write(rp + t * tb + 512u, d.get_noc_addr(t, 512u + b * 32u), 32u);
        }
        if (b == 0u && R < 16u) {
            const uint32_t rem0 = (16u - R) * 32u;
            for (uint32_t t = 0; t < 4u; t++) {
                noc_async_write(MEM_ZEROS_BASE, d.get_noc_addr(t, R * 32u),        rem0);
                noc_async_write(MEM_ZEROS_BASE, d.get_noc_addr(t, 512u + R * 32u), rem0);
                noc_async_write(MEM_ZEROS_BASE, d.get_noc_addr(t, 1024u),          512u);
                noc_async_write(MEM_ZEROS_BASE, d.get_noc_addr(t, 1536u),          512u);
            }
        }
    }

    noc_async_write_barrier();
    co.pop_front(NT);
}
