// SPDX-License-Identifier: Apache-2.0
// bsfp4 RMSK: y [1, 1, M, H] bf16 = bf16(x * rsqrt(mean(x^2) + eps) [* w]) per row, x [1, 1, M, H] (bf16 or fp32 TILE).
// Jobs = row tiles, consecutive per core. Reader: J (ones, bf16) once; per row tile the KT tiles of x twice (pass 1:
// sum of squares, pass 2: scaling), with W the weight tiles (0, c) of WR (w in every row, fp32) in pass 2.
// Writer: the KT output tiles. Compile args: role, KT, XB (x page bytes), HAS_W, accessors x, WR, J, y.
// Runtime args: nr, r0, x, WR, J, y.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_j = 2, cb_o = 16;

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t XB = get_compile_time_arg_val(2);
    constexpr uint32_t HAS_W = get_compile_time_arg_val(3);
    constexpr auto x_a = TensorAccessorArgs<4>();
    constexpr auto w_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto j_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto y_a = TensorAccessorArgs<j_a.next_compile_time_args_offset()>();
    const uint32_t nr = get_arg_val<uint32_t>(0), r0 = get_arg_val<uint32_t>(1);
    if (ROLE == 0) {
        const auto x = TensorAccessor(x_a, get_arg_val<uint32_t>(2), XB);
        const auto wr = TensorAccessor(w_a, get_arg_val<uint32_t>(3), 4096);
        const auto J = TensorAccessor(j_a, get_arg_val<uint32_t>(4), 2048);
        CircularBuffer cx(cb_x), cw(cb_w), cj(cb_j);
        cj.reserve_back(1);
        noc_async_read(J.get_noc_addr(0, 0), cj.get_write_ptr(), 2048);
        noc_async_read_barrier();
        cj.push_back(1);
        for (uint32_t t = 0; t < nr; t++) {
            const uint32_t r = r0 + t;
            for (uint32_t pass = 0; pass < 2; pass++) {
                for (uint32_t c = 0; c < KT; c += 2) {
                    cx.reserve_back(2);
                    noc_async_read(x.get_noc_addr(r * KT + c, 0), cx.get_write_ptr(), XB);
                    noc_async_read(x.get_noc_addr(r * KT + c + 1, 0), cx.get_write_ptr() + XB, XB);
                    if (HAS_W && pass == 1) {
                        cw.reserve_back(2);
                        noc_async_read(wr.get_noc_addr(c, 0), cw.get_write_ptr(), 4096);
                        noc_async_read(wr.get_noc_addr(c + 1, 0), cw.get_write_ptr() + 4096, 4096);
                    }
                    noc_async_read_barrier();
                    cx.push_back(2);
                    if (HAS_W && pass == 1) cw.push_back(2);
                }
            }
        }
    } else {
        const auto y = TensorAccessor(y_a, get_arg_val<uint32_t>(5), 2048);
        CircularBuffer co(cb_o);
        for (uint32_t t = 0; t < nr; t++) {
            const uint32_t r = r0 + t;
            for (uint32_t c = 0; c < KT; c++) {
                co.wait_front(1);
                noc_async_write(co.get_read_ptr(), y.get_noc_addr(r * KT + c, 0), 2048);
                noc_async_write_barrier();
                co.pop_front(1);
            }
        }
    }
}
