// SPDX-License-Identifier: Apache-2.0
// bsfp4 K1a: the q side of a prefill visit, data movement. y [1, 1, M, YT * 32] bf16 (the q | r | gate | sink
// projection) -> qh [1, NH, M, HD] bf16 (the SDPA layout) with q = l2clip(y_q * qscale) per (row, head).
// Jobs (r, h): row tile r, head h; consecutive per core. Reader: J (ones, bf16) and ONE (fp32 ones) once; per job the
// CT = HD / 32 tiles y (r, h CT + c) and the scale tiles S (0, h CT + c) (S = qscale in every row, fp32).
// Writer: the CT output tiles qh (h MT + r) CT + c. Compile args: role, MT, CT, YT, accessors y, S, J, ONE, qh.
// Runtime args: nj, j0, y, S, J, ONE, qh.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_y = 0, cb_s = 1, cb_j = 2, cb_one = 3, cb_o = 16;

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t MT = get_compile_time_arg_val(1);
    constexpr uint32_t CT = get_compile_time_arg_val(2);
    constexpr uint32_t YT = get_compile_time_arg_val(3);
    constexpr auto y_a = TensorAccessorArgs<4>();
    constexpr auto s_a = TensorAccessorArgs<y_a.next_compile_time_args_offset()>();
    constexpr auto j_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto n_a = TensorAccessorArgs<j_a.next_compile_time_args_offset()>();
    constexpr auto q_a = TensorAccessorArgs<n_a.next_compile_time_args_offset()>();
#ifdef K1_TAU
    constexpr auto t_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();   // tau rows [1, 1, M, 32] fp32
#endif
    const uint32_t nj = get_arg_val<uint32_t>(0), j0 = get_arg_val<uint32_t>(1);
    if (ROLE == 0) {
        const auto y = TensorAccessor(y_a, get_arg_val<uint32_t>(2), 2048);
        const auto S = TensorAccessor(s_a, get_arg_val<uint32_t>(3), 4096);
        const auto J = TensorAccessor(j_a, get_arg_val<uint32_t>(4), 2048);
        const auto ONE = TensorAccessor(n_a, get_arg_val<uint32_t>(5), 4096);
        CircularBuffer cy(cb_y), cs(cb_s), cj(cb_j), cn(cb_one);
        cj.reserve_back(1);
        noc_async_read(J.get_noc_addr(0, 0), cj.get_write_ptr(), 2048);
        cn.reserve_back(1);
        noc_async_read(ONE.get_noc_addr(0, 0), cn.get_write_ptr(), 4096);
        noc_async_read_barrier();
        cj.push_back(1);
        cn.push_back(1);
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t g = j0 + q, rt = g % MT, hh = g / MT;   // head-major job order
            cy.reserve_back(CT);
            cs.reserve_back(CT);
            uint32_t ay = cy.get_write_ptr(), as = cs.get_write_ptr();
            for (uint32_t c = 0; c < CT; c++, ay += 2048, as += 4096) {
                noc_async_read(y.get_noc_addr(rt * YT + hh * CT + c, 0), ay, 2048);
                noc_async_read(S.get_noc_addr(hh * CT + c, 0), as, 4096);
            }
#ifdef K1_TAU
            {
                const auto T = TensorAccessor(t_a, get_arg_val<uint32_t>(7), 4096);
                CircularBuffer ctau(4);
                ctau.reserve_back(1);
                noc_async_read(T.get_noc_addr(rt, 0), ctau.get_write_ptr(), 4096);
                noc_async_read_barrier();
                ctau.push_back(1);
            }
#endif
            noc_async_read_barrier();
            cy.push_back(CT);
            cs.push_back(CT);
        }
    } else {
        const auto qh = TensorAccessor(q_a, get_arg_val<uint32_t>(6), 2048);
        CircularBuffer co(cb_o);
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t g = j0 + q, rt = g % MT, hh = g / MT;
            for (uint32_t c = 0; c < CT; c++) {
                co.wait_front(1);
                noc_async_write(co.get_read_ptr(), qh.get_noc_addr((hh * MT + rt) * CT + c, 0), 2048);
                noc_async_write_barrier();
                co.pop_front(1);
            }
        }
    }
}
