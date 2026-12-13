// SPDX-License-Identifier: Apache-2.0
// bsfp4 ARES-PF program A (prefill attention-residual read, scores + softmax over the sources): one core per 32-row tile
// rt. Reader: the query matrix qm [H, k] (KT tiles, resident), the column selectors E_k (bf16) and the identity tile (fp32), then per
// rt and source s the KT tiles of R_s (rms-normed source rows, bf16). Writer: the diagonal weight tiles
// D[rt, 2 (s * NK + k) + {0, 1}] = hi / lo of diag(softmax_s(R_s . q_k)) (fp32) into D [1, 1, M, 2 NS NK 32].
// Compile args: role (0 reader / 1 writer), KT, NS, NK, accessors R (shared layout), qm, E, I, D.
// Runtime args: nrt, rt0, qm, E, I, D, R_0 .. R_{NS-1}.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_r = 0, cb_q = 1, cb_e = 2, cb_i = 3, cb_d = 16;

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NS = get_compile_time_arg_val(2);
    constexpr uint32_t NK = get_compile_time_arg_val(3);
    constexpr auto r_a = TensorAccessorArgs<4>();
    constexpr auto q_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    constexpr auto e_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<e_a.next_compile_time_args_offset()>();
    constexpr auto d_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
    const uint32_t nrt = get_arg_val<uint32_t>(0), rt0 = get_arg_val<uint32_t>(1);
    if (ROLE == 0) {
        const auto qm = TensorAccessor(q_a, get_arg_val<uint32_t>(2), 2048);
        const auto em = TensorAccessor(e_a, get_arg_val<uint32_t>(3), 2048);
        const auto im = TensorAccessor(i_a, get_arg_val<uint32_t>(4), 4096);
        CircularBuffer cq(cb_q), ce(cb_e), ci(cb_i), cr(cb_r);
        cq.reserve_back(KT);
        uint32_t a = cq.get_write_ptr();
        for (uint32_t j = 0; j < KT; j++, a += 2048) noc_async_read(qm.get_noc_addr(j, 0), a, 2048);
        ce.reserve_back(NK);
        a = ce.get_write_ptr();
        for (uint32_t k = 0; k < NK; k++, a += 2048) noc_async_read(em.get_noc_addr(k, 0), a, 2048);
        ci.reserve_back(1);
        noc_async_read(im.get_noc_addr(0, 0), ci.get_write_ptr(), 4096);
        noc_async_read_barrier();
        cq.push_back(KT);
        ce.push_back(NK);
        ci.push_back(1);
        if (nrt == 0) return;
        for (uint32_t t = 0; t < nrt; t++) {
            const uint32_t rt = rt0 + t;
            for (uint32_t s = 0; s < NS; s++) {
                const auto rs = TensorAccessor(r_a, get_arg_val<uint32_t>(6 + s), 2048);
                for (uint32_t j = 0; j < KT; j += 2) {   // two tiles per push
                    cr.reserve_back(2);
                    noc_async_read(rs.get_noc_addr(rt * KT + j, 0), cr.get_write_ptr(), 2048);
                    noc_async_read(rs.get_noc_addr(rt * KT + j + 1, 0), cr.get_write_ptr() + 2048, 2048);
                    noc_async_read_barrier();
                    cr.push_back(2);
                }
            }
        }
    } else {
        const auto dm = TensorAccessor(d_a, get_arg_val<uint32_t>(5), 4096);
        CircularBuffer cd(cb_d);
        for (uint32_t t = 0; t < nrt; t++) {
            const uint32_t rt = rt0 + t;
            for (uint32_t c = 0; c < 2 * NS * NK; c++) {
                cd.wait_front(1);
                noc_async_write(cd.get_read_ptr(), dm.get_noc_addr(rt * 2 * NS * NK + c, 0), 4096);
                noc_async_write_barrier();
                cd.pop_front(1);
            }
        }
    }
}
