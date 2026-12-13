// SPDX-License-Identifier: Apache-2.0
// bsfp4 ARES-PF program B (the weighted sum): jobs (rt, j) = (32-row tile, H column tile), consecutive per core.
// Reader: when rt changes, the NS * NK diagonal weight tiles D[rt, :] (fp32), then per job the NS tiles R_s[rt, j].
// Writer: per job and k, out_k[rt, j] (fp32). Compile args: role, KT, NS, NK, accessors R (shared), D, out (shared).
// Runtime args: nj, j0 (first global job = rt * KT + j), D, out_0 .. out_{NK-1}, R_0 .. R_{NS-1}.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_d = 0, cb_r = 1, cb_o = 16;

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NS = get_compile_time_arg_val(2);
    constexpr uint32_t NK = get_compile_time_arg_val(3);
    constexpr auto r_a = TensorAccessorArgs<4>();
    constexpr auto d_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    const uint32_t nj = get_arg_val<uint32_t>(0), j0 = get_arg_val<uint32_t>(1);
    if (nj == 0) return;
    if (ROLE == 0) {
        const auto dm = TensorAccessor(d_a, get_arg_val<uint32_t>(2), 4096);
        CircularBuffer cd(cb_d), cr(cb_r);
        uint32_t cur = 0xFFFFFFFF;
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t g = j0 + q, rt = g / KT, j = g % KT;
            if (rt != cur) {
                cd.reserve_back(2 * NS * NK);   // the compute pops the previous rt's tiles first
                uint32_t a = cd.get_write_ptr();
                for (uint32_t c = 0; c < 2 * NS * NK; c++, a += 4096) noc_async_read(dm.get_noc_addr(rt * 2 * NS * NK + c, 0), a, 4096);
                noc_async_read_barrier();
                cd.push_back(2 * NS * NK);
                cur = rt;
            }
            cr.reserve_back(NS);
            uint32_t a = cr.get_write_ptr();
            for (uint32_t s = 0; s < NS; s++, a += 2048) {
                const auto rs = TensorAccessor(r_a, get_arg_val<uint32_t>(3 + NK + s), 2048);
                noc_async_read(rs.get_noc_addr(rt * KT + j, 0), a, 2048);
            }
            noc_async_read_barrier();
            cr.push_back(NS);
        }
    } else {
        CircularBuffer co(cb_o);
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t g = j0 + q;
            for (uint32_t k = 0; k < NK; k++) {
                const auto ok = TensorAccessor(o_a, get_arg_val<uint32_t>(3 + k), 4096);
                co.wait_front(1);
                noc_async_write(co.get_read_ptr(), ok.get_noc_addr(g, 0), 4096);
                noc_async_write_barrier();
                co.pop_front(1);
            }
        }
    }
}
