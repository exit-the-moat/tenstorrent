// SPDX-License-Identifier: Apache-2.0
// ink2: fused attention-residual read over NC cores, reader of core k (chunks c0 .. c0+PER of the hidden row):
// Q tiles (the k pre-scaled queries, rows 0..k-1, whole tiles), S tiles built in L1 (row i of tile t = row 0 of source
// i tile c0+t: 64-byte aligned reads into staging, then 32-byte copies), the softmax mask tiles and an all-ones tile.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_q = 0, cb_s = 1, cb_stage = 2, cb_m = 3, cb_r = 4, cb_one = 5;

void kernel_main() {
    constexpr uint32_t PER = get_compile_time_arg_val(0);
    constexpr uint32_t NSRC = get_compile_time_arg_val(1);
    constexpr auto q_a = TensorAccessorArgs<2>();
    constexpr auto s_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto m_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto r_a = TensorAccessorArgs<m_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    const uint32_t k = get_arg_val<uint32_t>(0);
    const uint32_t q_addr = get_arg_val<uint32_t>(1), m_addr = get_arg_val<uint32_t>(2), r_addr = get_arg_val<uint32_t>(3),
                   one_addr = get_arg_val<uint32_t>(4);
    const uint32_t c0 = k * PER;
    constexpr uint32_t tb = 2048, tf = 4096;
    const auto q = TensorAccessor(q_a, q_addr, tb);
    const auto mk = TensorAccessor(m_a, m_addr, tf);
    const auto rk = TensorAccessor(r_a, r_addr, tf);
    const auto one = TensorAccessor(o_a, one_addr, tb);
    CircularBuffer cq(cb_q), cs(cb_s), stg(cb_stage), cm(cb_m), cr(cb_r), co(cb_one);
    cq.reserve_back(PER);
    cs.reserve_back(PER);
    stg.reserve_back(1);
    cm.reserve_back(1);
    cr.reserve_back(1);
    co.reserve_back(1);
    const uint32_t s0 = cs.get_write_ptr(), st = stg.get_write_ptr(), q0 = cq.get_write_ptr();
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < PER * tb; o += 512) {
        noc_async_read(zeros, s0 + o, 512);
    }
    for (uint32_t i = 0; i < NSRC; i++) {
        const auto s = TensorAccessor(s_a, get_arg_val<uint32_t>(5 + i), tb);
        for (uint32_t t = 0; t < PER; t++) {
            const uint32_t sp = st + (i * PER + t) * 128;
            noc_async_read(s.get_noc_addr(c0 + t, 0), sp, 64);
            noc_async_read(s.get_noc_addr(c0 + t, 512), sp + 64, 64);
        }
    }
    for (uint32_t t = 0; t < PER; t++) {
        noc_async_read(q.get_noc_addr(c0 + t, 0), q0 + t * tb, tb);
    }
    noc_async_read(mk.get_noc_addr(0, 0), cm.get_write_ptr(), tf);
    noc_async_read(rk.get_noc_addr(0, 0), cr.get_write_ptr(), tf);
    noc_async_read(one.get_noc_addr(0, 0), co.get_write_ptr(), tb);
    noc_async_read_barrier();
    for (uint32_t i = 0; i < NSRC; i++) {
        for (uint32_t t = 0; t < PER; t++) {
            const uint32_t sp = st + (i * PER + t) * 128, d = s0 + t * tb + i * 32;
            noc_async_read(get_noc_addr(sp), d, 32);
            noc_async_read(get_noc_addr(sp + 64), d + 512, 32);
        }
    }
    noc_async_read_barrier();
    cq.push_back(PER);
    cs.push_back(PER);
    cm.push_back(1);
    cr.push_back(1);
    co.push_back(1);
}
