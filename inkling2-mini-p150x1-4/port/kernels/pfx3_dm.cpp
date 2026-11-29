// SPDX-License-Identifier: Apache-2.0
// bsfp4 S50 PFX v3 data movement (from pfx_dm.cpp v1, same args and jobs = (slot s, N tile nt)):
//  ROLE 0 (reader): only the code blocks of each job, D in flight (v1: one block at a time).
//  ROLE 1 (writer): ids, the Sel tiles, the slot's A tiles (new slot only, all KT reads in flight), the scale page + g
//          of each job (one job ahead of its output), and the output tiles.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_ids = 6, cb_sel = 7, cb_ids2 = 8, cb_out = 16;
#ifndef PFX3_D
#define PFX3_D 4
#endif

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t BT = get_compile_time_arg_val(3);
    constexpr uint32_t SPG = get_compile_time_arg_val(4);
    constexpr uint32_t GOFF = get_compile_time_arg_val(5);
    constexpr uint32_t NS = get_compile_time_arg_val(6);   // ids entries (compile-time slot count)
    constexpr uint32_t NSO = (KT + 15) / 16;
    constexpr uint32_t NB = KT / BT;
    constexpr uint32_t D = PFX3_D;
    constexpr auto c_a = TensorAccessorArgs<7>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto l_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();
    constexpr auto x_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    const uint32_t j0 = get_arg_val<uint32_t>(7), nj = get_arg_val<uint32_t>(8);
    if (nj == 0) return;
    const auto ii = TensorAccessor(i_a, get_arg_val<uint32_t>(2), 2 * NS);
    CircularBuffer ci(ROLE == 0 ? cb_ids : cb_ids2);
    ci.reserve_back(1);
    noc_async_read(ii.get_noc_addr(0), ci.get_write_ptr(), 2 * NS);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ci.get_write_ptr());
    if constexpr (ROLE == 0) {
        const auto cc = TensorAccessor(c_a, get_arg_val<uint32_t>(0), BT * 512);
        CircularBuffer cw(cb_w);
        const uint32_t w0 = cw.get_write_ptr();
        constexpr uint32_t RBK = get_compile_time_arg_val(o_a.next_compile_time_args_offset());   // cb_w blocks
        uint32_t b = 0;
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t job = j0 + q, s = job / NT, nt = job % NT, e = id[s];
            const uint32_t page0 = (e * NT + nt) * NB;
            for (uint32_t i = 0; i < NB + D - 1; i++) {
                if (i < NB) {
                    cw.reserve_back(BT * D);
                    noc_async_read(cc.get_noc_addr(page0 + i), w0 + ((b + i) % RBK) * BT * 512, BT * 512);
                }
                if (i >= D - 1) {
                    noc_async_read_barrier();
                    cw.push_back(BT);
                }
            }
            b += NB;
        }
    } else {
        const auto ss = TensorAccessor(s_a, get_arg_val<uint32_t>(1), SPG);
        const auto sl = TensorAccessor(l_a, get_arg_val<uint32_t>(3), 2048);
        const auto gt = TensorAccessor(g_a, get_arg_val<uint32_t>(4), 256);
        const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(5), 2048);
        const auto oo = TensorAccessor(o_a, get_arg_val<uint32_t>(6), 2048);
        CircularBuffer cl(cb_sel), cs(cb_s), cg(cb_g), ca(cb_a), co(cb_out);
        cl.reserve_back(16);
        for (uint32_t t = 0; t < 16; t++) noc_async_read(sl.get_noc_addr(t), cl.get_write_ptr() + t * 2048, 2048);
        noc_async_read_barrier();
        cl.push_back(16);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t job = j0 + q, s = job / NT, nt = job % NT, e = id[s];
            if (q == 0 || (job - 1) / NT != s) {   // the slot's activation tiles, once per run of its jobs
                ca.reserve_back(KT);
                for (uint32_t k = 0; k < KT; k++) noc_async_read(xx.get_noc_addr(s * KT + k), ca.get_write_ptr() + k * 2048, 2048);
                noc_async_read_barrier();
                ca.push_back(KT);
            }
            cs.reserve_back(NSO);
            cg.reserve_back(1);
            const uint32_t sp = cs.get_write_ptr();
            noc_async_read(ss.get_noc_addr(e * NT + nt), sp, GOFF);
            noc_async_read(gt.get_noc_addr(e), cg.get_write_ptr(), 256);
            for (uint32_t z = GOFF; z < NSO * 1024; z += 512) {
                noc_async_read(zeros, sp + z, NSO * 1024 - z < 512 ? NSO * 1024 - z : 512);
            }
            noc_async_read_barrier();
            cs.push_back(NSO);
            cg.push_back(1);
            if (q > 0) {   // the previous job's output (this job's scales are already in place)
                co.wait_front(1);
                noc_async_write(co.get_read_ptr(), oo.get_noc_addr(j0 + q - 1), 2048);
                noc_async_writes_flushed();
                co.pop_front(1);
            }
        }
        co.wait_front(1);
        noc_async_write(co.get_read_ptr(), oo.get_noc_addr(j0 + nj - 1), 2048);
        noc_async_write_barrier();
        co.pop_front(1);
    }
}
