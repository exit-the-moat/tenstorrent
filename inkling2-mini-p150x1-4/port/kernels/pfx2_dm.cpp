// SPDX-License-Identifier: Apache-2.0
// bsfp4 S41 (v2, expert-major groups) prefill expert matmul straight from the bsfp4 codes (BsDec decode + ExpertMM v2 matmul in ONE program):
// job = (slot s, N tile nt) as ExpertMM: out[s, nt] = A_s @ W_e[:, nt], W_e decoded in L1 (BsDec's math, BF8 precise)
// and never written to DRAM. Reader: ids (expert of each slot), the Sel tiles, per job the slot's A tiles (new slot
// only), the KT / BT code blocks, the scale page and g of (e, nt). Writer: the output tiles (page = job).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_ids = 6, cb_sel = 7, cb_out = 16;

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
    constexpr auto c_a = TensorAccessorArgs<7>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto l_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();
    constexpr auto x_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto t_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr uint32_t GMAX = 128;      // group table entries
    constexpr uint32_t RMAX = PFX_RMAX;  // slots per group: the activation CB holds one whole group (no wrap inside it)

    const uint32_t j0 = get_arg_val<uint32_t>(7), nj = get_arg_val<uint32_t>(8);
    if (nj == 0) return;
    // group table: per group g (first slot, slot count, expert); job = g * NT + nt
    CircularBuffer ct_(ROLE == 0 ? 8 : 9);
    ct_.reserve_back(1);
    {
        const auto tt = TensorAccessor(t_a, get_arg_val<uint32_t>(9), GMAX * 12);
        noc_async_read(tt.get_noc_addr(0), ct_.get_write_ptr(), GMAX * 12);
        noc_async_read_barrier();
    }
    volatile tt_l1_ptr uint32_t* gt_ = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ct_.get_write_ptr());
    if constexpr (ROLE == 0) {
        const auto cc = TensorAccessor(c_a, get_arg_val<uint32_t>(0), BT * 512);
        const auto ss = TensorAccessor(s_a, get_arg_val<uint32_t>(1), SPG);
        const auto ii = TensorAccessor(i_a, get_arg_val<uint32_t>(2), 2 * NS);
        const auto sl = TensorAccessor(l_a, get_arg_val<uint32_t>(3), 2048);
        const auto gt = TensorAccessor(g_a, get_arg_val<uint32_t>(4), 256);
        const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(5), 2048);
        CircularBuffer ci(cb_ids), cl(cb_sel), cw(cb_w), cs(cb_s), cg(cb_g), ca(cb_a);
        ci.reserve_back(1);
        noc_async_read(ii.get_noc_addr(0), ci.get_write_ptr(), 2 * NS);
        cl.reserve_back(16);
        for (uint32_t t = 0; t < 16; t++) noc_async_read(sl.get_noc_addr(t), cl.get_write_ptr() + t * 2048, 2048);
        noc_async_read_barrier();
        cl.push_back(16);
        volatile tt_l1_ptr uint16_t* id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ci.get_write_ptr());
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t job = j0 + q, g = job / NT, nt = job % NT;
            const uint32_t s0 = gt_[3 * g], cnt = gt_[3 * g + 1], e = gt_[3 * g + 2];
            (void)id;
            if (q == 0 || (job - 1) / NT != g) {   // the group's activation tiles (cnt slots), once per run of its jobs
                ca.reserve_back(RMAX * KT);
                for (uint32_t i = 0; i < cnt; i++)
                    for (uint32_t k = 0; k < KT; k++)
                        noc_async_read(xx.get_noc_addr((s0 + i) * KT + k), ca.get_write_ptr() + (i * KT + k) * 2048, 2048);
                noc_async_read_barrier();
                ca.push_back(RMAX * KT);
            }
            const uint32_t page0 = (e * NT + nt) * NB;
            for (uint32_t b = 0; b < NB; b++) {
                cw.reserve_back(BT);
                noc_async_read(cc.get_noc_addr(page0 + b), cw.get_write_ptr(), BT * 512);
                noc_async_read_barrier();
                cw.push_back(BT);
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
        }
    } else {
        const auto oo = TensorAccessor(o_a, get_arg_val<uint32_t>(6), 2048);
        CircularBuffer co(cb_out);
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t job = j0 + q, g = job / NT, nt = job % NT;
            const uint32_t s0 = gt_[3 * g], cnt = gt_[3 * g + 1];
            for (uint32_t i = 0; i < cnt; i++) {
                co.wait_front(1);
                noc_async_write(co.get_read_ptr(), oo.get_noc_addr((s0 + i) * NT + nt), 2048);
                noc_async_write_barrier();
                co.pop_front(1);
            }
        }
    }
}
