// SPDX-License-Identifier: Apache-2.0
// bsfp4 BsDec data movement: decode the bsfp4 codes of selected experts into a BF8 [1, 128, K, N] expert stack (the
// layout of the BF8 prefill stacks, expert u of the selection at batch position u). Job = (u, nt): the KT weight tiles
// (kt, nt) of expert ids[u]. ROLE 0 (reader): the 16 selector tiles once, then per job the code pages (BT tiles each,
// SWAP layout: tiles hold V^T), the scale page (FP8 scale tile image + the g block). ROLE 1 (writer): the job's KT BF8
// output tiles to stack pages (u * KT + kt) * NT + nt.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w = 0, cb_s = 1, cb_g = 3, cb_ids = 6, cb_sel = 7, cb_out = 16;

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t BT = get_compile_time_arg_val(3);
    constexpr uint32_t SPG = get_compile_time_arg_val(4);
    constexpr uint32_t GOFF = get_compile_time_arg_val(5);
    constexpr uint32_t NSO = (KT + 15) / 16;
    constexpr uint32_t NB = KT / BT;
    constexpr auto c_a = TensorAccessorArgs<6>();
    constexpr auto s_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto l_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const uint32_t j0 = get_arg_val<uint32_t>(5), nj = get_arg_val<uint32_t>(6);
    if (nj == 0) return;
    if constexpr (ROLE == 0) {
        const auto cc = TensorAccessor(c_a, get_arg_val<uint32_t>(0), BT * 512);
        const auto ss = TensorAccessor(s_a, get_arg_val<uint32_t>(1), SPG);
        const auto ii = TensorAccessor(i_a, get_arg_val<uint32_t>(2), 256);
        const auto sl = TensorAccessor(l_a, get_arg_val<uint32_t>(3), 2048);
        const auto gt = TensorAccessor(g_a, get_arg_val<uint32_t>(7), 256);
        CircularBuffer ci(cb_ids), cl(cb_sel), cw(cb_w), cs(cb_s), cg(cb_g);
        ci.reserve_back(1);
        noc_async_read(ii.get_noc_addr(0), ci.get_write_ptr(), 256);
        cl.reserve_back(16);
        for (uint32_t t = 0; t < 16; t++) noc_async_read(sl.get_noc_addr(t), cl.get_write_ptr() + t * 2048, 2048);
        noc_async_read_barrier();
        cl.push_back(16);
        volatile tt_l1_ptr uint16_t* id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ci.get_write_ptr());
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t job = j0 + q, u = job / NT, nt = job % NT, e = id[u];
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
            noc_async_read(gt.get_noc_addr(e), cg.get_write_ptr(), 256);   // fp32 g x 64 (rows 0-3 of face 0)
            for (uint32_t z = GOFF; z < NSO * 1024; z += 512) {   // never-written scale entries: 0, not stale L1 (0 * NaN)
                noc_async_read(zeros, sp + z, NSO * 1024 - z < 512 ? NSO * 1024 - z : 512);
            }
            noc_async_read_barrier();
            cs.push_back(NSO);
            cg.push_back(1);
        }
    } else {
        const auto oo = TensorAccessor(o_a, get_arg_val<uint32_t>(4), 1088);
        CircularBuffer co(cb_out);
        for (uint32_t q = 0; q < nj; q++) {
            const uint32_t job = j0 + q, u = job / NT, nt = job % NT;
            for (uint32_t kt = 0; kt < KT; kt++) {
                co.wait_front(1);
                noc_async_write(co.get_read_ptr(), oo.get_noc_addr((u * KT + kt) * NT + nt), 1088);
                noc_async_writes_flushed();
                co.pop_front(1);
            }
        }
        noc_async_write_barrier();
    }
}
