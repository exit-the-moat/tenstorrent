// SPDX-License-Identifier: Apache-2.0
// gqb_m8_dm.cpp: 110-core dense M<=8 bsfp4 GEMM data movement (Q4_DF2_GQB_M8=1, ZERO extra DRAM — reuses GqbLin BsW!).
//   - ROLE 0 (NCRISC): reads scales (NSO pages) + g (128B) + codes (NB blocks, D in flight) for nj N-tiles.
//   - ROLE 1 (BRISC):  Core-0 reads sel_bf4 (16x576B) + x (KT x TBYTES) and linked-multicasts BOTH to all 110 cores!
//                      Then writes nj output tiles (TBYTES = 768B for M=8) to L1 interleaved out [1,1,M,N].
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_sel = 8, cb_out = 16;
constexpr uint32_t SEM_ARR = 0, SEM_REL = 1;
constexpr uint32_t SEL_PAGE = 576;

void kernel_main() {
    constexpr uint32_t ROLE   = get_compile_time_arg_val(0);
    constexpr uint32_t M      = get_compile_time_arg_val(1);
    constexpr uint32_t D      = get_compile_time_arg_val(2);
    constexpr uint32_t RB     = get_compile_time_arg_val(3);
    constexpr uint32_t BT     = get_compile_time_arg_val(4);
    constexpr uint32_t NC     = get_compile_time_arg_val(5);
    constexpr uint32_t KT     = get_compile_time_arg_val(6);
    constexpr uint32_t NT_ACT = get_compile_time_arg_val(7);
    constexpr uint32_t SPG    = get_compile_time_arg_val(8);
    constexpr uint32_t GOFF   = get_compile_time_arg_val(9);

    constexpr uint32_t NSO    = KT / 16;
    constexpr uint32_t NB     = KT / BT;
    constexpr uint32_t RBYTES = ((M * 32 + 63) / 64) * 64;
    constexpr uint32_t TBYTES = 512 + RBYTES;  // 768 B for M=8 (face0+face1 rows 0..7)

    constexpr auto c_a  = TensorAccessorArgs<10>();
    constexpr auto s_a  = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto sl_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto x_a  = TensorAccessorArgs<sl_a.next_compile_time_args_offset()>();
    constexpr auto o_a  = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();

    const uint32_t me   = get_arg_val<uint32_t>(0);
    const uint32_t base = NT_ACT / NC;
    const uint32_t rem  = NT_ACT % NC;
    const uint32_t jb   = me * base + (me < rem ? me : rem);
    const uint32_t nj   = base + (me < rem ? 1 : 0);

    if constexpr (ROLE == 0) {
        if (nj == 0) return;
        const auto cc = TensorAccessor(c_a, get_common_arg_val<uint32_t>(0), BT * 512);
        const auto ss = TensorAccessor(s_a, get_common_arg_val<uint32_t>(1), SPG);
        CircularBuffer cw(cb_w), cs(cb_s), cg(cb_g);
        const uint32_t w0 = cw.get_write_ptr();
        constexpr uint32_t SA_TRID = D + 1;

        auto issue_sa = [&](uint32_t nt) {
            const uint64_t sa = ss.get_noc_addr(nt);
            cs.reserve_back(NSO);
            cg.reserve_back(1);
            noc_async_read_set_trid(SA_TRID);
            noc_async_read(sa, cs.get_write_ptr(), NSO * 1024);
            noc_async_read(sa + GOFF, cg.get_write_ptr(), 128);
        };

        uint32_t issued = 0, pd = 0;
        issue_sa(jb);
        bool sa_pending = true;

        for (uint32_t ji = 0; ji < nj; ji++) {
            const uint32_t nt = jb + ji;
            const uint32_t page0 = nt * NB;
            for (uint32_t i = 0; i < NB; i++) {
                if (issued - pd >= D) {
                    noc_async_read_barrier_with_trid(1 + pd % D);
                    cw.push_back(BT);
                    pd++;
                }
                cw.reserve_back(BT * (issued - pd + 1));
                noc_async_read_set_trid(1 + issued % D);
                noc_async_read(cc.get_noc_addr(page0 + i), w0 + (issued % RB) * BT * 512, BT * 512);
                issued++;
                if (i == 0 && sa_pending) {
                    noc_async_read_barrier_with_trid(SA_TRID);
                    cg.push_back(1);
                    cs.push_back(NSO);
                    sa_pending = false;
                    if (ji + 1 < nj) {
                        issue_sa(jb + ji + 1);
                        sa_pending = true;
                    }
                }
            }
        }
        if (sa_pending) {
            noc_async_read_barrier_with_trid(SA_TRID);
            cg.push_back(1);
            cs.push_back(NSO);
        }
        for (; pd < issued; pd++) {
            noc_async_read_barrier_with_trid(1 + pd % D);
            cw.push_back(BT);
        }
        noc_async_read_set_trid(0);
    } else {
        const auto sl = TensorAccessor(sl_a, get_common_arg_val<uint32_t>(2), SEL_PAGE);
        const auto xx = TensorAccessor(x_a,  get_common_arg_val<uint32_t>(3), 2048);
        const auto oo = TensorAccessor(o_a,  get_common_arg_val<uint32_t>(4), 2048);
        const uint32_t cx  = get_common_arg_val<uint32_t>(5), cy  = get_common_arg_val<uint32_t>(6);
        const uint32_t xlo = get_common_arg_val<uint32_t>(7), ylo = get_common_arg_val<uint32_t>(8);
        const uint32_t xhi = get_common_arg_val<uint32_t>(9), yhi = get_common_arg_val<uint32_t>(10);

        CircularBuffer csl(cb_sel), ca(cb_a), co(cb_out);
        csl.reserve_back(16);
        ca.reserve_back(KT);
        const uint32_t sdst = csl.get_write_ptr();
        const uint32_t xdst = ca.get_write_ptr();

        // Core-0 reads sel_bf4 (9KB) + x (48KB) and linked-multicasts BOTH to all 110 cores!
        if (me == 0) {
            for (uint32_t t = 0; t < 16; t++) {
                noc_async_read(sl.get_noc_addr(t), sdst + t * SEL_PAGE, SEL_PAGE);
            }
            for (uint32_t t = 0; t < KT; t++) {
                noc_async_read(xx.get_noc_addr(t), xdst + t * 2048, TBYTES);
            }
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ARR));
            noc_semaphore_wait(arr, NC - 1);
            noc_semaphore_set(arr, 0);

            const uint64_t msel = (noc_index == 0)
                ? get_noc_multicast_addr(xlo, ylo, xhi, yhi, sdst)
                : get_noc_multicast_addr(xhi, yhi, xlo, ylo, sdst);
            for (uint32_t c = 0; c < 16; c += 4) {
                noc_async_write_multicast(sdst + c * SEL_PAGE, msel + c * SEL_PAGE, 4 * SEL_PAGE, NC - 1, true /* linked */);
            }

            const uint64_t mx = (noc_index == 0)
                ? get_noc_multicast_addr(xlo, ylo, xhi, yhi, xdst)
                : get_noc_multicast_addr(xhi, yhi, xlo, ylo, xdst);
            for (uint32_t t = 0; t < KT; t++) {
                noc_async_write_multicast(xdst + t * 2048, mx + t * 2048, TBYTES, NC - 1, true /* linked */);
            }
            volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REL));
            noc_semaphore_set(rel, 1);
            const uint64_t mrel = (noc_index == 0)
                ? get_noc_multicast_addr(xlo, ylo, xhi, yhi, get_semaphore(SEM_REL))
                : get_noc_multicast_addr(xhi, yhi, xlo, ylo, get_semaphore(SEM_REL));
            noc_semaphore_set_multicast_loopback_src(get_semaphore(SEM_REL), mrel, NC, false /* unlink */);
            noc_async_write_barrier();
        } else {
            noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(SEM_ARR)), 1);
            noc_async_atomic_barrier();
        }
        volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_REL));
        noc_semaphore_wait(rel, 1);
        noc_semaphore_set(rel, 0);
        if (nj > 0) {
            csl.push_back(16);
            ca.push_back(KT);
        }

        // Write nj output tiles (rows 0..7 = 768 B) to L1 interleaved out!
        for (uint32_t ji = 0; ji < nj; ji++) {
            co.wait_front(1);
            noc_async_write(co.get_read_ptr(), oo.get_noc_addr(jb + ji), TBYTES);
            co.pop_front(1);
        }
        noc_async_write_barrier();
    }
}
