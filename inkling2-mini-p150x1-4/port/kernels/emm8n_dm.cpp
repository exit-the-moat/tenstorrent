// SPDX-License-Identifier: Apache-2.0
// ink2-small: BF8 expert matmul (the MXFP8 layers) on N-major expert weights: w [1, E, NT*KT*32, 32] BF8 TILE with the
// KT tiles of output tile (e, nt) at pages (e*NT + nt)*KT .. +KT-1 (the same tiles as [E, H, N]). Job = slot*NT + nt,
// a core runs jobs j0 .. j0+nj-1. ROLE 0 (reader): the activation tiles (shared: once; else per slot), then the first
// KT/2 weight tiles of each job; ROLE 1 (writer): the second KT/2, then each output tile. Each RISC streams a run of
// consecutive pages per job (all 8 banks per NOC).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_w2 = 2, cb_ids = 3, cb_ids2 = 4, cb_out = 16;

#ifndef EMM8N_AF
#define EMM8N_AF 56
#endif
void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t BK = get_compile_time_arg_val(3);
    constexpr uint32_t TB = get_compile_time_arg_val(4);
    constexpr uint32_t SHARED = get_compile_time_arg_val(5);
    constexpr uint32_t NSLOT = get_compile_time_arg_val(6);
    constexpr auto a_a = TensorAccessorArgs<7>();
    constexpr auto w_a = TensorAccessorArgs<a_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
    const uint32_t j0 = get_arg_val<uint32_t>(4), nj = get_arg_val<uint32_t>(5);
    if (nj == 0) return;
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(1), TB);
    const auto idt = TensorAccessor(i_a, get_arg_val<uint32_t>(2), 2 * NSLOT);
    CircularBuffer ci(ROLE == 0 ? cb_ids : cb_ids2);
    ci.reserve_back(1);
    noc_async_read(idt.get_noc_addr(0, 0), ci.get_write_ptr(), 2 * NSLOT);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ci.get_write_ptr());
    constexpr uint32_t HALF = KT / 2;
    const auto aa = TensorAccessor(a_a, get_arg_val<uint32_t>(0), 2048);
    CircularBuffer cx(cb_x), cw(ROLE == 0 ? cb_w : cb_w2);
    const uint32_t k0 = ROLE == 0 ? 0 : HALF;
    uint32_t cur = 0xFFFFFFFFu;
#ifdef EMM8N_OWN
    const uint32_t na = (((nj * EMM8N_AF + 50) / 100) > (nj + 1) / 2 ? ((nj * EMM8N_AF + 50) / 100) : (nj + 1) / 2);
    {
        CircularBuffer cxo(ROLE == 0 ? cb_x : 5);
        const uint32_t qa = ROLE == 0 ? 0 : na, qb = ROLE == 0 ? na : nj;
        for (uint32_t q = qa; q < qb; q++) {
            const uint32_t job = j0 + q, slot = job / NT, nt = job % NT;
            if (SHARED ? (ROLE == 0 && q == 0) : slot != cur) {   // shared: the reader loads cb 0 once (used by A and B)
                cxo.reserve_back(KT);
                const uint32_t pa = SHARED ? 0 : slot * KT;
                for (uint32_t k = 0; k < KT; k++) {
                    const uint64_t src = aa.get_noc_addr(pa + k);
                    noc_async_read(src, cxo.get_write_ptr() + k * 2048, 32);
                    noc_async_read(src + 512, cxo.get_write_ptr() + k * 2048 + 512, 32);
                }
                noc_async_read_barrier();
                cxo.push_back(KT);
                cur = slot;
            }
            const uint32_t page0 = (id[slot] * NT + nt) * KT;
            for (uint32_t b = 0; b < KT; b += BK) {
                cw.reserve_back(BK);
                const uint32_t p = cw.get_write_ptr();
                for (uint32_t i = 0; i < BK; i++) noc_async_read(ww.get_noc_addr(page0 + b + i), p + i * TB, TB);
                noc_async_read_barrier();
                cw.push_back(BK);
            }
        }
        (void)k0;
    }
    if (false)
#endif
    for (uint32_t q = 0; q < nj; q++) {
        const uint32_t job = j0 + q, slot = job / NT, nt = job % NT;
        if constexpr (ROLE == 0) {
            if (SHARED ? q == 0 : slot != cur) {   // activation tiles
                cx.reserve_back(KT);
                const uint32_t pa = SHARED ? 0 : slot * KT;
                for (uint32_t k = 0; k < KT; k++) {   // row 0 only (face 0 / face 1 halves): the other rows feed unused rows
                    const uint64_t src = aa.get_noc_addr(pa + k);
                    noc_async_read(src, cx.get_write_ptr() + k * 2048, 32);
                    noc_async_read(src + 512, cx.get_write_ptr() + k * 2048 + 512, 32);
                }
                noc_async_read_barrier();
                cx.push_back(KT);
                cur = slot;
            }
        }
        const uint32_t page0 = (id[slot] * NT + nt) * KT + k0;
        for (uint32_t b = 0; b < HALF; b += BK) {
            cw.reserve_back(BK);
            const uint32_t p = cw.get_write_ptr();
            for (uint32_t i = 0; i < BK; i++) noc_async_read(ww.get_noc_addr(page0 + b + i), p + i * TB, TB);
            noc_async_read_barrier();
            cw.push_back(BK);
        }
    }
    if constexpr (ROLE == 1) {
        const auto oo = TensorAccessor(o_a, get_arg_val<uint32_t>(3), 2048);
        CircularBuffer co(cb_out);
        for (uint32_t qq = 0; qq < nj; qq++) {
#ifdef EMM8N_OWN
            const uint32_t nb = nj - na;
            const uint32_t q = qq < 2 * nb ? (qq % 2 == 0 ? qq / 2 : na + qq / 2) : nb + (qq - 2 * nb);
#else
            const uint32_t q = qq;
#endif
            co.wait_front(1);
            noc_async_write(co.get_read_ptr(), oo.get_noc_addr(j0 + q), 2048);
            noc_async_write_barrier();
            co.pop_front(1);
        }
    }
}
