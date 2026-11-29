// SPDX-License-Identifier: Apache-2.0
// ink2 emm8x: the BF8 experts of the MXFP8 layers (20-23) as ONE program: phase 1 = gate_up (jobs paired gate n / up n
// on one core, the capped SwiGLU fused in the compute), phase 2 = down, without a global barrier: phase 1 pairs are
// strided over the cores and every activation tile is written and counted per slot on the coordinator (semaphores
// SS_SEM0 + slot) as soon as it is computed; a phase 2 reader polls its slot's count before reading the activation.
// Weights N-major as emm8n (bsfp4): the KT tiles of output tile (e, nt) at pages (e * NT + nt) * KT ...
// Per job the reader (ROLE 0) streams the first KT/2 weight tiles, the writer (ROLE 1) the second KT/2; the reader
// also loads the activation tiles (row 0 only: rows 0-1 of faces 0 / 1), the writer writes the outputs.
// compile-time args: [ROLE, NCORE, then per phase p (p = 0, 1) at 2 + 8p: KT, NT, BK, SHARED, ACTP, NSLOT, TB, unused,
//   then accessors a1, w1, ids, mid, w2, out]. runtime args: [coordinator x, y, j0_1, nj_1, j0_2, nj_2,
//   a1, w1, ids, mid, w2, out addresses].
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_w2 = 2, cb_ids = 3, cb_ids2 = 4, cb_out = 16;
constexpr uint32_t SS_SEM0 = 4, SS_SCR = 12;

inline void cb_rewind(uint32_t cb) {
    LocalCBInterface& i = get_local_cb_interface(cb);
    i.fifo_rd_ptr = i.fifo_wr_ptr = i.fifo_limit - i.fifo_size;
    i.fifo_wr_tile_ptr = 0;
}
inline void cb_drain(uint32_t cb) { CircularBuffer(cb).reserve_back(get_local_cb_interface(cb).fifo_num_pages); }

template <uint32_t P, typename AA, typename WA, typename OA>
inline void phase(const AA& aa, const WA& ww, const OA& oo, volatile tt_l1_ptr uint16_t* id, uint32_t j0, uint32_t nj) {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NCORE = get_compile_time_arg_val(1);
    constexpr uint32_t B = 2 + 8 * P;
    constexpr uint32_t KT = get_compile_time_arg_val(B + 0);
    constexpr uint32_t NT = get_compile_time_arg_val(B + 1);
    constexpr uint32_t BK = get_compile_time_arg_val(B + 2);
    constexpr uint32_t SHARED = get_compile_time_arg_val(B + 3);
    constexpr uint32_t ACTP = get_compile_time_arg_val(B + 4);
    constexpr uint32_t TB = get_compile_time_arg_val(B + 6);
    constexpr uint32_t HALF = KT / 2;
    const uint32_t cx_ = get_arg_val<uint32_t>(0), cy_ = get_arg_val<uint32_t>(1);
    CircularBuffer cx(cb_x), cw(ROLE == 0 ? cb_w : cb_w2), co(cb_out);
    uint32_t cur = 0xFFFFFFFFu, wr = 0;
    // job q -> (slot, output tile nt): ACTP: q = 2 * (pair index k) + (0 gate | 1 up), pair = j0 / 2 + NCORE * k
    auto job_of = [&](uint32_t q) -> uint32_t { return ACTP ? j0 + (q >> 1) * (2 * NCORE) + (q & 1) : j0 + q; };
    auto drain = [&](bool block) {   // ROLE 1: write the computed outputs; phase 1 counts each tile per slot
        if constexpr (ROLE == 1) {
            const uint32_t nout = ACTP ? nj / 2 : nj;
            while (wr < nout && (block || co.pages_available_at_front(1))) {
                co.wait_front(1);
                const uint32_t t = ACTP ? j0 / 2 + NCORE * wr : j0 + wr;   // output tile index ([1, nslot, 1, N or N/2])
                noc_async_write(co.get_read_ptr(), oo.get_noc_addr(t), 2048);
                noc_async_write_barrier();
                co.pop_front(1);
                if constexpr (ACTP) {
                    noc_semaphore_inc(get_noc_addr(cx_, cy_, get_semaphore(SS_SEM0 + t / (NT / 2))), 1);
                    noc_async_atomic_barrier();
                }
                wr++;
            }
        }
    };
    for (uint32_t q = 0; q < nj; q++) {
        const uint32_t job = job_of(q), slot = job / NT, jj = job % NT;
        const uint32_t nt = ACTP ? ((jj & 1) ? NT / 2 + jj / 2 : jj / 2) : jj;
        if constexpr (ROLE == 0) {
            if (SHARED ? q == 0 : slot != cur) {
                if constexpr (P == 1) {   // the slot's activation rows: wait until all its phase 1 tiles are counted
                    volatile tt_l1_ptr uint32_t* scr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SS_SCR));
                    const uint64_t src = get_noc_addr(cx_, cy_, get_semaphore(SS_SEM0 + slot));
                    do {
                        noc_async_read(src, get_semaphore(SS_SCR), 4);
                        noc_async_read_barrier();
                    } while (*scr < KT);
                }
                cx.reserve_back(KT);
                const uint32_t pa = SHARED ? 0 : slot * KT;
                for (uint32_t k = 0; k < KT; k++) {
                    const uint64_t s = aa.get_noc_addr(pa + k);
                    noc_async_read(s, cx.get_write_ptr() + k * 2048, 32);
                    noc_async_read(s + 512, cx.get_write_ptr() + k * 2048 + 512, 32);
                }
                noc_async_read_barrier();
                cx.push_back(KT);
                cur = slot;
            }
        }
        const uint32_t page0 = (id[slot] * NT + nt) * KT + (ROLE == 0 ? 0 : HALF);
        for (uint32_t b = 0; b < HALF; b += BK) {
            cw.reserve_back(BK);
            const uint32_t p = cw.get_write_ptr();
            for (uint32_t i = 0; i < BK; i++) noc_async_read(ww.get_noc_addr(page0 + b + i), p + i * TB, TB);
            noc_async_read_barrier();
            cw.push_back(BK);
            drain(false);
        }
    }
    drain(true);
}

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t NSLOT = get_compile_time_arg_val(2 + 5);
    constexpr uint32_t TB1 = get_compile_time_arg_val(2 + 6), TB2 = get_compile_time_arg_val(10 + 6);
    constexpr auto a1_a = TensorAccessorArgs<18>();
    constexpr auto w1_a = TensorAccessorArgs<a1_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<w1_a.next_compile_time_args_offset()>();
    constexpr auto m_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
    constexpr auto w2_a = TensorAccessorArgs<m_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<w2_a.next_compile_time_args_offset()>();
    const uint32_t j01 = get_arg_val<uint32_t>(2), nj1 = get_arg_val<uint32_t>(3);
    const uint32_t j02 = get_arg_val<uint32_t>(4), nj2 = get_arg_val<uint32_t>(5);
    const auto a1 = TensorAccessor(a1_a, get_arg_val<uint32_t>(6), 2048);
    const auto w1 = TensorAccessor(w1_a, get_arg_val<uint32_t>(7), TB1);
    const auto idt = TensorAccessor(i_a, get_arg_val<uint32_t>(8), 2 * NSLOT);
    const auto mid = TensorAccessor(m_a, get_arg_val<uint32_t>(9), 2048);
    const auto w2 = TensorAccessor(w2_a, get_arg_val<uint32_t>(10), TB2);
    const auto out = TensorAccessor(o_a, get_arg_val<uint32_t>(11), 2048);
    CircularBuffer ci(ROLE == 0 ? cb_ids : cb_ids2);
    ci.reserve_back(1);
    noc_async_read(idt.get_noc_addr(0, 0), ci.get_write_ptr(), 2 * NSLOT);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ci.get_write_ptr());
    phase<0>(a1, w1, mid, id, j01, nj1);
    // phase boundary: the produced CBs empty (the compute popped them), pointers back to the CB starts
    if constexpr (ROLE == 0) {
        cb_drain(cb_x); cb_drain(cb_w);
        cb_rewind(cb_x); cb_rewind(cb_w);
    } else {
        cb_drain(cb_w2);
        cb_rewind(cb_w2); cb_rewind(cb_out);
    }
    phase<1>(mid, w2, out, id, j02, nj2);
#ifdef BS_SIGA
    // bsfp4 S38 chain signal (megakernel/chain contract): after the last writes, bump arg(BS_SIGA) on the listed consumers
    if constexpr (ROLE == 1) {
        noc_async_write_barrier();
        const uint32_t sid = get_arg_val<uint32_t>(BS_SIGA), ncons = get_arg_val<uint32_t>(BS_SIGA + 1);
        for (uint32_t c = 0; c < ncons; c++) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(BS_SIGA + 2 + 2 * c), get_arg_val<uint32_t>(BS_SIGA + 3 + 2 * c),
                                           get_semaphore(sid)), 1);
        }
        noc_async_atomic_barrier();
    }
#endif
}
