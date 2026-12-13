// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// drama3 port10: ExpertMM v3 writer (kernels/expert_mm3_reader.cpp): the same unique list from the routed ids, the odd
// K tiles of every job's weights (cb 4), then this core's output tiles: job (slot u, tile n) -> page u * NT + n of
// the [1, NSLOT, 32, N] result (slots >= U are not written).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_w2 = 4, cb_ids2 = 5, cb_out = 16;

inline uint32_t dedup(volatile tt_l1_ptr uint16_t* id, uint32_t S, volatile tt_l1_ptr uint16_t* pos,
                      volatile tt_l1_ptr uint16_t* uq, volatile tt_l1_ptr uint16_t* act, uint32_t K) {
    for (uint32_t e = 0; e < 256; e++) {
        pos[e] = 0xFFFF;
    }
    uint32_t U = 0;
#ifdef EMM_SORTED
    // flash1: unique experts in ASCENDING id order (every row then sums its experts in ascending order, independent of
    // the other rows in the call: the verify rows give the same values as the one-row decode)
    for (uint32_t s = 0; s < S; s++) {
        if (act[s / K] != 0) {
            pos[id[s]] = 0;
        }
    }
    for (uint32_t e = 0; e < 256; e++) {
        if (pos[e] == 0) {
            pos[e] = U;
            uq[U++] = e;
        }
    }
#else
    for (uint32_t s = 0; s < S; s++) {
        if (act[s / K] == 0) {  // an idle slot's row: its experts are not computed
            continue;
        }
        const uint32_t e = id[s];
        if (pos[e] == 0xFFFF) {
            pos[e] = U;
            uq[U++] = e;
        }
    }
#endif
    return U;
}


// P4: job range [jlo, jhi) over the unique slot index u (EP per card). Full range (0, 256) = unchanged.
// Returns the slot runs of this core and the first u of the run (u = first + sl * SG).
inline uint32_t slot_run(uint32_t U, uint32_t s0, uint32_t SG, uint32_t jlo, uint32_t jhi, uint32_t& first) {
    uint32_t f = s0;
    if (jlo > s0) {
        f = s0 + ((jlo - s0 + SG - 1) / SG) * SG;
    }
    first = f;
    const uint32_t end = U < jhi ? U : jhi;
    return end > f ? (end - f + SG - 1) / SG : 0;
}

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t KB = get_compile_time_arg_val(2);
    constexpr uint32_t S = get_compile_time_arg_val(3);
    constexpr uint32_t D = get_compile_time_arg_val(4);
    constexpr uint32_t C = get_compile_time_arg_val(5);
    constexpr uint32_t NTC = get_compile_time_arg_val(6);
    constexpr auto w_a = TensorAccessorArgs<7>();
    constexpr auto i_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
    constexpr auto m_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr uint32_t KR = get_compile_time_arg_val(m_a.next_compile_time_args_offset());
    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t i_addr = get_arg_val<uint32_t>(1);
    const uint32_t o_addr = get_arg_val<uint32_t>(2);
    const uint32_t n0 = get_arg_val<uint32_t>(3);
    const uint32_t s0 = get_arg_val<uint32_t>(4);
    const uint32_t SG = get_arg_val<uint32_t>(5);
    const uint32_t m_addr = get_arg_val<uint32_t>(6);
    const uint32_t jlo = get_arg_val<uint32_t>(7);
    const uint32_t jhi = get_arg_val<uint32_t>(8);
    const uint32_t tw = get_tile_size(cb_w2), tb = get_tile_size(cb_out);
    const auto w = TensorAccessor(w_a, w_addr, tw);
    const auto ids = TensorAccessor(i_a, i_addr, 2 * S);
    const auto o = TensorAccessor(o_a, o_addr, tb);
    const auto msk = TensorAccessor(m_a, m_addr, 64);
    CircularBuffer cw(cb_w2), ci(cb_ids2), co(cb_out);
    ci.reserve_back(1);
    const uint32_t pi = ci.get_write_ptr();
    noc_async_read(ids.get_noc_addr(0, 0), pi, 2 * S);
    noc_async_read(msk.get_noc_addr(0, 0), pi + 1536, 64);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* uq = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pi + 1024);
    const uint32_t U = dedup(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pi), S,
                             reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pi + 512), uq,
                             reinterpret_cast<volatile tt_l1_ptr uint16_t*>(pi + 1536), KR);
    uint32_t sf;
    const uint32_t nsl = slot_run(U, s0, SG, jlo, jhi, sf);
    constexpr uint32_t BLK = KB / 2, NKB = KT / KB;
    const uint32_t w0 = cw.get_write_ptr(), nj = nsl * NTC, nb = nj * NKB;
    for (uint32_t b = 0; b < nb + D - 1; b++) {
        if (b < nb) {
            const uint32_t q = b / NKB, k0 = (b % NKB) * KB, sl = q / NTC, t = q % NTC;
            const uint32_t n = n0 + t, e = uq[sf + sl * SG];
            cw.reserve_back(D * BLK);
            noc_async_read_set_trid(1 + b % D);
            const uint32_t dst = w0 + (b % C) * BLK * tw;
            for (uint32_t k = 0; k < BLK; k++) {
                noc_async_read(w.get_noc_addr((e * KT + k0 + 2 * k + 1) * NT + n), dst + k * tw, tw);
            }
        }
        if (b >= D - 1) {
            noc_async_read_barrier_with_trid(1 + (b - (D - 1)) % D);
            cw.push_back(BLK);
        }
    }
    noc_async_read_set_trid(0);
    co.wait_front(nj);  // the output CB holds every job of this core
    for (uint32_t q = 0; q < nj; q++) {
        const uint32_t u = sf + (q / NTC) * SG, n = n0 + q % NTC;
        noc_async_write(co.get_read_ptr() + q * tb, o.get_noc_addr(u * NT + n), tb);
    }
    noc_async_write_barrier();
    co.pop_front(nj);
}
