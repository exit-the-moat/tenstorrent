// SPDX-License-Identifier: Apache-2.0
// ink2 S68: the decode's Comb8P combine for token t of an M-row verify pass (reader). Same tiles as comb8p_reader.cpp:
// W (fp32, row 0 = w_0..w_7 of token t: slots 8t..8t+7 of w [1,1,8M,1] fp32) and, per output tile nt, rows 0..7 = the
// token's 8 slot rows in slot order, from emm8xm's out [1, UM, 32, H] (slot s = 8t+k -> union entry u, row r: the same
// first-appearance union as emm8xm_dm.cpp, rebuilt here from the ids). comb8p_compute.cpp unchanged: out = W @ D.
// compile-time: [M, HT] + accessors d (out of emm8xm), w, ids; runtime: [t, t0, n, d, w, ids].
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_d = 0, cb_w = 1, cb_tmp = 2, cb_stg = 3, cb_ids = 4;
constexpr uint32_t UMAXC = 128, SMAX = 256;
#ifndef EMM8_K0   // bsfp4 S103: EP slot range (this card's k of each token); other slots: zero rows and weights
#define EMM8_K0 0
#define EMM8_K1 8
#endif   // ink2 S88: M <= 32 (8 M slots)
uint8_t ue[UMAXC], uc[UMAXC], su[SMAX], sr[SMAX];

void kernel_main() {
    constexpr uint32_t M = get_compile_time_arg_val(0);
    constexpr uint32_t HT = get_compile_time_arg_val(1);
    constexpr uint32_t NS = 8 * M;
    constexpr auto d_a = TensorAccessorArgs<2>();
    constexpr auto w_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    const uint32_t t = get_arg_val<uint32_t>(0), t0 = get_arg_val<uint32_t>(1), n = get_arg_val<uint32_t>(2);
    const auto dd = TensorAccessor(d_a, get_arg_val<uint32_t>(3), 2048);
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(4), 4096);
    const auto idt = TensorAccessor(i_a, get_arg_val<uint32_t>(5), 2 * NS);
    CircularBuffer cd(cb_d), cw(cb_w), ct(cb_tmp), cs(cb_stg), ci(cb_ids);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    ci.reserve_back(1);
    noc_async_read(idt.get_noc_addr(0, 0), ci.get_write_ptr(), 2 * NS);
    noc_async_read_barrier();
    {
        volatile tt_l1_ptr uint16_t* id = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ci.get_write_ptr());
        uint32_t U = 0;
        for (uint32_t s = 0; s < NS; s++) {
            if ((s & 7) < EMM8_K0 || (s & 7) >= EMM8_K1) continue;
            const uint32_t e = id[s];
            uint32_t u = 0;
            while (u < U && ue[u] != e) u++;
            if (u == U) {
                ue[u] = e;
                uc[u] = 0;
                U++;
            }
            su[s] = u;
            sr[s] = uc[u];
            uc[u]++;
        }
    }
    ct.reserve_back(1);
    cw.reserve_back(1);
    cd.reserve_back(n);
    cs.reserve_back(1);
    const uint32_t tp = ct.get_write_ptr(), wp = cw.get_write_ptr(), dp = cd.get_write_ptr(), stg = cs.get_write_ptr();
    // the weight rows of slots 8t .. 8t+7: tile (8t)/32, rows (8t)%32 .. +7 (fp32 rows of 64 B in faces 0 / 2)
    {
        const uint32_t s0 = 8 * t, row0 = s0 % 32;
        const uint32_t fo = row0 < 16 ? row0 * 64 : 2048 + (row0 - 16) * 64;
        noc_async_read(ww.get_noc_addr(s0 / 32, fo), tp, 8 * 64);
    }
    for (uint32_t o = 0; o < 4096; o += 512) noc_async_read(zeros, wp + o, 512);
    for (uint32_t o = 0; o < n * 2048; o += 512) noc_async_read(zeros, dp + o, 512);
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t k = EMM8_K0; k < EMM8_K1; k++) {   // slot row: 64-byte aligned pair of rows, the wanted half copied below
            const uint32_t s = 8 * t + k, r = sr[s], pg = su[s] * HT + t0 + i, sp = stg + (i * 8 + k) * 128;
            const uint32_t ro = r < 16 ? (r & ~1u) * 32 : 1024 + ((r - 16) & ~1u) * 32;   // rows 16.. in faces 2 / 3
            noc_async_read(dd.get_noc_addr(pg, ro), sp, 64);
            noc_async_read(dd.get_noc_addr(pg, 512 + ro), sp + 64, 64);
        }
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* wv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wp);
    for (uint32_t k = EMM8_K0; k < EMM8_K1; k++) {
        wv[k] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tp + k * 64);   // row 0, column k (face 0), as comb8p
    }
    cw.push_back(1);
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t k = EMM8_K0; k < EMM8_K1; k++) {
            const uint32_t s = 8 * t + k, odd = (sr[s] & 1u) * 32, sp = stg + (i * 8 + k) * 128, ro = k * 32;
            noc_async_read(get_noc_addr(sp + odd), dp + i * 2048 + ro, 32);
            noc_async_read(get_noc_addr(sp + 64 + odd), dp + i * 2048 + 512 + ro, 32);
        }
    }
    noc_async_read_barrier();
    cd.push_back(n);
}
