// SPDX-License-Identifier: Apache-2.0
// ink2-small: router logits + top-8 selection in one program (4 cores = the E/32 logit tiles), reader: the router
// weight column of this core's logit tile j (K tiles kt*ET + j), pushed in chunks of CH; core 0 also the bias tiles.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "tools/profiler/kernel_profiler.hpp"
#ifdef RTX_ZONES
#define ZN(n) DeviceZoneScopedN(n)
#else
#define ZN(n)
#endif

constexpr uint32_t cb_r = 1, cb_b = 2, cb_sel = 17, cb_top = 21;

inline uint32_t rkey(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
// top-K (descending keys, strict '>' keeps the lower expert id on ties) over packed rows j0 .. j1-1 of the sel tile
template <uint32_t K>
inline void topk_rows(uint32_t selb, uint32_t j0, uint32_t j1, uint32_t* keys, uint32_t* ids) {
    uint32_t thr = 0;
    for (uint32_t j = j0; j < j1; j++) {
        for (uint32_t h = 0; h < 2; h++) {
            const uint32_t* rp = reinterpret_cast<const uint32_t*>(selb + h * 1024 + j * 64);
            uint32_t v[16];
#ifdef RTX_ROLL
#pragma GCC unroll 1
#else
#pragma GCC unroll 16
#endif
            for (uint32_t c = 0; c < 16; c++) v[c] = rkey(rp[c]);
            for (uint32_t c = 0; c < 16; c++) {
                const uint32_t kv = v[c];
                if (kv <= thr) continue;
                const uint32_t e = 32 * j + 16 * h + c;
                uint32_t p = K - 1;
                while (p > 0 && kv > keys[p - 1]) {
                    keys[p] = keys[p - 1];
                    ids[p] = ids[p - 1];
                    p--;
                }
                keys[p] = kv;
                ids[p] = e;
                thr = keys[K - 1];
            }
        }
    }
}


void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t ET = get_compile_time_arg_val(1);
    constexpr uint32_t CH = get_compile_time_arg_val(2);
    constexpr uint32_t RTB = get_compile_time_arg_val(3);   // router tile bytes (KT = this core's K tiles)
    constexpr auto r_a = TensorAccessorArgs<4>();
    constexpr auto b_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    const uint32_t j = get_arg_val<uint32_t>(3), sel = get_arg_val<uint32_t>(4), kb = get_arg_val<uint32_t>(5);
    const auto rr = TensorAccessor(r_a, get_arg_val<uint32_t>(1), RTB);
    CircularBuffer cr(cb_r);
    if (sel) {
        const auto bb = TensorAccessor(b_a, get_arg_val<uint32_t>(2), 4096);
        CircularBuffer cb(cb_b);
        cb.reserve_back(1);   // packed: row e of the one bias tile = row 0 of bias tile e
        for (uint32_t e = 0; e < ET; e++) {
            noc_async_read(bb.get_noc_addr(e), cb.get_write_ptr() + e * 64, 64);
            noc_async_read(bb.get_noc_addr(e) + 1024, cb.get_write_ptr() + 1024 + e * 64, 64);
        }
        noc_async_read_barrier();
        cb.push_back(1);
    }
    ZN("Rr");
    for (uint32_t k0 = 0; k0 < KT; k0 += CH) {
        cr.reserve_back(CH);
        const uint32_t p = cr.get_write_ptr();
        for (uint32_t k = 0; k < CH; k++) noc_async_read(rr.get_noc_addr((kb + k0 + k) * ET + j), p + k * RTB, RTB);
        noc_async_read_barrier();
        cr.push_back(CH);
    }
#ifdef RTX_SPLIT
    if (sel) {   // second half of the top-K scan (experts E/2 ..) for the writer to merge
        constexpr uint32_t E = ET * 32, K = RTX_K;
        CircularBuffer cs(cb_sel), ct(cb_top);
        {ZN("Rsel"); cs.wait_front(1);}
        ZN("Rtop");
        uint32_t keys[K], ids[K];
        for (uint32_t k = 0; k < K; k++) keys[k] = ids[k] = 0;
#ifdef RTX_PAR2
        // core 0 (sel 1): its reader takes logit row 1 (experts 32-63); core 1 (sel 2): row 3 (experts 96-127)
        topk_rows<K>(cs.get_read_ptr(), sel == 1 ? 1 : 3, sel == 1 ? 2 : 4, keys, ids);
#else
        topk_rows<K>(cs.get_read_ptr(), ET / 2, ET, keys, ids);
#endif
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ct.get_write_ptr());
        for (uint32_t k = 0; k < K; k++) {
            o[k] = keys[k];
            o[K + k] = ids[k];
        }
        asm volatile("fence" ::: "memory");
        o[2 * K] = 1;   // flag (the writer clears it)
        (void)E;
    }
#endif
}
