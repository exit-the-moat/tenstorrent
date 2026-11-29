// SPDX-License-Identifier: Apache-2.0
// ink2 S83: Route8XR reader (from ink2's rtx_reader.cpp). The router weight column of this core's logit tile j (K tiles
// kt * ET + j), pushed in chunks of CH; the selector also the bias, packed per token: row 4 t + e = row 0 of bias tile e
// (t < M). A scan core (token tok < M) then scans experts E/2 .. of its staged sel rows (rows ET/2 .. ET-1 of the
// staging tile, written by its writer) and hands its top-K to the writer's merge, as the one-token RTX_SPLIT reader.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_r = 1, cb_b = 2, cb_top = 21, cb_stg = 24;
constexpr uint32_t SEM_STG = 3;

inline uint32_t rkey(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
template <uint32_t K>
inline void topk_rows(uint32_t selb, uint32_t j0, uint32_t j1, uint32_t* keys, uint32_t* ids) {
    uint32_t thr = 0;
    for (uint32_t j = j0; j < j1; j++) {
        for (uint32_t h = 0; h < 2; h++) {
            const uint32_t* rp = reinterpret_cast<const uint32_t*>(selb + h * 1024 + j * 64);
            uint32_t v[16];
#pragma GCC unroll 16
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

inline uint32_t roff32(uint32_t r, uint32_t h) { return (r < 16 ? 0 : 2048) + h * 1024 + (r & 15) * 64; }

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t ET = get_compile_time_arg_val(1);
    constexpr uint32_t CH = get_compile_time_arg_val(2);
    constexpr uint32_t RTB = get_compile_time_arg_val(3);
    constexpr uint32_t K = get_compile_time_arg_val(4);
    constexpr uint32_t M = get_compile_time_arg_val(5);
    constexpr auto r_a = TensorAccessorArgs<6>();
    constexpr auto b_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    const uint32_t j = get_arg_val<uint32_t>(3), sel = get_arg_val<uint32_t>(4), kb = get_arg_val<uint32_t>(5);
    const uint32_t tok = get_arg_val<uint32_t>(6);
    const auto rr = TensorAccessor(r_a, get_arg_val<uint32_t>(1), RTB);
    CircularBuffer cr(cb_r);
    if (sel) {
        const auto bb = TensorAccessor(b_a, get_arg_val<uint32_t>(2), 4096);
        CircularBuffer cb(cb_b);
        cb.reserve_back(1);
        const uint32_t b0 = cb.get_write_ptr();
        for (uint32_t t = 0; t < (M < 8 ? M : 8); t++) {   // the same bias rows in every selector tile
            for (uint32_t e = 0; e < ET; e++) {
                for (uint32_t h = 0; h < 2; h++) {
                    noc_async_read(bb.get_noc_addr(e) + h * 1024, b0 + roff32(4 * t + e, h), 64);
                }
            }
        }
        noc_async_read_barrier();
        cb.push_back(1);
    }
    for (uint32_t k0 = 0; k0 < KT; k0 += CH) {
        cr.reserve_back(CH);
        const uint32_t p = cr.get_write_ptr();
        for (uint32_t k = 0; k < CH; k++) noc_async_read(rr.get_noc_addr((kb + k0 + k) * ET + j), p + k * RTB, RTB);
        noc_async_read_barrier();
        cr.push_back(CH);
    }
    // scan rounds: tokens tok, tok + nscan, ... (arg 6 = this core's scan index, arg 7 = nscan); the writer stages round
    // r and sets SEM_STG = r + 1
    const uint32_t nscan = get_arg_val<uint32_t>(7);
    if (tok >= nscan) return;
    uint32_t round = 0;
    for (uint32_t t = tok; t < M; t += nscan, round++) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_STG)), round + 1);
        const uint32_t selb = CircularBuffer(cb_stg).get_write_ptr() + 4096;
        uint32_t keys[K], ids[K];
        for (uint32_t k = 0; k < K; k++) keys[k] = ids[k] = 0;
        topk_rows<K>(selb, ET / 2, ET, keys, ids);
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(cb_top).get_write_ptr());
        for (uint32_t k = 0; k < K; k++) {
            o[k] = keys[k];
            o[K + k] = ids[k];
        }
        asm volatile("fence" ::: "memory");
        o[2 * K] = 1;
    }
}
