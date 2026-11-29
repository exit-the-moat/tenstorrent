// SPDX-License-Identifier: Apache-2.0
// ink2: Inkling router selection, writer (scalar RISC-V code): top-K of sel over E experts (fp32, order-preserving
// integer keys; ties keep the lower expert id), w_i = s[id_i] / (sum_i s[id_i] + 1e-20) * SCALE, written as
//   ids: uint16 ROW_MAJOR [1,1,1,K] (the ExpertMM gather list)
//   w:   fp32 TILE [1,1,K,1] (w_i at row i, column 0; rest zero).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_s = 16, cb_sel = 17, cb_w = 18, cb_ids = 19;

inline uint32_t key(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }

inline volatile tt_l1_ptr uint32_t* row0(uint32_t base, uint32_t e) {  // fp32 tile j = e / 32, column c = e % 32
    const uint32_t j = e >> 5, c = e & 31;
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + j * 4096 + (c >> 4) * 1024 + (c & 15) * 4);
}

union FU { float f; uint32_t u; };

void kernel_main() {
    constexpr uint32_t E = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(2);
    constexpr auto i_a = TensorAccessorArgs<3>();
    constexpr auto w_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
    const auto ido = TensorAccessor(i_a, get_arg_val<uint32_t>(0), K * 2);
    const auto wo = TensorAccessor(w_a, get_arg_val<uint32_t>(1), 4096);
    CircularBuffer cs(cb_s), csel(cb_sel), cw(cb_w), ci(cb_ids);
    cw.reserve_back(1);
    ci.reserve_back(1);
    const uint32_t wb = cw.get_write_ptr(), ib = ci.get_write_ptr();
    {
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t o = 0; o < 4096; o += 512) {
            noc_async_read(zeros, wb + o, 512);
        }
    }
    cs.wait_front(E / 32);
    csel.wait_front(E / 32);
    const uint32_t sb = cs.get_read_ptr(), selb = csel.get_read_ptr();
    uint32_t ids[K];
    uint32_t keys[K];
    for (uint32_t k = 0; k < K; k++) {
        keys[k] = 0;
        ids[k] = 0;
    }
    // insertion into a descending top-K list (strictly greater: ties keep the earlier = lower id)
    for (uint32_t e = 0; e < E; e++) {
        const uint32_t kv = key(*row0(selb, e));
        if (kv <= keys[K - 1]) {
            continue;
        }
        uint32_t p = K - 1;
        while (p > 0 && kv > keys[p - 1]) {
            keys[p] = keys[p - 1];
            ids[p] = ids[p - 1];
            p--;
        }
        keys[p] = kv;
        ids[p] = e;
    }
    FU sum, sc, t;
    sum.f = 0.0f;
    float sv[K];
    for (uint32_t k = 0; k < K; k++) {
        t.u = *row0(sb, ids[k]);
        sv[k] = t.f;
        sum.f += t.f;
    }
    sc.u = SCALE_BITS;
    const float inv = sc.f / (sum.f + 1e-20f);
    noc_async_read_barrier();  // zero fill of the w tile
    volatile tt_l1_ptr uint16_t* ip = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ib);
    for (uint32_t k = 0; k < K; k++) {
        t.f = sv[k] * inv;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wb + k * 64) = t.u;  // row k, column 0 (face 0)
        ip[k] = static_cast<uint16_t>(ids[k]);
    }
    noc_async_write(ib, ido.get_noc_addr(0, 0), K * 2);
    noc_async_write(wb, wo.get_noc_addr(0, 0), 4096);
    noc_async_write_barrier();
    cs.pop_front(E / 32);
    csel.pop_front(E / 32);
}
