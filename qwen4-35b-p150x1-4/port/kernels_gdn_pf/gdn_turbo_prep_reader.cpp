// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// gdn_turbo_prep_reader.cpp: Producer reader for GdnTurboFused (Ct=1, Kt=4, Vt=4).
// Reads const_tiles (6 fp32 tiles) + head-h column selector E_h (1 fp32 tile) once into L1,
// then streams flat Q/K/V [1,T,D] (bf16) + compact g/beta [1,T,32] (fp32) for chunks c = p, p+2, ...

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_g_raw = 3, cb_b_raw = 4;
constexpr uint32_t cb_const = 5, cb_eh = 6;

void kernel_main() {
    constexpr uint32_t HK = get_compile_time_arg_val(0); // 16
    constexpr uint32_t HV = get_compile_time_arg_val(1); // 32
    constexpr uint32_t KT = get_compile_time_arg_val(2); // 4
    constexpr uint32_t VT = get_compile_time_arg_val(3); // 4
    constexpr auto q_a  = TensorAccessorArgs<4>();
    constexpr auto k_a  = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr auto v_a  = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto g_a  = TensorAccessorArgs<v_a.next_compile_time_args_offset()>();
    constexpr auto b_a  = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto ct_a = TensorAccessorArgs<b_a.next_compile_time_args_offset()>();
    constexpr auto eh_a = TensorAccessorArgs<ct_a.next_compile_time_args_offset()>();

    const uint32_t q_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr  = get_common_arg_val<uint32_t>(1);
    const uint32_t v_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t g_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t b_addr  = get_common_arg_val<uint32_t>(4);
    const uint32_t ct_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t eh_addr = get_common_arg_val<uint32_t>(6);

    const uint32_t NC = get_arg_val<uint32_t>(0);
    const uint32_t NP = get_arg_val<uint32_t>(1);
    const uint32_t p  = get_arg_val<uint32_t>(2);
    const uint32_t h  = get_arg_val<uint32_t>(3);

    constexpr uint32_t TB_BF = 2048;
    constexpr uint32_t TB_F32 = 4096;
    const auto qq = TensorAccessor(q_a, q_addr, TB_BF);
    const auto kk = TensorAccessor(k_a, k_addr, TB_BF);
    const auto vv = TensorAccessor(v_a, v_addr, TB_BF);
    const auto gg = TensorAccessor(g_a, g_addr, TB_F32);
    const auto bb = TensorAccessor(b_a, b_addr, TB_F32);
    const auto ct = TensorAccessor(ct_a, ct_addr, TB_F32);
    const auto eh = TensorAccessor(eh_a, eh_addr, TB_F32);

    CircularBuffer cq(cb_q), ck(cb_k), cv(cb_v), cg(cb_g_raw), cb(cb_b_raw), cct(cb_const), ceh(cb_eh);

    // Load 9 fp32 constant tiles (Schur cascade masks) + 1 fp32 head column selector E_h once
    cct.reserve_back(9);
    const uint32_t ctp = cct.get_write_ptr();
    for (uint32_t i = 0; i < 9; i++) {
        noc_async_read(ct.get_noc_addr(i), ctp + i * TB_F32, TB_F32);
    }
    ceh.reserve_back(1);
    noc_async_read(eh.get_noc_addr(h), ceh.get_write_ptr(), TB_F32);
    noc_async_read_barrier();
    cct.push_back(9);
    ceh.push_back(1);

    constexpr uint32_t G = HV / HK;
    const uint32_t hk = h / G;
    constexpr uint32_t QK_STRIDE = HK * KT; // 64
    constexpr uint32_t V_STRIDE  = HV * VT; // 128

    for (uint32_t c = p; c < NC; c += NP) {
        cq.reserve_back(KT);
        ck.reserve_back(KT);
        cv.reserve_back(VT);
        cg.reserve_back(1);
        cb.reserve_back(1);
        const uint32_t pq = cq.get_write_ptr();
        const uint32_t pk = ck.get_write_ptr();
        const uint32_t pv = cv.get_write_ptr();
        const uint32_t qk_base = c * QK_STRIDE + hk * KT;
        const uint32_t v_base  = c * V_STRIDE  + h  * VT;
        for (uint32_t j = 0; j < KT; j++) {
            noc_async_read(qq.get_noc_addr(qk_base + j), pq + j * TB_BF, TB_BF);
            noc_async_read(kk.get_noc_addr(qk_base + j), pk + j * TB_BF, TB_BF);
        }
        for (uint32_t j = 0; j < VT; j++) {
            noc_async_read(vv.get_noc_addr(v_base + j), pv + j * TB_BF, TB_BF);
        }
        noc_async_read(gg.get_noc_addr(c), cg.get_write_ptr(), TB_F32);
        noc_async_read(bb.get_noc_addr(c), cb.get_write_ptr(), TB_F32);
        noc_async_read_barrier();
        cq.push_back(KT);
        ck.push_back(KT);
        cv.push_back(VT);
        cg.push_back(1);
        cb.push_back(1);
    }
}
