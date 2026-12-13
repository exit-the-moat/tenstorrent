// SPDX-License-Identifier: Apache-2.0
// gdnq5c_commit_dm.cpp: 64-core (Nv*CS) fast GDN rollback/commit kernel (~5 us/layer).
// Copies conv_hist[core_id, keep*1024 .. (keep+3)*1024] -> conv_pk[core_id, 0..3072]
// AND copies core (hv, ci)'s 8 recurrent state tiles from buf_keep -> rec.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_cp = 0, cb_st = 1;
constexpr uint32_t TB = 2048;

void kernel_main() {
    constexpr uint32_t NV = get_compile_time_arg_val(0);
    constexpr uint32_t CS = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t NC = 4 / CS;
    constexpr auto cha = TensorAccessorArgs<3>();
    constexpr auto cpa = TensorAccessorArgs<cha.next_compile_time_args_offset()>();
    constexpr auto bsa = TensorAccessorArgs<cpa.next_compile_time_args_offset()>();
    constexpr auto rca = TensorAccessorArgs<bsa.next_compile_time_args_offset()>();

    const uint32_t core_id   = get_arg_val<uint32_t>(0);
    const uint32_t hv        = get_arg_val<uint32_t>(1);
    const uint32_t ci        = get_arg_val<uint32_t>(2);
    const uint32_t ch_addr   = get_arg_val<uint32_t>(3);
    const uint32_t cp_addr   = get_arg_val<uint32_t>(4);
    const uint32_t bsrc_addr = get_arg_val<uint32_t>(5);
    const uint32_t rec_addr  = get_arg_val<uint32_t>(6);
    const uint32_t keep      = get_arg_val<uint32_t>(7);

    const uint32_t c0 = ci * NC;
    const auto ch = TensorAccessor(cha, ch_addr, (3 + NT) * 1024);
    const auto cp = TensorAccessor(cpa, cp_addr, 3072);
    const auto bs = TensorAccessor(bsa, bsrc_addr, TB);
    const auto rc = TensorAccessor(rca, rec_addr, TB);

    CircularBuffer ccp(cb_cp), cst(cb_st);
    ccp.reserve_back(1);
    cst.reserve_back(4 * NC);
    const uint32_t p_cp = ccp.get_write_ptr();
    const uint32_t p_st = cst.get_write_ptr();

    // Read 3072 B conv_pk window starting at slot `keep` + 8 state tiles in parallel
    noc_async_read(ch.get_noc_addr(core_id, keep * 1024), p_cp, 3072);
    uint32_t idx = 0;
    for (uint32_t r = 0; r < 4; r++) {
        const uint32_t base_pg = (hv * 4 + r) * 4 + c0;
        for (uint32_t j = 0; j < NC; j++) {
            noc_async_read(bs.get_noc_addr(base_pg + j), p_st + idx * TB, TB);
            idx++;
        }
    }
    noc_async_read_barrier();

    // Write back to conv_pk and rec
    noc_async_write(p_cp, cp.get_noc_addr(core_id, 0), 3072);
    idx = 0;
    for (uint32_t r = 0; r < 4; r++) {
        const uint32_t base_pg = (hv * 4 + r) * 4 + c0;
        for (uint32_t j = 0; j < NC; j++) {
            noc_async_write(p_st + idx * TB, rc.get_noc_addr(base_pg + j), TB);
            idx++;
        }
    }
    noc_async_write_barrier();
}
