// SPDX-License-Identifier: Apache-2.0
// gdn_commit_all_dm.cpp: Dual-RISC 64-core N_LAY-layer GDN rollback/commit kernel (Q4_GDN_COMMIT_FUSE=1).
// ROLE=0 (NCRISC): streams conv_hist + state reads into 2-slot ping-pong CBs (overlap L+1 read with L write).
// ROLE=1 (BRISC):  pops slots and writes conv_pk + rec concurrently.
// CTAs: [ROLE, NV, CS, T, N_LAY] + acc(ch0, cp0, bs0, rc0)
// CRTAs: [keep, ch_0, cp_0, bs_0, rc_0, ...]
// RTAs: [core_id, hv, ci]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_cp = 0, cb_st = 1;
constexpr uint32_t TB = 2048;

void kernel_main() {
    constexpr uint32_t ROLE  = get_compile_time_arg_val(0);
    constexpr uint32_t NV    = get_compile_time_arg_val(1);
    constexpr uint32_t CS    = get_compile_time_arg_val(2);
    constexpr uint32_t NT    = get_compile_time_arg_val(3);
    constexpr uint32_t N_LAY = get_compile_time_arg_val(4);
    constexpr uint32_t NC    = 4 / CS;
    constexpr auto cha = TensorAccessorArgs<5>();
    constexpr auto cpa = TensorAccessorArgs<cha.next_compile_time_args_offset()>();
    constexpr auto bsa = TensorAccessorArgs<cpa.next_compile_time_args_offset()>();
    constexpr auto rca = TensorAccessorArgs<bsa.next_compile_time_args_offset()>();

    const uint32_t core_id = get_arg_val<uint32_t>(0);
    const uint32_t hv      = get_arg_val<uint32_t>(1);
    const uint32_t ci      = get_arg_val<uint32_t>(2);
    const uint32_t keep    = get_common_arg_val<uint32_t>(0);
    const uint32_t c0      = ci * NC;
    const uint32_t nt_st   = 4 * NC;

    CircularBuffer ccp(cb_cp), cst(cb_st);

    if constexpr (ROLE == 0) {
        for (uint32_t L = 0; L < N_LAY; L++) {
            const uint32_t ch_addr = get_common_arg_val<uint32_t>(1 + 4 * L + 0);
            const uint32_t bs_addr = get_common_arg_val<uint32_t>(1 + 4 * L + 2);
            const auto ch = TensorAccessor(cha, ch_addr, (3 + NT) * 1024);
            const auto bs = TensorAccessor(bsa, bs_addr, TB);

            ccp.reserve_back(1);
            cst.reserve_back(nt_st);
            const uint32_t p_cp = ccp.get_write_ptr();
            const uint32_t p_st = cst.get_write_ptr();

            noc_async_read(ch.get_noc_addr(core_id, keep * 1024u), p_cp, 3072u);
            uint32_t idx = 0;
            for (uint32_t r = 0; r < 4; r++) {
                const uint32_t base_pg = (hv * 4 + r) * 4 + c0;
                for (uint32_t j = 0; j < NC; j++) {
                    noc_async_read(bs.get_noc_addr(base_pg + j), p_st + idx * TB, TB);
                    idx++;
                }
            }
            noc_async_read_barrier();
            ccp.push_back(1);
            cst.push_back(nt_st);
        }
    } else {
        for (uint32_t L = 0; L < N_LAY; L++) {
            const uint32_t cp_addr = get_common_arg_val<uint32_t>(1 + 4 * L + 1);
            const uint32_t rc_addr = get_common_arg_val<uint32_t>(1 + 4 * L + 3);
            const auto cp = TensorAccessor(cpa, cp_addr, 3072u);
            const auto rc = TensorAccessor(rca, rc_addr, TB);

            ccp.wait_front(1);
            cst.wait_front(nt_st);
            const uint32_t p_cp = ccp.get_read_ptr();
            const uint32_t p_st = cst.get_read_ptr();

            noc_async_write(p_cp, cp.get_noc_addr(core_id, 0), 3072u);
            uint32_t idx = 0;
            for (uint32_t r = 0; r < 4; r++) {
                const uint32_t base_pg = (hv * 4 + r) * 4 + c0;
                for (uint32_t j = 0; j < NC; j++) {
                    noc_async_write(p_st + idx * TB, rc.get_noc_addr(base_pg + j), TB);
                    idx++;
                }
            }
            noc_async_write_barrier();
            ccp.pop_front(1);
            cst.pop_front(nt_st);
        }
    }
}
