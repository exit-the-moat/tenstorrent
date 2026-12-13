// SPDX-License-Identifier: Apache-2.0
// verify_prep_dm.cpp: 64-core on-card R=8 verify input prep (ZERO CPU tilize per step!).
// Decoupled partial mode (DO_ROPE=0) supports Long-Ctx (h_in + ple_emb only; LongStepViews handles RoPE/pos).
// Inputs (RM, uploaded cheaply from host or static in DRAM):
//   e_rm   : [1, 1, 8, 2048] bf16 RM (32 KB, host upload)
//   ple_rm : [1, 1, 8, 2048] bf16 RM (32 KB, host upload; or dummy if no PLE)
//   p0_u32 : [1, 1, 1, 16]   uint32 RM (64 B, p0_u32[0] = p0; unused when DO_ROPE=0)
//   ctab   : [MAXP, 64]      bf16 RM (static in DRAM; unused when DO_ROPE=0)
//   stab   : [MAXP, 64]      bf16 RM (static in DRAM; unused when DO_ROPE=0)
// Outputs (all persistent device tensors read by unified verify trace):
//   h_in   : [1, 4, 8, 2048] bf16 TILE DRAM (256 tiles = 4 streams x 64 col tiles)
//   ple_emb: [1, 1, 8, 2048] bf16 TILE DRAM (64 tiles)
//   curpos : [8]             int32 RM DRAM (32 B page; unused when DO_ROPE=0)
//   cos64  : [1, 8, 1, 64]   bf16 TILE DRAM (16 tiles; unused when DO_ROPE=0)
//   sin64  : [1, 8, 1, 64]   bf16 TILE DRAM (16 tiles; unused when DO_ROPE=0)
// Compile-time args:
//   0: DO_PLE (0 or 1), 1: PACKED (0 or 1), 2: DO_ROPE (0 or 1), 3+: 10x TensorAccessorArgs(...)
// Common runtime args: [e_a, ple_a, p0_a, ct_a, st_a, h_a, pe_a, cp_a, c64_a, s64_a]
// Per-core runtime args: [cid] (0..63)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t DO_PLE  = get_compile_time_arg_val(0);
    constexpr uint32_t PACKED  = get_compile_time_arg_val(1);
    constexpr uint32_t DO_ROPE = get_compile_time_arg_val(2);
    constexpr auto e_a   = TensorAccessorArgs<3>();
    constexpr auto pl_a  = TensorAccessorArgs<e_a.next_compile_time_args_offset()>();
    constexpr auto p0_a  = TensorAccessorArgs<pl_a.next_compile_time_args_offset()>();
    constexpr auto ct_a  = TensorAccessorArgs<p0_a.next_compile_time_args_offset()>();
    constexpr auto st_a  = TensorAccessorArgs<ct_a.next_compile_time_args_offset()>();
    constexpr auto h_a   = TensorAccessorArgs<st_a.next_compile_time_args_offset()>();
    constexpr auto pe_a  = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto cp_a  = TensorAccessorArgs<pe_a.next_compile_time_args_offset()>();
    constexpr auto c64_a = TensorAccessorArgs<cp_a.next_compile_time_args_offset()>();
    constexpr auto s64_a = TensorAccessorArgs<c64_a.next_compile_time_args_offset()>();

    const uint32_t cid = get_arg_val<uint32_t>(0);

    const auto erm  = TensorAccessor(e_a,   get_common_arg_val<uint32_t>(0), 4096);
    const auto plrm = TensorAccessor(pl_a,  get_common_arg_val<uint32_t>(1), 4096);
    const auto p0t  = TensorAccessor(p0_a,  get_common_arg_val<uint32_t>(2), 64);
    const auto ctab = TensorAccessor(ct_a,  get_common_arg_val<uint32_t>(3), 128);
    const auto stab = TensorAccessor(st_a,  get_common_arg_val<uint32_t>(4), 128);
    const auto hin  = TensorAccessor(h_a,   get_common_arg_val<uint32_t>(5), 2048);
    const auto pemb = TensorAccessor(pe_a,  get_common_arg_val<uint32_t>(6), 2048);
    const auto cpos = TensorAccessor(cp_a,  get_common_arg_val<uint32_t>(7), 32);
    const auto c64  = TensorAccessor(c64_a, get_common_arg_val<uint32_t>(8), 2048);
    const auto s64  = TensorAccessor(s64_a, get_common_arg_val<uint32_t>(9), 2048);

    // CB 0: 6 tiles (12 KB): [0]=rm_buf, [1]=tile_e, [2]=tile_ple, [3]=cs_tmp, [4]=tile_c, [5]=tile_s
    const uint32_t b = get_write_ptr(0);
    const uint32_t p_rm  = b + 0 * 2048;  // 8*64 = 512B for e_rm, +512 for ple_rm, +1024 for p0
    const uint32_t p_te  = b + 1 * 2048;
    const uint32_t p_tp  = b + 2 * 2048;
    const uint32_t p_cs  = b + 3 * 2048;
    const uint32_t p_tc  = b + 4 * 2048;
    const uint32_t p_ts  = b + 5 * 2048;

    const uint32_t col_off = cid << 6;  // cid * 64 bytes (32 bf16s)
    if constexpr (PACKED == 1) {
        for (uint32_t r = 0; r < 8; r++) {
            noc_async_read(erm.get_noc_addr(r, col_off), p_rm + r * 64, 64);
            if constexpr (DO_PLE == 1) {
                noc_async_read(erm.get_noc_addr(8 + r, col_off), p_rm + 512 + r * 64, 64);
            }
        }
        if constexpr (DO_ROPE == 1) {
            if (cid < 16) {
                noc_async_read(erm.get_noc_addr(16, 0), p_rm + 1024, 64);
            }
        }
    } else {
        for (uint32_t r = 0; r < 8; r++) {
            noc_async_read(erm.get_noc_addr(r, col_off), p_rm + r * 64, 64);
            if constexpr (DO_PLE == 1) {
                noc_async_read(plrm.get_noc_addr(r, col_off), p_rm + 512 + r * 64, 64);
            }
        }
        if constexpr (DO_ROPE == 1) {
            if (cid < 16) {
                noc_async_read(p0t.get_noc_addr(0), p_rm + 1024, 64);
            }
        }
    }
    noc_async_read_barrier();

    // Tilize e_rm rows 0..7 -> p_te, write to all 4 HC streams of h_in
    volatile tt_l1_ptr uint32_t* te = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_te);
    for (uint32_t w = 0; w < 512; w++) te[w] = 0u;
    for (uint32_t r = 0; r < 8; r++) {
        const uint32_t ro = r << 3;
        const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_rm + r * 64);
        for (uint32_t w = 0; w < 8; w++) {
            te[ro + w]       = s[w];
            te[128 + ro + w] = s[8 + w];
        }
    }
    for (uint32_t s = 0; s < 4; s++) {
        noc_async_write(p_te, hin.get_noc_addr(s * 64 + cid), 2048);
    }

    // Tilize ple_rm rows 0..7 -> p_tp, write to ple_emb
    if constexpr (DO_PLE == 1) {
        volatile tt_l1_ptr uint32_t* tp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_tp);
        for (uint32_t w = 0; w < 512; w++) tp[w] = 0u;
        for (uint32_t r = 0; r < 8; r++) {
            const uint32_t ro = r << 3;
            const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_rm + 512 + r * 64);
            for (uint32_t w = 0; w < 8; w++) {
                tp[ro + w]       = s[w];
                tp[128 + ro + w] = s[8 + w];
            }
        }
        noc_async_write(p_tp, pemb.get_noc_addr(cid), 2048);
    }

    // Cores 0..15: build cos64/sin64 tile `cid` + core 0 writes curpos[0..7] (skipped in Long-Ctx DO_ROPE=0)
    if constexpr (DO_ROPE == 1) {
        if (cid < 16) {
            const uint32_t p0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_rm + 1024)[0];
            if (cid == 0) {
                volatile tt_l1_ptr uint32_t* cp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_cs + 1024);
                for (uint32_t r = 0; r < 8; r++) cp[r] = p0 + r;
                noc_async_write(p_cs + 1024, cpos.get_noc_addr(0), 32);
            }
            const uint32_t r = cid >> 1;
            const uint32_t c = cid & 1u;
            noc_async_read(ctab.get_noc_addr(p0 + r, c << 6), p_cs, 64);
            noc_async_read(stab.get_noc_addr(p0 + r, c << 6), p_cs + 64, 64);
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* tc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_tc);
            volatile tt_l1_ptr uint32_t* ts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_ts);
            for (uint32_t w = 0; w < 512; w++) { tc[w] = 0u; ts[w] = 0u; }
            const volatile tt_l1_ptr uint32_t* cs = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_cs);
            const volatile tt_l1_ptr uint32_t* ss = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_cs + 64);
            for (uint32_t w = 0; w < 8; w++) {
                tc[w]       = cs[w];
                tc[128 + w] = cs[8 + w];
                ts[w]       = ss[w];
                ts[128 + w] = ss[8 + w];
            }
            noc_async_write(p_tc, c64.get_noc_addr(cid), 2048);
            noc_async_write(p_ts, s64.get_noc_addr(cid), 2048);
        }
    }

    noc_async_write_barrier();
}
