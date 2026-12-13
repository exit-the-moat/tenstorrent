// SPDX-License-Identifier: Apache-2.0
// df2_b4_verify_prep_dm.cpp: Opt-in 64-core on-card M=32 batched verify input prep (Q4_DF2_B4_VER_PREP=1).
// Eliminates host tilization of h_in (512 KB), ple_emb (128 KB), cos64 (128 KB), sin64 (128 KB):
//   - DO_DEV_EMB == 0: reads packed RM vp_pack [1, 1, 2*M (or M), 2048] bf16 (rows 0..M-1 = e_rm, M..2M-1 = ple_rm)
//   - DO_DEV_EMB == 1: reads tok_ids [1, M] uint32 RM (128 B) + dev_embed [V, 2048] bf16 RM + ple_rm [1, 1, M, 2048] RM
//   - DO_ROPE    == 1: reads curpos [M] int32 RM (128 B) + ctab/stab [MAXP, 64] bf16 RM -> cos64/sin64 [1, M, 1, 64] TILE
// Core cid (0..63) owns col-tile cid (cols cid*32..cid*32+31) for h_in/ple_emb and (r=cid>>1, c=cid&1) for cos64/sin64.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t DO_PLE     = get_compile_time_arg_val(0);
    constexpr uint32_t DO_ROPE    = get_compile_time_arg_val(1);
    constexpr uint32_t DO_DEV_EMB = get_compile_time_arg_val(2);
    constexpr uint32_t M_ROWS     = get_compile_time_arg_val(3);  // 32 (or 16)

    constexpr auto pack_a = TensorAccessorArgs<4>();
    constexpr auto emb_a  = TensorAccessorArgs<pack_a.next_compile_time_args_offset()>();
    constexpr auto pl_a   = TensorAccessorArgs<emb_a.next_compile_time_args_offset()>();
    constexpr auto cp_a   = TensorAccessorArgs<pl_a.next_compile_time_args_offset()>();
    constexpr auto ct_a   = TensorAccessorArgs<cp_a.next_compile_time_args_offset()>();
    constexpr auto st_a   = TensorAccessorArgs<ct_a.next_compile_time_args_offset()>();
    constexpr auto h_a    = TensorAccessorArgs<st_a.next_compile_time_args_offset()>();
    constexpr auto pe_a   = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto c64_a  = TensorAccessorArgs<pe_a.next_compile_time_args_offset()>();
    constexpr auto s64_a  = TensorAccessorArgs<c64_a.next_compile_time_args_offset()>();

    const uint32_t cid = get_arg_val<uint32_t>(0);

    const auto pack_t = TensorAccessor(pack_a, get_common_arg_val<uint32_t>(0), DO_DEV_EMB ? (M_ROWS * 4u) : 4096u);
    const auto emb_t  = TensorAccessor(emb_a,  get_common_arg_val<uint32_t>(1), 4096u);
    const auto plrm_t = TensorAccessor(pl_a,   get_common_arg_val<uint32_t>(2), 4096u);
    const auto cpos_t = TensorAccessor(cp_a,   get_common_arg_val<uint32_t>(3), M_ROWS * 4u);
    const auto ctab_t = TensorAccessor(ct_a,   get_common_arg_val<uint32_t>(4), 128u);
    const auto stab_t = TensorAccessor(st_a,   get_common_arg_val<uint32_t>(5), 128u);
    const auto hin_t  = TensorAccessor(h_a,    get_common_arg_val<uint32_t>(6), 2048u);
    const auto pemb_t = TensorAccessor(pe_a,   get_common_arg_val<uint32_t>(7), 2048u);
    const auto c64_t  = TensorAccessor(c64_a,  get_common_arg_val<uint32_t>(8), 2048u);
    const auto s64_t  = TensorAccessor(s64_a,  get_common_arg_val<uint32_t>(9), 2048u);

    // CB 0 layout (6 * 2048 = 12 KB):
    //   [0]: rm_e (M_ROWS * 64 <= 2048 B)
    //   [1]: rm_p (M_ROWS * 64 <= 2048 B)
    //   [2]: tile_e (2048 B)
    //   [3]: tile_p (2048 B)
    //   [4]: pos/cs scratch (2048 B: [0..127]=curpos/toks, [128..255]=cos/sin 64B pairs)
    //   [5]: tile_cs (2048 B)
    const uint32_t base = get_write_ptr(0);
    const uint32_t p_rme = base + 0 * 2048u;
    const uint32_t p_rmp = base + 1 * 2048u;
    const uint32_t p_te  = base + 2 * 2048u;
    const uint32_t p_tp  = base + 3 * 2048u;
    const uint32_t p_scr = base + 4 * 2048u;
    const uint32_t p_tcs = base + 5 * 2048u;

    const uint32_t col_off = cid << 6;  // cid * 64 B (32 bf16s)

    if constexpr (DO_DEV_EMB == 1) {
        noc_async_read(pack_t.get_noc_addr(0), p_scr, M_ROWS * 4u);
        if constexpr (DO_PLE == 1) {
            for (uint32_t r = 0; r < M_ROWS; r++) {
                noc_async_read(plrm_t.get_noc_addr(r, col_off), p_rmp + r * 64u, 64u);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* toks = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_scr);
        for (uint32_t r = 0; r < M_ROWS; r++) {
            noc_async_read(emb_t.get_noc_addr(toks[r], col_off), p_rme + r * 64u, 64u);
        }
    } else {
        for (uint32_t r = 0; r < M_ROWS; r++) {
            noc_async_read(pack_t.get_noc_addr(r, col_off), p_rme + r * 64u, 64u);
            if constexpr (DO_PLE == 1) {
                noc_async_read(pack_t.get_noc_addr(M_ROWS + r, col_off), p_rmp + r * 64u, 64u);
            }
        }
    }

    if constexpr (DO_ROPE == 1) {
        if (cid < M_ROWS * 2u) {
            noc_async_read(cpos_t.get_noc_addr(0), p_scr + 256u, M_ROWS * 4u);
        }
    }
    noc_async_read_barrier();
    if constexpr (DO_ROPE == 1) {
        invalidate_l1_cache();
    }

    auto tilize_32x32 = [](uint32_t rm_addr, uint32_t tile_addr) {
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr);
        if constexpr (M_ROWS < 32u) {
            for (uint32_t w = 0; w < 512u; w++) dst[w] = 0u;
        }
        for (uint32_t r = 0; r < M_ROWS; r++) {
            const uint32_t half = r >> 4;
            const uint32_t ro = (r & 15u) << 3;
            const uint32_t f0 = half * 256u + ro;
            const uint32_t f1 = f0 + 128u;
            const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(rm_addr + r * 64u);
            for (uint32_t w = 0; w < 8u; w++) {
                dst[f0 + w] = s[w];
                dst[f1 + w] = s[8u + w];
            }
        }
    };

    tilize_32x32(p_rme, p_te);
    for (uint32_t s = 0; s < 4u; s++) {
        noc_async_write(p_te, hin_t.get_noc_addr(s * 64u + cid), 2048u);
    }

    if constexpr (DO_PLE == 1) {
        tilize_32x32(p_rmp, p_tp);
        noc_async_write(p_tp, pemb_t.get_noc_addr(cid), 2048u);
    }

    if constexpr (DO_ROPE == 1) {
        if (cid < M_ROWS * 2u) {
            const uint32_t r = cid >> 1;
            const uint32_t c = cid & 1u;
            const uint32_t pos = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_scr + 256u)[r];
            noc_async_read(ctab_t.get_noc_addr(pos, c << 6), p_scr + 512u, 64u);
            noc_async_read(stab_t.get_noc_addr(pos, c << 6), p_scr + 576u, 64u);
            noc_async_read_barrier();

            volatile tt_l1_ptr uint32_t* tc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_tp);
            volatile tt_l1_ptr uint32_t* ts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_tcs);
            for (uint32_t w = 0; w < 512u; w++) { tc[w] = 0u; ts[w] = 0u; }
            const volatile tt_l1_ptr uint32_t* cs = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_scr + 512u);
            const volatile tt_l1_ptr uint32_t* ss = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_scr + 576u);
            for (uint32_t w = 0; w < 8u; w++) {
                tc[w]        = cs[w];
                tc[128u + w] = cs[8u + w];
                ts[w]        = ss[w];
                ts[128u + w] = ss[8u + w];
            }
            noc_async_write(p_tp,  c64_t.get_noc_addr(cid), 2048u);
            noc_async_write(p_tcs, s64_t.get_noc_addr(cid), 2048u);
        }
    }

    noc_async_write_barrier();
}
