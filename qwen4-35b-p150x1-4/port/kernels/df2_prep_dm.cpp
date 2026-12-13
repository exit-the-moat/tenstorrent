// SPDX-License-Identifier: Apache-2.0
// df2_prep_dm.cpp: 64-core on-card draft input prep (replaces 4 CPU tilizes + 4 H2D + 4 to_memory_config(L1)!).
// Given host-uploaded anchor_rm ([1, 1, 1, 2048] RM bf16, 4 KB) + pos_u32 ([1, 1, 1, 16] RM uint32, 64 B, pos[0]=L)
// and static device tables mask_rm ([1, 1, 1, 2048] RM bf16), cos_tab/sin_tab ([MAXC+64, 128] RM bf16):
//   - Cores 0..63 build emb_l1 [1, 1, 8, 2048] TILE in L1 (row 0 = anchor_rm, rows 1..7 = mask_rm, 1 tile/core!).
//   - Cores 0..3  build cos_l1 & sin_l1 [1, 1, 8, 128] TILE in L1 AND mirror to cos_b & sin_b DRAM (for append_ctx!).
//   - Cores 0..(MT-1) build mask_d [1, 1, 8, MAXC+8] TILE in DRAM (0 for c<L or MAXC<=c<=MAXC+r, else -inf!).
// Compile-time args:
//   0: MAXC (e.g. 768, mult of 32), 1: TA (MAXC + 8), 2: MT (ceil(TA / 32) = MAXC/32 + 1)
//   3+: TensorAccessorArgs(anchor_rm, mask_rm, pos_u32, cos_tab, sin_tab, emb_l1, cos_l1, sin_l1, cos_b, sin_b, mask_d)
// Common runtime args: [anc_a, msk_a, pos_a, ctab_a, stab_a, emb_a, cos_a, sin_a, cosb_a, sinb_a, md_a]
// Per-core runtime args: [cid] (0..63)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static constexpr uint16_t NEG_INF_BF16 = 0xFF80u;
static constexpr uint32_t NEG_INF_PAIR = 0xFF80FF80u;

void kernel_main() {
    constexpr uint32_t MAXC = get_compile_time_arg_val(0);
    constexpr uint32_t TA   = get_compile_time_arg_val(1);
    constexpr uint32_t MT   = get_compile_time_arg_val(2);

    constexpr auto anc_a  = TensorAccessorArgs<3>();
    constexpr auto msk_a  = TensorAccessorArgs<anc_a.next_compile_time_args_offset()>();
    constexpr auto pos_a  = TensorAccessorArgs<msk_a.next_compile_time_args_offset()>();
    constexpr auto ctab_a = TensorAccessorArgs<pos_a.next_compile_time_args_offset()>();
    constexpr auto stab_a = TensorAccessorArgs<ctab_a.next_compile_time_args_offset()>();
    constexpr auto emb_a  = TensorAccessorArgs<stab_a.next_compile_time_args_offset()>();
    constexpr auto cos_a  = TensorAccessorArgs<emb_a.next_compile_time_args_offset()>();
    constexpr auto sin_a  = TensorAccessorArgs<cos_a.next_compile_time_args_offset()>();
    constexpr auto cosb_a = TensorAccessorArgs<sin_a.next_compile_time_args_offset()>();
    constexpr auto sinb_a = TensorAccessorArgs<cosb_a.next_compile_time_args_offset()>();
    constexpr auto md_a   = TensorAccessorArgs<sinb_a.next_compile_time_args_offset()>();

    const uint32_t cid = get_arg_val<uint32_t>(0);

    const auto anc   = TensorAccessor(anc_a,  get_common_arg_val<uint32_t>(0), 4096);
    const auto msk   = TensorAccessor(msk_a,  get_common_arg_val<uint32_t>(1), 4096);
    const auto pos   = TensorAccessor(pos_a,  get_common_arg_val<uint32_t>(2), 64);
    const auto ctab  = TensorAccessor(ctab_a, get_common_arg_val<uint32_t>(3), 256);
    const auto stab  = TensorAccessor(stab_a, get_common_arg_val<uint32_t>(4), 256);
    const auto emb   = TensorAccessor(emb_a,  get_common_arg_val<uint32_t>(5), 2048);
    const auto coso  = TensorAccessor(cos_a,  get_common_arg_val<uint32_t>(6), 2048);
    const auto sino  = TensorAccessor(sin_a,  get_common_arg_val<uint32_t>(7), 2048);
    const auto cosbo = TensorAccessor(cosb_a, get_common_arg_val<uint32_t>(8), 2048);
    const auto sinbo = TensorAccessor(sinb_a, get_common_arg_val<uint32_t>(9), 2048);
    const auto md    = TensorAccessor(md_a,   get_common_arg_val<uint32_t>(10), 2048);

    const uint32_t b = get_write_ptr(0);
    const uint32_t p_row = b + 0 * 2048;
    const uint32_t p_et  = b + 1 * 2048;
    const uint32_t p_pos = b + 2 * 2048;
    const uint32_t p_cs  = b + 2 * 2048 + 64;
    const uint32_t p_ct  = b + 4 * 2048;
    const uint32_t p_st  = b + 5 * 2048;
    const uint32_t p_mt  = b + 6 * 2048;

    const uint32_t col_off = cid << 6;
    noc_async_read(anc.get_noc_addr(0, col_off), p_row, 64);
    noc_async_read(msk.get_noc_addr(0, col_off), p_row + 64, 64);
    if (cid < MT || cid < 4) {
#ifdef DF2_PACK_PREP
        noc_async_read(anc.get_noc_addr(1), p_pos, 64);
#else
        noc_async_read(pos.get_noc_addr(0), p_pos, 64);
#endif
    }
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* et = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_et);
    for (uint32_t w = 0; w < 512; w++) et[w] = 0u;
    const volatile tt_l1_ptr uint32_t* a32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_row);
    const volatile tt_l1_ptr uint32_t* m32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_row + 64);
    for (uint32_t w = 0; w < 8; w++) {
        et[w]       = a32[w];
        et[128 + w] = a32[8 + w];
    }
    for (uint32_t r = 1; r < 8; r++) {
        const uint32_t ro = r << 3;
        for (uint32_t w = 0; w < 8; w++) {
            et[ro + w]       = m32[w];
            et[128 + ro + w] = m32[8 + w];
        }
    }
    noc_async_write(p_et, emb.get_noc_addr(cid), 2048);

    if (cid < 4) {
        const uint32_t L = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pos)[0];
        for (uint32_t r = 0; r < 8; r++) {
            noc_async_read(ctab.get_noc_addr(L + r, col_off), p_cs + r * 64, 64);
            noc_async_read(stab.get_noc_addr(L + r, col_off), p_cs + 512 + r * 64, 64);
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* ct = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_ct);
        volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_st);
        for (uint32_t w = 0; w < 512; w++) { ct[w] = 0u; st[w] = 0u; }
        for (uint32_t r = 0; r < 8; r++) {
            const uint32_t ro = r << 3;
            const volatile tt_l1_ptr uint32_t* c32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_cs + r * 64);
            const volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_cs + 512 + r * 64);
            for (uint32_t w = 0; w < 8; w++) {
                ct[ro + w]       = c32[w];
                ct[128 + ro + w] = c32[8 + w];
                st[ro + w]       = s32[w];
                st[128 + ro + w] = s32[8 + w];
            }
        }
        noc_async_write(p_ct, coso.get_noc_addr(cid), 2048);
        noc_async_write(p_st, sino.get_noc_addr(cid), 2048);
        noc_async_write(p_ct, cosbo.get_noc_addr(cid), 2048);
        noc_async_write(p_st, sinbo.get_noc_addr(cid), 2048);
    }

    if (cid < MT) {
        const uint32_t L = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pos)[0];
        const uint32_t c0 = cid << 5;
        volatile tt_l1_ptr uint32_t* mt32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p_mt);
        if (c0 + 32 <= L) {
            for (uint32_t w = 0; w < 512; w++) mt32[w] = 0u;
        } else if (c0 >= L && c0 + 32 <= MAXC) {
            for (uint32_t w = 0; w < 512; w++) mt32[w] = NEG_INF_PAIR;
        } else {
            for (uint32_t w = 0; w < 512; w++) mt32[w] = NEG_INF_PAIR;
            volatile tt_l1_ptr uint16_t* mt16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p_mt);
            for (uint32_t r = 0; r < 8; r++) {
                for (uint32_t lc = 0; lc < 32; lc++) {
                    const uint32_t col = c0 + lc;
                    const bool allow = (col < L) || (col >= MAXC && col <= MAXC + r) || (col >= TA);
                    if (allow) {
                        const uint32_t fc = lc >> 4;
                        const uint32_t lc16 = lc & 15u;
                        mt16[(fc << 8) + (r << 4) + lc16] = 0u;
                    }
                }
            }
        }
        noc_async_write(p_mt, md.get_noc_addr(cid), 2048);
    }

    noc_async_write_barrier();
}
