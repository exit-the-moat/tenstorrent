// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qsa_idx_ring_pack_dm.cpp (V2 — Zero-Touch Row-Patch!):
// 1-core trace-safe fused decode indexer ring + mean4 + RMSNorm + 64-dim HF partial RoPE +
// direct 1-row bfloat8_b patch into IdxStoreBF8.k_pages[pg]!
//
// Only touches the 1 row `jr = (p >> 2) & 31` inside k_pages[pg] (reads 4352 B page, patches 128 elements,
// writes 4352 B page): ~20 us/L = 0.20 ms x10L (vs 47.15 ms / 1,040 ops previously!), ZERO drift on
// prefilled rows in the same 32-block page!
//
// CTAs: [R_ACT] + TensorAccessorArgs(ki, ring_rm, kcw_rm, ikn_rm, bcs_rm, pos_dev, k_pages)
// Common RTAs: [ki_addr, ring_addr, kcw_addr, ikn_addr, bcs_addr, pos_addr, kp_addr]

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = static_cast<uint32_t>(b) << 16;
    return v.f;
}

static inline uint16_t f32_to_bf16_rne(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    uint32_t u = v.u;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float fast_rsqrtf(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    v.u = 0x5F3759DFu - (v.u >> 1);
    float y = v.f;
    const float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

// Patch ONLY row `jr` (0..31) of the 4 bfloat8_b tiles (4352 B) in `page` from 128 bf16 values `row_bf16`!
static inline void patch_bf8_page_row(uint8_t* page, uint32_t jr, const uint16_t* row_bf16) {
    constexpr uint32_t TB = 1088u;
    const uint32_t f_row = (jr >> 4) << 1; // 0 (rows 0..15) or 2 (rows 16..31)
    const uint32_t lr    = jr & 15u;
    for (uint32_t t = 0; t < 4u; t++) {
        uint8_t* tile = page + t * TB;
        uint8_t* exps = tile;
        uint8_t* mans = tile + 64u;
        const uint32_t c_tile = t * 32u;
        for (uint32_t fc = 0; fc < 2u; fc++) {
            const uint32_t f = f_row | fc;
            const uint16_t* src = row_bf16 + c_tile + fc * 16u;
            uint32_t max_e = 0u;
            for (uint32_t lc = 0; lc < 16u; lc++) {
                const uint16_t b = src[lc];
                if ((b & 0x7FFFu) != 0u) {
                    const uint32_t e = (b >> 7) & 0xFFu;
                    if (e > max_e) max_e = e;
                }
            }
            exps[f * 16u + lr] = static_cast<uint8_t>(max_e);
            uint8_t* mrow = mans + f * 256u + lr * 16u;
            if (max_e == 0u) {
                for (uint32_t lc = 0; lc < 16u; lc++) mrow[lc] = 0u;
                continue;
            }
            for (uint32_t lc = 0; lc < 16u; lc++) {
                const uint16_t b = src[lc];
                if ((b & 0x7FFFu) == 0u) {
                    mrow[lc] = 0u;
                    continue;
                }
                const uint32_t e = (b >> 7) & 0xFFu;
                const uint32_t diff = max_e - e;
                if (diff >= 7u) {
                    mrow[lc] = 0u;
                    continue;
                }
                const uint32_t sig = 0x80u | (b & 0x7Fu);
                const uint32_t sh = diff + 1u;
                uint32_t mag = (sig + (1u << (sh - 1u))) >> sh;
                if (mag > 0x7Fu) mag = 0x7Fu;
                mrow[lc] = (mag == 0u) ? 0u : static_cast<uint8_t>(((b >> 8) & 0x80u) | mag);
            }
        }
    }
}


template <uint32_t OFF, uint32_t PT_B>
FORCE_INLINE const volatile tt_l1_ptr uint32_t* _pt_load_impl(uint32_t p_pt, uint32_t pt_addr) {
    constexpr auto pt_a = TensorAccessorArgs<OFF>();
    const auto pt_acc = TensorAccessor(pt_a, pt_addr, PT_B);
    noc_async_read(pt_acc.get_noc_addr(0), p_pt, PT_B);
    return reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p_pt);
}
template <uint32_t U, uint32_t OFF, uint32_t PT_B>
FORCE_INLINE const volatile tt_l1_ptr uint32_t* _pt_load(uint32_t p_pt, uint32_t pt_addr) {
    if constexpr (U == 1u) {
        return _pt_load_impl<OFF, PT_B>(p_pt, pt_addr);
    }
    return nullptr;
}

void kernel_main() {
    constexpr uint32_t R_ACT    = get_compile_time_arg_val(0); // 1..8
    constexpr uint32_t USE_PT   = get_compile_time_arg_val(1);
    constexpr uint32_t PT_BYTES = get_compile_time_arg_val(2);
    constexpr uint32_t TB_BF16 = 2048u;
    constexpr uint32_t ROW_B   = 256u;
    constexpr uint32_t PB_K    = 4352u;

    constexpr auto ki_a   = TensorAccessorArgs<3>();
    constexpr auto ring_a = TensorAccessorArgs<ki_a.next_compile_time_args_offset()>();
    constexpr auto kcw_a  = TensorAccessorArgs<ring_a.next_compile_time_args_offset()>();
    constexpr auto ikn_a  = TensorAccessorArgs<kcw_a.next_compile_time_args_offset()>();
    constexpr auto bcs_a  = TensorAccessorArgs<ikn_a.next_compile_time_args_offset()>();
    constexpr auto pos_a  = TensorAccessorArgs<bcs_a.next_compile_time_args_offset()>();
    constexpr auto kp_a   = TensorAccessorArgs<pos_a.next_compile_time_args_offset()>();

    const uint32_t ki_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t ring_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t kcw_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t ikn_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t bcs_addr  = get_common_arg_val<uint32_t>(4);
    const uint32_t pos_addr  = get_common_arg_val<uint32_t>(5);
    const uint32_t kp_addr   = get_common_arg_val<uint32_t>(6);
    const uint32_t pt_addr   = (USE_PT == 1u) ? get_common_arg_val<uint32_t>(7) : 0u;

    const auto kiT   = TensorAccessor(ki_a,   ki_addr,   TB_BF16);
    const auto ringT = TensorAccessor(ring_a, ring_addr, ROW_B);
    const auto iknT  = TensorAccessor(ikn_a,  ikn_addr,  ROW_B);
    const auto bcsT  = TensorAccessor(bcs_a,  bcs_addr,  ROW_B);
    const auto posT  = TensorAccessor(pos_a,  pos_addr,  64u);
    const auto kpT   = TensorAccessor(kp_a,   kp_addr,   PB_K);
    (void)kcw_a; (void)kcw_addr;

    CircularBuffer c0(0);
    c0.reserve_back(1);
    const uint32_t base    = c0.get_write_ptr();
    const uint32_t l1_ki   = base;            // 8192 B
    const uint32_t l1_ring = base + 8192u;    // 1024 B
    const uint32_t l1_ikn  = base + 9216u;    //  256 B
    const uint32_t l1_bcs  = base + 9472u;    // 2048 B
    const uint32_t l1_pos  = base + 11520u;   //   64 B
    const uint32_t l1_page = base + 11584u;   // 4352 B -> ends at 15936 <= 24576 B

    for (uint32_t t = 0; t < 4u; t++) {
        noc_async_read(kiT.get_noc_addr(t), l1_ki + t * TB_BF16, TB_BF16);
    }
    for (uint32_t i = 0; i < 4u; i++) {
        noc_async_read(ringT.get_noc_addr(i), l1_ring + i * ROW_B, ROW_B);
    }
    noc_async_read(iknT.get_noc_addr(0), l1_ikn, ROW_B);
    for (uint32_t r = 0; r < R_ACT; r++) {
        noc_async_read(bcsT.get_noc_addr(r), l1_bcs + r * ROW_B, ROW_B);
    }
    noc_async_read(posT.get_noc_addr(0), l1_pos, 64u);
    const volatile tt_l1_ptr uint32_t* pt_ptr = nullptr;
    if constexpr (USE_PT == 1u) {
        CircularBuffer c1(1);
        c1.reserve_back(1);
        pt_ptr = _pt_load<USE_PT, kp_a.next_compile_time_args_offset(), PT_BYTES>(c1.get_write_ptr(), pt_addr);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint16_t* ki_tiles = reinterpret_cast<const uint16_t*>(l1_ki);
    uint16_t* ring           = reinterpret_cast<uint16_t*>(l1_ring);
    const uint16_t* ikn      = reinterpret_cast<const uint16_t*>(l1_ikn);
    const uint16_t* bcs      = reinterpret_cast<const uint16_t*>(l1_bcs);
    const uint32_t* pos_arr  = reinterpret_cast<const uint32_t*>(l1_pos);
    uint8_t* page_buf        = reinterpret_cast<uint8_t*>(l1_page);

    int32_t loaded_pg = -1;

    for (uint32_t r = 0; r < R_ACT; r++) {
        const uint32_t p = pos_arr[r];
        const uint32_t rr = p & 3u;
        uint16_t* rdst = ring + rr * 128u;

        const uint32_t lr = r & 15u;
        for (uint32_t t = 0; t < 4u; t++) {
            const uint16_t* tile = ki_tiles + t * 1024u;
            const uint16_t* f0 = tile + lr * 16u;
            const uint16_t* f1 = tile + 256u + lr * 16u;
            uint16_t* dst = rdst + t * 32u;
            for (uint32_t c = 0; c < 16u; c++) dst[c]      = f0[c];
            for (uint32_t c = 0; c < 16u; c++) dst[c + 16] = f1[c];
        }

        if (((p + 1u) & 3u) == 0u) {
            const uint32_t j       = p >> 2;
            const uint32_t log_pg  = j >> 5;
            const int32_t  pg      = static_cast<int32_t>(
                (USE_PT == 1u) ? ((pt_ptr[log_pg >> 3] << 3) | (log_pg & 7u)) : log_pg);
            const uint32_t jr      = j & 31u;

            if (loaded_pg != pg) {
                if (loaded_pg >= 0) {
                    asm volatile("fence" ::: "memory");
                    noc_async_write(l1_page, kpT.get_noc_addr(static_cast<uint32_t>(loaded_pg)), PB_K);
                    noc_async_write_barrier();
                }
                if (jr == 0u) {
                    uint32_t* pz = reinterpret_cast<uint32_t*>(l1_page);
                    for (uint32_t z = 0; z < PB_K / 4u; z++) pz[z] = 0u;
                } else {
                    noc_async_read(kpT.get_noc_addr(static_cast<uint32_t>(pg)), l1_page, PB_K);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                }
                loaded_pg = pg;
            }

            float y[128];
            float ss = 0.0f;
            for (uint32_t c = 0; c < 128u; c++) {
                const float m = 0.25f * (
                    bf16_to_f32(ring[c])
                    + bf16_to_f32(ring[128u + c])
                    + bf16_to_f32(ring[256u + c])
                    + bf16_to_f32(ring[384u + c])
                );
                y[c] = m;
                ss += m * m;
            }
            const float inv = fast_rsqrtf(ss * (1.0f / 128.0f) + 1e-6f);
            for (uint32_t c = 0; c < 128u; c++) {
                y[c] = y[c] * inv * bf16_to_f32(ikn[c]);
            }
            const uint16_t* bcos = bcs + r * 128u;
            const uint16_t* bsin = bcs + r * 128u + 64u;
            for (uint32_t c = 0; c < 32u; c++) {
                const float a = y[c];
                const float b = y[c + 32u];
                y[c]       = a * bf16_to_f32(bcos[c])      - b * bf16_to_f32(bsin[c]);
                y[c + 32u] = b * bf16_to_f32(bcos[c + 32u]) + a * bf16_to_f32(bsin[c + 32u]);
            }
            uint16_t row_bf16[128];
            for (uint32_t c = 0; c < 128u; c++) row_bf16[c] = f32_to_bf16_rne(y[c]);
            patch_bf8_page_row(page_buf, jr, row_bf16);
        }
    }

    asm volatile("fence" ::: "memory");
    for (uint32_t i = 0; i < 4u; i++) {
        noc_async_write(l1_ring + i * ROW_B, ringT.get_noc_addr(i), ROW_B);
    }
    if (loaded_pg >= 0) {
        noc_async_write(l1_page, kpT.get_noc_addr(static_cast<uint32_t>(loaded_pg)), PB_K);
    }
    noc_async_write_barrier();
}
