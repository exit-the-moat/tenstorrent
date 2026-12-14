// SPDX-License-Identifier: Apache-2.0
//
// qsa_kv_pack_blk4_dm.cpp: 110-core dual-RISC (BRISC=K, NCRISC=V) KV cache writer for 1M bfloat8_b QSA prefill.
//   MODE_TILE32 == 0: packs [1, NKV, S, 256] bfloat8_b TILE -> [NKV, NB_MAX_4, 1088] uint8 RM (blk4_bf8, 1088 B = 17*64 B)
//   MODE_TILE32 == 1: copies [1, NKV, S, 256] bfloat8_b TILE -> [NKV, 1, T_MAX, 256] bfloat8_b TILE (LongKVStoreBF8)
//
// blk4_bf8 record layout for 4 consecutive tokens (sub-block s in 0..7 of a 32-row tile, fr = s>>2, sub = s&3, r4 = sub*4):
//   bytes   0..63  : uint32_t exp4[16]     where exp4[d*2 + fc] = 4 shared exp bytes for tile col d in 0..7, face-col fc in 0..1
//   bytes  64..1087: uint32_t mant[16][16] where mant[d*2 + fc][0..15] = 64 mantissa bytes (4 rows x 16 cols)

#include <cstdint>
#include "api/dataflow/dataflow_api.h"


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
    constexpr uint32_t MODE_TILE32 = get_compile_time_arg_val(0);
    constexpr uint32_t NKV         = get_compile_time_arg_val(1);
    constexpr uint32_t NB_MAX_4    = get_compile_time_arg_val(2);  // or N_PAGES_MAX when MODE_TILE32 == 1
    constexpr uint32_t CB_IN       = get_compile_time_arg_val(3);
    constexpr uint32_t CB_OUT      = get_compile_time_arg_val(4);
    constexpr uint32_t USE_PT      = get_compile_time_arg_val(5);
    constexpr uint32_t PT_BYTES    = get_compile_time_arg_val(6);
    constexpr uint32_t CB_PT       = get_compile_time_arg_val(7);
    constexpr auto src_a = TensorAccessorArgs<8>();
    constexpr auto dst_a = TensorAccessorArgs<src_a.next_compile_time_args_offset()>();

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t S_tiles  = get_common_arg_val<uint32_t>(2);  // S / 32
    const uint32_t start_t  = get_common_arg_val<uint32_t>(3);  // start / 32
    const uint32_t pt_addr  = (USE_PT == 1u) ? get_common_arg_val<uint32_t>(4) : 0u;

    const uint32_t cid       = get_arg_val<uint32_t>(0);
    const uint32_t num_cores = get_arg_val<uint32_t>(1);

    constexpr uint32_t TILE_BYTES = 1088u;
    constexpr uint32_t DHT = 8u;

    const auto src_acc = TensorAccessor(src_a, src_addr);
    const auto dst_acc = TensorAccessor(dst_a, dst_addr);

    const uint32_t total_units = NKV * S_tiles;
    const uint32_t in_base  = get_write_ptr(CB_IN);
    const uint32_t out_base = get_write_ptr(CB_OUT);

    const volatile tt_l1_ptr uint32_t* pt_ptr = nullptr;
    if constexpr (USE_PT == 1u) {
        pt_ptr = _pt_load<USE_PT, dst_a.next_compile_time_args_offset(), PT_BYTES>(get_write_ptr(CB_PT), pt_addr);
        noc_async_read_barrier();
        invalidate_l1_cache();
    }

    for (uint32_t u = cid; u < total_units; u += num_cores) {
        const uint32_t h  = u / S_tiles;
        const uint32_t qt = u - h * S_tiles;
        const uint32_t src_tile_base = (h * S_tiles + qt) * DHT;

        // Read 8 bfloat8_b tiles (32 tokens x 256 dims)
        for (uint32_t d = 0; d < DHT; ++d) {
            noc_async_read_page(src_tile_base + d, src_acc, in_base + d * TILE_BYTES);
        }
        noc_async_read_barrier();

        if constexpr (MODE_TILE32 == 1) {
            // Direct copy into [NKV, 1, T_MAX, 256] bfloat8_b TILE at page (start_t + qt)
            const uint32_t log_qt = start_t + qt;
            const uint32_t phys_qt = (USE_PT == 1u) ? ((pt_ptr[log_qt >> 5] << 5) | (log_qt & 31u)) : log_qt;
            const uint32_t dst_tile_base = (h * NB_MAX_4 + phys_qt) * DHT;
            for (uint32_t d = 0; d < DHT; ++d) {
                noc_async_write_page(dst_tile_base + d, dst_acc, in_base + d * TILE_BYTES);
            }
            noc_async_write_barrier();
        } else {
            invalidate_l1_cache();
            volatile tt_l1_ptr const uint8_t* in_p = reinterpret_cast<volatile tt_l1_ptr const uint8_t*>(in_base);
            volatile tt_l1_ptr uint8_t* out_p      = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(out_base);

            // Pack 8 4-token sub-blocks s = 0..7
            for (uint32_t s = 0; s < 8u; ++s) {
                const uint32_t fr  = s >> 2;        // 0 or 1
                const uint32_t sub = s & 3u;        // 0..3
                const uint32_t r4  = sub << 2;      // 0, 4, 8, 12
                const uint32_t f0  = fr << 1;       // face 0 or 2 (fc=0)
                const uint32_t f1  = f0 + 1u;       // face 1 or 3 (fc=1)

                volatile tt_l1_ptr uint32_t* b_exp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_p + s * TILE_BYTES);
                volatile tt_l1_ptr uint32_t* b_man = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_p + s * TILE_BYTES + 64u);

                for (uint32_t d = 0; d < DHT; ++d) {
                    const uint32_t t_off = d * TILE_BYTES;
                    volatile tt_l1_ptr const uint32_t* t_exp = reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(in_p + t_off);
                    b_exp[d * 2u + 0u] = t_exp[f0 * 4u + sub];
                    b_exp[d * 2u + 1u] = t_exp[f1 * 4u + sub];

                    volatile tt_l1_ptr const uint32_t* m0 = reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(
                        in_p + t_off + 64u + f0 * 256u + r4 * 16u);
                    volatile tt_l1_ptr const uint32_t* m1 = reinterpret_cast<volatile tt_l1_ptr const uint32_t*>(
                        in_p + t_off + 64u + f1 * 256u + r4 * 16u);
                    volatile tt_l1_ptr uint32_t* d0 = b_man + (d * 2u + 0u) * 16u;
                    volatile tt_l1_ptr uint32_t* d1 = b_man + (d * 2u + 1u) * 16u;

                    #pragma GCC unroll 16
                    for (uint32_t i = 0; i < 16u; ++i) {
                        d0[i] = m0[i];
                    }
                    #pragma GCC unroll 16
                    for (uint32_t i = 0; i < 16u; ++i) {
                        d1[i] = m1[i];
                    }
                }
            }

            const uint32_t log_blk = (start_t + qt) * 8u;
            const uint32_t phys_blk = (USE_PT == 1u) ? ((pt_ptr[log_blk >> 8] << 8) | (log_blk & 255u)) : log_blk;
            const uint32_t blk_base = h * NB_MAX_4 + phys_blk;
            for (uint32_t s = 0; s < 8u; ++s) {
                const uint64_t dst_noc = dst_acc.get_noc_addr(blk_base + s);
                noc_async_write(out_base + s * TILE_BYTES, dst_noc, TILE_BYTES);
            }
            noc_async_write_barrier();
        }
    }
}
