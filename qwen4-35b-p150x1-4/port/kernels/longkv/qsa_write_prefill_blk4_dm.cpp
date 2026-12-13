// SPDX-License-Identifier: Apache-2.0
// qsa_write_prefill_blk4_dm.cpp: 110-core prefill chunk writer into Card-2 compatible blk4_bf8 store!
//
// Exact bit-identical layout to Card 2's qsa_kv_pack_blk4_dm.cpp:
//   Input K, V:  [1, NKV, NT*32, 256] TILE (bfloat8_b or bfloat16)
//   Output K, V: [NKV, NB_MAX_4, 1088] uint8 ROW_MAJOR (1,088 B per 4-token block = 17 * 64 B)
//   blk4 record for 4 consecutive tokens (sub-block s in 0..7 of 32-row tile, fr=s>>2, sub=s&3):
//     bytes   0..63  : uint32_t exp4[16]     where exp4[d*2 + fc] = 4 shared exp bytes (d in 0..7, fc in 0..1)
//     bytes  64..1087: uint32_t mant[16][16] where mant[d*2 + fc][0..15] = 64 mantissa bytes (4 rows x 16 cols)
//
// Compile-time args: [ROLE, SRC_IS_BF8, NT, NKV, NB_MAX_4, N_CORES, acc(k_in), acc(v_in), acc(k_store), acc(v_store)]
// Common runtime args: [k_in_a, v_in_a, k_store_a, v_store_a, start_tile]
// Per-core runtime args: [cid]
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TB16 = 2048;
constexpr uint32_t TB8  = 1088;
constexpr uint32_t DHT  = 8;

FORCE_INLINE void copy64_l1(uint32_t dst_addr, uint32_t src_addr) {
    const uint32_t* __restrict s = reinterpret_cast<const uint32_t*>(src_addr);
    uint32_t* __restrict d       = reinterpret_cast<uint32_t*>(dst_addr);
    uint32_t a0 = s[0],  a1 = s[1],  a2 = s[2],  a3 = s[3];
    uint32_t a4 = s[4],  a5 = s[5],  a6 = s[6],  a7 = s[7];
    d[0] = a0; d[1] = a1; d[2] = a2; d[3] = a3;
    d[4] = a4; d[5] = a5; d[6] = a6; d[7] = a7;
    uint32_t b0 = s[8],  b1 = s[9],  b2 = s[10], b3 = s[11];
    uint32_t b4 = s[12], b5 = s[13], b6 = s[14], b7 = s[15];
    d[8] = b0; d[9] = b1; d[10] = b2; d[11] = b3;
    d[12] = b4; d[13] = b5; d[14] = b6; d[15] = b7;
}

FORCE_INLINE void pack_8tiles_to_8blk4(uint32_t in_base, uint32_t out_base) {
    for (uint32_t s = 0; s < 8u; ++s) {
        const uint32_t fr  = s >> 2;
        const uint32_t sub = s & 3u;
        const uint32_t r4  = sub << 2;
        const uint32_t f0  = fr << 1;
        const uint32_t f1  = f0 + 1u;
        const uint32_t e0i = f0 * 4u + sub;
        const uint32_t e1i = f1 * 4u + sub;
        const uint32_t m0o = 64u + f0 * 256u + r4 * 16u;
        const uint32_t m1o = 64u + f1 * 256u + r4 * 16u;

        const uint32_t ob = out_base + s * TB8;
        uint32_t* b_exp   = reinterpret_cast<uint32_t*>(ob);
        const uint32_t bm = ob + 64u;

        for (uint32_t d = 0; d < DHT; ++d) {
            const uint32_t tb = in_base + d * TB8;
            const uint32_t* t_exp = reinterpret_cast<const uint32_t*>(tb);
            b_exp[d * 2u + 0u] = t_exp[e0i];
            b_exp[d * 2u + 1u] = t_exp[e1i];
            copy64_l1(bm + (d * 2u + 0u) * 64u, tb + m0o);
            copy64_l1(bm + (d * 2u + 1u) * 64u, tb + m1o);
        }
    }
}

void kernel_main() {
    constexpr uint32_t ROLE       = get_compile_time_arg_val(0);
    constexpr uint32_t SRC_IS_BF8 = get_compile_time_arg_val(1);
    constexpr uint32_t NT         = get_compile_time_arg_val(2);
    constexpr uint32_t NKV        = get_compile_time_arg_val(3);
    constexpr uint32_t NB_MAX_4   = get_compile_time_arg_val(4);
    constexpr uint32_t N_CORES    = get_compile_time_arg_val(5);

    constexpr auto ki_a = TensorAccessorArgs<6>();
    constexpr auto vi_a = TensorAccessorArgs<ki_a.next_compile_time_args_offset()>();
    constexpr auto ks_a = TensorAccessorArgs<vi_a.next_compile_time_args_offset()>();
    constexpr auto vs_a = TensorAccessorArgs<ks_a.next_compile_time_args_offset()>();

    const uint32_t cid        = get_arg_val<uint32_t>(0);
    const uint32_t ki_addr    = get_common_arg_val<uint32_t>(0);
    const uint32_t vi_addr    = get_common_arg_val<uint32_t>(1);
    const uint32_t ks_addr    = get_common_arg_val<uint32_t>(2);
    const uint32_t vs_addr    = get_common_arg_val<uint32_t>(3);
    const uint32_t start_tile = get_common_arg_val<uint32_t>(4);

    if constexpr (SRC_IS_BF8 == 1u) {
        // Dual-NOC: DM0=K (cb 0, 1), DM1=V (cb 2, 3), double-buffered output!
        constexpr uint32_t cb_in  = (ROLE == 0u) ? 0u : 2u;
        constexpr uint32_t cb_out = (ROLE == 0u) ? 1u : 3u;
        const uint32_t in_base  = get_write_ptr(cb_in);
        const uint32_t out_base = get_write_ptr(cb_out); // 2 * 8 * 1088 B = 17,408 B

        const auto src_acc = (ROLE == 0u)
            ? TensorAccessor(ki_a, ki_addr, TB8)
            : TensorAccessor(vi_a, vi_addr, TB8);
        const auto dst_acc = (ROLE == 0u)
            ? TensorAccessor(ks_a, ks_addr, TB8)
            : TensorAccessor(vs_a, vs_addr, TB8);

        constexpr uint32_t TOTAL_U = NKV * NT;
        uint32_t bank = 0u;
        bool has_wr = false;

        for (uint32_t u = cid; u < TOTAL_U; u += N_CORES) {
            const uint32_t h  = (NKV == 1u) ? 0u : (u / NT);
            const uint32_t qt = (NKV == 1u) ? u  : (u - h * NT);
            const uint32_t src_base = (h * NT + qt) * DHT;

            for (uint32_t d = 0; d < DHT; ++d) {
                noc_async_read(src_acc.get_noc_addr(src_base + d), in_base + d * TB8, TB8);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            const uint32_t ob = out_base + bank * (8u * TB8);
            pack_8tiles_to_8blk4(in_base, ob);
            asm volatile("" ::: "memory");

            if (has_wr) noc_async_write_barrier();
            const uint32_t blk_base = h * NB_MAX_4 + (start_tile + qt) * 8u;
            for (uint32_t s = 0; s < 8u; ++s) {
                noc_async_write(ob + s * TB8, dst_acc.get_noc_addr(blk_base + s), TB8);
            }
            has_wr = true;
            bank ^= 1u;
        }
        if (has_wr) noc_async_write_barrier();
    } else {
        // bf16 -> bf8 -> blk4 pipeline!
        // Units span 2 * NKV * NT (bit 0 selects K vs V); each unit pushes 8 tiles d=0..7 into cb_in -> cb_bf8.
        constexpr uint32_t TOTAL_U = 2u * NKV * NT;
        constexpr uint32_t cb_in   = 0u;
        constexpr uint32_t cb_bf8  = 1u;
        constexpr uint32_t cb_out  = 2u;

        if constexpr (ROLE == 0u) {
            const auto ki_acc = TensorAccessor(ki_a, ki_addr, TB16);
            const auto vi_acc = TensorAccessor(vi_a, vi_addr, TB16);
            for (uint32_t job = cid; job < TOTAL_U; job += N_CORES) {
                const uint32_t is_v = job & 1u;
                const uint32_t u    = job >> 1;
                const uint32_t h    = (NKV == 1u) ? 0u : (u / NT);
                const uint32_t qt   = (NKV == 1u) ? u  : (u - h * NT);
                const uint32_t src_base = (h * NT + qt) * DHT;

                cb_reserve_back(cb_in, DHT);
                const uint32_t wp = get_write_ptr(cb_in);
                const auto& acc = is_v ? vi_acc : ki_acc;
                for (uint32_t d = 0; d < DHT; ++d) {
                    noc_async_read(acc.get_noc_addr(src_base + d), wp + d * TB16, TB16);
                }
                noc_async_read_barrier();
                cb_push_back(cb_in, DHT);
            }
        } else {
            const auto ks_acc = TensorAccessor(ks_a, ks_addr, TB8);
            const auto vs_acc = TensorAccessor(vs_a, vs_addr, TB8);
            const uint32_t out_base = get_write_ptr(cb_out); // 2 * 8 * 1088 B
            uint32_t bank = 0u;
            bool has_wr = false;

            for (uint32_t job = cid; job < TOTAL_U; job += N_CORES) {
                const uint32_t is_v = job & 1u;
                const uint32_t u    = job >> 1;
                const uint32_t h    = (NKV == 1u) ? 0u : (u / NT);
                const uint32_t qt   = (NKV == 1u) ? u  : (u - h * NT);

                cb_wait_front(cb_bf8, DHT);
                const uint32_t rp = get_read_ptr(cb_bf8);
                invalidate_l1_cache();

                const uint32_t ob = out_base + bank * (8u * TB8);
                pack_8tiles_to_8blk4(rp, ob);
                cb_pop_front(cb_bf8, DHT);
                asm volatile("" ::: "memory");

                if (has_wr) noc_async_write_barrier();
                const auto& acc = is_v ? vs_acc : ks_acc;
                const uint32_t blk_base = h * NB_MAX_4 + (start_tile + qt) * 8u;
                for (uint32_t s = 0; s < 8u; ++s) {
                    noc_async_write(ob + s * TB8, acc.get_noc_addr(blk_base + s), TB8);
                }
                has_wr = true;
                bank ^= 1u;
            }
            if (has_wr) noc_async_write_barrier();
        }
    }
}
