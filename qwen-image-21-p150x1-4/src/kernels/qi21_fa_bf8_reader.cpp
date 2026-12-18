// SPDX-License-Identifier: Apache-2.0
// h3_fa_bf8_reader.cpp: 110-core Blackhole Non-Causal HD=128 bfloat8_b FlashAttention BRISC (NOC_0).
//   - 10 rows x 11 cores/row. All 11 cores in row y share head h and stream K in lockstep via 2-sender row NOC multicast!
//   - x == 0 reads K[d=0..1, 0..Sk_t-1] (half K, contiguous), x == 10 reads K[d=2..3, 0..Sk_t-1] (half K, contiguous).
//   - Direct joint (V, J) support without DRAM concat/split, plus single-tensor (IS_JOINT=0) for SP=2/4!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline void fill_partial_mask_tile(uint16_t* dst, uint32_t valid_cols) {
    // TT tile layout: 4 faces of 16x16. Face 0=(r0..15,c0..15), 1=(r0..15,c16..31), 2=(r16..31,c0..15), 3=(r16..31,c16..31)
    for (uint32_t f = 0; f < 4u; ++f) {
        const uint32_t c_base = (f & 1u) ? 16u : 0u;
        uint16_t* fp = dst + f * 256u;
        for (uint32_t r = 0; r < 16u; ++r) {
            uint16_t* rp = fp + r * 16u;
            for (uint32_t c = 0; c < 16u; ++c) {
                rp[c] = (c_base + c < valid_cols) ? 0x0000u : 0xC61Cu;  // 0.0f or -10000.0f in bf16
            }
        }
    }
}

static inline void fill_const_bf16_tile(uint16_t* dst, uint16_t val) {
    uint32_t v2 = (static_cast<uint32_t>(val) << 16) | static_cast<uint32_t>(val);
    uint32_t* p = reinterpret_cast<uint32_t*>(dst);
    for (uint32_t i = 0; i < 512u; ++i) {
        p[i] = v2;
    }
}

void kernel_main() {
    constexpr uint32_t SQ_T        = get_compile_time_arg_val(0);
    constexpr uint32_t SK_T        = get_compile_time_arg_val(1);
    constexpr uint32_t NH          = get_compile_time_arg_val(2);
    constexpr uint32_t IS_JOINT    = get_compile_time_arg_val(3);
    constexpr uint32_t V_PARTIAL   = get_compile_time_arg_val(4);  // 0 if aligned, else Nv % 32
    constexpr uint32_t J_PARTIAL   = get_compile_time_arg_val(5);  // 0 if aligned or !IS_JOINT, else Nj % 32
    constexpr uint32_t SCALE_BF16  = get_compile_time_arg_val(6);  // 0x3DB5 for 1/sqrt(128)
    constexpr uint32_t MCAST_N     = get_compile_time_arg_val(7);  // 11 (cores per row)
    constexpr uint32_t NUM_ROWS    = get_compile_time_arg_val(8);  // 10

    constexpr auto qv_a = TensorAccessorArgs<9>();
    constexpr auto kv_a = TensorAccessorArgs<qv_a.next_compile_time_args_offset()>();
    constexpr auto qj_a = TensorAccessorArgs<kv_a.next_compile_time_args_offset()>();
    constexpr auto kj_a = TensorAccessorArgs<qj_a.next_compile_time_args_offset()>();

    const uint32_t qv_addr        = get_common_arg_val<uint32_t>(0);
    const uint32_t kv_addr        = get_common_arg_val<uint32_t>(1);
    const uint32_t qj_addr        = get_common_arg_val<uint32_t>(2);
    const uint32_t kj_addr        = get_common_arg_val<uint32_t>(3);
    const uint32_t q_v_tiles      = get_common_arg_val<uint32_t>(4);  // ceil(Nq_v / 32)
    const uint32_t k_v_tiles      = get_common_arg_val<uint32_t>(5);  // ceil(Nk_v / 32)
    const uint32_t q_j_tiles      = get_common_arg_val<uint32_t>(6);  // ceil(Nq_j / 32) (0 if !IS_JOINT)
    const uint32_t q_num_chunks   = get_common_arg_val<uint32_t>(7);
    const uint32_t k_num_chunks   = get_common_arg_val<uint32_t>(8);
    const uint32_t q_groups_head  = get_common_arg_val<uint32_t>(9);
    const uint32_t k_v_stride_t   = get_common_arg_val<uint32_t>(10);
    const uint32_t k_j_tiles      = get_common_arg_val<uint32_t>(11);
    const uint32_t k_j_stride_t   = get_common_arg_val<uint32_t>(12);

    const uint32_t x         = get_arg_val<uint32_t>(0);
    const uint32_t y         = get_arg_val<uint32_t>(1);
    const uint32_t s0_x      = get_arg_val<uint32_t>(2);
    const uint32_t s0_y      = get_arg_val<uint32_t>(3);
    const uint32_t s1_x      = get_arg_val<uint32_t>(4);
    const uint32_t s1_y      = get_arg_val<uint32_t>(5);
    const uint32_t lo_x      = get_arg_val<uint32_t>(6);
    const uint32_t lo_y      = get_arg_val<uint32_t>(7);
    const uint32_t hi_x      = get_arg_val<uint32_t>(8);
    const uint32_t hi_y      = get_arg_val<uint32_t>(9);

    constexpr uint32_t DHT = 4u;
    constexpr uint32_t TB  = 1088u;  // bfloat8_b tile bytes
    constexpr uint32_t Q_CHUNK_TILES = SQ_T * DHT;
    constexpr uint32_t K_CHUNK_TILES = SK_T * DHT;
    constexpr uint32_t HALF_K_BYTES  = (SK_T * 2u) * TB;  // d=0,1 or d=2,3

    constexpr uint32_t cb_q      = 0;
    constexpr uint32_t cb_k      = 1;
    constexpr uint32_t cb_mask   = 3;
    constexpr uint32_t cb_scale  = 4;
    constexpr uint32_t cb_qscale = 5;

    constexpr uint32_t SEM_K0_ACK = 0;
    constexpr uint32_t SEM_K0_VAL = 1;
    constexpr uint32_t SEM_K1_ACK = 2;
    constexpr uint32_t SEM_K1_VAL = 3;
    constexpr uint32_t SEM_ONE    = 8;

    volatile tt_l1_ptr uint32_t* k0_ack_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_K0_ACK));
    volatile tt_l1_ptr uint32_t* k0_val_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_K0_VAL));
    volatile tt_l1_ptr uint32_t* k1_ack_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_K1_ACK));
    volatile tt_l1_ptr uint32_t* k1_val_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_K1_VAL));
    const uint32_t k0_val_addr = get_semaphore(SEM_K0_VAL);
    const uint32_t k1_val_addr = get_semaphore(SEM_K1_VAL);
    const uint32_t one_l1_addr = get_semaphore(SEM_ONE);

    const uint64_t s0_ack_noc = get_noc_addr(s0_x, s0_y, get_semaphore(SEM_K0_ACK));
    const uint64_t s1_ack_noc = get_noc_addr(s1_x, s1_y, get_semaphore(SEM_K1_ACK));
    const uint64_t k0_val_mcast = get_noc_multicast_addr(lo_x, lo_y, hi_x, hi_y, k0_val_addr);
    const uint64_t k1_val_mcast = get_noc_multicast_addr(lo_x, lo_y, hi_x, hi_y, k1_val_addr);

    // 1. Produce constant mask/scale tiles ONCE at kernel startup!
    cb_reserve_back(cb_mask, 3);
    uint16_t* mptr = reinterpret_cast<uint16_t*>(get_write_ptr(cb_mask));
    fill_partial_mask_tile(mptr + 0u * 1024u, (V_PARTIAL > 0u) ? V_PARTIAL : 32u);
    fill_partial_mask_tile(mptr + 1u * 1024u, (J_PARTIAL > 0u) ? J_PARTIAL : 32u);
    fill_partial_mask_tile(mptr + 2u * 1024u, 0u);
    asm volatile("" ::: "memory");
    cb_push_back(cb_mask, 3);

    cb_reserve_back(cb_scale, 1);
    fill_const_bf16_tile(reinterpret_cast<uint16_t*>(get_write_ptr(cb_scale)), 0x3F80u);
    asm volatile("" ::: "memory");
    cb_push_back(cb_scale, 1);

    cb_reserve_back(cb_qscale, 1);
    fill_const_bf16_tile(reinterpret_cast<uint16_t*>(get_write_ptr(cb_qscale)), static_cast<uint16_t>(SCALE_BF16));
    asm volatile("" ::: "memory");
    cb_push_back(cb_qscale, 1);

    const auto qv_acc = TensorAccessor(qv_a, qv_addr);
    const auto kv_acc = TensorAccessor(kv_a, kv_addr);
    const auto qj_acc = TensorAccessor(qj_a, qj_addr);
    const auto kj_acc = TensorAccessor(kj_a, kj_addr);

    const uint32_t total_q_tiles = q_v_tiles + (IS_JOINT ? q_j_tiles : 0u);
    const uint32_t total_k_tiles = k_v_tiles + (IS_JOINT ? k_j_tiles : 0u);
    const uint32_t total_groups  = NH * q_groups_head;
    constexpr uint32_t NUM_RECV  = MCAST_N - 1u;

    for (uint32_t g_idx = y; g_idx < total_groups; g_idx += NUM_ROWS) {
        const uint32_t h = g_idx / q_groups_head;
        const uint32_t g = g_idx % q_groups_head;
        const uint32_t q_chunk = g * MCAST_N + x;
        const bool active_q = (q_chunk < q_num_chunks);

        // Read Q chunk if active
        if (active_q) {
            cb_reserve_back(cb_q, Q_CHUNK_TILES);
            uint32_t q_ptr = get_write_ptr(cb_q);
            const uint32_t q_row_base = q_chunk * SQ_T;
            for (uint32_t r = 0; r < SQ_T; ++r) {
                const uint32_t tr = q_row_base + r;
                if (tr < q_v_tiles) {
                    const uint32_t tid0 = (h * q_v_tiles + tr) * DHT;
                    for (uint32_t d = 0; d < DHT; ++d) {
                        noc_async_read_page(tid0 + d, qv_acc, q_ptr);
                        q_ptr += TB;
                    }
                } else if (IS_JOINT && tr < total_q_tiles) {
                    const uint32_t tid0 = (h * q_j_tiles + (tr - q_v_tiles)) * DHT;
                    for (uint32_t d = 0; d < DHT; ++d) {
                        noc_async_read_page(tid0 + d, qj_acc, q_ptr);
                        q_ptr += TB;
                    }
                } else {
                    // Pad Q rows: read tile 0 so values are finite (never NaN)
                    for (uint32_t d = 0; d < DHT; ++d) {
                        noc_async_read_page(d, qv_acc, q_ptr);
                        q_ptr += TB;
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_q, Q_CHUNK_TILES);
        }

        // Stream all K chunks in lockstep across the row via 2-sender row NOC multicast!
        for (uint32_t kc = 0; kc < k_num_chunks; ++kc) {
            const uint32_t k_row_base = kc * SK_T;
            cb_reserve_back(cb_k, K_CHUNK_TILES);
            const uint32_t k_base = get_write_ptr(cb_k);

            if constexpr (MCAST_N == 1u) {
                // Single-core fallback (no mcast)
                for (uint32_t kt = 0; kt < SK_T; ++kt) {
                    const uint32_t tr = k_row_base + kt;
                    if (tr < k_v_tiles) {
                        const uint32_t tid0 = (h * k_v_stride_t + tr) * DHT;
                        for (uint32_t d = 0; d < DHT; ++d) {
                            noc_async_read_page(tid0 + d, kv_acc, k_base + (d * SK_T + kt) * TB);
                        }
                    } else if (IS_JOINT && tr < total_k_tiles) {
                        const uint32_t tid0 = (h * k_j_stride_t + (tr - k_v_tiles)) * DHT;
                        for (uint32_t d = 0; d < DHT; ++d) {
                            noc_async_read_page(tid0 + d, kj_acc, k_base + (d * SK_T + kt) * TB);
                        }
                    } else {
                        for (uint32_t d = 0; d < DHT; ++d) {
                            noc_async_read_page(d, kv_acc, k_base + (d * SK_T + kt) * TB);
                        }
                    }
                }
                noc_async_read_barrier();
            } else {
                if (x != 0u)          noc_semaphore_inc(s0_ack_noc, 1u);
                if (x != MCAST_N - 1u) noc_semaphore_inc(s1_ack_noc, 1u);

                if (x == 0u) {
                    // Sender 0: read d=0,1 into k_base + [0..2*SK_T-1]
                    for (uint32_t kt = 0; kt < SK_T; ++kt) {
                        const uint32_t tr = k_row_base + kt;
                        if (tr < k_v_tiles) {
                            const uint32_t tid0 = (h * k_v_stride_t + tr) * DHT;
                            noc_async_read_page(tid0 + 0u, kv_acc, k_base + (0u * SK_T + kt) * TB);
                            noc_async_read_page(tid0 + 1u, kv_acc, k_base + (1u * SK_T + kt) * TB);
                        } else if (IS_JOINT && tr < total_k_tiles) {
                            const uint32_t tid0 = (h * k_j_stride_t + (tr - k_v_tiles)) * DHT;
                            noc_async_read_page(tid0 + 0u, kj_acc, k_base + (0u * SK_T + kt) * TB);
                            noc_async_read_page(tid0 + 1u, kj_acc, k_base + (1u * SK_T + kt) * TB);
                        } else {
                            noc_async_read_page(0u, kv_acc, k_base + (0u * SK_T + kt) * TB);
                            noc_async_read_page(1u, kv_acc, k_base + (1u * SK_T + kt) * TB);
                        }
                    }
                    noc_async_read_barrier();
                    noc_semaphore_wait(k0_ack_ptr, NUM_RECV);
                    noc_semaphore_set(k0_ack_ptr, 0u);
                    const uint64_t dst_mcast = get_noc_multicast_addr(lo_x, lo_y, hi_x, hi_y, k_base);
                    noc_async_write_multicast(k_base, dst_mcast, HALF_K_BYTES, NUM_RECV);
                    noc_async_writes_flushed();
                    noc_semaphore_set_multicast(one_l1_addr, k0_val_mcast, NUM_RECV);
                    noc_semaphore_wait(k1_val_ptr, 1u);
                    noc_semaphore_set(k1_val_ptr, 0u);
                    noc_async_write_barrier();
                } else if (x == MCAST_N - 1u) {
                    // Sender 1: read d=2,3 into k_base + HALF_K_BYTES
                    const uint32_t k_half1 = k_base + HALF_K_BYTES;
                    for (uint32_t kt = 0; kt < SK_T; ++kt) {
                        const uint32_t tr = k_row_base + kt;
                        if (tr < k_v_tiles) {
                            const uint32_t tid0 = (h * k_v_stride_t + tr) * DHT;
                            noc_async_read_page(tid0 + 2u, kv_acc, k_half1 + (0u * SK_T + kt) * TB);
                            noc_async_read_page(tid0 + 3u, kv_acc, k_half1 + (1u * SK_T + kt) * TB);
                        } else if (IS_JOINT && tr < total_k_tiles) {
                            const uint32_t tid0 = (h * k_j_stride_t + (tr - k_v_tiles)) * DHT;
                            noc_async_read_page(tid0 + 2u, kj_acc, k_half1 + (0u * SK_T + kt) * TB);
                            noc_async_read_page(tid0 + 3u, kj_acc, k_half1 + (1u * SK_T + kt) * TB);
                        } else {
                            noc_async_read_page(2u, kv_acc, k_half1 + (0u * SK_T + kt) * TB);
                            noc_async_read_page(3u, kv_acc, k_half1 + (1u * SK_T + kt) * TB);
                        }
                    }
                    noc_async_read_barrier();
                    noc_semaphore_wait(k1_ack_ptr, NUM_RECV);
                    noc_semaphore_set(k1_ack_ptr, 0u);
                    const uint64_t dst_mcast = get_noc_multicast_addr(lo_x, lo_y, hi_x, hi_y, k_half1);
                    noc_async_write_multicast(k_half1, dst_mcast, HALF_K_BYTES, NUM_RECV);
                    noc_async_writes_flushed();
                    noc_semaphore_set_multicast(one_l1_addr, k1_val_mcast, NUM_RECV);
                    noc_semaphore_wait(k0_val_ptr, 1u);
                    noc_semaphore_set(k0_val_ptr, 0u);
                    noc_async_write_barrier();
                } else {
                    noc_semaphore_wait(k0_val_ptr, 1u);
                    noc_semaphore_set(k0_val_ptr, 0u);
                    noc_semaphore_wait(k1_val_ptr, 1u);
                    noc_semaphore_set(k1_val_ptr, 0u);
                }
            }

            cb_push_back(cb_k, K_CHUNK_TILES);
        }
    }
    noc_async_atomic_barrier();
}
