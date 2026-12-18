// SPDX-License-Identifier: Apache-2.0
// qi21_fa_bf8_writer.cpp: 110-core Blackhole Non-Causal HD=128 bfloat8_b FlashAttention NCRISC (NOC_1).
//   - Streams V in parallel with BRISC's K stream via 2-sender row NOC_1 multicast!
//   - x == 0 reads V[kt=0..SK_T/2-1, 0..3] (contiguous half), x == MCAST_N-1 reads V[kt=SK_T/2..SK_T-1, 0..3] (contiguous half).
//   - Supports V_HEAD_OFF for packed KV buffers [1, 2*NH, S, 128] where V starts at head V_HEAD_OFF.
//   - Writes normalized O rows (bf8 or bf16) directly to Ov and Oj (or single O when IS_JOINT == 0).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t SQ_T        = get_compile_time_arg_val(0);
    constexpr uint32_t SK_T        = get_compile_time_arg_val(1);
    constexpr uint32_t NH          = get_compile_time_arg_val(2);
    constexpr uint32_t IS_JOINT    = get_compile_time_arg_val(3);
    constexpr uint32_t MCAST_N     = get_compile_time_arg_val(4);  // 11
    constexpr uint32_t NUM_ROWS    = get_compile_time_arg_val(5);  // 10
    constexpr uint32_t CONCAT_OUT  = get_compile_time_arg_val(6);  // 1 => [1,1,Nq,NH*128]
    constexpr uint32_t OUT_BF8     = get_compile_time_arg_val(7);  // 1 => bfloat8_b output
    constexpr uint32_t V_HEAD_OFF  = get_compile_time_arg_val(8);  // 0 for separate V, NH for packed KV

    constexpr auto vv_a = TensorAccessorArgs<9>();
    constexpr auto ov_a = TensorAccessorArgs<vv_a.next_compile_time_args_offset()>();
    constexpr auto vj_a = TensorAccessorArgs<ov_a.next_compile_time_args_offset()>();
    constexpr auto oj_a = TensorAccessorArgs<vj_a.next_compile_time_args_offset()>();

    const uint32_t vv_addr        = get_common_arg_val<uint32_t>(0);
    const uint32_t ov_addr        = get_common_arg_val<uint32_t>(1);
    const uint32_t vj_addr        = get_common_arg_val<uint32_t>(2);
    const uint32_t oj_addr        = get_common_arg_val<uint32_t>(3);
    const uint32_t q_v_tiles      = get_common_arg_val<uint32_t>(4);
    const uint32_t k_v_tiles      = get_common_arg_val<uint32_t>(5);
    const uint32_t q_j_tiles      = get_common_arg_val<uint32_t>(6);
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
    constexpr uint32_t OUT_TB = OUT_BF8 ? 1088u : 2048u;  // bf8 or bf16 tile bytes
    constexpr uint32_t SK_HALF = SK_T / 2u;
    constexpr uint32_t V_CHUNK_TILES = SK_T * DHT;
    constexpr uint32_t HALF_V_BYTES  = (SK_HALF * DHT) * TB;

    constexpr uint32_t cb_v   = 2;
    constexpr uint32_t cb_out = 16;

    constexpr uint32_t SEM_V0_ACK = 4;
    constexpr uint32_t SEM_V0_VAL = 5;
    constexpr uint32_t SEM_V1_ACK = 6;
    constexpr uint32_t SEM_V1_VAL = 7;
    constexpr uint32_t SEM_ONE    = 8;

    volatile tt_l1_ptr uint32_t* v0_ack_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_V0_ACK));
    volatile tt_l1_ptr uint32_t* v0_val_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_V0_VAL));
    volatile tt_l1_ptr uint32_t* v1_ack_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_V1_ACK));
    volatile tt_l1_ptr uint32_t* v1_val_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_V1_VAL));
    const uint32_t v0_val_addr = get_semaphore(SEM_V0_VAL);
    const uint32_t v1_val_addr = get_semaphore(SEM_V1_VAL);
    const uint32_t one_l1_addr = get_semaphore(SEM_ONE);

    const uint64_t s0_ack_noc = get_noc_addr(s0_x, s0_y, get_semaphore(SEM_V0_ACK));
    const uint64_t s1_ack_noc = get_noc_addr(s1_x, s1_y, get_semaphore(SEM_V1_ACK));
    // CRITICAL: Blackhole NOC_1 multicast requires swapped (hi_x, hi_y, lo_x, lo_y)!
    const uint64_t v0_val_mcast = get_noc_multicast_addr(hi_x, hi_y, lo_x, lo_y, v0_val_addr);
    const uint64_t v1_val_mcast = get_noc_multicast_addr(hi_x, hi_y, lo_x, lo_y, v1_val_addr);

    const auto vv_acc = TensorAccessor(vv_a, vv_addr);
    const auto ov_acc = TensorAccessor(ov_a, ov_addr);
    const auto vj_acc = TensorAccessor(vj_a, vj_addr);
    const auto oj_acc = TensorAccessor(oj_a, oj_addr);

    const uint32_t total_q_tiles = q_v_tiles + (IS_JOINT ? q_j_tiles : 0u);
    const uint32_t total_k_tiles = k_v_tiles + (IS_JOINT ? k_j_tiles : 0u);
    const uint32_t total_groups  = NH * q_groups_head;
    constexpr uint32_t NUM_RECV  = MCAST_N - 1u;

    for (uint32_t g_idx = y; g_idx < total_groups; g_idx += NUM_ROWS) {
        const uint32_t h = g_idx / q_groups_head;
        const uint32_t g = g_idx % q_groups_head;
        const uint32_t q_chunk = g * MCAST_N + x;
        const bool active_q = (q_chunk < q_num_chunks);

        // Stream all V chunks in lockstep across the row via 2-sender row NOC_1 multicast!
        for (uint32_t kc = 0; kc < k_num_chunks; ++kc) {
            const uint32_t k_row_base = kc * SK_T;
            cb_reserve_back(cb_v, V_CHUNK_TILES);
            const uint32_t v_base = get_write_ptr(cb_v);

            if constexpr (MCAST_N == 1u) {
                uint32_t v_ptr = v_base;
                for (uint32_t kt = 0; kt < SK_T; ++kt) {
                    const uint32_t tr = k_row_base + kt;
                    if (tr < k_v_tiles) {
                        const uint32_t tid0 = ((h + V_HEAD_OFF) * k_v_stride_t + tr) * DHT;
                        for (uint32_t d = 0; d < DHT; ++d) {
                            noc_async_read_page(tid0 + d, vv_acc, v_ptr);
                            v_ptr += TB;
                        }
                    } else if (IS_JOINT && tr < total_k_tiles) {
                        const uint32_t tid0 = (h * k_j_stride_t + (tr - k_v_tiles)) * DHT;
                        for (uint32_t d = 0; d < DHT; ++d) {
                            noc_async_read_page(tid0 + d, vj_acc, v_ptr);
                            v_ptr += TB;
                        }
                    } else {
                        for (uint32_t d = 0; d < DHT; ++d) {
                            noc_async_read_page(d, vv_acc, v_ptr);
                            v_ptr += TB;
                        }
                    }
                }
                noc_async_read_barrier();
            } else {
                if (x != 0u)           noc_semaphore_inc(s0_ack_noc, 1u);
                if (x != MCAST_N - 1u) noc_semaphore_inc(s1_ack_noc, 1u);

                if (x == 0u) {
                    // Sender 0: read kt = 0 .. SK_HALF - 1 into v_base
                    uint32_t v_ptr = v_base;
                    for (uint32_t kt = 0; kt < SK_HALF; ++kt) {
                        const uint32_t tr = k_row_base + kt;
                        if (tr < k_v_tiles) {
                            const uint32_t tid0 = ((h + V_HEAD_OFF) * k_v_stride_t + tr) * DHT;
                            for (uint32_t d = 0; d < DHT; ++d) {
                                noc_async_read_page(tid0 + d, vv_acc, v_ptr);
                                v_ptr += TB;
                            }
                        } else if (IS_JOINT && tr < total_k_tiles) {
                            const uint32_t tid0 = (h * k_j_stride_t + (tr - k_v_tiles)) * DHT;
                            for (uint32_t d = 0; d < DHT; ++d) {
                                noc_async_read_page(tid0 + d, vj_acc, v_ptr);
                                v_ptr += TB;
                            }
                        } else {
                            for (uint32_t d = 0; d < DHT; ++d) {
                                noc_async_read_page(d, vv_acc, v_ptr);
                                v_ptr += TB;
                            }
                        }
                    }
                    noc_async_read_barrier();
                    noc_semaphore_wait(v0_ack_ptr, NUM_RECV);
                    noc_semaphore_set(v0_ack_ptr, 0u);
                    const uint64_t dst_mcast = get_noc_multicast_addr(hi_x, hi_y, lo_x, lo_y, v_base);
                    noc_async_write_multicast(v_base, dst_mcast, HALF_V_BYTES, NUM_RECV);
                    noc_async_writes_flushed();
                    noc_semaphore_set_multicast(one_l1_addr, v0_val_mcast, NUM_RECV);
                    noc_semaphore_wait(v1_val_ptr, 1u);
                    noc_semaphore_set(v1_val_ptr, 0u);
                    noc_async_write_barrier();
                } else if (x == MCAST_N - 1u) {
                    // Sender 1: read kt = SK_HALF .. SK_T - 1 into v_base + HALF_V_BYTES
                    const uint32_t v_half1 = v_base + HALF_V_BYTES;
                    uint32_t v_ptr = v_half1;
                    for (uint32_t kt = SK_HALF; kt < SK_T; ++kt) {
                        const uint32_t tr = k_row_base + kt;
                        if (tr < k_v_tiles) {
                            const uint32_t tid0 = ((h + V_HEAD_OFF) * k_v_stride_t + tr) * DHT;
                            for (uint32_t d = 0; d < DHT; ++d) {
                                noc_async_read_page(tid0 + d, vv_acc, v_ptr);
                                v_ptr += TB;
                            }
                        } else if (IS_JOINT && tr < total_k_tiles) {
                            const uint32_t tid0 = (h * k_j_stride_t + (tr - k_v_tiles)) * DHT;
                            for (uint32_t d = 0; d < DHT; ++d) {
                                noc_async_read_page(tid0 + d, vj_acc, v_ptr);
                                v_ptr += TB;
                            }
                        } else {
                            for (uint32_t d = 0; d < DHT; ++d) {
                                noc_async_read_page(d, vv_acc, v_ptr);
                                v_ptr += TB;
                            }
                        }
                    }
                    noc_async_read_barrier();
                    noc_semaphore_wait(v1_ack_ptr, NUM_RECV);
                    noc_semaphore_set(v1_ack_ptr, 0u);
                    const uint64_t dst_mcast = get_noc_multicast_addr(hi_x, hi_y, lo_x, lo_y, v_half1);
                    noc_async_write_multicast(v_half1, dst_mcast, HALF_V_BYTES, NUM_RECV);
                    noc_async_writes_flushed();
                    noc_semaphore_set_multicast(one_l1_addr, v1_val_mcast, NUM_RECV);
                    noc_semaphore_wait(v0_val_ptr, 1u);
                    noc_semaphore_set(v0_val_ptr, 0u);
                    noc_async_write_barrier();
                } else {
                    noc_semaphore_wait(v0_val_ptr, 1u);
                    noc_semaphore_set(v0_val_ptr, 0u);
                    noc_semaphore_wait(v1_val_ptr, 1u);
                    noc_semaphore_set(v1_val_ptr, 0u);
                }
            }

            cb_push_back(cb_v, V_CHUNK_TILES);
        }

        // Write normalized O chunk (SQ_T rows of DHT=4 tiles each, streamed 2 rows = 8 tiles at a time)
        if (active_q) {
            const uint32_t q_row_base = q_chunk * SQ_T;
            for (uint32_t r0 = 0; r0 < SQ_T; r0 += 2u) {
                cb_wait_front(cb_out, 2u * DHT);
                uint32_t o_ptr = get_read_ptr(cb_out);
                for (uint32_t dr = 0; dr < 2u; ++dr) {
                    const uint32_t tr = q_row_base + r0 + dr;
                    if (tr < q_v_tiles) {
                        const uint32_t tid0 = CONCAT_OUT ? (tr * (NH * DHT) + h * DHT) : ((h * q_v_tiles + tr) * DHT);
                        for (uint32_t d = 0; d < DHT; ++d) {
                            noc_async_write_page(tid0 + d, ov_acc, o_ptr);
                            o_ptr += OUT_TB;
                        }
                    } else if (IS_JOINT && tr < total_q_tiles) {
                        const uint32_t tid0 = (h * q_j_tiles + (tr - q_v_tiles)) * DHT;
                        for (uint32_t d = 0; d < DHT; ++d) {
                            noc_async_write_page(tid0 + d, oj_acc, o_ptr);
                            o_ptr += OUT_TB;
                        }
                    } else {
                        o_ptr += DHT * OUT_TB;
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(cb_out, 2u * DHT);
            }
        }
    }
    noc_async_atomic_barrier();
}
