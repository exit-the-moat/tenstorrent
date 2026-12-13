// 1-op 32-core (4x8) Interleaved-to-Interleaved RMSNorm DM kernel (M<=32, H=2048, 2 tiles/core)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CB_X      = 0; // 2 bf16 tiles
constexpr uint32_t CB_W      = 1; // 2 bf16 tiles
constexpr uint32_t CB_ONES   = 2; // 1 bf16 tile of 1.0f
constexpr uint32_t CB_PART   = 3; // 1 bf16 partial sum-of-squares tile
constexpr uint32_t CB_GATHER = 4; // 32 bf16 tiles on coord core (0,0)
constexpr uint32_t CB_RSQRT  = 5; // 1 bf16 rsqrt tile
constexpr uint32_t CB_OUT    = 6; // 2 bf16 output tiles
constexpr uint32_t TILE_B    = 2048;

void kernel_main() {
    constexpr uint32_t IS_WRITER = get_compile_time_arg_val(0);
    constexpr auto x_a = TensorAccessorArgs<1>();
    constexpr auto w_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();

    const uint32_t core_id  = get_arg_val<uint32_t>(0);
    const uint32_t x_addr   = get_arg_val<uint32_t>(1);
    const uint32_t w_addr   = get_arg_val<uint32_t>(2);
    const uint32_t o_addr   = get_arg_val<uint32_t>(3);
    const uint32_t coord_x  = get_arg_val<uint32_t>(4);
    const uint32_t coord_y  = get_arg_val<uint32_t>(5);
    const uint32_t m_x0     = get_arg_val<uint32_t>(6);
    const uint32_t m_y0     = get_arg_val<uint32_t>(7);
    const uint32_t m_x1     = get_arg_val<uint32_t>(8);
    const uint32_t m_y1     = get_arg_val<uint32_t>(9);

    const uint32_t t0 = core_id * 2;
    const bool is_coord = (core_id == 0);

    if constexpr (IS_WRITER == 0) {
        const auto xT = TensorAccessor(x_a, x_addr, TILE_B);
        const auto wT = TensorAccessor(w_a, w_addr, TILE_B);

        cb_reserve_back(CB_X, 2);
        const uint32_t px = get_write_ptr(CB_X);
        noc_async_read(xT.get_noc_addr(t0),     px,          TILE_B);
        noc_async_read(xT.get_noc_addr(t0 + 1), px + TILE_B, TILE_B);

        cb_reserve_back(CB_W, 2);
        const uint32_t pw = get_write_ptr(CB_W);
        noc_async_read(wT.get_noc_addr(t0),     pw,          TILE_B);
        noc_async_read(wT.get_noc_addr(t0 + 1), pw + TILE_B, TILE_B);

        cb_reserve_back(CB_ONES, 1);
        volatile tt_l1_ptr uint32_t* p1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_ONES));
        for (uint32_t i = 0; i < 512; ++i) p1[i] = 0x3f803f80u;
        cb_push_back(CB_ONES, 1);

        noc_async_read_barrier();
        cb_push_back(CB_X, 2);
        cb_push_back(CB_W, 2);
    } else {
        const uint32_t sem_arr_addr = get_semaphore(0);
        const uint32_t sem_rel_addr = get_semaphore(1);
        volatile tt_l1_ptr uint32_t* sem_arr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr_addr);
        volatile tt_l1_ptr uint32_t* sem_rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rel_addr);

        if (is_coord) {
            cb_reserve_back(CB_GATHER, 32);
        }
        const uint32_t gather_base = get_write_ptr(CB_GATHER);
        const uint32_t rsqrt_base  = get_write_ptr(CB_RSQRT);

        cb_wait_front(CB_PART, 1);
        const uint32_t p_part = get_read_ptr(CB_PART);
        const uint64_t dst_noc = get_noc_addr(coord_x, coord_y, gather_base + core_id * TILE_B);
        noc_async_write(p_part, dst_noc, TILE_B);
        noc_async_write_barrier();
        cb_pop_front(CB_PART, 1);

        if (is_coord) {
            noc_semaphore_wait(sem_arr, 31);
            *sem_arr = 0;
            cb_push_back(CB_GATHER, 32);

            cb_wait_front(CB_RSQRT, 1);
            const uint32_t p_rsq = get_read_ptr(CB_RSQRT);
            const uint64_t m_dst = (noc_index == 1)
                ? get_noc_multicast_addr(m_x1, m_y1, m_x0, m_y0, rsqrt_base)
                : get_noc_multicast_addr(m_x0, m_y0, m_x1, m_y1, rsqrt_base);
            noc_async_write_multicast(p_rsq, m_dst, TILE_B, 31);
            noc_async_write_barrier();
            *sem_rel = 1;
            const uint64_t m_sem = (noc_index == 1)
                ? get_noc_multicast_addr(m_x1, m_y1, m_x0, m_y0, sem_rel_addr)
                : get_noc_multicast_addr(m_x0, m_y0, m_x1, m_y1, sem_rel_addr);
            noc_semaphore_set_multicast(sem_rel_addr, m_sem, 31);
            noc_async_write_barrier();
        } else {
            noc_semaphore_inc(get_noc_addr(coord_x, coord_y, sem_arr_addr), 1);
            cb_reserve_back(CB_RSQRT, 1);
            noc_semaphore_wait(sem_rel, 1);
            *sem_rel = 0;
            cb_push_back(CB_RSQRT, 1);
        }

        const auto oT = TensorAccessor(o_a, o_addr, TILE_B);
        cb_wait_front(CB_OUT, 2);
        const uint32_t po = get_read_ptr(CB_OUT);
        noc_async_write(po,          oT.get_noc_addr(t0),     TILE_B);
        noc_async_write(po + TILE_B, oT.get_noc_addr(t0 + 1), TILE_B);
        noc_async_write_barrier();
        cb_pop_front(CB_OUT, 2);
    }
}
