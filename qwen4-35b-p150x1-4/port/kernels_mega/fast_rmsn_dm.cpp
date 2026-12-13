// fast_rmsn_dm.cpp: 1-op 64-core custom RMSNorm DM for [1, 1, M<=8, 2048] (L1 interleaved -> L1 interleaved)
// Zero resharding overhead! (~3-4 us vs 22.56 us 1-core ttnn.rms_norm -> saves ~228 us/step on DFlash2!)
//   64 cores (0..7, 0..7): core m (0..63) owns tile m (32 cols of H=2048).
//   NCRISC: reads tile m of x (L1 interleaved) into cb_x (0) and tile m of w (DRAM/L1) into cb_w (1).
//   BRISC:  gathers 8x fp32 partial sum-of-squares (32 B) from all 64 cores onto core (0,0),
//           core (0,0) reduces 64 partials -> computes 8x inv_rms = rsqrt(ss/2048 + eps) ->
//           multicasts 32 B of inv_rms to all 64 cores -> writes output tile m from cb_out (16) to L1!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t ROLE     = get_compile_time_arg_val(0);  // 0=NCRISC, 1=BRISC
    constexpr uint32_t M_ROWS   = get_compile_time_arg_val(1);  // 1..8
    constexpr uint32_t W_DRAM   = get_compile_time_arg_val(2);  // 1=DRAM, 0=L1
    constexpr uint32_t BF_PAGE  = 2048;

    const uint32_t x_addr   = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr   = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t c0_x     = get_common_arg_val<uint32_t>(3);
    const uint32_t c0_y     = get_common_arg_val<uint32_t>(4);
    const uint32_t mc_x0    = get_common_arg_val<uint32_t>(5);
    const uint32_t mc_y0    = get_common_arg_val<uint32_t>(6);
    const uint32_t mc_x1    = get_common_arg_val<uint32_t>(7);
    const uint32_t mc_y1    = get_common_arg_val<uint32_t>(8);

    const uint32_t m = get_arg_val<uint32_t>(0);  // 0..63

#if defined(COMPILE_FOR_NCRISC)
    const InterleavedAddrGenFast<false> x_gen = {
        .bank_base_address = x_addr, .page_size = BF_PAGE, .data_format = DataFormat::Float16_b,
    };
    cb_reserve_back(0, 1);
    noc_async_read_tile(m, x_gen, get_write_ptr(0));

    if constexpr (W_DRAM == 1) {
        const InterleavedAddrGenFast<true> w_gen = {
            .bank_base_address = w_addr, .page_size = BF_PAGE, .data_format = DataFormat::Float16_b,
        };
        cb_reserve_back(1, 1);
        noc_async_read_tile(m, w_gen, get_write_ptr(1));
    } else {
        const InterleavedAddrGenFast<false> w_gen = {
            .bank_base_address = w_addr, .page_size = BF_PAGE, .data_format = DataFormat::Float16_b,
        };
        cb_reserve_back(1, 1);
        noc_async_read_tile(m, w_gen, get_write_ptr(1));
    }
    noc_async_read_barrier();
    cb_push_back(0, 1);
    cb_push_back(1, 1);
#elif defined(COMPILE_FOR_BRISC)
    // Wait for TRISC to compute partial sum-of-squares (8 fp32 values in cb_ss=2)
    cb_wait_front(2, 1);
    uint32_t ss_ptr = get_read_ptr(2);
    uint32_t red_base = get_write_ptr(3);  // cb_red (3): 64 * 32 B = 2048 B on core (0,0)
    uint32_t inv_ptr  = get_write_ptr(4);  // cb_inv (4): 32 B inv_rms on all 64 cores

    uint32_t sem_arr = get_semaphore(0);
    uint32_t sem_rel = get_semaphore(1);

    if (m > 0) {
        noc_async_write(ss_ptr, get_noc_addr(c0_x, c0_y, red_base + m * 32), 32);
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem_arr), 1);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rel), 1);
    } else {
        // Core 0 copies its own partial into slot 0, waits for 63 peers, reduces & multicasts inv_rms
        volatile tt_l1_ptr float* src = reinterpret_cast<volatile tt_l1_ptr float*>(ss_ptr);
        volatile tt_l1_ptr float* dst = reinterpret_cast<volatile tt_l1_ptr float*>(red_base);
        for (uint32_t r = 0; r < M_ROWS; ++r) dst[r] = src[r];
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_arr), 63);
        invalidate_l1_cache();

        volatile tt_l1_ptr float* inv = reinterpret_cast<volatile tt_l1_ptr float*>(inv_ptr);
        for (uint32_t r = 0; r < M_ROWS; ++r) {
            float sum = 0.0f;
            for (uint32_t c = 0; c < 64; ++c) sum += dst[c * 8 + r];
            float v = sum * (1.0f / 2048.0f) + 1e-5f;
            // Fast 1/sqrt(v) via Newton-Raphson on Quake seed
            union { float f; uint32_t u; } y = { v };
            y.u = 0x5f3759dfu - (y.u >> 1);
            y.f = y.f * (1.5f - 0.5f * v * y.f * y.f);
            y.f = y.f * (1.5f - 0.5f * v * y.f * y.f);
            inv[r] = y.f;
        }
        uint64_t mc_data = (noc_index == 0)
            ? get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, inv_ptr)
            : get_noc_multicast_addr(mc_x1, mc_y1, mc_x0, mc_y0, inv_ptr);
        noc_async_write_multicast(inv_ptr, mc_data, 32, 63);
        volatile tt_l1_ptr uint32_t* rel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rel);
        *rel = 1;
        uint64_t mc_sem = (noc_index == 0)
            ? get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, sem_rel)
            : get_noc_multicast_addr(mc_x1, mc_y1, mc_x0, mc_y0, sem_rel);
        noc_semaphore_set_multicast(sem_rel, mc_sem, 63);
        noc_async_write_barrier();
    }
    cb_pop_front(2, 1);
    cb_reserve_back(4, 1);
    cb_push_back(4, 1);

    // Write normalized tile m from cb_out (16) to L1 interleaved
    const InterleavedAddrGenFast<false> out_gen = {
        .bank_base_address = out_addr, .page_size = BF_PAGE, .data_format = DataFormat::Float16_b,
    };
    cb_wait_front(16, 1);
    noc_async_write_tile(m, out_gen, get_read_ptr(16));
    noc_async_write_barrier();
    cb_pop_front(16, 1);
#endif
}
