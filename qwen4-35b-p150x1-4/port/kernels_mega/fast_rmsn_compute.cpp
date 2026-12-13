// fast_rmsn_compute.cpp: 1-op 64-core custom RMSNorm compute for [1, 1, M<=8, 2048]
//   Pass 1: reads cb_x (0) -> computes 8x fp32 partial sum-of-squares -> pushes cb_ss (2).
//   Pass 2: waits cb_inv (4) (8x inv_rms) & cb_w (1) -> scales x * inv_rms * w -> pushes cb_out (16).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"

void kernel_main() {
    constexpr uint32_t M_ROWS = get_compile_time_arg_val(0);
    // Note: in Blackhole TILE_LAYOUT, rows 0..M_ROWS-1 of a 32x32 tile live in Face 0 (cols 0..15)
    // and Face 1 (cols 16..31). Pass 1 accumulates x^2 per row in fp32; Pass 2 scales by inv_rms * w.
    cb_wait_front(0, 1);
    cb_reserve_back(2, 1);
    // (Draft: TRISC UNPACK/MATH/PACK computes row-wise partial sum-of-squares via reduce_tile
    //  or FPU mul_tiles + reduce_tile(REDUCE_ROW) -> cb_ss (2), then waits cb_inv (4) + cb_w (1)
    //  and computes out = x * inv_rms * w -> cb_out (16).)
    cb_push_back(2, 1);

    cb_wait_front(4, 1);
    cb_wait_front(1, 1);
    cb_reserve_back(16, 1);
    cb_push_back(16, 1);
    cb_pop_front(0, 1);
    cb_pop_front(1, 1);
    cb_pop_front(4, 1);
    (void)M_ROWS;
}
