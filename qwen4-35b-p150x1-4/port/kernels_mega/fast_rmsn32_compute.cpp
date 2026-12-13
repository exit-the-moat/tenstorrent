// 1-op 32-core (4x8) Interleaved-to-Interleaved RMSNorm Compute kernel (M<=32, H=2048, 2 tiles/core)
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t CB_X      = 0;
constexpr uint32_t CB_W      = 1;
constexpr uint32_t CB_ONES   = 2;
constexpr uint32_t CB_PART   = 3;
constexpr uint32_t CB_GATHER = 4;
constexpr uint32_t CB_RSQRT  = 5;
constexpr uint32_t CB_OUT    = 6;
constexpr uint32_t CB_SQ     = 7;

void kernel_main() {
    const uint32_t is_coord   = get_arg_val<uint32_t>(0);
    const uint32_t inv_h_bits = get_arg_val<uint32_t>(1);
    const uint32_t eps_bits   = get_arg_val<uint32_t>(2);

    binary_op_init_common(CB_X, CB_X, CB_SQ);
    cb_wait_front(CB_X, 2);
    cb_wait_front(CB_ONES, 1);

    // 1. x^2 for both tiles -> CB_SQ
    mul_tiles_init(CB_X, CB_X);
    cb_reserve_back(CB_SQ, 2);
    tile_regs_acquire();
    mul_tiles(CB_X, CB_X, 0, 0, 0);
    mul_tiles(CB_X, CB_X, 1, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_SQ);
    pack_tile(1, CB_SQ);
    tile_regs_release();
    cb_push_back(CB_SQ, 2);

    // 2. Row-reduce sum(x^2) across both tiles -> 1 partial tile in CB_PART
    cb_wait_front(CB_SQ, 2);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_ONES, CB_PART);
    cb_reserve_back(CB_PART, 1);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_ONES, 0, 0, 0);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_SQ, CB_ONES, 1, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_PART);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(CB_PART, 1);
    cb_pop_front(CB_SQ, 2);

    // 3. Coord core (0,0) sums 32 partial tiles (16 pairs) -> rsqrt(mean(x^2) + eps) -> CB_RSQRT
    if (is_coord) {
        cb_wait_front(CB_GATHER, 32);
        add_tiles_init(CB_GATHER, CB_GATHER, true);
        cb_reserve_back(CB_RSQRT, 1);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 32; i += 2) {
            add_tiles(CB_GATHER, CB_GATHER, i, i + 1, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_h_bits);
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_RSQRT);
        tile_regs_release();
        cb_push_back(CB_RSQRT, 1);
        cb_pop_front(CB_GATHER, 32);
    }

    // 4. All 32 cores: y = x * col_bcast(rsqrt) * row_bcast(w) -> CB_OUT
    cb_wait_front(CB_RSQRT, 1);
    cb_wait_front(CB_W, 2);

    mul_bcast_cols_init_short(CB_X, CB_RSQRT);
    cb_reserve_back(CB_SQ, 2);
    tile_regs_acquire();
    mul_tiles_bcast_cols(CB_X, CB_RSQRT, 0, 0, 0);
    mul_tiles_bcast_cols(CB_X, CB_RSQRT, 1, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_SQ);
    pack_tile(1, CB_SQ);
    tile_regs_release();
    cb_push_back(CB_SQ, 2);
    cb_pop_front(CB_RSQRT, 1);
    cb_pop_front(CB_X, 2);

    cb_wait_front(CB_SQ, 2);
    mul_bcast_rows_init_short(CB_SQ, CB_W);
    cb_reserve_back(CB_OUT, 2);
    tile_regs_acquire();
    mul_tiles_bcast_rows(CB_SQ, CB_W, 0, 0, 0);
    mul_tiles_bcast_rows(CB_SQ, CB_W, 1, 1, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_OUT);
    pack_tile(1, CB_OUT);
    tile_regs_release();
    cb_push_back(CB_OUT, 2);
    cb_pop_front(CB_SQ, 2);
    cb_pop_front(CB_W, 2);
    cb_pop_front(CB_ONES, 1);
}
