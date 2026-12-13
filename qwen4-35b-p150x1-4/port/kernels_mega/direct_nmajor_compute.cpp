// direct_nmajor_compute.cpp: Direct 16-core 1-hop N-major TRISC compute
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr uint32_t KT           = get_compile_time_arg_val(0);
    constexpr uint32_t NUM_LAYERS   = get_compile_time_arg_val(1);
    constexpr uint32_t BLK_K        = 32;
    constexpr uint32_t CHUNKS_PER_N = KT / BLK_K;

    const uint32_t n_cnt = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(1, 0, 16);
    matmul_init(0, 1, 0);
    cb_wait_front(0, KT);

    for (uint32_t L = 0; L < NUM_LAYERS; ++L) {
        for (uint32_t ni = 0; ni < n_cnt; ++ni) {
            tile_regs_acquire();
            for (uint32_t c = 0; c < CHUNKS_PER_N; ++c) {
                uint32_t k0 = c * BLK_K;
                cb_wait_front(1, BLK_K);
                for (uint32_t j = 0; j < BLK_K; ++j) {
                    matmul_tiles(0, 1, k0 + j, j, 0);
                }
                cb_pop_front(1, BLK_K);
            }
            tile_regs_commit();
            tile_regs_wait();
            cb_reserve_back(16, 1);
            pack_reconfig_data_format(16);
            pack_tile(0, 16);
            tile_regs_release();
            cb_push_back(16, 1);
        }
    }

    cb_pop_front(0, KT);
}
