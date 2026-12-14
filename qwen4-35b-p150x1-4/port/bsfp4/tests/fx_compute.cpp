// bsfp4 probe: Bfp4 tiles WITHOUT exponent section (512 B pages), unpacker 0 forced shared exponent 128
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr uint32_t FORCE = get_compile_time_arg_val(1);
    compute_kernel_hw_startup(0, 16);
    copy_tile_init(0);
    if constexpr (FORCE) {
        UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(1)));
        UNPACK((cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(128)));
    }
    CircularBuffer ci(0), co(16);
    for (uint32_t i = 0; i < N; i++) {
        ci.wait_front(1);
        co.reserve_back(1);
        tile_regs_acquire();
        copy_tile(0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        ci.pop_front(1);
        co.push_back(1);
    }
}
