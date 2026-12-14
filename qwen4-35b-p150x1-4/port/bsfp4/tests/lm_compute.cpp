// bsfp4 probe: SFPLOADMACRO LUT variants on one forced-exponent Bfp4 tile
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {
template <uint32_t MODE, uint32_t MADB, uint32_t STB, uint32_t MISC, uint32_t VD>
inline void lm() {
    if constexpr (MODE == 0) {
        sfpi::vLut16ss s01(1.0f, 1.0f), s23(1.0f, 1.0f), s45(2.0f, 4.0f);
        sfpi::vLut16ii i01(0.0f, 0.0f), i23(0.0f, 0.0f), i45(-2.0f, -8.0f);
        for (int s = 0; s < 32; s++) {
            sfpi::vFloat x = sfpi::dst_reg[s];
            sfpi::dst_reg[s] = sfpi::lut(x, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Retain);
        }
        return;
    }
    TTI_SFPLUTFP32(12, 6);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (MADB << 8) | 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (STB << 8) | 0);
    TTI_SFPCONFIG(0, 4, 0);
    TTI_SFPCONFIG(MISC, 8, 1);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(2.0f, 4.0f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(-2.0f, -8.0f);
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) {
        TTI_SFPLOADMACRO((0 << 2) | (VD & 3), 0, ADDR_MOD_6, (VD >> 2));
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
}
}  // namespace ckernel::sfpu
#endif
void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0), MADB = get_compile_time_arg_val(1), STB = get_compile_time_arg_val(2);
    constexpr uint32_t MISC = get_compile_time_arg_val(3), VD = get_compile_time_arg_val(4);
    compute_kernel_hw_startup(0, 16);
    copy_tile_init(0);
    UNPACK((cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(128)));
    UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(1)));
    UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));
    abs_tile_init();
    CircularBuffer ci(0), co(16);
    ci.wait_front(1);
    co.reserve_back(1);
    tile_regs_acquire();
    copy_tile(0, 0, 0);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::lm<MODE, MADB, STB, MISC, VD>, 0, VectorMode::RC_custom)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    ci.pop_front(1);
    co.push_back(1);
}
