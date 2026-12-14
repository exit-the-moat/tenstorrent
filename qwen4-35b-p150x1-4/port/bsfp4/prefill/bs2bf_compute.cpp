// SPDX-License-Identifier: Apache-2.0
// bs2bf_compute.cpp: On-device bsfp4 decoder -> exact g-scaled native BF4/BF8 packer!
// ACT=1 (gu): packs interleaved [gate_k, up_k] directly into cb_out (bfloat4_b or bfloat8_b)!
// ACT=0 (dn): packs [w_k] directly into cb_out (bfloat4_b or bfloat8_b)!
// CTAs: [KT, NT, ACT, NC, EP_N]; Per-core RTA: [me]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
namespace ckernel::sfpu {
inline void bs_lutmac_init() {
    TTI_SFPLUTFP32(12, 6);
    constexpr uint32_t simple_bits = 0;
    constexpr uint32_t mad_bits = 0x00 | 0x40 | (0 << 3) | (4 + 0);
    constexpr uint32_t round_bits = 0;
    constexpr uint32_t store_bits = 0x00 | 0x40 | (2 << 3) | 3;
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, (mad_bits << 8) | simple_bits);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
    TTI_SFPCONFIG(0, 4, 0);
    TTI_SFPCONFIG(0x110, 8, 1);
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
}
inline void bs_lut4_mac() {
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(2.0f, 4.0f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(-2.0f, -8.0f);
#pragma GCC unroll 64
    for (int s = 0; s < 128; s++) {
        TTI_SFPLOADMACRO((0 << 2) | 3, 0, ADDR_MOD_6, 0);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
}
template <int NTILES>
inline void bsd_gout_s(uint32_t g_bits) {
    const sfpi::vFloat g = Converter::as_float(g_bits);
    constexpr int NVEC = NTILES * 32;
#pragma GCC unroll 32
    for (int s = 0; s < NVEC; s++) sfpi::dst_reg[s] = sfpi::dst_reg[s] * g;
}
}  // namespace ckernel::sfpu
#endif

template <MathFidelity F, uint32_t TR = 0>
inline void mmf_init(uint32_t in0, uint32_t in1) {
    state_configure(in1, in0, __builtin_LINE());
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, TR)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, TR)));
}
template <MathFidelity F>
inline void mmf(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst)));
}

constexpr uint32_t cb_w = 0, cb_s = 1, cb_g = 3, cb_sel = 7, cb_out = 16, cb_sb = 25, cb_sx = 27;

inline uint32_t read_g_bits() {
    uint32_t v = 0;
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_g).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        v = p[0];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, v);
    }));
    MATH(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    return v;
}

inline void forced_exp(uint32_t on) {
    UNPACK((TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK)));
    if (on) {
        UNPACK((cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(128)));
    }
    UNPACK((cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(on)));
    UNPACK((TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG)));
}

void kernel_main() {
    constexpr uint32_t KT   = get_compile_time_arg_val(0);
    constexpr uint32_t NT   = get_compile_time_arg_val(1);
    constexpr uint32_t ACT  = get_compile_time_arg_val(2);
    constexpr uint32_t NC   = get_compile_time_arg_val(3);
    constexpr uint32_t EP_N = get_compile_time_arg_val(4);

    constexpr uint32_t E         = 256;
    constexpr uint32_t E_LOC     = E / EP_N;
    constexpr uint32_t NCOL      = ACT ? 2 : 1;
    constexpr uint32_t NJ_PER_E  = ACT ? (NT / 2) : NT;
    constexpr uint32_t NJ_TOT    = E_LOC * NJ_PER_E;
    constexpr uint32_t NSO       = (KT + 15) / 16;
    constexpr uint32_t OUT_TILES = NCOL * KT;

    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t j0 = (me * NJ_TOT) / NC;
    const uint32_t j1 = ((me + 1) * NJ_TOT) / NC;
    if (j0 >= j1) return;

    CircularBuffer cw(cb_w), cs(cb_s), cg(cb_g), cl(cb_sel), co(cb_out), csb(cb_sb), csx(cb_sx);
    compute_kernel_hw_startup(cb_sb, cb_sel);
    MATH((ckernel::sfpu::bs_lutmac_init()));
    cl.wait_front(16);

    for (uint32_t j = j0; j < j1; j++) {
        cg.wait_front(1);
        const uint32_t g_bits = read_g_bits();
        cg.pop_front(1);

        co.reserve_back(OUT_TILES);
        for (uint32_t col = 0; col < NCOL; col++) {
            cs.wait_front(NSO);
            csb.reserve_back(NSO);
            pack_reconfig_data_format(cb_sb);
            reconfig_data_format_srca(cb_s);
            copy_tile_init(cb_s);
            tile_regs_acquire();
            for (uint32_t o = 0; o < NSO; o++) copy_tile(cb_s, o, o);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t o = 0; o < NSO; o++) pack_tile(o, cb_sb);
            tile_regs_release();
            csb.push_back(NSO);
            cs.pop_front(NSO);
            csb.wait_front(NSO);

            forced_exp(1);
            for (uint32_t c0 = 0; c0 < KT; c0 += 4) {
                const uint32_t sb_i = c0 / 16, sel0 = c0 % 16;
                tile_regs_acquire();
                reconfig_data_format(cb_sel, cb_sb);
                mmf_init<MathFidelity::LoFi, 1>(cb_sb, cb_sel);
                mmf<MathFidelity::LoFi>(cb_sb, cb_sel, sb_i, sel0 + 0, 0);
                mmf<MathFidelity::LoFi>(cb_sb, cb_sel, sb_i, sel0 + 1, 1);
                mmf<MathFidelity::LoFi>(cb_sb, cb_sel, sb_i, sel0 + 2, 2);
                mmf<MathFidelity::LoFi>(cb_sb, cb_sel, sb_i, sel0 + 3, 3);
                tile_regs_commit();
                csx.reserve_back(4);
                pack_reconfig_data_format(cb_sx);
                tile_regs_wait();
                pack_tile(0, cb_sx);
                pack_tile(1, cb_sx);
                pack_tile(2, cb_sx);
                pack_tile(3, cb_sx);
                tile_regs_release();
                csx.push_back(4);

                cw.wait_front(4);
                tile_regs_acquire();
                reconfig_data_format_srca(cb_w);
                copy_tile_init(cb_w);
                copy_tile(cb_w, 0, 0);
                copy_tile(cb_w, 1, 1);
                copy_tile(cb_w, 2, 2);
                copy_tile(cb_w, 3, 3);
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_lut4_mac, 0, VectorMode::RC_custom)));
                csx.wait_front(4);
                reconfig_data_format_srcb(cb_sx);
                mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx);
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx, 0, 0);
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx, 1, 1);
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx, 2, 2);
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx, 3, 3);
                // Bake expert global scale g directly into FP32 DEST before quantizing to BF4/BF8!
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout_s<4>, 0, VectorMode::RC_custom, g_bits)));
                tile_regs_commit();
                pack_reconfig_data_format(cb_out);
                tile_regs_wait();
                if constexpr (ACT == 1) {
                    pack_tile<true>(0, cb_out, 2 * (c0 + 0) + col);
                    pack_tile<true>(1, cb_out, 2 * (c0 + 1) + col);
                    pack_tile<true>(2, cb_out, 2 * (c0 + 2) + col);
                    pack_tile<true>(3, cb_out, 2 * (c0 + 3) + col);
                } else {
                    pack_tile<true>(0, cb_out, c0 + 0);
                    pack_tile<true>(1, cb_out, c0 + 1);
                    pack_tile<true>(2, cb_out, c0 + 2);
                    pack_tile<true>(3, cb_out, c0 + 3);
                }
                tile_regs_release();
                csx.pop_front(4);
                cw.pop_front(4);
            }
            forced_exp(0);
            csb.pop_front(NSO);
        }
        co.push_back(OUT_TILES);
    }
    cl.pop_front(16);
}
