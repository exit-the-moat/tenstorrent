// SPDX-License-Identifier: Apache-2.0
// pfg_gu_gather_compute.cpp: Zero-Pack Direct-Gather pfg_gu compute (hardware tilize_block cb_rm -> bfp8 cb_a).
// CTAs: [KT, NT, GT_BLK, CMAX]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/tilize.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

#ifdef TRISC_MATH
#include "sfpi.h"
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
inline void bsd_gout2() {
    sfpi::vFloat g = sfpi::dst_reg[64];
#pragma GCC unroll 32
    for (int s = 0; s < 64; s++) sfpi::dst_reg[s] = sfpi::dst_reg[s] * g;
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
template <MathFidelity F, uint32_t TR = 0>
inline void mmfb_init(uint32_t in0, uint32_t in1, uint32_t ct, uint32_t rt, uint32_t kt) {
    state_configure(in1, in0, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, TR, ct, rt, kt)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, TR, ct, rt)));
}
template <MathFidelity F>
inline void mmfb(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct, uint32_t rt, uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, rt, kt)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, ct, rt)));
}

constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_ctl = 5, cb_sel = 7, cb_out = 16, cb_sb = 25, cb_dec = 26,
                   cb_sx = 27, cb_rm = 29;

inline uint32_t ctl_get(uint32_t idx) {
    uint32_t v = 0;
    UNPACK(({
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_local_cb_interface(cb_ctl).fifo_rd_ptr << 4);
        asm volatile("fence" ::: "memory");
        v = p[idx];
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, v);
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, v);
    }));
    MATH(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
    PACK(({ v = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId); }));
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

template <uint32_t KT>
inline void dec_col(CircularBuffer& cw, CircularBuffer& cs, CircularBuffer& csb, CircularBuffer& cd) {
    constexpr uint32_t NSO = (KT + 15) / 16;
    cs.wait_front(NSO);
    csb.reserve_back(NSO);
    pack_reconfig_data_format(cb_sb);
    reconfig_data_format_srca(cb_s);
    copy_tile_init(cb_s);
    for (uint32_t o = 0; o < NSO; o++) {
        tile_regs_acquire();
        copy_tile(cb_s, o, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sb);
        tile_regs_release();
    }
    csb.push_back(NSO);
    cs.pop_front(NSO);
    csb.wait_front(NSO);
    cd.reserve_back(KT);
    pack_reconfig_data_format(cb_dec);
    forced_exp(1);
    CircularBuffer csx(cb_sx);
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
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_dec);
        pack_tile(1, cb_dec);
        pack_tile(2, cb_dec);
        pack_tile(3, cb_dec);
        tile_regs_release();
        csx.pop_front(4);
        cw.pop_front(4);
    }
    forced_exp(0);
    cd.push_back(KT);
    csb.pop_front(NSO);
}

#ifdef PFG_LOFI
constexpr MathFidelity MF = MathFidelity::LoFi;
#elif defined(PFG_HIFI2)
constexpr MathFidelity MF = MathFidelity::HiFi2;
#else
constexpr MathFidelity MF = MathFidelity::HiFi3;
#endif

void kernel_main() {
    constexpr uint32_t KT      = get_compile_time_arg_val(0);
    constexpr uint32_t GT_BLK  = get_compile_time_arg_val(2);
    constexpr uint32_t CMAX    = get_compile_time_arg_val(3);
    constexpr uint32_t NSTRIPS = KT / GT_BLK;

    CircularBuffer cct(cb_ctl);
    cct.wait_front(1);
    const uint32_t nj = ctl_get(0);
    if (nj == 0) {
        cct.pop_front(1);
        return;
    }
    CircularBuffer cw(cb_w), cs(cb_s), cg(cb_g), cl(cb_sel), co(cb_out), csb(cb_sb), cd(cb_dec), ca(cb_a), crm(cb_rm);
    compute_kernel_hw_startup(cb_w, cb_sb);
    MATH((ckernel::sfpu::bs_lutmac_init()));
    cl.wait_front(16);

    bool have_a = false;
    for (uint32_t q = 0; q < nj; q++) {
        const uint32_t mt = ctl_get(1 + q);
        const uint32_t c = (mt >> 12) & 15;
        if ((mt >> 30) & 1) {
            if (have_a) ca.pop_front(CMAX * KT);
            have_a = false;
        }
        for (uint32_t col = 0; col < 2; col++) dec_col<KT>(cw, cs, csb, cd);
        cg.wait_front(1);
        cd.wait_front(2 * KT);
        if (!have_a) {
            reconfig_data_format_srca(cb_rm);
            pack_reconfig_data_format(cb_a);
            tilize_init(cb_rm, GT_BLK, cb_a);
            const uint32_t total_s = c * NSTRIPS;
            for (uint32_t s = 0; s < total_s; s++) {
                crm.wait_front(GT_BLK);
                ca.reserve_back(GT_BLK);
                tilize_block(cb_rm, GT_BLK, cb_a);
                ca.push_back(GT_BLK);
                crm.pop_front(GT_BLK);
            }
            if (c < CMAX) {
                ca.reserve_back((CMAX - c) * KT);
                ca.push_back((CMAX - c) * KT);
            }
            tilize_uninit(cb_rm, cb_a);
            ca.wait_front(CMAX * KT);
            MATH((ckernel::sfpu::bs_lutmac_init()));
            have_a = true;
        }
        pack_reconfig_data_format(cb_out);
        for (uint32_t r = 0; r < c; r++) {
            reconfig_data_format(cb_a, cb_dec);
            mmfb_init<MF, 1>(cb_dec, cb_a, 1, 2, KT);
            tile_regs_acquire();
            for (uint32_t k = 0; k < KT; k++) mmfb<MF>(cb_dec, cb_a, k, r * KT + k, 0, 1, 2, KT);
            transpose_dest_init<true, true>();
            transpose_dest<true, true>(0);
            transpose_dest<true, true>(1);
            reconfig_data_format_srca(cb_g);
            copy_tile_init(cb_g);
            copy_tile(cb_g, 0, 2);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout2, 0, VectorMode::RC_custom)));
            silu_tile_init();
            silu_tile(0);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            co.reserve_back(1);
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            co.push_back(1);
        }
        cd.pop_front(2 * KT);
        cg.pop_front(1);
    }
    if (have_a) ca.pop_front(CMAX * KT);
    cl.pop_front(16);
    cct.pop_front(1);
}
