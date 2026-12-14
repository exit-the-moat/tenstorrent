// SPDX-License-Identifier: Apache-2.0
// bsfp4 ExpertMMVFSQ4 compute (Q4_DF2_MOE_FS=1):
//   K-split P1 (KT=32) + bfp8-exact Stage-B-first SEP_MUL (bs_lut4_mac + mmfb ct=4 + mul_lofi)
//   + 1-pass A @ W^T (HiFi2/LoFi) + sum+SwiGLU ACT + Combine + optional fused 4-stream HC Inject.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

#ifdef BS_ZONES
#include "tools/profiler/kernel_profiler.hpp"
#define BZ(n) DeviceZoneScopedN(n)
#else
#define BZ(n)
#endif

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
inline void bsd_gout_rows07() {
    sfpi::vFloat ghi = sfpi::dst_reg[32];
    sfpi::vFloat glo = sfpi::dst_reg[33];
    sfpi::vFloat g = ghi + glo;
#pragma GCC unroll 4
    for (int s = 0; s < 4; s++) {
        sfpi::dst_reg[s] = sfpi::dst_reg[s] * g;
        sfpi::dst_reg[8 + s] = sfpi::dst_reg[8 + s] * g;
    }
}
}  // namespace ckernel::sfpu
#endif

constexpr uint32_t cb_w = 0, cb_s = 1, cb_a = 2, cb_g = 3, cb_ctl = 5, cb_sel = 8;
constexpr uint32_t cb_act_g0 = 9, cb_act_g1 = 10, cb_act_u0 = 11, cb_act_u1 = 18, cb_act_o = 22;
constexpr uint32_t cb_cd = 12, cb_cw = 13, cb_cy = 14, cb_out = 16, cb_cys = 17;
constexpr uint32_t cb_ch = 19, cb_ci = 20, cb_cho = 21;
constexpr uint32_t cb_dec = 24, cb_sb = 25, cb_sx = 26, cb_wd = 27;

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
inline void mul_lofi_init(uint32_t in0, uint32_t in1) {
    state_configure(in1, in0, __builtin_LINE());
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MathFidelity::LoFi>(in0, in1, 0)));
    UNPACK((llk_unpack_AB_init<BroadcastType::NONE>(in0, in1)));
}
inline void mul_lofi(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst) {
    UNPACK((llk_unpack_AB<BroadcastType::NONE>(in0, in1, i0, i1)));
    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::LoFi, EltwiseBinaryReuseDestType::NONE>(in0, in1, dst, true)));
}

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

template <uint32_t KT_JOB>
inline void dec_col_fast(CircularBuffer& cw, CircularBuffer& cs, CircularBuffer& csb, CircularBuffer& csx, CircularBuffer& cwd, CircularBuffer& cd) {
    constexpr uint32_t NSO = KT_JOB / 16;
    {BZ("D1");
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
    }

    csb.wait_front(NSO);
    cd.reserve_back(KT_JOB);
    for (uint32_t sb_i = 0; sb_i < NSO; sb_i++) {
        {BZ("DB");
        cwd.reserve_back(16);
        reconfig_data_format_srca(cb_w);
        copy_tile_init(cb_w);
        pack_reconfig_data_format(cb_wd);
        forced_exp(1);
        for (uint32_t s0 = 0; s0 < 16; s0 += 4) {
            cw.wait_front(4);
            tile_regs_acquire();
            copy_tile(cb_w, 0, 0); copy_tile(cb_w, 1, 1); copy_tile(cb_w, 2, 2); copy_tile(cb_w, 3, 3);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_lut4_mac, 0, VectorMode::RC_custom)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_wd); pack_tile(1, cb_wd); pack_tile(2, cb_wd); pack_tile(3, cb_wd);
            tile_regs_release();
            cw.pop_front(4);
        }
        forced_exp(0);
        cwd.push_back(16);
        }

        {BZ("DA");
        csx.reserve_back(16);
        reconfig_data_format(cb_sel, cb_sb);
        mmfb_init<MathFidelity::LoFi, 1>(cb_sb, cb_sel, 4, 1, 1);
        for (uint32_t s0 = 0; s0 < 16; s0 += 4) {
            tile_regs_acquire();
            mmfb<MathFidelity::LoFi>(cb_sb, cb_sel, sb_i, s0, 0, 4, 1, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sx); pack_tile(1, cb_sx); pack_tile(2, cb_sx); pack_tile(3, cb_sx);
            tile_regs_release();
        }
        csx.push_back(16);
        }

        {BZ("DC");
        csx.wait_front(16);
        cwd.wait_front(16);
        reconfig_data_format(cb_sx, cb_wd);
        mul_lofi_init(cb_wd, cb_sx);
        for (uint32_t s0 = 0; s0 < 16; s0 += 4) {
            tile_regs_acquire();
            mul_lofi(cb_wd, cb_sx, s0 + 0, s0 + 0, 0);
            mul_lofi(cb_wd, cb_sx, s0 + 1, s0 + 1, 1);
            mul_lofi(cb_wd, cb_sx, s0 + 2, s0 + 2, 2);
            mul_lofi(cb_wd, cb_sx, s0 + 3, s0 + 3, 3);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_dec); pack_tile(1, cb_dec); pack_tile(2, cb_dec); pack_tile(3, cb_dec);
            tile_regs_release();
        }
        csx.pop_front(16);
        cwd.pop_front(16);
        }
    }
    cd.push_back(KT_JOB);
    csb.pop_front(NSO);
}

#ifdef FS_HIFI2
constexpr MathFidelity MM_FID = MathFidelity::HiFi2;
#else
constexpr MathFidelity MM_FID = MathFidelity::LoFi;
#endif

template <uint32_t KT_FULL, bool IS_GU>
inline void fs_cphase() {
    constexpr uint32_t KT_JOB = IS_GU ? (KT_FULL / 2) : KT_FULL;
    CircularBuffer cw(cb_w), cs(cb_s), ca(cb_a), cg(cb_g), co(cb_out), cd(cb_dec), csb(cb_sb), csx(cb_sx), cwd(cb_wd), cct(cb_ctl);
    cct.wait_front(1);
    const uint32_t nj = ctl_get(0);
    if constexpr (IS_GU) {
        if (nj > 0) ca.wait_front(KT_FULL);
    }
    for (uint32_t j = 0; j < nj; j++) {
        const uint32_t flags = ctl_get(1 + j);
        dec_col_fast<KT_JOB>(cw, cs, csb, csx, cwd, cd);
        cd.wait_front(KT_JOB);
        cg.wait_front(1);
        if constexpr (!IS_GU) {
            if (flags & 1u) ca.wait_front(KT_FULL);
        }
        {BZ("MM");
        const uint32_t a0 = IS_GU ? (flags * KT_JOB) : 0u;
        reconfig_data_format(cb_dec, cb_a);
        mmf_init<MM_FID, 1>(cb_a, cb_dec);
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT_JOB; k++) mmf<MM_FID>(cb_a, cb_dec, a0 + k, k, 0);
        reconfig_data_format_srca(cb_g);
        copy_tile_init(cb_g);
        copy_tile(cb_g, 0, 1);
        MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout_rows07, 0, VectorMode::RC_custom)));
        tile_regs_commit();
        co.reserve_back(1);
        pack_reconfig_data_format(cb_out);
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        co.push_back(1);
        }
        cd.pop_front(KT_JOB);
        cg.pop_front(1);
        if constexpr (!IS_GU) {
            if (flags & 2u) ca.pop_front(KT_FULL);
        }
    }
    if constexpr (IS_GU) {
        if (nj > 0) ca.pop_front(KT_FULL);
    }
    cct.pop_front(1);
}

inline void fs_cact() {
    CircularBuffer cg0(cb_act_g0), cg1(cb_act_g1), cu0(cb_act_u0), cu1(cb_act_u1), co(cb_act_o);
    cg0.wait_front(1); cg1.wait_front(1); cu0.wait_front(1); cu1.wait_front(1);
    co.reserve_back(1);
    reconfig_data_format(cb_act_g1, cb_act_g0);
    add_tiles_init(cb_act_g0, cb_act_g1);
    tile_regs_acquire();
    add_tiles(cb_act_g0, cb_act_g1, 0, 0, 0);
    add_tiles(cb_act_u0, cb_act_u1, 0, 0, 1);
    silu_tile_init();
    silu_tile(0);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    pack_reconfig_data_format(cb_act_o);
    tile_regs_wait();
    pack_tile(0, cb_act_o);
    tile_regs_release();
    co.push_back(1);
    cg0.pop_front(1); cg1.pop_front(1); cu0.pop_front(1); cu1.pop_front(1);
    abs_tile_init();
    MATH((ckernel::sfpu::bs_lutmac_init()));
}

inline void mm_init_hf4(uint32_t in0, uint32_t in1) {
    state_configure(in1, in0, __builtin_LINE());
    MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE>(in0, in1, 0)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0)));
}
inline void mm_hf4(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1)));
    MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE>(dst)));
}

inline void fs_ccombine(uint32_t n) {
    compute_kernel_hw_startup(cb_cw, cb_cd, cb_cy);
    CircularBuffer cd(cb_cd), cw(cb_cw), cy(cb_cy);
    reconfig_data_format<SrcOrder::Reverse>(cb_cw, cb_cd);
    mm_init_hf4(cb_cw, cb_cd);
    pack_reconfig_data_format(cb_cy);
    for (uint32_t t = 0; t < n; t++) {
        cw.wait_front(1);
        cd.wait_front(1);
        cy.reserve_back(1);
        tile_regs_acquire();
        mm_hf4(cb_cw, cb_cd, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_cy);
        tile_regs_release();
        cy.push_back(1);
        cd.pop_front(1);
        cw.pop_front(1);
    }
#ifdef EMMV_TAIL_INJ
    {
        CircularBuffer cys(cb_cys), ch(cb_ch), ci(cb_ci), cho(cb_cho);
        cys.wait_front(1);
        ch.wait_front(4);
        ci.wait_front(4);
        for (uint32_t s0 = 0; s0 < 4; s0 += 2) {
            tile_regs_acquire();
            reconfig_data_format(cb_ci, cb_cys);
            mul_tiles_init(cb_ci, cb_cys);
            mul_tiles(cb_ci, cb_cys, s0, 0, 0);
            mul_tiles(cb_ci, cb_cys, s0 + 1, 0, 1);
            reconfig_data_format_srca(cb_ch);
            copy_tile_init(cb_ch);
            copy_tile(cb_ch, s0, 2);
            copy_tile(cb_ch, s0 + 1, 3);
            add_binary_tile_init();
            add_binary_tile(0, 2, 0);
            add_binary_tile(1, 3, 1);
            tile_regs_commit();
            cho.reserve_back(2);
            pack_reconfig_data_format(cb_cho);
            tile_regs_wait();
            pack_tile(0, cb_cho);
            pack_tile(1, cb_cho);
            tile_regs_release();
            cho.push_back(2);
        }
        ch.pop_front(4);
        ci.pop_front(4);
        cys.pop_front(1);
    }
#endif
}

void kernel_main() {
    constexpr uint32_t KT1  = get_compile_time_arg_val(0);
    constexpr uint32_t KT2  = get_compile_time_arg_val(1);
    constexpr uint32_t M    = get_compile_time_arg_val(2);
    constexpr uint32_t NMID = get_compile_time_arg_val(3);
    constexpr uint32_t HT   = get_compile_time_arg_val(4);
    const uint32_t me = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_w, cb_a, cb_dec);
    abs_tile_init();
    MATH((ckernel::sfpu::bs_lutmac_init()));

    CircularBuffer csl(cb_sel);
    csl.wait_front(16);

    fs_cphase<KT1, true>();
    if (me < NMID) fs_cact();
    fs_cphase<KT2, false>();
    csl.pop_front(16);
    if (me < HT) fs_ccombine(M);
}
