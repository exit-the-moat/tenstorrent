// SPDX-License-Identifier: Apache-2.0
// bsfp4 PF1 PFG compute (from pfx3_compute.cpp, PFX3_FUSE + KEEPFE + FPUMUL decode, HiFi3 matmul): per job the NCOL
// columns of expert e are decoded ONCE into cb_dec (W^T = V^T * Sx^T, bf16; g applied to the outputs), then for each
// of the group's c slots out^T = sum_k W^T_k @ A_k^T, transposed in DEST, * g. ACT = 1: gate and up rows go through a
// bf16 round trip (as today's gate_up output y) and the capped SwiGLU (cswiglu_compute.cpp's op sequence) gives the
// activation tile. Not bitwise vs today's path (other decode / matmul order): PCC gate.
// compile-time: [KT, NT, ACT, CMAX, GS bits, US bits]; runtime: [nj, meta x nj] (see pfg_dm.cpp).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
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
inline void bs_lut2_mac() {   // the bsfp4 LUT decode on DEST tiles 0-1 (64 entries)
    ckernel::addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(1.0f, 1.0f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(2.0f, 4.0f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.0f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(-2.0f, -8.0f);
#pragma GCC unroll 64
    for (int s = 0; s < 64; s++) {
        TTI_SFPLOADMACRO((0 << 2) | 3, 0, ADDR_MOD_6, 0);
    }
    TTI_SFPNOP;
    TTI_SFPNOP;
}
inline void bs_lut4_mac() {   // PFG_DEC4: 4-tile bsfp4 LUT decode on DEST tiles 0-3 (128 entries)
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
inline void bsd_gout() {    // out tile (tile 0) *= g (tile 1, first entry)
    sfpi::vFloat g = sfpi::dst_reg[32];
#pragma GCC unroll 32
    for (int s = 0; s < 32; s++) sfpi::dst_reg[s] = sfpi::dst_reg[s] * g;
}
inline void bsd_gout2() {   // PFG_PAIR: tiles 0 and 1 *= g (tile 2, first entry)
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
                   cb_sx = 27, cb_t = 28, cb_wt = 29;

inline uint32_t ctl_get(uint32_t idx) {   // a word of the job row (cb_ctl, from the reader) to all three threads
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

// one column of the job: scales (FP8 -> bf16), then per 2 K tiles Sx^T (LoFi Sel matmul) and V^T (codes + LUT) * Sx^T
// (FPU, dest reuse), KT bf16 tiles pushed into cb_dec (pfx3 PFX3_FUSE / KEEPFE / FPUMUL)
template <uint32_t KT>
inline void dec_col(CircularBuffer& cw, CircularBuffer& cs, CircularBuffer& csb, CircularBuffer& cd) {
    constexpr uint32_t NSO = (KT + 15) / 16;
#ifdef PFG_NODEC   // timing probe only: consume the inputs, push undecoded tiles
    cs.wait_front(NSO);
    cs.pop_front(NSO);
    cd.reserve_back(KT);
    for (uint32_t c0 = 0; c0 < KT; c0 += 4) {
        cw.wait_front(4);
        cw.pop_front(4);
    }
    cd.push_back(KT);
    return;
#endif
    cs.wait_front(NSO);
    csb.reserve_back(NSO);
    pack_reconfig_data_format(cb_sb);
    reconfig_data_format_srca(cb_s);
    copy_init(cb_s);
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
#ifdef PFG_DEC4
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
        copy_init(cb_w);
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
#else
    for (uint32_t c0 = 0; c0 < KT; c0 += 4) {   // the reader pushes blocks of BT = 4 code tiles
        cw.wait_front(4);
        for (uint32_t i = 0; i < 4; i += 2) {
            const uint32_t kt = c0 + i;
            tile_regs_acquire();
            reconfig_data_format(cb_sel, cb_sb);
            mmf_init<MathFidelity::LoFi, 1>(cb_sb, cb_sel);
            mmf<MathFidelity::LoFi>(cb_sb, cb_sel, kt / 16, kt % 16, 0);
            mmf<MathFidelity::LoFi>(cb_sb, cb_sel, (kt + 1) / 16, (kt + 1) % 16, 1);
            tile_regs_commit();
            csx.reserve_back(2);
            tile_regs_wait();
            pack_tile(0, cb_sx);
            pack_tile(1, cb_sx);
            tile_regs_release();
            csx.push_back(2);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_w);
            copy_init(cb_w);
            copy_tile(cb_w, i, 0);
            copy_tile(cb_w, i + 1, 1);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_lut2_mac, 0, VectorMode::RC_custom)));
            csx.wait_front(2);
            reconfig_data_format_srcb(cb_sx);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx);
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx, 0, 0);
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx, 1, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_dec);
            pack_tile(1, cb_dec);
            tile_regs_release();
            csx.pop_front(2);
        }
        cw.pop_front(4);
    }
#endif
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

// out^T = sum_k W^T_k @ A_k^T for slot r of the group (A tiles r KT .. r KT + KT - 1), transposed, * g -> DEST tile 0
#ifdef PFG_BF8   // TR1: plain BF8 weights, out = sum_k A_k @ W_k (HiFi2), no transpose, no g
template <uint32_t KT>
inline void mm_slot(uint32_t dec0, uint32_t r) {
    reconfig_data_format(cb_dec, cb_a);
    mmf_init<MathFidelity::HiFi2, 0>(cb_a, cb_dec);
    tile_regs_acquire();
    for (uint32_t k = 0; k < KT; k++) mmf<MathFidelity::HiFi2>(cb_a, cb_dec, r * KT + k, dec0 + k, 0);
}
#else
template <uint32_t KT>
inline void mm_slot(uint32_t dec0, uint32_t r) {
    reconfig_data_format(cb_a, cb_dec);
    mmf_init<MF, 1>(cb_dec, cb_a);
    tile_regs_acquire();
#ifndef PFG_NOMM   // timing probe only: no matmul
    for (uint32_t k = 0; k < KT; k++) mmf<MF>(cb_dec, cb_a, dec0 + k, r * KT + k, 0);
#endif
    transpose_dest_init<true, true>();
    transpose_dest<true, true>(0);
    reconfig_data_format_srca(cb_g);
    copy_init(cb_g);
    copy_tile(cb_g, 0, 1);
    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout, 0, VectorMode::RC_custom)));
}
#endif

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t ACT = get_compile_time_arg_val(2);
    constexpr uint32_t CMAX = get_compile_time_arg_val(3);
    constexpr uint32_t GS = get_compile_time_arg_val(4), US = get_compile_time_arg_val(5);
    constexpr uint32_t NCOL = ACT ? 2 : 1;
    CircularBuffer cct(cb_ctl);
    cct.wait_front(1);
    const uint32_t nj = ctl_get(0);
    if (nj == 0) {
        cct.pop_front(1);
        return;
    }
    CircularBuffer cw(cb_w), cs(cb_s), cg(cb_g), cl(cb_sel), co(cb_out), csb(cb_sb), cd(cb_dec), ca(cb_a), ct(cb_t);
#ifdef PFG_BF8
    compute_kernel_hw_startup(cb_a, cb_dec);
#else
    compute_kernel_hw_startup(cb_w, cb_sb);
    MATH((ckernel::sfpu::bs_lutmac_init()));
    cl.wait_front(16);
#endif
    bool have_a = false;
    for (uint32_t q = 0; q < nj; q++) {
        const uint32_t mt = ctl_get(1 + q);
        #ifdef PFG_Q4
        const uint32_t c = (mt >> 12) & 15;
#else
        const uint32_t c = (mt >> 10) & 15;
#endif
        if ((mt >> 30) & 1) {
            if (have_a) {
                ca.pop_front(CMAX * KT);
#ifdef PFG_WT
                CircularBuffer(cb_wt).pop_front(CMAX);
#endif
            }
            have_a = false;
        }
#ifndef PFG_BF8
        for (uint32_t col = 0; col < NCOL; col++) dec_col<KT>(cw, cs, csb, cd);
        cg.wait_front(1);
#endif
        cd.wait_front(NCOL * KT);
        if (!have_a) {
            ca.wait_front(CMAX * KT);
#ifdef PFG_WT
            CircularBuffer(cb_wt).wait_front(CMAX);
#endif
            have_a = true;
        }
        for (uint32_t r = 0; r < c; r++) {
            if constexpr (ACT) {
                // gate and up rows -> bf16 (cb_t), then the capped SwiGLU
#if defined(PFG_INSILU) && defined(PFG_PAIR) && !defined(PFG_BF8)
                {   // Qwen4 fused in-DEST SwiGLU: gate (tile 0), up (tile 1), g (tile 2) -> silu(0)*1 directly to cb_out
                    reconfig_data_format(cb_a, cb_dec);
                    mmfb_init<MF, 1>(cb_dec, cb_a, 1, 2, KT);
                    tile_regs_acquire();
#ifndef PFG_NOMM
                    for (uint32_t k = 0; k < KT; k++) mmfb<MF>(cb_dec, cb_a, k, r * KT + k, 0, 1, 2, KT);
#endif
                    transpose_dest_init<true, true>();
                    transpose_dest<true, true>(0);
                    transpose_dest<true, true>(1);
                    reconfig_data_format_srca(cb_g);
                    copy_init(cb_g);
                    copy_tile(cb_g, 0, 2);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout2, 0, VectorMode::RC_custom)));
                    silu_tile_init();
                    silu_tile(0);
                    mul_binary_tile_init();
                    mul_binary_tile(0, 1, 0);
                    tile_regs_commit();
                    co.reserve_back(1);
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_out);
                    pack_tile(0, cb_out);
                    tile_regs_release();
                    co.push_back(1);
                }
#else
#if defined(PFG_PAIR) && !defined(PFG_BF8)
                {   // bsfp4: both columns in one block matmul (rt = 2): the A tile is unpacked once per k for the pair
                    reconfig_data_format(cb_a, cb_dec);
                    mmfb_init<MF, 1>(cb_dec, cb_a, 1, 2, KT);
                    tile_regs_acquire();
#ifndef PFG_NOMM
                    for (uint32_t k = 0; k < KT; k++) mmfb<MF>(cb_dec, cb_a, k, r * KT + k, 0, 1, 2, KT);
#endif
                    transpose_dest_init<true, true>();
                    transpose_dest<true, true>(0);
                    transpose_dest<true, true>(1);
                    reconfig_data_format_srca(cb_g);
                    copy_init(cb_g);
                    copy_tile(cb_g, 0, 2);
                    MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout2, 0, VectorMode::RC_custom)));
                    tile_regs_commit();
                    ct.reserve_back(2);
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_t);
                    pack_tile(0, cb_t);
                    pack_tile(1, cb_t);
                    tile_regs_release();
                    ct.push_back(2);
                }
#else
                for (uint32_t col = 0; col < 2; col++) {
                    mm_slot<KT>(col * KT, r);
                    tile_regs_commit();
                    ct.reserve_back(1);
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_t);
                    pack_tile(0, cb_t);
                    tile_regs_release();
                    ct.push_back(1);
                }
#endif
                ct.wait_front(2);
                tile_regs_acquire();
                reconfig_data_format_srca(cb_t);
                copy_init(cb_t);
                copy_tile(cb_t, 0, 0);
                copy_tile(cb_t, 0, 1);
                copy_tile(cb_t, 1, 2);
                binop_with_scalar_tile_init();
                mul_unary_tile(0, GS);
                mul_unary_tile(2, US);
                tanh_tile_init();
                tanh_tile(0);
                tanh_tile(2);
                sigmoid_tile_init();
                sigmoid_tile(1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                mul_binary_tile(0, 2, 0);
#ifdef PFG_WT   // * the row's routing weight (exact fp32: the weight CB unpacks to DEST in fp32)
                reconfig_data_format_srca(cb_wt);
                copy_init(cb_wt);
                copy_tile(cb_wt, r, 3);
                mul_binary_tile_init();
                mul_binary_tile(0, 3, 0);
#endif
                tile_regs_commit();
                co.reserve_back(1);
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                pack_tile(0, cb_out);
                tile_regs_release();
                co.push_back(1);
                ct.pop_front(2);
#ifndef PFG_BF8
                MATH((ckernel::sfpu::bs_lutmac_init()));   // the decode's SFPU state back
#endif
#endif
            } else {
                mm_slot<KT>(0, r);
                tile_regs_commit();
                co.reserve_back(1);
                tile_regs_wait();
                pack_reconfig_data_format(cb_out);
                pack_tile(0, cb_out);
                tile_regs_release();
                co.push_back(1);
            }
        }
#if defined(PFG_INSILU) && defined(PFG_PAIR) && !defined(PFG_BF8)
        if constexpr (ACT) {
            MATH((ckernel::sfpu::bs_lutmac_init()));
        }
#endif
        cd.pop_front(NCOL * KT);
#ifndef PFG_BF8
        cg.pop_front(1);
#endif
    }
    if (have_a) {
        ca.pop_front(CMAX * KT);
#ifdef PFG_WT
        CircularBuffer(cb_wt).pop_front(CMAX);
#endif
    }
    cct.pop_front(1);
}
