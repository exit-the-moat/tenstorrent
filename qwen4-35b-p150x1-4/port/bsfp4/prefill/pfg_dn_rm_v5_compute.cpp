// SPDX-License-Identifier: Apache-2.0
// pfg_dn_rm_v5_compute.cpp: V5 Direct ROW_MAJOR pfg_dn compute:
//   - Split 16-tile dec_col (NSO=1 for KT=16 -> 1 mmf_init + 1 forced_exp per col!)
//   - ZERO transpose_dest: mmfb<MF, 1>(cb_a, cb_dec, 1, b, KT) computes A @ W^T directly!
//   - Inline SFPI scalar FP32 g -> full 4/4 FP32 DEST batching + safe UBLK=4 pack_untilize!
// CTAs: [KT, NT, SW, CMAX]
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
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
inline void bsd_gout_dyn(uint32_t g_bits, uint32_t nvec) {
    const sfpi::vFloat g = Converter::as_float(g_bits);
    for (uint32_t s = 0; s < nvec; s += 32) {
#pragma GCC unroll 32
        for (uint32_t k = 0; k < 32; k++) sfpi::dst_reg[s + k] = sfpi::dst_reg[s + k] * g;
    }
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
                   cb_sx = 27, cb_strip = 28;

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

template <uint32_t KT>
inline void dec_col(CircularBuffer& cw, CircularBuffer& cs, CircularBuffer& csb, CircularBuffer& cd) {
    constexpr uint32_t NSO = (KT + 15) / 16;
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
    cd.reserve_back(KT);
    CircularBuffer csx(cb_sx);

    for (uint32_t sb_i = 0; sb_i < NSO; sb_i++) {
        csx.reserve_back(16);
        reconfig_data_format(cb_sel, cb_sb);
        mmf_init<MathFidelity::LoFi, 1>(cb_sb, cb_sel);
        pack_reconfig_data_format(cb_sx);
        for (uint32_t sel0 = 0; sel0 < 16; sel0 += 4) {
            tile_regs_acquire();
            mmf<MathFidelity::LoFi>(cb_sb, cb_sel, sb_i, sel0 + 0, 0);
            mmf<MathFidelity::LoFi>(cb_sb, cb_sel, sb_i, sel0 + 1, 1);
            mmf<MathFidelity::LoFi>(cb_sb, cb_sel, sb_i, sel0 + 2, 2);
            mmf<MathFidelity::LoFi>(cb_sb, cb_sel, sb_i, sel0 + 3, 3);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sx);
            pack_tile(1, cb_sx);
            pack_tile(2, cb_sx);
            pack_tile(3, cb_sx);
            tile_regs_release();
        }
        csx.push_back(16);

        csx.wait_front(16);
        pack_reconfig_data_format(cb_dec);
        forced_exp(1);
        for (uint32_t sel0 = 0; sel0 < 16; sel0 += 4) {
            cw.wait_front(4);
            tile_regs_acquire();
            reconfig_data_format_srca(cb_w);
            copy_tile_init(cb_w);
            copy_tile(cb_w, 0, 0);
            copy_tile(cb_w, 1, 1);
            copy_tile(cb_w, 2, 2);
            copy_tile(cb_w, 3, 3);
            MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bs_lut4_mac, 0, VectorMode::RC_custom)));
            reconfig_data_format_srcb(cb_sx);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx);
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx, sel0 + 0, 0);
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx, sel0 + 1, 1);
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx, sel0 + 2, 2);
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_sx, sel0 + 3, 3);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_dec);
            pack_tile(1, cb_dec);
            pack_tile(2, cb_dec);
            pack_tile(3, cb_dec);
            tile_regs_release();
            cw.pop_front(4);
        }
        forced_exp(0);
        csx.pop_front(16);
    }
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
    constexpr uint32_t KT   = get_compile_time_arg_val(0);
    constexpr uint32_t SW   = get_compile_time_arg_val(2);
    constexpr uint32_t CMAX = get_compile_time_arg_val(3);

    CircularBuffer cct(cb_ctl);
    cct.wait_front(1);
    const uint32_t nj = ctl_get(0);
    if (nj == 0) {
        cct.pop_front(1);
        return;
    }
    CircularBuffer cw(cb_w), cs(cb_s), cg(cb_g), cl(cb_sel), co(cb_out), csb(cb_sb), cd(cb_dec), ca(cb_a), cst(cb_strip);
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
        cg.wait_front(1);
        const uint32_t g_bits = read_g_bits();
        if (!have_a) {
            ca.wait_front(CMAX * KT);
            have_a = true;
        }

        cst.reserve_back(CMAX * SW);
        for (uint32_t dp = 0; dp < SW; dp++) {
            dec_col<KT>(cw, cs, csb, cd);
            cd.wait_front(KT);
            pack_reconfig_data_format(cb_strip);
            for (uint32_t r0 = 0; r0 < c; r0 += 4) {
                const uint32_t b = (c - r0) < 4 ? (c - r0) : 4;
                const uint32_t abase = r0 * KT;
                reconfig_data_format(cb_dec, cb_a);
                mmfb_init<MF, 1>(cb_a, cb_dec, 1, b, KT);
                tile_regs_acquire();
                for (uint32_t k = 0; k < KT; k++) mmfb<MF>(cb_a, cb_dec, abase + k, k, 0, 1, b, KT);
                MATH((_llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::bsd_gout_dyn, 0, VectorMode::RC_custom, g_bits, b * 32)));
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < b; j++) pack_tile<true>(j, cb_strip, (r0 + j) * SW + dp);
                tile_regs_release();
            }
            cd.pop_front(KT);
        }
        cg.pop_front(1);
        cst.push_back(CMAX * SW);

        reconfig_data_format_srca(cb_strip);
        pack_reconfig_data_format(cb_out);
        pack_untilize_init<4, SW>(cb_strip, cb_out);
        for (uint32_t r = 0; r < c; r++) {
            co.reserve_back(SW);
            for (uint32_t b = 0; b < SW / 4; b++) {
                cst.wait_front(4);
                pack_untilize_block<4, SW>(cb_strip, 1, cb_out, b);
                cst.pop_front(4);
            }
            co.push_back(SW);
        }
        if (c < CMAX) {
            cst.wait_front((CMAX - c) * SW);
            cst.pop_front((CMAX - c) * SW);
        }
        pack_untilize_uninit(cb_out);
        MATH((ckernel::sfpu::bs_lutmac_init()));
    }
    if (have_a) ca.pop_front(CMAX * KT);
    cl.pop_front(16);
    cct.pop_front(1);
}
