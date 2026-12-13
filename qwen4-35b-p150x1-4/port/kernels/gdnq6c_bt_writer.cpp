// SPDX-License-Identifier: Apache-2.0
// gdnq6c_bt_writer.cpp: High-batch (B=1..64, R=8) 110-core CS=1 (NC=4) multi-item GDN verify write
// with ZERO-soft-float direct-DMA 1-shot Rank-K Fused Lazy-Commit + hardware-NOC u[0..7] delta_cache write!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_a = 4, cb_b = 5, cb_dtb = 6, cb_aneg = 7, cb_sn = 8, cb_scr = 10, cb_r2 = 11, cb_smm = 12;
constexpr uint32_t cb_state = 17, cb_u = 26, cb_c0 = 30;

void kernel_main() {
    constexpr uint32_t NV = get_compile_time_arg_val(0);
    constexpr uint32_t ACOL = get_compile_time_arg_val(1);
    constexpr uint32_t BCOL = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);      // 8
    constexpr uint32_t X_NCOLS = get_compile_time_arg_val(4);
    constexpr uint32_t B = get_compile_time_arg_val(5);
    constexpr uint32_t N_CORES = get_compile_time_arg_val(6);
    constexpr uint32_t W_TOT = B * NV;

    constexpr auto reca = TensorAccessorArgs<7>();
    constexpr auto xa = TensorAccessorArgs<reca.next_compile_time_args_offset()>();
    constexpr auto daa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto dc0a = TensorAccessorArgs<daa.next_compile_time_args_offset()>();
    constexpr auto dc1a = TensorAccessorArgs<dc0a.next_compile_time_args_offset()>();
    constexpr auto metaa = TensorAccessorArgs<dc1a.next_compile_time_args_offset()>();

    uint32_t i = 0;
    const uint32_t cid = get_arg_val<uint32_t>(i++);
    const uint32_t rec_addr = get_arg_val<uint32_t>(i++);
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t da_addr = get_arg_val<uint32_t>(i++);
    const uint32_t dc0_addr = get_arg_val<uint32_t>(i++);
    const uint32_t dc1_addr = get_arg_val<uint32_t>(i++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(i++);

    constexpr uint32_t tb = 2048, tf = 4096;
    constexpr uint32_t DC_PAGE = 8256;
    constexpr uint32_t META_BYTES = 320;
    const auto rec_base = TensorAccessor(reca, rec_addr, tb);
    const auto xq = TensorAccessor(xa, x_addr, tb);
    const auto dat = TensorAccessor(daa, da_addr, NV * 4);
    const auto mt = TensorAccessor(metaa, meta_addr, META_BYTES);

    CircularBuffer cst(cb_state), cdt(cb_dtb), can(cb_aneg), scr(cb_scr), cav(cb_a), cbv(cb_b);
    CircularBuffer csm(cb_smm), cr2(cb_r2), cc0(cb_c0);

    // Fixed base pointers for exact-cycle CBs (sn = 128 tiles, u = 32 tiles, c0 = 10 tiles)
    const uint32_t sn_base = CircularBuffer(cb_sn).get_write_ptr();
    const uint32_t u_base  = CircularBuffer(cb_u).get_write_ptr();
    const uint32_t c0_base = cc0.get_write_ptr();

    // ---- ONE-TIME SETUP: read meta + dtb_aneg LUT + pre-zero all 10 tiles of cb_c0 ----
    scr.reserve_back(4);
    const uint32_t pscr = scr.get_write_ptr();
    const uint32_t ps_u  = pscr;             // [0..4095]    4096 B u_out staging
    const uint32_t ps_dec = pscr + 4096u;    // [4096..4159]   64 B dec_in staging
    const uint32_t ps_ab = pscr + 4160u;     // [4160..5183] 1024 B a/b staging
    const uint32_t ps_mt = pscr + 5184u;     // [5184..5503]  320 B meta
    const uint32_t ps_da = pscr + 5504u;     // [5504..5631]  128 B dtb_aneg LUT

    noc_async_read(mt.get_noc_addr(0), ps_mt, META_BYTES);
    noc_async_read(dat.get_noc_addr(0), ps_da, NV * 4);
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t z = 0; z < tf; z += 512) noc_async_read(zeros, c0_base + z, 512);
    noc_async_read_barrier();
    invalidate_l1_cache();

    uint32_t meta[65];
    uint32_t da_lut[32];
    const volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps_mt);
    const volatile tt_l1_ptr uint32_t* dp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps_da);
    for (uint32_t m = 0; m < B; m++) meta[m] = mp[m];
    const uint32_t pp = mp[64] & 1u;
    for (uint32_t h = 0; h < NV; h++) da_lut[h] = dp[h];

    const auto dc_in  = TensorAccessor(dc0a, pp ? dc1_addr : dc0_addr, DC_PAGE);
    const auto dc_out = TensorAccessor(dc1a, pp ? dc0_addr : dc1_addr, DC_PAGE);

    // Binary-double zero tile across all 10 tiles of cb_c0 ONCE!
    {
        const uint64_t zc = get_noc_addr(c0_base);
        noc_async_read(zc, c0_base + 1 * tf, tf);
        noc_async_read_barrier();
        noc_async_read(zc, c0_base + 2 * tf, 2 * tf);
        noc_async_read_barrier();
        noc_async_read(zc, c0_base + 4 * tf, 4 * tf);
        noc_async_read(zc, c0_base + 8 * tf, 2 * tf);
        noc_async_read_barrier();
    }

    // ---- MULTI-ITEM LOOP ----
    for (uint32_t item = cid; item < W_TOT; item += N_CORES) {
        const uint32_t b = item / NV;
        const uint32_t hv = item - b * NV;
        constexpr uint32_t B_PER_TILE = 32u / NT;
        const uint32_t rt = b / B_PER_TILE;
        const uint32_t row0 = (b % B_PER_TILE) * NT;
        const uint32_t x_t0 = rt * X_NCOLS;
        const uint32_t kp = meta[b];  // 0..8

        // ---- Step 1: Read NT rows of a & b -> unblock Compute Phase B1 ----
        cdt.reserve_back(1);
        can.reserve_back(1);
        cav.reserve_back(1);
        cbv.reserve_back(1);
        const uint32_t ca = ACOL + hv, cbb = BCOL + hv;
        const uint32_t row_base = (row0 >> 4) * 1024u + (row0 & 15u) * 32u;
        const uint32_t fa_off = row_base + ((ca % 32u) / 16u) * 512u;
        const uint32_t fb_off = row_base + ((cbb % 32u) / 16u) * 512u;
        noc_async_read(xq.get_noc_addr(x_t0 + ca / 32u, fa_off), ps_ab, NT * 32u);
        noc_async_read(xq.get_noc_addr(x_t0 + cbb / 32u, fb_off), ps_ab + 512u, NT * 32u);

        const uint32_t dtb_aneg = da_lut[hv];
        const uint32_t dtb16 = dtb_aneg & 0xFFFFu;
        const uint32_t aneg16 = dtb_aneg >> 16;
        const uint32_t dtb32 = dtb16 | (dtb16 << 16);
        const uint32_t aneg32 = aneg16 | (aneg16 << 16);
        volatile tt_l1_ptr uint32_t* pdt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cdt.get_write_ptr());
        volatile tt_l1_ptr uint32_t* pan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(can.get_write_ptr());
        for (uint32_t r = 0; r < NT; r++) {
            pdt[r * 8] = dtb32;
            pan[r * 8] = aneg32;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        volatile tt_l1_ptr uint16_t* sa = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps_ab);
        volatile tt_l1_ptr uint16_t* sb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ps_ab + 512u);
        volatile tt_l1_ptr uint32_t* pa = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cav.get_write_ptr());
        volatile tt_l1_ptr uint32_t* pb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbv.get_write_ptr());
        const uint32_t ao = ca % 16u, bo = cbb % 16u;
        for (uint32_t r = 0; r < NT; r++) {
            const uint32_t va = sa[r * 16 + ao];
            const uint32_t vb = sb[r * 16 + bo];
            pa[r * 8] = va | (va << 16);
            pb[r * 8] = vb | (vb << 16);
        }
        cdt.push_back(1);
        can.push_back(1);
        cav.push_back(1);
        cbv.push_back(1);

        // ---- Step 2: Stagger base_rec + direct-DMA delta_cache_in -> cb_c0[0..7] (ZERO CPU transpose!) ----
        cr2.wait_front(1);
        cr2.pop_front(1);
        csm.reserve_back(16);
        cc0.reserve_back(10);
        const uint32_t pm = csm.get_write_ptr();
        const uint32_t k_st = hv & 1u;
        const uint32_t j_st = (hv >> 1) & 3u;
        const uint32_t rec_t0 = item * 16u;
        for (uint32_t ki = 0; ki < 4; ki++) {
            const uint32_t kk = ki ^ k_st;
            for (uint32_t j = 0; j < 4; j++) {
                const uint32_t jj = j ^ j_st;
                noc_async_read(rec_base.get_noc_addr(rec_t0 + kk * 4 + jj), pm + (kk * 4 + jj) * tb, tb);
            }
        }
        if (kp > 0) {
            // Direct DMA u_in[0..3] -> cb_c0[4..7] (ZERO copy!); read k_in[0..3] -> ps_u for integer-only transpose!
            const uint64_t dca = dc_in.get_noc_addr(item, 0);
            noc_async_read(dca, ps_u, 4096u);
            for (uint32_t c = 0; c < 4; c++) {
                noc_async_read(dca + 4096u + c * 1024u,        c0_base + (4u + c) * tf,          512u);
                noc_async_read(dca + 4096u + c * 1024u + 512u, c0_base + (4u + c) * tf + 1024u,  512u);
            }
            noc_async_read(dca + 8192u, ps_dec, 64u);
        }
        noc_async_read_barrier();
        csm.push_back(16);

        // ---- Step 2b: Integer-only K transpose (ZERO soft-float!) + 9 scalar L1 writes (D_tot, g[0..7]) ----
        volatile tt_l1_ptr float* d_dtot = reinterpret_cast<volatile tt_l1_ptr float*>(c0_base + 8u * tf);
        volatile tt_l1_ptr float* d_g    = reinterpret_cast<volatile tt_l1_ptr float*>(c0_base + 9u * tf);
        if (kp > 0) {
            invalidate_l1_cache();
            for (uint32_t ki = 0; ki < 4; ki++) {
                const volatile tt_l1_ptr uint32_t* kf0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps_u + ki * 1024u);
                const volatile tt_l1_ptr uint32_t* kf1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps_u + ki * 1024u + 512u);
                volatile tt_l1_ptr uint32_t* dk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c0_base + ki * tf);
                for (uint32_t r = 0; r < 16; r++) {
                    volatile tt_l1_ptr uint32_t* d0 = dk + r * 16u;
                    volatile tt_l1_ptr uint32_t* d2 = dk + 512u + r * 16u;
                    for (uint32_t j = 0; j < kp; j++) {
                        d0[j] = kf0[j * 16u + r];
                        d2[j] = kf1[j * 16u + r];
                    }
                    for (uint32_t j = kp; j < 8u; j++) {
                        d0[j] = 0u;
                        d2[j] = 0u;
                    }
                }
            }
            const volatile tt_l1_ptr float* dec_in = reinterpret_cast<const volatile tt_l1_ptr float*>(ps_dec);
            float prod = 1.0f;
            for (uint32_t j = kp; j < 8; j++) d_g[j * 16u] = 0.0f;
            for (int j = static_cast<int>(kp) - 1; j >= 0; j--) {
                d_g[static_cast<uint32_t>(j) * 16u] = prod;
                prod *= dec_in[j];
            }
            d_dtot[0] = prod;
        } else {
            for (uint32_t j = 0; j < 8; j++) d_g[j * 16u] = 0.0f;
            d_dtot[0] = 1.0f;
        }
        asm volatile("" ::: "memory");
        cc0.push_back(10);

        // ---- Step 3a: Wait for Compute Phase C0 (committed S_0 at sn_base[0..15]) -> write base_rec ONCE! ----
        cst.wait_front(1);
        cst.pop_front(1);
        if (kp > 0) {
            for (uint32_t ki = 0; ki < 4; ki++) {
                const uint32_t kk = ki ^ k_st;
                for (uint32_t j = 0; j < 4; j++) {
                    const uint32_t jj = j ^ j_st;
                    noc_async_write(sn_base + (kk * 4 + jj) * tb,
                                    rec_base.get_noc_addr(rec_t0 + kk * 4 + jj), tb);
                }
            }
        }

        // ---- Step 3b: Wait for Compute tk=7 done -> hardware-NOC gather u[0..7] -> 4 KB delta_cache_out! ----
        cst.wait_front(1);
        cst.pop_front(1);
        noc_async_read_one_packet_set_state(get_noc_addr(0), 64);
        for (uint32_t col = 0; col < 4; col++) {
            const uint32_t dst_f0 = ps_u + col * 1024u;
            const uint32_t dst_f1 = dst_f0 + 512u;
            for (uint32_t tk = 0; tk < NT; tk++) {
                const uint32_t ua = u_base + (tk * 4u + col) * tf;
                noc_async_read_one_packet_with_state(ua,         dst_f0 + tk * 64u);
                noc_async_read_one_packet_with_state(ua + 1024u, dst_f1 + tk * 64u);
            }
            if constexpr (NT < 8u) {
                for (uint32_t tk = NT; tk < 8u; tk++) {
                    noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, dst_f0 + tk * 64u);
                    noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, dst_f1 + tk * 64u);
                }
            }
        }
        noc_async_read_barrier();
        noc_async_write(ps_u, dc_out.get_noc_addr(item, 4096u), 4096u);
        // Drain BOTH S_0 (from sn_base) AND u[0..7] (from ps_u) before next item can push csm/cc0!
        noc_async_write_barrier();
    }
}
