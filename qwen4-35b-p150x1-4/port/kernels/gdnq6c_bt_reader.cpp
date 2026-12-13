// SPDX-License-Identifier: Apache-2.0
// gdnq6c_bt_reader.cpp: High-batch (B=1..64, R=8) 110-core CS=1 (NC=4) multi-item GDN verify reade
// with fused ping-pong conv_hist (ZERO conv_pk copy!) and compact delta_cache (ZERO 8-snapshot DRAM!).
// Each core loops over assigned (b, hv) work-items: item = cid, cid + N_CORES, ... < B * NV.
// One-time setup (cb_ones, cb_onw, meta[0..64], cb_kc zeros, cb_dq zeros) is amortized across all items!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_ones = 0, cb_q = 1, cb_w = 2, cb_z = 3, cb_onw = 9, cb_r2 = 11;
constexpr uint32_t cb_ypk = 13, cb_y = 14, cb_qn8 = 15, cb_out = 16, cb_kn8 = 18;
constexpr uint32_t cb_kqn = 19, cb_vrow = 20, cb_kc = 21, cb_dq = 22, cb_gates8 = 23, cb_ot = 24, cb_o = 28, cb_beta = 31;

FORCE_INLINE void copy8_u32(uint32_t* __restrict__ d, const uint32_t* __restrict__ s) {
    uint32_t a0 = s[0], a1 = s[1], a2 = s[2], a3 = s[3];
    uint32_t a4 = s[4], a5 = s[5], a6 = s[6], a7 = s[7];
    d[0] = a0; d[1] = a1; d[2] = a2; d[3] = a3;
    d[4] = a4; d[5] = a5; d[6] = a6; d[7] = a7;
}

void kernel_main() {
    constexpr uint32_t NK = get_compile_time_arg_val(0);
    constexpr uint32_t NV = get_compile_time_arg_val(1);
    constexpr uint32_t ZT0 = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);      // 8
    constexpr uint32_t X_NCOLS = get_compile_time_arg_val(4); // qkvzab width in 32-col tiles
    constexpr uint32_t B = get_compile_time_arg_val(5);       // batch streams (1..64)
    constexpr uint32_t N_CORES = get_compile_time_arg_val(6); // active cores (<= 110)
    constexpr uint32_t ZERO_INACT = get_compile_time_arg_val(7); // 1 if B < 4 (partial 32-row tile)
    constexpr uint32_t NC = 4;
    constexpr uint32_t RF = NV / NK;
    constexpr uint32_t NY = 8 + NC;                           // 12
    constexpr uint32_t KT0 = 4 * NK, VT0 = 8 * NK;
    constexpr uint32_t O_NCOLS = 4 * NV;
    constexpr uint32_t W_TOT = B * NV;

    constexpr auto xa = TensorAccessorArgs<8>();
    constexpr auto ch0a = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ch1a = TensorAccessorArgs<ch0a.next_compile_time_args_offset()>();
    constexpr auto wpa = TensorAccessorArgs<ch1a.next_compile_time_args_offset()>();
    constexpr auto onwa = TensorAccessorArgs<wpa.next_compile_time_args_offset()>();
    constexpr auto outa = TensorAccessorArgs<onwa.next_compile_time_args_offset()>();
    constexpr auto dc0a = TensorAccessorArgs<outa.next_compile_time_args_offset()>();
    constexpr auto dc1a = TensorAccessorArgs<dc0a.next_compile_time_args_offset()>();
    constexpr auto metaa = TensorAccessorArgs<dc1a.next_compile_time_args_offset()>();

    uint32_t i = 0;
    const uint32_t cid = get_arg_val<uint32_t>(i++);
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t ch0_addr = get_arg_val<uint32_t>(i++);
    const uint32_t ch1_addr = get_arg_val<uint32_t>(i++);
    const uint32_t wp_addr = get_arg_val<uint32_t>(i++);
    const uint32_t onw_addr = get_arg_val<uint32_t>(i++);
    const uint32_t out_addr = get_arg_val<uint32_t>(i++);
    const uint32_t dc0_addr = get_arg_val<uint32_t>(i++);
    const uint32_t dc1_addr = get_arg_val<uint32_t>(i++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(i++);

    constexpr uint32_t tb = 2048, tf = 4096;
    constexpr uint32_t CH_PAGE = (3 + NT) * 1024;  // 11264 B
    constexpr uint32_t DC_PAGE = 8256;             // 4096 (k) + 4096 (u) + 64 (dec)
    constexpr uint32_t META_BYTES = 320;           // 80 uint32: [0..63]=prev_keep, [64]=pp
    const auto xq = TensorAccessor(xa, x_addr, tb);
    const auto wp = TensorAccessor(wpa, wp_addr, 4096);
    const auto onw = TensorAccessor(onwa, onw_addr, tb);
    const auto out = TensorAccessor(outa, out_addr, tb);
    const auto mt = TensorAccessor(metaa, meta_addr, META_BYTES);

    CircularBuffer cones(cb_ones), cq(cb_q), cw(cb_w), cz(cb_z), conw(cb_onw), cr2(cb_r2);
    CircularBuffer cypk(cb_ypk), cy(cb_y), cqn8(cb_qn8), cout(cb_out), ckn8(cb_kn8);
    CircularBuffer ckqn(cb_kqn), cvrow(cb_vrow), ckc(cb_kc), cdq(cb_dq), cg8(cb_gates8), cot(cb_ot), co(cb_o), cbet(cb_beta);

    // ---- ONE-TIME SETUP (amortized across ALL items on this core!) ----
    cones.reserve_back(1);
    conw.reserve_back(NC);
    const uint32_t pones = cones.get_write_ptr();
    const uint32_t ponw = conw.get_write_ptr();
    const uint32_t pr2_stg = cr2.get_write_ptr();  // temporary L1 scratch before first cr2.push_back!

    noc_async_read(mt.get_noc_addr(0), pr2_stg, META_BYTES);
    for (uint32_t j = 0; j < NC; j++) {
        const uint64_t wa = onw.get_noc_addr(j, 0);
        noc_async_read(wa,       ponw + j * tb,       64);
        noc_async_read(wa + 512, ponw + j * tb + 512, 64);
    }
    const uint32_t pkc0 = ckc.get_write_ptr();
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t z = 0; z < tf; z += 512) noc_async_read(zeros, pkc0 + z, 512);
    {
        uint32_t* p0 = reinterpret_cast<uint32_t*>(pones);
        for (uint32_t w = 0; w < 32; w += 4) {
            p0[w] = 0x3F803F80u; p0[w+1] = 0x3F803F80u; p0[w+2] = 0x3F803F80u; p0[w+3] = 0x3F803F80u;
        }
    }
    const uint32_t pdq0 = cdq.get_write_ptr();
    for (uint32_t slot = 0; slot < 2; slot++) {
        uint32_t* sd = reinterpret_cast<uint32_t*>(pdq0 + (slot * 3 + 2) * tf);
        for (uint32_t w = 0; w < 16; w++) { sd[w] = 0; sd[256 + w] = 0; }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    uint32_t meta[65];
    const volatile tt_l1_ptr uint32_t* mp = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pr2_stg);
    for (uint32_t m = 0; m < B; m++) meta[m] = mp[m];
    const uint32_t pp = mp[64] & 1u;

    const auto ch_in  = TensorAccessor(ch0a, pp ? ch1_addr : ch0_addr, CH_PAGE);
    const auto ch_out = TensorAccessor(ch1a, pp ? ch0_addr : ch1_addr, CH_PAGE);
    const auto dc_out = TensorAccessor(dc1a, pp ? dc0_addr : dc1_addr, DC_PAGE);

    // Binary-double cb_ones[0] (128B -> 2048B) + cb_kc (1 -> 8 tiles) + replicate onw rows 1..NT-1 ONCE!
    {
        const uint64_t o0 = get_noc_addr(pones);
        noc_async_read(o0, pones + 128, 128);
        noc_async_read_barrier();
        noc_async_read(o0, pones + 256, 256);
        noc_async_read_barrier();
        noc_async_read(o0, pones + 512, 512);
        noc_async_read_barrier();
        noc_async_read(o0, pones + 1024, 1024);
        const uint64_t zk = get_noc_addr(pkc0);
        noc_async_read(zk, pkc0 + 1 * tf, tf);
        noc_async_read_barrier();
        noc_async_read(zk, pkc0 + 2 * tf, 2 * tf);
        noc_async_read_barrier();
        noc_async_read(zk, pkc0 + 4 * tf, 4 * tf);
        for (uint32_t k = 0; k < NC; k++) {
            uint32_t* f0 = reinterpret_cast<uint32_t*>(ponw + k * tb);
            uint32_t* f1 = reinterpret_cast<uint32_t*>(ponw + k * tb + 512);
            for (uint32_t r = 1; r < NT; r++) {
                copy8_u32(f0 + r * 8, f0);
                copy8_u32(f1 + r * 8, f1);
            }
        }
        noc_async_read_barrier();
    }
    cones.push_back(1);
    conw.push_back(NC);

    constexpr uint32_t NB = NT * 32;  // 256 B per face

    // ---- MULTI-ITEM LOOP: process all assigned (b, hv) work-items! ----
    for (uint32_t item = cid; item < W_TOT; item += N_CORES) {
        const uint32_t b = item / NV;
        const uint32_t hv = item - b * NV;
        const uint32_t hk = hv / RF;
        constexpr uint32_t B_PER_TILE = 32u / NT;
        const uint32_t rt = b / B_PER_TILE;             // 32-row tile index
        const uint32_t row0 = (b % B_PER_TILE) * NT;
        const uint32_t f_off0 = (row0 >> 4) * 1024u + (row0 & 15u) * 32u;
        const uint32_t f_off1 = f_off0 + 512u;
        const uint32_t x_t0 = rt * X_NCOLS;
        const uint32_t o_t0 = rt * O_NCOLS;
        const uint32_t kp = meta[b];            // 0..8 conv_hist start offset

        // ---- Phase 1: conv_hist_in[kp..kp+2] + wpk5 + Q/K/V reads -> unblock Compute ASAP! ----
        cq.reserve_back(3 + NT);
        cw.reserve_back(4);
        cr2.reserve_back(1);
        cy.reserve_back(NY);
        const uint32_t pq = cq.get_write_ptr(), pw = cw.get_write_ptr(), py = cy.get_write_ptr();

        {
            const uint64_t cp0 = ch_in.get_noc_addr(item, 0);
            for (uint32_t m = 0; m < 3; m++) {
                noc_async_read(cp0 + (kp + m) * 1024u, pq + m * tb, 1024);
            }
            const uint64_t wp0 = wp.get_noc_addr(hv, 0);
            for (uint32_t t = 0; t < 4; t++) {
                noc_async_read(wp0 + t * 1024u, pw + t * tb, 1024);
            }
        }
        for (uint32_t t = 0; t < 4; t++) {
            const uint32_t t_ord = (t + hv) & 3u;
            const uint64_t qa = xq.get_noc_addr(x_t0 + 4 * hk + t_ord, 0);
            const uint64_t ka = xq.get_noc_addr(x_t0 + KT0 + 4 * hk + t_ord, 0);
            noc_async_read(qa + f_off0, py + t_ord * tb,             NB);
            noc_async_read(qa + f_off1, py + t_ord * tb + 512,       NB);
            noc_async_read(ka + f_off0, py + (4 + t_ord) * tb,       NB);
            noc_async_read(ka + f_off1, py + (4 + t_ord) * tb + 512, NB);
        }
        for (uint32_t j = 0; j < NC; j++) {
            const uint64_t va = xq.get_noc_addr(x_t0 + VT0 + 4 * hv + j, 0);
            noc_async_read(va + f_off0, py + (8 + j) * tb,       NB);
            noc_async_read(va + f_off1, py + (8 + j) * tb + 512, NB);
        }
        for (uint32_t tk = 0; tk < NT; tk++) {
            noc_async_read(zeros, pq + (3 + tk) * tb,       512);
            noc_async_read(zeros, pq + (3 + tk) * tb + 512, 512);
        }
        noc_async_read_barrier();

        cw.push_back(4);
        cr2.push_back(1);

        // Scatter cb_y[0..11] -> cb_q[3..3+NT-1] (ALL 12 rows: Q[0..3], K[4..7], V[8..11]!)
        noc_async_read_one_packet_set_state(get_noc_addr(0), 32);
        for (uint32_t tk = 0; tk < NT; tk++) {
            const uint32_t dq = pq + (3 + tk) * tb;
            const uint32_t ro = tk * 32;
            for (uint32_t k = 0; k < 12; k++) {
                const uint32_t sy = py + k * tb;
                noc_async_read_one_packet_with_state(sy + ro,       dq + k * 32);
                noc_async_read_one_packet_with_state(sy + 512 + ro, dq + 512 + k * 32);
            }
            noc_async_read_barrier();
            cq.push_back((tk == 0) ? 4 : 1);
        }

        // ---- Phase 2: Unpack ALL NT Conv+SiLU tiles -> 8-row Q8[0..3], K8[4..7], V8[8..11] ----
        for (uint32_t tk = 0; tk < NT; tk++) {
            cypk.wait_front(1);
            const uint32_t s = cypk.get_read_ptr();
            const uint32_t ro = tk * 32;
            for (uint32_t k = 0; k < 12; k++) {
                const uint32_t d = py + k * tb;
                const uint32_t so = k * 32;
                noc_async_read_one_packet_with_state(s + so,       d + ro);
                noc_async_read_one_packet_with_state(s + 512 + so, d + 512 + ro);
            }
            cypk.pop_front(1);
        }
        if constexpr (NT < 8) {
            for (uint32_t tk = NT; tk < 8; tk++) {
                const uint32_t ro = tk * 32;
                for (uint32_t k = 0; k < 8; k++) {
                    const uint32_t d = py + k * tb;
                    noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, d + ro);
                    noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, d + 512 + ro);
                }
            }
        }
        noc_async_read_barrier();
        cy.push_back(NY);

        // ---- Phase 3 (overlapped with Compute Phase B2!): conv_hist_out DRAM write + z read ----
        {
            const uint64_t ch0 = ch_out.get_noc_addr(item, 0);
            for (uint32_t m = 0; m < 3 + NT; m++) {
                noc_async_write(pq + m * tb, ch0 + m * 1024u, 1024);
            }
        }
        if constexpr (ZERO_INACT == 1) {
            if (b == 0) {
                for (uint32_t k = 0; k < NC; k++) {
                    const uint64_t oaddr = out.get_noc_addr(o_t0 + 4 * hv + k, 0);
                    for (uint32_t rb = B; rb < B_PER_TILE; rb++) {
                        const uint32_t r0 = rb * NT;
                        const uint32_t fo0 = (r0 >> 4) * 1024u + (r0 & 15u) * 32u;
                        noc_async_write(MEM_ZEROS_BASE, oaddr + fo0,       NB);
                        noc_async_write(MEM_ZEROS_BASE, oaddr + fo0 + 512, NB);
                    }
                }
            }
        }
        cz.reserve_back(NC);
        const uint32_t pz = cz.get_write_ptr();
        for (uint32_t j = 0; j < NC; j++) {
            const uint64_t za = xq.get_noc_addr(x_t0 + ZT0 + 4 * hv + j, 0);
            noc_async_read(za + f_off0, pz + j * tb,       NB);
            noc_async_read(za + f_off1, pz + j * tb + 512, NB);
        }
        noc_async_read_barrier();
        cz.push_back(NC);

        // ---- Phase 4: Stream per-tk inputs + write k_norm[0..7]/decay[0..7] -> delta_cache_out + local scatter_o ----
        cqn8.wait_front(4);
        ckn8.wait_front(4);
        cg8.wait_front(3);
        const uint32_t pqn8 = cqn8.get_read_ptr();
        const uint32_t pkn8 = ckn8.get_read_ptr();
        const uint32_t pg8  = cg8.get_read_ptr();
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* g_dec = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pg8 + 0 * tf);
        const volatile tt_l1_ptr uint32_t* g_bet = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pg8 + 1 * tf);
        const volatile tt_l1_ptr uint32_t* g_qk  = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pg8 + 2 * tf);

        // Write compact k_norm[0..7] (4096 B) + decay[0..7] (64 B) -> delta_cache_out[item] (overlaps tk=0..7!)
        {
            const uint64_t dca = dc_out.get_noc_addr(item, 0);
            for (uint32_t c = 0; c < 4; c++) {
                noc_async_write(pkn8 + c * tf,        dca + c * 1024u,        512);
                noc_async_write(pkn8 + c * tf + 1024, dca + c * 1024u + 512u, 512);
            }
            volatile tt_l1_ptr uint32_t* dec_stg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pg8 + 2048u);  // unused Face 2 of cb_gates8[0]
            for (uint32_t tk = 0; tk < NT; tk++) dec_stg[tk] = g_dec[tk * 16u];
            asm volatile("" ::: "memory");
            noc_async_write(pg8 + 2048u, dca + 8192u, 64);
        }

        co.reserve_back(4);
        const uint32_t obase = co.get_write_ptr();

        auto scatter_o = [&](uint32_t otk) {
            cot.wait_front(NC);
            const uint32_t pot = cot.get_read_ptr();
            const uint32_t row_off = otk * 64u;
            for (uint32_t j = 0; j < NC; j++) {
                const uint32_t src_t = pot + j * tf;
                const uint32_t dst_t = obase + j * tf;
                noc_async_read_one_packet_with_state(src_t,        dst_t + row_off);
                noc_async_read_one_packet_with_state(src_t + 1024, dst_t + 1024 + row_off);
            }
            cot.pop_front(NC);
        };

        noc_async_read_one_packet_set_state(get_noc_addr(0), 64);
        for (uint32_t tk = 0; tk < NT; tk++) {
            ckqn.reserve_back(4);
            ckc.reserve_back(4);
            cvrow.reserve_back(NC);
            cdq.reserve_back(3);
            cbet.reserve_back(1);

            const uint32_t pkqn = ckqn.get_write_ptr();
            const uint32_t pkc  = ckc.get_write_ptr();
            const uint32_t pv   = cvrow.get_write_ptr();
            const uint32_t pdq  = cdq.get_write_ptr();
            const uint32_t pbet = cbet.get_write_ptr();

            const uint32_t sro_b = tk * 64u;
            for (uint32_t c = 0; c < 4; c++) {
                const uint32_t sk_a = pkn8 + c * tf + sro_b;
                const uint32_t sq_a = pqn8 + c * tf + sro_b;
                const uint32_t dk_a = pkqn + c * tf;
                noc_async_read_one_packet_with_state(sk_a,        dk_a);
                noc_async_read_one_packet_with_state(sq_a,        dk_a + 64);
                noc_async_read_one_packet_with_state(sk_a + 1024, dk_a + 1024);
                noc_async_read_one_packet_with_state(sq_a + 1024, dk_a + 1088);
            }
            const uint32_t sro = tk * 16u;
            if (tk < NT - 1) {  // tk == NT - 1 skips Step 4!
                for (uint32_t c = 0; c < 4; c++) {
                    const volatile tt_l1_ptr uint32_t* sk = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pkn8 + c * tf);
                    uint32_t* dkc  = reinterpret_cast<uint32_t*>(pkc + c * tf);
                    for (uint32_t w = 0; w < 16; w += 4) {
                        uint32_t k0 = sk[sro + w], k1 = sk[sro + w + 1], k2 = sk[sro + w + 2], k3 = sk[sro + w + 3];
                        dkc[w * 16] = k0; dkc[(w+1)*16] = k1; dkc[(w+2)*16] = k2; dkc[(w+3)*16] = k3;
                    }
                    for (uint32_t w = 0; w < 16; w += 4) {
                        uint32_t k0 = sk[256+sro+w], k1 = sk[256+sro+w+1], k2 = sk[256+sro+w+2], k3 = sk[256+sro+w+3];
                        dkc[512 + w*16] = k0; dkc[512 + (w+1)*16] = k1; dkc[512 + (w+2)*16] = k2; dkc[512 + (w+3)*16] = k3;
                    }
                }
            }
            const uint32_t vro = tk * 8u;
            for (uint32_t j = 0; j < NC; j++) {
                const uint32_t* sv = reinterpret_cast<const uint32_t*>(py + (8 + j) * tb);
                uint32_t* dv = reinterpret_cast<uint32_t*>(pv + j * tb);
                copy8_u32(dv, sv + vro);
                copy8_u32(dv + 128, sv + 128 + vro);
            }
            uint32_t* d_dec = reinterpret_cast<uint32_t*>(pdq + 0 * tf);
            uint32_t* d_qk  = reinterpret_cast<uint32_t*>(pdq + 1 * tf);
            uint32_t* d_shd = reinterpret_cast<uint32_t*>(pdq + 2 * tf);
            const uint32_t dval = g_dec[sro];
            d_dec[0] = dval;
            d_qk[0]  = g_qk[sro];
            d_shd[1] = dval;
            uint32_t* d_bet = reinterpret_cast<uint32_t*>(pbet);
            const uint32_t bval = g_bet[sro];
            for (uint32_t w = 0; w < 16; w += 4) {
                d_bet[w] = bval; d_bet[w+1] = bval; d_bet[w+2] = bval; d_bet[w+3] = bval;
                d_bet[256+w] = bval; d_bet[256+w+1] = bval; d_bet[256+w+2] = bval; d_bet[256+w+3] = bval;
            }
            noc_async_read_barrier();

            ckqn.push_back(4);
            ckc.push_back(4);
            cvrow.push_back(NC);
            cdq.push_back(3);
            cbet.push_back(1);
            if (tk >= 2) scatter_o(tk - 2);
        }

        for (uint32_t otk = (NT >= 2 ? NT - 2 : 0); otk < NT; otk++) scatter_o(otk);
        noc_async_read_barrier();
        co.push_back(4);

        // Drain conv_hist_out + delta_cache_out writes before popping ckn8 / cg8!
        noc_async_write_barrier();
        cqn8.pop_front(4);
        ckn8.pop_front(4);
        cg8.pop_front(3);

        // Write NT rows of cb_out[0..3] -> L1/DRAM out at (rt, row0..row0+NT-1)!
        cout.wait_front(NC);
        const uint32_t po = cout.get_read_ptr();
        for (uint32_t k = 0; k < NC; k++) {
            const uint64_t oaddr = out.get_noc_addr(o_t0 + 4 * hv + k, 0);
            noc_async_write(po + k * tb,       oaddr + f_off0, NB);
            noc_async_write(po + k * tb + 512, oaddr + f_off1, NB);
        }
        noc_async_write_barrier();
        cout.pop_front(NC);
    }
}
