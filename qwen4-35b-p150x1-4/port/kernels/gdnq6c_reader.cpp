// SPDX-License-Identifier: Apache-2.0
// gdnq6c_reader.cpp: Batched-prepass chained T-row (T=8, CS=2, NC=2) GDN verify reader (Q4_GDN6C=1).
//   - Stateful 32-B local-L1 NOC scatter (cb_y <-> cb_q) + 64-B stateful NOC (dkqn & local cb_o).
//   - Reader owns o[0..7] scatter, SEMO peer sync, and cb_out -> L1 out on NOC0 so Compute Phase D
//     overlaps 100% with Writer's S[0..7] DRAM snapshot streaming on NOC1!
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
    constexpr uint32_t CS = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);  // 8
    constexpr uint32_t SEMO = get_compile_time_arg_val(5);
    constexpr uint32_t NC = 4 / CS;                       // 2
    constexpr uint32_t RF = NV / NK;                      // 2
    constexpr uint32_t NY = 8 + NC;                       // 10
    constexpr uint32_t KT0 = 4 * NK, VT0 = 8 * NK;

    constexpr auto xa = TensorAccessorArgs<6>();
    constexpr auto cpa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto wpa = TensorAccessorArgs<cpa.next_compile_time_args_offset()>();
    constexpr auto onwa = TensorAccessorArgs<wpa.next_compile_time_args_offset()>();
    constexpr auto outa = TensorAccessorArgs<onwa.next_compile_time_args_offset()>();
#ifdef GDN5C_CHIST
    constexpr auto cha = TensorAccessorArgs<outa.next_compile_time_args_offset()>();
#endif

    uint32_t i = 0;
    const uint32_t core_id = get_arg_val<uint32_t>(i++);
    const uint32_t hv = get_arg_val<uint32_t>(i++);
    const uint32_t ci = get_arg_val<uint32_t>(i++);
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t cp_addr = get_arg_val<uint32_t>(i++);
    const uint32_t wp_addr = get_arg_val<uint32_t>(i++);
    const uint32_t onw_addr = get_arg_val<uint32_t>(i++);
    const uint32_t out_addr = get_arg_val<uint32_t>(i++);
    uint32_t px_[3] = {0, 0, 0}, py_[3] = {0, 0, 0};
    if constexpr (CS > 1) {
        for (uint32_t p = 0; p < CS - 1; p++) {
            px_[p] = get_arg_val<uint32_t>(i++);
            py_[p] = get_arg_val<uint32_t>(i++);
        }
    }
#ifdef GDN5C_CHIST
    const uint32_t ch_addr = get_arg_val<uint32_t>(i++);
#endif

    const uint32_t hk = hv / RF;
    const uint32_t c0 = ci * NC;

    constexpr uint32_t tb = 2048, tf = 4096;
    const auto xq = TensorAccessor(xa, x_addr, tb);
    const auto cp = TensorAccessor(cpa, cp_addr, 3072);
    const auto wp = TensorAccessor(wpa, wp_addr, 4096);
    const auto onw = TensorAccessor(onwa, onw_addr, tb);
    const auto out = TensorAccessor(outa, out_addr, tb);
#ifdef GDN5C_CHIST
    const auto ch = TensorAccessor(cha, ch_addr, (3 + NT) * 1024);
#endif

    CircularBuffer cones(cb_ones), cq(cb_q), cw(cb_w), cz(cb_z), conw(cb_onw), cr2(cb_r2);
    CircularBuffer cypk(cb_ypk), cy(cb_y), cqn8(cb_qn8), cout(cb_out), ckn8(cb_kn8);
    CircularBuffer ckqn(cb_kqn), cvrow(cb_vrow), ckc(cb_kc), cdq(cb_dq), cg8(cb_gates8), cot(cb_ot), co(cb_o), cbet(cb_beta);

    // ---- Phase 1: conv_pk + wpk5 + 20 coalesced 256-B Q/K/V reads -> unblock Compute ASAP! ----
    cq.reserve_back(3 + NT);
    cw.reserve_back(4);
    cr2.reserve_back(1);
    cy.reserve_back(NY);
    const uint32_t pq = cq.get_write_ptr(), pw = cw.get_write_ptr(), py = cy.get_write_ptr();

    {
        const uint64_t cp0 = cp.get_noc_addr(core_id, 0);
        for (uint32_t m = 0; m < 3; m++) {
            noc_async_read(cp0 + m * 1024, pq + m * tb, 1024);
        }
        const uint64_t wp0 = wp.get_noc_addr(hv, 0);
        for (uint32_t t = 0; t < 4; t++) {
            noc_async_read(wp0 + t * 1024, pw + t * tb, 1024);
        }
    }
    constexpr uint32_t NB = NT * 32;  // 256 B per face
    for (uint32_t t = 0; t < 4; t++) {
        const uint32_t t_ord = (t + hv) & 3;
        const uint64_t qa = xq.get_noc_addr(4 * hk + t_ord, 0);
        const uint64_t ka = xq.get_noc_addr(KT0 + 4 * hk + t_ord, 0);
        noc_async_read(qa,       py + t_ord * tb,             NB);
        noc_async_read(qa + 512, py + t_ord * tb + 512,       NB);
        noc_async_read(ka,       py + (4 + t_ord) * tb,       NB);
        noc_async_read(ka + 512, py + (4 + t_ord) * tb + 512, NB);
    }
    for (uint32_t j = 0; j < NC; j++) {
        const uint64_t va = xq.get_noc_addr(VT0 + 4 * hv + c0 + j, 0);
        noc_async_read(va,       py + (8 + j) * tb,       NB);
        noc_async_read(va + 512, py + (8 + j) * tb + 512, NB);
    }
    cones.reserve_back(1);
    const uint32_t pones = cones.get_write_ptr();
    {
        // Zero faces 0+1 of cb_q[3..3+NT-1] while DRAM/L1 reads are in flight (prevents NaN in unused conv_hist rows!)
        const uint64_t z0 = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t tk = 0; tk < NT; tk++) {
            noc_async_read(z0, pq + (3 + tk) * tb,       512);
            noc_async_read(z0, pq + (3 + tk) * tb + 512, 512);
        }
        uint32_t* p0 = reinterpret_cast<uint32_t*>(pones);
        for (uint32_t w = 0; w < 32; w += 4) {
            p0[w] = 0x3F803F80u; p0[w+1] = 0x3F803F80u; p0[w+2] = 0x3F803F80u; p0[w+3] = 0x3F803F80u;
        }
    }
    noc_async_read_barrier();

    cw.push_back(4);
    cr2.push_back(1);

    // Scatter cb_y[0..9] (rows 0..NT-1) -> cb_q[3..3+NT-1] using hardware stateful 32-B local L1 NOC reads!
    noc_async_read_one_packet_set_state(get_noc_addr(0), 32);
    for (uint32_t tk = 0; tk < NT; tk++) {
        const uint32_t dq = pq + (3 + tk) * tb;
        const uint32_t ro = tk * 32;
        for (uint32_t k = 0; k < 8; k++) {
            const uint32_t sy = py + k * tb;
            noc_async_read_one_packet_with_state(sy + ro,       dq + k * 32);
            noc_async_read_one_packet_with_state(sy + 512 + ro, dq + 512 + k * 32);
        }
        for (uint32_t j = 0; j < NC; j++) {
            const uint32_t sy = py + (8 + j) * tb;
            const uint32_t doff = (8 + c0 + j) * 32;
            noc_async_read_one_packet_with_state(sy + ro,       dq + doff);
            noc_async_read_one_packet_with_state(sy + 512 + ro, dq + 512 + doff);
        }
        noc_async_read_barrier();
        cq.push_back((tk == 0) ? 4 : 1);
    }

    // ---- Phase 2: Hardware stateful 32-B local L1 NOC unpack of ALL NT Conv+SiLU tiles -> 8-row Q8, K8, V8! ----
    for (uint32_t tk = 0; tk < NT; tk++) {
        cypk.wait_front(1);
        const uint32_t s = cypk.get_read_ptr();
        const uint32_t ro = tk * 32;
        for (uint32_t k = 0; k < 8; k++) {
            const uint32_t d = py + k * tb;
            const uint32_t so = k * 32;
            noc_async_read_one_packet_with_state(s + so,       d + ro);
            noc_async_read_one_packet_with_state(s + 512 + so, d + 512 + ro);
        }
        for (uint32_t j = 0; j < NC; j++) {
            const uint32_t d = py + (8 + j) * tb;
            const uint32_t so = (8 + c0 + j) * 32;
            noc_async_read_one_packet_with_state(s + so,       d + ro);
            noc_async_read_one_packet_with_state(s + 512 + so, d + 512 + ro);
        }
        cypk.pop_front(1);
    }
    noc_async_read_barrier();
    cy.push_back(NY);

    // Binary-double cb_ones[0] (128B -> 2048B) hidden behind Compute B2.1 Q8^2!
    {
        const uint64_t o0 = get_noc_addr(pones);
        noc_async_read(o0, pones + 128, 128);
        noc_async_read_barrier();
        noc_async_read(o0, pones + 256, 256);
        noc_async_read_barrier();
        noc_async_read(o0, pones + 512, 512);
        noc_async_read_barrier();
        noc_async_read(o0, pones + 1024, 1024);
        noc_async_read_barrier();
    }
    cones.push_back(1);

    // ---- Phase 3 (overlapped with Compute Phase B2!): conv_hist DRAM writes + inactive out zeroing + z/onw/kc! ----
#ifdef GDN5C_CHIST
    {
        const uint64_t ch0 = ch.get_noc_addr(core_id, 0);
        for (uint32_t m = 0; m < 3 + NT; m++) {
            noc_async_write(pq + m * tb, ch0 + m * 1024, 1024);
        }
    }
#endif
    for (uint32_t k = 0; k < NC; k++) {
        const uint64_t oaddr = out.get_noc_addr(4 * hv + c0 + k, 0);
        noc_async_write(MEM_ZEROS_BASE, oaddr + NT * 32, (16 - NT) * 32);
        noc_async_write(MEM_ZEROS_BASE, oaddr + 512 + NT * 32, (16 - NT) * 32);
        noc_async_write(MEM_ZEROS_BASE, oaddr + 1024, 512);
        noc_async_write(MEM_ZEROS_BASE, oaddr + 1536, 512);
    }
    cz.reserve_back(NC);
    conw.reserve_back(NC);
    const uint32_t pz = cz.get_write_ptr(), ponw = conw.get_write_ptr();
    for (uint32_t j = 0; j < NC; j++) {
        const uint64_t za = xq.get_noc_addr(ZT0 + 4 * hv + c0 + j, 0);
        const uint64_t wa = onw.get_noc_addr(c0 + j, 0);
        noc_async_read(za,       pz + j * tb,       NB);
        noc_async_read(za + 512, pz + j * tb + 512, NB);
        noc_async_read(wa,       ponw + j * tb,       64);
        noc_async_read(wa + 512, ponw + j * tb + 512, 64);
    }
    const uint32_t pkc0 = ckc.get_write_ptr();
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t z = 0; z < tf; z += 512) noc_async_read(zeros, pkc0 + z, 512);
    const uint32_t pdq0 = cdq.get_write_ptr();
    for (uint32_t slot = 0; slot < 2; slot++) {
        uint32_t* sd = reinterpret_cast<uint32_t*>(pdq0 + (slot * 3 + 2) * tf);
        for (uint32_t w = 0; w < 16; w++) { sd[w] = 0; sd[256 + w] = 0; }
    }
    noc_async_read_barrier();
    cz.push_back(NC);
    for (uint32_t k = 0; k < NC; k++) {
        uint32_t* f0 = reinterpret_cast<uint32_t*>(ponw + k * tb);
        uint32_t* f1 = reinterpret_cast<uint32_t*>(ponw + k * tb + 512);
        for (uint32_t r = 1; r < NT; r++) {
            copy8_u32(f0 + r * 8, f0);
            copy8_u32(f1 + r * 8, f1);
        }
    }
    conw.push_back(NC);
    const uint64_t zk = get_noc_addr(pkc0);
    noc_async_read(zk, pkc0 + 1 * tf, tf);
    noc_async_read_barrier();
    noc_async_read(zk, pkc0 + 2 * tf, 2 * tf);
    noc_async_read_barrier();
    noc_async_read(zk, pkc0 + 4 * tf, 4 * tf);
    noc_async_read_barrier();

    // ---- Phase 4: Stream per-tk inputs + scatter o[0..7] on NOC0 (ZERO Writer S[0..7] DRAM writes on NOC0!) ----
    cqn8.wait_front(4);
    ckn8.wait_front(4);
    cg8.wait_front(3);
    const uint32_t pqn8 = cqn8.get_read_ptr();
    const uint32_t pkn8 = ckn8.get_read_ptr();
    const uint32_t pg8  = cg8.get_read_ptr();
    const uint32_t* g_dec = reinterpret_cast<const uint32_t*>(pg8 + 0 * tf);
    const uint32_t* g_bet = reinterpret_cast<const uint32_t*>(pg8 + 1 * tf);
    const uint32_t* g_qk  = reinterpret_cast<const uint32_t*>(pg8 + 2 * tf);
    const uint32_t obase  = co.get_write_ptr();

    auto scatter_o = [&](uint32_t otk) {
        cot.wait_front(NC);
        const uint32_t pot = cot.get_read_ptr();
        const uint32_t row_off = otk * 64;
        for (uint32_t j = 0; j < NC; j++) {
            const uint32_t src_t = pot + j * tf;
            const uint32_t dst_t = obase + (c0 + j) * tf;
            noc_async_read_one_packet_with_state(src_t,        dst_t + row_off);
            noc_async_read_one_packet_with_state(src_t + 1024, dst_t + 1024 + row_off);
            if constexpr (CS > 1) {
                for (uint32_t p = 0; p < CS - 1; p++) {
                    noc_async_write(src_t, get_noc_addr(px_[p], py_[p], dst_t + row_off), 64);
                    noc_async_write(src_t + 1024, get_noc_addr(px_[p], py_[p], dst_t + 1024 + row_off), 64);
                }
            }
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

        const uint32_t sro_b = tk * 64;
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t sk_a = pkn8 + c * tf + sro_b;
            const uint32_t sq_a = pqn8 + c * tf + sro_b;
            const uint32_t dk_a = pkqn + c * tf;
            noc_async_read_one_packet_with_state(sk_a,        dk_a);
            noc_async_read_one_packet_with_state(sq_a,        dk_a + 64);
            noc_async_read_one_packet_with_state(sk_a + 1024, dk_a + 1024);
            noc_async_read_one_packet_with_state(sq_a + 1024, dk_a + 1088);
        }
        const uint32_t sro = tk * 16;
        for (uint32_t c = 0; c < 4; c++) {
            const uint32_t* sk = reinterpret_cast<const uint32_t*>(pkn8 + c * tf);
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
        const uint32_t vro = tk * 8;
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

    // Scatter final o[NT-2], o[NT-1] -> drain local reads + peer writes -> SEMO -> release Compute Phase D IMMEDIATELY!
    for (uint32_t otk = (NT >= 2 ? NT - 2 : 0); otk < NT; otk++) scatter_o(otk);
    noc_async_read_barrier();
    noc_async_write_barrier();
    if constexpr (CS > 1) {
        volatile tt_l1_ptr uint32_t* semo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEMO));
        for (uint32_t p = 0; p < CS - 1; p++) {
            noc_semaphore_inc(get_noc_addr(px_[p], py_[p], get_semaphore(SEMO)), 1);
        }
        noc_semaphore_wait_min(semo, CS - 1);
        noc_semaphore_set(semo, 0);
    }
    co.reserve_back(4);
    co.push_back(4);

    cqn8.pop_front(4);
    ckn8.pop_front(4);
    cg8.pop_front(3);

    // Write all NT rows of cb_out -> L1 out on NOC0 (overlaps Writer's S[6..7] DRAM writes on NOC1!)
    cout.wait_front(NC);
    const uint32_t po = cout.get_read_ptr();
    for (uint32_t k = 0; k < NC; k++) {
        const uint64_t oaddr = out.get_noc_addr(4 * hv + c0 + k, 0);
        noc_async_write(po + k * tb, oaddr, NT * 32);
        noc_async_write(po + k * tb + 512, oaddr + 512, NT * 32);
    }
    noc_async_write_barrier();
    cout.pop_front(NC);
}
