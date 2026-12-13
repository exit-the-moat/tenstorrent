// SPDX-License-Identifier: Apache-2.0
// gdnq5c_reader.cpp (v2 RMSALL): Proven-CB chained T-row (T=8, CS=2, NC=2) GDN verify reader.
//   - wpk5_rm (cb_w=2), conv_pk+x[0..T-1] (cb_q=1), z[0..T-1] (cb_z=3), onw (cb_onw=9, replicated rows 0..T-1),
//     and cb_ones (cb_ones=0) loaded ONCE!
//   - Zeroes cb_y[4..9] ONCE before tk=0; unpacks cb_ypk -> cb_y[0..9] per tk; prefetches x[tk+1] in parallel!
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t cb_ones = 0, cb_q = 1, cb_w = 2, cb_z = 3, cb_onw = 9, cb_r2 = 12, cb_ypk = 15, cb_y = 19;

#define XROW_OFF(f, r) (((r) / 16) * 1024 + (f) * 512 + ((r) % 16) * 32)

void kernel_main() {
    constexpr uint32_t NK = get_compile_time_arg_val(0);
    constexpr uint32_t NV = get_compile_time_arg_val(1);
    constexpr uint32_t ZT0 = get_compile_time_arg_val(2);
    constexpr uint32_t CS = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);  // 8
    constexpr uint32_t NC = 4 / CS;                       // 2
    constexpr uint32_t RF = NV / NK;                      // 2
    constexpr uint32_t NY = 8 + NC;                       // 10
    constexpr uint32_t KT0 = 4 * NK, VT0 = 8 * NK;

    constexpr auto xa = TensorAccessorArgs<5>();
    constexpr auto cpa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto wpa = TensorAccessorArgs<cpa.next_compile_time_args_offset()>();
    constexpr auto onwa = TensorAccessorArgs<wpa.next_compile_time_args_offset()>();
#ifdef GDN5C_CHIST
    constexpr auto cha = TensorAccessorArgs<onwa.next_compile_time_args_offset()>();
#endif

    uint32_t i = 0;
    const uint32_t core_id = get_arg_val<uint32_t>(i++);
    const uint32_t hv = get_arg_val<uint32_t>(i++);
    const uint32_t ci = get_arg_val<uint32_t>(i++);
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t cp_addr = get_arg_val<uint32_t>(i++);
    const uint32_t wp_addr = get_arg_val<uint32_t>(i++);
    const uint32_t onw_addr = get_arg_val<uint32_t>(i++);
#ifdef GDN5C_CHIST
    const uint32_t ch_addr = get_arg_val<uint32_t>(i++);
#endif

    const uint32_t hk = hv / RF;
    const uint32_t c0 = ci * NC;

    constexpr uint32_t tb = 2048;
    const auto xq = TensorAccessor(xa, x_addr, tb);
    const auto cp = TensorAccessor(cpa, cp_addr, 3072);
    const auto wp = TensorAccessor(wpa, wp_addr, 4096);
    const auto onw = TensorAccessor(onwa, onw_addr, tb);
#ifdef GDN5C_CHIST
    const auto ch = TensorAccessor(cha, ch_addr, (3 + NT) * 1024);
#endif
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);

    CircularBuffer cones(cb_ones), cq(cb_q), cw(cb_w), cr2(cb_r2), cy(cb_y), cypk(cb_ypk), cz(cb_z), conw(cb_onw);

    auto read_x_row = [&](uint32_t tk, uint32_t dst) {
        for (uint32_t t = 0; t < 4; t++) {
            const uint32_t cq_page = 4 * hk + t;
            const uint32_t ck_page = KT0 + 4 * hk + t;
            for (uint32_t f = 0; f < 2; f++) {
                const uint32_t soff = XROW_OFF(f, tk);
                const uint32_t doff = f * 512;
                noc_async_read(xq.get_noc_addr(cq_page, soff), dst + doff + t * 32, 32);
                noc_async_read(xq.get_noc_addr(ck_page, soff), dst + doff + (4 + t) * 32, 32);
            }
        }
        for (uint32_t j = 0; j < NC; j++) {
            const uint32_t cv_page = VT0 + 4 * hv + c0 + j;
            for (uint32_t f = 0; f < 2; f++) {
                noc_async_read(xq.get_noc_addr(cv_page, XROW_OFF(f, tk)), dst + f * 512 + (8 + c0 + j) * 32, 32);
            }
        }
    };

    // ---- Phase A1 (ONCE): conv_pk[0..2] + x[0] -> cb_q[0..3], wpk5_rm -> cb_w[0..3], signal cb_r2! ----
    cq.reserve_back(3 + NT);
    cw.reserve_back(4);
    cr2.reserve_back(1);
    const uint32_t pq = cq.get_write_ptr(), pw = cw.get_write_ptr();
    for (uint32_t m = 0; m < 3; m++) {
        noc_async_read(cp.get_noc_addr(core_id, m * 1024), pq + m * tb, 1024);
    }
    for (uint32_t t = 0; t < 4; t++) {
        noc_async_read(wp.get_noc_addr(hv, t * 1024), pw + t * tb, 1024);
    }
    read_x_row(0, pq + 3 * tb);
    noc_async_read_barrier();

    cw.push_back(4);
    cq.push_back(4);
    cr2.push_back(1);
#ifdef GDN5C_CHIST
    for (uint32_t m = 0; m < 4; m++) {
        noc_async_write(pq + m * tb, ch.get_noc_addr(core_id, m * 1024), 1024);
    }
#endif

    // ---- Zero cb_y[4..9] ONCE (overlaps tk=0 conv+gates!) ----
    cy.reserve_back(NY);
    const uint32_t py = cy.get_write_ptr();
    const uint32_t py4 = py + 4 * tb;
    for (uint32_t z = 0; z < tb; z += 512) {
        noc_async_read(zeros, py4 + z, 512);
    }
    noc_async_read_barrier();
    noc_async_read(get_noc_addr(py4), py4 + 1 * tb, 1 * tb);
    noc_async_read_barrier();
    noc_async_read(get_noc_addr(py4), py4 + 2 * tb, 2 * tb);
    noc_async_read_barrier();
    noc_async_read(get_noc_addr(py4), py4 + 4 * tb, 2 * tb);
    noc_async_read_barrier();

    for (uint32_t tk = 0; tk < NT; tk++) {
        if (tk > 0) {
            cy.reserve_back(NY);
        }
        cypk.wait_front(1);
        const uint32_t pypk = cypk.get_read_ptr();
        for (uint32_t k = 0; k < 8; k++) {
            const uint32_t dst_base = py + k * tb;
            noc_async_read(get_noc_addr(pypk + k * 32), dst_base, 32);
            noc_async_read(get_noc_addr(pypk + 512 + k * 32), dst_base + 512, 32);
        }
        for (uint32_t j = 0; j < NC; j++) {
            const uint32_t row = 8 + c0 + j;
            const uint32_t dst_base = py + (8 + j) * tb;
            noc_async_read(get_noc_addr(pypk + row * 32), dst_base, 32);
            noc_async_read(get_noc_addr(pypk + 512 + row * 32), dst_base + 512, 32);
        }
        noc_async_read_barrier();
        cy.push_back(NY);
        cypk.pop_front(1);

        // Prefetch x[tk+1] immediately so Compute starts tk+1 conv with zero wait!
        if (tk + 1 < NT) {
            read_x_row(tk + 1, pq + (4 + tk) * tb);
            noc_async_read_barrier();
            cq.push_back(1);
#ifdef GDN5C_CHIST
            noc_async_write(pq + (4 + tk) * tb, ch.get_noc_addr(core_id, (4 + tk) * 1024), 1024);
#endif
        }

        // Load ALL NT rows of z, replicated onw, and cb_ones ONCE during tk==0 (hidden behind tk=0 delta rule!)
        if (tk == 0) {
            cz.reserve_back(NC);
            conw.reserve_back(NC);
            cones.reserve_back(1);
            const uint32_t pz = cz.get_write_ptr();
            const uint32_t ponw = conw.get_write_ptr();
            for (uint32_t k = 0; k < NC; k++) {
                const uint32_t pt = pz + k * tb;
                const uint32_t po = ponw + k * tb;
                for (uint32_t f = 0; f < 2; f++) {
                    noc_async_read(xq.get_noc_addr(ZT0 + 4 * hv + c0 + k, f * 512), pt + f * 512, NT * 32);
                    noc_async_read(onw.get_noc_addr(c0 + k, f * 512), po + f * 512, 64);
                }
            }
            volatile tt_l1_ptr uint32_t* pones = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cones.get_write_ptr());
            for (uint32_t w = 0; w < 512; w++) pones[w] = 0x3F803F80u;
            cones.push_back(1);
            noc_async_read_barrier();
            cz.push_back(NC);
            for (uint32_t k = 0; k < NC; k++) {
                volatile tt_l1_ptr uint32_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ponw + k * tb);
                volatile tt_l1_ptr uint32_t* f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ponw + k * tb + 512);
                for (uint32_t r = 1; r < NT; r++) {
                    for (uint32_t w = 0; w < 8; w++) {
                        f0[r * 8 + w] = f0[w];
                        f1[r * 8 + w] = f1[w];
                    }
                }
            }
            conw.push_back(NC);
        }
    }
#ifdef GDN5C_CHIST
    noc_async_write_barrier();
#endif
}
