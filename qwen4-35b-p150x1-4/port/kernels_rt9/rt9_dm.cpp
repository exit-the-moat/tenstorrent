// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Q4_RT9_FUSE v4 (9*KS cores, KS in {4, 8}):
//   Single-program fused Router9 Matmul ([1,2048] @ [2048,288]) + parallel Top-8 + fused Softmax + Sigmoid(col 256).
//   - Dual-NOC 8-bank staggered weight burst (half cores swap bank halves so both NOC 0 & NOC 1 hit all 8 DRAM banks!).
//   - (KS-1)-way K-split fp32 reduction in DST[0] on (nt, 0) via 4-instr sfpi row-0 add.
//   - Parallel local top-8 across reducers nt=0..7 -> 32 B sorted candidates to (0, 0) -> early-exit merge + fused softmax.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a0 = 0, cb_a1 = 1, cb_w0 = 2, cb_w1 = 3, cb_p = 4;
constexpr uint32_t cb_kred = 5, cb_sum = 6, cb_logits = 7, cb_idx = 8;
constexpr uint32_t cb_x = 9, cb_m = 10, cb_ones = 11, cb_e = 12;
constexpr uint32_t cb_g = 14, cb_gs = 15, cb_out = 16;

constexpr uint32_t BF_PAGE = 2048;

void kernel_main() {
    constexpr uint32_t ROLE  = get_compile_time_arg_val(0);
    constexpr uint32_t WPAGE = get_compile_time_arg_val(1);
    constexpr uint32_t C0X   = get_compile_time_arg_val(2);
    constexpr uint32_t C0Y   = get_compile_time_arg_val(3);
    constexpr uint32_t KS    = get_compile_time_arg_val(4);  // 4 or 8
    constexpr uint32_t HALF  = 32 / KS;                      // tiles per RISC (8 for KS=4, 4 for KS=8)
    constexpr auto xm_a  = TensorAccessorArgs<5>();
    constexpr auto w_a   = TensorAccessorArgs<xm_a.next_compile_time_args_offset()>();
    constexpr auto val_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto idx_a = TensorAccessorArgs<val_a.next_compile_time_args_offset()>();

    const uint32_t xm_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr   = get_common_arg_val<uint32_t>(1);
    const uint32_t val_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t nt = get_arg_val<uint32_t>(0);
    const uint32_t ks = get_arg_val<uint32_t>(1);
    const uint32_t rx = get_arg_val<uint32_t>(2);
    const uint32_t ry = get_arg_val<uint32_t>(3);

    const auto xm = TensorAccessor(xm_a, xm_addr, BF_PAGE);
    const auto ww = TensorAccessor(w_a, w_addr, WPAGE);

    CircularBuffer ckred(cb_kred), clog(cb_logits);
    ckred.reserve_back(KS - 1);
    clog.reserve_back(1);
    const uint32_t kred_l1   = ckred.get_write_ptr();
    const uint32_t logits_l1 = clog.get_write_ptr();

    // Swap first/second half on odd ks so BOTH NOC 0 and NOC 1 hit all 8 DRAM banks evenly!
    const uint32_t swap = ks & 1;
    const uint32_t k_base = ks * (2 * HALF);
    const uint32_t my_off = (ROLE ^ swap) ? HALF : 0;
    const uint32_t my_k0  = k_base + my_off;

    if constexpr (ROLE == 0) {
        CircularBuffer ca(cb_a0), cw(cb_w0);
        ca.reserve_back(HALF);
        cw.reserve_back(HALF);
        const uint32_t pa = ca.get_write_ptr();
        const uint32_t pw = cw.get_write_ptr();
        const uint32_t w_base = nt * 64 + my_k0;
        for (uint32_t i = 0; i < HALF; i++) {
            const uint64_t src = xm.get_noc_addr(my_k0 + i);
            noc_async_read(src, pa + i * BF_PAGE, 64);
            noc_async_read(src + 512, pa + i * BF_PAGE + 512, 64);
        }
        for (uint32_t i = 0; i < HALF; i++) {
            const uint32_t ii = (i + nt + ks) & (HALF - 1);
            noc_async_read(ww.get_noc_addr(w_base + ii), pw + ii * WPAGE, WPAGE);
        }
        noc_async_read_barrier();
        ca.push_back(HALF);
        cw.push_back(HALF);

        if (nt == 0 && ks == 0) {
            CircularBuffer cones(cb_ones);
            cones.reserve_back(1);
            const uint32_t po = cones.get_write_ptr();
            const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
            for (uint32_t z = 0; z < BF_PAGE; z += 512) {
                noc_async_read(zeros, po + z, 512);
            }
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(po);
            for (uint32_t r = 0; r < 8; r++) {
                o32[r * 8 + 0] = 0x3F803F80u;
                o32[r * 8 + 1] = 0x3F803F80u;
                o32[r * 8 + 2] = 0x3F803F80u;
                o32[r * 8 + 3] = 0x3F803F80u;
            }
            asm volatile("" ::: "memory");
            cones.push_back(1);
        }
    } else {
        CircularBuffer ca(cb_a1), cw(cb_w1), cp(cb_p);
        ca.reserve_back(HALF);
        cw.reserve_back(HALF);
        const uint32_t pa = ca.get_write_ptr();
        const uint32_t pw = cw.get_write_ptr();
        const uint32_t w_base = nt * 64 + my_k0;
        for (uint32_t i = 0; i < HALF; i++) {
            const uint64_t src = xm.get_noc_addr(my_k0 + i);
            noc_async_read(src, pa + i * BF_PAGE, 64);
            noc_async_read(src + 512, pa + i * BF_PAGE + 512, 64);
        }
        for (uint32_t i = 0; i < HALF; i++) {
            const uint32_t ii = (i + nt + ks) & (HALF - 1);
            noc_async_read(ww.get_noc_addr(w_base + ii), pw + ii * WPAGE, WPAGE);
        }
        noc_async_read_barrier();
        ca.push_back(HALF);
        cw.push_back(HALF);

        if (ks > 0) {
            cp.wait_front(1);
            const uint32_t pp = cp.get_read_ptr();
            const uint32_t slot_off = (ks - 1) * BF_PAGE;
            noc_async_write(pp, get_noc_addr(rx, ry, kred_l1 + slot_off), 32);
            if (nt < 8) {
                noc_async_write(pp + 512, get_noc_addr(rx, ry, kred_l1 + slot_off + 512), 32);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rx, ry, get_semaphore(0)), 1);
            noc_async_atomic_barrier();
            cp.pop_front(1);
            return;
        }

        volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_wait(sem0, KS - 1);
        ckred.push_back(KS - 1);

        CircularBuffer csum(cb_sum);
        csum.wait_front(1);
        const uint32_t ps = csum.get_read_ptr();

        if (nt == 8) {
            noc_async_write(ps, get_noc_addr(C0X, C0Y, logits_l1 + 8 * 32), 16);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(C0X, C0Y, get_semaphore(1)), 1);
            noc_async_atomic_barrier();
            csum.pop_front(1);
            return;
        }

        invalidate_l1_cache();
        constexpr uint32_t K = 8;
        uint32_t best_key[K], best_id[K];
        uint16_t best_raw[K];
        for (uint32_t j = 0; j < K; j++) {
            best_key[j] = 0;
            best_id[j] = 0;
            best_raw[j] = 0;
        }
        uint32_t kth = 0;

        auto scan16 = [&](const volatile tt_l1_ptr uint32_t* wp, uint32_t e_base) {
            for (uint32_t i = 0; i < 8; i++) {
                const uint32_t pair = wp[i];
                for (uint32_t h = 0; h < 2; h++) {
                    const uint32_t u = h ? (pair >> 16) : (pair & 0xFFFFu);
                    const uint32_t key = ((u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u)) + 1;
                    if (key <= kth) continue;
                    const uint32_t e = e_base + 2 * i + h;
                    uint32_t j = K - 1;
                    while (j > 0 && key > best_key[j - 1]) {
                        best_key[j] = best_key[j - 1];
                        best_id[j] = best_id[j - 1];
                        best_raw[j] = best_raw[j - 1];
                        j--;
                    }
                    best_key[j] = key;
                    best_id[j] = e;
                    best_raw[j] = static_cast<uint16_t>(u);
                    kth = best_key[K - 1];
                }
            }
        };

        scan16(reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps), nt * 32);
        scan16(reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ps + 512), nt * 32 + 16);
        csum.pop_front(1);

        if (nt > 0) {
            volatile tt_l1_ptr uint32_t* out_pk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(logits_l1);
            for (uint32_t j = 0; j < K; j++) {
                out_pk[j] = (static_cast<uint32_t>(best_raw[j]) << 16) | best_id[j];
            }
            asm volatile("" ::: "memory");
            noc_async_write(logits_l1, get_noc_addr(C0X, C0Y, logits_l1 + nt * 32), 32);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(C0X, C0Y, get_semaphore(1)), 1);
            noc_async_atomic_barrier();
            return;
        }

        CircularBuffer ci(cb_idx), cx(cb_x), cm(cb_m), cg(cb_g), cgs(cb_gs), cout(cb_out);
        ci.reserve_back(1);
        cx.reserve_back(1);
        cm.reserve_back(1);
        cg.reserve_back(1);

        volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        noc_semaphore_wait(sem1, 8);
        invalidate_l1_cache();

        const uint16_t g_raw = *reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(logits_l1 + 8 * 32);
        volatile tt_l1_ptr uint16_t* g16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cg.get_write_ptr());
        g16[0] = g_raw;
        asm volatile("" ::: "memory");
        cg.push_back(1);

        const volatile tt_l1_ptr uint32_t* all_pk = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(logits_l1);
        for (uint32_t t = 1; t < 8; t++) {
            const volatile tt_l1_ptr uint32_t* blk = all_pk + t * 8;
            for (uint32_t i = 0; i < K; i++) {
                const uint32_t pk = blk[i];
                const uint32_t u = pk >> 16;
                const uint32_t key = ((u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u)) + 1;
                if (key <= kth) break;
                const uint32_t e = pk & 0xFFFFu;
                uint32_t j = K - 1;
                while (j > 0 && key > best_key[j - 1]) {
                    best_key[j] = best_key[j - 1];
                    best_id[j] = best_id[j - 1];
                    best_raw[j] = best_raw[j - 1];
                    j--;
                }
                best_key[j] = key;
                best_id[j] = e;
                best_raw[j] = static_cast<uint16_t>(u);
                kth = best_key[K - 1];
            }
        }

        volatile tt_l1_ptr uint16_t* x16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cx.get_write_ptr());
        volatile tt_l1_ptr uint16_t* m16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cm.get_write_ptr());
        volatile tt_l1_ptr uint16_t* iw  = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ci.get_write_ptr());
        const uint16_t mx_raw = best_raw[0];
        for (uint32_t j = 0; j < K; j++) {
            x16[j] = best_raw[j];
            m16[j] = mx_raw;
            iw[j]  = static_cast<uint16_t>(best_id[j]);
        }
        iw[K] = 256u;
        for (uint32_t j = K; j < 16; j++) {
            x16[j] = 0;
            m16[j] = 0;
        }
        for (uint32_t j = 0; j < 16; j++) {
            x16[256 + j] = 0;
            m16[256 + j] = 0;
        }
        asm volatile("" ::: "memory");
        cx.push_back(1);
        cm.push_back(1);

        const auto idx_acc = TensorAccessor(idx_a, idx_addr, 18);
        const auto val_acc = TensorAccessor(val_a, val_addr, BF_PAGE);
        noc_async_write(ci.get_write_ptr(), idx_acc.get_noc_addr(0), 18);

        cout.wait_front(1);
        cgs.wait_front(1);
        invalidate_l1_cache();
        const uint16_t gsig = *reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cgs.get_read_ptr());
        const uint32_t vptr = cout.get_read_ptr();
        volatile tt_l1_ptr uint16_t* v16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(vptr);
        v16[K] = gsig;
        asm volatile("" ::: "memory");
        noc_async_write(vptr, val_acc.get_noc_addr(0), 64);
        noc_async_write_barrier();
        cgs.pop_front(1);
        cout.pop_front(1);
    }
}
