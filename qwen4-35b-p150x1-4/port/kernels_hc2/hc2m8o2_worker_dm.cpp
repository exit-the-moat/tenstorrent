// SPDX-License-Identifier: Apache-2.0
// hc2m8o2_worker_dm.cpp (with optional -DHC2_FUSE_AG4=1 overlapping nw + W1b DRAM prefetch with EDM AllGather on (9,0..3))
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_a = 0, cb_n = 1, cb_ones = 2, cb_w1a = 3, cb_w1b = 4;
constexpr uint32_t cb_p1 = 7, cb_st = 8, cb_rb_out = 15;
constexpr uint32_t cb_zl = 16, cb_rb = 17, cb_w2a = 18, cb_w2b = 19;
constexpr uint32_t cb_p2 = 22, cb_rp = 23, cb_mix = 24, cb_inj = 25;
constexpr uint32_t cb_o = 26, cb_injs = 27, cb_hw = 29, cb_st_ss = 30, cb_st_4 = 31;

// Worker semaphores: 0=SEM_RQ, 1=SEM_ZLA, 2=SEM_RP, 3=SEM_AG (when HC2_FUSE_AG4), 5=SEM_ZLB
// Reducer semaphores: 0=SEM_P1_A/SEM_P1_B1, 3=SEM_SS, 4=SEM_P1_B2
constexpr uint32_t W_SEM_RQ = 0, W_SEM_ZLA = 1, W_SEM_RP = 2, W_SEM_AG = 3, W_SEM_ZLB = 5;
constexpr uint32_t R_SEM_P1_A = 0, R_SEM_P1_B1 = 0, R_SEM_SS = 3, R_SEM_P1_B2 = 4;

constexpr uint32_t BF_PAGE = 2048;
constexpr uint32_t B8_PAGE = 1088;
#ifdef HC2_MIX_BF8
constexpr uint32_t MX_PAGE = B8_PAGE;
#else
constexpr uint32_t MX_PAGE = BF_PAGE;
#endif
constexpr uint32_t ROW8_BYTES = 256;

void kernel_main() {
    constexpr uint32_t ROLE     = get_compile_time_arg_val(0);
    constexpr uint32_t COMBINE  = get_compile_time_arg_val(1);
    constexpr uint32_t FUSE_INJ = get_compile_time_arg_val(2);
    constexpr uint32_t WRITE_H  = get_compile_time_arg_val(3);

    constexpr auto h_a    = TensorAccessorArgs<4>();
    constexpr auto nw_a   = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto w1_a   = TensorAccessorArgs<nw_a.next_compile_time_args_offset()>();
    constexpr auto w2_a   = TensorAccessorArgs<w1_a.next_compile_time_args_offset()>();
    constexpr auto mx_a   = TensorAccessorArgs<w2_a.next_compile_time_args_offset()>();
    constexpr auto ib_a   = TensorAccessorArgs<mx_a.next_compile_time_args_offset()>();
    constexpr auto o_a    = TensorAccessorArgs<ib_a.next_compile_time_args_offset()>();
    constexpr auto iv_a   = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto hout_a = TensorAccessorArgs<iv_a.next_compile_time_args_offset()>();

    const uint32_t h_addr    = get_arg_val<uint32_t>(0);
    const uint32_t nw_addr   = get_arg_val<uint32_t>(1);
    const uint32_t w1_addr   = get_arg_val<uint32_t>(2);
    const uint32_t w2_addr   = get_arg_val<uint32_t>(3);
    const uint32_t mx_addr   = get_arg_val<uint32_t>(4);
    const uint32_t ib_addr   = get_arg_val<uint32_t>(5);
    const uint32_t o_addr    = get_arg_val<uint32_t>(6);
    const uint32_t iv_addr   = get_arg_val<uint32_t>(7);
    const uint32_t hout_addr = get_arg_val<uint32_t>(8);
    const uint32_t m         = get_arg_val<uint32_t>(9);
    const uint32_t rax       = get_arg_val<uint32_t>(10);
    const uint32_t ray       = get_arg_val<uint32_t>(11);
    const uint32_t rbx       = get_arg_val<uint32_t>(12);
    const uint32_t rby       = get_arg_val<uint32_t>(13);
    const uint32_t cx        = get_arg_val<uint32_t>(14);
    const uint32_t cy        = get_arg_val<uint32_t>(15);

    const uint32_t s = m >> 4;
    const uint32_t k_in_s = m & 15;
    const uint32_t w1_p0 = 36 * m;
    const uint32_t w2_p0 = 32 * m;

    if constexpr (ROLE == 0) {
        const auto hh = TensorAccessor(h_a, h_addr, BF_PAGE);
        const auto w1 = TensorAccessor(w1_a, w1_addr, B8_PAGE);
        const auto w2 = TensorAccessor(w2_a, w2_addr, B8_PAGE);
        CircularBuffer ca(cb_a), c1(cb_ones), cw1a(cb_w1a), cw2a(cb_w2a), crb(cb_rb), cz(cb_zl);

        // 1. Read rows 0..7 of h (+ 256-B inj_v if FUSE_INJ) and fill col 0 of cb_ones
        ca.reserve_back(4);
        const uint32_t pa = ca.get_write_ptr();
        {
            for (uint32_t k = 0; k < 4; k++) {
                const uint64_t src = hh.get_noc_addr(4 * m + k);
                noc_async_read(src, pa + k * BF_PAGE, ROW8_BYTES);
                noc_async_read(src + 512, pa + k * BF_PAGE + 512, ROW8_BYTES);
            }
            uint32_t pinjs = 0, iv_tmp = 0;
            if constexpr (FUSE_INJ >= 1) {
                const auto iv = TensorAccessor(iv_a, iv_addr, BF_PAGE);
                CircularBuffer cinjs(cb_injs);
                cinjs.reserve_back(1);
                pinjs = cinjs.get_write_ptr();
                iv_tmp = pinjs + 1024;
                noc_async_read(iv.get_noc_addr(m & 7), iv_tmp, ROW8_BYTES);
            }
            c1.reserve_back(1);
            uint16_t* one16 = reinterpret_cast<uint16_t*>(c1.get_write_ptr());
            #pragma GCC unroll 8
            for (uint32_t r = 0; r < 16; r++) {
                one16[r * 16] = 0x3F80u;
                one16[512 + r * 16] = 0x3F80u;
            }
            asm volatile("" ::: "memory");
            c1.push_back(1);
            noc_async_read_barrier();
            if constexpr (FUSE_INJ >= 1) {
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint16_t* iv16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(iv_tmp);
                uint32_t* p32 = reinterpret_cast<uint32_t*>(pinjs);
                for (uint32_t t = 0; t < 8; t++) {
                    const uint16_t vs = iv16[t * 16 + s];
                    const uint32_t vpack = (uint32_t(vs) << 16) | uint32_t(vs);
                    #pragma GCC unroll 8
                    for (uint32_t i = 0; i < 8; i++) {
                        p32[t * 8 + i] = vpack;
                        p32[128 + t * 8 + i] = vpack;
                    }
                }
                asm volatile("" ::: "memory");
                CircularBuffer(cb_injs).push_back(1);
            }
        }
        ca.push_back(4);

#if defined(HC2_FUSE_AG4) && defined(HC2_EDM_ISO2)
        if constexpr (FUSE_INJ >= 1) {
            volatile tt_l1_ptr uint32_t* sem_ag0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_AG));
            noc_semaphore_wait_min(sem_ag0, 1);
        }
#endif

        // 2. Read W1a (20 bfp8 tiles)
        cw1a.reserve_back(20);
        const uint32_t pw1a = cw1a.get_write_ptr();
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t b = (k + m) & 3;
            noc_async_read(w1.get_noc_addr(w1_p0 + b), pw1a + b * 5 * B8_PAGE, 5 * B8_PAGE);
        }
        noc_async_read_barrier();
        cw1a.push_back(20);

        // 3. Prefetch W2a (16 bfp8 tiles)
        cw2a.reserve_back(16);
        const uint32_t pw2a = cw2a.get_write_ptr();
        const uint32_t b_a0 = (m & 1) ? 4 : 0;
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t b = (k + m) & 3;
            noc_async_read(w2.get_noc_addr(w2_p0 + b_a0 + b), pw2a + b * 4 * B8_PAGE, 4 * B8_PAGE);
        }
        noc_async_read_barrier();
        cw2a.push_back(16);

        // 4. EARLY rq arrival from SR_B[0] (W_SEM_RQ) -> build cb_rb immediately so TRISC computes hmr during zl_wait!
        cz.reserve_back(9);
        const uint32_t t8_addr = cz.get_write_ptr() + 8 * BF_PAGE;
        crb.reserve_back(1);
        volatile tt_l1_ptr uint32_t* sem_rq = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_RQ));
        noc_semaphore_wait_min(sem_rq, 1);
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint16_t* rq16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(t8_addr + 256 + s * 16);
        uint32_t* rb32 = reinterpret_cast<uint32_t*>(crb.get_write_ptr());
        for (uint32_t t = 0; t < 8; t++) {
            const uint16_t rqs = rq16[t];
            const uint32_t rqp = (uint32_t(rqs) << 16) | uint32_t(rqs);
            #pragma GCC unroll 8
            for (uint32_t i = 0; i < 8; i++) {
                rb32[t * 8 + i] = rqp;
                rb32[128 + t * 8 + i] = rqp;
            }
        }
        asm volatile("" ::: "memory");
        crb.push_back(1);

        // 5. Hidden inside zl_wait: write h_new to DRAM h_out + pre-zero cb_inj tail for COMBINE == 1!
        if constexpr (FUSE_INJ >= 1 && WRITE_H == 1) {
            const auto ho = TensorAccessor(hout_a, hout_addr, BF_PAGE);
            CircularBuffer chw(cb_hw);
            chw.wait_front(4);
            const uint32_t phw = chw.get_read_ptr();
            for (uint32_t k = 0; k < 4; k++) {
                const uint64_t dst = ho.get_noc_addr(4 * m + k);
                noc_async_write(phw + k * BF_PAGE, dst, ROW8_BYTES);
                noc_async_write(phw + k * BF_PAGE + 512, dst + 512, ROW8_BYTES);
            }
        }
        uint32_t pinj = 0;
        if constexpr (COMBINE == 1) {
            CircularBuffer cinj(cb_inj);
            cinj.reserve_back(1);
            pinj = cinj.get_write_ptr();
            uint32_t* ip = reinterpret_cast<uint32_t*>(pinj);
            for (uint32_t i = 64; i < 128; i++) ip[i] = 0;
            for (uint32_t i = 192; i < 512; i++) ip[i] = 0;
        }

        // 6. Wait for SR_A[0] (zl[0..3]) -> push 4 immediately so TRISC starts mm2 k=0..3!
        volatile tt_l1_ptr uint32_t* sem_a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_ZLA));
        noc_semaphore_wait_min(sem_a, 1);
        cz.push_back(4);

        // 7. Wait for SR_B[0] (zl[4..7] + v) -> push 5 so TRISC runs mm2 k=4..7 + sigmoid!
        volatile tt_l1_ptr uint32_t* sem_b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_ZLB));
        noc_semaphore_wait_min(sem_b, 1);
        cz.push_back(5);

        // 8. COMBINE == 1 injb DRAM write on NCRISC (100% overlapped with Phase 2 + Combine on BRISC/TRISC!)
        if constexpr (COMBINE == 1) {
            invalidate_l1_cache();
            const auto ib = TensorAccessor(ib_a, ib_addr, BF_PAGE);
            const volatile tt_l1_ptr uint16_t* v16 = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(t8_addr);
            uint32_t* ip = reinterpret_cast<uint32_t*>(pinj);
            for (uint32_t t = 0; t < 8; t++) {
                const uint16_t vs = v16[t * 16 + s];
                const uint32_t vpack = (uint32_t(vs) << 16) | uint32_t(vs);
                #pragma GCC unroll 8
                for (uint32_t i = 0; i < 8; i++) {
                    ip[t * 8 + i] = vpack;
                    ip[128 + t * 8 + i] = vpack;
                }
            }
            asm volatile("" ::: "memory");
            for (uint32_t i = 0; i < 4; i++) {
                noc_async_write(pinj, ib.get_noc_addr(4 * m + i), BF_PAGE);
            }
        }

        if constexpr ((FUSE_INJ >= 1 && WRITE_H == 1) || COMBINE == 1) {
            noc_async_write_barrier();
            if constexpr (FUSE_INJ >= 1 && WRITE_H == 1) {
                CircularBuffer(cb_hw).pop_front(4);
            }
        }
    } else {
        const auto nw = TensorAccessor(nw_a, nw_addr, BF_PAGE);
        const auto w1 = TensorAccessor(w1_a, w1_addr, B8_PAGE);
        const auto w2 = TensorAccessor(w2_a, w2_addr, B8_PAGE);
        const auto mx = TensorAccessor(mx_a, mx_addr, MX_PAGE);
        CircularBuffer cn(cb_n), cw1b(cb_w1b), cw2b(cb_w2b), cp1(cb_p1), cst(cb_st);

        // 1. Read rows 0..7 of nw (+ o_prev if FUSE_INJ).
        //    When HC2_FUSE_AG4 is active, overlap nw DRAM read + W1b DRAM prefetch with EDM AllGather on (9,0..3)!
        cn.reserve_back(4);
        const uint32_t pn = cn.get_write_ptr();
        for (uint32_t k = 0; k < 4; k++) {
            const uint64_t src = nw.get_noc_addr(4 * m + k);
            noc_async_read(src, pn + k * BF_PAGE, ROW8_BYTES);
            noc_async_read(src + 512, pn + k * BF_PAGE + 512, ROW8_BYTES);
        }
#ifdef HC2_FUSE_AG4
        noc_async_read_barrier();
        cn.push_back(4);

#if !defined(HC2_EDM_ISO) && !defined(HC2_EDM_ISO2) && !defined(HC2_EDM_ISO3)
        cw1b.reserve_back(16);
        const uint32_t pw1b = cw1b.get_write_ptr();
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t b = (k + m) & 3;
            noc_async_read(w1.get_noc_addr(w1_p0 + 4 + b), pw1b + b * 4 * B8_PAGE, 4 * B8_PAGE);
        }
#endif

        if constexpr (FUSE_INJ >= 1) {
            volatile tt_l1_ptr uint32_t* sem_ag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_AG));
            noc_semaphore_wait_min(sem_ag, 1);
#ifdef HC2_EDM_ISO
            cw1b.reserve_back(16);
            const uint32_t pw1b = cw1b.get_write_ptr();
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t b = (k + m) & 3;
                noc_async_read(w1.get_noc_addr(w1_p0 + 4 + b), pw1b + b * 4 * B8_PAGE, 4 * B8_PAGE);
            }
#endif

            const auto oo = TensorAccessor(o_a, o_addr, BF_PAGE);
            CircularBuffer co(cb_o);
            constexpr uint32_t NO = (FUSE_INJ >= 2) ? (4u * FUSE_INJ) : 4u;
            co.reserve_back(NO);
            const uint32_t po = co.get_write_ptr();
            const uint32_t om0 = 4 * k_in_s;
            for (uint32_t s_i = 0; s_i < FUSE_INJ; s_i++) {
                const uint32_t p_off = s_i * 64 + om0;
                const uint32_t dst_b = po + s_i * 4 * BF_PAGE;
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t kk = (k + s) & 3;
                    const uint64_t src = oo.get_noc_addr(p_off + kk);
                    noc_async_read(src, dst_b + kk * BF_PAGE, ROW8_BYTES);
                    noc_async_read(src + 512, dst_b + kk * BF_PAGE + 512, ROW8_BYTES);
                }
            }
            noc_async_read_barrier();
            co.push_back(NO);
#if defined(HC2_EDM_ISO2) || defined(HC2_EDM_ISO3)
            // Issue W1b async AFTER pushing cb_o so Compute starts inject+RMSNorm immediately, overlapped with W1b!
            cw1b.reserve_back(16);
            const uint32_t pw1b = cw1b.get_write_ptr();
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t b = (k + m) & 3;
                noc_async_read(w1.get_noc_addr(w1_p0 + 4 + b), pw1b + b * 4 * B8_PAGE, 4 * B8_PAGE);
            }
#endif
        }
#else
        if constexpr (FUSE_INJ >= 1) {
            const auto oo = TensorAccessor(o_a, o_addr, BF_PAGE);
            CircularBuffer co(cb_o);
            constexpr uint32_t NO = (FUSE_INJ >= 2) ? (4u * FUSE_INJ) : 4u;
            co.reserve_back(NO);
            const uint32_t po = co.get_write_ptr();
            const uint32_t om0 = 4 * k_in_s;
            for (uint32_t s_i = 0; s_i < FUSE_INJ; s_i++) {
                const uint32_t p_off = s_i * 64 + om0;
                const uint32_t dst_b = po + s_i * 4 * BF_PAGE;
                for (uint32_t k = 0; k < 4; k++) {
                    const uint32_t kk = (k + s) & 3;
                    const uint64_t src = oo.get_noc_addr(p_off + kk);
                    noc_async_read(src, dst_b + kk * BF_PAGE, ROW8_BYTES);
                    noc_async_read(src + 512, dst_b + kk * BF_PAGE + 512, ROW8_BYTES);
                }
            }
        }
        noc_async_read_barrier();
        cn.push_back(4);
        if constexpr (FUSE_INJ >= 1) CircularBuffer(cb_o).push_back((FUSE_INJ >= 2) ? (4u * FUSE_INJ) : 4u);

        // 2. Issue W1b async, then stage ss IMMEDIATELY while W1b is in flight!
        cw1b.reserve_back(16);
        const uint32_t pw1b = cw1b.get_write_ptr();
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t b = (k + m) & 3;
            noc_async_read(w1.get_noc_addr(w1_p0 + 4 + b), pw1b + b * 4 * B8_PAGE, 4 * B8_PAGE);
        }
#endif

        const uint32_t ss_dst = CircularBuffer(cb_st_ss).get_write_ptr();
        const uint32_t ss_scratch = CircularBuffer(cb_rb_out).get_write_ptr();
        {
            cp1.wait_front(1);
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint16_t* ss_in = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(cp1.get_read_ptr());
            volatile tt_l1_ptr uint16_t* ss_pk = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ss_scratch);
            for (uint32_t t = 0; t < 8; t++) ss_pk[t] = ss_in[t * 16];
            for (uint32_t t = 8; t < 16; t++) ss_pk[t] = 0;
            asm volatile("" ::: "memory");
            noc_async_write(ss_scratch, get_noc_addr(rax, ray, ss_dst + k_in_s * 32), 16);
            noc_async_write(ss_scratch + 16, get_noc_addr(rax, ray, ss_dst + 1024 + k_in_s * 32), 16);
            noc_async_write(ss_scratch, get_noc_addr(rbx, rby, ss_dst + k_in_s * 32), 16);
            noc_async_write(ss_scratch + 16, get_noc_addr(rbx, rby, ss_dst + 1024 + k_in_s * 32), 16);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rax, ray, get_semaphore(R_SEM_SS)), 1);
            noc_semaphore_inc(get_noc_addr(rbx, rby, get_semaphore(R_SEM_SS)), 1);
            noc_async_atomic_barrier();
            cp1.pop_front(1);
        }

        noc_async_read_barrier();
        cw1b.push_back(16);

        cw2b.reserve_back(16);
        const uint32_t pw2b = cw2b.get_write_ptr();
        const uint32_t b_b0 = (m & 1) ? 0 : 4;
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t b = (k + m) & 3;
            noc_async_read(w2.get_noc_addr(w2_p0 + b_b0 + b), pw2b + b * 4 * B8_PAGE, 4 * B8_PAGE);
        }

        // 3. Pipelined mm1 staging:
        const uint32_t st_base = cst.get_write_ptr();
        const uint32_t st4_base = CircularBuffer(cb_st_4).get_write_ptr();
        constexpr uint32_t L1_ROW8 = 768;
        {
            cp1.wait_front(4);
            const uint32_t p_hi = cp1.get_read_ptr();
            for (uint32_t j = 0; j < 4; j++) {
                const uint32_t src = p_hi + j * BF_PAGE;
                const uint32_t dst = st_base + (j * 16 + k_in_s) * BF_PAGE;
                noc_async_write(src, get_noc_addr(rbx, rby, dst), L1_ROW8);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rbx, rby, get_semaphore(R_SEM_P1_B1)), 1);
            noc_async_atomic_barrier();
            cp1.pop_front(4);

            cp1.wait_front(4);
            const uint32_t p_lo = cp1.get_read_ptr();
            for (uint32_t j = 0; j < 4; j++) {
                const uint32_t src = p_lo + j * BF_PAGE;
                const uint32_t dst = st_base + (j * 16 + k_in_s) * BF_PAGE;
                noc_async_write(src, get_noc_addr(rax, ray, dst), L1_ROW8);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rax, ray, get_semaphore(R_SEM_P1_A)), 1);
            noc_async_atomic_barrier();
            cp1.pop_front(4);

            cp1.wait_front(1);
            const uint32_t p_4 = cp1.get_read_ptr();
            const uint32_t dst4 = st4_base + k_in_s * BF_PAGE;
            noc_async_write(p_4, get_noc_addr(rbx, rby, dst4), L1_ROW8);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(rbx, rby, get_semaphore(R_SEM_P1_B2)), 1);
            noc_async_atomic_barrier();
            cp1.pop_front(1);
        }

        // 4. Finish W2b prefetch
        noc_async_read_barrier();
        cw2b.push_back(16);

        // 5. Send p2 (m >= 16) or combine & write mixed (m < 16)
        CircularBuffer crp(cb_rp);
        crp.reserve_back(12);
        const uint32_t rp_base = crp.get_write_ptr();
        if (m >= 16) {
            CircularBuffer cp2(cb_p2);
            cp2.wait_front(4);
            const uint32_t ps = cp2.get_read_ptr();
            const uint32_t slot = 4 * (s - 1);
            for (uint32_t i = 0; i < 4; i++) {
                const uint32_t src = ps + i * BF_PAGE;
                const uint32_t dst = rp_base + (slot + i) * BF_PAGE;
                noc_async_write(src, get_noc_addr(cx, cy, dst), L1_ROW8);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(W_SEM_RP)), 1);
            noc_async_atomic_barrier();
            cp2.pop_front(4);
        } else {
            volatile tt_l1_ptr uint32_t* sem_rp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(W_SEM_RP));
            noc_semaphore_wait_min(sem_rp, 3);
            crp.push_back(12);
            CircularBuffer cm(cb_mix);
            cm.wait_front(4);
            const uint32_t ms = cm.get_read_ptr();
            for (uint32_t i = 0; i < 4; i++) {
                noc_async_write(ms + i * MX_PAGE, mx.get_noc_addr(4 * m + i), MX_PAGE);
            }
            noc_async_write_barrier();
            cm.pop_front(4);
        }
    }
}
