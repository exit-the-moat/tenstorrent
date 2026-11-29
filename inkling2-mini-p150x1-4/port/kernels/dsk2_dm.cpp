// SPDX-License-Identifier: Apache-2.0
// ink2 dsk2: one decode row x a DRAM width-sharded weight (shard b = columns of DRAM bank b, row-major tiles), K split
// over the C cores of each bank group. Core c streams its K-slab [c*KS, (c+1)*KS) x NTB columns (contiguous in the
// shard) in chunks of RK rows: even chunks by ROLE 0 into cb 1, odd chunks by ROLE 1 into cb 2. The compute
// accumulates fp32 partials of all NTB columns in L1 (packer L1 accumulation). Reduction: output tile nl is owned by
// group core nl % C; every core writes row 0 of its partial nl into row c of the owner's packed tile (cb 4, zeroed by
// ROLE 0 at start), bumps the owner's semaphore; the owner's compute sums the C rows with one ones-row matmul per tile.
// ROLE 0: activation row 0 (cb 0), ones row (cb 3), zero cb 4, even chunks. ROLE 1: odd chunks, the row sends, the
// owner wait, and the output writes.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

#ifndef DSK_M
#define DSK_M 1
#endif
constexpr uint32_t MR = DSK_M;   // token rows (ink2 M-row mode)

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t KS = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t NTB = get_compile_time_arg_val(3);
    constexpr uint32_t RK = get_compile_time_arg_val(4);
    constexpr uint32_t C = get_compile_time_arg_val(5);
    constexpr uint32_t NOWN = get_compile_time_arg_val(6);
    constexpr uint32_t WTB = 1088;
    constexpr auto x_a = TensorAccessorArgs<7>();
    constexpr auto w_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto n_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    const auto ww = TensorAccessor(w_a, get_arg_val<uint32_t>(1), WTB);
    const uint32_t k0 = get_arg_val<uint32_t>(4), nl_base = get_arg_val<uint32_t>(5), me = get_arg_val<uint32_t>(6);
    // runtime 7..: C (x, y) NOC pairs of the group
    const uint64_t src = ww.get_noc_addr(k0 * NT + nl_base);    // the slab: KS * NTB contiguous tiles in the shard
    constexpr uint32_t NCH = KS / RK, CHT = RK * NTB;
    if constexpr (ROLE == 0) {
        const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
        const auto ones = TensorAccessor(n_a, get_arg_val<uint32_t>(3), 2048);
        CircularBuffer cx(0), cn(3), cpk(4);
#ifndef DSK_WAITX
        cx.reserve_back(KS);
        const uint32_t xb = cx.get_write_ptr();
        for (uint32_t k = 0; k < KS; k++) {
            noc_async_read(xx.get_noc_addr(k0 + k, 0), xb + k * 2048, 32 * MR);
            noc_async_read(xx.get_noc_addr(k0 + k, 512), xb + k * 2048 + 512, 32 * MR);
        }
#endif
        cn.reserve_back(MR);
        for (uint32_t mm = 0; mm < MR; mm++) noc_async_read(ones.get_noc_addr(mm), cn.get_write_ptr() + mm * 2048, 2048);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        const uint32_t pk = cpk.get_write_ptr();
        for (uint32_t o = 0; o < NOWN * MR * 4096; o += 512) {
            noc_async_read(zeros, pk + o, 512);
        }
        noc_async_read_barrier();
#ifndef DSK_WAITX
        cx.push_back(KS);
#endif
        cn.push_back(MR);
    }
    CircularBuffer cw(ROLE == 0 ? 1 : 2);
#ifdef DSK_WAITX
    bool xdone = false;
    auto xpick = [&]() {
        const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
        CircularBuffer cx(0);
        cx.reserve_back(KS);
        const uint32_t xb = cx.get_write_ptr();
        for (uint32_t k = 0; k < KS; k++) {
            noc_async_read(xx.get_noc_addr(k0 + k, 0), xb + k * 2048, 32 * MR);
            noc_async_read(xx.get_noc_addr(k0 + k, 512), xb + k * 2048 + 512, 32 * MR);
        }
        noc_async_read_barrier();
        cx.push_back(KS);
        xdone = true;
    };
    volatile tt_l1_ptr uint32_t* xsem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(7 + 2 * C)));
    const uint32_t xcnt = get_arg_val<uint32_t>(8 + 2 * C);   // bumps the producer side sends (e.g. one per sgate core)
#endif
#ifdef DSK_TRID
    // two chunks in flight per RISC: chunk i+1 is issued (transaction id) before chunk i is waited for and pushed
    {
        const uint32_t start = cw.get_write_ptr();          // CB start (fresh program); 2 slots of CHT tiles
        uint32_t nmine = 0;
        for (uint32_t ch = ROLE; ch < NCH; ch += 2) nmine++;
        if (nmine) {
            cw.reserve_back(CHT);
            noc_async_read_set_trid(1);
            noc_async_read(src + ROLE * CHT * WTB, start, CHT * WTB);
            for (uint32_t i = 0; i < nmine; i++) {
                if (i + 1 < nmine) {
                    cw.reserve_back(2 * CHT);                   // slot of chunk i+1 consumed by the compute
                    noc_async_read_set_trid(1 + ((i + 1) & 1));
                    noc_async_read(src + (ROLE + 2 * (i + 1)) * CHT * WTB, start + ((i + 1) & 1) * CHT * WTB, CHT * WTB);
                }
                noc_async_read_barrier_with_trid(1 + (i & 1));
                cw.push_back(CHT);
            }
            noc_async_read_set_trid(0);
        }
    }
#elif defined(DSK_HALVES)
    // per-RISC consecutive runs: ROLE 0 reads chunks [0, NCH/2), ROLE 1 [NCH/2, NCH) (bsfp4 rdx finding)
    for (uint32_t ch = ROLE == 0 ? 0 : NCH / 2; ch < (ROLE == 0 ? NCH / 2 : NCH); ch++) {
        cw.reserve_back(CHT);
        noc_async_read(src + ch * CHT * WTB, cw.get_write_ptr(), CHT * WTB);
        noc_async_read_barrier();
        cw.push_back(CHT);
    }
#else
    for (uint32_t ch = ROLE; ch < NCH; ch += 2) {
#ifdef DSK_WAITX
        if constexpr (ROLE == 0) {
            if (!xdone && *xsem >= xcnt) {   // the activation is ready: hand it to the compute now (keeps the overlap)
                xpick();
            }
        }
#endif
        cw.reserve_back(CHT);
#ifndef DSN_NOREAD
        noc_async_read(src + ch * CHT * WTB, cw.get_write_ptr(), CHT * WTB);
#endif
        noc_async_read_barrier();
        cw.push_back(CHT);
    }
#endif
    if constexpr (ROLE == 0) {
#ifdef DSK_WAITX
        // weight stream first (the CBs hold the whole slab when the caller sized them so), then wait for the producer's
        // semaphore (runtime 7 + 2C = its id) before picking up the activation
        if (!xdone) {
            noc_semaphore_wait_min(xsem, xcnt);
            xpick();
        }
#endif
        return;
    }
    // ---- reduction (ROLE 1)
    CircularBuffer cp(5), cpk(4), co(16);
    const uint32_t sem = get_semaphore(0);
    const uint32_t pk_base = cpk.get_write_ptr();      // same address on every core
    cp.wait_front(NTB);                                  // the compute's final fp32 partials
    const uint32_t pb = cp.get_read_ptr();
    for (uint32_t q = 0; q < C && q < NTB; q++) {
        const uint32_t qx = get_arg_val<uint32_t>(7 + 2 * q), qy = get_arg_val<uint32_t>(8 + 2 * q);
        uint32_t o = 0;
        for (uint32_t nl = q; nl < NTB; nl += C, o++) {
            for (uint32_t mm = 0; mm < MR; mm++) {
                const uint32_t dst = pk_base + (o * MR + mm) * 4096 + me * 64;
                noc_async_write(pb + nl * 4096 + mm * 64, get_noc_addr(qx, qy, dst), 64);
                noc_async_write(pb + nl * 4096 + 1024 + mm * 64, get_noc_addr(qx, qy, dst + 1024), 64);
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(qx, qy, sem), 1);
    }
    if (me >= NTB) {
        noc_async_atomic_barrier();
        return;
    }
    cpk.reserve_back(NOWN * MR);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), C);
    cpk.push_back(NOWN * MR);
    const auto oo = TensorAccessor(o_a, get_arg_val<uint32_t>(2), 2048);
    for (uint32_t nl = me; nl < NTB; nl += C) {
        co.wait_front(1);
        noc_async_write(co.get_read_ptr(), oo.get_noc_addr(nl_base + nl), 2048);
        noc_async_write_barrier();
        co.pop_front(1);
    }
#ifdef DSK_SIGNAL
    // output written: +1 on semaphore `sid` of every consumer core (runtime after the group list (+ the wait id)):
    // [sid, n, (x, y) * n]; a consumer waits for (owner cores) = banks x min(C, NTB) bumps
    {
#ifdef DSK_WAITX
        constexpr uint32_t SB0 = 9 + 2 * C;
#else
        constexpr uint32_t SB0 = 7 + 2 * C;
#endif
        const uint32_t sid = get_arg_val<uint32_t>(SB0), nsig = get_arg_val<uint32_t>(SB0 + 1);
        for (uint32_t i = 0; i < nsig; i++) {
            noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(SB0 + 2 + 2 * i), get_arg_val<uint32_t>(SB0 + 3 + 2 * i), get_semaphore(sid)), 1);
        }
    }
#endif
    noc_async_atomic_barrier();
}
