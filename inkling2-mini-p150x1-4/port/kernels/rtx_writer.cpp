// SPDX-License-Identifier: Apache-2.0
// ink2-small: router + top-8, writer. Every core: the activation tiles x_k (all K tiles, chunks of CH), then row 0 of
// its logit tile -> slot j of the gather buffer cb_l on core 0 + semaphore increment there. Core 0 (SEL): waits for
// ET increments, then the route8 selection (scalar top-K over sel, renormalised weights; route8_writer.cpp).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "tools/profiler/kernel_profiler.hpp"
#ifdef RTX_ZONES
#define ZN(n) DeviceZoneScopedN(n)
#else
#define ZN(n)
#endif

constexpr uint32_t cb_x = 0, cb_p = 3, cb_l = 4, cb_s = 16, cb_sel = 17, cb_w = 18, cb_ids = 19;
constexpr uint32_t SEM = 0;

inline uint32_t key(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }

inline volatile tt_l1_ptr uint32_t* row0(uint32_t base, uint32_t e) {   // packed: expert e at row e/32, column e%32
    const uint32_t j = e >> 5, c = e & 31;
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + (c >> 4) * 1024 + j * 64 + (c & 15) * 4);
}

union FU { float f; uint32_t u; };

inline uint32_t rrkey_unused_(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
// top-K (descending keys, strict '>' keeps the lower expert id on ties) over packed rows j0 .. j1-1 of the sel tile
template <uint32_t K>
inline void topk_rows(uint32_t selb, uint32_t j0, uint32_t j1, uint32_t* keys, uint32_t* ids) {
    uint32_t thr = 0;
    for (uint32_t j = j0; j < j1; j++) {
        for (uint32_t h = 0; h < 2; h++) {
            const uint32_t* rp = reinterpret_cast<const uint32_t*>(selb + h * 1024 + j * 64);
            uint32_t v[16];
#ifdef RTX_ROLL
#pragma GCC unroll 1
#else
#pragma GCC unroll 16
#endif
            for (uint32_t c = 0; c < 16; c++) v[c] = key(rp[c]);
            for (uint32_t c = 0; c < 16; c++) {
                const uint32_t kv = v[c];
                if (kv <= thr) continue;
                const uint32_t e = 32 * j + 16 * h + c;
                uint32_t p = K - 1;
                while (p > 0 && kv > keys[p - 1]) {
                    keys[p] = keys[p - 1];
                    ids[p] = ids[p - 1];
                    p--;
                }
                keys[p] = kv;
                ids[p] = e;
                thr = keys[K - 1];
            }
        }
    }
}


void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t ET = get_compile_time_arg_val(1);
    constexpr uint32_t CH = get_compile_time_arg_val(2);
    constexpr uint32_t E = get_compile_time_arg_val(3);
    constexpr uint32_t K = get_compile_time_arg_val(4);
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(5);
    constexpr uint32_t KQ = get_compile_time_arg_val(6);
    constexpr auto x_a = TensorAccessorArgs<7>();
    constexpr auto i_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto w_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
    const auto xx = TensorAccessor(x_a, get_arg_val<uint32_t>(0), 2048);
    const uint32_t j = get_arg_val<uint32_t>(3), sel = get_arg_val<uint32_t>(4);
    const uint32_t n0x = get_arg_val<uint32_t>(5), n0y = get_arg_val<uint32_t>(6), kb = get_arg_val<uint32_t>(7);
    const uint32_t slot = get_arg_val<uint32_t>(8), nslots = get_arg_val<uint32_t>(9);
    CircularBuffer cx(cb_x), cp(cb_p), cl(cb_l);
#ifdef RTX_PAR2
    // core 1's list flag on core 0, cleared before this core's partial goes out (core 1 can only finish after it got it)
    if (sel == 1) reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(22).get_write_ptr())[2 * K] = 0;
#endif
    {   // ink2 INK_FUSE_CRR: x is produced by a co-scheduled program
        const uint32_t wc = get_arg_val<uint32_t>(13);
        if (wc) noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(get_arg_val<uint32_t>(12))), wc);
    }
    {ZN("Wx");
    for (uint32_t k0 = 0; k0 < KT; k0 += CH) {
        cx.reserve_back(CH);
        const uint32_t p = cx.get_write_ptr();
#ifdef RTX_XROW0
        // ink2: only row 0 of x enters the logit row (row 0 of each matmul output tile is all the gather sends):
        // rows 0-1 of faces 0 / 1 (2 x 64 B, aligned for DRAM too) instead of the whole 2 KB tile; rows 2..31 stay stale
        for (uint32_t k = 0; k < CH; k++) {
            noc_async_read(xx.get_noc_addr(kb + k0 + k, 0), p + k * 2048, 64);
            noc_async_read(xx.get_noc_addr(kb + k0 + k, 512), p + k * 2048 + 512, 64);
        }
#else
        for (uint32_t k = 0; k < CH; k++) noc_async_read(xx.get_noc_addr(kb + k0 + k), p + k * 2048, 2048);
#endif
        noc_async_read_barrier();
        cx.push_back(CH);
    }
    }
    const uint32_t lb = cl.get_write_ptr();   // same local address on every core
    {ZN("Wwaitp"); cp.wait_front(1);}
    const uint32_t pp = cp.get_read_ptr();
    noc_async_write(pp, get_noc_addr(n0x, n0y, lb + (slot % KQ) * 4096 + j * 64), 64);   // part tile q, row j
    noc_async_write(pp + 1024, get_noc_addr(n0x, n0y, lb + (slot % KQ) * 4096 + 1024 + j * 64), 64);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(n0x, n0y, get_semaphore(SEM)), 1);
    noc_async_atomic_barrier();
#ifdef RTX_PAR2
    {   // the second selector core (1, 0) gathers the same partial rows: both compute the same sel tile
        const uint32_t n1x = get_arg_val<uint32_t>(10), n1y = get_arg_val<uint32_t>(11);
        noc_async_write(pp, get_noc_addr(n1x, n1y, lb + (slot % KQ) * 4096 + j * 64), 64);
        noc_async_write(pp + 1024, get_noc_addr(n1x, n1y, lb + (slot % KQ) * 4096 + 1024 + j * 64), 64);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(n1x, n1y, get_semaphore(SEM)), 1);
        noc_async_atomic_barrier();
    }
#endif
    cp.pop_front(1);
    if (!sel) return;
#ifdef RTX_SPLIT
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(21).get_write_ptr())[2 * K] = 0;   // merge flag (the
    // reader sets it only after the compute's sel tile exists, long after this)
#endif
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM));
    cl.reserve_back(KQ);
    {ZN("Wgath"); noc_semaphore_wait(sem, nslots);}
    noc_semaphore_set(sem, 0);
    cl.push_back(KQ);
    // ---- route8 selection
    const auto ido = TensorAccessor(i_a, get_arg_val<uint32_t>(1), K * 2);
    const auto wo = TensorAccessor(w_a, get_arg_val<uint32_t>(2), 4096);
    CircularBuffer cs(cb_s), csel(cb_sel), cw(cb_w), ci(cb_ids);
    cw.reserve_back(1);
    ci.reserve_back(1);
    const uint32_t wb = cw.get_write_ptr(), ib = ci.get_write_ptr();
    {
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        (void)zeros;   // only rows 0..K-1, column 0 of w are read by the consumers (combine / tail): no zero fill
    }
    {ZN("Wsig"); cs.wait_front(1);
    csel.wait_front(1);}
    const uint32_t sb = cs.get_read_ptr(), selb = csel.get_read_ptr();
    ZN("Wsel");
    uint32_t ids[K];
    uint32_t keys[K];
    for (uint32_t k = 0; k < K; k++) {
        keys[k] = 0;
        ids[k] = 0;
    }
    // the packed sel tile: expert e = 32 j + 16 h + c at byte (h * 1024 + j * 64 + c * 4); after wait_front the data is
    // final, so plain (non-volatile) loads let the compiler batch them; the running threshold stays in a register
#ifdef RTX_SPLIT
    {ZN("Wtop");
#ifdef RTX_PAR2
    {ZN("Wown"); topk_rows<K>(selb, sel == 1 ? 0 : 2, sel == 1 ? 1 : 3, keys, ids);}   // core 0: row 0; core 1: row 2
#else
    {ZN("Wown"); topk_rows<K>(selb, 0, E / 64, keys, ids);}
#endif
    {   // merge the reader's top-K of experts E/2 .. (higher ids: strict '>' keeps ours on ties)
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(21).get_write_ptr());
        while (o[2 * K] == 0) {
        }
        o[2 * K] = 0;
        for (uint32_t q = 0; q < K; q++) {
            const uint32_t kv = o[q], e = o[K + q];
            if (kv <= keys[K - 1]) break;   // the reader's list is sorted: nothing further can enter
            uint32_t p = K - 1;
            while (p > 0 && kv > keys[p - 1]) {
                keys[p] = keys[p - 1];
                ids[p] = ids[p - 1];
                p--;
            }
            keys[p] = kv;
            ids[p] = e;
        }
    }
#ifdef RTX_PAR2
    if (sel == 2) {   // core 1: its merged top-K of experts 64-127 to core 0 (data first, then the flag)
        const uint32_t n0x2 = get_arg_val<uint32_t>(5), n0y2 = get_arg_val<uint32_t>(6);
        volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(23).get_write_ptr());
        for (uint32_t q = 0; q < K; q++) {
            t[q] = keys[q];
            t[K + q] = ids[q];
        }
        t[2 * K] = 1;
        const uint32_t dst = CircularBuffer(22).get_write_ptr();   // same local address on core 0
        noc_async_write(reinterpret_cast<uint32_t>(t), get_noc_addr(n0x2, n0y2, dst), 2 * K * 4);
        noc_async_write_barrier();
        noc_async_write(reinterpret_cast<uint32_t>(t) + 2 * K * 4, get_noc_addr(n0x2, n0y2, dst + 2 * K * 4), 4);
        noc_async_write_barrier();
        cs.pop_front(1);
        csel.pop_front(1);
        return;
    }
    {   // core 0: merge core 1's list (experts 64-127, higher ids: strict '>' keeps ours on ties)
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(22).get_write_ptr());
        {ZN("Wpar"); while (o[2 * K] == 0) {
        }}
        o[2 * K] = 0;
        for (uint32_t q = 0; q < K; q++) {
            const uint32_t kv = o[q], e = o[K + q];
            if (kv <= keys[K - 1]) break;
            uint32_t p = K - 1;
            while (p > 0 && kv > keys[p - 1]) {
                keys[p] = keys[p - 1];
                ids[p] = ids[p - 1];
                p--;
            }
            keys[p] = kv;
            ids[p] = e;
        }
    }
#endif
    }
    if (false) {
#else
    {ZN("Wtop");
#endif
    uint32_t thr = 0;
    for (uint32_t j = 0; j < E / 32; j++) {
        for (uint32_t h = 0; h < 2; h++) {
            const uint32_t* rp = reinterpret_cast<const uint32_t*>(selb + h * 1024 + j * 64);
            uint32_t v[16];
#ifdef RTX_ROLL
#pragma GCC unroll 1
#else
#pragma GCC unroll 16
#endif
            for (uint32_t c = 0; c < 16; c++) v[c] = key(rp[c]);
            for (uint32_t c = 0; c < 16; c++) {
                const uint32_t kv = v[c];
                if (kv <= thr) continue;
                const uint32_t e = 32 * j + 16 * h + c;
                uint32_t p = K - 1;
                while (p > 0 && kv > keys[p - 1]) {
                    keys[p] = keys[p - 1];
                    ids[p] = ids[p - 1];
                    p--;
                }
                keys[p] = kv;
                ids[p] = e;
                thr = keys[K - 1];
            }
        }
    }
    }
    FU sum, sc, t;
    sum.f = 0.0f;
    float sv[K];
    for (uint32_t k = 0; k < K; k++) {
        t.u = *row0(sb, ids[k]);
        sv[k] = t.f;
        sum.f += t.f;
    }
    sc.u = SCALE_BITS;
    const float inv = sc.f / (sum.f + 1e-20f);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* ip = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ib);
    for (uint32_t k = 0; k < K; k++) {
        t.f = sv[k] * inv;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wb + k * 64) = t.u;
        ip[k] = static_cast<uint16_t>(ids[k]);
    }
    {ZN("Wout");
    noc_async_write(ib, ido.get_noc_addr(0, 0), K * 2);
    noc_async_write(wb, wo.get_noc_addr(0, 0), K * 64);   // rows 0..K-1 of face 0 (w_k at row k, column 0)
    noc_async_write_barrier();}
    cs.pop_front(1);
    csel.pop_front(1);
}
