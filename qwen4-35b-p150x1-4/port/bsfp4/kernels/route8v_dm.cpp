// SPDX-License-Identifier: Apache-2.0
// route8v_dm.cpp (v2): 8-core on-card R=8 router (integer-key top-8 + exact fp32 softmax + shared-expert sigmoid -> L1 ids & wts).
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_lg = 0, cb_scr = 1, cb_out = 2;
constexpr uint32_t SEM_DONE = 0;

static inline int32_t f2key(uint32_t bits) {
    int32_t s = (int32_t)bits;
    return s ^ ((s >> 31) & 0x7fffffff);
}

static inline float fast_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    constexpr float inv_ln2 = 1.4426950408889634f;
    constexpr float ln2_hi  = 0.693145751953125f;
    constexpr float ln2_lo  = 1.428606765330187e-6f;
    float kf = x * inv_ln2;
    int32_t k = (int32_t)(kf >= 0.0f ? kf + 0.5f : kf - 0.5f);
    float r = (x - (float)k * ln2_hi) - (float)k * ln2_lo;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    uint32_t bits = (uint32_t)(k + 127) << 23;
    float scale;
    __builtin_memcpy(&scale, &bits, 4);
    return p * scale;
}

void kernel_main() {
    constexpr uint32_t M = get_compile_time_arg_val(0);
    constexpr uint32_t KK = get_compile_time_arg_val(1);
    constexpr uint32_t ER = get_compile_time_arg_val(2);
    constexpr uint32_t NT_LG = (ER / 32) + (KK > 8 ? 1 : 0);
    constexpr uint32_t NS = KK * M;
    constexpr uint32_t ID_BYTES = ((2 * NS + 63) / 64) * 64;
    constexpr uint32_t NWT = (NS + 31) / 32;

    constexpr auto lg_a = TensorAccessorArgs<3>();
    constexpr auto id_a = TensorAccessorArgs<lg_a.next_compile_time_args_offset()>();
    constexpr auto wt_a = TensorAccessorArgs<id_a.next_compile_time_args_offset()>();

    const uint32_t lg_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t id_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wt_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t c0x = get_common_arg_val<uint32_t>(3);
    const uint32_t c0y = get_common_arg_val<uint32_t>(4);
    const uint32_t t = get_arg_val<uint32_t>(0);
    if (t >= M) return;

    const auto lg_acc = TensorAccessor(lg_a, lg_addr, 4096);
    CircularBuffer clg(cb_lg), cscr(cb_scr);
    clg.reserve_back(1);
    cscr.reserve_back(1);
    const uint32_t lg_l1 = clg.get_write_ptr();
    const uint32_t scr_l1 = cscr.get_write_ptr();

    // Start zeroing cb_out on core 0 in parallel with lg reads!
    uint32_t ob = 0;
    if (t == 0) {
        CircularBuffer cout(cb_out);
        cout.reserve_back(1);
        ob = cout.get_write_ptr();
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        constexpr uint32_t OUT_BYTES = ID_BYTES + NWT * 4096;
        for (uint32_t o = 0; o < OUT_BYTES; o += 512) {
            noc_async_read(zeros, ob + o, (OUT_BYTES - o) < 512 ? (OUT_BYTES - o) : 512);
        }
    }

    const uint32_t fpair = (t >> 4) * 2048;
    const uint32_t roff = (t & 15) * 64;
    for (uint32_t nt = 0; nt < NT_LG; nt++) {
        const uint64_t ta = lg_acc.get_noc_addr(nt);
        noc_async_read(ta + fpair + roff, lg_l1 + nt * 128, 64);
        noc_async_read(ta + fpair + 1024 + roff, lg_l1 + nt * 128 + 64, 64);
    }
    noc_async_read_barrier();
    asm volatile("fence" ::: "memory");

    const volatile tt_l1_ptr uint32_t* lbits = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(lg_l1);
    int32_t topk[8];
    uint16_t topi[8];
    for (uint32_t k = 0; k < 8; k++) { topk[k] = (int32_t)0x80000001u; topi[k] = 0; }
    int32_t kth = topk[7];
    for (uint32_t e = 0; e < ER; e++) {
        const int32_t kv = f2key(lbits[e]);
        if (kv > kth) {
            uint32_t pos = 7;
            while (pos > 0 && kv > topk[pos - 1]) {
                topk[pos] = topk[pos - 1];
                topi[pos] = topi[pos - 1];
                pos--;
            }
            topk[pos] = kv;
            topi[pos] = (uint16_t)e;
            kth = topk[7];
        }
    }

    const volatile tt_l1_ptr float* logits = reinterpret_cast<const volatile tt_l1_ptr float*>(lg_l1);
    const float mx = logits[topi[0]];
    float ex[8], sum = 0.0f;
    for (uint32_t k = 0; k < 8; k++) {
        ex[k] = fast_expf(logits[topi[k]] - mx);
        sum += ex[k];
    }
    const float inv_s = 1.0f / sum;

    volatile tt_l1_ptr float* fw = reinterpret_cast<volatile tt_l1_ptr float*>(scr_l1 + t * 64);
    volatile tt_l1_ptr uint16_t* fi = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr_l1 + t * 64 + 36);
    for (uint32_t k = 0; k < 8; k++) {
        fw[k] = ex[k] * inv_s;
        fi[k] = topi[k];
    }
    if constexpr (KK > 8) {
        const float sg = logits[ER];
        fw[8] = 1.0f / (1.0f + fast_expf(-sg));
        fi[8] = (uint16_t)ER;
    }
    asm volatile("fence" ::: "memory");

    if (t != 0) {
        noc_async_write(scr_l1 + t * 64, get_noc_addr(c0x, c0y, scr_l1 + t * 64), 64);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c0x, c0y, get_semaphore(SEM_DONE)), 1);
        noc_async_atomic_barrier();
    } else {
        volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_DONE));
        noc_semaphore_wait(done, M - 1);
        noc_semaphore_set(done, 0);
        asm volatile("fence" ::: "memory");

        const uint32_t id_buf = ob;
        const uint32_t wt_buf = ob + ID_BYTES;
        volatile tt_l1_ptr uint16_t* id_out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(id_buf);
        for (uint32_t r = 0; r < M; r++) {
            const volatile tt_l1_ptr float* rfw = reinterpret_cast<const volatile tt_l1_ptr float*>(scr_l1 + r * 64);
            const volatile tt_l1_ptr uint16_t* rfi = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(scr_l1 + r * 64 + 36);
            for (uint32_t k = 0; k < KK; k++) {
                const uint32_t s = r * KK + k;
                id_out[s] = rfi[k];
                const uint32_t sr = s & 31;
                const uint32_t woff = (s >> 5) * 4096 + (sr >> 4) * 2048 + (sr & 15) * 64;
                *reinterpret_cast<volatile tt_l1_ptr float*>(wt_buf + woff) = rfw[k];
            }
        }
        asm volatile("fence" ::: "memory");
        const auto id_acc = TensorAccessor(id_a, id_addr, ID_BYTES);
        const auto wt_acc = TensorAccessor(wt_a, wt_addr, 4096);
        noc_async_write(id_buf, id_acc.get_noc_addr(0), ID_BYTES);
        for (uint32_t q = 0; q < NWT; q++) {
            noc_async_write(wt_buf + q * 4096, wt_acc.get_noc_addr(q), 4096);
        }
        noc_async_write_barrier();
    }
}
