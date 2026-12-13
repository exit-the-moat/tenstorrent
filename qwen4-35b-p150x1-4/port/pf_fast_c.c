// Fast zero-GIL C helpers for Phase-3 prefill (ple_fetch_bf16 + moe_plan_c).
// Compile: gcc -O3 -pthread -shared -fPIC pf_fast_c.c -o libpf_fast.so
#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    const int64_t* uniq_ids;
    const int32_t* fds;
    const int64_t* bases;
    int64_t rows_per_shard;
    int rb;
    uint8_t* uniq_raw;
    int u0, u1;
} PreadTask;

static void* pread_worker(void* arg) {
    PreadTask* t = (PreadTask*)arg;
    const int rb = t->rb;
    const int64_t rps = t->rows_per_shard;
    for (int i = t->u0; i < t->u1; i++) {
        int64_t g = t->uniq_ids[i];
        int64_t s = g / rps;
        int64_t r = g - s * rps;
        int fd = t->fds[s];
        off_t off = (off_t)(t->bases[s] + r * rb);
        uint8_t* dst = t->uniq_raw + (size_t)i * rb;
        ssize_t got = 0;
        while (got < rb) {
            ssize_t n = pread(fd, dst + got, (size_t)(rb - got), off + got);
            if (n <= 0) break;
            got += n;
        }
    }
    return NULL;
}

typedef struct {
    const uint8_t* uniq_raw;
    const int32_t* inv;
    const uint16_t* lut_u16;
    uint16_t* out_u16;
    int rb;
    int i0, i1;
} DecodeTask;

static void* decode_worker(void* arg) {
    DecodeTask* t = (DecodeTask*)arg;
    const int rb = t->rb;
    const uint16_t* lut = t->lut_u16;
    for (int i = t->i0; i < t->i1; i++) {
        const uint8_t* src = t->uniq_raw + (size_t)t->inv[i] * rb;
        uint16_t* dst = t->out_u16 + (size_t)i * rb;
        for (int j = 0; j < rb; j++) {
            dst[j] = lut[src[j]];
        }
    }
    return NULL;
}

void ple_fetch_bf16(
    const int64_t* uniq_ids, int U,
    const int32_t* inv, int N,
    const int32_t* fds, const int64_t* bases, int64_t rows_per_shard, int rb,
    const uint16_t* lut_u16, uint16_t* out_u16, int nthreads) {
    if (U <= 0 || N <= 0) return;

    // Issue kernel readahead for all unique rows at once
    for (int i = 0; i < U; i++) {
        int64_t g = uniq_ids[i];
        int64_t s = g / rows_per_shard;
        int64_t r = g - s * rows_per_shard;
        posix_fadvise(fds[s], (off_t)(bases[s] + r * rb), rb, POSIX_FADV_WILLNEED);
    }

    uint8_t* uniq_raw = (uint8_t*)malloc((size_t)U * (size_t)rb);
    if (!uniq_raw) return;

    int nt = nthreads;
    if (nt < 1) nt = 1;
    if (nt > 16) nt = 16;
    if (U < 128) nt = 1;

    if (nt == 1) {
        PreadTask tk = {uniq_ids, fds, bases, rows_per_shard, rb, uniq_raw, 0, U};
        pread_worker(&tk);
    } else {
        pthread_t th[16];
        PreadTask tk[16];
        int base = U / nt, rem = U % nt, cur = 0;
        for (int t = 0; t < nt; t++) {
            int cnt = base + (t < rem ? 1 : 0);
            tk[t] = (PreadTask){uniq_ids, fds, bases, rows_per_shard, rb, uniq_raw, cur, cur + cnt};
            cur += cnt;
            pthread_create(&th[t], NULL, pread_worker, &tk[t]);
        }
        for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
    }

    int dnt = nthreads;
    if (dnt < 1) dnt = 1;
    if (dnt > 8) dnt = 8;
    if (N < 1024) dnt = 1;

    if (dnt == 1) {
        DecodeTask dk = {uniq_raw, inv, lut_u16, out_u16, rb, 0, N};
        decode_worker(&dk);
    } else {
        pthread_t th[8];
        DecodeTask dk[8];
        int base = N / dnt, rem = N % dnt, cur = 0;
        for (int t = 0; t < dnt; t++) {
            int cnt = base + (t < rem ? 1 : 0);
            dk[t] = (DecodeTask){uniq_raw, inv, lut_u16, out_u16, rb, cur, cur + cnt};
            cur += cnt;
            pthread_create(&th[t], NULL, decode_worker, &dk[t]);
        }
        for (int t = 0; t < dnt; t++) pthread_join(th[t], NULL);
    }

    free(uniq_raw);
}


typedef struct {
    const uint8_t* uniq_raw;
    const int32_t* inv;
    uint8_t* out_u8;
    int rb;
    int i0, i1;
} CopyU8Task;

static void* copy_u8_worker(void* arg) {
    CopyU8Task* t = (CopyU8Task*)arg;
    const int rb = t->rb;
    for (int i = t->i0; i < t->i1; i++) {
        memcpy(t->out_u8 + (size_t)i * rb, t->uniq_raw + (size_t)t->inv[i] * rb, (size_t)rb);
    }
    return NULL;
}

void ple_fetch_u8(
    const int64_t* uniq_ids, int U,
    const int32_t* inv, int N,
    const int32_t* fds, const int64_t* bases, int64_t rows_per_shard, int rb,
    uint8_t* out_u8, int nthreads) {
    if (U <= 0 || N <= 0) return;

    for (int i = 0; i < U; i++) {
        int64_t g = uniq_ids[i];
        int64_t s = g / rows_per_shard;
        int64_t r = g - s * rows_per_shard;
        posix_fadvise(fds[s], (off_t)(bases[s] + r * rb), rb, POSIX_FADV_WILLNEED);
    }

    uint8_t* uniq_raw = (uint8_t*)malloc((size_t)U * (size_t)rb);
    if (!uniq_raw) return;

    int nt = nthreads;
    if (nt < 1) nt = 1;
    if (nt > 16) nt = 16;
    if (U < 128) nt = 1;

    if (nt == 1) {
        PreadTask tk = {uniq_ids, fds, bases, rows_per_shard, rb, uniq_raw, 0, U};
        pread_worker(&tk);
    } else {
        pthread_t th[16];
        PreadTask tk[16];
        int base = U / nt, rem = U % nt, cur = 0;
        for (int t = 0; t < nt; t++) {
            int cnt = base + (t < rem ? 1 : 0);
            tk[t] = (PreadTask){uniq_ids, fds, bases, rows_per_shard, rb, uniq_raw, cur, cur + cnt};
            cur += cnt;
            pthread_create(&th[t], NULL, pread_worker, &tk[t]);
        }
        for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
    }

    int dnt = nthreads;
    if (dnt < 1) dnt = 1;
    if (dnt > 8) dnt = 8;
    if (N < 1024) dnt = 1;

    if (dnt == 1) {
        CopyU8Task ck = {uniq_raw, inv, out_u8, rb, 0, N};
        copy_u8_worker(&ck);
    } else {
        pthread_t th[8];
        CopyU8Task ck[8];
        int base = N / dnt, rem = N % dnt, cur = 0;
        for (int t = 0; t < dnt; t++) {
            int cnt = base + (t < rem ? 1 : 0);
            ck[t] = (CopyU8Task){uniq_raw, inv, out_u8, rb, cur, cur + cnt};
            cur += cnt;
            pthread_create(&th[t], NULL, copy_u8_worker, &ck[t]);
        }
        for (int t = 0; t < dnt; t++) pthread_join(th[t], NULL);
    }

    free(uniq_raw);
}

void ple_dedup_fetch_u8(
    const int64_t* ids, int N,
    const int32_t* fds, const int64_t* bases, int64_t rows_per_shard, int rb,
    uint8_t* out_u8, int nthreads) {
    if (N <= 0) return;
    size_t cap = 64;
    while (cap < (size_t)N * 2u) cap <<= 1;
    const size_t mask = cap - 1u;

    int64_t* hkeys = (int64_t*)malloc(cap * sizeof(int64_t));
    int32_t* hvals = (int32_t*)malloc(cap * sizeof(int32_t));
    int64_t* uniq  = (int64_t*)malloc((size_t)N * sizeof(int64_t));
    int32_t* inv   = (int32_t*)malloc((size_t)N * sizeof(int32_t));
    if (!hkeys || !hvals || !uniq || !inv) {
        free(hkeys); free(hvals); free(uniq); free(inv);
        return;
    }
    memset(hkeys, 0xFF, cap * sizeof(int64_t));

    int U = 0;
    for (int i = 0; i < N; i++) {
        int64_t g = ids[i];
        size_t slot = (size_t)(((uint64_t)g * 11400714819323198485ULL) >> 32) & mask;
        for (;;) {
            int64_t k = hkeys[slot];
            if (k == g) {
                inv[i] = hvals[slot];
                break;
            }
            if (k == -1) {
                hkeys[slot] = g;
                hvals[slot] = U;
                uniq[U] = g;
                inv[i] = U;
                U++;
                break;
            }
            slot = (slot + 1u) & mask;
        }
    }
    free(hkeys);
    free(hvals);

    ple_fetch_u8(uniq, U, inv, N, fds, bases, rows_per_shard, rb, out_u8, nthreads);

    free(uniq);
    free(inv);
}

typedef struct {
    const int64_t* w;
    const int64_t* seg_arr;
    int prev_len;
    int64_t base;
    int64_t eos_id;
    uint64_t m0, m1, m2;
    const int64_t* vs;
    const int64_t* off;
    int64_t* ids_out;
    int t0, t1;
} NgramTask;

static void* ngram_worker(void* arg) {
    NgramTask* tk = (NgramTask*)arg;
    const int64_t* w = tk->w;
    const int64_t* seg_arr = tk->seg_arr;
    const int prev_len = tk->prev_len;
    const int64_t base = tk->base;
    const int64_t eos_id = tk->eos_id;
    const uint64_t m0 = tk->m0, m1 = tk->m1, m2 = tk->m2;
    const int64_t* vs = tk->vs;
    const int64_t* off = tk->off;
    int64_t* out = tk->ids_out;
    for (int ti = tk->t0; ti < tk->t1; ti++) {
        const int idx = prev_len + ti;
        const int64_t pos = base + (int64_t)idx;
        const int64_t seg = seg_arr[ti];
        const uint64_t s0 = (pos >= seg) ? (uint64_t)w[idx] : (uint64_t)eos_id;
        const uint64_t s1 = (pos - 1 >= seg && idx >= 1) ? (uint64_t)w[idx - 1] : (uint64_t)eos_id;
        const uint64_t s2 = (pos - 2 >= seg && idx >= 2) ? (uint64_t)w[idx - 2] : (uint64_t)eos_id;
        const uint64_t x2 = (s0 * m0) ^ (s1 * m1);
        const uint64_t x3 = x2 ^ (s2 * m2);
        const int64_t mx2 = (int64_t)x2;
        const int64_t mx3 = (int64_t)x3;
        int64_t* row = out + (size_t)ti * 16u;
        for (int hd = 0; hd < 8; hd++) {
            const int64_t v = vs[hd];
            int64_t r = mx2 % v;
            if (r < 0) r += v;
            row[hd] = r + off[hd];
        }
        for (int hd = 8; hd < 16; hd++) {
            const int64_t v = vs[hd];
            int64_t r = mx3 % v;
            if (r < 0) r += v;
            row[hd] = r + off[hd];
        }
    }
    return NULL;
}

static pthread_mutex_t g_ng_mu = PTHREAD_MUTEX_INITIALIZER;
static size_t g_ng_cap = 0;
static int g_ng_max_n = 0;
static uint16_t g_ng_gen = 0;
static int64_t* g_hkeys = NULL;
static int32_t* g_hvals = NULL;
static uint16_t* g_hgen = NULL;
static int64_t* g_uniq = NULL;
static int32_t* g_inv = NULL;
static int64_t* g_ids_all = NULL;
static int64_t* g_seg_arr = NULL;

int64_t ple_ngram_fetch_u8(
    const int64_t* w, int prev_len, int T, int64_t n0, int64_t le, int64_t eos_id,
    const uint64_t* mult, const int64_t* vs, const int64_t* off,
    const int32_t* fds, const int64_t* bases, int64_t rows_per_shard, int rb,
    uint8_t* out_u8, int nthreads) {
    if (T <= 0) return le;
    const int N = T * 16;
    size_t cap = 64;
    while (cap < (size_t)N * 2u) cap <<= 1;
    const size_t mask = cap - 1u;

    pthread_mutex_lock(&g_ng_mu);
    if (cap > g_ng_cap) {
        free(g_hkeys); free(g_hvals); free(g_hgen);
        g_hkeys = (int64_t*)malloc(cap * sizeof(int64_t));
        g_hvals = (int32_t*)malloc(cap * sizeof(int32_t));
        g_hgen  = (uint16_t*)calloc(cap, sizeof(uint16_t));
        g_ng_cap = cap;
        g_ng_gen = 0;
    }
    if (N > g_ng_max_n) {
        free(g_uniq); free(g_inv); free(g_ids_all); free(g_seg_arr);
        g_uniq    = (int64_t*)malloc((size_t)N * sizeof(int64_t));
        g_inv     = (int32_t*)malloc((size_t)N * sizeof(int32_t));
        g_ids_all = (int64_t*)malloc((size_t)N * sizeof(int64_t));
        g_seg_arr = (int64_t*)malloc((size_t)T * sizeof(int64_t));
        g_ng_max_n = N;
    }
    g_ng_gen++;
    if (g_ng_gen == 0) {
        memset(g_hgen, 0, g_ng_cap * sizeof(uint16_t));
        g_ng_gen = 1;
    }
    const uint16_t gen = g_ng_gen;

    const int64_t base = n0 - (int64_t)prev_len;
    int64_t last_eos = le;
    for (int idx = 0; idx < prev_len + T; idx++) {
        const int64_t pos = base + (int64_t)idx;
        if (idx >= prev_len) {
            g_seg_arr[idx - prev_len] = last_eos + 1;
        }
        if (w[idx] == eos_id) last_eos = pos;
    }

    int hnt = nthreads;
    if (hnt < 1) hnt = 1;
    if (hnt > 8) hnt = 8;
    if (T < 512) hnt = 1;

    if (hnt == 1) {
        NgramTask tk = {w, g_seg_arr, prev_len, base, eos_id, mult[0], mult[1], mult[2], vs, off, g_ids_all, 0, T};
        ngram_worker(&tk);
    } else {
        pthread_t th[8];
        NgramTask tk[8];
        int chunk = T / hnt, rem = T % hnt, cur = 0;
        for (int t = 0; t < hnt; t++) {
            int cnt = chunk + (t < rem ? 1 : 0);
            tk[t] = (NgramTask){w, g_seg_arr, prev_len, base, eos_id, mult[0], mult[1], mult[2], vs, off, g_ids_all, cur, cur + cnt};
            cur += cnt;
            pthread_create(&th[t], NULL, ngram_worker, &tk[t]);
        }
        for (int t = 0; t < hnt; t++) pthread_join(th[t], NULL);
    }

    int U = 0;
    for (int i = 0; i < N; i++) {
        const int64_t g = g_ids_all[i];
        size_t slot = (size_t)(((uint64_t)g * 11400714819323198485ULL) >> 32) & mask;
        for (;;) {
            if (g_hgen[slot] != gen) {
                g_hgen[slot] = gen;
                g_hkeys[slot] = g;
                g_hvals[slot] = U;
                g_uniq[U] = g;
                g_inv[i] = U;
                U++;
                break;
            }
            if (g_hkeys[slot] == g) {
                g_inv[i] = g_hvals[slot];
                break;
            }
            slot = (slot + 1u) & mask;
        }
    }

    ple_fetch_u8(g_uniq, U, g_inv, N, fds, bases, rows_per_shard, rb, out_u8, nthreads);
    pthread_mutex_unlock(&g_ng_mu);
    return last_eos;
}

int moe_plan_c(
    const uint8_t* idx, const float* w,
    int valid, int C, int K, int E,
    uint32_t* gidx, uint32_t* back, uint16_t* wt_bf16, uint32_t* cnt_buf) {
    uint32_t counts[512];
    uint32_t cur_row[512];
    memset(counts, 0, (size_t)E * sizeof(uint32_t));

    const int n_valid = valid * K;
    for (int i = 0; i < n_valid; i++) {
        counts[idx[i]]++;
    }

    uint32_t nslot = 0;
    for (int e = 0; e < E; e++) {
        cur_row[e] = nslot << 5;
        nslot += (counts[e] + 31u) >> 5;
    }

    memset(gidx, 0xFF, (size_t)nslot * 32u * sizeof(uint32_t));
    if (valid < C) {
        memset(back + (size_t)n_valid, 0xFF, (size_t)(C * K - n_valid) * sizeof(uint32_t));
        memset(wt_bf16 + (size_t)n_valid, 0, (size_t)(C * K - n_valid) * sizeof(uint16_t));
    }

    for (int t = 0; t < valid; t++) {
        const int base = t * K;
        for (int k = 0; k < K; k++) {
            const int i = base + k;
            const uint8_t e = idx[i];
            const uint32_t r = cur_row[e]++;
            gidx[r] = (uint32_t)t;
            back[i] = r;
            uint32_t bits;
            memcpy(&bits, &w[i], sizeof(uint32_t));
            uint32_t lsb = (bits >> 16) & 1u;
            wt_bf16[i] = (uint16_t)((bits + 0x7FFFu + lsb) >> 16);
        }
    }

    memcpy(cnt_buf, counts, (size_t)E * sizeof(uint32_t));
    memset(cnt_buf + E, 0, 32u * sizeof(uint32_t));
    cnt_buf[E] = nslot;
    return (int)nslot;
}

int moe_plan_packed_c(
    const uint32_t* packed,
    int valid, int C, int K, int E,
    uint32_t* gidx, uint32_t* back, uint16_t* wt_bf16, uint32_t* cnt_buf) {
    uint32_t counts[512];
    uint32_t cur_row[512];
    memset(counts, 0, (size_t)E * sizeof(uint32_t));

    const int n_valid = valid * K;
    for (int i = 0; i < n_valid; i++) {
        uint32_t e = (packed[i] >> 16) & 0xFFu;
        counts[e]++;
    }

    uint32_t nslot = 0;
    for (int e = 0; e < E; e++) {
        cur_row[e] = nslot << 5;
        nslot += (counts[e] + 31u) >> 5;
    }

    memset(gidx, 0xFF, (size_t)nslot * 32u * sizeof(uint32_t));
    if (valid < C) {
        memset(back + (size_t)n_valid, 0xFF, (size_t)(C * K - n_valid) * sizeof(uint32_t));
        memset(wt_bf16 + (size_t)n_valid, 0, (size_t)(C * K - n_valid) * sizeof(uint16_t));
    }

    for (int t = 0; t < valid; t++) {
        const int base = t * K;
        float vals[16];
        float vmax = -1e30f;
        for (int k = 0; k < K; k++) {
            uint32_t p = packed[base + k];
            uint32_t fb = (p & 0xFFFFu) << 16;
            float v;
            memcpy(&v, &fb, sizeof(float));
            vals[k] = v;
            if (v > vmax) vmax = v;
        }
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            vals[k] = expf(vals[k] - vmax);
            sum += vals[k];
        }
        float inv_sum = 1.0f / sum;
        for (int k = 0; k < K; k++) {
            const int i = base + k;
            const uint32_t e = (packed[i] >> 16) & 0xFFu;
            const uint32_t r = cur_row[e]++;
            gidx[r] = (uint32_t)t;
            back[i] = r;
            float wk = vals[k] * inv_sum;
            uint32_t bits;
            memcpy(&bits, &wk, sizeof(uint32_t));
            uint32_t lsb = (bits >> 16) & 1u;
            wt_bf16[i] = (uint16_t)((bits + 0x7FFFu + lsb) >> 16);
        }
    }

    memcpy(cnt_buf, counts, (size_t)E * sizeof(uint32_t));
    memset(cnt_buf + E, 0, 32u * sizeof(uint32_t));
    cnt_buf[E] = nslot;
    return (int)nslot;
}
