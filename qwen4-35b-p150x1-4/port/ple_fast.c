// SPDX-License-Identifier: Apache-2.0
// ple_fast.c: Zero-syscall C HostPLE mmap+LUT gather + exact C fast_walk_hproj.
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>
#include <immintrin.h>

#define PLE_EOS 248044
#define MAX_SHARDS 256
#define MAX_THREADS 8

static inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = ((uint32_t)u) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float f32_to_bf16_round(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    memcpy(&f, &u, sizeof(f));
    return f;
}

// Compute 16 n-gram IDs per token in C (floor modulo matches Python/numpy).
void ple_compute_ids(
    int n_tokens,
    const int64_t *tokens,
    int64_t t1_init,
    int64_t t2_init,
    const uint64_t *mult3,
    const int64_t *vs16,
    const int64_t *off16,
    int64_t *out_ids // [n_tokens * 16]
) {
    int64_t t1 = t1_init;
    int64_t t2 = t2_init;
    uint64_t m0 = mult3[0], m1 = mult3[1], m2 = mult3[2];
    for (int i = 0; i < n_tokens; i++) {
        int64_t t0 = tokens[i];
        uint64_t x0 = (uint64_t)t0 * m0;
        int64_t mix2 = (int64_t)(x0 ^ ((uint64_t)t1 * m1));
        int64_t mix3 = (int64_t)((uint64_t)mix2 ^ ((uint64_t)t2 * m2));
        int64_t *dst = out_ids + i * 16;
        for (int hd = 0; hd < 8; hd++) {
            int64_t d = vs16[hd];
            int64_t r = mix2 % d;
            if (r < 0) r += d;
            dst[hd] = r + off16[hd];
        }
        for (int hd = 8; hd < 16; hd++) {
            int64_t d = vs16[hd];
            int64_t r = mix3 % d;
            if (r < 0) r += d;
            dst[hd] = r + off16[hd];
        }
        if (t0 == PLE_EOS) {
            t2 = PLE_EOS;
            t1 = PLE_EOS;
        } else {
            t2 = t1;
            t1 = t0;
        }
    }
}

typedef struct {
    int initialized;
    int n_threads;
    pthread_t threads[MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    uint64_t gen;
    int done_cnt;

    int n_items;
    const int64_t *ids;
    const uint8_t * const *mmap_ptrs;
    int64_t rows_sh;
    int rb;
    const uint16_t *lut_u16;
    uint16_t *out_u16;
} ple_mmap_pool_t;

static ple_mmap_pool_t g_mp = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
};

static inline void gather_range(int start, int step, int n,
                                const int64_t *ids,
                                const uint8_t * const *mmap_ptrs,
                                int64_t rows_sh, int rb,
                                const uint16_t * __restrict__ lut,
                                uint16_t * __restrict__ out_u16) {
    for (int i = start; i < n; i += step) {
        const int64_t g = ids[i];
        const int64_t sh = g / rows_sh;
        const int64_t row = g - sh * rows_sh;
        const uint8_t * __restrict__ src = mmap_ptrs[sh] + (size_t)row * (size_t)rb;
        uint16_t * __restrict__ dst = out_u16 + (size_t)i * (size_t)rb;
        for (int j = 0; j < rb; j++) {
            dst[j] = lut[src[j]];
        }
    }
}

static void *mp_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&g_mp.mu);
        while (g_mp.gen == seen) pthread_cond_wait(&g_mp.cv_work, &g_mp.mu);
        seen = g_mp.gen;
        pthread_mutex_unlock(&g_mp.mu);

        gather_range(tid, g_mp.n_threads, g_mp.n_items,
                     g_mp.ids, g_mp.mmap_ptrs, g_mp.rows_sh, g_mp.rb,
                     g_mp.lut_u16, g_mp.out_u16);

        pthread_mutex_lock(&g_mp.mu);
        g_mp.done_cnt++;
        if (g_mp.done_cnt == g_mp.n_threads - 1) pthread_cond_signal(&g_mp.cv_done);
        pthread_mutex_unlock(&g_mp.mu);
    }
    return NULL;
}

void ple_pool_init(int n_threads) {
    if (g_mp.initialized) return;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;
    g_mp.n_threads = n_threads;
    for (int t = 1; t < n_threads; t++) {
        pthread_create(&g_mp.threads[t], NULL, mp_worker, (void *)(intptr_t)t);
    }
    g_mp.initialized = 1;
}

void ple_mmap_gather_u16(
    int n_tokens,
    const int64_t *tokens,
    int64_t t1_init,
    int64_t t2_init,
    const uint64_t *mult3,
    const int64_t *vs16,
    const int64_t *off16,
    const uint8_t * const *mmap_ptrs,
    const int32_t *shard_fds,
    const int64_t *shard_bases,
    int n_ram_shards,
    int64_t rows_sh,
    int rb,
    const uint16_t *lut_u16,
    uint16_t *out_u16,
    int do_fadvise
) {
    int64_t ids[512]; // up to 32 tokens * 16 heads
    int n_items = n_tokens * 16;
    ple_compute_ids(n_tokens, tokens, t1_init, t2_init, mult3, vs16, off16, ids);

    int cold_cnt = 0;
    if (do_fadvise) {
        for (int i = 0; i < n_items; i++) {
            int64_t g = ids[i];
            int64_t sh = g / rows_sh;
            if (sh >= n_ram_shards) {
                int64_t row = g - sh * rows_sh;
                posix_fadvise(shard_fds[sh], (off_t)(shard_bases[sh] + row * (int64_t)rb), rb, POSIX_FADV_WILLNEED);
                cold_cnt++;
            }
        }
    }

    if (cold_cnt > 0 && g_mp.initialized && g_mp.n_threads > 1) {
        pthread_mutex_lock(&g_mp.mu);
        g_mp.n_items = n_items;
        g_mp.ids = ids;
        g_mp.mmap_ptrs = mmap_ptrs;
        g_mp.rows_sh = rows_sh;
        g_mp.rb = rb;
        g_mp.lut_u16 = lut_u16;
        g_mp.out_u16 = out_u16;
        g_mp.done_cnt = 0;
        g_mp.gen++;
        pthread_cond_broadcast(&g_mp.cv_work);
        pthread_mutex_unlock(&g_mp.mu);

        gather_range(0, g_mp.n_threads, n_items, ids, mmap_ptrs, rows_sh, rb, lut_u16, out_u16);

        pthread_mutex_lock(&g_mp.mu);
        while (g_mp.done_cnt < g_mp.n_threads - 1) pthread_cond_wait(&g_mp.cv_done, &g_mp.mu);
        pthread_mutex_unlock(&g_mp.mu);
    } else {
        gather_range(0, 1, n_items, ids, mmap_ptrs, rows_sh, rb, lut_u16, out_u16);
    }
}

void ple_prefault_shard(const uint8_t *ptr, size_t nbytes, volatile uint64_t *sink) {
    uint64_t acc = 0;
    for (size_t i = 0; i < nbytes; i += 4096) {
        acc += ptr[i];
    }
    *sink = acc;
}

void fast_walk_hproj(
    int S,
    int K,
    int R,
    const int32_t *ids_n,    // [S * K]
    const float *vals_n,     // [S * K]
    const float *hp_n,       // [S * R]
    const uint16_t *pred_u16,// [V * R]
    const uint16_t *succ_u16,// [V * R]
    int32_t anchor,
    int32_t *out_tokens      // [S]
) {
    float p_vec[512]; // R <= 512 (256)
    int32_t prev_id = anchor;
    for (int e = 0; e < S; e++) {
        const uint16_t *pr = pred_u16 + (size_t)prev_id * (size_t)R;
        const float *hp = hp_n + (size_t)e * (size_t)R;
        for (int r = 0; r < R; r++) {
            p_vec[r] = bf16_to_f32(pr[r]) * hp[r];
        }
        int best_k = 0;
        float best_score = -1e30f;
        const int32_t *ek_ids = ids_n + (size_t)e * (size_t)K;
        const float *ek_vals = vals_n + (size_t)e * (size_t)K;
        for (int k = 0; k < K; k++) {
            const uint16_t *sr = succ_u16 + (size_t)ek_ids[k] * (size_t)R;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int r = 0; r < R; r += 4) {
                s0 += bf16_to_f32(sr[r + 0]) * p_vec[r + 0];
                s1 += bf16_to_f32(sr[r + 1]) * p_vec[r + 1];
                s2 += bf16_to_f32(sr[r + 2]) * p_vec[r + 2];
                s3 += bf16_to_f32(sr[r + 3]) * p_vec[r + 3];
            }
            float ed = (s0 + s1) + (s2 + s3);
            float score = f32_to_bf16_round(ed) + ek_vals[k];
            if (k == 0 || score > best_score) {
                best_score = score;
                best_k = k;
            }
        }
        prev_id = ek_ids[best_k];
        out_tokens[e] = prev_id;
    }
}

void fast_walk_ag_hproj(
    int nd,
    int S,
    int TK,
    int R,
    const uint32_t *rc_ag,   // [nd * S * (2 * TK)]
    const float *hp_n,       // [S * R]
    const uint16_t *pred_u16,// [V * R]
    const uint16_t *succ_u16,// [V * R]
    int32_t v_stride,        // self.lmh.V
    int32_t anchor,
    int32_t *out_tokens      // [S]
) {
    float p_vec[512];
    int32_t best_ids[64];
    float best_vals[64];
    int32_t prev_id = anchor;
    const int row_w = 2 * TK;
    for (int e = 0; e < S; e++) {
        // Gather top TK across nd shards for step e (small nd*TK <= 64, selection sort top TK)
        const int tot = nd * TK;
        int32_t cand_id[64];
        float cand_val[64];
        for (int c = 0; c < nd; c++) {
            const uint32_t *rp = rc_ag + ((size_t)c * (size_t)S + (size_t)e) * (size_t)row_w;
            const int32_t off = c * v_stride;
            for (int k = 0; k < TK; k++) {
                float fv;
                uint32_t vb = rp[k];
                memcpy(&fv, &vb, sizeof(fv));
                cand_val[c * TK + k] = fv;
                cand_id[c * TK + k] = (int32_t)rp[TK + k] + off;
            }
        }
        // Pick top TK candidates by value desc (stable tie-break matching mergesort on card order)
        for (int k = 0; k < TK; k++) {
            int bi = k;
            for (int j = k + 1; j < tot; j++) {
                if (cand_val[j] > cand_val[bi]) bi = j;
            }
            if (bi != k) {
                float tv = cand_val[k]; cand_val[k] = cand_val[bi]; cand_val[bi] = tv;
                int32_t ti = cand_id[k]; cand_id[k] = cand_id[bi]; cand_id[bi] = ti;
            }
            best_ids[k] = cand_id[k];
            best_vals[k] = cand_val[k];
        }

        const uint16_t *pr = pred_u16 + (size_t)prev_id * (size_t)R;
        const float *hp = hp_n + (size_t)e * (size_t)R;
        for (int r = 0; r < R; r++) {
            p_vec[r] = bf16_to_f32(pr[r]) * hp[r];
        }
        int best_k = 0;
        float best_score = -1e30f;
        for (int k = 0; k < TK; k++) {
            const uint16_t *sr = succ_u16 + (size_t)best_ids[k] * (size_t)R;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int r = 0; r < R; r += 4) {
                s0 += bf16_to_f32(sr[r + 0]) * p_vec[r + 0];
                s1 += bf16_to_f32(sr[r + 1]) * p_vec[r + 1];
                s2 += bf16_to_f32(sr[r + 2]) * p_vec[r + 2];
                s3 += bf16_to_f32(sr[r + 3]) * p_vec[r + 3];
            }
            float ed = (s0 + s1) + (s2 + s3);
            float score = f32_to_bf16_round(ed) + best_vals[k];
            if (k == 0 || score > best_score) {
                best_score = score;
                best_k = k;
            }
        }
        prev_id = best_ids[best_k];
        out_tokens[e] = prev_id;
    }
}

void fast_walk_ag_hproj_u16(
    int nd,
    int S,
    int TK,
    int R,
    const uint32_t *rc_ag,   // [nd * S * (2 * TK)]
    const uint16_t *hp_u16,  // [S * R] bfloat16 bits
    const uint16_t *pred_u16,// [V * R]
    const uint16_t *succ_u16,// [V * R]
    int32_t v_stride,        // self.lmh.V
    int32_t anchor,
    int32_t *out_tokens      // [S]
) {
    float p_vec[512];
    int32_t best_ids[64];
    float best_vals[64];
    int32_t prev_id = anchor;
    const int row_w = 2 * TK;
    for (int e = 0; e < S; e++) {
        const int tot = nd * TK;
        int32_t cand_id[64];
        float cand_val[64];
        for (int c = 0; c < nd; c++) {
            const uint32_t *rp = rc_ag + ((size_t)c * (size_t)S + (size_t)e) * (size_t)row_w;
            const int32_t off = c * v_stride;
            for (int k = 0; k < TK; k++) {
                float fv;
                uint32_t vb = rp[k];
                memcpy(&fv, &vb, sizeof(fv));
                cand_val[c * TK + k] = fv;
                cand_id[c * TK + k] = (int32_t)rp[TK + k] + off;
            }
        }
        for (int k = 0; k < TK; k++) {
            int bi = k;
            for (int j = k + 1; j < tot; j++) {
                if (cand_val[j] > cand_val[bi]) bi = j;
            }
            if (bi != k) {
                float tv = cand_val[k]; cand_val[k] = cand_val[bi]; cand_val[bi] = tv;
                int32_t ti = cand_id[k]; cand_id[k] = cand_id[bi]; cand_id[bi] = ti;
            }
            best_ids[k] = cand_id[k];
            best_vals[k] = cand_val[k];
        }

        const uint16_t *pr = pred_u16 + (size_t)prev_id * (size_t)R;
        const uint16_t *hp = hp_u16 + (size_t)e * (size_t)R;
        for (int r = 0; r < R; r++) {
            p_vec[r] = bf16_to_f32(pr[r]) * bf16_to_f32(hp[r]);
        }
        int best_k = 0;
        float best_score = -1e30f;
        for (int k = 0; k < TK; k++) {
            const uint16_t *sr = succ_u16 + (size_t)best_ids[k] * (size_t)R;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int r = 0; r < R; r += 4) {
                s0 += bf16_to_f32(sr[r + 0]) * p_vec[r + 0];
                s1 += bf16_to_f32(sr[r + 1]) * p_vec[r + 1];
                s2 += bf16_to_f32(sr[r + 2]) * p_vec[r + 2];
                s3 += bf16_to_f32(sr[r + 3]) * p_vec[r + 3];
            }
            float ed = (s0 + s1) + (s2 + s3);
            float score = f32_to_bf16_round(ed) + best_vals[k];
            if (k == 0 || score > best_score) {
                best_score = score;
                best_k = k;
            }
        }
        prev_id = best_ids[best_k];
        out_tokens[e] = prev_id;
    }
}
