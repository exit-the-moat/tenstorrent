// flash2: the verify's per-layer routing step after the softmax (FLASH_SETR_C): top-K of the softmax probabilities
// (value descending, ties: lower expert id first), weights = top-K renormalised (sum in numpy's pairwise order for
// K = 10: 8 lanes + tail), expert-use counts, per-card slot lookup, miss mask, the dedup packing of fl_moe.pack
// (per card and row: non-resident entries first with weight 0 and the row's first resident slot as id, resident ones
// in order) and the bf16 (round to nearest even) routing buffer writes: row 0 = ids [R*K], rows 1..R = weights [K].
#include <stdint.h>
#include <string.h>

static inline uint16_t bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// numpy pairwise_sum for n <= 128 (float32)
static float psum(const float* a, int n) {
    if (n < 8) {
        float r = 0.0f;
        for (int i = 0; i < n; i++) r += a[i];
        return r;
    }
    float r[8];
    for (int j = 0; j < 8; j++) r[j] = a[j];
    int i = 8;
    for (; i < n - (n % 8); i += 8)
        for (int j = 0; j < 8; j++) r[j] += a[i + j];
    float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[i];
    return res;
}

// P [R, E] softmax probabilities (float32, C order); slot_of [ND, E] int64; stats [E] int64 (this layer's row);
// rb [ND, rbrows, W] uint16 (bf16 bits; row 0 = ids, rows 1..R = weights); outputs idx [R, K] int64, w [R, K] float,
// miss [R, K] uint8; hits [2] int64 (+= resident selections, misses). Returns 0.
int setr_route(const float* P, int R, int E, int K, const int64_t* slot_of, int ND, int64_t* stats,
               uint16_t* rb, int rbrows, int W, int64_t* idx, float* w, uint8_t* miss, int64_t* hits) {
    if (K > 32 || R > 8) return -1;
    for (int r = 0; r < R; r++) {
        const float* p = P + (size_t)r * E;
        int64_t* id = idx + r * K;
        float pv[32];
        int n = 0;
        for (int e = 0; e < E; e++) {          // insertion into a sorted top-K list (desc value, asc id)
            float v = p[e];
            if (n == K && !(v > pv[n - 1])) continue;
            int pos = n < K ? n : K - 1;
            while (pos > 0 && v > pv[pos - 1]) {
                if (pos < K) { pv[pos] = pv[pos - 1]; id[pos] = id[pos - 1]; }
                pos--;
            }
            pv[pos] = v; id[pos] = e;
            if (n < K) n++;
        }
        float s = psum(pv, K);
        for (int k = 0; k < K; k++) {
            w[r * K + k] = pv[k] / s;
            stats[id[k]] += 1;
        }
    }
    int64_t h = 0, m = 0;
    for (int r = 0; r < R; r++)
        for (int k = 0; k < K; k++) miss[r * K + k] = 1;
    for (int c = 0; c < ND; c++) {
        uint16_t* b = rb + (size_t)c * rbrows * W;
        for (int r = 0; r < R; r++) {
            const int64_t* id = idx + r * K;
            int64_t sl[32];
            int on[32];
            int nres = 0;
            int64_t first = 0;
            for (int k = 0; k < K; k++) {
                int64_t e = id[k];
                sl[k] = slot_of[(size_t)c * E + e];
                on[k] = (e % ND == c) && sl[k] >= 0;
                if (on[k]) {
                    if (nres == 0) first = sl[k];
                    nres++;
                    miss[r * K + k] = 0;
                }
            }
            // non-resident first (original order), then resident (original order)
            int o = 0;
            uint16_t* ids = b + r * K;              // row 0, columns r*K ..
            uint16_t* wv = b + (size_t)(1 + r) * W;  // row 1 + r, columns 0 .. K-1
            for (int k = 0; k < K; k++)
                if (!on[k]) { ids[o] = bf16((float)first); wv[o] = 0; o++; }
            for (int k = 0; k < K; k++)
                if (on[k]) { ids[o] = bf16((float)sl[k]); wv[o] = bf16(w[r * K + k]); o++; }
        }
    }
    for (int r = 0; r < R; r++)
        for (int k = 0; k < K; k++) { if (miss[r * K + k]) m++; else h++; }
    hits[0] += h; hits[1] += m;
    return 0;
}
