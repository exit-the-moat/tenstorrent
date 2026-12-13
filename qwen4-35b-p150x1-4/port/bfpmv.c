// flash1: CPU expert lane. Matrix-vector products straight from Tenstorrent block-float tiles (bfp8_b / bfp4_b),
// the same bytes that go to the card, so a host-computed expert uses exactly the card's quantized values.
// Tile layout (tt-metal blockfloat_common.cpp, 32x32 tiles, row-major over tiles):
//   64 exponent bytes (face-major: face = fr*2+fc, then face row 0..15), then mantissas in face/row/col order;
//   bfp8_b: 1 byte per value (sign bit 7, 7-bit magnitude), value = m * 2^(E-133)
//   bfp4_b: 1 nibble per value (sign bit 3, 3-bit magnitude, element 0 in the low nibble), value = m * 2^(E-129)
// Weight matrix W is [K, N] (matmul in1 layout: y[n] = sum_k x[k] W[k,n]).
// Build: gcc -O3 -mavx2 -mfma -fopenmp -shared -fPIC bfpmv.c -o libbfpmv.so
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

enum { FMT_BFP8 = 8, FMT_BFP4 = 4 };

static inline size_t tile_bytes(int fmt) { return fmt == FMT_BFP8 ? 64 + 1024 : 64 + 512; }

static inline float exp2i(int e) {  // 2^e for normal range
    union { uint32_t u; float f; } v;
    if (e < -126) return 0.0f;
    v.u = (uint32_t)(e + 127) << 23;
    return v.f;
}

// accumulate one face row (16 values) * xs into acc[0..15]
static inline void row8(const uint8_t* m, float xs, __m256* a0, __m256* a1) {
    __m128i b = _mm_loadu_si128((const __m128i*)m);
    __m128i s = _mm_cmpgt_epi8(_mm_setzero_si128(), b);            // 0xFF where sign bit set
    __m128i mag = _mm_and_si128(b, _mm_set1_epi8(0x7f));
    __m128i v = _mm_sub_epi8(_mm_xor_si128(mag, s), s);              // sign-magnitude -> two's complement
    __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
    __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)));
    __m256 x = _mm256_set1_ps(xs);
    *a0 = _mm256_fmadd_ps(f0, x, *a0);
    *a1 = _mm256_fmadd_ps(f1, x, *a1);
}

static inline void row4(const uint8_t* m, float xs, __m256* a0, __m256* a1) {
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, -1, -2, -3, -4, -5, -6, -7);
    __m128i b = _mm_loadl_epi64((const __m128i*)m);                  // 8 bytes = 16 nibbles
    __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0f));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0f));
    __m128i nib = _mm_unpacklo_epi8(lo, hi);                         // element order
    __m128i v = _mm_shuffle_epi8(lut, nib);
    __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
    __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)));
    __m256 x = _mm256_set1_ps(xs);
    *a0 = _mm256_fmadd_ps(f0, x, *a0);
    *a1 = _mm256_fmadd_ps(f1, x, *a1);
}

// y[nt*32 .. nt*32+31] = sum_k x[k] W[k, cols]  for one tile column nt
static void tile_col(const uint8_t* W, int fmt, int Kt, int Nt, int nt, const float* x, float* y32) {
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    const size_t tb = tile_bytes(fmt);
    const int bias = fmt == FMT_BFP8 ? 133 : 129;
    const int rowb = fmt == FMT_BFP8 ? 16 : 8;
    for (int kt = 0; kt < Kt; ++kt) {
        const uint8_t* t = W + ((size_t)kt * Nt + nt) * tb;
        const uint8_t* ex = t;
        const uint8_t* man = t + 64;
        for (int face = 0; face < 4; ++face) {
            int fr = face >> 1, fc = face & 1;
            const float* xk = x + kt * 32 + fr * 16;
            __m256* a = &acc[fc * 2];
            for (int r = 0; r < 16; ++r) {
                int e = ex[face * 16 + r];
                if (e == 0) continue;
                float xs = xk[r] * exp2i(e - bias);
                const uint8_t* m = man + (size_t)(face * 16 + r) * rowb;
                if (fmt == FMT_BFP8) row8(m, xs, &a[0], &a[1]); else row4(m, xs, &a[0], &a[1]);
            }
        }
    }
    _mm256_storeu_ps(y32 + 0, acc[0]);
    _mm256_storeu_ps(y32 + 8, acc[1]);
    _mm256_storeu_ps(y32 + 16, acc[2]);
    _mm256_storeu_ps(y32 + 24, acc[3]);
}

// plain matvec, y[N] = x[K] @ W[K,N]
void bfp_mv(const uint8_t* W, int fmt, int K, int N, const float* x, float* y) {
    int Kt = K / 32, Nt = N / 32;
#pragma omp parallel for schedule(static)
    for (int nt = 0; nt < Nt; ++nt) tile_col(W, fmt, Kt, Nt, nt, x, y + nt * 32);
}

// One token, n experts of one layer (SwiGLU expert, gate/up fused as [H, 2I] = [gate | up], down [I, H]):
//   y[H] += sum_e w[e] * ( silu(x@Wg_e) * (x@Wu_e) ) @ Wd_e
// gu[e], dn[e]: pointers to the tile bytes; scratch: n * 2I floats.
void bfp_experts(int n, const uint8_t** gu, int gu_fmt, const uint8_t** dn, int dn_fmt, const float* w,
                 int H, int I, const float* x, float* y, float* scratch) {
    int Kt1 = H / 32, Nt1 = (2 * I) / 32, Kt2 = I / 32, Nt2 = H / 32;
    float* act = scratch;  // n * 2I (first I used after swiglu)
#pragma omp parallel
    {
#pragma omp for schedule(static) collapse(2)
        for (int e = 0; e < n; ++e)
            for (int nt = 0; nt < Nt1; ++nt) tile_col(gu[e], gu_fmt, Kt1, Nt1, nt, x, act + (size_t)e * 2 * I + nt * 32);
#pragma omp for schedule(static)
        for (int e = 0; e < n; ++e) {
            float* a = act + (size_t)e * 2 * I;
            for (int i = 0; i < I; ++i) {
                float g = a[i], u = a[I + i];
                a[i] = g / (1.0f + expf(-g)) * u;
            }
        }
#pragma omp for schedule(static)
        for (int nt = 0; nt < Nt2; ++nt) {
            float sum[32], part[32];
            memset(sum, 0, sizeof(sum));
            for (int e = 0; e < n; ++e) {
                tile_col(dn[e], dn_fmt, Kt2, Nt2, nt, act + (size_t)e * 2 * I, part);
                for (int j = 0; j < 32; ++j) sum[j] += w[e] * part[j];
            }
            for (int j = 0; j < 32; ++j) y[nt * 32 + j] += sum[j];
        }
    }
}

int bfp_threads(int n) { if (n > 0) omp_set_num_threads(n); return omp_get_max_threads(); }

// flash1: the miss experts of several rows (verify rows) in ONE OpenMP region. Row r has nr[r] experts (pointers and
// weights concatenated over the rows), its own input x[r*H..] and output y[r*H..] (accumulated). Per row the same
// arithmetic and order as bfp_experts (bit-identical per row); one fork/join instead of one per row.
void bfp_experts_rows(int nrows, const int* nr, const uint8_t** gu, int gu_fmt, const uint8_t** dn, int dn_fmt,
                      const float* w, int H, int I, const float* x, float* y, float* scratch) {
    int Kt1 = H / 32, Nt1 = (2 * I) / 32, Kt2 = I / 32, Nt2 = H / 32;
    int n = 0, off[64], rowof[1024];
    for (int r = 0; r < nrows; ++r) { off[r] = n; for (int j = 0; j < nr[r]; ++j) rowof[n + j] = r; n += nr[r]; }
    off[nrows] = n;
    float* act = scratch;  // n * 2I
#pragma omp parallel
    {
#pragma omp for schedule(static) collapse(2)
        for (int e = 0; e < n; ++e)
            for (int nt = 0; nt < Nt1; ++nt)
                tile_col(gu[e], gu_fmt, Kt1, Nt1, nt, x + (size_t)rowof[e] * H, act + (size_t)e * 2 * I + nt * 32);
#pragma omp for schedule(static)
        for (int e = 0; e < n; ++e) {
            float* a = act + (size_t)e * 2 * I;
            for (int i = 0; i < I; ++i) {
                float g = a[i], u = a[I + i];
                a[i] = g / (1.0f + expf(-g)) * u;
            }
        }
#pragma omp for schedule(static) collapse(2)
        for (int r = 0; r < nrows; ++r)
            for (int nt = 0; nt < Nt2; ++nt) {
                float sum[32], part[32];
                memset(sum, 0, sizeof(sum));
                for (int e = off[r]; e < off[r + 1]; ++e) {
                    tile_col(dn[e], dn_fmt, Kt2, Nt2, nt, act + (size_t)e * 2 * I, part);
                    for (int j = 0; j < 32; ++j) sum[j] += w[e] * part[j];
                }
                for (int j = 0; j < 32; ++j) y[(size_t)r * H + nt * 32 + j] += sum[j];
            }
    }
}
