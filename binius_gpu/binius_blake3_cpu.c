#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#include <immintrin.h>

#include "../blake3_avx512.h"
#include "gf128.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* =========================================================================
 * Persistent Atomic Spin-Pool (Zero pthread_create overhead!)
 * ========================================================================= */
#define MAX_WORKERS 32
typedef void (*pool_fn_t)(int tid, int nt, void *ctx);

static struct {
    pthread_t        threads[MAX_WORKERS];
    int              nworkers;
    _Atomic int      shutdown;
    _Atomic uint64_t epoch;
    _Atomic int      done;
    pool_fn_t        fn;
    void            *ctx;
    int              nt;
} g_pool = {0};

static int g_tids[MAX_WORKERS];

static void *worker_loop(void *arg) {
    int tid = *(int *)arg;
    uint64_t seen = 0;
    for (;;) {
        uint64_t cur;
        int spins = 0;
        while ((cur = atomic_load_explicit(&g_pool.epoch, memory_order_acquire)) == seen) {
            if (atomic_load_explicit(&g_pool.shutdown, memory_order_relaxed)) return NULL;
            if (spins < 8000) { _mm_pause(); spins++; } else sched_yield();
        }
        seen = cur;
        if (atomic_load_explicit(&g_pool.shutdown, memory_order_relaxed)) return NULL;
        if (tid < g_pool.nt) g_pool.fn(tid, g_pool.nt, g_pool.ctx);
        atomic_fetch_add_explicit(&g_pool.done, 1, memory_order_release);
    }
}

static void pool_shutdown(void) {
    if (g_pool.nworkers > 0) {
        atomic_store_explicit(&g_pool.shutdown, 1, memory_order_release);
        atomic_fetch_add_explicit(&g_pool.epoch, 1, memory_order_release);
        for (int i = 0; i < g_pool.nworkers; i++) pthread_join(g_pool.threads[i], NULL);
        g_pool.nworkers = 0;
    }
}

static void pool_init(int nt) {
    if (nt <= 1 || g_pool.nworkers >= nt - 1) return;
    if (g_pool.nworkers == 0) atexit(pool_shutdown);
    while (g_pool.nworkers < nt - 1) {
        int i = g_pool.nworkers;
        g_tids[i] = i + 1;
        pthread_create(&g_pool.threads[i], NULL, worker_loop, &g_tids[i]);
        g_pool.nworkers++;
    }
}

static void pool_run(int nt, pool_fn_t fn, void *ctx) {
    if (nt <= 1) { fn(0, 1, ctx); return; }
    pool_init(nt);
    g_pool.fn = fn; g_pool.ctx = ctx; g_pool.nt = nt;
    atomic_store_explicit(&g_pool.done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pool.epoch, 1, memory_order_release);
    fn(0, nt, ctx);
    while (atomic_load_explicit(&g_pool.done, memory_order_acquire) < g_pool.nworkers) _mm_pause();
}

/* =========================================================================
 * 512-bit AVX-512 VPCLMULQDQ GF(2^128) Engine (4 parallel GF(2^128) muls!)
 * ========================================================================= */
static inline __attribute__((always_inline)) __m512i gf128_mul_x4(__m512i a, __m512i b) {
    const __m512i poly = _mm512_set_epi64(0, 0x87, 0, 0x87, 0, 0x87, 0, 0x87);
    __m512i lo  = _mm512_clmulepi64_epi128(a, b, 0x00);
    __m512i hi  = _mm512_clmulepi64_epi128(a, b, 0x11);
    __m512i m1  = _mm512_clmulepi64_epi128(a, b, 0x01);
    __m512i m2  = _mm512_clmulepi64_epi128(a, b, 0x10);
    __m512i mid = _mm512_xor_si512(m1, m2);

    lo = _mm512_xor_si512(lo, _mm512_bslli_epi128(mid, 8));
    hi = _mm512_xor_si512(hi, _mm512_bsrli_epi128(mid, 8));

    __m512i t0  = _mm512_clmulepi64_epi128(hi, poly, 0x00);
    __m512i t1  = _mm512_clmulepi64_epi128(hi, poly, 0x01);
    lo = _mm512_xor_si512(lo, t0);
    lo = _mm512_xor_si512(lo, _mm512_bslli_epi128(t1, 8));
    __m512i top = _mm512_bsrli_epi128(t1, 8);
    __m512i t2  = _mm512_clmulepi64_epi128(top, poly, 0x00);
    return _mm512_xor_si512(lo, t2);
}

static inline __m512i gf128_bcast_x4(gf128_t x) {
    return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)x.w));
}

static inline gf128_t gf128_hsum_x4(__m512i v) {
    __m256i x = _mm256_xor_si256(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    __m128i r = _mm_xor_si128(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    gf128_t out; _mm_storeu_si128((__m128i *)out.w, r); return out;
}

static inline __m512i pack4_128(__m128i a, __m128i b, __m128i c, __m128i d) {
    __m512i r = _mm512_castsi128_si512(a);
    r = _mm512_inserti32x4(r, b, 1);
    r = _mm512_inserti32x4(r, c, 2);
    r = _mm512_inserti32x4(r, d, 3);
    return r;
}

static inline void deinterleave_x4(__m512i lo4, __m512i hi4, __m512i *ev, __m512i *od) {
    *ev = _mm512_shuffle_i64x2(lo4, hi4, 0x88);
    *od = _mm512_shuffle_i64x2(lo4, hi4, 0xDD);
}

/* =========================================================================
 * BLAKE3 Fiat-Shamir Transcript
 * ========================================================================= */
typedef struct { uint8_t state[32]; } fs_t;

static void fs_init(fs_t *fs, const char *dom) {
    b3_hash_std((const uint8_t *)dom, strlen(dom), fs->state, 32);
}
static void fs_absorb(fs_t *fs, const void *data, size_t len) {
    uint32_t k[8]; memcpy(k, fs->state, 32);
    b3_keyed_hash_scalar(k, (const uint8_t *)data, len, fs->state, 32);
}
static gf128_t fs_squeeze(fs_t *fs, uint32_t tag) {
    uint32_t k[8]; memcpy(k, fs->state, 32);
    uint8_t out[48];
    b3_keyed_hash_scalar(k, (const uint8_t *)&tag, 4, out, 48);
    memcpy(fs->state, out, 32);
    gf128_t r; memcpy(r.w, out + 32, 16); return r;
}

/* =========================================================================
 * STAGE 1: 16-Way AVX-512 32B BLAKE3 GF(2) Witness Generator
 * ========================================================================= */
#define W_ADD_EMIT(x, y) do { \
    __m512i _s = _mm512_add_epi32((x), (y)); \
    __m512i _c = _mm512_xor_si512(_mm512_xor_si512(_s, (x)), (y)); \
    __m512i _cn = _mm512_srli_epi32(_c, 1); \
    _mm512_storeu_si512((void *)(Ap + wp), _mm512_and_si512(_mm512_xor_si512((x), _c), m31)); \
    _mm512_storeu_si512((void *)(Bp + wp), _mm512_and_si512(_mm512_xor_si512((y), _c), m31)); \
    _mm512_storeu_si512((void *)(Cp + wp), _mm512_and_si512(_mm512_xor_si512(_c, _cn), m31)); \
    wp += 16u; \
    (x) = _s; \
} while (0)

#define W_G_FF(a, b, c, d, mx, my) do { \
    W_ADD_EMIT(a, b); W_ADD_EMIT(a, mx); d = B3_ROR16(B3_XOR(d, a)); \
    W_ADD_EMIT(c, d); b = B3_ROR12(B3_XOR(b, c)); \
    W_ADD_EMIT(a, b); W_ADD_EMIT(a, my); d = B3_ROR8(B3_XOR(d, a)); \
    W_ADD_EMIT(c, d); b = B3_ROR7(B3_XOR(b, c)); \
} while (0)
#define W_G_FZ(a, b, c, d, mx) do { \
    W_ADD_EMIT(a, b); W_ADD_EMIT(a, mx); d = B3_ROR16(B3_XOR(d, a)); \
    W_ADD_EMIT(c, d); b = B3_ROR12(B3_XOR(b, c)); \
    W_ADD_EMIT(a, b); d = B3_ROR8(B3_XOR(d, a)); \
    W_ADD_EMIT(c, d); b = B3_ROR7(B3_XOR(b, c)); \
} while (0)
#define W_G_ZF(a, b, c, d, my) do { \
    W_ADD_EMIT(a, b); d = B3_ROR16(B3_XOR(d, a)); \
    W_ADD_EMIT(c, d); b = B3_ROR12(B3_XOR(b, c)); \
    W_ADD_EMIT(a, b); W_ADD_EMIT(a, my); d = B3_ROR8(B3_XOR(d, a)); \
    W_ADD_EMIT(c, d); b = B3_ROR7(B3_XOR(b, c)); \
} while (0)
#define W_G_ZZ(a, b, c, d) do { \
    W_ADD_EMIT(a, b); d = B3_ROR16(B3_XOR(d, a)); \
    W_ADD_EMIT(c, d); b = B3_ROR12(B3_XOR(b, c)); \
    W_ADD_EMIT(a, b); d = B3_ROR8(B3_XOR(d, a)); \
    W_ADD_EMIT(c, d); b = B3_ROR7(B3_XOR(b, c)); \
} while (0)

static __attribute__((noinline)) void witness_16x_avx512(
    const __m512i in_cv[8], const __m512i in_m[8],
    uint32_t *Ap, uint32_t *Bp, uint32_t *Cp, __m512i out_h[4]
) {
    B3_DECL_ROT_MASKS
    const __m512i m31 = _mm512_set1_epi32(0x7FFFFFFF);
    __m512i v0 = in_cv[0], v1 = in_cv[1], v2 = in_cv[2], v3 = in_cv[3];
    __m512i v4 = in_cv[4], v5 = in_cv[5], v6 = in_cv[6], v7 = in_cv[7];
    __m512i m0 = in_m[0],  m1 = in_m[1],  m2 = in_m[2],  m3 = in_m[3];
    __m512i m4 = in_m[4],  m5 = in_m[5],  m6 = in_m[6],  m7 = in_m[7];
    __m512i v8  = _mm512_set1_epi32((int)B3_IV0), v9  = _mm512_set1_epi32((int)B3_IV1);
    __m512i v10 = _mm512_set1_epi32((int)B3_IV2), v11 = _mm512_set1_epi32((int)B3_IV3);
    __m512i v12 = _mm512_setzero_si512(), v13 = _mm512_setzero_si512();
    __m512i v14 = _mm512_set1_epi32(32), v15 = _mm512_set1_epi32((int)B3_SINGLE_KEYED_FLAGS);
    uint32_t wp = 0;

    W_G_FF(v0,v4,v8,v12,m0,m1); W_G_FF(v1,v5,v9,v13,m2,m3); W_G_FF(v2,v6,v10,v14,m4,m5); W_G_FF(v3,v7,v11,v15,m6,m7);
    W_G_ZZ(v0,v5,v10,v15);      W_G_ZZ(v1,v6,v11,v12);      W_G_ZZ(v2,v7,v8,v13);        W_G_ZZ(v3,v4,v9,v14);
    W_G_FF(v0,v4,v8,v12,m2,m6); W_G_FZ(v1,v5,v9,v13,m3);    W_G_FF(v2,v6,v10,v14,m7,m0); W_G_FZ(v3,v7,v11,v15,m4);
    W_G_FZ(v0,v5,v10,v15,m1);   W_G_ZF(v1,v6,v11,v12,m5);   W_G_ZZ(v2,v7,v8,v13);        W_G_ZZ(v3,v4,v9,v14);
    W_G_FF(v0,v4,v8,v12,m3,m4); W_G_ZZ(v1,v5,v9,v13);       W_G_ZF(v2,v6,v10,v14,m2);    W_G_FZ(v3,v7,v11,v15,m7);
    W_G_FF(v0,v5,v10,v15,m6,m5);W_G_ZF(v1,v6,v11,v12,m0);   W_G_ZZ(v2,v7,v8,v13);        W_G_ZF(v3,v4,v9,v14,m1);
    W_G_ZF(v0,v4,v8,v12,m7);    W_G_ZZ(v1,v5,v9,v13);       W_G_ZF(v2,v6,v10,v14,m3);    W_G_ZZ(v3,v7,v11,v15);
    W_G_FF(v0,v5,v10,v15,m4,m0);W_G_ZF(v1,v6,v11,v12,m2);   W_G_FZ(v2,v7,v8,v13,m5);     W_G_FF(v3,v4,v9,v14,m1,m6);
    W_G_ZZ(v0,v4,v8,v12);       W_G_ZZ(v1,v5,v9,v13);       W_G_ZZ(v2,v6,v10,v14);       W_G_ZZ(v3,v7,v11,v15);
    W_G_FF(v0,v5,v10,v15,m7,m2);W_G_FF(v1,v6,v11,v12,m5,m3);W_G_FF(v2,v7,v8,v13,m0,m1);  W_G_FF(v3,v4,v9,v14,m6,m4);
    W_G_ZZ(v0,v4,v8,v12);       W_G_ZF(v1,v5,v9,v13,m5);    W_G_ZZ(v2,v6,v10,v14);       W_G_ZF(v3,v7,v11,v15,m1);
    W_G_ZF(v0,v5,v10,v15,m3);   W_G_FZ(v1,v6,v11,v12,m0);   W_G_FF(v2,v7,v8,v13,m2,m6);  W_G_FF(v3,v4,v9,v14,m4,m7);
    W_G_ZZ(v0,v4,v8,v12);       W_G_FF(v1,v5,v9,v13,m5,m0); W_G_FZ(v2,v6,v10,v14,m1);    W_G_ZF(v3,v7,v11,v15,m6);
    W_G_ZZ(v0,v5,v10,v15);      W_G_FZ(v1,v6,v11,v12,m2);   W_G_FF(v2,v7,v8,v13,m3,m4);  W_G_FZ(v3,v4,v9,v14,m7);

    out_h[0] = B3_XOR(v0, v8); out_h[1] = B3_XOR(v1, v9);
    out_h[2] = B3_XOR(v2, v10); out_h[3] = B3_XOR(v3, v11);
}

typedef struct {
    const __m512i *in_soa; __m512i *out_soa;
    uint32_t *A_bits, *B_bits, *C_bits;
    uint32_t num_groups, total_words;
} wit_ctx_t;

static void stage1_witness_worker(int tid, int nt, void *vctx) {
    wit_ctx_t *c = (wit_ctx_t *)vctx;
    uint32_t g0 = (c->num_groups * (uint32_t)tid) / (uint32_t)nt;
    uint32_t g1 = (c->num_groups * (uint32_t)(tid + 1)) / (uint32_t)nt;
    for (uint32_t g = g0; g < g1; g++) {
        uint32_t off = g * 280u * 16u;
        witness_16x_avx512(c->in_soa + (size_t)g * 16u, c->in_soa + (size_t)g * 16u + 8u,
                           c->A_bits + off, c->B_bits + off, c->C_bits + off, c->out_soa + (size_t)g * 4u);
    }
    if (tid == nt - 1) {
        uint32_t used = c->num_groups * 280u * 16u;
        if (used < c->total_words) {
            memset(c->A_bits + used, 0, (c->total_words - used) * 4u);
            memset(c->B_bits + used, 0, (c->total_words - used) * 4u);
            memset(c->C_bits + used, 0, (c->total_words - used) * 4u);
        }
    }
}

/* =========================================================================
 * STAGE 2: 16-Core 16-Way AVX-512 BLAKE3 Witness Commitment
 * ========================================================================= */
typedef struct {
    const uint32_t *A_bits, *B_bits, *C_bits;
    uint32_t total_words;
    uint8_t thread_roots[MAX_WORKERS][32];
} commit_ctx_t;

static void stage2_commit_worker(int tid, int nt, void *vctx) {
    commit_ctx_t *c = (commit_ctx_t *)vctx;
    static const uint32_t iv[8] = {B3_IV0,B3_IV1,B3_IV2,B3_IV3,B3_IV4,B3_IV5,B3_IV6,B3_IV7};
    __m512i cv[8]; b3_broadcast_key(iv, cv);
    uint32_t chunks = c->total_words / 256u;
    uint32_t s0 = (chunks * (uint32_t)tid) / (uint32_t)nt;
    uint32_t s1 = (chunks * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint32_t *polys[3] = { c->A_bits, c->B_bits, c->C_bits };
    int first = 1;
    for (int p = 0; p < 3; p++) {
        const uint32_t *src = polys[p];
        for (uint32_t ch = s0; ch < s1; ch++) {
            const uint32_t *ptr = src + (size_t)ch * 256u;
            __m512i m[16];
            for (int i = 0; i < 16; i++) m[i] = _mm512_loadu_si512((const void *)(ptr + i * 16));
            b3_compress_16x_full_out32(cv, m, 64, first ? B3_CHUNK_START : 0u, cv);
            first = 0;
        }
    }
    uint8_t acc[16][32], lo[16][16], hi[16][16];
    b3_soa4_to_aos16(cv[0], cv[1], cv[2], cv[3], lo);
    b3_soa4_to_aos16(cv[4], cv[5], cv[6], cv[7], hi);
    for (int i = 0; i < 16; i++) { memcpy(acc[i], lo[i], 16); memcpy(acc[i] + 16, hi[i], 16); }
    b3_hash_std((const uint8_t *)acc, sizeof(acc), c->thread_roots[tid], 32);
}

/* =========================================================================
 * STAGE 3A (R0, R1, R2): 4 x 8x8 Four-Russians Bilinear Matrix (3x smaller!)
 * ========================================================================= */
static inline void transpose_8x32_simd(const uint32_t in[8], uint8_t out[32]) {
    __m256i v = _mm256_loadu_si256((const __m256i *)in);
    const __m256i shuf = _mm256_setr_epi8(
        0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15,
        0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15);
    __m256i s = _mm256_shuffle_epi8(v, shuf);
    __m128i lo = _mm256_castsi256_si128(s), hi = _mm256_extracti128_si256(s, 1);
    __m256i p = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi32(lo, hi)), _mm_unpackhi_epi32(lo, hi), 1);
    for (int b = 7; b >= 0; b--) {
        uint32_t m = (uint32_t)_mm256_movemask_epi8(p);
        out[0 + b] = (uint8_t)m; out[8 + b] = (uint8_t)(m >> 8);
        out[16 + b] = (uint8_t)(m >> 16); out[24 + b] = (uint8_t)(m >> 24);
        p = _mm256_add_epi8(p, p);
    }
}

typedef struct {
    const uint32_t *A_bits, *B_bits, *C_bits;
    const gf128_t  *eq_T, *eq_whi;
    gf128_t         eq_q[4];
    uint32_t        wlo_cnt, whi_cnt;
    gf128_t         M8[MAX_WORKERS][8][8];
    gf128_t         V8[MAX_WORKERS][8];
} m8_ctx_t;

static void stage3a_m8_worker(int tid, int nt, void *vctx) {
    m8_ctx_t *c = (m8_ctx_t *)vctx;
    uint32_t h0 = (c->whi_cnt * (uint32_t)tid) / (uint32_t)nt;
    uint32_t h1 = (c->whi_cnt * (uint32_t)(tid + 1)) / (uint32_t)nt;
    uint32_t ng = c->wlo_cnt / 8u;

    __m128i gM[8][8], gV[8];
    memset(gM, 0, sizeof(gM)); memset(gV, 0, sizeof(gV));

    for (uint32_t whi = h0; whi < h1; whi++) {
        __m128i tM[4][8][8], tV[4][8];
        memset(tM, 0, sizeof(tM)); memset(tV, 0, sizeof(tV));

        const uint32_t *Ap = c->A_bits + (size_t)whi * c->wlo_cnt;
        const uint32_t *Bp = c->B_bits + (size_t)whi * c->wlo_cnt;
        const uint32_t *Cp = c->C_bits + (size_t)whi * c->wlo_cnt;

        for (uint32_t g = 0; g < ng; g++) {
            uint8_t at[32], bt[32], ct[32];
            transpose_8x32_simd(Ap + g * 8u, at);
            transpose_8x32_simd(Bp + g * 8u, bt);
            transpose_8x32_simd(Cp + g * 8u, ct);
            const __m128i *T = (const __m128i *)(c->eq_T + (size_t)g * 256u);

            for (int q = 0; q < 4; q++) {
                const uint8_t *aq = at + q * 8, *bq = bt + q * 8, *cq = ct + q * 8;
                int lim = (q == 3) ? 7 : 8;
                for (int v = 0; v < lim; v++) tV[q][v] = _mm_xor_si128(tV[q][v], T[cq[v]]);
                for (int u = 0; u < lim; u++) {
                    uint8_t au = aq[u];
                    __m128i *dst = tM[q][u];
                    for (int v = 0; v < lim; v++) dst[v] = _mm_xor_si128(dst[v], T[au & bq[v]]);
                }
            }
        }

        /* Combine q=0..3 with eq_whi[whi] * eq_q[q] using 512-bit VPCLMULQDQ! */
        for (int q = 0; q < 4; q++) {
            __m512i w = gf128_bcast_x4(gf128_mul(c->eq_whi[whi], c->eq_q[q]));
            for (int u = 0; u < 8; u++) {
                __m512i lo = _mm512_loadu_si512((const void *)&tM[q][u][0]);
                __m512i hi = _mm512_loadu_si512((const void *)&tM[q][u][4]);
                _mm512_storeu_si512((void *)&gM[u][0], _mm512_xor_si512(_mm512_loadu_si512((const void *)&gM[u][0]), gf128_mul_x4(w, lo)));
                _mm512_storeu_si512((void *)&gM[u][4], _mm512_xor_si512(_mm512_loadu_si512((const void *)&gM[u][4]), gf128_mul_x4(w, hi)));
            }
            __m512i vlo = _mm512_loadu_si512((const void *)&tV[q][0]);
            __m512i vhi = _mm512_loadu_si512((const void *)&tV[q][4]);
            _mm512_storeu_si512((void *)&gV[0], _mm512_xor_si512(_mm512_loadu_si512((const void *)&gV[0]), gf128_mul_x4(w, vlo)));
            _mm512_storeu_si512((void *)&gV[4], _mm512_xor_si512(_mm512_loadu_si512((const void *)&gV[4]), gf128_mul_x4(w, vhi)));
        }
    }
    memcpy(c->M8[tid], gM, sizeof(gM));
    memcpy(c->V8[tid], gV, sizeof(gV));
}

/* =========================================================================
 * STAGE 3B (R3), 3C (R4), 3D (R5): Zero-DRAM-Write On-The-Fly VPCLMULQDQ!
 * ========================================================================= */
typedef struct {
    const uint32_t *A_bits, *B_bits, *C_bits;
    const __m128i  *lut;
    const gf128_t  *eq_lo, *eq_hi;
    gf128_t         eq_p[2]; /* R3 only */
    uint32_t        lo_cnt, hi_cnt;
    gf128_t         f0[MAX_WORKERS], fi[MAX_WORKERS];
} stream_r_ctx_t;

static inline __m128i l16(uint32_t x, const __m128i *lut) {
    return _mm_xor_si128(lut[x & 255u], lut[256u + ((x >> 8) & 255u)]);
}
static inline __m128i l32(uint32_t x, const __m128i *lut) {
    return _mm_xor_si128(
        _mm_xor_si128(lut[x & 255u], lut[256u + ((x >> 8) & 255u)]),
        _mm_xor_si128(lut[512u + ((x >> 16) & 255u)], lut[768u + (x >> 24)])
    );
}
static inline __m128i l64(uint32_t lo, uint32_t hi, const __m128i *lut) {
    return _mm_xor_si128(l32(lo, lut), l32(hi, lut + 1024u));
}

/* R3: 2 pairs per word, 4 KB L1 LUT, ZERO DRAM writes! */
static void stage3b_r3_worker(int tid, int nt, void *vctx) {
    stream_r_ctx_t *c = (stream_r_ctx_t *)vctx;
    uint32_t h0 = (c->hi_cnt * (uint32_t)tid) / (uint32_t)nt;
    uint32_t h1 = (c->hi_cnt * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const __m128i *L = c->lut;
    __m512i a0_p0 = _mm512_setzero_si512(), ai_p0 = _mm512_setzero_si512();
    __m512i a0_p1 = _mm512_setzero_si512(), ai_p1 = _mm512_setzero_si512();

    for (uint32_t hi = h0; hi < h1; hi++) {
        __m512i s00 = _mm512_setzero_si512(), si0 = _mm512_setzero_si512();
        __m512i s01 = _mm512_setzero_si512(), si1 = _mm512_setzero_si512();
        uint32_t base = hi * c->lo_cnt;
        for (uint32_t lo = 0; lo < c->lo_cnt; lo += 4u) {
            uint32_t w = base + lo;
            uint32_t aw0 = c->A_bits[w], aw1 = c->A_bits[w+1], aw2 = c->A_bits[w+2], aw3 = c->A_bits[w+3];
            uint32_t bw0 = c->B_bits[w], bw1 = c->B_bits[w+1], bw2 = c->B_bits[w+2], bw3 = c->B_bits[w+3];
            uint32_t cw0 = c->C_bits[w], cw1 = c->C_bits[w+1], cw2 = c->C_bits[w+2], cw3 = c->C_bits[w+3];
            __m512i elo = _mm512_loadu_si512((const void *)&c->eq_lo[lo]);

            /* Pair 0 (bytes 0, 1) */
            __m512i va0 = pack4_128(L[aw0&255], L[aw1&255], L[aw2&255], L[aw3&255]);
            __m512i va1 = pack4_128(L[(aw0>>8)&255], L[(aw1>>8)&255], L[(aw2>>8)&255], L[(aw3>>8)&255]);
            __m512i vb0 = pack4_128(L[bw0&255], L[bw1&255], L[bw2&255], L[bw3&255]);
            __m512i vb1 = pack4_128(L[(bw0>>8)&255], L[(bw1>>8)&255], L[(bw2>>8)&255], L[(bw3>>8)&255]);
            __m512i vc0 = pack4_128(L[cw0&255], L[cw1&255], L[cw2&255], L[cw3&255]);
            s00 = _mm512_xor_si512(s00, gf128_mul_x4(elo, _mm512_xor_si512(gf128_mul_x4(va0, vb0), vc0)));
            si0 = _mm512_xor_si512(si0, gf128_mul_x4(elo, gf128_mul_x4(_mm512_xor_si512(va0, va1), _mm512_xor_si512(vb0, vb1))));

            /* Pair 1 (bytes 2, 3) */
            va0 = pack4_128(L[(aw0>>16)&255], L[(aw1>>16)&255], L[(aw2>>16)&255], L[(aw3>>16)&255]);
            va1 = pack4_128(L[aw0>>24],       L[aw1>>24],       L[aw2>>24],       L[aw3>>24]);
            vb0 = pack4_128(L[(bw0>>16)&255], L[(bw1>>16)&255], L[(bw2>>16)&255], L[(bw3>>16)&255]);
            vb1 = pack4_128(L[bw0>>24],       L[bw1>>24],       L[bw2>>24],       L[bw3>>24]);
            vc0 = pack4_128(L[(cw0>>16)&255], L[(cw1>>16)&255], L[(cw2>>16)&255], L[(cw3>>16)&255]);
            s01 = _mm512_xor_si512(s01, gf128_mul_x4(elo, _mm512_xor_si512(gf128_mul_x4(va0, vb0), vc0)));
            si1 = _mm512_xor_si512(si1, gf128_mul_x4(elo, gf128_mul_x4(_mm512_xor_si512(va0, va1), _mm512_xor_si512(vb0, vb1))));
        }
        __m512i ehi = gf128_bcast_x4(c->eq_hi[hi]);
        a0_p0 = _mm512_xor_si512(a0_p0, gf128_mul_x4(ehi, s00));
        ai_p0 = _mm512_xor_si512(ai_p0, gf128_mul_x4(ehi, si0));
        a0_p1 = _mm512_xor_si512(a0_p1, gf128_mul_x4(ehi, s01));
        ai_p1 = _mm512_xor_si512(ai_p1, gf128_mul_x4(ehi, si1));
    }
    c->f0[tid] = gf128_add(gf128_mul(c->eq_p[0], gf128_hsum_x4(a0_p0)), gf128_mul(c->eq_p[1], gf128_hsum_x4(a0_p1)));
    c->fi[tid] = gf128_add(gf128_mul(c->eq_p[0], gf128_hsum_x4(ai_p0)), gf128_mul(c->eq_p[1], gf128_hsum_x4(ai_p1)));
}

/* R4: 1 pair per word, 8 KB L1 LUT, ZERO DRAM writes! */
static void stage3c_r4_worker(int tid, int nt, void *vctx) {
    stream_r_ctx_t *c = (stream_r_ctx_t *)vctx;
    uint32_t h0 = (c->hi_cnt * (uint32_t)tid) / (uint32_t)nt;
    uint32_t h1 = (c->hi_cnt * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const __m128i *L = c->lut;
    __m512i acc0 = _mm512_setzero_si512(), acci = _mm512_setzero_si512();

    for (uint32_t hi = h0; hi < h1; hi++) {
        __m512i s0 = _mm512_setzero_si512(), si = _mm512_setzero_si512();
        uint32_t base = hi * c->lo_cnt;
        for (uint32_t lo = 0; lo < c->lo_cnt; lo += 4u) {
            uint32_t w = base + lo;
            uint32_t aw0 = c->A_bits[w], aw1 = c->A_bits[w+1], aw2 = c->A_bits[w+2], aw3 = c->A_bits[w+3];
            uint32_t bw0 = c->B_bits[w], bw1 = c->B_bits[w+1], bw2 = c->B_bits[w+2], bw3 = c->B_bits[w+3];
            uint32_t cw0 = c->C_bits[w], cw1 = c->C_bits[w+1], cw2 = c->C_bits[w+2], cw3 = c->C_bits[w+3];
            __m512i va0 = pack4_128(l16(aw0, L),     l16(aw1, L),     l16(aw2, L),     l16(aw3, L));
            __m512i va1 = pack4_128(l16(aw0>>16, L), l16(aw1>>16, L), l16(aw2>>16, L), l16(aw3>>16, L));
            __m512i vb0 = pack4_128(l16(bw0, L),     l16(bw1, L),     l16(bw2, L),     l16(bw3, L));
            __m512i vb1 = pack4_128(l16(bw0>>16, L), l16(bw1>>16, L), l16(bw2>>16, L), l16(bw3>>16, L));
            __m512i vc0 = pack4_128(l16(cw0, L),     l16(cw1, L),     l16(cw2, L),     l16(cw3, L));
            __m512i elo = _mm512_loadu_si512((const void *)&c->eq_lo[lo]);
            s0 = _mm512_xor_si512(s0, gf128_mul_x4(elo, _mm512_xor_si512(gf128_mul_x4(va0, vb0), vc0)));
            si = _mm512_xor_si512(si, gf128_mul_x4(elo, gf128_mul_x4(_mm512_xor_si512(va0, va1), _mm512_xor_si512(vb0, vb1))));
        }
        __m512i ehi = gf128_bcast_x4(c->eq_hi[hi]);
        acc0 = _mm512_xor_si512(acc0, gf128_mul_x4(ehi, s0));
        acci = _mm512_xor_si512(acci, gf128_mul_x4(ehi, si));
    }
    c->f0[tid] = gf128_hsum_x4(acc0);
    c->fi[tid] = gf128_hsum_x4(acci);
}

/* R5: 1 pair per 2 words, 16 KB L1 LUT, ZERO DRAM writes! */
static void stage3d_r5_worker(int tid, int nt, void *vctx) {
    stream_r_ctx_t *c = (stream_r_ctx_t *)vctx;
    uint32_t h0 = (c->hi_cnt * (uint32_t)tid) / (uint32_t)nt;
    uint32_t h1 = (c->hi_cnt * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const __m128i *L = c->lut;
    __m512i acc0 = _mm512_setzero_si512(), acci = _mm512_setzero_si512();

    for (uint32_t hi = h0; hi < h1; hi++) {
        __m512i s0 = _mm512_setzero_si512(), si = _mm512_setzero_si512();
        uint32_t base = hi * c->lo_cnt;
        for (uint32_t lo = 0; lo < c->lo_cnt; lo += 4u) {
            uint32_t w = (base + lo) * 2u;
            __m512i va0 = pack4_128(l32(c->A_bits[w+0], L), l32(c->A_bits[w+2], L), l32(c->A_bits[w+4], L), l32(c->A_bits[w+6], L));
            __m512i va1 = pack4_128(l32(c->A_bits[w+1], L), l32(c->A_bits[w+3], L), l32(c->A_bits[w+5], L), l32(c->A_bits[w+7], L));
            __m512i vb0 = pack4_128(l32(c->B_bits[w+0], L), l32(c->B_bits[w+2], L), l32(c->B_bits[w+4], L), l32(c->B_bits[w+6], L));
            __m512i vb1 = pack4_128(l32(c->B_bits[w+1], L), l32(c->B_bits[w+3], L), l32(c->B_bits[w+5], L), l32(c->B_bits[w+7], L));
            __m512i vc0 = pack4_128(l32(c->C_bits[w+0], L), l32(c->C_bits[w+2], L), l32(c->C_bits[w+4], L), l32(c->C_bits[w+6], L));
            __m512i elo = _mm512_loadu_si512((const void *)&c->eq_lo[lo]);
            s0 = _mm512_xor_si512(s0, gf128_mul_x4(elo, _mm512_xor_si512(gf128_mul_x4(va0, vb0), vc0)));
            si = _mm512_xor_si512(si, gf128_mul_x4(elo, gf128_mul_x4(_mm512_xor_si512(va0, va1), _mm512_xor_si512(vb0, vb1))));
        }
        __m512i ehi = gf128_bcast_x4(c->eq_hi[hi]);
        acc0 = _mm512_xor_si512(acc0, gf128_mul_x4(ehi, s0));
        acci = _mm512_xor_si512(acci, gf128_mul_x4(ehi, si));
    }
    c->f0[tid] = gf128_hsum_x4(acc0);
    c->fi[tid] = gf128_hsum_x4(acci);
}

/* =========================================================================
 * STAGE 4A: Fused Materialize(R5->R6) + Eval(R6) into L3-Resident 24 MB!
 * Uses 8x256 = 32 KB L1-resident LUT (ZERO multiply for materialization!)
 * ========================================================================= */
typedef struct {
    const uint32_t *A_bits, *B_bits, *C_bits;
    const __m128i  *lut64; /* 8 x 256 = 32 KB (fits in 48 KB L1D!) */
    const gf128_t  *eq_lo, *eq_hi;
    uint32_t        lo_cnt, hi_cnt;
    gf128_t        *A_out, *B_out, *C_out;
    gf128_t         f0[MAX_WORKERS], fi[MAX_WORKERS];
} mat_r6_ctx_t;

static void stage4a_mat_r6_worker(int tid, int nt, void *vctx) {
    mat_r6_ctx_t *c = (mat_r6_ctx_t *)vctx;
    uint32_t h0 = (c->hi_cnt * (uint32_t)tid) / (uint32_t)nt;
    uint32_t h1 = (c->hi_cnt * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const __m128i *L = c->lut64;
    __m512i acc0 = _mm512_setzero_si512(), acci = _mm512_setzero_si512();

    for (uint32_t hi = h0; hi < h1; hi++) {
        __m512i s0 = _mm512_setzero_si512(), si = _mm512_setzero_si512();
        uint32_t base = hi * c->lo_cnt;
        for (uint32_t lo = 0; lo < c->lo_cnt; lo += 4u) {
            uint32_t oi = (base + lo) * 2u; /* 8 output GF128 elements = 4 pairs */
            uint32_t wi = oi * 2u;          /* 16 uint32 input words */

            __m128i a0_0 = l64(c->A_bits[wi+0],  c->A_bits[wi+1],  L), a1_0 = l64(c->A_bits[wi+2],  c->A_bits[wi+3],  L);
            __m128i a0_1 = l64(c->A_bits[wi+4],  c->A_bits[wi+5],  L), a1_1 = l64(c->A_bits[wi+6],  c->A_bits[wi+7],  L);
            __m128i a0_2 = l64(c->A_bits[wi+8],  c->A_bits[wi+9],  L), a1_2 = l64(c->A_bits[wi+10], c->A_bits[wi+11], L);
            __m128i a0_3 = l64(c->A_bits[wi+12], c->A_bits[wi+13], L), a1_3 = l64(c->A_bits[wi+14], c->A_bits[wi+15], L);

            __m128i b0_0 = l64(c->B_bits[wi+0],  c->B_bits[wi+1],  L), b1_0 = l64(c->B_bits[wi+2],  c->B_bits[wi+3],  L);
            __m128i b0_1 = l64(c->B_bits[wi+4],  c->B_bits[wi+5],  L), b1_1 = l64(c->B_bits[wi+6],  c->B_bits[wi+7],  L);
            __m128i b0_2 = l64(c->B_bits[wi+8],  c->B_bits[wi+9],  L), b1_2 = l64(c->B_bits[wi+10], c->B_bits[wi+11], L);
            __m128i b0_3 = l64(c->B_bits[wi+12], c->B_bits[wi+13], L), b1_3 = l64(c->B_bits[wi+14], c->B_bits[wi+15], L);

            __m128i c0_0 = l64(c->C_bits[wi+0],  c->C_bits[wi+1],  L), c1_0 = l64(c->C_bits[wi+2],  c->C_bits[wi+3],  L);
            __m128i c0_1 = l64(c->C_bits[wi+4],  c->C_bits[wi+5],  L), c1_1 = l64(c->C_bits[wi+6],  c->C_bits[wi+7],  L);
            __m128i c0_2 = l64(c->C_bits[wi+8],  c->C_bits[wi+9],  L), c1_2 = l64(c->C_bits[wi+10], c->C_bits[wi+11], L);
            __m128i c0_3 = l64(c->C_bits[wi+12], c->C_bits[wi+13], L), c1_3 = l64(c->C_bits[wi+14], c->C_bits[wi+15], L);

            _mm512_storeu_si512((void *)&c->A_out[oi+0], pack4_128(a0_0, a1_0, a0_1, a1_1));
            _mm512_storeu_si512((void *)&c->A_out[oi+4], pack4_128(a0_2, a1_2, a0_3, a1_3));
            _mm512_storeu_si512((void *)&c->B_out[oi+0], pack4_128(b0_0, b1_0, b0_1, b1_1));
            _mm512_storeu_si512((void *)&c->B_out[oi+4], pack4_128(b0_2, b1_2, b0_3, b1_3));
            _mm512_storeu_si512((void *)&c->C_out[oi+0], pack4_128(c0_0, c1_0, c0_1, c1_1));
            _mm512_storeu_si512((void *)&c->C_out[oi+4], pack4_128(c0_2, c1_2, c0_3, c1_3));

            __m512i va0 = pack4_128(a0_0, a0_1, a0_2, a0_3), va1 = pack4_128(a1_0, a1_1, a1_2, a1_3);
            __m512i vb0 = pack4_128(b0_0, b0_1, b0_2, b0_3), vb1 = pack4_128(b1_0, b1_1, b1_2, b1_3);
            __m512i vc0 = pack4_128(c0_0, c0_1, c0_2, c0_3);
            __m512i elo = _mm512_loadu_si512((const void *)&c->eq_lo[lo]);
            s0 = _mm512_xor_si512(s0, gf128_mul_x4(elo, _mm512_xor_si512(gf128_mul_x4(va0, vb0), vc0)));
            si = _mm512_xor_si512(si, gf128_mul_x4(elo, gf128_mul_x4(_mm512_xor_si512(va0, va1), _mm512_xor_si512(vb0, vb1))));
        }
        __m512i ehi = gf128_bcast_x4(c->eq_hi[hi]);
        acc0 = _mm512_xor_si512(acc0, gf128_mul_x4(ehi, s0));
        acci = _mm512_xor_si512(acci, gf128_mul_x4(ehi, si));
    }
    c->f0[tid] = gf128_hsum_x4(acc0);
    c->fi[tid] = gf128_hsum_x4(acci);
}

/* =========================================================================
 * STAGE 4B: L3-Resident 16-Core AVX-512 VPCLMULQDQ Fused Fold+Eval (R7..R24)
 * ========================================================================= */
typedef struct {
    const gf128_t *A_in, *B_in, *C_in;
    gf128_t *A_out, *B_out, *C_out;
    const gf128_t *eq_lo, *eq_hi;
    uint32_t lo_cnt, hi_cnt;
    gf128_t ch_prev;
    gf128_t f0[MAX_WORKERS], fi[MAX_WORKERS];
} fused_full_ctx_t;

static void stage4b_fused_worker(int tid, int nt, void *vctx) {
    fused_full_ctx_t *c = (fused_full_ctx_t *)vctx;
    uint32_t h0 = (c->hi_cnt * (uint32_t)tid) / (uint32_t)nt;
    uint32_t h1 = (c->hi_cnt * (uint32_t)(tid + 1)) / (uint32_t)nt;
    __m512i vch = gf128_bcast_x4(c->ch_prev);
    __m512i acc0 = _mm512_setzero_si512(), acci = _mm512_setzero_si512();

    for (uint32_t hi = h0; hi < h1; hi++) {
        __m512i s0 = _mm512_setzero_si512(), si = _mm512_setzero_si512();
        uint32_t base = hi * c->lo_cnt;
        for (uint32_t lo = 0; lo < c->lo_cnt; lo += 4u) {
            uint32_t idx = base + lo, oi = idx * 2u, ii = idx * 4u;
            __m512i ev0, od0, ev1, od1, a0, a1, b0, b1, c0, c1;

            deinterleave_x4(_mm512_loadu_si512((const void *)&c->A_in[ii+0]), _mm512_loadu_si512((const void *)&c->A_in[ii+4]), &ev0, &od0);
            deinterleave_x4(_mm512_loadu_si512((const void *)&c->A_in[ii+8]), _mm512_loadu_si512((const void *)&c->A_in[ii+12]), &ev1, &od1);
            __m512i fa0 = _mm512_xor_si512(ev0, gf128_mul_x4(vch, _mm512_xor_si512(ev0, od0)));
            __m512i fa1 = _mm512_xor_si512(ev1, gf128_mul_x4(vch, _mm512_xor_si512(ev1, od1)));
            _mm512_storeu_si512((void *)&c->A_out[oi+0], fa0); _mm512_storeu_si512((void *)&c->A_out[oi+4], fa1);
            deinterleave_x4(fa0, fa1, &a0, &a1);

            deinterleave_x4(_mm512_loadu_si512((const void *)&c->B_in[ii+0]), _mm512_loadu_si512((const void *)&c->B_in[ii+4]), &ev0, &od0);
            deinterleave_x4(_mm512_loadu_si512((const void *)&c->B_in[ii+8]), _mm512_loadu_si512((const void *)&c->B_in[ii+12]), &ev1, &od1);
            __m512i fb0 = _mm512_xor_si512(ev0, gf128_mul_x4(vch, _mm512_xor_si512(ev0, od0)));
            __m512i fb1 = _mm512_xor_si512(ev1, gf128_mul_x4(vch, _mm512_xor_si512(ev1, od1)));
            _mm512_storeu_si512((void *)&c->B_out[oi+0], fb0); _mm512_storeu_si512((void *)&c->B_out[oi+4], fb1);
            deinterleave_x4(fb0, fb1, &b0, &b1);

            deinterleave_x4(_mm512_loadu_si512((const void *)&c->C_in[ii+0]), _mm512_loadu_si512((const void *)&c->C_in[ii+4]), &ev0, &od0);
            deinterleave_x4(_mm512_loadu_si512((const void *)&c->C_in[ii+8]), _mm512_loadu_si512((const void *)&c->C_in[ii+12]), &ev1, &od1);
            __m512i fc0 = _mm512_xor_si512(ev0, gf128_mul_x4(vch, _mm512_xor_si512(ev0, od0)));
            __m512i fc1 = _mm512_xor_si512(ev1, gf128_mul_x4(vch, _mm512_xor_si512(ev1, od1)));
            _mm512_storeu_si512((void *)&c->C_out[oi+0], fc0); _mm512_storeu_si512((void *)&c->C_out[oi+4], fc1);
            deinterleave_x4(fc0, fc1, &c0, &c1); (void)c1;

            __m512i elo = _mm512_loadu_si512((const void *)&c->eq_lo[lo]);
            s0 = _mm512_xor_si512(s0, gf128_mul_x4(elo, _mm512_xor_si512(gf128_mul_x4(a0, b0), c0)));
            si = _mm512_xor_si512(si, gf128_mul_x4(elo, gf128_mul_x4(_mm512_xor_si512(a0, a1), _mm512_xor_si512(b0, b1))));
        }
        __m512i ehi = gf128_bcast_x4(c->eq_hi[hi]);
        acc0 = _mm512_xor_si512(acc0, gf128_mul_x4(ehi, s0));
        acci = _mm512_xor_si512(acci, gf128_mul_x4(ehi, si));
    }
    c->f0[tid] = gf128_hsum_x4(acc0);
    c->fi[tid] = gf128_hsum_x4(acci);
}

/* =========================================================================
 * Proof, Verifier, & Main Driver
 * ========================================================================= */
#define MAX_LOG_N 28
typedef struct {
    int log_n; uint8_t commit_root[32];
    gf128_t f0[MAX_LOG_N], fi[MAX_LOG_N], eval_A, eval_B, eval_C;
} proof_t;

static void build_byte_lut(const gf128_t basis[8], gf128_t out[256]) {
    out[0] = gf128_zero();
    for (int b = 0; b < 8; b++) {
        int step = 1 << b;
        for (int i = 0; i < step; i++) out[i + step] = gf128_add(out[i], basis[b]);
    }
}

static int verify_proof(const proof_t *pf, gf128_t out_ch[MAX_LOG_N]) {
    fs_t fs; fs_init(&fs, "SOL-BINIUS-BLAKE3-CPU-v2");
    fs_absorb(&fs, pf->commit_root, 32);
    gf128_t r[MAX_LOG_N];
    for (int i = 0; i < pf->log_n; i++) r[i] = fs_squeeze(&fs, (uint32_t)i);

    gf128_t claim = gf128_zero();
    for (int j = 0; j < pf->log_n; j++) {
        gf128_t f0 = pf->f0[j], fi = pf->fi[j];
        gf128_t f1 = gf128_mul(gf128_inv(r[j]), gf128_add(claim, gf128_mul(gf128_add(gf128_one(), r[j]), f0)));
        gf128_t msg[2] = { f0, fi }; fs_absorb(&fs, msg, sizeof(msg));
        gf128_t ch = fs_squeeze(&fs, 0x1000u + (uint32_t)j);
        out_ch[j] = ch;
        gf128_t c1 = gf128_add(gf128_add(f0, f1), fi);
        claim = gf128_add(f0, gf128_add(gf128_mul(c1, ch), gf128_mul(fi, gf128_mul(ch, ch))));
    }
    return gf128_eq(gf128_add(gf128_mul(pf->eval_A, pf->eval_B), pf->eval_C), claim);
}

static gf128_t cpu_eval_packed_mle(const uint32_t *bits, int log_n, const gf128_t *ch) {
    gf128_t basis32[32]; gf128_build_eq_table_lsb(ch, 5, basis32);
    gf128_t lut[4][256];
    for (int q = 0; q < 4; q++) build_byte_lut(basis32 + 8 * q, lut[q]);
    int wvars = log_n - 5, wlo_b = (wvars > 10) ? 10 : wvars, whi_b = wvars - wlo_b;
    gf128_t eq_wlo[1024], eq_whi[2048];
    gf128_build_eq_table_lsb(ch + 5, wlo_b, eq_wlo);
    if (whi_b > 0) gf128_build_eq_table_lsb(ch + 5 + wlo_b, whi_b, eq_whi);
    else eq_whi[0] = gf128_one();
    uint32_t tw = 1u << wvars, wm = (1u << wlo_b) - 1u;
    gf128_t acc = gf128_zero();
    for (uint32_t w = 0; w < tw; w++) {
        uint32_t x = bits[w];
        if (!x) continue;
        gf128_t v = gf128_add(gf128_add(lut[0][x & 255u], lut[1][(x >> 8) & 255u]),
                              gf128_add(lut[2][(x >> 16) & 255u], lut[3][x >> 24]));
        acc = gf128_add(acc, gf128_mul(v, gf128_mul(eq_wlo[w & wm], eq_whi[w >> wlo_b])));
    }
    return acc;
}

int main(int argc, char **argv) {
    int log_n = 25, nt = 16;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "--logn") == 0) log_n = atoi(argv[i + 1]);
        if (strcmp(argv[i], "--threads") == 0) nt = atoi(argv[i + 1]);
    }
    assert(log_n >= 18 && log_n <= 26);

    uint32_t total_words = 1u << (log_n - 5);
    uint32_t num_groups  = (total_words / 280u) / 16u;
    uint32_t num_comps   = num_groups * 16u;

    printf("====================================================================================================\n");
    printf("Zen 5 AVX-512 VPCLMULQDQ BLAKE3 Prover v2 (Zero-48MB-DRAM L3-Resident + 8x8 Four-Russians, %dT)\n", nt);
    printf("  Domain 2^%d = %u GF(2) adder gates | %u real 32B BLAKE3 compressions (%.2f%% packing)\n",
           log_n, 1u << log_n, num_comps, 100.0 * (double)(num_comps * 280u) / (double)total_words);
    printf("====================================================================================================\n");

    __m512i  *in_soa  = (__m512i *)aligned_alloc(64, (size_t)num_groups * 16u * 64u);
    __m512i  *out_soa = (__m512i *)aligned_alloc(64, (size_t)num_groups * 4u * 64u);
    uint32_t *A_bits  = (uint32_t *)aligned_alloc(64, (size_t)total_words * 4u);
    uint32_t *B_bits  = (uint32_t *)aligned_alloc(64, (size_t)total_words * 4u);
    uint32_t *C_bits  = (uint32_t *)aligned_alloc(64, (size_t)total_words * 4u);
    /* Materialize at R6 -> ONLY total_words/2 elements = 24 MB TOTAL (fits 100% in 64 MB L3!) */
    gf128_t  *A0      = (gf128_t *)aligned_alloc(64, (size_t)(total_words / 2u) * 16u);
    gf128_t  *B0      = (gf128_t *)aligned_alloc(64, (size_t)(total_words / 2u) * 16u);
    gf128_t  *C0      = (gf128_t *)aligned_alloc(64, (size_t)(total_words / 2u) * 16u);
    gf128_t  *A1      = (gf128_t *)aligned_alloc(64, (size_t)(total_words / 4u) * 16u);
    gf128_t  *B1      = (gf128_t *)aligned_alloc(64, (size_t)(total_words / 4u) * 16u);
    gf128_t  *C1      = (gf128_t *)aligned_alloc(64, (size_t)(total_words / 4u) * 16u);
    gf128_t  *eq_T    = (gf128_t *)aligned_alloc(64, 128u * 256u * 16u);

    uint64_t rng = 0x13579BDF2468ACE0ULL;
    uint32_t *in_u32 = (uint32_t *)in_soa;
    for (size_t i = 0; i < (size_t)num_groups * 16u * 16u; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        in_u32[i] = (uint32_t)(rng >> 32);
    }

    pool_init(nt);
    const int RUNS = 12;
    double best_tot = 1e9, bw=0, bc=0, bm8=0, br3=0, br4=0, br5=0, br6=0, b4b=0;

    for (int run = -1; run < RUNS; run++) {
        proof_t pf; memset(&pf, 0, sizeof(pf)); pf.log_n = log_n;
        double t_all = now_sec();

        /* STAGE 1: Witness */
        double t0 = now_sec();
        wit_ctx_t wctx = { in_soa, out_soa, A_bits, B_bits, C_bits, num_groups, total_words };
        pool_run(nt, stage1_witness_worker, &wctx);
        if (run == -1) C_bits[123456u] ^= 1u;
        double d_w = (now_sec() - t0) * 1e3;

        /* STAGE 2: Commit */
        t0 = now_sec();
        commit_ctx_t cctx = { A_bits, B_bits, C_bits, total_words, {{0}} };
        pool_run(nt, stage2_commit_worker, &cctx);
        b3_hash_std((const uint8_t *)cctx.thread_roots, (size_t)nt * 32u, pf.commit_root, 32);
        double d_c = (now_sec() - t0) * 1e3;

        fs_t fs; fs_init(&fs, "SOL-BINIUS-BLAKE3-CPU-v2");
        fs_absorb(&fs, pf.commit_root, 32);
        gf128_t r[MAX_LOG_N], ch[MAX_LOG_N];
        for (int i = 0; i < log_n; i++) r[i] = fs_squeeze(&fs, (uint32_t)i);

        /* Shared word-level eq tables for R0..R4 */
        int wvars = log_n - 5, wlo_b = (wvars > 10) ? 10 : wvars, whi_b = wvars - wlo_b;
        uint32_t wlo_cnt = 1u << wlo_b, whi_cnt = 1u << whi_b;
        gf128_t eq_wlo[1024], eq_whi[2048];
        gf128_build_eq_table_lsb(r + 5, wlo_b, eq_wlo);
        if (whi_b > 0) gf128_build_eq_table_lsb(r + 5 + wlo_b, whi_b, eq_whi);
        else eq_whi[0] = gf128_one();

        /* STAGE 3A: 4 x 8x8 Bilinear M8 -> Solves R0, R1, R2! */
        t0 = now_sec();
        for (uint32_t g = 0; g < wlo_cnt / 8u; g++) build_byte_lut(eq_wlo + g * 8u, eq_T + g * 256u);
        static m8_ctx_t m8ctx;
        m8ctx.A_bits = A_bits; m8ctx.B_bits = B_bits; m8ctx.C_bits = C_bits;
        m8ctx.eq_T = eq_T; m8ctx.eq_whi = eq_whi; m8ctx.wlo_cnt = wlo_cnt; m8ctx.whi_cnt = whi_cnt;
        gf128_build_eq_table_lsb(r + 3, 2, m8ctx.eq_q);
        pool_run(nt, stage3a_m8_worker, &m8ctx);

        gf128_t Mcur[8][8], Vcur[8];
        memset(Mcur, 0, sizeof(Mcur)); memset(Vcur, 0, sizeof(Vcur));
        for (int t = 0; t < nt; t++) {
            for (int u = 0; u < 8; u++) {
                for (int v = 0; v < 8; v++) Mcur[u][v] = gf128_add(Mcur[u][v], m8ctx.M8[t][u][v]);
                Vcur[u] = gf128_add(Vcur[u], m8ctx.V8[t][u]);
            }
        }
        for (int j = 0; j < 3; j++) {
            int sz = 8 >> j, h = sz >> 1;
            gf128_t eq_y[4];
            if (2 - j > 0) gf128_build_eq_table_lsb(r + j + 1, 2 - j, eq_y);
            else eq_y[0] = gf128_one();
            gf128_t f0 = gf128_zero(), fi = gf128_zero();
            for (int p = 0; p < h; p++) {
                gf128_t t0v = gf128_add(Mcur[2*p][2*p], Vcur[2*p]);
                gf128_t tiv = gf128_add(gf128_add(Mcur[2*p][2*p], Mcur[2*p][2*p+1]),
                                        gf128_add(Mcur[2*p+1][2*p], Mcur[2*p+1][2*p+1]));
                f0 = gf128_add(f0, gf128_mul(eq_y[p], t0v));
                fi = gf128_add(fi, gf128_mul(eq_y[p], tiv));
            }
            pf.f0[j] = f0; pf.fi[j] = fi;
            gf128_t msg[2] = { f0, fi }; fs_absorb(&fs, msg, sizeof(msg));
            ch[j] = fs_squeeze(&fs, 0x1000u + (uint32_t)j);
            if (j < 2) {
                gf128_t c1 = ch[j], c0 = gf128_add(gf128_one(), c1), T[4][8];
                for (int p = 0; p < h; p++) {
                    for (int v = 0; v < sz; v++) T[p][v] = gf128_add(gf128_mul(c0, Mcur[2*p][v]), gf128_mul(c1, Mcur[2*p+1][v]));
                    Vcur[p] = gf128_add(gf128_mul(c0, Vcur[2*p]), gf128_mul(c1, Vcur[2*p+1]));
                }
                for (int p = 0; p < h; p++)
                    for (int q = 0; q < h; q++) Mcur[p][q] = gf128_add(gf128_mul(c0, T[p][2*q]), gf128_mul(c1, T[p][2*q+1]));
            }
        }
        double d_m8 = (now_sec() - t0) * 1e3;

        /* STAGE 3B: On-the-fly VPCLMULQDQ R3 (4 KB L1 LUT, 0 DRAM writes) */
        t0 = now_sec();
        {
            gf128_t basis[8], lut8[256];
            gf128_build_eq_table_lsb(ch, 3, basis);
            build_byte_lut(basis, lut8);
            stream_r_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
            ctx.A_bits = A_bits; ctx.B_bits = B_bits; ctx.C_bits = C_bits;
            ctx.lut = (const __m128i *)lut8; ctx.eq_lo = eq_wlo; ctx.eq_hi = eq_whi;
            ctx.eq_p[0] = gf128_add(gf128_one(), r[4]); ctx.eq_p[1] = r[4];
            ctx.lo_cnt = wlo_cnt; ctx.hi_cnt = whi_cnt;
            pool_run(nt, stage3b_r3_worker, &ctx);
            gf128_t f0 = gf128_zero(), fi = gf128_zero();
            for (int t = 0; t < nt; t++) { f0 = gf128_add(f0, ctx.f0[t]); fi = gf128_add(fi, ctx.fi[t]); }
            pf.f0[3] = f0; pf.fi[3] = fi;
            gf128_t msg[2] = { f0, fi }; fs_absorb(&fs, msg, sizeof(msg));
            ch[3] = fs_squeeze(&fs, 0x1003u);
        }
        double d_r3 = (now_sec() - t0) * 1e3;

        /* STAGE 3C: On-the-fly VPCLMULQDQ R4 (8 KB L1 LUT, 0 DRAM writes) */
        t0 = now_sec();
        {
            gf128_t basis[16], lut16[512];
            gf128_build_eq_table_lsb(ch, 4, basis);
            build_byte_lut(basis, lut16); build_byte_lut(basis + 8, lut16 + 256);
            stream_r_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
            ctx.A_bits = A_bits; ctx.B_bits = B_bits; ctx.C_bits = C_bits;
            ctx.lut = (const __m128i *)lut16; ctx.eq_lo = eq_wlo; ctx.eq_hi = eq_whi;
            ctx.lo_cnt = wlo_cnt; ctx.hi_cnt = whi_cnt;
            pool_run(nt, stage3c_r4_worker, &ctx);
            gf128_t f0 = gf128_zero(), fi = gf128_zero();
            for (int t = 0; t < nt; t++) { f0 = gf128_add(f0, ctx.f0[t]); fi = gf128_add(fi, ctx.fi[t]); }
            pf.f0[4] = f0; pf.fi[4] = fi;
            gf128_t msg[2] = { f0, fi }; fs_absorb(&fs, msg, sizeof(msg));
            ch[4] = fs_squeeze(&fs, 0x1004u);
        }
        double d_r4 = (now_sec() - t0) * 1e3;

        /* STAGE 3D: On-the-fly VPCLMULQDQ R5 (16 KB L1 LUT, 0 DRAM writes!) */
        t0 = now_sec();
        {
            gf128_t basis[32], lut32[1024];
            gf128_build_eq_table_lsb(ch, 5, basis);
            for (int q = 0; q < 4; q++) build_byte_lut(basis + q * 8, lut32 + q * 256);
            int rem = log_n - 6, lo_b = (rem > 10) ? 10 : rem, hi_b = rem - lo_b;
            gf128_t elo[1024], ehi[2048];
            gf128_build_eq_table_lsb(r + 6, lo_b, elo);
            if (hi_b > 0) gf128_build_eq_table_lsb(r + 6 + lo_b, hi_b, ehi); else ehi[0] = gf128_one();
            stream_r_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
            ctx.A_bits = A_bits; ctx.B_bits = B_bits; ctx.C_bits = C_bits;
            ctx.lut = (const __m128i *)lut32; ctx.eq_lo = elo; ctx.eq_hi = ehi;
            ctx.lo_cnt = 1u << lo_b; ctx.hi_cnt = 1u << hi_b;
            pool_run(nt, stage3d_r5_worker, &ctx);
            gf128_t f0 = gf128_zero(), fi = gf128_zero();
            for (int t = 0; t < nt; t++) { f0 = gf128_add(f0, ctx.f0[t]); fi = gf128_add(fi, ctx.fi[t]); }
            pf.f0[5] = f0; pf.fi[5] = fi;
            gf128_t msg[2] = { f0, fi }; fs_absorb(&fs, msg, sizeof(msg));
            ch[5] = fs_squeeze(&fs, 0x1005u);
        }
        double d_r5 = (now_sec() - t0) * 1e3;

        /* STAGE 4A: Fused Materialize(R5->R6) + Eval(R6) into 24 MB L3! */
        t0 = now_sec();
        {
            gf128_t basis[64], lut64[2048];
            gf128_build_eq_table_lsb(ch, 6, basis);
            for (int q = 0; q < 8; q++) build_byte_lut(basis + q * 8, lut64 + q * 256);
            int rem = log_n - 7, lo_b = (rem > 10) ? 10 : rem, hi_b = rem - lo_b;
            gf128_t elo[1024], ehi[2048];
            gf128_build_eq_table_lsb(r + 7, lo_b, elo);
            if (hi_b > 0) gf128_build_eq_table_lsb(r + 7 + lo_b, hi_b, ehi); else ehi[0] = gf128_one();
            mat_r6_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
            ctx.A_bits = A_bits; ctx.B_bits = B_bits; ctx.C_bits = C_bits;
            ctx.lut64 = (const __m128i *)lut64; ctx.eq_lo = elo; ctx.eq_hi = ehi;
            ctx.lo_cnt = 1u << lo_b; ctx.hi_cnt = 1u << hi_b;
            ctx.A_out = A0; ctx.B_out = B0; ctx.C_out = C0;
            pool_run(nt, stage4a_mat_r6_worker, &ctx);
            gf128_t f0 = gf128_zero(), fi = gf128_zero();
            for (int t = 0; t < nt; t++) { f0 = gf128_add(f0, ctx.f0[t]); fi = gf128_add(fi, ctx.fi[t]); }
            pf.f0[6] = f0; pf.fi[6] = fi;
            gf128_t msg[2] = { f0, fi }; fs_absorb(&fs, msg, sizeof(msg));
            ch[6] = fs_squeeze(&fs, 0x1006u);
        }
        double d_r6 = (now_sec() - t0) * 1e3;

        /* STAGE 4B: L3-Resident Fused Fold+Eval R7..R24 */
        t0 = now_sec();
        gf128_t *pA = A0, *pB = B0, *pC = C0, *nA = A1, *nB = B1, *nC = C1;
        uint32_t cur_len = total_words / 2u;
        int j = 7;
        for (; j < log_n && (cur_len / 2u) >= 2048u; j++) {
            uint32_t out_len = cur_len / 2u;
            int rem = log_n - 1 - j, lo_b = (rem > 10) ? 10 : rem, hi_b = rem - lo_b;
            while (hi_b < 5 && lo_b > 4) { lo_b--; hi_b++; }
            gf128_t elo[1024], ehi[2048];
            gf128_build_eq_table_lsb(r + j + 1, lo_b, elo);
            if (hi_b > 0) gf128_build_eq_table_lsb(r + j + 1 + lo_b, hi_b, ehi); else ehi[0] = gf128_one();

            fused_full_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
            ctx.A_in = pA; ctx.B_in = pB; ctx.C_in = pC; ctx.A_out = nA; ctx.B_out = nB; ctx.C_out = nC;
            ctx.eq_lo = elo; ctx.eq_hi = ehi; ctx.lo_cnt = 1u << lo_b; ctx.hi_cnt = 1u << hi_b;
            ctx.ch_prev = ch[j - 1];
            int use_nt = ((1u << hi_b) < (uint32_t)nt) ? (int)(1u << hi_b) : nt;
            pool_run(use_nt, stage4b_fused_worker, &ctx);

            gf128_t f0 = gf128_zero(), fi = gf128_zero();
            for (int t = 0; t < use_nt; t++) { f0 = gf128_add(f0, ctx.f0[t]); fi = gf128_add(fi, ctx.fi[t]); }
            pf.f0[j] = f0; pf.fi[j] = fi;
            gf128_t msg[2] = { f0, fi }; fs_absorb(&fs, msg, sizeof(msg));
            ch[j] = fs_squeeze(&fs, 0x1000u + (uint32_t)j);

            gf128_t *tmp;
            tmp = pA; pA = nA; nA = tmp; tmp = pB; pB = nB; nB = tmp; tmp = pC; pC = nC; nC = tmp;
            cur_len = out_len;
        }
        {
            uint32_t out_len = cur_len / 2u;
            for (uint32_t i = 0; i < out_len; i++) {
                nA[i] = gf128_add(pA[2*i], gf128_mul(ch[j-1], gf128_add(pA[2*i], pA[2*i+1])));
                nB[i] = gf128_add(pB[2*i], gf128_mul(ch[j-1], gf128_add(pB[2*i], pB[2*i+1])));
                nC[i] = gf128_add(pC[2*i], gf128_mul(ch[j-1], gf128_add(pC[2*i], pC[2*i+1])));
            }
            pA = nA; pB = nB; pC = nC; cur_len = out_len;
        }
        for (; j < log_n; j++) {
            uint32_t np = cur_len / 2u;
            gf128_t eq_h[1024];
            if (log_n - 1 - j > 0) gf128_build_eq_table_lsb(r + j + 1, log_n - 1 - j, eq_h); else eq_h[0] = gf128_one();
            gf128_t f0 = gf128_zero(), fi = gf128_zero();
            for (uint32_t i = 0; i < np; i++) {
                f0 = gf128_add(f0, gf128_mul(eq_h[i], gf128_add(gf128_mul(pA[2*i], pB[2*i]), pC[2*i])));
                fi = gf128_add(fi, gf128_mul(eq_h[i], gf128_mul(gf128_add(pA[2*i], pA[2*i+1]), gf128_add(pB[2*i], pB[2*i+1]))));
            }
            pf.f0[j] = f0; pf.fi[j] = fi;
            gf128_t msg[2] = { f0, fi }; fs_absorb(&fs, msg, sizeof(msg));
            ch[j] = fs_squeeze(&fs, 0x1000u + (uint32_t)j);
            for (uint32_t i = 0; i < np; i++) {
                pA[i] = gf128_add(pA[2*i], gf128_mul(ch[j], gf128_add(pA[2*i], pA[2*i+1])));
                pB[i] = gf128_add(pB[2*i], gf128_mul(ch[j], gf128_add(pB[2*i], pB[2*i+1])));
                pC[i] = gf128_add(pC[2*i], gf128_mul(ch[j], gf128_add(pC[2*i], pC[2*i+1])));
            }
            cur_len = np;
        }
        pf.eval_A = pA[0]; pf.eval_B = pB[0]; pf.eval_C = pC[0];
        double d_4b = (now_sec() - t0) * 1e3;
        double tot_ms = (now_sec() - t_all) * 1e3;

        gf128_t ver_ch[MAX_LOG_N];
        double tv0 = now_sec();
        int ok = verify_proof(&pf, ver_ch);
        double ver_us = (now_sec() - tv0) * 1e6;

        if (run == -1) {
            assert(ok == 0);
            printf("[VERIFY 0] Adversarial 1-bit tamper (1 flipped bit out of %u constraints): REJECTED!\n", 1u << log_n);
        } else if (run == 0) {
            assert(ok == 1);
            assert(gf128_eq(cpu_eval_packed_mle(A_bits, log_n, ver_ch), pf.eval_A));
            assert(gf128_eq(cpu_eval_packed_mle(B_bits, log_n, ver_ch), pf.eval_B));
            assert(gf128_eq(cpu_eval_packed_mle(C_bits, log_n, ver_ch), pf.eval_C));
            printf("[VERIFY 1] All %d Gruen GF(2^128) Zerocheck+Sumcheck rounds PASSED! (verifier = %.1f us)\n", log_n, ver_us);
            printf("[VERIFY 2] Folded A(ch), B(ch), C(ch) match raw 1-bit MLE ground truth 100%%!\n");
        } else if (tot_ms < best_tot) {
            best_tot = tot_ms; bw = d_w; bc = d_c; bm8 = d_m8; br3 = d_r3; br4 = d_r4; br5 = d_r5; br6 = d_r6; b4b = d_4b;
        }
    }

    double comps_s = (double)num_comps / (best_tot * 1e-3);
    printf("\n[LIVE RYZEN 9 9950X (%dT AVX-512 VPCLMULQDQ v2) BENCHMARK (best of %d)]\n", nt, RUNS - 1);
    printf("  Stage 1  (16-way BLAKE3 GF(2) witness)     : %6.2f ms\n", bw);
    printf("  Stage 2  (16-way BLAKE3 Merkle commit)     : %6.2f ms\n", bc);
    printf("  Stage 3A (4x8x8 Four-Russians -> R0..R2)   : %6.2f ms\n", bm8);
    printf("  Stage 3B (Stream VPCLMULQDQ R3, 0 writes)  : %6.2f ms\n", br3);
    printf("  Stage 3C (Stream VPCLMULQDQ R4, 0 writes)  : %6.2f ms\n", br4);
    printf("  Stage 3D (Stream VPCLMULQDQ R5, 0 writes)  : %6.2f ms\n", br5);
    printf("  Stage 4A (Fused Mat+R6 -> 24 MB L3!)       : %6.2f ms\n", br6);
    printf("  Stage 4B (L3-Resident Fused Fold R7..R%d)  : %6.2f ms\n", log_n - 1, b4b);
    printf("  ------------------------------------------------------------\n");
    printf("  TOTAL PROVE TIME (%dT 9950X CPU!)         : %6.2f ms\n", nt, best_tot);
    printf("  THROUGHPUT (%dT 9950X CPU!)               : %9.0f BLAKE3 comps/sec (%.2f us/comp)\n",
           nt, comps_s, (best_tot * 1e3) / (double)num_comps);
    printf("  WOTS+C W=8  (156 comps/sig)                : %9.0f sigs/s (4k-slot = %.2f s on 1 CPU!)\n",
           comps_s / 156.0, 4000.0 / (comps_s / 156.0));
    printf("  WOTS+C W=16 (222 comps/sig)                : %9.0f sigs/s (4k-slot = %.2f s on 1 CPU!)\n",
           comps_s / 222.0, 4000.0 / (comps_s / 222.0));
    printf("  WOTS+C W=32 (348 comps/sig)                : %9.0f sigs/s (4k-slot = %.2f s on 1 CPU!)\n",
           comps_s / 348.0, 4000.0 / (comps_s / 348.0));

    free(in_soa); free(out_soa); free(A_bits); free(B_bits); free(C_bits);
    free(A0); free(B0); free(C0); free(A1); free(B1); free(C1); free(eq_T);
    return 0;
}
