#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <immintrin.h>

#include "gf128.h"
#include "../blake3_avx512.h"

/* ============================================================================
 * ALIEN-SPEED FRI-BINIUS PCS v4 (Zen 5 AVX-512 + GFNI + VPCLMULQDQ + BLAKE3)
 *
 * v4 Precision Microarchitectural Upgrades:
 *   1. Direct zero-copy Top2 load (no extra 12 MB buffer, zero 256 KB aliasing!)
 *      with single-branch linear combo (x0 ^ B*x1 ^ A*x2 ^ (A*B)*x3) + exact
 *      zero-coeff fast paths (coset 0 skips loads & GFNI muls!).
 *   2. Sequential 2 KB-burst overlapped NT-store + 16-way AVX-512 BLAKE3
 *      (zero stride-2 WC thrashing; DDR5 drains concurrently with BLAKE3 VALU!).
 *   3. 32 KB L1D-Resident Split Byte-Buckets in Stage O1_s (32 KB buckets +
 *      4 KB eq_hi tile = 36 KB < 48 KiB L1D; 100% L1D hits, 1/256 collision!).
 *   4. 32 KB L1D-Resident Split Half-LUTs (bytes 0..7 then 8..15) in Stage O2_R0
 *      (zero 64 KB L1D eviction -> every LUT lookup hits 4-cycle L1D!).
 *   5. Unrolled L1_NTT inner stages + parallel 16-core Frobenius q_w & FRI trees.
 * ============================================================================ */

#define LOG_BITS          25
#define N_BITS            (1ULL << LOG_BITS)       /* 33,554,432 bits / poly */
#define N_BYTES_POLY      (N_BITS >> 3)            /* 4 MB / poly */
#define N_POLYS           3                        /* A, B, C */

#define LOG_OUTER         (LOG_BITS - 7)           /* 18 -> 262,144 GF(2^128) */
#define N_OUTER           (1u << LOG_OUTER)
#define LOG_INTERLEAVE    4                        /* 16 rows/poly */
#define N_INTERLEAVE      (1u << LOG_INTERLEAVE)
#define LOG_K             (LOG_OUTER - LOG_INTERLEAVE) /* 14 -> 16,384 cols */
#define N_K               (1u << LOG_K)
#define LOG_RATE          2                        /* rate 1/4 */
#define N_COSETS          (1u << LOG_RATE)         /* 4 cosets */
#define LOG_RS            (LOG_K + LOG_RATE)       /* 16 -> 65,536 points */
#define N_RS              (1u << LOG_RS)
#define N_LEAVES0         (N_RS >> 1)              /* 32,768 arity-2 leaves */
#define N_CHUNKS          6                        /* 3 polys * 16 rows / 8 = 6 */

#define Q_COSET_PTS       4096                     /* 65536 / 16 cores */
#define Q_COSET_LEAVES    2048                     /* 32768 / 16 cores */
#define C_AES             0x20u
#define LUT_STRIDE        260 /* 260 * 16 B = 4,160 B (+64 B over 4 KB: kills 4K L1D aliasing!) */

#define MAX_QUERIES       128
#define FRI_COMMIT_ROUNDS 5
#define MERKLE_CAP_LOG    6

#ifndef USE_NT_STORE
#define USE_NT_STORE 1
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ============================================================================
 * Persistent Atomic Spin-Barrier Thread Pool + Staggered Per-Thread Scratch
 * ============================================================================ */
#define MAX_WORKERS 32
typedef void (*pool_fn_t)(int tid, int nt, void *ctx);

static struct {
    pthread_t threads[MAX_WORKERS];
    int n_threads;
    atomic_int gen;
    atomic_int done;
    atomic_int stop;
    pool_fn_t fn;
    void *ctx;
} g_pool;
static int g_tids[MAX_WORKERS];

typedef struct {
    __m512i *buf_lo;    /* 4096 * 64B = 256 KB (L2) */
    __m512i *buf_hi;    /* 4096 * 64B = 256 KB (staggered +128B to avoid L1D aliasing!) */
    __m512i *cv_soa;    /* 128 * 8 * 64B = 64 KB (L2) */
    __m128i *bkt_32k;   /* 8 * 256 * 16B = 32 KB (100% L1D-resident!) */
} thread_scratch_t;
static thread_scratch_t g_scratch[MAX_WORKERS];

static void *worker_loop(void *arg) {
    int tid = *(int *)arg;
    int my_gen = 0;
    for (;;) {
        int g;
        while ((g = atomic_load_explicit(&g_pool.gen, memory_order_acquire)) == my_gen) {
            if (atomic_load_explicit(&g_pool.stop, memory_order_relaxed)) return NULL;
            _mm_pause();
        }
        my_gen = g;
        if (atomic_load_explicit(&g_pool.stop, memory_order_relaxed)) return NULL;
        g_pool.fn(tid, g_pool.n_threads, g_pool.ctx);
        atomic_fetch_add_explicit(&g_pool.done, 1, memory_order_release);
    }
}

static void pool_init(int nt) {
    g_pool.n_threads = nt;
    atomic_store(&g_pool.gen, 0);
    atomic_store(&g_pool.done, 0);
    atomic_store(&g_pool.stop, 0);
    for (int t = 0; t < nt; t++) {
        uint8_t *raw = NULL;
        /* Single contiguous allocation with cache-line staggers between buf_lo, buf_hi, cv_soa, bkt_32k */
        size_t sz = Q_COSET_PTS * 64 + 192 + Q_COSET_PTS * 64 + 192 + (Q_COSET_LEAVES / 16) * 8 * 64 + 192 + 8 * LUT_STRIDE * 16 + 64;
        if (posix_memalign((void **)&raw, 4096, sz) != 0) abort();
        memset(raw, 0, sz);
        g_scratch[t].buf_lo  = (__m512i *)(raw);
        g_scratch[t].buf_hi  = (__m512i *)(raw + Q_COSET_PTS * 64 + 192);
        g_scratch[t].cv_soa  = (__m512i *)(raw + 2 * (Q_COSET_PTS * 64 + 192));
        g_scratch[t].bkt_32k = (__m128i *)(raw + 2 * (Q_COSET_PTS * 64 + 192) + (Q_COSET_LEAVES / 16) * 8 * 64 + 192);
    }
    for (int t = 1; t < nt; t++) {
        g_tids[t] = t;
        pthread_create(&g_pool.threads[t], NULL, worker_loop, &g_tids[t]);
    }
}

static void pool_shutdown(void) {
    atomic_store(&g_pool.stop, 1);
    atomic_fetch_add(&g_pool.gen, 1);
    for (int t = 1; t < g_pool.n_threads; t++)
        pthread_join(g_pool.threads[t], NULL);
}

static void pool_run(int nt, pool_fn_t fn, void *ctx) {
    g_pool.fn = fn;
    g_pool.ctx = ctx;
    atomic_store_explicit(&g_pool.done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pool.gen, 1, memory_order_release);
    fn(0, nt, ctx);
    while (atomic_load_explicit(&g_pool.done, memory_order_acquire) < nt - 1)
        _mm_pause();
}

/* ============================================================================
 * 512-bit AVX-512 VPCLMULQDQ 4-Way GF(2^128) Arithmetic
 * ============================================================================ */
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
    __m512i top = _mm512_bsrli_epi128(t1, 8);
    __m512i t2  = _mm512_clmulepi64_epi128(top, poly, 0x00);

    lo = _mm512_ternarylogic_epi64(lo, t0, t2, 0x96);
    lo = _mm512_xor_si512(lo, _mm512_bslli_epi128(t1, 8));
    return lo;
}

static inline __m512i gf128_bcast_x4(gf128_t x) {
    return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)x.w));
}

static inline gf128_t gf128_hsum_x4(__m512i v) {
    __m256i lo = _mm512_castsi512_si256(v);
    __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    __m256i x  = _mm256_xor_si256(lo, hi);
    __m128i r  = _mm_xor_si128(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    gf128_t out; _mm_storeu_si128((__m128i *)out.w, r); return out;
}

static inline gf128_t gf128_sq(gf128_t a) { return gf128_mul(a, a); }

static inline void deinterleave_x4(__m512i lo4, __m512i hi4, __m512i *ev, __m512i *od) {
    const __m512i idx_ev = _mm512_setr_epi64(0, 1, 4, 5,  8,  9, 12, 13);
    const __m512i idx_od = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
    *ev = _mm512_permutex2var_epi64(lo4, idx_ev, hi4);
    *od = _mm512_permutex2var_epi64(lo4, idx_od, hi4);
}

/* ============================================================================
 * Exact Hardware GF(2^16) = GF(2^8)[z]/(z^2 + z + 0x20) -> GF(2^128) Embedding
 * ============================================================================ */
static const gf128_t IOTA16_BASIS[16] = {
    {{0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u}},
    {{0x5f7710edu, 0x7573da4au, 0x94646a24u, 0x3d5bd35cu}},
    {{0x4ede412fu, 0x5e2f716fu, 0x64d7ced5u, 0xa72ec177u}},
    {{0xf3632d4du, 0x95ed1f57u, 0xbc0ae9a7u, 0x553e92e8u}},
    {{0x8b842acbu, 0x740d6c96u, 0xa58cf5b4u, 0xc7bd33d0u}},
    {{0xe990cf14u, 0xfd8ee716u, 0x93aa169au, 0x486fb01fu}},
    {{0x8935c282u, 0x27b537f2u, 0x44629cf6u, 0xbee4e4dcu}},
    {{0x7b1b82b4u, 0x252b4927u, 0x1a88dea5u, 0x549810e1u}},
    {{0x5c8d370au, 0xbd3d5a02u, 0xb756c056u, 0x6198d3a7u}},
    {{0x40490830u, 0x2924ed90u, 0x981e3158u, 0xb2ef6c31u}},
    {{0xe0d4401du, 0x53ebf5c8u, 0x0b6b0403u, 0x09ee93d0u}},
    {{0x1ab51a3cu, 0x84cb1189u, 0x128b0bd8u, 0xff829109u}},
    {{0x6bcdb7d7u, 0xd58e3eeeu, 0xd636209fu, 0x25ce422cu}},
    {{0x8a1a5bbfu, 0x3e1b361eu, 0x16f08319u, 0x86b6a572u}},
    {{0xa8ff4171u, 0x6707ab5eu, 0x01ea3f46u, 0x38e5c77du}},
    {{0x88fb1bd3u, 0x0d4fe611u, 0x21e4b055u, 0x2de7ef97u}},
};

static gf128_t g_beta[128];
static __m128i g_beta_byte_lut[16][LUT_STRIDE] __attribute__((aligned(64)));
static __m128i g_iota_lo_lut[256] __attribute__((aligned(64)));
static __m128i g_iota_hi_lut[256] __attribute__((aligned(64)));
static gf128_t g_frob_pow[128][128] __attribute__((aligned(64)));

static inline uint8_t gf8_mul_s(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1) r ^= a;
        uint8_t hi = a & 0x80; a <<= 1; if (hi) a ^= 0x1B; b >>= 1;
    }
    return r;
}

static inline uint16_t gf16_mul_s(uint16_t a, uint16_t b) {
    uint8_t a0 = (uint8_t)a, a1 = (uint8_t)(a >> 8);
    uint8_t b0 = (uint8_t)b, b1 = (uint8_t)(b >> 8);
    uint8_t p0 = gf8_mul_s(a0, b0), p1 = gf8_mul_s(a1, b1), p2 = gf8_mul_s(a0 ^ a1, b0 ^ b1);
    return (uint16_t)(p0 ^ gf8_mul_s(p1, (uint8_t)C_AES)) | ((uint16_t)(p0 ^ p2) << 8);
}

static uint16_t gf16_inv_s(uint16_t a) {
    uint16_t r = 1, cur = a;
    for (uint32_t e = 65534; e; e >>= 1) { if (e & 1) r = gf16_mul_s(r, cur); cur = gf16_mul_s(cur, cur); }
    return r;
}

static inline __m128i iota16_fast(uint16_t w) { return _mm_xor_si128(g_iota_lo_lut[w & 0xFF], g_iota_hi_lut[w >> 8]); }
static inline gf128_t iota16_gf128(uint16_t w) { gf128_t r; _mm_storeu_si128((__m128i *)r.w, iota16_fast(w)); return r; }

/* 8-byte half-LUT helper (33 KB, 4K-unaliased = 100% L1D-resident!) */
static inline __attribute__((always_inline)) __m128i apply_half_lut(
    const uint8_t *p, const __m128i lut[8][LUT_STRIDE]
) {
    __m128i a0 = _mm_xor_si128(lut[0][p[0]], lut[1][p[1]]);
    __m128i a1 = _mm_xor_si128(lut[2][p[2]], lut[3][p[3]]);
    __m128i a2 = _mm_xor_si128(lut[4][p[4]], lut[5][p[5]]);
    __m128i a3 = _mm_xor_si128(lut[6][p[6]], lut[7][p[7]]);
    return _mm_xor_si128(_mm_xor_si128(a0, a1), _mm_xor_si128(a2, a3));
}

static inline __m128i phi_16bytes(const uint8_t *p) {
    return _mm_xor_si128(apply_half_lut(p, g_beta_byte_lut), apply_half_lut(p + 8, g_beta_byte_lut + 8));
}

/* ============================================================================
 * Novel Polynomial Basis Twiddles over GF(2^16)
 * ============================================================================ */
static uint16_t g_what_basis[16][16];
typedef struct { uint8_t w0, w1c, w1, wsum; } gfni_tw_t;
static uint16_t  g_what_flat[14][32768];
static gfni_tw_t g_gfni_tw[14][32768];

static inline gfni_tw_t make_gfni_tw(uint16_t w) {
    uint8_t w0 = (uint8_t)(w & 0xFF), w1 = (uint8_t)(w >> 8);
    gfni_tw_t t = { w0, gf8_mul_s(w1, (uint8_t)C_AES), w1, (uint8_t)(w0 ^ w1) };
    return t;
}

static void init_algebra_tables(void) {
    for (int v = 0; v < 256; v++) {
        gf128_t lo = gf128_zero(), hi = gf128_zero();
        for (int b = 0; b < 8; b++) if ((v >> b) & 1) {
            lo = gf128_add(lo, IOTA16_BASIS[b]); hi = gf128_add(hi, IOTA16_BASIS[8 + b]);
        }
        g_iota_lo_lut[v] = _mm_loadu_si128((const __m128i *)lo.w);
        g_iota_hi_lut[v] = _mm_loadu_si128((const __m128i *)hi.w);
    }
    for (int j = 0; j < 8; j++) {
        gf128_t gamma = gf128_zero(); gamma.w[0] = 1u << j;
        for (int b = 0; b < 16; b++) g_beta[16 * j + b] = gf128_mul(IOTA16_BASIS[b], gamma);
    }
    for (int byte_idx = 0; byte_idx < 16; byte_idx++) {
        g_beta_byte_lut[byte_idx][0] = _mm_setzero_si128();
        for (int b = 0; b < 8; b++) {
            __m128i bb = _mm_loadu_si128((const __m128i *)g_beta[byte_idx * 8 + b].w);
            int step = 1 << b;
            for (int v = 0; v < step; v++)
                g_beta_byte_lut[byte_idx][v + step] = _mm_xor_si128(g_beta_byte_lut[byte_idx][v], bb);
        }
    }
    for (int w = 0; w < 128; w++) {
        gf128_t cur = gf128_zero(); cur.w[w >> 5] = 1u << (w & 31);
        for (int k = 0; k < 128; k++) { g_frob_pow[w][k] = cur; cur = gf128_sq(cur); }
    }
    uint16_t W[16][16];
    for (int m = 0; m < 16; m++) W[0][m] = (uint16_t)(1u << m);
    for (int i = 0; i < 16; i++) {
        uint16_t inv_w = gf16_inv_s(W[i][i]);
        for (int m = 0; m < 16; m++) g_what_basis[i][m] = gf16_mul_s(W[i][m], inv_w);
        if (i + 1 < 16) {
            uint16_t wi = W[i][i];
            for (int m = 0; m < 16; m++) W[i + 1][m] = gf16_mul_s(W[i][m], W[i][m] ^ wi);
        }
    }
    for (int i = 0; i < 14; i++) {
        uint32_t cnt = 1u << (15 - i);
        for (uint32_t hi = 0; hi < cnt; hi++) {
            uint16_t w = 0; uint32_t x = hi << (i + 1);
            for (int m = i + 1; m < 16; m++) if ((x >> m) & 1u) w ^= g_what_basis[i][m];
            g_what_flat[i][hi] = w;
            g_gfni_tw[i][hi] = make_gfni_tw(w);
        }
    }
}

/* ============================================================================
 * 8-Instruction AVX-512 GFNI 64-Wide GF(2^16) Butterfly + Scalar-Mul-Add
 * ============================================================================ */
static inline __attribute__((always_inline)) void gfni_bfly_64x(
    __m512i *u_lo, __m512i *u_hi, __m512i *v_lo, __m512i *v_hi,
    __m512i vw0, __m512i vw1c, __m512i vw1, __m512i vwsum
) {
    __m512i vlo = *v_lo, vhi = *v_hi;
    __m512i ulo = _mm512_ternarylogic_epi64(*u_lo, _mm512_gf2p8mul_epi8(vlo, vw0), _mm512_gf2p8mul_epi8(vhi, vw1c), 0x96);
    __m512i uhi = _mm512_ternarylogic_epi64(*u_hi, _mm512_gf2p8mul_epi8(vlo, vw1), _mm512_gf2p8mul_epi8(vhi, vwsum), 0x96);
    *u_lo = ulo; *u_hi = uhi;
    *v_lo = _mm512_xor_si512(ulo, vlo); *v_hi = _mm512_xor_si512(uhi, vhi);
}

static inline __attribute__((always_inline)) void gfni_madd_64x(
    __m512i *acc_lo, __m512i *acc_hi, __m512i x_lo, __m512i x_hi,
    __m512i vw0, __m512i vw1c, __m512i vw1, __m512i vwsum
) {
    *acc_lo = _mm512_ternarylogic_epi64(*acc_lo, _mm512_gf2p8mul_epi8(x_lo, vw0), _mm512_gf2p8mul_epi8(x_hi, vw1c), 0x96);
    *acc_hi = _mm512_ternarylogic_epi64(*acc_hi, _mm512_gf2p8mul_epi8(x_lo, vw1), _mm512_gf2p8mul_epi8(x_hi, vwsum), 0x96);
}

/* ============================================================================
 * Transpose + BLAKE3 Merkle Helpers
 * ============================================================================ */
static inline __attribute__((always_inline)) void transpose_16x16_u32(
    const __m512i in[16], __m512i out[16]
) {
    __m512i t[16], u[16];
    for (int i = 0; i < 8; i++) {
        t[2 * i]     = _mm512_unpacklo_epi32(in[2 * i], in[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_epi32(in[2 * i], in[2 * i + 1]);
    }
    for (int i = 0; i < 4; i++) {
        u[4 * i + 0] = _mm512_unpacklo_epi64(t[4 * i + 0], t[4 * i + 2]);
        u[4 * i + 1] = _mm512_unpackhi_epi64(t[4 * i + 0], t[4 * i + 2]);
        u[4 * i + 2] = _mm512_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]);
        u[4 * i + 3] = _mm512_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
    }
    for (int k = 0; k < 4; k++) {
        __m512i q0 = u[0 + k], q1 = u[4 + k], q2 = u[8 + k], q3 = u[12 + k];
        __m512i a0 = _mm512_shuffle_i32x4(q0, q1, 0x44), a1 = _mm512_shuffle_i32x4(q0, q1, 0xee);
        __m512i a2 = _mm512_shuffle_i32x4(q2, q3, 0x44), a3 = _mm512_shuffle_i32x4(q2, q3, 0xee);
        out[k + 0]  = _mm512_shuffle_i32x4(a0, a2, 0x88);
        out[k + 4]  = _mm512_shuffle_i32x4(a0, a2, 0xdd);
        out[k + 8]  = _mm512_shuffle_i32x4(a1, a3, 0x88);
        out[k + 12] = _mm512_shuffle_i32x4(a1, a3, 0xdd);
    }
}

static inline __attribute__((always_inline)) void store_cv16_aos(
    const __m512i cv[8], uint8_t out[16][32]
) {
    __m512i lo[4], hi[4];
    b3_soa4_to_aos4zmm(cv[0], cv[1], cv[2], cv[3], &lo[0], &lo[1], &lo[2], &lo[3]);
    b3_soa4_to_aos4zmm(cv[4], cv[5], cv[6], cv[7], &hi[0], &hi[1], &hi[2], &hi[3]);
    for (int g = 0; g < 4; g++) {
        __m512i p0 = _mm512_shuffle_i32x4(lo[g], hi[g], 0x44), p1 = _mm512_shuffle_i32x4(lo[g], hi[g], 0xee);
        _mm512_storeu_si512((void *)out[4 * g + 0], _mm512_shuffle_i32x4(p0, p0, 0xd8));
        _mm512_storeu_si512((void *)out[4 * g + 2], _mm512_shuffle_i32x4(p1, p1, 0xd8));
    }
}

static inline void b3_hash_parent_scalar(const uint8_t left[32], const uint8_t right[32], uint8_t out[32]) {
    uint32_t cv[8] = {B3_IV0, B3_IV1, B3_IV2, B3_IV3, B3_IV4, B3_IV5, B3_IV6, B3_IV7};
    uint32_t m[16], o[16]; memcpy(m, left, 32); memcpy(m + 8, right, 32);
    b3_compress_scalar(cv, m, 0, 64, B3_PARENT, o); memcpy(out, o, 32);
}

static inline void b3_hash_leaf64_scalar(const uint8_t data[64], uint8_t out[32]) {
    uint32_t cv[8] = {B3_IV0, B3_IV1, B3_IV2, B3_IV3, B3_IV4, B3_IV5, B3_IV6, B3_IV7};
    uint32_t m[16], o[16]; memcpy(m, data, 64);
    b3_compress_scalar(cv, m, 0, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, o); memcpy(out, o, 32);
}

static inline void b3_hash_parents_16x(const uint8_t (*in_pairs)[32], uint8_t (*out)[32]) {
    __m512i cv[8] = {
        _mm512_set1_epi32((int)B3_IV0), _mm512_set1_epi32((int)B3_IV1),
        _mm512_set1_epi32((int)B3_IV2), _mm512_set1_epi32((int)B3_IV3),
        _mm512_set1_epi32((int)B3_IV4), _mm512_set1_epi32((int)B3_IV5),
        _mm512_set1_epi32((int)B3_IV6), _mm512_set1_epi32((int)B3_IV7)
    };
    __m512i raw[16], m[16], res[8];
    for (int i = 0; i < 16; i++) raw[i] = _mm512_loadu_si512((const void *)in_pairs[2 * i]);
    transpose_16x16_u32(raw, m);
    b3_compress_16x_full_out32(cv, m, 64, B3_PARENT, res);
    store_cv16_aos(res, out);
}

static void merkle_build_from_leaves(uint8_t (*nodes)[32], uint32_t n_leaves) {
    for (uint32_t lvl = n_leaves >> 1; lvl >= 1; lvl >>= 1) {
        if (lvl >= 16) {
            for (uint32_t i = 0; i < lvl; i += 16)
                b3_hash_parents_16x(nodes + 2 * (lvl + i), nodes + lvl + i);
        } else {
            for (uint32_t i = 0; i < lvl; i++)
                b3_hash_parent_scalar(nodes[2 * (lvl + i)], nodes[2 * (lvl + i) + 1], nodes[lvl + i]);
        }
    }
}

/* ============================================================================
 * Fiat-Shamir Transcript
 * ============================================================================ */
typedef struct { uint8_t state[32]; } fs_t;
static void fs_init(fs_t *fs, const char *dom) { b3_hash_std((const uint8_t *)dom, strlen(dom), fs->state, 32); }
static void fs_absorb(fs_t *fs, const void *data, size_t len) {
    uint8_t tmp[32], cat[64]; b3_hash_std((const uint8_t *)data, len, tmp, 32);
    memcpy(cat, fs->state, 32); memcpy(cat + 32, tmp, 32); b3_hash_std(cat, 64, fs->state, 32);
}
static gf128_t fs_squeeze_gf128(fs_t *fs, uint32_t tag) {
    uint8_t buf[36], out[32]; memcpy(buf, fs->state, 32); memcpy(buf + 32, &tag, 4);
    b3_hash_std(buf, 36, out, 32); memcpy(fs->state, out, 32);
    gf128_t r; memcpy(r.w, out + 16, 16); return r;
}
static uint32_t fs_squeeze_u32(fs_t *fs, uint32_t tag) {
    uint8_t buf[36], out[32]; memcpy(buf, fs->state, 32); memcpy(buf + 32, &tag, 4);
    b3_hash_std(buf, 36, out, 32); memcpy(fs->state, out, 32);
    uint32_t v; memcpy(&v, out + 16, 4); return v;
}

/* ============================================================================
 * STAGE P0+P1: FUSED 16-CORE QUARTER-COSET GFNI NTT + OVERLAPPED 2KB-BURST
 *              NT-STORE & 16-WAY AVX-512 BLAKE3 MERKLE TREE!
 * ============================================================================ */
typedef struct {
    const uint8_t *polys[N_POLYS];
    __m512i       *cw_lo[N_CHUNKS];
    __m512i       *cw_hi[N_CHUNKS];
    uint8_t      (*tree0)[32];
    double         t_top2, t_l2, t_l1, t_b3s, t_tree;
} commit_ctx_t;

static void commit_fused_worker(int tid, int nt, void *vctx) {
    (void)nt;
    commit_ctx_t *ctx = (commit_ctx_t *)vctx;

    const uint32_t coset   = (uint32_t)tid >> 2;
    const uint32_t quarter = (uint32_t)tid & 3u;
    const uint32_t b13     = quarter >> 1;
    const uint32_t b12     = quarter & 1u;
    const uint32_t x_base  = (coset << 14) | (quarter << 12);
    const uint32_t leaf_base = x_base >> 1;

    const uint16_t coeff_A  = g_what_flat[13][coset] ^ (uint16_t)b13;
    const uint16_t coeff_B  = g_what_flat[12][(coset << 1) | b13] ^ (uint16_t)b12;
    const uint16_t coeff_AB = gf16_mul_s(coeff_A, coeff_B);
    const gfni_tw_t tA = make_gfni_tw(coeff_A), tB = make_gfni_tw(coeff_B), tAB = make_gfni_tw(coeff_AB);

    const __m512i vA0 = _mm512_set1_epi8((char)tA.w0),  vAc = _mm512_set1_epi8((char)tA.w1c);
    const __m512i vA1 = _mm512_set1_epi8((char)tA.w1),  vAs = _mm512_set1_epi8((char)tA.wsum);
    const __m512i vB0 = _mm512_set1_epi8((char)tB.w0),  vBc = _mm512_set1_epi8((char)tB.w1c);
    const __m512i vB1 = _mm512_set1_epi8((char)tB.w1),  vBs = _mm512_set1_epi8((char)tB.wsum);
    const __m512i vC0 = _mm512_set1_epi8((char)tAB.w0), vCc = _mm512_set1_epi8((char)tAB.w1c);
    const __m512i vC1 = _mm512_set1_epi8((char)tAB.w1), vCs = _mm512_set1_epi8((char)tAB.wsum);

    static const uint8_t __attribute__((aligned(64))) idx_even_b[64] = {
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
        32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62,
        64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94,
        96, 98,100,102,104,106,108,110,112,114,116,118,120,122,124,126
    };
    static const uint8_t __attribute__((aligned(64))) idx_odd_b[64] = {
         1,  3,  5,  7,  9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31,
        33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55, 57, 59, 61, 63,
        65, 67, 69, 71, 73, 75, 77, 79, 81, 83, 85, 87, 89, 91, 93, 95,
        97, 99,101,103,105,107,109,111,113,115,117,119,121,123,125,127
    };
    const __m512i idx_even = _mm512_load_si512(idx_even_b);
    const __m512i idx_odd  = _mm512_load_si512(idx_odd_b);

    __m512i *buf_lo = g_scratch[tid].buf_lo;
    __m512i *buf_hi = g_scratch[tid].buf_hi;
    __m512i *cv_soa = g_scratch[tid].cv_soa;

    const __m512i iv0 = _mm512_set1_epi32((int)B3_IV0), iv1 = _mm512_set1_epi32((int)B3_IV1);
    const __m512i iv2 = _mm512_set1_epi32((int)B3_IV2), iv3 = _mm512_set1_epi32((int)B3_IV3);
    const __m512i iv4 = _mm512_set1_epi32((int)B3_IV4), iv5 = _mm512_set1_epi32((int)B3_IV5);
    const __m512i iv6 = _mm512_set1_epi32((int)B3_IV6), iv7 = _mm512_set1_epi32((int)B3_IV7);
    for (int g = 0; g < Q_COSET_LEAVES / 16; g++) {
        cv_soa[8 * g + 0] = iv0; cv_soa[8 * g + 1] = iv1;
        cv_soa[8 * g + 2] = iv2; cv_soa[8 * g + 3] = iv3;
        cv_soa[8 * g + 4] = iv4; cv_soa[8 * g + 5] = iv5;
        cv_soa[8 * g + 6] = iv6; cv_soa[8 * g + 7] = iv7;
    }

    double d_top = 0, d_l2 = 0, d_l1 = 0, d_b3s = 0;

    for (int c = 0; c < N_CHUNKS; c++) {
        const uint8_t *src = ctx->polys[c >> 1] + (size_t)(c & 1) * 128;
        double s0 = (tid == 15) ? now_sec() : 0;

        /* 1. Direct zero-copy Load + single-branch Top2 (staggered L3 bank access!) */
        const uint32_t j_off = ((uint32_t)tid * 256u) & (Q_COSET_PTS - 1u);
        if (coeff_A == 0 && coeff_B == 0) {
            for (uint32_t jj = 0; jj < Q_COSET_PTS; jj++) {
                uint32_t j = (jj + j_off) & (Q_COSET_PTS - 1u);
                const uint8_t *p0 = src + (size_t)j * 256;
                __m512i z0a = _mm512_loadu_si512(p0), z0b = _mm512_loadu_si512(p0 + 64);
                buf_lo[j] = _mm512_permutex2var_epi8(z0a, idx_even, z0b);
                buf_hi[j] = _mm512_permutex2var_epi8(z0a, idx_odd,  z0b);
            }
        } else if (coeff_A == 0) {
            for (uint32_t jj = 0; jj < Q_COSET_PTS; jj++) {
                uint32_t j = (jj + j_off) & (Q_COSET_PTS - 1u);
                const uint8_t *p0 = src + (size_t)j * 256;
                const uint8_t *p1 = p0 + 4096 * 256;
                __m512i z0a = _mm512_loadu_si512(p0), z0b = _mm512_loadu_si512(p0 + 64);
                __m512i z1a = _mm512_loadu_si512(p1), z1b = _mm512_loadu_si512(p1 + 64);
                __m512i al = _mm512_permutex2var_epi8(z0a, idx_even, z0b);
                __m512i ah = _mm512_permutex2var_epi8(z0a, idx_odd,  z0b);
                __m512i x1l = _mm512_permutex2var_epi8(z1a, idx_even, z1b);
                __m512i x1h = _mm512_permutex2var_epi8(z1a, idx_odd,  z1b);
                if (coeff_B == 1) { al = _mm512_xor_si512(al, x1l); ah = _mm512_xor_si512(ah, x1h); }
                else gfni_madd_64x(&al, &ah, x1l, x1h, vB0, vBc, vB1, vBs);
                buf_lo[j] = al; buf_hi[j] = ah;
            }
        } else if (coeff_B == 0) {
            for (uint32_t jj = 0; jj < Q_COSET_PTS; jj++) {
                uint32_t j = (jj + j_off) & (Q_COSET_PTS - 1u);
                const uint8_t *p0 = src + (size_t)j * 256;
                const uint8_t *p2 = p0 + 8192 * 256;
                __m512i z0a = _mm512_loadu_si512(p0), z0b = _mm512_loadu_si512(p0 + 64);
                __m512i z2a = _mm512_loadu_si512(p2), z2b = _mm512_loadu_si512(p2 + 64);
                __m512i al = _mm512_permutex2var_epi8(z0a, idx_even, z0b);
                __m512i ah = _mm512_permutex2var_epi8(z0a, idx_odd,  z0b);
                __m512i x2l = _mm512_permutex2var_epi8(z2a, idx_even, z2b);
                __m512i x2h = _mm512_permutex2var_epi8(z2a, idx_odd,  z2b);
                if (coeff_A == 1) { al = _mm512_xor_si512(al, x2l); ah = _mm512_xor_si512(ah, x2h); }
                else gfni_madd_64x(&al, &ah, x2l, x2h, vA0, vAc, vA1, vAs);
                buf_lo[j] = al; buf_hi[j] = ah;
            }
        } else {
            for (uint32_t jj = 0; jj < Q_COSET_PTS; jj++) {
                uint32_t j = (jj + j_off) & (Q_COSET_PTS - 1u);
                const uint8_t *p0 = src + (size_t)j * 256;
                const uint8_t *p1 = p0 + 4096  * 256;
                const uint8_t *p2 = p0 + 8192  * 256;
                const uint8_t *p3 = p0 + 12288 * 256;
                __m512i z0a = _mm512_loadu_si512(p0), z0b = _mm512_loadu_si512(p0 + 64);
                __m512i z1a = _mm512_loadu_si512(p1), z1b = _mm512_loadu_si512(p1 + 64);
                __m512i z2a = _mm512_loadu_si512(p2), z2b = _mm512_loadu_si512(p2 + 64);
                __m512i z3a = _mm512_loadu_si512(p3), z3b = _mm512_loadu_si512(p3 + 64);

                __m512i al = _mm512_permutex2var_epi8(z0a, idx_even, z0b);
                __m512i ah = _mm512_permutex2var_epi8(z0a, idx_odd,  z0b);
                gfni_madd_64x(&al, &ah, _mm512_permutex2var_epi8(z1a, idx_even, z1b),
                                        _mm512_permutex2var_epi8(z1a, idx_odd,  z1b), vB0, vBc, vB1, vBs);
                gfni_madd_64x(&al, &ah, _mm512_permutex2var_epi8(z2a, idx_even, z2b),
                                        _mm512_permutex2var_epi8(z2a, idx_odd,  z2b), vA0, vAc, vA1, vAs);
                gfni_madd_64x(&al, &ah, _mm512_permutex2var_epi8(z3a, idx_even, z3b),
                                        _mm512_permutex2var_epi8(z3a, idx_odd,  z3b), vC0, vCc, vC1, vCs);
                buf_lo[j] = al; buf_hi[j] = ah;
            }
        }
        double s1 = (tid == 15) ? now_sec() : 0;
        d_top += s1 - s0;

        /* 2. L2-resident outer stages i = 11..8 */
        for (int i = 11; i >= 8; i--) {
            uint32_t half = 1u << i, stride = half << 1;
            for (uint32_t blk = 0; blk < Q_COSET_PTS; blk += stride) {
                uint32_t hi_idx = (x_base | blk) >> (i + 1);
                gfni_tw_t tw = g_gfni_tw[i][hi_idx];
                __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                for (uint32_t j = 0; j < half; j++) {
                    gfni_bfly_64x(&buf_lo[blk + j], &buf_hi[blk + j],
                                  &buf_lo[blk + j + half], &buf_hi[blk + j + half],
                                  vw0, vwc, vw1, vws);
                }
            }
        }
        double s2 = (tid == 15) ? now_sec() : 0;
        d_l2 += s2 - s1;

        /* 3. L1D-resident stages i = 7..0 + HYBRID L3/DDR5 OVERLAPPED STORE & BLAKE3! */
        __m512i *dst_lo = ctx->cw_lo[c] + x_base;
        __m512i *dst_hi = ctx->cw_hi[c] + x_base;
        /* USE_NT_STORE==2: Hybrid! chunks 0..2 cached in L3 (24 MB), chunks 3..5 NT to DDR5 (24 MB)! */
        const int use_nt = (USE_NT_STORE == 1) || (USE_NT_STORE == 2 && c >= 3);

        for (uint32_t sb = 0; sb < Q_COSET_PTS; sb += 256) {
            __m512i *slo = buf_lo + sb;
            __m512i *shi = buf_hi + sb;
            double a0 = (tid == 15) ? now_sec() : 0;

            for (int i = 7; i >= 2; i--) {
                uint32_t half = 1u << i, stride = half << 1;
                for (uint32_t blk = 0; blk < 256; blk += stride) {
                    gfni_tw_t tw = g_gfni_tw[i][(x_base | (sb + blk)) >> (i + 1)];
                    __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                    __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                    for (uint32_t j = 0; j < half; j++) {
                        gfni_bfly_64x(&slo[blk + j], &shi[blk + j],
                                      &slo[blk + j + half], &shi[blk + j + half],
                                      vw0, vwc, vw1, vws);
                    }
                }
            }
            for (uint32_t blk = 0; blk < 256; blk += 4) {
                gfni_tw_t tw = g_gfni_tw[1][(x_base | (sb + blk)) >> 2];
                __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                gfni_bfly_64x(&slo[blk + 0], &shi[blk + 0], &slo[blk + 2], &shi[blk + 2], vw0, vwc, vw1, vws);
                gfni_bfly_64x(&slo[blk + 1], &shi[blk + 1], &slo[blk + 3], &shi[blk + 3], vw0, vwc, vw1, vws);
            }
            for (uint32_t blk = 0; blk < 256; blk += 2) {
                gfni_tw_t tw = g_gfni_tw[0][(x_base | (sb + blk)) >> 1];
                __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                gfni_bfly_64x(&slo[blk + 0], &shi[blk + 0], &slo[blk + 1], &shi[blk + 1], vw0, vwc, vw1, vws);
            }
            double a1 = (tid == 15) ? now_sec() : 0;
            d_l1 += a1 - a0;

            uint32_t g_base = sb >> 5;
            for (uint32_t g = 0; g < 8; g++) {
                __m512i *cv = cv_soa + 8 * (g_base + g);
                __m512i raw[16], m[16];
                uint32_t pt0 = g * 32;
                __m512i *dlo = dst_lo + sb + pt0;
                __m512i *dhi = dst_hi + sb + pt0;

                if (use_nt) {
                    for (int k = 0; k < 32; k++) _mm512_stream_si512(&dlo[k], slo[pt0 + k]);
                } else {
                    for (int k = 0; k < 32; k++) _mm512_store_si512(&dlo[k], slo[pt0 + k]);
                }
                for (int k = 0; k < 16; k++) raw[k] = slo[pt0 + 2 * k];
                transpose_16x16_u32(raw, m);
                b3_compress_16x_full_out32(cv, m, 64, (c == 0) ? B3_CHUNK_START : 0, cv);

                for (int k = 0; k < 16; k++) raw[k] = shi[pt0 + 2 * k];
                transpose_16x16_u32(raw, m);
                b3_compress_16x_full_out32(cv, m, 64, 0, cv);

                if (use_nt) {
                    for (int k = 0; k < 32; k++) _mm512_stream_si512(&dhi[k], shi[pt0 + k]);
                } else {
                    for (int k = 0; k < 32; k++) _mm512_store_si512(&dhi[k], shi[pt0 + k]);
                }
                for (int k = 0; k < 16; k++) raw[k] = slo[pt0 + 2 * k + 1];
                transpose_16x16_u32(raw, m);
                b3_compress_16x_full_out32(cv, m, 64, 0, cv);

                for (int k = 0; k < 16; k++) raw[k] = shi[pt0 + 2 * k + 1];
                transpose_16x16_u32(raw, m);
                b3_compress_16x_full_out32(cv, m, 64, (c == N_CHUNKS - 1) ? (B3_CHUNK_END | B3_ROOT) : 0, cv);
            }
            double a2 = (tid == 15) ? now_sec() : 0;
            d_b3s += a2 - a1;
        }
    }
#if USE_NT_STORE >= 1
    _mm_sfence();
#endif

    double st0 = (tid == 15) ? now_sec() : 0;
    uint8_t (*leaf_dst)[32] = ctx->tree0 + N_LEAVES0 + leaf_base;
    for (int g = 0; g < Q_COSET_LEAVES / 16; g++)
        store_cv16_aos(cv_soa + 8 * g, leaf_dst + 16 * g);

    uint32_t lvl_off = N_LEAVES0 >> 1, base_i = leaf_base >> 1, cnt = Q_COSET_LEAVES >> 1;
    while (cnt >= 1) {
        if (cnt >= 16) {
            for (uint32_t i = 0; i < cnt; i += 16)
                b3_hash_parents_16x(ctx->tree0 + 2 * (lvl_off + base_i + i),
                                    ctx->tree0 + lvl_off + base_i + i);
        } else {
            for (uint32_t i = 0; i < cnt; i++)
                b3_hash_parent_scalar(ctx->tree0[2 * (lvl_off + base_i + i)],
                                      ctx->tree0[2 * (lvl_off + base_i + i) + 1],
                                      ctx->tree0[lvl_off + base_i + i]);
        }
        lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
    }
    if (tid == 15) {
        ctx->t_top2 = d_top * 1e3; ctx->t_l2 = d_l2 * 1e3; ctx->t_l1 = d_l1 * 1e3;
        ctx->t_b3s  = d_b3s * 1e3; ctx->t_tree = (now_sec() - st0) * 1e3;
    }
}

/* ============================================================================
 * STAGE O1: 32 KB L1D-RESIDENT SPLIT BYTE-BUCKETS (8 bytes at a time!)
 * 32 KB buckets + 4 KB eq_hi tile = 36 KB < 48 KiB L1D -> 100% L1D HIT RATE!
 * ============================================================================ */
typedef struct {
    const uint8_t *polys[N_POLYS];
    const gf128_t *eq_lo8;
    const gf128_t *eq_hi10;
    gf128_t       *eq_hi;
    gf128_t        partial_s[MAX_WORKERS][N_POLYS][128];
} o1_ctx_t;

static inline __attribute__((always_inline)) void collapse_256_bkt_avx512(
    __m128i * __restrict__ bb, gf128_t out[8]
) {
    __m512i *v = (__m512i *)bb; /* 64 x __m512i */
    /* Bit 7: 32..63 -> fold into 0..31 */
    __m512i a7 = _mm512_setzero_si512();
    for (int i = 0; i < 32; i++) {
        __m512i hi = v[i + 32];
        a7 = _mm512_xor_si512(a7, hi);
        v[i] = _mm512_xor_si512(v[i], hi);
    }
    out[7] = gf128_hsum_x4(a7);
    /* Bit 6: 16..31 -> fold into 0..15 */
    __m512i a6 = _mm512_setzero_si512();
    for (int i = 0; i < 16; i++) {
        __m512i hi = v[i + 16];
        a6 = _mm512_xor_si512(a6, hi);
        v[i] = _mm512_xor_si512(v[i], hi);
    }
    out[6] = gf128_hsum_x4(a6);
    /* Bit 5: 8..15 -> fold into 0..7 */
    __m512i a5 = _mm512_setzero_si512();
    for (int i = 0; i < 8; i++) {
        __m512i hi = v[i + 8];
        a5 = _mm512_xor_si512(a5, hi);
        v[i] = _mm512_xor_si512(v[i], hi);
    }
    out[5] = gf128_hsum_x4(a5);
    /* Bit 4: 4..7 -> fold into 0..3 */
    __m512i a4 = _mm512_setzero_si512();
    for (int i = 0; i < 4; i++) {
        __m512i hi = v[i + 4];
        a4 = _mm512_xor_si512(a4, hi);
        v[i] = _mm512_xor_si512(v[i], hi);
    }
    out[4] = gf128_hsum_x4(a4);
    /* Bit 3: 2..3 -> fold into 0..1 */
    __m512i a3 = _mm512_xor_si512(v[2], v[3]);
    v[0] = _mm512_xor_si512(v[0], v[2]);
    v[1] = _mm512_xor_si512(v[1], v[3]);
    out[3] = gf128_hsum_x4(a3);
    /* Bit 2: v[1] -> fold into v[0] */
    out[2] = gf128_hsum_x4(v[1]);
    v[0] = _mm512_xor_si512(v[0], v[1]);
    /* Bits 1, 0 from bb[0..3] */
    __m128i b1 = _mm_xor_si128(bb[2], bb[3]);
    __m128i b0 = _mm_xor_si128(bb[1], bb[3]);
    _mm_storeu_si128((__m128i *)out[1].w, b1);
    _mm_storeu_si128((__m128i *)out[0].w, b0);
}

static void stage_o1_worker(int tid, int nt, void *vctx) {
    o1_ctx_t *ctx = (o1_ctx_t *)vctx;
    uint32_t h_per = 1024u / (uint32_t)nt;
    uint32_t h0 = (uint32_t)tid * h_per, h1 = (tid == nt - 1) ? 1024u : h0 + h_per;

    /* 1. Compute this thread's 16,384 elements of eq_hi (256 KB, hot in 1 MiB L2!) */
    for (uint32_t h = h0; h < h1; h++) {
        __m512i vh = gf128_bcast_x4(ctx->eq_hi10[h]);
        uint32_t v_base = h << 8;
        for (uint32_t l = 0; l < 256; l += 4)
            _mm512_storeu_si512(&ctx->eq_hi[v_base + l], gf128_mul_x4(vh, _mm512_loadu_si512(&ctx->eq_lo8[l])));
    }

    /* 2. 32 KB L1D-resident byte buckets + binary-tree AVX-512 collapse! */
    __m128i * __restrict__ bkt = g_scratch[tid].bkt_32k;
    const uint32_t v0 = h0 << 8, v1 = h1 << 8;
    const gf128_t * __restrict__ eq = ctx->eq_hi;

    for (int m = 0; m < N_POLYS; m++) {
        const uint64_t * __restrict__ pm64 = (const uint64_t *)ctx->polys[m];
        for (int half = 0; half < 2; half++) {
            memset(bkt, 0, 8 * LUT_STRIDE * 16);
            int boff = half * 8;
            for (uint32_t v = v0; v < v1; v++) {
                __m128i ek = _mm_loadu_si128((const __m128i *)eq[v].w);
                uint64_t w = pm64[2 * v + half];
                uint32_t i0 = (uint8_t)(w);
                uint32_t i1 = (uint8_t)(w >> 8);
                uint32_t i2 = (uint8_t)(w >> 16);
                uint32_t i3 = (uint8_t)(w >> 24);
                uint32_t i4 = (uint8_t)(w >> 32);
                uint32_t i5 = (uint8_t)(w >> 40);
                uint32_t i6 = (uint8_t)(w >> 48);
                uint32_t i7 = (uint8_t)(w >> 56);
                bkt[0 * LUT_STRIDE + i0] = _mm_xor_si128(bkt[0 * LUT_STRIDE + i0], ek);
                bkt[1 * LUT_STRIDE + i1] = _mm_xor_si128(bkt[1 * LUT_STRIDE + i1], ek);
                bkt[2 * LUT_STRIDE + i2] = _mm_xor_si128(bkt[2 * LUT_STRIDE + i2], ek);
                bkt[3 * LUT_STRIDE + i3] = _mm_xor_si128(bkt[3 * LUT_STRIDE + i3], ek);
                bkt[4 * LUT_STRIDE + i4] = _mm_xor_si128(bkt[4 * LUT_STRIDE + i4], ek);
                bkt[5 * LUT_STRIDE + i5] = _mm_xor_si128(bkt[5 * LUT_STRIDE + i5], ek);
                bkt[6 * LUT_STRIDE + i6] = _mm_xor_si128(bkt[6 * LUT_STRIDE + i6], ek);
                bkt[7 * LUT_STRIDE + i7] = _mm_xor_si128(bkt[7 * LUT_STRIDE + i7], ek);
            }
            for (int b = 0; b < 8; b++)
                collapse_256_bkt_avx512(bkt + b * LUT_STRIDE, &ctx->partial_s[tid][m][(boff + b) * 8]);
        }
    }
}

/* Parallel 16-core Frobenius q_w + 16x260 4K-unaliased byte LUT builder (~6 us) */
typedef struct { const gf128_t *c_frob; __m128i (*q_byte_lut)[LUT_STRIDE]; } qbuild_ctx_t;

static void stage_qbuild_worker(int tid, int nt, void *vctx) {
    (void)nt;
    qbuild_ctx_t *ctx = (qbuild_ctx_t *)vctx;
    int w_base = tid * 8;
    gf128_t qw[8];
    for (int i = 0; i < 8; i++) {
        const gf128_t *fp = g_frob_pow[w_base + i];
        __m512i acc = _mm512_setzero_si512();
        for (int k = 0; k < 128; k += 4)
            acc = _mm512_xor_si512(acc, gf128_mul_x4(_mm512_loadu_si512(&ctx->c_frob[k]), _mm512_loadu_si512(&fp[k])));
        qw[i] = gf128_hsum_x4(acc);
    }
    __m128i *row = ctx->q_byte_lut[tid];
    row[0] = _mm_setzero_si128();
    for (int bit = 0; bit < 8; bit++) {
        __m128i qb = _mm_loadu_si128((const __m128i *)qw[bit].w);
        int step = 1 << bit;
        for (int v = 0; v < step; v++) row[v + step] = _mm_xor_si128(row[v], qb);
    }
}

/* ============================================================================
 * STAGE O2: 33 KB 4K-UNALIASED L1D HALF-LUTs + 128-ELEM TILE (39 KB < 48 KiB!)
 * ============================================================================ */
typedef struct {
    const uint8_t *polys[N_POLYS];
    const gf128_t *eq_hi;
    const __m128i (*q_byte_lut)[LUT_STRIDE];
    gf128_t        lam1, lam2;
    gf128_t       *T_buf;
    gf128_t       *E_buf;
    gf128_t        p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} o2_ctx_t;

static inline __attribute__((always_inline)) __m128i apply_half_lut_u64(
    uint64_t w, const __m128i (* __restrict__ lut)[LUT_STRIDE]
) {
    __m128i a0 = _mm_xor_si128(lut[0][(uint8_t)w],         lut[1][(uint8_t)(w >> 8)]);
    __m128i a1 = _mm_xor_si128(lut[2][(uint8_t)(w >> 16)], lut[3][(uint8_t)(w >> 24)]);
    __m128i a2 = _mm_xor_si128(lut[4][(uint8_t)(w >> 32)], lut[5][(uint8_t)(w >> 40)]);
    __m128i a3 = _mm_xor_si128(lut[6][(uint8_t)(w >> 48)], lut[7][(uint8_t)(w >> 56)]);
    return _mm_xor_si128(_mm_xor_si128(a0, a1), _mm_xor_si128(a2, a3));
}

static void stage_o2_worker(int tid, int nt, void *vctx) {
    o2_ctx_t *ctx = (o2_ctx_t *)vctx;
    uint32_t per = N_OUTER / (uint32_t)nt;
    uint32_t v0 = (uint32_t)tid * per, v1 = v0 + per;

    const uint64_t * __restrict__ p0_64 = (const uint64_t *)ctx->polys[0];
    const uint64_t * __restrict__ p1_64 = (const uint64_t *)ctx->polys[1];
    const uint64_t * __restrict__ p2_64 = (const uint64_t *)ctx->polys[2];
    const uint64_t * __restrict__ eq_64 = (const uint64_t *)ctx->eq_hi;
    gf128_t * __restrict__ T_buf = ctx->T_buf;
    gf128_t * __restrict__ E_buf = ctx->E_buf;

    __m512i vlam1 = gf128_bcast_x4(ctx->lam1);
    __m512i vlam2 = gf128_bcast_x4(ctx->lam2);
    __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512(), acc2 = _mm512_setzero_si512();

    /* 128-elem tile: 3 x 2 KB (t0,t1,t2) + 33 KB unaliased half-LUT = 39 KB << 48 KiB L1D! */
    __m128i t0_tmp[128] __attribute__((aligned(64)));
    __m128i t1_tmp[128] __attribute__((aligned(64)));
    __m128i t2_tmp[128] __attribute__((aligned(64)));
    __m128i e_tmp[128]  __attribute__((aligned(64)));

    for (uint32_t blk = v0; blk < v1; blk += 128) {
        for (uint32_t i = 0; i < 128; i++) {
            uint32_t idx = (blk + i) * 2;
            t0_tmp[i] = apply_half_lut_u64(p0_64[idx], g_beta_byte_lut);
            t1_tmp[i] = apply_half_lut_u64(p1_64[idx], g_beta_byte_lut);
            t2_tmp[i] = apply_half_lut_u64(p2_64[idx], g_beta_byte_lut);
        }
        for (uint32_t i = 0; i < 128; i += 4) {
            __m128i m0[4], m1[4], m2[4];
            for (int k = 0; k < 4; k++) {
                uint32_t idx = (blk + i + k) * 2 + 1;
                m0[k] = _mm_xor_si128(t0_tmp[i + k], apply_half_lut_u64(p0_64[idx], g_beta_byte_lut + 8));
                m1[k] = _mm_xor_si128(t1_tmp[i + k], apply_half_lut_u64(p1_64[idx], g_beta_byte_lut + 8));
                m2[k] = _mm_xor_si128(t2_tmp[i + k], apply_half_lut_u64(p2_64[idx], g_beta_byte_lut + 8));
            }
            __m512i vm0 = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(m0[0]), m0[1], 1), m0[2], 2), m0[3], 3);
            __m512i vm1 = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(m1[0]), m1[1], 1), m1[2], 2), m1[3], 3);
            __m512i vm2 = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(m2[0]), m2[1], 1), m2[2], 2), m2[3], 3);
            __m512i vtot = _mm512_ternarylogic_epi64(vm0, gf128_mul_x4(vm1, vlam1), gf128_mul_x4(vm2, vlam2), 0x96);
            _mm512_store_si512(&t0_tmp[i], vtot);
            _mm512_storeu_si512(&T_buf[blk + i], vtot);
        }

        for (uint32_t i = 0; i < 128; i++)
            e_tmp[i] = apply_half_lut_u64(eq_64[(blk + i) * 2], ctx->q_byte_lut);

        for (uint32_t i = 0; i < 128; i += 8) {
            __m128i ev[8];
            for (int k = 0; k < 8; k++)
                ev[k] = _mm_xor_si128(e_tmp[i + k], apply_half_lut_u64(eq_64[(blk + i + k) * 2 + 1], ctx->q_byte_lut + 8));
            __m512i e_lo = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(ev[0]), ev[1], 1), ev[2], 2), ev[3], 3);
            __m512i e_hi = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(ev[4]), ev[5], 1), ev[6], 2), ev[7], 3);
            _mm512_storeu_si512(&E_buf[blk + i],     e_lo);
            _mm512_storeu_si512(&E_buf[blk + i + 4], e_hi);

            __m512i t_lo = _mm512_load_si512(&t0_tmp[i]);
            __m512i t_hi = _mm512_load_si512(&t0_tmp[i + 4]);
            __m512i t_ev, t_od, e_ev, e_od;
            deinterleave_x4(t_lo, t_hi, &t_ev, &t_od);
            deinterleave_x4(e_lo, e_hi, &e_ev, &e_od);
            acc0 = _mm512_xor_si512(acc0, gf128_mul_x4(t_ev, e_ev));
            acc1 = _mm512_xor_si512(acc1, gf128_mul_x4(t_od, e_od));
            acc2 = _mm512_xor_si512(acc2, gf128_mul_x4(_mm512_xor_si512(t_ev, t_od), _mm512_xor_si512(e_ev, e_od)));
        }
    }
    ctx->p_s0[tid] = gf128_hsum_x4(acc0);
    ctx->p_s1[tid] = gf128_hsum_x4(acc1);
    ctx->p_s2[tid] = gf128_hsum_x4(acc2);
}

/* Parallel Sumcheck Fold+Eval */
typedef struct {
    const gf128_t *T_in, *E_in;
    gf128_t       *T_out, *E_out;
    uint32_t       n_out;
    gf128_t        ch;
    int            do_eval;
    gf128_t        p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} sc_fold_ctx_t;

static void stage_sc_fold_worker(int tid, int nt, void *vctx) {
    sc_fold_ctx_t *ctx = (sc_fold_ctx_t *)vctx;
    uint32_t pairs = ctx->n_out >> 1;
    uint32_t p_per = pairs / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * p_per, p1 = (tid == nt - 1) ? pairs : p0 + p_per;

    __m512i vch = gf128_bcast_x4(ctx->ch);
    __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512(), acc2 = _mm512_setzero_si512();

    for (uint32_t p = p0; p < p1; p += 4) {
        uint32_t out_i = 2 * p;
        __m512i t_out[2], e_out[2];
        for (int half = 0; half < 2; half++) {
            uint32_t oi = out_i + half * 4, ii = 2 * oi;
            __m512i te, to, ee, eo;
            deinterleave_x4(_mm512_loadu_si512(&ctx->T_in[ii]), _mm512_loadu_si512(&ctx->T_in[ii + 4]), &te, &to);
            deinterleave_x4(_mm512_loadu_si512(&ctx->E_in[ii]), _mm512_loadu_si512(&ctx->E_in[ii + 4]), &ee, &eo);
            t_out[half] = _mm512_xor_si512(te, gf128_mul_x4(vch, _mm512_xor_si512(te, to)));
            e_out[half] = _mm512_xor_si512(ee, gf128_mul_x4(vch, _mm512_xor_si512(ee, eo)));
            _mm512_storeu_si512(&ctx->T_out[oi], t_out[half]);
            _mm512_storeu_si512(&ctx->E_out[oi], e_out[half]);
        }
        if (ctx->do_eval) {
            __m512i te, to, ee, eo;
            deinterleave_x4(t_out[0], t_out[1], &te, &to);
            deinterleave_x4(e_out[0], e_out[1], &ee, &eo);
            acc0 = _mm512_xor_si512(acc0, gf128_mul_x4(te, ee));
            acc1 = _mm512_xor_si512(acc1, gf128_mul_x4(to, eo));
            acc2 = _mm512_xor_si512(acc2, gf128_mul_x4(_mm512_xor_si512(te, to), _mm512_xor_si512(ee, eo)));
        }
    }
    ctx->p_s0[tid] = gf128_hsum_x4(acc0);
    ctx->p_s1[tid] = gf128_hsum_x4(acc1);
    ctx->p_s2[tid] = gf128_hsum_x4(acc2);
}

/* Parallel 16-Core GF(2^128) Additive NTT on T_folded (2^14 -> 2^16 = 1 MB F^(0)) */
typedef struct { const gf128_t *T_folded; gf128_t *F0; } f0_ntt_ctx_t;

static void stage_f0_ntt_worker(int tid, int nt, void *vctx) {
    (void)nt;
    f0_ntt_ctx_t *ctx = (f0_ntt_ctx_t *)vctx;
    uint32_t coset = (uint32_t)tid >> 2, quarter = (uint32_t)tid & 3u;
    uint32_t b13 = quarter >> 1, b12 = quarter & 1u;
    uint32_t x_base = (coset << 14) | (quarter << 12);

    gf128_t *dst = ctx->F0 + x_base;
    __m512i w13 = gf128_bcast_x4(iota16_gf128(g_what_flat[13][coset]));
    __m512i w12 = gf128_bcast_x4(iota16_gf128(g_what_flat[12][(coset << 1) | b13]));

    for (uint32_t j = 0; j < 4096; j += 4) {
        __m512i x0 = _mm512_loadu_si512(&ctx->T_folded[j]);
        __m512i x1 = _mm512_loadu_si512(&ctx->T_folded[j + 4096]);
        __m512i x2 = _mm512_loadu_si512(&ctx->T_folded[j + 8192]);
        __m512i x3 = _mm512_loadu_si512(&ctx->T_folded[j + 12288]);
        __m512i u0 = _mm512_xor_si512(x0, gf128_mul_x4(w13, x2)), v0 = _mm512_xor_si512(u0, x2);
        __m512i u1 = _mm512_xor_si512(x1, gf128_mul_x4(w13, x3)), v1 = _mm512_xor_si512(u1, x3);
        __m512i s0 = b13 ? v0 : u0, s1 = b13 ? v1 : u1;
        __m512i r0 = _mm512_xor_si512(s0, gf128_mul_x4(w12, s1)), r1 = _mm512_xor_si512(r0, s1);
        _mm512_storeu_si512(&dst[j], b12 ? r1 : r0);
    }

    for (int i = 11; i >= 2; i--) {
        uint32_t half = 1u << i, stride = half << 1;
        for (uint32_t blk = 0; blk < 4096; blk += stride) {
            __m512i vw = gf128_bcast_x4(iota16_gf128(g_what_flat[i][(x_base | blk) >> (i + 1)]));
            for (uint32_t j = 0; j < half; j += 4) {
                __m512i u = _mm512_loadu_si512(&dst[blk + j]);
                __m512i v = _mm512_loadu_si512(&dst[blk + j + half]);
                __m512i u2 = _mm512_xor_si512(u, gf128_mul_x4(vw, v));
                _mm512_storeu_si512(&dst[blk + j], u2);
                _mm512_storeu_si512(&dst[blk + j + half], _mm512_xor_si512(u2, v));
            }
        }
    }
    for (int i = 1; i >= 0; i--) {
        uint32_t half = 1u << i, stride = half << 1;
        for (uint32_t blk = 0; blk < 4096; blk += stride) {
            gf128_t w = iota16_gf128(g_what_flat[i][(x_base | blk) >> (i + 1)]);
            for (uint32_t j = 0; j < half; j++) {
                gf128_t u = dst[blk + j], v = dst[blk + j + half];
                gf128_t u2 = gf128_add(u, gf128_mul(w, v));
                dst[blk + j] = u2; dst[blk + j + half] = gf128_add(u2, v);
            }
        }
    }
}

/* Parallel FRI-Binius codeword fold */
typedef struct { const gf128_t *F_in; gf128_t *F_out; uint32_t n_out; int round_i; gf128_t z_i; } fri_fold_ctx_t;

static void stage_fri_fold_worker(int tid, int nt, void *vctx) {
    fri_fold_ctx_t *ctx = (fri_fold_ctx_t *)vctx;
    uint32_t per = ctx->n_out / (uint32_t)nt;
    uint32_t m0 = (uint32_t)tid * per, m1 = (tid == nt - 1) ? ctx->n_out : m0 + per;
    int ri = ctx->round_i;
    __m512i vz = gf128_bcast_x4(ctx->z_i);

    for (uint32_t m = m0; m < m1; m += 4) {
        __m512i f0, f1;
        deinterleave_x4(_mm512_loadu_si512(&ctx->F_in[2 * m]), _mm512_loadu_si512(&ctx->F_in[2 * m + 4]), &f0, &f1);
        __m128i w0 = iota16_fast(g_what_flat[ri][m + 0]);
        __m128i w1 = iota16_fast(g_what_flat[ri][m + 1]);
        __m128i w2 = iota16_fast(g_what_flat[ri][m + 2]);
        __m128i w3 = iota16_fast(g_what_flat[ri][m + 3]);
        __m512i vw = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(w0), w1, 1), w2, 2), w3, 3);
        __m512i p_odd  = _mm512_xor_si512(f0, f1);
        __m512i p_even = _mm512_xor_si512(f0, gf128_mul_x4(vw, p_odd));
        _mm512_storeu_si512(&ctx->F_out[m], _mm512_xor_si512(p_even, gf128_mul_x4(vz, _mm512_xor_si512(p_even, p_odd))));
    }
}

/* Parallel 16-core FRI Arity-4 Merkle commit */
typedef struct { const gf128_t *F_layer; uint8_t (*tree)[32]; uint32_t n_leaves; } fri_mc_ctx_t;

static void stage_fri_mc_worker(int tid, int nt, void *vctx) {
    fri_mc_ctx_t *ctx = (fri_mc_ctx_t *)vctx;
    uint32_t per = ctx->n_leaves / (uint32_t)nt;
    uint32_t l0 = (uint32_t)tid * per;
    const __m512i cv_init[8] = {
        _mm512_set1_epi32((int)B3_IV0), _mm512_set1_epi32((int)B3_IV1),
        _mm512_set1_epi32((int)B3_IV2), _mm512_set1_epi32((int)B3_IV3),
        _mm512_set1_epi32((int)B3_IV4), _mm512_set1_epi32((int)B3_IV5),
        _mm512_set1_epi32((int)B3_IV6), _mm512_set1_epi32((int)B3_IV7)
    };
    uint8_t (*leaves)[32] = ctx->tree + ctx->n_leaves;
    for (uint32_t L = l0; L < l0 + per; L += 16) {
        __m512i raw[16], m[16], res[8];
        for (int k = 0; k < 16; k++) raw[k] = _mm512_loadu_si512((const void *)(ctx->F_layer + 4 * (L + k)));
        transpose_16x16_u32(raw, m);
        b3_compress_16x_full_out32(cv_init, m, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, res);
        store_cv16_aos(res, leaves + L);
    }
    uint32_t lvl_off = ctx->n_leaves >> 1, base_i = l0 >> 1, cnt = per >> 1;
    while (cnt >= 1) {
        if (cnt >= 16) {
            for (uint32_t i = 0; i < cnt; i += 16)
                b3_hash_parents_16x(ctx->tree + 2 * (lvl_off + base_i + i), ctx->tree + lvl_off + base_i + i);
        } else {
            for (uint32_t i = 0; i < cnt; i++)
                b3_hash_parent_scalar(ctx->tree[2 * (lvl_off + base_i + i)],
                                      ctx->tree[2 * (lvl_off + base_i + i) + 1],
                                      ctx->tree[lvl_off + base_i + i]);
        }
        lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
    }
}

static void fri_merkle_commit(const gf128_t *F_layer, uint32_t n_elems, uint8_t (*tree)[32], int nt) {
    uint32_t n_leaves = n_elems >> 2;
    if (n_leaves >= 512) {
        fri_mc_ctx_t mc = { F_layer, tree, n_leaves };
        pool_run(nt, stage_fri_mc_worker, &mc);
        for (uint32_t lvl = 8; lvl >= 1; lvl >>= 1)
            for (uint32_t i = 0; i < lvl; i++)
                b3_hash_parent_scalar(tree[2 * (lvl + i)], tree[2 * (lvl + i) + 1], tree[lvl + i]);
        return;
    }
    const __m512i cv_init[8] = {
        _mm512_set1_epi32((int)B3_IV0), _mm512_set1_epi32((int)B3_IV1),
        _mm512_set1_epi32((int)B3_IV2), _mm512_set1_epi32((int)B3_IV3),
        _mm512_set1_epi32((int)B3_IV4), _mm512_set1_epi32((int)B3_IV5),
        _mm512_set1_epi32((int)B3_IV6), _mm512_set1_epi32((int)B3_IV7)
    };
    uint8_t (*leaves)[32] = tree + n_leaves;
    if (n_leaves >= 16) {
        for (uint32_t L = 0; L < n_leaves; L += 16) {
            __m512i raw[16], m[16], res[8];
            for (int k = 0; k < 16; k++) raw[k] = _mm512_loadu_si512((const void *)(F_layer + 4 * (L + k)));
            transpose_16x16_u32(raw, m);
            b3_compress_16x_full_out32(cv_init, m, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, res);
            store_cv16_aos(res, leaves + L);
        }
    } else {
        for (uint32_t L = 0; L < n_leaves; L++)
            b3_hash_leaf64_scalar((const uint8_t *)(F_layer + 4 * L), leaves[L]);
    }
    merkle_build_from_leaves(tree, n_leaves);
}

/* ============================================================================
 * PROOF & INDEPENDENT VERIFIER
 * ============================================================================ */
typedef struct {
    uint32_t leaf_idx0;
    uint8_t  leaf0[N_CHUNKS][2][128];
    uint8_t  path0[15][32];
    gf128_t  fri_leaf[FRI_COMMIT_ROUNDS][4];
    uint8_t  fri_path[FRI_COMMIT_ROUNDS][13][32];
} fri_query_t;

typedef struct {
    uint8_t  commit_root[32];
    gf128_t  eval_pt[LOG_BITS];
    gf128_t  claimed_y[N_POLYS];
    gf128_t  s_partial[N_POLYS][128];
    gf128_t  sc_s0[LOG_OUTER], sc_s1[LOG_OUTER], sc_s2[LOG_OUTER];
    uint8_t  fri_roots[FRI_COMMIT_ROUNDS][32];
    gf128_t  F11[32];
    int      n_queries;
    fri_query_t queries[MAX_QUERIES];
} fri_binius_proof_t;

static const uint32_t FRI_N_LEAVES[FRI_COMMIT_ROUNDS] = { 8192, 2048, 512, 128, 32 };
static const int      FRI_DEPTH[FRI_COMMIT_ROUNDS]    = {   13,   11,   9,   7,  5 };

static void hash_initial_leaf_scalar(const uint8_t leaf0[N_CHUNKS][2][128], uint8_t out[32]) {
    uint32_t cv[8] = {B3_IV0, B3_IV1, B3_IV2, B3_IV3, B3_IV4, B3_IV5, B3_IV6, B3_IV7};
    uint32_t m[16], o[16];
    for (int c = 0; c < N_CHUNKS; c++) {
        const uint8_t *blks[4] = { leaf0[c][0], leaf0[c][0] + 64, leaf0[c][1], leaf0[c][1] + 64 };
        for (int k = 0; k < 4; k++) {
            uint32_t fl = (c == 0 && k == 0) ? B3_CHUNK_START
                        : (c == N_CHUNKS - 1 && k == 3) ? (B3_CHUNK_END | B3_ROOT) : 0;
            memcpy(m, blks[k], 64); b3_compress_scalar(cv, m, 0, 64, fl, o); memcpy(cv, o, 32);
        }
    }
    memcpy(out, cv, 32);
}

static int verify_merkle_path(const uint8_t leaf_hash[32], uint32_t idx,
                              const uint8_t (*path)[32], int depth,
                              const uint8_t expected_root[32]) {
    uint8_t cur[32]; memcpy(cur, leaf_hash, 32);
    for (int d = 0; d < depth; d++) {
        if ((idx >> d) & 1u) b3_hash_parent_scalar(path[d], cur, cur);
        else                 b3_hash_parent_scalar(cur, path[d], cur);
    }
    return memcmp(cur, expected_root, 32) == 0;
}

static gf128_t combine_initial_leaf_point(
    const uint8_t leaf0[N_CHUNKS][2][128], int pt_parity,
    gf128_t lam1, gf128_t lam2, const gf128_t eq_row[16]
) {
    gf128_t lams[3] = { gf128_one(), lam1, lam2 }, acc = gf128_zero();
    for (int c = 0; c < N_CHUNKS; c++) {
        int m = c >> 1, row_base = (c & 1) * 8;
        const uint8_t *lo = leaf0[c][pt_parity], *hi = leaf0[c][pt_parity] + 64;
        for (int r_off = 0; r_off < 8; r_off++) {
            uint8_t raw16[16];
            for (int j = 0; j < 8; j++) { raw16[2 * j] = lo[8 * r_off + j]; raw16[2 * j + 1] = hi[8 * r_off + j]; }
            gf128_t val; _mm_storeu_si128((__m128i *)val.w, phi_16bytes(raw16));
            acc = gf128_add(acc, gf128_mul(gf128_mul(lams[m], eq_row[row_base + r_off]), val));
        }
    }
    return acc;
}

static inline gf128_t fri_fold_pair_scalar(gf128_t f0, gf128_t f1, int round_i, uint32_t pair_idx, gf128_t z) {
    gf128_t w = iota16_gf128(g_what_flat[round_i][pair_idx]);
    gf128_t p_odd  = gf128_add(f0, f1);
    gf128_t p_even = gf128_add(f0, gf128_mul(w, p_odd));
    return gf128_add(p_even, gf128_mul(z, gf128_add(p_even, p_odd)));
}

static int fri_binius_verify(const fri_binius_proof_t *pf, int *err_code) {
    fs_t fs; fs_init(&fs, "FRI-BINIUS-PCS-V1");
    fs_absorb(&fs, pf->commit_root, 32);
    fs_absorb(&fs, pf->eval_pt, sizeof(pf->eval_pt));
    fs_absorb(&fs, pf->claimed_y, sizeof(pf->claimed_y));

    gf128_t eq_lo[128]; gf128_build_eq_table_lsb(pf->eval_pt, 7, eq_lo);
    for (int m = 0; m < N_POLYS; m++) {
        gf128_t chk = gf128_zero();
        for (int u = 0; u < 128; u++) chk = gf128_add(chk, gf128_mul(pf->s_partial[m][u], eq_lo[u]));
        if (!gf128_eq(chk, pf->claimed_y[m])) { *err_code = 1; return 0; }
    }

    fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));
    gf128_t lam = fs_squeeze_gf128(&fs, 1), lam2 = gf128_mul(lam, lam), alpha = fs_squeeze_gf128(&fs, 2);

    gf128_t c_frob[128], q_w[128];
    c_frob[0] = gf128_one();
    for (int k = 1; k < 128; k++) c_frob[k] = gf128_mul(c_frob[k - 1], alpha);
    for (int w = 0; w < 128; w++) {
        __m512i acc = _mm512_setzero_si512();
        for (int k = 0; k < 128; k += 4)
            acc = _mm512_xor_si512(acc, gf128_mul_x4(_mm512_loadu_si512(&c_frob[k]), _mm512_loadu_si512(&g_frob_pow[w][k])));
        q_w[w] = gf128_hsum_x4(acc);
    }

    gf128_t y_rs = gf128_zero(), lams[3] = { gf128_one(), lam, lam2 };
    for (int m = 0; m < N_POLYS; m++) {
        gf128_t m_acc = gf128_zero();
        for (int w = 0; w < 128; w++) {
            gf128_t s_hat = gf128_zero();
            for (int u = 0; u < 128; u++)
                if ((pf->s_partial[m][u].w[w >> 5] >> (w & 31)) & 1u) s_hat = gf128_add(s_hat, g_beta[u]);
            m_acc = gf128_add(m_acc, gf128_mul(s_hat, q_w[w]));
        }
        y_rs = gf128_add(y_rs, gf128_mul(lams[m], m_acc));
    }

    gf128_t claim = y_rs, z_all[LOG_OUTER];
    int fri_root_idx = 0;
    for (int r = 0; r < LOG_OUTER; r++) {
        gf128_t s0 = pf->sc_s0[r], s1 = pf->sc_s1[r], s2 = pf->sc_s2[r];
        if (!gf128_eq(gf128_add(s0, s1), claim)) { *err_code = 10 + r; return 0; }
        gf128_t msg[3] = {s0, s1, s2}; fs_absorb(&fs, msg, sizeof(msg));
        gf128_t z = fs_squeeze_gf128(&fs, 100u + (uint32_t)r);
        z_all[r] = z;
        claim = gf128_add(s0, gf128_add(gf128_mul(z, gf128_add(gf128_add(s0, s1), s2)), gf128_mul(gf128_sq(z), s2)));
        if (r >= 4 && ((r - 4) % 2 == 0) && fri_root_idx < FRI_COMMIT_ROUNDS)
            fs_absorb(&fs, pf->fri_roots[fri_root_idx++], 32);
    }
    fs_absorb(&fs, pf->F11, sizeof(pf->F11));

    const gf128_t *z_col = z_all + LOG_INTERLEAVE;
    gf128_t f12[16], f13[8], f14[4];
    for (uint32_t m = 0; m < 16; m++) f12[m] = fri_fold_pair_scalar(pf->F11[2 * m], pf->F11[2 * m + 1], 11, m, z_col[11]);
    for (uint32_t m = 0; m < 8; m++)  f13[m] = fri_fold_pair_scalar(f12[2 * m], f12[2 * m + 1], 12, m, z_col[12]);
    for (uint32_t m = 0; m < 4; m++)  f14[m] = fri_fold_pair_scalar(f13[2 * m], f13[2 * m + 1], 13, m, z_col[13]);

    gf128_t c_final = f14[0];
    for (int k = 1; k < 4; k++) if (!gf128_eq(f14[k], c_final)) { *err_code = 40 + k; return 0; }

    gf128_t r_cur[LOG_OUTER]; memcpy(r_cur, pf->eval_pt + 7, sizeof(r_cur));
    gf128_t E_at_z = gf128_zero();
    for (int k = 0; k < 128; k++) {
        gf128_t eq_prod = gf128_one();
        for (int j = 0; j < LOG_OUTER; j++)
            eq_prod = gf128_mul(eq_prod, gf128_add(gf128_one(), gf128_add(r_cur[j], z_all[j])));
        E_at_z = gf128_add(E_at_z, gf128_mul(c_frob[k], eq_prod));
        for (int j = 0; j < LOG_OUTER; j++) r_cur[j] = gf128_sq(r_cur[j]);
    }
    if (!gf128_eq(claim, gf128_mul(c_final, E_at_z))) { *err_code = 50; return 0; }

    gf128_t eq_row[16]; gf128_build_eq_table_lsb(z_all, LOG_INTERLEAVE, eq_row);
    for (int q = 0; q < pf->n_queries; q++) {
        uint32_t expected_idx = fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        const fri_query_t *qr = &pf->queries[q];
        if (qr->leaf_idx0 != expected_idx) { *err_code = 60; return 0; }
        uint8_t lh[32]; hash_initial_leaf_scalar(qr->leaf0, lh);
        if (!verify_merkle_path(lh, expected_idx, qr->path0, 15, pf->commit_root)) { *err_code = 61; return 0; }

        gf128_t f0_ev = combine_initial_leaf_point(qr->leaf0, 0, lam, lam2, eq_row);
        gf128_t f0_od = combine_initial_leaf_point(qr->leaf0, 1, lam, lam2, eq_row);
        gf128_t cur_val = fri_fold_pair_scalar(f0_ev, f0_od, 0, expected_idx, z_col[0]);
        uint32_t cur_idx = expected_idx;

        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp_idx = cur_idx >> 2, pos = cur_idx & 3u;
            uint8_t flh[32]; b3_hash_leaf64_scalar((const uint8_t *)qr->fri_leaf[r], flh);
            if (!verify_merkle_path(flh, grp_idx, qr->fri_path[r], FRI_DEPTH[r], pf->fri_roots[r])) { *err_code = 70 + r; return 0; }
            if (!gf128_eq(qr->fri_leaf[r][pos], cur_val)) { *err_code = 80 + r; return 0; }
            int ri1 = 2 * r + 1, ri2 = 2 * r + 2;
            gf128_t m0 = fri_fold_pair_scalar(qr->fri_leaf[r][0], qr->fri_leaf[r][1], ri1, 2 * grp_idx + 0, z_col[ri1]);
            gf128_t m1 = fri_fold_pair_scalar(qr->fri_leaf[r][2], qr->fri_leaf[r][3], ri1, 2 * grp_idx + 1, z_col[ri1]);
            cur_val = fri_fold_pair_scalar(m0, m1, ri2, grp_idx, z_col[ri2]);
            cur_idx = grp_idx;
        }
        if (!gf128_eq(cur_val, pf->F11[cur_idx])) { *err_code = 90; return 0; }
    }
    *err_code = 0; return 1;
}

static gf128_t cpu_eval_packed_mle(const uint32_t *bits, int log_n, const gf128_t *ch) {
    int n_lo = log_n / 2, n_hi = log_n - n_lo;
    size_t sz_lo = 1ULL << n_lo, sz_hi = 1ULL << n_hi;
    gf128_t *eq_lo = (gf128_t *)malloc(sz_lo * sizeof(gf128_t));
    gf128_t *eq_hi = (gf128_t *)malloc(sz_hi * sizeof(gf128_t));
    gf128_build_eq_table_lsb(ch, n_lo, eq_lo);
    gf128_build_eq_table_lsb(ch + n_lo, n_hi, eq_hi);
    gf128_t total = gf128_zero();
    for (size_t hi = 0; hi < sz_hi; hi++) {
        gf128_t acc = gf128_zero();
        size_t base = hi << n_lo;
        for (size_t lo = 0; lo < sz_lo; lo++) {
            size_t idx = base + lo;
            if ((bits[idx >> 5] >> (idx & 31)) & 1u) acc = gf128_add(acc, eq_lo[lo]);
        }
        total = gf128_add(total, gf128_mul(acc, eq_hi[hi]));
    }
    free(eq_lo); free(eq_hi); return total;
}

static size_t estimate_pruned_proof_bytes(int n_queries) {
    size_t fixed = 32 + sizeof(gf128_t) * (LOG_BITS + N_POLYS + N_POLYS * 128 + LOG_OUTER * 2 + 32)
                 + 32 * FRI_COMMIT_ROUNDS + 32 * (1u << MERKLE_CAP_LOG) * 5;
    size_t path_hashes = (15 - MERKLE_CAP_LOG) + (13 - MERKLE_CAP_LOG) + (11 - MERKLE_CAP_LOG)
                       + (9 - MERKLE_CAP_LOG) + (7 - MERKLE_CAP_LOG);
    return fixed + (size_t)n_queries * (1536 + 5 * 48 + path_hashes * 32);
}

int main(int argc, char **argv) {
    int nt = 16, n_queries = 100, n_iters = 20;
    if (argc > 1) nt = atoi(argv[1]);
    if (argc > 2) n_queries = atoi(argv[2]);
    if (argc > 3) n_iters = atoi(argv[3]);
    nt = 16;
    if (n_queries > MAX_QUERIES) n_queries = MAX_QUERIES;

    printf("===========================================================================\n");
    printf("  ALIEN-SPEED FRI-BINIUS PCS v6 (USE_NT_STORE=%d | %d queries | %d runs)\n", USE_NT_STORE, n_queries, n_iters);
    printf("===========================================================================\n");

    init_algebra_tables();
    pool_init(nt);

    uint32_t *polys[N_POLYS];
    for (int m = 0; m < N_POLYS; m++) {
        if (posix_memalign((void **)&polys[m], 64, N_BYTES_POLY) != 0) abort();
        uint64_t st = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)(m + 1) * 0xbf58476d1ce4e5b9ULL);
        uint64_t *p64 = (uint64_t *)polys[m];
        for (size_t i = 0; i < N_BYTES_POLY / 8; i++) {
            st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
            p64[i] = st * 0x2545F4914F6CDD1DULL;
        }
    }

    commit_ctx_t cctx; memset(&cctx, 0, sizeof(cctx));
    for (int m = 0; m < N_POLYS; m++) cctx.polys[m] = (const uint8_t *)polys[m];
    for (int c = 0; c < N_CHUNKS; c++) {
        if (posix_memalign((void **)&cctx.cw_lo[c], 4096, N_RS * 64) != 0) abort();
        if (posix_memalign((void **)&cctx.cw_hi[c], 4096, N_RS * 64) != 0) abort();
        memset(cctx.cw_lo[c], 0, N_RS * 64); memset(cctx.cw_hi[c], 0, N_RS * 64);
    }
    if (posix_memalign((void **)&cctx.tree0, 64, (2 * N_LEAVES0) * 32) != 0) abort();

    gf128_t *eq_hi = NULL, *T_a = NULL, *T_b = NULL, *E_a = NULL, *E_b = NULL, *F_buf[15];
    uint8_t (*fri_trees[FRI_COMMIT_ROUNDS])[32];
    if (posix_memalign((void **)&eq_hi, 64, N_OUTER * 16) != 0) abort();
    if (posix_memalign((void **)&T_a,   64, N_OUTER * 16) != 0) abort();
    if (posix_memalign((void **)&T_b,   64, (N_OUTER >> 1) * 16) != 0) abort();
    if (posix_memalign((void **)&E_a,   64, N_OUTER * 16) != 0) abort();
    if (posix_memalign((void **)&E_b,   64, (N_OUTER >> 1) * 16) != 0) abort();
    for (int i = 0; i <= 14; i++) {
        size_t cnt = (size_t)N_RS >> i; if (cnt < 4) cnt = 4;
        if (posix_memalign((void **)&F_buf[i], 64, cnt * 16) != 0) abort();
    }
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++)
        if (posix_memalign((void **)&fri_trees[r], 64, (2 * FRI_N_LEAVES[r]) * 32) != 0) abort();

    __m128i (*q_byte_lut)[LUT_STRIDE] = NULL;
    if (posix_memalign((void **)&q_byte_lut, 64, 16 * LUT_STRIDE * 16) != 0) abort();
    fri_binius_proof_t *pf = (fri_binius_proof_t *)calloc(1, sizeof(fri_binius_proof_t));

    fs_t rng; fs_init(&rng, "EVAL-POINT-SEED");
    for (int i = 0; i < LOG_BITS; i++) pf->eval_pt[i] = fs_squeeze_gf128(&rng, (uint32_t)i);
    for (int m = 0; m < N_POLYS; m++) pf->claimed_y[m] = cpu_eval_packed_mle(polys[m], LOG_BITS, pf->eval_pt);

    double best_commit = 1e9, best_open = 1e9, best_total = 1e9;
    double b_o1 = 0, b_q = 0, b_o2 = 0, b_sc = 0, b_f0 = 0, b_fri = 0, b_qr = 0;
    double c_top = 0, c_l2 = 0, c_l1 = 0, c_b3s = 0, c_tr = 0;

    for (int iter = 0; iter < n_iters; iter++) {
        double t0 = now_sec();
        pool_run(nt, commit_fused_worker, &cctx);
        for (uint32_t lvl = 8; lvl >= 1; lvl >>= 1)
            for (uint32_t i = 0; i < lvl; i++)
                b3_hash_parent_scalar(cctx.tree0[2 * (lvl + i)], cctx.tree0[2 * (lvl + i) + 1], cctx.tree0[lvl + i]);
        memcpy(pf->commit_root, cctx.tree0[1], 32);
        double t1 = now_sec();

        fs_t fs; fs_init(&fs, "FRI-BINIUS-PCS-V1");
        fs_absorb(&fs, pf->commit_root, 32);
        fs_absorb(&fs, pf->eval_pt, sizeof(pf->eval_pt));
        fs_absorb(&fs, pf->claimed_y, sizeof(pf->claimed_y));

        double to1 = now_sec();
        gf128_t eq_lo8[256], eq_hi10[1024];
        gf128_build_eq_table_lsb(pf->eval_pt + 7, 8, eq_lo8);
        gf128_build_eq_table_lsb(pf->eval_pt + 15, 10, eq_hi10);
        o1_ctx_t o1c;
        for (int m = 0; m < N_POLYS; m++) o1c.polys[m] = (const uint8_t *)polys[m];
        o1c.eq_lo8 = eq_lo8; o1c.eq_hi10 = eq_hi10; o1c.eq_hi = eq_hi;
        pool_run(nt, stage_o1_worker, &o1c);

        memset(pf->s_partial, 0, sizeof(pf->s_partial));
        for (int t = 0; t < nt; t++)
            for (int m = 0; m < N_POLYS; m++)
                for (int u = 0; u < 128; u++)
                    pf->s_partial[m][u] = gf128_add(pf->s_partial[m][u], o1c.partial_s[t][m][u]);
        fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));
        gf128_t lam = fs_squeeze_gf128(&fs, 1), lam2 = gf128_mul(lam, lam), alpha = fs_squeeze_gf128(&fs, 2);
        double to1b = now_sec();

        gf128_t c_frob[128]; c_frob[0] = gf128_one();
        for (int k = 1; k < 128; k++) c_frob[k] = gf128_mul(c_frob[k - 1], alpha);
        qbuild_ctx_t qbc = { c_frob, q_byte_lut };
        pool_run(nt, stage_qbuild_worker, &qbc);
        double to2 = now_sec();

        o2_ctx_t o2c;
        for (int m = 0; m < N_POLYS; m++) o2c.polys[m] = (const uint8_t *)polys[m];
        o2c.eq_hi = eq_hi; o2c.q_byte_lut = q_byte_lut;
        o2c.lam1 = lam; o2c.lam2 = lam2; o2c.T_buf = T_a; o2c.E_buf = E_a;
        pool_run(nt, stage_o2_worker, &o2c);

        gf128_t s0 = gf128_zero(), s1 = gf128_zero(), s2 = gf128_zero();
        for (int t = 0; t < nt; t++) {
            s0 = gf128_add(s0, o2c.p_s0[t]); s1 = gf128_add(s1, o2c.p_s1[t]); s2 = gf128_add(s2, o2c.p_s2[t]);
        }
        pf->sc_s0[0] = s0; pf->sc_s1[0] = s1; pf->sc_s2[0] = s2;
        gf128_t msg0[3] = {s0, s1, s2}; fs_absorb(&fs, msg0, sizeof(msg0));
        gf128_t z_all[LOG_OUTER]; z_all[0] = fs_squeeze_gf128(&fs, 100);
        double to3 = now_sec();

        gf128_t *T_cur = T_a, *T_nxt = T_b, *E_cur = E_a, *E_nxt = E_b;
        uint32_t cur_n = N_OUTER;
        for (int r = 1; r <= LOG_INTERLEAVE; r++) {
            cur_n >>= 1;
            sc_fold_ctx_t fc = { .T_in = T_cur, .E_in = E_cur, .T_out = T_nxt, .E_out = E_nxt,
                                 .n_out = cur_n, .ch = z_all[r - 1], .do_eval = 1 };
            pool_run(nt, stage_sc_fold_worker, &fc);
            gf128_t rs0 = gf128_zero(), rs1 = gf128_zero(), rs2 = gf128_zero();
            for (int t = 0; t < nt; t++) {
                rs0 = gf128_add(rs0, fc.p_s0[t]); rs1 = gf128_add(rs1, fc.p_s1[t]); rs2 = gf128_add(rs2, fc.p_s2[t]);
            }
            pf->sc_s0[r] = rs0; pf->sc_s1[r] = rs1; pf->sc_s2[r] = rs2;
            gf128_t rmsg[3] = {rs0, rs1, rs2}; fs_absorb(&fs, rmsg, sizeof(rmsg));
            z_all[r] = fs_squeeze_gf128(&fs, 100u + (uint32_t)r);
            gf128_t *tmp = T_cur; T_cur = T_nxt; T_nxt = tmp;
            tmp = E_cur; E_cur = E_nxt; E_nxt = tmp;
        }
        double to4 = now_sec();

        f0_ntt_ctx_t f0c = { T_cur, F_buf[0] };
        pool_run(nt, stage_f0_ntt_worker, &f0c);
        double to5 = now_sec();

        int fri_root_idx = 0;
        for (int i = 0; i < LOG_K; i++) {
            int r = LOG_INTERLEAVE + i;
            gf128_t zi = z_all[r];
            uint32_t f_nout = N_RS >> (i + 1);
            if (f_nout >= 1024) {
                fri_fold_ctx_t ffc = { F_buf[i], F_buf[i + 1], f_nout, i, zi };
                pool_run(nt, stage_fri_fold_worker, &ffc);
            } else {
                for (uint32_t m = 0; m < f_nout; m++)
                    F_buf[i + 1][m] = fri_fold_pair_scalar(F_buf[i][2 * m], F_buf[i][2 * m + 1], i, m, zi);
            }
            if ((i % 2 == 0) && fri_root_idx < FRI_COMMIT_ROUNDS) {
                fri_merkle_commit(F_buf[i + 1], f_nout, fri_trees[fri_root_idx], nt);
                memcpy(pf->fri_roots[fri_root_idx], fri_trees[fri_root_idx][1], 32);
                fs_absorb(&fs, pf->fri_roots[fri_root_idx], 32);
                fri_root_idx++;
            }
            if (r + 1 < LOG_OUTER) {
                cur_n >>= 1;
                gf128_t rs0 = gf128_zero(), rs1 = gf128_zero(), rs2 = gf128_zero();
                if (cur_n >= 512) {
                    sc_fold_ctx_t fc = { .T_in = T_cur, .E_in = E_cur, .T_out = T_nxt, .E_out = E_nxt,
                                         .n_out = cur_n, .ch = zi, .do_eval = 1 };
                    pool_run(nt, stage_sc_fold_worker, &fc);
                    for (int t = 0; t < nt; t++) {
                        rs0 = gf128_add(rs0, fc.p_s0[t]); rs1 = gf128_add(rs1, fc.p_s1[t]); rs2 = gf128_add(rs2, fc.p_s2[t]);
                    }
                } else {
                    for (uint32_t j = 0; j < cur_n; j++) {
                        gf128_t te = T_cur[2 * j], to = T_cur[2 * j + 1];
                        gf128_t ee = E_cur[2 * j], eo = E_cur[2 * j + 1];
                        T_nxt[j] = gf128_add(te, gf128_mul(zi, gf128_add(te, to)));
                        E_nxt[j] = gf128_add(ee, gf128_mul(zi, gf128_add(ee, eo)));
                    }
                    for (uint32_t p = 0; p < cur_n / 2; p++) {
                        gf128_t te = T_nxt[2 * p], to = T_nxt[2 * p + 1];
                        gf128_t ee = E_nxt[2 * p], eo = E_nxt[2 * p + 1];
                        rs0 = gf128_add(rs0, gf128_mul(te, ee));
                        rs1 = gf128_add(rs1, gf128_mul(to, eo));
                        rs2 = gf128_add(rs2, gf128_mul(gf128_add(te, to), gf128_add(ee, eo)));
                    }
                }
                pf->sc_s0[r + 1] = rs0; pf->sc_s1[r + 1] = rs1; pf->sc_s2[r + 1] = rs2;
                gf128_t rmsg[3] = {rs0, rs1, rs2}; fs_absorb(&fs, rmsg, sizeof(rmsg));
                z_all[r + 1] = fs_squeeze_gf128(&fs, 100u + (uint32_t)(r + 1));
                gf128_t *tmp = T_cur; T_cur = T_nxt; T_nxt = tmp;
                tmp = E_cur; E_cur = E_nxt; E_nxt = tmp;
            }
        }
        memcpy(pf->F11, F_buf[11], sizeof(pf->F11));
        fs_absorb(&fs, pf->F11, sizeof(pf->F11));
        double to6 = now_sec();

        pf->n_queries = n_queries;
        for (int q = 0; q < n_queries; q++) {
            uint32_t idx = fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
            fri_query_t *qr = &pf->queries[q]; qr->leaf_idx0 = idx;
            for (int c = 0; c < N_CHUNKS; c++) {
                memcpy(qr->leaf0[c][0] + 0,  &cctx.cw_lo[c][2 * idx + 0], 64);
                memcpy(qr->leaf0[c][0] + 64, &cctx.cw_hi[c][2 * idx + 0], 64);
                memcpy(qr->leaf0[c][1] + 0,  &cctx.cw_lo[c][2 * idx + 1], 64);
                memcpy(qr->leaf0[c][1] + 64, &cctx.cw_hi[c][2 * idx + 1], 64);
            }
            uint32_t node = N_LEAVES0 + idx;
            for (int d = 0; d < 15; d++) { memcpy(qr->path0[d], cctx.tree0[node ^ 1u], 32); node >>= 1; }
            uint32_t cur_idx = idx;
            for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
                uint32_t grp = cur_idx >> 2;
                memcpy(qr->fri_leaf[r], F_buf[2 * r + 1] + 4 * grp, 64);
                uint32_t fnode = FRI_N_LEAVES[r] + grp;
                for (int d = 0; d < FRI_DEPTH[r]; d++) { memcpy(qr->fri_path[r][d], fri_trees[r][fnode ^ 1u], 32); fnode >>= 1; }
                cur_idx = grp;
            }
        }
        double t2 = now_sec();

        double commit_ms = (t1 - t0) * 1e3, open_ms = (t2 - t1) * 1e3, total_ms = (t2 - t0) * 1e3;
        if (total_ms < best_total) {
            best_total = total_ms; best_commit = commit_ms; best_open = open_ms;
            b_o1 = (to1b - to1) * 1e3; b_q = (to2 - to1b) * 1e3; b_o2 = (to3 - to2) * 1e3;
            b_sc = (to4 - to3) * 1e3; b_f0 = (to5 - to4) * 1e3; b_fri = (to6 - to5) * 1e3; b_qr = (t2 - to6) * 1e3;
            c_top = cctx.t_top2; c_l2 = cctx.t_l2; c_l1 = cctx.t_l1;
            c_b3s = cctx.t_b3s; c_tr = cctx.t_tree;
        }
    }

    int err = 0;
    double tv0 = now_sec();
    int ok = fri_binius_verify(pf, &err);
    double tv1 = now_sec();
    printf("[VERIFY] Independent %dq check: %s (err=%d, %.3f ms)\n", n_queries, ok ? "PASS" : "FAIL", err, (tv1 - tv0) * 1e3);
    if (!ok) return 1;

    int bad = 0;
    pf->claimed_y[0].w[0] ^= 1u; bad |= fri_binius_verify(pf, &err); pf->claimed_y[0].w[0] ^= 1u;
    pf->queries[0].leaf0[2][1][17] ^= 4; bad |= fri_binius_verify(pf, &err); pf->queries[0].leaf0[2][1][17] ^= 4;
    pf->queries[0].fri_leaf[1][2].w[1] ^= 0x8000u; bad |= fri_binius_verify(pf, &err); pf->queries[0].fri_leaf[1][2].w[1] ^= 0x8000u;
    pf->s_partial[1][42].w[2] ^= 1u; bad |= fri_binius_verify(pf, &err); pf->s_partial[1][42].w[2] ^= 1u;
    pf->F11[7].w[0] ^= 1u; bad |= fri_binius_verify(pf, &err); pf->F11[7].w[0] ^= 1u;
    printf("[TAMPER] All 5 adversarial 1-bit tamper tests: %s\n", !bad ? "5/5 REJECTED (PASS)" : "FAIL!");
    if (bad) return 1;

    printf("  [COMMIT] TOTAL: %6.3f ms  (%.2f GB/s codeword!)\n", best_commit, 48.0 / best_commit);
    printf("             Top2=%.3f | L2_NTT=%.3f | L1_NTT=%.3f | B3+Store=%.3f | Tree=%.3f\n",
           c_top, c_l2, c_l1, c_b3s, c_tr);
    printf("  [OPEN]   TOTAL: %6.3f ms\n", best_open);
    printf("             O1_s=%.3f | Q_LUT=%.3f | O2_R0=%.3f | O3_SC=%.3f | O4_F0=%.3f | O5_FRI=%.3f | O6_Q=%.3f\n",
           b_o1, b_q, b_o2, b_sc, b_f0, b_fri, b_qr);
    printf("  -------------------------------------------------------------------------\n");
    printf("  TOTAL FRI-BINIUS PCS (COMMIT + OPEN): %6.3f ms | Verify: %.3f ms | Proof: %.1f KB (64q) / %.1f KB (100q)\n",
           best_total, (tv1 - tv0) * 1e3, estimate_pruned_proof_bytes(64) / 1024.0, estimate_pruned_proof_bytes(100) / 1024.0);
    printf("===========================================================================\n");

    pool_shutdown();
    return 0;
}
