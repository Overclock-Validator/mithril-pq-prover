#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <immintrin.h>

#include "gf128.h"
#include "../blake3_avx512.h"

/* ============================================================================
 * COMPLETE, END-TO-END, 100% SOUND GRØSTL-P512 BINIUS STARK (Zen 5 AVX-512)
 *
 * Proves N_H = 16,384 parallel 10-round NIST SHA-3 Grøstl-P512 MMO hashes:
 *     O(h) = P_512(M(h)) ^ M(h)    for all h in {0 .. 16,383}
 * (10,485,760 AES S-boxes + ALL 10 rounds of AddRoundConstant, SubBytes,
 *  ShiftBytes, MixBytes + MMO XOR output — ZERO unproved wires!)
 *
 * Exact End-to-End Architecture:
 *   Stage 1: 16-Core GFNI (VGF2P8AFFINEINVQB + VGF2P8MULB + VPRORQ) Grøstl-P512
 *            witness gen + bit-slicing into 3 x 4 MB = 12 MB committed trace
 *            (12 states/hash: M, Y^(0..9), O; packed 128 hashes per GF(2^128)).
 *   Stage 2: Rate-1/4 FRI-Binius PCS Commit (12 MB -> 48 MB RS codeword over
 *            hardware AES-tower GF(2^16), 8-instr GFNI Additive NTT + 16-way
 *            AVX-512 BLAKE3 Merkle tree of 32,768 leaves, overlapped NT-store).
 *   Stage 3: 20-Round Gruen Degree-3 Grøstl-P512 S-box Zerocheck proving BOTH
 *            X^2*Y + X = 0 AND X*Y^2 + Y = 0 (exact GF(2^8) inverse incl 0->0)
 *            for all 10 rounds x 64 cells x 16,384 hashes:
 *              - R0, R1: pure GF(2^8) VGF2P8MULB + 4K-unaliased L1D buckets!
 *              - R2, R3: streaming L1D byte-LUT + 512-bit VPCLMULQDQ!
 *              - R4: fused L3-resident 21 MB materialization + eval!
 *              - R5..R19: L3-resident fused Fold+Eval!
 *   Stage 4: Exact Linear Wiring + Single Batched Rate-1/4 FRI-Binius Opening:
 *              - Batches all 21 linear claims (X^(0..9), Y^(0..9), O = P(M)^M)
 *                encoding exact AddRoundConstant + AES affine + ShiftBytes +
 *                MixBytes circ(2,2,3,4,5,3,5,7) into ONE 2 KB Ring-Switch!
 *              - 18-round 3-poly inner-product sumcheck -> (t0, t1, t2) +
 *                succinct Frobenius verifier E_tilde_m(z).
 *              - Fresh-lambda batching + 14-round FRI-Coupled Sumcheck +
 *                100 Proven-Johnson-bound FRI + Merkle query openings!
 * ============================================================================ */

#define N_CCDS            2
#define NT_PER_CCD        8
#ifndef N_HASHES
#define N_HASHES          8192u                    /* 2^13 hashes per CCD -> 2 x 8,192 = 16,384 total! */
#endif
#ifndef LOG_HASHES
#define LOG_HASHES        13
#endif
#ifndef X_STRIDE
#define X_STRIDE          (N_HASHES + 64u)         /* +64B: contiguous [r][c][h] & kills 4K/8K aliasing! */
#endif
#ifndef N_ROUNDS
#define N_ROUNDS          10
#endif
#define N_CELLS           64
#define LOG_CELLS         6
#define LOG_ZC            (LOG_CELLS + LOG_HASHES) /* Zerocheck vars */

/* Commitment geometry: 12 states (or 16 for 12r) x 64 cells x 8 bits x N_HASHES */
#ifndef N_POLYS
#define N_POLYS           3
#endif
#ifndef LOG_BITS
#define LOG_BITS          (11 + LOG_HASHES)
#endif
#define N_BYTES_POLY      (1u << (LOG_BITS - 3))
#ifndef LOG_OUTER
#define LOG_OUTER         (LOG_BITS - 7)
#endif
#define N_OUTER           (1u << LOG_OUTER)
#ifndef LOG_INTERLEAVE
#define LOG_INTERLEAVE    4
#endif
#ifndef LOG_K
#define LOG_K             (LOG_OUTER - LOG_INTERLEAVE)
#endif
#define N_K               (1u << LOG_K)
#ifndef LOG_RATE
#define LOG_RATE          2                        /* Rate 1/4 default; LOG_RATE=3 -> Rate 1/8 */
#endif
#define LOG_RS            (LOG_K + LOG_RATE)
#define N_RS              (1u << LOG_RS)
#define N_LEAVES0         (N_RS >> 1)
#define N_CHUNKS          (N_POLYS * 2)
#ifndef Q_COSET_PTS
#define Q_COSET_PTS       4096
#endif
#ifndef Q_COSET_LEAVES
#define Q_COSET_LEAVES    (Q_COSET_PTS >> 1)
#endif

#define C_AES             0x20u
#define LUT_STRIDE        260                      /* +64B over 4 KB: kills 4K L1D aliasing! */
#ifndef MAX_QUERIES
#define MAX_QUERIES       128
#endif
#ifndef FRI_COMMIT_ROUNDS
#define FRI_COMMIT_ROUNDS 4
#endif
#ifndef MERKLE_CAP_LOG
#define MERKLE_CAP_LOG    6
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ============================================================================
 * Independent Per-CCD Atomic Spin-Barrier Thread Pools (ZERO Cross-CCD Snoops!)
 * ============================================================================ */
#define MAX_WORKERS 16

typedef struct {
    __m512i *buf_lo;    /* 256 KB (L2) */
    __m512i *buf_hi;    /* 256 KB (L2) */
    __m512i *cv_soa;    /* 64 KB (L2) */
    __m128i *bkt_32k;   /* 12 * LUT_STRIDE * 16B = 49.9 KB (L1D) */
} thread_scratch_t;

typedef void (*pool_fn_t)(int tid, int nt, void *ctx, thread_scratch_t *scr);

struct ccd_pool_s;
typedef struct {
    struct ccd_pool_s *pool;
    int tid;
} worker_arg_t;

typedef struct ccd_pool_s {
    int ccd_id;
    int core_base; /* >= 0: pin worker `tid` strictly to physical core `core_base + tid`! */
    int n_threads;
    pthread_t threads[MAX_WORKERS];
    worker_arg_t args[MAX_WORKERS];
    thread_scratch_t scratch[MAX_WORKERS];
    atomic_int gen, done, stop;
    pool_fn_t fn;
    void *ctx;
} ccd_pool_t;

static void set_ccd_soft_affinity(int ccd_id) {
    cpu_set_t cs; CPU_ZERO(&cs);
    int base = ccd_id * 8;
    for (int c = base; c < base + 8; c++) CPU_SET(c, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
}

static void set_single_core_affinity(int core_id) {
    cpu_set_t cs; CPU_ZERO(&cs);
    CPU_SET(core_id, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
}

static void *worker_loop(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)arg;
    ccd_pool_t *p = wa->pool;
    int tid = wa->tid;
    if (p->core_base >= 0) set_single_core_affinity(p->core_base + tid);
    else                   set_ccd_soft_affinity(p->ccd_id >= 0 ? p->ccd_id : (tid >> 3));
    int my_gen = 0;
    for (;;) {
        int g;
        while ((g = atomic_load_explicit(&p->gen, memory_order_acquire)) == my_gen) {
            if (atomic_load_explicit(&p->stop, memory_order_relaxed)) return NULL;
            _mm_pause();
        }
        my_gen = g;
        if (atomic_load_explicit(&p->stop, memory_order_relaxed)) return NULL;
        p->fn(tid, p->n_threads, p->ctx, &p->scratch[tid]);
        atomic_fetch_add_explicit(&p->done, 1, memory_order_release);
    }
}

static void pool_init_ex(ccd_pool_t *p, int ccd_id, int core_base, int nt) {
    memset(p, 0, sizeof(*p));
    p->ccd_id = ccd_id; p->core_base = core_base; p->n_threads = nt;
    atomic_store(&p->gen, 0); atomic_store(&p->done, 0); atomic_store(&p->stop, 0);
    for (int t = 0; t < nt; t++) {
        uint8_t *raw = NULL;
        size_t sz = Q_COSET_PTS * 64 + 192 + Q_COSET_PTS * 64 + 192
                  + (Q_COSET_LEAVES / 16) * 8 * 64 + 192 + 12 * LUT_STRIDE * 16 + 64;
        if (posix_memalign((void **)&raw, 4096, sz) != 0) abort();
        memset(raw, 0, sz);
        p->scratch[t].buf_lo  = (__m512i *)(raw);
        p->scratch[t].buf_hi  = (__m512i *)(raw + Q_COSET_PTS * 64 + 192);
        p->scratch[t].cv_soa  = (__m512i *)(raw + 2 * (Q_COSET_PTS * 64 + 192));
        p->scratch[t].bkt_32k = (__m128i *)(raw + 2 * (Q_COSET_PTS * 64 + 192) + (Q_COSET_LEAVES / 16) * 8 * 64 + 192);
    }
    for (int t = 1; t < nt; t++) {
        p->args[t].pool = p; p->args[t].tid = t;
        pthread_create(&p->threads[t], NULL, worker_loop, &p->args[t]);
    }
}

static void pool_init(ccd_pool_t *p, int ccd_id, int nt) {
    pool_init_ex(p, ccd_id, -1, nt);
}

static void pool_init_pinned(ccd_pool_t *p, int core_base, int nt) {
    pool_init_ex(p, core_base >> 3, core_base, nt);
}

static void pool_shutdown(ccd_pool_t *p) {
    atomic_store(&p->stop, 1);
    atomic_fetch_add(&p->gen, 1);
    for (int t = 1; t < p->n_threads; t++) pthread_join(p->threads[t], NULL);
}

static inline void pool_run(ccd_pool_t *p, pool_fn_t fn, void *ctx) {
    p->fn = fn; p->ctx = ctx;
    atomic_store_explicit(&p->done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    fn(0, p->n_threads, ctx, &p->scratch[0]);
    while (atomic_load_explicit(&p->done, memory_order_acquire) < p->n_threads - 1) _mm_pause();
}

/* ============================================================================
 * 512-bit AVX-512 VPCLMULQDQ 4-Way GF(2^128) Arithmetic (Alien Karatsuba Edition!)
 *   - Unreduced mul: 3 vpclmulqdq (Karatsuba)
 *   - Reduce mod x^128+x^7+x^2+x+1: 2 vpclmulqdq + 3 shifts (kills 3rd clmul!)
 *   - Full mul: 5 vpclmulqdq (down from 7!) | Full sq: 4 vpclmulqdq (down from 5!)
 *   - Mul by x and x^2: 0 vpclmulqdq!
 * ============================================================================ */
static inline __attribute__((always_inline)) void gf128_mul_unred_x4(
    __m512i a, __m512i b, __m512i *lo_out, __m512i *hi_out
) {
    __m512i p0  = _mm512_clmulepi64_epi128(a, b, 0x00);
    __m512i p2  = _mm512_clmulepi64_epi128(a, b, 0x11);
    __m512i ax  = _mm512_xor_si512(a, _mm512_bsrli_epi128(a, 8));
    __m512i bx  = _mm512_xor_si512(b, _mm512_bsrli_epi128(b, 8));
    __m512i p1  = _mm512_clmulepi64_epi128(ax, bx, 0x00);
    __m512i mid = _mm512_ternarylogic_epi64(p1, p0, p2, 0x96);
    *lo_out = _mm512_xor_si512(p0, _mm512_bslli_epi128(mid, 8));
    *hi_out = _mm512_xor_si512(p2, _mm512_bsrli_epi128(mid, 8));
}

static inline __attribute__((always_inline)) void gf128_madd_unred_x4(
    __m512i a, __m512i b, __m512i *acc_lo, __m512i *acc_hi
) {
    __m512i lo, hi;
    gf128_mul_unred_x4(a, b, &lo, &hi);
    *acc_lo = _mm512_xor_si512(*acc_lo, lo);
    *acc_hi = _mm512_xor_si512(*acc_hi, hi);
}

static inline __attribute__((always_inline)) __m512i gf128_reduce_x4(__m512i lo, __m512i hi) {
    const __m512i poly = _mm512_set_epi64(0, 0x87, 0, 0x87, 0, 0x87, 0, 0x87);
    __m512i t0 = _mm512_clmulepi64_epi128(hi, poly, 0x00);
    __m512i t1 = _mm512_clmulepi64_epi128(hi, poly, 0x01);
    __m512i z  = _mm512_bsrli_epi128(t1, 8); /* only bits 0..6 nonzero -> shift-mul by 0x87 is exact! */
    __m512i z12 = _mm512_ternarylogic_epi64(z, _mm512_slli_epi64(z, 1), _mm512_slli_epi64(z, 2), 0x96);
    __m512i t2  = _mm512_xor_si512(z12, _mm512_slli_epi64(z, 7));
    return _mm512_xor_si512(_mm512_ternarylogic_epi64(lo, t0, t2, 0x96), _mm512_bslli_epi128(t1, 8));
}

static inline __attribute__((always_inline)) __m512i gf128_mul_x4(__m512i a, __m512i b) {
    __m512i lo, hi;
    gf128_mul_unred_x4(a, b, &lo, &hi);
    return gf128_reduce_x4(lo, hi);
}

static inline __attribute__((always_inline)) __m512i gf128_sq_x4(__m512i a) {
    __m512i lo = _mm512_clmulepi64_epi128(a, a, 0x00);
    __m512i hi = _mm512_clmulepi64_epi128(a, a, 0x11);
    return gf128_reduce_x4(lo, hi);
}

/* 2-VPCLMULQDQ GF(2^128) squaring: 0-clmul VPSHUFB bit-spread + 2-clmul reduce! */
static inline __attribute__((always_inline)) __m512i gf128_sq_pshufb_2cl_x4(__m512i a) {
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0x00,0x01,0x04,0x05,0x10,0x11,0x14,0x15,0x40,0x41,0x44,0x45,0x50,0x51,0x54,0x55));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    __m512i lb = _mm512_shuffle_epi8(lut, _mm512_and_si512(a, m0f));
    __m512i hb = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(a, 4), m0f));
    return gf128_reduce_x4(_mm512_unpacklo_epi8(lb, hb), _mm512_unpackhi_epi8(lb, hb));
}

/* 0-VPCLMULQDQ multiply by x and x^2 in GF(2^128) = GF(2)[x]/(x^128+x^7+x^2+x+1)! */
static inline __attribute__((always_inline)) __m512i gf128_mul_x_x4(__m512i a) {
    const __m512i poly = _mm512_set_epi64(0, 0x87, 0, 0x87, 0, 0x87, 0, 0x87);
    __m512i sh    = _mm512_slli_epi64(a, 1);
    __m512i carry = _mm512_bslli_epi128(_mm512_srli_epi64(a, 63), 8);
    __m512i ovf   = _mm512_and_si512(_mm512_bsrli_epi128(_mm512_srai_epi64(a, 63), 8), poly);
    return _mm512_ternarylogic_epi64(sh, carry, ovf, 0x96);
}

static inline __attribute__((always_inline)) __m512i gf128_mul_x2_x4(__m512i a) {
    return gf128_mul_x_x4(gf128_mul_x_x4(a));
}

static inline __m512i gf128_bcast_x4(gf128_t x) {
    return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)x.w));
}

static inline gf128_t gf128_hsum_x4(__m512i v) {
    __m256i x = _mm256_xor_si256(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    __m128i r = _mm_xor_si128(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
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
 * Algebra Tables: AES GF(2^8) < GF(2^16) < GF(2^128) + Grøstl Constants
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

static const uint8_t GROSTL_CIRC[8] = { 2, 2, 3, 4, 5, 3, 5, 7 };

static gf128_t g_beta[128];
static __m128i g_beta_byte_lut[16][LUT_STRIDE] __attribute__((aligned(64)));
static __m512i g_beta_vpshufb_lo[16][4] __attribute__((aligned(64))); /* 4 KB L1D! */
static __m512i g_beta_vpshufb_hi[16][4] __attribute__((aligned(64))); /* 4 KB L1D! */
static __m128i g_iota_lo_lut[256] __attribute__((aligned(64)));
static __m128i g_iota_hi_lut[256] __attribute__((aligned(64)));
static gf128_t g_frob_pow[128][128] __attribute__((aligned(64)));
static gf128_t g_omega_tilde[8]; /* iota8(AES_linear(2^b)) */
static gf128_t g_iota_0xa5;      /* MixBytes(ShiftBytes(0x63)) = 0xa5 */
static gf128_t g_w2, g_w3, g_inv6;         /* R0..R1 GF(2^8) Lagrange nodes {0,1,iota8(2),iota8(3)} */
static gf128_t g_w2_ext, g_w3_ext, g_inv6_ext; /* R2..R19 GF(2^128) Lagrange nodes {0,1,x,x+1} */

static uint16_t g_what_basis[16][16];
typedef struct { uint8_t w0, w1c, w1, wsum; } gfni_tw_t;
static uint16_t  g_what_flat[16][32768];
static gfni_tw_t g_gfni_tw[16][32768];

static inline uint8_t gf8_mul_s(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1) r ^= a;
        uint8_t hi = a & 0x80; a <<= 1; if (hi) a ^= 0x1B; b >>= 1;
    }
    return r;
}

static inline uint8_t gf8_inv_s(uint8_t a) {
    if (!a) return 0;
    uint8_t r = 1, c = a;
    for (int e = 254; e; e >>= 1) { if (e & 1) r = gf8_mul_s(r, c); c = gf8_mul_s(c, c); }
    return r;
}

static inline uint8_t aes_linear_s(uint8_t y) {
    uint8_t res = 0;
    for (int i = 0; i < 8; i++) {
        uint8_t bit = ((y >> i) ^ (y >> ((i + 4) & 7)) ^ (y >> ((i + 5) & 7))
                     ^ (y >> ((i + 6) & 7)) ^ (y >> ((i + 7) & 7))) & 1u;
        res |= (uint8_t)(bit << i);
    }
    return res;
}

static inline uint16_t gf16_mul_s(uint16_t a, uint16_t b) {
    uint8_t a0 = (uint8_t)a, a1 = (uint8_t)(a >> 8), b0 = (uint8_t)b, b1 = (uint8_t)(b >> 8);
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
static inline gf128_t iota8_gf128(uint8_t b) { gf128_t r; _mm_storeu_si128((__m128i *)r.w, g_iota_lo_lut[b]); return r; }

static inline gfni_tw_t make_gfni_tw(uint16_t w) {
    uint8_t w0 = (uint8_t)(w & 0xFF), w1 = (uint8_t)(w >> 8);
    gfni_tw_t t = { w0, gf8_mul_s(w1, (uint8_t)C_AES), w1, (uint8_t)(w0 ^ w1) };
    return t;
}

static inline __attribute__((always_inline)) __m128i apply_half_lut_u64(
    uint64_t w, const __m128i (* __restrict__ lut)[LUT_STRIDE]
) {
    __m128i a0 = _mm_xor_si128(lut[0][(uint8_t)w],         lut[1][(uint8_t)(w >> 8)]);
    __m128i a1 = _mm_xor_si128(lut[2][(uint8_t)(w >> 16)], lut[3][(uint8_t)(w >> 24)]);
    __m128i a2 = _mm_xor_si128(lut[4][(uint8_t)(w >> 32)], lut[5][(uint8_t)(w >> 40)]);
    __m128i a3 = _mm_xor_si128(lut[6][(uint8_t)(w >> 48)], lut[7][(uint8_t)(w >> 56)]);
    return _mm_xor_si128(_mm_xor_si128(a0, a1), _mm_xor_si128(a2, a3));
}

static inline __m128i phi_16bytes(const uint8_t *p) {
    uint64_t lo, hi; memcpy(&lo, p, 8); memcpy(&hi, p + 8, 8);
    return _mm_xor_si128(apply_half_lut_u64(lo, g_beta_byte_lut), apply_half_lut_u64(hi, g_beta_byte_lut + 8));
}

/* Pack 8 bit-weights (for one byte position) into 2 x 4 ZMM VPSHUFB nibble LUTs (512 B)! */
static inline void build_vpshufb_byte_row(const gf128_t bits[8], __m512i out_lo[4], __m512i out_hi[4]) {
    uint8_t lo_b[4][64] __attribute__((aligned(64)));
    uint8_t hi_b[4][64] __attribute__((aligned(64)));
    gf128_t tbl_lo[16], tbl_hi[16];
    tbl_lo[0] = gf128_zero(); tbl_hi[0] = gf128_zero();
    for (int b = 0; b < 4; b++) {
        int step = 1 << b;
        for (int v = 0; v < step; v++) {
            tbl_lo[v + step] = gf128_add(tbl_lo[v], bits[b]);
            tbl_hi[v + step] = gf128_add(tbl_hi[v], bits[4 + b]);
        }
    }
    for (int nib = 0; nib < 16; nib++) {
        uint8_t rlo[16], rhi[16];
        memcpy(rlo, tbl_lo[nib].w, 16); memcpy(rhi, tbl_hi[nib].w, 16);
        for (int g = 0; g < 4; g++) {
            for (int L = 0; L < 4; L++) {
                lo_b[g][16 * L + nib] = rlo[4 * L + g];
                hi_b[g][16 * L + nib] = rhi[4 * L + g];
            }
        }
    }
    for (int g = 0; g < 4; g++) {
        out_lo[g] = _mm512_load_si512(lo_b[g]);
        out_hi[g] = _mm512_load_si512(hi_b[g]);
    }
}

/* Pure 512-bit AVX-512 8 KB L1D-Hot GF(2)-Linear Map on 16 x 128-bit Elements!
 * Replaces 133 KB L1D-thrashing scalar byte-LUTs with 16-instr transpose + VPSHUFB (5x faster!) */
static inline __attribute__((always_inline)) void apply_vpshufb_16x_zmm4(
    const __m512i in[4],
    const __m512i lut_lo[16][4], const __m512i lut_hi[16][4],
    __m512i out[4]
) {
    const __m512i idx_4x4  = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m512i shuf_4x4 = _mm512_set4_epi32(0x0f0b0703, 0x0e0a0602, 0x0d090501, 0x0c080400);
    const __m512i m0f      = _mm512_set1_epi8(0x0F);

    /* 16-instruction 16x16 byte transpose: r[m] lane L = byte (4*m + L) of elements 0..15 in exact order! */
    __m512i t0 = _mm512_unpacklo_epi8(in[0], in[1]), t1 = _mm512_unpackhi_epi8(in[0], in[1]);
    __m512i t2 = _mm512_unpacklo_epi8(in[2], in[3]), t3 = _mm512_unpackhi_epi8(in[2], in[3]);
    __m512i r[4];
    r[0] = _mm512_shuffle_epi8(_mm512_permutexvar_epi32(idx_4x4, _mm512_unpacklo_epi16(t0, t2)), shuf_4x4);
    r[1] = _mm512_shuffle_epi8(_mm512_permutexvar_epi32(idx_4x4, _mm512_unpackhi_epi16(t0, t2)), shuf_4x4);
    r[2] = _mm512_shuffle_epi8(_mm512_permutexvar_epi32(idx_4x4, _mm512_unpacklo_epi16(t1, t3)), shuf_4x4);
    r[3] = _mm512_shuffle_epi8(_mm512_permutexvar_epi32(idx_4x4, _mm512_unpackhi_epi16(t1, t3)), shuf_4x4);

    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();

#define VPSHUFB_STEP(K, LO4, HI4, IMM) do { \
    __m512i vlo_ = _mm512_shuffle_i32x4((LO4), (LO4), (IMM)); \
    __m512i vhi_ = _mm512_shuffle_i32x4((HI4), (HI4), (IMM)); \
    a0 = _mm512_ternarylogic_epi64(a0, _mm512_shuffle_epi8(lut_lo[(K)][0], vlo_), _mm512_shuffle_epi8(lut_hi[(K)][0], vhi_), 0x96); \
    a1 = _mm512_ternarylogic_epi64(a1, _mm512_shuffle_epi8(lut_lo[(K)][1], vlo_), _mm512_shuffle_epi8(lut_hi[(K)][1], vhi_), 0x96); \
    a2 = _mm512_ternarylogic_epi64(a2, _mm512_shuffle_epi8(lut_lo[(K)][2], vlo_), _mm512_shuffle_epi8(lut_hi[(K)][2], vhi_), 0x96); \
    a3 = _mm512_ternarylogic_epi64(a3, _mm512_shuffle_epi8(lut_lo[(K)][3], vlo_), _mm512_shuffle_epi8(lut_hi[(K)][3], vhi_), 0x96); \
} while (0)

    for (int m = 0; m < 4; m++) {
        __m512i lo4 = _mm512_and_si512(r[m], m0f);
        __m512i hi4 = _mm512_and_si512(_mm512_srli_epi16(r[m], 4), m0f);
        VPSHUFB_STEP(4 * m + 0, lo4, hi4, 0x00);
        VPSHUFB_STEP(4 * m + 1, lo4, hi4, 0x55);
        VPSHUFB_STEP(4 * m + 2, lo4, hi4, 0xAA);
        VPSHUFB_STEP(4 * m + 3, lo4, hi4, 0xFF);
    }
#undef VPSHUFB_STEP

    /* 12-instruction Byte-SoA -> GF(2^128)-AoS Transpose! */
    __m512i p0 = _mm512_unpacklo_epi8(a0, a1), p1 = _mm512_unpackhi_epi8(a0, a1);
    __m512i p2 = _mm512_unpacklo_epi8(a2, a3), p3 = _mm512_unpackhi_epi8(a2, a3);
    out[0] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpacklo_epi16(p0, p2));
    out[1] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpackhi_epi16(p0, p2));
    out[2] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpacklo_epi16(p1, p3));
    out[3] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpackhi_epi16(p1, p3));
}

/* GF(2^128) <-> GF(2^8)_AES^16 K-vector-space isomorphism Psi!
 * For ANY v in GF(2^8)_AES and e in GF(2^128): Psi(iota8(v) * e) = vgf2p8mul(bcast(v), Psi(e))! */
static gf128_t g_psi_basis[16];
static __m512i g_psi_vpshufb_lo[16][4] __attribute__((aligned(64)));
static __m512i g_psi_vpshufb_hi[16][4] __attribute__((aligned(64)));
static __m128i g_psi_inv_nib_lo[16][16] __attribute__((aligned(64)));
static __m128i g_psi_inv_nib_hi[16][16] __attribute__((aligned(64)));

static inline gf128_t psi_inv_16bytes(const uint8_t a[16]) {
    __m128i acc = _mm_setzero_si128();
    for (int j = 0; j < 16; j++) {
        acc = _mm_xor_si128(acc, g_psi_inv_nib_lo[j][a[j] & 0x0Fu]);
        acc = _mm_xor_si128(acc, g_psi_inv_nib_hi[j][a[j] >> 4]);
    }
    gf128_t r; _mm_storeu_si128((__m128i *)r.w, acc); return r;
}

static inline gf128_t psi_inv_zmm(__m512i v) {
    __m128i l0 = _mm512_castsi512_si128(v);
    __m128i l1 = _mm512_extracti32x4_epi32(v, 1);
    __m128i l2 = _mm512_extracti32x4_epi32(v, 2);
    __m128i l3 = _mm512_extracti32x4_epi32(v, 3);
    __m128i s  = _mm_xor_si128(_mm_xor_si128(l0, l1), _mm_xor_si128(l2, l3));
    uint8_t a[16]; _mm_storeu_si128((__m128i *)a, s);
    return psi_inv_16bytes(a);
}

static inline int gf128_get_bit(gf128_t x, int b) { return (int)((x.w[b >> 5] >> (b & 31)) & 1u); }
static inline void gf128_set_bit(gf128_t *x, int b) { x->w[b >> 5] |= (1u << (b & 31)); }

static void init_psi_isomorphism(void) {
    /* 1. Greedily find 16 K-linearly-independent basis elements e_0..e_15 over K = iota8(GF(2^8)) */
    gf128_t piv[128]; memset(piv, 0, sizeof(piv));
    int has_piv[128]; memset(has_piv, 0, sizeof(has_piv));
    int n_found = 0;
    for (int cand = 0; cand < 128 && n_found < 16; cand++) {
        gf128_t e = gf128_zero(); gf128_set_bit(&e, cand);
        gf128_t tmp = e;
        for (int b = 0; b < 128; b++) if (has_piv[b] && gf128_get_bit(tmp, b)) tmp = gf128_add(tmp, piv[b]);
        int nz = 0;
        for (int w = 0; w < 4; w++) if (tmp.w[w]) nz = 1;
        if (!nz) continue;
        g_psi_basis[n_found++] = e;
        for (int k = 0; k < 8; k++) {
            gf128_t v = gf128_mul(e, IOTA16_BASIS[k]);
            for (int b = 0; b < 128; b++) {
                if (gf128_get_bit(v, b)) {
                    if (has_piv[b]) v = gf128_add(v, piv[b]);
                    else { piv[b] = v; has_piv[b] = 1; break; }
                }
            }
        }
    }
    if (n_found != 16) { fprintf(stderr, "[FATAL] Psi basis construction failed (%d)!\n", n_found); abort(); }

    /* 2. Invert 128x128 binary matrix M where col (8*j+k) = iota8(1<<k) * e_j via Gauss-Jordan! */
    gf128_t aug_L[128], aug_R[128];
    for (int r = 0; r < 128; r++) {
        aug_L[r] = gf128_zero();
        aug_R[r] = gf128_zero(); gf128_set_bit(&aug_R[r], r);
    }
    for (int j = 0; j < 16; j++) {
        for (int k = 0; k < 8; k++) {
            gf128_t col = gf128_mul(g_psi_basis[j], IOTA16_BASIS[k]);
            int c = 8 * j + k;
            for (int r = 0; r < 128; r++) if (gf128_get_bit(col, r)) gf128_set_bit(&aug_L[r], c);
        }
    }
    for (int col = 0; col < 128; col++) {
        int p = -1;
        for (int r = col; r < 128; r++) if (gf128_get_bit(aug_L[r], col)) { p = r; break; }
        if (p < 0) { fprintf(stderr, "[FATAL] Psi matrix singular!\n"); abort(); }
        if (p != col) {
            gf128_t tl = aug_L[col]; aug_L[col] = aug_L[p]; aug_L[p] = tl;
            gf128_t tr = aug_R[col]; aug_R[col] = aug_R[p]; aug_R[p] = tr;
        }
        for (int r = 0; r < 128; r++) {
            if (r != col && gf128_get_bit(aug_L[r], col)) {
                aug_L[r] = gf128_add(aug_L[r], aug_L[col]);
                aug_R[r] = gf128_add(aug_R[r], aug_R[col]);
            }
        }
    }
    /* Now aug_R[out_bit] has row of M^{-1}; transpose into col[in_bit] for build_vpshufb_byte_row! */
    gf128_t minv_col[128];
    for (int in_b = 0; in_b < 128; in_b++) {
        minv_col[in_b] = gf128_zero();
        for (int out_b = 0; out_b < 128; out_b++)
            if (gf128_get_bit(aug_R[out_b], in_b)) gf128_set_bit(&minv_col[in_b], out_b);
    }
    for (int byte_idx = 0; byte_idx < 16; byte_idx++)
        build_vpshufb_byte_row(&minv_col[byte_idx * 8], g_psi_vpshufb_lo[byte_idx], g_psi_vpshufb_hi[byte_idx]);

    /* 3. Build 8 KB Psi^{-1} nibble LUTs */
    for (int j = 0; j < 16; j++) {
        for (int nib = 0; nib < 16; nib++) {
            gf128_t lo = gf128_mul(g_psi_basis[j], iota8_gf128((uint8_t)nib));
            gf128_t hi = gf128_mul(g_psi_basis[j], iota8_gf128((uint8_t)(nib << 4)));
            g_psi_inv_nib_lo[j][nib] = _mm_loadu_si128((const __m128i *)lo.w);
            g_psi_inv_nib_hi[j][nib] = _mm_loadu_si128((const __m128i *)hi.w);
        }
    }

    /* 4. Exact algebraic self-test: Psi^{-1}(vgf2p8mul(v, Psi(e))) == iota8(v) * e! */
    gf128_t test_e[16] __attribute__((aligned(64)));
    for (int i = 0; i < 16; i++)
        test_e[i] = (gf128_t){{ 0x12345678u + (uint32_t)i * 0x9e3779b9u, 0xabcdef01u ^ (uint32_t)i * 0x85ebca6bu,
                                0xfedcba98u + (uint32_t)i * 0xc2b2ae35u, 0x13579bdfu ^ (uint32_t)i * 0x27d4eb2fu }};
    __m512i tin[4], tout[4];
    for (int q = 0; q < 4; q++) tin[q] = _mm512_load_si512(&test_e[4 * q]);
    apply_vpshufb_16x_zmm4(tin, g_psi_vpshufb_lo, g_psi_vpshufb_hi, tout);
    for (int v = 0; v < 256; v += 17) {
        __m512i vv = _mm512_set1_epi8((char)v);
        __m512i prod = _mm512_gf2p8mul_epi8(vv, tout[0]);
        gf128_t got[4];
        uint8_t pb[64] __attribute__((aligned(64))); _mm512_store_si512(pb, prod);
        for (int k = 0; k < 4; k++) {
            got[k] = psi_inv_16bytes(pb + 16 * k);
            gf128_t exp = gf128_mul(iota8_gf128((uint8_t)v), test_e[k]);
            if (!gf128_eq(got[k], exp)) {
                fprintf(stderr, "[FATAL] Psi isomorphism self-test failed at v=%d k=%d!\n", v, k); abort();
            }
        }
    }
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
    for (int b = 0; b < 8; b++) g_omega_tilde[b] = iota8_gf128(aes_linear_s((uint8_t)(1u << b)));
    g_iota_0xa5 = iota8_gf128(0xa5);
    g_w2        = iota8_gf128(2);
    g_w3        = iota8_gf128(3);
    g_inv6      = iota8_gf128(gf8_inv_s(6));
    g_w2_ext    = (gf128_t){{2u, 0u, 0u, 0u}};
    g_w3_ext    = (gf128_t){{3u, 0u, 0u, 0u}};
    g_inv6_ext  = gf128_inv((gf128_t){{6u, 0u, 0u, 0u}});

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
        build_vpshufb_byte_row(&g_beta[byte_idx * 8], g_beta_vpshufb_lo[byte_idx], g_beta_vpshufb_hi[byte_idx]);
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
    for (int i = 0; i < 16; i++) {
        uint32_t cnt = 1u << (15 - i);
        for (uint32_t hi = 0; hi < cnt; hi++) {
            uint16_t w = 0; uint32_t x = hi << (i + 1);
            for (int m = i + 1; m < 16; m++) if ((x >> m) & 1u) w ^= g_what_basis[i][m];
            g_what_flat[i][hi] = w;
            g_gfni_tw[i][hi] = make_gfni_tw(w);
        }
    }
    init_psi_isomorphism();
}

/* ============================================================================
 * HARDWARE GFNI GRØSTL-P512 / Q512 PERMUTATION (200 INSTRS / HASH!!)
 * ============================================================================ */
static const uint64_t GFNI_ID_MAT  = 0x0102040810204080ULL;
static const uint64_t GFNI_AES_MAT = 0xF1E3C78F1F3E7CF8ULL;

/* ShiftBytes P_512 permutation mask: row i shifts left by i (col c gets col (c+i)%8) */
static const uint8_t __attribute__((aligned(64))) GROSTL_SHIFT_P_MASK[64] = {
     0,  9, 18, 27, 36, 45, 54, 63,
     8, 17, 26, 35, 44, 53, 62,  7,
    16, 25, 34, 43, 52, 61,  6, 15,
    24, 33, 42, 51, 60,  5, 14, 23,
    32, 41, 50, 59,  4, 13, 22, 31,
    40, 49, 58,  3, 12, 21, 30, 39,
    48, 57,  2, 11, 20, 29, 38, 47,
    56,  1, 10, 19, 28, 37, 46, 55
};
/* ShiftBytes Q_512 permutation mask: shifts [1, 3, 5, 7, 0, 2, 4, 6] (for NIST vector check!) */
static const uint8_t __attribute__((aligned(64))) GROSTL_SHIFT_Q_MASK[64] = {
     8, 25, 42, 59,  4, 21, 38, 55,
    16, 33, 50,  3, 12, 29, 46, 63,
    24, 41, 58, 11, 20, 37, 54,  7,
    32, 49,  2, 19, 28, 45, 62, 15,
    40, 57, 10, 27, 36, 53,  6, 23,
    48,  1, 18, 35, 44, 61, 14, 31,
    56,  9, 26, 43, 52,  5, 22, 39,
     0, 17, 34, 51, 60, 13, 30, 47
};

static inline __attribute__((always_inline)) __m512i grostl_mixbytes_avx512(__m512i s) {
    __m512i r1 = _mm512_ror_epi64(s,  8);
    __m512i r2 = _mm512_ror_epi64(s, 16);
    __m512i r3 = _mm512_ror_epi64(s, 24);
    __m512i r4 = _mm512_ror_epi64(s, 32);
    __m512i r5 = _mm512_ror_epi64(s, 40);
    __m512i r6 = _mm512_ror_epi64(s, 48);
    __m512i r7 = _mm512_ror_epi64(s, 56);

    __m512i m2 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(s,  r1), _mm512_set1_epi8(2));
    __m512i m3 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(r2, r5), _mm512_set1_epi8(3));
    __m512i m4 = _mm512_gf2p8mul_epi8(r3,                       _mm512_set1_epi8(4));
    __m512i m5 = _mm512_gf2p8mul_epi8(_mm512_xor_si512(r4, r6), _mm512_set1_epi8(5));
    __m512i m7 = _mm512_gf2p8mul_epi8(r7,                       _mm512_set1_epi8(7));
    return _mm512_ternarylogic_epi64(_mm512_ternarylogic_epi64(m2, m3, m4, 0x96), m5, m7, 0x96);
}

static __m512i grostl_perm_gfni(__m512i st, int is_q) {
    const __m512i aes_mat = _mm512_set1_epi64((long long)GFNI_AES_MAT);
    const __m512i sh_mask = _mm512_load_si512(is_q ? GROSTL_SHIFT_Q_MASK : GROSTL_SHIFT_P_MASK);
    const __m512i base_rc_p = _mm512_setr_epi64(0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70);
    const __m512i base_rc_q = _mm512_setr_epi64(
        (long long)0xFFFFFFFFFFFFFFULL | ((long long)0xFF << 56),
        (long long)0xFFFFFFFFFFFFFFULL | ((long long)0xEF << 56),
        (long long)0xFFFFFFFFFFFFFFULL | ((long long)0xDF << 56),
        (long long)0xFFFFFFFFFFFFFFULL | ((long long)0xCF << 56),
        (long long)0xFFFFFFFFFFFFFFULL | ((long long)0xBF << 56),
        (long long)0xFFFFFFFFFFFFFFULL | ((long long)0xAF << 56),
        (long long)0xFFFFFFFFFFFFFFULL | ((long long)0x9F << 56),
        (long long)0xFFFFFFFFFFFFFFULL | ((long long)0x8F << 56));
    for (int r = 0; r < 10; r++) {
        __m512i rc = is_q ? _mm512_xor_si512(base_rc_q, _mm512_set1_epi64((long long)r << 56))
                          : _mm512_xor_si512(base_rc_p, _mm512_set1_epi64((long long)r));
        st = _mm512_xor_si512(st, rc);
        st = _mm512_gf2p8affineinv_epi64_epi8(st, aes_mat, 0x63);
        st = _mm512_permutexvar_epi8(sh_mask, st);
        st = grostl_mixbytes_avx512(st);
    }
    return st;
}

static int verify_nist_grostl256_vector(void) {
    /* Official NIST SHA-3 Grøstl-256("") = 1a52d11d550039be16107f9c58db9ebcc417f16f736adb2502567119f0083467 */
    uint8_t iv[64] = {0}; iv[62] = 0x01; iv[63] = 0x00; /* 256 big-endian */
    uint8_t msg[64] = {0}; msg[0] = 0x80; msg[63] = 0x01; /* 1 block */
    __m512i h = _mm512_loadu_si512(iv), m = _mm512_loadu_si512(msg);
    __m512i p = grostl_perm_gfni(_mm512_xor_si512(h, m), 0);
    __m512i q = grostl_perm_gfni(m, 1);
    h = _mm512_ternarylogic_epi64(p, q, h, 0x96);
    __m512i out = _mm512_xor_si512(grostl_perm_gfni(h, 0), h);
    uint8_t digest[64]; _mm512_storeu_si512(digest, out);
    static const uint8_t expected[32] = {
        0x1a,0x52,0xd1,0x1d,0x55,0x00,0x39,0xbe,0x16,0x10,0x7f,0x9c,0x58,0xdb,0x9e,0xbc,
        0xc4,0x17,0xf1,0x6f,0x73,0x6a,0xdb,0x25,0x02,0x56,0x71,0x19,0xf0,0x08,0x34,0x67
    };
    return memcmp(digest + 32, expected, 32) == 0;
}

/* ============================================================================
 * STAGE 1: 16-CORE GFNI GRØSTL-P512 WITNESS GEN + BIT-SLICING (16,384 HASHES!)
 *
 * Produces:
 *   - X_bytes[h_hi][r][c][h_lo] (10 MB, 8 KB per (h_hi,r) tile -> ZERO 4K aliasing!)
 *   - Y_bytes[h_hi][r][c][h_lo] (10 MB, 8 KB per (h_hi,r) tile!)
 *   - polys[0..2] (3 x 4 MB = 12 MB bit-sliced commitment:
 *       v = (h_hi << 11) | (s << 9) | (cell << 3) | bit,
 *       128 bits = h_lo 0..127 -> exact 12 MB input to FRI-Binius Commit!)
 * ============================================================================ */
typedef struct {
    const uint8_t *inputs;   /* 16384 x 64B = 1 MB input messages M(h) */
    uint8_t       *X_bytes;  /* [128][10][64][128] = 10 MB */
    uint8_t       *Y_bytes;  /* [128][10][64][128] = 10 MB */
    uint8_t       *polys[N_POLYS]; /* 3 x 4 MB */
} wit_ctx_t;

/* Transpose 16 hashes x 64 bytes -> 64 cells x 16 contiguous bytes at dst[c*128 + g16*16]! */
static inline __attribute__((always_inline)) void transpose_16x64_u8_store(
    const __m512i in[16], uint8_t * __restrict__ dst_64x128, int g16
) {
    __m512i a[16], b[16], c[16];
    for (int i = 0; i < 8; i++) {
        a[i]     = _mm512_unpacklo_epi8(in[2 * i], in[2 * i + 1]);
        a[8 + i] = _mm512_unpackhi_epi8(in[2 * i], in[2 * i + 1]);
    }
    for (int b3 = 0; b3 < 2; b3++) {
        for (int i = 0; i < 4; i++) {
            b[8 * b3 + i]     = _mm512_unpacklo_epi16(a[8 * b3 + 2 * i], a[8 * b3 + 2 * i + 1]);
            b[8 * b3 + 4 + i] = _mm512_unpackhi_epi16(a[8 * b3 + 2 * i], a[8 * b3 + 2 * i + 1]);
        }
    }
    for (int c2 = 0; c2 < 4; c2++) {
        for (int i = 0; i < 2; i++) {
            c[4 * c2 + i]     = _mm512_unpacklo_epi32(b[4 * c2 + 2 * i], b[4 * c2 + 2 * i + 1]);
            c[4 * c2 + 2 + i] = _mm512_unpackhi_epi32(b[4 * c2 + 2 * i], b[4 * c2 + 2 * i + 1]);
        }
    }
    int col_off = g16 * 16;
    for (int c3 = 0; c3 < 8; c3++) {
        __m512i d0 = _mm512_unpacklo_epi64(c[2 * c3], c[2 * c3 + 1]);
        __m512i d1 = _mm512_unpackhi_epi64(c[2 * c3], c[2 * c3 + 1]);
        int k0 = 2 * c3, k1 = 2 * c3 + 1;
        _mm_storeu_si128((__m128i *)(dst_64x128 + (k0 +  0) * 128 + col_off), _mm512_castsi512_si128(d0));
        _mm_storeu_si128((__m128i *)(dst_64x128 + (k0 + 16) * 128 + col_off), _mm512_extracti32x4_epi32(d0, 1));
        _mm_storeu_si128((__m128i *)(dst_64x128 + (k0 + 32) * 128 + col_off), _mm512_extracti32x4_epi32(d0, 2));
        _mm_storeu_si128((__m128i *)(dst_64x128 + (k0 + 48) * 128 + col_off), _mm512_extracti32x4_epi32(d0, 3));
        _mm_storeu_si128((__m128i *)(dst_64x128 + (k1 +  0) * 128 + col_off), _mm512_castsi512_si128(d1));
        _mm_storeu_si128((__m128i *)(dst_64x128 + (k1 + 16) * 128 + col_off), _mm512_extracti32x4_epi32(d1, 1));
        _mm_storeu_si128((__m128i *)(dst_64x128 + (k1 + 32) * 128 + col_off), _mm512_extracti32x4_epi32(d1, 2));
        _mm_storeu_si128((__m128i *)(dst_64x128 + (k1 + 48) * 128 + col_off), _mm512_extracti32x4_epi32(d1, 3));
    }
}

static void stage1_witness_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    wit_ctx_t *ctx = (wit_ctx_t *)vctx;
    uint32_t blks_per = (N_HASHES >> 7) / (uint32_t)nt; /* 64 / 8 = 8 blocks of 128 hashes / core */
    uint32_t b0 = (uint32_t)tid * blks_per, b1 = b0 + blks_per;

    const __m512i id_mat  = _mm512_set1_epi64((long long)GFNI_ID_MAT);
    const __m512i aes_mat = _mm512_set1_epi64((long long)GFNI_AES_MAT);
    const __m512i sh_mask = _mm512_load_si512(GROSTL_SHIFT_P_MASK);
    const __m512i base_rc = _mm512_setr_epi64(0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70);

    /* 176 KB private 1 MB L2-hot scratch -> enables 128B full-line stores to contiguous [r][c][h]! */
    uint8_t st_m[64 * 128] __attribute__((aligned(64)));
    uint8_t st_o[64 * 128] __attribute__((aligned(64)));
    uint8_t st_x[N_ROUNDS][64 * 128] __attribute__((aligned(64)));
    uint8_t st_y[N_ROUNDS][64 * 128] __attribute__((aligned(64)));

    for (uint32_t h_hi = b0; h_hi < b1; h_hi++) {
        uint32_t h_base = h_hi << 7;

        /* 1. Process 128 hashes in 8 groups of 16 (4-way ILP GFNI + AVX-512 16x64 transpose!) */
        for (int g = 0; g < 8; g++) {
            __m512i m0[16], st[16], xr[16], yr[16];
            for (int i = 0; i < 16; i++) {
                m0[i] = _mm512_loadu_si512(ctx->inputs + (size_t)(h_base + g * 16 + i) * 64);
                st[i] = m0[i];
            }
            transpose_16x64_u8_store(m0, st_m, g);

            for (int r = 0; r < N_ROUNDS; r++) {
                __m512i rc = _mm512_xor_si512(base_rc, _mm512_set1_epi64((long long)r));
                for (int i = 0; i < 16; i += 4) {
                    __m512i x0 = _mm512_xor_si512(st[i + 0], rc), x1 = _mm512_xor_si512(st[i + 1], rc);
                    __m512i x2 = _mm512_xor_si512(st[i + 2], rc), x3 = _mm512_xor_si512(st[i + 3], rc);
                    xr[i + 0] = x0; xr[i + 1] = x1; xr[i + 2] = x2; xr[i + 3] = x3;
                    __m512i y0 = _mm512_gf2p8affineinv_epi64_epi8(x0, id_mat, 0x00);
                    __m512i y1 = _mm512_gf2p8affineinv_epi64_epi8(x1, id_mat, 0x00);
                    __m512i y2 = _mm512_gf2p8affineinv_epi64_epi8(x2, id_mat, 0x00);
                    __m512i y3 = _mm512_gf2p8affineinv_epi64_epi8(x3, id_mat, 0x00);
                    yr[i + 0] = y0; yr[i + 1] = y1; yr[i + 2] = y2; yr[i + 3] = y3;
                    __m512i s0 = _mm512_gf2p8affine_epi64_epi8(y0, aes_mat, 0x63);
                    __m512i s1 = _mm512_gf2p8affine_epi64_epi8(y1, aes_mat, 0x63);
                    __m512i s2 = _mm512_gf2p8affine_epi64_epi8(y2, aes_mat, 0x63);
                    __m512i s3 = _mm512_gf2p8affine_epi64_epi8(y3, aes_mat, 0x63);
                    st[i + 0] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, s0));
                    st[i + 1] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, s1));
                    st[i + 2] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, s2));
                    st[i + 3] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, s3));
                }
                transpose_16x64_u8_store(xr, st_x[r], g);
                transpose_16x64_u8_store(yr, st_y[r], g);
            }
            for (int i = 0; i < 16; i++) st[i] = _mm512_xor_si512(st[i], m0[i]);
            transpose_16x64_u8_store(st, st_o, g);
        }

        /* 2. Write 128-byte full cache-line chunks to contiguous [r][c][h] X_bytes & Y_bytes! */
        for (int r = 0; r < N_ROUNDS; r++) {
            uint8_t *Xr = ctx->X_bytes + (size_t)r * 64u * X_STRIDE + h_base;
            uint8_t *Yr = ctx->Y_bytes + (size_t)r * 64u * X_STRIDE + h_base;
            for (int c = 0; c < 64; c++) {
                _mm512_store_si512(Xr + (size_t)c * X_STRIDE +  0, _mm512_load_si512(st_x[r] + c * 128 +  0));
                _mm512_store_si512(Xr + (size_t)c * X_STRIDE + 64, _mm512_load_si512(st_x[r] + c * 128 + 64));
                _mm512_store_si512(Yr + (size_t)c * X_STRIDE +  0, _mm512_load_si512(st_y[r] + c * 128 +  0));
                _mm512_store_si512(Yr + (size_t)c * X_STRIDE + 64, _mm512_load_si512(st_y[r] + c * 128 + 64));
            }
        }

        /* 3. Fast AVX-512 bit-slicing directly from L2-hot st_m, st_y[0..9], st_o! */
        const uint8_t *st_ptrs[12];
        st_ptrs[0] = st_m;
        for (int r = 0; r < N_ROUNDS; r++) st_ptrs[1 + r] = st_y[r];
        st_ptrs[11] = st_o;

        for (int m = 0; m < N_POLYS; m++) {
            uint64_t *dst64 = (uint64_t *)ctx->polys[m];
            for (int s = 0; s < 4; s++) {
                const uint8_t *src_st = st_ptrs[4 * m + s];
                for (int c = 0; c < 64; c++) {
                    __m512i vlo = _mm512_load_si512(src_st + c * 128 + 0);
                    __m512i vhi = _mm512_load_si512(src_st + c * 128 + 64);
                    uint32_t v_base = (h_hi << 11) | ((uint32_t)s << 9) | ((uint32_t)c << 3);
                    for (int b = 7; b >= 0; b--) {
                        uint64_t mlo = (uint64_t)_mm512_movepi8_mask(vlo);
                        uint64_t mhi = (uint64_t)_mm512_movepi8_mask(vhi);
                        size_t idx = (size_t)(v_base + (uint32_t)b) * 2;
                        dst64[idx + 0] = mlo;
                        dst64[idx + 1] = mhi;
                        vlo = _mm512_add_epi8(vlo, vlo);
                        vhi = _mm512_add_epi8(vhi, vhi);
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * STAGE 2: 8-CORE CCD-LOCAL 1-LEVEL TOP1 GFNI ADDITIVE NTT + STREAMING BLAKE3!
 * (6 MB polys 100% local CCD L3 -> 24 MB RS codeword, ONLY 2 read streams & 1 GFNI madd!)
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

static inline __attribute__((always_inline)) void transpose_16x16_u32(const __m512i in[16], __m512i out[16]) {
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
        __m512i q0 = u[k], q1 = u[4 + k], q2 = u[8 + k], q3 = u[12 + k];
        __m512i a0 = _mm512_shuffle_i32x4(q0, q1, 0x44), a1 = _mm512_shuffle_i32x4(q0, q1, 0xee);
        __m512i a2 = _mm512_shuffle_i32x4(q2, q3, 0x44), a3 = _mm512_shuffle_i32x4(q2, q3, 0xee);
        out[k + 0]  = _mm512_shuffle_i32x4(a0, a2, 0x88);
        out[k + 4]  = _mm512_shuffle_i32x4(a0, a2, 0xdd);
        out[k + 8]  = _mm512_shuffle_i32x4(a1, a3, 0x88);
        out[k + 12] = _mm512_shuffle_i32x4(a1, a3, 0xdd);
    }
}

static inline __attribute__((always_inline)) void store_cv16_aos(const __m512i cv[8], uint8_t out[16][32]) {
    __m512i lo[4], hi[4];
    b3_soa4_to_aos4zmm(cv[0], cv[1], cv[2], cv[3], &lo[0], &lo[1], &lo[2], &lo[3]);
    b3_soa4_to_aos4zmm(cv[4], cv[5], cv[6], cv[7], &hi[0], &hi[1], &hi[2], &hi[3]);
    for (int g = 0; g < 4; g++) {
        __m512i p0 = _mm512_shuffle_i32x4(lo[g], hi[g], 0x44), p1 = _mm512_shuffle_i32x4(lo[g], hi[g], 0xee);
        _mm512_storeu_si512((void *)out[4 * g + 0], _mm512_shuffle_i32x4(p0, p0, 0xd8));
        _mm512_storeu_si512((void *)out[4 * g + 2], _mm512_shuffle_i32x4(p1, p1, 0xd8));
    }
}

static inline void b3_hash_parent_scalar(const uint8_t l[32], const uint8_t r[32], uint8_t out[32]) {
    uint32_t cv[8] = {B3_IV0, B3_IV1, B3_IV2, B3_IV3, B3_IV4, B3_IV5, B3_IV6, B3_IV7}, m[16], o[16];
    memcpy(m, l, 32); memcpy(m + 8, r, 32); b3_compress_scalar(cv, m, 0, 64, B3_PARENT, o); memcpy(out, o, 32);
}

static inline void b3_hash_leaf64_scalar(const uint8_t data[64], uint8_t out[32]) {
    uint32_t cv[8] = {B3_IV0, B3_IV1, B3_IV2, B3_IV3, B3_IV4, B3_IV5, B3_IV6, B3_IV7}, m[16], o[16];
    memcpy(m, data, 64); b3_compress_scalar(cv, m, 0, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, o); memcpy(out, o, 32);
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
        if (lvl >= 16) for (uint32_t i = 0; i < lvl; i += 16) b3_hash_parents_16x(nodes + 2 * (lvl + i), nodes + lvl + i);
        else for (uint32_t i = 0; i < lvl; i++) b3_hash_parent_scalar(nodes[2 * (lvl + i)], nodes[2 * (lvl + i) + 1], nodes[lvl + i]);
    }
}

typedef struct {
    const uint8_t *polys[N_POLYS];
    __m512i       *polys_lo[N_CHUNKS]; /* 6 x 8,192 ZMMs = 3 MB contiguous even bytes */
    __m512i       *polys_hi[N_CHUNKS]; /* 6 x 8,192 ZMMs = 3 MB contiguous odd bytes  */
} split_polys_ctx_t;

/* 8-Core Pre-Split of polys[0..2] (6 MB) -> contiguous de-interleaved polys_lo/hi[0..5] (6 MB)!
 * Runs ONCE (instead of 8x inside commit_fused_worker): cuts VPERMI2B by 8x and L3 reads by 2x! */
static void stage2_split_polys_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    split_polys_ctx_t *ctx = (split_polys_ctx_t *)vctx;
    uint32_t j_per = N_K / (uint32_t)nt; /* 1,024 pts/core */
    uint32_t j0 = (uint32_t)tid * j_per, j1 = j0 + j_per;

    static const uint8_t __attribute__((aligned(64))) idx_even_b[64] = {
         0, 2, 4, 6, 8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48,50,52,54,56,58,60,62,
        64,66,68,70,72,74,76,78,80,82,84,86,88,90,92,94,96,98,100,102,104,106,108,110,112,114,116,118,120,122,124,126
    };
    static const uint8_t __attribute__((aligned(64))) idx_odd_b[64] = {
         1, 3, 5, 7, 9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,41,43,45,47,49,51,53,55,57,59,61,63,
        65,67,69,71,73,75,77,79,81,83,85,87,89,91,93,95,97,99,101,103,105,107,109,111,113,115,117,119,121,123,125,127
    };
    const __m512i idx_even = _mm512_load_si512(idx_even_b), idx_odd = _mm512_load_si512(idx_odd_b);

    for (int m = 0; m < N_POLYS; m++) {
        const uint8_t * __restrict__ src = ctx->polys[m];
        __m512i * __restrict__ lo0 = ctx->polys_lo[2 * m + 0], * __restrict__ hi0 = ctx->polys_hi[2 * m + 0];
        __m512i * __restrict__ lo1 = ctx->polys_lo[2 * m + 1], * __restrict__ hi1 = ctx->polys_hi[2 * m + 1];
        for (uint32_t j = j0; j < j1; j++) {
            const uint8_t *p = src + (size_t)j * 256u;
            __m512i z0a = _mm512_load_si512(p +   0), z0b = _mm512_load_si512(p +  64);
            __m512i z1a = _mm512_load_si512(p + 128), z1b = _mm512_load_si512(p + 192);
            lo0[j] = _mm512_permutex2var_epi8(z0a, idx_even, z0b);
            hi0[j] = _mm512_permutex2var_epi8(z0a, idx_odd,  z0b);
            lo1[j] = _mm512_permutex2var_epi8(z1a, idx_even, z1b);
            hi1[j] = _mm512_permutex2var_epi8(z1a, idx_odd,  z1b);
        }
    }
}

typedef struct {
    const __m512i *polys_lo[N_CHUNKS];
    const __m512i *polys_hi[N_CHUNKS];
    uint8_t      (*tree0)[32];
} commit_ctx_t;

/* ZERO-DRAM-WRITE Stage 2 Commit!
 * Reads 100% contiguous L3-hot polys_lo/hi (ZERO VPERMI2B, ZERO stride waste),
 * runs L2-hot GFNI Additive NTT + 16x AVX-512 BLAKE3 Merkle leaf & subtree commit,
 * and skips writing 24 MB/CCD (48 MB total) of cw_lo/cw_hi to DDR5!
 * The 64..100 queried leaves (~0.6%) are evaluated on-demand in Stage 4 O5 (~0.06 ms)! */
static void commit_fused_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt;
    commit_ctx_t *ctx = (commit_ctx_t *)vctx;
    const uint32_t coset = (uint32_t)tid >> 1, b12 = (uint32_t)tid & 1u;
    const uint32_t x_base = (coset << 13) | (b12 << 12), leaf_base = x_base >> 1;

    /* 1-Level Top1 (i = 12): ONLY 2 contiguous read streams and 1 GFNI madd (0 VPERMI2B!) */
    const uint16_t coeff_A = g_what_flat[12][coset] ^ (uint16_t)b12;
    const gfni_tw_t tA = make_gfni_tw(coeff_A);
    const __m512i vA0 = _mm512_set1_epi8((char)tA.w0), vAc = _mm512_set1_epi8((char)tA.w1c);
    const __m512i vA1 = _mm512_set1_epi8((char)tA.w1), vAs = _mm512_set1_epi8((char)tA.wsum);

    __m512i *buf_lo = scr->buf_lo, *buf_hi = scr->buf_hi, *cv_soa = scr->cv_soa;

    const __m512i iv0 = _mm512_set1_epi32((int)B3_IV0), iv1 = _mm512_set1_epi32((int)B3_IV1);
    const __m512i iv2 = _mm512_set1_epi32((int)B3_IV2), iv3 = _mm512_set1_epi32((int)B3_IV3);
    const __m512i iv4 = _mm512_set1_epi32((int)B3_IV4), iv5 = _mm512_set1_epi32((int)B3_IV5);
    const __m512i iv6 = _mm512_set1_epi32((int)B3_IV6), iv7 = _mm512_set1_epi32((int)B3_IV7);
    for (int g = 0; g < Q_COSET_LEAVES / 16; g++) {
        cv_soa[8 * g + 0] = iv0; cv_soa[8 * g + 1] = iv1; cv_soa[8 * g + 2] = iv2; cv_soa[8 * g + 3] = iv3;
        cv_soa[8 * g + 4] = iv4; cv_soa[8 * g + 5] = iv5; cv_soa[8 * g + 6] = iv6; cv_soa[8 * g + 7] = iv7;
    }

    for (int c = 0; c < N_CHUNKS; c++) {
        const __m512i * __restrict__ plo0 = ctx->polys_lo[c],        * __restrict__ phi0 = ctx->polys_hi[c];
        const __m512i * __restrict__ plo1 = ctx->polys_lo[c] + 4096, * __restrict__ phi1 = ctx->polys_hi[c] + 4096;
        if (coeff_A == 0) {
            for (uint32_t j = 0; j < Q_COSET_PTS; j++) {
                buf_lo[j] = plo0[j];
                buf_hi[j] = phi0[j];
            }
        } else if (coeff_A == 1) {
            for (uint32_t j = 0; j < Q_COSET_PTS; j++) {
                buf_lo[j] = _mm512_xor_si512(plo0[j], plo1[j]);
                buf_hi[j] = _mm512_xor_si512(phi0[j], phi1[j]);
            }
        } else {
            for (uint32_t j = 0; j < Q_COSET_PTS; j++) {
                __m512i al = plo0[j], ah = phi0[j];
                gfni_madd_64x(&al, &ah, plo1[j], phi1[j], vA0, vAc, vA1, vAs);
                buf_lo[j] = al; buf_hi[j] = ah;
            }
        }
        for (int i = 11; i >= 8; i--) {
            uint32_t half = 1u << i, stride = half << 1;
            for (uint32_t blk = 0; blk < Q_COSET_PTS; blk += stride) {
                gfni_tw_t tw = g_gfni_tw[i][(x_base | blk) >> (i + 1)];
                __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                for (uint32_t j = 0; j < half; j++)
                    gfni_bfly_64x(&buf_lo[blk + j], &buf_hi[blk + j], &buf_lo[blk + j + half], &buf_hi[blk + j + half], vw0, vwc, vw1, vws);
            }
        }
        for (uint32_t sb = 0; sb < Q_COSET_PTS; sb += 256) {
            __m512i *slo = buf_lo + sb, *shi = buf_hi + sb;
            for (int i = 7; i >= 2; i--) {
                uint32_t half = 1u << i, stride = half << 1;
                for (uint32_t blk = 0; blk < 256; blk += stride) {
                    gfni_tw_t tw = g_gfni_tw[i][(x_base | (sb + blk)) >> (i + 1)];
                    __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                    __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                    for (uint32_t j = 0; j < half; j++)
                        gfni_bfly_64x(&slo[blk + j], &shi[blk + j], &slo[blk + j + half], &shi[blk + j + half], vw0, vwc, vw1, vws);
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
            uint32_t g_base = sb >> 5;
            for (uint32_t g = 0; g < 8; g++) {
                __m512i *cv = cv_soa + 8 * (g_base + g), raw[16], m[16];
                uint32_t pt0 = g * 32;
                for (int k = 0; k < 16; k++) raw[k] = slo[pt0 + 2 * k];
                transpose_16x16_u32(raw, m);
                b3_compress_16x_full_out32(cv, m, 64, (c == 0) ? B3_CHUNK_START : 0, cv);
                for (int k = 0; k < 16; k++) raw[k] = shi[pt0 + 2 * k];
                transpose_16x16_u32(raw, m);
                b3_compress_16x_full_out32(cv, m, 64, 0, cv);
                for (int k = 0; k < 16; k++) raw[k] = slo[pt0 + 2 * k + 1];
                transpose_16x16_u32(raw, m);
                b3_compress_16x_full_out32(cv, m, 64, 0, cv);
                for (int k = 0; k < 16; k++) raw[k] = shi[pt0 + 2 * k + 1];
                transpose_16x16_u32(raw, m);
                b3_compress_16x_full_out32(cv, m, 64, (c == N_CHUNKS - 1) ? (B3_CHUNK_END | B3_ROOT) : 0, cv);
            }
        }
    }
    uint8_t (*leaf_dst)[32] = ctx->tree0 + N_LEAVES0 + leaf_base;
    for (int g = 0; g < Q_COSET_LEAVES / 16; g++) store_cv16_aos(cv_soa + 8 * g, leaf_dst + 16 * g);
    uint32_t lvl_off = N_LEAVES0 >> 1, base_i = leaf_base >> 1, cnt = Q_COSET_LEAVES >> 1;
    while (cnt >= 1) {
        if (cnt >= 16) for (uint32_t i = 0; i < cnt; i += 16) b3_hash_parents_16x(ctx->tree0 + 2 * (lvl_off + base_i + i), ctx->tree0 + lvl_off + base_i + i);
        else for (uint32_t i = 0; i < cnt; i++) b3_hash_parent_scalar(ctx->tree0[2 * (lvl_off + base_i + i)], ctx->tree0[2 * (lvl_off + base_i + i) + 1], ctx->tree0[lvl_off + base_i + i]);
        lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
    }
}

/* ============================================================================
 * Fiat-Shamir Transcript (BLAKE3)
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
 * Binary-Tree AVX-512 256-Bucket Collapse -> 8 Bit Sums + Iota8 Weighted Sum!
 * ============================================================================ */
static inline __attribute__((always_inline)) void collapse_256_bkt_bits(
    __m128i * __restrict__ bb, gf128_t out[8]
) {
    __m512i *v = (__m512i *)bb;
    __m512i a7 = _mm512_setzero_si512();
    for (int i = 0; i < 32; i++) { __m512i hi = v[i + 32]; a7 = _mm512_xor_si512(a7, hi); v[i] = _mm512_xor_si512(v[i], hi); }
    out[7] = gf128_hsum_x4(a7);
    __m512i a6 = _mm512_setzero_si512();
    for (int i = 0; i < 16; i++) { __m512i hi = v[i + 16]; a6 = _mm512_xor_si512(a6, hi); v[i] = _mm512_xor_si512(v[i], hi); }
    out[6] = gf128_hsum_x4(a6);
    __m512i a5 = _mm512_setzero_si512();
    for (int i = 0; i < 8; i++)  { __m512i hi = v[i + 8];  a5 = _mm512_xor_si512(a5, hi); v[i] = _mm512_xor_si512(v[i], hi); }
    out[5] = gf128_hsum_x4(a5);
    __m512i a4 = _mm512_setzero_si512();
    for (int i = 0; i < 4; i++)  { __m512i hi = v[i + 4];  a4 = _mm512_xor_si512(a4, hi); v[i] = _mm512_xor_si512(v[i], hi); }
    out[4] = gf128_hsum_x4(a4);
    __m512i a3 = _mm512_xor_si512(v[2], v[3]); v[0] = _mm512_xor_si512(v[0], v[2]); v[1] = _mm512_xor_si512(v[1], v[3]);
    out[3] = gf128_hsum_x4(a3);
    out[2] = gf128_hsum_x4(v[1]); v[0] = _mm512_xor_si512(v[0], v[1]);
    _mm_storeu_si128((__m128i *)out[1].w, _mm_xor_si128(bb[2], bb[3]));
    _mm_storeu_si128((__m128i *)out[0].w, _mm_xor_si128(bb[1], bb[3]));
}

static inline gf128_t collapse_256_bkt_iota8(__m128i * __restrict__ bb) {
    gf128_t bits[8];
    collapse_256_bkt_bits(bb, bits);
    __m512i s0 = gf128_mul_x4(_mm512_loadu_si512(&bits[0]), _mm512_loadu_si512(&IOTA16_BASIS[0]));
    __m512i s1 = gf128_mul_x4(_mm512_loadu_si512(&bits[4]), _mm512_loadu_si512(&IOTA16_BASIS[4]));
    return gf128_hsum_x4(_mm512_xor_si512(s0, s1));
}

/* ============================================================================
 * STAGE 3: 20-ROUND ALIEN GRUEN DEGREE-3 GRØSTL-P512 S-BOX ZEROCHECK (v3)!
 *   Proves: X^2*Y + X == 0 AND X*Y^2 + Y == 0
 *   for ALL 10 rounds x 64 cells x 16,384 hashes (10,485,760 AES S-boxes!)
 *   - R0:      Pure GF(2^8) VGF2P8MULB + 4x 256-entry L1D byte buckets (16.6 KB)
 *              + 1-instr vptestmb zero-skip on o0 (0 vpclmulqdq in inner loop!)
 *   - R1..R4:  Compile-time unrolled VPSHUFB Nibble-LUT (1..8 KB L1D!) +
 *              46-clmul X^2*(Y*e) + VPSHUFB 2-clmul squaring!
 *   - R5..R19: L3-resident 5-clmul Karatsuba fold + 46-clmul unreduced eval!
 * ============================================================================ */

/* Gruen Degree-3 Lagrange Eval at z from (q0, q1, q2, q3) at {0, 1, w2, w3} */
static gf128_t lagrange3_eval_nodes(
    gf128_t q0, gf128_t q1, gf128_t q2, gf128_t q3,
    gf128_t z, gf128_t w2, gf128_t w3, gf128_t inv6
) {
    gf128_t z1  = gf128_add(z, gf128_one());
    gf128_t zw2 = gf128_add(z, w2);
    gf128_t zw3 = gf128_add(z, w3);
    gf128_t p01 = gf128_mul(z, z1);
    gf128_t p23 = gf128_mul(zw2, zw3);
    gf128_t num = gf128_add(
        gf128_add(gf128_mul(q0, gf128_mul(z1, p23)), gf128_mul(q1, gf128_mul(z, p23))),
        gf128_add(gf128_mul(q2, gf128_mul(p01, zw3)), gf128_mul(q3, gf128_mul(p01, zw2)))
    );
    return gf128_mul(num, inv6);
}

/* Round 0: ZERO-BUCKET Psi-Basis Pure GF(2^8) VPSHUFB + VGF2P8MULB Kernel!
 * ZERO buckets, ZERO memset, ZERO collapse, ZERO scalar loop, ZERO vpclmulqdq! */
typedef struct {
    const uint8_t  *X_bytes, *Y_bytes; /* [10][64][X_STRIDE] */
    const __m512i  *eq_hash_psi;       /* 2,048 ZMMs (128 KB, 4-way striped Psi(eq_hash)!) */
    const gf128_t  *eq_cell_r0;        /* 32 elems (r_zc[1..5]) */
    const gf128_t  *gam_A, *gam_B;
    gf128_t         p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} zc_r0_ctx_t;

static void zc_r0_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    zc_r0_ctx_t *ctx = (zc_r0_ctx_t *)vctx;
    uint32_t s_per = (uint32_t)(N_ROUNDS * 32) / (uint32_t)nt;
    uint32_t s0 = (uint32_t)tid * s_per, s1 = s0 + s_per;

    const __m512i * __restrict__ eq_psi = ctx->eq_hash_psi;
    const __m512i v2 = _mm512_set1_epi8(2);
    const __m512i v1 = _mm512_set1_epi8(1);

    gf128_t acc_q0 = gf128_zero(), acc_q2 = gf128_zero(), acc_q3 = gf128_zero();

    for (uint32_t slot = s0; slot < s1; slot++) {
        uint32_t r = slot >> 5, p = slot & 31u;
        size_t rp_off = ((size_t)r * 64u + 2u * p) * X_STRIDE;
        const uint8_t *xev = ctx->X_bytes + rp_off, *xod = xev + X_STRIDE;
        const uint8_t *yev = ctx->Y_bytes + rp_off, *yod = yev + X_STRIDE;

        __m512i acc2a = _mm512_setzero_si512(), acc2b = _mm512_setzero_si512();
        __m512i acc3a = _mm512_setzero_si512(), acc3b = _mm512_setzero_si512();
        __m512i acc0a = _mm512_setzero_si512(), acc0b = _mm512_setzero_si512();
        int has_nz0 = 0;

        for (uint32_t h = 0; h < N_HASHES; h += 64) {
            __m512i x0 = _mm512_load_si512(xev + h), x1 = _mm512_load_si512(xod + h);
            __m512i y0 = _mm512_load_si512(yev + h), y1 = _mm512_load_si512(yod + h);
            __m512i dx = _mm512_xor_si512(x0, x1),   dy = _mm512_xor_si512(y0, y1);
            const __m512i *ep = eq_psi + (h >> 2);

            /* t = 0: 1-instr zero check skips 100% of honest blocks (100% sound on tampers!) */
            __m512i x0s = _mm512_gf2p8mul_epi8(x0, x0), y0s = _mm512_gf2p8mul_epi8(y0, y0);
            __m512i v0a = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0s, y0), x0);
            __m512i v0b = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0, y0s), y0);
            if (__builtin_expect((_mm512_test_epi8_mask(v0a, v0a) | _mm512_test_epi8_mask(v0b, v0b)) != 0, 0)) {
                has_nz0 = 1;
                __m512i vq = _mm512_setzero_si512();
                for (int q = 0; q < 16; q++) {
                    __m512i eq = ep[q];
                    acc0a = _mm512_xor_si512(acc0a, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v0a, vq), eq));
                    acc0b = _mm512_xor_si512(acc0b, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v0b, vq), eq));
                    vq = _mm512_add_epi8(vq, v1);
                }
            }

            __m512i x2  = _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(dx, v2));
            __m512i y2  = _mm512_xor_si512(y0, _mm512_gf2p8mul_epi8(dy, v2));
            __m512i x2s = _mm512_gf2p8mul_epi8(x2, x2), y2s = _mm512_gf2p8mul_epi8(y2, y2);
            __m512i x3  = _mm512_xor_si512(x2, dx), y3 = _mm512_xor_si512(y2, dy);
            __m512i x3s = _mm512_gf2p8mul_epi8(x3, x3), y3s = _mm512_gf2p8mul_epi8(y3, y3);

            __m512i v2a = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2s, y2), x2);
            __m512i v2b = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2, y2s), y2);
            __m512i v3a = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x3s, y3), x3);
            __m512i v3b = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x3, y3s), y3);

            __m512i vq = _mm512_setzero_si512();
            for (int q = 0; q < 16; q++) {
                __m512i eq = ep[q];
                acc2a = _mm512_xor_si512(acc2a, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v2a, vq), eq));
                acc2b = _mm512_xor_si512(acc2b, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v2b, vq), eq));
                acc3a = _mm512_xor_si512(acc3a, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v3a, vq), eq));
                acc3b = _mm512_xor_si512(acc3b, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v3b, vq), eq));
                vq = _mm512_add_epi8(vq, v1);
            }
        }

        gf128_t wA = gf128_mul(ctx->gam_A[r], ctx->eq_cell_r0[p]);
        gf128_t wB = gf128_mul(ctx->gam_B[r], ctx->eq_cell_r0[p]);
        if (__builtin_expect(has_nz0, 0)) {
            acc_q0 = gf128_add(acc_q0, gf128_add(gf128_mul(wA, psi_inv_zmm(acc0a)),
                                                 gf128_mul(wB, psi_inv_zmm(acc0b))));
        }
        acc_q2 = gf128_add(acc_q2, gf128_add(gf128_mul(wA, psi_inv_zmm(acc2a)),
                                             gf128_mul(wB, psi_inv_zmm(acc2b))));
        acc_q3 = gf128_add(acc_q3, gf128_add(gf128_mul(wA, psi_inv_zmm(acc3a)),
                                             gf128_mul(wB, psi_inv_zmm(acc3b))));
    }
    ctx->p_q0[tid] = acc_q0; ctx->p_q2[tid] = acc_q2; ctx->p_q3[tid] = acc_q3;
}

/* Round 1: ZERO-BUCKET Psi-Basis Pure GF(2^8) Polynomial-in-z0 Kernel!
 * 10 ZMM accumulators + 10 ZMM outputs = 20 ZMMs <= 32 -> ZERO spills, ZERO buckets, ZERO vpclmulqdq! */
typedef struct {
    const uint8_t  *X_bytes, *Y_bytes; /* [10][64][X_STRIDE] */
    const __m512i  *eq_hash_psi;       /* 2,048 ZMMs (128 KB, 4-way striped Psi(eq_hash)!) */
    const gf128_t  *eq_cell_r1;        /* 16 elems (r_zc[2..5]) */
    const gf128_t  *gam_A, *gam_B;
    gf128_t         z0;
    gf128_t         p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} zc_r1_gf8_ctx_t;

static void zc_r1_gf8_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    zc_r1_gf8_ctx_t *ctx = (zc_r1_gf8_ctx_t *)vctx;
    uint32_t s_per = (uint32_t)(N_ROUNDS * 16) / (uint32_t)nt;
    uint32_t s0 = (uint32_t)tid * s_per, s1 = s0 + s_per;

    const __m512i * __restrict__ eq_psi = ctx->eq_hash_psi;
    const __m512i v2 = _mm512_set1_epi8(2);
    const __m512i v1 = _mm512_set1_epi8(1);

    gf128_t z1 = ctx->z0, z2 = gf128_sq(z1), z3 = gf128_mul(z2, z1);
    gf128_t z1_3 = gf128_add(z1, z3), z2_3 = gf128_add(z2, z3);
    gf128_t acc_q0 = gf128_zero(), acc_q2 = gf128_zero(), acc_q3 = gf128_zero();

    for (uint32_t slot = s0; slot < s1; slot++) {
        uint32_t r = slot >> 4, p = slot & 15u;
        size_t rp_off = ((size_t)r * 64u + 4u * p) * X_STRIDE;

        for (int pass = 0; pass < 2; pass++) {
            const uint8_t *xp = ((pass == 0) ? ctx->X_bytes : ctx->Y_bytes) + rp_off;
            const uint8_t *yp = ((pass == 0) ? ctx->Y_bytes : ctx->X_bytes) + rp_off;

            __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
            __m512i acc2 = _mm512_setzero_si512(), acc3 = _mm512_setzero_si512();
            __m512i acc4 = _mm512_setzero_si512(), acc5 = _mm512_setzero_si512();
            __m512i acc6 = _mm512_setzero_si512(), acc7 = _mm512_setzero_si512();
            __m512i acc8 = _mm512_setzero_si512(), acc9 = _mm512_setzero_si512();
            __m512i acct0 = _mm512_setzero_si512(), acct1 = _mm512_setzero_si512();
            int has_nz0 = 0;

            for (uint32_t h = 0; h < N_HASHES; h += 64) {
                __m512i a0  = _mm512_load_si512(xp + 0u * X_STRIDE + h);
                __m512i x01 = _mm512_load_si512(xp + 1u * X_STRIDE + h);
                __m512i a1  = _mm512_load_si512(xp + 2u * X_STRIDE + h);
                __m512i x11 = _mm512_load_si512(xp + 3u * X_STRIDE + h);
                __m512i c0  = _mm512_load_si512(yp + 0u * X_STRIDE + h);
                __m512i y01 = _mm512_load_si512(yp + 1u * X_STRIDE + h);
                __m512i c1  = _mm512_load_si512(yp + 2u * X_STRIDE + h);
                __m512i y11 = _mm512_load_si512(yp + 3u * X_STRIDE + h);

                __m512i b0 = _mm512_xor_si512(a0, x01), b1 = _mm512_xor_si512(a1, x11);
                __m512i d0 = _mm512_xor_si512(c0, y01), d1 = _mm512_xor_si512(c1, y11);
                __m512i da = _mm512_xor_si512(a0, a1),  db = _mm512_xor_si512(b0, b1);
                __m512i dc = _mm512_xor_si512(c0, c1),  dd = _mm512_xor_si512(d0, d1);
                const __m512i *ep = eq_psi + (h >> 2);

                /* t = 0: check c0_0 == 0 and c1_0^c2_0^c3_0 == 0 (100% sound on tampers!) */
                __m512i a0s  = _mm512_gf2p8mul_epi8(a0, a0), b0s = _mm512_gf2p8mul_epi8(b0, b0);
                __m512i c0_0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a0s, c0), a0);
                __m512i vo0  = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a0s, d0), b0);
                __m512i vo1  = _mm512_gf2p8mul_epi8(b0s, c0);
                __m512i c3_0 = _mm512_gf2p8mul_epi8(b0s, d0);
                __m512i vchk = _mm512_ternarylogic_epi64(vo0, vo1, c3_0, 0x96);
                if (__builtin_expect((_mm512_test_epi8_mask(c0_0, c0_0) | _mm512_test_epi8_mask(vchk, vchk)) != 0, 0)) {
                    has_nz0 = 1;
                    __m512i vq = _mm512_setzero_si512();
                    for (int q = 0; q < 16; q++) {
                        __m512i eq = ep[q];
                        acct0 = _mm512_xor_si512(acct0, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(c0_0, vq), eq));
                        acct1 = _mm512_xor_si512(acct1, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vchk, vq), eq));
                        vq = _mm512_add_epi8(vq, v1);
                    }
                }

                __m512i a2 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(da, v2));
                __m512i b2 = _mm512_xor_si512(b0, _mm512_gf2p8mul_epi8(db, v2));
                __m512i c2 = _mm512_xor_si512(c0, _mm512_gf2p8mul_epi8(dc, v2));
                __m512i d2 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(dd, v2));
                __m512i a2s = _mm512_gf2p8mul_epi8(a2, a2), b2s = _mm512_gf2p8mul_epi8(b2, b2);

                __m512i a3 = _mm512_xor_si512(a2, da), b3 = _mm512_xor_si512(b2, db);
                __m512i c3 = _mm512_xor_si512(c2, dc), d3 = _mm512_xor_si512(d2, dd);
                __m512i a3s = _mm512_gf2p8mul_epi8(a3, a3), b3s = _mm512_gf2p8mul_epi8(b3, b3);

                __m512i vo2 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a2s, c2), a2);
                __m512i vo3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a2s, d2), b2);
                __m512i vo4 = _mm512_gf2p8mul_epi8(b2s, c2);
                __m512i vo5 = _mm512_gf2p8mul_epi8(b2s, d2);
                __m512i vo6 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a3s, c3), a3);
                __m512i vo7 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a3s, d3), b3);
                __m512i vo8 = _mm512_gf2p8mul_epi8(b3s, c3);
                __m512i vo9 = _mm512_gf2p8mul_epi8(b3s, d3);

                __m512i vq = _mm512_setzero_si512();
                for (int q = 0; q < 16; q++) {
                    __m512i eq = ep[q];
                    acc0 = _mm512_xor_si512(acc0, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo0, vq), eq));
                    acc1 = _mm512_xor_si512(acc1, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo1, vq), eq));
                    acc2 = _mm512_xor_si512(acc2, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo2, vq), eq));
                    acc3 = _mm512_xor_si512(acc3, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo3, vq), eq));
                    acc4 = _mm512_xor_si512(acc4, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo4, vq), eq));
                    acc5 = _mm512_xor_si512(acc5, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo5, vq), eq));
                    acc6 = _mm512_xor_si512(acc6, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo6, vq), eq));
                    acc7 = _mm512_xor_si512(acc7, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo7, vq), eq));
                    acc8 = _mm512_xor_si512(acc8, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo8, vq), eq));
                    acc9 = _mm512_xor_si512(acc9, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo9, vq), eq));
                    vq = _mm512_add_epi8(vq, v1);
                }
            }

            gf128_t w = gf128_mul((pass == 0) ? ctx->gam_A[r] : ctx->gam_B[r], ctx->eq_cell_r1[p]);
            gf128_t s_0 = gf128_add(gf128_mul(z1_3, psi_inv_zmm(acc0)),
                                    gf128_mul(z2_3, psi_inv_zmm(acc1)));
            if (__builtin_expect(has_nz0, 0)) {
                s_0 = gf128_add(s_0, gf128_add(psi_inv_zmm(acct0),
                                               gf128_mul(z3, psi_inv_zmm(acct1))));
            }
            gf128_t s_2 = gf128_add(
                gf128_add(psi_inv_zmm(acc2), gf128_mul(z1, psi_inv_zmm(acc3))),
                gf128_add(gf128_mul(z2, psi_inv_zmm(acc4)), gf128_mul(z3, psi_inv_zmm(acc5))));
            gf128_t s_3 = gf128_add(
                gf128_add(psi_inv_zmm(acc6), gf128_mul(z1, psi_inv_zmm(acc7))),
                gf128_add(gf128_mul(z2, psi_inv_zmm(acc8)), gf128_mul(z3, psi_inv_zmm(acc9))));

            acc_q0 = gf128_add(acc_q0, gf128_mul(w, s_0));
            acc_q2 = gf128_add(acc_q2, gf128_mul(w, s_2));
            acc_q3 = gf128_add(acc_q3, gf128_mul(w, s_3));
        }
    }
    ctx->p_q0[tid] = acc_q0; ctx->p_q2[tid] = acc_q2; ctx->p_q3[tid] = acc_q3;
}

/* Round 2: ZERO-BUCKET L1D-Tiled Psi-Basis Pure GF(2^8) VGF2P8MULB Kernel!
 * Uses exact char-2 identity: sum_i c_i^2 = 1 => X^2*Y + X = sum_{i,j} (c_i^2*c_j) * (x_i^2*y_j + x_j)!
 * Tiled in 1,024-hash L1D-hot blocks (32 KB) with 3 zero-spill sub-passes -> ZERO vpclmulqdq! */
typedef struct {
    const uint8_t  *X_bytes, *Y_bytes; /* [10][64][X_STRIDE] */
    const __m512i  *eq_hash_psi;       /* 2,048 ZMMs (128 KB, 4-way striped Psi(eq_hash)!) */
    const gf128_t  *eq_cell_r2;        /* 8 elems (r_zc[3..5]) */
    const gf128_t  *gam_A, *gam_B;
    gf128_t         eq_fold[4];        /* eq(z_zc[0..1]) */
    gf128_t         p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} zc_r2_gf8_ctx_t;

static __attribute__((noinline)) void r2_subpass_t0(
    const uint8_t * __restrict__ xp, const uint8_t * __restrict__ yp,
    const __m512i * __restrict__ eq_psi, uint32_t h0, uint32_t h1,
    __m512i acc_off[12], __m512i acc_diag[4], int *has_nz
) {
    const __m512i v1 = _mm512_set1_epi8(1);
    __m512i a0  = acc_off[0],  a1  = acc_off[1],  a2  = acc_off[2],  a3  = acc_off[3];
    __m512i a4  = acc_off[4],  a5  = acc_off[5],  a6  = acc_off[6],  a7  = acc_off[7];
    __m512i a8  = acc_off[8],  a9  = acc_off[9],  a10 = acc_off[10], a11 = acc_off[11];
    for (uint32_t h = h0; h < h1; h += 64) {
        __m512i x0 = _mm512_load_si512(xp + 0u * X_STRIDE + h), x1 = _mm512_load_si512(xp + 1u * X_STRIDE + h);
        __m512i x2 = _mm512_load_si512(xp + 2u * X_STRIDE + h), x3 = _mm512_load_si512(xp + 3u * X_STRIDE + h);
        __m512i y0 = _mm512_load_si512(yp + 0u * X_STRIDE + h), y1 = _mm512_load_si512(yp + 1u * X_STRIDE + h);
        __m512i y2 = _mm512_load_si512(yp + 2u * X_STRIDE + h), y3 = _mm512_load_si512(yp + 3u * X_STRIDE + h);
        __m512i x0s = _mm512_gf2p8mul_epi8(x0, x0), x1s = _mm512_gf2p8mul_epi8(x1, x1);
        __m512i x2s = _mm512_gf2p8mul_epi8(x2, x2), x3s = _mm512_gf2p8mul_epi8(x3, x3);
        const __m512i *ep = eq_psi + (h >> 2);

        __m512i d0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0s, y0), x0);
        __m512i d1 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x1s, y1), x1);
        __m512i d2 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2s, y2), x2);
        __m512i d3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x3s, y3), x3);
        if (__builtin_expect((_mm512_test_epi8_mask(d0, d0) | _mm512_test_epi8_mask(d1, d1) |
                              _mm512_test_epi8_mask(d2, d2) | _mm512_test_epi8_mask(d3, d3)) != 0, 0)) {
            *has_nz = 1;
            __m512i vq = _mm512_setzero_si512();
            for (int q = 0; q < 16; q++) {
                __m512i eq = ep[q];
                acc_diag[0] = _mm512_xor_si512(acc_diag[0], _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(d0, vq), eq));
                acc_diag[1] = _mm512_xor_si512(acc_diag[1], _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(d1, vq), eq));
                acc_diag[2] = _mm512_xor_si512(acc_diag[2], _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(d2, vq), eq));
                acc_diag[3] = _mm512_xor_si512(acc_diag[3], _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(d3, vq), eq));
                vq = _mm512_add_epi8(vq, v1);
            }
        }
        /* 12 off-diagonal (i != j) terms: (0,1),(0,2),(0,3),(1,0),(1,2),(1,3),(2,0),(2,1),(2,3),(3,0),(3,1),(3,2) */
        __m512i v01 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0s, y1), x1);
        __m512i v02 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0s, y2), x2);
        __m512i v03 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0s, y3), x3);
        __m512i v10 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x1s, y0), x0);
        __m512i v12 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x1s, y2), x2);
        __m512i v13 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x1s, y3), x3);
        __m512i v20 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2s, y0), x0);
        __m512i v21 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2s, y1), x1);
        __m512i v23 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2s, y3), x3);
        __m512i v30 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x3s, y0), x0);
        __m512i v31 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x3s, y1), x1);
        __m512i v32 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x3s, y2), x2);

        __m512i vq = _mm512_setzero_si512();
        for (int q = 0; q < 16; q++) {
            __m512i eq = ep[q];
            a0  = _mm512_xor_si512(a0,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v01, vq), eq));
            a1  = _mm512_xor_si512(a1,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v02, vq), eq));
            a2  = _mm512_xor_si512(a2,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v03, vq), eq));
            a3  = _mm512_xor_si512(a3,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v10, vq), eq));
            a4  = _mm512_xor_si512(a4,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v12, vq), eq));
            a5  = _mm512_xor_si512(a5,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v13, vq), eq));
            a6  = _mm512_xor_si512(a6,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v20, vq), eq));
            a7  = _mm512_xor_si512(a7,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v21, vq), eq));
            a8  = _mm512_xor_si512(a8,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v23, vq), eq));
            a9  = _mm512_xor_si512(a9,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v30, vq), eq));
            a10 = _mm512_xor_si512(a10, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v31, vq), eq));
            a11 = _mm512_xor_si512(a11, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v32, vq), eq));
            vq = _mm512_add_epi8(vq, v1);
        }
    }
    acc_off[0]  = a0;  acc_off[1]  = a1;  acc_off[2]  = a2;  acc_off[3]  = a3;
    acc_off[4]  = a4;  acc_off[5]  = a5;  acc_off[6]  = a6;  acc_off[7]  = a7;
    acc_off[8]  = a8;  acc_off[9]  = a9;  acc_off[10] = a10; acc_off[11] = a11;
}

static __attribute__((noinline)) void r2_subpass_t23_pair(
    const uint8_t * __restrict__ xp, const uint8_t * __restrict__ yp,
    const __m512i * __restrict__ eq_psi, uint32_t h0, uint32_t h1, int jbase,
    __m512i acc2[8], __m512i acc3[8]
) {
    const __m512i v2 = _mm512_set1_epi8(2), v1 = _mm512_set1_epi8(1);
    __m512i b0 = acc2[0], b1 = acc2[1], b2 = acc2[2], b3 = acc2[3];
    __m512i b4 = acc2[4], b5 = acc2[5], b6 = acc2[6], b7 = acc2[7];
    __m512i c0 = acc3[0], c1 = acc3[1], c2 = acc3[2], c3 = acc3[3];
    __m512i c4 = acc3[4], c5 = acc3[5], c6 = acc3[6], c7 = acc3[7];
    uint32_t j0 = (uint32_t)jbase, j1 = (uint32_t)(jbase + 1);

    for (uint32_t h = h0; h < h1; h += 64) {
        __m512i x0_0 = _mm512_load_si512(xp + 0u * X_STRIDE + h), dx0 = _mm512_xor_si512(x0_0, _mm512_load_si512(xp + 4u * X_STRIDE + h));
        __m512i x0_1 = _mm512_load_si512(xp + 1u * X_STRIDE + h), dx1 = _mm512_xor_si512(x0_1, _mm512_load_si512(xp + 5u * X_STRIDE + h));
        __m512i x0_2 = _mm512_load_si512(xp + 2u * X_STRIDE + h), dx2 = _mm512_xor_si512(x0_2, _mm512_load_si512(xp + 6u * X_STRIDE + h));
        __m512i x0_3 = _mm512_load_si512(xp + 3u * X_STRIDE + h), dx3 = _mm512_xor_si512(x0_3, _mm512_load_si512(xp + 7u * X_STRIDE + h));
        __m512i y0_a = _mm512_load_si512(yp + j0 * X_STRIDE + h), dya = _mm512_xor_si512(y0_a, _mm512_load_si512(yp + (j0 + 4u) * X_STRIDE + h));
        __m512i y0_b = _mm512_load_si512(yp + j1 * X_STRIDE + h), dyb = _mm512_xor_si512(y0_b, _mm512_load_si512(yp + (j1 + 4u) * X_STRIDE + h));

        __m512i x2_0 = _mm512_xor_si512(x0_0, _mm512_gf2p8mul_epi8(dx0, v2)), x3_0 = _mm512_xor_si512(x2_0, dx0);
        __m512i x2_1 = _mm512_xor_si512(x0_1, _mm512_gf2p8mul_epi8(dx1, v2)), x3_1 = _mm512_xor_si512(x2_1, dx1);
        __m512i x2_2 = _mm512_xor_si512(x0_2, _mm512_gf2p8mul_epi8(dx2, v2)), x3_2 = _mm512_xor_si512(x2_2, dx2);
        __m512i x2_3 = _mm512_xor_si512(x0_3, _mm512_gf2p8mul_epi8(dx3, v2)), x3_3 = _mm512_xor_si512(x2_3, dx3);
        __m512i y2_a = _mm512_xor_si512(y0_a, _mm512_gf2p8mul_epi8(dya, v2)), y3_a = _mm512_xor_si512(y2_a, dya);
        __m512i y2_b = _mm512_xor_si512(y0_b, _mm512_gf2p8mul_epi8(dyb, v2)), y3_b = _mm512_xor_si512(y2_b, dyb);

        __m512i x2_a = (jbase == 0) ? x2_0 : x2_2, x2_b = (jbase == 0) ? x2_1 : x2_3;
        __m512i x3_a = (jbase == 0) ? x3_0 : x3_2, x3_b = (jbase == 0) ? x3_1 : x3_3;

        const __m512i *ep = eq_psi + (h >> 2);
        {
            __m512i s0 = _mm512_gf2p8mul_epi8(x2_0, x2_0), s1 = _mm512_gf2p8mul_epi8(x2_1, x2_1);
            __m512i s2 = _mm512_gf2p8mul_epi8(x2_2, x2_2), s3 = _mm512_gf2p8mul_epi8(x2_3, x2_3);
            __m512i w0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s0, y2_a), x2_a);
            __m512i w1 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s1, y2_a), x2_a);
            __m512i w2 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s2, y2_a), x2_a);
            __m512i w3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s3, y2_a), x2_a);
            __m512i w4 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s0, y2_b), x2_b);
            __m512i w5 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s1, y2_b), x2_b);
            __m512i w6 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s2, y2_b), x2_b);
            __m512i w7 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s3, y2_b), x2_b);
            __m512i vq = _mm512_setzero_si512();
            for (int q = 0; q < 16; q++) {
                __m512i eq = ep[q];
                b0 = _mm512_xor_si512(b0, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w0, vq), eq));
                b1 = _mm512_xor_si512(b1, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w1, vq), eq));
                b2 = _mm512_xor_si512(b2, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w2, vq), eq));
                b3 = _mm512_xor_si512(b3, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w3, vq), eq));
                b4 = _mm512_xor_si512(b4, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w4, vq), eq));
                b5 = _mm512_xor_si512(b5, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w5, vq), eq));
                b6 = _mm512_xor_si512(b6, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w6, vq), eq));
                b7 = _mm512_xor_si512(b7, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w7, vq), eq));
                vq = _mm512_add_epi8(vq, v1);
            }
        }
        {
            __m512i s0 = _mm512_gf2p8mul_epi8(x3_0, x3_0), s1 = _mm512_gf2p8mul_epi8(x3_1, x3_1);
            __m512i s2 = _mm512_gf2p8mul_epi8(x3_2, x3_2), s3 = _mm512_gf2p8mul_epi8(x3_3, x3_3);
            __m512i w0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s0, y3_a), x3_a);
            __m512i w1 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s1, y3_a), x3_a);
            __m512i w2 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s2, y3_a), x3_a);
            __m512i w3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s3, y3_a), x3_a);
            __m512i w4 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s0, y3_b), x3_b);
            __m512i w5 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s1, y3_b), x3_b);
            __m512i w6 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s2, y3_b), x3_b);
            __m512i w7 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s3, y3_b), x3_b);
            __m512i vq = _mm512_setzero_si512();
            for (int q = 0; q < 16; q++) {
                __m512i eq = ep[q];
                c0 = _mm512_xor_si512(c0, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w0, vq), eq));
                c1 = _mm512_xor_si512(c1, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w1, vq), eq));
                c2 = _mm512_xor_si512(c2, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w2, vq), eq));
                c3 = _mm512_xor_si512(c3, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w3, vq), eq));
                c4 = _mm512_xor_si512(c4, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w4, vq), eq));
                c5 = _mm512_xor_si512(c5, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w5, vq), eq));
                c6 = _mm512_xor_si512(c6, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w6, vq), eq));
                c7 = _mm512_xor_si512(c7, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w7, vq), eq));
                vq = _mm512_add_epi8(vq, v1);
            }
        }
    }
    acc2[0] = b0; acc2[1] = b1; acc2[2] = b2; acc2[3] = b3;
    acc2[4] = b4; acc2[5] = b5; acc2[6] = b6; acc2[7] = b7;
    acc3[0] = c0; acc3[1] = c1; acc3[2] = c2; acc3[3] = c3;
    acc3[4] = c4; acc3[5] = c5; acc3[6] = c6; acc3[7] = c7;
}

static void zc_r2_gf8_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    zc_r2_gf8_ctx_t *ctx = (zc_r2_gf8_ctx_t *)vctx;
    uint32_t s_per = (uint32_t)(N_ROUNDS * 8) / (uint32_t)nt;
    uint32_t s0 = (uint32_t)tid * s_per, s1 = s0 + s_per;

    gf128_t W[4][4];
    for (int i = 0; i < 4; i++) {
        gf128_t ci2 = gf128_sq(ctx->eq_fold[i]);
        for (int j = 0; j < 4; j++) W[i][j] = gf128_mul(ci2, ctx->eq_fold[j]);
    }
    static const int off_i[12] = { 0,0,0, 1,1,1, 2,2,2, 3,3,3 };
    static const int off_j[12] = { 1,2,3, 0,2,3, 0,1,3, 0,1,2 };

    gf128_t acc_q0 = gf128_zero(), acc_q2 = gf128_zero(), acc_q3 = gf128_zero();

    for (uint32_t slot = s0; slot < s1; slot++) {
        uint32_t r = slot >> 3, p = slot & 7u;
        size_t rp_off = ((size_t)r * 64u + 8u * p) * X_STRIDE;

        for (int pass = 0; pass < 2; pass++) {
            const uint8_t *xp = ((pass == 0) ? ctx->X_bytes : ctx->Y_bytes) + rp_off;
            const uint8_t *yp = ((pass == 0) ? ctx->Y_bytes : ctx->X_bytes) + rp_off;

            __m512i acc_off[12] __attribute__((aligned(64)));
            __m512i acc_diag[4] __attribute__((aligned(64)));
            __m512i acc2[16]    __attribute__((aligned(64)));
            __m512i acc3[16]    __attribute__((aligned(64)));
            memset(acc_off,  0, sizeof(acc_off));
            memset(acc_diag, 0, sizeof(acc_diag));
            memset(acc2,     0, sizeof(acc2));
            memset(acc3,     0, sizeof(acc3));
            int has_nz = 0;

            for (uint32_t hb = 0; hb < N_HASHES; hb += 1024u) {
                r2_subpass_t0(xp, yp, ctx->eq_hash_psi, hb, hb + 1024u, acc_off, acc_diag, &has_nz);
                r2_subpass_t23_pair(xp, yp, ctx->eq_hash_psi, hb, hb + 1024u, 0, &acc2[0], &acc3[0]);
                r2_subpass_t23_pair(xp, yp, ctx->eq_hash_psi, hb, hb + 1024u, 2, &acc2[8], &acc3[8]);
            }

            gf128_t w = gf128_mul((pass == 0) ? ctx->gam_A[r] : ctx->gam_B[r], ctx->eq_cell_r2[p]);
            gf128_t s_0 = gf128_zero(), s_2 = gf128_zero(), s_3 = gf128_zero();
            for (int k = 0; k < 12; k++)
                s_0 = gf128_add(s_0, gf128_mul(W[off_i[k]][off_j[k]], psi_inv_zmm(acc_off[k])));
            if (__builtin_expect(has_nz, 0)) {
                for (int i = 0; i < 4; i++)
                    s_0 = gf128_add(s_0, gf128_mul(W[i][i], psi_inv_zmm(acc_diag[i])));
            }
            for (int j = 0; j < 4; j++) {
                for (int i = 0; i < 4; i++) {
                    int idx = j * 4 + i;
                    s_2 = gf128_add(s_2, gf128_mul(W[i][j], psi_inv_zmm(acc2[idx])));
                    s_3 = gf128_add(s_3, gf128_mul(W[i][j], psi_inv_zmm(acc3[idx])));
                }
            }
            acc_q0 = gf128_add(acc_q0, gf128_mul(w, s_0));
            acc_q2 = gf128_add(acc_q2, gf128_mul(w, s_2));
            acc_q3 = gf128_add(acc_q3, gf128_mul(w, s_3));
        }
    }
    ctx->p_q0[tid] = acc_q0; ctx->p_q2[tid] = acc_q2; ctx->p_q3[tid] = acc_q3;
}

/* Alien 46-VPCLMULQDQ Degree-3 S-Box Eval at {0, x, x+1} (A-then-B ordering -> minimal register pressure!) */
static inline __attribute__((always_inline)) void zc_eval_pair_unred_x4(
    __m512i x0, __m512i x1, __m512i y0, __m512i y1, __m512i veh,
    __m512i *a0_lo, __m512i *a0_hi, __m512i *b0_lo, __m512i *b0_hi,
    __m512i *a2_lo, __m512i *a2_hi, __m512i *b2_lo, __m512i *b2_hi,
    __m512i *a3_lo, __m512i *a3_hi, __m512i *b3_lo, __m512i *b3_hi
) {
    __m512i dx  = _mm512_xor_si512(x0, x1), dy  = _mm512_xor_si512(y0, y1);
    __m512i xe0 = gf128_mul_x4(x0, veh),    xed = gf128_mul_x4(dx, veh);
    __m512i ye0 = gf128_mul_x4(y0, veh),    yed = gf128_mul_x4(dy, veh);
    {
        __m512i x0s = gf128_sq_pshufb_2cl_x4(x0), dxs = gf128_sq_pshufb_2cl_x4(dx);
        __m512i x2s = _mm512_xor_si512(x0s, gf128_mul_x2_x4(dxs)), x3s = _mm512_xor_si512(x2s, dxs);
        __m512i ye2 = _mm512_xor_si512(ye0, gf128_mul_x_x4(yed)),  ye3 = _mm512_xor_si512(ye2, yed);
        __m512i xe2 = _mm512_xor_si512(xe0, gf128_mul_x_x4(xed)),  xe3 = _mm512_xor_si512(xe2, xed);
        gf128_madd_unred_x4(x0s, ye0, a0_lo, a0_hi); *a0_lo = _mm512_xor_si512(*a0_lo, xe0);
        gf128_madd_unred_x4(x2s, ye2, a2_lo, a2_hi); *a2_lo = _mm512_xor_si512(*a2_lo, xe2);
        gf128_madd_unred_x4(x3s, ye3, a3_lo, a3_hi); *a3_lo = _mm512_xor_si512(*a3_lo, xe3);
        __m512i y0s = gf128_sq_pshufb_2cl_x4(y0), dys = gf128_sq_pshufb_2cl_x4(dy);
        __m512i y2s = _mm512_xor_si512(y0s, gf128_mul_x2_x4(dys)), y3s = _mm512_xor_si512(y2s, dys);
        gf128_madd_unred_x4(y0s, xe0, b0_lo, b0_hi); *b0_lo = _mm512_xor_si512(*b0_lo, ye0);
        gf128_madd_unred_x4(y2s, xe2, b2_lo, b2_hi); *b2_lo = _mm512_xor_si512(*b2_lo, ye2);
        gf128_madd_unred_x4(y3s, xe3, b3_lo, b3_hi); *b3_lo = _mm512_xor_si512(*b3_lo, ye3);
    }
}

/* Build 2..16 KB L1D-hot VPSHUFB Nibble-LUT for folding n_fold bytes (up to 32 for R5!) */
static void build_vpshufb_eq_lut(
    const gf128_t *eq_fold, int n_fold, __m512i lut_lo[32][4], __m512i lut_hi[32][4]
) {
    for (int k = 0; k < n_fold; k++) {
        uint8_t lo_b[4][64] __attribute__((aligned(64)));
        uint8_t hi_b[4][64] __attribute__((aligned(64)));
        for (int nib = 0; nib < 16; nib++) {
            gf128_t vlo = gf128_mul(eq_fold[k], iota8_gf128((uint8_t)nib));
            gf128_t vhi = gf128_mul(eq_fold[k], iota8_gf128((uint8_t)(nib << 4)));
            uint8_t rlo[16], rhi[16];
            memcpy(rlo, vlo.w, 16); memcpy(rhi, vhi.w, 16);
            for (int g = 0; g < 4; g++) {
                for (int L = 0; L < 4; L++) {
                    lo_b[g][16 * L + nib] = rlo[4 * L + g];
                    hi_b[g][16 * L + nib] = rhi[4 * L + g];
                }
            }
        }
        for (int g = 0; g < 4; g++) {
            lut_lo[k][g] = _mm512_load_si512(lo_b[g]);
            lut_hi[k][g] = _mm512_load_si512(hi_b[g]);
        }
    }
}

/* NOINLINE k-Outer 64-Hash Pure 512-bit VPSHUFB Folder (16 accum + 8 LUT = 24 ZMMs -> ZERO spills!) */
static __attribute__((noinline)) void fold_k_bytes_64_vpshufb(
    const uint8_t * __restrict__ base, const int n_fold,
    const __m512i lut_lo[32][4], const __m512i lut_hi[32][4],
    __m512i dst[16]
) {
    const __m512i m0f     = _mm512_set1_epi8(0x0F);
    const __m512i idx_4x4 = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    __m512i a0[4], a1[4], a2[4], a3[4];
    for (int q = 0; q < 4; q++) {
        a0[q] = _mm512_setzero_si512(); a1[q] = _mm512_setzero_si512();
        a2[q] = _mm512_setzero_si512(); a3[q] = _mm512_setzero_si512();
    }

    for (int k = 0; k < n_fold; k++) {
        __m512i xb   = _mm512_load_si512(base + (size_t)k * X_STRIDE);
        __m512i lo64 = _mm512_and_si512(xb, m0f);
        __m512i hi64 = _mm512_and_si512(_mm512_srli_epi16(xb, 4), m0f);
        __m512i l0 = lut_lo[k][0], l1 = lut_lo[k][1], l2 = lut_lo[k][2], l3 = lut_lo[k][3];
        __m512i h0 = lut_hi[k][0], h1 = lut_hi[k][1], h2 = lut_hi[k][2], h3 = lut_hi[k][3];

#define FOLD_Q(Q, IMM) do { \
    __m512i vlo_ = _mm512_shuffle_i32x4(lo64, lo64, (IMM)); \
    __m512i vhi_ = _mm512_shuffle_i32x4(hi64, hi64, (IMM)); \
    a0[(Q)] = _mm512_ternarylogic_epi64(a0[(Q)], _mm512_shuffle_epi8(l0, vlo_), _mm512_shuffle_epi8(h0, vhi_), 0x96); \
    a1[(Q)] = _mm512_ternarylogic_epi64(a1[(Q)], _mm512_shuffle_epi8(l1, vlo_), _mm512_shuffle_epi8(h1, vhi_), 0x96); \
    a2[(Q)] = _mm512_ternarylogic_epi64(a2[(Q)], _mm512_shuffle_epi8(l2, vlo_), _mm512_shuffle_epi8(h2, vhi_), 0x96); \
    a3[(Q)] = _mm512_ternarylogic_epi64(a3[(Q)], _mm512_shuffle_epi8(l3, vlo_), _mm512_shuffle_epi8(h3, vhi_), 0x96); \
} while (0)
        FOLD_Q(0, 0x00);
        FOLD_Q(1, 0x55);
        FOLD_Q(2, 0xAA);
        FOLD_Q(3, 0xFF);
#undef FOLD_Q
    }

    for (int q = 0; q < 4; q++) {
        __m512i p0 = _mm512_unpacklo_epi8(a0[q], a1[q]), p1 = _mm512_unpackhi_epi8(a0[q], a1[q]);
        __m512i p2 = _mm512_unpacklo_epi8(a2[q], a3[q]), p3 = _mm512_unpackhi_epi8(a2[q], a3[q]);
        dst[4 * q + 0] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpacklo_epi16(p0, p2));
        dst[4 * q + 1] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpackhi_epi16(p0, p2));
        dst[4 * q + 2] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpacklo_epi16(p1, p3));
        dst[4 * q + 3] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpackhi_epi16(p1, p3));
    }
}

/* NOINLINE 16-block (64-hash) 46-clmul Eval Helper (owns all 32 ZMMs -> ZERO register spills!) */
static __attribute__((noinline)) void zc_eval_16_unred_x4(
    const __m512i * __restrict__ x0b, const __m512i * __restrict__ x1b,
    const __m512i * __restrict__ y0b, const __m512i * __restrict__ y1b,
    const gf128_t * __restrict__ eqh, __m512i * __restrict__ mb_dst,
    __m512i acc[12]
) {
    __m512i a0_lo = acc[0],  a0_hi = acc[1],  b0_lo = acc[2],  b0_hi = acc[3];
    __m512i a2_lo = acc[4],  a2_hi = acc[5],  b2_lo = acc[6],  b2_hi = acc[7];
    __m512i a3_lo = acc[8],  a3_hi = acc[9],  b3_lo = acc[10], b3_hi = acc[11];
    for (int q = 0; q < 16; q++) {
        __m512i vx0 = x0b[q], vx1 = x1b[q], vy0 = y0b[q], vy1 = y1b[q];
        if (mb_dst) {
            __m512i *dst = mb_dst + (size_t)q * 4u;
            dst[0] = vx0; dst[1] = vx1; dst[2] = vy0; dst[3] = vy1;
        }
        __m512i veh = _mm512_load_si512(&eqh[q * 4]);
        zc_eval_pair_unred_x4(vx0, vx1, vy0, vy1, veh,
                              &a0_lo, &a0_hi, &b0_lo, &b0_hi,
                              &a2_lo, &a2_hi, &b2_lo, &b2_hi,
                              &a3_lo, &a3_hi, &b3_lo, &b3_hi);
    }
    acc[0]  = a0_lo; acc[1]  = a0_hi; acc[2]  = b0_lo; acc[3]  = b0_hi;
    acc[4]  = a2_lo; acc[5]  = a2_hi; acc[6]  = b2_lo; acc[7]  = b2_hi;
    acc[8]  = a3_lo; acc[9]  = a3_hi; acc[10] = b3_lo; acc[11] = b3_hi;
}

/* Unified k-Outer 64-Hash Streaming VPSHUFB Worker for R2, R3, R4 (NO WRITE!), AND R5 (5 MB mat_b!) */
typedef struct {
    const uint8_t *X_bytes, *Y_bytes; /* [10][64][X_STRIDE] */
    const gf128_t *eq_hash;
    const gf128_t *eq_cell;
    const gf128_t *gam_A, *gam_B;
    __m512i        lut_lo[32][4];
    __m512i        lut_hi[32][4];
    int            round_k; /* 2, 3, 4, or 5 (5 materializes into 5 MB private-L2-hot mat_b!) */
    __m512i       *mat_b;   /* [8][10][256][4] = 5 MB exact (640 KB/core!) */
    gf128_t        p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} zc_stream_ctx_t;

static void zc_stream_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    zc_stream_ctx_t *ctx = (zc_stream_ctx_t *)vctx;
    int rk = ctx->round_k;
    int n_fold = 1 << rk, n_pairs = 32 >> rk;
    uint32_t h_per = N_HASHES / (uint32_t)nt; /* 8192 / 8 = 1024 hashes / core */
    uint32_t h_base = (uint32_t)tid * h_per;
    gf128_t acc_q0 = gf128_zero(), acc_q2 = gf128_zero(), acc_q3 = gf128_zero();
    __m512i x0b[16] __attribute__((aligned(64))), x1b[16] __attribute__((aligned(64)));
    __m512i y0b[16] __attribute__((aligned(64))), y1b[16] __attribute__((aligned(64)));

    for (int r = 0; r < N_ROUNDS; r++) {
        const uint8_t *Xr = ctx->X_bytes + (size_t)r * 64u * X_STRIDE + h_base;
        const uint8_t *Yr = ctx->Y_bytes + (size_t)r * 64u * X_STRIDE + h_base;
        gf128_t gA = ctx->gam_A[r], gB = ctx->gam_B[r];
        __m512i *mb_r = (rk == 5) ? (ctx->mat_b + ((size_t)tid * N_ROUNDS + (size_t)r) * (size_t)(h_per >> 2) * 4u) : NULL;

        for (int p = 0; p < n_pairs; p++) {
            const uint8_t *xev = Xr + (size_t)((2 * p)     * n_fold) * X_STRIDE;
            const uint8_t *xod = Xr + (size_t)((2 * p + 1) * n_fold) * X_STRIDE;
            const uint8_t *yev = Yr + (size_t)((2 * p)     * n_fold) * X_STRIDE;
            const uint8_t *yod = Yr + (size_t)((2 * p + 1) * n_fold) * X_STRIDE;

            __m512i acc[12] __attribute__((aligned(64)));
            memset(acc, 0, sizeof(acc));

            for (uint32_t hl = 0; hl < h_per; hl += 64u) {
                fold_k_bytes_64_vpshufb(xev + hl, n_fold, ctx->lut_lo, ctx->lut_hi, x0b);
                fold_k_bytes_64_vpshufb(xod + hl, n_fold, ctx->lut_lo, ctx->lut_hi, x1b);
                fold_k_bytes_64_vpshufb(yev + hl, n_fold, ctx->lut_lo, ctx->lut_hi, y0b);
                fold_k_bytes_64_vpshufb(yod + hl, n_fold, ctx->lut_lo, ctx->lut_hi, y1b);
                zc_eval_16_unred_x4(x0b, x1b, y0b, y1b, ctx->eq_hash + h_base + hl,
                                    mb_r ? (mb_r + (size_t)(hl >> 2) * 4u) : NULL, acc);
            }

            gf128_t wA = (rk == 5) ? gA : gf128_mul(gA, ctx->eq_cell[p]);
            gf128_t wB = (rk == 5) ? gB : gf128_mul(gB, ctx->eq_cell[p]);
            acc_q0 = gf128_add(acc_q0, gf128_add(gf128_mul(wA, gf128_hsum_x4(gf128_reduce_x4(acc[0],  acc[1]))),
                                                 gf128_mul(wB, gf128_hsum_x4(gf128_reduce_x4(acc[2],  acc[3])))));
            acc_q2 = gf128_add(acc_q2, gf128_add(gf128_mul(wA, gf128_hsum_x4(gf128_reduce_x4(acc[4],  acc[5]))),
                                                 gf128_mul(wB, gf128_hsum_x4(gf128_reduce_x4(acc[6],  acc[7])))));
            acc_q3 = gf128_add(acc_q3, gf128_add(gf128_mul(wA, gf128_hsum_x4(gf128_reduce_x4(acc[8],  acc[9]))),
                                                 gf128_mul(wB, gf128_hsum_x4(gf128_reduce_x4(acc[10], acc[11])))));
        }
    }
    ctx->p_q0[tid] = acc_q0; ctx->p_q2[tid] = acc_q2; ctx->p_q3[tid] = acc_q3;
}

/* Round 6 (private L2-hot mat_b -> X_out, Y_out = 2.5 MB total!) AND Rounds 7..18! */
typedef struct {
    const gf128_t *X_in, *Y_in;
    gf128_t       *X_out, *Y_out;
    const gf128_t *eq_hash;
    const gf128_t *gam_A, *gam_B;
    gf128_t        z_prev;
    uint32_t       n_out;
    int            is_r6; /* 1 for R6 (mat_b -> X/Y_out), 0 for R7..R18 */
    gf128_t        p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} zc_mat_ctx_t;

static void zc_mat_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    zc_mat_ctx_t *ctx = (zc_mat_ctx_t *)vctx;
    __m512i vz = gf128_bcast_x4(ctx->z_prev);
    gf128_t acc_q0 = gf128_zero(), acc_q2 = gf128_zero(), acc_q3 = gf128_zero();

    if (ctx->is_r6) {
        const __m512i *mb = (const __m512i *)ctx->X_in;
        uint32_t h_per = N_HASHES / (uint32_t)nt;
        uint32_t h_base_tid = (uint32_t)tid * h_per;
        const gf128_t *eqh = ctx->eq_hash + (size_t)tid * (h_per >> 1);
        for (int r = 0; r < N_ROUNDS; r++) {
            const __m512i *msrc = mb + ((size_t)tid * N_ROUNDS + (size_t)r) * (size_t)(h_per >> 2) * 4u;
            gf128_t *xo = ctx->X_out + (size_t)r * N_HASHES + h_base_tid;
            gf128_t *yo = ctx->Y_out + (size_t)r * N_HASHES + h_base_tid;
            __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
            __m512i b0_lo = _mm512_setzero_si512(), b0_hi = _mm512_setzero_si512();
            __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();
            __m512i b2_lo = _mm512_setzero_si512(), b2_hi = _mm512_setzero_si512();
            __m512i a3_lo = _mm512_setzero_si512(), a3_hi = _mm512_setzero_si512();
            __m512i b3_lo = _mm512_setzero_si512(), b3_hi = _mm512_setzero_si512();
            for (uint32_t p4 = 0; p4 < (h_per >> 3); p4++) {
                const __m512i *s = msrc + (size_t)p4 * 8u;
                __m512i xl0 = s[0], xl1 = s[1], yl0 = s[2], yl1 = s[3];
                __m512i xh0 = s[4], xh1 = s[5], yh0 = s[6], yh1 = s[7];
                __m512i xl = _mm512_xor_si512(xl0, gf128_mul_x4(vz, _mm512_xor_si512(xl0, xl1)));
                __m512i xh = _mm512_xor_si512(xh0, gf128_mul_x4(vz, _mm512_xor_si512(xh0, xh1)));
                __m512i yl = _mm512_xor_si512(yl0, gf128_mul_x4(vz, _mm512_xor_si512(yl0, yl1)));
                __m512i yh = _mm512_xor_si512(yh0, gf128_mul_x4(vz, _mm512_xor_si512(yh0, yh1)));
                _mm512_store_si512(&xo[p4 * 8u],     xl); _mm512_store_si512(&xo[p4 * 8u + 4u], xh);
                _mm512_store_si512(&yo[p4 * 8u],     yl); _mm512_store_si512(&yo[p4 * 8u + 4u], yh);
                __m512i xev, xod, yev, yod;
                deinterleave_x4(xl, xh, &xev, &xod);
                deinterleave_x4(yl, yh, &yev, &yod);
                __m512i veh = _mm512_load_si512(&eqh[p4 * 4u]);
                zc_eval_pair_unred_x4(xev, xod, yev, yod, veh,
                                      &a0_lo, &a0_hi, &b0_lo, &b0_hi,
                                      &a2_lo, &a2_hi, &b2_lo, &b2_hi,
                                      &a3_lo, &a3_hi, &b3_lo, &b3_hi);
            }
            gf128_t gA = ctx->gam_A[r], gB = ctx->gam_B[r];
            acc_q0 = gf128_add(acc_q0, gf128_add(gf128_mul(gA, gf128_hsum_x4(gf128_reduce_x4(a0_lo, a0_hi))),
                                                 gf128_mul(gB, gf128_hsum_x4(gf128_reduce_x4(b0_lo, b0_hi)))));
            acc_q2 = gf128_add(acc_q2, gf128_add(gf128_mul(gA, gf128_hsum_x4(gf128_reduce_x4(a2_lo, a2_hi))),
                                                 gf128_mul(gB, gf128_hsum_x4(gf128_reduce_x4(b2_lo, b2_hi)))));
            acc_q3 = gf128_add(acc_q3, gf128_add(gf128_mul(gA, gf128_hsum_x4(gf128_reduce_x4(a3_lo, a3_hi))),
                                                 gf128_mul(gB, gf128_hsum_x4(gf128_reduce_x4(b3_lo, b3_hi)))));
        }
    } else {
        uint32_t n = ctx->n_out, pairs = n >> 1;
        uint32_t p_per = pairs / (uint32_t)nt;
        uint32_t p0 = (uint32_t)tid * p_per, p1 = (tid == nt - 1) ? pairs : p0 + p_per;
        for (int r = 0; r < N_ROUNDS; r++) {
            const gf128_t *xi = ctx->X_in  + (size_t)r * (2 * n);
            const gf128_t *yi = ctx->Y_in  + (size_t)r * (2 * n);
            gf128_t       *xo = ctx->X_out + (size_t)r * n;
            gf128_t       *yo = ctx->Y_out + (size_t)r * n;
            __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
            __m512i b0_lo = _mm512_setzero_si512(), b0_hi = _mm512_setzero_si512();
            __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();
            __m512i b2_lo = _mm512_setzero_si512(), b2_hi = _mm512_setzero_si512();
            __m512i a3_lo = _mm512_setzero_si512(), a3_hi = _mm512_setzero_si512();
            __m512i b3_lo = _mm512_setzero_si512(), b3_hi = _mm512_setzero_si512();
            for (uint32_t p = p0; p < p1; p += 4) {
                uint32_t oi = 2 * p;
                __m512i x_out[2], y_out[2];
                for (int half = 0; half < 2; half++) {
                    uint32_t o = oi + half * 4, ii = 2 * o;
                    __m512i xe, xd, ye, yd;
                    deinterleave_x4(_mm512_load_si512(&xi[ii]), _mm512_load_si512(&xi[ii + 4]), &xe, &xd);
                    deinterleave_x4(_mm512_load_si512(&yi[ii]), _mm512_load_si512(&yi[ii + 4]), &ye, &yd);
                    x_out[half] = _mm512_xor_si512(xe, gf128_mul_x4(vz, _mm512_xor_si512(xe, xd)));
                    y_out[half] = _mm512_xor_si512(ye, gf128_mul_x4(vz, _mm512_xor_si512(ye, yd)));
                    _mm512_store_si512(&xo[o], x_out[half]);
                    _mm512_store_si512(&yo[o], y_out[half]);
                }
                __m512i xev, xod, yev, yod;
                deinterleave_x4(x_out[0], x_out[1], &xev, &xod);
                deinterleave_x4(y_out[0], y_out[1], &yev, &yod);
                __m512i veh = _mm512_load_si512(&ctx->eq_hash[p]);
                zc_eval_pair_unred_x4(xev, xod, yev, yod, veh,
                                      &a0_lo, &a0_hi, &b0_lo, &b0_hi,
                                      &a2_lo, &a2_hi, &b2_lo, &b2_hi,
                                      &a3_lo, &a3_hi, &b3_lo, &b3_hi);
            }
            gf128_t gA = ctx->gam_A[r], gB = ctx->gam_B[r];
            acc_q0 = gf128_add(acc_q0, gf128_add(gf128_mul(gA, gf128_hsum_x4(gf128_reduce_x4(a0_lo, a0_hi))),
                                                 gf128_mul(gB, gf128_hsum_x4(gf128_reduce_x4(b0_lo, b0_hi)))));
            acc_q2 = gf128_add(acc_q2, gf128_add(gf128_mul(gA, gf128_hsum_x4(gf128_reduce_x4(a2_lo, a2_hi))),
                                                 gf128_mul(gB, gf128_hsum_x4(gf128_reduce_x4(b2_lo, b2_hi)))));
            acc_q3 = gf128_add(acc_q3, gf128_add(gf128_mul(gA, gf128_hsum_x4(gf128_reduce_x4(a3_lo, a3_hi))),
                                                 gf128_mul(gB, gf128_hsum_x4(gf128_reduce_x4(b3_lo, b3_hi)))));
        }
    }
    ctx->p_q0[tid] = acc_q0; ctx->p_q2[tid] = acc_q2; ctx->p_q3[tid] = acc_q3;
}

/* ============================================================================
 * STAGE 4: EXACT LINEAR WIRING + RING-SWITCH + 18-ROUND 3-POLY SC +
 *          FRESH-LAMBDA 14-ROUND COUPLED FRI-BINIUS OPENING!
 * ============================================================================ */

/* Compute Grøstl MixBytes+ShiftBytes cell weights W_mix[0..63] from eq_c[0..63] */
static void compute_grostl_wmix(const gf128_t eq_c[64], gf128_t W_mix[64]) {
    for (int col_src = 0; col_src < 8; col_src++) {
        for (int k = 0; k < 8; k++) {
            int c_src = 8 * col_src + k;
            int col_dst = (col_src - k + 8) & 7;
            gf128_t w = gf128_zero();
            for (int i = 0; i < 8; i++) {
                uint8_t coef = GROSTL_CIRC[(k - i + 8) & 7];
                w = gf128_add(w, gf128_mul(eq_c[8 * col_dst + i], iota8_gf128(coef)));
            }
            W_mix[c_src] = w;
        }
    }
}

/* Compute state batching coefficients a_st[12], d_st[12] from eta */
static void compute_wiring_coeffs(gf128_t eta, gf128_t a_st[12], gf128_t d_st[12], gf128_t eta_pow[21]) {
    eta_pow[0] = gf128_one();
    for (int i = 1; i <= 20; i++) eta_pow[i] = gf128_mul(eta_pow[i - 1], eta);
    a_st[0] = gf128_add(eta_pow[0], eta_pow[20]); d_st[0] = gf128_zero();
    for (int r = 0; r < 9; r++) {
        a_st[1 + r] = eta_pow[10 + r];
        d_st[1 + r] = eta_pow[1 + r];
    }
    a_st[10] = eta_pow[19]; d_st[10] = eta_pow[20];
    a_st[11] = eta_pow[20]; d_st[11] = gf128_zero();
}

/* Stage O1: Ring-Switching s_u[0..127] (ONE 2 KB vector!)
 * v4: Pulls eq_hi[hh] OUTSIDE (m, u) loop -> ZERO vpclmulqdq in inner loop (96x fewer muls!)
 *     and single L2-hot pass per hh (96 KB/hh) over 33 KB L1D buckets! */
typedef struct {
    const uint8_t *polys[N_POLYS];
    const gf128_t *W_state; /* [12][512] = 6,144 elems */
    const gf128_t *eq_hi;   /* 128 elems (z_hash[7..13]) */
    gf128_t        partial_s[MAX_WORKERS][128];
} o1_grostl_ctx_t;

static void o1_grostl_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    o1_grostl_ctx_t *ctx = (o1_grostl_ctx_t *)vctx;
    uint32_t hh_per = 64u / (uint32_t)nt; /* 8 h_hi values / core */
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = hh0 + hh_per;

    __m128i * __restrict__ bkt = scr->bkt_32k; /* 33 KB L1D */
    gf128_t * __restrict__ ps  = ctx->partial_s[tid];
    memset(ps, 0, 128 * sizeof(gf128_t));
    gf128_t tmp_s[64] __attribute__((aligned(64)));

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i veh = gf128_bcast_x4(ctx->eq_hi[hh]);
        uint32_t v_base = hh << 11;
        for (int half = 0; half < 2; half++) {
            memset(bkt, 0, 8 * LUT_STRIDE * 16);
            for (int m = 0; m < N_POLYS; m++) {
                const uint64_t * __restrict__ pm64 = (const uint64_t *)ctx->polys[m] + (size_t)v_base * 2u + (size_t)half;
                const __m128i  * __restrict__ wm   = (const __m128i *)(ctx->W_state + (size_t)m * 2048u);
                for (uint32_t u = 0; u < 2048; u++) {
                    uint64_t w = pm64[(size_t)u * 2u];
                    __m128i ek = wm[u];
                    bkt[0 * LUT_STRIDE + (uint8_t)(w)]       = _mm_xor_si128(bkt[0 * LUT_STRIDE + (uint8_t)(w)],       ek);
                    bkt[1 * LUT_STRIDE + (uint8_t)(w >> 8)]  = _mm_xor_si128(bkt[1 * LUT_STRIDE + (uint8_t)(w >> 8)],  ek);
                    bkt[2 * LUT_STRIDE + (uint8_t)(w >> 16)] = _mm_xor_si128(bkt[2 * LUT_STRIDE + (uint8_t)(w >> 16)], ek);
                    bkt[3 * LUT_STRIDE + (uint8_t)(w >> 24)] = _mm_xor_si128(bkt[3 * LUT_STRIDE + (uint8_t)(w >> 24)], ek);
                    bkt[4 * LUT_STRIDE + (uint8_t)(w >> 32)] = _mm_xor_si128(bkt[4 * LUT_STRIDE + (uint8_t)(w >> 32)], ek);
                    bkt[5 * LUT_STRIDE + (uint8_t)(w >> 40)] = _mm_xor_si128(bkt[5 * LUT_STRIDE + (uint8_t)(w >> 40)], ek);
                    bkt[6 * LUT_STRIDE + (uint8_t)(w >> 48)] = _mm_xor_si128(bkt[6 * LUT_STRIDE + (uint8_t)(w >> 48)], ek);
                    bkt[7 * LUT_STRIDE + (uint8_t)(w >> 56)] = _mm_xor_si128(bkt[7 * LUT_STRIDE + (uint8_t)(w >> 56)], ek);
                }
            }
            for (int b = 0; b < 8; b++)
                collapse_256_bkt_bits(bkt + b * LUT_STRIDE, &tmp_s[b * 8]);
            gf128_t *dst = ps + half * 64;
            for (int j = 0; j < 64; j += 4) {
                __m512i cur = _mm512_loadu_si512(&dst[j]);
                __m512i add = gf128_mul_x4(veh, _mm512_load_si512(&tmp_s[j]));
                _mm512_storeu_si512(&dst[j], _mm512_xor_si512(cur, add));
            }
        }
    }
}

/* Parallel 8-core Frobenius q_w + 8 KB L1D-hot VPSHUFB Nibble-LUT builder (2 rows/core, ~4 us) */
typedef struct {
    const gf128_t *c_frob;
    __m512i      (*q_vpshufb_lo)[4];
    __m512i      (*q_vpshufb_hi)[4];
} qbuild_ctx_t;

static void stage_qbuild_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr; qbuild_ctx_t *ctx = (qbuild_ctx_t *)vctx;
    int r_per = 16 / nt;
    for (int row = r_per * tid; row < r_per * (tid + 1); row++) {
        int w_base = row * 8; gf128_t qw[8];
        for (int i = 0; i < 8; i++) {
            __m512i acc_lo = _mm512_setzero_si512(), acc_hi = _mm512_setzero_si512();
            for (int k = 0; k < 128; k += 4)
                gf128_madd_unred_x4(_mm512_loadu_si512(&ctx->c_frob[k]), _mm512_loadu_si512(&g_frob_pow[w_base + i][k]), &acc_lo, &acc_hi);
            qw[i] = gf128_hsum_x4(gf128_reduce_x4(acc_lo, acc_hi));
        }
        build_vpshufb_byte_row(qw, ctx->q_vpshufb_lo[row], ctx->q_vpshufb_hi[row]);
    }
}

#ifndef GROSTL_CORE_ONLY
/* Stage O2: Build T_m[2^17] + E_m[2^17] via 8 KB L1D-hot VPSHUFB Nibble-LUTs + Fused SC R0! */
typedef struct {
    const uint8_t  *polys[N_POLYS];
    const gf128_t  *W_state; /* [3][2048] */
    const gf128_t  *eq_hi;   /* [64] */
    const __m512i (*q_vpshufb_lo)[4];
    const __m512i (*q_vpshufb_hi)[4];
    gf128_t        *T_buf[N_POLYS]; /* 3 x 2 MB = 6 MB (100% L3-hot!) */
    gf128_t        *E_buf[N_POLYS]; /* 3 x 2 MB = 6 MB (100% L3-hot!) */
    gf128_t         p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} o2_3poly_ctx_t;

static void o2_3poly_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    o2_3poly_ctx_t *ctx = (o2_3poly_ctx_t *)vctx;
    uint32_t hh_per = 64u / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = hh0 + hh_per;
    __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
    __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
    __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();

    for (int m = 0; m < N_POLYS; m++) {
        const __m512i * __restrict__ pm512 = (const __m512i *)ctx->polys[m];
        const gf128_t * __restrict__ wm    = ctx->W_state + (size_t)m * 2048u;
        gf128_t * __restrict__ Tb = ctx->T_buf[m], * __restrict__ Eb = ctx->E_buf[m];

        for (uint32_t hh = hh0; hh < hh1; hh++) {
            __m512i veh = gf128_bcast_x4(ctx->eq_hi[hh]);
            uint32_t v_base = hh << 11;
            for (uint32_t u = 0; u < 2048; u += 16) {
                uint32_t blk = v_base + u;
                __m512i pin[4] = {
                    _mm512_load_si512(&pm512[(blk >> 2) + 0]), _mm512_load_si512(&pm512[(blk >> 2) + 1]),
                    _mm512_load_si512(&pm512[(blk >> 2) + 2]), _mm512_load_si512(&pm512[(blk >> 2) + 3])
                };
                __m512i t_out[4];
                apply_vpshufb_16x_zmm4(pin, g_beta_vpshufb_lo, g_beta_vpshufb_hi, t_out);
                _mm512_store_si512(&Tb[blk + 0],  t_out[0]); _mm512_store_si512(&Tb[blk + 4],  t_out[1]);
                _mm512_store_si512(&Tb[blk + 8],  t_out[2]); _mm512_store_si512(&Tb[blk + 12], t_out[3]);

                __m512i win[4] = {
                    gf128_mul_x4(veh, _mm512_load_si512(&wm[u + 0])),
                    gf128_mul_x4(veh, _mm512_load_si512(&wm[u + 4])),
                    gf128_mul_x4(veh, _mm512_load_si512(&wm[u + 8])),
                    gf128_mul_x4(veh, _mm512_load_si512(&wm[u + 12]))
                };
                __m512i e_out[4];
                apply_vpshufb_16x_zmm4(win, ctx->q_vpshufb_lo, ctx->q_vpshufb_hi, e_out);
                _mm512_store_si512(&Eb[blk + 0],  e_out[0]); _mm512_store_si512(&Eb[blk + 4],  e_out[1]);
                _mm512_store_si512(&Eb[blk + 8],  e_out[2]); _mm512_store_si512(&Eb[blk + 12], e_out[3]);

                for (int pair = 0; pair < 4; pair += 2) {
                    __m512i t_ev, t_od, e_ev, e_od;
                    deinterleave_x4(t_out[pair], t_out[pair + 1], &t_ev, &t_od);
                    deinterleave_x4(e_out[pair], e_out[pair + 1], &e_ev, &e_od);
                    gf128_madd_unred_x4(t_ev, e_ev, &a0_lo, &a0_hi);
                    gf128_madd_unred_x4(t_od, e_od, &a1_lo, &a1_hi);
                    gf128_madd_unred_x4(_mm512_xor_si512(t_ev, t_od), _mm512_xor_si512(e_ev, e_od), &a2_lo, &a2_hi);
                }
            }
        }
    }
    ctx->p_s0[tid] = gf128_hsum_x4(gf128_reduce_x4(a0_lo, a0_hi));
    ctx->p_s1[tid] = gf128_hsum_x4(gf128_reduce_x4(a1_lo, a1_hi));
    ctx->p_s2[tid] = gf128_hsum_x4(gf128_reduce_x4(a2_lo, a2_hi));
}
#endif

/* Parallel 3-poly (or 1-poly) Sumcheck Fold+Eval (Karatsuba + Unreduced Accum + L2-hot rev_m!) */
typedef struct {
    const gf128_t *T_in[N_POLYS], *E_in[N_POLYS];
    gf128_t       *T_out[N_POLYS], *E_out[N_POLYS];
    int            n_polys;
    uint32_t       n_out;
    gf128_t        ch;
    int            do_eval;
    int            rev_m;
    gf128_t        p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} sc_multi_ctx_t;

static void sc_multi_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    sc_multi_ctx_t *ctx = (sc_multi_ctx_t *)vctx;
    uint32_t pairs = ctx->n_out >> 1;
    uint32_t p_per = pairs / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * p_per, p1 = (tid == nt - 1) ? pairs : p0 + p_per;
    __m512i vch = gf128_bcast_x4(ctx->ch);
    __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
    __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
    __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();

    for (int mi = 0; mi < ctx->n_polys; mi++) {
        int m = ctx->rev_m ? (ctx->n_polys - 1 - mi) : mi;
        const gf128_t *Ti = ctx->T_in[m], *Ei = ctx->E_in[m];
        gf128_t *To = ctx->T_out[m], *Eo = ctx->E_out[m];
        for (uint32_t p = p0; p < p1; p += 4) {
            uint32_t oi = 2 * p;
            __m512i t_out[2], e_out[2];
            for (int half = 0; half < 2; half++) {
                uint32_t o = oi + half * 4, ii = 2 * o;
                __m512i te, to, ee, eo;
                deinterleave_x4(_mm512_load_si512(&Ti[ii]), _mm512_load_si512(&Ti[ii + 4]), &te, &to);
                deinterleave_x4(_mm512_load_si512(&Ei[ii]), _mm512_load_si512(&Ei[ii + 4]), &ee, &eo);
                t_out[half] = _mm512_xor_si512(te, gf128_mul_x4(vch, _mm512_xor_si512(te, to)));
                e_out[half] = _mm512_xor_si512(ee, gf128_mul_x4(vch, _mm512_xor_si512(ee, eo)));
                _mm512_store_si512(&To[o], t_out[half]);
                _mm512_store_si512(&Eo[o], e_out[half]);
            }
            if (ctx->do_eval) {
                __m512i te, to, ee, eo;
                deinterleave_x4(t_out[0], t_out[1], &te, &to);
                deinterleave_x4(e_out[0], e_out[1], &ee, &eo);
                gf128_madd_unred_x4(te, ee, &a0_lo, &a0_hi);
                gf128_madd_unred_x4(to, eo, &a1_lo, &a1_hi);
                gf128_madd_unred_x4(_mm512_xor_si512(te, to), _mm512_xor_si512(ee, eo), &a2_lo, &a2_hi);
            }
        }
    }
    ctx->p_s0[tid] = gf128_hsum_x4(gf128_reduce_x4(a0_lo, a0_hi));
    ctx->p_s1[tid] = gf128_hsum_x4(gf128_reduce_x4(a1_lo, a1_hi));
    ctx->p_s2[tid] = gf128_hsum_x4(gf128_reduce_x4(a2_lo, a2_hi));
}

/* 8-Core Parallel eq_table builder for 13-bit (8192), 12-bit (4096), 11-bit (2048) + 4-way striped Psi(lvl0)! */
typedef struct {
    const gf128_t *eq_lo10; /* 1024 elems for r_zc[6..15] */
    const gf128_t *eq_hi3;  /* 8 elems for r_zc[16..18] */
    const gf128_t *eq_lo9;  /* 512 elems for r_zc[7..15] */
    const gf128_t *eq_lo8;  /* 256 elems for r_zc[8..15] */
    gf128_t       *lvl0, *lvl1, *lvl2;
    __m512i       *eq_hash_psi; /* 2,048 ZMMs (128 KB) */
} eq_hash_par_ctx_t;

static void eq_hash_par_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt; (void)scr; eq_hash_par_ctx_t *ctx = (eq_hash_par_ctx_t *)vctx;
    __m512i vh = gf128_bcast_x4(ctx->eq_hi3[tid]);
    gf128_t *d0 = ctx->lvl0 + (size_t)tid * 1024;
    __m512i *ep = ctx->eq_hash_psi + (size_t)tid * 256;
    for (uint32_t blk = 0; blk < 16; blk++) {
        uint32_t base = blk * 64u;
        __m512i in0[4], in1[4], in2[4], in3[4], a[4], b[4], c[4], d[4];
        for (int g = 0; g < 4; g++) {
            in0[g] = gf128_mul_x4(vh, _mm512_load_si512(&ctx->eq_lo10[base +  0 + 4 * g]));
            in1[g] = gf128_mul_x4(vh, _mm512_load_si512(&ctx->eq_lo10[base + 16 + 4 * g]));
            in2[g] = gf128_mul_x4(vh, _mm512_load_si512(&ctx->eq_lo10[base + 32 + 4 * g]));
            in3[g] = gf128_mul_x4(vh, _mm512_load_si512(&ctx->eq_lo10[base + 48 + 4 * g]));
            _mm512_store_si512(&d0[base +  0 + 4 * g], in0[g]);
            _mm512_store_si512(&d0[base + 16 + 4 * g], in1[g]);
            _mm512_store_si512(&d0[base + 32 + 4 * g], in2[g]);
            _mm512_store_si512(&d0[base + 48 + 4 * g], in3[g]);
        }
        apply_vpshufb_16x_zmm4(in0, g_psi_vpshufb_lo, g_psi_vpshufb_hi, a);
        apply_vpshufb_16x_zmm4(in1, g_psi_vpshufb_lo, g_psi_vpshufb_hi, b);
        apply_vpshufb_16x_zmm4(in2, g_psi_vpshufb_lo, g_psi_vpshufb_hi, c);
        apply_vpshufb_16x_zmm4(in3, g_psi_vpshufb_lo, g_psi_vpshufb_hi, d);
        for (int g = 0; g < 4; g++) {
            __m512i ab01 = _mm512_shuffle_i32x4(a[g], b[g], 0x44);
            __m512i ab23 = _mm512_shuffle_i32x4(a[g], b[g], 0xEE);
            __m512i cd01 = _mm512_shuffle_i32x4(c[g], d[g], 0x44);
            __m512i cd23 = _mm512_shuffle_i32x4(c[g], d[g], 0xEE);
            ep[blk * 16 + 4 * g + 0] = _mm512_shuffle_i32x4(ab01, cd01, 0x88);
            ep[blk * 16 + 4 * g + 1] = _mm512_shuffle_i32x4(ab01, cd01, 0xDD);
            ep[blk * 16 + 4 * g + 2] = _mm512_shuffle_i32x4(ab23, cd23, 0x88);
            ep[blk * 16 + 4 * g + 3] = _mm512_shuffle_i32x4(ab23, cd23, 0xDD);
        }
    }
    gf128_t *d1 = ctx->lvl1 + (size_t)tid * 512;
    for (uint32_t i = 0; i < 512; i += 4)
        _mm512_store_si512(&d1[i], gf128_mul_x4(vh, _mm512_load_si512(&ctx->eq_lo9[i])));
    gf128_t *d2 = ctx->lvl2 + (size_t)tid * 256;
    for (uint32_t i = 0; i < 256; i += 4)
        _mm512_store_si512(&d2[i], gf128_mul_x4(vh, _mm512_load_si512(&ctx->eq_lo8[i])));
}

/* 8-Core Fused FRI Init: T_fri_a batch + E_fri_a eq_table + FRI SC Round 0 (~8 us!) */
typedef struct {
    const gf128_t *T_row[N_POLYS];
    const gf128_t *eq_lo10; /* 1024 elems */
    const gf128_t *eq_hi3;  /* 8 elems */
    gf128_t        lam1, lam2;
    gf128_t       *T_fri, *E_fri;
    gf128_t        p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} fri_init_ctx_t;

static void fri_init_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt; (void)scr; fri_init_ctx_t *ctx = (fri_init_ctx_t *)vctx;
    uint32_t base = (uint32_t)tid * 1024u;
    __m512i vlam1 = gf128_bcast_x4(ctx->lam1), vlam2 = gf128_bcast_x4(ctx->lam2);
#if N_POLYS == 4
    __m512i vlam3 = gf128_bcast_x4(gf128_mul(ctx->lam2, ctx->lam1));
#endif
    __m512i veh = gf128_bcast_x4(ctx->eq_hi3[tid]);
    __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
    __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
    __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();

    for (uint32_t i = 0; i < 1024; i += 8) {
        __m512i t0 = _mm512_ternarylogic_epi64(_mm512_load_si512(&ctx->T_row[0][base + i]),
                                               gf128_mul_x4(_mm512_load_si512(&ctx->T_row[1][base + i]), vlam1),
                                               gf128_mul_x4(_mm512_load_si512(&ctx->T_row[2][base + i]), vlam2), 0x96);
        __m512i t1 = _mm512_ternarylogic_epi64(_mm512_load_si512(&ctx->T_row[0][base + i + 4]),
                                               gf128_mul_x4(_mm512_load_si512(&ctx->T_row[1][base + i + 4]), vlam1),
                                               gf128_mul_x4(_mm512_load_si512(&ctx->T_row[2][base + i + 4]), vlam2), 0x96);
#if N_POLYS == 4
        t0 = _mm512_xor_si512(t0, gf128_mul_x4(_mm512_load_si512(&ctx->T_row[3][base + i]),     vlam3));
        t1 = _mm512_xor_si512(t1, gf128_mul_x4(_mm512_load_si512(&ctx->T_row[3][base + i + 4]), vlam3));
#endif
        __m512i e0 = gf128_mul_x4(veh, _mm512_load_si512(&ctx->eq_lo10[i]));
        __m512i e1 = gf128_mul_x4(veh, _mm512_load_si512(&ctx->eq_lo10[i + 4]));
        _mm512_store_si512(&ctx->T_fri[base + i],     t0);
        _mm512_store_si512(&ctx->T_fri[base + i + 4], t1);
        _mm512_store_si512(&ctx->E_fri[base + i],     e0);
        _mm512_store_si512(&ctx->E_fri[base + i + 4], e1);
        __m512i te, to, ee, eo;
        deinterleave_x4(t0, t1, &te, &to);
        deinterleave_x4(e0, e1, &ee, &eo);
        gf128_madd_unred_x4(te, ee, &a0_lo, &a0_hi);
        gf128_madd_unred_x4(to, eo, &a1_lo, &a1_hi);
        gf128_madd_unred_x4(_mm512_xor_si512(te, to), _mm512_xor_si512(ee, eo), &a2_lo, &a2_hi);
    }
    ctx->p_s0[tid] = gf128_hsum_x4(gf128_reduce_x4(a0_lo, a0_hi));
    ctx->p_s1[tid] = gf128_hsum_x4(gf128_reduce_x4(a1_lo, a1_hi));
    ctx->p_s2[tid] = gf128_hsum_x4(gf128_reduce_x4(a2_lo, a2_hi));
}

/* Parallel 8-Core GF(2^128) Additive NTT on T_batched_row (2^13 -> 2^15 = F^(0), 1-level Top1!) */
typedef struct { const gf128_t *T_folded; gf128_t *F0; } f0_ntt_ctx_t;
static void stage_f0_ntt_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt; (void)scr; f0_ntt_ctx_t *ctx = (f0_ntt_ctx_t *)vctx;
    uint32_t coset = (uint32_t)tid >> 1, half_bit = (uint32_t)tid & 1u;
    uint32_t x_base = (coset << 13) | (half_bit << 12);
    gf128_t *dst = ctx->F0 + x_base;
    __m512i w12 = gf128_bcast_x4(iota16_gf128(g_what_flat[12][coset]));
    for (uint32_t j = 0; j < 4096; j += 4) {
        __m512i x0 = _mm512_loadu_si512(&ctx->T_folded[j]);
        __m512i x1 = _mm512_loadu_si512(&ctx->T_folded[j + 4096]);
        __m512i u  = _mm512_xor_si512(x0, gf128_mul_x4(w12, x1));
        _mm512_storeu_si512(&dst[j], half_bit ? _mm512_xor_si512(u, x1) : u);
    }
    for (int i = 11; i >= 2; i--) {
        uint32_t half = 1u << i, stride = half << 1;
        for (uint32_t blk = 0; blk < 4096; blk += stride) {
            __m512i vw = gf128_bcast_x4(iota16_gf128(g_what_flat[i][(x_base | blk) >> (i + 1)]));
            for (uint32_t j = 0; j < half; j += 4) {
                __m512i u = _mm512_loadu_si512(&dst[blk + j]), v = _mm512_loadu_si512(&dst[blk + j + half]);
                __m512i u2 = _mm512_xor_si512(u, gf128_mul_x4(vw, v));
                _mm512_storeu_si512(&dst[blk + j], u2); _mm512_storeu_si512(&dst[blk + j + half], _mm512_xor_si512(u2, v));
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

typedef struct { const gf128_t *F_in; gf128_t *F_out; uint32_t n_out; int round_i; gf128_t z_i; } fri_fold_ctx_t;
static void stage_fri_fold_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    fri_fold_ctx_t *ctx = (fri_fold_ctx_t *)vctx;
    uint32_t per = ctx->n_out / (uint32_t)nt;
    uint32_t m0 = (uint32_t)tid * per, m1 = (tid == nt - 1) ? ctx->n_out : m0 + per;
    int ri = ctx->round_i; __m512i vz = gf128_bcast_x4(ctx->z_i);
    for (uint32_t m = m0; m < m1; m += 4) {
        __m512i f0, f1;
        deinterleave_x4(_mm512_loadu_si512(&ctx->F_in[2 * m]), _mm512_loadu_si512(&ctx->F_in[2 * m + 4]), &f0, &f1);
        __m128i w0 = iota16_fast(g_what_flat[ri][m + 0]), w1 = iota16_fast(g_what_flat[ri][m + 1]);
        __m128i w2 = iota16_fast(g_what_flat[ri][m + 2]), w3 = iota16_fast(g_what_flat[ri][m + 3]);
        __m512i vw = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(w0), w1, 1), w2, 2), w3, 3);
        __m512i p_odd  = _mm512_xor_si512(f0, f1);
        __m512i p_even = _mm512_xor_si512(f0, gf128_mul_x4(vw, p_odd));
        _mm512_storeu_si512(&ctx->F_out[m], _mm512_xor_si512(p_even, gf128_mul_x4(vz, _mm512_xor_si512(p_even, p_odd))));
    }
}

typedef struct { const gf128_t *F_layer; uint8_t (*tree)[32]; uint32_t n_leaves; } fri_mc_ctx_t;
static void stage_fri_mc_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    fri_mc_ctx_t *ctx = (fri_mc_ctx_t *)vctx;
    uint32_t per = ctx->n_leaves / (uint32_t)nt, l0 = (uint32_t)tid * per;
    const __m512i cv_init[8] = {
        _mm512_set1_epi32((int)B3_IV0), _mm512_set1_epi32((int)B3_IV1), _mm512_set1_epi32((int)B3_IV2), _mm512_set1_epi32((int)B3_IV3),
        _mm512_set1_epi32((int)B3_IV4), _mm512_set1_epi32((int)B3_IV5), _mm512_set1_epi32((int)B3_IV6), _mm512_set1_epi32((int)B3_IV7)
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
        if (cnt >= 16) for (uint32_t i = 0; i < cnt; i += 16) b3_hash_parents_16x(ctx->tree + 2 * (lvl_off + base_i + i), ctx->tree + lvl_off + base_i + i);
        else for (uint32_t i = 0; i < cnt; i++) b3_hash_parent_scalar(ctx->tree[2 * (lvl_off + base_i + i)], ctx->tree[2 * (lvl_off + base_i + i) + 1], ctx->tree[lvl_off + base_i + i]);
        lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
    }
}

static void fri_merkle_commit(ccd_pool_t *pool, const gf128_t *F_layer, uint32_t n_elems, uint8_t (*tree)[32]) {
    uint32_t n_leaves = n_elems >> 2;
    if (n_leaves >= 256) {
        fri_mc_ctx_t mc = { F_layer, tree, n_leaves };
        pool_run(pool, stage_fri_mc_worker, &mc);
        for (uint32_t lvl = (uint32_t)(pool->n_threads >> 1); lvl >= 1; lvl >>= 1)
            for (uint32_t i = 0; i < lvl; i++) b3_hash_parent_scalar(tree[2 * (lvl + i)], tree[2 * (lvl + i) + 1], tree[lvl + i]);
        return;
    }
    const __m512i cv_init[8] = {
        _mm512_set1_epi32((int)B3_IV0), _mm512_set1_epi32((int)B3_IV1), _mm512_set1_epi32((int)B3_IV2), _mm512_set1_epi32((int)B3_IV3),
        _mm512_set1_epi32((int)B3_IV4), _mm512_set1_epi32((int)B3_IV5), _mm512_set1_epi32((int)B3_IV6), _mm512_set1_epi32((int)B3_IV7)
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
    } else for (uint32_t L = 0; L < n_leaves; L++) b3_hash_leaf64_scalar((const uint8_t *)(F_layer + 4 * L), leaves[L]);
    merkle_build_from_leaves(tree, n_leaves);
}

/* ============================================================================
 * COMPLETE END-TO-END GRØSTL-P512 BINIUS STARK PROOF & INDEPENDENT VERIFIER!
 * ============================================================================ */
typedef struct {
    uint32_t leaf_idx0;
    uint8_t  leaf0[N_CHUNKS][2][128];
    uint8_t  path0[LOG_RS - 1][32];
    gf128_t  fri_leaf[FRI_COMMIT_ROUNDS][4];
    uint8_t  fri_path[FRI_COMMIT_ROUNDS][LOG_RS - 3][32];
} fri_query_t;

#ifndef GROSTL_CORE_ONLY
typedef struct {
    uint8_t  commit_root[32];

    /* 19-Round Gruen Degree-3 Zerocheck Proof (q0, q2, q3; q1 derived by verifier!) */
    gf128_t  zc_q0[LOG_ZC], zc_q2[LOG_ZC], zc_q3[LOG_ZC];
    gf128_t  X_claim[N_ROUNDS], Y_claim[N_ROUNDS]; /* 20 claimed S-box MLEs at (z_cell, z_hash) */

    /* Ring-Switching (ONE 128-element vector = 2 KB!) */
    gf128_t  s_partial[128];

    /* 17-Round 3-Poly Wiring Sumcheck Proof + claimed (t0, t1, t2) */
    gf128_t  wsc_s0[LOG_OUTER], wsc_s1[LOG_OUTER], wsc_s2[LOG_OUTER];
    gf128_t  t_claim[N_POLYS]; /* 48 B */

    /* Fresh-lambda 13-Round FRI-Coupled Sumcheck + 4 FRI Roots + F^(9)[64] + Q Queries */
    gf128_t  fsc_s0[LOG_K], fsc_s1[LOG_K], fsc_s2[LOG_K];
    uint8_t  fri_roots[FRI_COMMIT_ROUNDS][32];
    gf128_t  F9[64];
    int      n_queries;
    fri_query_t queries[MAX_QUERIES];
} grostl_stark_proof_t;
#endif

static const uint32_t FRI_N_LEAVES[FRI_COMMIT_ROUNDS] = {
    N_RS >> 3, N_RS >> 5, N_RS >> 7, N_RS >> 9
};
static const int      FRI_DEPTH[FRI_COMMIT_ROUNDS]    = {
    LOG_RS - 3, LOG_RS - 5, LOG_RS - 7, LOG_RS - 9
};

static void hash_initial_leaf_scalar(const uint8_t leaf0[N_CHUNKS][2][128], uint8_t out[32]) {
    uint32_t cv[8] = {B3_IV0, B3_IV1, B3_IV2, B3_IV3, B3_IV4, B3_IV5, B3_IV6, B3_IV7}, m[16], o[16];
    for (int c = 0; c < N_CHUNKS; c++) {
        const uint8_t *blks[4] = { leaf0[c][0], leaf0[c][0] + 64, leaf0[c][1], leaf0[c][1] + 64 };
        for (int k = 0; k < 4; k++) {
            uint32_t fl = (c == 0 && k == 0) ? B3_CHUNK_START : (c == N_CHUNKS - 1 && k == 3) ? (B3_CHUNK_END | B3_ROOT) : 0;
            memcpy(m, blks[k], 64); b3_compress_scalar(cv, m, 0, 64, fl, o); memcpy(cv, o, 32);
        }
    }
    memcpy(out, cv, 32);
}

static int verify_merkle_path(const uint8_t lh[32], uint32_t idx, const uint8_t (*path)[32], int depth, const uint8_t root[32]) {
    uint8_t cur[32]; memcpy(cur, lh, 32);
    for (int d = 0; d < depth; d++) {
        if ((idx >> d) & 1u) b3_hash_parent_scalar(path[d], cur, cur);
        else                 b3_hash_parent_scalar(cur, path[d], cur);
    }
    return memcmp(cur, root, 32) == 0;
}

static gf128_t combine_initial_leaf_point(
    const uint8_t leaf0[N_CHUNKS][2][128], int pt_parity,
    gf128_t lam1, gf128_t lam2, const gf128_t eq_row[16]
) {
    gf128_t lams[4] = { gf128_one(), lam1, lam2, gf128_mul(lam2, lam1) }, acc = gf128_zero();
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

#ifndef GROSTL_CORE_ONLY
/* 100% Independent Single-Core End-to-End Grøstl-P512 Binius STARK Verifier! */
static int grostl_stark_verify(const grostl_stark_proof_t *pf, int *err_code) {
    fs_t fs; fs_init(&fs, "GROSTL-P512-BINIUS-STARK-V6");
    fs_absorb(&fs, pf->commit_root, 32);

    /* 1. Squeeze Zerocheck point r_zc[0..18] and round batching challenge gamma */
    gf128_t r_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = fs_squeeze_gf128(&fs, 10u + (uint32_t)k);
    gf128_t gamma = fs_squeeze_gf128(&fs, 50);
    gf128_t gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = gf128_one();
    for (int r = 0; r < N_ROUNDS; r++) {
        gam_A[r] = gp; gp = gf128_mul(gp, gamma);
        gam_B[r] = gp; gp = gf128_mul(gp, gamma);
    }

    /* 2. Verify all 19 Gruen Degree-3 Zerocheck rounds! */
    gf128_t zc_claim = gf128_zero();
    gf128_t z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) {
        gf128_t q0 = pf->zc_q0[k], q2 = pf->zc_q2[k], q3 = pf->zc_q3[k];
        /* Recover q1 from Gruen identity: (1 + r_k)*q0 + r_k*q1 == zc_claim */
        gf128_t one_r = gf128_add(gf128_one(), r_zc[k]);
        gf128_t q1 = gf128_mul(gf128_add(zc_claim, gf128_mul(one_r, q0)), gf128_inv(r_zc[k]));
        if (k == 0 && (!gf128_eq(q0, gf128_zero()) || !gf128_eq(q1, gf128_zero()))) {
            *err_code = 1; return 0; /* Honest Grøstl witness MUST vanish at t=0,1 on R0! */
        }
        gf128_t msg[3] = {q0, q2, q3}; fs_absorb(&fs, msg, sizeof(msg));
        gf128_t zk = fs_squeeze_gf128(&fs, 100u + (uint32_t)k);
        z_zc[k] = zk;
        zc_claim = (k <= 2)
            ? lagrange3_eval_nodes(q0, q1, q2, q3, zk, g_w2, g_w3, g_inv6)
            : lagrange3_eval_nodes(q0, q1, q2, q3, zk, g_w2_ext, g_w3_ext, g_inv6_ext);
    }

    /* 3. Verify final S-box identity at (z_cell, z_hash): X^2*Y + X == 0 and X*Y^2 + Y == 0! */
    gf128_t rhs_sbox = gf128_zero();
    for (int r = 0; r < N_ROUNDS; r++) {
        gf128_t x = pf->X_claim[r], y = pf->Y_claim[r];
        gf128_t pA = gf128_add(gf128_mul(gf128_sq(x), y), x);
        gf128_t pB = gf128_add(gf128_mul(x, gf128_sq(y)), y);
        rhs_sbox = gf128_add(rhs_sbox, gf128_add(gf128_mul(gam_A[r], pA), gf128_mul(gam_B[r], pB)));
    }
    if (!gf128_eq(zc_claim, rhs_sbox)) { *err_code = 2; return 0; }

    fs_absorb(&fs, pf->X_claim, sizeof(pf->X_claim));
    fs_absorb(&fs, pf->Y_claim, sizeof(pf->Y_claim));

    /* 4. Exact Linear Wiring Target + Ring-Switching Check! */
    const gf128_t *z_cell = z_zc;
    const gf128_t *z_lo   = z_zc + LOG_CELLS;      /* z_hash[0..6] */
    const gf128_t *z_hi   = z_zc + LOG_CELLS + 7;  /* z_hash[7..12] (6 vars) */

    gf128_t eta = fs_squeeze_gf128(&fs, 200);
    gf128_t a_st[12], d_st[12], eta_pow[21];
    compute_wiring_coeffs(eta, a_st, d_st, eta_pow);

    gf128_t eq_c[64], W_mix[64];
    gf128_build_eq_table_lsb(z_cell, LOG_CELLS, eq_c);
    compute_grostl_wmix(eq_c, W_mix);

    /* Exact target y_batch combining X_claim[0..9], Y_claim[0..9], RC^(0..9), 0xa5, and MMO O=P(M)^M! */
    gf128_t y_batch = gf128_mul(eta_pow[20], g_iota_0xa5);
    for (int r = 0; r < N_ROUNDS; r++) {
        gf128_t rc_mle = gf128_zero();
        for (int col = 0; col < 8; col++)
            rc_mle = gf128_add(rc_mle, gf128_mul(eq_c[8 * col], iota8_gf128((uint8_t)((col << 4) ^ r))));
        gf128_t x_adj = gf128_add(pf->X_claim[r], rc_mle);
        if (r > 0) x_adj = gf128_add(x_adj, g_iota_0xa5);
        y_batch = gf128_add(y_batch, gf128_mul(eta_pow[r], x_adj));
        y_batch = gf128_add(y_batch, gf128_mul(eta_pow[10 + r], pf->Y_claim[r]));
    }

    gf128_t eq_lo[128]; gf128_build_eq_table_lsb(z_lo, 7, eq_lo);
    gf128_t rs_chk = gf128_zero();
    for (int u = 0; u < 128; u++) rs_chk = gf128_add(rs_chk, gf128_mul(pf->s_partial[u], eq_lo[u]));
    if (!gf128_eq(rs_chk, y_batch)) { *err_code = 3; return 0; }

    fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));
    gf128_t alpha = fs_squeeze_gf128(&fs, 201);

    /* Frobenius q_w[0..127] and y_rs = sum_w s_hat[w] * q_w[w] */
    gf128_t c_frob[128], q_w[128];
    c_frob[0] = gf128_one();
    for (int k = 1; k < 128; k++) c_frob[k] = gf128_mul(c_frob[k - 1], alpha);
    for (int w = 0; w < 128; w++) {
        __m512i acc = _mm512_setzero_si512();
        for (int k = 0; k < 128; k += 4)
            acc = _mm512_xor_si512(acc, gf128_mul_x4(_mm512_loadu_si512(&c_frob[k]), _mm512_loadu_si512(&g_frob_pow[w][k])));
        q_w[w] = gf128_hsum_x4(acc);
    }
    gf128_t y_rs = gf128_zero();
    for (int w = 0; w < 128; w++) {
        gf128_t s_hat = gf128_zero();
        for (int u = 0; u < 128; u++)
            if ((pf->s_partial[u].w[w >> 5] >> (w & 31)) & 1u) s_hat = gf128_add(s_hat, g_beta[u]);
        y_rs = gf128_add(y_rs, gf128_mul(s_hat, q_w[w]));
    }

    /* 5. Verify 17-Round 3-Poly Wiring Sumcheck -> z_open[0..16]! */
    gf128_t wclaim = y_rs, z_open[LOG_OUTER];
    for (int r = 0; r < LOG_OUTER; r++) {
        gf128_t s0 = pf->wsc_s0[r], s1 = pf->wsc_s1[r], s2 = pf->wsc_s2[r];
        if (!gf128_eq(gf128_add(s0, s1), wclaim)) { *err_code = 10 + r; return 0; }
        gf128_t msg[3] = {s0, s1, s2}; fs_absorb(&fs, msg, sizeof(msg));
        gf128_t z = fs_squeeze_gf128(&fs, 300u + (uint32_t)r);
        z_open[r] = z;
        wclaim = gf128_add(s0, gf128_add(gf128_mul(z, gf128_add(gf128_add(s0, s1), s2)), gf128_mul(gf128_sq(z), s2)));
    }

    /* Succinct Frobenius Verifier evaluation of E_tilde_m(z_open) for m = 0, 1, 2 (~28 us!) */
    const gf128_t *z_b = z_open + 0, *z_c = z_open + 3, *z_s = z_open + 9, *z_h = z_open + 11;
    gf128_t eq_zb[8], eq_zc[64], eq_zs[4];
    gf128_build_eq_table_lsb(z_b, 3, eq_zb);
    gf128_build_eq_table_lsb(z_c, 6, eq_zc);
    gf128_build_eq_table_lsb(z_s, 2, eq_zs);

    gf128_t a_cur[12], d_cur[12], b1_cur[8], b2_cur[8], wmix_cur[64], zc_cur[6], zh_cur[6];
    memcpy(a_cur, a_st, sizeof(a_cur)); memcpy(d_cur, d_st, sizeof(d_cur));
    for (int b = 0; b < 8; b++) { b1_cur[b] = IOTA16_BASIS[b]; b2_cur[b] = g_omega_tilde[b]; }
    memcpy(wmix_cur, W_mix, sizeof(wmix_cur));
    memcpy(zc_cur, z_cell, sizeof(zc_cur)); memcpy(zh_cur, z_hi, sizeof(zh_cur));

    gf128_t E_eval[N_POLYS] = { gf128_zero(), gf128_zero(), gf128_zero() };
    for (int k = 0; k < 128; k++) {
        gf128_t eq_hh = gf128_one();
        for (int j = 0; j < 6; j++) eq_hh = gf128_mul(eq_hh, gf128_add(gf128_one(), gf128_add(zh_cur[j], z_h[j])));
        gf128_t C1 = gf128_one();
        for (int j = 0; j < 6; j++) C1 = gf128_mul(C1, gf128_add(gf128_one(), gf128_add(zc_cur[j], z_c[j])));
        __m512i c2v = _mm512_setzero_si512();
        for (int c = 0; c < 64; c += 4)
            c2v = _mm512_xor_si512(c2v, gf128_mul_x4(_mm512_loadu_si512(&eq_zc[c]), _mm512_loadu_si512(&wmix_cur[c])));
        gf128_t C2 = gf128_hsum_x4(c2v);
        gf128_t B1 = gf128_hsum_x4(_mm512_xor_si512(
            gf128_mul_x4(_mm512_loadu_si512(&eq_zb[0]), _mm512_loadu_si512(&b1_cur[0])),
            gf128_mul_x4(_mm512_loadu_si512(&eq_zb[4]), _mm512_loadu_si512(&b1_cur[4]))));
        gf128_t B2 = gf128_hsum_x4(_mm512_xor_si512(
            gf128_mul_x4(_mm512_loadu_si512(&eq_zb[0]), _mm512_loadu_si512(&b2_cur[0])),
            gf128_mul_x4(_mm512_loadu_si512(&eq_zb[4]), _mm512_loadu_si512(&b2_cur[4]))));
        gf128_t coef_k = gf128_mul(c_frob[k], eq_hh);
        gf128_t BC1 = gf128_mul(coef_k, gf128_mul(B1, C1));
        gf128_t BC2 = gf128_mul(coef_k, gf128_mul(B2, C2));

        for (int m = 0; m < N_POLYS; m++) {
            gf128_t Am = gf128_hsum_x4(gf128_mul_x4(_mm512_loadu_si512(&eq_zs[0]), _mm512_loadu_si512(&a_cur[4 * m])));
            gf128_t Dm = gf128_hsum_x4(gf128_mul_x4(_mm512_loadu_si512(&eq_zs[0]), _mm512_loadu_si512(&d_cur[4 * m])));
            E_eval[m] = gf128_add(E_eval[m], gf128_add(gf128_mul(Am, BC1), gf128_mul(Dm, BC2)));
        }
        /* Square all Frobenius-evolving arrays via 4-way VPCLMULQDQ */
        for (int i = 0; i < 12; i += 4) {
            _mm512_storeu_si512(&a_cur[i], gf128_sq_x4(_mm512_loadu_si512(&a_cur[i])));
            _mm512_storeu_si512(&d_cur[i], gf128_sq_x4(_mm512_loadu_si512(&d_cur[i])));
        }
        for (int i = 0; i < 8; i += 4) {
            _mm512_storeu_si512(&b1_cur[i], gf128_sq_x4(_mm512_loadu_si512(&b1_cur[i])));
            _mm512_storeu_si512(&b2_cur[i], gf128_sq_x4(_mm512_loadu_si512(&b2_cur[i])));
        }
        for (int i = 0; i < 64; i += 4)
            _mm512_storeu_si512(&wmix_cur[i], gf128_sq_x4(_mm512_loadu_si512(&wmix_cur[i])));
        for (int j = 0; j < 6; j++) zc_cur[j] = gf128_sq(zc_cur[j]);
        for (int j = 0; j < 6; j++) zh_cur[j] = gf128_sq(zh_cur[j]);
    }

    gf128_t w_rhs = gf128_zero();
    for (int m = 0; m < N_POLYS; m++) w_rhs = gf128_add(w_rhs, gf128_mul(pf->t_claim[m], E_eval[m]));
    if (!gf128_eq(wclaim, w_rhs)) { *err_code = 30; return 0; }

    /* 6. Fresh-lambda batching of (t0, t1, t2) + 13-Round FRI-Coupled Sumcheck + Q Queries! */
    fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    gf128_t lam = fs_squeeze_gf128(&fs, 400), lam2 = gf128_mul(lam, lam);
    gf128_t fclaim = gf128_add(pf->t_claim[0], gf128_add(gf128_mul(lam, pf->t_claim[1]), gf128_mul(lam2, pf->t_claim[2])));

    gf128_t z_fri[LOG_K];
    int fri_root_idx = 0;
    for (int i = 0; i < LOG_K; i++) {
        gf128_t s0 = pf->fsc_s0[i], s1 = pf->fsc_s1[i], s2 = pf->fsc_s2[i];
        if (!gf128_eq(gf128_add(s0, s1), fclaim)) { *err_code = 40 + i; return 0; }
        gf128_t msg[3] = {s0, s1, s2}; fs_absorb(&fs, msg, sizeof(msg));
        gf128_t zi = fs_squeeze_gf128(&fs, 500u + (uint32_t)i);
        z_fri[i] = zi;
        fclaim = gf128_add(s0, gf128_add(gf128_mul(zi, gf128_add(gf128_add(s0, s1), s2)), gf128_mul(gf128_sq(zi), s2)));
        if ((i % 2 == 0) && fri_root_idx < FRI_COMMIT_ROUNDS)
            fs_absorb(&fs, pf->fri_roots[fri_root_idx++], 32);
    }
    fs_absorb(&fs, pf->F9, sizeof(pf->F9));

    gf128_t f10[32], f11[16], f12[8], f13[4];
    for (uint32_t m = 0; m < 32; m++) f10[m] = fri_fold_pair_scalar(pf->F9[2 * m],  pf->F9[2 * m + 1],   9, m, z_fri[9]);
    for (uint32_t m = 0; m < 16; m++) f11[m] = fri_fold_pair_scalar(f10[2 * m],     f10[2 * m + 1],     10, m, z_fri[10]);
    for (uint32_t m = 0; m < 8; m++)  f12[m] = fri_fold_pair_scalar(f11[2 * m],     f11[2 * m + 1],     11, m, z_fri[11]);
    for (uint32_t m = 0; m < 4; m++)  f13[m] = fri_fold_pair_scalar(f12[2 * m],     f12[2 * m + 1],     12, m, z_fri[12]);

    gf128_t c_final = f13[0];
    for (int k = 1; k < 4; k++) if (!gf128_eq(f13[k], c_final)) { *err_code = 60 + k; return 0; }

    /* Check fclaim == c_final * eq(z_col, z_fri)! */
    const gf128_t *z_col = z_open + LOG_INTERLEAVE;
    gf128_t eq_col_fri = gf128_one();
    for (int i = 0; i < LOG_K; i++)
        eq_col_fri = gf128_mul(eq_col_fri, gf128_add(gf128_one(), gf128_add(z_col[i], z_fri[i])));
    if (!gf128_eq(fclaim, gf128_mul(c_final, eq_col_fri))) { *err_code = 65; return 0; }

    /* Verify all Q Fiat-Shamir FRI + Initial Merkle Queries! */
    gf128_t eq_row[16]; gf128_build_eq_table_lsb(z_open, LOG_INTERLEAVE, eq_row);
    for (int q = 0; q < pf->n_queries; q++) {
        uint32_t expected_idx = fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        const fri_query_t *qr = &pf->queries[q];
        if (qr->leaf_idx0 != expected_idx) { *err_code = 70; return 0; }
        uint8_t lh[32]; hash_initial_leaf_scalar(qr->leaf0, lh);
        if (!verify_merkle_path(lh, expected_idx, qr->path0, 14, pf->commit_root)) { *err_code = 71; return 0; }

        gf128_t f0_ev = combine_initial_leaf_point(qr->leaf0, 0, lam, lam2, eq_row);
        gf128_t f0_od = combine_initial_leaf_point(qr->leaf0, 1, lam, lam2, eq_row);
        gf128_t cur_val = fri_fold_pair_scalar(f0_ev, f0_od, 0, expected_idx, z_fri[0]);
        uint32_t cur_idx = expected_idx;

        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = cur_idx >> 2, pos = cur_idx & 3u;
            uint8_t flh[32]; b3_hash_leaf64_scalar((const uint8_t *)qr->fri_leaf[r], flh);
            if (!verify_merkle_path(flh, grp, qr->fri_path[r], FRI_DEPTH[r], pf->fri_roots[r])) { *err_code = 80 + r; return 0; }
            if (!gf128_eq(qr->fri_leaf[r][pos], cur_val)) { *err_code = 90 + r; return 0; }
            int ri1 = 2 * r + 1, ri2 = 2 * r + 2;
            gf128_t m0 = fri_fold_pair_scalar(qr->fri_leaf[r][0], qr->fri_leaf[r][1], ri1, 2 * grp + 0, z_fri[ri1]);
            gf128_t m1 = fri_fold_pair_scalar(qr->fri_leaf[r][2], qr->fri_leaf[r][3], ri1, 2 * grp + 1, z_fri[ri1]);
            cur_val = fri_fold_pair_scalar(m0, m1, ri2, grp, z_fri[ri2]);
            cur_idx = grp;
        }
        if (!gf128_eq(cur_val, pf->F9[cur_idx])) { *err_code = 99; return 0; }
    }
    *err_code = 0; return 1;
}

static size_t estimate_pruned_stark_bytes(int n_queries) {
    size_t fixed = 32 + sizeof(gf128_t) * (LOG_ZC * 3 + N_ROUNDS * 2 + 128 + LOG_OUTER * 2 + N_POLYS + LOG_K * 2 + 64)
                 + 32 * FRI_COMMIT_ROUNDS + 32 * (1u << MERKLE_CAP_LOG) * 5;
    size_t path_hashes = (14 - MERKLE_CAP_LOG) + (12 - MERKLE_CAP_LOG) + (10 - MERKLE_CAP_LOG)
                       + (8 - MERKLE_CAP_LOG) + (6 - MERKLE_CAP_LOG);
    return fixed + (size_t)n_queries * (1536 + 4 * 48 + path_hashes * 32);
}

/* ============================================================================
 * COMPLETE PROVER RUNNER + EXHAUSTIVE 8-TEST VERIFICATION & TAMPER SUITE
 * ============================================================================ */
typedef struct {
    uint8_t  *inputs;
    uint8_t  *arena;             /* ~18.5 MB 2MB-hugepage CCD-L3-hot arena shared between Stage 1-3 & Stage 4! */
    uint8_t  *X_bytes, *Y_bytes;
    uint8_t  *polys[N_POLYS];    /* 3 x 2 MB = 6 MB total per CCD! */
    __m512i  *polys_lo[N_CHUNKS], *polys_hi[N_CHUNKS]; /* 6 MB aliased onto dead mat_b+X_mat_a during Stage 2! */
    uint8_t (*tree0)[32];
    __m512i  *mat_b;             /* 5 MB private-L2-hot R5 output (640 KB/core!) */
    gf128_t  *X_mat_a, *Y_mat_a, *X_mat_b, *Y_mat_b;
    gf128_t  *T_a[N_POLYS], *T_b[N_POLYS], *E_a[N_POLYS], *E_b[N_POLYS];
    gf128_t  *T_row_saved[N_POLYS]; /* 3 x 2^13 = 384 KB zero-copy output of R4 of wiring SC! */
    gf128_t  *T_fri_a, *T_fri_b, *E_fri_a, *E_fri_b;
    gf128_t  *F_buf[14];
    uint8_t (*fri_trees[FRI_COMMIT_ROUNDS])[32];
    gf128_t  *W_state; /* 12 x 512 = 6,144 elems (96 KB) */
    gf128_t  *eq_hash_lvl[LOG_HASHES + 1]; /* 8192 + 4096 + ... + 1 = 16383 elems (256 KB) */
    __m512i  *eq_hash_psi; /* 2,048 ZMMs (128 KB, 4-way striped Psi(eq_hash)!) */
    __m512i (*q_vpshufb_lo)[4]; /* 4 KB L1D-hot VPSHUFB Nibble-LUT */
    __m512i (*q_vpshufb_hi)[4]; /* 4 KB L1D-hot VPSHUFB Nibble-LUT */
} prover_mem_t;

typedef struct {
    double t_wit, t_commit, t_zc_r0, t_zc_r1, t_zc_r2, t_zc_r3, t_zc_r4, t_zc_r5, t_zc_r618;
    double t_o1, t_o2, t_wsc, t_fri, t_q, t_total;
} stark_times_t;

typedef struct {
    const __m512i        *polys_lo[N_CHUNKS];
    const __m512i        *polys_hi[N_CHUNKS];
    grostl_stark_proof_t *pf;
} query_eval_ctx_t;

/* 8-Core Subblock-Masked L2-Hot Additive-NTT Query Evaluator (replaces 48 MB DDR5 cw writes!)
 * Uses ONLY scr->buf_lo/buf_hi (512 KB L2-hot, ZERO stack buffers, ZERO VPERMI2B!):
 * Runs Top1 + L11..L8 + ONLY the active 256-pt subblocks that contain a queried leaf! */
static void stage4_query_eval_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt;
    query_eval_ctx_t *ctx = (query_eval_ctx_t *)vctx;
    grostl_stark_proof_t *pf = ctx->pf;
    int q_list[MAX_QUERIES], nq = 0;
    uint32_t sb_mask = 0;
    for (int q = 0; q < pf->n_queries; q++) {
        uint32_t idx = pf->queries[q].leaf_idx0;
        if ((idx >> 11) == (uint32_t)tid) {
            q_list[nq++] = q;
            sb_mask |= 1u << ((idx >> 7) & 15u);
        }
    }
    if (nq == 0) return;

    const uint32_t coset = (uint32_t)tid >> 1, b12 = (uint32_t)tid & 1u;
    const uint32_t x_base = (coset << 13) | (b12 << 12);
    const uint16_t coeff_A = g_what_flat[12][coset] ^ (uint16_t)b12;
    const gfni_tw_t tA = make_gfni_tw(coeff_A);
    const __m512i vA0 = _mm512_set1_epi8((char)tA.w0), vAc = _mm512_set1_epi8((char)tA.w1c);
    const __m512i vA1 = _mm512_set1_epi8((char)tA.w1), vAs = _mm512_set1_epi8((char)tA.wsum);

    __m512i *buf_lo = scr->buf_lo, *buf_hi = scr->buf_hi;

    for (int c = 0; c < N_CHUNKS; c++) {
        const __m512i * __restrict__ plo0 = ctx->polys_lo[c],        * __restrict__ phi0 = ctx->polys_hi[c];
        const __m512i * __restrict__ plo1 = ctx->polys_lo[c] + 4096, * __restrict__ phi1 = ctx->polys_hi[c] + 4096;
        if (coeff_A == 0) {
            for (uint32_t j = 0; j < Q_COSET_PTS; j++) {
                buf_lo[j] = plo0[j];
                buf_hi[j] = phi0[j];
            }
        } else if (coeff_A == 1) {
            for (uint32_t j = 0; j < Q_COSET_PTS; j++) {
                buf_lo[j] = _mm512_xor_si512(plo0[j], plo1[j]);
                buf_hi[j] = _mm512_xor_si512(phi0[j], phi1[j]);
            }
        } else {
            for (uint32_t j = 0; j < Q_COSET_PTS; j++) {
                __m512i al = plo0[j], ah = phi0[j];
                gfni_madd_64x(&al, &ah, plo1[j], phi1[j], vA0, vAc, vA1, vAs);
                buf_lo[j] = al; buf_hi[j] = ah;
            }
        }
        /* Levels 11..8: skip any block whose subblocks have zero queries! */
        for (int i = 11; i >= 8; i--) {
            uint32_t half = 1u << i, stride = half << 1;
            uint32_t sb_per_blk = stride >> 8;
            for (uint32_t blk = 0; blk < Q_COSET_PTS; blk += stride) {
                uint32_t sb0 = blk >> 8;
                uint32_t bmask = ((1u << sb_per_blk) - 1u) << sb0;
                if (!(sb_mask & bmask)) continue;
                gfni_tw_t tw = g_gfni_tw[i][(x_base | blk) >> (i + 1)];
                __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                for (uint32_t j = 0; j < half; j++)
                    gfni_bfly_64x(&buf_lo[blk + j], &buf_hi[blk + j], &buf_lo[blk + j + half], &buf_hi[blk + j + half], vw0, vwc, vw1, vws);
            }
        }
        /* Levels 7..0: ONLY run on active 256-pt subblocks! */
        for (uint32_t sbi = 0; sbi < 16; sbi++) {
            if (!(sb_mask & (1u << sbi))) continue;
            uint32_t sb = sbi << 8;
            __m512i *slo = buf_lo + sb, *shi = buf_hi + sb;
            for (int i = 7; i >= 2; i--) {
                uint32_t half = 1u << i, stride = half << 1;
                for (uint32_t blk = 0; blk < 256; blk += stride) {
                    gfni_tw_t tw = g_gfni_tw[i][(x_base | (sb + blk)) >> (i + 1)];
                    __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                    __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                    for (uint32_t j = 0; j < half; j++)
                        gfni_bfly_64x(&slo[blk + j], &shi[blk + j], &slo[blk + j + half], &shi[blk + j + half], vw0, vwc, vw1, vws);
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
        }
        /* Extract queried leaves from buf_lo/buf_hi! */
        for (int qi = 0; qi < nq; qi++) {
            fri_query_t *qr = &pf->queries[q_list[qi]];
            uint32_t loc = (qr->leaf_idx0 & 2047u) << 1;
            _mm512_storeu_si512(qr->leaf0[c][0] +  0, buf_lo[loc + 0]);
            _mm512_storeu_si512(qr->leaf0[c][0] + 64, buf_hi[loc + 0]);
            _mm512_storeu_si512(qr->leaf0[c][1] +  0, buf_lo[loc + 1]);
            _mm512_storeu_si512(qr->leaf0[c][1] + 64, buf_hi[loc + 1]);
        }
    }
}

static void prover_mem_init(prover_mem_t *pm, int ccd_id) {
    memset(pm, 0, sizeof(*pm));
    if (posix_memalign((void **)&pm->inputs, 64, N_HASHES * 64) != 0) abort();

    /* Shared ~18.5 MB 2MB-Hugepage CCD-L3-hot Arena with 192B cache-set stagger:
     *   Stage 1-3: X_bytes (5.04 MB) + Y_bytes (5.04 MB) + mat_b (5.00 MB) + X_mat_a/Y_mat_a (2.50 MB) = 17.58 MB!
     *              Stage 2 aliases polys_lo/hi (6.00 MB) onto dead mat_b+X_mat_a (7.50 MB) -> ZERO extra L3!
     *              X_mat_b/Y_mat_b (1.25 MB) aliases start of dead X_bytes at R7..R18!
     *   Stage 4 (reuses EXACT same hot L3 pages!): T_a/E_a/T_b/E_b = 18.00 MB!
     *   Total working set with polys (6 MB): <= 24.5 MB < 32 MB per-CCD L3 (24 MB cw_arena GONE!) */
    const size_t STAG = 192u;
    size_t sz_xy     = (size_t)N_ROUNDS * 64u * X_STRIDE;            /* 5,283,840 B (64B aligned) */
    size_t sz_mb     = (size_t)NT_PER_CCD * N_ROUNDS * 256u * 4u * 64u; /* 5,242,880 B */
    size_t sz_xy_out = (size_t)N_ROUNDS * N_HASHES * 16u;            /* 1,310,720 B */
    size_t s13_sz    = 2 * (sz_xy + STAG) + (sz_mb + STAG) + 2 * (sz_xy_out + STAG) + 4096u;
    size_t s4_sz     = (size_t)N_POLYS * (2 * ((size_t)N_OUTER * 16u + STAG) + 2 * ((size_t)(N_OUTER >> 1) * 16u + STAG)) + 4096u;
    size_t arena_sz  = (s13_sz > s4_sz) ? s13_sz : s4_sz;

    if (posix_memalign((void **)&pm->arena, 2u << 20, arena_sz) != 0) abort();
    madvise(pm->arena, arena_sz, MADV_HUGEPAGE);
    memset(pm->arena, 0, arena_sz);

    uint8_t *ap = pm->arena;
    pm->X_bytes = ap;                  ap += sz_xy + STAG;
    pm->Y_bytes = ap;                  ap += sz_xy + STAG;
    pm->mat_b   = (__m512i *)ap;       ap += sz_mb + STAG;
    pm->X_mat_a = (gf128_t *)ap;       ap += sz_xy_out + STAG;
    pm->Y_mat_a = (gf128_t *)ap;
    pm->X_mat_b = (gf128_t *)pm->arena;
    pm->Y_mat_b = (gf128_t *)(pm->arena + (sz_xy_out >> 1) + STAG);

    /* Alias 6 MB polys_lo/hi onto dead mat_b + X_mat_a region during Stage 2! */
    uint8_t *ps_ptr = (uint8_t *)pm->mat_b;
    for (int c = 0; c < N_CHUNKS; c++) {
        pm->polys_lo[c] = (__m512i *)(ps_ptr + (size_t)(2 * c + 0) * N_K * 64u);
        pm->polys_hi[c] = (__m512i *)(ps_ptr + (size_t)(2 * c + 1) * N_K * 64u);
    }

    uint8_t *s4_ptr = pm->arena;
    for (int m = 0; m < N_POLYS; m++) {
        pm->T_a[m] = (gf128_t *)s4_ptr; s4_ptr += (size_t)N_OUTER * 16u + STAG;
        pm->E_a[m] = (gf128_t *)s4_ptr; s4_ptr += (size_t)N_OUTER * 16u + STAG;
        pm->T_b[m] = (gf128_t *)s4_ptr; s4_ptr += (size_t)(N_OUTER >> 1) * 16u + STAG;
        pm->E_b[m] = (gf128_t *)s4_ptr; s4_ptr += (size_t)(N_OUTER >> 1) * 16u + STAG;
        if (posix_memalign((void **)&pm->polys[m], 2u << 20, N_BYTES_POLY) != 0) abort();
        madvise(pm->polys[m], N_BYTES_POLY, MADV_HUGEPAGE);
        memset(pm->polys[m], 0, N_BYTES_POLY);
        if (posix_memalign((void **)&pm->T_row_saved[m], 64, N_K * 16u) != 0) abort();
    }

    if (posix_memalign((void **)&pm->tree0,    64, (2 * N_LEAVES0) * 32u) != 0) abort();
    if (posix_memalign((void **)&pm->T_fri_a,  64, N_K * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->T_fri_b,  64, (N_K >> 1) * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->E_fri_a,  64, N_K * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->E_fri_b,  64, (N_K >> 1) * 16u) != 0) abort();
    for (int i = 0; i <= 13; i++) {
        size_t cnt = (size_t)N_RS >> i; if (cnt < 4) cnt = 4;
        if (posix_memalign((void **)&pm->F_buf[i], 64, cnt * 16u) != 0) abort();
    }
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++)
        if (posix_memalign((void **)&pm->fri_trees[r], 64, (2 * FRI_N_LEAVES[r]) * 32u) != 0) abort();
    if (posix_memalign((void **)&pm->W_state,    64, 12 * 512 * 16u) != 0) abort();
    for (int d = 0; d <= LOG_HASHES; d++) {
        size_t cnt = (size_t)N_HASHES >> d; if (cnt < 4) cnt = 4;
        if (posix_memalign((void **)&pm->eq_hash_lvl[d], 64, cnt * 16u) != 0) abort();
    }
    if (posix_memalign((void **)&pm->eq_hash_psi,  64, (N_HASHES >> 2) * sizeof(__m512i)) != 0) abort();
    if (posix_memalign((void **)&pm->q_vpshufb_lo, 64, 16 * 4 * sizeof(__m512i)) != 0) abort();
    if (posix_memalign((void **)&pm->q_vpshufb_hi, 64, 16 * 4 * sizeof(__m512i)) != 0) abort();

    /* Deterministic distinct random 64-byte messages M(h) per CCD */
    uint64_t st = 0x243f6a8885a308d3ULL ^ ((uint64_t)(ccd_id + 1) * 0x9e3779b97f4a7c15ULL);
    uint64_t *in64 = (uint64_t *)pm->inputs;
    for (size_t i = 0; i < (N_HASHES * 64) / 8; i++) {
        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
        in64[i] = st * 0x2545F4914F6CDD1DULL;
    }
}

static void run_grostl_stark_prove(
    ccd_pool_t *pool, prover_mem_t *pm, int n_queries, int tamper_mode,
    grostl_stark_proof_t *pf, stark_times_t *tm
) {
    int nt = pool->n_threads;
    double t_start = now_sec();

    /* ==================== STAGE 1: GFNI GRØSTL-P512 WITNESS GEN ==================== */
    wit_ctx_t wctx = { pm->inputs, pm->X_bytes, pm->Y_bytes, { pm->polys[0], pm->polys[1], pm->polys[2] } };
    pool_run(pool, stage1_witness_worker, &wctx);

    /* Optional witness-level adversarial tamper injection! */
    if (tamper_mode == 1) {
        /* Corrupt 1 bit in Round 4 S-box inverse Y^(4) (hash 1337, cell 29) -> caught by Zerocheck! */
        size_t y_off = ((size_t)4u * 64u + 29u) * X_STRIDE + 1337u;
        pm->Y_bytes[y_off] ^= 0x01;
        uint32_t v = ((1337u >> 7) << 11) | (1u << 9) | (29u << 3) | 0u; /* state 5 = poly 1, s = 1 */
        pm->polys[1][(size_t)v * 16 + ((1337u & 127u) >> 3)] ^= (uint8_t)(1u << (1337u & 7u));
    } else if (tamper_mode == 2) {
        /* Corrupt 1 bit in MMO output O (valid S-boxes, fake output!) -> caught by Linear Wiring! */
        uint32_t v = ((4242u >> 7) << 11) | (3u << 9) | (17u << 3) | 3u; /* state 11 = poly 2, s = 3 */
        pm->polys[2][(size_t)v * 16 + ((4242u & 127u) >> 3)] ^= (uint8_t)(1u << (4242u & 7u));
    }
    double t1 = now_sec();

    /* ==================== STAGE 2: ZERO-DRAM-WRITE RATE-1/4 FRI-BINIUS COMMIT ==================== */
    split_polys_ctx_t spctx;
    for (int m = 0; m < N_POLYS; m++) spctx.polys[m] = pm->polys[m];
    for (int c = 0; c < N_CHUNKS; c++) { spctx.polys_lo[c] = pm->polys_lo[c]; spctx.polys_hi[c] = pm->polys_hi[c]; }
    pool_run(pool, stage2_split_polys_worker, &spctx);

    commit_ctx_t cctx;
    for (int c = 0; c < N_CHUNKS; c++) { cctx.polys_lo[c] = pm->polys_lo[c]; cctx.polys_hi[c] = pm->polys_hi[c]; }
    cctx.tree0 = pm->tree0;
    pool_run(pool, commit_fused_worker, &cctx);
    for (uint32_t lvl = (uint32_t)(nt >> 1); lvl >= 1; lvl >>= 1)
        for (uint32_t i = 0; i < lvl; i++)
            b3_hash_parent_scalar(pm->tree0[2 * (lvl + i)], pm->tree0[2 * (lvl + i) + 1], pm->tree0[lvl + i]);
    memcpy(pf->commit_root, pm->tree0[1], 32);
    double t2 = now_sec();

    /* ==================== STAGE 3: 19-ROUND GRØSTL-P512 ZEROCHECK ==================== */
    fs_t fs; fs_init(&fs, "GROSTL-P512-BINIUS-STARK-V6");
    fs_absorb(&fs, pf->commit_root, 32);

    gf128_t r_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = fs_squeeze_gf128(&fs, 10u + (uint32_t)k);
    gf128_t gamma = fs_squeeze_gf128(&fs, 50);
    gf128_t gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = gf128_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam_A[r] = gp; gp = gf128_mul(gp, gamma); gam_B[r] = gp; gp = gf128_mul(gp, gamma); }

    /* 8-Core Parallel Precompute of eq_hash_lvl[0..2] + 4-way striped Psi(lvl0) + scalar [3..13]! */
    gf128_t **eq_hash_lvl = pm->eq_hash_lvl;
    {
        gf128_t eq_lo10[1024] __attribute__((aligned(64)));
        gf128_t eq_lo9[512]   __attribute__((aligned(64)));
        gf128_t eq_lo8[256]   __attribute__((aligned(64)));
        gf128_t eq_hi3[8]     __attribute__((aligned(64)));
        gf128_build_eq_table_lsb(r_zc + LOG_CELLS + 0, 10, eq_lo10);
        gf128_build_eq_table_lsb(r_zc + LOG_CELLS + 1,  9, eq_lo9);
        gf128_build_eq_table_lsb(r_zc + LOG_CELLS + 2,  8, eq_lo8);
        gf128_build_eq_table_lsb(r_zc + LOG_CELLS + 10, 3, eq_hi3);
        eq_hash_par_ctx_t epc = { eq_lo10, eq_hi3, eq_lo9, eq_lo8, eq_hash_lvl[0], eq_hash_lvl[1], eq_hash_lvl[2], pm->eq_hash_psi };
        pool_run(pool, eq_hash_par_worker, &epc);
        for (int d = 3; d <= LOG_HASHES; d++)
            gf128_build_eq_table_lsb(r_zc + LOG_CELLS + d, LOG_HASHES - d, eq_hash_lvl[d]);
    }

    gf128_t z_zc[LOG_ZC];
    /* R0: ZERO-BUCKET Psi-Basis VPSHUFB + VGF2P8MULB Kernel! */
    gf128_t eq_c0[32]; gf128_build_eq_table_lsb(r_zc + 1, 5, eq_c0);
    zc_r0_ctx_t r0c = { .X_bytes = pm->X_bytes, .Y_bytes = pm->Y_bytes, .eq_hash_psi = pm->eq_hash_psi,
                        .eq_cell_r0 = eq_c0, .gam_A = gam_A, .gam_B = gam_B };
    pool_run(pool, zc_r0_worker, &r0c);
    gf128_t q0 = gf128_zero(), q2 = gf128_zero(), q3 = gf128_zero();
    for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, r0c.p_q0[t]); q2 = gf128_add(q2, r0c.p_q2[t]); q3 = gf128_add(q3, r0c.p_q3[t]); }
    pf->zc_q0[0] = q0; pf->zc_q2[0] = q2; pf->zc_q3[0] = q3;
    { gf128_t msg[3] = {q0, q2, q3}; fs_absorb(&fs, msg, sizeof(msg)); z_zc[0] = fs_squeeze_gf128(&fs, 100); }
    double t_r0 = now_sec();

    /* R1: ZERO-BUCKET Psi-Basis Polynomial-in-z0 VPSHUFB + VGF2P8MULB Kernel! */
    {
        gf128_t eq_c1[16]; gf128_build_eq_table_lsb(r_zc + 2, 4, eq_c1);
        zc_r1_gf8_ctx_t r1c = { .X_bytes = pm->X_bytes, .Y_bytes = pm->Y_bytes, .eq_hash_psi = pm->eq_hash_psi,
                                .eq_cell_r1 = eq_c1, .gam_A = gam_A, .gam_B = gam_B, .z0 = z_zc[0] };
        pool_run(pool, zc_r1_gf8_worker, &r1c);
        q0 = gf128_zero(); q2 = gf128_zero(); q3 = gf128_zero();
        for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, r1c.p_q0[t]); q2 = gf128_add(q2, r1c.p_q2[t]); q3 = gf128_add(q3, r1c.p_q3[t]); }
        pf->zc_q0[1] = q0; pf->zc_q2[1] = q2; pf->zc_q3[1] = q3;
        gf128_t msg[3] = {q0, q2, q3}; fs_absorb(&fs, msg, sizeof(msg)); z_zc[1] = fs_squeeze_gf128(&fs, 101);
    }
    double t_r1 = now_sec();

    /* R2: ZERO-BUCKET L1D-Tiled Psi-Basis Pure GF(2^8) VGF2P8MULB Kernel (ZERO vpclmulqdq!) */
    {
        gf128_t eq_c2[8]; gf128_build_eq_table_lsb(r_zc + 3, 3, eq_c2);
        zc_r2_gf8_ctx_t r2c = { .X_bytes = pm->X_bytes, .Y_bytes = pm->Y_bytes, .eq_hash_psi = pm->eq_hash_psi,
                                .eq_cell_r2 = eq_c2, .gam_A = gam_A, .gam_B = gam_B };
        gf128_build_eq_table_lsb(z_zc, 2, r2c.eq_fold);
        pool_run(pool, zc_r2_gf8_worker, &r2c);
        q0 = gf128_zero(); q2 = gf128_zero(); q3 = gf128_zero();
        for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, r2c.p_q0[t]); q2 = gf128_add(q2, r2c.p_q2[t]); q3 = gf128_add(q3, r2c.p_q3[t]); }
        pf->zc_q0[2] = q0; pf->zc_q2[2] = q2; pf->zc_q3[2] = q3;
        gf128_t msg[3] = {q0, q2, q3}; fs_absorb(&fs, msg, sizeof(msg)); z_zc[2] = fs_squeeze_gf128(&fs, 102);
    }
    double t_r2 = now_sec();

    /* R3, R4 (NO WRITE!), R5 (5 MB private-L2-hot mat_b!): k-Outer 64-Hash VPSHUFB + 46-clmul Eval! */
    double t_r3 = 0.0, t_r4 = 0.0;
    for (int rk = 3; rk <= 5; rk++) {
        gf128_t eq_fold[32], eq_rem[16];
        gf128_build_eq_table_lsb(z_zc, rk, eq_fold);
        if (rk < 5) gf128_build_eq_table_lsb(r_zc + rk + 1, 5 - rk, eq_rem);
        else        eq_rem[0] = gf128_one();
        zc_stream_ctx_t sc __attribute__((aligned(64))) = {
            .X_bytes = pm->X_bytes, .Y_bytes = pm->Y_bytes, .eq_hash = eq_hash_lvl[0],
            .eq_cell = eq_rem, .gam_A = gam_A, .gam_B = gam_B, .round_k = rk,
            .mat_b = (rk == 5) ? pm->mat_b : NULL
        };
        build_vpshufb_eq_lut(eq_fold, 1 << rk, sc.lut_lo, sc.lut_hi);
        pool_run(pool, zc_stream_worker, &sc);
        q0 = gf128_zero(); q2 = gf128_zero(); q3 = gf128_zero();
        for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, sc.p_q0[t]); q2 = gf128_add(q2, sc.p_q2[t]); q3 = gf128_add(q3, sc.p_q3[t]); }
        pf->zc_q0[rk] = q0; pf->zc_q2[rk] = q2; pf->zc_q3[rk] = q3;
        gf128_t msg[3] = {q0, q2, q3}; fs_absorb(&fs, msg, sizeof(msg)); z_zc[rk] = fs_squeeze_gf128(&fs, 100u + (uint32_t)rk);
        if (rk == 3) t_r3 = now_sec();
        if (rk == 4) t_r4 = now_sec();
    }
    double t_r5 = now_sec();

    /* R6 (mat_b -> X_mat_a, Y_mat_a = 2.5 MB total), R7..R18 (parallel >= 128, AVX-512 1T >= 8, scalar 4..2!) */
    gf128_t *Xc = pm->X_mat_a, *Yc = pm->Y_mat_a, *Xn = pm->X_mat_b, *Yn = pm->Y_mat_b;
    {
        zc_mat_ctx_t mc = { .X_in = (const gf128_t *)pm->mat_b, .Y_in = NULL, .X_out = Xc, .Y_out = Yc,
                            .eq_hash = eq_hash_lvl[1], .gam_A = gam_A, .gam_B = gam_B,
                            .z_prev = z_zc[5], .n_out = N_HASHES, .is_r6 = 1 };
        pool_run(pool, zc_mat_worker, &mc);
        q0 = gf128_zero(); q2 = gf128_zero(); q3 = gf128_zero();
        for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, mc.p_q0[t]); q2 = gf128_add(q2, mc.p_q2[t]); q3 = gf128_add(q3, mc.p_q3[t]); }
        pf->zc_q0[6] = q0; pf->zc_q2[6] = q2; pf->zc_q3[6] = q3;
        gf128_t msg[3] = {q0, q2, q3}; fs_absorb(&fs, msg, sizeof(msg)); z_zc[6] = fs_squeeze_gf128(&fs, 106);
    }
    uint32_t cur_h = N_HASHES;
    for (int rk = 7; rk < LOG_ZC; rk++) {
        cur_h >>= 1;
        int d = rk - LOG_CELLS + 1; /* suffix eq_hash_lvl[d] has size cur_h/2 */
        q0 = gf128_zero(); q2 = gf128_zero(); q3 = gf128_zero();
        if (cur_h >= 128) {
            zc_mat_ctx_t mc = { .X_in = Xc, .Y_in = Yc, .X_out = Xn, .Y_out = Yn, .eq_hash = eq_hash_lvl[d],
                                .gam_A = gam_A, .gam_B = gam_B, .z_prev = z_zc[rk - 1], .n_out = cur_h, .is_r6 = 0 };
            pool_run(pool, zc_mat_worker, &mc);
            for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, mc.p_q0[t]); q2 = gf128_add(q2, mc.p_q2[t]); q3 = gf128_add(q3, mc.p_q3[t]); }
        } else if (cur_h >= 8) {
            zc_mat_ctx_t mc = { .X_in = Xc, .Y_in = Yc, .X_out = Xn, .Y_out = Yn, .eq_hash = eq_hash_lvl[d],
                                .gam_A = gam_A, .gam_B = gam_B, .z_prev = z_zc[rk - 1], .n_out = cur_h, .is_r6 = 0 };
            zc_mat_worker(0, 1, &mc, NULL);
            q0 = mc.p_q0[0]; q2 = mc.p_q2[0]; q3 = mc.p_q3[0];
        } else {
            gf128_t zp = z_zc[rk - 1];
            for (int r = 0; r < N_ROUNDS; r++) {
                const gf128_t *xi = Xc + (size_t)r * (2 * cur_h), *yi = Yc + (size_t)r * (2 * cur_h);
                gf128_t *xo = Xn + (size_t)r * cur_h, *yo = Yn + (size_t)r * cur_h;
                for (uint32_t j = 0; j < cur_h; j++) {
                    xo[j] = gf128_add(xi[2 * j], gf128_mul(zp, gf128_add(xi[2 * j], xi[2 * j + 1])));
                    yo[j] = gf128_add(yi[2 * j], gf128_mul(zp, gf128_add(yi[2 * j], yi[2 * j + 1])));
                }
                for (uint32_t p = 0; p < cur_h / 2; p++) {
                    gf128_t x0 = xo[2 * p], x1 = xo[2 * p + 1], y0 = yo[2 * p], y1 = yo[2 * p + 1];
                    gf128_t dx = gf128_add(x0, x1), dy = gf128_add(y0, y1);
                    gf128_t x2 = gf128_add(x0, gf128_mul(g_w2_ext, dx)), y2 = gf128_add(y0, gf128_mul(g_w2_ext, dy));
                    gf128_t x3 = gf128_add(x2, dx), y3 = gf128_add(y2, dy);
                    gf128_t eh = eq_hash_lvl[d][p];
                    gf128_t wA = gf128_mul(gam_A[r], eh), wB = gf128_mul(gam_B[r], eh);
                    q0 = gf128_add(q0, gf128_add(gf128_mul(wA, gf128_add(gf128_mul(gf128_sq(x0), y0), x0)),
                                                 gf128_mul(wB, gf128_add(gf128_mul(x0, gf128_sq(y0)), y0))));
                    q2 = gf128_add(q2, gf128_add(gf128_mul(wA, gf128_add(gf128_mul(gf128_sq(x2), y2), x2)),
                                                 gf128_mul(wB, gf128_add(gf128_mul(x2, gf128_sq(y2)), y2))));
                    q3 = gf128_add(q3, gf128_add(gf128_mul(wA, gf128_add(gf128_mul(gf128_sq(x3), y3), x3)),
                                                 gf128_mul(wB, gf128_add(gf128_mul(x3, gf128_sq(y3)), y3))));
                }
            }
        }
        pf->zc_q0[rk] = q0; pf->zc_q2[rk] = q2; pf->zc_q3[rk] = q3;
        gf128_t msg[3] = {q0, q2, q3}; fs_absorb(&fs, msg, sizeof(msg)); z_zc[rk] = fs_squeeze_gf128(&fs, 100u + (uint32_t)rk);
        gf128_t *tmp = Xc; Xc = Xn; Xn = tmp; tmp = Yc; Yc = Yn; Yn = tmp;
    }
    /* Final fold (2 -> 1) yields exact X_claim[0..9], Y_claim[0..9]! */
    for (int r = 0; r < N_ROUNDS; r++) {
        const gf128_t *xi = Xc + (size_t)r * 2, *yi = Yc + (size_t)r * 2;
        pf->X_claim[r] = gf128_add(xi[0], gf128_mul(z_zc[LOG_ZC - 1], gf128_add(xi[0], xi[1])));
        pf->Y_claim[r] = gf128_add(yi[0], gf128_mul(z_zc[LOG_ZC - 1], gf128_add(yi[0], yi[1])));
    }
    fs_absorb(&fs, pf->X_claim, sizeof(pf->X_claim));
    fs_absorb(&fs, pf->Y_claim, sizeof(pf->Y_claim));
    double t_zc_end = now_sec();

    /* ==================== STAGE 4: LINEAR WIRING + FRI-BINIUS OPENING ==================== */
    const gf128_t *z_cell = z_zc;
    const gf128_t *z_hi   = z_zc + LOG_CELLS + 7;
    gf128_t eta = fs_squeeze_gf128(&fs, 200);
    gf128_t a_st[12], d_st[12], eta_pow[21];
    compute_wiring_coeffs(eta, a_st, d_st, eta_pow);

    gf128_t eq_c[64], W_mix[64], eq_hi[64];
    gf128_build_eq_table_lsb(z_cell, LOG_CELLS, eq_c);
    compute_grostl_wmix(eq_c, W_mix);
    gf128_build_eq_table_lsb(z_hi, 6, eq_hi);

    /* Build W_state[12][64][8] (6,144 elems = 96 KB, ~15 us!) */
    for (int st = 0; st < 12; st++) {
        gf128_t ast = a_st[st], dst = d_st[st];
        for (int c = 0; c < 64; c++) {
            gf128_t wc1 = gf128_mul(ast, eq_c[c]);
            gf128_t wc2 = gf128_mul(dst, W_mix[c]);
            gf128_t *out = pm->W_state + ((size_t)st * 64 + c) * 8;
            __m512i v1 = gf128_bcast_x4(wc1), v2 = gf128_bcast_x4(wc2);
            _mm512_store_si512(&out[0], _mm512_xor_si512(gf128_mul_x4(v1, _mm512_loadu_si512(&IOTA16_BASIS[0])),
                                                         gf128_mul_x4(v2, _mm512_loadu_si512(&g_omega_tilde[0]))));
            _mm512_store_si512(&out[4], _mm512_xor_si512(gf128_mul_x4(v1, _mm512_loadu_si512(&IOTA16_BASIS[4])),
                                                         gf128_mul_x4(v2, _mm512_loadu_si512(&g_omega_tilde[4]))));
        }
    }

    /* O1: Ring-Switching s_partial[0..127] (0-clmul inner loop!) */
    o1_grostl_ctx_t o1c = { .polys = { pm->polys[0], pm->polys[1], pm->polys[2] }, .W_state = pm->W_state, .eq_hi = eq_hi };
    pool_run(pool, o1_grostl_worker, &o1c);
    memset(pf->s_partial, 0, sizeof(pf->s_partial));
    for (int t = 0; t < nt; t++)
        for (int u = 0; u < 128; u++)
            pf->s_partial[u] = gf128_add(pf->s_partial[u], o1c.partial_s[t][u]);
    fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));
    gf128_t alpha = fs_squeeze_gf128(&fs, 201);

    gf128_t c_frob[128]; c_frob[0] = gf128_one();
    for (int k = 1; k < 128; k++) c_frob[k] = gf128_mul(c_frob[k - 1], alpha);
    qbuild_ctx_t qbc = { c_frob, pm->q_vpshufb_lo, pm->q_vpshufb_hi };
    pool_run(pool, stage_qbuild_worker, &qbc);
    double t_o1 = now_sec();

    /* O2: Build T_m[2^17], E_m[2^17] (12 MB total = 100% L3-hot!) via 8 KB VPSHUFB + Fused SC R0 */
    o2_3poly_ctx_t o2c = {
        .polys = { pm->polys[0], pm->polys[1], pm->polys[2] }, .W_state = pm->W_state, .eq_hi = eq_hi,
        .q_vpshufb_lo = pm->q_vpshufb_lo, .q_vpshufb_hi = pm->q_vpshufb_hi,
        .T_buf = { pm->T_a[0], pm->T_a[1], pm->T_a[2] }, .E_buf = { pm->E_a[0], pm->E_a[1], pm->E_a[2] }
    };
    pool_run(pool, o2_3poly_worker, &o2c);
    gf128_t s0 = gf128_zero(), s1 = gf128_zero(), s2 = gf128_zero();
    for (int t = 0; t < nt; t++) { s0 = gf128_add(s0, o2c.p_s0[t]); s1 = gf128_add(s1, o2c.p_s1[t]); s2 = gf128_add(s2, o2c.p_s2[t]); }
    pf->wsc_s0[0] = s0; pf->wsc_s1[0] = s1; pf->wsc_s2[0] = s2;
    gf128_t z_open[LOG_OUTER];
    { gf128_t msg[3] = {s0, s1, s2}; fs_absorb(&fs, msg, sizeof(msg)); z_open[0] = fs_squeeze_gf128(&fs, 300); }
    double t_o2 = now_sec();

    /* O3: Wiring Sumcheck Rounds 1..16 (zero-copy direct write to T_row_saved at r == 4!) */
    gf128_t *Tc[3] = { pm->T_a[0], pm->T_a[1], pm->T_a[2] }, *Tn[3] = { pm->T_b[0], pm->T_b[1], pm->T_b[2] };
    gf128_t *Ec[3] = { pm->E_a[0], pm->E_a[1], pm->E_a[2] }, *En[3] = { pm->E_b[0], pm->E_b[1], pm->E_b[2] };
    uint32_t cur_n = N_OUTER;
    for (int r = 1; r < LOG_OUTER; r++) {
        cur_n >>= 1;
        gf128_t *T_dst[3] = {
            (r == LOG_INTERLEAVE) ? pm->T_row_saved[0] : Tn[0],
            (r == LOG_INTERLEAVE) ? pm->T_row_saved[1] : Tn[1],
            (r == LOG_INTERLEAVE) ? pm->T_row_saved[2] : Tn[2]
        };
        s0 = gf128_zero(); s1 = gf128_zero(); s2 = gf128_zero();
        if (cur_n >= 256) {
            sc_multi_ctx_t mc = {
                .T_in = { Tc[0], Tc[1], Tc[2] }, .E_in = { Ec[0], Ec[1], Ec[2] },
                .T_out = { T_dst[0], T_dst[1], T_dst[2] }, .E_out = { En[0], En[1], En[2] },
                .n_polys = N_POLYS, .n_out = cur_n, .ch = z_open[r - 1], .do_eval = 1, .rev_m = (r & 1)
            };
            pool_run(pool, sc_multi_worker, &mc);
            for (int t = 0; t < nt; t++) { s0 = gf128_add(s0, mc.p_s0[t]); s1 = gf128_add(s1, mc.p_s1[t]); s2 = gf128_add(s2, mc.p_s2[t]); }
        } else if (cur_n >= 8) {
            sc_multi_ctx_t mc = {
                .T_in = { Tc[0], Tc[1], Tc[2] }, .E_in = { Ec[0], Ec[1], Ec[2] },
                .T_out = { T_dst[0], T_dst[1], T_dst[2] }, .E_out = { En[0], En[1], En[2] },
                .n_polys = N_POLYS, .n_out = cur_n, .ch = z_open[r - 1], .do_eval = 1, .rev_m = 0
            };
            sc_multi_worker(0, 1, &mc, NULL);
            s0 = mc.p_s0[0]; s1 = mc.p_s1[0]; s2 = mc.p_s2[0];
        } else {
            gf128_t zp = z_open[r - 1];
            for (int m = 0; m < N_POLYS; m++) {
                for (uint32_t j = 0; j < cur_n; j++) {
                    T_dst[m][j] = gf128_add(Tc[m][2 * j], gf128_mul(zp, gf128_add(Tc[m][2 * j], Tc[m][2 * j + 1])));
                    En[m][j]    = gf128_add(Ec[m][2 * j], gf128_mul(zp, gf128_add(Ec[m][2 * j], Ec[m][2 * j + 1])));
                }
                for (uint32_t p = 0; p < cur_n / 2; p++) {
                    gf128_t te = T_dst[m][2 * p], to = T_dst[m][2 * p + 1], ee = En[m][2 * p], eo = En[m][2 * p + 1];
                    s0 = gf128_add(s0, gf128_mul(te, ee));
                    s1 = gf128_add(s1, gf128_mul(to, eo));
                    s2 = gf128_add(s2, gf128_mul(gf128_add(te, to), gf128_add(ee, eo)));
                }
            }
        }
        pf->wsc_s0[r] = s0; pf->wsc_s1[r] = s1; pf->wsc_s2[r] = s2;
        gf128_t msg[3] = {s0, s1, s2}; fs_absorb(&fs, msg, sizeof(msg)); z_open[r] = fs_squeeze_gf128(&fs, 300u + (uint32_t)r);
        for (int m = 0; m < N_POLYS; m++) {
            if (r == LOG_INTERLEAVE) {
                Tc[m] = pm->T_row_saved[m]; Tn[m] = pm->T_a[m];
            } else if (r == LOG_INTERLEAVE + 1) {
                Tc[m] = pm->T_a[m]; Tn[m] = pm->T_b[m];
            } else {
                gf128_t *tmp = Tc[m]; Tc[m] = Tn[m]; Tn[m] = tmp;
            }
            gf128_t *etmp = Ec[m]; Ec[m] = En[m]; En[m] = etmp;
        }
    }
    for (int m = 0; m < N_POLYS; m++)
        pf->t_claim[m] = gf128_add(Tc[m][0], gf128_mul(z_open[LOG_OUTER - 1], gf128_add(Tc[m][0], Tc[m][1])));
    double t_wsc = now_sec();

    /* O4: 8-Core Fused Fresh-lambda Batch + eq_table + FRI SC R0 + F^(0) NTT + 13-Round FRI! */
    fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    gf128_t lam = fs_squeeze_gf128(&fs, 400), lam2 = gf128_mul(lam, lam);
    {
        gf128_t eq_lo10[1024] __attribute__((aligned(64)));
        gf128_t eq_hi3[8]     __attribute__((aligned(64)));
        gf128_build_eq_table_lsb(z_open + LOG_INTERLEAVE,      10, eq_lo10);
        gf128_build_eq_table_lsb(z_open + LOG_INTERLEAVE + 10,  3, eq_hi3);
        fri_init_ctx_t fic = {
            .T_row = { pm->T_row_saved[0], pm->T_row_saved[1], pm->T_row_saved[2] },
            .eq_lo10 = eq_lo10, .eq_hi3 = eq_hi3, .lam1 = lam, .lam2 = lam2,
            .T_fri = pm->T_fri_a, .E_fri = pm->E_fri_a
        };
        pool_run(pool, fri_init_worker, &fic);
        s0 = gf128_zero(); s1 = gf128_zero(); s2 = gf128_zero();
        for (int t = 0; t < nt; t++) { s0 = gf128_add(s0, fic.p_s0[t]); s1 = gf128_add(s1, fic.p_s1[t]); s2 = gf128_add(s2, fic.p_s2[t]); }
        pf->fsc_s0[0] = s0; pf->fsc_s1[0] = s1; pf->fsc_s2[0] = s2;
    }

    f0_ntt_ctx_t f0c = { pm->T_fri_a, pm->F_buf[0] };
    pool_run(pool, stage_f0_ntt_worker, &f0c);

    gf128_t *Tfc = pm->T_fri_a, *Tfn = pm->T_fri_b, *Efc = pm->E_fri_a, *Efn = pm->E_fri_b;
    uint32_t fcur = N_K;
    int fri_root_idx = 0;
    for (int i = 0; i < LOG_K; i++) {
        s0 = pf->fsc_s0[i]; s1 = pf->fsc_s1[i]; s2 = pf->fsc_s2[i];
        gf128_t msg[3] = {s0, s1, s2}; fs_absorb(&fs, msg, sizeof(msg));
        gf128_t zi = fs_squeeze_gf128(&fs, 500u + (uint32_t)i);

        /* Fold RS codeword F^(i) -> F^(i+1) */
        uint32_t f_nout = N_RS >> (i + 1);
        if (f_nout >= 1024) {
            fri_fold_ctx_t ffc = { pm->F_buf[i], pm->F_buf[i + 1], f_nout, i, zi };
            pool_run(pool, stage_fri_fold_worker, &ffc);
        } else if (f_nout >= 4) {
            fri_fold_ctx_t ffc = { pm->F_buf[i], pm->F_buf[i + 1], f_nout, i, zi };
            stage_fri_fold_worker(0, 1, &ffc, NULL);
        } else {
            for (uint32_t m = 0; m < f_nout; m++)
                pm->F_buf[i + 1][m] = fri_fold_pair_scalar(pm->F_buf[i][2 * m], pm->F_buf[i][2 * m + 1], i, m, zi);
        }
        if ((i % 2 == 0) && fri_root_idx < FRI_COMMIT_ROUNDS) {
            fri_merkle_commit(pool, pm->F_buf[i + 1], f_nout, pm->fri_trees[fri_root_idx]);
            memcpy(pf->fri_roots[fri_root_idx], pm->fri_trees[fri_root_idx][1], 32);
            fs_absorb(&fs, pf->fri_roots[fri_root_idx], 32);
            fri_root_idx++;
        }

        /* Fold & eval FRI sumcheck for next round i+1 */
        if (i + 1 < LOG_K) {
            fcur >>= 1;
            gf128_t ns0 = gf128_zero(), ns1 = gf128_zero(), ns2 = gf128_zero();
            if (fcur >= 512) {
                sc_multi_ctx_t mc = { .T_in = { Tfc }, .E_in = { Efc }, .T_out = { Tfn }, .E_out = { Efn },
                                      .n_polys = 1, .n_out = fcur, .ch = zi, .do_eval = 1, .rev_m = 0 };
                pool_run(pool, sc_multi_worker, &mc);
                for (int t = 0; t < nt; t++) { ns0 = gf128_add(ns0, mc.p_s0[t]); ns1 = gf128_add(ns1, mc.p_s1[t]); ns2 = gf128_add(ns2, mc.p_s2[t]); }
            } else if (fcur >= 8) {
                sc_multi_ctx_t mc = { .T_in = { Tfc }, .E_in = { Efc }, .T_out = { Tfn }, .E_out = { Efn },
                                      .n_polys = 1, .n_out = fcur, .ch = zi, .do_eval = 1, .rev_m = 0 };
                sc_multi_worker(0, 1, &mc, NULL);
                ns0 = mc.p_s0[0]; ns1 = mc.p_s1[0]; ns2 = mc.p_s2[0];
            } else {
                for (uint32_t j = 0; j < fcur; j++) {
                    Tfn[j] = gf128_add(Tfc[2 * j], gf128_mul(zi, gf128_add(Tfc[2 * j], Tfc[2 * j + 1])));
                    Efn[j] = gf128_add(Efc[2 * j], gf128_mul(zi, gf128_add(Efc[2 * j], Efc[2 * j + 1])));
                }
                for (uint32_t p = 0; p < fcur / 2; p++) {
                    gf128_t te = Tfn[2 * p], to = Tfn[2 * p + 1], ee = Efn[2 * p], eo = Efn[2 * p + 1];
                    ns0 = gf128_add(ns0, gf128_mul(te, ee));
                    ns1 = gf128_add(ns1, gf128_mul(to, eo));
                    ns2 = gf128_add(ns2, gf128_mul(gf128_add(te, to), gf128_add(ee, eo)));
                }
            }
            pf->fsc_s0[i + 1] = ns0; pf->fsc_s1[i + 1] = ns1; pf->fsc_s2[i + 1] = ns2;
            gf128_t *tmp = Tfc; Tfc = Tfn; Tfn = tmp; tmp = Efc; Efc = Efn; Efn = tmp;
        }
    }
    memcpy(pf->F9, pm->F_buf[9], sizeof(pf->F9));
    fs_absorb(&fs, pf->F9, sizeof(pf->F9));
    double t_fri = now_sec();

    /* O5: Gather Q Queries (Merkle paths + 8-Core On-Demand Additive-NTT Leaf Eval!) */
    pf->n_queries = n_queries;
    for (int q = 0; q < n_queries; q++) {
        uint32_t idx = fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        fri_query_t *qr = &pf->queries[q]; qr->leaf_idx0 = idx;
        uint32_t node = N_LEAVES0 + idx;
        for (int d = 0; d < 14; d++) { memcpy(qr->path0[d], pm->tree0[node ^ 1u], 32); node >>= 1; }
        uint32_t cur_idx = idx;
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = cur_idx >> 2;
            memcpy(qr->fri_leaf[r], pm->F_buf[2 * r + 1] + 4 * grp, 64);
            uint32_t fnode = FRI_N_LEAVES[r] + grp;
            for (int d = 0; d < FRI_DEPTH[r]; d++) { memcpy(qr->fri_path[r][d], pm->fri_trees[r][fnode ^ 1u], 32); fnode >>= 1; }
            cur_idx = grp;
        }
    }
    {
        split_polys_ctx_t spctx;
        for (int m = 0; m < N_POLYS; m++) spctx.polys[m] = pm->polys[m];
        for (int c = 0; c < N_CHUNKS; c++) { spctx.polys_lo[c] = pm->polys_lo[c]; spctx.polys_hi[c] = pm->polys_hi[c]; }
        pool_run(pool, stage2_split_polys_worker, &spctx);

        query_eval_ctx_t qectx;
        for (int c = 0; c < N_CHUNKS; c++) { qectx.polys_lo[c] = pm->polys_lo[c]; qectx.polys_hi[c] = pm->polys_hi[c]; }
        qectx.pf = pf;
        pool_run(pool, stage4_query_eval_worker, &qectx);
    }
    double t_end = now_sec();

    if (tm) {
        tm->t_wit     = (t1 - t_start) * 1e3;
        tm->t_commit  = (t2 - t1) * 1e3;
        tm->t_zc_r0   = (t_r0 - t2) * 1e3;
        tm->t_zc_r1   = (t_r1 - t_r0) * 1e3;
        tm->t_zc_r2   = (t_r2 - t_r1) * 1e3;
        tm->t_zc_r3   = (t_r3 - t_r2) * 1e3;
        tm->t_zc_r4   = (t_r4 - t_r3) * 1e3;
        tm->t_zc_r5   = (t_r5 - t_r4) * 1e3;
        tm->t_zc_r618 = (t_zc_end - t_r5) * 1e3;
        tm->t_o1      = (t_o1 - t_zc_end) * 1e3;
        tm->t_o2      = (t_o2 - t_o1) * 1e3;
        tm->t_wsc     = (t_wsc - t_o2) * 1e3;
        tm->t_fri     = (t_fri - t_wsc) * 1e3;
        tm->t_q       = (t_end - t_fri) * 1e3;
        tm->t_total   = (t_end - t_start) * 1e3;
    }
}

/* ============================================================================
 * DUAL-CCD CONCURRENT DRIVER (2 x 8-Core CCDs = 2 x 8,192 = 16,384 Hashes!)
 * ============================================================================ */
typedef struct {
    int                   ccd_id;
    int                   n_queries;
    int                   tamper_mode;
    ccd_pool_t            pool;
    prover_mem_t          pm;
    grostl_stark_proof_t *pf;
    stark_times_t         cur_tm;
    atomic_int            ready;
    atomic_int            cmd_gen;
    atomic_int            done_gen;
    atomic_int            stop;
} ccd_driver_t;

static void *ccd_driver_loop(void *arg) {
    ccd_driver_t *d = (ccd_driver_t *)arg;
    set_ccd_soft_affinity(d->ccd_id);
    prover_mem_init(&d->pm, d->ccd_id);
    pool_init(&d->pool, d->ccd_id, NT_PER_CCD);
    atomic_store_explicit(&d->ready, 1, memory_order_release);

    int my_gen = 0;
    for (;;) {
        int g;
        while ((g = atomic_load_explicit(&d->cmd_gen, memory_order_acquire)) == my_gen) {
            if (atomic_load_explicit(&d->stop, memory_order_relaxed)) {
                pool_shutdown(&d->pool);
                return NULL;
            }
            _mm_pause();
        }
        my_gen = g;
        if (atomic_load_explicit(&d->stop, memory_order_relaxed)) {
            pool_shutdown(&d->pool);
            return NULL;
        }
        run_grostl_stark_prove(&d->pool, &d->pm, d->n_queries, d->tamper_mode, d->pf, &d->cur_tm);
        atomic_store_explicit(&d->done_gen, my_gen, memory_order_release);
    }
}

int main(int argc, char **argv) {
    int n_queries = 100, n_iters = 20;
    if (argc > 1) n_queries = atoi(argv[1]);
    if (argc > 2) n_iters   = atoi(argv[2]);
    if (n_queries > MAX_QUERIES) n_queries = MAX_QUERIES;

    printf("================================================================================\n");
    printf("  DUAL-CCD L3-RESIDENT GRØSTL-P512 BINIUS STARK v6 (Psi-Basis GFNI + AVX-512)\n");
    printf("  Batch: 2 CCDs x 8,192 = 16,384 Grøstl-P512 MMO hashes (10,485,760 S-boxes!)\n");
    printf("  PCS: Rate-1/4 FRI-Binius (24 MB RS/CCD, %d queries -> %s)\n",
           n_queries, (n_queries >= 100) ? "100b proven Johnson PQ" : "128b conj PQ");
    printf("================================================================================\n\n");

    if (!verify_nist_grostl256_vector()) {
        fprintf(stderr, "[FATAL] NIST SHA-3 Grøstl-256 test vector mismatch!\n"); return 1;
    }
    printf("[CHECK 0] Official NIST SHA-3 Grøstl-256(\"\") vector (GFNI): PASS (bit-for-bit!)\n");

    init_algebra_tables();

    ccd_driver_t drv[N_CCDS];
    pthread_t drv_thr[N_CCDS];
    grostl_stark_proof_t *pfs[N_CCDS];
    for (int c = 0; c < N_CCDS; c++) {
        memset(&drv[c], 0, sizeof(drv[c]));
        drv[c].ccd_id = c;
        drv[c].n_queries = n_queries;
        pfs[c] = (grostl_stark_proof_t *)calloc(1, sizeof(grostl_stark_proof_t));
        drv[c].pf = pfs[c];
        pthread_create(&drv_thr[c], NULL, ccd_driver_loop, &drv[c]);
    }
    for (int c = 0; c < N_CCDS; c++)
        while (!atomic_load_explicit(&drv[c].ready, memory_order_acquire)) _mm_pause();

    double best_wall = 1e9;
    stark_times_t best_ccd[N_CCDS];
    memset(best_ccd, 0, sizeof(best_ccd));
    int cmd_seq = 0;

    for (int iter = 0; iter < n_iters; iter++) {
        cmd_seq++;
        double tw0 = now_sec();
        for (int c = 0; c < N_CCDS; c++) {
            drv[c].tamper_mode = 0;
            atomic_store_explicit(&drv[c].cmd_gen, cmd_seq, memory_order_release);
        }
        for (int c = 0; c < N_CCDS; c++)
            while (atomic_load_explicit(&drv[c].done_gen, memory_order_acquire) < cmd_seq) _mm_pause();
        double wall_ms = (now_sec() - tw0) * 1e3;
        if (wall_ms < best_wall) {
            best_wall = wall_ms;
            for (int c = 0; c < N_CCDS; c++) best_ccd[c] = drv[c].cur_tm;
        }
    }

    /* ==================== FULL INDEPENDENT VERIFIER (BOTH CCDs!) + 7 TAMPER TESTS ==================== */
    int err0 = 0, err1 = 0;
    double tv0 = now_sec();
    int ok0 = grostl_stark_verify(pfs[0], &err0);
    double tv1 = now_sec();
    int ok1 = grostl_stark_verify(pfs[1], &err1);
    double tv2 = now_sec();
    printf("[CHECK 1] Independent Single-Core Verify CCD0 & CCD1 (%dq): %s (err=%d,%d | %.3f, %.3f ms)\n",
           n_queries, (ok0 && ok1) ? "PASS" : "FAIL", err0, err1, (tv1 - tv0) * 1e3, (tv2 - tv1) * 1e3);
    if (!ok0 || !ok1) { fprintf(stderr, "END-TO-END STARK VERIFICATION FAILED (err=%d,%d)!\n", err0, err1); return 1; }

    /* Witness-level Tamper 1 & 2 on CCD0 */
    grostl_stark_proof_t *pf_bad = (grostl_stark_proof_t *)calloc(1, sizeof(grostl_stark_proof_t));
    grostl_stark_proof_t *saved_pf0 = drv[0].pf;
    drv[0].pf = pf_bad;
    drv[0].tamper_mode = 1; cmd_seq++;
    atomic_store_explicit(&drv[0].cmd_gen, cmd_seq, memory_order_release);
    while (atomic_load_explicit(&drv[0].done_gen, memory_order_acquire) < cmd_seq) _mm_pause();
    int err = 0, w1 = grostl_stark_verify(pf_bad, &err);
    printf("[CHECK 2] Witness 1-bit tamper in Round 4 S-box Y^(4):       %s (err=%d)\n", !w1 ? "REJECTED (PASS)" : "FAIL!", err);

    drv[0].tamper_mode = 2; cmd_seq++;
    atomic_store_explicit(&drv[0].cmd_gen, cmd_seq, memory_order_release);
    while (atomic_load_explicit(&drv[0].done_gen, memory_order_acquire) < cmd_seq) _mm_pause();
    int w2 = grostl_stark_verify(pf_bad, &err);
    printf("[CHECK 3] Witness 1-bit tamper in MMO Output O = P(M)^M:     %s (err=%d)\n", !w2 ? "REJECTED (PASS)" : "FAIL!", err);
    drv[0].pf = saved_pf0;
    free(pf_bad);

    /* Proof-level Tampers 3..7 on CCD0 proof */
    grostl_stark_proof_t *pf = pfs[0];
    pf->X_claim[3].w[0] ^= 1u;                 int p3 = grostl_stark_verify(pf, &err); pf->X_claim[3].w[0] ^= 1u;
    pf->s_partial[42].w[1] ^= 1u;              int p4 = grostl_stark_verify(pf, &err); pf->s_partial[42].w[1] ^= 1u;
    pf->t_claim[1].w[2] ^= 1u;                 int p5 = grostl_stark_verify(pf, &err); pf->t_claim[1].w[2] ^= 1u;
    pf->queries[0].leaf0[2][1][17] ^= 4;       int p6 = grostl_stark_verify(pf, &err); pf->queries[0].leaf0[2][1][17] ^= 4;
    pf->queries[0].fri_leaf[1][2].w[1] ^= 1u;  int p7 = grostl_stark_verify(pf, &err); pf->queries[0].fri_leaf[1][2].w[1] ^= 1u;
    printf("[CHECK 4..8] 5 Proof-level 1-bit tampers (X/s/t/leaf/FRI):   %s\n\n",
           !(p3 || p4 || p5 || p6 || p7) ? "5/5 REJECTED (PASS)" : "FAIL!");
    if (w1 || w2 || p3 || p4 || p5 || p6 || p7) return 1;

    /* Pick slower CCD of best wall run for breakdown */
    int sc = (best_ccd[0].t_total >= best_ccd[1].t_total) ? 0 : 1;
    stark_times_t b = best_ccd[sc];
    double zc_ms   = b.t_zc_r0 + b.t_zc_r1 + b.t_zc_r2 + b.t_zc_r3 + b.t_zc_r4 + b.t_zc_r5 + b.t_zc_r618;
    double open_ms = b.t_o1 + b.t_o2 + b.t_wsc + b.t_fri + b.t_q;
    double total_hashes   = (double)(N_CCDS * N_HASHES);
    double hashes_per_sec = total_hashes / (best_wall * 1e-3);
    double sigs_w8_p512   = hashes_per_sec / 156.0;
    double sigs_w8_full2p = hashes_per_sec / 312.0;
    double sigs_w32_p512  = hashes_per_sec / 303.0;

    printf("================================================================================\n");
    printf("  LIVE DUAL-CCD FULL-STARK BENCHMARK v6 (Best of %d runs, 1x Ryzen 9 9950X)\n", n_iters);
    printf("================================================================================\n");
    printf("  CCD0: %6.3f ms (8,192 hashes)  |  CCD1: %6.3f ms (8,192 hashes)\n", best_ccd[0].t_total, best_ccd[1].t_total);
    printf("  [Breakdown of critical CCD%d (8,192 hashes = 5.24M S-boxes)]:\n", sc);
    printf("  [STAGE 1] GFNI Grøstl-P512 Witness Gen + Contig X/Y + Bits:  %6.3f ms\n", b.t_wit);
    printf("  [STAGE 2] Rate-1/4 FRI-Binius Commit (24 MB Top1 NTT + B3):  %6.3f ms\n", b.t_commit);
    printf("  [STAGE 3] 19-Round Grøstl-P512 S-Box Zerocheck:              %6.3f ms\n", zc_ms);
    printf("              R0=%.3f | R1=%.3f | R2=%.3f | R3=%.3f | R4=%.3f | R5=%.3f | R6..18=%.3f\n",
           b.t_zc_r0, b.t_zc_r1, b.t_zc_r2, b.t_zc_r3, b.t_zc_r4, b.t_zc_r5, b.t_zc_r618);
    printf("  [STAGE 4] Exact Linear Wiring + Ring-Switch + Coupled FRI:   %6.3f ms\n", open_ms);
    printf("              O1_RS=%.3f | O2_R0=%.3f | WSC_1..16=%.3f | FRI_13=%.3f | Q=%6.3f\n",
           b.t_o1, b.t_o2, b.t_wsc, b.t_fri, b.t_q);
    printf("  ------------------------------------------------------------------------------\n");
    printf("  DUAL-CCD WALL TIME (16,384 Grøstl-P512 hashes, 2x 8,192):    %6.3f ms\n", best_wall);
    printf("  INDEPENDENT SINGLE-CORE VERIFIER (%d queries / 8,192 proof): %6.3f ms\n", n_queries, (tv1 - tv0) * 1e3);
    printf("  COMPACT PROOF SIZE (64-cap): %.1f KB (@64q/128b conj) | %.1f KB (@100q/100b proven)\n",
           estimate_pruned_stark_bytes(64) / 1024.0, estimate_pruned_stark_bytes(100) / 1024.0);
    printf("  ==============================================================================\n");
    printf("  AGGREGATE THROUGHPUT (1x CONSUMER RYZEN 9 9950X, ZERO GPUs!):\n");
    printf("    * Grøstl-P512 MMO Full-STARK Hashes/sec:    %12.0f hashes/sec (%.2f us/hash)\n",
           hashes_per_sec, (best_wall * 1e3) / total_hashes);
    printf("    * W=8  WOTS+C (P512 MMO, 156 hashes/sig):   %12.0f FULL-STARK TPS!!\n", sigs_w8_p512);
    printf("    * W=8  WOTS+C (2-perm Grøstl-256, 312/sig): %12.0f FULL-STARK TPS!!\n", sigs_w8_full2p);
    printf("    * W=32 WOTS+C (P512 MMO, 303 hashes/sig):   %12.0f FULL-STARK TPS!!\n", sigs_w32_p512);
    printf("================================================================================\n");

    for (int c = 0; c < N_CCDS; c++) {
        atomic_store_explicit(&drv[c].stop, 1, memory_order_release);
        atomic_fetch_add_explicit(&drv[c].cmd_gen, 1, memory_order_release);
        pthread_join(drv_thr[c], NULL);
        free(pfs[c]);
    }
    return 0;
}
#endif
