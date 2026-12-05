#define _GNU_SOURCE
#include "poh_wots.h"
#include "blake3_avx512.h"

#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>

/* Domain constant for tree_key[4..7]: "SOL-POH-WOTS-v1" || profile_id */
#define DOMAIN_W4 0x2D4C4F53u
#define DOMAIN_W5 0x2D484F50u
#define DOMAIN_W6 0x53544F57u
#define DOMAIN_W7 (0x0031762Du | ((uint32_t)WOTS_PROFILE_ID << 24))

void poh_wots_make_tree_key(const uint8_t pk_seed[WOTS_N], uint32_t out_key[8]) {
    memcpy(out_key, pk_seed, 16);
    out_key[4] = DOMAIN_W4;
    out_key[5] = DOMAIN_W5;
    out_key[6] = DOMAIN_W6;
    out_key[7] = DOMAIN_W7;
}

/* =========================================================================
 * Persistent Low-Latency Atomic Thread Pool (Zero pthread_create overhead!)
 * ========================================================================= */
#define MAX_POOL_WORKERS 64

typedef void (*pool_fn_t)(int tid, int nthreads, void *ctx);

typedef struct {
    pthread_t      threads[MAX_POOL_WORKERS];
    int            num_workers; /* total threads including main = num_workers + 1 */
    _Atomic int    shutdown;
    _Atomic uint64_t epoch;
    _Atomic int    done_count;
    pool_fn_t      fn;
    void          *ctx;
    int            active_threads;
} fast_pool_t;

static fast_pool_t g_pool = {0};
static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct { int tid; } worker_init_t;
static worker_init_t g_winit[MAX_POOL_WORKERS];

static void *pool_worker_loop(void *arg) {
    int tid = ((worker_init_t *)arg)->tid; /* 1 .. num_workers */
    uint64_t seen = 0;
    for (;;) {
        uint64_t cur;
        int spins = 0;
        while ((cur = atomic_load_explicit(&g_pool.epoch, memory_order_acquire)) == seen) {
            if (atomic_load_explicit(&g_pool.shutdown, memory_order_relaxed)) return NULL;
            if (spins < 4000) {
                _mm_pause();
                spins++;
            } else {
                sched_yield();
            }
        }
        seen = cur;
        if (atomic_load_explicit(&g_pool.shutdown, memory_order_relaxed)) return NULL;
        int nt = g_pool.active_threads;
        if (tid < nt) {
            g_pool.fn(tid, nt, g_pool.ctx);
        }
        atomic_fetch_add_explicit(&g_pool.done_count, 1, memory_order_release);
    }
}

static void pool_shutdown_atexit(void) {
    if (g_pool.num_workers > 0) {
        atomic_store_explicit(&g_pool.shutdown, 1, memory_order_release);
        atomic_fetch_add_explicit(&g_pool.epoch, 1, memory_order_release);
        for (int i = 0; i < g_pool.num_workers; i++) {
            pthread_join(g_pool.threads[i], NULL);
        }
        g_pool.num_workers = 0;
    }
}

static void pool_ensure(int nthreads) {
    if (nthreads <= 1) return;
    if (nthreads > MAX_POOL_WORKERS) nthreads = MAX_POOL_WORKERS;
    int need_workers = nthreads - 1;
    if (g_pool.num_workers >= need_workers) return;

    pthread_mutex_lock(&g_pool_mu);
    if (g_pool.num_workers == 0) atexit(pool_shutdown_atexit);
    while (g_pool.num_workers < need_workers) {
        int idx = g_pool.num_workers;
        g_winit[idx].tid = idx + 1;
        pthread_create(&g_pool.threads[idx], NULL, pool_worker_loop, &g_winit[idx]);
        g_pool.num_workers++;
    }
    pthread_mutex_unlock(&g_pool_mu);
}

static void pool_run(int nthreads, pool_fn_t fn, void *ctx) {
    if (nthreads <= 1) {
        fn(0, 1, ctx);
        return;
    }
    if (nthreads > MAX_POOL_WORKERS) nthreads = MAX_POOL_WORKERS;
    pool_ensure(nthreads);

    g_pool.fn = fn;
    g_pool.ctx = ctx;
    g_pool.active_threads = nthreads;
    atomic_store_explicit(&g_pool.done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pool.epoch, 1, memory_order_release);

    /* Main thread executes tid = 0 */
    fn(0, nthreads, ctx);

    int expected = g_pool.num_workers;
    while (atomic_load_explicit(&g_pool.done_count, memory_order_acquire) < expected) {
        _mm_pause();
    }
}

/* =========================================================================
 * Digit Unpacking & Vectorized Fixed-Sum Check
 * ========================================================================= */
static inline void unpack_digits(const uint32_t digest_words[8], uint8_t d[WOTS_L], uint32_t *out_sum) {
    uint32_t sum = 0;
#if POH_WOTS_PROFILE == 1
    for (uint32_t w = 0; w < 6; w++) {
        uint32_t v = digest_words[w];
        for (uint32_t k = 0; k < 8; k++) {
            uint8_t dig = (uint8_t)((v >> (3u * k)) & 7u);
            d[w * 8u + k] = dig;
            sum += dig;
        }
    }
#elif POH_WOTS_PROFILE == 2
    for (uint32_t i = 0; i < WOTS_L; i++) {
        uint8_t dig = (uint8_t)((digest_words[i >> 3] >> (4u * (i & 7u))) & 15u);
        d[i] = dig;
        sum += dig;
    }
#elif POH_WOTS_PROFILE == 3
    /* Profile 3: 6 words x 4 x 6-bit digits (bits 0..23 of w0..w5) = 24 uniform digits */
    for (uint32_t w = 0; w < 6; w++) {
        uint32_t v = digest_words[w];
        for (uint32_t k = 0; k < 4; k++) {
            uint8_t dig = (uint8_t)((v >> (6u * k)) & 63u);
            d[w * 4u + k] = dig;
            sum += dig;
        }
    }
#elif POH_WOTS_PROFILE == 4
    /* Profile 4: W=32, L=28 (5-bit digits: 6 digits in each of w0..w3 = 24, + 4 digits in w4 = 28!) */
    for (uint32_t w = 0; w < 4; w++) {
        uint32_t v = digest_words[w];
        for (uint32_t k = 0; k < 6; k++) {
            uint8_t dig = (uint8_t)((v >> (5u * k)) & 31u);
            d[w * 6u + k] = dig;
            sum += dig;
        }
    }
    {
        uint32_t v = digest_words[4];
        for (uint32_t k = 0; k < 4; k++) {
            uint8_t dig = (uint8_t)((v >> (5u * k)) & 31u);
            d[24u + k] = dig;
            sum += dig;
        }
    }
#endif
    *out_sum = sum;
}

static inline __m512i avx512_digit_sum_16x(const __m512i out[8]) {
#if POH_WOTS_PROFILE == 1
    const __m512i m3  = _mm512_set1_epi32(0x001C71C7);
    const __m512i m6  = _mm512_set1_epi32(0x0003F03F);
    const __m512i m10 = _mm512_set1_epi32(0x3FF);

    __m512i accA = _mm512_add_epi32(
        _mm512_and_si512(out[0], m3),
        _mm512_and_si512(_mm512_srli_epi32(out[0], 3), m3));
    accA = _mm512_add_epi32(accA, _mm512_and_si512(out[1], m3));
    accA = _mm512_add_epi32(accA, _mm512_and_si512(_mm512_srli_epi32(out[1], 3), m3));
    accA = _mm512_add_epi32(accA, _mm512_and_si512(out[2], m3));
    accA = _mm512_add_epi32(accA, _mm512_and_si512(_mm512_srli_epi32(out[2], 3), m3));

    __m512i accB = _mm512_add_epi32(
        _mm512_and_si512(out[3], m3),
        _mm512_and_si512(_mm512_srli_epi32(out[3], 3), m3));
    accB = _mm512_add_epi32(accB, _mm512_and_si512(out[4], m3));
    accB = _mm512_add_epi32(accB, _mm512_and_si512(_mm512_srli_epi32(out[4], 3), m3));
    accB = _mm512_add_epi32(accB, _mm512_and_si512(out[5], m3));
    accB = _mm512_add_epi32(accB, _mm512_and_si512(_mm512_srli_epi32(out[5], 3), m3));

    __m512i uA = _mm512_add_epi32(
        _mm512_and_si512(accA, m6),
        _mm512_and_si512(_mm512_srli_epi32(accA, 6), m6));
    __m512i uB = _mm512_add_epi32(
        _mm512_and_si512(accB, m6),
        _mm512_and_si512(_mm512_srli_epi32(accB, 6), m6));
    __m512i u = _mm512_add_epi32(uA, uB);
    return _mm512_and_si512(_mm512_add_epi32(u, _mm512_srli_epi32(u, 12)), m10);
#elif POH_WOTS_PROFILE == 2
    const __m512i m4 = _mm512_set1_epi32(0x0F0F0F0F);
    const __m512i w4 = _mm512_and_si512(out[4], _mm512_set1_epi32(0x00000FFF));
    __m512i acc = _mm512_add_epi32(
        _mm512_and_si512(out[0], m4),
        _mm512_and_si512(_mm512_srli_epi32(out[0], 4), m4));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(out[1], m4));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(out[1], 4), m4));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(out[2], m4));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(out[2], 4), m4));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(out[3], m4));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(out[3], 4), m4));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(w4, m4));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(w4, 4), m4));
    const __m512i m8 = _mm512_set1_epi32(0x00FF00FF);
    __m512i pairs = _mm512_add_epi32(
        _mm512_and_si512(acc, m8),
        _mm512_and_si512(_mm512_srli_epi32(acc, 8), m8));
    return _mm512_and_si512(
        _mm512_add_epi32(pairs, _mm512_srli_epi32(pairs, 16)),
        _mm512_set1_epi32(0x3FF));
#elif POH_WOTS_PROFILE == 3
    /* Profile 3: 6 words x 4 x 6-bit digits -> 2 x 12-bit slots (max 6*2*63=756 < 4096) */
    const __m512i m6 = _mm512_set1_epi32(0x0003F03F);
    __m512i acc = _mm512_add_epi32(
        _mm512_and_si512(out[0], m6),
        _mm512_and_si512(_mm512_srli_epi32(out[0], 6), m6));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(out[1], m6));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(out[1], 6), m6));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(out[2], m6));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(out[2], 6), m6));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(out[3], m6));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(out[3], 6), m6));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(out[4], m6));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(out[4], 6), m6));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(out[5], m6));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(out[5], 6), m6));
    return _mm512_and_si512(
        _mm512_add_epi32(acc, _mm512_srli_epi32(acc, 12)),
        _mm512_set1_epi32(0x7FF));
#elif POH_WOTS_PROFILE == 4
    /* Profile 4: W=32, L=28 (5-bit digits: 6 digits in w0..w3 + 4 digits in w4 -> 3 x 10-bit lanes, max 310 < 1024!) */
    const __m512i m5  = _mm512_set1_epi32(0x01F07C1F);
    const __m512i w4  = _mm512_and_si512(out[4], _mm512_set1_epi32(0x000FFFFF));
    const __m512i m10 = _mm512_set1_epi32(0x3FF);
    __m512i acc = _mm512_add_epi32(
        _mm512_and_si512(out[0], m5),
        _mm512_and_si512(_mm512_srli_epi32(out[0], 5), m5));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(out[1], m5));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(out[1], 5), m5));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(out[2], m5));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(out[2], 5), m5));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(out[3], m5));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(out[3], 5), m5));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(w4, m5));
    acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(w4, 5), m5));
    __m512i s0 = _mm512_and_si512(acc, m10);
    __m512i s1 = _mm512_and_si512(_mm512_srli_epi32(acc, 10), m10);
    __m512i s2 = _mm512_srli_epi32(acc, 20);
    return _mm512_add_epi32(_mm512_add_epi32(s0, s1), s2);
#endif
}

static inline int ct_eq16(const uint8_t a[16], const uint8_t b[16]) {
    uint64_t a0, a1, b0, b1;
    memcpy(&a0, a, 8); memcpy(&a1, a + 8, 8);
    memcpy(&b0, b, 8); memcpy(&b1, b + 8, 8);
    return ((a0 ^ b0) | (a1 ^ b1)) == 0;
}

/* =========================================================================
 * KEYGEN: 16-Way AVX-512 In-Register Leaf Builder + Persistent Pool
 * ========================================================================= */
static __attribute__((noinline)) void compute_16_leaves_avx512(
    const __m512i sk_cv[8],
    const __m512i tree_cv[8],
    const __m512i pk_seed_v[4],
    uint32_t base_leaf,
    uint8_t out_leaves[16][WOTS_N]
) {
    const __m512i v_leaf = _mm512_add_epi32(
        _mm512_set1_epi32((int)base_leaf),
        _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_one  = _mm512_set1_epi32(1);
    const __m512i v_tag_prf   = _mm512_set1_epi32((int)WOTS_TAG_PRF);
    const __m512i v_tag_chain = _mm512_set1_epi32((int)WOTS_TAG_CHAIN);
    const __m512i v_tag_leaf  = _mm512_set1_epi32((int)WOTS_TAG_LEAF);

    __m512i leaf_cv[8];
    for (int i = 0; i < 8; i++) leaf_cv[i] = tree_cv[i];

    __m512i blk[16];
    uint32_t blk_pos = 0;
    uint32_t is_first_blk = 1;

    for (uint32_t c = 0; c < WOTS_L; c++) {
        __m512i v_chain = _mm512_set1_epi32((int)c);
        __m512i n0, n1, n2, n3;

        b3_compress_16x_32B_out16(
            sk_cv,
            pk_seed_v[0], pk_seed_v[1], pk_seed_v[2], pk_seed_v[3],
            v_leaf, v_chain, v_zero, v_tag_prf,
            B3_SINGLE_KEYED_FLAGS,
            &n0, &n1, &n2, &n3
        );

        __m512i v_step = v_zero;
        for (uint32_t s = 0; s < WOTS_W - 1u; s++) {
            b3_compress_16x_32B_out16(
                tree_cv,
                n0, n1, n2, n3,
                v_leaf, v_chain, v_step, v_tag_chain,
                B3_SINGLE_KEYED_FLAGS,
                &n0, &n1, &n2, &n3
            );
            v_step = _mm512_add_epi32(v_step, v_one);
        }

        blk[blk_pos + 0] = n0;
        blk[blk_pos + 1] = n1;
        blk[blk_pos + 2] = n2;
        blk[blk_pos + 3] = n3;
        blk_pos += 4;

        if (blk_pos == 16) {
            uint32_t fl = B3_KEYED_HASH | (is_first_blk ? B3_CHUNK_START : 0u);
            b3_compress_16x_full_out32(leaf_cv, blk, 64, fl, leaf_cv);
            is_first_blk = 0;
            blk_pos = 0;
        }
    }

    blk[blk_pos + 0] = v_leaf;
    blk[blk_pos + 1] = v_zero;
    blk[blk_pos + 2] = v_zero;
    blk[blk_pos + 3] = v_tag_leaf;
    blk_pos += 4;
    for (uint32_t i = blk_pos; i < 16; i++) blk[i] = v_zero;

    uint32_t final_fl = B3_KEYED_HASH | B3_CHUNK_END | B3_ROOT |
                        (is_first_blk ? B3_CHUNK_START : 0u);
    b3_compress_16x_full_out32(leaf_cv, blk, blk_pos * 4u, final_fl, leaf_cv);

    b3_soa4_to_aos16(leaf_cv[0], leaf_cv[1], leaf_cv[2], leaf_cv[3], out_leaves);
}

typedef struct {
    const uint32_t *sk_key;
    const uint32_t *tree_key;
    const uint8_t  *pk_seed;
    uint8_t        *leaf_dst;
} keygen_ctx_t;

static void keygen_pool_fn(int tid, int nt, void *vctx) {
    keygen_ctx_t *a = (keygen_ctx_t *)vctx;
    uint32_t chunks = WOTS_NUM_LEAVES / 16u;
    uint32_t c0 = (chunks * (uint32_t)tid) / (uint32_t)nt;
    uint32_t c1 = (chunks * (uint32_t)(tid + 1)) / (uint32_t)nt;

    __m512i sk_cv[8], tree_cv[8], pk_seed_v[4];
    b3_broadcast_key(a->sk_key, sk_cv);
    b3_broadcast_key(a->tree_key, tree_cv);
    for (int i = 0; i < 4; i++) {
        pk_seed_v[i] = _mm512_set1_epi32((int)b3_load32(a->pk_seed + 4 * i));
    }
    for (uint32_t c = c0; c < c1; c++) {
        uint32_t leaf = c * 16u;
        compute_16_leaves_avx512(
            sk_cv, tree_cv, pk_seed_v, leaf,
            (uint8_t (*)[WOTS_N])(a->leaf_dst + (size_t)leaf * WOTS_N)
        );
    }
}

int poh_wots_keygen(
    poh_wots_sk_t *sk,
    const uint8_t sk_seed[32],
    const uint8_t pk_seed[WOTS_N],
    int num_threads
) {
    if (num_threads < 1) num_threads = 1;
    memcpy(sk->sk_seed, sk_seed, 32);
    memcpy(sk->pk.seed, pk_seed, WOTS_N);

    size_t total_nodes = (size_t)2u * WOTS_NUM_LEAVES;
    sk->tree_nodes = (uint8_t *)aligned_alloc(64, total_nodes * WOTS_N);
    if (!sk->tree_nodes) return -1;

    uint32_t sk_key[8], tree_key[8];
    memcpy(sk_key, sk_seed, 32);
    poh_wots_make_tree_key(pk_seed, tree_key);

    uint8_t *leaves_base = sk->tree_nodes + (size_t)WOTS_NUM_LEAVES * WOTS_N;
    keygen_ctx_t kctx = { sk_key, tree_key, pk_seed, leaves_base };
    pool_run(num_threads, keygen_pool_fn, &kctx);

    /* Internal Merkle tree bottom-up */
    __m512i tree_cv[8];
    b3_broadcast_key(tree_key, tree_cv);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_tag_merkle = _mm512_set1_epi32((int)WOTS_TAG_MERKLE);

    for (uint32_t lvl = 0; lvl < WOTS_TREE_H; lvl++) {
        uint32_t parent_count = WOTS_NUM_LEAVES >> (lvl + 1u);
        uint8_t *child_base  = sk->tree_nodes + (size_t)(parent_count * 2u) * WOTS_N;
        uint8_t *parent_base = sk->tree_nodes + (size_t)parent_count * WOTS_N;

        if (parent_count >= 16u) {
            __m512i v_lvl = _mm512_set1_epi32((int)lvl);
            for (uint32_t idx = 0; idx < parent_count; idx += 16u) {
                const uint8_t *cb = child_base + (size_t)(2u * idx) * WOTS_N;
                __m512i lr0 = b3_pack4_128(cb + 0*32,  cb + 1*32,  cb + 2*32,  cb + 3*32);
                __m512i lr1 = b3_pack4_128(cb + 4*32,  cb + 5*32,  cb + 6*32,  cb + 7*32);
                __m512i lr2 = b3_pack4_128(cb + 8*32,  cb + 9*32,  cb + 10*32, cb + 11*32);
                __m512i lr3 = b3_pack4_128(cb + 12*32, cb + 13*32, cb + 14*32, cb + 15*32);

                __m512i rr0 = b3_pack4_128(cb + 0*32+16,  cb + 1*32+16,  cb + 2*32+16,  cb + 3*32+16);
                __m512i rr1 = b3_pack4_128(cb + 4*32+16,  cb + 5*32+16,  cb + 6*32+16,  cb + 7*32+16);
                __m512i rr2 = b3_pack4_128(cb + 8*32+16,  cb + 9*32+16,  cb + 10*32+16, cb + 11*32+16);
                __m512i rr3 = b3_pack4_128(cb + 12*32+16, cb + 13*32+16, cb + 14*32+16, cb + 15*32+16);

                __m512i l0, l1, l2, l3, r0, r1, r2, r3, o0, o1, o2, o3;
                b3_transpose4_to_soa4(lr0, lr1, lr2, lr3, &l0, &l1, &l2, &l3);
                b3_transpose4_to_soa4(rr0, rr1, rr2, rr3, &r0, &r1, &r2, &r3);

                __m512i v_idx = _mm512_add_epi32(
                    _mm512_set1_epi32((int)idx),
                    _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
                b3_compress_16x_48B_out16(
                    tree_cv,
                    l0, l1, l2, l3,
                    r0, r1, r2, r3,
                    v_lvl, v_idx, v_zero, v_tag_merkle,
                    B3_SINGLE_KEYED_FLAGS,
                    &o0, &o1, &o2, &o3
                );
                b3_soa4_to_aos16(o0, o1, o2, o3,
                    (uint8_t (*)[16])(parent_base + (size_t)idx * WOTS_N));
            }
        } else {
            for (uint32_t idx = 0; idx < parent_count; idx++) {
                uint32_t blk[16] = {0};
                memcpy(&blk[0], child_base + (size_t)(2u * idx) * WOTS_N, WOTS_N);
                memcpy(&blk[4], child_base + (size_t)(2u * idx + 1u) * WOTS_N, WOTS_N);
                blk[8]  = lvl;
                blk[9]  = idx;
                blk[10] = 0;
                blk[11] = WOTS_TAG_MERKLE;
                uint32_t out[16];
                b3_compress_scalar(tree_key, blk, 0, 48, B3_SINGLE_KEYED_FLAGS, out);
                memcpy(parent_base + (size_t)idx * WOTS_N, out, WOTS_N);
            }
        }
    }

    memcpy(sk->pk.root, sk->tree_nodes + WOTS_N, WOTS_N);
    return 0;
}

void poh_wots_sk_free(poh_wots_sk_t *sk) {
    if (sk && sk->tree_nodes) {
        free(sk->tree_nodes);
        sk->tree_nodes = NULL;
    }
}

/* =========================================================================
 * SIGN: 16-Way AVX-512 Nonce Grinding + 16-Way WOTS+C Chain Computation
 * ========================================================================= */
int poh_wots_sign(
    const poh_wots_sk_t *sk,
    uint32_t leaf_idx,
    const uint8_t *msg,
    size_t msg_len,
    poh_wots_sig_t *sig,
    uint32_t *out_grind_tries
) {
    if (leaf_idx >= WOTS_NUM_LEAVES) return -1;

    uint32_t tree_key[8], sk_key[8];
    poh_wots_make_tree_key(sk->pk.seed, tree_key);
    memcpy(sk_key, sk->sk_seed, 32);

    uint8_t msg_hash[32];
    b3_keyed_hash_scalar(tree_key, msg, msg_len, msg_hash, 32);

    __m512i tree_cv[8];
    b3_broadcast_key(tree_key, tree_cv);

    __m512i m[16];
    for (int i = 0; i < 8; i++) m[i] = _mm512_set1_epi32((int)b3_load32(msg_hash + 4 * i));
    for (int i = 0; i < 4; i++) m[8 + i] = _mm512_set1_epi32((int)b3_load32(sk->pk.root + 4 * i));
    m[12] = _mm512_set1_epi32((int)leaf_idx);
    m[14] = _mm512_setzero_si512();
    m[15] = _mm512_set1_epi32((int)WOTS_TAG_DIGEST);

    const __m512i v_target = _mm512_set1_epi32((int)WOTS_TARGET_SUM);
    const __m512i v_lane_off = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const __m512i v_step16 = _mm512_set1_epi32(16);

    uint32_t rho_base = 0;
    uint32_t winning_rho = 0;
    uint32_t winning_digest[8];
    __m512i v_rho = v_lane_off;
    int found = 0;

    for (uint32_t iter = 0; iter < 0x0FFFFFFFu; iter++) {
        m[13] = v_rho;
        __m512i out[8];
        b3_compress_16x_full_out32(tree_cv, m, 64, B3_SINGLE_KEYED_FLAGS, out);

        __m512i sums = avx512_digit_sum_16x(out);
        __mmask16 hit = _mm512_cmpeq_epi32_mask(sums, v_target);
        if (hit) {
            int lane = __builtin_ctz((unsigned)hit);
            winning_rho = rho_base + (uint32_t)lane;
            uint32_t tmp[16];
            for (int w = 0; w < 8; w++) {
                _mm512_storeu_si512((void *)tmp, out[w]);
                winning_digest[w] = tmp[lane];
            }
            found = 1;
            break;
        }
        rho_base += 16u;
        v_rho = _mm512_add_epi32(v_rho, v_step16);
    }
    if (!found) return -2;

    if (out_grind_tries) *out_grind_tries = winning_rho + 1u;

    uint8_t d[WOTS_L];
    uint32_t d_sum = 0;
    unpack_digits(winning_digest, d, &d_sum);
    if (d_sum != WOTS_TARGET_SUM) return -3;

    __m512i sk_cv[8], pk_seed_v[4];
    b3_broadcast_key(sk_key, sk_cv);
    for (int i = 0; i < 4; i++) pk_seed_v[i] = _mm512_set1_epi32((int)b3_load32(sk->pk.seed + 4 * i));

    const __m512i v_leaf = _mm512_set1_epi32((int)leaf_idx);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_tag_prf   = _mm512_set1_epi32((int)WOTS_TAG_PRF);
    const __m512i v_tag_chain = _mm512_set1_epi32((int)WOTS_TAG_CHAIN);

    for (uint32_t base = 0; base < WOTS_L; base += 16u) {
        uint32_t cnt = (WOTS_L - base < 16u) ? (WOTS_L - base) : 16u;
        uint32_t c_arr[16] = {0};
        uint32_t target_arr[16] = {0};
        uint32_t max_d = 0;
        for (uint32_t j = 0; j < cnt; j++) {
            c_arr[j] = base + j;
            target_arr[j] = d[base + j];
            if (target_arr[j] > max_d) max_d = target_arr[j];
        }
        __m512i v_chain    = _mm512_loadu_si512((const void *)c_arr);
        __m512i v_target_d = _mm512_loadu_si512((const void *)target_arr);

        __m512i n0, n1, n2, n3;
        b3_compress_16x_32B_out16(
            sk_cv,
            pk_seed_v[0], pk_seed_v[1], pk_seed_v[2], pk_seed_v[3],
            v_leaf, v_chain, v_zero, v_tag_prf,
            B3_SINGLE_KEYED_FLAGS,
            &n0, &n1, &n2, &n3
        );

        for (uint32_t s = 0; s < max_d; s++) {
            __m512i v_s = _mm512_set1_epi32((int)s);
            __mmask16 active = _mm512_cmpgt_epu32_mask(v_target_d, v_s);
            __m512i o0, o1, o2, o3;
            b3_compress_16x_32B_out16(
                tree_cv,
                n0, n1, n2, n3,
                v_leaf, v_chain, v_s, v_tag_chain,
                B3_SINGLE_KEYED_FLAGS,
                &o0, &o1, &o2, &o3
            );
            n0 = _mm512_mask_mov_epi32(n0, active, o0);
            n1 = _mm512_mask_mov_epi32(n1, active, o1);
            n2 = _mm512_mask_mov_epi32(n2, active, o2);
            n3 = _mm512_mask_mov_epi32(n3, active, o3);
        }

        uint8_t tmp_out[16][16];
        b3_soa4_to_aos16(n0, n1, n2, n3, tmp_out);
        for (uint32_t j = 0; j < cnt; j++) {
            memcpy(sig->wots_nodes[base + j], tmp_out[j], WOTS_N);
        }
    }

    sig->leaf_idx = leaf_idx;
    sig->rho = winning_rho;
    uint32_t idx = WOTS_NUM_LEAVES + leaf_idx;
    for (uint32_t lvl = 0; lvl < WOTS_TREE_H; lvl++) {
        uint32_t sibling = idx ^ 1u;
        memcpy(sig->auth_path[lvl], sk->tree_nodes + (size_t)sibling * WOTS_N, WOTS_N);
        idx >>= 1;
    }

    return 0;
}

/* =========================================================================
 * VERIFY (SCALAR REFERENCE)
 * ========================================================================= */
int poh_wots_verify_scalar(
    const poh_wots_pk_t *pk,
    const uint8_t *msg,
    size_t msg_len,
    const poh_wots_sig_t *sig
) {
    if (sig->leaf_idx >= WOTS_NUM_LEAVES) return 0;

    uint32_t tree_key[8];
    poh_wots_make_tree_key(pk->seed, tree_key);

    uint8_t msg_hash[32];
    b3_keyed_hash_scalar(tree_key, msg, msg_len, msg_hash, 32);

    uint32_t dblk[16];
    memcpy(&dblk[0], msg_hash, 32);
    memcpy(&dblk[8], pk->root, 16);
    dblk[12] = sig->leaf_idx;
    dblk[13] = sig->rho;
    dblk[14] = 0;
    dblk[15] = WOTS_TAG_DIGEST;

    uint32_t dout[16];
    b3_compress_scalar(tree_key, dblk, 0, 64, B3_SINGLE_KEYED_FLAGS, dout);

    uint8_t d[WOTS_L];
    uint32_t d_sum = 0;
    unpack_digits(dout, d, &d_sum);
    if (d_sum != WOTS_TARGET_SUM) return 0;

    uint8_t leaf_buf[WOTS_L * WOTS_N + 16];
    for (uint32_t c = 0; c < WOTS_L; c++) {
        uint8_t cur[WOTS_N];
        memcpy(cur, sig->wots_nodes[c], WOTS_N);
        for (uint32_t s = d[c]; s < WOTS_W - 1u; s++) {
            uint32_t blk[16] = {0};
            memcpy(&blk[0], cur, WOTS_N);
            blk[4] = sig->leaf_idx;
            blk[5] = c;
            blk[6] = s;
            blk[7] = WOTS_TAG_CHAIN;
            uint32_t out[16];
            b3_compress_scalar(tree_key, blk, 0, 32, B3_SINGLE_KEYED_FLAGS, out);
            memcpy(cur, out, WOTS_N);
        }
        memcpy(leaf_buf + (size_t)c * WOTS_N, cur, WOTS_N);
    }

    b3_store32(leaf_buf + WOTS_L * WOTS_N + 0,  sig->leaf_idx);
    b3_store32(leaf_buf + WOTS_L * WOTS_N + 4,  0u);
    b3_store32(leaf_buf + WOTS_L * WOTS_N + 8,  0u);
    b3_store32(leaf_buf + WOTS_L * WOTS_N + 12, WOTS_TAG_LEAF);

    uint8_t node[WOTS_N];
    b3_keyed_hash_scalar(tree_key, leaf_buf, sizeof(leaf_buf), node, WOTS_N);

    uint32_t idx = sig->leaf_idx;
    for (uint32_t lvl = 0; lvl < WOTS_TREE_H; lvl++) {
        uint32_t blk[16] = {0};
        if ((idx & 1u) == 0u) {
            memcpy(&blk[0], node, WOTS_N);
            memcpy(&blk[4], sig->auth_path[lvl], WOTS_N);
        } else {
            memcpy(&blk[0], sig->auth_path[lvl], WOTS_N);
            memcpy(&blk[4], node, WOTS_N);
        }
        idx >>= 1;
        blk[8]  = lvl;
        blk[9]  = idx;
        blk[10] = 0;
        blk[11] = WOTS_TAG_MERKLE;
        uint32_t out[16];
        b3_compress_scalar(tree_key, blk, 0, 48, B3_SINGLE_KEYED_FLAGS, out);
        memcpy(node, out, WOTS_N);
    }

    return ct_eq16(node, pk->root);
}

/* =========================================================================
 * VERIFY_ONE: Fast Single-Signature AVX-512 Verifier (Bucket-Sorted Chains)
 * ========================================================================= */
int poh_wots_verify_one(
    const poh_wots_pk_t *pk,
    const uint8_t *msg,
    size_t msg_len,
    const poh_wots_sig_t *sig
) {
    if (sig->leaf_idx >= WOTS_NUM_LEAVES) return 0;

    uint32_t tree_key[8];
    poh_wots_make_tree_key(pk->seed, tree_key);

    uint8_t msg_hash[32];
    b3_keyed_hash_scalar(tree_key, msg, msg_len, msg_hash, 32);

    uint32_t dblk[16];
    memcpy(&dblk[0], msg_hash, 32);
    memcpy(&dblk[8], pk->root, 16);
    dblk[12] = sig->leaf_idx;
    dblk[13] = sig->rho;
    dblk[14] = 0;
    dblk[15] = WOTS_TAG_DIGEST;

    uint32_t dout[16];
    b3_compress_scalar(tree_key, dblk, 0, 64, B3_SINGLE_KEYED_FLAGS, dout);

    uint8_t d[WOTS_L];
    uint32_t d_sum = 0;
    unpack_digits(dout, d, &d_sum);
    if (d_sum != WOTS_TARGET_SUM) return 0;

    uint8_t leaf_buf[WOTS_L * WOTS_N + 16];
    uint8_t bucket_cnt[WOTS_W] = {0};
    uint8_t bucket_idx[WOTS_W][WOTS_L];

    for (uint32_t c = 0; c < WOTS_L; c++) {
        uint32_t rem = (WOTS_W - 1u) - d[c];
        if (rem == 0) {
            memcpy(leaf_buf + (size_t)c * WOTS_N, sig->wots_nodes[c], WOTS_N);
        } else {
            bucket_idx[rem][bucket_cnt[rem]++] = (uint8_t)c;
        }
    }

    uint8_t order[WOTS_L];
    uint32_t active_n = 0;
    for (int r = (int)WOTS_W - 1; r >= 1; r--) {
        for (uint8_t k = 0; k < bucket_cnt[r]; k++) {
            order[active_n++] = bucket_idx[r][k];
        }
    }

    __m512i tree_cv[8];
    b3_broadcast_key(tree_key, tree_cv);
    const __m512i v_leaf = _mm512_set1_epi32((int)sig->leaf_idx);
    const __m512i v_tag_chain = _mm512_set1_epi32((int)WOTS_TAG_CHAIN);
    const __m512i v_one = _mm512_set1_epi32(1);
    const __m512i v_max_step = _mm512_set1_epi32((int)(WOTS_W - 1u));

    for (uint32_t off = 0; off < active_n; off += 16u) {
        uint32_t cnt = (active_n - off < 16u) ? (active_n - off) : 16u;
        uint8_t nodes16[16][16];
        uint32_t ch_arr[16] = {0};
        uint32_t st_arr[16];
        uint32_t max_rem = (WOTS_W - 1u) - d[order[off]];

        for (uint32_t j = 0; j < cnt; j++) {
            uint32_t c = order[off + j];
            memcpy(nodes16[j], sig->wots_nodes[c], WOTS_N);
            ch_arr[j] = c;
            st_arr[j] = d[c];
        }
        for (uint32_t j = cnt; j < 16u; j++) {
            memset(nodes16[j], 0, WOTS_N);
            st_arr[j] = WOTS_W - 1u;
        }

        __m512i n0, n1, n2, n3;
        b3_aos16_to_soa4(nodes16, &n0, &n1, &n2, &n3);
        __m512i v_chain = _mm512_loadu_si512((const void *)ch_arr);
        __m512i v_step  = _mm512_loadu_si512((const void *)st_arr);

        for (uint32_t iter = 0; iter < max_rem; iter++) {
            __mmask16 mask = _mm512_cmplt_epu32_mask(v_step, v_max_step);
            __m512i o0, o1, o2, o3;
            b3_compress_16x_32B_out16(
                tree_cv,
                n0, n1, n2, n3,
                v_leaf, v_chain, v_step, v_tag_chain,
                B3_SINGLE_KEYED_FLAGS,
                &o0, &o1, &o2, &o3
            );
            n0 = _mm512_mask_mov_epi32(n0, mask, o0);
            n1 = _mm512_mask_mov_epi32(n1, mask, o1);
            n2 = _mm512_mask_mov_epi32(n2, mask, o2);
            n3 = _mm512_mask_mov_epi32(n3, mask, o3);
            v_step = _mm512_add_epi32(v_step, v_one);
        }

        b3_soa4_to_aos16(n0, n1, n2, n3, nodes16);
        for (uint32_t j = 0; j < cnt; j++) {
            memcpy(leaf_buf + (size_t)order[off + j] * WOTS_N, nodes16[j], WOTS_N);
        }
    }

    b3_store32(leaf_buf + WOTS_L * WOTS_N + 0,  sig->leaf_idx);
    b3_store32(leaf_buf + WOTS_L * WOTS_N + 4,  0u);
    b3_store32(leaf_buf + WOTS_L * WOTS_N + 8,  0u);
    b3_store32(leaf_buf + WOTS_L * WOTS_N + 12, WOTS_TAG_LEAF);

    uint8_t node[WOTS_N];
    b3_keyed_hash_scalar(tree_key, leaf_buf, sizeof(leaf_buf), node, WOTS_N);

    uint32_t idx = sig->leaf_idx;
    for (uint32_t lvl = 0; lvl < WOTS_TREE_H; lvl++) {
        uint32_t blk[16] = {0};
        if ((idx & 1u) == 0u) {
            memcpy(&blk[0], node, WOTS_N);
            memcpy(&blk[4], sig->auth_path[lvl], WOTS_N);
        } else {
            memcpy(&blk[0], sig->auth_path[lvl], WOTS_N);
            memcpy(&blk[4], node, WOTS_N);
        }
        idx >>= 1;
        blk[8]  = lvl;
        blk[9]  = idx;
        blk[10] = 0;
        blk[11] = WOTS_TAG_MERKLE;
        uint32_t out[16];
        b3_compress_scalar(tree_key, blk, 0, 48, B3_SINGLE_KEYED_FLAGS, out);
        memcpy(node, out, WOTS_N);
    }

    return ct_eq16(node, pk->root);
}

/* =========================================================================
 * VERIFY_BATCH (Zen 5 Hyper-Tuned):
 *   - Dedicated noinline in-register chain-step kernel (0 spills across r steps!)
 *   - Zero-copy 128-bit direct pack/unpack (0 stack memcpy buffers!)
 *   - Group-contiguous tips_grp[tile/16][L][16][16] (0 gather in Phase 3!)
 *   - Dedicated noinline fused Leaf + Merkle kernel (0 spills!)
 * ========================================================================= */

#ifndef BATCH_TILE
#define BATCH_TILE 128u
#endif

typedef struct {
    uint8_t sig_local; /* 0..255 */
    uint8_t chain_idx; /* 0..WOTS_L-1 */
} chain_task_t;

/* Fused, zero-spill in-register 16-way chain bucket runner!
 * Processes all full 16-chain chunks in a bucket with ZERO call overhead,
 * ZERO stack memcpy buffers, and ZERO double pointer indirection. */
static __attribute__((noinline)) void run_bucket_full16_avx512(
    const chain_task_t *bt,
    uint32_t full_count,
    uint32_t r,
    const uint8_t (*const sig_nodes[BATCH_TILE])[WOTS_N],
    const uint8_t pk_seeds[BATCH_TILE][WOTS_N],
    const uint32_t leaf_ids[BATCH_TILE],
    uint8_t tips_grp[BATCH_TILE / 16u][WOTS_L][16][WOTS_N]
) {
    const uint32_t start_step = (WOTS_W - 1u) - r;
    const __m512i v_dom4 = _mm512_set1_epi32((int)DOMAIN_W4);
    const __m512i v_dom5 = _mm512_set1_epi32((int)DOMAIN_W5);
    const __m512i v_dom6 = _mm512_set1_epi32((int)DOMAIN_W6);
    const __m512i v_dom7 = _mm512_set1_epi32((int)DOMAIN_W7);
    const __m512i v_one  = _mm512_set1_epi32(1);
    const __m512i v_tag  = _mm512_set1_epi32((int)WOTS_TAG_CHAIN);

    for (uint32_t off = 0; off < full_count; off += 16u) {
        const chain_task_t *t = bt + off;
        uint32_t s0  = t[0].sig_local,  c0  = t[0].chain_idx;
        uint32_t s1  = t[1].sig_local,  c1  = t[1].chain_idx;
        uint32_t s2  = t[2].sig_local,  c2  = t[2].chain_idx;
        uint32_t s3  = t[3].sig_local,  c3  = t[3].chain_idx;
        uint32_t s4  = t[4].sig_local,  c4  = t[4].chain_idx;
        uint32_t s5  = t[5].sig_local,  c5  = t[5].chain_idx;
        uint32_t s6  = t[6].sig_local,  c6  = t[6].chain_idx;
        uint32_t s7  = t[7].sig_local,  c7  = t[7].chain_idx;
        uint32_t s8  = t[8].sig_local,  c8  = t[8].chain_idx;
        uint32_t s9  = t[9].sig_local,  c9  = t[9].chain_idx;
        uint32_t s10 = t[10].sig_local, c10 = t[10].chain_idx;
        uint32_t s11 = t[11].sig_local, c11 = t[11].chain_idx;
        uint32_t s12 = t[12].sig_local, c12 = t[12].chain_idx;
        uint32_t s13 = t[13].sig_local, c13 = t[13].chain_idx;
        uint32_t s14 = t[14].sig_local, c14 = t[14].chain_idx;
        uint32_t s15 = t[15].sig_local, c15 = t[15].chain_idx;

        /* Direct 128-bit load & transpose of 16 PK.seeds (no stack copy!) */
        __m512i sr0 = b3_pack4_128(pk_seeds[s0],  pk_seeds[s1],  pk_seeds[s2],  pk_seeds[s3]);
        __m512i sr1 = b3_pack4_128(pk_seeds[s4],  pk_seeds[s5],  pk_seeds[s6],  pk_seeds[s7]);
        __m512i sr2 = b3_pack4_128(pk_seeds[s8],  pk_seeds[s9],  pk_seeds[s10], pk_seeds[s11]);
        __m512i sr3 = b3_pack4_128(pk_seeds[s12], pk_seeds[s13], pk_seeds[s14], pk_seeds[s15]);

        __m512i cv[8];
        b3_transpose4_to_soa4(sr0, sr1, sr2, sr3, &cv[0], &cv[1], &cv[2], &cv[3]);
        cv[4] = v_dom4; cv[5] = v_dom5; cv[6] = v_dom6; cv[7] = v_dom7;

        /* Direct 128-bit load & transpose of 16 WOTS signature nodes (single indirection!) */
        __m512i nr0 = b3_pack4_128(sig_nodes[s0][c0],   sig_nodes[s1][c1],
                                   sig_nodes[s2][c2],   sig_nodes[s3][c3]);
        __m512i nr1 = b3_pack4_128(sig_nodes[s4][c4],   sig_nodes[s5][c5],
                                   sig_nodes[s6][c6],   sig_nodes[s7][c7]);
        __m512i nr2 = b3_pack4_128(sig_nodes[s8][c8],   sig_nodes[s9][c9],
                                   sig_nodes[s10][c10], sig_nodes[s11][c11]);
        __m512i nr3 = b3_pack4_128(sig_nodes[s12][c12], sig_nodes[s13][c13],
                                   sig_nodes[s14][c14], sig_nodes[s15][c15]);

        __m512i n0, n1, n2, n3;
        b3_transpose4_to_soa4(nr0, nr1, nr2, nr3, &n0, &n1, &n2, &n3);

        __m512i v_leaf = _mm512_setr_epi32(
            (int)leaf_ids[s0],  (int)leaf_ids[s1],  (int)leaf_ids[s2],  (int)leaf_ids[s3],
            (int)leaf_ids[s4],  (int)leaf_ids[s5],  (int)leaf_ids[s6],  (int)leaf_ids[s7],
            (int)leaf_ids[s8],  (int)leaf_ids[s9],  (int)leaf_ids[s10], (int)leaf_ids[s11],
            (int)leaf_ids[s12], (int)leaf_ids[s13], (int)leaf_ids[s14], (int)leaf_ids[s15]
        );
        __m512i v_chain = _mm512_setr_epi32(
            (int)c0,  (int)c1,  (int)c2,  (int)c3,
            (int)c4,  (int)c5,  (int)c6,  (int)c7,
            (int)c8,  (int)c9,  (int)c10, (int)c11,
            (int)c12, (int)c13, (int)c14, (int)c15
        );
        __m512i v_step = _mm512_set1_epi32((int)start_step);

        for (uint32_t k = 0; k < r; k++) {
            b3_compress_16x_32B_out16(
                cv,
                n0, n1, n2, n3,
                v_leaf, v_chain, v_step, v_tag,
                B3_SINGLE_KEYED_FLAGS,
                &n0, &n1, &n2, &n3
            );
            v_step = _mm512_add_epi32(v_step, v_one);
        }

        __m512i u0, u1, u2, u3;
        b3_soa4_to_aos4zmm(n0, n1, n2, n3, &u0, &u1, &u2, &u3);
        _mm_storeu_si128((__m128i *)tips_grp[s0  >> 4][c0 ][s0  & 15u], _mm512_extracti32x4_epi32(u0, 0));
        _mm_storeu_si128((__m128i *)tips_grp[s1  >> 4][c1 ][s1  & 15u], _mm512_extracti32x4_epi32(u0, 1));
        _mm_storeu_si128((__m128i *)tips_grp[s2  >> 4][c2 ][s2  & 15u], _mm512_extracti32x4_epi32(u0, 2));
        _mm_storeu_si128((__m128i *)tips_grp[s3  >> 4][c3 ][s3  & 15u], _mm512_extracti32x4_epi32(u0, 3));
        _mm_storeu_si128((__m128i *)tips_grp[s4  >> 4][c4 ][s4  & 15u], _mm512_extracti32x4_epi32(u1, 0));
        _mm_storeu_si128((__m128i *)tips_grp[s5  >> 4][c5 ][s5  & 15u], _mm512_extracti32x4_epi32(u1, 1));
        _mm_storeu_si128((__m128i *)tips_grp[s6  >> 4][c6 ][s6  & 15u], _mm512_extracti32x4_epi32(u1, 2));
        _mm_storeu_si128((__m128i *)tips_grp[s7  >> 4][c7 ][s7  & 15u], _mm512_extracti32x4_epi32(u1, 3));
        _mm_storeu_si128((__m128i *)tips_grp[s8  >> 4][c8 ][s8  & 15u], _mm512_extracti32x4_epi32(u2, 0));
        _mm_storeu_si128((__m128i *)tips_grp[s9  >> 4][c9 ][s9  & 15u], _mm512_extracti32x4_epi32(u2, 1));
        _mm_storeu_si128((__m128i *)tips_grp[s10 >> 4][c10][s10 & 15u], _mm512_extracti32x4_epi32(u2, 2));
        _mm_storeu_si128((__m128i *)tips_grp[s11 >> 4][c11][s11 & 15u], _mm512_extracti32x4_epi32(u2, 3));
        _mm_storeu_si128((__m128i *)tips_grp[s12 >> 4][c12][s12 & 15u], _mm512_extracti32x4_epi32(u3, 0));
        _mm_storeu_si128((__m128i *)tips_grp[s13 >> 4][c13][s13 & 15u], _mm512_extracti32x4_epi32(u3, 1));
        _mm_storeu_si128((__m128i *)tips_grp[s14 >> 4][c14][s14 & 15u], _mm512_extracti32x4_epi32(u3, 2));
        _mm_storeu_si128((__m128i *)tips_grp[s15 >> 4][c15][s15 & 15u], _mm512_extracti32x4_epi32(u3, 3));
    }
}

/* Fused, branch-free 16-way Leaf Compression + H-level Merkle Auth Path */
static __attribute__((noinline)) void run_leaf_and_merkle_group16(
    const uint8_t group_tips[WOTS_L][16][WOTS_N],
    const poh_wots_verify_item_t *items,
    uint32_t base,
    uint32_t cnt,
    const uint8_t pk_seeds[BATCH_TILE][WOTS_N],
    const uint32_t leaf_ids[BATCH_TILE],
    uint8_t out_roots[16][WOTS_N]
) {
    const __m512i v_dom4 = _mm512_set1_epi32((int)DOMAIN_W4);
    const __m512i v_dom5 = _mm512_set1_epi32((int)DOMAIN_W5);
    const __m512i v_dom6 = _mm512_set1_epi32((int)DOMAIN_W6);
    const __m512i v_dom7 = _mm512_set1_epi32((int)DOMAIN_W7);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_one  = _mm512_set1_epi32(1);
    const __m512i v_tag_leaf   = _mm512_set1_epi32((int)WOTS_TAG_LEAF);
    const __m512i v_tag_merkle = _mm512_set1_epi32((int)WOTS_TAG_MERKLE);

    __m512i tree_cv[8], leaf_cv[8];
    __m512i v_leaf;
    if (cnt == 16u) {
        b3_aos16_to_soa4(pk_seeds + base, &tree_cv[0], &tree_cv[1], &tree_cv[2], &tree_cv[3]);
        v_leaf = _mm512_loadu_si512((const void *)(leaf_ids + base));
    } else {
        uint8_t seeds16[16][16] = {{0}};
        uint32_t leaf16[16] = {0};
        for (uint32_t j = 0; j < cnt; j++) {
            memcpy(seeds16[j], pk_seeds[base + j], WOTS_N);
            leaf16[j] = leaf_ids[base + j];
        }
        b3_aos16_to_soa4(seeds16, &tree_cv[0], &tree_cv[1], &tree_cv[2], &tree_cv[3]);
        v_leaf = _mm512_loadu_si512((const void *)leaf16);
    }
    tree_cv[4] = v_dom4; tree_cv[5] = v_dom5; tree_cv[6] = v_dom6; tree_cv[7] = v_dom7;
    for (int i = 0; i < 8; i++) leaf_cv[i] = tree_cv[i];

    /* Stream full 64-byte blocks (4 tips per block, zero branch inside loop!) */
    const uint32_t full_blocks = WOTS_L / 4u;
    for (uint32_t b = 0; b < full_blocks; b++) {
        __m512i blk[16];
        b3_aos16_to_soa4(group_tips[4*b + 0], &blk[0],  &blk[1],  &blk[2],  &blk[3]);
        b3_aos16_to_soa4(group_tips[4*b + 1], &blk[4],  &blk[5],  &blk[6],  &blk[7]);
        b3_aos16_to_soa4(group_tips[4*b + 2], &blk[8],  &blk[9],  &blk[10], &blk[11]);
        b3_aos16_to_soa4(group_tips[4*b + 3], &blk[12], &blk[13], &blk[14], &blk[15]);
        uint32_t fl = B3_KEYED_HASH | (b == 0 ? B3_CHUNK_START : 0u);
        b3_compress_16x_full_out32(leaf_cv, blk, 64, fl, leaf_cv);
    }

    /* Final block: remaining (WOTS_L % 4) tips + 16-byte trailer (leaf_idx, 0, 0, TAG_LEAF) */
    {
        __m512i blk[16];
        uint32_t pos = 0;
        for (uint32_t c = full_blocks * 4u; c < WOTS_L; c++) {
            b3_aos16_to_soa4(group_tips[c], &blk[pos], &blk[pos+1], &blk[pos+2], &blk[pos+3]);
            pos += 4;
        }
        blk[pos + 0] = v_leaf;
        blk[pos + 1] = v_zero;
        blk[pos + 2] = v_zero;
        blk[pos + 3] = v_tag_leaf;
        pos += 4;
        for (uint32_t i = pos; i < 16; i++) blk[i] = v_zero;
        b3_compress_16x_full_out32(leaf_cv, blk, pos * 4u, B3_KEYED_HASH | B3_CHUNK_END | B3_ROOT, leaf_cv);
    }

    /* Climb H Merkle levels completely in-register! */
    __m512i cur0 = leaf_cv[0], cur1 = leaf_cv[1], cur2 = leaf_cv[2], cur3 = leaf_cv[3];
    __m512i v_idx = v_leaf;

    const poh_wots_sig_t *ps[16];
    for (uint32_t j = 0; j < cnt; j++) ps[j] = items[base + j].sig;
    for (uint32_t j = cnt; j < 16u; j++) ps[j] = items[base].sig;

    for (uint32_t lvl = 0; lvl < WOTS_TREE_H; lvl++) {
        __m512i sr0 = b3_pack4_128(ps[0]->auth_path[lvl],  ps[1]->auth_path[lvl],
                                   ps[2]->auth_path[lvl],  ps[3]->auth_path[lvl]);
        __m512i sr1 = b3_pack4_128(ps[4]->auth_path[lvl],  ps[5]->auth_path[lvl],
                                   ps[6]->auth_path[lvl],  ps[7]->auth_path[lvl]);
        __m512i sr2 = b3_pack4_128(ps[8]->auth_path[lvl],  ps[9]->auth_path[lvl],
                                   ps[10]->auth_path[lvl], ps[11]->auth_path[lvl]);
        __m512i sr3 = b3_pack4_128(ps[12]->auth_path[lvl], ps[13]->auth_path[lvl],
                                   ps[14]->auth_path[lvl], ps[15]->auth_path[lvl]);

        __m512i sib0, sib1, sib2, sib3;
        b3_transpose4_to_soa4(sr0, sr1, sr2, sr3, &sib0, &sib1, &sib2, &sib3);

        __mmask16 is_right = _mm512_test_epi32_mask(v_idx, v_one);
        __m512i l0 = _mm512_mask_mov_epi32(cur0, is_right, sib0);
        __m512i l1 = _mm512_mask_mov_epi32(cur1, is_right, sib1);
        __m512i l2 = _mm512_mask_mov_epi32(cur2, is_right, sib2);
        __m512i l3 = _mm512_mask_mov_epi32(cur3, is_right, sib3);

        __m512i r0 = _mm512_mask_mov_epi32(sib0, is_right, cur0);
        __m512i r1 = _mm512_mask_mov_epi32(sib1, is_right, cur1);
        __m512i r2 = _mm512_mask_mov_epi32(sib2, is_right, cur2);
        __m512i r3 = _mm512_mask_mov_epi32(sib3, is_right, cur3);

        v_idx = _mm512_srli_epi32(v_idx, 1);
        __m512i v_lvl = _mm512_set1_epi32((int)lvl);

        b3_compress_16x_48B_out16(
            tree_cv,
            l0, l1, l2, l3,
            r0, r1, r2, r3,
            v_lvl, v_idx, v_zero, v_tag_merkle,
            B3_SINGLE_KEYED_FLAGS,
            &cur0, &cur1, &cur2, &cur3
        );
    }

    b3_soa4_to_aos16(cur0, cur1, cur2, cur3, out_roots);
}

/* Zero-copy 16-way msg pre-hash + digest for Phase 1 */
static __attribute__((noinline)) void run_phase1_group16(
    const poh_wots_verify_item_t *items,
    uint32_t cnt,
    __m512i cv[8],
    const uint8_t roots16[16][16],
    const uint32_t leaf16[16],
    const uint32_t rho16[16],
    __m512i dout[8]
) {
    size_t len0 = items[0].msg_len;
    int uniform_small = (cnt == 16u && len0 <= 1024u);
    if (uniform_small) {
        for (uint32_t j = 1; j < 16u; j++) {
            if (items[j].msg_len != len0) { uniform_small = 0; break; }
        }
    }

    __m512i m[16];
    if (uniform_small) {
        __m512i mcv[8];
        for (int i = 0; i < 8; i++) mcv[i] = cv[i];
        size_t pos = 0;
        int first = 1;
        do {
            uint32_t take = (len0 - pos > 64u) ? 64u : (uint32_t)(len0 - pos);
            int last = (len0 - pos <= 64u);
            __m512i blk[16];
            if (take == 64u) {
                /* Fast zero-copy direct 128-bit loads! */
                for (int q = 0; q < 4; q++) {
                    size_t off = pos + (size_t)q * 16u;
                    __m512i r0 = b3_pack4_128(items[0].msg + off,  items[1].msg + off,
                                              items[2].msg + off,  items[3].msg + off);
                    __m512i r1 = b3_pack4_128(items[4].msg + off,  items[5].msg + off,
                                              items[6].msg + off,  items[7].msg + off);
                    __m512i r2 = b3_pack4_128(items[8].msg + off,  items[9].msg + off,
                                              items[10].msg + off, items[11].msg + off);
                    __m512i r3 = b3_pack4_128(items[12].msg + off, items[13].msg + off,
                                              items[14].msg + off, items[15].msg + off);
                    b3_transpose4_to_soa4(r0, r1, r2, r3, &blk[4*q], &blk[4*q+1], &blk[4*q+2], &blk[4*q+3]);
                }
            } else {
                uint8_t b16[16][64];
                memset(b16, 0, sizeof(b16));
                if (take > 0) {
                    for (uint32_t j = 0; j < 16u; j++) memcpy(b16[j], items[j].msg + pos, take);
                }
                for (int q = 0; q < 4; q++) {
                    __m512i r0 = b3_pack4_128(b16[0] + 16*q,  b16[1] + 16*q,  b16[2] + 16*q,  b16[3] + 16*q);
                    __m512i r1 = b3_pack4_128(b16[4] + 16*q,  b16[5] + 16*q,  b16[6] + 16*q,  b16[7] + 16*q);
                    __m512i r2 = b3_pack4_128(b16[8] + 16*q,  b16[9] + 16*q,  b16[10] + 16*q, b16[11] + 16*q);
                    __m512i r3 = b3_pack4_128(b16[12] + 16*q, b16[13] + 16*q, b16[14] + 16*q, b16[15] + 16*q);
                    b3_transpose4_to_soa4(r0, r1, r2, r3, &blk[4*q], &blk[4*q+1], &blk[4*q+2], &blk[4*q+3]);
                }
            }
            uint32_t fl = B3_KEYED_HASH | (first ? B3_CHUNK_START : 0u) |
                          (last ? (B3_CHUNK_END | B3_ROOT) : 0u);
            b3_compress_16x_full_out32(mcv, blk, take, fl, mcv);
            pos += take;
            first = 0;
            if (last) break;
        } while (1);

        /* Feed msg_hash mcv[0..7] DIRECTLY into digest block m[0..7] — ZERO transpose! */
        for (int i = 0; i < 8; i++) m[i] = mcv[i];
    } else {
        uint8_t mh_lo[16][16], mh_hi[16][16];
        memset(mh_lo, 0, sizeof(mh_lo));
        memset(mh_hi, 0, sizeof(mh_hi));
        for (uint32_t j = 0; j < cnt; j++) {
            uint32_t tk[8];
            uint8_t h[32];
            poh_wots_make_tree_key(items[j].pk->seed, tk);
            b3_keyed_hash_scalar(tk, items[j].msg, items[j].msg_len, h, 32);
            memcpy(mh_lo[j], h, 16);
            memcpy(mh_hi[j], h + 16, 16);
        }
        b3_aos16_to_soa4(mh_lo, &m[0], &m[1], &m[2], &m[3]);
        b3_aos16_to_soa4(mh_hi, &m[4], &m[5], &m[6], &m[7]);
    }

    b3_aos16_to_soa4(roots16, &m[8], &m[9], &m[10], &m[11]);
    m[12] = _mm512_loadu_si512((const void *)leaf16);
    m[13] = _mm512_loadu_si512((const void *)rho16);
    m[14] = _mm512_setzero_si512();
    m[15] = _mm512_set1_epi32((int)WOTS_TAG_DIGEST);

    b3_compress_16x_full_out32(cv, m, 64, B3_SINGLE_KEYED_FLAGS, dout);
}

static size_t verify_tile_avx512(
    const poh_wots_verify_item_t *items,
    uint32_t n,
    uint8_t *results
) {
    /* Group-contiguous L2-resident tips buffer (192 KB for FAST, 140 KB for COMPACT) */
    uint8_t  tips_grp[BATCH_TILE / 16u][WOTS_L][16][WOTS_N] __attribute__((aligned(64)));
    uint8_t  valid_pre[BATCH_TILE];
    uint32_t leaf_ids[BATCH_TILE];
    uint8_t  pk_seeds[BATCH_TILE][WOTS_N] __attribute__((aligned(64)));
    uint8_t  pk_roots[BATCH_TILE][WOTS_N] __attribute__((aligned(64)));
    const uint8_t (*sig_nodes[BATCH_TILE])[WOTS_N];

    chain_task_t buckets[WOTS_W][BATCH_TILE * WOTS_L];
    uint32_t     b_len[WOTS_W] = {0};

    const __m512i v_dom4 = _mm512_set1_epi32((int)DOMAIN_W4);
    const __m512i v_dom5 = _mm512_set1_epi32((int)DOMAIN_W5);
    const __m512i v_dom6 = _mm512_set1_epi32((int)DOMAIN_W6);
    const __m512i v_dom7 = _mm512_set1_epi32((int)DOMAIN_W7);
    const __m512i v_one  = _mm512_set1_epi32(1);
    const __m512i v_tag_chain = _mm512_set1_epi32((int)WOTS_TAG_CHAIN);

    /* ---- Phase 1: 16-way Zero-Copy Msg Hash + Digest + Sum Check ---- */
    for (uint32_t base = 0; base < n; base += 16u) {
        uint32_t cnt = (n - base < 16u) ? (n - base) : 16u;
        uint8_t seeds16[16][16], roots16[16][16];
        uint32_t leaf16[16] = {0}, rho16[16] = {0};

        for (uint32_t j = 0; j < cnt; j++) {
            uint32_t s = base + j;
            memcpy(seeds16[j], items[s].pk->seed, WOTS_N);
            memcpy(roots16[j], items[s].pk->root, WOTS_N);
            memcpy(pk_seeds[s], seeds16[j], WOTS_N);
            memcpy(pk_roots[s], roots16[j], WOTS_N);
            leaf16[j] = items[s].sig->leaf_idx;
            rho16[j]  = items[s].sig->rho;
            leaf_ids[s] = leaf16[j];
            sig_nodes[s] = items[s].sig->wots_nodes;
        }
        for (uint32_t j = cnt; j < 16u; j++) {
            memset(seeds16[j], 0, 16);
            memset(roots16[j], 0, 16);
        }

        __m512i cv[8];
        b3_aos16_to_soa4(seeds16, &cv[0], &cv[1], &cv[2], &cv[3]);
        cv[4] = v_dom4; cv[5] = v_dom5; cv[6] = v_dom6; cv[7] = v_dom7;

        __m512i dout[8];
        run_phase1_group16(items + base, cnt, cv, roots16, leaf16, rho16, dout);

        __m512i sums = avx512_digit_sum_16x(dout);
        __mmask16 sum_ok = _mm512_cmpeq_epi32_mask(sums, _mm512_set1_epi32((int)WOTS_TARGET_SUM));

        uint32_t dw[6][16];
        for (int w = 0; w < 6; w++) _mm512_storeu_si512((void *)dw[w], dout[w]);

        uint32_t grp = base >> 4;
        for (uint32_t j = 0; j < cnt; j++) {
            uint32_t s = base + j;
            if (leaf16[j] >= WOTS_NUM_LEAVES || !((sum_ok >> j) & 1u)) {
                valid_pre[s] = 0;
                results[s] = 0;
                continue;
            }
            valid_pre[s] = 1;
            uint32_t lane_dw[8] = { dw[0][j], dw[1][j], dw[2][j], dw[3][j], dw[4][j], dw[5][j], 0, 0 };
            uint8_t d[WOTS_L];
            uint32_t dummy_sum;
            unpack_digits(lane_dw, d, &dummy_sum);

            const uint8_t (*sn)[WOTS_N] = sig_nodes[s];
            for (uint32_t c = 0; c < WOTS_L; c++) {
                uint32_t rem = (WOTS_W - 1u) - d[c];
                if (rem == 0) {
                    _mm_storeu_si128((__m128i *)tips_grp[grp][c][j], _mm_loadu_si128((const __m128i *)sn[c]));
                } else {
                    buckets[rem][b_len[rem]++] = (chain_task_t){ (uint8_t)s, (uint8_t)c };
                }
            }
        }
    }

    /* ---- Phase 2: 100%-Utilized Zero-Spill In-Register Bucket Chains ---- */
    for (uint32_t r = 1; r < WOTS_W; r++) {
        uint32_t total = b_len[r];
        if (total == 0) continue;
        uint32_t full = total & ~15u;
        if (full > 0) {
            run_bucket_full16_avx512(buckets[r], full, r, sig_nodes, pk_seeds, leaf_ids, tips_grp);
        }
        uint32_t rem_cnt = total - full;
        if (rem_cnt > 0) {
            const chain_task_t *bt = buckets[r] + full;
            uint32_t start_step = (WOTS_W - 1u) - r;
            uint8_t seeds16[16][16], nodes16[16][16];
            uint32_t leaf16[16] = {0}, ch16[16] = {0};
            for (uint32_t j = 0; j < rem_cnt; j++) {
                uint32_t s = bt[j].sig_local, c = bt[j].chain_idx;
                memcpy(seeds16[j], pk_seeds[s], WOTS_N);
                memcpy(nodes16[j], sig_nodes[s][c], WOTS_N);
                leaf16[j] = leaf_ids[s];
                ch16[j] = c;
            }
            for (uint32_t j = rem_cnt; j < 16u; j++) {
                memset(seeds16[j], 0, 16);
                memset(nodes16[j], 0, 16);
            }
            __m512i cv[8], n0, n1, n2, n3;
            b3_aos16_to_soa4(seeds16, &cv[0], &cv[1], &cv[2], &cv[3]);
            cv[4] = v_dom4; cv[5] = v_dom5; cv[6] = v_dom6; cv[7] = v_dom7;
            b3_aos16_to_soa4(nodes16, &n0, &n1, &n2, &n3);
            __m512i v_leaf  = _mm512_loadu_si512((const void *)leaf16);
            __m512i v_chain = _mm512_loadu_si512((const void *)ch16);
            __m512i v_step  = _mm512_set1_epi32((int)start_step);
            for (uint32_t k = 0; k < r; k++) {
                b3_compress_16x_32B_out16(
                    cv, n0, n1, n2, n3, v_leaf, v_chain, v_step, v_tag_chain,
                    B3_SINGLE_KEYED_FLAGS, &n0, &n1, &n2, &n3
                );
                v_step = _mm512_add_epi32(v_step, v_one);
            }
            b3_soa4_to_aos16(n0, n1, n2, n3, nodes16);
            for (uint32_t j = 0; j < rem_cnt; j++) {
                uint32_t s = bt[j].sig_local, c = bt[j].chain_idx;
                memcpy(tips_grp[s >> 4][c][s & 15u], nodes16[j], WOTS_N);
            }
        }
    }

    /* ---- Phase 3: Zero-Gather Lockstep Leaf Compression + Merkle Climb ---- */
    size_t valid_total = 0;
    for (uint32_t base = 0; base < n; base += 16u) {
        uint32_t cnt = (n - base < 16u) ? (n - base) : 16u;
        uint32_t grp = base >> 4;
        uint32_t any_valid = 0;
        for (uint32_t j = 0; j < cnt; j++) any_valid |= valid_pre[base + j];
        if (!any_valid) continue;

        uint8_t roots_out[16][WOTS_N];
        run_leaf_and_merkle_group16(tips_grp[grp], items, base, cnt, pk_seeds, leaf_ids, roots_out);

        for (uint32_t j = 0; j < cnt; j++) {
            uint32_t s = base + j;
            if (!valid_pre[s]) continue;
            int ok = ct_eq16(roots_out[j], pk_roots[s]);
            results[s] = (uint8_t)ok;
            valid_total += (size_t)ok;
        }
    }

    return valid_total;
}

typedef struct {
    const poh_wots_verify_item_t *items;
    uint8_t *results;
    size_t   count;
    size_t   per_thread_valid[MAX_POOL_WORKERS];
} verify_pool_ctx_t;

static void verify_pool_fn(int tid, int nt, void *vctx) {
    verify_pool_ctx_t *ctx = (verify_pool_ctx_t *)vctx;
    size_t chunks16 = (ctx->count + 15u) / 16u;
    size_t c0 = (chunks16 * (size_t)tid) / (size_t)nt;
    size_t c1 = (chunks16 * (size_t)(tid + 1)) / (size_t)nt;
    size_t s0 = c0 * 16u;
    size_t s1 = c1 * 16u;
    if (s1 > ctx->count) s1 = ctx->count;

    size_t valid = 0;
    for (size_t off = s0; off < s1; off += BATCH_TILE) {
        uint32_t tile = (s1 - off > BATCH_TILE) ? BATCH_TILE : (uint32_t)(s1 - off);
        valid += verify_tile_avx512(ctx->items + off, tile, ctx->results + off);
    }
    ctx->per_thread_valid[tid] = valid;
}

size_t poh_wots_verify_batch(
    const poh_wots_verify_item_t *items,
    size_t count,
    uint8_t *results,
    int num_threads
) {
    if (count == 0) return 0;
    if (num_threads < 1) num_threads = 1;
    if (num_threads > MAX_POOL_WORKERS) num_threads = MAX_POOL_WORKERS;
    if (count < 64) num_threads = 1;
    else if ((size_t)num_threads > count / 16u) num_threads = (int)(count / 16u);

    verify_pool_ctx_t ctx;
    ctx.items = items;
    ctx.results = results;
    ctx.count = count;
    memset(ctx.per_thread_valid, 0, sizeof(ctx.per_thread_valid));

    pool_run(num_threads, verify_pool_fn, &ctx);

    size_t total = 0;
    for (int t = 0; t < num_threads; t++) total += ctx.per_thread_valid[t];
    return total;
}
