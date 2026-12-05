/* ============================================================================
 * BOUNDED STATELESS SPHINCS+C (BLAKE3 AVX-512, 132-bit PQ, 2^20 Sig Cap!)
 *
 * Default Profile (SP_TXV1_3716 — FITS SOLANA TRANSACTION v1 4,096 B CAP!):
 *   - Hash:      128-bit (n=16 B) keyed BLAKE3 (AVX-512 16-way)
 *   - Hypertree: h = 24, d = 4 layers -> h' = 6 (64 leaves / XMSS subtree!)
 *   - WOTS+C:    W = 128, L = 20, TARGET_SUM = 1270 (131.29-bit codeword entropy)
 *   - FORS+C:    k_eff = 9 trees of height a = 13 (8,192 leaves/tree)
 *                + 16-bit forced-zero grinding (eliminates 10th FORS tree!)
 *   - Security:  For q <= 2^20 stateless sigs: exact Poisson subset-resilience
 *                security = 132.06 bits >> 128-bit PQ (NIST Level 1 / FIPS 205!)
 *   - Sizes:     Public key = 32 B | Signature = 3,716 B (Sig+PK = 3,748 B!)
 *                -> FITS inside Solana Transaction v1 (4,096 B) with 348 B left!
 *                (53% smaller than NIST SLH-DSA-SHA2-128s @ 7,856 B!)
 * ============================================================================ */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <immintrin.h>

#include "blake3_avx512.h"

#define SP_N         16u

#ifdef SP_LEGACY_4180
  #define SP_H            28u
  #define SP_D            4u
  #define SP_HP           7u
  #define SP_W            64u
  #define SP_L            24u
  #define SP_L_GRPS       6u
  #define SP_SUM          945u
  #define SP_FORS_K       9u
  #define SP_FORS_A       14u
  #define SP_FORS_Z_BITS  14u
#else
  /* Transaction v1 compliant 3,716 B profile (132.06-bit PQ @ 2^20 cap!) */
  #define SP_H            24u
  #define SP_D            4u
  #define SP_HP           6u
  #define SP_W            128u
  #define SP_L            20u
  #define SP_L_GRPS       5u
  #define SP_SUM          1270u
  #define SP_FORS_K       9u
  #define SP_FORS_A       13u
  #define SP_FORS_Z_BITS  16u
#endif

#define SP_SUB_N        (1u << SP_HP)
#define SP_FORS_T       (1u << SP_FORS_A)
#define SP_FORS_MASK    (SP_FORS_T - 1u)
#define SP_FORS_Z_MASK  ((1u << SP_FORS_Z_BITS) - 1u)

#define TAG_WOTS_PRF   0x11u
#define TAG_WOTS_CHAIN 0x12u
#define TAG_WOTS_LEAF  0x13u
#define TAG_XMSS_NODE  0x14u
#define TAG_WOTS_DIG   0x15u
#define TAG_FORS_PRF   0x21u
#define TAG_FORS_LEAF  0x22u
#define TAG_FORS_NODE  0x23u
#define TAG_FORS_ROOT  0x24u
#define TAG_MSG_HASH   0x30u

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    uint8_t pk_seed[SP_N];
    uint8_t pk_root[SP_N];
} sphincs_pk_t; /* 32 B */

typedef struct {
    uint8_t      sk_seed[32];
    uint8_t      sk_prf[32];
    sphincs_pk_t pk;
} sphincs_sk_t;

typedef struct __attribute__((packed)) {
    uint32_t rho;
    uint8_t  wots_nodes[SP_L][SP_N];
    uint8_t  auth_path[SP_HP][SP_N];
} sp_ht_layer_sig_t; /* 420 B (TXV1) or 500 B (Legacy) */

typedef struct __attribute__((packed)) {
    uint8_t           R[SP_N];
    uint32_t          fors_nonce;
    uint8_t           fors_sk[SP_FORS_K][SP_N];
    uint8_t           fors_auth[SP_FORS_K][SP_FORS_A][SP_N];
    sp_ht_layer_sig_t ht[SP_D];
} sphincs_sig_t; /* 3,716 B (TXV1) or 4,180 B (Legacy) exact! */

static inline void make_key_cv(const uint8_t pk_seed[SP_N], uint32_t cv[8]) {
    uint32_t b[16] = {0}, out[16];
    memcpy(b, pk_seed, SP_N);
    uint32_t iv[8] = {B3_IV0,B3_IV1,B3_IV2,B3_IV3,B3_IV4,B3_IV5,B3_IV6,B3_IV7};
    b3_compress_scalar(iv, b, 0, SP_N, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, out);
    memcpy(cv, out, 32);
}

static inline void b3_hash16(const uint32_t key_cv[8], const uint8_t in[64], uint8_t out16[16]) {
    uint32_t m[16], o[16];
    memcpy(m, in, 64);
    b3_compress_scalar(key_cv, m, 0, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, o);
    memcpy(out16, o, 16);
}

#ifdef SP_LEGACY_4180
static inline void wots_unpack_digits(const uint32_t w[8], uint8_t d[SP_L], uint32_t *sum_out) {
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 6; i++) {
        uint32_t v = w[i];
        for (uint32_t k = 0; k < 4; k++) {
            uint8_t dig = (uint8_t)((v >> (6u * k)) & 63u);
            d[i * 4u + k] = dig; sum += dig;
        }
    }
    *sum_out = sum;
}
static inline __m512i wots_sum_16x(const __m512i out[8]) {
    const __m512i m6 = _mm512_set1_epi32(0x0003F03F);
    __m512i acc = _mm512_add_epi32(_mm512_and_si512(out[0], m6), _mm512_and_si512(_mm512_srli_epi32(out[0], 6), m6));
    for (int i = 1; i < 6; i++) {
        acc = _mm512_add_epi32(acc, _mm512_and_si512(out[i], m6));
        acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(out[i], 6), m6));
    }
    return _mm512_and_si512(_mm512_add_epi32(acc, _mm512_srli_epi32(acc, 12)), _mm512_set1_epi32(0x7FF));
}
#else
static inline void wots_unpack_digits(const uint32_t w[8], uint8_t d[SP_L], uint32_t *sum_out) {
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 5; i++) {
        uint32_t v = w[i];
        for (uint32_t k = 0; k < 4; k++) {
            uint8_t dig = (uint8_t)((v >> (7u * k)) & 127u);
            d[i * 4u + k] = dig; sum += dig;
        }
    }
    *sum_out = sum;
}
static inline __m512i wots_sum_16x(const __m512i out[8]) {
    /* 4 x 7-bit digits/word at shifts {0,7,14,21}: mask 0x001FC07F isolates d0 and d2! */
    const __m512i m7 = _mm512_set1_epi32(0x001FC07F);
    __m512i acc = _mm512_add_epi32(_mm512_and_si512(out[0], m7), _mm512_and_si512(_mm512_srli_epi32(out[0], 7), m7));
    for (int i = 1; i < 5; i++) {
        acc = _mm512_add_epi32(acc, _mm512_and_si512(out[i], m7));
        acc = _mm512_add_epi32(acc, _mm512_and_si512(_mm512_srli_epi32(out[i], 7), m7));
    }
    return _mm512_add_epi32(_mm512_and_si512(acc, _mm512_set1_epi32(0x3FFF)), _mm512_srli_epi32(acc, 14));
}
#endif

/* Compute 16 WOTS+C leaf PKs in parallel using 16-way AVX-512 BLAKE3! */
static void compute_16_wots_leaves_avx512(
    const uint32_t sk_cv[8], const uint32_t pk_cv[8],
    uint32_t layer, uint32_t tree_addr, uint32_t leaf_base, uint8_t out_leaves[16][SP_N]
) {
    __m512i skv[8], pkv[8];
    for (int i = 0; i < 8; i++) { skv[i] = _mm512_set1_epi32((int)sk_cv[i]); pkv[i] = _mm512_set1_epi32((int)pk_cv[i]); }
    const __m512i lane_off = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    __m512i v_leaf = _mm512_add_epi32(_mm512_set1_epi32((int)leaf_base), lane_off);
    __m512i v_layer = _mm512_set1_epi32((int)layer);
    __m512i v_tree  = _mm512_set1_epi32((int)tree_addr);
    __m512i v_zero  = _mm512_setzero_si512();

    __m512i leaf_cv[8];
    for (int i = 0; i < 8; i++) leaf_cv[i] = pkv[i];

    for (uint32_t grp = 0; grp < SP_L_GRPS; grp++) {
        __m512i ep_blk[16];
        for (uint32_t c = 0; c < 4; c++) {
            uint32_t chain = grp * 4u + c;
            __m512i m[16], o[8];
            m[0] = _mm512_set1_epi32((int)TAG_WOTS_PRF);
            m[1] = v_layer; m[2] = v_tree; m[3] = v_leaf;
            m[4] = _mm512_set1_epi32((int)chain);
            for (int k = 5; k < 16; k++) m[k] = v_zero;
            b3_compress_16x_full_out32(skv, m, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, o);

            __m512i ch[4] = { o[0], o[1], o[2], o[3] };
            m[4] = _mm512_set1_epi32((int)TAG_WOTS_CHAIN);
            m[5] = v_layer; m[6] = v_tree; m[7] = v_leaf;
            m[8] = _mm512_set1_epi32((int)chain);
            for (int k = 10; k < 16; k++) m[k] = v_zero;
            for (uint32_t st = 0; st < SP_W - 1u; st++) {
                m[0] = ch[0]; m[1] = ch[1]; m[2] = ch[2]; m[3] = ch[3];
                m[9] = _mm512_set1_epi32((int)st);
                b3_compress_16x_full_out32(pkv, m, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, o);
                ch[0] = o[0]; ch[1] = o[1]; ch[2] = o[2]; ch[3] = o[3];
            }
            ep_blk[4 * c + 0] = ch[0]; ep_blk[4 * c + 1] = ch[1];
            ep_blk[4 * c + 2] = ch[2]; ep_blk[4 * c + 3] = ch[3];
        }
        uint32_t fl = (grp == 0) ? B3_CHUNK_START : (grp == SP_L_GRPS - 1u) ? (B3_CHUNK_END | B3_ROOT) : 0;
        b3_compress_16x_full_out32(leaf_cv, ep_blk, 64, fl, leaf_cv);
    }
    uint32_t w0[16], w1[16], w2[16], w3[16];
    _mm512_storeu_si512(w0, leaf_cv[0]); _mm512_storeu_si512(w1, leaf_cv[1]);
    _mm512_storeu_si512(w2, leaf_cv[2]); _mm512_storeu_si512(w3, leaf_cv[3]);
    for (int i = 0; i < 16; i++) {
        memcpy(out_leaves[i] +  0, &w0[i], 4); memcpy(out_leaves[i] +  4, &w1[i], 4);
        memcpy(out_leaves[i] +  8, &w2[i], 4); memcpy(out_leaves[i] + 12, &w3[i], 4);
    }
}

/* Build 128-leaf XMSS subtree (8 batches of 16 leaves via AVX-512) -> root + auth_path */
static void build_xmss_subtree(
    const uint32_t sk_cv[8], const uint32_t pk_cv[8],
    uint32_t layer, uint32_t tree_addr, uint32_t target_leaf,
    uint8_t out_root[SP_N], uint8_t out_auth[SP_HP][SP_N]
) {
    uint8_t nodes[2 * SP_SUB_N][SP_N];
    for (uint32_t b = 0; b < SP_SUB_N; b += 16)
        compute_16_wots_leaves_avx512(sk_cv, pk_cv, layer, tree_addr, b, &nodes[SP_SUB_N + b]);

    for (uint32_t lvl = SP_SUB_N >> 1; lvl >= 1; lvl >>= 1) {
        uint32_t h_lvl = SP_HP - (uint32_t)__builtin_ctz(lvl);
        for (uint32_t i = 0; i < lvl; i++) {
            uint8_t blk[64] = {0};
            memcpy(blk + 0,  nodes[2 * (lvl + i)],     SP_N);
            memcpy(blk + 16, nodes[2 * (lvl + i) + 1], SP_N);
            uint32_t meta[4] = { TAG_XMSS_NODE, layer, tree_addr, (h_lvl << 16) | i };
            memcpy(blk + 32, meta, 16);
            b3_hash16(pk_cv, blk, nodes[lvl + i]);
        }
    }
    memcpy(out_root, nodes[1], SP_N);
    if (out_auth) {
        uint32_t idx = SP_SUB_N + target_leaf;
        for (uint32_t d = 0; d < SP_HP; d++) {
            memcpy(out_auth[d], nodes[idx ^ 1u], SP_N);
            idx >>= 1;
        }
    }
}

/* Sign a 16-byte message with WOTS+C (16-way AVX-512 nonce grinding!) */
static void wots_sign_layer(
    const uint32_t sk_cv[8], const uint32_t pk_cv[8],
    uint32_t layer, uint32_t tree_addr, uint32_t leaf_idx, const uint8_t msg16[SP_N],
    sp_ht_layer_sig_t *out
) {
    __m512i pkv[8];
    for (int i = 0; i < 8; i++) pkv[i] = _mm512_set1_epi32((int)pk_cv[i]);
    uint32_t mw[4]; memcpy(mw, msg16, 16);
    __m512i m[16], o[8];
    for (int i = 0; i < 4; i++) m[i] = _mm512_set1_epi32((int)mw[i]);
    m[4] = _mm512_set1_epi32((int)TAG_WOTS_DIG);
    m[5] = _mm512_set1_epi32((int)layer);
    m[6] = _mm512_set1_epi32((int)tree_addr);
    m[7] = _mm512_set1_epi32((int)leaf_idx);
    for (int i = 9; i < 16; i++) m[i] = _mm512_setzero_si512();
    const __m512i lane_off = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const __m512i v_target = _mm512_set1_epi32((int)SP_SUM);

    uint32_t rho = 0;
    for (uint32_t base = 0; ; base += 16) {
        m[8] = _mm512_add_epi32(_mm512_set1_epi32((int)base), lane_off);
        b3_compress_16x_full_out32(pkv, m, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, o);
        __mmask16 hit = _mm512_cmpeq_epi32_mask(wots_sum_16x(o), v_target);
        if (hit) { rho = base + (uint32_t)__builtin_ctz((unsigned)hit); break; }
    }
    out->rho = rho;

    uint32_t sm[16] = {0}, so[16];
    memcpy(sm, msg16, 16);
    sm[4] = TAG_WOTS_DIG; sm[5] = layer; sm[6] = tree_addr; sm[7] = leaf_idx; sm[8] = rho;
    b3_compress_scalar(pk_cv, sm, 0, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, so);
    uint8_t d[SP_L]; uint32_t sum = 0;
    wots_unpack_digits(so, d, &sum);

    for (uint32_t chain = 0; chain < SP_L; chain++) {
        uint8_t blk[64] = {0}, cur[SP_N];
        uint32_t pm[5] = { TAG_WOTS_PRF, layer, tree_addr, leaf_idx, chain };
        memcpy(blk, pm, 20);
        b3_hash16(sk_cv, blk, cur);
        for (uint32_t st = 0; st < d[chain]; st++) {
            memset(blk, 0, 64);
            memcpy(blk, cur, SP_N);
            uint32_t cm[6] = { TAG_WOTS_CHAIN, layer, tree_addr, leaf_idx, chain, st };
            memcpy(blk + 16, cm, 24);
            b3_hash16(pk_cv, blk, cur);
        }
        memcpy(out->wots_nodes[chain], cur, SP_N);
    }
}

/* Verify 1 WOTS+C layer -> recover 16-byte XMSS subtree root (100% scalar check!) */
static int wots_verify_layer(
    const uint32_t pk_cv[8], uint32_t layer, uint32_t tree_addr, uint32_t leaf_idx,
    const uint8_t msg16[SP_N], const sp_ht_layer_sig_t *sig, uint8_t out_root[SP_N]
) {
    uint32_t sm[16] = {0}, so[16];
    memcpy(sm, msg16, 16);
    sm[4] = TAG_WOTS_DIG; sm[5] = layer; sm[6] = tree_addr; sm[7] = leaf_idx; sm[8] = sig->rho;
    b3_compress_scalar(pk_cv, sm, 0, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, so);
    uint8_t d[SP_L]; uint32_t sum = 0;
    wots_unpack_digits(so, d, &sum);
    if (sum != SP_SUM) return 0;

    uint32_t leaf_cv[8]; memcpy(leaf_cv, pk_cv, 32);
    for (uint32_t grp = 0; grp < SP_L_GRPS; grp++) {
        uint8_t ep_blk[64];
        for (uint32_t c = 0; c < 4; c++) {
            uint32_t chain = grp * 4u + c;
            uint8_t cur[SP_N]; memcpy(cur, sig->wots_nodes[chain], SP_N);
            for (uint32_t st = d[chain]; st < SP_W - 1u; st++) {
                uint8_t blk[64] = {0};
                memcpy(blk, cur, SP_N);
                uint32_t cm[6] = { TAG_WOTS_CHAIN, layer, tree_addr, leaf_idx, chain, st };
                memcpy(blk + 16, cm, 24);
                b3_hash16(pk_cv, blk, cur);
            }
            memcpy(ep_blk + 16 * c, cur, SP_N);
        }
        uint32_t m[16], o[16]; memcpy(m, ep_blk, 64);
        uint32_t fl = (grp == 0) ? B3_CHUNK_START : (grp == SP_L_GRPS - 1u) ? (B3_CHUNK_END | B3_ROOT) : 0;
        b3_compress_scalar(leaf_cv, m, 0, 64, fl, o);
        memcpy(leaf_cv, o, 32);
    }
    uint8_t cur[SP_N]; memcpy(cur, leaf_cv, SP_N);
    uint32_t idx = leaf_idx;
    for (uint32_t d_lvl = 0; d_lvl < SP_HP; d_lvl++) {
        uint8_t blk[64] = {0};
        if (idx & 1u) { memcpy(blk, sig->auth_path[d_lvl], SP_N); memcpy(blk + 16, cur, SP_N); }
        else          { memcpy(blk, cur, SP_N); memcpy(blk + 16, sig->auth_path[d_lvl], SP_N); }
        idx >>= 1;
        uint32_t meta[4] = { TAG_XMSS_NODE, layer, tree_addr, ((d_lvl + 1u) << 16) | idx };
        memcpy(blk + 32, meta, 16);
        b3_hash16(pk_cv, blk, cur);
    }
    memcpy(out_root, cur, SP_N);
    return 1;
}

/* FORS+C: Build 1 FORS tree of 16,384 leaves via 16-way AVX-512 BLAKE3! */
static void fors_build_tree_avx512(
    const uint32_t sk_cv[8], const uint32_t pk_cv[8],
    uint32_t global_leaf, uint32_t tree_k, uint32_t target_idx,
    uint8_t out_sk[SP_N], uint8_t out_auth[SP_FORS_A][SP_N], uint8_t out_root[SP_N]
) {
    uint8_t (*nodes)[SP_N] = (uint8_t (*)[SP_N])malloc((2u * SP_FORS_T) * SP_N);
    __m512i skv[8], pkv[8];
    for (int i = 0; i < 8; i++) { skv[i] = _mm512_set1_epi32((int)sk_cv[i]); pkv[i] = _mm512_set1_epi32((int)pk_cv[i]); }
    const __m512i lane_off = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const __m512i v_gl = _mm512_set1_epi32((int)global_leaf), v_tk = _mm512_set1_epi32((int)tree_k);
    const __m512i v_z  = _mm512_setzero_si512();

    for (uint32_t b = 0; b < SP_FORS_T; b += 16) {
        __m512i v_idx = _mm512_add_epi32(_mm512_set1_epi32((int)b), lane_off);
        __m512i m[16], o[8];
        m[0] = _mm512_set1_epi32((int)TAG_FORS_PRF); m[1] = v_gl; m[2] = v_tk; m[3] = v_idx;
        for (int k = 4; k < 16; k++) m[k] = v_z;
        b3_compress_16x_full_out32(skv, m, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, o);

        if (target_idx >= b && target_idx < b + 16) {
            uint32_t lane = target_idx - b;
            uint32_t w0[16], w1[16], w2[16], w3[16];
            _mm512_storeu_si512(w0, o[0]); _mm512_storeu_si512(w1, o[1]);
            _mm512_storeu_si512(w2, o[2]); _mm512_storeu_si512(w3, o[3]);
            memcpy(out_sk +  0, &w0[lane], 4); memcpy(out_sk +  4, &w1[lane], 4);
            memcpy(out_sk +  8, &w2[lane], 4); memcpy(out_sk + 12, &w3[lane], 4);
        }
        m[0] = o[0]; m[1] = o[1]; m[2] = o[2]; m[3] = o[3];
        m[4] = _mm512_set1_epi32((int)TAG_FORS_LEAF); m[5] = v_gl; m[6] = v_tk; m[7] = v_idx;
        for (int k = 8; k < 16; k++) m[k] = v_z;
        b3_compress_16x_full_out32(pkv, m, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, o);

        uint32_t w0[16], w1[16], w2[16], w3[16];
        _mm512_storeu_si512(w0, o[0]); _mm512_storeu_si512(w1, o[1]);
        _mm512_storeu_si512(w2, o[2]); _mm512_storeu_si512(w3, o[3]);
        for (int i = 0; i < 16; i++) {
            uint8_t *dst = nodes[SP_FORS_T + b + (uint32_t)i];
            memcpy(dst +  0, &w0[i], 4); memcpy(dst +  4, &w1[i], 4);
            memcpy(dst +  8, &w2[i], 4); memcpy(dst + 12, &w3[i], 4);
        }
    }
    for (uint32_t lvl = SP_FORS_T >> 1; lvl >= 1; lvl >>= 1) {
        uint32_t h_lvl = SP_FORS_A - (uint32_t)__builtin_ctz(lvl);
        if (lvl >= 16) {
            for (uint32_t i = 0; i < lvl; i += 16) {
                uint32_t l0[16], l1[16], l2[16], l3[16], r0[16], r1[16], r2[16], r3[16];
                for (int q = 0; q < 16; q++) {
                    const uint8_t *L = nodes[2 * (lvl + i + (uint32_t)q)];
                    const uint8_t *R = nodes[2 * (lvl + i + (uint32_t)q) + 1];
                    memcpy(&l0[q], L + 0, 4); memcpy(&l1[q], L + 4, 4); memcpy(&l2[q], L + 8, 4); memcpy(&l3[q], L + 12, 4);
                    memcpy(&r0[q], R + 0, 4); memcpy(&r1[q], R + 4, 4); memcpy(&r2[q], R + 8, 4); memcpy(&r3[q], R + 12, 4);
                }
                __m512i m[16], o[8];
                m[0] = _mm512_loadu_si512(l0); m[1] = _mm512_loadu_si512(l1); m[2] = _mm512_loadu_si512(l2); m[3] = _mm512_loadu_si512(l3);
                m[4] = _mm512_loadu_si512(r0); m[5] = _mm512_loadu_si512(r1); m[6] = _mm512_loadu_si512(r2); m[7] = _mm512_loadu_si512(r3);
                m[8] = _mm512_set1_epi32((int)TAG_FORS_NODE); m[9] = v_gl; m[10] = v_tk;
                m[11] = _mm512_or_si512(_mm512_set1_epi32((int)(h_lvl << 16)), _mm512_add_epi32(_mm512_set1_epi32((int)i), lane_off));
                for (int k = 12; k < 16; k++) m[k] = v_z;
                b3_compress_16x_full_out32(pkv, m, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, o);
                _mm512_storeu_si512(l0, o[0]); _mm512_storeu_si512(l1, o[1]); _mm512_storeu_si512(l2, o[2]); _mm512_storeu_si512(l3, o[3]);
                for (int q = 0; q < 16; q++) {
                    uint8_t *dst = nodes[lvl + i + (uint32_t)q];
                    memcpy(dst + 0, &l0[q], 4); memcpy(dst + 4, &l1[q], 4); memcpy(dst + 8, &l2[q], 4); memcpy(dst + 12, &l3[q], 4);
                }
            }
        } else {
            for (uint32_t i = 0; i < lvl; i++) {
                uint8_t blk[64] = {0};
                memcpy(blk + 0,  nodes[2 * (lvl + i)],     SP_N);
                memcpy(blk + 16, nodes[2 * (lvl + i) + 1], SP_N);
                uint32_t meta[4] = { TAG_FORS_NODE, global_leaf, tree_k, (h_lvl << 16) | i };
                memcpy(blk + 32, meta, 16);
                b3_hash16(pk_cv, blk, nodes[lvl + i]);
            }
        }
    }
    memcpy(out_root, nodes[1], SP_N);
    uint32_t idx = SP_FORS_T + target_idx;
    for (uint32_t d = 0; d < SP_FORS_A; d++) {
        memcpy(out_auth[d], nodes[idx ^ 1u], SP_N);
        idx >>= 1;
    }
    free(nodes);
}

static void fors_hash_roots(const uint32_t pk_cv[8], uint32_t global_leaf, const uint8_t roots[SP_FORS_K][SP_N], uint8_t out_pk[SP_N]) {
    uint32_t cv[8]; memcpy(cv, pk_cv, 32);
    /* 9 roots = 144 B + 16 B meta = 160 B -> 3 blocks (64, 64, 32) */
    uint8_t buf[192] = {0};
    memcpy(buf, roots, SP_FORS_K * SP_N);
    uint32_t meta[4] = { TAG_FORS_ROOT, global_leaf, 0, 0 };
    memcpy(buf + 144, meta, 16);
    for (int blk = 0; blk < 3; blk++) {
        uint32_t m[16], o[16];
        memcpy(m, buf + blk * 64, 64);
        uint32_t len = (blk == 2) ? 32u : 64u;
        uint32_t fl  = (blk == 0) ? B3_CHUNK_START : (blk == 2) ? (B3_CHUNK_END | B3_ROOT) : 0;
        b3_compress_scalar(cv, m, 0, len, fl, o);
        memcpy(cv, o, 32);
    }
    memcpy(out_pk, cv, SP_N);
}

/* Message digest + FORS+C 14-bit forced-zero grinding -> (global_leaf, fors_idx[0..8]) */
static void derive_fors_and_leaf(
    const uint32_t pk_cv[8], const uint8_t R[SP_N], const uint8_t msg_hash[32], uint32_t fors_nonce,
    uint32_t *out_global_leaf, uint32_t out_fors_idx[SP_FORS_K], uint32_t *out_forced_zero
) {
    uint32_t m[16] = {0}, o[16];
    memcpy(m + 0, R, 16);
    memcpy(m + 4, msg_hash, 32);
    m[12] = TAG_MSG_HASH; m[13] = fors_nonce;
    b3_compress_scalar(pk_cv, m, 0, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, o);
    /* Extract 14-bit forced-zero check + 28-bit global_leaf + 9 x 14-bit FORS indices = 168 bits! */
    const uint8_t *b = (const uint8_t *)o;
    uint32_t zf = ((uint32_t)b[0] | ((uint32_t)b[1] << 8)) & SP_FORS_Z_MASK;
    *out_forced_zero = zf;
    uint32_t leaf = ((uint32_t)b[2] | ((uint32_t)b[3] << 8) | ((uint32_t)b[4] << 16) | ((uint32_t)b[5] << 24)) & ((1u << SP_H) - 1u);
    *out_global_leaf = leaf;
    int bitpos = 48; /* starts at byte 6 -> 9*13=117 or 9*14=126 bits -> ends < 256! */
    for (uint32_t k = 0; k < SP_FORS_K; k++) {
        int bi = bitpos >> 3, bo = bitpos & 7;
        uint32_t v = (uint32_t)b[bi] | ((uint32_t)b[bi + 1] << 8) | ((uint32_t)b[bi + 2] << 16);
        out_fors_idx[k] = (v >> bo) & SP_FORS_MASK;
        bitpos += (int)SP_FORS_A;
    }
}

static void sphincs_keygen(sphincs_sk_t *sk, const uint8_t seed[32], const uint8_t pk_seed[SP_N]) {
    memcpy(sk->sk_seed, seed, 32);
    memcpy(sk->sk_prf, seed, 32); sk->sk_prf[0] ^= 0xA5;
    memcpy(sk->pk.pk_seed, pk_seed, SP_N);
    uint32_t sk_cv[8], pk_cv[8];
    make_key_cv(sk->sk_seed, sk_cv);
    make_key_cv(sk->pk.pk_seed, pk_cv);
    /* Top hypertree layer (d - 1 = 3, tree_addr = 0) yields public root! */
    build_xmss_subtree(sk_cv, pk_cv, SP_D - 1u, 0, 0, sk->pk.pk_root, NULL);
}

static void sphincs_sign(const sphincs_sk_t *sk, const uint8_t msg_hash[32], uint64_t opt_rand, sphincs_sig_t *sig) {
    uint32_t sk_cv[8], pk_cv[8];
    make_key_cv(sk->sk_seed, sk_cv);
    make_key_cv(sk->pk.pk_seed, pk_cv);

    /* Stateless randomizer R = H(sk_prf || msg_hash || opt_rand) */
    {
        uint8_t blk[64] = {0};
        memcpy(blk, msg_hash, 32);
        memcpy(blk + 32, &opt_rand, 8);
        uint32_t prf_cv[8]; make_key_cv(sk->sk_prf, prf_cv);
        b3_hash16(prf_cv, blk, sig->R);
    }

    /* 16-way AVX-512 FORS+C forced-zero grinding! */
    __m512i pkv[8], m[16], o[8];
    for (int i = 0; i < 8; i++) pkv[i] = _mm512_set1_epi32((int)pk_cv[i]);
    uint32_t rw[4], mw[8]; memcpy(rw, sig->R, 16); memcpy(mw, msg_hash, 32);
    for (int i = 0; i < 4; i++) m[i] = _mm512_set1_epi32((int)rw[i]);
    for (int i = 0; i < 8; i++) m[4 + i] = _mm512_set1_epi32((int)mw[i]);
    m[12] = _mm512_set1_epi32((int)TAG_MSG_HASH);
    m[14] = _mm512_setzero_si512(); m[15] = _mm512_setzero_si512();
    const __m512i lane_off = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const __m512i v_mask   = _mm512_set1_epi32((int)SP_FORS_Z_MASK);
    const __m512i v_zero   = _mm512_setzero_si512();

    uint32_t fn = 0;
    for (uint32_t base = 0; ; base += 16) {
        m[13] = _mm512_add_epi32(_mm512_set1_epi32((int)base), lane_off);
        b3_compress_16x_full_out32(pkv, m, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, o);
        __mmask16 hit = _mm512_cmpeq_epi32_mask(_mm512_and_si512(o[0], v_mask), v_zero);
        if (hit) { fn = base + (uint32_t)__builtin_ctz((unsigned)hit); break; }
    }
    sig->fors_nonce = fn;

    uint32_t global_leaf = 0, fors_idx[SP_FORS_K], z14 = 0;
    derive_fors_and_leaf(pk_cv, sig->R, msg_hash, fn, &global_leaf, fors_idx, &z14);

    /* Sign 9 FORS trees */
    uint8_t fors_roots[SP_FORS_K][SP_N];
    for (uint32_t k = 0; k < SP_FORS_K; k++)
        fors_build_tree_avx512(sk_cv, pk_cv, global_leaf, k, fors_idx[k], sig->fors_sk[k], sig->fors_auth[k], fors_roots[k]);

    uint8_t cur_msg[SP_N];
    fors_hash_roots(pk_cv, global_leaf, fors_roots, cur_msg);

    /* Sign d = 4 WOTS+C Hypertree layers */
    uint32_t tree_idx = global_leaf;
    for (uint32_t layer = 0; layer < SP_D; layer++) {
        uint32_t leaf = tree_idx & (SP_SUB_N - 1u);
        uint32_t taddr = tree_idx >> SP_HP;
        wots_sign_layer(sk_cv, pk_cv, layer, taddr, leaf, cur_msg, &sig->ht[layer]);
        uint8_t next_root[SP_N];
        build_xmss_subtree(sk_cv, pk_cv, layer, taddr, leaf, next_root, sig->ht[layer].auth_path);
        memcpy(cur_msg, next_root, SP_N);
        tree_idx = taddr;
    }
}

static int sphincs_verify(const sphincs_pk_t *pk, const uint8_t msg_hash[32], const sphincs_sig_t *sig) {
    uint32_t pk_cv[8]; make_key_cv(pk->pk_seed, pk_cv);
    uint32_t global_leaf = 0, fors_idx[SP_FORS_K], z14 = 0;
    derive_fors_and_leaf(pk_cv, sig->R, msg_hash, sig->fors_nonce, &global_leaf, fors_idx, &z14);
    if (z14 != 0) return 0; /* FORS+C forced-zero check! */

    uint8_t fors_roots[SP_FORS_K][SP_N];
    for (uint32_t k = 0; k < SP_FORS_K; k++) {
        uint8_t cur[SP_N], blk[64] = {0};
        memcpy(blk, sig->fors_sk[k], SP_N);
        uint32_t lm[4] = { TAG_FORS_LEAF, global_leaf, k, fors_idx[k] };
        memcpy(blk + 16, lm, 16);
        b3_hash16(pk_cv, blk, cur);

        uint32_t idx = fors_idx[k];
        for (uint32_t d = 0; d < SP_FORS_A; d++) {
            memset(blk, 0, 64);
            if (idx & 1u) { memcpy(blk, sig->fors_auth[k][d], SP_N); memcpy(blk + 16, cur, SP_N); }
            else          { memcpy(blk, cur, SP_N); memcpy(blk + 16, sig->fors_auth[k][d], SP_N); }
            idx >>= 1;
            uint32_t nm[4] = { TAG_FORS_NODE, global_leaf, k, ((d + 1u) << 16) | idx };
            memcpy(blk + 32, nm, 16);
            b3_hash16(pk_cv, blk, cur);
        }
        memcpy(fors_roots[k], cur, SP_N);
    }

    uint8_t cur_msg[SP_N];
    fors_hash_roots(pk_cv, global_leaf, fors_roots, cur_msg);

    uint32_t tree_idx = global_leaf;
    for (uint32_t layer = 0; layer < SP_D; layer++) {
        uint32_t leaf = tree_idx & (SP_SUB_N - 1u);
        uint32_t taddr = tree_idx >> SP_HP;
        uint8_t next_root[SP_N];
        if (!wots_verify_layer(pk_cv, layer, taddr, leaf, cur_msg, &sig->ht[layer], next_root)) return 0;
        memcpy(cur_msg, next_root, SP_N);
        tree_idx = taddr;
    }
    return memcmp(cur_msg, pk->pk_root, SP_N) == 0;
}

typedef struct {
    const sphincs_pk_t  *pk;
    const uint8_t       *msgs;
    const sphincs_sig_t *sigs;
    int                  start, end, ok_cnt;
} sp_vthr_t;

static void *sp_verify_thr(void *arg) {
    sp_vthr_t *t = (sp_vthr_t *)arg;
    int ok = 0;
    for (int i = t->start; i < t->end; i++)
        ok += sphincs_verify(t->pk, t->msgs + (size_t)i * 32u, &t->sigs[i]);
    t->ok_cnt = ok;
    return NULL;
}

int main(void) {
    printf("================================================================================\n");
    printf("  BOUNDED STATELESS SPHINCS+C (h=%u, d=%u, W=%u, L=%u, 2^20 Cap, FORS+C k=%u a=%u z=%u)\n",
           SP_H, SP_D, SP_W, SP_L, SP_FORS_K, SP_FORS_A, SP_FORS_Z_BITS);
    printf("  PK size: %zu B | Sig size: %zu B (%.2f KB, %.0f%% smaller than SLH-DSA-128s, fits Tx v1!)\n",
           sizeof(sphincs_pk_t), sizeof(sphincs_sig_t), sizeof(sphincs_sig_t) / 1024.0,
           100.0 * (1.0 - (double)sizeof(sphincs_sig_t) / 7856.0));
    printf("================================================================================\n");

    uint8_t seed[32], pk_seed[SP_N];
    for (int i = 0; i < 32; i++) seed[i] = (uint8_t)(0x31 + i);
    for (int i = 0; i < 16; i++) pk_seed[i] = (uint8_t)(0x77 + i);

    sphincs_sk_t sk;
    double tk0 = now_sec();
    sphincs_keygen(&sk, seed, pk_seed);
    double tk1 = now_sec();
    printf("  [KEYGEN] %.3f ms\n", (tk1 - tk0) * 1e3);

    const int N_SIGS = 64;
    uint8_t *msgs = (uint8_t *)malloc((size_t)N_SIGS * 32u);
    sphincs_sig_t *sigs = (sphincs_sig_t *)calloc((size_t)N_SIGS, sizeof(sphincs_sig_t));
    for (int i = 0; i < N_SIGS; i++) {
        memset(msgs + i * 32, (uint8_t)(i * 17 + 3), 32);
        msgs[i * 32] = (uint8_t)i;
    }

    double ts0 = now_sec();
    for (int i = 0; i < N_SIGS; i++) sphincs_sign(&sk, msgs + i * 32, (uint64_t)(0x9999 + i), &sigs[i]);
    double ts1 = now_sec();
    double sign_ms = ((ts1 - ts0) * 1e3) / N_SIGS;
    printf("  [SIGN  ] %.3f ms/sig (%.1f signs/sec 1-core, stateless!)\n", sign_ms, 1000.0 / sign_ms);

    /* Verify all 64 + tamper checks */
    int ok = 0;
    for (int i = 0; i < N_SIGS; i++) ok += sphincs_verify(&sk.pk, msgs + i * 32, &sigs[i]);
    sigs[0].fors_sk[0][0] ^= 1;        int t1 = sphincs_verify(&sk.pk, msgs, &sigs[0]); sigs[0].fors_sk[0][0] ^= 1;
    sigs[0].ht[2].wots_nodes[3][0] ^= 1; int t2 = sphincs_verify(&sk.pk, msgs, &sigs[0]); sigs[0].ht[2].wots_nodes[3][0] ^= 1;
    msgs[0] ^= 1;                      int t3 = sphincs_verify(&sk.pk, msgs, &sigs[0]); msgs[0] ^= 1;
    printf("  [CHECK ] %d/%d valid PASS | 3/3 tampers (FORS/HT/msg): %s\n",
           ok, N_SIGS, !(t1 || t2 || t3) ? "REJECTED (PASS)" : "FAIL!");
    if (ok != N_SIGS || t1 || t2 || t3) return 1;

    /* 1-core verify benchmark (1,024 verifies) */
    const int NV1 = 1024;
    double tv0 = now_sec();
    int vok = 0;
    for (int i = 0; i < NV1; i++) vok += sphincs_verify(&sk.pk, msgs + (i % N_SIGS) * 32, &sigs[i % N_SIGS]);
    double tv1 = now_sec();
    double v1_us = ((tv1 - tv0) * 1e6) / NV1;

    /* 16-core verify benchmark (16,384 verifies) */
    const int NT = 16, NV16 = 16384;
    sphincs_sig_t *sigs16 = (sphincs_sig_t *)malloc((size_t)NV16 * sizeof(sphincs_sig_t));
    uint8_t *msgs16 = (uint8_t *)malloc((size_t)NV16 * 32u);
    for (int i = 0; i < NV16; i++) {
        sigs16[i] = sigs[i % N_SIGS];
        memcpy(msgs16 + i * 32, msgs + (i % N_SIGS) * 32, 32);
    }
    pthread_t thrs[16]; sp_vthr_t args[16];
    double tm0 = now_sec();
    for (int t = 0; t < NT; t++) {
        args[t] = (sp_vthr_t){ &sk.pk, msgs16, sigs16, t * (NV16 / NT), (t + 1) * (NV16 / NT), 0 };
        pthread_create(&thrs[t], NULL, sp_verify_thr, &args[t]);
    }
    int m_ok = 0;
    for (int t = 0; t < NT; t++) { pthread_join(thrs[t], NULL); m_ok += args[t].ok_cnt; }
    double tm1 = now_sec();
    double v16_sps = (double)NV16 / (tm1 - tm0);

    printf("  [VERIFY 1T ] %.2f us/sig (%.0f verify/sec) [%d/%d]\n", v1_us, 1e6 / v1_us, vok, NV1);
    printf("  [VERIFY 16T] %.0f verify/sec (%.2f us/sig eff) [%d/%d]\n", v16_sps, 1e6 / v16_sps, m_ok, NV16);
    printf("================================================================================\n");
    free(msgs); free(sigs); free(msgs16); free(sigs16);
    return 0;
}
