/* ============================================================================
 * EXP 1: ULTRAFOLD-STYLE 2-CCD DISTRIBUTED ADDITIVE-NTT COMMITMENT & FRI OPENING
 *        VS SERIAL-EQUIVALENT GLOBAL ENCODING (RYZEN 9 9950X, CCD0 vs CCD1)
 *
 *   Compares three bit-for-bit equivalent global PCS engines on identical inputs,
 *   canonical binary basis (GF(2^16) GFNI Cantor/LCH additive NTT), and coins:
 *     1. Serial Global Reference (16-core monolithic)
 *     2. Schedule A: UltraFold-Bailey 2-CCD (j = 2u + w, general-P schedule:
 *          local top-k NTT -> 1 bulk exchange [4S(1-1/P)] -> local bottom-p NTT
 *          -> local interleaved Merkle subtrees -> 100% local FRI folds & opens)
 *     3. Schedule B: Early-Exchange 2-CCD (j = (w<<k)|u, P=2 control:
 *          1 raw coeff exchange [1.0*S] -> zero-DRAM coset NTT -> local Merkle
 *          & 100% local FRI folds & opens)
 *
 *   Two workload geometries (-DUF_MODE=1 or 2):
 *     - UF_MODE=1 (Mithril §14 spec): W=2 x B=8192 (N=16,384), 1 x 64B state/perm
 *         -> 1 MiB raw input, 4 MiB Rate-1/4 codeword (LOG_K=14, LOG_RS=16, 1 chunk=64B)
 *     - UF_MODE=2 (Full Phase 1 16K): W=2 x B=8192 (N=16,384), 12 x 64B states/perm
 *         -> 12 MiB raw input, 48 MiB Rate-1/4 codeword (LOG_K=14, LOG_RS=16, 6 chunks=768B)
 * ============================================================================ */
#define _GNU_SOURCE
#ifndef UF_MODE
#define UF_MODE 1
#endif

#define N_HASHES          16384u
#define LOG_HASHES        14
#define LOG_INTERLEAVE    4
#define LOG_RATE          2
#define Q_COSET_PTS       4096
#define QROM_DIGEST_BYTES 32
#define MAX_QUERIES       256
#define GROSTL_CORE_ONLY

#include "../binius_gpu/grostl_binius_v6.c"
#include "../binius_gpu/qg_grostl_primitives.h"
#include "../binius_gpu/qg_gf256_qrom.h"
#include <sys/resource.h>

#if UF_MODE == 1
  /* 64 B per coeff = 32 GF(2^16) symbols -> stored in 1 chunk's lower 32B of lo/hi (64B/coeff)
   * To reuse our 64-lane AVX-512 gfni_bfly_64x at full width, we pack 2 adjacent 32-lane halves
   * or run 1 full 128B chunk with 64B payload + 0-pad? Even cleaner: 1 chunk of 64B = 32 GF(2^16)
   * lanes using 256-bit AVX-512 (or 1 chunk = 128B = 2 x 64B states at N_K=8192? No, keep N_K=16,384
   * exact so LOG_K=14, LOG_RS=16!). Let's use exact 64B/coeff via __m256i GFNI 32-lane butterfly! */
  #define UF_CHUNKS      1
  #define UF_COEFF_BYTES 64u
  #define UF_LEAF_BYTES  128u   /* 2 points x 64 B */
  #define UF_MODE_NAME   "Mode 1 (Mithril §14: 1x64B state, 1 MiB raw -> 4 MiB RS16)"
#else
  #define UF_CHUNKS      6      /* 6 chunks x 128 B = 768 B/coeff -> 12 MiB raw -> 48 MiB RS16 */
  #define UF_COEFF_BYTES 768u
  #define UF_LEAF_BYTES  1536u  /* 2 points x 768 B */
  #define UF_MODE_NAME   "Mode 2 (Full Phase1 16K: 12x64B states, 12 MiB raw -> 48 MiB RS16)"
#endif

#define UF_N_K         16384u
#define UF_LOG_K       14
#define UF_N_RS        65536u
#define UF_LOG_RS      16
#define UF_N_LEAVES0   32768u
#define UF_HALF_K      8192u
#define UF_HALF_LEAVES 16384u
#define UF_N_COSETS    16u
#define UF_FRI_ROUNDS  4
#define UF_N_QUERIES   156

static const uint32_t UF_FRI_LEAVES[UF_FRI_ROUNDS] = { 8192u, 2048u, 512u, 128u };
static const int      UF_FRI_DEPTH[UF_FRI_ROUNDS]  = { 13, 11, 9, 7 };

static inline void *uf_alloc64(size_t sz) {
    void *p = NULL;
    if (posix_memalign(&p, 64, (sz + 63u) & ~63ULL) != 0) abort();
    memset(p, 0, sz);
    return p;
}

static inline int cmp_dbl_uf(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

/* 32-lane GF(2^16) GFNI butterfly for Mode 1 (exact 64B = 32B lo + 32B hi per point!) */
static inline void gfni_bfly_32x(
    __m256i *ul, __m256i *uh, __m256i *vl, __m256i *vh,
    __m256i w0, __m256i w1c, __m256i w1, __m256i wsum
) {
    __m256i v_lo = *vl, v_hi = *vh;
    __m256i p0 = _mm256_gf2p8mul_epi8(v_lo, w0);
    __m256i p1 = _mm256_gf2p8mul_epi8(v_hi, w1c);
    __m256i pm = _mm256_gf2p8mul_epi8(_mm256_xor_si256(v_lo, v_hi), wsum);
    __m256i p2 = _mm256_gf2p8mul_epi8(v_hi, w1);
    __m256i u_lo = _mm256_xor_si256(*ul, _mm256_xor_si256(p0, p1));
    __m256i u_hi = _mm256_xor_si256(*uh, _mm256_xor_si256(pm, _mm256_xor_si256(p0, p2)));
    *ul = u_lo; *uh = u_hi;
    *vl = _mm256_xor_si256(u_lo, v_lo);
    *vh = _mm256_xor_si256(u_hi, v_hi);
}

static inline void gfni_madd_32x(
    __m256i *al, __m256i *ah, __m256i bl, __m256i bh,
    __m256i w0, __m256i w1c, __m256i w1, __m256i wsum
) {
    __m256i p0 = _mm256_gf2p8mul_epi8(bl, w0);
    __m256i p1 = _mm256_gf2p8mul_epi8(bh, w1c);
    __m256i pm = _mm256_gf2p8mul_epi8(_mm256_xor_si256(bl, bh), wsum);
    __m256i p2 = _mm256_gf2p8mul_epi8(bh, w1);
    *al = _mm256_xor_si256(*al, _mm256_xor_si256(p0, p1));
    *ah = _mm256_xor_si256(*ah, _mm256_xor_si256(pm, _mm256_xor_si256(p0, p2)));
}

/* Scalar BLAKE3 leaf & parent helpers (matching 16-way SIMD bit-for-bit!) */
static inline void uf_b3_parent(const uint8_t l[32], const uint8_t r[32], uint8_t out[32]) {
    b3_hash_parent_scalar(l, r, out);
}

static inline void uf_b3_hash_leaf0_scalar(const uint8_t leaf[UF_LEAF_BYTES], uint8_t out[32]) {
    uint32_t cv[8] = { B3_IV0, B3_IV1, B3_IV2, B3_IV3, B3_IV4, B3_IV5, B3_IV6, B3_IV7 };
    uint32_t out16[16];
    const int n_blks = (int)(UF_LEAF_BYTES / 64u);
    for (int b = 0; b < n_blks; b++) {
        uint32_t fl = (b == 0 ? B3_CHUNK_START : 0u) | (b == n_blks - 1 ? (B3_CHUNK_END | B3_ROOT) : 0u);
        uint32_t m[16]; memcpy(m, leaf + (size_t)b * 64u, 64);
        b3_compress_scalar(cv, m, 0, 64, fl, out16);
        memcpy(cv, out16, 32);
    }
    memcpy(out, cv, 32);
}

static inline void uf_b3_hash_fri_leaf(const gf256_t fl[4], uint8_t out[32]) {
    uint32_t cv[8] = { B3_IV0, B3_IV1, B3_IV2, B3_IV3, B3_IV4, B3_IV5, B3_IV6, B3_IV7 };
    uint32_t out16[16], m0[16], m1[16];
    memcpy(m0, &fl[0], 64); memcpy(m1, &fl[2], 64);
    b3_compress_scalar(cv, m0, 0, 64, B3_CHUNK_START, out16); memcpy(cv, out16, 32);
    b3_compress_scalar(cv, m1, 0, 64, B3_CHUNK_END | B3_ROOT, out16); memcpy(cv, out16, 32);
    memcpy(out, cv, 32);
}

static inline gf256_t uf_fri_fold_pair(gf256_t f0, gf256_t f1, int ri, uint32_t pair_idx, gf256_t z) {
    gf128_t w = iota16_gf128(g_what_flat[ri][pair_idx]);
    gf256_t p_odd  = gf256_add(f0, f1);
    gf256_t p_even = gf256_add(f0, gf256_mul_base(p_odd, w));
    return gf256_add(p_even, gf256_mul(z, gf256_add(p_even, p_odd)));
}

/* Build a binary Merkle tree from leaves[0..n_leaves-1] into 1-indexed tree[1..2*n_leaves-1] */
static void uf_build_tree_range(uint8_t (*tree)[32], uint32_t n_leaves, uint32_t leaf_base, uint32_t count) {
    uint32_t lvl_off = n_leaves >> 1, base_i = leaf_base >> 1, cnt = count >> 1;
    while (cnt >= 1) {
        if (cnt >= 16)
            for (uint32_t i = 0; i < cnt; i += 16)
                b3_hash_parents_16x(tree + 2u * (lvl_off + base_i + i), tree + lvl_off + base_i + i);
        else
            for (uint32_t i = 0; i < cnt; i++)
                uf_b3_parent(tree[2u * (lvl_off + base_i + i)], tree[2u * (lvl_off + base_i + i) + 1u], tree[lvl_off + base_i + i]);
        lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
    }
}

static int uf_verify_path(const uint8_t lh[32], uint32_t idx, const uint8_t (*path)[32], int depth, const uint8_t root[32]) {
    uint8_t cur[32]; memcpy(cur, lh, 32);
    for (int d = 0; d < depth; d++) {
        uint8_t nxt[32];
        if ((idx >> d) & 1u) uf_b3_parent(path[d], cur, nxt);
        else                 uf_b3_parent(cur, path[d], nxt);
        memcpy(cur, nxt, 32);
    }
    return memcmp(cur, root, 32) == 0;
}

/* ==================== UNIFIED POLY STORAGE (SO-A GF(2^16) LO/HI) ==================== */
#if UF_MODE == 1
typedef __m256i uf_vec_t;
#else
typedef __m512i uf_vec_t;
#endif

typedef struct {
    uf_vec_t *lo[UF_CHUNKS];
    uf_vec_t *hi[UF_CHUNKS];
} uf_poly_t;

/* Evaluate one 4096-pt coset `cid` (top 14 levels: 13..0) from full coeff array `P[0..16383]` */
static void uf_eval_full_coset(
    const uf_vec_t *plo, const uf_vec_t *phi, uint32_t cid,
    uf_vec_t *blo, uf_vec_t *bhi
) {
    const uint32_t x_base = cid << 12;
    const uint16_t c13 = g_what_flat[13][x_base >> 14] ^ (uint16_t)((cid >> 1) & 1u);
    const uint16_t c12 = g_what_flat[12][x_base >> 13] ^ (uint16_t)(cid & 1u);
    const uint16_t c12_13 = gf16_mul_s(c12, c13);
    const gfni_tw_t t1 = make_gfni_tw(c12), t2 = make_gfni_tw(c13), t3 = make_gfni_tw(c12_13);
#if UF_MODE == 1
    __m256i v10 = _mm256_set1_epi8((char)t1.w0), v1c = _mm256_set1_epi8((char)t1.w1c), v11 = _mm256_set1_epi8((char)t1.w1), v1s = _mm256_set1_epi8((char)t1.wsum);
    __m256i v20 = _mm256_set1_epi8((char)t2.w0), v2c = _mm256_set1_epi8((char)t2.w1c), v21 = _mm256_set1_epi8((char)t2.w1), v2s = _mm256_set1_epi8((char)t2.wsum);
    __m256i v30 = _mm256_set1_epi8((char)t3.w0), v3c = _mm256_set1_epi8((char)t3.w1c), v31 = _mm256_set1_epi8((char)t3.w1), v3s = _mm256_set1_epi8((char)t3.wsum);
    for (uint32_t j = 0; j < 4096; j++) {
        __m256i al = plo[j], ah = phi[j];
        if (c12)    gfni_madd_32x(&al, &ah, plo[j + 4096], phi[j + 4096], v10, v1c, v11, v1s);
        if (c13)    gfni_madd_32x(&al, &ah, plo[j + 8192], phi[j + 8192], v20, v2c, v21, v2s);
        if (c12_13) gfni_madd_32x(&al, &ah, plo[j + 12288], phi[j + 12288], v30, v3c, v31, v3s);
        blo[j] = al; bhi[j] = ah;
    }
    for (int i = 11; i >= 0; i--) {
        uint32_t half = 1u << i, stride = half << 1;
        for (uint32_t blk = 0; blk < 4096; blk += stride) {
            gfni_tw_t tw = g_gfni_tw[i][(x_base | blk) >> (i + 1)];
            __m256i vw0 = _mm256_set1_epi8((char)tw.w0), vwc = _mm256_set1_epi8((char)tw.w1c);
            __m256i vw1 = _mm256_set1_epi8((char)tw.w1), vws = _mm256_set1_epi8((char)tw.wsum);
            for (uint32_t j = 0; j < half; j++)
                gfni_bfly_32x(&blo[blk + j], &bhi[blk + j], &blo[blk + j + half], &bhi[blk + j + half], vw0, vwc, vw1, vws);
        }
    }
#else
    __m512i v10 = _mm512_set1_epi8((char)t1.w0), v1c = _mm512_set1_epi8((char)t1.w1c), v11 = _mm512_set1_epi8((char)t1.w1), v1s = _mm512_set1_epi8((char)t1.wsum);
    __m512i v20 = _mm512_set1_epi8((char)t2.w0), v2c = _mm512_set1_epi8((char)t2.w1c), v21 = _mm512_set1_epi8((char)t2.w1), v2s = _mm512_set1_epi8((char)t2.wsum);
    __m512i v30 = _mm512_set1_epi8((char)t3.w0), v3c = _mm512_set1_epi8((char)t3.w1c), v31 = _mm512_set1_epi8((char)t3.w1), v3s = _mm512_set1_epi8((char)t3.wsum);
    for (uint32_t j = 0; j < 4096; j++) {
        __m512i al = plo[j], ah = phi[j];
        if (c12)    gfni_madd_64x(&al, &ah, plo[j + 4096], phi[j + 4096], v10, v1c, v11, v1s);
        if (c13)    gfni_madd_64x(&al, &ah, plo[j + 8192], phi[j + 8192], v20, v2c, v21, v2s);
        if (c12_13) gfni_madd_64x(&al, &ah, plo[j + 12288], phi[j + 12288], v30, v3c, v31, v3s);
        blo[j] = al; bhi[j] = ah;
    }
    for (int i = 11; i >= 0; i--) {
        uint32_t half = 1u << i, stride = half << 1;
        for (uint32_t blk = 0; blk < 4096; blk += stride) {
            gfni_tw_t tw = g_gfni_tw[i][(x_base | blk) >> (i + 1)];
            __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
            __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
            for (uint32_t j = 0; j < half; j++)
                gfni_bfly_64x(&blo[blk + j], &bhi[blk + j], &blo[blk + j + half], &bhi[blk + j + half], vw0, vwc, vw1, vws);
        }
    }
#endif
}

/* UltraFold-Bailey Stage 1 (TOP 13 levels i=13..1 ONLY on shard w's 8192 local coeffs M_w[0..8191]):
 * Produces 2048-point coset `cid` of H_w[cid*2048 .. cid*2048+2047] — ZERO dependency on other shard! */
static void uf_eval_bailey_top_coset(
    const uf_vec_t *mw_lo, const uf_vec_t *mw_hi, uint32_t cid,
    uf_vec_t *hlo, uf_vec_t *hhi
) {
    const uint32_t x_base = cid << 12;
    const uint16_t c13 = g_what_flat[13][x_base >> 14] ^ (uint16_t)((cid >> 1) & 1u);
    const uint16_t c12 = g_what_flat[12][x_base >> 13] ^ (uint16_t)(cid & 1u);
    const uint16_t c12_13 = gf16_mul_s(c12, c13);
    const gfni_tw_t t1 = make_gfni_tw(c12), t2 = make_gfni_tw(c13), t3 = make_gfni_tw(c12_13);
#if UF_MODE == 1
    __m256i v10 = _mm256_set1_epi8((char)t1.w0), v1c = _mm256_set1_epi8((char)t1.w1c), v11 = _mm256_set1_epi8((char)t1.w1), v1s = _mm256_set1_epi8((char)t1.wsum);
    __m256i v20 = _mm256_set1_epi8((char)t2.w0), v2c = _mm256_set1_epi8((char)t2.w1c), v21 = _mm256_set1_epi8((char)t2.w1), v2s = _mm256_set1_epi8((char)t2.wsum);
    __m256i v30 = _mm256_set1_epi8((char)t3.w0), v3c = _mm256_set1_epi8((char)t3.w1c), v31 = _mm256_set1_epi8((char)t3.w1), v3s = _mm256_set1_epi8((char)t3.wsum);
    for (uint32_t u = 0; u < 2048; u++) {
        __m256i al = mw_lo[u], ah = mw_hi[u];
        if (c12)    gfni_madd_32x(&al, &ah, mw_lo[u + 2048], mw_hi[u + 2048], v10, v1c, v11, v1s);
        if (c13)    gfni_madd_32x(&al, &ah, mw_lo[u + 4096], mw_hi[u + 4096], v20, v2c, v21, v2s);
        if (c12_13) gfni_madd_32x(&al, &ah, mw_lo[u + 6144], mw_hi[u + 6144], v30, v3c, v31, v3s);
        hlo[u] = al; hhi[u] = ah;
    }
    /* Levels i = 11 down to 1 on half-sized array (2048 entries; index u corresponds to x = x_base + 2*u + w!) */
    for (int i = 11; i >= 1; i--) {
        uint32_t half = 1u << (i - 1), stride = half << 1;
        for (uint32_t blk = 0; blk < 2048; blk += stride) {
            gfni_tw_t tw = g_gfni_tw[i][(x_base | (blk << 1)) >> (i + 1)];
            __m256i vw0 = _mm256_set1_epi8((char)tw.w0), vwc = _mm256_set1_epi8((char)tw.w1c);
            __m256i vw1 = _mm256_set1_epi8((char)tw.w1), vws = _mm256_set1_epi8((char)tw.wsum);
            for (uint32_t u = 0; u < half; u++)
                gfni_bfly_32x(&hlo[blk + u], &hhi[blk + u], &hlo[blk + u + half], &hhi[blk + u + half], vw0, vwc, vw1, vws);
        }
    }
#else
    __m512i v10 = _mm512_set1_epi8((char)t1.w0), v1c = _mm512_set1_epi8((char)t1.w1c), v11 = _mm512_set1_epi8((char)t1.w1), v1s = _mm512_set1_epi8((char)t1.wsum);
    __m512i v20 = _mm512_set1_epi8((char)t2.w0), v2c = _mm512_set1_epi8((char)t2.w1c), v21 = _mm512_set1_epi8((char)t2.w1), v2s = _mm512_set1_epi8((char)t2.wsum);
    __m512i v30 = _mm512_set1_epi8((char)t3.w0), v3c = _mm512_set1_epi8((char)t3.w1c), v31 = _mm512_set1_epi8((char)t3.w1), v3s = _mm512_set1_epi8((char)t3.wsum);
    for (uint32_t u = 0; u < 2048; u++) {
        __m512i al = mw_lo[u], ah = mw_hi[u];
        if (c12)    gfni_madd_64x(&al, &ah, mw_lo[u + 2048], mw_hi[u + 2048], v10, v1c, v11, v1s);
        if (c13)    gfni_madd_64x(&al, &ah, mw_lo[u + 4096], mw_hi[u + 4096], v20, v2c, v21, v2s);
        if (c12_13) gfni_madd_64x(&al, &ah, mw_lo[u + 6144], mw_hi[u + 6144], v30, v3c, v31, v3s);
        hlo[u] = al; hhi[u] = ah;
    }
    for (int i = 11; i >= 1; i--) {
        uint32_t half = 1u << (i - 1), stride = half << 1;
        for (uint32_t blk = 0; blk < 2048; blk += stride) {
            gfni_tw_t tw = g_gfni_tw[i][(x_base | (blk << 1)) >> (i + 1)];
            __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
            __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
            for (uint32_t u = 0; u < half; u++)
                gfni_bfly_64x(&hlo[blk + u], &hhi[blk + u], &hlo[blk + u + half], &hhi[blk + u + half], vw0, vwc, vw1, vws);
        }
    }
#endif
}

/* Pack 1 leaf pair (point 2*l and 2*l+1 across all chunks) into canonical bytes & hash via BLAKE3 */
static inline void uf_pack_leaf_from_pair(
    const uf_vec_t *lo0[UF_CHUNKS], const uf_vec_t *hi0[UF_CHUNKS],
    const uf_vec_t *lo1[UF_CHUNKS], const uf_vec_t *hi1[UF_CHUNKS],
    uint32_t idx0, uint32_t idx1, uint8_t out_leaf[UF_LEAF_BYTES]
) {
    uint8_t *dst = out_leaf;
    for (int c = 0; c < UF_CHUNKS; c++) {
        memcpy(dst, &lo0[c][idx0], sizeof(uf_vec_t)); dst += sizeof(uf_vec_t);
        memcpy(dst, &hi0[c][idx0], sizeof(uf_vec_t)); dst += sizeof(uf_vec_t);
        memcpy(dst, &lo1[c][idx1], sizeof(uf_vec_t)); dst += sizeof(uf_vec_t);
        memcpy(dst, &hi1[c][idx1], sizeof(uf_vec_t)); dst += sizeof(uf_vec_t);
    }
}

/* Fast 16-way BLAKE3 hash of 2048 leaves in a coset from AoS/SoA pairs */
static void uf_hash_coset_leaves_16x(
    const uf_vec_t *lo0[UF_CHUNKS], const uf_vec_t *hi0[UF_CHUNKS],
    const uf_vec_t *lo1[UF_CHUNKS], const uf_vec_t *hi1[UF_CHUNKS],
    int stride_pt, /* 2 if interleaved (2*l, 2*l+1) in same array, 1 if separate even/odd arrays */
    uint8_t (*leaf_dst)[32]
) {
    __m512i cv_soa[8 * (2048 / 16)];
    const __m512i iv0 = _mm512_set1_epi32((int)B3_IV0), iv1 = _mm512_set1_epi32((int)B3_IV1);
    const __m512i iv2 = _mm512_set1_epi32((int)B3_IV2), iv3 = _mm512_set1_epi32((int)B3_IV3);
    const __m512i iv4 = _mm512_set1_epi32((int)B3_IV4), iv5 = _mm512_set1_epi32((int)B3_IV5);
    const __m512i iv6 = _mm512_set1_epi32((int)B3_IV6), iv7 = _mm512_set1_epi32((int)B3_IV7);
    for (int g = 0; g < 128; g++) {
        cv_soa[8*g+0]=iv0; cv_soa[8*g+1]=iv1; cv_soa[8*g+2]=iv2; cv_soa[8*g+3]=iv3;
        cv_soa[8*g+4]=iv4; cv_soa[8*g+5]=iv5; cv_soa[8*g+6]=iv6; cv_soa[8*g+7]=iv7;
    }
    for (int g = 0; g < 128; g++) {
        __m512i *cv = cv_soa + 8 * g, raw[16], m[16];
        for (int c = 0; c < UF_CHUNKS; c++) {
#if UF_MODE == 1
            /* 1 chunk = 128 B = 2 x 64B blocks: blk0 = (lo0, hi0), blk1 = (lo1, hi1) */
            for (int k = 0; k < 16; k++) {
                uint32_t i0 = (uint32_t)(g * 16 + k) * (uint32_t)stride_pt;
                raw[k] = _mm512_inserti64x4(_mm512_castsi256_si512(lo0[c][i0]), hi0[c][i0], 1);
            }
            transpose_16x16_u32(raw, m);
            b3_compress_16x_full_out32(cv, m, 64, B3_CHUNK_START, cv);
            for (int k = 0; k < 16; k++) {
                uint32_t i1 = (uint32_t)(g * 16 + k) * (uint32_t)stride_pt + (uint32_t)(stride_pt - 1);
                raw[k] = _mm512_inserti64x4(_mm512_castsi256_si512(lo1[c][i1]), hi1[c][i1], 1);
            }
            transpose_16x16_u32(raw, m);
            b3_compress_16x_full_out32(cv, m, 64, B3_CHUNK_END | B3_ROOT, cv);
#else
            /* 6 chunks x 256 B = 24 x 64B blocks: lo0, hi0, lo1, hi1 per chunk */
            for (int k = 0; k < 16; k++) raw[k] = lo0[c][(uint32_t)(g*16+k)*(uint32_t)stride_pt];
            transpose_16x16_u32(raw, m);
            b3_compress_16x_full_out32(cv, m, 64, (c == 0) ? B3_CHUNK_START : 0, cv);
            for (int k = 0; k < 16; k++) raw[k] = hi0[c][(uint32_t)(g*16+k)*(uint32_t)stride_pt];
            transpose_16x16_u32(raw, m);
            b3_compress_16x_full_out32(cv, m, 64, 0, cv);
            for (int k = 0; k < 16; k++) raw[k] = lo1[c][(uint32_t)(g*16+k)*(uint32_t)stride_pt + (uint32_t)(stride_pt - 1)];
            transpose_16x16_u32(raw, m);
            b3_compress_16x_full_out32(cv, m, 64, 0, cv);
            for (int k = 0; k < 16; k++) raw[k] = hi1[c][(uint32_t)(g*16+k)*(uint32_t)stride_pt + (uint32_t)(stride_pt - 1)];
            transpose_16x16_u32(raw, m);
            b3_compress_16x_full_out32(cv, m, 64, (c == UF_CHUNKS - 1) ? (B3_CHUNK_END | B3_ROOT) : 0, cv);
#endif
        }
        store_cv16_aos(cv, leaf_dst + 16 * g);
    }
}

/* ==================== FRI OPENING & PROOF STRUCT ==================== */
typedef struct {
    uint32_t leaf_idx0;
    uint8_t  leaf0[UF_LEAF_BYTES];
    uint8_t  path0[UF_LOG_RS - 1][32];
    gf256_t  fri_leaf[UF_FRI_ROUNDS][4];
    uint8_t  fri_path[UF_FRI_ROUNDS][UF_LOG_RS - 3][32];
} uf_query_t;

typedef struct {
    uint8_t    commit_root[32];
    uint8_t    fri_roots[UF_FRI_ROUNDS][32];
    gf256_t    F_final[UF_N_RS >> 9]; /* 128 elements */
    uf_query_t q[UF_N_QUERIES];
} uf_proof_t;

/* Compute deterministic GF(2^256) initial FRI layer F0[pt] = sum_j batch[j] * leaf_byte_word(pt, j)
 * Directly from the exact committed codeword points so FRI binds leaf0! */
static inline gf256_t uf_combine_point_to_f0(const uint8_t *pt_bytes, const gf256_t *b_wt) {
    /* Combine each 16B slice of pt_bytes (interpreted as gf128_t) with b_wt[] */
    gf256_t acc = gf256_zero();
    const int n16 = (int)(UF_COEFF_BYTES / 16u);
    for (int k = 0; k < n16; k++) {
        gf128_t v; memcpy(&v, pt_bytes + (size_t)k * 16u, 16);
        acc = gf256_add(acc, gf256_mul_base(b_wt[k], v));
    }
    return acc;
}

static inline gf256_t uf_combine_leaf0_pair_to_f1(
    const uint8_t leaf[UF_LEAF_BYTES], uint32_t leaf_idx, const gf256_t *b_wt, gf256_t z0
) {
    /* Extract point 0 and point 1 canonical bytes from leaf (per-chunk [lo0, hi0, lo1, hi1]) */
    uint8_t p0[UF_COEFF_BYTES], p1[UF_COEFF_BYTES];
    const uint8_t *src = leaf;
    size_t v_sz = sizeof(uf_vec_t);
    for (int c = 0; c < UF_CHUNKS; c++) {
        memcpy(p0 + (size_t)c * 2u * v_sz,        src,            v_sz);
        memcpy(p0 + (size_t)c * 2u * v_sz + v_sz, src + v_sz,     v_sz);
        memcpy(p1 + (size_t)c * 2u * v_sz,        src + 2u*v_sz,  v_sz);
        memcpy(p1 + (size_t)c * 2u * v_sz + v_sz, src + 3u*v_sz,  v_sz);
        src += 4u * v_sz;
    }
    gf256_t f0 = uf_combine_point_to_f0(p0, b_wt);
    gf256_t f1 = uf_combine_point_to_f0(p1, b_wt);
    return uf_fri_fold_pair(f0, f1, 0, leaf_idx, z0);
}

static int uf_verify_proof(const uf_proof_t *pf, const gf256_t *b_wt, const gf256_t z_fri[9], const uint32_t q_idx[UF_N_QUERIES], int *err) {
    for (int qi = 0; qi < UF_N_QUERIES; qi++) {
        const uf_query_t *qr = &pf->q[qi];
        if (qr->leaf_idx0 != q_idx[qi]) { *err = 1; return 0; }
        uint8_t lh0[32]; uf_b3_hash_leaf0_scalar(qr->leaf0, lh0);
        if (!uf_verify_path(lh0, qr->leaf_idx0, qr->path0, UF_LOG_RS - 1, pf->commit_root)) { *err = 2; return 0; }
        gf256_t cur_val = uf_combine_leaf0_pair_to_f1(qr->leaf0, qr->leaf_idx0, b_wt, z_fri[0]);
        uint32_t cur_idx = qr->leaf_idx0;
        for (int r = 0; r < UF_FRI_ROUNDS; r++) {
            uint32_t grp = cur_idx >> 2, pos = cur_idx & 3u;
            uint8_t flh[32]; uf_b3_hash_fri_leaf(qr->fri_leaf[r], flh);
            if (!uf_verify_path(flh, grp, qr->fri_path[r], UF_FRI_DEPTH[r], pf->fri_roots[r])) { *err = 3 + r; return 0; }
            if (!gf256_eq(qr->fri_leaf[r][pos], cur_val)) { *err = 10 + r; return 0; }
            gf256_t a0 = uf_fri_fold_pair(qr->fri_leaf[r][0], qr->fri_leaf[r][1], 2*r + 1, 2*grp + 0, z_fri[2*r + 1]);
            gf256_t a1 = uf_fri_fold_pair(qr->fri_leaf[r][2], qr->fri_leaf[r][3], 2*r + 1, 2*grp + 1, z_fri[2*r + 1]);
            cur_val = uf_fri_fold_pair(a0, a1, 2*r + 2, grp, z_fri[2*r + 2]);
            cur_idx = grp;
        }
        if (!gf256_eq(cur_val, pf->F_final[cur_idx])) { *err = 20; return 0; }
    }
    *err = 0;
    return 1;
}

/* ==================== WORKER CONTEXTS FOR SERIAL, SCHEDULE A (BAILEY), SCHEDULE B (EARLY) ==================== */
typedef struct {
    uf_poly_t  P_global;          /* Full 16,384 coeffs (for Serial) */
    uf_poly_t  M_shard[2];        /* 2 CCD-local 8,192-coeff shards */
    /* Schedule A (UltraFold-Bailey) exchange buffers: H_shard[w][cid] has 2048 elems */
    uf_vec_t  *H_lo[2][UF_CHUNKS];/* each 32,768 elems (16 cosets x 2048) */
    uf_vec_t  *H_hi[2][UF_CHUNKS];
    uf_vec_t  *H_rx_lo[2][UF_CHUNKS]; /* received half (16,384 elems) on each CCD */
    uf_vec_t  *H_rx_hi[2][UF_CHUNKS];
    /* Schedule B (Early-Exchange) received shard copy on each CCD */
    uf_poly_t  P_ccd[2];          /* Full 16,384 coeffs assembled locally on each CCD */
    /* Merkle trees (1-indexed) + FRI layers */
    uint8_t  (*tree0)[32];
    uint8_t  (*fri_trees[UF_FRI_ROUNDS])[32];
    gf256_t   *F_lvl[10];         /* F_lvl[1]=32768 .. F_lvl[9]=128 */
    gf256_t    b_wt[UF_COEFF_BYTES / 16u];
    gf256_t    z_fri[9];
    uint32_t   q_idx[UF_N_QUERIES];
} uf_arena_t;

static void uf_arena_init(uf_arena_t *a, int sched_mode) {
    memset(a, 0, sizeof(*a));
    for (int c = 0; c < UF_CHUNKS; c++) {
        if (sched_mode == 0) {
            a->P_global.lo[c] = (uf_vec_t *)uf_alloc64(UF_N_K * sizeof(uf_vec_t));
            a->P_global.hi[c] = (uf_vec_t *)uf_alloc64(UF_N_K * sizeof(uf_vec_t));
        }
        for (int w = 0; w < 2; w++) {
            a->M_shard[w].lo[c] = (uf_vec_t *)uf_alloc64(UF_HALF_K * sizeof(uf_vec_t));
            a->M_shard[w].hi[c] = (uf_vec_t *)uf_alloc64(UF_HALF_K * sizeof(uf_vec_t));
            if (sched_mode == 1) {
                a->H_lo[w][c]    = (uf_vec_t *)uf_alloc64(UF_N_LEAVES0 * sizeof(uf_vec_t));
                a->H_hi[w][c]    = (uf_vec_t *)uf_alloc64(UF_N_LEAVES0 * sizeof(uf_vec_t));
                a->H_rx_lo[w][c] = (uf_vec_t *)uf_alloc64(UF_HALF_LEAVES * sizeof(uf_vec_t));
                a->H_rx_hi[w][c] = (uf_vec_t *)uf_alloc64(UF_HALF_LEAVES * sizeof(uf_vec_t));
            }
            if (sched_mode == 2) {
                a->P_ccd[w].lo[c] = (uf_vec_t *)uf_alloc64(UF_N_K * sizeof(uf_vec_t));
                a->P_ccd[w].hi[c] = (uf_vec_t *)uf_alloc64(UF_N_K * sizeof(uf_vec_t));
            }
        }
    }
    a->tree0 = (uint8_t (*)[32])uf_alloc64(2u * UF_N_LEAVES0 * 32u);
    for (int r = 0; r < UF_FRI_ROUNDS; r++)
        a->fri_trees[r] = (uint8_t (*)[32])uf_alloc64(2u * UF_FRI_LEAVES[r] * 32u);
    for (int lv = 1; lv <= 9; lv++)
        a->F_lvl[lv] = (gf256_t *)uf_alloc64((UF_N_RS >> lv) * sizeof(gf256_t));
}

/* Fill deterministic witness coefficients for BOTH:
 *   - `bailey_order=1`: P_global[2*u + w] = M_shard[w][u]
 *   - `bailey_order=0`: P_global[(w<<13) + u] = M_shard[w][u] */
static void uf_populate_witness(uf_arena_t *a, int bailey_order, uint64_t seed) {
    uint64_t s = seed;
    for (int w = 0; w < 2; w++) {
        for (int c = 0; c < UF_CHUNKS; c++) {
            uint8_t *ml = (uint8_t *)a->M_shard[w].lo[c];
            uint8_t *mh = (uint8_t *)a->M_shard[w].hi[c];
            for (uint32_t u = 0; u < UF_HALF_K; u++) {
                uint64_t v0 = (s = s * 6364136223846793005ULL + 1442695040888963407ULL);
                uint64_t v1 = (s = s * 6364136223846793005ULL + 1442695040888963407ULL);
                for (size_t b = 0; b < sizeof(uf_vec_t); b += 8) {
                    uint64_t x0 = v0 ^ ((uint64_t)b * 0x9E3779B97F4A7C15ULL);
                    uint64_t x1 = v1 ^ ((uint64_t)b * 0xBF58476D1CE4E5B9ULL);
                    memcpy(ml + (size_t)u * sizeof(uf_vec_t) + b, &x0, 8);
                    memcpy(mh + (size_t)u * sizeof(uf_vec_t) + b, &x1, 8);
                }
                if (a->P_global.lo[c]) {
                    uint32_t gj = bailey_order ? (2u * u + (uint32_t)w) : (((uint32_t)w << 13) | u);
                    a->P_global.lo[c][gj] = a->M_shard[w].lo[c][u];
                    a->P_global.hi[c][gj] = a->M_shard[w].hi[c][u];
                }
            }
        }
    }
    qrom_fs_t fs; qrom_fs_init(&fs, "UF-EXP1-COINS");
    for (int k = 0; k < (int)(UF_COEFF_BYTES / 16u); k++) a->b_wt[k] = qrom_fs_squeeze_gf256(&fs, 100u + (uint32_t)k);
    for (int r = 0; r < 9; r++) a->z_fri[r] = qrom_fs_squeeze_gf256(&fs, 200u + (uint32_t)r);
    for (int qi = 0; qi < UF_N_QUERIES; qi++) {
        gf256_t g = qrom_fs_squeeze_gf256(&fs, 300u + (uint32_t)qi);
        a->q_idx[qi] = (uint32_t)(g.lo.w[0] & (UF_N_LEAVES0 - 1u));
    }
}

/* ==================== 1. SERIAL GLOBAL REFERENCE (16 CORES) ==================== */
typedef struct { uf_arena_t *a; const uf_poly_t *P; uint32_t cid0, n_cosets; } uf_ser_ctx_t;

static void uf_ser_commit_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    uf_ser_ctx_t *ctx = (uf_ser_ctx_t *)vctx;
    uf_arena_t *a = ctx->a;
    uint32_t c_per = ctx->n_cosets / (uint32_t)nt;
    uint32_t c0 = ctx->cid0 + (uint32_t)tid * c_per, c1 = c0 + c_per;
    uf_vec_t *blo[UF_CHUNKS], *bhi[UF_CHUNKS];
    for (int c = 0; c < UF_CHUNKS; c++) {
        blo[c] = (uf_vec_t *)uf_alloc64(4096 * sizeof(uf_vec_t));
        bhi[c] = (uf_vec_t *)uf_alloc64(4096 * sizeof(uf_vec_t));
    }
    for (uint32_t cid = c0; cid < c1; cid++) {
        for (int c = 0; c < UF_CHUNKS; c++)
            uf_eval_full_coset(ctx->P->lo[c], ctx->P->hi[c], cid, blo[c], bhi[c]);
        const uf_vec_t *clo[UF_CHUNKS], *chi[UF_CHUNKS];
        for (int c = 0; c < UF_CHUNKS; c++) { clo[c] = blo[c]; chi[c] = bhi[c]; }
        uint32_t lbase = cid << 11;
        uf_hash_coset_leaves_16x(clo, chi, clo, chi, 2, a->tree0 + UF_N_LEAVES0 + lbase);
        uf_build_tree_range(a->tree0, UF_N_LEAVES0, lbase, 2048);
        /* Also compute F_lvl[1][lbase..lbase+2047] directly from the exact committed codeword! */
        for (uint32_t l = 0; l < 2048; l++) {
            uint8_t leaf[UF_LEAF_BYTES];
            uf_pack_leaf_from_pair(clo, chi, clo, chi, 2*l, 2*l + 1, leaf);
            a->F_lvl[1][lbase + l] = uf_combine_leaf0_pair_to_f1(leaf, lbase + l, a->b_wt, a->z_fri[0]);
        }
    }
    for (int c = 0; c < UF_CHUNKS; c++) { free(blo[c]); free(bhi[c]); }
}

typedef struct { uf_arena_t *a; int lv; uint32_t off, cnt; } uf_fri_ctx_t;
static void uf_fri_fold_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    uf_fri_ctx_t *ctx = (uf_fri_ctx_t *)vctx;
    uf_arena_t *a = ctx->a;
    uint32_t chunk = (ctx->cnt + (uint32_t)nt - 1u) / (uint32_t)nt;
    uint32_t s0 = ctx->off + (uint32_t)tid * chunk;
    uint32_t s1 = s0 + chunk; if (s1 > ctx->off + ctx->cnt) s1 = ctx->off + ctx->cnt;
    const gf256_t *src = a->F_lvl[ctx->lv];
    gf256_t *dst = a->F_lvl[ctx->lv + 1];
    gf256_t z = a->z_fri[ctx->lv];
    for (uint32_t i = s0; i < s1; i++)
        dst[i] = uf_fri_fold_pair(src[2*i], src[2*i + 1], ctx->lv, i, z);
}

typedef struct { uf_arena_t *a; int r; uint32_t off, cnt; } uf_fmc_ctx_t;
static void uf_fri_mc_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    uf_fmc_ctx_t *ctx = (uf_fmc_ctx_t *)vctx;
    uf_arena_t *a = ctx->a;
    uint32_t nl = UF_FRI_LEAVES[ctx->r];
    uint32_t chunk = (ctx->cnt + (uint32_t)nt - 1u) / (uint32_t)nt;
    uint32_t s0 = ctx->off + (uint32_t)tid * chunk;
    uint32_t s1 = s0 + chunk; if (s1 > ctx->off + ctx->cnt) s1 = ctx->off + ctx->cnt;
    const gf256_t *Fl = a->F_lvl[2 * ctx->r + 1];
    uint8_t (*tree)[32] = a->fri_trees[ctx->r];
    for (uint32_t i = s0; i < s1; i++)
        uf_b3_hash_fri_leaf(Fl + 4u * i, tree[nl + i]);
}

static void uf_extract_queries_range(
    uf_arena_t *a, const uf_poly_t *P_for_leaf0, int bailey_mode, int owner_w, uf_proof_t *pf
) {
    /* Recompute only queried cosets (or direct from H_0/H_1 in Bailey mode) to fill leaf0 + paths! */
    uf_vec_t *blo[UF_CHUNKS], *bhi[UF_CHUNKS];
    int cached_cid = -1;
    if (!bailey_mode) {
        for (int c = 0; c < UF_CHUNKS; c++) {
            blo[c] = (uf_vec_t *)uf_alloc64(4096 * sizeof(uf_vec_t));
            bhi[c] = (uf_vec_t *)uf_alloc64(4096 * sizeof(uf_vec_t));
        }
    }
    /* Sort query order by leaf_idx0 so Serial/Early only replay each touched coset ONCE (max 16 cosets)! */
    int order[UF_N_QUERIES];
    for (int i = 0; i < UF_N_QUERIES; i++) order[i] = i;
    for (int i = 1; i < UF_N_QUERIES; i++) {
        int key = order[i], j = i - 1;
        while (j >= 0 && a->q_idx[order[j]] > a->q_idx[key]) { order[j + 1] = order[j]; j--; }
        order[j + 1] = key;
    }
    for (int oi = 0; oi < UF_N_QUERIES; oi++) {
        int qi = order[oi];
        uint32_t idx0 = a->q_idx[qi];
        int q_owner = (idx0 >= UF_HALF_LEAVES) ? 1 : 0;
        if (owner_w >= 0 && q_owner != owner_w) continue;
        uf_query_t *qr = &pf->q[qi];
        qr->leaf_idx0 = idx0;
        if (!bailey_mode) {
            int cid = (int)(idx0 >> 11);
            if (cid != cached_cid) {
                for (int c = 0; c < UF_CHUNKS; c++)
                    uf_eval_full_coset(P_for_leaf0->lo[c], P_for_leaf0->hi[c], (uint32_t)cid, blo[c], bhi[c]);
                cached_cid = cid;
            }
            const uf_vec_t *clo[UF_CHUNKS], *chi[UF_CHUNKS];
            for (int c = 0; c < UF_CHUNKS; c++) { clo[c] = blo[c]; chi[c] = bhi[c]; }
            uint32_t loc = idx0 & 2047u;
            uf_pack_leaf_from_pair(clo, chi, clo, chi, 2*loc, 2*loc + 1, qr->leaf0);
        } else {
            /* UltraFold-Bailey local opening: ONLY 1 bottom butterfly i=0 at exact index idx0! ZERO full-coset replay! */
            int w = q_owner;
            uint32_t loc = idx0 - (uint32_t)w * UF_HALF_LEAVES;
            gfni_tw_t tw = g_gfni_tw[0][idx0];
#if UF_MODE == 1
            __m256i vw0 = _mm256_set1_epi8((char)tw.w0), vwc = _mm256_set1_epi8((char)tw.w1c);
            __m256i vw1 = _mm256_set1_epi8((char)tw.w1), vws = _mm256_set1_epi8((char)tw.wsum);
#else
            __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
            __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
#endif
            uint8_t *dst = qr->leaf0;
            for (int c = 0; c < UF_CHUNKS; c++) {
                uf_vec_t u0l = (w == 0) ? a->H_lo[0][c][idx0] : a->H_rx_lo[1][c][loc];
                uf_vec_t u0h = (w == 0) ? a->H_hi[0][c][idx0] : a->H_rx_hi[1][c][loc];
                uf_vec_t u1l = (w == 0) ? a->H_rx_lo[0][c][loc] : a->H_lo[1][c][idx0];
                uf_vec_t u1h = (w == 0) ? a->H_rx_hi[0][c][loc] : a->H_hi[1][c][idx0];
#if UF_MODE == 1
                gfni_bfly_32x(&u0l, &u0h, &u1l, &u1h, vw0, vwc, vw1, vws);
#else
                gfni_bfly_64x(&u0l, &u0h, &u1l, &u1h, vw0, vwc, vw1, vws);
#endif
                memcpy(dst, &u0l, sizeof(uf_vec_t)); dst += sizeof(uf_vec_t);
                memcpy(dst, &u0h, sizeof(uf_vec_t)); dst += sizeof(uf_vec_t);
                memcpy(dst, &u1l, sizeof(uf_vec_t)); dst += sizeof(uf_vec_t);
                memcpy(dst, &u1h, sizeof(uf_vec_t)); dst += sizeof(uf_vec_t);
            }
        }
        /* Initial Merkle path (depth 15) */
        uint32_t cur = idx0;
        for (int d = 0; d < UF_LOG_RS - 1; d++) {
            uint32_t lvl_off = UF_N_LEAVES0 >> d;
            memcpy(qr->path0[d], a->tree0[lvl_off + (cur ^ 1u)], 32);
            cur >>= 1;
        }
        /* All 4 FRI layers + Merkle paths */
        uint32_t fidx = idx0;
        for (int r = 0; r < UF_FRI_ROUNDS; r++) {
            uint32_t grp = fidx >> 2;
            const gf256_t *Fl = a->F_lvl[2*r + 1];
            for (int k = 0; k < 4; k++) qr->fri_leaf[r][k] = Fl[4u * grp + (uint32_t)k];
            uint32_t c2 = grp;
            for (int d = 0; d < UF_FRI_DEPTH[r]; d++) {
                uint32_t lvl_off = UF_FRI_LEAVES[r] >> d;
                memcpy(qr->fri_path[r][d], a->fri_trees[r][lvl_off + (c2 ^ 1u)], 32);
                c2 >>= 1;
            }
            fidx = grp;
        }
    }
    if (!bailey_mode) {
        for (int c = 0; c < UF_CHUNKS; c++) { free(blo[c]); free(bhi[c]); }
    }
}

static void run_serial(ccd_pool_t *pool16, uf_arena_t *a, uf_proof_t *pf, double *t_commit_ms, double *t_open_ms) {
    double t0 = now_sec();
    uf_ser_ctx_t sctx = { a, &a->P_global, 0, UF_N_COSETS };
    pool_run(pool16, uf_ser_commit_worker, &sctx);
    for (uint32_t lv = UF_N_COSETS >> 1; lv >= 1; lv >>= 1)
        for (uint32_t i = 0; i < lv; i++)
            uf_b3_parent(a->tree0[2*(lv+i)], a->tree0[2*(lv+i)+1], a->tree0[lv+i]);
    memcpy(pf->commit_root, a->tree0[1], 32);
    double t1 = now_sec();

    for (int r = 0; r < UF_FRI_ROUNDS; r++) {
        uf_fmc_ctx_t mc = { a, r, 0, UF_FRI_LEAVES[r] };
        pool_run(pool16, uf_fri_mc_worker, &mc);
        uf_build_tree_range(a->fri_trees[r], UF_FRI_LEAVES[r], 0, UF_FRI_LEAVES[r]);
        memcpy(pf->fri_roots[r], a->fri_trees[r][1], 32);
        uf_fri_ctx_t fc1 = { a, 2*r + 1, 0, UF_N_RS >> (2*r + 2) };
        pool_run(pool16, uf_fri_fold_worker, &fc1);
        uf_fri_ctx_t fc2 = { a, 2*r + 2, 0, UF_N_RS >> (2*r + 3) };
        pool_run(pool16, uf_fri_fold_worker, &fc2);
    }
    memcpy(pf->F_final, a->F_lvl[9], sizeof(pf->F_final));
    uf_extract_queries_range(a, &a->P_global, 0, -1, pf);
    double t2 = now_sec();
    *t_commit_ms = (t1 - t0) * 1e3;
    *t_open_ms   = (t2 - t1) * 1e3;
}

/* ==================== 2. SCHEDULE A: ULTRAFOLD-BAILEY 2-CCD ==================== */
typedef struct { uf_arena_t *a; int w; } uf_bailey_w_t;

static void uf_bailey_stage1_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    uf_bailey_w_t *ctx = (uf_bailey_w_t *)vctx;
    uf_arena_t *a = ctx->a;
    int w = ctx->w;
    uint32_t c_per = UF_N_COSETS / (uint32_t)nt;
    uint32_t c0 = (uint32_t)tid * c_per, c1 = c0 + c_per;
    for (uint32_t cid = c0; cid < c1; cid++) {
        uint32_t off = cid << 11;
        for (int c = 0; c < UF_CHUNKS; c++)
            uf_eval_bailey_top_coset(a->M_shard[w].lo[c], a->M_shard[w].hi[c], cid,
                                     a->H_lo[w][c] + off, a->H_hi[w][c] + off);
    }
}

static void uf_bailey_exch_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    uf_bailey_w_t *ctx = (uf_bailey_w_t *)vctx;
    uf_arena_t *a = ctx->a;
    int w = ctx->w, peer = 1 - w;
    uint32_t src_off = (uint32_t)w * UF_HALF_LEAVES;
    uint32_t chunk = UF_HALF_LEAVES / (uint32_t)nt;
    uint32_t s0 = (uint32_t)tid * chunk;
    for (int c = 0; c < UF_CHUNKS; c++) {
        memcpy(a->H_rx_lo[w][c] + s0, a->H_lo[peer][c] + src_off + s0, chunk * sizeof(uf_vec_t));
        memcpy(a->H_rx_hi[w][c] + s0, a->H_hi[peer][c] + src_off + s0, chunk * sizeof(uf_vec_t));
    }
}

static void uf_bailey_stage3_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    uf_bailey_w_t *ctx = (uf_bailey_w_t *)vctx;
    uf_arena_t *a = ctx->a;
    int w = ctx->w;
    uint32_t cid_base = (uint32_t)w * 8u;
    uint32_t cid = cid_base + (uint32_t)tid;
    (void)nt;
    uint32_t lbase = cid << 11;
    uint32_t loc_base = (uint32_t)tid << 11;

    uf_vec_t *e_lo[UF_CHUNKS], *e_hi[UF_CHUNKS], *o_lo[UF_CHUNKS], *o_hi[UF_CHUNKS];
    for (int c = 0; c < UF_CHUNKS; c++) {
        e_lo[c] = (uf_vec_t *)uf_alloc64(2048 * sizeof(uf_vec_t));
        e_hi[c] = (uf_vec_t *)uf_alloc64(2048 * sizeof(uf_vec_t));
        o_lo[c] = (uf_vec_t *)uf_alloc64(2048 * sizeof(uf_vec_t));
        o_hi[c] = (uf_vec_t *)uf_alloc64(2048 * sizeof(uf_vec_t));
        const uf_vec_t *h0l = (w == 0) ? (a->H_lo[0][c] + lbase) : (a->H_rx_lo[1][c] + loc_base);
        const uf_vec_t *h0h = (w == 0) ? (a->H_hi[0][c] + lbase) : (a->H_rx_hi[1][c] + loc_base);
        const uf_vec_t *h1l = (w == 0) ? (a->H_rx_lo[0][c] + loc_base) : (a->H_lo[1][c] + lbase);
        const uf_vec_t *h1h = (w == 0) ? (a->H_rx_hi[0][c] + loc_base) : (a->H_hi[1][c] + lbase);
        for (uint32_t l = 0; l < 2048; l++) {
            uf_vec_t u0l = h0l[l], u0h = h0h[l], u1l = h1l[l], u1h = h1h[l];
            gfni_tw_t tw = g_gfni_tw[0][lbase + l];
#if UF_MODE == 1
            __m256i vw0 = _mm256_set1_epi8((char)tw.w0), vwc = _mm256_set1_epi8((char)tw.w1c);
            __m256i vw1 = _mm256_set1_epi8((char)tw.w1), vws = _mm256_set1_epi8((char)tw.wsum);
            gfni_bfly_32x(&u0l, &u0h, &u1l, &u1h, vw0, vwc, vw1, vws);
#else
            __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
            __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
            gfni_bfly_64x(&u0l, &u0h, &u1l, &u1h, vw0, vwc, vw1, vws);
#endif
            e_lo[c][l] = u0l; e_hi[c][l] = u0h; o_lo[c][l] = u1l; o_hi[c][l] = u1h;
        }
    }
    const uf_vec_t *cel[UF_CHUNKS], *ceh[UF_CHUNKS], *col[UF_CHUNKS], *coh[UF_CHUNKS];
    for (int c = 0; c < UF_CHUNKS; c++) { cel[c]=e_lo[c]; ceh[c]=e_hi[c]; col[c]=o_lo[c]; coh[c]=o_hi[c]; }
    uf_hash_coset_leaves_16x(cel, ceh, col, coh, 1, a->tree0 + UF_N_LEAVES0 + lbase);
    uf_build_tree_range(a->tree0, UF_N_LEAVES0, lbase, 2048);
    for (uint32_t l = 0; l < 2048; l++) {
        uint8_t leaf[UF_LEAF_BYTES];
        uf_pack_leaf_from_pair(cel, ceh, col, coh, l, l, leaf);
        a->F_lvl[1][lbase + l] = uf_combine_leaf0_pair_to_f1(leaf, lbase + l, a->b_wt, a->z_fri[0]);
    }
    for (int c = 0; c < UF_CHUNKS; c++) { free(e_lo[c]); free(e_hi[c]); free(o_lo[c]); free(o_hi[c]); }
}

/* ==================== 3. SCHEDULE B: EARLY-EXCHANGE 2-CCD (P=2 CONTROL) ==================== */
static void uf_early_exch_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    uf_bailey_w_t *ctx = (uf_bailey_w_t *)vctx;
    uf_arena_t *a = ctx->a;
    int w = ctx->w, peer = 1 - w;
    uint32_t chunk = UF_HALF_K / (uint32_t)nt;
    uint32_t s0 = (uint32_t)tid * chunk;
    for (int c = 0; c < UF_CHUNKS; c++) {
        memcpy(a->P_ccd[w].lo[c] + ((uint32_t)w << 13) + s0,    a->M_shard[w].lo[c] + s0,    chunk * sizeof(uf_vec_t));
        memcpy(a->P_ccd[w].hi[c] + ((uint32_t)w << 13) + s0,    a->M_shard[w].hi[c] + s0,    chunk * sizeof(uf_vec_t));
        memcpy(a->P_ccd[w].lo[c] + ((uint32_t)peer << 13) + s0, a->M_shard[peer].lo[c] + s0, chunk * sizeof(uf_vec_t));
        memcpy(a->P_ccd[w].hi[c] + ((uint32_t)peer << 13) + s0, a->M_shard[peer].hi[c] + s0, chunk * sizeof(uf_vec_t));
    }
}

typedef struct {
    int                w, mode, iters;
    ccd_pool_t        *ccd_pool;
    uf_arena_t        *a;
    uf_proof_t        *pf;
    pthread_barrier_t *b0, *b1, *b2, *b3, *b4;
    double             s1[15], ex[15], s3[15], op[15];
} uf_ccd_arg_t;

static void *uf_ccd_driver(void *varg) {
    uf_ccd_arg_t *arg = (uf_ccd_arg_t *)varg;
    set_single_core_affinity(arg->w * 8);
    uf_arena_t *a = arg->a;
    int w = arg->w;

    for (int it = 0; it < arg->iters; it++) {
        pthread_barrier_wait(arg->b0);
        double t0 = now_sec();
        if (arg->mode == 0) {
            uf_bailey_w_t bw = { a, w };
            pool_run(arg->ccd_pool, uf_bailey_stage1_worker, &bw);
            double t1 = now_sec();
            pthread_barrier_wait(arg->b1);
            double t2 = now_sec();
            pool_run(arg->ccd_pool, uf_bailey_exch_worker, &bw);
            double t3 = now_sec();
            pthread_barrier_wait(arg->b2);
            pool_run(arg->ccd_pool, uf_bailey_stage3_worker, &bw);
            uf_build_tree_range(a->tree0, UF_N_LEAVES0 >> 11, (uint32_t)w * 8u, 8u);
            double t4 = now_sec();
            arg->s1[it] = (t1 - t0) * 1e3;
            arg->ex[it] = (t3 - t2) * 1e3;
            arg->s3[it] = (t4 - t3) * 1e3;
        } else {
            uf_bailey_w_t bw = { a, w };
            pool_run(arg->ccd_pool, uf_early_exch_worker, &bw);
            double t2 = now_sec();
            pthread_barrier_wait(arg->b1);
            uf_ser_ctx_t sc = { a, &a->P_ccd[w], (uint32_t)w * 8u, 8u };
            pool_run(arg->ccd_pool, uf_ser_commit_worker, &sc);
            uf_build_tree_range(a->tree0, UF_N_LEAVES0 >> 11, (uint32_t)w * 8u, 8u);
            double t3 = now_sec();
            arg->s1[it] = 0.0;
            arg->ex[it] = (t2 - t0) * 1e3;
            arg->s3[it] = (t3 - t2) * 1e3;
        }
        pthread_barrier_wait(arg->b3);
        if (w == 0) {
            uf_b3_parent(a->tree0[2], a->tree0[3], a->tree0[1]);
            memcpy(arg->pf->commit_root, a->tree0[1], 32);
        }
        pthread_barrier_wait(arg->b4);

        double to0 = now_sec();
        for (int r = 0; r < UF_FRI_ROUNDS; r++) {
            uint32_t half_l = UF_FRI_LEAVES[r] >> 1;
            uf_fmc_ctx_t mc = { a, r, (uint32_t)w * half_l, half_l };
            pool_run(arg->ccd_pool, uf_fri_mc_worker, &mc);
            uf_build_tree_range(a->fri_trees[r], UF_FRI_LEAVES[r], (uint32_t)w * half_l, half_l);
            uint32_t h1 = (UF_N_RS >> (2*r + 2)) >> 1;
            uf_fri_ctx_t fc1 = { a, 2*r + 1, (uint32_t)w * h1, h1 };
            pool_run(arg->ccd_pool, uf_fri_fold_worker, &fc1);
            uint32_t h2 = (UF_N_RS >> (2*r + 3)) >> 1;
            uf_fri_ctx_t fc2 = { a, 2*r + 2, (uint32_t)w * h2, h2 };
            pool_run(arg->ccd_pool, uf_fri_fold_worker, &fc2);
        }
        pthread_barrier_wait(arg->b3);
        if (w == 0) {
            for (int r = 0; r < UF_FRI_ROUNDS; r++) {
                uf_b3_parent(a->fri_trees[r][2], a->fri_trees[r][3], a->fri_trees[r][1]);
                memcpy(arg->pf->fri_roots[r], a->fri_trees[r][1], 32);
            }
            memcpy(arg->pf->F_final, a->F_lvl[9], sizeof(arg->pf->F_final));
        }
        pthread_barrier_wait(arg->b4);
        uf_extract_queries_range(a, &a->P_ccd[w], (arg->mode == 0) ? 1 : 0, w, arg->pf);
        double to1 = now_sec();
        arg->op[it] = (to1 - to0) * 1e3;
    }
    return NULL;
}

static void bench_2ccd(ccd_pool_t ccd[2], uf_arena_t *a, int mode, int iters, uf_proof_t *pf,
                       double s1_out[], double ex_out[], double s3_out[], double c_out[], double o_out[]) {
    pthread_barrier_t b0, b1, b2, b3, b4;
    pthread_barrier_init(&b0, NULL, 2); pthread_barrier_init(&b1, NULL, 2);
    pthread_barrier_init(&b2, NULL, 2); pthread_barrier_init(&b3, NULL, 2); pthread_barrier_init(&b4, NULL, 2);
    uf_ccd_arg_t args[2]; memset(args, 0, sizeof(args));
    for (int w = 0; w < 2; w++) {
        args[w].w = w; args[w].mode = mode; args[w].iters = iters;
        args[w].ccd_pool = &ccd[w]; args[w].a = a; args[w].pf = pf;
        args[w].b0 = &b0; args[w].b1 = &b1; args[w].b2 = &b2; args[w].b3 = &b3; args[w].b4 = &b4;
    }
    pthread_t th[2];
    pthread_create(&th[0], NULL, uf_ccd_driver, &args[0]);
    pthread_create(&th[1], NULL, uf_ccd_driver, &args[1]);
    pthread_join(th[0], NULL); pthread_join(th[1], NULL);
    for (int it = 0; it < iters; it++) {
        s1_out[it] = (args[0].s1[it] > args[1].s1[it]) ? args[0].s1[it] : args[1].s1[it];
        ex_out[it] = (args[0].ex[it] > args[1].ex[it]) ? args[0].ex[it] : args[1].ex[it];
        s3_out[it] = (args[0].s3[it] > args[1].s3[it]) ? args[0].s3[it] : args[1].s3[it];
        c_out[it]  = s1_out[it] + ex_out[it] + s3_out[it];
        o_out[it]  = (args[0].op[it] > args[1].op[it]) ? args[0].op[it] : args[1].op[it];
    }
    pthread_barrier_destroy(&b0); pthread_barrier_destroy(&b1);
    pthread_barrier_destroy(&b2); pthread_barrier_destroy(&b3); pthread_barrier_destroy(&b4);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init failed\n"); return 1; }
    const char *which = (argc >= 2) ? argv[1] : "serial";
    int sm = (strcmp(which, "bailey") == 0) ? 1 : (strcmp(which, "early") == 0 ? 2 : 0);
    uf_arena_t *a = (uf_arena_t *)uf_alloc64(sizeof(uf_arena_t));
    uf_arena_init(a, sm);
    uf_proof_t *pf = (uf_proof_t *)calloc(1, sizeof(uf_proof_t));
    const int ITERS = 15;
    size_t S_bytes = (size_t)UF_N_K * UF_COEFF_BYTES;
    int verr = 0;

    if (strcmp(which, "serial") == 0) {
        ccd_pool_t pool16; pool_init_pinned(&pool16, 0, 16);
        uf_populate_witness(a, 1, 0x1122334455667788ULL);
        double sc[15], so[15], vm[15];
        for (int it = 0; it < ITERS; it++) {
            run_serial(&pool16, a, pf, &sc[it], &so[it]);
            double tv0 = now_sec();
            if (!uf_verify_proof(pf, a->b_wt, a->z_fri, a->q_idx, &verr)) { fprintf(stderr, "ser ver fail %d\n", verr); return 1; }
            vm[it] = (now_sec() - tv0) * 1e3;
        }
        qsort(sc, ITERS, 8, cmp_dbl_uf); qsort(so, ITERS, 8, cmp_dbl_uf); qsort(vm, ITERS, 8, cmp_dbl_uf);
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        printf("[%s] Serial Global Ref (1x16)      | Commit p50=%6.3f (p95=%6.3f) ms | Open p50=%6.3f (p95=%6.3f) ms | Tot=%6.3f ms | 1C-Ver=%5.3f ms | RSS=%.1f MB\n",
               UF_MODE_NAME, sc[7], sc[14], so[7], so[14], sc[7]+so[7], vm[7], ru.ru_maxrss/1024.0);
    } else if (strcmp(which, "bailey") == 0) {
        ccd_pool_t ccd[2]; pool_init_pinned(&ccd[0], 0, 8); pool_init_pinned(&ccd[1], 8, 8);
        uf_populate_witness(a, 1, 0x1122334455667788ULL);
        double s1[15], ex[15], s3[15], cc[15], op[15];
        bench_2ccd(ccd, a, 0, ITERS, pf, s1, ex, s3, cc, op);
        if (!uf_verify_proof(pf, a->b_wt, a->z_fri, a->q_idx, &verr)) { fprintf(stderr, "bailey ver fail %d\n", verr); return 1; }
        qsort(s1,ITERS,8,cmp_dbl_uf); qsort(ex,ITERS,8,cmp_dbl_uf); qsort(s3,ITERS,8,cmp_dbl_uf);
        qsort(cc,ITERS,8,cmp_dbl_uf); qsort(op,ITERS,8,cmp_dbl_uf);
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        printf("[%s] Schedule A (UltraFold-Bailey) | Commit p50=%6.3f (p95=%6.3f) ms | Open p50=%6.3f (p95=%6.3f) ms | Tot=%6.3f ms | Xfer=%.2f MiB (2.0*S+2.2K) | RSS=%.1f MB\n",
               UF_MODE_NAME, cc[7], cc[14], op[7], op[14], cc[7]+op[7], (2.0*S_bytes+2208.0)/(1024.0*1024.0), ru.ru_maxrss/1024.0);
        printf("   -> [A breakdown: S1_local_top=%.3f ms | S2_bulk_exch=%.3f ms | S3_bot+Merkle=%.3f ms]\n", s1[7], ex[7], s3[7]);
    } else if (strcmp(which, "early") == 0) {
        ccd_pool_t ccd[2]; pool_init_pinned(&ccd[0], 0, 8); pool_init_pinned(&ccd[1], 8, 8);
        uf_populate_witness(a, 0, 0x1122334455667788ULL);
        double s1[15], ex[15], s3[15], cc[15], op[15];
        bench_2ccd(ccd, a, 1, ITERS, pf, s1, ex, s3, cc, op);
        if (!uf_verify_proof(pf, a->b_wt, a->z_fri, a->q_idx, &verr)) { fprintf(stderr, "early ver fail %d\n", verr); return 1; }
        qsort(ex,ITERS,8,cmp_dbl_uf); qsort(s3,ITERS,8,cmp_dbl_uf);
        qsort(cc,ITERS,8,cmp_dbl_uf); qsort(op,ITERS,8,cmp_dbl_uf);
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        printf("[%s] Schedule B (Early-Exch P=2)   | Commit p50=%6.3f (p95=%6.3f) ms | Open p50=%6.3f (p95=%6.3f) ms | Tot=%6.3f ms | Xfer=%.2f MiB (1.0*S+2.2K) | RSS=%.1f MB\n",
               UF_MODE_NAME, cc[7], cc[14], op[7], op[14], cc[7]+op[7], (1.0*S_bytes+2208.0)/(1024.0*1024.0), ru.ru_maxrss/1024.0);
        printf("   -> [B breakdown: S1_raw_exch=%.3f ms | S2_local_NTT+Merkle=%.3f ms]\n", ex[7], s3[7]);
    }
    fflush(stdout); _Exit(0);
    return 0;
}
