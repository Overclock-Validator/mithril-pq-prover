#ifndef QG_QROM256_PROVER_H
#define QG_QROM256_PROVER_H

/* ============================================================================
 * AVX-512 / GFNI / VPCLMULQDQ VECTORIZED GF(2^256) QROM-SOUND PROVER ENGINE
 *   - Supports BOTH `QROM_RS17` (LOG_INTERLEAVE=3, N_CHUNKS=3, N_RS=131,072)
 *     and `QROM_48B_RATE8` (LOG_INTERLEAVE=4, N_CHUNKS=6, N_RS=65,536, 48B)
 *   - Stage 3A R0: 2-pass Psi-basis pure GF(2^8) VGF2P8MULB (ZERO vpclmulqdq!)
 *   - Stage 3A R1..R5: SoA VPSHUFB Nibble-LUT + 4-way VPCLMULQDQ Karatsuba Eval
 *   - Stage 3A R6..R19: 4-way SoA AVX-512 Fold + Eval
 * ============================================================================ */

#include "qg_stark_engine.h"
#include "qg_gf256_qrom.h"

/* Compact Merkle cap depths under `QROM_RS17` so 2 children @ Q=144 (`64.6b` Proven CMS19 QROM)
 * fit comfortably inside `16,128` rows with ZERO collision assumptions! */
#ifdef QROM_RS17
  #define QROM_T0_CAP_DEP   9
  #define QROM_T0_CAP_LEN   (1u << QROM_T0_CAP_DEP)   /* 512 nodes (depth 9; 7 bottom levels in-circuit) */
  #define QROM_F0_CAP_DEP   8
  #define QROM_F0_CAP_LEN   (1u << QROM_F0_CAP_DEP)   /* 256 nodes (depth 8; 6 bottom levels in-circuit) */
  #define QROM_F1_CAP_DEP   9
  #define QROM_F1_CAP_LEN   (1u << QROM_F1_CAP_DEP)   /* 512 nodes (depth 9; 3 bottom levels in-circuit) */
  #define QROM_F2_CAP_DEP   8
  #define QROM_F2_CAP_LEN   (1u << QROM_F2_CAP_DEP)   /* 256 nodes (depth 8; 2 bottom levels in-circuit) */
  #define QROM_F3_CAP_DEP   8
  #define QROM_F3_CAP_LEN   (1u << QROM_F3_CAP_DEP)   /* 256 nodes (depth 8; 0 bottom levels -> direct cap bind!) */
#endif
#define QROM_CR_STRIDE      (Q_COSET_LEAVES + 4u)     /* +4 leaves (+384B/+1152B) kills 64KB L1D/L2 set aliasing! */

typedef struct {
    uint8_t  fs_pub_digest[32];
    uint8_t  commit_root[QROM_DIGEST_BYTES];
    int      n_queries;
    int      pow_bits;
    uint64_t pow_nonce;
    gf256_t  zc_q0[LOG_ZC], zc_q2[LOG_ZC], zc_q3[LOG_ZC];
    gf256_t  X_claim[N_ROUNDS], Y_claim[N_ROUNDS];
    gf256_t  add_q0[ADDER_VARS], add_q2[ADDER_VARS], add_q3[ADDER_VARS];
    gf256_t  add_claims[5];
    gf256_t  ww_s0[LOG_HASHES], ww_s1[LOG_HASHES], ww_s2[LOG_HASHES];
    gf256_t  M_sub_claim[8], O_sub_claim[8];
    gf256_t  s_partial_A[128], s_partial_B[128], s_partial_C[128];
    gf256_t  wsc_s0[LOG_OUTER], wsc_s1[LOG_OUTER], wsc_s2[LOG_OUTER];
    gf256_t  t_claim[N_POLYS];
    gf256_t  fsc_s0[LOG_K], fsc_s1[LOG_K], fsc_s2[LOG_K];
    uint8_t  fri_roots[FRI_COMMIT_ROUNDS][QROM_DIGEST_BYTES];
    gf256_t  F9[N_F9];
#ifdef QROM_RS17
    /* Authenticated Merkle caps (verified directly up to `commit_root` & `fri_roots[0..3]` by outer verifier!) */
    uint8_t  tree0_cap[QROM_T0_CAP_LEN][32];
    uint8_t  fri0_cap[QROM_F0_CAP_LEN][32];
    uint8_t  fri1_cap[QROM_F1_CAP_LEN][32];
    uint8_t  fri2_cap[QROM_F2_CAP_LEN][32];
    uint8_t  fri3_cap[QROM_F3_CAP_LEN][32];
#endif
} qrom256_hdr_t;

typedef struct {
    uint32_t leaf_idx0;
    gf128_t  leaf0_poly[QROM_N_CHUNKS][2][8];
    uint8_t  path0[LOG_RS - 1][QROM_DIGEST_BYTES];
    gf256_t  fri_leaf[FRI_COMMIT_ROUNDS][4];
    uint8_t  fri_path[FRI_COMMIT_ROUNDS][LOG_RS - 3][QROM_DIGEST_BYTES];
} qrom256_query_t;

typedef struct {
    qrom256_hdr_t   hdr;
    qrom256_query_t queries[MAX_QUERIES];
} qrom256_proof_t;

typedef struct {
    gf256_t  lam, lam2;
    gf256_t  eq_row[1 << LOG_INTERLEAVE];
    gf256_t  z_fri[LOG_K];
    uint8_t  pow_fs_rate[32];
    uint32_t query_indices[MAX_QUERIES];
} qrom256_derived_chal_t;

/* ==================== AVX-512 GF(2^256) SoA HELPERS ==================== */
static inline __attribute__((always_inline)) gf256_t gf256_hsum_soa(__m512i vlo, __m512i vhi) {
    return (gf256_t){ gf128_hsum_x4(vlo), gf128_hsum_x4(vhi) };
}

typedef struct {
    __m512i p0_lo, p0_hi;
    __m512i p1_lo, p1_hi;
    __m512i pm_lo, pm_hi;
} gf256_unred_acc_t;

static inline void gf256_acc_zero(gf256_unred_acc_t *a) {
    a->p0_lo = a->p0_hi = a->p1_lo = a->p1_hi = a->pm_lo = a->pm_hi = _mm512_setzero_si512();
}

static inline __attribute__((always_inline)) void gf256_madd_unred_soa_x4(
    __m512i alo, __m512i ahi, __m512i blo, __m512i bhi, gf256_unred_acc_t *acc
) {
    gf128_madd_unred_x4(alo, blo, &acc->p0_lo, &acc->p0_hi);
    gf128_madd_unred_x4(ahi, bhi, &acc->p1_lo, &acc->p1_hi);
    gf128_madd_unred_x4(_mm512_xor_si512(alo, ahi), _mm512_xor_si512(blo, bhi), &acc->pm_lo, &acc->pm_hi);
}

static inline gf256_t gf256_acc_finish(const gf256_unred_acc_t *acc) {
    __m512i r0 = gf128_reduce_x4(acc->p0_lo, acc->p0_hi);
    __m512i r1 = gf128_reduce_x4(acc->p1_lo, acc->p1_hi);
    __m512i rm = gf128_reduce_x4(acc->pm_lo, acc->pm_hi);
    __m512i out_lo = _mm512_xor_si512(r0, gf128_mul_x4(g_gf256_tau_x4, r1));
    __m512i out_hi = _mm512_xor_si512(rm, r0);
    return gf256_hsum_soa(out_lo, out_hi);
}

static void qrom256_hash_leaf0_poly(const gf128_t leaf0_poly[QROM_N_CHUNKS][2][8], uint8_t out[QROM_DIGEST_BYTES]) {
    uint8_t q[48][QROM_DIGEST_BYTES];
    int tail = 0;
    for (int c = 0; c < QROM_N_CHUNKS; c++) {
        qrom_hash_64_to_dig((const uint8_t *)&leaf0_poly[c][0][0], q[tail++]);
        qrom_hash_64_to_dig((const uint8_t *)&leaf0_poly[c][0][4], q[tail++]);
        qrom_hash_64_to_dig((const uint8_t *)&leaf0_poly[c][1][0], q[tail++]);
        qrom_hash_64_to_dig((const uint8_t *)&leaf0_poly[c][1][4], q[tail++]);
    }
    int head = 0;
    while (tail - head > 1) {
        qrom_parent_dig(q[head], q[head + 1], q[tail]);
        head += 2; tail++;
    }
    memcpy(out, q[head], QROM_DIGEST_BYTES);
}

static inline void qrom256_hash_fri_leaf(const gf256_t fl[4], uint8_t out[QROM_DIGEST_BYTES]) {
    uint8_t d0[QROM_DIGEST_BYTES], d1[QROM_DIGEST_BYTES];
    qrom_hash_64_to_dig((const uint8_t *)&fl[0], d0);
    qrom_hash_64_to_dig((const uint8_t *)&fl[2], d1);
    qrom_parent_dig(d0, d1, out);
}

static inline int qrom256_verify_merkle(
    const uint8_t leaf[QROM_DIGEST_BYTES], uint32_t idx,
    const uint8_t path[][QROM_DIGEST_BYTES], int depth, const uint8_t root[QROM_DIGEST_BYTES]
) {
    uint8_t cur[QROM_DIGEST_BYTES]; memcpy(cur, leaf, QROM_DIGEST_BYTES);
    for (int d = 0; d < depth; d++) {
        if ((idx >> d) & 1u) qrom_parent_dig(path[d], cur, cur);
        else                 qrom_parent_dig(cur, path[d], cur);
    }
    return memcmp(cur, root, QROM_DIGEST_BYTES) == 0;
}

/* ==================== STAGE 2: 4-WAY VECTORIZED MERKLE COMMIT (RS17 & RS16) ==================== */
typedef struct {
    const uint8_t *polys[N_POLYS];
    __m512i       *polys_lo[QROM_N_CHUNKS];
    __m512i       *polys_hi[QROM_N_CHUNKS];
} qrom256_split_ctx_t;

static void qrom256_split_polys_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    qrom256_split_ctx_t *ctx = (qrom256_split_ctx_t *)vctx;
#ifdef QROM_RS17
    (void)scr;
    uint32_t j_per = N_K / (uint32_t)nt, j0 = (uint32_t)tid * j_per, j1 = j0 + j_per;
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
        const uint8_t *src = ctx->polys[m];
        __m512i *lo = ctx->polys_lo[m], *hi = ctx->polys_hi[m];
        for (uint32_t j = j0; j < j1; j++) {
            const uint8_t *p = src + (size_t)j * 128u;
            __m512i za = _mm512_load_si512(p + 0), zb = _mm512_load_si512(p + 64);
            lo[j] = _mm512_permutex2var_epi8(za, idx_even, zb);
            hi[j] = _mm512_permutex2var_epi8(za, idx_odd,  zb);
        }
    }
#else
    split_polys_ctx_t sp;
    for (int m = 0; m < N_POLYS; m++) sp.polys[m] = ctx->polys[m];
    for (int c = 0; c < N_CHUNKS; c++) { sp.polys_lo[c] = ctx->polys_lo[c]; sp.polys_hi[c] = ctx->polys_hi[c]; }
    stage2_split_polys_worker(tid, nt, &sp, scr);
#endif
}

#ifdef QROM_RS17
static inline void qrom256_rs17_coset_top_init(
    uint32_t coset_id, const __m512i *plo, const __m512i *phi, __m512i *buf_lo, __m512i *buf_hi
) {
    const uint16_t c14 = g_what17_flat[14][coset_id >> 3] ^ (uint16_t)((coset_id >> 2) & 1u);
    const uint16_t c13 = g_what17_flat[13][coset_id >> 2] ^ (uint16_t)((coset_id >> 1) & 1u);
    const uint16_t c12 = g_what17_flat[12][coset_id >> 1] ^ (uint16_t)(coset_id & 1u);
    const gfni_tw_t t14 = make_gfni_tw(c14), t13 = make_gfni_tw(c13), t12 = make_gfni_tw(c12);
    const __m512i v14_0 = _mm512_set1_epi8((char)t14.w0), v14_c = _mm512_set1_epi8((char)t14.w1c), v14_1 = _mm512_set1_epi8((char)t14.w1), v14_s = _mm512_set1_epi8((char)t14.wsum);
    const __m512i v13_0 = _mm512_set1_epi8((char)t13.w0), v13_c = _mm512_set1_epi8((char)t13.w1c), v13_1 = _mm512_set1_epi8((char)t13.w1), v13_s = _mm512_set1_epi8((char)t13.wsum);
    const __m512i v12_0 = _mm512_set1_epi8((char)t12.w0), v12_c = _mm512_set1_epi8((char)t12.w1c), v12_1 = _mm512_set1_epi8((char)t12.w1), v12_s = _mm512_set1_epi8((char)t12.wsum);
    for (uint32_t j = 0; j < Q_COSET_PTS; j++) {
        __m512i d0l = plo[j +  0*4096], d0h = phi[j +  0*4096];
        __m512i d1l = plo[j +  1*4096], d1h = phi[j +  1*4096];
        __m512i d2l = plo[j +  2*4096], d2h = phi[j +  2*4096];
        __m512i d3l = plo[j +  3*4096], d3h = phi[j +  3*4096];
        if (c14 != 0) {
            gfni_madd_64x(&d0l, &d0h, plo[j + 4*4096], phi[j + 4*4096], v14_0, v14_c, v14_1, v14_s);
            gfni_madd_64x(&d1l, &d1h, plo[j + 5*4096], phi[j + 5*4096], v14_0, v14_c, v14_1, v14_s);
            gfni_madd_64x(&d2l, &d2h, plo[j + 6*4096], phi[j + 6*4096], v14_0, v14_c, v14_1, v14_s);
            gfni_madd_64x(&d3l, &d3h, plo[j + 7*4096], phi[j + 7*4096], v14_0, v14_c, v14_1, v14_s);
        }
        if (c13 != 0) {
            gfni_madd_64x(&d0l, &d0h, d2l, d2h, v13_0, v13_c, v13_1, v13_s);
            gfni_madd_64x(&d1l, &d1h, d3l, d3h, v13_0, v13_c, v13_1, v13_s);
        }
        if (c12 != 0) gfni_madd_64x(&d0l, &d0h, d1l, d1h, v12_0, v12_c, v12_1, v12_s);
        buf_lo[j] = d0l; buf_hi[j] = d0h;
    }
}
#endif

typedef struct {
    const __m512i *polys_lo[QROM_N_CHUNKS];
    const __m512i *polys_hi[QROM_N_CHUNKS];
    uint8_t      (*tree0)[QROM_DIGEST_BYTES];
    uint8_t      (*chunk_roots)[QROM_N_CHUNKS][QROM_DIGEST_BYTES];
} qrom256_commit_ctx_t;

static void qrom256_commit_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    qrom256_commit_ctx_t *ctx = (qrom256_commit_ctx_t *)vctx;
    __m512i *buf_lo = scr->buf_lo, *buf_hi = scr->buf_hi;

#ifdef QROM_RS17
    /* Each of `nt` threads evaluates `32 / nt` cosets of 4,096 points (`N_LEAVES0 = 65,536`)! */
    uint32_t cosets_per_tid = 32u / (uint32_t)nt;
    uint8_t (*chunk_roots)[3][32] = ctx->chunk_roots + (size_t)tid * QROM_CR_STRIDE;
    for (uint32_t sub = 0; sub < cosets_per_tid; sub++) {
        uint32_t coset_id = (uint32_t)tid * cosets_per_tid + sub;
        uint32_t x_base = coset_id << 12, leaf_base = coset_id << 11;
        int hi_half = (coset_id >= 16u);

        for (int c = 0; c < 3; c++) {
            qrom256_rs17_coset_top_init(coset_id, ctx->polys_lo[c], ctx->polys_hi[c], buf_lo, buf_hi);
            for (int i = 11; i >= 8; i--) {
                uint32_t half = 1u << i, stride = half << 1;
                for (uint32_t blk = 0; blk < Q_COSET_PTS; blk += stride) {
                    gfni_tw_t tw = g_gfni17_tw[i][(x_base | blk) >> (i + 1)];
                    __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                    __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                    for (uint32_t j = 0; j < half; j++)
                        gfni_bfly_64x(&buf_lo[blk + j], &buf_hi[blk + j], &buf_lo[blk + j + half], &buf_hi[blk + j + half], vw0, vwc, vw1, vws);
                }
            }
            for (uint32_t sb = 0; sb < Q_COSET_PTS; sb += 256) {
                __m512i *slo = buf_lo + sb, *shi = buf_hi + sb;
                for (int i = 7; i >= 0; i--) {
                    uint32_t half = 1u << i, stride = half << 1;
                    for (uint32_t blk = 0; blk < 256; blk += stride) {
                        gfni_tw_t tw = g_gfni17_tw[i][(x_base | (sb + blk)) >> (i + 1)];
                        __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                        __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                        for (uint32_t j = 0; j < half; j++)
                            gfni_bfly_64x(&slo[blk + j], &shi[blk + j], &slo[blk + j + half], &shi[blk + j + half], vw0, vwc, vw1, vws);
                    }
                }
                uint32_t l_base = sb >> 1;
                uint8_t p01_4[4][64], p23_4[4][64], pdig[4][64];
                for (uint32_t l = 0; l < 128; l += 4) {
                    for (int k = 0; k < 4; k++) {
                        uint32_t pt = 2 * (l + (uint32_t)k);
                        __m512i raw4[4] = {
                            _mm512_unpacklo_epi8(slo[pt + 0], shi[pt + 0]), _mm512_unpackhi_epi8(slo[pt + 0], shi[pt + 0]),
                            _mm512_unpacklo_epi8(slo[pt + 1], shi[pt + 1]), _mm512_unpackhi_epi8(slo[pt + 1], shi[pt + 1])
                        };
                        __m512i poly4[4], o0, o1, o2, o3;
                        apply_vpshufb_16x_zmm4(raw4, g_beta_vpshufb_lo, g_beta_vpshufb_hi, poly4);
                        if (hi_half) {
                            /* Artin-Schreier level-0 `+ v * odd` shift on polynomial-basis `(pt0, pt1)`! */
                            __m512i d0 = gf128_mul_x4(g_as17_v_x4, _mm512_xor_si512(poly4[0], poly4[2]));
                            __m512i d1 = gf128_mul_x4(g_as17_v_x4, _mm512_xor_si512(poly4[1], poly4[3]));
                            poly4[0] = _mm512_xor_si512(poly4[0], d0); poly4[2] = _mm512_xor_si512(poly4[2], d0);
                            poly4[1] = _mm512_xor_si512(poly4[1], d1); poly4[3] = _mm512_xor_si512(poly4[3], d1);
                        }
                        qg_grostl_p512_mmo_4x(poly4[0], poly4[1], poly4[2], poly4[3], &o0, &o1, &o2, &o3);
                        _mm256_storeu_si256((__m256i *)(p01_4[k] +  0), _mm512_castsi512_si256(o0));
                        _mm256_storeu_si256((__m256i *)(p01_4[k] + 32), _mm512_castsi512_si256(o1));
                        _mm256_storeu_si256((__m256i *)(p23_4[k] +  0), _mm512_castsi512_si256(o2));
                        _mm256_storeu_si256((__m256i *)(p23_4[k] + 32), _mm512_castsi512_si256(o3));
                    }
                    __m512i a0, a1, a2, a3, b0, b1, b2, b3, r0, r1, r2, r3;
                    qg_grostl_p512_mmo_4x(_mm512_loadu_si512(p01_4[0]), _mm512_loadu_si512(p01_4[1]),
                                          _mm512_loadu_si512(p01_4[2]), _mm512_loadu_si512(p01_4[3]), &a0, &a1, &a2, &a3);
                    qg_grostl_p512_mmo_4x(_mm512_loadu_si512(p23_4[0]), _mm512_loadu_si512(p23_4[1]),
                                          _mm512_loadu_si512(p23_4[2]), _mm512_loadu_si512(p23_4[3]), &b0, &b1, &b2, &b3);
                    _mm256_storeu_si256((__m256i *)(pdig[0] +  0), _mm512_castsi512_si256(a0)); _mm256_storeu_si256((__m256i *)(pdig[0] + 32), _mm512_castsi512_si256(b0));
                    _mm256_storeu_si256((__m256i *)(pdig[1] +  0), _mm512_castsi512_si256(a1)); _mm256_storeu_si256((__m256i *)(pdig[1] + 32), _mm512_castsi512_si256(b1));
                    _mm256_storeu_si256((__m256i *)(pdig[2] +  0), _mm512_castsi512_si256(a2)); _mm256_storeu_si256((__m256i *)(pdig[2] + 32), _mm512_castsi512_si256(b2));
                    _mm256_storeu_si256((__m256i *)(pdig[3] +  0), _mm512_castsi512_si256(a3)); _mm256_storeu_si256((__m256i *)(pdig[3] + 32), _mm512_castsi512_si256(b3));
                    qg_grostl_p512_mmo_4x(_mm512_loadu_si512(pdig[0]), _mm512_loadu_si512(pdig[1]),
                                          _mm512_loadu_si512(pdig[2]), _mm512_loadu_si512(pdig[3]), &r0, &r1, &r2, &r3);
                    _mm256_storeu_si256((__m256i *)chunk_roots[l_base + l + 0][c], _mm512_castsi512_si256(r0));
                    _mm256_storeu_si256((__m256i *)chunk_roots[l_base + l + 1][c], _mm512_castsi512_si256(r1));
                    _mm256_storeu_si256((__m256i *)chunk_roots[l_base + l + 2][c], _mm512_castsi512_si256(r2));
                    _mm256_storeu_si256((__m256i *)chunk_roots[l_base + l + 3][c], _mm512_castsi512_si256(r3));
                }
            }
        }
        uint8_t (*leaf_dst)[32] = ctx->tree0 + N_LEAVES0 + leaf_base;
        for (uint32_t l = 0; l < Q_COSET_LEAVES; l += 4) {
            uint8_t p01[8][32], m01[4][32], pr[8][32];
            for (int k = 0; k < 4; k++) {
                memcpy(p01[2*k + 0], chunk_roots[l + k][0], 32);
                memcpy(p01[2*k + 1], chunk_roots[l + k][1], 32);
            }
            qg_parents_4x(p01, m01);
            for (int k = 0; k < 4; k++) {
                memcpy(pr[2*k + 0], chunk_roots[l + k][2], 32);
                memcpy(pr[2*k + 1], m01[k],                32);
            }
            qg_parents_4x(pr, leaf_dst + l);
        }
    }
    /* Build thread-local `(N_LEAVES0 / nt)`-leaf subtree! */
    uint32_t leaves_per_tid = N_LEAVES0 / (uint32_t)nt;
    uint32_t lvl_off = N_LEAVES0 >> 1, base_i = ((uint32_t)tid * leaves_per_tid) >> 1, cnt = leaves_per_tid >> 1;
    while (cnt >= 1) {
        if (cnt >= 4) for (uint32_t i = 0; i < cnt; i += 4) qg_parents_4x(ctx->tree0 + 2 * (lvl_off + base_i + i), ctx->tree0 + lvl_off + base_i + i);
        else          for (uint32_t i = 0; i < cnt; i++)     qg_parent_32(ctx->tree0[2 * (lvl_off + base_i + i)], ctx->tree0[2 * (lvl_off + base_i + i) + 1], ctx->tree0[lvl_off + base_i + i]);
        lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
    }
#else
    const uint32_t x_base = (uint32_t)tid * Q_COSET_PTS, leaf_base = (uint32_t)tid * Q_COSET_LEAVES;
    uint8_t (*chunk_roots)[N_CHUNKS][QROM_DIGEST_BYTES] = ctx->chunk_roots + (size_t)tid * QROM_CR_STRIDE;

    for (int c = 0; c < N_CHUNKS; c++) {
        qg_ntt_coset_top_init(tid, ctx->polys_lo[c], ctx->polys_hi[c], buf_lo, buf_hi);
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
            for (int i = 7; i >= 0; i--) {
                uint32_t half = 1u << i, stride = half << 1;
                for (uint32_t blk = 0; blk < 256; blk += stride) {
                    gfni_tw_t tw = g_gfni_tw[i][(x_base | (sb + blk)) >> (i + 1)];
                    __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                    __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                    for (uint32_t j = 0; j < half; j++)
                        gfni_bfly_64x(&slo[blk + j], &shi[blk + j], &slo[blk + j + half], &shi[blk + j + half], vw0, vwc, vw1, vws);
                }
            }
            uint32_t l_base = sb >> 1;
            for (uint32_t l = 0; l < 128; l += 4) {
                uint8_t in01[8][QROM_DIGEST_BYTES], in23[8][QROM_DIGEST_BYTES], mid[8][QROM_DIGEST_BYTES], cr4[4][QROM_DIGEST_BYTES];
                for (int k = 0; k < 4; k++) {
                    uint32_t pt = 2 * (l + (uint32_t)k);
                    __m512i raw4[4] = {
                        _mm512_unpacklo_epi8(slo[pt + 0], shi[pt + 0]), _mm512_unpackhi_epi8(slo[pt + 0], shi[pt + 0]),
                        _mm512_unpacklo_epi8(slo[pt + 1], shi[pt + 1]), _mm512_unpackhi_epi8(slo[pt + 1], shi[pt + 1])
                    };
                    __m512i poly4[4];
                    apply_vpshufb_16x_zmm4(raw4, g_beta_vpshufb_lo, g_beta_vpshufb_hi, poly4);
                    uint8_t b4[4][64];
                    _mm512_storeu_si512(b4[0], poly4[0]); _mm512_storeu_si512(b4[1], poly4[1]);
                    _mm512_storeu_si512(b4[2], poly4[2]); _mm512_storeu_si512(b4[3], poly4[3]);
                    qrom_hash_64_to_dig(b4[0], in01[2*k+0]); qrom_hash_64_to_dig(b4[1], in01[2*k+1]);
                    qrom_hash_64_to_dig(b4[2], in23[2*k+0]); qrom_hash_64_to_dig(b4[3], in23[2*k+1]);
                }
                uint8_t d01[4][QROM_DIGEST_BYTES], d23[4][QROM_DIGEST_BYTES];
                qrom_parents_4x(in01, d01); qrom_parents_4x(in23, d23);
                for (int k = 0; k < 4; k++) { memcpy(mid[2 * k + 0], d01[k], QROM_DIGEST_BYTES); memcpy(mid[2 * k + 1], d23[k], QROM_DIGEST_BYTES); }
                qrom_parents_4x(mid, cr4);
                for (int k = 0; k < 4; k++) memcpy(chunk_roots[l_base + l + (uint32_t)k][c], cr4[k], QROM_DIGEST_BYTES);
            }
        }
    }
    uint8_t (*leaf_dst)[QROM_DIGEST_BYTES] = ctx->tree0 + N_LEAVES0 + leaf_base;
    for (uint32_t l = 0; l < Q_COSET_LEAVES; l += 4) {
        uint8_t p6[8][QROM_DIGEST_BYTES], p7[8][QROM_DIGEST_BYTES], p8[8][QROM_DIGEST_BYTES];
        uint8_t q6[4][QROM_DIGEST_BYTES], q7[4][QROM_DIGEST_BYTES], q8[4][QROM_DIGEST_BYTES], q9[4][QROM_DIGEST_BYTES];
        uint8_t p9[8][QROM_DIGEST_BYTES], pr[8][QROM_DIGEST_BYTES];
        for (int k = 0; k < 4; k++) {
            memcpy(p6[2*k+0], chunk_roots[l+k][0], QROM_DIGEST_BYTES); memcpy(p6[2*k+1], chunk_roots[l+k][1], QROM_DIGEST_BYTES);
            memcpy(p7[2*k+0], chunk_roots[l+k][2], QROM_DIGEST_BYTES); memcpy(p7[2*k+1], chunk_roots[l+k][3], QROM_DIGEST_BYTES);
            memcpy(p8[2*k+0], chunk_roots[l+k][4], QROM_DIGEST_BYTES); memcpy(p8[2*k+1], chunk_roots[l+k][5], QROM_DIGEST_BYTES);
        }
        qrom_parents_4x(p6, q6); qrom_parents_4x(p7, q7); qrom_parents_4x(p8, q8);
        for (int k = 0; k < 4; k++) { memcpy(p9[2*k+0], q6[k], QROM_DIGEST_BYTES); memcpy(p9[2*k+1], q7[k], QROM_DIGEST_BYTES); }
        qrom_parents_4x(p9, q9);
        for (int k = 0; k < 4; k++) { memcpy(pr[2*k+0], q8[k], QROM_DIGEST_BYTES); memcpy(pr[2*k+1], q9[k], QROM_DIGEST_BYTES); }
        qrom_parents_4x(pr, leaf_dst + l);
    }

    uint32_t lvl_off = N_LEAVES0 >> 1, base_i = leaf_base >> 1, cnt = Q_COSET_LEAVES >> 1;
    while (cnt >= 1) {
        if (cnt >= 4) for (uint32_t i = 0; i < cnt; i += 4) qrom_parents_4x(ctx->tree0 + 2 * (lvl_off + base_i + i), ctx->tree0 + lvl_off + base_i + i);
        else          for (uint32_t i = 0; i < cnt; i++)     qrom_parent_dig(ctx->tree0[2 * (lvl_off + base_i + i)], ctx->tree0[2 * (lvl_off + base_i + i) + 1], ctx->tree0[lvl_off + base_i + i]);
        lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
    }
#endif
}

/* On-demand Query Evaluation Worker for both `QROM_RS17` and `RS16` */
typedef struct {
    const __m512i   *polys_lo[QROM_N_CHUNKS];
    const __m512i   *polys_hi[QROM_N_CHUNKS];
    qrom256_proof_t *pf;
} qrom256_qeval_ctx_t;

static void qrom256_qeval_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    qrom256_qeval_ctx_t *ctx = (qrom256_qeval_ctx_t *)vctx;
    qrom256_proof_t *pf = ctx->pf;
    __m512i *buf_lo = scr->buf_lo, *buf_hi = scr->buf_hi;

#ifdef QROM_RS17
    uint32_t cosets_per_tid = 32u / (uint32_t)nt;
    for (uint32_t sub = 0; sub < cosets_per_tid; sub++) {
        uint32_t coset_id = (uint32_t)tid * cosets_per_tid + sub;
        int q_list[MAX_QUERIES], nq = 0;
        uint32_t sb_mask = 0;
        for (int q = 0; q < pf->hdr.n_queries; q++) {
            uint32_t idx = pf->queries[q].leaf_idx0;
            if ((idx >> 11) == coset_id) {
                q_list[nq++] = q;
                sb_mask |= 1u << ((idx >> 7) & 15u);
            }
        }
        if (nq == 0) continue;
        uint32_t x_base = coset_id << 12;
        int hi_half = (coset_id >= 16u);
        for (int c = 0; c < 3; c++) {
            qrom256_rs17_coset_top_init(coset_id, ctx->polys_lo[c], ctx->polys_hi[c], buf_lo, buf_hi);
            for (int i = 11; i >= 8; i--) {
                uint32_t half = 1u << i, stride = half << 1, sb_per_blk = stride >> 8;
                for (uint32_t blk = 0; blk < Q_COSET_PTS; blk += stride) {
                    if (!(sb_mask & (((1u << sb_per_blk) - 1u) << (blk >> 8)))) continue;
                    gfni_tw_t tw = g_gfni17_tw[i][(x_base | blk) >> (i + 1)];
                    __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                    __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                    for (uint32_t j = 0; j < half; j++)
                        gfni_bfly_64x(&buf_lo[blk + j], &buf_hi[blk + j], &buf_lo[blk + j + half], &buf_hi[blk + j + half], vw0, vwc, vw1, vws);
                }
            }
            for (uint32_t sbi = 0; sbi < 16; sbi++) {
                if (!(sb_mask & (1u << sbi))) continue;
                uint32_t sb = sbi << 8;
                __m512i *slo = buf_lo + sb, *shi = buf_hi + sb;
                for (int i = 7; i >= 0; i--) {
                    uint32_t half = 1u << i, stride = half << 1;
                    for (uint32_t blk = 0; blk < 256; blk += stride) {
                        gfni_tw_t tw = g_gfni17_tw[i][(x_base | (sb + blk)) >> (i + 1)];
                        __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                        __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                        for (uint32_t j = 0; j < half; j++)
                            gfni_bfly_64x(&slo[blk + j], &shi[blk + j], &slo[blk + j + half], &shi[blk + j + half], vw0, vwc, vw1, vws);
                    }
                }
            }
            for (int qi = 0; qi < nq; qi++) {
                qrom256_query_t *qr = &pf->queries[q_list[qi]];
                uint32_t pt = (qr->leaf_idx0 & 2047u) << 1;
                __m512i raw4[4] = {
                    _mm512_unpacklo_epi8(buf_lo[pt + 0], buf_hi[pt + 0]), _mm512_unpackhi_epi8(buf_lo[pt + 0], buf_hi[pt + 0]),
                    _mm512_unpacklo_epi8(buf_lo[pt + 1], buf_hi[pt + 1]), _mm512_unpackhi_epi8(buf_lo[pt + 1], buf_hi[pt + 1])
                };
                __m512i poly4[4];
                apply_vpshufb_16x_zmm4(raw4, g_beta_vpshufb_lo, g_beta_vpshufb_hi, poly4);
                if (hi_half) {
                    __m512i d0 = gf128_mul_x4(g_as17_v_x4, _mm512_xor_si512(poly4[0], poly4[2]));
                    __m512i d1 = gf128_mul_x4(g_as17_v_x4, _mm512_xor_si512(poly4[1], poly4[3]));
                    poly4[0] = _mm512_xor_si512(poly4[0], d0); poly4[2] = _mm512_xor_si512(poly4[2], d0);
                    poly4[1] = _mm512_xor_si512(poly4[1], d1); poly4[3] = _mm512_xor_si512(poly4[3], d1);
                }
                _mm512_storeu_si512(&qr->leaf0_poly[c][0][0], poly4[0]);
                _mm512_storeu_si512(&qr->leaf0_poly[c][0][4], poly4[1]);
                _mm512_storeu_si512(&qr->leaf0_poly[c][1][0], poly4[2]);
                _mm512_storeu_si512(&qr->leaf0_poly[c][1][4], poly4[3]);
            }
        }
    }
#else
    int q_list[MAX_QUERIES], nq = 0;
    uint32_t sb_mask = 0;
    for (int q = 0; q < pf->hdr.n_queries; q++) {
        uint32_t idx = pf->queries[q].leaf_idx0;
        if ((idx >> 11) == (uint32_t)tid) { q_list[nq++] = q; sb_mask |= 1u << ((idx >> 7) & 15u); }
    }
    if (nq == 0) return;
    uint32_t x_base = (uint32_t)tid << 12;
    for (int c = 0; c < N_CHUNKS; c++) {
        qg_ntt_coset_top_init(tid, ctx->polys_lo[c], ctx->polys_hi[c], buf_lo, buf_hi);
        for (int i = 11; i >= 8; i--) {
            uint32_t half = 1u << i, stride = half << 1, sb_per_blk = stride >> 8;
            for (uint32_t blk = 0; blk < Q_COSET_PTS; blk += stride) {
                if (!(sb_mask & (((1u << sb_per_blk) - 1u) << (blk >> 8)))) continue;
                gfni_tw_t tw = g_gfni_tw[i][(x_base | blk) >> (i + 1)];
                __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                for (uint32_t j = 0; j < half; j++)
                    gfni_bfly_64x(&buf_lo[blk + j], &buf_hi[blk + j], &buf_lo[blk + j + half], &buf_hi[blk + j + half], vw0, vwc, vw1, vws);
            }
        }
        for (uint32_t sbi = 0; sbi < 16; sbi++) {
            if (!(sb_mask & (1u << sbi))) continue;
            uint32_t sb = sbi << 8;
            __m512i *slo = buf_lo + sb, *shi = buf_hi + sb;
            for (int i = 7; i >= 0; i--) {
                uint32_t half = 1u << i, stride = half << 1;
                for (uint32_t blk = 0; blk < 256; blk += stride) {
                    gfni_tw_t tw = g_gfni_tw[i][(x_base | (sb + blk)) >> (i + 1)];
                    __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                    __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                    for (uint32_t j = 0; j < half; j++)
                        gfni_bfly_64x(&slo[blk + j], &shi[blk + j], &slo[blk + j + half], &shi[blk + j + half], vw0, vwc, vw1, vws);
                }
            }
        }
        for (int qi = 0; qi < nq; qi++) {
            qrom256_query_t *qr = &pf->queries[q_list[qi]];
            uint32_t pt = (qr->leaf_idx0 & 2047u) << 1;
            __m512i raw4[4] = {
                _mm512_unpacklo_epi8(buf_lo[pt + 0], buf_hi[pt + 0]), _mm512_unpackhi_epi8(buf_lo[pt + 0], buf_hi[pt + 0]),
                _mm512_unpacklo_epi8(buf_lo[pt + 1], buf_hi[pt + 1]), _mm512_unpackhi_epi8(buf_lo[pt + 1], buf_hi[pt + 1])
            };
            __m512i poly4[4];
            apply_vpshufb_16x_zmm4(raw4, g_beta_vpshufb_lo, g_beta_vpshufb_hi, poly4);
            _mm512_storeu_si512(&qr->leaf0_poly[c][0][0], poly4[0]);
            _mm512_storeu_si512(&qr->leaf0_poly[c][0][4], poly4[1]);
            _mm512_storeu_si512(&qr->leaf0_poly[c][1][0], poly4[2]);
            _mm512_storeu_si512(&qr->leaf0_poly[c][1][4], poly4[3]);
        }
    }
#endif
}

/* ==================== STAGE 3A: AVX-512 VECTORIZED GF(2^256) S-BOX ZEROCHECK ==================== */
typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    const __m512i *eq_psi_lo, *eq_psi_hi;
    const gf256_t *eq_cell_r0;
    const gf256_t *gam_A, *gam_B;
    gf256_t        p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} qrom256_r0_ctx_t;

static void qrom256_zc_r0_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qrom256_r0_ctx_t *ctx = (qrom256_r0_ctx_t *)vctx;
    uint32_t s_per = (uint32_t)(N_ROUNDS * 32) / (uint32_t)nt, s0 = (uint32_t)tid * s_per, s1 = s0 + s_per;
    const __m512i v2 = _mm512_set1_epi8(2), v1 = _mm512_set1_epi8(1);
    gf256_t acc_q0 = gf256_zero(), acc_q2 = gf256_zero(), acc_q3 = gf256_zero();

    for (uint32_t slot = s0; slot < s1; slot++) {
        uint32_t r = slot >> 5, p = slot & 31u;
        size_t rp_off = ((size_t)r * 64u + 2u * p) * X_STRIDE;
        const uint8_t *xev = ctx->X_bytes + rp_off, *xod = xev + X_STRIDE;
        const uint8_t *yev = ctx->Y_bytes + rp_off, *yod = yev + X_STRIDE;

        __m512i a2_lo = _mm512_setzero_si512(), b2_lo = _mm512_setzero_si512(), a3_lo = _mm512_setzero_si512(), b3_lo = _mm512_setzero_si512();
        __m512i a2_hi = _mm512_setzero_si512(), b2_hi = _mm512_setzero_si512(), a3_hi = _mm512_setzero_si512(), b3_hi = _mm512_setzero_si512();
        __m512i a0_lo = _mm512_setzero_si512(), b0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512(), b0_hi = _mm512_setzero_si512();
        int has_nz0 = 0;

        for (uint32_t h = 0; h < N_HASHES; h += 64) {
            __m512i x0 = _mm512_load_si512(xev + h), x1 = _mm512_load_si512(xod + h);
            __m512i y0 = _mm512_load_si512(yev + h), y1 = _mm512_load_si512(yod + h);
            __m512i dx = _mm512_xor_si512(x0, x1),   dy = _mm512_xor_si512(y0, y1);
            const __m512i *ep_l = ctx->eq_psi_lo + (h >> 2), *ep_h = ctx->eq_psi_hi + (h >> 2);

            __m512i x0s = _mm512_gf2p8mul_epi8(x0, x0), y0s = _mm512_gf2p8mul_epi8(y0, y0);
            __m512i v0a = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0s, y0), x0);
            __m512i v0b = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0, y0s), y0);
            if (__builtin_expect((_mm512_test_epi8_mask(v0a, v0a) | _mm512_test_epi8_mask(v0b, v0b)) != 0, 0)) {
                has_nz0 = 1;
                __m512i vq = _mm512_setzero_si512();
                for (int q = 0; q < 16; q++) {
                    __m512i s0a = _mm512_shuffle_epi8(v0a, vq), s0b = _mm512_shuffle_epi8(v0b, vq);
                    a0_lo = _mm512_xor_si512(a0_lo, _mm512_gf2p8mul_epi8(s0a, ep_l[q]));
                    b0_lo = _mm512_xor_si512(b0_lo, _mm512_gf2p8mul_epi8(s0b, ep_l[q]));
                    a0_hi = _mm512_xor_si512(a0_hi, _mm512_gf2p8mul_epi8(s0a, ep_h[q]));
                    b0_hi = _mm512_xor_si512(b0_hi, _mm512_gf2p8mul_epi8(s0b, ep_h[q]));
                    vq = _mm512_add_epi8(vq, v1);
                }
            }
            __m512i x2 = _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(dx, v2)), y2 = _mm512_xor_si512(y0, _mm512_gf2p8mul_epi8(dy, v2));
            __m512i x3 = _mm512_xor_si512(x2, dx), y3 = _mm512_xor_si512(y2, dy);
            __m512i v2a = _mm512_xor_si512(_mm512_gf2p8mul_epi8(_mm512_gf2p8mul_epi8(x2, x2), y2), x2);
            __m512i v2b = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2, _mm512_gf2p8mul_epi8(y2, y2)), y2);
            __m512i v3a = _mm512_xor_si512(_mm512_gf2p8mul_epi8(_mm512_gf2p8mul_epi8(x3, x3), y3), x3);
            __m512i v3b = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x3, _mm512_gf2p8mul_epi8(y3, y3)), y3);
            __m512i vq = _mm512_setzero_si512();
            for (int q = 0; q < 16; q++) {
                __m512i el = ep_l[q], eh = ep_h[q];
                __m512i s2a = _mm512_shuffle_epi8(v2a, vq), s2b = _mm512_shuffle_epi8(v2b, vq);
                __m512i s3a = _mm512_shuffle_epi8(v3a, vq), s3b = _mm512_shuffle_epi8(v3b, vq);
                a2_lo = _mm512_xor_si512(a2_lo, _mm512_gf2p8mul_epi8(s2a, el));
                b2_lo = _mm512_xor_si512(b2_lo, _mm512_gf2p8mul_epi8(s2b, el));
                a3_lo = _mm512_xor_si512(a3_lo, _mm512_gf2p8mul_epi8(s3a, el));
                b3_lo = _mm512_xor_si512(b3_lo, _mm512_gf2p8mul_epi8(s3b, el));
                a2_hi = _mm512_xor_si512(a2_hi, _mm512_gf2p8mul_epi8(s2a, eh));
                b2_hi = _mm512_xor_si512(b2_hi, _mm512_gf2p8mul_epi8(s2b, eh));
                a3_hi = _mm512_xor_si512(a3_hi, _mm512_gf2p8mul_epi8(s3a, eh));
                b3_hi = _mm512_xor_si512(b3_hi, _mm512_gf2p8mul_epi8(s3b, eh));
                vq = _mm512_add_epi8(vq, v1);
            }
        }
        gf256_t wA = gf256_mul(ctx->gam_A[r], ctx->eq_cell_r0[p]);
        gf256_t wB = gf256_mul(ctx->gam_B[r], ctx->eq_cell_r0[p]);
        if (__builtin_expect(has_nz0, 0)) {
            gf256_t g0a = { psi_inv_zmm(a0_lo), psi_inv_zmm(a0_hi) }, g0b = { psi_inv_zmm(b0_lo), psi_inv_zmm(b0_hi) };
            acc_q0 = gf256_add(acc_q0, gf256_add(gf256_mul(wA, g0a), gf256_mul(wB, g0b)));
        }
        gf256_t g2a = { psi_inv_zmm(a2_lo), psi_inv_zmm(a2_hi) }, g2b = { psi_inv_zmm(b2_lo), psi_inv_zmm(b2_hi) };
        gf256_t g3a = { psi_inv_zmm(a3_lo), psi_inv_zmm(a3_hi) }, g3b = { psi_inv_zmm(b3_lo), psi_inv_zmm(b3_hi) };
        acc_q2 = gf256_add(acc_q2, gf256_add(gf256_mul(wA, g2a), gf256_mul(wB, g2b)));
        acc_q3 = gf256_add(acc_q3, gf256_add(gf256_mul(wA, g3a), gf256_mul(wB, g3b)));
    }
    ctx->p_q0[tid] = acc_q0; ctx->p_q2[tid] = acc_q2; ctx->p_q3[tid] = acc_q3;
}

static inline __attribute__((always_inline)) void qrom256_sbox_eval_soa_x4(
    __m512i x0_l, __m512i x0_h, __m512i x1_l, __m512i x1_h,
    __m512i y0_l, __m512i y0_h, __m512i y1_l, __m512i y1_h,
    __m512i eh_l, __m512i eh_h,
    gf256_unred_acc_t *a0, gf256_unred_acc_t *b0,
    gf256_unred_acc_t *a2, gf256_unred_acc_t *b2,
    gf256_unred_acc_t *a3, gf256_unred_acc_t *b3
) {
    __m512i dx_l = _mm512_xor_si512(x0_l, x1_l), dx_h = _mm512_xor_si512(x0_h, x1_h);
    __m512i dy_l = _mm512_xor_si512(y0_l, y1_l), dy_h = _mm512_xor_si512(y0_h, y1_h);

    __m512i xe0_l, xe0_h, xed_l, xed_h, ye0_l, ye0_h, yed_l, yed_h;
    gf256_mul_soa_x4(x0_l, x0_h, eh_l, eh_h, &xe0_l, &xe0_h);
    gf256_mul_soa_x4(dx_l, dx_h, eh_l, eh_h, &xed_l, &xed_h);
    gf256_mul_soa_x4(y0_l, y0_h, eh_l, eh_h, &ye0_l, &ye0_h);
    gf256_mul_soa_x4(dy_l, dy_h, eh_l, eh_h, &yed_l, &yed_h);

    __m512i xe2_l = _mm512_xor_si512(xe0_l, gf128_mul_x_x4(xed_l)), xe2_h = _mm512_xor_si512(xe0_h, gf128_mul_x_x4(xed_h));
    __m512i xe3_l = _mm512_xor_si512(xe2_l, xed_l),                 xe3_h = _mm512_xor_si512(xe2_h, xed_h);
    __m512i ye2_l = _mm512_xor_si512(ye0_l, gf128_mul_x_x4(yed_l)), ye2_h = _mm512_xor_si512(ye0_h, gf128_mul_x_x4(yed_h));
    __m512i ye3_l = _mm512_xor_si512(ye2_l, yed_l),                 ye3_h = _mm512_xor_si512(ye2_h, yed_h);

    {
        __m512i x0s_l, x0s_h, dxs_l, dxs_h;
        gf256_sq_soa_x4(x0_l, x0_h, &x0s_l, &x0s_h);
        gf256_sq_soa_x4(dx_l, dx_h, &dxs_l, &dxs_h);
        __m512i x2s_l = _mm512_xor_si512(x0s_l, gf128_mul_x2_x4(dxs_l)), x2s_h = _mm512_xor_si512(x0s_h, gf128_mul_x2_x4(dxs_h));
        __m512i x3s_l = _mm512_xor_si512(x2s_l, dxs_l),                  x3s_h = _mm512_xor_si512(x2s_h, dxs_h);

        gf256_madd_unred_soa_x4(x0s_l, x0s_h, ye0_l, ye0_h, a0);
        a0->p0_lo = _mm512_xor_si512(a0->p0_lo, xe0_l);
        a0->pm_lo = _mm512_xor_si512(a0->pm_lo, _mm512_xor_si512(xe0_l, xe0_h));

        gf256_madd_unred_soa_x4(x2s_l, x2s_h, ye2_l, ye2_h, a2);
        a2->p0_lo = _mm512_xor_si512(a2->p0_lo, xe2_l);
        a2->pm_lo = _mm512_xor_si512(a2->pm_lo, _mm512_xor_si512(xe2_l, xe2_h));

        gf256_madd_unred_soa_x4(x3s_l, x3s_h, ye3_l, ye3_h, a3);
        a3->p0_lo = _mm512_xor_si512(a3->p0_lo, xe3_l);
        a3->pm_lo = _mm512_xor_si512(a3->pm_lo, _mm512_xor_si512(xe3_l, xe3_h));
    }
    {
        __m512i y0s_l, y0s_h, dys_l, dys_h;
        gf256_sq_soa_x4(y0_l, y0_h, &y0s_l, &y0s_h);
        gf256_sq_soa_x4(dy_l, dy_h, &dys_l, &dys_h);
        __m512i y2s_l = _mm512_xor_si512(y0s_l, gf128_mul_x2_x4(dys_l)), y2s_h = _mm512_xor_si512(y0s_h, gf128_mul_x2_x4(dys_h));
        __m512i y3s_l = _mm512_xor_si512(y2s_l, dys_l),                  y3s_h = _mm512_xor_si512(y2s_h, dys_h);

        gf256_madd_unred_soa_x4(y0s_l, y0s_h, xe0_l, xe0_h, b0);
        b0->p0_lo = _mm512_xor_si512(b0->p0_lo, ye0_l);
        b0->pm_lo = _mm512_xor_si512(b0->pm_lo, _mm512_xor_si512(ye0_l, ye0_h));

        gf256_madd_unred_soa_x4(y2s_l, y2s_h, xe2_l, xe2_h, b2);
        b2->p0_lo = _mm512_xor_si512(b2->p0_lo, ye2_l);
        b2->pm_lo = _mm512_xor_si512(b2->pm_lo, _mm512_xor_si512(ye2_l, ye2_h));

        gf256_madd_unred_soa_x4(y3s_l, y3s_h, xe3_l, xe3_h, b3);
        b3->p0_lo = _mm512_xor_si512(b3->p0_lo, ye3_l);
        b3->pm_lo = _mm512_xor_si512(b3->pm_lo, _mm512_xor_si512(ye3_l, ye3_h));
    }
}

typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    const gf128_t *eq_h_lo, *eq_h_hi;
    const gf256_t *eq_rem, *gam_A, *gam_B;
    __m512i        lut_lo_l[32][4], lut_hi_l[32][4];
    __m512i        lut_lo_h[32][4], lut_hi_h[32][4];
    int            rk;
    gf128_t       *X_lo_out, *X_hi_out, *Y_lo_out, *Y_hi_out;
    gf256_t        p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} qrom256_zc_stream_ctx_t;

static void qrom256_zc_stream_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qrom256_zc_stream_ctx_t *ctx = (qrom256_zc_stream_ctx_t *)vctx;
    int rk = ctx->rk, n_fold = 1 << rk, n_pairs = 32 >> rk;
    uint32_t h_per = N_HASHES / (uint32_t)nt, h_base = (uint32_t)tid * h_per;
    gf256_t acc_q0 = gf256_zero(), acc_q2 = gf256_zero(), acc_q3 = gf256_zero();

    __m512i x0_l[16], x0_h[16], x1_l[16], x1_h[16], y0_l[16], y0_h[16], y1_l[16], y1_h[16];

    for (int r = 0; r < N_ROUNDS; r++) {
        const uint8_t *Xr = ctx->X_bytes + (size_t)r * 64u * X_STRIDE + h_base;
        const uint8_t *Yr = ctx->Y_bytes + (size_t)r * 64u * X_STRIDE + h_base;
        gf256_t gA = ctx->gam_A[r], gB = ctx->gam_B[r];

        for (int p = 0; p < n_pairs; p++) {
            const uint8_t *xev = Xr + (size_t)(2 * p       * n_fold) * X_STRIDE;
            const uint8_t *xod = Xr + (size_t)((2 * p + 1) * n_fold) * X_STRIDE;
            const uint8_t *yev = Yr + (size_t)(2 * p       * n_fold) * X_STRIDE;
            const uint8_t *yod = Yr + (size_t)((2 * p + 1) * n_fold) * X_STRIDE;

            gf256_unred_acc_t a0, b0, a2, b2, a3, b3;
            gf256_acc_zero(&a0); gf256_acc_zero(&b0);
            gf256_acc_zero(&a2); gf256_acc_zero(&b2);
            gf256_acc_zero(&a3); gf256_acc_zero(&b3);

            for (uint32_t hl = 0; hl < h_per; hl += 64u) {
                fold_k_bytes_64_vpshufb(xev + hl, n_fold, ctx->lut_lo_l, ctx->lut_hi_l, x0_l);
                fold_k_bytes_64_vpshufb(xev + hl, n_fold, ctx->lut_lo_h, ctx->lut_hi_h, x0_h);
                fold_k_bytes_64_vpshufb(xod + hl, n_fold, ctx->lut_lo_l, ctx->lut_hi_l, x1_l);
                fold_k_bytes_64_vpshufb(xod + hl, n_fold, ctx->lut_lo_h, ctx->lut_hi_h, x1_h);
                fold_k_bytes_64_vpshufb(yev + hl, n_fold, ctx->lut_lo_l, ctx->lut_hi_l, y0_l);
                fold_k_bytes_64_vpshufb(yev + hl, n_fold, ctx->lut_lo_h, ctx->lut_hi_h, y0_h);
                fold_k_bytes_64_vpshufb(yod + hl, n_fold, ctx->lut_lo_l, ctx->lut_hi_l, y1_l);
                fold_k_bytes_64_vpshufb(yod + hl, n_fold, ctx->lut_lo_h, ctx->lut_hi_h, y1_h);

                const gf128_t *ehl = ctx->eq_h_lo + h_base + hl;
                const gf128_t *ehh = ctx->eq_h_hi + h_base + hl;

                for (int q = 0; q < 16; q++) {
                    if (rk == 5 && ctx->X_lo_out) {
                        size_t dst_idx = (size_t)r * (2u * N_HASHES) + 2u * (h_base + hl + 4u * (uint32_t)q);
                        __m512i idx_lo = _mm512_setr_epi64(0,1, 8,9,   2,3, 10,11);
                        __m512i idx_hi = _mm512_setr_epi64(4,5, 12,13, 6,7, 14,15);
                        _mm512_storeu_si512(&ctx->X_lo_out[dst_idx + 0], _mm512_permutex2var_epi64(x0_l[q], idx_lo, x1_l[q]));
                        _mm512_storeu_si512(&ctx->X_lo_out[dst_idx + 4], _mm512_permutex2var_epi64(x0_l[q], idx_hi, x1_l[q]));
                        _mm512_storeu_si512(&ctx->X_hi_out[dst_idx + 0], _mm512_permutex2var_epi64(x0_h[q], idx_lo, x1_h[q]));
                        _mm512_storeu_si512(&ctx->X_hi_out[dst_idx + 4], _mm512_permutex2var_epi64(x0_h[q], idx_hi, x1_h[q]));
                        _mm512_storeu_si512(&ctx->Y_lo_out[dst_idx + 0], _mm512_permutex2var_epi64(y0_l[q], idx_lo, y1_l[q]));
                        _mm512_storeu_si512(&ctx->Y_lo_out[dst_idx + 4], _mm512_permutex2var_epi64(y0_l[q], idx_hi, y1_l[q]));
                        _mm512_storeu_si512(&ctx->Y_hi_out[dst_idx + 0], _mm512_permutex2var_epi64(y0_h[q], idx_lo, y1_h[q]));
                        _mm512_storeu_si512(&ctx->Y_hi_out[dst_idx + 4], _mm512_permutex2var_epi64(y0_h[q], idx_hi, y1_h[q]));
                    }
                    qrom256_sbox_eval_soa_x4(x0_l[q], x0_h[q], x1_l[q], x1_h[q], y0_l[q], y0_h[q], y1_l[q], y1_h[q],
                                             _mm512_loadu_si512(&ehl[4 * q]), _mm512_loadu_si512(&ehh[4 * q]),
                                             &a0, &b0, &a2, &b2, &a3, &b3);
                }
            }
            gf256_t wA = (rk == 5) ? gA : gf256_mul(gA, ctx->eq_rem[p]);
            gf256_t wB = (rk == 5) ? gB : gf256_mul(gB, ctx->eq_rem[p]);
            acc_q0 = gf256_add(acc_q0, gf256_add(gf256_mul(wA, gf256_acc_finish(&a0)), gf256_mul(wB, gf256_acc_finish(&b0))));
            acc_q2 = gf256_add(acc_q2, gf256_add(gf256_mul(wA, gf256_acc_finish(&a2)), gf256_mul(wB, gf256_acc_finish(&b2))));
            acc_q3 = gf256_add(acc_q3, gf256_add(gf256_mul(wA, gf256_acc_finish(&a3)), gf256_mul(wB, gf256_acc_finish(&b3))));
        }
    }
    ctx->p_q0[tid] = acc_q0; ctx->p_q2[tid] = acc_q2; ctx->p_q3[tid] = acc_q3;
}

typedef struct {
    const gf128_t *X_lo_in, *X_hi_in, *Y_lo_in, *Y_hi_in;
    gf128_t       *X_lo_out, *X_hi_out, *Y_lo_out, *Y_hi_out;
    const gf128_t *eq_h_lo, *eq_h_hi;
    const gf256_t *gam_A, *gam_B;
    gf256_t        z_prev;
    uint32_t       n_out;
    gf256_t        p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} qrom256_zc_mat_soa_ctx_t;

static void qrom256_zc_mat_soa_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qrom256_zc_mat_soa_ctx_t *ctx = (qrom256_zc_mat_soa_ctx_t *)vctx;
    uint32_t pairs_tot = ctx->n_out >> 1, p_per = pairs_tot / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * p_per, p1 = (tid == nt - 1) ? pairs_tot : (p0 + p_per);
    __m512i vzl = gf128_bcast_x4(ctx->z_prev.lo), vzh = gf128_bcast_x4(ctx->z_prev.hi);
    gf256_t acc_q0 = gf256_zero(), acc_q2 = gf256_zero(), acc_q3 = gf256_zero();

    for (int r = 0; r < N_ROUNDS; r++) {
        size_t in_off = (size_t)r * (2u * ctx->n_out), out_off = (size_t)r * ctx->n_out;
        const gf128_t *xli = ctx->X_lo_in + in_off, *xhi = ctx->X_hi_in + in_off;
        const gf128_t *yli = ctx->Y_lo_in + in_off, *yhi = ctx->Y_hi_in + in_off;
        gf128_t *xlo = ctx->X_lo_out + out_off, *xho = ctx->X_hi_out + out_off;
        gf128_t *ylo = ctx->Y_lo_out + out_off, *yho = ctx->Y_hi_out + out_off;

        gf256_unred_acc_t a0, b0, a2, b2, a3, b3;
        gf256_acc_zero(&a0); gf256_acc_zero(&b0);
        gf256_acc_zero(&a2); gf256_acc_zero(&b2);
        gf256_acc_zero(&a3); gf256_acc_zero(&b3);

        uint32_t p = p0;
        for (; p + 4 <= p1; p += 4) {
            uint32_t oi = 2 * p;
            __m512i x_out_l[2], x_out_h[2], y_out_l[2], y_out_h[2];
            for (int hf = 0; hf < 2; hf++) {
                uint32_t o = oi + 4u * (uint32_t)hf, ii = 2u * o;
                __m512i xel, xol, xeh, xoh, yel, yol, yeh, yoh, dx_l, dx_h, dy_l, dy_h, mx_l, mx_h, my_l, my_h;
                deinterleave_x4(_mm512_loadu_si512(&xli[ii]), _mm512_loadu_si512(&xli[ii + 4]), &xel, &xol);
                deinterleave_x4(_mm512_loadu_si512(&xhi[ii]), _mm512_loadu_si512(&xhi[ii + 4]), &xeh, &xoh);
                deinterleave_x4(_mm512_loadu_si512(&yli[ii]), _mm512_loadu_si512(&yli[ii + 4]), &yel, &yol);
                deinterleave_x4(_mm512_loadu_si512(&yhi[ii]), _mm512_loadu_si512(&yhi[ii + 4]), &yeh, &yoh);
                dx_l = _mm512_xor_si512(xel, xol); dx_h = _mm512_xor_si512(xeh, xoh);
                dy_l = _mm512_xor_si512(yel, yol); dy_h = _mm512_xor_si512(yeh, yoh);
                gf256_mul_soa_x4(vzl, vzh, dx_l, dx_h, &mx_l, &mx_h);
                gf256_mul_soa_x4(vzl, vzh, dy_l, dy_h, &my_l, &my_h);
                x_out_l[hf] = _mm512_xor_si512(xel, mx_l); x_out_h[hf] = _mm512_xor_si512(xeh, mx_h);
                y_out_l[hf] = _mm512_xor_si512(yel, my_l); y_out_h[hf] = _mm512_xor_si512(yeh, my_h);
                _mm512_storeu_si512(&xlo[o], x_out_l[hf]); _mm512_storeu_si512(&xho[o], x_out_h[hf]);
                _mm512_storeu_si512(&ylo[o], y_out_l[hf]); _mm512_storeu_si512(&yho[o], y_out_h[hf]);
            }
            __m512i x0_l, x1_l, x0_h, x1_h, y0_l, y1_l, y0_h, y1_h;
            deinterleave_x4(x_out_l[0], x_out_l[1], &x0_l, &x1_l);
            deinterleave_x4(x_out_h[0], x_out_h[1], &x0_h, &x1_h);
            deinterleave_x4(y_out_l[0], y_out_l[1], &y0_l, &y1_l);
            deinterleave_x4(y_out_h[0], y_out_h[1], &y0_h, &y1_h);
            qrom256_sbox_eval_soa_x4(x0_l, x0_h, x1_l, x1_h, y0_l, y0_h, y1_l, y1_h,
                                     _mm512_loadu_si512(&ctx->eq_h_lo[p]), _mm512_loadu_si512(&ctx->eq_h_hi[p]),
                                     &a0, &b0, &a2, &b2, &a3, &b3);
        }
        acc_q0 = gf256_add(acc_q0, gf256_add(gf256_mul(ctx->gam_A[r], gf256_acc_finish(&a0)), gf256_mul(ctx->gam_B[r], gf256_acc_finish(&b0))));
        acc_q2 = gf256_add(acc_q2, gf256_add(gf256_mul(ctx->gam_A[r], gf256_acc_finish(&a2)), gf256_mul(ctx->gam_B[r], gf256_acc_finish(&b2))));
        acc_q3 = gf256_add(acc_q3, gf256_add(gf256_mul(ctx->gam_A[r], gf256_acc_finish(&a3)), gf256_mul(ctx->gam_B[r], gf256_acc_finish(&b3))));

        for (; p < p1; p++) {
            uint32_t j0 = 2 * p, j1 = 2 * p + 1;
            gf256_t x00 = { xli[2*j0], xhi[2*j0] }, x01 = { xli[2*j0+1], xhi[2*j0+1] };
            gf256_t x10 = { xli[2*j1], xhi[2*j1] }, x11 = { xli[2*j1+1], xhi[2*j1+1] };
            gf256_t y00 = { yli[2*j0], yhi[2*j0] }, y01 = { yli[2*j0+1], yhi[2*j0+1] };
            gf256_t y10 = { yli[2*j1], yhi[2*j1] }, y11 = { yli[2*j1+1], yhi[2*j1+1] };
            gf256_t xe = gf256_add(x00, gf256_mul(ctx->z_prev, gf256_add(x00, x01)));
            gf256_t xo = gf256_add(x10, gf256_mul(ctx->z_prev, gf256_add(x10, x11)));
            gf256_t ye = gf256_add(y00, gf256_mul(ctx->z_prev, gf256_add(y00, y01)));
            gf256_t yo = gf256_add(y10, gf256_mul(ctx->z_prev, gf256_add(y10, y11)));
            xlo[j0] = xe.lo; xho[j0] = xe.hi; xlo[j1] = xo.lo; xho[j1] = xo.hi;
            ylo[j0] = ye.lo; yho[j0] = ye.hi; ylo[j1] = yo.lo; yho[j1] = yo.hi;
            gf256_t eh = { ctx->eq_h_lo[p], ctx->eq_h_hi[p] };
            gf256_t wA = gf256_mul(ctx->gam_A[r], eh), wB = gf256_mul(ctx->gam_B[r], eh);
            gf256_t dx = gf256_add(xe, xo), dy = gf256_add(ye, yo);
            gf256_t x2 = gf256_add(xe, gf256_mul_base(dx, g_w2_ext)), y2 = gf256_add(ye, gf256_mul_base(dy, g_w2_ext));
            gf256_t x3 = gf256_add(x2, dx), y3 = gf256_add(y2, dy);
            acc_q0 = gf256_add(acc_q0, gf256_add(gf256_mul(wA, gf256_add(gf256_mul(gf256_sq(xe), ye), xe)), gf256_mul(wB, gf256_add(gf256_mul(xe, gf256_sq(ye)), ye))));
            acc_q2 = gf256_add(acc_q2, gf256_add(gf256_mul(wA, gf256_add(gf256_mul(gf256_sq(x2), y2), x2)), gf256_mul(wB, gf256_add(gf256_mul(x2, gf256_sq(y2)), y2))));
            acc_q3 = gf256_add(acc_q3, gf256_add(gf256_mul(wA, gf256_add(gf256_mul(gf256_sq(x3), y3), x3)), gf256_mul(wB, gf256_add(gf256_mul(x3, gf256_sq(y3)), y3))));
        }
    }
    ctx->p_q0[tid] = acc_q0; ctx->p_q2[tid] = acc_q2; ctx->p_q3[tid] = acc_q3;
}

#endif /* QG_QROM256_PROVER_H */
