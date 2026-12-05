#ifndef QG_STARK_ENGINE_H
#define QG_STARK_ENGINE_H

/* ============================================================================
 * UNIFIED 16-CORE PURE-GRØSTL-P512 STARK PROVER & 1-CORE STANDALONE VERIFIER
 *   - Supports Rate 1/4 (N_HASHES=16384, LOG_RATE=2) & Rate 1/8 (-DQG_RATE8)
 *   - 32-byte (256-bit) Grøstl-P512 Merkle commitments throughout
 *   - Polynomial-basis `leaf0` (enables 0-row recursive linear FRI folding!)
 *   - 14-round Zero-Overflow 64-bit Stake/PoW Ripple-Carry Zerocheck
 *   - 16-sublane Multilinear-Batched (r_wire[0..15]) Stage 3B Wiring Sumcheck
 *   - 8-sublane Ring-Switching + Optional Q_512 Dual-Permutation Support
 * ============================================================================ */

#include "qg_wiring_and_adder.h"

#define N_HH      (N_HASHES >> 7)
#define LOG_HH    (LOG_HASHES - 7)
#define N_F9      (N_RS >> 9)     /* 128 elements for N_RS = 65,536 */
#define ADDER_VARS 14             /* 256 slots x 64 bits = 16,384 = 2^14 */

/* Compact Algebraic Header (~12.4 KB, ZERO Merkle caps, ZERO query paths!) */
typedef struct {
    uint8_t  fs_pub_digest[32]; /* Domain-separated sponge digest of public statement */
    uint8_t  commit_root[32];
    gf128_t  zc_q0[LOG_ZC], zc_q2[LOG_ZC], zc_q3[LOG_ZC];
    gf128_t  X_claim[N_ROUNDS], Y_claim[N_ROUNDS];
    /* 14-Round Zero-Overflow 64-bit Stake/PoW Ripple-Carry Zerocheck */
    gf128_t  add_q0[ADDER_VARS], add_q2[ADDER_VARS], add_q3[ADDER_VARS];
    gf128_t  add_claims[5]; /* S, A, C, C_next, A_prev */
    /* Stage 3B 16-Stream Multilinear Wiring Sumcheck */
    gf128_t  ww_s0[LOG_HASHES], ww_s1[LOG_HASHES], ww_s2[LOG_HASHES];
    gf128_t  M_sub_claim[8], O_sub_claim[8];
    /* Ring-Switching (A: internal states, B: 16 sublanes, C: 5 adder bit claims) */
    gf128_t  s_partial_A[128], s_partial_B[128], s_partial_C[128];
    /* Outer 3-Poly Sumcheck + Fresh-lambda Coupled FRI */
    gf128_t  wsc_s0[LOG_OUTER], wsc_s1[LOG_OUTER], wsc_s2[LOG_OUTER];
    gf128_t  t_claim[N_POLYS];
    gf128_t  fsc_s0[LOG_K], fsc_s1[LOG_K], fsc_s2[LOG_K];
    uint8_t  fri_roots[FRI_COMMIT_ROUNDS][32];
    gf128_t  F9[N_F9];
    int      pow_bits;
    uint64_t pow_nonce;
    int      n_queries;
} qg_alg_hdr_t;

/* Polynomial-basis `leaf0`: 6 chunks x 2 points x 8 gf128_t (even_r[0..3], odd_r[0..3]) = 1,536 B */
typedef struct {
    uint32_t leaf_idx0;
    gf128_t  leaf0_poly[N_CHUNKS][2][8]; /* [0..3]=r_off {0,2,4,6}, [4..7]=r_off {1,3,5,7} */
    uint8_t  path0[LOG_RS - 1][32];
    gf128_t  fri_leaf[FRI_COMMIT_ROUNDS][4];
    uint8_t  fri_path[FRI_COMMIT_ROUNDS][LOG_RS - 3][32];
} qg_query_t;

typedef struct {
    qg_alg_hdr_t hdr;
    qg_query_t   queries[MAX_QUERIES];
} qg_stark_proof_t;

/* ==================== STAGE 1: 16-CORE P512 / Q512 WITNESS WORKER ==================== */
typedef struct {
    const uint8_t *inputs;
    int            has_q512;
    int            B_q_start;
    uint8_t       *X_bytes;
    uint8_t       *Y_bytes;
    uint8_t       *polys[N_POLYS];
} qg_wit_ctx_t;

static void qg_stage1_wit_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qg_wit_ctx_t *ctx = (qg_wit_ctx_t *)vctx;
    uint32_t blks_per = N_HH / (uint32_t)nt;
    uint32_t b0 = (uint32_t)tid * blks_per, b1 = b0 + blks_per;

    const __m512i id_mat    = _mm512_set1_epi64((long long)GFNI_ID_MAT);
    const __m512i aes_mat   = _mm512_set1_epi64((long long)GFNI_AES_MAT);
    const __m512i sh_p      = _mm512_load_si512(GROSTL_SHIFT_P_MASK);
    const __m512i sh_q      = _mm512_load_si512(GROSTL_SHIFT_Q_MASK);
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

    uint8_t st_m[64 * 128] __attribute__((aligned(64)));
    uint8_t st_o[64 * 128] __attribute__((aligned(64)));
    uint8_t st_x[N_ROUNDS][64 * 128] __attribute__((aligned(64)));
    uint8_t st_y[N_ROUNDS][64 * 128] __attribute__((aligned(64)));

    for (uint32_t h_hi = b0; h_hi < b1; h_hi++) {
        uint32_t h_base = h_hi << 7;
        int is_q = (ctx->has_q512 && (int)h_hi >= ctx->B_q_start && (int)h_hi < (int)(N_HH - 2));
        __m512i sh_mask = is_q ? sh_q : sh_p;

        for (int g = 0; g < 8; g++) {
            __m512i m0[16], st[16], xr[16], yr[16];
            for (int i = 0; i < 16; i++) {
                m0[i] = _mm512_loadu_si512(ctx->inputs + (size_t)(h_base + g * 16 + i) * 64u);
                st[i] = m0[i];
            }
            transpose_16x64_u8_store(m0, st_m, g);
            for (int r = 0; r < N_ROUNDS; r++) {
                __m512i rc = is_q ? _mm512_xor_si512(base_rc_q, _mm512_set1_epi64((long long)r << 56))
                                  : _mm512_xor_si512(base_rc_p, _mm512_set1_epi64((long long)r));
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
                        size_t idx = (size_t)(v_base + (uint32_t)b) * 2u;
                        dst64[idx + 0] = (uint64_t)_mm512_movepi8_mask(vlo);
                        dst64[idx + 1] = (uint64_t)_mm512_movepi8_mask(vhi);
                        vlo = _mm512_add_epi8(vlo, vlo);
                        vhi = _mm512_add_epi8(vhi, vhi);
                    }
                }
            }
        }
    }
}

/* ==================== STAGE 2: POLYNOMIAL-BASIS LEAF0 + GRØSTL-P512 MERKLE ==================== */
/* Exact 47-perm Grøstl-P512 2-to-1 tree on leaf0_poly[6][2][8] -> 32 B digest!
 * Order of 24 base 64B blocks: for c = 0..5:
 *   blk0 = leaf0_poly[c][0][0..3], blk1 = leaf0_poly[c][0][4..7],
 *   blk2 = leaf0_poly[c][1][0..3], blk3 = leaf0_poly[c][1][4..7].
 * Notice FIFO queue merges (blk0, blk1) -> p0, (blk2, blk3) -> p1, then (p0, p1) -> chunk_root[c],
 * and then merges chunk_root[0..5] via (0,1)->a, (2,3)->b, (4,5)->d, (a,b)->e, (d,e)->root?
 * WAIT: Check exact 6-item FIFO order:
 *   Start: [cr0, cr1, cr2, cr3, cr4, cr5] (head=0, tail=6)
 *   1. (cr0, cr1) -> q6 (head=2, tail=7)
 *   2. (cr2, cr3) -> q7 (head=4, tail=8)
 *   3. (cr4, cr5) -> q8 (head=6, tail=9)
 *   4. (q6,  q7)  -> q9 (head=8, tail=10)
 *   5. (q8,  q9)  -> q10 (head=10, tail=11) == ROOT! */
static void qg_hash_leaf0_poly_scalar(const gf128_t leaf0_poly[N_CHUNKS][2][8], uint8_t out32[32]) {
    uint8_t q[48][32];
    int tail = 0;
    for (int c = 0; c < N_CHUNKS; c++) {
        qg_p512_mmo_32((const uint8_t *)&leaf0_poly[c][0][0], q[tail++]);
        qg_p512_mmo_32((const uint8_t *)&leaf0_poly[c][0][4], q[tail++]);
        qg_p512_mmo_32((const uint8_t *)&leaf0_poly[c][1][0], q[tail++]);
        qg_p512_mmo_32((const uint8_t *)&leaf0_poly[c][1][4], q[tail++]);
    }
    int head = 0;
    while (tail - head > 1) {
        qg_parent_32(q[head], q[head + 1], q[tail]);
        head += 2; tail++;
    }
    memcpy(out32, q[head], 32);
}

static inline gf128_t qg_combine_leaf0_poly_pt(
    const gf128_t leaf0_poly[N_CHUNKS][2][8], int pt_parity,
    gf128_t lam1, gf128_t lam2, const gf128_t eq_row[16]
) {
    static const int r_from_slot[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };
    gf128_t lams[3] = { gf128_one(), lam1, lam2 }, acc = gf128_zero();
    for (int c = 0; c < N_CHUNKS; c++) {
        gf128_t lm = lams[c >> 1];
        int r_base = (c & 1) * 8;
        for (int s = 0; s < 8; s++) {
            gf128_t w = gf128_mul(lm, eq_row[r_base + r_from_slot[s]]);
            acc = gf128_add(acc, gf128_mul(w, leaf0_poly[c][pt_parity][s]));
        }
    }
    return acc;
}

static inline int qg_verify_merkle_32(
    const uint8_t leaf[32], uint32_t idx, const uint8_t path[][32], int depth, const uint8_t root[32]
) {
    uint8_t cur[32]; memcpy(cur, leaf, 32);
    for (int d = 0; d < depth; d++) {
        if ((idx >> d) & 1u) qg_parent_32(path[d], cur, cur);
        else                 qg_parent_32(cur, path[d], cur);
    }
    return memcmp(cur, root, 32) == 0;
}

/* Shared Top-2 / Top-1 GFNI Coset Init for N_RS = 65,536 across 16 threads (4,096 pts/thread)! */
static inline void qg_ntt_coset_top_init(
    int tid, const __m512i *plo, const __m512i *phi, __m512i *buf_lo, __m512i *buf_hi
) {
#if LOG_RATE == 2
    /* N_K = 16,384 (4 blocks of 4,096) -> N_RS = 65,536 (16 blocks of 4,096) */
    const uint16_t c13 = g_what_flat[13][(uint32_t)tid >> 2] ^ (uint16_t)(((uint32_t)tid >> 1) & 1u);
    const uint16_t c12 = g_what_flat[12][(uint32_t)tid >> 1] ^ (uint16_t)((uint32_t)tid & 1u);
    const gfni_tw_t t13 = make_gfni_tw(c13), t12 = make_gfni_tw(c12);
    const __m512i v13_0 = _mm512_set1_epi8((char)t13.w0),  v13_c = _mm512_set1_epi8((char)t13.w1c);
    const __m512i v13_1 = _mm512_set1_epi8((char)t13.w1),  v13_s = _mm512_set1_epi8((char)t13.wsum);
    const __m512i v12_0 = _mm512_set1_epi8((char)t12.w0),  v12_c = _mm512_set1_epi8((char)t12.w1c);
    const __m512i v12_1 = _mm512_set1_epi8((char)t12.w1),  v12_s = _mm512_set1_epi8((char)t12.wsum);
    for (uint32_t j = 0; j < Q_COSET_PTS; j++) {
        __m512i a0l = plo[j],        a0h = phi[j];
        __m512i a1l = plo[j + 4096], a1h = phi[j + 4096];
        if (c13 != 0) {
            gfni_madd_64x(&a0l, &a0h, plo[j +  8192], phi[j +  8192], v13_0, v13_c, v13_1, v13_s);
            gfni_madd_64x(&a1l, &a1h, plo[j + 12288], phi[j + 12288], v13_0, v13_c, v13_1, v13_s);
        }
        if (c12 != 0) gfni_madd_64x(&a0l, &a0h, a1l, a1h, v12_0, v12_c, v12_1, v12_s);
        buf_lo[j] = a0l; buf_hi[j] = a0h;
    }
#else
    /* LOG_RATE == 3 (Rate 1/8!): N_K = 8,192 (2 blocks of 4,096) -> N_RS = 65,536 (16 blocks of 4,096)!
     * Level i = 13 has upper half 0 (so u = f[j], v = u ^ 0 = f[j] regardless of b13!),
     * and Level i = 12 uses g_what_flat[12][tid >> 1] ^ (tid & 1)! */
    const uint16_t c12 = g_what_flat[12][(uint32_t)tid >> 1] ^ (uint16_t)((uint32_t)tid & 1u);
    const gfni_tw_t t12 = make_gfni_tw(c12);
    const __m512i v12_0 = _mm512_set1_epi8((char)t12.w0), v12_c = _mm512_set1_epi8((char)t12.w1c);
    const __m512i v12_1 = _mm512_set1_epi8((char)t12.w1), v12_s = _mm512_set1_epi8((char)t12.wsum);
    for (uint32_t j = 0; j < Q_COSET_PTS; j++) {
        __m512i al = plo[j], ah = phi[j];
        if (c12 != 0) gfni_madd_64x(&al, &ah, plo[j + 4096], phi[j + 4096], v12_0, v12_c, v12_1, v12_s);
        buf_lo[j] = al; buf_hi[j] = ah;
    }
#endif
}

typedef struct {
    const __m512i *polys_lo[N_CHUNKS];
    const __m512i *polys_hi[N_CHUNKS];
    uint8_t      (*tree0)[32];
} qg_commit_ctx_t;

static void qg_commit_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt;
    qg_commit_ctx_t *ctx = (qg_commit_ctx_t *)vctx;
    const uint32_t x_base = (uint32_t)tid << 12, leaf_base = x_base >> 1;
    __m512i *buf_lo = scr->buf_lo, *buf_hi = scr->buf_hi;
    uint8_t chunk_roots[Q_COSET_LEAVES][N_CHUNKS][32] __attribute__((aligned(64)));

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
            /* Transform (slo, shi) -> polynomial-basis gf128_t via g_beta_vpshufb + 4-way GFNI Grøstl-P512! */
            uint32_t l_base = sb >> 1;
            uint8_t pair_dig[4][2][32] __attribute__((aligned(64)));
            uint8_t p01_4[4][64] __attribute__((aligned(64))), p23_4[4][64] __attribute__((aligned(64)));
            for (uint32_t l = 0; l < 128; l += 4) {
                for (int k = 0; k < 4; k++) {
                    uint32_t pt = 2 * (l + (uint32_t)k);
                    __m512i raw4[4] = {
                        _mm512_unpacklo_epi8(slo[pt + 0], shi[pt + 0]),
                        _mm512_unpackhi_epi8(slo[pt + 0], shi[pt + 0]),
                        _mm512_unpacklo_epi8(slo[pt + 1], shi[pt + 1]),
                        _mm512_unpackhi_epi8(slo[pt + 1], shi[pt + 1])
                    };
                    __m512i poly4[4], o0, o1, o2, o3;
                    apply_vpshufb_16x_zmm4(raw4, g_beta_vpshufb_lo, g_beta_vpshufb_hi, poly4);
                    qg_grostl_p512_mmo_4x(poly4[0], poly4[1], poly4[2], poly4[3], &o0, &o1, &o2, &o3);
                    _mm256_store_si256((__m256i *)(p01_4[k] +  0), _mm512_castsi512_si256(o0));
                    _mm256_store_si256((__m256i *)(p01_4[k] + 32), _mm512_castsi512_si256(o1));
                    _mm256_store_si256((__m256i *)(p23_4[k] +  0), _mm512_castsi512_si256(o2));
                    _mm256_store_si256((__m256i *)(p23_4[k] + 32), _mm512_castsi512_si256(o3));
                }
                __m512i a0, a1, a2, a3, b0, b1, b2, b3;
                qg_grostl_p512_mmo_4x(_mm512_load_si512(p01_4[0]), _mm512_load_si512(p01_4[1]),
                                      _mm512_load_si512(p01_4[2]), _mm512_load_si512(p01_4[3]), &a0, &a1, &a2, &a3);
                qg_grostl_p512_mmo_4x(_mm512_load_si512(p23_4[0]), _mm512_load_si512(p23_4[1]),
                                      _mm512_load_si512(p23_4[2]), _mm512_load_si512(p23_4[3]), &b0, &b1, &b2, &b3);
                _mm256_store_si256((__m256i *)pair_dig[0][0], _mm512_castsi512_si256(a0));
                _mm256_store_si256((__m256i *)pair_dig[1][0], _mm512_castsi512_si256(a1));
                _mm256_store_si256((__m256i *)pair_dig[2][0], _mm512_castsi512_si256(a2));
                _mm256_store_si256((__m256i *)pair_dig[3][0], _mm512_castsi512_si256(a3));
                _mm256_store_si256((__m256i *)pair_dig[0][1], _mm512_castsi512_si256(b0));
                _mm256_store_si256((__m256i *)pair_dig[1][1], _mm512_castsi512_si256(b1));
                _mm256_store_si256((__m256i *)pair_dig[2][1], _mm512_castsi512_si256(b2));
                _mm256_store_si256((__m256i *)pair_dig[3][1], _mm512_castsi512_si256(b3));
                __m512i pm0 = _mm512_load_si512(pair_dig[0]), pm1 = _mm512_load_si512(pair_dig[1]);
                __m512i pm2 = _mm512_load_si512(pair_dig[2]), pm3 = _mm512_load_si512(pair_dig[3]);
                __m512i r0, r1, r2, r3;
                qg_grostl_p512_mmo_4x(pm0, pm1, pm2, pm3, &r0, &r1, &r2, &r3);
                _mm256_store_si256((__m256i *)chunk_roots[l_base + l + 0][c], _mm512_castsi512_si256(r0));
                _mm256_store_si256((__m256i *)chunk_roots[l_base + l + 1][c], _mm512_castsi512_si256(r1));
                _mm256_store_si256((__m256i *)chunk_roots[l_base + l + 2][c], _mm512_castsi512_si256(r2));
                _mm256_store_si256((__m256i *)chunk_roots[l_base + l + 3][c], _mm512_castsi512_si256(r3));
            }
        }
    }
    /* Exact FIFO merge of chunk_roots[0..5] -> leaf_dst[0 .. Q_COSET_LEAVES-1] using 4-way GFNI! */
    uint8_t (*leaf_dst)[32] = ctx->tree0 + N_LEAVES0 + leaf_base;
    for (uint32_t l = 0; l < Q_COSET_LEAVES; l += 4) {
        uint8_t q6[4][32], q7[4][32], q8[4][32], q9[4][32];
        for (int g = 0; g < 3; g++) {
            __m512i m0 = _mm512_loadu_si512(chunk_roots[l + 0][2 * g]);
            __m512i m1 = _mm512_loadu_si512(chunk_roots[l + 1][2 * g]);
            __m512i m2 = _mm512_loadu_si512(chunk_roots[l + 2][2 * g]);
            __m512i m3 = _mm512_loadu_si512(chunk_roots[l + 3][2 * g]);
            __m512i o0, o1, o2, o3;
            qg_grostl_p512_mmo_4x(m0, m1, m2, m3, &o0, &o1, &o2, &o3);
            uint8_t (*dst)[32] = (g == 0) ? q6 : (g == 1) ? q7 : q8;
            _mm256_storeu_si256((__m256i *)dst[0], _mm512_castsi512_si256(o0));
            _mm256_storeu_si256((__m256i *)dst[1], _mm512_castsi512_si256(o1));
            _mm256_storeu_si256((__m256i *)dst[2], _mm512_castsi512_si256(o2));
            _mm256_storeu_si256((__m256i *)dst[3], _mm512_castsi512_si256(o3));
        }
        /* q9 = parent(q6, q7) */
        {
            uint8_t in4[4][64] __attribute__((aligned(64)));
            for (int k = 0; k < 4; k++) { memcpy(in4[k], q6[k], 32); memcpy(in4[k] + 32, q7[k], 32); }
            __m512i o0, o1, o2, o3;
            qg_grostl_p512_mmo_4x(_mm512_load_si512(in4[0]), _mm512_load_si512(in4[1]),
                                  _mm512_load_si512(in4[2]), _mm512_load_si512(in4[3]), &o0, &o1, &o2, &o3);
            _mm256_storeu_si256((__m256i *)q9[0], _mm512_castsi512_si256(o0));
            _mm256_storeu_si256((__m256i *)q9[1], _mm512_castsi512_si256(o1));
            _mm256_storeu_si256((__m256i *)q9[2], _mm512_castsi512_si256(o2));
            _mm256_storeu_si256((__m256i *)q9[3], _mm512_castsi512_si256(o3));
        }
        /* root = parent(q8, q9) */
        {
            uint8_t in4[4][64] __attribute__((aligned(64)));
            for (int k = 0; k < 4; k++) { memcpy(in4[k], q8[k], 32); memcpy(in4[k] + 32, q9[k], 32); }
            __m512i o0, o1, o2, o3;
            qg_grostl_p512_mmo_4x(_mm512_load_si512(in4[0]), _mm512_load_si512(in4[1]),
                                  _mm512_load_si512(in4[2]), _mm512_load_si512(in4[3]), &o0, &o1, &o2, &o3);
            _mm256_storeu_si256((__m256i *)leaf_dst[l + 0], _mm512_castsi512_si256(o0));
            _mm256_storeu_si256((__m256i *)leaf_dst[l + 1], _mm512_castsi512_si256(o1));
            _mm256_storeu_si256((__m256i *)leaf_dst[l + 2], _mm512_castsi512_si256(o2));
            _mm256_storeu_si256((__m256i *)leaf_dst[l + 3], _mm512_castsi512_si256(o3));
        }
    }
    /* Subtree build within thread's 2,048-leaf slice */
    uint32_t lvl_off = N_LEAVES0 >> 1, base_i = leaf_base >> 1, cnt = Q_COSET_LEAVES >> 1;
    while (cnt >= 1) {
        if (cnt >= 4) for (uint32_t i = 0; i < cnt; i += 4) qg_parents_4x(ctx->tree0 + 2 * (lvl_off + base_i + i), ctx->tree0 + lvl_off + base_i + i);
        else          for (uint32_t i = 0; i < cnt; i++)     qg_parent_32(ctx->tree0[2 * (lvl_off + base_i + i)], ctx->tree0[2 * (lvl_off + base_i + i) + 1], ctx->tree0[lvl_off + base_i + i]);
        lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
    }
}

typedef struct { const gf128_t *F_layer; uint8_t (*tree)[32]; uint32_t n_leaves; } qg_fri_mc_ctx_t;
static void qg_fri_mc_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qg_fri_mc_ctx_t *ctx = (qg_fri_mc_ctx_t *)vctx;
    uint32_t per = ctx->n_leaves / (uint32_t)nt, l0 = (uint32_t)tid * per;
    uint8_t (*leaves)[32] = ctx->tree + ctx->n_leaves;
    for (uint32_t L = l0; L < l0 + per; L += 4) {
        __m512i m0 = _mm512_loadu_si512((const void *)(ctx->F_layer + 4 * (L + 0)));
        __m512i m1 = _mm512_loadu_si512((const void *)(ctx->F_layer + 4 * (L + 1)));
        __m512i m2 = _mm512_loadu_si512((const void *)(ctx->F_layer + 4 * (L + 2)));
        __m512i m3 = _mm512_loadu_si512((const void *)(ctx->F_layer + 4 * (L + 3)));
        __m512i o0, o1, o2, o3;
        qg_grostl_p512_mmo_4x(m0, m1, m2, m3, &o0, &o1, &o2, &o3);
        _mm256_storeu_si256((__m256i *)leaves[L + 0], _mm512_castsi512_si256(o0));
        _mm256_storeu_si256((__m256i *)leaves[L + 1], _mm512_castsi512_si256(o1));
        _mm256_storeu_si256((__m256i *)leaves[L + 2], _mm512_castsi512_si256(o2));
        _mm256_storeu_si256((__m256i *)leaves[L + 3], _mm512_castsi512_si256(o3));
    }
    uint32_t lvl_off = ctx->n_leaves >> 1, base_i = l0 >> 1, cnt = per >> 1;
    while (cnt >= 1) {
        if (cnt >= 4) for (uint32_t i = 0; i < cnt; i += 4) qg_parents_4x(ctx->tree + 2 * (lvl_off + base_i + i), ctx->tree + lvl_off + base_i + i);
        else          for (uint32_t i = 0; i < cnt; i++)     qg_parent_32(ctx->tree[2 * (lvl_off + base_i + i)], ctx->tree[2 * (lvl_off + base_i + i) + 1], ctx->tree[lvl_off + base_i + i]);
        lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
    }
}

static void qg_fri_merkle_commit(ccd_pool_t *pool, const gf128_t *F_layer, uint32_t n_elems, uint8_t (*tree)[32]) {
    uint32_t n_leaves = n_elems >> 2;
    if (n_leaves >= (uint32_t)(pool->n_threads * 4)) {
        qg_fri_mc_ctx_t mc = { F_layer, tree, n_leaves };
        pool_run(pool, qg_fri_mc_worker, &mc);
        for (uint32_t lvl = (uint32_t)(pool->n_threads >> 1); lvl >= 1; lvl >>= 1)
            for (uint32_t i = 0; i < lvl; i++) qg_parent_32(tree[2 * (lvl + i)], tree[2 * (lvl + i) + 1], tree[lvl + i]);
        return;
    }
    uint8_t (*leaves)[32] = tree + n_leaves;
    for (uint32_t L = 0; L < n_leaves; L++) qg_p512_mmo_32((const uint8_t *)(F_layer + 4 * L), leaves[L]);
    for (uint32_t lvl = n_leaves >> 1; lvl >= 1; lvl >>= 1) {
        if (lvl >= 4) for (uint32_t i = 0; i < lvl; i += 4) qg_parents_4x(tree + 2 * (lvl + i), tree + lvl + i);
        else          for (uint32_t i = 0; i < lvl; i++)     qg_parent_32(tree[2 * (lvl + i)], tree[2 * (lvl + i) + 1], tree[lvl + i]);
    }
}

/* ==================== STAGE 3 HELPERS: PSI EQ BUILDER + ADDER ZEROCHECK + 16-SUBLANE SC ==================== */
typedef struct {
    const gf128_t *lvl0;
    __m512i       *eq_hash_psi;
} qg_psi_eq_ctx_t;

static void qg_psi_eq_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qg_psi_eq_ctx_t *ctx = (qg_psi_eq_ctx_t *)vctx;
    uint32_t h_per = N_HASHES / (uint32_t)nt;
    uint32_t h0 = (uint32_t)tid * h_per;
    for (uint32_t off = 0; off < h_per; off += 64u) {
        const gf128_t *s = ctx->lvl0 + h0 + off;
        __m512i *ep = ctx->eq_hash_psi + ((h0 + off) >> 2);
        __m512i in0[4], in1[4], in2[4], in3[4], a[4], b[4], c[4], d[4];
        for (int g = 0; g < 4; g++) {
            in0[g] = _mm512_load_si512(&s[ 0 + 4 * g]); in1[g] = _mm512_load_si512(&s[16 + 4 * g]);
            in2[g] = _mm512_load_si512(&s[32 + 4 * g]); in3[g] = _mm512_load_si512(&s[48 + 4 * g]);
        }
        apply_vpshufb_16x_zmm4(in0, g_psi_vpshufb_lo, g_psi_vpshufb_hi, a);
        apply_vpshufb_16x_zmm4(in1, g_psi_vpshufb_lo, g_psi_vpshufb_hi, b);
        apply_vpshufb_16x_zmm4(in2, g_psi_vpshufb_lo, g_psi_vpshufb_hi, c);
        apply_vpshufb_16x_zmm4(in3, g_psi_vpshufb_lo, g_psi_vpshufb_hi, d);
        for (int g = 0; g < 4; g++) {
            __m512i ab01 = _mm512_shuffle_i32x4(a[g], b[g], 0x44), ab23 = _mm512_shuffle_i32x4(a[g], b[g], 0xEE);
            __m512i cd01 = _mm512_shuffle_i32x4(c[g], d[g], 0x44), cd23 = _mm512_shuffle_i32x4(c[g], d[g], 0xEE);
            ep[4 * g + 0] = _mm512_shuffle_i32x4(ab01, cd01, 0x88);
            ep[4 * g + 1] = _mm512_shuffle_i32x4(ab01, cd01, 0xDD);
            ep[4 * g + 2] = _mm512_shuffle_i32x4(ab23, cd23, 0x88);
            ep[4 * g + 3] = _mm512_shuffle_i32x4(ab23, cd23, 0xDD);
        }
    }
}

/* 14-Round Gruen Degree-2/3 Zerocheck for Zero-Overflow 64-Bit Stake & PoW Ripple-Carry Adder!
 * Evaluates exact bits from committed `polys[0]` (blocks `N_HH - 2` and `N_HH - 1`) so witness mutations
 * in `polys[0]` are reflected 100% faithfully! */
static inline int qg_poly0_get_bit(const uint8_t *poly0, uint32_t h, int cell, int bit) {
    uint32_t hh = h >> 7, h_lo = h & 127u;
    uint32_t v = (hh << 11) | (0u << 9) | ((uint32_t)cell << 3) | (uint32_t)bit;
    return (poly0[(size_t)v * 16u + (h_lo >> 3)] >> (h_lo & 7u)) & 1;
}

static void qg_run_adder_zerocheck(
    const uint8_t *poly0, qg_fs_t *fs,
    gf128_t add_q0[ADDER_VARS], gf128_t add_q2[ADDER_VARS], gf128_t add_q3[ADDER_VARS],
    gf128_t add_claims[5], gf128_t z_add_out[ADDER_VARS]
) {
    gf128_t r_add[ADDER_VARS];
    for (int k = 0; k < ADDER_VARS; k++) r_add[k] = qg_fs_squeeze_gf128(fs, 120u + (uint32_t)k);
    gf128_t gam = qg_fs_squeeze_gf128(fs, 140), gam2 = gf128_sq(gam);

    /* Unpack 16,384 bit-tuples (S, A, C, Cn, Ap, I0) directly from committed poly0[QG_HASH_LIMIT..N_HASHES-1] */
    static gf128_t S_arr[16384], A_arr[16384], C_arr[16384], Cn_arr[16384], Ap_arr[16384], I0_arr[16384];
    for (uint32_t v = 0; v < 256; v++) {
        uint32_t h = QG_HASH_LIMIT + v;
        int cbits[64];
        for (int i = 0; i < 64; i++) cbits[i] = qg_poly0_get_bit(poly0, h, 16 + (i >> 3), i & 7);
        for (int i = 0; i < 64; i++) {
            uint32_t u = (v << 6) | (uint32_t)i;
            int sb = qg_poly0_get_bit(poly0, h,  0 + (i >> 3), i & 7);
            int ab = qg_poly0_get_bit(poly0, h,  8 + (i >> 3), i & 7);
            int ap = qg_poly0_get_bit(poly0, h, 24 + (i >> 3), i & 7);
            int cb = cbits[i];
            int cn = (i < 63) ? cbits[i + 1] : 0; /* bit 63 carry_out FORCED TO 0 -> ZERO OVERFLOW! */
            S_arr[u]  = sb ? gf128_one() : gf128_zero();
            A_arr[u]  = ab ? gf128_one() : gf128_zero();
            C_arr[u]  = cb ? gf128_one() : gf128_zero();
            Cn_arr[u] = cn ? gf128_one() : gf128_zero();
            Ap_arr[u] = ap ? gf128_one() : gf128_zero();
            I0_arr[u] = (i == 0) ? gf128_one() : gf128_zero();
        }
    }

    gf128_t eq_suf[16384];
    uint32_t cur = 16384;
    for (int k = 0; k < ADDER_VARS; k++) {
        uint32_t half = cur >> 1;
        gf128_build_eq_table_lsb(r_add + k + 1, ADDER_VARS - 1 - k, eq_suf);
        gf128_t q0 = gf128_zero(), q2 = gf128_zero(), q3 = gf128_zero();
        for (uint32_t p = 0; p < half; p++) {
            gf128_t eh = eq_suf[p];
            gf128_t s0 = S_arr[2*p], s1 = S_arr[2*p+1], ds = gf128_add(s0, s1);
            gf128_t a0 = A_arr[2*p], a1 = A_arr[2*p+1], da = gf128_add(a0, a1);
            gf128_t c0 = C_arr[2*p], c1 = C_arr[2*p+1], dc = gf128_add(c0, c1);
            gf128_t n0 = Cn_arr[2*p], n1 = Cn_arr[2*p+1], dn = gf128_add(n0, n1);
            gf128_t p0 = Ap_arr[2*p], p1 = Ap_arr[2*p+1], dp = gf128_add(p0, p1);
            gf128_t i0 = I0_arr[2*p], i1 = I0_arr[2*p+1], di = gf128_add(i0, i1);

            gf128_t nodes_w[3] = { gf128_zero(), g_w2_ext, g_w3_ext };
            gf128_t *qs[3] = { &q0, &q2, &q3 };
            for (int t = 0; t < 3; t++) {
                gf128_t w = nodes_w[t];
                gf128_t sv = gf128_add(s0, gf128_mul(w, ds));
                gf128_t av = gf128_add(a0, gf128_mul(w, da));
                gf128_t cv = gf128_add(c0, gf128_mul(w, dc));
                gf128_t nv = gf128_add(n0, gf128_mul(w, dn));
                gf128_t pv = gf128_add(p0, gf128_mul(w, dp));
                gf128_t iv = gf128_add(i0, gf128_mul(w, di));
                gf128_t e1 = gf128_add(gf128_add(av, pv), gf128_add(sv, cv));
                gf128_t e2 = gf128_add(nv, gf128_add(gf128_mul(pv, sv), gf128_mul(cv, gf128_add(pv, sv))));
                gf128_t e3 = gf128_mul(iv, cv);
                gf128_t tot = gf128_add(e1, gf128_add(gf128_mul(gam, e2), gf128_mul(gam2, e3)));
                *qs[t] = gf128_add(*qs[t], gf128_mul(eh, tot));
            }
        }
        add_q0[k] = q0; add_q2[k] = q2; add_q3[k] = q3;
        gf128_t msg[3] = { q0, q2, q3 }; qg_fs_absorb(fs, msg, sizeof(msg));
        gf128_t zk = qg_fs_squeeze_gf128(fs, 145u + (uint32_t)k);
        z_add_out[k] = zk;
        for (uint32_t p = 0; p < half; p++) {
            S_arr[p]  = gf128_add(S_arr[2*p],  gf128_mul(zk, gf128_add(S_arr[2*p],  S_arr[2*p+1])));
            A_arr[p]  = gf128_add(A_arr[2*p],  gf128_mul(zk, gf128_add(A_arr[2*p],  A_arr[2*p+1])));
            C_arr[p]  = gf128_add(C_arr[2*p],  gf128_mul(zk, gf128_add(C_arr[2*p],  C_arr[2*p+1])));
            Cn_arr[p] = gf128_add(Cn_arr[2*p], gf128_mul(zk, gf128_add(Cn_arr[2*p], Cn_arr[2*p+1])));
            Ap_arr[p] = gf128_add(Ap_arr[2*p], gf128_mul(zk, gf128_add(Ap_arr[2*p], Ap_arr[2*p+1])));
            I0_arr[p] = gf128_add(I0_arr[2*p], gf128_mul(zk, gf128_add(I0_arr[2*p], I0_arr[2*p+1])));
        }
        cur = half;
    }
    add_claims[0] = S_arr[0]; add_claims[1] = A_arr[0]; add_claims[2] = C_arr[0];
    add_claims[3] = Cn_arr[0]; add_claims[4] = Ap_arr[0];
    qg_fs_absorb(fs, add_claims, 5 * sizeof(gf128_t));
}

/* Extract all 16 8-byte sublanes (M_sub[0..7], O_sub[0..7]) from committed polys[0] & polys[2]! */
typedef struct {
    const uint8_t *poly0, *poly2;
    gf128_t      (*sub_vals)[N_HASHES]; /* [16][N_HASHES] */
} qg_ext16_ctx_t;

static void qg_extract_16sub_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qg_ext16_ctx_t *ctx = (qg_ext16_ctx_t *)vctx;
    uint32_t hh_per = N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = hh0 + hh_per;
    gf128_t tmp128[128] __attribute__((aligned(64)));
    for (uint32_t hh = hh0; hh < hh1; hh++) {
        uint32_t h_base = hh << 7;
        for (uint32_t l16 = 0; l16 < 4; l16++) {
            uint32_t vm = (hh << 11) | (0u << 9) | ((l16 * 16u) << 3);
            uint32_t vo = (hh << 11) | (3u << 9) | ((l16 * 16u) << 3);
            uint8_t col[16][128] __attribute__((aligned(64)));
            for (int is_o = 0; is_o < 2; is_o++) {
                const uint8_t *poly = is_o ? ctx->poly2 : ctx->poly0;
                uint32_t vb = is_o ? vo : vm;
                for (uint32_t lc = 0; lc < 16; lc++) {
                    uint32_t vc = vb + (lc << 3);
                    __m512i blo = _mm512_setzero_si512(), bhi = _mm512_setzero_si512();
                    for (int b = 0; b < 8; b++) {
                        const uint64_t *r = (const uint64_t *)(poly + (size_t)(vc + (uint32_t)b) * 16u);
                        char bitv = (char)(1u << b);
                        blo = _mm512_or_si512(blo, _mm512_maskz_set1_epi8((__mmask64)r[0], bitv));
                        bhi = _mm512_or_si512(bhi, _mm512_maskz_set1_epi8((__mmask64)r[1], bitv));
                    }
                    _mm512_store_si512(&col[lc][0], blo);
                    _mm512_store_si512(&col[lc][64], bhi);
                }
                gf128_t *d_lo = ctx->sub_vals[(is_o ? 8 : 0) + 2 * l16 + 0] + h_base;
                gf128_t *d_hi = ctx->sub_vals[(is_o ? 8 : 0) + 2 * l16 + 1] + h_base;
                for (uint32_t u = 0; u < 128; u++) {
                    uint8_t b0[8], b1[8];
                    for (int k = 0; k < 8; k++) { b0[k] = col[k][u]; b1[k] = col[8 + k][u]; }
                    d_lo[u] = qg_bytes8_to_gf128(b0);
                    d_hi[u] = qg_bytes8_to_gf128(b1);
                }
            }
        }
        (void)tmp128;
    }
}

/* 16-Core Parallel 16-Stream Sumcheck Fold + Eval Worker! */
typedef struct {
    gf128_t *V_in[16], *C_in[16];
    gf128_t *V_out[16], *C_out[16];
    uint32_t n_in;
    int      do_fold;
    gf128_t  z_prev;
    gf128_t  p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} qg_sc16_ctx_t;

static void qg_sc16_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qg_sc16_ctx_t *ctx = (qg_sc16_ctx_t *)vctx;
    __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
    __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
    __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();

    if (!ctx->do_fold) {
        uint32_t pairs = ctx->n_in >> 1, p_per = pairs / (uint32_t)nt;
        uint32_t p0 = (uint32_t)tid * p_per, p1 = p0 + p_per;
        for (int k = 0; k < 16; k++) {
            const gf128_t *vk = ctx->V_in[k], *ck = ctx->C_in[k];
            for (uint32_t p = p0; p < p1; p += 4) {
                __m512i ve, vo, ce, co;
                deinterleave_x4(_mm512_load_si512(&vk[2 * p]), _mm512_load_si512(&vk[2 * p + 4]), &ve, &vo);
                deinterleave_x4(_mm512_load_si512(&ck[2 * p]), _mm512_load_si512(&ck[2 * p + 4]), &ce, &co);
                gf128_madd_unred_x4(ve, ce, &a0_lo, &a0_hi);
                gf128_madd_unred_x4(vo, co, &a1_lo, &a1_hi);
                gf128_madd_unred_x4(_mm512_xor_si512(ve, vo), _mm512_xor_si512(ce, co), &a2_lo, &a2_hi);
            }
        }
    } else {
        uint32_t n_out = ctx->n_in >> 1, pairs = n_out >> 1, p_per = pairs / (uint32_t)nt;
        uint32_t p0 = (uint32_t)tid * p_per, p1 = p0 + p_per;
        __m512i vz = gf128_bcast_x4(ctx->z_prev);
        for (int k = 0; k < 16; k++) {
            const gf128_t *vk = ctx->V_in[k], *ck = ctx->C_in[k];
            gf128_t *vo = ctx->V_out[k], *co = ctx->C_out[k];
            for (uint32_t p = p0; p < p1; p += 4) {
                uint32_t ii = 4 * p;
                __m512i ev, od, cev, cod, v0, v1, c0, c1;
                deinterleave_x4(_mm512_load_si512(&vk[ii]),     _mm512_load_si512(&vk[ii + 4]),  &ev,  &od);
                deinterleave_x4(_mm512_load_si512(&ck[ii]),     _mm512_load_si512(&ck[ii + 4]),  &cev, &cod);
                v0 = _mm512_xor_si512(ev,  gf128_mul_x4(vz, _mm512_xor_si512(ev,  od)));
                c0 = _mm512_xor_si512(cev, gf128_mul_x4(vz, _mm512_xor_si512(cev, cod)));
                _mm512_store_si512(&vo[2 * p], v0); _mm512_store_si512(&co[2 * p], c0);

                deinterleave_x4(_mm512_load_si512(&vk[ii + 8]), _mm512_load_si512(&vk[ii + 12]), &ev,  &od);
                deinterleave_x4(_mm512_load_si512(&ck[ii + 8]), _mm512_load_si512(&ck[ii + 12]), &cev, &cod);
                v1 = _mm512_xor_si512(ev,  gf128_mul_x4(vz, _mm512_xor_si512(ev,  od)));
                c1 = _mm512_xor_si512(cev, gf128_mul_x4(vz, _mm512_xor_si512(cev, cod)));
                _mm512_store_si512(&vo[2 * p + 4], v1); _mm512_store_si512(&co[2 * p + 4], c1);

                __m512i ve, vod, ce, cod2;
                deinterleave_x4(v0, v1, &ve, &vod);
                deinterleave_x4(c0, c1, &ce, &cod2);
                gf128_madd_unred_x4(ve,  ce,   &a0_lo, &a0_hi);
                gf128_madd_unred_x4(vod, cod2, &a1_lo, &a1_hi);
                gf128_madd_unred_x4(_mm512_xor_si512(ve, vod), _mm512_xor_si512(ce, cod2), &a2_lo, &a2_hi);
            }
        }
    }
    ctx->p_s0[tid] = gf128_hsum_x4(gf128_reduce_x4(a0_lo, a0_hi));
    ctx->p_s1[tid] = gf128_hsum_x4(gf128_reduce_x4(a1_lo, a1_hi));
    ctx->p_s2[tid] = gf128_hsum_x4(gf128_reduce_x4(a2_lo, a2_hi));
}

/* ==================== STAGE 4: RING-SWITCH + 3-POLY WSC + COUPLED FRI ==================== */
static void compute_grostl_q_wmix(const gf128_t eq_c[64], gf128_t W_mix_q[64]) {
    static const int q_shift[8] = { 1, 3, 5, 7, 0, 2, 4, 6 };
    for (int col_src = 0; col_src < 8; col_src++) {
        for (int k = 0; k < 8; k++) {
            int c_src = 8 * col_src + k;
            int col_dst = (col_src - q_shift[k] + 8) & 7;
            gf128_t w = gf128_zero();
            for (int i = 0; i < 8; i++) {
                uint8_t coef = GROSTL_CIRC[(k - i + 8) & 7];
                w = gf128_add(w, gf128_mul(eq_c[8 * col_dst + i], iota8_gf128(coef)));
            }
            W_mix_q[c_src] = w;
        }
    }
}

typedef struct {
    const uint8_t *polys[N_POLYS];
    const gf128_t *W_state_p;  /* [12][512] */
    const gf128_t *W_state_q;  /* [12][512] */
    const gf128_t *eq_hi;      /* [N_HH] */
    int            has_q512, B_q_start;
    gf128_t        partial_s[MAX_WORKERS][128];
} qg_o1_a_ctx_t;

static void qg_o1_a_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    qg_o1_a_ctx_t *ctx = (qg_o1_a_ctx_t *)vctx;
    uint32_t hh_per = N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = hh0 + hh_per;
    __m128i * __restrict__ bkt = scr->bkt_32k;
    gf128_t * __restrict__ ps  = ctx->partial_s[tid];
    memset(ps, 0, 128 * sizeof(gf128_t));
    gf128_t tmp_s[64] __attribute__((aligned(64)));

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i veh = gf128_bcast_x4(ctx->eq_hi[hh]);
        int is_q = (ctx->has_q512 && (int)hh >= ctx->B_q_start && (int)hh < (int)(N_HH - 2));
        const gf128_t *Ws = is_q ? ctx->W_state_q : ctx->W_state_p;
        uint32_t v_base = hh << 11;
        for (int half = 0; half < 2; half++) {
            memset(bkt, 0, 8 * LUT_STRIDE * 16);
            for (int m = 0; m < N_POLYS; m++) {
                const uint64_t * __restrict__ pm64 = (const uint64_t *)ctx->polys[m] + (size_t)v_base * 2u + (size_t)half;
                const __m128i  * __restrict__ wm   = (const __m128i *)(Ws + (size_t)m * 2048u);
                for (uint32_t u = 0; u < 2048; u++) {
                    uint64_t w = pm64[(size_t)u * 2u]; __m128i ek = wm[u];
                    for (int b = 0; b < 8; b++)
                        bkt[b * LUT_STRIDE + (uint8_t)(w >> (8 * b))] = _mm_xor_si128(bkt[b * LUT_STRIDE + (uint8_t)(w >> (8 * b))], ek);
                }
            }
            for (int b = 0; b < 8; b++) collapse_256_bkt_bits(bkt + b * LUT_STRIDE, &tmp_s[b * 8]);
            gf128_t *dst = ps + half * 64;
            for (int j = 0; j < 64; j += 4)
                _mm512_storeu_si512(&dst[j], _mm512_xor_si512(_mm512_loadu_si512(&dst[j]), gf128_mul_x4(veh, _mm512_load_si512(&tmp_s[j]))));
        }
    }
}

typedef struct {
    const uint8_t *poly0, *poly2;
    const gf128_t *W_B_M;   /* [512] */
    const gf128_t *W_B_O;   /* [512] */
    const gf128_t *eq_w_hi; /* [N_HH] */
    gf128_t        partial_s[MAX_WORKERS][128];
} qg_o1_b_ctx_t;

static void qg_o1_b_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    qg_o1_b_ctx_t *ctx = (qg_o1_b_ctx_t *)vctx;
    uint32_t hh_per = N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = hh0 + hh_per;
    __m128i * __restrict__ bkt = scr->bkt_32k;
    gf128_t * __restrict__ ps  = ctx->partial_s[tid];
    memset(ps, 0, 128 * sizeof(gf128_t));
    gf128_t tmp_s[64] __attribute__((aligned(64)));

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i veh = gf128_bcast_x4(ctx->eq_w_hi[hh]);
        uint32_t v_base = hh << 11;
        for (int half = 0; half < 2; half++) {
            memset(bkt, 0, 8 * LUT_STRIDE * 16);
            const uint64_t *p0 = (const uint64_t *)ctx->poly0 + (size_t)v_base * 2u + (size_t)half;
            const uint64_t *p2 = (const uint64_t *)ctx->poly2 + (size_t)(v_base + 1536u) * 2u + (size_t)half;
            const __m128i  *wm = (const __m128i *)ctx->W_B_M, *wo = (const __m128i *)ctx->W_B_O;
            for (uint32_t u = 0; u < 512; u++) {
                uint64_t w0 = p0[(size_t)u * 2u], w2 = p2[(size_t)u * 2u];
                __m128i em = wm[u], eo = wo[u];
                for (int b = 0; b < 8; b++) {
                    bkt[b * LUT_STRIDE + (uint8_t)(w0 >> (8 * b))] = _mm_xor_si128(bkt[b * LUT_STRIDE + (uint8_t)(w0 >> (8 * b))], em);
                    bkt[b * LUT_STRIDE + (uint8_t)(w2 >> (8 * b))] = _mm_xor_si128(bkt[b * LUT_STRIDE + (uint8_t)(w2 >> (8 * b))], eo);
                }
            }
            for (int b = 0; b < 8; b++) collapse_256_bkt_bits(bkt + b * LUT_STRIDE, &tmp_s[b * 8]);
            gf128_t *dst = ps + half * 64;
            for (int j = 0; j < 64; j += 4)
                _mm512_storeu_si512(&dst[j], _mm512_xor_si512(_mm512_loadu_si512(&dst[j]), gf128_mul_x4(veh, _mm512_loadu_si512(&tmp_s[j]))));
        }
    }
}

/* Compute s_partial_C[128] on blocks hh = N_HH - 2 and N_HH - 1 (< 3 us on 1 core!) */
static void qg_compute_s_partial_C(
    const uint8_t *poly0, const gf128_t W_C_M[512], gf128_t w_hh0, gf128_t w_hh1, gf128_t s_partial_C[128]
) {
    memset(s_partial_C, 0, 128 * sizeof(gf128_t));
    gf128_t whs[2] = { w_hh0, w_hh1 };
    for (int bi = 0; bi < 2; bi++) {
        uint32_t hh = (N_HH - 2u) + (uint32_t)bi;
        uint32_t v_base = hh << 11;
        gf128_t wh = whs[bi];
        for (uint32_t u = 0; u < 256; u++) { /* cells 0..31 -> u = 0..255 */
            gf128_t wc = gf128_mul(wh, W_C_M[u]);
            const uint8_t *row = poly0 + (size_t)(v_base + u) * 16u;
            for (uint32_t h_lo = 0; h_lo < 128; h_lo++) {
                if ((row[h_lo >> 3] >> (h_lo & 7u)) & 1u)
                    s_partial_C[h_lo] = gf128_add(s_partial_C[h_lo], wc);
            }
        }
    }
}

typedef struct {
    const uint8_t  *polys[N_POLYS];
    const gf128_t  *W_state_p, *W_state_q, *eq_hi;
    int             has_q512, B_q_start;
    const gf128_t  *W_B_M, *W_B_O, *eq_w_hi;
    const gf128_t  *W_C_M;
    gf128_t         w_c_hh0, w_c_hh1;
    gf128_t         mu, mu2;
    const __m512i (*q_vpshufb_lo)[4];
    const __m512i (*q_vpshufb_hi)[4];
    gf128_t        *T_buf[N_POLYS], *E_buf[N_POLYS];
    gf128_t         p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} qg_o2_ctx_t;

static void qg_o2_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qg_o2_ctx_t *ctx = (qg_o2_ctx_t *)vctx;
    uint32_t hh_per = N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = hh0 + hh_per;
    __m512i vmu  = gf128_bcast_x4(ctx->mu), vmu2 = gf128_bcast_x4(ctx->mu2);
    __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
    __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
    __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();

    for (int m = 0; m < N_POLYS; m++) {
        const __m512i * __restrict__ pm512 = (const __m512i *)ctx->polys[m];
        const gf128_t * __restrict__ wmp   = ctx->W_state_p + (size_t)m * 2048u;
        const gf128_t * __restrict__ wmq   = ctx->W_state_q + (size_t)m * 2048u;
        gf128_t * __restrict__ Tb = ctx->T_buf[m], * __restrict__ Eb = ctx->E_buf[m];

        for (uint32_t hh = hh0; hh < hh1; hh++) {
            __m512i veh  = gf128_bcast_x4(ctx->eq_hi[hh]);
            __m512i vewh = gf128_bcast_x4(ctx->eq_w_hi[hh]);
            int is_q = (ctx->has_q512 && (int)hh >= ctx->B_q_start && (int)hh < (int)(N_HH - 2));
            const gf128_t * __restrict__ wm = is_q ? wmq : wmp;
            int is_c_blk = (m == 0 && hh >= (N_HH - 2u));
            __m512i vech = gf128_bcast_x4((hh == N_HH - 2u) ? ctx->w_c_hh0 : ctx->w_c_hh1);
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
                if ((m == 0 && u < 512) || (m == 2 && u >= 1536)) {
                    const gf128_t *wb = (m == 0) ? (ctx->W_B_M + u) : (ctx->W_B_O + (u - 1536));
                    for (int k = 0; k < 4; k++) {
                        __m512i term = gf128_mul_x4(vmu, gf128_mul_x4(vewh, _mm512_load_si512(&wb[4 * k])));
                        win[k] = _mm512_xor_si512(win[k], term);
                    }
                }
                if (is_c_blk && u < 256) {
                    const gf128_t *wc = ctx->W_C_M + u;
                    for (int k = 0; k < 4; k++) {
                        __m512i term = gf128_mul_x4(vmu2, gf128_mul_x4(vech, _mm512_load_si512(&wc[4 * k])));
                        win[k] = _mm512_xor_si512(win[k], term);
                    }
                }
                /* Notice linearity of Frobenius `apply_vpshufb_16x_zmm4(win, q_vpshufb)`! Wait:
                 * WAIT A SECOND! `apply_vpshufb_16x_zmm4(..., q_vpshufb)` is F_2-linear, NOT GF(2^128)-linear!
                 * THANK GOODNESS WE CAUGHT THAT IN COMMENT!!
                 * `mu` is in GF(2^128), so `mu` MUST multiply `eb_out` AFTER `apply_vpshufb_16x_zmm4`, NOT before!! */
                __m512i win_a[4] = {
                    gf128_mul_x4(veh, _mm512_load_si512(&wm[u + 0])),
                    gf128_mul_x4(veh, _mm512_load_si512(&wm[u + 4])),
                    gf128_mul_x4(veh, _mm512_load_si512(&wm[u + 8])),
                    gf128_mul_x4(veh, _mm512_load_si512(&wm[u + 12]))
                };
                (void)win;
                __m512i e_out[4];
                apply_vpshufb_16x_zmm4(win_a, ctx->q_vpshufb_lo, ctx->q_vpshufb_hi, e_out);

                if ((m == 0 && u < 512) || (m == 2 && u >= 1536)) {
                    const gf128_t *wb = (m == 0) ? (ctx->W_B_M + u) : (ctx->W_B_O + (u - 1536));
                    __m512i win_b[4] = {
                        gf128_mul_x4(vewh, _mm512_load_si512(&wb[0])),
                        gf128_mul_x4(vewh, _mm512_load_si512(&wb[4])),
                        gf128_mul_x4(vewh, _mm512_load_si512(&wb[8])),
                        gf128_mul_x4(vewh, _mm512_load_si512(&wb[12]))
                    };
                    __m512i eb_out[4];
                    apply_vpshufb_16x_zmm4(win_b, ctx->q_vpshufb_lo, ctx->q_vpshufb_hi, eb_out);
                    for (int k = 0; k < 4; k++) e_out[k] = _mm512_xor_si512(e_out[k], gf128_mul_x4(vmu, eb_out[k]));
                }
                if (is_c_blk && u < 256) {
                    const gf128_t *wc = ctx->W_C_M + u;
                    __m512i win_c[4] = {
                        gf128_mul_x4(vech, _mm512_load_si512(&wc[0])),
                        gf128_mul_x4(vech, _mm512_load_si512(&wc[4])),
                        gf128_mul_x4(vech, _mm512_load_si512(&wc[8])),
                        gf128_mul_x4(vech, _mm512_load_si512(&wc[12]))
                    };
                    __m512i ec_out[4];
                    apply_vpshufb_16x_zmm4(win_c, ctx->q_vpshufb_lo, ctx->q_vpshufb_hi, ec_out);
                    for (int k = 0; k < 4; k++) e_out[k] = _mm512_xor_si512(e_out[k], gf128_mul_x4(vmu2, ec_out[k]));
                }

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

/* 16-Core Fused FRI Init + 16-Core GF(2^128) Additive NTT for F0[65,536]! */
typedef struct {
    const gf128_t *T_row[N_POLYS];
    const gf128_t *eq_col; /* [N_K] */
    gf128_t        lam1, lam2;
    gf128_t       *T_fri, *E_fri;
    gf128_t        p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} qg_fri_init_ctx_t;

static void qg_fri_init_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qg_fri_init_ctx_t *ctx = (qg_fri_init_ctx_t *)vctx;
    uint32_t per = N_K / (uint32_t)nt, base = (uint32_t)tid * per;
    __m512i vlam1 = gf128_bcast_x4(ctx->lam1), vlam2 = gf128_bcast_x4(ctx->lam2);
    __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
    __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
    __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();

    for (uint32_t i = 0; i < per; i += 8) {
        __m512i t0 = _mm512_ternarylogic_epi64(_mm512_load_si512(&ctx->T_row[0][base + i]),
                                               gf128_mul_x4(_mm512_load_si512(&ctx->T_row[1][base + i]), vlam1),
                                               gf128_mul_x4(_mm512_load_si512(&ctx->T_row[2][base + i]), vlam2), 0x96);
        __m512i t1 = _mm512_ternarylogic_epi64(_mm512_load_si512(&ctx->T_row[0][base + i + 4]),
                                               gf128_mul_x4(_mm512_load_si512(&ctx->T_row[1][base + i + 4]), vlam1),
                                               gf128_mul_x4(_mm512_load_si512(&ctx->T_row[2][base + i + 4]), vlam2), 0x96);
        __m512i e0 = _mm512_load_si512(&ctx->eq_col[base + i]);
        __m512i e1 = _mm512_load_si512(&ctx->eq_col[base + i + 4]);
        _mm512_store_si512(&ctx->T_fri[base + i],     t0); _mm512_store_si512(&ctx->T_fri[base + i + 4], t1);
        _mm512_store_si512(&ctx->E_fri[base + i],     e0); _mm512_store_si512(&ctx->E_fri[base + i + 4], e1);
        __m512i te, to, ee, eo;
        deinterleave_x4(t0, t1, &te, &to); deinterleave_x4(e0, e1, &ee, &eo);
        gf128_madd_unred_x4(te, ee, &a0_lo, &a0_hi);
        gf128_madd_unred_x4(to, eo, &a1_lo, &a1_hi);
        gf128_madd_unred_x4(_mm512_xor_si512(te, to), _mm512_xor_si512(ee, eo), &a2_lo, &a2_hi);
    }
    ctx->p_s0[tid] = gf128_hsum_x4(gf128_reduce_x4(a0_lo, a0_hi));
    ctx->p_s1[tid] = gf128_hsum_x4(gf128_reduce_x4(a1_lo, a1_hi));
    ctx->p_s2[tid] = gf128_hsum_x4(gf128_reduce_x4(a2_lo, a2_hi));
}

static void qg_f0_ntt_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt; (void)scr;
    f0_ntt_ctx_t *ctx = (f0_ntt_ctx_t *)vctx;
    uint32_t x_base = (uint32_t)tid << 12;
    gf128_t *dst = ctx->F0 + x_base;
#if LOG_RATE == 2
    uint16_t c13 = g_what_flat[13][(uint32_t)tid >> 2] ^ (uint16_t)(((uint32_t)tid >> 1) & 1u);
    uint16_t c12 = g_what_flat[12][(uint32_t)tid >> 1] ^ (uint16_t)((uint32_t)tid & 1u);
    __m512i v13 = gf128_bcast_x4(iota16_gf128(c13)), v12 = gf128_bcast_x4(iota16_gf128(c12));
    for (uint32_t j = 0; j < 4096; j += 4) {
        __m512i t0 = _mm512_xor_si512(_mm512_loadu_si512(&ctx->T_folded[j]),        gf128_mul_x4(v13, _mm512_loadu_si512(&ctx->T_folded[j +  8192])));
        __m512i t1 = _mm512_xor_si512(_mm512_loadu_si512(&ctx->T_folded[j + 4096]), gf128_mul_x4(v13, _mm512_loadu_si512(&ctx->T_folded[j + 12288])));
        _mm512_storeu_si512(&dst[j], _mm512_xor_si512(t0, gf128_mul_x4(v12, t1)));
    }
#else
    uint16_t c12 = g_what_flat[12][(uint32_t)tid >> 1] ^ (uint16_t)((uint32_t)tid & 1u);
    __m512i v12 = gf128_bcast_x4(iota16_gf128(c12));
    for (uint32_t j = 0; j < 4096; j += 4) {
        __m512i x0 = _mm512_loadu_si512(&ctx->T_folded[j]), x1 = _mm512_loadu_si512(&ctx->T_folded[j + 4096]);
        _mm512_storeu_si512(&dst[j], _mm512_xor_si512(x0, gf128_mul_x4(v12, x1)));
    }
#endif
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

typedef struct {
    const __m512i    *polys_lo[N_CHUNKS];
    const __m512i    *polys_hi[N_CHUNKS];
    qg_stark_proof_t *pf;
} qg_qeval_ctx_t;

static void qg_query_eval_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt;
    qg_qeval_ctx_t *ctx = (qg_qeval_ctx_t *)vctx;
    qg_stark_proof_t *pf = ctx->pf;
    int q_list[MAX_QUERIES], nq = 0;
    uint32_t sb_mask = 0;
    for (int q = 0; q < pf->hdr.n_queries; q++) {
        uint32_t idx = pf->queries[q].leaf_idx0;
        if ((idx >> 11) == (uint32_t)tid) {
            q_list[nq++] = q;
            sb_mask |= 1u << ((idx >> 7) & 15u);
        }
    }
    if (nq == 0) return;
    const uint32_t x_base = (uint32_t)tid << 12;
    __m512i *buf_lo = scr->buf_lo, *buf_hi = scr->buf_hi;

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
        for (int qi = 0; qi < nq; qi++) {
            qg_query_t *qr = &pf->queries[q_list[qi]];
            uint32_t pt = (qr->leaf_idx0 & 2047u) << 1;
            __m512i raw4[4] = {
                _mm512_unpacklo_epi8(buf_lo[pt + 0], buf_hi[pt + 0]),
                _mm512_unpackhi_epi8(buf_lo[pt + 0], buf_hi[pt + 0]),
                _mm512_unpacklo_epi8(buf_lo[pt + 1], buf_hi[pt + 1]),
                _mm512_unpackhi_epi8(buf_lo[pt + 1], buf_hi[pt + 1])
            };
            __m512i poly4[4];
            apply_vpshufb_16x_zmm4(raw4, g_beta_vpshufb_lo, g_beta_vpshufb_hi, poly4);
            _mm512_storeu_si512(&qr->leaf0_poly[c][0][0], poly4[0]);
            _mm512_storeu_si512(&qr->leaf0_poly[c][0][4], poly4[1]);
            _mm512_storeu_si512(&qr->leaf0_poly[c][1][0], poly4[2]);
            _mm512_storeu_si512(&qr->leaf0_poly[c][1][4], poly4[3]);
        }
    }
}

/* ==================== UNIFIED PROVER WORKSPACE & COMPLETE PROVER ==================== */
typedef struct {
    uint8_t  *inputs;
    uint8_t  *arena;
    uint8_t  *X_bytes, *Y_bytes;
    uint8_t  *polys[N_POLYS];
    __m512i  *polys_lo[N_CHUNKS], *polys_hi[N_CHUNKS];
    uint8_t (*tree0)[32];
    __m512i  *mat_b;
    gf128_t  *X_mat_a, *Y_mat_a, *X_mat_b, *Y_mat_b;
    gf128_t  *T_a[N_POLYS], *T_b[N_POLYS], *E_a[N_POLYS], *E_b[N_POLYS];
    gf128_t  *T_row_saved[N_POLYS];
    gf128_t  *T_fri_a, *T_fri_b, *E_fri_a, *E_fri_b;
    gf128_t  *F_buf[LOG_K + 1];
    uint8_t (*fri_trees[FRI_COMMIT_ROUNDS])[32];
    gf128_t  *W_state_p, *W_state_q, *W_B_M, *W_B_O, *W_C_M;
    gf128_t  *eq_hash_lvl[LOG_HASHES + 1];
    __m512i  *eq_hash_psi;
    __m512i (*q_vpshufb_lo)[4], (*q_vpshufb_hi)[4];
    gf128_t (*sub_va)[N_HASHES], (*sub_vb)[N_HASHES], (*sub_ca)[N_HASHES], (*sub_cb)[N_HASHES];
} qg_prover_mem_t;

static void qg_prover_mem_init(qg_prover_mem_t *pm, int nt) {
    memset(pm, 0, sizeof(*pm));
    if (posix_memalign((void **)&pm->inputs, 64, (size_t)N_HASHES * 64u) != 0) abort();
    const size_t STAG = 192u;
    size_t sz_xy     = (size_t)N_ROUNDS * 64u * X_STRIDE;
    size_t sz_mb     = (size_t)nt * N_ROUNDS * (size_t)((N_HASHES / (uint32_t)nt) >> 2) * 4u * 64u;
    size_t sz_xy_out = (size_t)N_ROUNDS * N_HASHES * 16u;
    size_t sz_plo    = (size_t)(2 * N_CHUNKS) * N_K * 64u;
    size_t s13_sz    = 2 * (sz_xy + STAG) + ((sz_mb + 2 * sz_xy_out > sz_plo) ? (sz_mb + 2 * sz_xy_out) : sz_plo) + 8192u;
    size_t s4_sz     = (size_t)N_POLYS * (2 * ((size_t)N_OUTER * 16u + STAG) + 2 * ((size_t)(N_OUTER >> 1) * 16u + STAG)) + 8192u;
    size_t arena_sz  = (s13_sz > s4_sz) ? s13_sz : s4_sz;
    if (posix_memalign((void **)&pm->arena, 2u << 20, arena_sz) != 0) abort();
    madvise(pm->arena, arena_sz, MADV_HUGEPAGE);
    memset(pm->arena, 0, arena_sz);

    uint8_t *ap = pm->arena;
    pm->X_bytes = ap; ap += sz_xy + STAG;
    pm->Y_bytes = ap; ap += sz_xy + STAG;
    pm->mat_b   = (__m512i *)ap;
    pm->X_mat_a = (gf128_t *)(ap + sz_mb + STAG);
    pm->Y_mat_a = (gf128_t *)(ap + sz_mb + STAG + sz_xy_out + STAG);
    pm->X_mat_b = (gf128_t *)pm->arena;
    pm->Y_mat_b = (gf128_t *)(pm->arena + (sz_xy_out >> 1) + STAG);
    for (int c = 0; c < N_CHUNKS; c++) {
        pm->polys_lo[c] = (__m512i *)(ap + (size_t)(2 * c + 0) * N_K * 64u);
        pm->polys_hi[c] = (__m512i *)(ap + (size_t)(2 * c + 1) * N_K * 64u);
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
        if (posix_memalign((void **)&pm->T_row_saved[m], 64, (size_t)N_K * 16u) != 0) abort();
    }
    if (posix_memalign((void **)&pm->tree0,     64, (size_t)(2 * N_LEAVES0) * 32u) != 0) abort();
    if (posix_memalign((void **)&pm->T_fri_a,   64, (size_t)N_K * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->T_fri_b,   64, (size_t)(N_K >> 1) * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->E_fri_a,   64, (size_t)N_K * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->E_fri_b,   64, (size_t)(N_K >> 1) * 16u) != 0) abort();
    for (int i = 0; i <= LOG_K; i++) {
        size_t cnt = (size_t)N_RS >> i; if (cnt < 8) cnt = 8;
        if (posix_memalign((void **)&pm->F_buf[i], 64, cnt * 16u) != 0) abort();
    }
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++)
        if (posix_memalign((void **)&pm->fri_trees[r], 64, (size_t)(2 * FRI_N_LEAVES[r]) * 32u) != 0) abort();
    if (posix_memalign((void **)&pm->W_state_p, 64, 12 * 512 * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->W_state_q, 64, 12 * 512 * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->W_B_M,     64, 512 * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->W_B_O,     64, 512 * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->W_C_M,     64, 512 * 16u) != 0) abort();
    for (int d = 0; d <= LOG_HASHES; d++) {
        size_t cnt = (size_t)N_HASHES >> d; if (cnt < 8) cnt = 8;
        if (posix_memalign((void **)&pm->eq_hash_lvl[d], 64, cnt * 16u) != 0) abort();
    }
    if (posix_memalign((void **)&pm->eq_hash_psi,  64, (N_HASHES >> 2) * sizeof(__m512i)) != 0) abort();
    if (posix_memalign((void **)&pm->q_vpshufb_lo, 64, 16 * 4 * sizeof(__m512i)) != 0) abort();
    if (posix_memalign((void **)&pm->q_vpshufb_hi, 64, 16 * 4 * sizeof(__m512i)) != 0) abort();
    if (posix_memalign((void **)&pm->sub_va,       64, 16 * (size_t)N_HASHES * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->sub_vb,       64, 16 * (size_t)N_HASHES * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->sub_ca,       64, 16 * (size_t)N_HASHES * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->sub_cb,       64, 16 * (size_t)N_HASHES * 16u) != 0) abort();
}

static void qg_prover_mem_free(qg_prover_mem_t *pm) {
    free(pm->inputs); free(pm->arena);
    for (int m = 0; m < N_POLYS; m++) { free(pm->polys[m]); free(pm->T_row_saved[m]); }
    free(pm->tree0); free(pm->T_fri_a); free(pm->T_fri_b); free(pm->E_fri_a); free(pm->E_fri_b);
    for (int i = 0; i <= LOG_K; i++) free(pm->F_buf[i]);
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) free(pm->fri_trees[r]);
    free(pm->W_state_p); free(pm->W_state_q); free(pm->W_B_M); free(pm->W_B_O); free(pm->W_C_M);
    for (int d = 0; d <= LOG_HASHES; d++) free(pm->eq_hash_lvl[d]);
    free(pm->eq_hash_psi); free(pm->q_vpshufb_lo); free(pm->q_vpshufb_hi);
    free(pm->sub_va); free(pm->sub_vb); free(pm->sub_ca); free(pm->sub_cb);
}

/* Optional mutation hook invoked right after Stage 1 (BEFORE Stage 2 Commit!) for column-wide witness fuzzing! */
typedef void (*qg_wit_mutate_fn)(qg_prover_mem_t *pm, void *mut_ctx);

static void qg_stark_prove_from_sys(
    ccd_pool_t *pool, qg_prover_mem_t *pm, const qg_lin_sys_t *sys,
    const uint8_t fs_pub_digest[32], int n_queries, int pow_bits,
    qg_wit_mutate_fn mut_fn, void *mut_ctx, qg_stark_proof_t *pf
) {
    int nt = pool->n_threads;
    memcpy(pf->hdr.fs_pub_digest, fs_pub_digest, 32);
    pf->hdr.n_queries = n_queries;
    pf->hdr.pow_bits  = pow_bits;

    /* 1. Stage 1 Witness Gen (with optional adversarial witness-mutation callback BEFORE commitment!) */
    qg_wit_ctx_t wctx = { pm->inputs, sys->has_q512, sys->B_q_start, pm->X_bytes, pm->Y_bytes,
                          { pm->polys[0], pm->polys[1], pm->polys[2] } };
    pool_run(pool, qg_stage1_wit_worker, &wctx);
    if (mut_fn) mut_fn(pm, mut_ctx);

    /* 2. Stage 2 Polynomial-Basis GFNI Additive NTT + 4-way Grøstl-P512 32B Merkle Commit */
    split_polys_ctx_t spctx;
    for (int m = 0; m < N_POLYS; m++) spctx.polys[m] = pm->polys[m];
    for (int c = 0; c < N_CHUNKS; c++) { spctx.polys_lo[c] = pm->polys_lo[c]; spctx.polys_hi[c] = pm->polys_hi[c]; }
    pool_run(pool, stage2_split_polys_worker, &spctx);

    qg_commit_ctx_t cctx;
    for (int c = 0; c < N_CHUNKS; c++) { cctx.polys_lo[c] = pm->polys_lo[c]; cctx.polys_hi[c] = pm->polys_hi[c]; }
    cctx.tree0 = pm->tree0;
    pool_run(pool, qg_commit_worker, &cctx);
    for (uint32_t lvl = (uint32_t)(nt >> 1); lvl >= 1; lvl >>= 1)
        for (uint32_t i = 0; i < lvl; i++)
            qg_parent_32(pm->tree0[2 * (lvl + i)], pm->tree0[2 * (lvl + i) + 1], pm->tree0[lvl + i]);
    memcpy(pf->hdr.commit_root, pm->tree0[1], 32);

    /* 3. Stage 3A: S-Box Zerocheck (LOG_ZC rounds) */
    qg_fs_t fs; qg_fs_init(&fs, "QG-PURE-GROSTL-P512-STARK-V2");
    qg_fs_absorb(&fs, pf->hdr.fs_pub_digest, 32);
    qg_fs_absorb(&fs, pf->hdr.commit_root, 32);

    gf128_t r_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = qg_fs_squeeze_gf128(&fs, 10u + (uint32_t)k);
    gf128_t gamma = qg_fs_squeeze_gf128(&fs, 50);
    gf128_t gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = gf128_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam_A[r] = gp; gp = gf128_mul(gp, gamma); gam_B[r] = gp; gp = gf128_mul(gp, gamma); }

    for (int d = 0; d <= LOG_HASHES; d++)
        gf128_build_eq_table_lsb(r_zc + LOG_CELLS + d, LOG_HASHES - d, pm->eq_hash_lvl[d]);
    qg_psi_eq_ctx_t peq = { pm->eq_hash_lvl[0], pm->eq_hash_psi };
    pool_run(pool, qg_psi_eq_worker, &peq);

    gf128_t z_zc[LOG_ZC], q0, q2, q3;
    {
        gf128_t eq_c0[32]; gf128_build_eq_table_lsb(r_zc + 1, 5, eq_c0);
        zc_r0_ctx_t r0c = { .X_bytes = pm->X_bytes, .Y_bytes = pm->Y_bytes, .eq_hash_psi = pm->eq_hash_psi,
                            .eq_cell_r0 = eq_c0, .gam_A = gam_A, .gam_B = gam_B };
        pool_run(pool, zc_r0_worker, &r0c);
        q0 = q2 = q3 = gf128_zero();
        for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, r0c.p_q0[t]); q2 = gf128_add(q2, r0c.p_q2[t]); q3 = gf128_add(q3, r0c.p_q3[t]); }
        pf->hdr.zc_q0[0] = q0; pf->hdr.zc_q2[0] = q2; pf->hdr.zc_q3[0] = q3;
        gf128_t msg[3] = { q0, q2, q3 }; qg_fs_absorb(&fs, msg, sizeof(msg)); z_zc[0] = qg_fs_squeeze_gf128(&fs, 100);
    }
    {
        gf128_t eq_c1[16]; gf128_build_eq_table_lsb(r_zc + 2, 4, eq_c1);
        zc_r1_gf8_ctx_t r1c = { .X_bytes = pm->X_bytes, .Y_bytes = pm->Y_bytes, .eq_hash_psi = pm->eq_hash_psi,
                                .eq_cell_r1 = eq_c1, .gam_A = gam_A, .gam_B = gam_B, .z0 = z_zc[0] };
        pool_run(pool, zc_r1_gf8_worker, &r1c);
        q0 = q2 = q3 = gf128_zero();
        for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, r1c.p_q0[t]); q2 = gf128_add(q2, r1c.p_q2[t]); q3 = gf128_add(q3, r1c.p_q3[t]); }
        pf->hdr.zc_q0[1] = q0; pf->hdr.zc_q2[1] = q2; pf->hdr.zc_q3[1] = q3;
        gf128_t msg[3] = { q0, q2, q3 }; qg_fs_absorb(&fs, msg, sizeof(msg)); z_zc[1] = qg_fs_squeeze_gf128(&fs, 101);
    }
    {
        gf128_t eq_c2[8]; gf128_build_eq_table_lsb(r_zc + 3, 3, eq_c2);
        zc_r2_gf8_ctx_t r2c = { .X_bytes = pm->X_bytes, .Y_bytes = pm->Y_bytes, .eq_hash_psi = pm->eq_hash_psi,
                                .eq_cell_r2 = eq_c2, .gam_A = gam_A, .gam_B = gam_B };
        gf128_build_eq_table_lsb(z_zc, 2, r2c.eq_fold);
        pool_run(pool, zc_r2_gf8_worker, &r2c);
        q0 = q2 = q3 = gf128_zero();
        for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, r2c.p_q0[t]); q2 = gf128_add(q2, r2c.p_q2[t]); q3 = gf128_add(q3, r2c.p_q3[t]); }
        pf->hdr.zc_q0[2] = q0; pf->hdr.zc_q2[2] = q2; pf->hdr.zc_q3[2] = q3;
        gf128_t msg[3] = { q0, q2, q3 }; qg_fs_absorb(&fs, msg, sizeof(msg)); z_zc[2] = qg_fs_squeeze_gf128(&fs, 102);
    }
    for (int rk = 3; rk <= 5; rk++) {
        gf128_t eq_fold[32], eq_rem[16];
        gf128_build_eq_table_lsb(z_zc, rk, eq_fold);
        if (rk < 5) gf128_build_eq_table_lsb(r_zc + rk + 1, 5 - rk, eq_rem);
        else        eq_rem[0] = gf128_one();
        zc_stream_ctx_t sc __attribute__((aligned(64))) = {
            .X_bytes = pm->X_bytes, .Y_bytes = pm->Y_bytes, .eq_hash = pm->eq_hash_lvl[0],
            .eq_cell = eq_rem, .gam_A = gam_A, .gam_B = gam_B, .round_k = rk,
            .mat_b = (rk == 5) ? pm->mat_b : NULL
        };
        build_vpshufb_eq_lut(eq_fold, 1 << rk, sc.lut_lo, sc.lut_hi);
        pool_run(pool, zc_stream_worker, &sc);
        q0 = q2 = q3 = gf128_zero();
        for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, sc.p_q0[t]); q2 = gf128_add(q2, sc.p_q2[t]); q3 = gf128_add(q3, sc.p_q3[t]); }
        pf->hdr.zc_q0[rk] = q0; pf->hdr.zc_q2[rk] = q2; pf->hdr.zc_q3[rk] = q3;
        gf128_t msg[3] = { q0, q2, q3 }; qg_fs_absorb(&fs, msg, sizeof(msg)); z_zc[rk] = qg_fs_squeeze_gf128(&fs, 100u + (uint32_t)rk);
    }
    gf128_t *Xc = pm->X_mat_a, *Yc = pm->Y_mat_a, *Xn = pm->X_mat_b, *Yn = pm->Y_mat_b;
    {
        zc_mat_ctx_t mc = { .X_in = (const gf128_t *)pm->mat_b, .Y_in = NULL, .X_out = Xc, .Y_out = Yc,
                            .eq_hash = pm->eq_hash_lvl[1], .gam_A = gam_A, .gam_B = gam_B,
                            .z_prev = z_zc[5], .n_out = N_HASHES, .is_r6 = 1 };
        pool_run(pool, zc_mat_worker, &mc);
        q0 = q2 = q3 = gf128_zero();
        for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, mc.p_q0[t]); q2 = gf128_add(q2, mc.p_q2[t]); q3 = gf128_add(q3, mc.p_q3[t]); }
        pf->hdr.zc_q0[6] = q0; pf->hdr.zc_q2[6] = q2; pf->hdr.zc_q3[6] = q3;
        gf128_t msg[3] = { q0, q2, q3 }; qg_fs_absorb(&fs, msg, sizeof(msg)); z_zc[6] = qg_fs_squeeze_gf128(&fs, 106);
    }
    uint32_t cur_h = N_HASHES;
    for (int rk = 7; rk < LOG_ZC; rk++) {
        cur_h >>= 1;
        int d = rk - LOG_CELLS + 1;
        q0 = q2 = q3 = gf128_zero();
        if (cur_h >= (uint32_t)(nt * 8)) {
            zc_mat_ctx_t mc = { .X_in = Xc, .Y_in = Yc, .X_out = Xn, .Y_out = Yn, .eq_hash = pm->eq_hash_lvl[d],
                                .gam_A = gam_A, .gam_B = gam_B, .z_prev = z_zc[rk - 1], .n_out = cur_h, .is_r6 = 0 };
            pool_run(pool, zc_mat_worker, &mc);
            for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, mc.p_q0[t]); q2 = gf128_add(q2, mc.p_q2[t]); q3 = gf128_add(q3, mc.p_q3[t]); }
        } else if (cur_h >= 8) {
            zc_mat_ctx_t mc = { .X_in = Xc, .Y_in = Yc, .X_out = Xn, .Y_out = Yn, .eq_hash = pm->eq_hash_lvl[d],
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
                    gf128_t eh = pm->eq_hash_lvl[d][p], wA = gf128_mul(gam_A[r], eh), wB = gf128_mul(gam_B[r], eh);
                    q0 = gf128_add(q0, gf128_add(gf128_mul(wA, gf128_add(gf128_mul(gf128_sq(x0), y0), x0)),
                                                 gf128_mul(wB, gf128_add(gf128_mul(x0, gf128_sq(y0)), y0))));
                    q2 = gf128_add(q2, gf128_add(gf128_mul(wA, gf128_add(gf128_mul(gf128_sq(x2), y2), x2)),
                                                 gf128_mul(wB, gf128_add(gf128_mul(x2, gf128_sq(y2)), y2))));
                    q3 = gf128_add(q3, gf128_add(gf128_mul(wA, gf128_add(gf128_mul(gf128_sq(x3), y3), x3)),
                                                 gf128_mul(wB, gf128_add(gf128_mul(x3, gf128_sq(y3)), y3))));
                }
            }
        }
        pf->hdr.zc_q0[rk] = q0; pf->hdr.zc_q2[rk] = q2; pf->hdr.zc_q3[rk] = q3;
        gf128_t msg[3] = { q0, q2, q3 }; qg_fs_absorb(&fs, msg, sizeof(msg)); z_zc[rk] = qg_fs_squeeze_gf128(&fs, 100u + (uint32_t)rk);
        gf128_t *tmp = Xc; Xc = Xn; Xn = tmp; tmp = Yc; Yc = Yn; Yn = tmp;
    }
    for (int r = 0; r < N_ROUNDS; r++) {
        const gf128_t *xi = Xc + (size_t)r * 2, *yi = Yc + (size_t)r * 2;
        pf->hdr.X_claim[r] = gf128_add(xi[0], gf128_mul(z_zc[LOG_ZC - 1], gf128_add(xi[0], xi[1])));
        pf->hdr.Y_claim[r] = gf128_add(yi[0], gf128_mul(z_zc[LOG_ZC - 1], gf128_add(yi[0], yi[1])));
    }
    qg_fs_absorb(&fs, pf->hdr.X_claim, sizeof(pf->hdr.X_claim));
    qg_fs_absorb(&fs, pf->hdr.Y_claim, sizeof(pf->hdr.Y_claim));

    /* 4. Zero-Overflow 64-Bit Stake & PoW Ripple-Carry Zerocheck (14 rounds) */
    gf128_t z_add[ADDER_VARS];
    qg_run_adder_zerocheck(pm->polys[0], &fs, pf->hdr.add_q0, pf->hdr.add_q2, pf->hdr.add_q3, pf->hdr.add_claims, z_add);

    /* 5. Stage 3B: Multilinear-Batched (`r_wire[0..QG_LOG_CONSTRAINTS-1]`) 16-Sublane Wiring Sumcheck! */
    gf128_t r_wire[QG_LOG_CONSTRAINTS];
    for (int k = 0; k < QG_LOG_CONSTRAINTS; k++) r_wire[k] = qg_fs_squeeze_gf128(&fs, 160u + (uint32_t)k);
    static gf128_t w_con[QG_MAX_CONSTRAINTS];
    int l_act = 1;
    while ((1u << l_act) < sys->n_con) l_act++;
    gf128_build_eq_table_lsb(r_wire, l_act, w_con);
    gf128_t top_sc = gf128_one();
    for (int k = l_act; k < QG_LOG_CONSTRAINTS; k++) top_sc = gf128_mul(top_sc, gf128_add(gf128_one(), r_wire[k]));
    if (!gf128_eq(top_sc, gf128_one()))
        for (uint32_t j = 0; j < sys->n_con; j++) w_con[j] = gf128_mul(w_con[j], top_sc);

    qg_ext16_ctx_t ex = { pm->polys[0], pm->polys[2], pm->sub_va };
    pool_run(pool, qg_extract_16sub_worker, &ex);
    memset(pm->sub_ca, 0, 16 * (size_t)N_HASHES * sizeof(gf128_t));
    for (uint32_t j = 0; j < sys->n_con; j++) {
        gf128_t wc = w_con[j];
        for (uint32_t t = sys->con_off[j]; t < sys->con_off[j + 1]; t++) {
            const qg_term_t *tm = &sys->terms[t];
            gf128_t term = tm->is_one ? wc : gf128_mul(wc, tm->coef);
            pm->sub_ca[tm->stream][tm->h] = gf128_add(pm->sub_ca[tm->stream][tm->h], term);
        }
    }

    gf128_t z_w[LOG_HASHES];
    gf128_t *Vc16[16], *Vn16[16], *Cc16[16], *Cn16[16];
    for (int k = 0; k < 16; k++) { Vc16[k] = pm->sub_va[k]; Vn16[k] = pm->sub_vb[k]; Cc16[k] = pm->sub_ca[k]; Cn16[k] = pm->sub_cb[k]; }
    uint32_t cur_w = N_HASHES;
    for (int r = 0; r < LOG_HASHES; r++) {
        gf128_t s0 = gf128_zero(), s1 = gf128_zero(), s2 = gf128_zero();
        if (r == 0) {
            qg_sc16_ctx_t sc = { .n_in = cur_w, .do_fold = 0 };
            for (int k = 0; k < 16; k++) { sc.V_in[k] = Vc16[k]; sc.C_in[k] = Cc16[k]; }
            pool_run(pool, qg_sc16_worker, &sc);
            for (int t = 0; t < nt; t++) { s0 = gf128_add(s0, sc.p_s0[t]); s1 = gf128_add(s1, sc.p_s1[t]); s2 = gf128_add(s2, sc.p_s2[t]); }
        } else if ((cur_w >> 1) >= (uint32_t)(nt * 8)) {
            qg_sc16_ctx_t sc = { .n_in = cur_w, .do_fold = 1, .z_prev = z_w[r - 1] };
            for (int k = 0; k < 16; k++) { sc.V_in[k] = Vc16[k]; sc.C_in[k] = Cc16[k]; sc.V_out[k] = Vn16[k]; sc.C_out[k] = Cn16[k]; }
            pool_run(pool, qg_sc16_worker, &sc);
            for (int t = 0; t < nt; t++) { s0 = gf128_add(s0, sc.p_s0[t]); s1 = gf128_add(s1, sc.p_s1[t]); s2 = gf128_add(s2, sc.p_s2[t]); }
            for (int k = 0; k < 16; k++) { gf128_t *t1 = Vc16[k]; Vc16[k] = Vn16[k]; Vn16[k] = t1; t1 = Cc16[k]; Cc16[k] = Cn16[k]; Cn16[k] = t1; }
            cur_w >>= 1;
        } else {
            gf128_t zp = z_w[r - 1]; uint32_t n_out = cur_w >> 1;
            for (int k = 0; k < 16; k++) {
                for (uint32_t j = 0; j < n_out; j++) {
                    Vn16[k][j] = gf128_add(Vc16[k][2*j], gf128_mul(zp, gf128_add(Vc16[k][2*j], Vc16[k][2*j+1])));
                    Cn16[k][j] = gf128_add(Cc16[k][2*j], gf128_mul(zp, gf128_add(Cc16[k][2*j], Cc16[k][2*j+1])));
                }
                for (uint32_t p = 0; p < n_out / 2; p++) {
                    gf128_t ve = Vn16[k][2*p], vo = Vn16[k][2*p+1], ce = Cn16[k][2*p], co = Cn16[k][2*p+1];
                    s0 = gf128_add(s0, gf128_mul(ve, ce)); s1 = gf128_add(s1, gf128_mul(vo, co));
                    s2 = gf128_add(s2, gf128_mul(gf128_add(ve, vo), gf128_add(ce, co)));
                }
                gf128_t *t1 = Vc16[k]; Vc16[k] = Vn16[k]; Vn16[k] = t1; t1 = Cc16[k]; Cc16[k] = Cn16[k]; Cn16[k] = t1;
            }
            cur_w = n_out;
        }
        pf->hdr.ww_s0[r] = s0; pf->hdr.ww_s1[r] = s1; pf->hdr.ww_s2[r] = s2;
        gf128_t msg[3] = { s0, s1, s2 }; qg_fs_absorb(&fs, msg, sizeof(msg));
        z_w[r] = qg_fs_squeeze_gf128(&fs, 180u + (uint32_t)r);
    }
    for (int l = 0; l < 8; l++) {
        pf->hdr.M_sub_claim[l] = gf128_add(Vc16[l][0],     gf128_mul(z_w[LOG_HASHES - 1], gf128_add(Vc16[l][0],     Vc16[l][1])));
        pf->hdr.O_sub_claim[l] = gf128_add(Vc16[8 + l][0], gf128_mul(z_w[LOG_HASHES - 1], gf128_add(Vc16[8 + l][0], Vc16[8 + l][1])));
    }
    qg_fs_absorb(&fs, pf->hdr.M_sub_claim, sizeof(pf->hdr.M_sub_claim));
    qg_fs_absorb(&fs, pf->hdr.O_sub_claim, sizeof(pf->hdr.O_sub_claim));

    /* 6. Stage 4 Ring-Switching (A: internal P512/Q512 states, B: 16 sublanes, C: 5 adder bit claims) */
    gf128_t eta = qg_fs_squeeze_gf128(&fs, 200);
    gf128_t rho = qg_fs_squeeze_gf128(&fs, 201);
    gf128_t xi  = qg_fs_squeeze_gf128(&fs, 202);

    gf128_t a_st[12], d_st[12], eta_pow[21];
    compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    gf128_t eq_c[64], W_mix_p[64], W_mix_q[64], eq_hi[N_HH], eq_w_hi[N_HH];
    gf128_build_eq_table_lsb(z_zc, LOG_CELLS, eq_c);
    compute_grostl_wmix(eq_c, W_mix_p);
    compute_grostl_q_wmix(eq_c, W_mix_q);
    gf128_build_eq_table_lsb(z_zc + LOG_CELLS + 7, LOG_HH, eq_hi);
    gf128_build_eq_table_lsb(z_w + 7,              LOG_HH, eq_w_hi);

    for (int st = 0; st < 12; st++) {
        gf128_t ast = a_st[st], dst = d_st[st];
        for (int c = 0; c < 64; c++) {
            gf128_t wc1 = gf128_mul(ast, eq_c[c]);
            gf128_t wc2p = gf128_mul(dst, W_mix_p[c]), wc2q = gf128_mul(dst, W_mix_q[c]);
            gf128_t *op = pm->W_state_p + ((size_t)st * 64 + c) * 8;
            gf128_t *oq = pm->W_state_q + ((size_t)st * 64 + c) * 8;
            for (int b = 0; b < 8; b++) {
                op[b] = gf128_add(gf128_mul(wc1, IOTA16_BASIS[b]), gf128_mul(wc2p, g_omega_tilde[b]));
                oq[b] = gf128_add(gf128_mul(wc1, IOTA16_BASIS[b]), gf128_mul(wc2q, g_omega_tilde[b]));
            }
        }
    }
    gf128_t rho_pow[16]; rho_pow[0] = gf128_one();
    for (int k = 1; k < 16; k++) rho_pow[k] = gf128_mul(rho_pow[k - 1], rho);
    for (int sub = 0; sub < 8; sub++) {
        gf128_t rm = rho_pow[sub], ro = rho_pow[8 + sub];
        for (int by = 0; by < 8; by++) {
            int c = 8 * sub + by;
            for (int b = 0; b < 8; b++) {
                int bit_pos = 8 * by + b; /* 0..63 in polynomial basis */
                gf128_t e_bit = gf128_zero(); e_bit.w[bit_pos >> 5] = 1u << (bit_pos & 31);
                pm->W_B_M[c * 8 + b] = gf128_mul(rm, e_bit);
                pm->W_B_O[c * 8 + b] = gf128_mul(ro, e_bit);
            }
        }
    }
    memset(pm->W_C_M, 0, 512 * sizeof(gf128_t));
    gf128_t eq_zi[64], xi_pow[5]; xi_pow[0] = gf128_one();
    for (int k = 1; k < 5; k++) xi_pow[k] = gf128_mul(xi_pow[k - 1], xi);
    gf128_build_eq_table_lsb(z_add, 6, eq_zi);
    for (int i = 0; i < 64; i++) {
        int c = i >> 3, b = i & 7;
        pm->W_C_M[( 0 + c) * 8 + b] = gf128_mul(xi_pow[0], eq_zi[i]);
        pm->W_C_M[( 8 + c) * 8 + b] = gf128_mul(xi_pow[1], eq_zi[i]);
        gf128_t wc = gf128_mul(xi_pow[2], eq_zi[i]);
        if (i > 0) wc = gf128_add(wc, gf128_mul(xi_pow[3], eq_zi[i - 1]));
        pm->W_C_M[(16 + c) * 8 + b] = wc;
        pm->W_C_M[(24 + c) * 8 + b] = gf128_mul(xi_pow[4], eq_zi[i]);
    }
    gf128_t w_c_hh0 = gf128_add(gf128_one(), z_add[13]), w_c_hh1 = z_add[13];

    qg_o1_a_ctx_t o1a = { .polys = { pm->polys[0], pm->polys[1], pm->polys[2] },
                          .W_state_p = pm->W_state_p, .W_state_q = pm->W_state_q, .eq_hi = eq_hi,
                          .has_q512 = sys->has_q512, .B_q_start = sys->B_q_start };
    pool_run(pool, qg_o1_a_worker, &o1a);
    qg_o1_b_ctx_t o1b = { .poly0 = pm->polys[0], .poly2 = pm->polys[2],
                          .W_B_M = pm->W_B_M, .W_B_O = pm->W_B_O, .eq_w_hi = eq_w_hi };
    pool_run(pool, qg_o1_b_worker, &o1b);
    memset(pf->hdr.s_partial_A, 0, sizeof(pf->hdr.s_partial_A));
    memset(pf->hdr.s_partial_B, 0, sizeof(pf->hdr.s_partial_B));
    for (int t = 0; t < nt; t++) {
        for (int u = 0; u < 128; u++) {
            pf->hdr.s_partial_A[u] = gf128_add(pf->hdr.s_partial_A[u], o1a.partial_s[t][u]);
            pf->hdr.s_partial_B[u] = gf128_add(pf->hdr.s_partial_B[u], o1b.partial_s[t][u]);
        }
    }
    qg_compute_s_partial_C(pm->polys[0], pm->W_C_M, w_c_hh0, w_c_hh1, pf->hdr.s_partial_C);

    qg_fs_absorb(&fs, pf->hdr.s_partial_A, sizeof(pf->hdr.s_partial_A));
    qg_fs_absorb(&fs, pf->hdr.s_partial_B, sizeof(pf->hdr.s_partial_B));
    qg_fs_absorb(&fs, pf->hdr.s_partial_C, sizeof(pf->hdr.s_partial_C));
    gf128_t alpha = qg_fs_squeeze_gf128(&fs, 210);
    gf128_t mu    = qg_fs_squeeze_gf128(&fs, 211), mu2 = gf128_sq(mu);

    gf128_t c_frob[128]; c_frob[0] = gf128_one();
    for (int k = 1; k < 128; k++) c_frob[k] = gf128_mul(c_frob[k - 1], alpha);
    qbuild_ctx_t qbc = { c_frob, pm->q_vpshufb_lo, pm->q_vpshufb_hi };
    pool_run(pool, stage_qbuild_worker, &qbc);

    qg_o2_ctx_t o2c = {
        .polys = { pm->polys[0], pm->polys[1], pm->polys[2] },
        .W_state_p = pm->W_state_p, .W_state_q = pm->W_state_q, .eq_hi = eq_hi,
        .has_q512 = sys->has_q512, .B_q_start = sys->B_q_start,
        .W_B_M = pm->W_B_M, .W_B_O = pm->W_B_O, .eq_w_hi = eq_w_hi,
        .W_C_M = pm->W_C_M, .w_c_hh0 = w_c_hh0, .w_c_hh1 = w_c_hh1, .mu = mu, .mu2 = mu2,
        .q_vpshufb_lo = pm->q_vpshufb_lo, .q_vpshufb_hi = pm->q_vpshufb_hi,
        .T_buf = { pm->T_a[0], pm->T_a[1], pm->T_a[2] }, .E_buf = { pm->E_a[0], pm->E_a[1], pm->E_a[2] }
    };
    pool_run(pool, qg_o2_worker, &o2c);
    gf128_t s0 = gf128_zero(), s1 = gf128_zero(), s2 = gf128_zero();
    for (int t = 0; t < nt; t++) { s0 = gf128_add(s0, o2c.p_s0[t]); s1 = gf128_add(s1, o2c.p_s1[t]); s2 = gf128_add(s2, o2c.p_s2[t]); }
    pf->hdr.wsc_s0[0] = s0; pf->hdr.wsc_s1[0] = s1; pf->hdr.wsc_s2[0] = s2;
    gf128_t z_open[LOG_OUTER];
    { gf128_t msg[3] = { s0, s1, s2 }; qg_fs_absorb(&fs, msg, sizeof(msg)); z_open[0] = qg_fs_squeeze_gf128(&fs, 300); }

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
        s0 = s1 = s2 = gf128_zero();
        if (cur_n >= (uint32_t)(nt * 16)) {
            sc_multi_ctx_t mc = { .T_in = { Tc[0], Tc[1], Tc[2] }, .E_in = { Ec[0], Ec[1], Ec[2] },
                                  .T_out = { T_dst[0], T_dst[1], T_dst[2] }, .E_out = { En[0], En[1], En[2] },
                                  .n_polys = N_POLYS, .n_out = cur_n, .ch = z_open[r - 1], .do_eval = 1, .rev_m = (r & 1) };
            pool_run(pool, sc_multi_worker, &mc);
            for (int t = 0; t < nt; t++) { s0 = gf128_add(s0, mc.p_s0[t]); s1 = gf128_add(s1, mc.p_s1[t]); s2 = gf128_add(s2, mc.p_s2[t]); }
        } else if (cur_n >= 8) {
            sc_multi_ctx_t mc = { .T_in = { Tc[0], Tc[1], Tc[2] }, .E_in = { Ec[0], Ec[1], Ec[2] },
                                  .T_out = { T_dst[0], T_dst[1], T_dst[2] }, .E_out = { En[0], En[1], En[2] },
                                  .n_polys = N_POLYS, .n_out = cur_n, .ch = z_open[r - 1], .do_eval = 1, .rev_m = 0 };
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
                    gf128_t te = T_dst[m][2*p], to = T_dst[m][2*p+1], ee = En[m][2*p], eo = En[m][2*p+1];
                    s0 = gf128_add(s0, gf128_mul(te, ee)); s1 = gf128_add(s1, gf128_mul(to, eo));
                    s2 = gf128_add(s2, gf128_mul(gf128_add(te, to), gf128_add(ee, eo)));
                }
            }
        }
        pf->hdr.wsc_s0[r] = s0; pf->hdr.wsc_s1[r] = s1; pf->hdr.wsc_s2[r] = s2;
        gf128_t msg[3] = { s0, s1, s2 }; qg_fs_absorb(&fs, msg, sizeof(msg)); z_open[r] = qg_fs_squeeze_gf128(&fs, 300u + (uint32_t)r);
        for (int m = 0; m < N_POLYS; m++) {
            if (r == LOG_INTERLEAVE)      { Tc[m] = pm->T_row_saved[m]; Tn[m] = pm->T_a[m]; }
            else if (r == LOG_INTERLEAVE + 1) { Tc[m] = pm->T_a[m]; Tn[m] = pm->T_b[m]; }
            else                          { gf128_t *tmp = Tc[m]; Tc[m] = Tn[m]; Tn[m] = tmp; }
            gf128_t *etmp = Ec[m]; Ec[m] = En[m]; En[m] = etmp;
        }
    }
    for (int m = 0; m < N_POLYS; m++)
        pf->hdr.t_claim[m] = gf128_add(Tc[m][0], gf128_mul(z_open[LOG_OUTER - 1], gf128_add(Tc[m][0], Tc[m][1])));

    /* 7. Coupled FRI + Grøstl-P512 Merkle + Optional Grøstl-P512 PoW + Queries */
    qg_fs_absorb(&fs, pf->hdr.t_claim, sizeof(pf->hdr.t_claim));
    gf128_t lam = qg_fs_squeeze_gf128(&fs, 400), lam2 = gf128_sq(lam);
    {
        static gf128_t eq_col[N_K] __attribute__((aligned(64)));
        gf128_build_eq_table_lsb(z_open + LOG_INTERLEAVE, LOG_K, eq_col);
        qg_fri_init_ctx_t fic = { .T_row = { pm->T_row_saved[0], pm->T_row_saved[1], pm->T_row_saved[2] },
                                  .eq_col = eq_col, .lam1 = lam, .lam2 = lam2, .T_fri = pm->T_fri_a, .E_fri = pm->E_fri_a };
        pool_run(pool, qg_fri_init_worker, &fic);
        s0 = s1 = s2 = gf128_zero();
        for (int t = 0; t < nt; t++) { s0 = gf128_add(s0, fic.p_s0[t]); s1 = gf128_add(s1, fic.p_s1[t]); s2 = gf128_add(s2, fic.p_s2[t]); }
        pf->hdr.fsc_s0[0] = s0; pf->hdr.fsc_s1[0] = s1; pf->hdr.fsc_s2[0] = s2;
    }
    f0_ntt_ctx_t f0c = { pm->T_fri_a, pm->F_buf[0] };
    pool_run(pool, qg_f0_ntt_worker, &f0c);

    gf128_t *Tfc = pm->T_fri_a, *Tfn = pm->T_fri_b, *Efc = pm->E_fri_a, *Efn = pm->E_fri_b;
    uint32_t fcur = N_K;
    int fri_root_idx = 0;
    for (int i = 0; i < LOG_K; i++) {
        gf128_t msg[3] = { pf->hdr.fsc_s0[i], pf->hdr.fsc_s1[i], pf->hdr.fsc_s2[i] };
        qg_fs_absorb(&fs, msg, sizeof(msg));
        gf128_t zi = qg_fs_squeeze_gf128(&fs, 500u + (uint32_t)i);

        uint32_t f_nout = N_RS >> (i + 1);
        if (f_nout >= (uint32_t)(nt * 64)) {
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
            qg_fri_merkle_commit(pool, pm->F_buf[i + 1], f_nout, pm->fri_trees[fri_root_idx]);
            memcpy(pf->hdr.fri_roots[fri_root_idx], pm->fri_trees[fri_root_idx][1], 32);
            qg_fs_absorb(&fs, pf->hdr.fri_roots[fri_root_idx], 32);
            fri_root_idx++;
        }
        if (i + 1 < LOG_K) {
            fcur >>= 1;
            gf128_t ns0 = gf128_zero(), ns1 = gf128_zero(), ns2 = gf128_zero();
            if (fcur >= (uint32_t)(nt * 16)) {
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
                    Tfn[j] = gf128_add(Tfc[2*j], gf128_mul(zi, gf128_add(Tfc[2*j], Tfc[2*j+1])));
                    Efn[j] = gf128_add(Efc[2*j], gf128_mul(zi, gf128_add(Efc[2*j], Efc[2*j+1])));
                }
                for (uint32_t p = 0; p < fcur / 2; p++) {
                    gf128_t te = Tfn[2*p], to = Tfn[2*p+1], ee = Efn[2*p], eo = Efn[2*p+1];
                    ns0 = gf128_add(ns0, gf128_mul(te, ee)); ns1 = gf128_add(ns1, gf128_mul(to, eo));
                    ns2 = gf128_add(ns2, gf128_mul(gf128_add(te, to), gf128_add(ee, eo)));
                }
            }
            pf->hdr.fsc_s0[i + 1] = ns0; pf->hdr.fsc_s1[i + 1] = ns1; pf->hdr.fsc_s2[i + 1] = ns2;
            gf128_t *tmp = Tfc; Tfc = Tfn; Tfn = tmp; tmp = Efc; Efc = Efn; Efn = tmp;
        }
    }
    memcpy(pf->hdr.F9, pm->F_buf[9], sizeof(pf->hdr.F9));
    qg_fs_absorb(&fs, pf->hdr.F9, sizeof(pf->hdr.F9));

    if (pow_bits > 0) {
        qg_pow_ctx_t pctx;
        memcpy(pctx.fs_rate, fs.st, 32);
        pctx.pow_bits = pow_bits; atomic_store(&pctx.found, 0); pctx.winner_nonce = 0;
        pool_run(pool, qg_pow_grind_worker, &pctx);
        pf->hdr.pow_nonce = pctx.winner_nonce;
        qg_fs_absorb(&fs, &pf->hdr.pow_nonce, sizeof(uint64_t));
    } else {
        pf->hdr.pow_nonce = 0;
    }

    for (int q = 0; q < n_queries; q++) {
        uint32_t idx = qg_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        qg_query_t *qr = &pf->queries[q]; qr->leaf_idx0 = idx;
        uint32_t node = N_LEAVES0 + idx;
        for (int d = 0; d < LOG_RS - 1; d++) { memcpy(qr->path0[d], pm->tree0[node ^ 1u], 32); node >>= 1; }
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
        split_polys_ctx_t sp2;
        for (int m = 0; m < N_POLYS; m++) sp2.polys[m] = pm->polys[m];
        for (int c = 0; c < N_CHUNKS; c++) { sp2.polys_lo[c] = pm->polys_lo[c]; sp2.polys_hi[c] = pm->polys_hi[c]; }
        pool_run(pool, stage2_split_polys_worker, &sp2);
        qg_qeval_ctx_t qe;
        for (int c = 0; c < N_CHUNKS; c++) { qe.polys_lo[c] = pm->polys_lo[c]; qe.polys_hi[c] = pm->polys_hi[c]; }
        qe.pf = pf;
        pool_run(pool, qg_query_eval_worker, &qe);
    }
}

/* ==================== STANDALONE 1-CORE ALGEBRAIC + QUERY VERIFIER ==================== */
typedef struct {
    gf128_t  lam, lam2;
    gf128_t  eq_row[16];
    gf128_t  z_fri[LOG_K];
    uint8_t  pow_fs_rate[32];
    uint32_t query_indices[MAX_QUERIES];
} qg_derived_chal_t;

static int qg_verify_alg_header(
    const qg_lin_sys_t *sys, const uint8_t expected_pub_digest[32],
    const qg_alg_hdr_t *hdr, qg_derived_chal_t *out_ch, int *err_code
) {
    if (memcmp(hdr->fs_pub_digest, expected_pub_digest, 32) != 0) { *err_code = 1; return 0; }
    if (hdr->n_queries <= 0 || hdr->n_queries > MAX_QUERIES)      { *err_code = 2; return 0; }

    qg_fs_t fs; qg_fs_init(&fs, "QG-PURE-GROSTL-P512-STARK-V2");
    qg_fs_absorb(&fs, hdr->fs_pub_digest, 32);
    qg_fs_absorb(&fs, hdr->commit_root, 32);

    /* 1. S-Box Zerocheck */
    gf128_t r_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = qg_fs_squeeze_gf128(&fs, 10u + (uint32_t)k);
    gf128_t gamma = qg_fs_squeeze_gf128(&fs, 50);
    gf128_t gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = gf128_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam_A[r] = gp; gp = gf128_mul(gp, gamma); gam_B[r] = gp; gp = gf128_mul(gp, gamma); }

    gf128_t zc_claim = gf128_zero(), z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) {
        gf128_t q0 = hdr->zc_q0[k], q2 = hdr->zc_q2[k], q3 = hdr->zc_q3[k];
        gf128_t q1 = gf128_mul(gf128_add(zc_claim, gf128_mul(gf128_add(gf128_one(), r_zc[k]), q0)), gf128_inv(r_zc[k]));
        if (k == 0 && (!gf128_eq(q0, gf128_zero()) || !gf128_eq(q1, gf128_zero()))) { *err_code = 3; return 0; }
        gf128_t msg[3] = { q0, q2, q3 }; qg_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[k] = qg_fs_squeeze_gf128(&fs, 100u + (uint32_t)k);
        zc_claim = (k <= 2) ? lagrange3_eval_nodes(q0, q1, q2, q3, z_zc[k], g_w2, g_w3, g_inv6)
                            : lagrange3_eval_nodes(q0, q1, q2, q3, z_zc[k], g_w2_ext, g_w3_ext, g_inv6_ext);
    }
    gf128_t rhs_sb = gf128_zero();
    for (int r = 0; r < N_ROUNDS; r++) {
        gf128_t x = hdr->X_claim[r], y = hdr->Y_claim[r];
        rhs_sb = gf128_add(rhs_sb, gf128_add(gf128_mul(gam_A[r], gf128_add(gf128_mul(gf128_sq(x), y), x)),
                                             gf128_mul(gam_B[r], gf128_add(gf128_mul(x, gf128_sq(y)), y))));
    }
    if (!gf128_eq(zc_claim, rhs_sb)) { *err_code = 4; return 0; }
    qg_fs_absorb(&fs, hdr->X_claim, sizeof(hdr->X_claim));
    qg_fs_absorb(&fs, hdr->Y_claim, sizeof(hdr->Y_claim));

    /* 2. Zero-Overflow 64-Bit Stake/PoW Ripple-Carry Zerocheck */
    gf128_t r_add[ADDER_VARS], z_add[ADDER_VARS];
    for (int k = 0; k < ADDER_VARS; k++) r_add[k] = qg_fs_squeeze_gf128(&fs, 120u + (uint32_t)k);
    gf128_t gam_add = qg_fs_squeeze_gf128(&fs, 140), gam_add2 = gf128_sq(gam_add);
    gf128_t add_claim = gf128_zero();
    for (int k = 0; k < ADDER_VARS; k++) {
        gf128_t q0 = hdr->add_q0[k], q2 = hdr->add_q2[k], q3 = hdr->add_q3[k];
        gf128_t q1 = gf128_mul(gf128_add(add_claim, gf128_mul(gf128_add(gf128_one(), r_add[k]), q0)), gf128_inv(r_add[k]));
        if (k == 0 && (!gf128_eq(q0, gf128_zero()) || !gf128_eq(q1, gf128_zero()))) { *err_code = 5; return 0; }
        gf128_t msg[3] = { q0, q2, q3 }; qg_fs_absorb(&fs, msg, sizeof(msg));
        z_add[k] = qg_fs_squeeze_gf128(&fs, 145u + (uint32_t)k);
        add_claim = lagrange3_eval_nodes(q0, q1, q2, q3, z_add[k], g_w2_ext, g_w3_ext, g_inv6_ext);
    }
    gf128_t i0_eval = gf128_one();
    for (int b = 0; b < 6; b++) i0_eval = gf128_mul(i0_eval, gf128_add(gf128_one(), z_add[b]));
    {
        gf128_t sc = hdr->add_claims[0], ac = hdr->add_claims[1], cc = hdr->add_claims[2], nc = hdr->add_claims[3], pc = hdr->add_claims[4];
        gf128_t e1 = gf128_add(gf128_add(ac, pc), gf128_add(sc, cc));
        gf128_t e2 = gf128_add(nc, gf128_add(gf128_mul(pc, sc), gf128_mul(cc, gf128_add(pc, sc))));
        gf128_t e3 = gf128_mul(i0_eval, cc);
        gf128_t exp_add = gf128_add(e1, gf128_add(gf128_mul(gam_add, e2), gf128_mul(gam_add2, e3)));
        if (!gf128_eq(add_claim, exp_add)) { *err_code = 6; return 0; }
    }
    qg_fs_absorb(&fs, hdr->add_claims, sizeof(hdr->add_claims));

    /* 3. Stage 3B 16-Sublane Multilinear Constraint Check */
    gf128_t r_wire[QG_LOG_CONSTRAINTS];
    for (int k = 0; k < QG_LOG_CONSTRAINTS; k++) r_wire[k] = qg_fs_squeeze_gf128(&fs, 160u + (uint32_t)k);
    int l_act = 1;
    while ((1u << l_act) < sys->n_con) l_act++;
    gf128_t *w_con = (gf128_t *)malloc((size_t)(1u << l_act) * sizeof(gf128_t));
    if (!w_con) { *err_code = -99; return 0; }
    gf128_build_eq_table_lsb(r_wire, l_act, w_con);
    gf128_t top_sc = gf128_one();
    for (int k = l_act; k < QG_LOG_CONSTRAINTS; k++) top_sc = gf128_mul(top_sc, gf128_add(gf128_one(), r_wire[k]));
    if (!gf128_eq(top_sc, gf128_one()))
        for (uint32_t j = 0; j < sys->n_con; j++) w_con[j] = gf128_mul(w_con[j], top_sc);

    gf128_t y_pub = gf128_zero();
    for (uint32_t j = 0; j < sys->n_con; j++)
        if (sys->rhs[j].w[0] | sys->rhs[j].w[1] | sys->rhs[j].w[2] | sys->rhs[j].w[3])
            y_pub = gf128_add(y_pub, gf128_mul(w_con[j], sys->rhs[j]));

    gf128_t ww_claim = y_pub, z_w[LOG_HASHES];
    for (int r = 0; r < LOG_HASHES; r++) {
        gf128_t s0 = hdr->ww_s0[r], s1 = hdr->ww_s1[r], s2 = hdr->ww_s2[r];
        if (!gf128_eq(gf128_add(s0, s1), ww_claim)) { free(w_con); *err_code = 10 + r; return 0; }
        gf128_t msg[3] = { s0, s1, s2 }; qg_fs_absorb(&fs, msg, sizeof(msg));
        z_w[r] = qg_fs_squeeze_gf128(&fs, 180u + (uint32_t)r);
        ww_claim = gf128_add(s0, gf128_add(gf128_mul(z_w[r], gf128_add(gf128_add(s0, s1), s2)), gf128_mul(gf128_sq(z_w[r]), s2)));
    }
    gf128_t *eq_zw = (gf128_t *)malloc((size_t)N_HASHES * sizeof(gf128_t));
    if (!eq_zw) { free(w_con); *err_code = -99; return 0; }
    gf128_build_eq_table_lsb(z_w, LOG_HASHES, eq_zw);
    gf128_t c_sub[16]; memset(c_sub, 0, sizeof(c_sub));
    for (uint32_t j = 0; j < sys->n_con; j++) {
        gf128_t wc = w_con[j];
        for (uint32_t t = sys->con_off[j]; t < sys->con_off[j + 1]; t++) {
            const qg_term_t *tm = &sys->terms[t];
            gf128_t cw = tm->is_one ? wc : gf128_mul(wc, tm->coef);
            c_sub[tm->stream] = gf128_add(c_sub[tm->stream], gf128_mul(cw, eq_zw[tm->h]));
        }
    }
    free(eq_zw);
    free(w_con);
    gf128_t ww_rhs = gf128_zero();
    for (int l = 0; l < 8; l++) {
        ww_rhs = gf128_add(ww_rhs, gf128_mul(c_sub[l],     hdr->M_sub_claim[l]));
        ww_rhs = gf128_add(ww_rhs, gf128_mul(c_sub[8 + l], hdr->O_sub_claim[l]));
    }
    if (!gf128_eq(ww_claim, ww_rhs)) { *err_code = 30; return 0; }
    qg_fs_absorb(&fs, hdr->M_sub_claim, sizeof(hdr->M_sub_claim));
    qg_fs_absorb(&fs, hdr->O_sub_claim, sizeof(hdr->O_sub_claim));

    /* 4. Ring-Switching Checks (A, B, C) */
    gf128_t eta = qg_fs_squeeze_gf128(&fs, 200);
    gf128_t rho = qg_fs_squeeze_gf128(&fs, 201);
    gf128_t xi  = qg_fs_squeeze_gf128(&fs, 202);
    gf128_t a_st[12], d_st[12], eta_pow[21];
    compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    gf128_t eq_c[64], W_mix_p[64], W_mix_q[64], eq_hi_tab[N_HH];
    gf128_build_eq_table_lsb(z_zc, LOG_CELLS, eq_c);
    compute_grostl_wmix(eq_c, W_mix_p);
    compute_grostl_q_wmix(eq_c, W_mix_q);
    gf128_build_eq_table_lsb(z_zc + LOG_CELLS + 7, LOG_HH, eq_hi_tab);

    gf128_t S_q = gf128_zero();
    if (sys->has_q512) {
        for (int hh = sys->B_q_start; hh < (int)(N_HH - 2); hh++) S_q = gf128_add(S_q, eq_hi_tab[hh]);
    }
    gf128_t S_p = gf128_add(gf128_one(), S_q);

    gf128_t y_batch_A = gf128_mul(eta_pow[20], g_iota_0xa5);
    for (int r = 0; r < N_ROUNDS; r++) {
        gf128_t rcp = gf128_zero(), rcq = gf128_zero();
        for (int col = 0; col < 8; col++) {
            rcp = gf128_add(rcp, gf128_mul(eq_c[8 * col], iota8_gf128((uint8_t)((col << 4) ^ r))));
            for (int k = 0; k < 7; k++) rcq = gf128_add(rcq, gf128_mul(eq_c[8 * col + k], iota8_gf128(0xFFu)));
            rcq = gf128_add(rcq, gf128_mul(eq_c[8 * col + 7], iota8_gf128((uint8_t)(0xFFu ^ (col << 4) ^ r))));
        }
        gf128_t rc_tot = gf128_add(gf128_mul(S_p, rcp), gf128_mul(S_q, rcq));
        gf128_t x_adj = gf128_add(hdr->X_claim[r], rc_tot);
        if (r > 0) x_adj = gf128_add(x_adj, g_iota_0xa5);
        y_batch_A = gf128_add(y_batch_A, gf128_mul(eta_pow[r], x_adj));
        y_batch_A = gf128_add(y_batch_A, gf128_mul(eta_pow[10 + r], hdr->Y_claim[r]));
    }
    gf128_t rho_pow[16]; rho_pow[0] = gf128_one();
    for (int k = 1; k < 16; k++) rho_pow[k] = gf128_mul(rho_pow[k - 1], rho);
    gf128_t y_batch_B = gf128_zero();
    for (int l = 0; l < 8; l++) {
        y_batch_B = gf128_add(y_batch_B, gf128_mul(rho_pow[l],     hdr->M_sub_claim[l]));
        y_batch_B = gf128_add(y_batch_B, gf128_mul(rho_pow[8 + l], hdr->O_sub_claim[l]));
    }
    gf128_t xi_pow[5]; xi_pow[0] = gf128_one();
    for (int k = 1; k < 5; k++) xi_pow[k] = gf128_mul(xi_pow[k - 1], xi);
    gf128_t y_batch_C = gf128_zero();
    for (int k = 0; k < 5; k++) y_batch_C = gf128_add(y_batch_C, gf128_mul(xi_pow[k], hdr->add_claims[k]));

    gf128_t eq_lo_A[128], eq_lo_B[128], eq_lo_C[128];
    gf128_build_eq_table_lsb(z_zc + LOG_CELLS, 7, eq_lo_A);
    gf128_build_eq_table_lsb(z_w,              7, eq_lo_B);
    gf128_build_eq_table_lsb(z_add + 6,        7, eq_lo_C);
    gf128_t chk_A = gf128_zero(), chk_B = gf128_zero(), chk_C = gf128_zero();
    for (int u = 0; u < 128; u++) {
        chk_A = gf128_add(chk_A, gf128_mul(hdr->s_partial_A[u], eq_lo_A[u]));
        chk_B = gf128_add(chk_B, gf128_mul(hdr->s_partial_B[u], eq_lo_B[u]));
        chk_C = gf128_add(chk_C, gf128_mul(hdr->s_partial_C[u], eq_lo_C[u]));
    }
    if (!gf128_eq(chk_A, y_batch_A) || !gf128_eq(chk_B, y_batch_B) || !gf128_eq(chk_C, y_batch_C)) {
        *err_code = 31; return 0;
    }

    qg_fs_absorb(&fs, hdr->s_partial_A, sizeof(hdr->s_partial_A));
    qg_fs_absorb(&fs, hdr->s_partial_B, sizeof(hdr->s_partial_B));
    qg_fs_absorb(&fs, hdr->s_partial_C, sizeof(hdr->s_partial_C));
    gf128_t alpha = qg_fs_squeeze_gf128(&fs, 210);
    gf128_t mu    = qg_fs_squeeze_gf128(&fs, 211), mu2 = gf128_sq(mu);

    gf128_t c_frob[128], q_w[128]; c_frob[0] = gf128_one();
    for (int k = 1; k < 128; k++) c_frob[k] = gf128_mul(c_frob[k - 1], alpha);
    for (int w = 0; w < 128; w++) {
        gf128_t acc = gf128_zero();
        for (int k = 0; k < 128; k++) acc = gf128_add(acc, gf128_mul(c_frob[k], g_frob_pow[w][k]));
        q_w[w] = acc;
    }
    gf128_t y_rs_A = gf128_zero(), y_rs_B = gf128_zero(), y_rs_C = gf128_zero();
    for (int w = 0; w < 128; w++) {
        gf128_t sa = gf128_zero(), sb = gf128_zero(), sc = gf128_zero();
        for (int u = 0; u < 128; u++) {
            if ((hdr->s_partial_A[u].w[w >> 5] >> (w & 31)) & 1u) sa = gf128_add(sa, g_beta[u]);
            if ((hdr->s_partial_B[u].w[w >> 5] >> (w & 31)) & 1u) sb = gf128_add(sb, g_beta[u]);
            if ((hdr->s_partial_C[u].w[w >> 5] >> (w & 31)) & 1u) sc = gf128_add(sc, g_beta[u]);
        }
        y_rs_A = gf128_add(y_rs_A, gf128_mul(sa, q_w[w]));
        y_rs_B = gf128_add(y_rs_B, gf128_mul(sb, q_w[w]));
        y_rs_C = gf128_add(y_rs_C, gf128_mul(sc, q_w[w]));
    }
    gf128_t wclaim = gf128_add(y_rs_A, gf128_add(gf128_mul(mu, y_rs_B), gf128_mul(mu2, y_rs_C)));
    gf128_t z_open[LOG_OUTER];
    for (int r = 0; r < LOG_OUTER; r++) {
        gf128_t s0 = hdr->wsc_s0[r], s1 = hdr->wsc_s1[r], s2 = hdr->wsc_s2[r];
        if (!gf128_eq(gf128_add(s0, s1), wclaim)) { *err_code = 40 + r; return 0; }
        gf128_t msg[3] = { s0, s1, s2 }; qg_fs_absorb(&fs, msg, sizeof(msg));
        z_open[r] = qg_fs_squeeze_gf128(&fs, 300u + (uint32_t)r);
        wclaim = gf128_add(s0, gf128_add(gf128_mul(z_open[r], gf128_add(gf128_add(s0, s1), s2)), gf128_mul(gf128_sq(z_open[r]), s2)));
    }

    /* Succinct Frobenius Evaluation of E_eval[0..2] */
    const gf128_t *z_b = z_open + 0, *z_c = z_open + 3, *z_s = z_open + 9, *z_h = z_open + 11;
    gf128_t eq_zb[8], eq_zc[64], eq_zs[4], eq_zh[N_HH];
    gf128_build_eq_table_lsb(z_b, 3, eq_zb);
    gf128_build_eq_table_lsb(z_c, 6, eq_zc);
    gf128_build_eq_table_lsb(z_s, 2, eq_zs);
    gf128_build_eq_table_lsb(z_h, LOG_HH, eq_zh);

    gf128_t a_cur[12], d_cur[12], b1_cur[8], b2_cur[8], wmp_cur[64], wmq_cur[64];
    gf128_t zc_cur[6], zh_cur[LOG_HH], zwh_cur[LOG_HH], rho_cur[16], e_poly_cur[64];
    gf128_t xi_cur[5], eq_zi_cur[64], zv7_cur = z_add[13];
    memcpy(a_cur, a_st, sizeof(a_cur)); memcpy(d_cur, d_st, sizeof(d_cur));
    for (int b = 0; b < 8; b++) { b1_cur[b] = IOTA16_BASIS[b]; b2_cur[b] = g_omega_tilde[b]; }
    memcpy(wmp_cur, W_mix_p, sizeof(wmp_cur)); memcpy(wmq_cur, W_mix_q, sizeof(wmq_cur));
    memcpy(zc_cur, z_zc, sizeof(zc_cur));
    memcpy(zh_cur,  z_zc + LOG_CELLS + 7, sizeof(zh_cur));
    memcpy(zwh_cur, z_w + 7,              sizeof(zwh_cur));
    memcpy(rho_cur, rho_pow, sizeof(rho_cur));
    for (int i = 0; i < 64; i++) { gf128_t e = gf128_zero(); e.w[i >> 5] = 1u << (i & 31); e_poly_cur[i] = e; }
    memcpy(xi_cur, xi_pow, sizeof(xi_cur));
    gf128_build_eq_table_lsb(z_add, 6, eq_zi_cur);

    gf128_t E_eval_A[N_POLYS] = {0}, E_eval_B0 = gf128_zero(), E_eval_B2 = gf128_zero(), E_eval_C0 = gf128_zero();
    for (int k = 0; k < 128; k++) {
        gf128_t eq_hh_p = gf128_zero(), eq_hh_q = gf128_zero();
        if (!sys->has_q512) {
            eq_hh_p = gf128_one();
            for (int j = 0; j < LOG_HH; j++) eq_hh_p = gf128_mul(eq_hh_p, gf128_add(gf128_one(), gf128_add(zh_cur[j], z_h[j])));
        } else {
            gf128_t eq_zhk[N_HH]; gf128_build_eq_table_lsb(zh_cur, LOG_HH, eq_zhk);
            for (uint32_t hh = 0; hh < N_HH; hh++) {
                gf128_t prod = gf128_mul(eq_zhk[hh], eq_zh[hh]);
                if ((int)hh >= sys->B_q_start && (int)hh < (int)(N_HH - 2))
                    eq_hh_q = gf128_add(eq_hh_q, prod);
                else
                    eq_hh_p = gf128_add(eq_hh_p, prod);
            }
        }
        gf128_t eq_hh_tot = gf128_add(eq_hh_p, eq_hh_q);
        gf128_t C1 = gf128_one();
        for (int j = 0; j < 6; j++) C1 = gf128_mul(C1, gf128_add(gf128_one(), gf128_add(zc_cur[j], z_c[j])));
        gf128_t C2p = gf128_zero(), C2q = gf128_zero();
        for (int c = 0; c < 64; c++) {
            C2p = gf128_add(C2p, gf128_mul(eq_zc[c], wmp_cur[c]));
            if (sys->has_q512) C2q = gf128_add(C2q, gf128_mul(eq_zc[c], wmq_cur[c]));
        }
        gf128_t B1 = gf128_zero(), B2 = gf128_zero();
        for (int b = 0; b < 8; b++) { B1 = gf128_add(B1, gf128_mul(eq_zb[b], b1_cur[b])); B2 = gf128_add(B2, gf128_mul(eq_zb[b], b2_cur[b])); }
        gf128_t BC1 = gf128_mul(c_frob[k], gf128_mul(eq_hh_tot, gf128_mul(B1, C1)));
        gf128_t C2_comb = sys->has_q512 ? gf128_add(gf128_mul(eq_hh_p, C2p), gf128_mul(eq_hh_q, C2q)) : gf128_mul(eq_hh_p, C2p);
        gf128_t BC2 = gf128_mul(c_frob[k], gf128_mul(B2, C2_comb));
        for (int m = 0; m < N_POLYS; m++) {
            gf128_t Am = gf128_zero(), Dm = gf128_zero();
            for (int s = 0; s < 4; s++) { Am = gf128_add(Am, gf128_mul(eq_zs[s], a_cur[4*m+s])); Dm = gf128_add(Dm, gf128_mul(eq_zs[s], d_cur[4*m+s])); }
            E_eval_A[m] = gf128_add(E_eval_A[m], gf128_add(gf128_mul(Am, BC1), gf128_mul(Dm, BC2)));
        }

        /* Claim B (16 sublanes) — hoist bsum[8] out of sub=0..7 (8x fewer muls!) */
        gf128_t eq_wh = gf128_one();
        for (int j = 0; j < LOG_HH; j++) eq_wh = gf128_mul(eq_wh, gf128_add(gf128_one(), gf128_add(zwh_cur[j], z_h[j])));
        gf128_t bsum[8];
        for (int by = 0; by < 8; by++) {
            gf128_t bs = gf128_zero();
            for (int b = 0; b < 8; b++) bs = gf128_add(bs, gf128_mul(eq_zb[b], e_poly_cur[8 * by + b]));
            bsum[by] = bs;
        }
        gf128_t sum_m = gf128_zero(), sum_o = gf128_zero();
        for (int sub = 0; sub < 8; sub++) {
            gf128_t inner = gf128_zero();
            for (int by = 0; by < 8; by++) inner = gf128_add(inner, gf128_mul(eq_zc[8 * sub + by], bsum[by]));
            sum_m = gf128_add(sum_m, gf128_mul(rho_cur[sub],     inner));
            sum_o = gf128_add(sum_o, gf128_mul(rho_cur[8 + sub], inner));
        }
        gf128_t cwh = gf128_mul(c_frob[k], eq_wh);
        E_eval_B0 = gf128_add(E_eval_B0, gf128_mul(cwh, gf128_mul(eq_zs[0], sum_m)));
        E_eval_B2 = gf128_add(E_eval_B2, gf128_mul(cwh, gf128_mul(eq_zs[3], sum_o)));

        /* Claim C (5 adder bit claims on hh = N_HH - 2, N_HH - 1, state s = 0, cells 0..31) — factored xi_cur! */
        gf128_t eh_c = gf128_add(gf128_mul(gf128_add(gf128_one(), zv7_cur), eq_zh[N_HH - 2]),
                                 gf128_mul(zv7_cur,                         eq_zh[N_HH - 1]));
        gf128_t s0 = gf128_zero(), s1 = gf128_zero(), s2 = gf128_zero(), s3 = gf128_zero(), s4 = gf128_zero();
        for (int c = 0; c < 8; c++) {
            gf128_t bt = gf128_zero(), bprev = gf128_zero();
            for (int b = 0; b < 8; b++) {
                int i = (c << 3) | b;
                bt = gf128_add(bt, gf128_mul(eq_zb[b], eq_zi_cur[i]));
                if (i > 0) bprev = gf128_add(bprev, gf128_mul(eq_zb[b], eq_zi_cur[i - 1]));
            }
            s0 = gf128_add(s0, gf128_mul(eq_zc[ 0 + c], bt));
            s1 = gf128_add(s1, gf128_mul(eq_zc[ 8 + c], bt));
            s2 = gf128_add(s2, gf128_mul(eq_zc[16 + c], bt));
            s3 = gf128_add(s3, gf128_mul(eq_zc[16 + c], bprev));
            s4 = gf128_add(s4, gf128_mul(eq_zc[24 + c], bt));
        }
        gf128_t sum_c = gf128_add(gf128_add(gf128_mul(xi_cur[0], s0), gf128_mul(xi_cur[1], s1)),
                                  gf128_add(gf128_add(gf128_mul(xi_cur[2], s2), gf128_mul(xi_cur[3], s3)), gf128_mul(xi_cur[4], s4)));
        E_eval_C0 = gf128_add(E_eval_C0, gf128_mul(c_frob[k], gf128_mul(eh_c, gf128_mul(eq_zs[0], sum_c))));

        /* Frobenius square */
        for (int i = 0; i < 12; i++) { a_cur[i] = gf128_sq(a_cur[i]); d_cur[i] = gf128_sq(d_cur[i]); }
        for (int i = 0; i < 8; i++)  { b1_cur[i] = gf128_sq(b1_cur[i]); b2_cur[i] = gf128_sq(b2_cur[i]); }
        for (int i = 0; i < 64; i++) {
            wmp_cur[i] = gf128_sq(wmp_cur[i]);
            if (sys->has_q512) wmq_cur[i] = gf128_sq(wmq_cur[i]);
            e_poly_cur[i] = gf128_sq(e_poly_cur[i]);
            eq_zi_cur[i] = gf128_sq(eq_zi_cur[i]);
        }
        for (int i = 0; i < 6; i++)  zc_cur[i] = gf128_sq(zc_cur[i]);
        for (int i = 0; i < LOG_HH; i++) { zh_cur[i] = gf128_sq(zh_cur[i]); zwh_cur[i] = gf128_sq(zwh_cur[i]); }
        for (int i = 0; i < 16; i++) rho_cur[i] = gf128_sq(rho_cur[i]);
        for (int i = 0; i < 5; i++)  xi_cur[i] = gf128_sq(xi_cur[i]);
        zv7_cur = gf128_sq(zv7_cur);
    }
    gf128_t E0 = gf128_add(E_eval_A[0], gf128_add(gf128_mul(mu, E_eval_B0), gf128_mul(mu2, E_eval_C0)));
    gf128_t E1 = E_eval_A[1];
    gf128_t E2 = gf128_add(E_eval_A[2], gf128_mul(mu, E_eval_B2));
    gf128_t w_rhs = gf128_add(gf128_mul(hdr->t_claim[0], E0), gf128_add(gf128_mul(hdr->t_claim[1], E1), gf128_mul(hdr->t_claim[2], E2)));
    if (!gf128_eq(wclaim, w_rhs)) { *err_code = 60; return 0; }

    /* 5. Coupled FRI Sumcheck + Final Fold Check + PoW + Query Index Derivation */
    qg_fs_absorb(&fs, hdr->t_claim, sizeof(hdr->t_claim));
    gf128_t lam = qg_fs_squeeze_gf128(&fs, 400), lam2 = gf128_sq(lam);
    gf128_t fclaim = gf128_add(hdr->t_claim[0], gf128_add(gf128_mul(lam, hdr->t_claim[1]), gf128_mul(lam2, hdr->t_claim[2])));
    gf128_t z_fri[LOG_K];
    int fri_root_idx = 0;
    for (int i = 0; i < LOG_K; i++) {
        gf128_t s0 = hdr->fsc_s0[i], s1 = hdr->fsc_s1[i], s2 = hdr->fsc_s2[i];
        if (!gf128_eq(gf128_add(s0, s1), fclaim)) { *err_code = 70 + i; return 0; }
        gf128_t msg[3] = { s0, s1, s2 }; qg_fs_absorb(&fs, msg, sizeof(msg));
        z_fri[i] = qg_fs_squeeze_gf128(&fs, 500u + (uint32_t)i);
        fclaim = gf128_add(s0, gf128_add(gf128_mul(z_fri[i], gf128_add(gf128_add(s0, s1), s2)), gf128_mul(gf128_sq(z_fri[i]), s2)));
        if ((i % 2 == 0) && fri_root_idx < FRI_COMMIT_ROUNDS)
            qg_fs_absorb(&fs, hdr->fri_roots[fri_root_idx++], 32);
    }
    qg_fs_absorb(&fs, hdr->F9, sizeof(hdr->F9));

    gf128_t f_cur[N_F9]; memcpy(f_cur, hdr->F9, sizeof(f_cur));
    uint32_t cur_len = N_F9;
    for (int ri = 9; ri < LOG_K; ri++) {
        cur_len >>= 1;
        for (uint32_t m = 0; m < cur_len; m++)
            f_cur[m] = fri_fold_pair_scalar(f_cur[2 * m], f_cur[2 * m + 1], ri, m, z_fri[ri]);
    }
    gf128_t c_final = f_cur[0];
    for (uint32_t k = 1; k < (1u << LOG_RATE); k++)
        if (!gf128_eq(f_cur[k], c_final)) { *err_code = 85; return 0; }

    const gf128_t *z_col = z_open + LOG_INTERLEAVE;
    gf128_t eq_col_fri = gf128_one();
    for (int i = 0; i < LOG_K; i++) eq_col_fri = gf128_mul(eq_col_fri, gf128_add(gf128_one(), gf128_add(z_col[i], z_fri[i])));
    if (!gf128_eq(fclaim, gf128_mul(c_final, eq_col_fri))) { *err_code = 86; return 0; }

    uint8_t pow_rate[32]; memcpy(pow_rate, fs.st, 32);
    if (hdr->pow_bits > 0) {
        if (!qg_verify_pow(pow_rate, hdr->pow_nonce, hdr->pow_bits)) { *err_code = 87; return 0; }
        qg_fs_absorb(&fs, &hdr->pow_nonce, sizeof(uint64_t));
    }

    if (out_ch) {
        out_ch->lam = lam; out_ch->lam2 = lam2;
        gf128_build_eq_table_lsb(z_open, LOG_INTERLEAVE, out_ch->eq_row);
        memcpy(out_ch->z_fri, z_fri, sizeof(z_fri));
        memcpy(out_ch->pow_fs_rate, pow_rate, 32);
        for (int q = 0; q < hdr->n_queries; q++)
            out_ch->query_indices[q] = qg_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
    }
    *err_code = 0; return 1;
}

static int qg_stark_verify_full(
    const qg_lin_sys_t *sys, const uint8_t expected_pub_digest[32],
    const qg_stark_proof_t *pf, int *err_code
) {
    qg_derived_chal_t ch;
    if (!qg_verify_alg_header(sys, expected_pub_digest, &pf->hdr, &ch, err_code)) return 0;

    for (int q = 0; q < pf->hdr.n_queries; q++) {
        uint32_t expected_idx = ch.query_indices[q];
        const qg_query_t *qr = &pf->queries[q];
        if (qr->leaf_idx0 != expected_idx) { *err_code = 90; return 0; }
        uint8_t lh[32]; qg_hash_leaf0_poly_scalar(qr->leaf0_poly, lh);
        if (!qg_verify_merkle_32(lh, expected_idx, qr->path0, LOG_RS - 1, pf->hdr.commit_root)) { *err_code = 91; return 0; }

        gf128_t f0_ev = qg_combine_leaf0_poly_pt(qr->leaf0_poly, 0, ch.lam, ch.lam2, ch.eq_row);
        gf128_t f0_od = qg_combine_leaf0_poly_pt(qr->leaf0_poly, 1, ch.lam, ch.lam2, ch.eq_row);
        gf128_t cur_val = fri_fold_pair_scalar(f0_ev, f0_od, 0, expected_idx, ch.z_fri[0]);
        uint32_t cur_idx = expected_idx;

        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = cur_idx >> 2, pos = cur_idx & 3u;
            uint8_t flh[32]; qg_p512_mmo_32((const uint8_t *)qr->fri_leaf[r], flh);
            if (!qg_verify_merkle_32(flh, grp, qr->fri_path[r], FRI_DEPTH[r], pf->hdr.fri_roots[r])) { *err_code = 92 + r; return 0; }
            if (!gf128_eq(qr->fri_leaf[r][pos], cur_val)) { *err_code = 96 + r; return 0; }
            int ri1 = 2 * r + 1, ri2 = 2 * r + 2;
            gf128_t m0 = fri_fold_pair_scalar(qr->fri_leaf[r][0], qr->fri_leaf[r][1], ri1, 2 * grp + 0, ch.z_fri[ri1]);
            gf128_t m1 = fri_fold_pair_scalar(qr->fri_leaf[r][2], qr->fri_leaf[r][3], ri1, 2 * grp + 1, ch.z_fri[ri1]);
            cur_val = fri_fold_pair_scalar(m0, m1, ri2, grp, ch.z_fri[ri2]);
            cur_idx = grp;
        }
        if (!gf128_eq(cur_val, pf->hdr.F9[cur_idx])) { *err_code = 100; return 0; }
    }
    *err_code = 0; return 1;
}

#endif /* QG_STARK_ENGINE_H */
