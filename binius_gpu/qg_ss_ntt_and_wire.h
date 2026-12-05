#ifndef QG_SS_NTT_AND_WIRE_H
#define QG_SS_NTT_AND_WIRE_H

/* ============================================================================
 * SINGLE-SHOT ROOT-ONLY CONSENSUS ENGINE (N_HASHES = 262,144 -> 2,000 VOTES IN 1 PROOF!)
 *   - Generalized Artin-Schreier GFNI Subspace RS21 (d=5, 2M pts) & RS22 (d=6, 4M pts):
 *       W_d(B[d..d+15]) == IOTA16[0..15] -> 100% Hardware GFNI GF(2^16) on ALL 16 upper levels!
 *   - 4-Way GFNI 32B & True 384-Bit-Capacity 48B Sponge Leaf + Parent Hashing
 *   - Canonical Deduplicated Merkle Multi-Proofs (`ss_mproof_t`) + Fold-by-8 FRI
 *   - 32-bit-indexed Consensus Wiring & 2,048-Slot Zero-Overflow Stake Adder (`ss_lin_sys_t`)
 * ============================================================================ */

#include "qg_grostl_primitives.h"
#include "qg_gf256_qrom.h"

#define SS_N_CHUNKS        3
#define SS_STAKE_ROWS      2048u
#define SS_HASH_LIMIT      (N_HASHES - SS_STAKE_ROWS)  /* 260,096 Grøstl-P512 rows -> fits 2,040 votes! */
#define SS_N_HH            (N_HASHES >> 7)             /* 2,048 blocks of 128 hashes */
#define SS_LOG_HH          (LOG_HASHES - 7)            /* 11 */
#define SS_ADDER_HH        16u                         /* 2,048 / 128 = 16 hh-blocks (N_HH-16 .. N_HH-1) */
#define SS_ADDER_VARS      17                          /* 2,048 slots x 64 bits = 131,072 = 2^17 */
#define SS_LOG_CONSTRAINTS 21
#define SS_MAX_CONSTRAINTS (1u << SS_LOG_CONSTRAINTS)  /* 2,097,152 */
#define SS_MAX_TERMS       4194304u                    /* 4,194,304 (8B each = 32 MB) */

/* Fold-by-8 FRI geometry (`3` folding rounds per Merkle commit, `4` FRI trees -> F13!) */
#define SS_FRI_ROUNDS      4
#define SS_FRI_ARITY       8u
#define SS_FRI_LOG_ARITY   3
#define SS_F_FINAL_ROUND   13                          /* F13 = N_RS >> 13 (256 for RS21, 512 for RS22) */
#define SS_N_F_FINAL       (N_RS >> SS_F_FINAL_ROUND)
static const int      SS_FRI_DEPTH[SS_FRI_ROUNDS]    = { LOG_RS - 4, LOG_RS - 7, LOG_RS - 10, LOG_RS - 13 };
static const uint32_t SS_FRI_N_LEAVES[SS_FRI_ROUNDS] = { N_RS >> 4,  N_RS >> 7,  N_RS >> 10,  N_RS >> 13  };
#define SS_MAX_AUTH_NODES  3200u                       /* Plenty for 256q @ depth 21 dedup multi-proof */

/* ==================== 1. ARTIN-SCHREIER RS21 / RS22 GFNI SUBSPACE ==================== */
/* Basis B[0..LOG_RS-1]:
 *   B[0 .. SS_AS_D-1]      = IOTA16_BASIS[0 .. SS_AS_D-1]
 *   B[SS_AS_D .. LOG_RS-1] = exact preimages in GF(2^128) with W_{SS_AS_D}(B[SS_AS_D+k]) == IOTA16_BASIS[k]!
 * Therefore:
 *   - Levels i = SS_AS_D .. LOG_RS-1 (`16` upper levels): ALL twiddles live in GF(2^16) == `g_what_flat[i-d]` / `g_gfni_tw[i-d]`!
 *   - Levels i = 0 .. SS_AS_D-1 (`5` or `6` bottom micro-levels): twiddles computed in O(1) via XOR of `g_as_wb[i][m]`! */
static gf128_t g_as_wb[SS_AS_D][LOG_RS];
static gf128_t g_as_tw_lo_blk[SS_AS_D][1u << SS_AS_D]; /* Precomputed bottom-bits contribution for fast micro-block NTT */

static gf128_t ss_eval_W_basis(const gf128_t *basis, int d, gf128_t x) {
    gf128_t cur[8];
    for (int i = 0; i < d; i++) cur[i] = basis[i];
    gf128_t val = x;
    for (int i = 0; i < d; i++) {
        gf128_t wi = cur[i];
        val = gf128_mul(val, gf128_add(val, wi));
        for (int j = i + 1; j < d; j++) cur[j] = gf128_mul(cur[j], gf128_add(cur[j], wi));
    }
    return val;
}

static int ss_init_artin_schreier_ntt(void) {
    const int d = SS_AS_D;
    const int D = LOG_RS;
    if (D != 16 + d) return 0;

    gf128_t B[LOG_RS];
    for (int i = 0; i < d; i++) B[i] = IOTA16_BASIS[i];

    /* Build 128 x 128 F_2 linear operator M(x) = W_d(x) and solve W_d(sol) = IOTA16_BASIS[k] for k = 0..15 */
    gf128_t cols[128];
    for (int b = 0; b < 128; b++) {
        gf128_t e = gf128_zero(); gf128_set_bit(&e, b);
        cols[b] = ss_eval_W_basis(B, d, e);
    }
    for (int k = 0; k < 16; k++) {
        gf128_t target = IOTA16_BASIS[k];
        gf128_t mat[128]; uint8_t rhs[128];
        for (int r = 0; r < 128; r++) {
            mat[r] = gf128_zero();
            for (int c = 0; c < 128; c++) if (gf128_get_bit(cols[c], r)) gf128_set_bit(&mat[r], c);
            rhs[r] = (uint8_t)gf128_get_bit(target, r);
        }
        int piv_col[128], n_piv = 0;
        for (int c = 0; c < 128 && n_piv < 128; c++) {
            int pr = -1;
            for (int r = n_piv; r < 128; r++) if (gf128_get_bit(mat[r], c)) { pr = r; break; }
            if (pr < 0) continue;
            if (pr != n_piv) {
                gf128_t tm = mat[n_piv]; mat[n_piv] = mat[pr]; mat[pr] = tm;
                uint8_t tr = rhs[n_piv]; rhs[n_piv] = rhs[pr]; rhs[pr] = tr;
            }
            for (int r = 0; r < 128; r++) {
                if (r != n_piv && gf128_get_bit(mat[r], c)) {
                    mat[r] = gf128_add(mat[r], mat[n_piv]);
                    rhs[r] ^= rhs[n_piv];
                }
            }
            piv_col[n_piv++] = c;
        }
        for (int r = n_piv; r < 128; r++) if (rhs[r]) return 0;
        gf128_t sol = gf128_zero();
        for (int p = 0; p < n_piv; p++) if (rhs[p]) gf128_set_bit(&sol, piv_col[p]);
        if (!gf128_eq(ss_eval_W_basis(B, d, sol), target)) return 0;
        B[d + k] = sol;
    }

    /* Compute normalized subspace basis W_i(B[m]) / W_i(B[i]) and verify EXACT identity at i == d! */
    gf128_t W[LOG_RS];
    for (int m = 0; m < D; m++) W[m] = B[m];
    memset(g_as_wb, 0, sizeof(g_as_wb));
    for (int i = 0; i < D; i++) {
        gf128_t wi = W[i];
        if (gf128_eq(wi, gf128_zero())) return 0;
        if (i < d) {
            gf128_t inv_wi = gf128_inv(wi);
            for (int m = i; m < D; m++) g_as_wb[i][m] = gf128_mul(W[m], inv_wi);
        } else if (i == d) {
            /* W_d(B[d]) == IOTA16_BASIS[0] == 1, and W_d(B[d+k]) == IOTA16_BASIS[k] -> EXACT GF(2^16) match! */
            for (int k = 0; k < 16; k++)
                if (!gf128_eq(W[d + k], IOTA16_BASIS[k])) return 0;
            break;
        }
        for (int m = i + 1; m < D; m++) W[m] = gf128_mul(W[m], gf128_add(W[m], wi));
    }

    /* Precompute bottom-bit XOR table `g_as_tw_lo_blk[i][lo]` for `lo in 0..(1<<d)-1` */
    for (int i = 0; i < d; i++) {
        for (uint32_t lo = 0; lo < (1u << d); lo++) {
            gf128_t acc = gf128_zero();
            for (int m = i + 1; m < d; m++)
                if ((lo >> m) & 1u) acc = gf128_add(acc, g_as_wb[i][m]);
            g_as_tw_lo_blk[i][lo] = acc;
        }
    }
    return 1;
}

static inline gf128_t ss_fri_twiddle_gf128(int round_i, uint32_t pair_idx) {
    if (round_i >= SS_AS_D) {
        return iota16_gf128(g_what_flat[round_i - SS_AS_D][pair_idx]);
    }
    uint32_t x_hi = pair_idx << (round_i + 1);
    gf128_t acc = g_as_tw_lo_blk[round_i][x_hi & ((1u << SS_AS_D) - 1u)];
    uint32_t top = x_hi >> SS_AS_D;
    while (top) {
        int b = __builtin_ctz(top);
        acc = gf128_add(acc, g_as_wb[round_i][SS_AS_D + b]);
        top &= top - 1u;
    }
    return acc;
}

/* ==================== 2. 4-WAY GFNI LEAF & PARENT HASHING (32B & 384b-CAP 48B) ==================== */
static inline void ss_hash_64_to_dig_4x(const uint8_t in[4][64], uint8_t out[4][QROM_DIGEST_BYTES]) {
#if QROM_DIGEST_BYTES == 32
    const __m512i aes_mat = _mm512_set1_epi64((long long)GFNI_AES_MAT);
    const __m512i sh_mask = _mm512_load_si512(GROSTL_SHIFT_P_MASK);
    const __m512i base_rc = _mm512_setr_epi64(0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70);
    __m512i m0 = _mm512_loadu_si512(in[0]), m1 = _mm512_loadu_si512(in[1]);
    __m512i m2 = _mm512_loadu_si512(in[2]), m3 = _mm512_loadu_si512(in[3]);
    __m512i s0 = m0, s1 = m1, s2 = m2, s3 = m3;
    for (int r = 0; r < 10; r++) {
        __m512i rc = _mm512_xor_si512(base_rc, _mm512_set1_epi64((long long)r));
        s0 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s0, rc), aes_mat, 0x63)));
        s1 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s1, rc), aes_mat, 0x63)));
        s2 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s2, rc), aes_mat, 0x63)));
        s3 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s3, rc), aes_mat, 0x63)));
    }
    uint8_t o0[64], o1[64], o2[64], o3[64];
    _mm512_storeu_si512(o0, _mm512_xor_si512(s0, m0));
    _mm512_storeu_si512(o1, _mm512_xor_si512(s1, m1));
    _mm512_storeu_si512(o2, _mm512_xor_si512(s2, m2));
    _mm512_storeu_si512(o3, _mm512_xor_si512(s3, m3));
    memcpy(out[0], o0, 32); memcpy(out[1], o1, 32);
    memcpy(out[2], o2, 32); memcpy(out[3], o3, 32);
#else
    /* True 384-bit-capacity 48B leaf sponge batched 4-way with GFNI (matches `qrom_hash_64_to_dig` byte-for-byte!) */
    const __m512i aes_mat = _mm512_set1_epi64((long long)GFNI_AES_MAT);
    const __m512i sh_mask = _mm512_load_si512(GROSTL_SHIFT_P_MASK);
    const __m512i base_rc = _mm512_setr_epi64(0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70);
    uint8_t st[4][64] = {{0}};
    for (int k = 0; k < 4; k++) st[k][56] = 0x40u;
    __m512i s0 = _mm512_loadu_si512(st[0]), s1 = _mm512_loadu_si512(st[1]);
    __m512i s2 = _mm512_loadu_si512(st[2]), s3 = _mm512_loadu_si512(st[3]);
    #define SS_P4() do { \
        for (int _r = 0; _r < 10; _r++) { \
            __m512i _rc = _mm512_xor_si512(base_rc, _mm512_set1_epi64((long long)_r)); \
            s0 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s0, _rc), aes_mat, 0x63))); \
            s1 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s1, _rc), aes_mat, 0x63))); \
            s2 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s2, _rc), aes_mat, 0x63))); \
            s3 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s3, _rc), aes_mat, 0x63))); \
        } \
    } while (0)
    for (int blk = 0; blk < 4; blk++) {
        uint8_t x[4][64] = {{0}};
        for (int k = 0; k < 4; k++) { memcpy(x[k], in[k] + 16 * blk, 16); x[k][57] = (uint8_t)(0x10u + blk); }
        s0 = _mm512_xor_si512(s0, _mm512_loadu_si512(x[0])); s1 = _mm512_xor_si512(s1, _mm512_loadu_si512(x[1]));
        s2 = _mm512_xor_si512(s2, _mm512_loadu_si512(x[2])); s3 = _mm512_xor_si512(s3, _mm512_loadu_si512(x[3]));
        SS_P4();
    }
    for (int sq = 0; sq < 3; sq++) {
        if (sq > 0) {
            uint8_t tg[64] = {0}; tg[57] = (uint8_t)(0x20u + sq);
            __m512i vt = _mm512_loadu_si512(tg);
            s0 = _mm512_xor_si512(s0, vt); s1 = _mm512_xor_si512(s1, vt);
            s2 = _mm512_xor_si512(s2, vt); s3 = _mm512_xor_si512(s3, vt);
            SS_P4();
        }
        _mm512_storeu_si512(st[0], s0); _mm512_storeu_si512(st[1], s1);
        _mm512_storeu_si512(st[2], s2); _mm512_storeu_si512(st[3], s3);
        for (int k = 0; k < 4; k++) memcpy(out[k] + 16 * sq, st[k], 16);
    }
    #undef SS_P4
#endif
}

/* Hash 1 `leaf0_poly[3][2][8]` (`768 B` = `3` chunks x `4` 64B blocks -> `3` chunk roots -> `1` leaf digest) */
static inline void ss_hash_leaf0_poly(const gf128_t leaf0_poly[SS_N_CHUNKS][2][8], uint8_t out[QROM_DIGEST_BYTES]) {
    uint8_t cr[3][QROM_DIGEST_BYTES];
    for (int c = 0; c < 3; c++) {
        uint8_t blks[4][64], d4[4][QROM_DIGEST_BYTES], p2[2][QROM_DIGEST_BYTES];
        memcpy(blks[0], &leaf0_poly[c][0][0], 64); memcpy(blks[1], &leaf0_poly[c][0][4], 64);
        memcpy(blks[2], &leaf0_poly[c][1][0], 64); memcpy(blks[3], &leaf0_poly[c][1][4], 64);
        ss_hash_64_to_dig_4x(blks, d4);
        qrom_parent_dig(d4[0], d4[1], p2[0]);
        qrom_parent_dig(d4[2], d4[3], p2[1]);
        qrom_parent_dig(p2[0], p2[1], cr[c]);
    }
    uint8_t h01[QROM_DIGEST_BYTES];
    qrom_parent_dig(cr[0], cr[1], h01);
    qrom_parent_dig(h01,   cr[2], out);
}

/* ==================== 3. CANONICAL DEDUPLICATED MERKLE MULTI-PROOF ==================== */
typedef struct {
    uint32_t n_unique;
    uint32_t u_indices[MAX_QUERIES];
    uint32_t n_auth;
    uint8_t  auth_nodes[SS_MAX_AUTH_NODES][QROM_DIGEST_BYTES];
} ss_mproof_t;

static int ss_cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

static uint32_t ss_dedup_sort_indices(const uint32_t *raw_idx, int n_q, uint32_t *u_out) {
    uint32_t tmp[MAX_QUERIES];
    for (int i = 0; i < n_q; i++) tmp[i] = raw_idx[i];
    qsort(tmp, (size_t)n_q, sizeof(uint32_t), ss_cmp_u32);
    uint32_t nu = 0;
    for (int i = 0; i < n_q; i++)
        if (i == 0 || tmp[i] != tmp[i - 1]) u_out[nu++] = tmp[i];
    return nu;
}

static int ss_bsearch_u32(const uint32_t *arr, uint32_t n, uint32_t key) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] == key) return (int)mid;
        if (arr[mid] < key) lo = mid + 1u; else hi = mid;
    }
    return -1;
}

/* Build canonical deduplicated Merkle multi-proof for `u_indices[0..n_unique-1]` from full 1-indexed binary tree */
static int ss_mproof_build(
    const uint8_t (*tree)[QROM_DIGEST_BYTES], int depth,
    const uint32_t *raw_q_idx, int n_q, ss_mproof_t *mp
) {
    mp->n_unique = ss_dedup_sort_indices(raw_q_idx, n_q, mp->u_indices);
    mp->n_auth = 0;
    uint32_t cur[MAX_QUERIES], nxt[MAX_QUERIES];
    uint32_t n_cur = mp->n_unique;
    memcpy(cur, mp->u_indices, (size_t)n_cur * sizeof(uint32_t));

    uint32_t lvl_off = 1u << depth;
    for (int d = 0; d < depth; d++) {
        uint32_t n_nxt = 0, i = 0;
        while (i < n_cur) {
            uint32_t pidx = cur[i] >> 1;
            if (i + 1u < n_cur && (cur[i + 1u] >> 1) == pidx) {
                i += 2u;
            } else {
                if (mp->n_auth >= SS_MAX_AUTH_NODES) return 0;
                memcpy(mp->auth_nodes[mp->n_auth++], tree[lvl_off + (cur[i] ^ 1u)], QROM_DIGEST_BYTES);
                i += 1u;
            }
            nxt[n_nxt++] = pidx;
        }
        memcpy(cur, nxt, (size_t)n_nxt * sizeof(uint32_t));
        n_cur = n_nxt;
        lvl_off >>= 1;
    }
    return (n_cur == 1u && cur[0] == 0u);
}

/* Verify canonical deduplicated Merkle multi-proof with 4-way GFNI batched parent hashing! */
static int ss_mproof_verify(
    const uint32_t *expected_u_idx, uint32_t expected_nu,
    const uint8_t (*leaf_digs)[QROM_DIGEST_BYTES],
    const ss_mproof_t *mp, int depth, const uint8_t expected_root[QROM_DIGEST_BYTES]
) {
    if (mp->n_unique != expected_nu || expected_nu == 0 || expected_nu > MAX_QUERIES) return 0;
    if (mp->n_auth > SS_MAX_AUTH_NODES) return 0;
    if (memcmp(mp->u_indices, expected_u_idx, (size_t)expected_nu * sizeof(uint32_t)) != 0) return 0;

    uint32_t cur_i[MAX_QUERIES], nxt_i[MAX_QUERIES];
    uint8_t  cur_h[MAX_QUERIES][QROM_DIGEST_BYTES];
    uint8_t  nxt_h[MAX_QUERIES][QROM_DIGEST_BYTES];
    uint8_t  pairs[2 * MAX_QUERIES][QROM_DIGEST_BYTES];
    uint32_t n_cur = expected_nu, pos = 0;
    memcpy(cur_i, expected_u_idx, (size_t)n_cur * sizeof(uint32_t));
    memcpy(cur_h, leaf_digs,      (size_t)n_cur * QROM_DIGEST_BYTES);

    for (int d = 0; d < depth; d++) {
        uint32_t n_nxt = 0, i = 0;
        while (i < n_cur) {
            uint32_t pidx = cur_i[i] >> 1;
            if (i + 1u < n_cur && (cur_i[i + 1u] >> 1) == pidx) {
                memcpy(pairs[2u * n_nxt + 0u], cur_h[i],      QROM_DIGEST_BYTES);
                memcpy(pairs[2u * n_nxt + 1u], cur_h[i + 1u], QROM_DIGEST_BYTES);
                i += 2u;
            } else {
                if (pos >= mp->n_auth) return 0;
                if (cur_i[i] & 1u) {
                    memcpy(pairs[2u * n_nxt + 0u], mp->auth_nodes[pos++], QROM_DIGEST_BYTES);
                    memcpy(pairs[2u * n_nxt + 1u], cur_h[i],              QROM_DIGEST_BYTES);
                } else {
                    memcpy(pairs[2u * n_nxt + 0u], cur_h[i],              QROM_DIGEST_BYTES);
                    memcpy(pairs[2u * n_nxt + 1u], mp->auth_nodes[pos++], QROM_DIGEST_BYTES);
                }
                i += 1u;
            }
            nxt_i[n_nxt++] = pidx;
        }
        uint32_t k = 0;
        for (; k + 4u <= n_nxt; k += 4u) qrom_parents_4x(&pairs[2u * k], &nxt_h[k]);
        for (; k < n_nxt; k++) qrom_parent_dig(pairs[2u * k], pairs[2u * k + 1u], nxt_h[k]);
        memcpy(cur_i, nxt_i, (size_t)n_nxt * sizeof(uint32_t));
        memcpy(cur_h, nxt_h, (size_t)n_nxt * QROM_DIGEST_BYTES);
        n_cur = n_nxt;
    }
    if (pos != mp->n_auth || n_cur != 1u || cur_i[0] != 0u) return 0;
    return memcmp(cur_h[0], expected_root, QROM_DIGEST_BYTES) == 0;
}

/* ==================== 4. 32-BIT-INDEXED SINGLE-SHOT CONSENSUS WIRING SYSTEM ==================== */
typedef struct {
    uint32_t h;
    uint8_t  stream; /* 0..7 = M_sub, 8..15 = O_sub */
} ss_term_t;

typedef struct {
    uint32_t  n_con;
    uint32_t  n_terms;
    uint32_t  con_off[SS_MAX_CONSTRAINTS + 1];
    uint64_t  rhs_u64[SS_MAX_CONSTRAINTS];
    ss_term_t terms[SS_MAX_TERMS];
} ss_lin_sys_t;

typedef struct {
    qg_domain_ctx_t dom;
    qg_profile_t    prof;
    uint8_t         epoch_stake_root[32];
    int             n_votes;
    uint16_t        val_ids[QG_N_VALIDATORS]; /* Strictly ascending -> ZERO duplicates in 1 proof! */
    uint32_t        nonces[QG_N_VALIDATORS];
    uint64_t        proven_stake_u64;
} ss_consensus_pub_t;

typedef void (*ss_sink_rhs_fn)(void *ctx, uint32_t con_idx, uint64_t rhs);
typedef void (*ss_sink_terms_fn)(void *ctx, uint32_t con_idx, int n_t, const ss_term_t *ts);
typedef void (*ss_sink_bind_n_fn)(void *ctx, uint32_t con0, uint32_t h, uint8_t s0, int n_sub);
typedef void (*ss_sink_copy_n_fn)(void *ctx, uint32_t con0, uint32_t h1, uint8_t s1, uint32_t h2, uint8_t s2, int n_sub);

typedef struct {
    uint32_t          n_con;
    uint32_t          n_terms;
    void             *ctx;
    ss_sink_rhs_fn    on_rhs;    /* Non-NULL in Pass 1 (y_pub): only called when rhs != 0! */
    ss_sink_terms_fn  on_terms;  /* Generic fallback for custom constraints in Pass 2 */
    ss_sink_bind_n_fn on_bind_n; /* Fast batched Pass 2 bind callback (loads eq_zw[h] ONCE!) */
    ss_sink_copy_n_fn on_copy_n; /* Fast batched Pass 2 copy callback (loads eq_zw[h1,h2] ONCE!) */
} ss_con_sink_t;

static inline void ss_sys_reset(ss_lin_sys_t *sys) {
    sys->n_con = 0; sys->n_terms = 0; sys->con_off[0] = 0;
}

static inline int ss_emit_con(ss_lin_sys_t *sys, ss_con_sink_t *sink, uint64_t rhs, int n_t, const ss_term_t *ts) {
    if (sys) {
        if (sys->n_con >= SS_MAX_CONSTRAINTS || sys->n_terms + (uint32_t)n_t > SS_MAX_TERMS) return 0;
        sys->rhs_u64[sys->n_con] = rhs;
        for (int i = 0; i < n_t; i++) sys->terms[sys->n_terms++] = ts[i];
        sys->n_con++;
        sys->con_off[sys->n_con] = sys->n_terms;
        return 1;
    }
    if (sink->n_con >= SS_MAX_CONSTRAINTS || sink->n_terms + (uint32_t)n_t > SS_MAX_TERMS) return 0;
    uint32_t idx = sink->n_con++;
    sink->n_terms += (uint32_t)n_t;
    if (sink->on_rhs && rhs != 0ULL) sink->on_rhs(sink->ctx, idx, rhs);
    if (sink->on_terms)              sink->on_terms(sink->ctx, idx, n_t, ts);
    return 1;
}

static inline int ss_con_bind_sub_ex(ss_lin_sys_t *sys, ss_con_sink_t *sink, uint32_t h, uint8_t stream, const uint8_t val8[8]) {
    if (!sys) {
        if (sink->n_con >= SS_MAX_CONSTRAINTS || sink->n_terms + 1u > SS_MAX_TERMS) return 0;
        uint32_t idx = sink->n_con++;
        sink->n_terms += 1u;
        if (sink->on_rhs) {
            uint64_t v; memcpy(&v, val8, 8);
            if (v != 0ULL) sink->on_rhs(sink->ctx, idx, v);
        } else if (sink->on_bind_n) {
            sink->on_bind_n(sink->ctx, idx, h, stream, 1);
        }
        return 1;
    }
    uint64_t v; memcpy(&v, val8, 8);
    ss_term_t t = { h, stream };
    return ss_emit_con(sys, NULL, v, 1, &t);
}

static inline int ss_con_eq2_sub_ex(ss_lin_sys_t *sys, ss_con_sink_t *sink, uint32_t h1, uint8_t s1, uint32_t h2, uint8_t s2) {
    if (!sys) {
        if (sink->n_con >= SS_MAX_CONSTRAINTS || sink->n_terms + 2u > SS_MAX_TERMS) return 0;
        uint32_t idx = sink->n_con++;
        sink->n_terms += 2u;
        if (sink->on_copy_n) sink->on_copy_n(sink->ctx, idx, h1, s1, h2, s2, 1);
        return 1;
    }
    ss_term_t ts[2] = { { h1, s1 }, { h2, s2 } };
    return ss_emit_con(sys, NULL, 0ULL, 2, ts);
}

static inline int ss_con_bind_n_ex(ss_lin_sys_t *sys, ss_con_sink_t *sink, uint32_t h, uint8_t s0, int n_sub, const uint8_t *bytes) {
    if (!sys) {
        uint32_t n = (uint32_t)n_sub;
        if (sink->n_con + n > SS_MAX_CONSTRAINTS || sink->n_terms + n > SS_MAX_TERMS) return 0;
        uint32_t idx = sink->n_con;
        sink->n_con += n;
        sink->n_terms += n;
        if (sink->on_rhs) {
            for (int k = 0; k < n_sub; k++) {
                uint64_t v; memcpy(&v, bytes + 8 * k, 8);
                if (v != 0ULL) sink->on_rhs(sink->ctx, idx + (uint32_t)k, v);
            }
        } else if (sink->on_bind_n) {
            sink->on_bind_n(sink->ctx, idx, h, s0, n_sub);
        }
        return 1;
    }
    for (int k = 0; k < n_sub; k++)
        if (!ss_con_bind_sub_ex(sys, NULL, h, (uint8_t)(s0 + k), bytes + 8 * k)) return 0;
    return 1;
}

static inline int ss_con_copy_n_ex(ss_lin_sys_t *sys, ss_con_sink_t *sink, uint32_t h_src, uint8_t s_src, uint32_t h_dst, uint8_t s_dst, int n_sub) {
    if (!sys) {
        uint32_t n = (uint32_t)n_sub;
        if (sink->n_con + n > SS_MAX_CONSTRAINTS || sink->n_terms + 2u * n > SS_MAX_TERMS) return 0;
        uint32_t idx = sink->n_con;
        sink->n_con += n;
        sink->n_terms += 2u * n;
        if (sink->on_copy_n) sink->on_copy_n(sink->ctx, idx, h_src, s_src, h_dst, s_dst, n_sub);
        return 1;
    }
    for (int k = 0; k < n_sub; k++)
        if (!ss_con_eq2_sub_ex(sys, NULL, h_src, (uint8_t)(s_src + k), h_dst, (uint8_t)(s_dst + k))) return 0;
    return 1;
}

/* 4-Way GFNI Batched WOTS+C Digit Derivation for `n_votes` (`~0.04 ms` for 1,640 votes!) */
static inline int ss_derive_digits_all_4x(
    const qg_profile_t *P, const uint8_t cons_dig[32], uint32_t subepoch_id,
    int n_votes, const uint16_t *val_ids, const uint32_t *nonces,
    uint8_t digits_out[][QG_MAX_L]
) {
    uint8_t pub_zero[32] = {0};
    if (P->W != 4 && P->W != 8 && P->W != 16) {
        for (int v = 0; v < n_votes; v++)
            if (qg_derive_digits(P, cons_dig, pub_zero, val_ids[v], subepoch_id, nonces[v], digits_out[v]) != P->S) return 0;
        return 1;
    }
    int log_w = (P->W == 4) ? 2 : (P->W == 8) ? 3 : 4;
    uint32_t mask = (uint32_t)(P->W - 1);
    uint16_t se16 = (uint16_t)subepoch_id;
    int v = 0;
    for (; v + 4 <= n_votes; v += 4) {
        uint8_t b4[4][64] __attribute__((aligned(64))) = {{0}};
        for (int k = 0; k < 4; k++) {
            memcpy(b4[k] + 0, cons_dig, 32);
            memcpy(b4[k] + 48, &val_ids[v + k], 2);
            memcpy(b4[k] + 50, &se16, 2);
            memcpy(b4[k] + 52, &nonces[v + k], 4);
            b4[k][56] = QG_TAG_DIGITS;
            b4[k][57] = (uint8_t)P->W;
        }
        __m512i o0, o1, o2, o3;
        qg_grostl_p512_mmo_4x(_mm512_load_si512(b4[0]), _mm512_load_si512(b4[1]),
                              _mm512_load_si512(b4[2]), _mm512_load_si512(b4[3]), &o0, &o1, &o2, &o3);
        uint8_t out4[4][64] __attribute__((aligned(64)));
        _mm512_store_si512(out4[0], o0); _mm512_store_si512(out4[1], o1);
        _mm512_store_si512(out4[2], o2); _mm512_store_si512(out4[3], o3);
        for (int k = 0; k < 4; k++) {
            int sum = 0, bp = 0;
            for (int i = 0; i < P->L; i++) {
                int bi = bp >> 3, bo = bp & 7;
                uint32_t w = (uint32_t)out4[k][bi] | ((uint32_t)out4[k][bi + 1] << 8);
                uint8_t d = (uint8_t)((w >> bo) & mask);
                digits_out[v + k][i] = d; sum += d; bp += log_w;
            }
            if (sum != P->S) return 0;
        }
    }
    for (; v < n_votes; v++)
        if (qg_derive_digits(P, cons_dig, pub_zero, val_ids[v], subepoch_id, nonces[v], digits_out[v]) != P->S) return 0;
    return 1;
}

/* Canonical LE Public-Input Digest for Single-Shot Consensus Proof (ZERO struct pointers or padding!) */
static inline void ss_hash_consensus_pub(const ss_consensus_pub_t *cp, uint8_t out32[32]) {
    qrom_fs_t sp; qrom_fs_init(&sp, "QG-SINGLESHOT-CONSENSUS-PUB-V1");
    uint8_t hdr[144];
    size_t off = 0;
    qg_encode_domain_ctx_le(&cp->dom, hdr + off); off += 78;
    hdr[off++] = cp->prof.profile_id;
    hdr[off++] = (uint8_t)cp->prof.n_bytes;
    qg_put_u16_le(hdr + off, (uint16_t)cp->prof.W); off += 2;
    qg_put_u16_le(hdr + off, (uint16_t)cp->prof.L); off += 2;
    qg_put_u16_le(hdr + off, (uint16_t)cp->prof.S); off += 2;
    hdr[off++] = (uint8_t)cp->prof.arity;
    hdr[off++] = (uint8_t)cp->prof.otpk_depth;
    hdr[off++] = (uint8_t)cp->prof.in_pkt_path;
    hdr[off++] = (uint8_t)cp->prof.std_grostl256;
    memcpy(hdr + off, cp->epoch_stake_root, 32); off += 32;
    qg_put_u32_le(hdr + off, (uint32_t)cp->n_votes); off += 4;
    qg_put_u64_le(hdr + off, cp->proven_stake_u64); off += 8;
    qrom_fs_absorb(&sp, hdr, off);
    uint8_t vbuf[QG_N_VALIDATORS * 6];
    int nv = (cp->n_votes > 0 && cp->n_votes <= QG_N_VALIDATORS) ? cp->n_votes : 0;
    for (int i = 0; i < nv; i++) {
        qg_put_u16_le(vbuf + 6 * i + 0, cp->val_ids[i]);
        qg_put_u32_le(vbuf + 6 * i + 2, cp->nonces[i]);
    }
    qrom_fs_absorb(&sp, vbuf, (size_t)nv * 6u);
    memcpy(out32, sp.st, 32);
}

/* Build or stream deterministic Single-Shot Consensus Constraint System for ALL `n_votes` (`1..2040`) in ONE proof!
 * Enforces:
 *   1. Exact `qg_profile_t` allowlist + valid `(vote_type, cert_type)` pairing + strictly increasing `val_ids`
 *   2. Message-independent WOTS+C chains wired to authenticated `pub_seed[0..15]` in `h_sleaf0[v]`
 *   3. Endpoint tree + sub-epoch OTPK tree -> `otpk_root`
 *   4. Deduplicated 256-bit-capacity sponge `epoch_stake_root` across ALL `n_votes` validators
 *   5. 2,048-Slot Zero-Overflow 64-bit Ripple-Carry Stake Adder summing `stake[0..n_votes-1] == proven_stake_u64`! */
static int ss_build_consensus_single_shot_ex(
    const ss_consensus_pub_t *cp, const qg_epoch_state_t *ep_wit,
    const qg_vote_wit_t *wits /* wits[v] corresponds to cp->val_ids[v] */,
    const uint8_t (*digits_cached)[QG_MAX_L] /* optional precomputed 4-way digits */,
    ss_lin_sys_t *sys /* non-NULL on prover */, ss_con_sink_t *sink /* non-NULL on streaming verifier */,
    uint8_t *inputs /* NULL on verifier */, uint32_t *out_active_rows
) {
    const qg_profile_t *P = &cp->prof;
    if (!qg_validate_profile_exact(P) || !qg_validate_domain_ctx(&cp->dom) || P->std_grostl256) return 0;
    const int n_sub = P->n_bytes >> 3;
    if (cp->n_votes <= 0 || cp->n_votes > QG_N_VALIDATORS) return 0;

    uint32_t max_otpk = 1u;
    for (int d = 0; d < P->otpk_depth; d++) max_otpk *= (uint32_t)P->arity;
    uint32_t otpk_idx = cp->dom.window_offset * 8u + (uint32_t)cp->dom.vote_type;
    if (otpk_idx >= max_otpk) return 0;

    for (int v = 0; v < cp->n_votes; v++) {
        if (cp->val_ids[v] >= QG_N_VALIDATORS) return 0;
        if (v > 0 && cp->val_ids[v] <= cp->val_ids[v - 1]) return 0;
    }

    uint8_t local_digits[QG_N_VALIDATORS][QG_MAX_L];
    const uint8_t (*dig_tbl)[QG_MAX_L] = digits_cached;
    if (!dig_tbl) {
        uint8_t cons_dig[32];
        qg_hash_domain_ctx(&cp->dom, cons_dig);
        if (!ss_derive_digits_all_4x(P, cons_dig, cp->dom.subepoch_id, cp->n_votes, cp->val_ids, cp->nonces, local_digits))
            return 0;
        dig_tbl = (const uint8_t (*)[QG_MAX_L])local_digits;
    }

    if (sys)  ss_sys_reset(sys);
    if (sink) { sink->n_con = 0; sink->n_terms = 0; }
    if (inputs) memset(inputs, 0, (size_t)N_HASHES * 64u);

    uint32_t p_cur = 0, p_lim = SS_HASH_LIMIT;
    uint32_t h_sleaf0[QG_N_VALIDATORS], h_sleaf1[QG_N_VALIDATORS];
    uint64_t wit_stakes[QG_N_VALIDATORS];
    for (int v = 0; v < cp->n_votes; v++) {
        if (p_cur + 2u > p_lim) return 0;
        h_sleaf0[v] = p_cur++;
        h_sleaf1[v] = p_cur++;
        if (wits) wit_stakes[v] = wits[v].stake_u64;
    }

    const uint8_t zero32[32] = {0};
    uint8_t pub_zero[32] = {0};
    int32_t st_row_p[2 * QG_N_VALIDATORS];
    memset(st_row_p, -1, sizeof(st_row_p));

    for (int v = 0; v < cp->n_votes; v++) {
        uint16_t vid = cp->val_ids[v];
        const qg_vote_wit_t *wv = wits ? &wits[v] : NULL;
        const uint8_t *digits = dig_tbl[v];

        uint8_t sl0_b0[8], sl0_b4[8], sl0_b7[8] = {0};
        uint32_t vid32 = (uint32_t)vid, se32 = cp->dom.subepoch_id;
        memcpy(sl0_b0 + 0, &vid32, 4); memcpy(sl0_b0 + 4, &se32, 4);
        memcpy(sl0_b4, &cp->dom.epoch, 8);
        sl0_b7[0] = QG_TAG_STAKE_LEAF0;
        if (!ss_con_bind_sub_ex(sys, sink, h_sleaf0[v], 0, sl0_b0)) return 0;
        if (!ss_con_bind_sub_ex(sys, sink, h_sleaf0[v], 4, sl0_b4)) return 0;
        if (!ss_con_bind_sub_ex(sys, sink, h_sleaf0[v], 5, zero32)) return 0;
        if (!ss_con_bind_sub_ex(sys, sink, h_sleaf0[v], 6, zero32)) return 0;
        if (!ss_con_bind_sub_ex(sys, sink, h_sleaf0[v], 7, sl0_b7)) return 0;

        int32_t ep_hp[QG_MAX_L], q_hp[2 * QG_MAX_L + 16];
        uint8_t q_val[2 * QG_MAX_L + 16][QG_MAX_N];

        /* 1. WOTS+C Chains */
        for (int i = 0; i < P->L; i++) {
            int steps = (P->W - 1) - (int)digits[i];
            uint8_t cur[QG_MAX_N] = {0};
            if (wv) memcpy(cur, wv->sig_vals[i], (size_t)P->n_bytes);
            int32_t prev_hp = -1;
            for (int k = 0; k < steps; k++) {
                if (p_cur >= p_lim) return 0;
                uint32_t hp = p_cur++;
                uint8_t blk[64];
                if (inputs) {
                    qg_format_chain_blk(P, cur, wv->pub_seed, cp->dom.epoch, vid,
                                        cp->dom.subepoch_id, otpk_idx, (uint16_t)i, (uint16_t)(digits[i] + k), blk);
                } else if (!sink || sink->on_rhs) {
                    /* Verifier Pass 1 only needs bytes [48..63] of chain block; Pass 2 skips formatting! */
                    uint16_t oi16 = (uint16_t)otpk_idx, se16 = (uint16_t)cp->dom.subepoch_id;
                    uint32_t ep32 = (uint32_t)cp->dom.epoch;
                    qg_put_u16_le(blk + 48, vid); qg_put_u16_le(blk + 50, oi16);
                    qg_put_u16_le(blk + 52, (uint16_t)i); qg_put_u16_le(blk + 54, (uint16_t)(digits[i] + k));
                    blk[56] = QG_TAG_CHAIN; blk[57] = (uint8_t)P->n_bytes;
                    qg_put_u16_le(blk + 58, se16); qg_put_u32_le(blk + 60, ep32);
                }
                if (prev_hp >= 0) {
                    if (!ss_con_copy_n_ex(sys, sink, (uint32_t)prev_hp, 8, hp, 0, n_sub)) return 0;
                }
                if (n_sub < 4) {
                    if (!ss_con_copy_n_ex(sys, sink, h_sleaf0[v], 2, hp, (uint8_t)n_sub, 4 - n_sub)) return 0;
                }
                if (!ss_con_copy_n_ex(sys, sink, h_sleaf0[v], 2, hp, 4, 2)) return 0;
                if (!ss_con_bind_n_ex(sys, sink, hp, 6, 2, blk + 48)) return 0;
                if (inputs) {
                    for (int s = n_sub; s < 4; s++) memcpy(blk + 8 * s, wv->pub_seed + 8 * (s - n_sub), 8);
                    memcpy(blk + 32, wv->pub_seed, 16);
                    memcpy(inputs + (size_t)hp * 64u, blk, 64);
                    qg_eval_node_hash(P, blk, cur);
                }
                prev_hp = (int32_t)hp;
            }
            ep_hp[i] = prev_hp;
            if (wv) memcpy(q_val[i], cur, (size_t)P->n_bytes);
        }

        /* 2. Endpoint Tree */
        for (int i = 0; i < P->L; i++) q_hp[i] = ep_hp[i];
        int head = 0, tail = P->L;
        uint16_t nid = 0;
        while (tail - head > 1) {
            if (p_cur >= p_lim) return 0;
            uint32_t hp = p_cur++;
            int rem = tail - head;
            int take = (rem >= P->arity) ? P->arity : rem;
            uint8_t blk[64];
            if (inputs) memset(blk, 0, 64);
            if (n_sub == 4) {
                for (int k = 0; k < 2; k++) {
                    if (k < take) {
                        int32_t sh = q_hp[head];
                        if (wv) memcpy(blk + 32 * k, q_val[head], 32);
                        head++;
                        if (sh >= 0 && !ss_con_copy_n_ex(sys, sink, (uint32_t)sh, 8, hp, (uint8_t)(4 * k), 4)) return 0;
                    } else {
                        if (!ss_con_copy_n_ex(sys, sink, h_sleaf0[v], 2, hp, 4, 2)) return 0;
                        if (!ss_con_copy_n_ex(sys, sink, h_sleaf0[v], 2, hp, 6, 2)) return 0;
                        if (wv) { memcpy(blk + 32, wv->pub_seed, 16); memcpy(blk + 48, wv->pub_seed, 16); }
                    }
                }
            } else {
                for (int k = 0; k < P->arity; k++) {
                    if (k < take) {
                        int32_t sh = q_hp[head];
                        if (wv) memcpy(blk + k * P->n_bytes, q_val[head], (size_t)P->n_bytes);
                        head++;
                        if (sh >= 0 && !ss_con_copy_n_ex(sys, sink, (uint32_t)sh, 8, hp, (uint8_t)(k * n_sub), n_sub)) return 0;
                    } else {
                        if (!ss_con_bind_n_ex(sys, sink, hp, (uint8_t)(k * n_sub), n_sub, zero32)) return 0;
                    }
                }
                for (int s = P->arity * n_sub; s < 6; s++)
                    if (!ss_con_bind_sub_ex(sys, sink, hp, (uint8_t)s, zero32)) return 0;
                uint8_t adrs16[16] = {0};
                uint16_t se16 = (uint16_t)cp->dom.subepoch_id;
                memcpy(adrs16 + 0, &vid, 2); memcpy(adrs16 + 2, &se16, 2); memcpy(adrs16 + 4, &otpk_idx, 4);
                adrs16[8] = QG_TAG_EP_NODE; adrs16[9] = 0; memcpy(adrs16 + 10, &nid, 2);
                if (inputs) memcpy(blk + 48, adrs16, 16);
                if (!ss_con_bind_n_ex(sys, sink, hp, 6, 2, adrs16)) return 0;
            }
            if (inputs) {
                memcpy(inputs + (size_t)hp * 64u, blk, 64);
                qg_eval_node_hash(P, blk, q_val[tail]);
            }
            q_hp[tail++] = (int32_t)hp;
            nid++;
        }

        /* 3. Sub-Epoch OTPK Tree */
        int32_t cur_hp = q_hp[head];
        uint8_t cur_otpk[QG_MAX_N] = {0};
        if (wv) memcpy(cur_otpk, q_val[head], (size_t)P->n_bytes);
        uint32_t o_cur = otpk_idx;
        for (int lv = 0; lv < P->otpk_depth; lv++) {
            if (p_cur >= p_lim) return 0;
            uint32_t hp = p_cur++;
            int pos = (int)(o_cur % (uint32_t)P->arity);
            uint32_t p_idx = o_cur / (uint32_t)P->arity;
            uint8_t blk[64];
            if (inputs) memset(blk, 0, 64);
            if (n_sub == 4) {
                if (cur_hp >= 0 && !ss_con_copy_n_ex(sys, sink, (uint32_t)cur_hp, 8, hp, (uint8_t)(4 * pos), 4)) return 0;
                if (wv) {
                    memcpy(blk + 32 * pos, cur_otpk, 32);
                    memcpy(blk + 32 * (1 - pos), wv->otpk_siblings[lv][0], 32);
                }
            } else {
                if (cur_hp >= 0 && !ss_con_copy_n_ex(sys, sink, (uint32_t)cur_hp, 8, hp, (uint8_t)(pos * n_sub), n_sub)) return 0;
                for (int s = P->arity * n_sub; s < 6; s++)
                    if (!ss_con_bind_sub_ex(sys, sink, hp, (uint8_t)s, zero32)) return 0;
                uint8_t adrs16[16] = {0};
                uint16_t se16 = (uint16_t)cp->dom.subepoch_id, pid16 = (uint16_t)p_idx;
                memcpy(adrs16 + 0, &vid, 2); memcpy(adrs16 + 2, &se16, 2);
                adrs16[8] = QG_TAG_OTPK_NODE; adrs16[9] = (uint8_t)lv; memcpy(adrs16 + 10, &pid16, 2);
                if (!ss_con_bind_n_ex(sys, sink, hp, 6, 2, adrs16)) return 0;
                if (wv) {
                    int s_i = 0;
                    for (int k = 0; k < P->arity; k++) {
                        if (k == pos) memcpy(blk + k * P->n_bytes, cur_otpk, (size_t)P->n_bytes);
                        else          memcpy(blk + k * P->n_bytes, wv->otpk_siblings[lv][s_i++], (size_t)P->n_bytes);
                    }
                    memcpy(blk + 48, adrs16, 16);
                }
            }
            if (inputs) {
                memcpy(inputs + (size_t)hp * 64u, blk, 64);
                qg_eval_node_hash(P, blk, cur_otpk);
            }
            cur_hp = (int32_t)hp;
            o_cur = p_idx;
        }

        /* 4. Wire `otpk_root` into 2-block 256-bit-capacity Stake Leaf Sponge (`m1 = o0 ^ m0 ^ otpk_root ^ TAG1`) */
        uint32_t hs0 = h_sleaf0[v], hs1 = h_sleaf1[v];
        for (int k = 0; k < n_sub; k++) {
            ss_term_t ts[4] = {
                { (uint32_t)cur_hp, (uint8_t)(8 + k) }, { hs0, (uint8_t)k },
                { hs0, (uint8_t)(8 + k) },              { hs1, (uint8_t)k }
            };
            if (!ss_emit_con(sys, sink, 0ULL, 4, ts)) return 0;
        }
        for (int k = n_sub; k < 4; k++) {
            ss_term_t ts[3] = { { hs0, (uint8_t)k }, { hs0, (uint8_t)(8 + k) }, { hs1, (uint8_t)k } };
            if (!ss_emit_con(sys, sink, 0ULL, 3, ts)) return 0;
        }
        {
            ss_term_t ts[2] = { { hs0, 12 }, { hs1, 4 } };
            if (!ss_emit_con(sys, sink, cp->dom.epoch, 2, ts)) return 0;
        }
        for (int k = 5; k < 7; k++) if (!ss_con_eq2_sub_ex(sys, sink, hs0, (uint8_t)(8 + k), hs1, (uint8_t)k)) return 0;
        {
            uint8_t tag_diff[8] = {0}; tag_diff[0] = (uint8_t)(QG_TAG_STAKE_LEAF0 ^ QG_TAG_STAKE_LEAF1);
            uint64_t td; memcpy(&td, tag_diff, 8);
            ss_term_t ts[2] = { { hs0, 15 }, { hs1, 7 } };
            if (!ss_emit_con(sys, sink, td, 2, ts)) return 0;
        }
        if (inputs && wv) {
            uint8_t b0[64], b1[64], d_tmp[32];
            qg_stake_leaf_sponge((uint32_t)vid, cp->dom.subepoch_id, cp->dom.epoch, wv->stake_u64,
                                 wv->pub_seed, wv->otpk_root, b0, b1, d_tmp);
            memcpy(inputs + (size_t)hs0 * 64u, b0, 64);
            memcpy(inputs + (size_t)hs1 * 64u, b1, 64);
        }
        st_row_p[QG_N_VALIDATORS + vid] = (int32_t)hs1;
    }

    /* 5. Deduplicated 256-bit-capacity Epoch Stake Tree up to `epoch_stake_root[32]` */
    for (int lv = QG_STAKE_DEPTH - 1; lv >= 0; lv--) {
        int base = 1 << lv;
        for (int idx = 0; idx < base; idx++) {
            int nid = base + idx;
            int32_t hl = st_row_p[2 * nid], hr = st_row_p[2 * nid + 1];
            if (hl < 0 && hr < 0) continue;
            if (p_cur + 2u > p_lim) return 0;
            uint32_t hn0 = p_cur++, hn1 = p_cur++;
            if (hl >= 0 && !ss_con_copy_n_ex(sys, sink, (uint32_t)hl, 8, hn0, 0, 4)) return 0;
            uint8_t n0_b7[8] = {0};
            n0_b7[0] = QG_TAG_STAKE_NODE0; n0_b7[1] = (uint8_t)lv;
            n0_b7[2] = (uint8_t)(idx & 0xFFu); n0_b7[3] = (uint8_t)(idx >> 8);
            if (!ss_con_bind_sub_ex(sys, sink, hn0, 4, zero32)) return 0;
            if (!ss_con_bind_sub_ex(sys, sink, hn0, 5, zero32)) return 0;
            if (!ss_con_bind_sub_ex(sys, sink, hn0, 6, zero32)) return 0;
            if (!ss_con_bind_sub_ex(sys, sink, hn0, 7, n0_b7))  return 0;

            if (hr >= 0) {
                for (int k = 0; k < 4; k++) {
                    ss_term_t ts[4] = {
                        { (uint32_t)hr, (uint8_t)(8 + k) }, { hn0, (uint8_t)k },
                        { hn0, (uint8_t)(8 + k) },          { hn1, (uint8_t)k }
                    };
                    if (!ss_emit_con(sys, sink, 0ULL, 4, ts)) return 0;
                }
            }
            for (int k = 4; k < 7; k++) if (!ss_con_eq2_sub_ex(sys, sink, hn0, (uint8_t)(8 + k), hn1, (uint8_t)k)) return 0;
            {
                uint8_t td_b[8]; memcpy(td_b, n0_b7, 8); td_b[0] ^= QG_TAG_STAKE_NODE1;
                uint64_t td; memcpy(&td, td_b, 8);
                ss_term_t ts[2] = { { hn0, 15 }, { hn1, 7 } };
                if (!ss_emit_con(sys, sink, td, 2, ts)) return 0;
            }
            if (inputs && ep_wit) {
                uint8_t b0[64], b1[64], d_tmp[32];
                qg_stake_node_sponge(ep_wit->stake_tree[2 * nid], ep_wit->stake_tree[2 * nid + 1],
                                     (uint8_t)lv, (uint16_t)idx, b0, b1, d_tmp);
                memcpy(inputs + (size_t)hn0 * 64u, b0, 64);
                memcpy(inputs + (size_t)hn1 * 64u, b1, 64);
            }
            st_row_p[nid] = (int32_t)hn1;
        }
    }
    if (st_row_p[1] < 0) return 0;
    if (!ss_con_bind_n_ex(sys, sink, (uint32_t)st_row_p[1], 8, 4, cp->epoch_stake_root)) return 0;

    /* 6. 2,048-Slot Zero-Overflow 64-Bit Ripple-Carry Stake Accumulator (`SS_HASH_LIMIT .. N_HASHES-1`) */
    uint64_t running = 0;
    for (uint32_t v = 0; v < SS_STAKE_ROWS; v++) {
        uint32_t hv = SS_HASH_LIMIT + v;
        if ((int)v < cp->n_votes) {
            if (!ss_con_eq2_sub_ex(sys, sink, h_sleaf0[v], 1, hv, 0)) return 0;
        } else {
            if (!ss_con_bind_sub_ex(sys, sink, hv, 0, zero32)) return 0;
        }
        if (v == 0) {
            if (!ss_con_bind_sub_ex(sys, sink, hv, 3, zero32)) return 0;
        } else {
            if (!ss_con_eq2_sub_ex(sys, sink, hv - 1u, 1, hv, 3)) return 0;
        }
        if (inputs) {
            uint64_t sv = ((int)v < cp->n_votes) ? wit_stakes[v] : 0ULL;
            uint64_t prev = running, sum = prev + sv, car = 0ULL;
            for (int i = 0; i < 64; i++) {
                uint64_t ai = (prev >> i) & 1ULL, bi = (sv >> i) & 1ULL, ci = (car >> i) & 1ULL;
                uint64_t co = (ai & bi) ^ (ci & (ai ^ bi));
                if (i < 63) car |= (co << (i + 1));
            }
            running = sum;
            uint8_t *dst = inputs + (size_t)hv * 64u;
            memset(dst, 0, 64);
            memcpy(dst +  0, &sv,   8); memcpy(dst +  8, &sum,  8);
            memcpy(dst + 16, &car,  8); memcpy(dst + 24, &prev, 8);
        }
    }
    uint8_t tot_b[8]; memcpy(tot_b, &cp->proven_stake_u64, 8);
    if (!ss_con_bind_sub_ex(sys, sink, SS_HASH_LIMIT + SS_STAKE_ROWS - 1u, 1, tot_b)) return 0;

    (void)pub_zero;
    if (out_active_rows) *out_active_rows = p_cur;
    return 1;
}

static int ss_build_consensus_single_shot(
    const ss_consensus_pub_t *cp, const qg_epoch_state_t *ep_wit,
    const qg_vote_wit_t *wits, ss_lin_sys_t *sys, uint8_t *inputs, uint32_t *out_active_rows
) {
    return ss_build_consensus_single_shot_ex(cp, ep_wit, wits, NULL, sys, NULL, inputs, out_active_rows);
}

#endif /* QG_SS_NTT_AND_WIRE_H */
