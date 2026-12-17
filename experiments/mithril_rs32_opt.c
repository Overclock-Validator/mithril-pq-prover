/*
 * mithril_rs32.c — Narrow-Leaf (768 B) GF(2^32) Subspace Commitment Engine
 *
 * Implements the Mithril_Small_Field_Commitment_Scaling design end-to-end on
 * top of our finalized CPU arithmetization stack:
 *   - Constant 8-lane (768 B) native leaves across 8K (RS16), 16K (RS17),
 *     64K (RS19), and 262K (RS21) — 100% standard single-chunk BLAKE3 leaf0!
 *   - Explicit subspace V = F (+) u * span_2(beta_0..beta_{d-1}) inside
 *     B = GF(2^32) < E = GF(2^128) < K = GF(2^256), where u^2 + u = iota16(0x2000).
 *   - Two bit-exact cache-blocked AVX-512 GFNI encoders behind the SAME root
 *     and verifier:
 *       1. --enc=mixed   : GF(2^16) butterflies for i >= d & T_i(b)=0 (78.8% at 262K)
 *       2. --enc=uniform : Uniform GF(2^32) butterflies across all stages
 *   - Stage 3A: 2-Ch Raw-x Projected-Residual + Choice III (320 B U-only term).
 *   - Stage 4 : Single-pass 256-bit O1 + Fast VPSHUFB Bridge + Radix(4,4,8)
 *               (default, 3 FS rounds, 416 B) or 7-Round (224 B) + Parallel
 *               128-step LUT + Common-Mask Connectivity (Indep / Fixed Chains /
 *               VarLen Masked Chains / Binary Merkle Paths, +0 B wire).
 *   - Stage 5 : GF(2^32) F0 NTT + Optimal 8-Way FRI ((8,8)/(8,4)/(8,8,2)/(8,8,8))
 *               + 512-coeff quotient-basis tail + Selective Slab Replay (zero
 *               768 MiB codeword blowup!) + Complete Lossless Serializer with
 *               exact byte-by-byte ledger + Hardened 1-Core Verifier-Decoder
 *               (full geometry absorbed in FS, 32-bit query sampling, 6/6 tamper).
 *
 * Compile (strictly unprivileged):
 *   gcc -O3 -march=native -funroll-loops -Wno-unused-function -Iinclude -Iengine \
 *       -DP1_CAT1_256 -DP1_FRI_156Q -DP1_POW_BITS=0 -DP1_NARROW_RS32 \
 *       -DP1_LOG_HASHES=13|14|16|18 experiments/mithril_rs32.c -o mithril_rs32_XX -lpthread -lm
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <sched.h>
#include <immintrin.h>
#include <sys/resource.h>

#define main p1_engine_unused_main
#include "grostl_p1_engine.c"
#undef main
#include "mithril_protocol_profile.h"

/* ==================== 1. GEOMETRY & FRI SCHEDULE ==================== */
#define RS32_D_EXT    (LOG_RS - 16) /* 0 (8K), 1 (16K), 3 (64K), 5 (262K) */
#if P1_LOG_HASHES == 18
#define RS32_SLAB_B   9
#else
#define RS32_SLAB_B   11
#endif
#define RS32_SLAB_PTS (1u << RS32_SLAB_B)
#define RS32_SLAB_STRIDE (RS32_SLAB_PTS + 4u) /* +128B pad eliminates 64 KiB L1d/L2 set conflict */
#define RS32_N_COSETS 4u

#if P1_LOG_HASHES == 13
  #define RS32_N_FRI_TREES 2
  static const int RS32_ARITY[3] = { 8, 8, 1 };
  #define RS32_R_STOP      7
  #define RS32_N_FINAL     512u
  #define RS32_K_FINAL     128u
#elif P1_LOG_HASHES == 14
  #define RS32_N_FRI_TREES 2
  static const int RS32_ARITY[3] = { 8, 4, 1 };
  #define RS32_R_STOP      6
  #define RS32_N_FINAL     2048u
  #define RS32_K_FINAL     512u
#elif P1_LOG_HASHES == 16
  #define RS32_N_FRI_TREES 3
  static const int RS32_ARITY[3] = { 8, 8, 2 };
  #define RS32_R_STOP      8
  #define RS32_N_FINAL     2048u
  #define RS32_K_FINAL     512u
#elif P1_LOG_HASHES == 18
  #define RS32_N_FRI_TREES 3
  static const int RS32_ARITY[3] = { 8, 8, 8 };
  #define RS32_R_STOP      10
  #define RS32_N_FINAL     2048u
  #define RS32_K_FINAL     512u
#else
  #error "Supported P1_LOG_HASHES: 13 (8K), 14 (16K), 16 (64K), 18 (262K)"
#endif

static uint32_t g_fri_tree_leaves[RS32_N_FRI_TREES];
static int      g_fri_tree_depth[RS32_N_FRI_TREES];
static int      g_fri_commit_round[RS32_N_FRI_TREES]; /* fold round before which tree r is committed */

/* ==================== 2. GF(2^32) SUBSPACE, B-LIMB PACKING & ALGEBRA ==================== */
static gf128_t g_m_theta;
static uint8_t g_m_sq_u8[256], g_m_sr_u8[256];
static uint64_t g_m_mat_sq, g_m_mat_sr;
static gf128_t g_m_map_x[256], g_m_map_V[256];
static gf128_t g_m_b1_sq[8], g_m_b1_sr[8], g_m_b2_sr[8], g_m_a5_sr;
static gf128_t g_m_beta_dual[128], g_m_blo_m127[128];
static p1_fe_t g_m_bhi_m127[128];
static p1_frob_lut_t g_m_frob_seek8[8], g_m_frob_seek16[16];

/* GF(2^32) extension element u (u^2 + u = mu = iota16(0x2000)) & 4-limb E basis */
static gf128_t g_b32_mu, g_b32_u;
static gf128_t g_b32_eta[4];            /* 4 B-basis elements of E = GF(2^128) */
static gf128_t g_b32_ebasis[128];       /* bit (r*32 + hi*16 + b) -> eta[r] * (hi?u:1) * IOTA16_BASIS[b] */
static gf128_t g_b32_byte_to_e[16][256];/* byte idx in canonical 16B B-limb word -> gf128_t */
/* Nibble tables for the g_beta to B-limb linear map, in SIMD lookup order. */
static __m512i g_pack_lo[16][4], g_pack_hi[16][4];
static uint8_t g_gbeta_to_blimb[16][256][16]; /* byte idx in g_beta word -> 16B B-limb XOR contrib */
static uint8_t g_blimb_to_gbeta[16][256][16]; /* exact inverse */

/* Normalized novel basis T_i(V_basis[m]) over B = GF(2^32) */
static gf128_t  g_v_basis[LOG_RS];
static gf128_t  g_wb_e[LOG_RS][LOG_RS];     /* T_i(V_basis[m]) as gf128_t */
static uint16_t g_wb_lo[LOG_RS][LOG_RS];    /* F-part (c) */
static uint16_t g_wb_hi[LOG_RS][LOG_RS];    /* u*F-part (e) */

typedef struct {
    gfni_tw_t tc, tme, te, tce;
    uint16_t  c, e;
    uint8_t   is_small;
} rs32_tw_t;

static rs32_tw_t *g_tw_stage[LOG_RS];       /* g_tw_stage[i][hi], count = 1 << (LOG_RS - 1 - i) */
static gf128_t   *g_tw_e_stage[LOG_RS];     /* exact gf128_t twiddle for K-field F0 NTT & FRI */

static inline gf128_t gf128_pow2k(gf128_t a, int k) {
    for (int i = 0; i < k; i++) a = gf128_sq(a);
    return a;
}
#include "mithril_frobenius.h"
static inline int m_gf128_trace(gf128_t a) {
    gf128_t s = a, c = a; for (int i = 1; i < 128; i++) { c = gf128_sq(c); s = gf128_add(s, c); }
    return (int)(s.w[0] & 1u);
}
static inline uint64_t m_build_gfni_affine(const uint8_t img[8]) {
    uint64_t mat = 0;
    for (int ob = 0; ob < 8; ob++) {
        uint8_t row = 0;
        for (int ib = 0; ib < 8; ib++) if ((img[ib] >> ob) & 1u) row |= (uint8_t)(1u << ib);
        mat |= ((uint64_t)row) << (8 * (7 - ob));
    }
    return mat;
}
static void m_build_single_frob_lut(int pow_sq, p1_frob_lut_t *fb) {
    for (int row = 0; row < 16; row++) {
        gf128_t ll[8], lh[8], hl[8], hh[8];
        for (int i = 0; i < 8; i++) {
            int w = row * 8 + i;
            p1_fe_t bl = p1_zero(), bh = p1_zero();
            bl.lo.w[w >> 5] = 1u << (w & 31); bh.hi.w[w >> 5] = 1u << (w & 31);
            bl = m_sigma_pow(bl, pow_sq); bh = m_sigma_pow(bh, pow_sq);
            ll[i] = bl.lo; lh[i] = bl.hi; hl[i] = bh.lo; hh[i] = bh.hi;
        }
        build_vpshufb_byte_row(ll, fb->ll_lo[row], fb->ll_hi[row]);
        build_vpshufb_byte_row(lh, fb->lh_lo[row], fb->lh_hi[row]);
        build_vpshufb_byte_row(hl, fb->hl_lo[row], fb->hl_hi[row]);
        build_vpshufb_byte_row(hh, fb->hh_lo[row], fb->hh_hi[row]);
    }
}

/* Solve 128x128 GF(2) linear system: A[row] (cols) * x = rhs, or invert A */
static int gf2_invert_128(const uint64_t in_cols[128][2], uint64_t out_cols[128][2]) {
    /* in_cols[c] is 128-bit vector for basis input c; we build row matrix M[r][c] = bit r of in_cols[c] */
    uint64_t M[128][2], Inv[128][2];
    memset(M, 0, sizeof(M)); memset(Inv, 0, sizeof(Inv));
    for (int r = 0; r < 128; r++) {
        Inv[r][r >> 6] = 1ULL << (r & 63);
        for (int c = 0; c < 128; c++)
            if ((in_cols[c][r >> 6] >> (r & 63)) & 1ULL) M[r][c >> 6] |= 1ULL << (c & 63);
    }
    for (int col = 0; col < 128; col++) {
        int piv = -1;
        for (int r = col; r < 128; r++) if ((M[r][col >> 6] >> (col & 63)) & 1ULL) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != col) {
            uint64_t t0=M[col][0],t1=M[col][1]; M[col][0]=M[piv][0]; M[col][1]=M[piv][1]; M[piv][0]=t0; M[piv][1]=t1;
            t0=Inv[col][0]; t1=Inv[col][1]; Inv[col][0]=Inv[piv][0]; Inv[col][1]=Inv[piv][1]; Inv[piv][0]=t0; Inv[piv][1]=t1;
        }
        for (int r = 0; r < 128; r++) if (r != col && ((M[r][col >> 6] >> (col & 63)) & 1ULL)) {
            M[r][0]^=M[col][0]; M[r][1]^=M[col][1]; Inv[r][0]^=Inv[col][0]; Inv[r][1]^=Inv[col][1];
        }
    }
    memset(out_cols, 0, 128 * 2 * sizeof(uint64_t));
    for (int c = 0; c < 128; c++)
        for (int r = 0; r < 128; r++)
            if ((Inv[r][c >> 6] >> (c & 63)) & 1ULL) out_cols[c][r >> 6] |= 1ULL << (r & 63);
    return 1;
}

static inline void gf128_to_u64x2(gf128_t a, uint64_t out[2]) {
    out[0] = (uint64_t)a.w[0] | ((uint64_t)a.w[1] << 32);
    out[1] = (uint64_t)a.w[2] | ((uint64_t)a.w[3] << 32);
}
static inline gf128_t u64x2_to_gf128(const uint64_t in[2]) {
    gf128_t a;
    a.w[0] = (uint32_t)in[0]; a.w[1] = (uint32_t)(in[0] >> 32);
    a.w[2] = (uint32_t)in[1]; a.w[3] = (uint32_t)(in[1] >> 32);
    return a;
}

/* Solve u^2 + u = rhs in GF(2^128) (rhs has Tr_{E/F2}(rhs)=0) */
static int gf128_solve_artin_schreier(gf128_t rhs, gf128_t *u_out) {
    uint64_t M[128][2]; uint8_t b[128]; memset(M, 0, sizeof(M));
    uint64_t rv[2]; gf128_to_u64x2(rhs, rv);
    for (int r = 0; r < 128; r++) b[r] = (uint8_t)((rv[r >> 6] >> (r & 63)) & 1ULL);
    for (int c = 0; c < 128; c++) {
        gf128_t e = gf128_zero(); e.w[c >> 5] = 1u << (c & 31);
        gf128_t y = gf128_add(gf128_sq(e), e);
        uint64_t yv[2]; gf128_to_u64x2(y, yv);
        for (int r = 0; r < 128; r++) if ((yv[r >> 6] >> (r & 63)) & 1ULL) M[r][c >> 6] |= 1ULL << (c & 63);
    }
    int piv_row[128]; for (int i = 0; i < 128; i++) piv_row[i] = -1;
    int rcur = 0;
    for (int col = 0; col < 128 && rcur < 128; col++) {
        int p = -1;
        for (int r = rcur; r < 128; r++) if ((M[r][col >> 6] >> (col & 63)) & 1ULL) { p = r; break; }
        if (p < 0) continue;
        if (p != rcur) {
            uint64_t t0=M[rcur][0],t1=M[rcur][1]; M[rcur][0]=M[p][0]; M[rcur][1]=M[p][1]; M[p][0]=t0; M[p][1]=t1;
            uint8_t tb=b[rcur]; b[rcur]=b[p]; b[p]=tb;
        }
        for (int r = 0; r < 128; r++) if (r != rcur && ((M[r][col >> 6] >> (col & 63)) & 1ULL)) {
            M[r][0]^=M[rcur][0]; M[r][1]^=M[rcur][1]; b[r]^=b[rcur];
        }
        piv_row[col] = rcur++;
    }
    for (int r = rcur; r < 128; r++) if (b[r]) return 0;
    uint64_t xv[2] = {0, 0};
    for (int col = 0; col < 128; col++) if (piv_row[col] >= 0 && b[piv_row[col]]) xv[col >> 6] |= 1ULL << (col & 63);
    *u_out = u64x2_to_gf128(xv);
    return 1;
}


/* ==================== 3. AVX-512 GFNI BUTTERFLIES (F16 & B32) ==================== */
/* Canonical 4-plane B-limb layout for 64 B-limbs (= 2 points of 8 E-words = 256 B):
 *   lo0[64B], lo1[64B], hi0[64B], hi1[64B], where each B-limb = (lo0 + theta*lo1) + u*(hi0 + theta*hi1). */
static inline __attribute__((always_inline)) void rs32_bfly_f16_64x(
    __m512i *al0, __m512i *al1, __m512i *ah0, __m512i *ah1,
    __m512i *cl0, __m512i *cl1, __m512i *ch0, __m512i *ch1,
    const rs32_tw_t *tw
) {
    __m512i w0  = _mm512_set1_epi8((char)tw->tc.w0),  wc  = _mm512_set1_epi8((char)tw->tc.w1c);
    __m512i w1  = _mm512_set1_epi8((char)tw->tc.w1),  ws  = _mm512_set1_epi8((char)tw->tc.wsum);
    gfni_bfly_64x(al0, al1, cl0, cl1, w0, wc, w1, ws);
    gfni_bfly_64x(ah0, ah1, ch0, ch1, w0, wc, w1, ws);
}

static inline __attribute__((always_inline)) void rs32_bfly_b32_64x(
    __m512i *al0, __m512i *al1, __m512i *ah0, __m512i *ah1,
    __m512i *cl0, __m512i *cl1, __m512i *ch0, __m512i *ch1,
    const rs32_tw_t *tw
) {
    __m512i x0 = *cl0, x1 = *cl1, y0 = *ch0, y1 = *ch1;
    __m512i u0 = *al0, u1 = *al1, v0 = *ah0, v1 = *ah1;
    /* u += c * x + (mu*e) * y */
    gfni_madd_64x(&u0, &u1, x0, x1, _mm512_set1_epi8((char)tw->tc.w0),  _mm512_set1_epi8((char)tw->tc.w1c),
                                    _mm512_set1_epi8((char)tw->tc.w1),  _mm512_set1_epi8((char)tw->tc.wsum));
    gfni_madd_64x(&u0, &u1, y0, y1, _mm512_set1_epi8((char)tw->tme.w0), _mm512_set1_epi8((char)tw->tme.w1c),
                                    _mm512_set1_epi8((char)tw->tme.w1), _mm512_set1_epi8((char)tw->tme.wsum));
    /* v += e * x + (c+e) * y */
    gfni_madd_64x(&v0, &v1, x0, x1, _mm512_set1_epi8((char)tw->te.w0),  _mm512_set1_epi8((char)tw->te.w1c),
                                    _mm512_set1_epi8((char)tw->te.w1),  _mm512_set1_epi8((char)tw->te.wsum));
    gfni_madd_64x(&v0, &v1, y0, y1, _mm512_set1_epi8((char)tw->tce.w0), _mm512_set1_epi8((char)tw->tce.w1c),
                                    _mm512_set1_epi8((char)tw->tce.w1), _mm512_set1_epi8((char)tw->tce.wsum));
    *al0 = u0; *al1 = u1; *ah0 = v0; *ah1 = v1;
    *cl0 = _mm512_xor_si512(u0, x0); *cl1 = _mm512_xor_si512(u1, x1);
    *ch0 = _mm512_xor_si512(v0, y0); *ch1 = _mm512_xor_si512(v1, y1);
}

/* 256-bit (32 B-limbs = 1 point of 8 E-words) butterfly for stage i == 0 */
static inline __attribute__((always_inline)) void gfni_bfly_32x(
    __m256i *u_lo, __m256i *u_hi, __m256i *v_lo, __m256i *v_hi,
    __m256i vw0, __m256i vw1c, __m256i vw1, __m256i vwsum
) {
    __m256i vlo = *v_lo, vhi = *v_hi;
    __m256i ulo = _mm256_ternarylogic_epi64(*u_lo, _mm256_gf2p8mul_epi8(vlo, vw0), _mm256_gf2p8mul_epi8(vhi, vw1c), 0x96);
    __m256i uhi = _mm256_ternarylogic_epi64(*u_hi, _mm256_gf2p8mul_epi8(vlo, vw1), _mm256_gf2p8mul_epi8(vhi, vwsum), 0x96);
    *u_lo = ulo; *u_hi = uhi;
    *v_lo = _mm256_xor_si256(ulo, vlo); *v_hi = _mm256_xor_si256(uhi, vhi);
}
static inline __attribute__((always_inline)) void gfni_madd_32x(
    __m256i *acc_lo, __m256i *acc_hi, __m256i x_lo, __m256i x_hi,
    __m256i vw0, __m256i vw1c, __m256i vw1, __m256i vwsum
) {
    *acc_lo = _mm256_ternarylogic_epi64(*acc_lo, _mm256_gf2p8mul_epi8(x_lo, vw0), _mm256_gf2p8mul_epi8(x_hi, vw1c), 0x96);
    *acc_hi = _mm256_ternarylogic_epi64(*acc_hi, _mm256_gf2p8mul_epi8(x_lo, vw1), _mm256_gf2p8mul_epi8(x_hi, vwsum), 0x96);
}
static inline __attribute__((always_inline)) void rs32_bfly_f16_32x(
    __m256i *al0, __m256i *al1, __m256i *ah0, __m256i *ah1,
    __m256i *cl0, __m256i *cl1, __m256i *ch0, __m256i *ch1,
    const rs32_tw_t *tw
) {
    __m256i w0 = _mm256_set1_epi8((char)tw->tc.w0), wc = _mm256_set1_epi8((char)tw->tc.w1c);
    __m256i w1 = _mm256_set1_epi8((char)tw->tc.w1), ws = _mm256_set1_epi8((char)tw->tc.wsum);
    gfni_bfly_32x(al0, al1, cl0, cl1, w0, wc, w1, ws);
    gfni_bfly_32x(ah0, ah1, ch0, ch1, w0, wc, w1, ws);
}
static inline __attribute__((always_inline)) void rs32_bfly_b32_32x(
    __m256i *al0, __m256i *al1, __m256i *ah0, __m256i *ah1,
    __m256i *cl0, __m256i *cl1, __m256i *ch0, __m256i *ch1,
    const rs32_tw_t *tw
) {
    __m256i x0 = *cl0, x1 = *cl1, y0 = *ch0, y1 = *ch1;
    __m256i u0 = *al0, u1 = *al1, v0 = *ah0, v1 = *ah1;
    gfni_madd_32x(&u0, &u1, x0, x1, _mm256_set1_epi8((char)tw->tc.w0),  _mm256_set1_epi8((char)tw->tc.w1c),
                                    _mm256_set1_epi8((char)tw->tc.w1),  _mm256_set1_epi8((char)tw->tc.wsum));
    gfni_madd_32x(&u0, &u1, y0, y1, _mm256_set1_epi8((char)tw->tme.w0), _mm256_set1_epi8((char)tw->tme.w1c),
                                    _mm256_set1_epi8((char)tw->tme.w1), _mm256_set1_epi8((char)tw->tme.wsum));
    gfni_madd_32x(&v0, &v1, x0, x1, _mm256_set1_epi8((char)tw->te.w0),  _mm256_set1_epi8((char)tw->te.w1c),
                                    _mm256_set1_epi8((char)tw->te.w1),  _mm256_set1_epi8((char)tw->te.wsum));
    gfni_madd_32x(&v0, &v1, y0, y1, _mm256_set1_epi8((char)tw->tce.w0), _mm256_set1_epi8((char)tw->tce.w1c),
                                    _mm256_set1_epi8((char)tw->tce.w1), _mm256_set1_epi8((char)tw->tce.wsum));
    *al0 = u0; *al1 = u1; *ah0 = v0; *ah1 = v1;
    *cl0 = _mm256_xor_si256(u0, x0); *cl1 = _mm256_xor_si256(u1, x1);
    *ch0 = _mm256_xor_si256(v0, y0); *ch1 = _mm256_xor_si256(v1, y1);
}

static inline gf128_t rs32_blimb_word_to_e(const uint8_t b[16]) {
    gf128_t acc = gf128_zero();
    for (int i = 0; i < 16; i++) acc = gf128_add(acc, g_b32_byte_to_e[i][b[i]]);
    return acc;
}

static int rs32_init_all_tables(void) {
    /* 1. FRI schedule metadata */
    uint32_t cur_pts = N_RS >> 1; /* after binary pair fold i=0 */
    int cur_rd = 1;
    for (int r = 0; r < RS32_N_FRI_TREES; r++) {
        int a = RS32_ARITY[r];
        int log_a = (a == 8) ? 3 : (a == 4) ? 2 : 1;
        g_fri_commit_round[r] = cur_rd; /* committed on F_{cur_rd} before fold cur_rd */
        uint32_t nl = cur_pts >> log_a;
        g_fri_tree_leaves[r] = nl;
        int dep = 0; for (uint32_t x = nl; x > 1; x >>= 1) dep++;
        g_fri_tree_depth[r] = dep;
        cur_pts = nl; cur_rd += log_a;
    }
    if (cur_rd != RS32_R_STOP || cur_pts != RS32_N_FINAL) {
        fprintf(stderr, "FATAL FRI schedule mismatch: cur_rd=%d cur_pts=%u\n", cur_rd, cur_pts);
        return 0;
    }

    /* 2. Two-channel quadratic + Frobenius tables */
    g_m_theta = IOTA16_BASIS[8];
    for (int b = 0; b < 256; b++) {
        uint8_t x = (uint8_t)b;
        g_m_sq_u8[b] = gf8_mul_s(x, x);
        uint8_t s = x; for (int k = 0; k < 7; k++) s = gf8_mul_s(s, s);
        g_m_sr_u8[b] = s;
    }
    uint8_t sq_b[8], sr_b[8];
    for (int i = 0; i < 8; i++) { sq_b[i] = g_m_sq_u8[1u << i]; sr_b[i] = g_m_sr_u8[1u << i]; }
    g_m_mat_sq = m_build_gfni_affine(sq_b);
    g_m_mat_sr = m_build_gfni_affine(sr_b);
    for (int b = 0; b < 256; b++) {
        gf128_t xb = iota8_gf128((uint8_t)b), x2 = iota8_gf128(g_m_sq_u8[b]), xs = iota8_gf128(g_m_sr_u8[b]);
        g_m_map_x[b] = xb; g_m_map_V[b] = gf128_add(x2, gf128_mul(g_m_theta, xs));
    }
    for (int b = 0; b < 8; b++) {
        g_m_b1_sq[b] = iota8_gf128(g_m_sq_u8[1u << b]);
        g_m_b1_sr[b] = iota8_gf128(g_m_sr_u8[1u << b]);
        g_m_b2_sr[b] = gf128_pow2k(g_omega_tilde[b], 7);
    }
    g_m_a5_sr = iota8_gf128(g_m_sr_u8[0xA5]);

    /* Trace-dual basis */
    uint64_t A[128][2], I[128][2]; memset(A, 0, sizeof(A)); memset(I, 0, sizeof(I));
    for (int i = 0; i < 128; i++) {
        I[i][i >> 6] = 1ULL << (i & 63);
        for (int j = 0; j < 128; j++)
            if (m_gf128_trace(gf128_mul(g_beta[i], g_beta[j]))) A[i][j >> 6] |= 1ULL << (j & 63);
    }
    for (int col = 0; col < 128; col++) {
        int piv = -1;
        for (int r = col; r < 128; r++) if ((A[r][col >> 6] >> (col & 63)) & 1ULL) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != col) {
            uint64_t t0=A[col][0],t1=A[col][1]; A[col][0]=A[piv][0]; A[col][1]=A[piv][1]; A[piv][0]=t0; A[piv][1]=t1;
            t0=I[col][0]; t1=I[col][1]; I[col][0]=I[piv][0]; I[col][1]=I[piv][1]; I[piv][0]=t0; I[piv][1]=t1;
        }
        for (int r = 0; r < 128; r++) if (r != col && ((A[r][col >> 6] >> (col & 63)) & 1ULL)) {
            A[r][0]^=A[col][0]; A[r][1]^=A[col][1]; I[r][0]^=I[col][0]; I[r][1]^=I[col][1];
        }
    }
    for (int j = 0; j < 128; j++) {
        gf128_t d = gf128_zero();
        for (int k = 0; k < 128; k++) if ((I[j][k >> 6] >> (k & 63)) & 1ULL) d = gf128_add(d, g_beta[k]);
        g_m_beta_dual[j] = d;
    }
    for (int w = 0; w < 128; w++) {
        p1_fe_t bl = p1_zero(), bh = p1_zero();
        bl.lo.w[w >> 5] = 1u << (w & 31); bh.hi.w[w >> 5] = 1u << (w & 31);
        g_m_blo_m127[w] = gf128_sq(bl.lo);
        g_m_bhi_m127[w] = m_sigma_pow(bh, 129);
    }
    for (int tid = 0; tid < 8;  tid++) m_build_single_frob_lut(129 + 16 * tid, &g_m_frob_seek8[tid]);
    for (int tid = 0; tid < 16; tid++) m_build_single_frob_lut(129 +  8 * tid, &g_m_frob_seek16[tid]);

    /* 3. GF(2^32) extension u: u^2 + u = mu in F with Tr_{F/GF(2)}(mu) = 1 */
    uint16_t mu16 = 0;
    static const uint16_t cands[9] = { 0x2000u, 0x0100u, 0x0200u, 0x0400u, 0x0800u, 0x1000u, 0x4000u, 0x8000u, 0x0300u };
    for (int ci = 0; ci < 9; ci++) {
        gf128_t cand = iota16_gf128(cands[ci]);
        gf128_t tr = cand, cur = cand;
        for (int k = 1; k < 16; k++) { cur = gf128_sq(cur); tr = gf128_add(tr, cur); }
        if (gf128_eq(tr, gf128_one())) { mu16 = cands[ci]; break; }
    }
    if (!mu16) { fprintf(stderr, "FATAL no Tr=1 mu in F\n"); return 0; }
    g_b32_mu = iota16_gf128(mu16);
    if (!gf128_solve_artin_schreier(g_b32_mu, &g_b32_u)) { fprintf(stderr, "FATAL solve u\n"); return 0; }
    if (!gf128_eq(gf128_add(gf128_sq(g_b32_u), g_b32_u), g_b32_mu)) { fprintf(stderr, "FATAL u^2+u!=mu (mu16=0x%04x)\n", mu16); return 0; }
    if (!gf128_eq(gf128_pow2k(g_b32_u, 16), gf128_add(g_b32_u, gf128_one()))) { fprintf(stderr, "FATAL u^2^16!=u+1 (mu16=0x%04x)\n", mu16); return 0; }
    if (!gf128_eq(gf128_pow2k(g_b32_u, 32), g_b32_u)) { fprintf(stderr, "FATAL u^2^32!=u (mu16=0x%04x)\n", mu16); return 0; }

    /* Find 4 B-linearly independent eta[0..3] in E = GF(2^128) (rank 128 over GF(2)) */
    g_b32_eta[0] = gf128_one();
    uint64_t bcols[128][2], binv[128][2];
    int found_eta = 0;
    for (int c1 = 1; c1 < 16 && !found_eta; c1++)
      for (int c2 = c1 + 1; c2 < 16 && !found_eta; c2++)
        for (int c3 = c2 + 1; c3 < 16 && !found_eta; c3++) {
            g_b32_eta[1] = gf128_zero(); g_b32_eta[1].w[0] = 1u << c1;
            g_b32_eta[2] = gf128_zero(); g_b32_eta[2].w[0] = 1u << c2;
            g_b32_eta[3] = gf128_zero(); g_b32_eta[3].w[0] = 1u << c3;
            for (int r = 0; r < 4; r++) {
                /* Pack canonical 16-byte B-limb word:
                 *   bytes 0..3:  lo0[r] (b=0..7)
                 *   bytes 4..7:  lo1[r] (b=8..15)
                 *   bytes 8..11: hi0[r] (u * b=0..7)
                 *   bytes 12..15:hi1[r] (u * b=8..15) */
                for (int b = 0; b < 8; b++) {
                    g_b32_ebasis[(0 + r)*8 + b]  = gf128_mul(g_b32_eta[r], IOTA16_BASIS[b]);
                    g_b32_ebasis[(4 + r)*8 + b]  = gf128_mul(g_b32_eta[r], IOTA16_BASIS[8 + b]);
                    g_b32_ebasis[(8 + r)*8 + b]  = gf128_mul(g_b32_eta[r], gf128_mul(g_b32_u, IOTA16_BASIS[b]));
                    g_b32_ebasis[(12 + r)*8 + b] = gf128_mul(g_b32_eta[r], gf128_mul(g_b32_u, IOTA16_BASIS[8 + b]));
                }
            }
            for (int k = 0; k < 128; k++) gf128_to_u64x2(g_b32_ebasis[k], bcols[k]);
            if (gf2_invert_128(bcols, binv)) found_eta = 1;
        }
    if (!found_eta) { fprintf(stderr, "FATAL B-basis rank\n"); return 0; }

    /* Build byte LUTs for g_beta <-> B-limb and B-limb -> gf128_t */
    for (int bi = 0; bi < 16; bi++) {
        for (int v = 0; v < 256; v++) {
            gf128_t acc = gf128_zero();
            for (int bit = 0; bit < 8; bit++) if ((v >> bit) & 1) acc = gf128_add(acc, g_b32_ebasis[bi*8 + bit]);
            g_b32_byte_to_e[bi][v] = acc;
        }
    }
    /* Map each g_beta bit k to its 128-bit B-limb vector via binv * g_beta[k] */
    uint8_t gb_bit_to_bl[128][16];
    for (int k = 0; k < 128; k++) {
        uint64_t gbv[2], blv[2] = {0, 0}; gf128_to_u64x2(g_beta[k], gbv);
        for (int j = 0; j < 128; j++) if ((gbv[j >> 6] >> (j & 63)) & 1ULL) { blv[0]^=binv[j][0]; blv[1]^=binv[j][1]; }
        memcpy(gb_bit_to_bl[k], blv, 16);
    }
    for (int bi = 0; bi < 16; bi++) {
        for (int v = 0; v < 256; v++) {
            memset(g_gbeta_to_blimb[bi][v], 0, 16);
            for (int bit = 0; bit < 8; bit++) if ((v >> bit) & 1)
                for (int o = 0; o < 16; o++) g_gbeta_to_blimb[bi][v][o] ^= gb_bit_to_bl[bi*8 + bit][o];
        }
    }
    for (int bi = 0; bi < 16; bi++) {
        gf128_t bits[8];
        memcpy(bits, &gb_bit_to_bl[8 * bi], sizeof(bits));
        build_vpshufb_byte_row(bits, g_pack_lo[bi], g_pack_hi[bi]);
    }
    /* Self-test g_beta -> B-limb -> gf128_t on 512 random words */
    uint64_t st_rng = 0x123456789ABCDEF0ULL;
    for (int t = 0; t < 512; t++) {
        uint8_t raw[16], bl[16]; memset(bl, 0, 16);
        for (int i = 0; i < 16; i++) { st_rng = st_rng * 6364136223846793005ULL + 1; raw[i] = (uint8_t)(st_rng >> 56); }
        gf128_t ref = gf128_zero();
        for (int i = 0; i < 16; i++) {
            for (int bit = 0; bit < 8; bit++) if ((raw[i] >> bit) & 1) ref = gf128_add(ref, g_beta[i*8 + bit]);
            for (int o = 0; o < 16; o++) bl[o] ^= g_gbeta_to_blimb[i][raw[i]][o];
        }
        if (!gf128_eq(ref, rs32_blimb_word_to_e(bl))) { fprintf(stderr, "FATAL basis roundtrip\n"); return 0; }
    }

    /* 4. Normalized novel basis T_i on V = F (+) u * span(beta_0..beta_{d-1}) */
    for (int m = 0; m < 16; m++) g_v_basis[m] = IOTA16_BASIS[m];
    for (int m = 0; m < RS32_D_EXT; m++) g_v_basis[16 + m] = gf128_mul(g_b32_u, IOTA16_BASIS[m]);

    gf128_t W[LOG_RS][LOG_RS];
    for (int m = 0; m < LOG_RS; m++) W[0][m] = g_v_basis[m];
    for (int i = 0; i < LOG_RS; i++) {
        if (gf128_eq(W[i][i], gf128_zero())) { fprintf(stderr, "FATAL vanishing denom i=%d\n", i); return 0; }
        gf128_t inv_w = gf128_inv(W[i][i]);
        for (int m = 0; m < LOG_RS; m++) {
            gf128_t val = gf128_mul(W[i][m], inv_w);
            g_wb_e[i][m] = val;
            /* Extract (c, e) in F x F via binv on limb r=0 (bytes 0,4,8,12 of B-limb!) */
            uint64_t vv[2], blv[2] = {0, 0}; gf128_to_u64x2(val, vv);
            for (int j = 0; j < 128; j++) if ((vv[j >> 6] >> (j & 63)) & 1ULL) { blv[0]^=binv[j][0]; blv[1]^=binv[j][1]; }
            uint8_t blb[16]; memcpy(blb, blv, 16);
            /* Confirm r=1,2,3 bytes are 0 (proves val lies strictly in B = GF(2^32)!) */
            for (int r = 1; r < 4; r++)
                if (blb[r] || blb[4+r] || blb[8+r] || blb[12+r]) { fprintf(stderr, "FATAL wb not in B\n"); return 0; }
            uint16_t c16 = (uint16_t)blb[0] | ((uint16_t)blb[4] << 8);
            uint16_t e16 = (uint16_t)blb[8] | ((uint16_t)blb[12] << 8);
            if (!gf128_eq(gf128_add(iota16_gf128(c16), gf128_mul(g_b32_u, iota16_gf128(e16))), val)) { fprintf(stderr, "FATAL wb roundtrip i=%d m=%d\n", i, m); return 0; }
            g_wb_lo[i][m] = c16; g_wb_hi[i][m] = e16;
            if (i >= RS32_D_EXT && e16 != 0) { fprintf(stderr, "FATAL theorem check i=%d m=%d\n", i, m); return 0; }
        }
        if (i + 1 < LOG_RS)
            for (int m = 0; m < LOG_RS; m++) W[i + 1][m] = gf128_mul(W[i][m], gf128_add(W[i][m], W[i][i]));
    }

    /* Precompute stage twiddles (both GFNI structs and exact gf128_t) */
    uint64_t b16_sites = 0, b32_sites = 0;
    for (int i = 0; i < LOG_RS; i++) {
        uint32_t cnt = 1u << (LOG_RS - 1 - i);
        g_tw_stage[i]   = (rs32_tw_t *)p1_alloc64((size_t)cnt * sizeof(rs32_tw_t));
        g_tw_e_stage[i] = (gf128_t *)  p1_alloc64((size_t)cnt * sizeof(gf128_t));
        for (uint32_t hi = 0; hi < cnt; hi++) {
            uint16_t c16 = 0, e16 = 0; gf128_t we = gf128_zero();
            for (int m = i + 1; m < LOG_RS; m++) if ((hi >> (m - i - 1)) & 1u) {
                c16 ^= g_wb_lo[i][m]; e16 ^= g_wb_hi[i][m]; we = gf128_add(we, g_wb_e[i][m]);
            }
            rs32_tw_t tw;
            tw.c = c16; tw.e = e16; tw.is_small = (e16 == 0) ? 1 : 0;
            tw.tc  = make_gfni_tw(c16);
            tw.tme = make_gfni_tw(gf16_mul_s(mu16, e16));
            tw.te  = make_gfni_tw(e16);
            tw.tce = make_gfni_tw((uint16_t)(c16 ^ e16));
            g_tw_stage[i][hi] = tw; g_tw_e_stage[i][hi] = we;
            if (i < LOG_K) {
                uint64_t mult = (uint64_t)(1u << i) * 24ULL; /* 3 polys * 8 lanes */
                if (tw.is_small) b16_sites += mult; else b32_sites += mult;
            }
        }
    }
    /* Verify exact B_32 formula: (JM/2) * (d - 1 + 2^-d) for d > 0 */
    uint64_t exp_b32 = (RS32_D_EXT == 0) ? 0ULL
        : ((12ULL * (uint64_t)N_RS * (uint64_t)((RS32_D_EXT - 1) * (1 << RS32_D_EXT) + 1)) >> RS32_D_EXT);
    if (b32_sites != exp_b32) {
        fprintf(stderr, "FATAL B_32 count mismatch got=%llu exp=%llu\n",
                (unsigned long long)b32_sites, (unsigned long long)exp_b32);
        return 0;
    }

    /* Self-test GFNI B32 butterfly against exact gf128_mul on random wide twiddles */
    for (int t = 0; t < 64; t++) {
        uint8_t a_b[2][16], c_b[2][16];
        for (int p = 0; p < 2; p++) for (int i = 0; i < 16; i++) {
            st_rng = st_rng * 6364136223846793005ULL + 1; a_b[p][i] = (uint8_t)(st_rng >> 56);
            st_rng = st_rng * 6364136223846793005ULL + 1; c_b[p][i] = (uint8_t)(st_rng >> 56);
        }
        uint32_t hi = (uint32_t)(t * 17 + 1) & ((1u << (LOG_RS - 1)) - 1u);
        const rs32_tw_t *tw = &g_tw_stage[0][hi]; gf128_t we = g_tw_e_stage[0][hi];
        gf128_t ea0 = rs32_blimb_word_to_e(a_b[0]), ec0 = rs32_blimb_word_to_e(c_b[0]);
        gf128_t ref0 = gf128_add(ea0, gf128_mul(we, ec0)), ref1 = gf128_add(ref0, ec0);
        uint8_t al0[64]={0}, al1[64]={0}, ah0[64]={0}, ah1[64]={0}, cl0[64]={0}, cl1[64]={0}, ch0[64]={0}, ch1[64]={0};
        for (int r = 0; r < 4; r++) {
            al0[r]=a_b[0][r]; al1[r]=a_b[0][4+r]; ah0[r]=a_b[0][8+r]; ah1[r]=a_b[0][12+r];
            cl0[r]=c_b[0][r]; cl1[r]=c_b[0][4+r]; ch0[r]=c_b[0][8+r]; ch1[r]=c_b[0][12+r];
        }
        __m512i va0=_mm512_loadu_si512(al0),va1=_mm512_loadu_si512(al1),vb0=_mm512_loadu_si512(ah0),vb1=_mm512_loadu_si512(ah1);
        __m512i vc0=_mm512_loadu_si512(cl0),vc1=_mm512_loadu_si512(cl1),vd0=_mm512_loadu_si512(ch0),vd1=_mm512_loadu_si512(ch1);
        rs32_bfly_b32_64x(&va0,&va1,&vb0,&vb1,&vc0,&vc1,&vd0,&vd1,tw);
        _mm512_storeu_si512(al0,va0);_mm512_storeu_si512(al1,va1);_mm512_storeu_si512(ah0,vb0);_mm512_storeu_si512(ah1,vb1);
        _mm512_storeu_si512(cl0,vc0);_mm512_storeu_si512(cl1,vc1);_mm512_storeu_si512(ch0,vd0);_mm512_storeu_si512(ch1,vd1);
        uint8_t o0[16], o1[16];
        for (int r = 0; r < 4; r++) {
            o0[r]=al0[r]; o0[4+r]=al1[r]; o0[8+r]=ah0[r]; o0[12+r]=ah1[r];
            o1[r]=cl0[r]; o1[4+r]=cl1[r]; o1[8+r]=ch0[r]; o1[12+r]=ch1[r];
        }
        if (!gf128_eq(rs32_blimb_word_to_e(o0), ref0) || !gf128_eq(rs32_blimb_word_to_e(o1), ref1)) {
            fprintf(stderr, "FATAL GFNI B32 bfly selftest\n"); return 0;
        }
    }
    return 1;
}

/* ==================== 4. STAGE 2: CACHE-BLOCKED GF(2^32) ENCODER (UNIFORM & MIXED) ==================== */
/* Each poly p in 0..2 has 4 SOA planes of N_K x 32 B (__m256i, 8 lanes x 4 B-limbs):
 *   pl_lo0[p], pl_lo1[p], pl_hi0[p], pl_hi1[p].
 * Total coeff memory = 3 * 4 * 32 * N_K = 384 * N_K B (= 192 MiB at 262K). */
typedef struct {
    uint8_t *const *polys;
    __m256i *const *lo0, *const *lo1, *const *hi0, *const *hi1;
} rs32_pack_ctx_t;

static void rs32_pack_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    rs32_pack_ctx_t *ctx = (rs32_pack_ctx_t *)vctx;
    /* A pair of points holds sixteen 128-bit input words. Each pair is
     * wholly within a slab, including when threads split unevenly. */
    uint32_t pair_count = N_K / 2;
    uint32_t first = (uint64_t)pair_count * (unsigned)tid / (unsigned)nt;
    uint32_t end = (uint64_t)pair_count * (unsigned)(tid + 1) / (unsigned)nt;
    const __m512i gather = _mm512_setr_epi32(0,4,8,12,16,20,24,28,0,4,8,12,16,20,24,28);
    for (int p = 0; p < N_POLYS; p++) {
        for (uint32_t pair = first; pair < end; pair++) {
            uint32_t k = 2 * pair;
            size_t slot = (size_t)(k >> RS32_SLAB_B) * RS32_SLAB_STRIDE + (k & (RS32_SLAB_PTS - 1u));
            const uint8_t *words = ctx->polys[p] + (size_t)pair * 256;
            __m512i input[4], out[4];
            for (int j = 0; j < 4; j++)
                input[j] = _mm512_load_si512(words + 64*j);
            apply_vpshufb_16x_zmm4(input, g_pack_lo, g_pack_hi, out);
            __m256i *limbs[4] = {ctx->lo0[p], ctx->lo1[p], ctx->hi0[p], ctx->hi1[p]};
            for (int limb = 0; limb < 4; limb++) {
                __m512i indices = _mm512_add_epi32(gather, _mm512_set1_epi32(limb));
                __m512i low = _mm512_permutex2var_epi32(out[0], indices, out[1]);
                __m512i high = _mm512_permutex2var_epi32(out[2], indices, out[3]);
                __m512i values = _mm512_shuffle_i64x2(low, high, 0x44);
#if P1_LOG_HASHES == 18
                _mm512_stream_si512((__m512i *)(limbs[limb] + slot), values);
#else
                _mm512_store_si512(limbs[limb] + slot, values);
#endif
            }
        }
    }
#if P1_LOG_HASHES == 18
    _mm_sfence();
#endif
}

/* Standard single-chunk BLAKE3 for 768 B leaf0 (12 x 64 B blocks, < 1024 B!) */
static inline void rs32_hash_leaf0_scalar(const uint8_t leaf0[768], uint8_t out[32]) {
    uint32_t cv[8] = { B3_IV0, B3_IV1, B3_IV2, B3_IV3, B3_IV4, B3_IV5, B3_IV6, B3_IV7 };
    uint32_t out16[16];
    for (int b = 0; b < 12; b++) {
        uint32_t fl = (b == 0) ? B3_CHUNK_START : (b == 11) ? (B3_CHUNK_END | B3_ROOT) : 0;
        uint32_t m[16]; memcpy(m, leaf0 + b * 64, 64);
        b3_compress_scalar(cv, m, 0, 64, fl, out16);
        memcpy(cv, out16, 32);
    }
    memcpy(out, cv, 32);
}

/* Standard single-chunk BLAKE3 for FRI leaf of arity A in {2,4,8} (A * 32 B <= 256 B) */
static inline void rs32_hash_fri_leaf_scalar(const p1_fe_t *fl, int arity, uint8_t out[32]) {
    int nblk = (arity * 32) / 64; /* 1 (arity 2), 2 (arity 4), 4 (arity 8) */
    uint32_t cv[8] = { B3_IV0, B3_IV1, B3_IV2, B3_IV3, B3_IV4, B3_IV5, B3_IV6, B3_IV7 };
    uint32_t out16[16];
    const uint8_t *src = (const uint8_t *)fl;
    for (int b = 0; b < nblk; b++) {
        uint32_t flg = 0;
        if (b == 0) flg |= B3_CHUNK_START;
        if (b == nblk - 1) flg |= (B3_CHUNK_END | B3_ROOT);
        uint32_t m[16]; memcpy(m, src + b * 64, 64);
        b3_compress_scalar(cv, m, 0, 64, flg, out16);
        memcpy(cv, out16, 32);
    }
    memcpy(out, cv, 32);
}

/* Blocked Upper Transform (stages LOG_K-1 down to RS32_SLAB_B) for one coset cid in 0..3.
 * Notice: In mixed mode RS32_SLAB_B >= RS32_D_EXT. The upper transform checks its twiddles before taking the F16 path.
 * In uniform mode we still call rs32_bfly_b32_64x for an exact uniform vs mixed control! */
#define RS32_N_SLABS (N_K >> RS32_SLAB_B)

typedef struct {
    int      use_uniform;
    uint32_t cid;
    __m256i *src_lo0[N_POLYS], *src_lo1[N_POLYS], *src_hi0[N_POLYS], *src_hi1[N_POLYS];
    __m256i *ws_lo0[N_POLYS],  *ws_lo1[N_POLYS],  *ws_hi0[N_POLYS],  *ws_hi1[N_POLYS];
    const uint8_t *slab_hit;
} rs32_upper_ctx_t;

static void rs32_upper_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    rs32_upper_ctx_t *ctx = (rs32_upper_ctx_t *)vctx;
    uint32_t x_coset = ctx->cid << LOG_K;
    uint32_t n_pairs = RS32_SLAB_PTS >> 1; /* 1,024 pairs */
    uint32_t per = n_pairs / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * per, p1 = (tid == nt - 1) ? n_pairs : p0 + per;

    /* Check if all upper stages use F16 twiddles (always true when !use_uniform and RS32_SLAB_B >= RS32_D_EXT) */
    int all_f16 = !ctx->use_uniform;
    if (all_f16) {
        for (int i = LOG_K - 1; i >= RS32_SLAB_B && all_f16; i--) {
            uint32_t stride = 1u << (i - RS32_SLAB_B + 1);
            for (uint32_t blk = 0; blk < RS32_N_SLABS; blk += stride) {
                uint32_t x_blk = x_coset | (blk << RS32_SLAB_B);
                if (!g_tw_stage[i][x_blk >> (i + 1)].is_small) { all_f16 = 0; break; }
            }
        }
    }

    /* Precompute subtree hit mask per stage for Stage 5 selective replay butterfly pruning */
    uint8_t blk_hit[LOG_K][RS32_N_SLABS];
    if (ctx->slab_hit) {
        for (int i = LOG_K - 1; i >= RS32_SLAB_B; i--) {
            uint32_t stride = 1u << (i - RS32_SLAB_B + 1);
            for (uint32_t blk = 0; blk < RS32_N_SLABS; blk += stride) {
                uint8_t any = 0;
                for (uint32_t t = blk; t < blk + stride; t++) any |= ctx->slab_hit[t];
                blk_hit[i][blk] = any;
            }
        }
    }

    if (all_f16) {
        /* F16-decoupled path: lo and hi halves of GF(2^32) are 100% independent!
         * The two temporary arrays each hold one vector per slab. */
        __m512i a0[RS32_N_SLABS] __attribute__((aligned(64)));
        __m512i a1[RS32_N_SLABS] __attribute__((aligned(64)));
        for (int poly = 0; poly < N_POLYS; poly++) {
            const __m256i *s_arr0[2] = { ctx->src_lo0[poly], ctx->src_hi0[poly] };
            const __m256i *s_arr1[2] = { ctx->src_lo1[poly], ctx->src_hi1[poly] };
            __m256i       *w_arr0[2] = { ctx->ws_lo0[poly],  ctx->ws_hi0[poly]  };
            __m256i       *w_arr1[2] = { ctx->ws_lo1[poly],  ctx->ws_hi1[poly]  };
            for (int half_idx = 0; half_idx < 2; half_idx++) {
                const __m256i *src0 = s_arr0[half_idx], *src1 = s_arr1[half_idx];
                __m256i       *dst0 = w_arr0[half_idx], *dst1 = w_arr1[half_idx];
                for (uint32_t pair = p0; pair < p1; pair++) {
                    uint32_t s = pair << 1;
                    for (uint32_t t = 0; t < RS32_N_SLABS; t++) {
                        size_t idx = (size_t)t * RS32_SLAB_STRIDE + (size_t)s;
                        a0[t] = _mm512_loadu_si512(&src0[idx]);
                        a1[t] = _mm512_loadu_si512(&src1[idx]);
                    }
                    for (int i = LOG_K - 1; i >= RS32_SLAB_B; i--) {
                        uint32_t half = 1u << (i - RS32_SLAB_B), stride = half << 1;
                        for (uint32_t blk = 0; blk < RS32_N_SLABS; blk += stride) {
                            if (ctx->slab_hit && !blk_hit[i][blk]) continue;
                            uint32_t x_blk = x_coset | (blk << RS32_SLAB_B);
                            const rs32_tw_t *tw = &g_tw_stage[i][x_blk >> (i + 1)];
                            __m512i w0 = _mm512_set1_epi8((char)tw->tc.w0);
                            __m512i wc = _mm512_set1_epi8((char)tw->tc.w1c);
                            __m512i w1 = _mm512_set1_epi8((char)tw->tc.w1);
                            __m512i ws = _mm512_set1_epi8((char)tw->tc.wsum);
                            for (uint32_t j = 0; j < half; j++)
                                gfni_bfly_64x(&a0[blk+j], &a1[blk+j], &a0[blk+j+half], &a1[blk+j+half], w0, wc, w1, ws);
                        }
                    }
                    if (!ctx->slab_hit) {
                        for (uint32_t t = 0; t < RS32_N_SLABS; t++) {
                            size_t idx = (size_t)t * RS32_SLAB_STRIDE + (size_t)s;
                            _mm512_storeu_si512(&dst0[idx], a0[t]);
                            _mm512_storeu_si512(&dst1[idx], a1[t]);
                        }
                    } else {
                        for (uint32_t t = 0; t < RS32_N_SLABS; t++) {
                            if (!ctx->slab_hit[t]) continue;
                            size_t idx = (size_t)t * RS32_SLAB_STRIDE + (size_t)s;
                            _mm512_storeu_si512(&dst0[idx], a0[t]);
                            _mm512_storeu_si512(&dst1[idx], a1[t]);
                        }
                    }
                }
            }
        }
        return;
    }

    __m512i c0[RS32_N_SLABS] __attribute__((aligned(64)));
    __m512i c1[RS32_N_SLABS] __attribute__((aligned(64)));
    __m512i c2[RS32_N_SLABS] __attribute__((aligned(64)));
    __m512i c3[RS32_N_SLABS] __attribute__((aligned(64)));

    for (int poly = 0; poly < N_POLYS; poly++) {
        const __m256i *sl0 = ctx->src_lo0[poly], *sl1 = ctx->src_lo1[poly];
        const __m256i *sh0 = ctx->src_hi0[poly], *sh1 = ctx->src_hi1[poly];
        __m256i *wl0 = ctx->ws_lo0[poly], *wl1 = ctx->ws_lo1[poly];
        __m256i *wh0 = ctx->ws_hi0[poly], *wh1 = ctx->ws_hi1[poly];
        for (uint32_t pair = p0; pair < p1; pair++) {
            uint32_t s = pair << 1;
            for (uint32_t t = 0; t < RS32_N_SLABS; t++) {
                size_t idx = (size_t)t * RS32_SLAB_STRIDE + (size_t)s;
                c0[t] = _mm512_loadu_si512(&sl0[idx]); c1[t] = _mm512_loadu_si512(&sl1[idx]);
                c2[t] = _mm512_loadu_si512(&sh0[idx]); c3[t] = _mm512_loadu_si512(&sh1[idx]);
            }
            for (int i = LOG_K - 1; i >= RS32_SLAB_B; i--) {
                uint32_t half = 1u << (i - RS32_SLAB_B), stride = half << 1;
                for (uint32_t blk = 0; blk < RS32_N_SLABS; blk += stride) {
                    if (ctx->slab_hit && !blk_hit[i][blk]) continue;
                    uint32_t x_blk = x_coset | (blk << RS32_SLAB_B);
                    const rs32_tw_t *tw = &g_tw_stage[i][x_blk >> (i + 1)];
                    if (!ctx->use_uniform && tw->is_small) {
                        for (uint32_t j = 0; j < half; j++)
                            rs32_bfly_f16_64x(&c0[blk+j],&c1[blk+j],&c2[blk+j],&c3[blk+j],
                                              &c0[blk+j+half],&c1[blk+j+half],&c2[blk+j+half],&c3[blk+j+half], tw);
                    } else {
                        for (uint32_t j = 0; j < half; j++)
                            rs32_bfly_b32_64x(&c0[blk+j],&c1[blk+j],&c2[blk+j],&c3[blk+j],
                                              &c0[blk+j+half],&c1[blk+j+half],&c2[blk+j+half],&c3[blk+j+half], tw);
                    }
                }
            }
            if (!ctx->slab_hit) {
                for (uint32_t t = 0; t < RS32_N_SLABS; t++) {
                    size_t idx = (size_t)t * RS32_SLAB_STRIDE + (size_t)s;
                    _mm512_storeu_si512(&wl0[idx], c0[t]); _mm512_storeu_si512(&wl1[idx], c1[t]);
                    _mm512_storeu_si512(&wh0[idx], c2[t]); _mm512_storeu_si512(&wh1[idx], c3[t]);
                }
            } else {
                for (uint32_t t = 0; t < RS32_N_SLABS; t++) {
                    if (!ctx->slab_hit[t]) continue;
                    size_t idx = (size_t)t * RS32_SLAB_STRIDE + (size_t)s;
                    _mm512_storeu_si512(&wl0[idx], c0[t]); _mm512_storeu_si512(&wl1[idx], c1[t]);
                    _mm512_storeu_si512(&wh0[idx], c2[t]); _mm512_storeu_si512(&wh1[idx], c3[t]);
                }
            }
        }
    }
}

/* Lower Transform (stages RS32_SLAB_B-1 down to 0) on L2-hot slabs + AVX-512 16-way BLAKE3 + Subtree Merkle!
 * When mode == 0 (Commit): hashes all slabs in coset cid into tree0.
 * When mode == 1 (Selective Replay): runs ONLY slabs marked in slab_hit[], extracting queried 768 B leaves! */
typedef struct {
    int            use_uniform, mode;
    uint32_t       cid;
    __m256i       *ws_lo0[N_POLYS], *ws_lo1[N_POLYS], *ws_hi0[N_POLYS], *ws_hi1[N_POLYS];
    uint8_t      (*tree0)[32];
    const uint8_t *slab_hit;     /* [RS32_N_SLABS] for mode==1 */
    const uint32_t *u0_idx;      /* sorted unique queried leaf0 indices */
    uint32_t       nu0;
    uint8_t      (*out_leaves)[768]; /* [nu0][768] for mode==1 */
} rs32_lower_ctx_t;

static inline void rs32_run_lower_slab(
    __m256i *lo0, __m256i *lo1, __m256i *hi0, __m256i *hi1,
    uint32_t x_slab, int use_uniform
) {
    /* Stages i = RS32_SLAB_B-1 down to 1: half >= 2 -> pair adjacent j into 512-bit __m512i! */
    for (int i = RS32_SLAB_B - 1; i >= 1; i--) {
        uint32_t half = 1u << i, stride = half << 1;
        for (uint32_t blk = 0; blk < RS32_SLAB_PTS; blk += stride) {
            const rs32_tw_t *tw = &g_tw_stage[i][(x_slab | blk) >> (i + 1)];
            if (!use_uniform && tw->is_small) {
                for (uint32_t j = 0; j < half; j += 2) {
                    __m512i a0=_mm512_loadu_si512(&lo0[blk+j]),a1=_mm512_loadu_si512(&lo1[blk+j]);
                    __m512i a2=_mm512_loadu_si512(&hi0[blk+j]),a3=_mm512_loadu_si512(&hi1[blk+j]);
                    __m512i c0=_mm512_loadu_si512(&lo0[blk+j+half]),c1=_mm512_loadu_si512(&lo1[blk+j+half]);
                    __m512i c2=_mm512_loadu_si512(&hi0[blk+j+half]),c3=_mm512_loadu_si512(&hi1[blk+j+half]);
                    rs32_bfly_f16_64x(&a0,&a1,&a2,&a3,&c0,&c1,&c2,&c3,tw);
                    _mm512_storeu_si512(&lo0[blk+j],a0);_mm512_storeu_si512(&lo1[blk+j],a1);
                    _mm512_storeu_si512(&hi0[blk+j],a2);_mm512_storeu_si512(&hi1[blk+j],a3);
                    _mm512_storeu_si512(&lo0[blk+j+half],c0);_mm512_storeu_si512(&lo1[blk+j+half],c1);
                    _mm512_storeu_si512(&hi0[blk+j+half],c2);_mm512_storeu_si512(&hi1[blk+j+half],c3);
                }
            } else {
                for (uint32_t j = 0; j < half; j += 2) {
                    __m512i a0=_mm512_loadu_si512(&lo0[blk+j]),a1=_mm512_loadu_si512(&lo1[blk+j]);
                    __m512i a2=_mm512_loadu_si512(&hi0[blk+j]),a3=_mm512_loadu_si512(&hi1[blk+j]);
                    __m512i c0=_mm512_loadu_si512(&lo0[blk+j+half]),c1=_mm512_loadu_si512(&lo1[blk+j+half]);
                    __m512i c2=_mm512_loadu_si512(&hi0[blk+j+half]),c3=_mm512_loadu_si512(&hi1[blk+j+half]);
                    rs32_bfly_b32_64x(&a0,&a1,&a2,&a3,&c0,&c1,&c2,&c3,tw);
                    _mm512_storeu_si512(&lo0[blk+j],a0);_mm512_storeu_si512(&lo1[blk+j],a1);
                    _mm512_storeu_si512(&hi0[blk+j],a2);_mm512_storeu_si512(&hi1[blk+j],a3);
                    _mm512_storeu_si512(&lo0[blk+j+half],c0);_mm512_storeu_si512(&lo1[blk+j+half],c1);
                    _mm512_storeu_si512(&hi0[blk+j+half],c2);_mm512_storeu_si512(&hi1[blk+j+half],c3);
                }
            }
        }
    }
    /* Stage i == 0: 256-bit GFNI on adjacent pairs (blk, blk+1) */
    for (uint32_t blk = 0; blk < RS32_SLAB_PTS; blk += 2) {
        const rs32_tw_t *tw = &g_tw_stage[0][(x_slab | blk) >> 1];
        if (!use_uniform && tw->is_small)
            rs32_bfly_f16_32x(&lo0[blk],&lo1[blk],&hi0[blk],&hi1[blk],&lo0[blk+1],&lo1[blk+1],&hi0[blk+1],&hi1[blk+1],tw);
        else
            rs32_bfly_b32_32x(&lo0[blk],&lo1[blk],&hi0[blk],&hi1[blk],&lo0[blk+1],&lo1[blk+1],&hi0[blk+1],&hi1[blk+1],tw);
    }
}

static void rs32_lower_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    rs32_lower_ctx_t *ctx = (rs32_lower_ctx_t *)vctx;
    uint32_t x_coset = ctx->cid << LOG_K;
    const __m512i iv0 = _mm512_set1_epi32((int)B3_IV0), iv1 = _mm512_set1_epi32((int)B3_IV1);
    const __m512i iv2 = _mm512_set1_epi32((int)B3_IV2), iv3 = _mm512_set1_epi32((int)B3_IV3);
    const __m512i iv4 = _mm512_set1_epi32((int)B3_IV4), iv5 = _mm512_set1_epi32((int)B3_IV5);
    const __m512i iv6 = _mm512_set1_epi32((int)B3_IV6), iv7 = _mm512_set1_epi32((int)B3_IV7);

    for (uint32_t slab = (uint32_t)tid; slab < RS32_N_SLABS; slab += (uint32_t)nt) {
        if (ctx->mode == 1 && !ctx->slab_hit[slab]) continue;
        size_t   off = (size_t)slab * RS32_SLAB_STRIDE;
        uint32_t x_slab = x_coset | (slab << RS32_SLAB_B);
        for (int p = 0; p < N_POLYS; p++)
            rs32_run_lower_slab(ctx->ws_lo0[p]+off, ctx->ws_lo1[p]+off, ctx->ws_hi0[p]+off, ctx->ws_hi1[p]+off, x_slab, ctx->use_uniform);

        uint32_t leaf_base = x_slab >> 1;
        if (ctx->mode == 0) {
            /* Hash 1,024 768-byte leaves in 64 groups of 16 using AVX-512 16-way BLAKE3! */
            uint8_t (*leaf_dst)[32] = ctx->tree0 + N_LEAVES0 + leaf_base;
            for (uint32_t g = 0; g < (RS32_SLAB_PTS >> 1); g += 16) {
                __m512i cv[8] = { iv0, iv1, iv2, iv3, iv4, iv5, iv6, iv7 };
                for (int p = 0; p < N_POLYS; p++) {
                    const __m256i *pl0 = ctx->ws_lo0[p]+off, *pl1 = ctx->ws_lo1[p]+off;
                    const __m256i *ph0 = ctx->ws_hi0[p]+off, *ph1 = ctx->ws_hi1[p]+off;
                    for (int s = 0; s < 2; s++) {
                        __m512i raw[16], m[16];
                        /* Block 0 of (p, s): lo0 (32B) || lo1 (32B) */
                        for (int k = 0; k < 16; k++) {
                            uint32_t pt = 2u * (g + (uint32_t)k) + (uint32_t)s;
                            raw[k] = _mm512_inserti64x4(_mm512_castsi256_si512(pl0[pt]), pl1[pt], 1);
                        }
                        transpose_16x16_u32(raw, m);
                        b3_compress_16x_full_out32(cv, m, 64, (p == 0 && s == 0) ? B3_CHUNK_START : 0, cv);
                        /* Block 1 of (p, s): hi0 (32B) || hi1 (32B) */
                        for (int k = 0; k < 16; k++) {
                            uint32_t pt = 2u * (g + (uint32_t)k) + (uint32_t)s;
                            raw[k] = _mm512_inserti64x4(_mm512_castsi256_si512(ph0[pt]), ph1[pt], 1);
                        }
                        transpose_16x16_u32(raw, m);
                        b3_compress_16x_full_out32(cv, m, 64, (p == 2 && s == 1) ? (B3_CHUNK_END | B3_ROOT) : 0, cv);
                    }
                }
                store_cv16_aos(cv, leaf_dst + g);
            }
            /* Build local 10-level subtree inside tree0! */
            uint32_t lvl_off = N_LEAVES0 >> 1, base_i = leaf_base >> 1, cnt = RS32_SLAB_PTS >> 2;
            while (cnt >= 1) {
                if (cnt >= 16) for (uint32_t i = 0; i < cnt; i += 16) b3_hash_parents_16x(ctx->tree0 + 2*(lvl_off+base_i+i), ctx->tree0 + lvl_off+base_i+i);
                else           for (uint32_t i = 0; i < cnt; i++) b3_hash_parent_scalar(ctx->tree0[2*(lvl_off+base_i+i)], ctx->tree0[2*(lvl_off+base_i+i)+1], ctx->tree0[lvl_off+base_i+i]);
                lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
            }
        } else {
            /* Mode 1: Extract exact 768 B canonical leaves for queried indices in this slab! */
            uint32_t leaf_end = leaf_base + (RS32_SLAB_PTS >> 1);
            for (uint32_t q = 0; q < ctx->nu0; q++) {
                uint32_t idx = ctx->u0_idx[q];
                if (idx < leaf_base || idx >= leaf_end) continue;
                uint32_t loc = idx - leaf_base;
                uint8_t *dst = ctx->out_leaves[q];
                for (int p = 0; p < N_POLYS; p++) {
                    const __m256i *pl0 = ctx->ws_lo0[p]+off, *pl1 = ctx->ws_lo1[p]+off;
                    const __m256i *ph0 = ctx->ws_hi0[p]+off, *ph1 = ctx->ws_hi1[p]+off;
                    for (int s = 0; s < 2; s++) {
                        uint32_t pt = 2u * loc + (uint32_t)s;
                        memcpy(dst + 0,  &pl0[pt], 32); memcpy(dst + 32, &pl1[pt], 32);
                        memcpy(dst + 64, &ph0[pt], 32); memcpy(dst + 96, &ph1[pt], 32);
                        dst += 128;
                    }
                }
            }
        }
    }
}



/* Fused 4-Coset Single-Read Selective Replay (Pass 5):
 * Reads src_lo0..src_hi1 from DRAM ONCE across all 4 cosets (4x DRAM read reduction at 262K!)
 * and packs all <= RS32_N_SLABS hit (cid, slab) slots directly into existing ws_lo0..ws_hi1. */
typedef struct {
    const __m256i *src_lo0[N_POLYS], *src_lo1[N_POLYS], *src_hi0[N_POLYS], *src_hi1[N_POLYS];
    __m256i       *ws_lo0[N_POLYS],  *ws_lo1[N_POLYS],  *ws_hi0[N_POLYS],  *ws_hi1[N_POLYS];
    uint16_t       slot_map[RS32_N_COSETS][RS32_N_SLABS];
    uint8_t        coset_any[RS32_N_COSETS];
    uint32_t       total_hits;
    uint32_t       slot_cid[RS32_N_SLABS];
    uint32_t       slot_slab[RS32_N_SLABS];
    const uint32_t *u0_idx;
    uint32_t       nu0;
    uint8_t      (*out_leaves)[768];
} rs32_replay4_ctx_t;

static void rs32_upper_replay4_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    rs32_replay4_ctx_t *ctx = (rs32_replay4_ctx_t *)vctx;
    uint32_t n_pairs = RS32_SLAB_PTS >> 1;
    uint32_t per = n_pairs / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * per, p1 = (tid == nt - 1) ? n_pairs : p0 + per;

    uint8_t blk_hit[RS32_N_COSETS][LOG_K][RS32_N_SLABS];
    for (uint32_t cid = 0; cid < RS32_N_COSETS; cid++) {
        if (!ctx->coset_any[cid]) continue;
        for (int i = LOG_K - 1; i >= RS32_SLAB_B; i--) {
            uint32_t stride = 1u << (i - RS32_SLAB_B + 1);
            for (uint32_t blk = 0; blk < RS32_N_SLABS; blk += stride) {
                uint8_t any = 0;
                for (uint32_t t = blk; t < blk + stride; t++)
                    if (ctx->slot_map[cid][t] != 0xFFFFu) { any = 1; break; }
                blk_hit[cid][i][blk] = any;
            }
        }
    }

    __m512i s0[RS32_N_SLABS] __attribute__((aligned(64)));
    __m512i s1[RS32_N_SLABS] __attribute__((aligned(64)));
    __m512i a0[RS32_N_SLABS] __attribute__((aligned(64)));
    __m512i a1[RS32_N_SLABS] __attribute__((aligned(64)));

    for (int poly = 0; poly < N_POLYS; poly++) {
        const __m256i *s_arr0[2] = { ctx->src_lo0[poly], ctx->src_hi0[poly] };
        const __m256i *s_arr1[2] = { ctx->src_lo1[poly], ctx->src_hi1[poly] };
        __m256i       *w_arr0[2] = { ctx->ws_lo0[poly],  ctx->ws_hi0[poly]  };
        __m256i       *w_arr1[2] = { ctx->ws_lo1[poly],  ctx->ws_hi1[poly]  };
        for (int half_idx = 0; half_idx < 2; half_idx++) {
            const __m256i *src0 = s_arr0[half_idx], *src1 = s_arr1[half_idx];
            __m256i       *dst0 = w_arr0[half_idx], *dst1 = w_arr1[half_idx];
            for (uint32_t pair = p0; pair < p1; pair++) {
                uint32_t s = pair << 1;
                for (uint32_t t = 0; t < RS32_N_SLABS; t++) {
                    size_t idx = (size_t)t * RS32_SLAB_STRIDE + (size_t)s;
                    s0[t] = _mm512_loadu_si512(&src0[idx]);
                    s1[t] = _mm512_loadu_si512(&src1[idx]);
                }
                for (uint32_t cid = 0; cid < RS32_N_COSETS; cid++) {
                    if (!ctx->coset_any[cid]) continue;
                    uint32_t x_coset = cid << LOG_K;
                    memcpy(a0, s0, sizeof(a0));
                    memcpy(a1, s1, sizeof(a1));
                    for (int i = LOG_K - 1; i >= RS32_SLAB_B; i--) {
                        uint32_t half = 1u << (i - RS32_SLAB_B), stride = half << 1;
                        for (uint32_t blk = 0; blk < RS32_N_SLABS; blk += stride) {
                            if (!blk_hit[cid][i][blk]) continue;
                            uint32_t x_blk = x_coset | (blk << RS32_SLAB_B);
                            const rs32_tw_t *tw = &g_tw_stage[i][x_blk >> (i + 1)];
                            __m512i w0 = _mm512_set1_epi8((char)tw->tc.w0);
                            __m512i wc = _mm512_set1_epi8((char)tw->tc.w1c);
                            __m512i w1 = _mm512_set1_epi8((char)tw->tc.w1);
                            __m512i ws = _mm512_set1_epi8((char)tw->tc.wsum);
                            for (uint32_t j = 0; j < half; j++)
                                gfni_bfly_64x(&a0[blk+j], &a1[blk+j], &a0[blk+j+half], &a1[blk+j+half], w0, wc, w1, ws);
                        }
                    }
                    for (uint32_t t = 0; t < RS32_N_SLABS; t++) {
                        uint16_t slot = ctx->slot_map[cid][t];
                        if (slot == 0xFFFFu) continue;
                        size_t didx = (size_t)slot * RS32_SLAB_STRIDE + (size_t)s;
                        _mm512_storeu_si512(&dst0[didx], a0[t]);
                        _mm512_storeu_si512(&dst1[didx], a1[t]);
                    }
                }
            }
        }
    }
}

static void rs32_lower_replay4_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    rs32_replay4_ctx_t *ctx = (rs32_replay4_ctx_t *)vctx;
    for (uint32_t slot = (uint32_t)tid; slot < ctx->total_hits; slot += (uint32_t)nt) {
        uint32_t cid = ctx->slot_cid[slot], slab = ctx->slot_slab[slot];
        size_t off = (size_t)slot * RS32_SLAB_STRIDE;
        uint32_t x_slab = (cid << LOG_K) | (slab << RS32_SLAB_B);
        for (int p = 0; p < N_POLYS; p++)
            rs32_run_lower_slab(ctx->ws_lo0[p]+off, ctx->ws_lo1[p]+off, ctx->ws_hi0[p]+off, ctx->ws_hi1[p]+off, x_slab, 0);
        uint32_t leaf_base = x_slab >> 1;
        uint32_t leaf_end  = leaf_base + (RS32_SLAB_PTS >> 1);
        for (uint32_t q = 0; q < ctx->nu0; q++) {
            uint32_t idx = ctx->u0_idx[q];
            if (idx < leaf_base || idx >= leaf_end) continue;
            uint32_t loc = idx - leaf_base;
            uint8_t *dst = ctx->out_leaves[q];
            for (int p = 0; p < N_POLYS; p++) {
                const __m256i *pl0 = ctx->ws_lo0[p]+off, *pl1 = ctx->ws_lo1[p]+off;
                const __m256i *ph0 = ctx->ws_hi0[p]+off, *ph1 = ctx->ws_hi1[p]+off;
                for (int s = 0; s < 2; s++) {
                    uint32_t pt = 2u * loc + (uint32_t)s;
                    memcpy(dst + 0,  &pl0[pt], 32); memcpy(dst + 32, &pl1[pt], 32);
                    memcpy(dst + 64, &ph0[pt], 32); memcpy(dst + 96, &ph1[pt], 32);
                    dst += 128;
                }
            }
        }
    }
}

/* ==================== FAST ZEN 5 GF128/GF256 SIMD KERNELS ==================== */
/* Algebraic identity (for GF(2^128) mod x^128 + x^7 + x^2 + x + 1, tau = x^121):
 *   a_lo = a & 0x7F; a_hi = a >> 7;
 *   a * tau = (a_lo << 121) ^ (a ^ a_lo) ^ (a_hi << 2) ^ (a_hi << 1) ^ a_hi  (0 vpclmulqdq!) */
static inline __attribute__((always_inline)) __m512i m_gf128_mul_tau_x4(__m512i a) {
    const __m512i m7f = _mm512_set_epi64(0, 0x7FULL, 0, 0x7FULL, 0, 0x7FULL, 0, 0x7FULL);
    __m512i a_lo  = _mm512_and_si512(a, m7f);
    __m512i a_hi7 = _mm512_xor_si512(a, a_lo);
#ifdef __AVX512VBMI2__
    __m512i a_hi   = _mm512_shrdi_epi64(a, _mm512_bsrli_epi128(a, 8), 7);
    __m512i ah_lo  = _mm512_bslli_epi128(a_hi, 8);
    __m512i s1     = _mm512_shldi_epi64(a_hi, ah_lo, 1);
    __m512i s2     = _mm512_shldi_epi64(a_hi, ah_lo, 2);
#else
    __m512i a_hi   = _mm512_or_si512(_mm512_srli_epi64(a, 7), _mm512_slli_epi64(_mm512_bsrli_epi128(a, 8), 57));
    __m512i ah_lo  = _mm512_bslli_epi128(a_hi, 8);
    __m512i s1     = _mm512_or_si512(_mm512_slli_epi64(a_hi, 1), _mm512_srli_epi64(ah_lo, 63));
    __m512i s2     = _mm512_or_si512(_mm512_slli_epi64(a_hi, 2), _mm512_srli_epi64(ah_lo, 62));
#endif
    __m512i lo121  = _mm512_slli_epi64(_mm512_bslli_epi128(a_lo, 8), 57);
    __m512i t      = _mm512_ternarylogic_epi64(a_hi7, lo121, a_hi, 0x96);
    return _mm512_ternarylogic_epi64(t, s1, s2, 0x96);
}

typedef struct { __m512i lo, hi, xm; } m_gf256_pre_x4_t;
static inline __attribute__((always_inline)) m_gf256_pre_x4_t m_gf256_prep_x4(p1_fe_t c) {
    m_gf256_pre_x4_t p;
    p.lo = gf128_bcast_x4(c.lo);
    p.hi = gf128_bcast_x4(c.hi);
    p.xm = _mm512_xor_si512(p.lo, p.hi);
    return p;
}

static inline __attribute__((always_inline)) void m_gf256_mul_pre_x4(
    const m_gf256_pre_x4_t *p, __m512i blo, __m512i bhi, __m512i *clo, __m512i *chi
) {
    __m512i p0 = gf128_mul_x4(p->lo, blo);
    __m512i p1 = gf128_mul_x4(p->hi, bhi);
    __m512i pm = gf128_mul_x4(p->xm, _mm512_xor_si512(blo, bhi));
    *clo = _mm512_xor_si512(p0, m_gf128_mul_tau_x4(p1));
    *chi = _mm512_xor_si512(pm, p0);
}

static inline __attribute__((always_inline)) void m_gf256_mul_fast_x4(
    __m512i alo, __m512i ahi, __m512i blo, __m512i bhi, __m512i *clo, __m512i *chi
) {
    __m512i p0 = gf128_mul_x4(alo, blo);
    __m512i p1 = gf128_mul_x4(ahi, bhi);
    __m512i pm = gf128_mul_x4(_mm512_xor_si512(alo, ahi), _mm512_xor_si512(blo, bhi));
    *clo = _mm512_xor_si512(p0, m_gf128_mul_tau_x4(p1));
    *chi = _mm512_xor_si512(pm, p0);
}

/* 2-accumulator (s0, s2 only; s1 = claim ^ s0) Sumcheck Fold+Eval Worker */
static void m_sc_worker_fast(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_sc_ctx_t *ctx = (p1_sc_ctx_t *)vctx;
    uint32_t n_out = ctx->n_out, n_pairs = n_out >> 1;
    uint32_t p_per = (n_pairs + (uint32_t)nt - 1u) / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * p_per, p1 = p0 + p_per; if (p1 > n_pairs) p1 = n_pairs;
    m_gf256_pre_x4_t chp = m_gf256_prep_x4(ctx->ch);
    p1_unred_acc_t a0, a2; p1_acc_zero(&a0); p1_acc_zero(&a2);
    p1_fe_t s0 = p1_zero(), s2 = p1_zero();

    for (int m = 0; m < ctx->n_polys; m++) {
        const gf128_t *tli = ctx->T_lo_in[m], *thi = ctx->T_hi_in[m], *eli = ctx->E_lo_in[m], *ehi = ctx->E_hi_in[m];
        gf128_t *tlo = ctx->T_lo_out[m], *tho = ctx->T_hi_out[m], *elo = ctx->E_lo_out[m], *eho = ctx->E_hi_out[m];
        uint32_t p = p0;
        for (; p + 4 <= p1; p += 4) {
            uint32_t o = 2u * p;
            __m512i tl[2], th[2], el[2], eh[2];
            for (int hf = 0; hf < 2; hf++) {
                uint32_t i0 = 2u * (o + 4u * (uint32_t)hf);
                __m512i t0l, t1l, t0h, t1h, e0l, e1l, e0h, e1h, ml, mh;
                deinterleave_x4(_mm512_loadu_si512(&tli[i0]), _mm512_loadu_si512(&tli[i0 + 4]), &t0l, &t1l);
                deinterleave_x4(_mm512_loadu_si512(&thi[i0]), _mm512_loadu_si512(&thi[i0 + 4]), &t0h, &t1h);
                deinterleave_x4(_mm512_loadu_si512(&eli[i0]), _mm512_loadu_si512(&eli[i0 + 4]), &e0l, &e1l);
                deinterleave_x4(_mm512_loadu_si512(&ehi[i0]), _mm512_loadu_si512(&ehi[i0 + 4]), &e0h, &e1h);
                m_gf256_mul_pre_x4(&chp, _mm512_xor_si512(e0l, e1l), _mm512_xor_si512(e0h, e1h), &ml, &mh);
                el[hf] = _mm512_xor_si512(e0l, ml); eh[hf] = _mm512_xor_si512(e0h, mh);
                m_gf256_mul_pre_x4(&chp, _mm512_xor_si512(t0l, t1l), _mm512_xor_si512(t0h, t1h), &ml, &mh);
                tl[hf] = _mm512_xor_si512(t0l, ml); th[hf] = _mm512_xor_si512(t0h, mh);
                _mm512_storeu_si512(&tlo[o + 4*hf], tl[hf]); _mm512_storeu_si512(&tho[o + 4*hf], th[hf]);
                _mm512_storeu_si512(&elo[o + 4*hf], el[hf]); _mm512_storeu_si512(&eho[o + 4*hf], eh[hf]);
            }
            __m512i tel, tol, eel, eol, teh, toh, eeh, eoh;
            deinterleave_x4(tl[0], tl[1], &tel, &tol); deinterleave_x4(el[0], el[1], &eel, &eol);
            deinterleave_x4(th[0], th[1], &teh, &toh); deinterleave_x4(eh[0], eh[1], &eeh, &eoh);
            p1_madd_unred_x4(tel, teh, eel, eeh, &a0);
            p1_madd_unred_x4(_mm512_xor_si512(tel, tol), _mm512_xor_si512(teh, toh),
                             _mm512_xor_si512(eel, eol), _mm512_xor_si512(eeh, eoh), &a2);
        }
        for (; p < p1; p++) {
            p1_fe_t tf[2], ef[2];
            for (uint32_t s = 0; s < 2; s++) {
                uint32_t o = 2u * p + s, i0 = 2u * o;
                p1_fe_t t0 = { tli[i0], thi[i0] }, t1 = { tli[i0 + 1], thi[i0 + 1] };
                p1_fe_t e0 = { eli[i0], ehi[i0] }, e1 = { eli[i0 + 1], ehi[i0 + 1] };
                tf[s] = p1_add(t0, p1_mul(ctx->ch, p1_add(t0, t1)));
                ef[s] = p1_add(e0, p1_mul(ctx->ch, p1_add(e0, e1)));
                tlo[o] = tf[s].lo; tho[o] = tf[s].hi; elo[o] = ef[s].lo; eho[o] = ef[s].hi;
            }
            s0 = p1_add(s0, p1_mul(tf[0], ef[0]));
            s2 = p1_add(s2, p1_mul(p1_add(tf[0], tf[1]), p1_add(ef[0], ef[1])));
        }
    }
    ctx->p_s0[tid] = p1_add(p1_acc_finish(&a0), s0);
    ctx->p_s2[tid] = p1_add(p1_acc_finish(&a2), s2);
}

/* ==================== 5. STAGE 5: GF(2^32) F0 NTT, FOLDING & 8-WAY FRI MERKLE ==================== */
typedef struct {
    const gf128_t *t_lo, *t_hi;
    p1_fe_t       *F0;
} rs32_f0_ctx_t;

/* Parallel GF(2^32) novel-basis evaluation of bar_a (D = N_K elements in K) on M = 4D points */
static void rs32_f0_ntt_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    rs32_f0_ctx_t *ctx = (rs32_f0_ctx_t *)vctx;
    /* Evaluate 4 cosets in parallel across threads (split coset columns into chunks) */
    uint32_t c_per = (4u * RS32_N_SLABS) / (uint32_t)nt;
    if (c_per == 0) c_per = 1;
    /* Simpler & zero-barrier-overhead: each thread evaluates full sub-cosets of size D/4 (for nt<=16)!
     * Wait: upper stages i = LOG_K-1..LOG_K-4 mix across the coset, so do a 2-phase blocked F0 NTT!
     * Here we use 4 cosets sequentially with all nt threads on upper+lower slabs (fits L2 cleanly!). */
    (void)tid; (void)nt; (void)ctx;
}


static void m_build_eq_lsb_fast(const p1_fe_t *r, int n_vars, gf128_t *out_l, gf128_t *out_h) {
    out_l[0] = gf128_one(); out_h[0] = gf128_zero();
    for (int v = 0; v < n_vars; v++) {
        uint32_t half = 1u << v;
        if (half >= 4) {
            m_gf256_pre_x4_t rp = m_gf256_prep_x4(r[v]);
            for (uint32_t i = 0; i < half; i += 4) {
                __m512i al = _mm512_loadu_si512(&out_l[i]), ah = _mm512_loadu_si512(&out_h[i]);
                __m512i pl, ph;
                m_gf256_mul_pre_x4(&rp, al, ah, &pl, &ph);
                _mm512_storeu_si512(&out_l[i + half], pl);
                _mm512_storeu_si512(&out_h[i + half], ph);
                _mm512_storeu_si512(&out_l[i], _mm512_xor_si512(al, pl));
                _mm512_storeu_si512(&out_h[i], _mm512_xor_si512(ah, ph));
            }
        } else {
            for (uint32_t i = 0; i < half; i++) {
                p1_fe_t a = { out_l[i], out_h[i] };
                p1_fe_t p = p1_mul(a, r[v]);
                out_l[i + half] = p.lo; out_h[i + half] = p.hi;
                out_l[i] = gf128_add(a.lo, p.lo); out_h[i] = gf128_add(a.hi, p.hi);
            }
        }
    }
}

typedef struct {
    const gf128_t *Trl[3], *Trh[3];
    const gf128_t *Efl, *Efh;
    gf128_t       *Tfl, *Tfh;
    p1_fe_t        lam, lam2;
    uint32_t       n_k;
    p1_fe_t        p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} m_f0_init_ctx_t;

static inline p1_fe_t m_hxor4_fe(__m512i vl, __m512i vh) {
    gf128_t lo[4], hi[4];
    _mm512_storeu_si512(lo, vl); _mm512_storeu_si512(hi, vh);
    return (p1_fe_t){
        gf128_add(gf128_add(lo[0], lo[1]), gf128_add(lo[2], lo[3])),
        gf128_add(gf128_add(hi[0], hi[1]), gf128_add(hi[2], hi[3]))
    };
}
static void m_f0_init_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    m_f0_init_ctx_t *ctx = (m_f0_init_ctx_t *)vctx;
    uint32_t n_pairs = ctx->n_k >> 1;
    uint32_t per = (n_pairs / (uint32_t)nt) & ~3u;
    uint32_t p0 = (uint32_t)tid * per;
    uint32_t p1 = (tid == nt - 1) ? n_pairs : p0 + per;
    m_gf256_pre_x4_t lp = m_gf256_prep_x4(ctx->lam);
    m_gf256_pre_x4_t l2p = m_gf256_prep_x4(ctx->lam2);
    const __m512i i_even = _mm512_setr_epi64(0,1, 4,5, 8,9, 12,13);
    const __m512i i_odd  = _mm512_setr_epi64(2,3, 6,7, 10,11, 14,15);
    __m512i a0l = _mm512_setzero_si512(), a0h = _mm512_setzero_si512();
    __m512i a1l = _mm512_setzero_si512(), a1h = _mm512_setzero_si512();
    __m512i a2l = _mm512_setzero_si512(), a2h = _mm512_setzero_si512();
    for (uint32_t p = p0; p < p1; p += 4) {
        uint32_t j = p << 1;
        __m512i tlA, thA, tlB, thB, pl, ph, ql, qh;
        /* First 4 elements: j..j+3 */
        tlA = _mm512_loadu_si512(&ctx->Trl[0][j]); thA = _mm512_loadu_si512(&ctx->Trh[0][j]);
        m_gf256_mul_pre_x4(&lp,  _mm512_loadu_si512(&ctx->Trl[1][j]), _mm512_loadu_si512(&ctx->Trh[1][j]), &pl, &ph);
        m_gf256_mul_pre_x4(&l2p, _mm512_loadu_si512(&ctx->Trl[2][j]), _mm512_loadu_si512(&ctx->Trh[2][j]), &ql, &qh);
        tlA = _mm512_xor_si512(_mm512_xor_si512(tlA, pl), ql);
        thA = _mm512_xor_si512(_mm512_xor_si512(thA, ph), qh);
        _mm512_storeu_si512(&ctx->Tfl[j], tlA); _mm512_storeu_si512(&ctx->Tfh[j], thA);
        /* Next 4 elements: j+4..j+7 */
        tlB = _mm512_loadu_si512(&ctx->Trl[0][j+4]); thB = _mm512_loadu_si512(&ctx->Trh[0][j+4]);
        m_gf256_mul_pre_x4(&lp,  _mm512_loadu_si512(&ctx->Trl[1][j+4]), _mm512_loadu_si512(&ctx->Trh[1][j+4]), &pl, &ph);
        m_gf256_mul_pre_x4(&l2p, _mm512_loadu_si512(&ctx->Trl[2][j+4]), _mm512_loadu_si512(&ctx->Trh[2][j+4]), &ql, &qh);
        tlB = _mm512_xor_si512(_mm512_xor_si512(tlB, pl), ql);
        thB = _mm512_xor_si512(_mm512_xor_si512(thB, ph), qh);
        _mm512_storeu_si512(&ctx->Tfl[j+4], tlB); _mm512_storeu_si512(&ctx->Tfh[j+4], thB);

        __m512i t0l = _mm512_permutex2var_epi64(tlA, i_even, tlB);
        __m512i t0h = _mm512_permutex2var_epi64(thA, i_even, thB);
        __m512i t1l = _mm512_permutex2var_epi64(tlA, i_odd,  tlB);
        __m512i t1h = _mm512_permutex2var_epi64(thA, i_odd,  thB);

        __m512i elA = _mm512_loadu_si512(&ctx->Efl[j]),   ehA = _mm512_loadu_si512(&ctx->Efh[j]);
        __m512i elB = _mm512_loadu_si512(&ctx->Efl[j+4]), ehB = _mm512_loadu_si512(&ctx->Efh[j+4]);
        __m512i e0l = _mm512_permutex2var_epi64(elA, i_even, elB);
        __m512i e0h = _mm512_permutex2var_epi64(ehA, i_even, ehB);
        __m512i e1l = _mm512_permutex2var_epi64(elA, i_odd,  elB);
        __m512i e1h = _mm512_permutex2var_epi64(ehA, i_odd,  ehB);

        m_gf256_mul_fast_x4(t0l, t0h, e0l, e0h, &pl, &ph);
        a0l = _mm512_xor_si512(a0l, pl); a0h = _mm512_xor_si512(a0h, ph);
        m_gf256_mul_fast_x4(t1l, t1h, e1l, e1h, &pl, &ph);
        a1l = _mm512_xor_si512(a1l, pl); a1h = _mm512_xor_si512(a1h, ph);
        m_gf256_mul_fast_x4(_mm512_xor_si512(t0l, t1l), _mm512_xor_si512(t0h, t1h),
                            _mm512_xor_si512(e0l, e1l), _mm512_xor_si512(e0h, e1h), &pl, &ph);
        a2l = _mm512_xor_si512(a2l, pl); a2h = _mm512_xor_si512(a2h, ph);
    }
    ctx->p_s0[tid] = m_hxor4_fe(a0l, a0h);
    ctx->p_s1[tid] = m_hxor4_fe(a1l, a1h);
    ctx->p_s2[tid] = m_hxor4_fe(a2l, a2h);
}

typedef struct {
    uint32_t       cid;
    const gf128_t *t_lo, *t_hi;
    p1_fe_t       *F_coset; /* [N_K] */
} rs32_f0_up_ctx_t;

static void rs32_f0_upper_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    rs32_f0_up_ctx_t *ctx = (rs32_f0_up_ctx_t *)vctx;
    uint32_t x_coset = ctx->cid << LOG_K;
    uint32_t per = RS32_SLAB_PTS / (uint32_t)nt;
    uint32_t s0 = (uint32_t)tid * per, s1 = (tid == nt - 1) ? RS32_SLAB_PTS : s0 + per;
    __m512i col_l[RS32_N_SLABS] __attribute__((aligned(64)));
    __m512i col_h[RS32_N_SLABS] __attribute__((aligned(64)));
    for (uint32_t s = s0; s < s1; s += 4) {
        for (uint32_t t = 0; t < RS32_N_SLABS; t++) {
            uint32_t idx = (t << RS32_SLAB_B) | s;
            col_l[t] = _mm512_loadu_si512(&ctx->t_lo[idx]);
            col_h[t] = _mm512_loadu_si512(&ctx->t_hi[idx]);
        }
        for (int i = LOG_K - 1; i >= RS32_SLAB_B; i--) {
            uint32_t half = 1u << (i - RS32_SLAB_B), stride = half << 1;
            for (uint32_t blk = 0; blk < RS32_N_SLABS; blk += stride) {
                __m512i vtw = gf128_bcast_x4(g_tw_e_stage[i][(x_coset | (blk << RS32_SLAB_B)) >> (i + 1)]);
                for (uint32_t j = 0; j < half; j++) {
                    __m512i ul = col_l[blk+j], uh = col_h[blk+j];
                    __m512i vl = col_l[blk+j+half], vh = col_h[blk+j+half];
                    __m512i al = _mm512_xor_si512(ul, gf128_mul_x4(vl, vtw));
                    __m512i ah = _mm512_xor_si512(uh, gf128_mul_x4(vh, vtw));
                    col_l[blk+j] = al; col_h[blk+j] = ah;
                    col_l[blk+j+half] = _mm512_xor_si512(al, vl);
                    col_h[blk+j+half] = _mm512_xor_si512(ah, vh);
                }
            }
        }
        for (uint32_t t = 0; t < RS32_N_SLABS; t++) {
            gf128_t lo4[4], hi4[4];
            _mm512_storeu_si512(lo4, col_l[t]); _mm512_storeu_si512(hi4, col_h[t]);
            p1_fe_t *dst = ctx->F_coset + ((t << RS32_SLAB_B) | s);
            for (int k = 0; k < 4; k++) dst[k] = (p1_fe_t){ lo4[k], hi4[k] };
        }
    }
}

static void rs32_f0_lower_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    rs32_f0_up_ctx_t *ctx = (rs32_f0_up_ctx_t *)vctx;
    uint32_t x_coset = ctx->cid << LOG_K;
    gf128_t dl[RS32_SLAB_PTS] __attribute__((aligned(64)));
    gf128_t dh[RS32_SLAB_PTS] __attribute__((aligned(64)));
    for (uint32_t slab = (uint32_t)tid; slab < RS32_N_SLABS; slab += (uint32_t)nt) {
        uint32_t off = slab << RS32_SLAB_B, x_slab = x_coset | off;
        p1_fe_t *F = ctx->F_coset + off;
        for (uint32_t j = 0; j < RS32_SLAB_PTS; j++) { dl[j] = F[j].lo; dh[j] = F[j].hi; }
        for (int i = RS32_SLAB_B - 1; i >= 2; i--) {
            uint32_t half = 1u << i, stride = half << 1;
            for (uint32_t blk = 0; blk < RS32_SLAB_PTS; blk += stride) {
                __m512i vtw = gf128_bcast_x4(g_tw_e_stage[i][(x_slab | blk) >> (i + 1)]);
                for (uint32_t j = 0; j < half; j += 4) {
                    __m512i ul = _mm512_load_si512(&dl[blk+j]), uh = _mm512_load_si512(&dh[blk+j]);
                    __m512i vl = _mm512_load_si512(&dl[blk+j+half]), vh = _mm512_load_si512(&dh[blk+j+half]);
                    __m512i al = _mm512_xor_si512(ul, gf128_mul_x4(vl, vtw));
                    __m512i ah = _mm512_xor_si512(uh, gf128_mul_x4(vh, vtw));
                    _mm512_store_si512(&dl[blk+j], al); _mm512_store_si512(&dh[blk+j], ah);
                    _mm512_store_si512(&dl[blk+j+half], _mm512_xor_si512(al, vl));
                    _mm512_store_si512(&dh[blk+j+half], _mm512_xor_si512(ah, vh));
                }
            }
        }
        for (int i = 1; i >= 0; i--) {
            uint32_t half = 1u << i, stride = half << 1;
            for (uint32_t blk = 0; blk < RS32_SLAB_PTS; blk += stride) {
                gf128_t tw = g_tw_e_stage[i][(x_slab | blk) >> (i + 1)];
                for (uint32_t j = 0; j < half; j++) {
                    gf128_t ul = dl[blk+j], uh = dh[blk+j], vl = dl[blk+j+half], vh = dh[blk+j+half];
                    gf128_t al = gf128_add(ul, gf128_mul(vl, tw)), ah = gf128_add(uh, gf128_mul(vh, tw));
                    dl[blk+j] = al; dh[blk+j] = ah;
                    dl[blk+j+half] = gf128_add(al, vl); dh[blk+j+half] = gf128_add(ah, vh);
                }
            }
        }
        for (uint32_t j = 0; j < RS32_SLAB_PTS; j++) F[j] = (p1_fe_t){ dl[j], dh[j] };
    }
}

static inline p1_fe_t rs32_fri_fold_pair(p1_fe_t f0, p1_fe_t f1, int ri, uint32_t pair_idx, p1_fe_t z) {
    gf128_t tw = g_tw_e_stage[ri][pair_idx];
    p1_fe_t c = p1_add(f0, f1);
    p1_fe_t a = p1_add(f0, p1_mul_base(c, tw));
    return p1_add(a, p1_mul(z, p1_add(a, c)));
}

typedef struct { const p1_fe_t *F_in; p1_fe_t *F_out; uint32_t n_out; int round_i; p1_fe_t zi; } rs32_fold_ctx_t;
static void rs32_fold_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    rs32_fold_ctx_t *ctx = (rs32_fold_ctx_t *)vctx;
    uint32_t per = ctx->n_out / (uint32_t)nt;
    uint32_t m0 = (uint32_t)tid * per, m1 = (tid == nt - 1) ? ctx->n_out : m0 + per;
    m_gf256_pre_x4_t zp = m_gf256_prep_x4(ctx->zi);
    const gf128_t *tw_arr = g_tw_e_stage[ctx->round_i];
    uint32_t m = m0;
    for (; m + 4 <= m1; m += 4) {
        gf128_t f0l[4], f0h[4], f1l[4], f1h[4];
        for (int k = 0; k < 4; k++) {
            f0l[k] = ctx->F_in[2u*(m+k)].lo;     f0h[k] = ctx->F_in[2u*(m+k)].hi;
            f1l[k] = ctx->F_in[2u*(m+k)+1u].lo;  f1h[k] = ctx->F_in[2u*(m+k)+1u].hi;
        }
        __m512i v0l = _mm512_loadu_si512(f0l), v0h = _mm512_loadu_si512(f0h);
        __m512i v1l = _mm512_loadu_si512(f1l), v1h = _mm512_loadu_si512(f1h);
        __m512i cl  = _mm512_xor_si512(v0l, v1l), ch = _mm512_xor_si512(v0h, v1h);
        __m512i vtw = _mm512_loadu_si512(&tw_arr[m]);
        __m512i al  = _mm512_xor_si512(v0l, gf128_mul_x4(cl, vtw));
        __m512i ah  = _mm512_xor_si512(v0h, gf128_mul_x4(ch, vtw));
        __m512i ml, mh;
        m_gf256_mul_pre_x4(&zp, _mm512_xor_si512(al, cl), _mm512_xor_si512(ah, ch), &ml, &mh);
        __m512i ol  = _mm512_xor_si512(al, ml), oh = _mm512_xor_si512(ah, mh);
        gf128_t out_l[4], out_h[4];
        _mm512_storeu_si512(out_l, ol); _mm512_storeu_si512(out_h, oh);
        for (int k = 0; k < 4; k++) ctx->F_out[m+k] = (p1_fe_t){ out_l[k], out_h[k] };
    }
    for (; m < m1; m++)
        ctx->F_out[m] = rs32_fri_fold_pair(ctx->F_in[2u*m], ctx->F_in[2u*m + 1u], ctx->round_i, m, ctx->zi);
}

typedef struct { const p1_fe_t *F; uint8_t (*tree)[32]; uint32_t n_leaves; int arity; } rs32_fmc_ctx_t;
static void rs32_fri_mc_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    rs32_fmc_ctx_t *ctx = (rs32_fmc_ctx_t *)vctx;
    uint32_t per = ctx->n_leaves / (uint32_t)nt;
    uint32_t l0 = (uint32_t)tid * per, l1 = (tid == nt - 1) ? ctx->n_leaves : l0 + per;
    int nblk = (ctx->arity * 32) / 64;
    const __m512i iv0=_mm512_set1_epi32((int)B3_IV0),iv1=_mm512_set1_epi32((int)B3_IV1),iv2=_mm512_set1_epi32((int)B3_IV2),iv3=_mm512_set1_epi32((int)B3_IV3);
    const __m512i iv4=_mm512_set1_epi32((int)B3_IV4),iv5=_mm512_set1_epi32((int)B3_IV5),iv6=_mm512_set1_epi32((int)B3_IV6),iv7=_mm512_set1_epi32((int)B3_IV7);
    uint8_t (*dst)[32] = ctx->tree + ctx->n_leaves;
    uint32_t l = l0;
    for (; l + 16 <= l1; l += 16) {
        __m512i cv[8] = { iv0,iv1,iv2,iv3,iv4,iv5,iv6,iv7 };
        for (int b = 0; b < nblk; b++) {
            __m512i raw[16], m[16];
            for (int k = 0; k < 16; k++)
                raw[k] = _mm512_loadu_si512((const uint8_t *)&ctx->F[(size_t)(l + (uint32_t)k) * (size_t)ctx->arity] + b * 64);
            transpose_16x16_u32(raw, m);
            uint32_t fl = (b == 0 ? B3_CHUNK_START : 0) | (b == nblk - 1 ? (B3_CHUNK_END | B3_ROOT) : 0);
            b3_compress_16x_full_out32(cv, m, 64, fl, cv);
        }
        store_cv16_aos(cv, dst + l);
    }
    for (; l < l1; l++) rs32_hash_fri_leaf_scalar(&ctx->F[(size_t)l * (size_t)ctx->arity], ctx->arity, dst[l]);
}

static void rs32_build_merkle_upper(uint8_t (*tree)[32], uint32_t n_leaves, uint32_t stop_cnt) {
    uint32_t lvl = stop_cnt;
    while (lvl >= 1) {
        for (uint32_t i = 0; i < lvl; i++) b3_hash_parent_scalar(tree[2*(lvl+i)], tree[2*(lvl+i)+1], tree[lvl+i]);
        lvl >>= 1;
    }
    (void)n_leaves;
}

/* Quotient novel-basis evaluation of a_final[RS32_K_FINAL] on RS32_N_FINAL points (stages RS32_R_STOP .. LOG_RS-1) */
static void rs32_eval_final_poly(const p1_fe_t a_final[RS32_K_FINAL], p1_fe_t F_final[RS32_N_FINAL]) {
    for (uint32_t cid = 0; cid < 4u; cid++) {
        p1_fe_t *F = F_final + cid * RS32_K_FINAL;
        memcpy(F, a_final, RS32_K_FINAL * sizeof(p1_fe_t));
        uint32_t x_coset = cid * RS32_K_FINAL;
        for (int i = LOG_K - 1; i >= RS32_R_STOP; i--) {
            uint32_t s = (uint32_t)(i - RS32_R_STOP);
            uint32_t half = 1u << s, stride = half << 1;
            for (uint32_t blk = 0; blk < RS32_K_FINAL; blk += stride) {
                gf128_t tw = g_tw_e_stage[i][(x_coset | blk) >> (s + 1)];
                for (uint32_t j = 0; j < half; j++) {
                    p1_fe_t u = F[blk + j], v = F[blk + j + half];
                    p1_fe_t a = p1_add(u, p1_mul_base(v, tw));
                    F[blk + j] = a; F[blk + j + half] = p1_add(a, v);
                }
            }
        }
    }
}


static void m_compute_grostl_wmix_sr(const p1_fe_t eq_c[64], p1_fe_t W_mix[64], p1_fe_t W_mix_sr[64]) {
    for (int col_src = 0; col_src < 8; col_src++) {
        for (int k = 0; k < 8; k++) {
            int c_src = 8 * col_src + k, col_dst = (col_src - k + 8) & 7;
            p1_fe_t w1 = p1_zero(), wsr = p1_zero();
            for (int i = 0; i < 8; i++) {
                uint8_t m = GROSTL_CIRC[(k - i + 8) & 7];
                w1  = p1_add(w1,  p1_mul_base(eq_c[8 * col_dst + i], iota8_gf128(m)));
                wsr = p1_add(wsr, p1_mul_base(eq_c[8 * col_dst + i], iota8_gf128(g_m_sr_u8[m])));
            }
            W_mix[c_src] = w1; W_mix_sr[c_src] = wsr;
        }
    }
}

static inline void m_fe_to_psi_limbs(p1_fe_t v, uint8_t out[32]) {
    __m128i vl = _mm_loadu_si128((const __m128i *)v.lo.w), vh = _mm_loadu_si128((const __m128i *)v.hi.w);
    __m512i z0 = _mm512_inserti32x4(_mm512_castsi128_si512(vl), vh, 1);
    __m512i in4[4] = { z0, _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512() };
    __m512i o4[4]; apply_vpshufb_16x_zmm4(in4, g_psi_vpshufb_lo, g_psi_vpshufb_hi, o4);
    uint8_t tmp[64] __attribute__((aligned(64))); _mm512_store_si512(tmp, o4[0]);
    memcpy(out, tmp, 32);
}

static void m_build_c_rs(int rs_mode, const p1_fe_t gam[7], p1_fe_t c[128]) {
    static const int g4[7] = {2,2,2,2,2,2,2}, g3[3] = {4,4,8};
    int ns = (rs_mode == 4) ? 7 : 3;
    const int *gs = (rs_mode == 4) ? g4 : g3;
    c[0] = p1_one(); int cur_n = 1;
    for (int st = ns - 1; st >= 0; st--) {
        int g = gs[st], b = cur_n; p1_fe_t gp[16]; gp[0] = p1_one();
        for (int j = 1; j < g; j++) gp[j] = p1_mul(gp[j - 1], gam[st]);
        for (int j = 1; j < g; j++) {
            p1_fe_t sig_g[64];
            if (b == 1) sig_g[0] = gp[j];
            else { p1_fe_t cur = m_sigma_pow(gp[j], 256 - (b - 1)); for (int s=0;s<b;s++){sig_g[(b-1)-s]=cur; cur=p1_sq(cur);} }
            for (int k = 0; k < b; k++) c[j * b + k] = p1_mul(c[k], sig_g[k]);
        }
        cur_n *= g;
    }
}

/* ==================== 3. STAGE 3A TWO-CHANNEL RAW-X PROJECTED-RESIDUAL WORKERS (GENERAL P1_N_HH!) ==================== */
typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    const uint8_t (*wl)[32]; /* [P1_N_HH * 10][32] */
    p1_fe_t        L_w[9];
    int            rk;       /* 0, 1, 2 */
    p1_fe_t       *G_out;    /* [4096 >> rk] */
} m_gfni_proj_ctx_t;

static __attribute__((noinline)) void m_gfni_pass8(
    const uint8_t * __restrict__ xp, const uint8_t * __restrict__ yp,
    const uint8_t (*wl)[32], int n_j, int rk, int cg, int l0,
    __m512i acc_a[9][8], __m512i acc_b[9][8]
) {
    const __m512i msq = _mm512_set1_epi64((long long)g_m_mat_sq);
    const __m512i msr = _mm512_set1_epi64((long long)g_m_mat_sr);
    int K = 1 << rk, n_b = (rk == 0) ? 1 : (rk == 1 ? 3 : 9);
    for (int j = 0; j < n_j; j++) {
        uint32_t H = (uint32_t)j / 10u, r = (uint32_t)j % 10u;
        size_t off = (size_t)r * 64u * X_STRIDE + (size_t)(2 * cg * K) * X_STRIDE + (H << 7);
        const uint8_t *x0p = xp + off, *y0p = yp + off;
        for (int lh = 0; lh < 2; lh++) {
            __m512i dx[4], dy[4], ys[4], yr[4];
            for (int k = 0; k < K; k++) {
                size_t ko = (size_t)k * X_STRIDE + (size_t)lh * 64u;
                __m512i xa = _mm512_load_si512(x0p + ko), xb = _mm512_load_si512(x0p + ko + (size_t)K * X_STRIDE);
                __m512i ya = _mm512_load_si512(y0p + ko), yb = _mm512_load_si512(y0p + ko + (size_t)K * X_STRIDE);
                dx[k] = _mm512_xor_si512(xa, xb);
                dy[k] = _mm512_xor_si512(ya, yb);
                ys[k] = _mm512_gf2p8affine_epi64_epi8(dy[k], msq, 0);
                yr[k] = _mm512_gf2p8affine_epi64_epi8(dy[k], msr, 0);
            }
            __m512i aF[9], bF[9];
            if (rk == 0) {
                aF[0] = _mm512_gf2p8mul_epi8(dx[0], ys[0]);
                bF[0] = _mm512_gf2p8mul_epi8(dx[0], yr[0]);
            } else if (rk == 1) {
                __m512i x0 = dx[0], x1 = dx[1], xd = _mm512_xor_si512(x0, x1);
                __m512i s0 = ys[0], s1 = ys[1], sd = _mm512_xor_si512(s0, s1);
                __m512i r0 = yr[0], r1 = yr[1], rd = _mm512_xor_si512(r0, r1);
                aF[0] = _mm512_gf2p8mul_epi8(x0, s0); aF[1] = _mm512_gf2p8mul_epi8(x1, s1); aF[2] = _mm512_gf2p8mul_epi8(xd, sd);
                bF[0] = _mm512_gf2p8mul_epi8(x0, r0); bF[1] = _mm512_gf2p8mul_epi8(x1, r1); bF[2] = _mm512_gf2p8mul_epi8(xd, rd);
            } else {
                __m512i rx[3] = { dx[0], dx[1], _mm512_xor_si512(dx[0], dx[1]) };
                __m512i rx1[3]= { dx[2], dx[3], _mm512_xor_si512(dx[2], dx[3]) };
                __m512i rs[3] = { ys[0], ys[1], _mm512_xor_si512(ys[0], ys[1]) };
                __m512i rs1[3]= { ys[2], ys[3], _mm512_xor_si512(ys[2], ys[3]) };
                __m512i rr[3] = { yr[0], yr[1], _mm512_xor_si512(yr[0], yr[1]) };
                __m512i rr1[3]= { yr[2], yr[3], _mm512_xor_si512(yr[2], yr[3]) };
                for (int d0 = 0; d0 < 3; d0++) {
                    __m512i xd = _mm512_xor_si512(rx[d0], rx1[d0]);
                    __m512i sd = _mm512_xor_si512(rs[d0], rs1[d0]);
                    __m512i rd = _mm512_xor_si512(rr[d0], rr1[d0]);
                    aF[0+d0] = _mm512_gf2p8mul_epi8(rx[d0],  rs[d0]);  bF[0+d0] = _mm512_gf2p8mul_epi8(rx[d0],  rr[d0]);
                    aF[3+d0] = _mm512_gf2p8mul_epi8(rx1[d0], rs1[d0]); bF[3+d0] = _mm512_gf2p8mul_epi8(rx1[d0], rr1[d0]);
                    aF[6+d0] = _mm512_gf2p8mul_epi8(xd,      sd);      bF[6+d0] = _mm512_gf2p8mul_epi8(xd,      rd);
                }
            }
            const uint8_t *wlj = wl[j] + l0;
            for (int l = 0; l < 8; l++) {
                __m512i vw = _mm512_set1_epi8((char)wlj[l]);
                for (int bk = 0; bk < n_b; bk++) {
                    acc_a[bk][l] = _mm512_xor_si512(acc_a[bk][l], _mm512_gf2p8mul_epi8(aF[bk], vw));
                    acc_b[bk][l] = _mm512_xor_si512(acc_b[bk][l], _mm512_gf2p8mul_epi8(bF[bk], vw));
                }
            }
            /* Note: lh=0 and lh=1 write into SEPARATE lane halves — handle via caller lh! */
            break;
        }
    }
}

static inline void m_gfni_accum_blk16(
    const __m512i *aF_blk, const __m512i *bF_blk, const uint8_t (*wl)[32],
    uint32_t j0, int jb_cnt, int n_b, __m512i acc_a[9][32], __m512i acc_b[9][32]
) {
    for (int bk = 0; bk < n_b; bk++) {
        const __m512i *af = aF_blk + (size_t)bk * 16u;
        const __m512i *bf = bF_blk + (size_t)bk * 16u;
        for (int l0 = 0; l0 < 32; l0 += 8) {
            __m512i aa0 = acc_a[bk][l0+0], aa1 = acc_a[bk][l0+1], aa2 = acc_a[bk][l0+2], aa3 = acc_a[bk][l0+3];
            __m512i aa4 = acc_a[bk][l0+4], aa5 = acc_a[bk][l0+5], aa6 = acc_a[bk][l0+6], aa7 = acc_a[bk][l0+7];
            __m512i ab0 = acc_b[bk][l0+0], ab1 = acc_b[bk][l0+1], ab2 = acc_b[bk][l0+2], ab3 = acc_b[bk][l0+3];
            __m512i ab4 = acc_b[bk][l0+4], ab5 = acc_b[bk][l0+5], ab6 = acc_b[bk][l0+6], ab7 = acc_b[bk][l0+7];
            for (int jb = 0; jb < jb_cnt; jb++) {
                __m512i va = af[jb], vb = bf[jb];
                const uint8_t *w = wl[j0 + (uint32_t)jb] + l0;
                __m512i vw0 = _mm512_set1_epi8((char)w[0]);
                aa0 = _mm512_xor_si512(aa0, _mm512_gf2p8mul_epi8(va, vw0));
                ab0 = _mm512_xor_si512(ab0, _mm512_gf2p8mul_epi8(vb, vw0));
                __m512i vw1 = _mm512_set1_epi8((char)w[1]);
                aa1 = _mm512_xor_si512(aa1, _mm512_gf2p8mul_epi8(va, vw1));
                ab1 = _mm512_xor_si512(ab1, _mm512_gf2p8mul_epi8(vb, vw1));
                __m512i vw2 = _mm512_set1_epi8((char)w[2]);
                aa2 = _mm512_xor_si512(aa2, _mm512_gf2p8mul_epi8(va, vw2));
                ab2 = _mm512_xor_si512(ab2, _mm512_gf2p8mul_epi8(vb, vw2));
                __m512i vw3 = _mm512_set1_epi8((char)w[3]);
                aa3 = _mm512_xor_si512(aa3, _mm512_gf2p8mul_epi8(va, vw3));
                ab3 = _mm512_xor_si512(ab3, _mm512_gf2p8mul_epi8(vb, vw3));
                __m512i vw4 = _mm512_set1_epi8((char)w[4]);
                aa4 = _mm512_xor_si512(aa4, _mm512_gf2p8mul_epi8(va, vw4));
                ab4 = _mm512_xor_si512(ab4, _mm512_gf2p8mul_epi8(vb, vw4));
                __m512i vw5 = _mm512_set1_epi8((char)w[5]);
                aa5 = _mm512_xor_si512(aa5, _mm512_gf2p8mul_epi8(va, vw5));
                ab5 = _mm512_xor_si512(ab5, _mm512_gf2p8mul_epi8(vb, vw5));
                __m512i vw6 = _mm512_set1_epi8((char)w[6]);
                aa6 = _mm512_xor_si512(aa6, _mm512_gf2p8mul_epi8(va, vw6));
                ab6 = _mm512_xor_si512(ab6, _mm512_gf2p8mul_epi8(vb, vw6));
                __m512i vw7 = _mm512_set1_epi8((char)w[7]);
                aa7 = _mm512_xor_si512(aa7, _mm512_gf2p8mul_epi8(va, vw7));
                ab7 = _mm512_xor_si512(ab7, _mm512_gf2p8mul_epi8(vb, vw7));
            }
            acc_a[bk][l0+0] = aa0; acc_a[bk][l0+1] = aa1; acc_a[bk][l0+2] = aa2; acc_a[bk][l0+3] = aa3;
            acc_a[bk][l0+4] = aa4; acc_a[bk][l0+5] = aa5; acc_a[bk][l0+6] = aa6; acc_a[bk][l0+7] = aa7;
            acc_b[bk][l0+0] = ab0; acc_b[bk][l0+1] = ab1; acc_b[bk][l0+2] = ab2; acc_b[bk][l0+3] = ab3;
            acc_b[bk][l0+4] = ab4; acc_b[bk][l0+5] = ab5; acc_b[bk][l0+6] = ab6; acc_b[bk][l0+7] = ab7;
        }
    }
}

static __attribute__((noinline)) void m_gfni_pass32_lh(
    const uint8_t *X_bytes, const uint8_t *Y_bytes, const uint8_t (*wl)[32],
    int rk, int cg, int lh, __m512i acc_a[9][32], __m512i acc_b[9][32]
) {
    const int K = 1 << rk;
    const int n_b = (rk == 0) ? 1 : (rk == 1 ? 3 : 9);
    const size_t x_off0 = (size_t)(cg * 2 * K) * X_STRIDE + (size_t)lh * 64u;
    const __m512i msq = _mm512_set1_epi64((long long)g_m_mat_sq);
    const __m512i msr = _mm512_set1_epi64((long long)g_m_mat_sr);
    const uint8_t *xp = X_bytes + x_off0, *yp = Y_bytes + x_off0;
    __m512i aF_blk[9 * 16] __attribute__((aligned(64)));
    __m512i bF_blk[9 * 16] __attribute__((aligned(64)));
    uint32_t j = 0, j0 = 0;
    int jb = 0;
    for (uint32_t H = 0; H < P1_N_HH; H++) {
        size_t base_H = (size_t)H * 128u;
        for (uint32_t r = 0; r < 10u; r++, j++) {
            size_t off = base_H + (size_t)r * 64u * X_STRIDE;
            const uint8_t *x0p = xp + off, *y0p = yp + off;
            if (rk == 0) {
                __m512i dx0 = _mm512_xor_si512(_mm512_load_si512(x0p), _mm512_load_si512(x0p + X_STRIDE));
                __m512i dy0 = _mm512_xor_si512(_mm512_load_si512(y0p), _mm512_load_si512(y0p + X_STRIDE));
                aF_blk[jb] = _mm512_gf2p8mul_epi8(dx0, _mm512_gf2p8affine_epi64_epi8(dy0, msq, 0));
                bF_blk[jb] = _mm512_gf2p8mul_epi8(dx0, _mm512_gf2p8affine_epi64_epi8(dy0, msr, 0));
            } else if (rk == 1) {
                __m512i dx0 = _mm512_xor_si512(_mm512_load_si512(x0p),            _mm512_load_si512(x0p + 2u*X_STRIDE));
                __m512i dx1 = _mm512_xor_si512(_mm512_load_si512(x0p + X_STRIDE), _mm512_load_si512(x0p + 3u*X_STRIDE));
                __m512i dy0 = _mm512_xor_si512(_mm512_load_si512(y0p),            _mm512_load_si512(y0p + 2u*X_STRIDE));
                __m512i dy1 = _mm512_xor_si512(_mm512_load_si512(y0p + X_STRIDE), _mm512_load_si512(y0p + 3u*X_STRIDE));
                __m512i s0 = _mm512_gf2p8affine_epi64_epi8(dy0, msq, 0), s1 = _mm512_gf2p8affine_epi64_epi8(dy1, msq, 0);
                __m512i r0 = _mm512_gf2p8affine_epi64_epi8(dy0, msr, 0), r1 = _mm512_gf2p8affine_epi64_epi8(dy1, msr, 0);
                __m512i xd = _mm512_xor_si512(dx0, dx1), sd = _mm512_xor_si512(s0, s1), rd = _mm512_xor_si512(r0, r1);
                aF_blk[0*16 + jb] = _mm512_gf2p8mul_epi8(dx0, s0); bF_blk[0*16 + jb] = _mm512_gf2p8mul_epi8(dx0, r0);
                aF_blk[1*16 + jb] = _mm512_gf2p8mul_epi8(dx1, s1); bF_blk[1*16 + jb] = _mm512_gf2p8mul_epi8(dx1, r1);
                aF_blk[2*16 + jb] = _mm512_gf2p8mul_epi8(xd,  sd); bF_blk[2*16 + jb] = _mm512_gf2p8mul_epi8(xd,  rd);
            } else {
                __m512i dx[4], ys[4], yr[4];
                for (int k = 0; k < 4; k++) {
                    size_t ko = (size_t)k * X_STRIDE;
                    dx[k] = _mm512_xor_si512(_mm512_load_si512(x0p + ko), _mm512_load_si512(x0p + ko + 4u*X_STRIDE));
                    __m512i dyk = _mm512_xor_si512(_mm512_load_si512(y0p + ko), _mm512_load_si512(y0p + ko + 4u*X_STRIDE));
                    ys[k] = _mm512_gf2p8affine_epi64_epi8(dyk, msq, 0);
                    yr[k] = _mm512_gf2p8affine_epi64_epi8(dyk, msr, 0);
                }
                __m512i rx[3]  = { dx[0], dx[1], _mm512_xor_si512(dx[0], dx[1]) };
                __m512i rx1[3] = { dx[2], dx[3], _mm512_xor_si512(dx[2], dx[3]) };
                __m512i rs[3]  = { ys[0], ys[1], _mm512_xor_si512(ys[0], ys[1]) };
                __m512i rs1[3] = { ys[2], ys[3], _mm512_xor_si512(ys[2], ys[3]) };
                __m512i rr[3]  = { yr[0], yr[1], _mm512_xor_si512(yr[0], yr[1]) };
                __m512i rr1[3] = { yr[2], yr[3], _mm512_xor_si512(yr[2], yr[3]) };
                for (int d0 = 0; d0 < 3; d0++) {
                    __m512i xd = _mm512_xor_si512(rx[d0], rx1[d0]);
                    __m512i sd = _mm512_xor_si512(rs[d0], rs1[d0]);
                    __m512i rd = _mm512_xor_si512(rr[d0], rr1[d0]);
                    aF_blk[(0+d0)*16 + jb] = _mm512_gf2p8mul_epi8(rx[d0],  rs[d0]);  bF_blk[(0+d0)*16 + jb] = _mm512_gf2p8mul_epi8(rx[d0],  rr[d0]);
                    aF_blk[(3+d0)*16 + jb] = _mm512_gf2p8mul_epi8(rx1[d0], rs1[d0]); bF_blk[(3+d0)*16 + jb] = _mm512_gf2p8mul_epi8(rx1[d0], rr1[d0]);
                    aF_blk[(6+d0)*16 + jb] = _mm512_gf2p8mul_epi8(xd,      sd);      bF_blk[(6+d0)*16 + jb] = _mm512_gf2p8mul_epi8(xd,      rd);
                }
            }
            jb++;
            if (jb == 16) {
                m_gfni_accum_blk16(aF_blk, bF_blk, wl, j0, 16, n_b, acc_a, acc_b);
                j0 = j + 1u;
                jb = 0;
            }
        }
    }
    if (jb > 0) m_gfni_accum_blk16(aF_blk, bF_blk, wl, j0, jb, n_b, acc_a, acc_b);
}

static void m_gfni_proj_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    m_gfni_proj_ctx_t *ctx = (m_gfni_proj_ctx_t *)vctx;
    int rk = ctx->rk, n_cg = 32 >> rk, n_tasks = n_cg * 2;
    int n_b = (rk == 0) ? 1 : (rk == 1 ? 3 : 9);
    int sh = 5 - rk;
    for (int task = tid; task < n_tasks; task += nt) {
        int cg = task >> 1, lh = task & 1;
        uint8_t a_bytes[9][64][32], b_bytes[9][64][32];
        __m512i acc_a[9][32], acc_b[9][32];
        memset(acc_a, 0, (size_t)n_b * 32u * sizeof(__m512i));
        memset(acc_b, 0, (size_t)n_b * 32u * sizeof(__m512i));
        m_gfni_pass32_lh(ctx->X_bytes, ctx->Y_bytes, ctx->wl, rk, cg, lh, acc_a, acc_b);
        for (int bk = 0; bk < n_b; bk++) {
            for (int l = 0; l < 32; l++) {
                uint8_t ta[64] __attribute__((aligned(64))), tb[64] __attribute__((aligned(64)));
                _mm512_store_si512(ta, acc_a[bk][l]); _mm512_store_si512(tb, acc_b[bk][l]);
                for (int lane = 0; lane < 64; lane++) {
                    a_bytes[bk][lane][l] = ta[lane];
                    b_bytes[bk][lane][l] = tb[lane];
                }
            }
        }
        for (int lane = 0; lane < 64; lane++) {
            p1_fe_t g_acc = p1_zero();
            for (int bk = 0; bk < n_b; bk++) {
                p1_fe_t fa = { psi_inv_16bytes(a_bytes[bk][lane]), psi_inv_16bytes(a_bytes[bk][lane] + 16) };
                p1_fe_t fb = { psi_inv_16bytes(b_bytes[bk][lane]), psi_inv_16bytes(b_bytes[bk][lane] + 16) };
                p1_fe_t f  = p1_add(fa, p1_mul_base(fb, g_m_theta));
                g_acc = p1_add(g_acc, p1_mul(ctx->L_w[bk], f));
            }
            int l_idx = lh * 64 + lane;
            ctx->G_out[(l_idx << sh) | cg] = g_acc;
        }
    }
}

typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    const p1_fe_t *wh_j;
    int            rk; /* 3, 4, 5 */
    __m512i u_matrix[32][4], v_matrix[32][4];
    gf128_t       *Ul_out, *Uh_out, *Vl_out, *Vh_out;
    p1_fe_t        p_G[MAX_WORKERS][512];
} m_proj_stream_ctx_t;

/* Each eight-byte input group maps to eight independent 256-bit values.
 * The four GFNI matrices emit eight output bytes each, including both
 * extension-field halves in one traversal of the input rows. */
static void rs32_projection_matrices(const p1_fe_t *eq, int count, const gf128_t map[256],
                                     __m512i matrices[32][4]) {
    for (int k = 0; k < count; k++) {
        uint64_t rows[32] = {0};
        for (int bit = 0; bit < 8; bit++) {
            p1_fe_t contribution = p1_mul_base(eq[k], map[1u << bit]);
            uint8_t bytes[32];
            memcpy(bytes, &contribution, sizeof(bytes));
            /* GFNI encodes output bit b in matrix byte 7-b. */
            for (int j = 0; j < 32; j++)
                for (int b = 0; b < 8; b++)
                    rows[j] |= (uint64_t)((bytes[j] >> b) & 1u) << (8*(7-b) + bit);
        }
        memcpy(matrices[k], rows, sizeof(rows));
    }
}

static void rs32_project_64(const uint8_t *first, const uint8_t *second, int count,
                            const __m512i matrices[32][4], __m512i low[16], __m512i high[16]) {
    /* Within each 8 by 8 byte block, change from byte-major to word-major. */
    const __m512i transpose = _mm512_setr_epi64(
        0x3830282018100800ULL, 0x3931292119110901ULL, 0x3a322a221a120a02ULL, 0x3b332b231b130b03ULL,
        0x3c342c241c140c04ULL, 0x3d352d251d150d05ULL, 0x3e362e261e160e06ULL, 0x3f372f271f170f07ULL);
    const __m512i lower = _mm512_setr_epi64(0,8,1,9,2,10,3,11);
    const __m512i upper = _mm512_setr_epi64(4,12,5,13,6,14,7,15);
    /* Stage the strided rows once; the two lane groups share these loads. */
    __m512i rows[32];
    for (int k = 0; k < count; k++) {
        __m512i row = _mm512_load_si512(first + (size_t)k*X_STRIDE);
        if (second) row = _mm512_xor_si512(row, _mm512_load_si512(second + (size_t)k*X_STRIDE));
        rows[k] = row;
    }
    for (int group = 0; group < 8; group += 4) {
        __m512i accum[4][4] = {{0}};
        for (int k = 0; k < count; k++) {
            for (int h = 0; h < 4; h++) {
                __m512i word = _mm512_permutexvar_epi64(_mm512_set1_epi64(group+h), rows[k]);
                for (int j = 0; j < 4; j++)
                    accum[h][j] = _mm512_xor_si512(accum[h][j],
                                  _mm512_gf2p8affine_epi64_epi8(word, matrices[k][j], 0));
            }
        }
        for (int h = 0; h < 4; h++) {
            for (int j = 0; j < 4; j++)
                accum[h][j] = _mm512_permutexvar_epi8(transpose, accum[h][j]);
            int i = 2*(group+h);
            low[i] = _mm512_permutex2var_epi64(accum[h][0], lower, accum[h][1]);
            low[i+1] = _mm512_permutex2var_epi64(accum[h][0], upper, accum[h][1]);
            high[i] = _mm512_permutex2var_epi64(accum[h][2], lower, accum[h][3]);
            high[i+1] = _mm512_permutex2var_epi64(accum[h][2], upper, accum[h][3]);
        }
    }
}


static void m_proj_stream_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    m_proj_stream_ctx_t *ctx = (m_proj_stream_ctx_t *)vctx;
    uint32_t H_per = P1_N_HH / (uint32_t)nt;
    uint32_t H0 = (uint32_t)tid * H_per, H1 = (tid == nt - 1) ? P1_N_HH : H0 + H_per;
    int rk = ctx->rk, K = 1 << rk, n_pairs = 1 << (5 - rk);
    const __m512i idx_lo = _mm512_setr_epi64(0,1, 8,9, 2,3, 10,11);
    const __m512i idx_hi = _mm512_setr_epi64(4,5, 12,13, 6,7, 14,15);
    __m512i g_lo[4][32], g_hi[4][32]; memset(g_lo, 0, sizeof(g_lo)); memset(g_hi, 0, sizeof(g_hi));
    for (uint32_t H = H0; H < H1; H++) {
        for (int r = 0; r < N_ROUNDS; r++) {
            p1_fe_t w = ctx->wh_j[H * 10u + (uint32_t)r];
            m_gf256_pre_x4_t wp = m_gf256_prep_x4(w);
            for (int lh = 0; lh < 2; lh++) {
                uint32_t h_base = (H << 7) + (uint32_t)lh * 64u;
                size_t rbase = (size_t)r * 64u * X_STRIDE + h_base;
                const uint8_t *Xr = ctx->X_bytes + rbase, *Yr = ctx->Y_bytes + rbase;
                if (rk < 5) {
                    __m512i dul[16], duh[16], dvl[16], dvh[16];
                    for (int p = 0; p < n_pairs; p++) {
                        size_t o0 = (size_t)(2*p*K)*X_STRIDE, o1 = (size_t)((2*p+1)*K)*X_STRIDE;
                        rs32_project_64(Xr+o0, Xr+o1, K, ctx->u_matrix, dul, duh);
                        rs32_project_64(Yr+o0, Yr+o1, K, ctx->v_matrix, dvl, dvh);
                        for (int q = 0; q < 16; q++) {
                            __m512i pl, ph, tl, th;
                            m_gf256_mul_fast_x4(dul[q], duh[q], dvl[q], dvh[q], &pl, &ph);
                            m_gf256_mul_pre_x4(&wp, pl, ph, &tl, &th);
                            int gi = lh * 16 + q;
                            g_lo[p][gi] = _mm512_xor_si512(g_lo[p][gi], tl);
                            g_hi[p][gi] = _mm512_xor_si512(g_hi[p][gi], th);
                        }
                    }
                } else {
                    __m512i u0l[16], u0h[16], u1l[16], u1h[16], v0l[16], v0h[16], v1l[16], v1h[16];
                    rs32_project_64(Xr, NULL, 32, ctx->u_matrix, u0l, u0h);
                    rs32_project_64(Xr + 32u*X_STRIDE, NULL, 32, ctx->u_matrix, u1l, u1h);
                    rs32_project_64(Yr, NULL, 32, ctx->v_matrix, v0l, v0h);
                    rs32_project_64(Yr + 32u*X_STRIDE, NULL, 32, ctx->v_matrix, v1l, v1h);
                    size_t dst_r = (size_t)r * (2u * N_HASHES) + 2u * h_base;
                    for (int q = 0; q < 16; q++) {
                        size_t d = dst_r + 8u * (size_t)q;
                        _mm512_storeu_si512(&ctx->Ul_out[d+0], _mm512_permutex2var_epi64(u0l[q], idx_lo, u1l[q]));
                        _mm512_storeu_si512(&ctx->Ul_out[d+4], _mm512_permutex2var_epi64(u0l[q], idx_hi, u1l[q]));
                        _mm512_storeu_si512(&ctx->Uh_out[d+0], _mm512_permutex2var_epi64(u0h[q], idx_lo, u1h[q]));
                        _mm512_storeu_si512(&ctx->Uh_out[d+4], _mm512_permutex2var_epi64(u0h[q], idx_hi, u1h[q]));
                        _mm512_storeu_si512(&ctx->Vl_out[d+0], _mm512_permutex2var_epi64(v0l[q], idx_lo, v1l[q]));
                        _mm512_storeu_si512(&ctx->Vl_out[d+4], _mm512_permutex2var_epi64(v0l[q], idx_hi, v1l[q]));
                        _mm512_storeu_si512(&ctx->Vh_out[d+0], _mm512_permutex2var_epi64(v0h[q], idx_lo, v1h[q]));
                        _mm512_storeu_si512(&ctx->Vh_out[d+4], _mm512_permutex2var_epi64(v0h[q], idx_hi, v1h[q]));
                        __m512i pl, ph, tl, th;
                        m_gf256_mul_fast_x4(_mm512_xor_si512(u0l[q],u1l[q]), _mm512_xor_si512(u0h[q],u1h[q]),
                                            _mm512_xor_si512(v0l[q],v1l[q]), _mm512_xor_si512(v0h[q],v1h[q]), &pl, &ph);
                        m_gf256_mul_pre_x4(&wp, pl, ph, &tl, &th);
                        int gi = lh * 16 + q;
                        g_lo[0][gi] = _mm512_xor_si512(g_lo[0][gi], tl);
                        g_hi[0][gi] = _mm512_xor_si512(g_hi[0][gi], th);
                    }
                }
            }
        }
    }
    int sh = 5 - rk;
    for (int p = 0; p < n_pairs; p++) for (int gi = 0; gi < 32; gi++) {
        gf128_t lo4[4], hi4[4]; _mm512_storeu_si512(lo4, g_lo[p][gi]); _mm512_storeu_si512(hi4, g_hi[p][gi]);
        for (int lane = 0; lane < 4; lane++) ctx->p_G[tid][((gi*4+lane)<<sh)|p] = (p1_fe_t){ lo4[lane], hi4[lane] };
    }
}

typedef struct {
    const gf128_t *Ucl, *Uch, *Vcl, *Vch;
    gf128_t       *Unl, *Unh, *Vnl, *Vnh;
    const p1_fe_t *wh_j;
    p1_fe_t        z_prev;
    int            rk, n_b;
    p1_fe_t        p_G[MAX_WORKERS][64], p_P6[MAX_WORKERS][128];
} m_proj_low_ctx_t;

static void m_proj_low_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    m_proj_low_ctx_t *ctx = (m_proj_low_ctx_t *)vctx;
    uint32_t H_per = P1_N_HH / (uint32_t)nt;
    uint32_t H0 = (uint32_t)tid * H_per, H1 = (tid == nt - 1) ? P1_N_HH : H0 + H_per;
    int n_b = ctx->n_b, cur_l = 2 * n_b, do_p6 = (ctx->rk == 6);
    p1_fe_t zp = ctx->z_prev;
    m_gf256_pre_x4_t zpp = m_gf256_prep_x4(zp);
    const __m512i i_even = _mm512_setr_epi64(0,1, 4,5, 8,9, 12,13);
    const __m512i i_odd  = _mm512_setr_epi64(2,3, 6,7, 10,11, 14,15);
    gf128_t loc_Gl[64] __attribute__((aligned(64))), loc_Gh[64] __attribute__((aligned(64)));
    gf128_t loc_P6l[128] __attribute__((aligned(64))), loc_P6h[128] __attribute__((aligned(64)));
    memset(loc_Gl, 0, sizeof(loc_Gl)); memset(loc_Gh, 0, sizeof(loc_Gh));
    if (do_p6) { memset(loc_P6l, 0, sizeof(loc_P6l)); memset(loc_P6h, 0, sizeof(loc_P6h)); }
    size_t in_str = (size_t)cur_l * 2u * P1_N_HH, out_str = (size_t)cur_l * P1_N_HH;
    for (int r = 0; r < N_ROUNDS; r++) {
        const gf128_t *ucl_r=ctx->Ucl+(size_t)r*in_str, *uch_r=ctx->Uch+(size_t)r*in_str;
        const gf128_t *vcl_r=ctx->Vcl+(size_t)r*in_str, *vch_r=ctx->Vch+(size_t)r*in_str;
        gf128_t *unl_r=ctx->Unl+(size_t)r*out_str, *unh_r=ctx->Unh+(size_t)r*out_str;
        gf128_t *vnl_r=ctx->Vnl+(size_t)r*out_str, *vnh_r=ctx->Vnh+(size_t)r*out_str;
        for (uint32_t H = H0; H < H1; H++) {
            p1_fe_t w = ctx->wh_j[H * 10u + (uint32_t)r];
            m_gf256_pre_x4_t wp = m_gf256_prep_x4(w);
            const gf128_t *ucl=ucl_r+(size_t)H*(size_t)(2*cur_l), *uch=uch_r+(size_t)H*(size_t)(2*cur_l);
            const gf128_t *vcl=vcl_r+(size_t)H*(size_t)(2*cur_l), *vch=vch_r+(size_t)H*(size_t)(2*cur_l);
            gf128_t *unl=unl_r+(size_t)H*(size_t)cur_l, *unh=unh_r+(size_t)H*(size_t)cur_l;
            gf128_t *vnl=vnl_r+(size_t)H*(size_t)cur_l, *vnh=vnh_r+(size_t)H*(size_t)cur_l;
            int b = 0;
            for (; b + 4 <= n_b; b += 4) {
                __m512i p0l=_mm512_loadu_si512(&ucl[4*b+0]), p1l=_mm512_loadu_si512(&ucl[4*b+4]), p2l=_mm512_loadu_si512(&ucl[4*b+8]), p3l=_mm512_loadu_si512(&ucl[4*b+12]);
                __m512i p0h=_mm512_loadu_si512(&uch[4*b+0]), p1h=_mm512_loadu_si512(&uch[4*b+4]), p2h=_mm512_loadu_si512(&uch[4*b+8]), p3h=_mm512_loadu_si512(&uch[4*b+12]);
                __m512i q0l=_mm512_loadu_si512(&vcl[4*b+0]), q1l=_mm512_loadu_si512(&vcl[4*b+4]), q2l=_mm512_loadu_si512(&vcl[4*b+8]), q3l=_mm512_loadu_si512(&vcl[4*b+12]);
                __m512i q0h=_mm512_loadu_si512(&vch[4*b+0]), q1h=_mm512_loadu_si512(&vch[4*b+4]), q2h=_mm512_loadu_si512(&vch[4*b+8]), q3h=_mm512_loadu_si512(&vch[4*b+12]);
                __m512i u0l=_mm512_permutex2var_epi64(p0l,i_even,p1l),u1l=_mm512_permutex2var_epi64(p0l,i_odd,p1l);
                __m512i u0h=_mm512_permutex2var_epi64(p0h,i_even,p1h),u1h=_mm512_permutex2var_epi64(p0h,i_odd,p1h);
                __m512i u2l=_mm512_permutex2var_epi64(p2l,i_even,p3l),u3l=_mm512_permutex2var_epi64(p2l,i_odd,p3l);
                __m512i u2h=_mm512_permutex2var_epi64(p2h,i_even,p3h),u3h=_mm512_permutex2var_epi64(p2h,i_odd,p3h);
                __m512i v0l=_mm512_permutex2var_epi64(q0l,i_even,q1l),v1l=_mm512_permutex2var_epi64(q0l,i_odd,q1l);
                __m512i v0h=_mm512_permutex2var_epi64(q0h,i_even,q1h),v1h=_mm512_permutex2var_epi64(q0h,i_odd,q1h);
                __m512i v2l=_mm512_permutex2var_epi64(q2l,i_even,q3l),v3l=_mm512_permutex2var_epi64(q2l,i_odd,q3l);
                __m512i v2h=_mm512_permutex2var_epi64(q2h,i_even,q3h),v3h=_mm512_permutex2var_epi64(q2h,i_odd,q3h);
                __m512i fl, fh;
                m_gf256_mul_pre_x4(&zpp,_mm512_xor_si512(u0l,u1l),_mm512_xor_si512(u0h,u1h),&fl,&fh); __m512i uf0l=_mm512_xor_si512(u0l,fl),uf0h=_mm512_xor_si512(u0h,fh);
                m_gf256_mul_pre_x4(&zpp,_mm512_xor_si512(u2l,u3l),_mm512_xor_si512(u2h,u3h),&fl,&fh); __m512i uf1l=_mm512_xor_si512(u2l,fl),uf1h=_mm512_xor_si512(u2h,fh);
                m_gf256_mul_pre_x4(&zpp,_mm512_xor_si512(v0l,v1l),_mm512_xor_si512(v0h,v1h),&fl,&fh); __m512i vf0l=_mm512_xor_si512(v0l,fl),vf0h=_mm512_xor_si512(v0h,fh);
                m_gf256_mul_pre_x4(&zpp,_mm512_xor_si512(v2l,v3l),_mm512_xor_si512(v2h,v3h),&fl,&fh); __m512i vf1l=_mm512_xor_si512(v2l,fl),vf1h=_mm512_xor_si512(v2h,fh);
                _mm512_storeu_si512(&unl[2*b+0],uf0l); _mm512_storeu_si512(&unl[2*b+4],uf1l);
                _mm512_storeu_si512(&unh[2*b+0],uf0h); _mm512_storeu_si512(&unh[2*b+4],uf1h);
                _mm512_storeu_si512(&vnl[2*b+0],vf0l); _mm512_storeu_si512(&vnl[2*b+4],vf1l);
                _mm512_storeu_si512(&vnh[2*b+0],vf0h); _mm512_storeu_si512(&vnh[2*b+4],vf1h);
                if (do_p6) {
                    __m512i ml, mh, tl, th;
                    m_gf256_mul_fast_x4(uf0l,uf0h,vf0l,vf0h,&ml,&mh); m_gf256_mul_pre_x4(&wp,ml,mh,&tl,&th);
                    _mm512_store_si512(&loc_P6l[2*b+0], _mm512_xor_si512(_mm512_load_si512(&loc_P6l[2*b+0]), tl));
                    _mm512_store_si512(&loc_P6h[2*b+0], _mm512_xor_si512(_mm512_load_si512(&loc_P6h[2*b+0]), th));
                    m_gf256_mul_fast_x4(uf1l,uf1h,vf1l,vf1h,&ml,&mh); m_gf256_mul_pre_x4(&wp,ml,mh,&tl,&th);
                    _mm512_store_si512(&loc_P6l[2*b+4], _mm512_xor_si512(_mm512_load_si512(&loc_P6l[2*b+4]), tl));
                    _mm512_store_si512(&loc_P6h[2*b+4], _mm512_xor_si512(_mm512_load_si512(&loc_P6h[2*b+4]), th));
                }
                __m512i ue_l=_mm512_permutex2var_epi64(uf0l,i_even,uf1l),uo_l=_mm512_permutex2var_epi64(uf0l,i_odd,uf1l);
                __m512i ue_h=_mm512_permutex2var_epi64(uf0h,i_even,uf1h),uo_h=_mm512_permutex2var_epi64(uf0h,i_odd,uf1h);
                __m512i ve_l=_mm512_permutex2var_epi64(vf0l,i_even,vf1l),vo_l=_mm512_permutex2var_epi64(vf0l,i_odd,vf1l);
                __m512i ve_h=_mm512_permutex2var_epi64(vf0h,i_even,vf1h),vo_h=_mm512_permutex2var_epi64(vf0h,i_odd,vf1h);
                __m512i ml, mh, tl, th;
                m_gf256_mul_fast_x4(_mm512_xor_si512(ue_l,uo_l),_mm512_xor_si512(ue_h,uo_h),_mm512_xor_si512(ve_l,vo_l),_mm512_xor_si512(ve_h,vo_h),&ml,&mh);
                m_gf256_mul_pre_x4(&wp,ml,mh,&tl,&th);
                _mm512_store_si512(&loc_Gl[b], _mm512_xor_si512(_mm512_load_si512(&loc_Gl[b]), tl));
                _mm512_store_si512(&loc_Gh[b], _mm512_xor_si512(_mm512_load_si512(&loc_Gh[b]), th));
            }
            for (; b < n_b; b++) {
                p1_fe_t u0a={ucl[4*b+0],uch[4*b+0]},u0b={ucl[4*b+1],uch[4*b+1]},u1a={ucl[4*b+2],uch[4*b+2]},u1b={ucl[4*b+3],uch[4*b+3]};
                p1_fe_t v0a={vcl[4*b+0],vch[4*b+0]},v0b={vcl[4*b+1],vch[4*b+1]},v1a={vcl[4*b+2],vch[4*b+2]},v1b={vcl[4*b+3],vch[4*b+3]};
                p1_fe_t fu0=p1_add(u0a,p1_mul(zp,p1_add(u0a,u0b))),fu1=p1_add(u1a,p1_mul(zp,p1_add(u1a,u1b)));
                p1_fe_t fv0=p1_add(v0a,p1_mul(zp,p1_add(v0a,v0b))),fv1=p1_add(v1a,p1_mul(zp,p1_add(v1a,v1b)));
                unl[2*b+0]=fu0.lo; unh[2*b+0]=fu0.hi; unl[2*b+1]=fu1.lo; unh[2*b+1]=fu1.hi;
                vnl[2*b+0]=fv0.lo; vnh[2*b+0]=fv0.hi; vnl[2*b+1]=fv1.lo; vnh[2*b+1]=fv1.hi;
                p1_fe_t gadd = p1_mul(w, p1_mul(p1_add(fu0,fu1), p1_add(fv0,fv1)));
                loc_Gl[b] = gf128_add(loc_Gl[b], gadd.lo); loc_Gh[b] = gf128_add(loc_Gh[b], gadd.hi);
            }
        }
    }
    for (int b = 0; b < n_b; b++) ctx->p_G[tid][b] = (p1_fe_t){ loc_Gl[b], loc_Gh[b] };
    if (do_p6) for (int b = 0; b < 128; b++) ctx->p_P6[tid][b] = (p1_fe_t){ loc_P6l[b], loc_P6h[b] };
}

/* Fold the preceding challenge and accumulate this round's message in the
 * same traversal. Each permutation round owns a disjoint set of hash rows. */
typedef struct {
    const gf128_t *ul, *uh, *vl, *vh;
    gf128_t *out_ul, *out_uh, *out_vl, *out_vh;
    const p1_fe_t *eq;
    p1_fe_t previous, s0[N_ROUNDS], sinf[N_ROUNDS];
    uint32_t count;
    int use_alt;
} rs32_high_fold_t;

static inline void rs32_fold_four(const gf128_t *lo, const gf128_t *hi,
                                  const m_gf256_pre_x4_t *z, __m512i *fl, __m512i *fh) {
    __m512i el, ol, eh, oh, ml, mh;
    deinterleave_x4(_mm512_load_si512(lo), _mm512_load_si512(lo + 4), &el, &ol);
    deinterleave_x4(_mm512_load_si512(hi), _mm512_load_si512(hi + 4), &eh, &oh);
    m_gf256_mul_pre_x4(z, _mm512_xor_si512(el, ol), _mm512_xor_si512(eh, oh), &ml, &mh);
    *fl = _mm512_xor_si512(el, ml);
    *fh = _mm512_xor_si512(eh, mh);
}

static void rs32_high_fold_worker(int tid, int nt, void *arg, thread_scratch_t *scratch) {
    (void)scratch;
    rs32_high_fold_t *ctx = arg;
    const uint32_t count = ctx->count;
    m_gf256_pre_x4_t z = m_gf256_prep_x4(ctx->previous);
    for (int r = tid; r < N_ROUNDS; r += nt) {
        size_t dst = (size_t)r * count, src = 2 * dst;
        p1_unred_acc_t a0, ai;
        p1_acc_zero(&a0); p1_acc_zero(&ai);
        uint32_t h = 0;
        for (; h + 4 <= count/2; h += 4) {
            __m512i ul[2], uh[2], vl[2], vh[2];
            for (int k = 0; k < 2; k++) {
                uint32_t pos = 2*h + 4*k;
                rs32_fold_four(ctx->ul + src + 2*pos, ctx->uh + src + 2*pos, &z, &ul[k], &uh[k]);
                rs32_fold_four(ctx->vl + src + 2*pos, ctx->vh + src + 2*pos, &z, &vl[k], &vh[k]);
                _mm512_store_si512(ctx->out_ul + dst + pos, ul[k]);
                _mm512_store_si512(ctx->out_uh + dst + pos, uh[k]);
                _mm512_store_si512(ctx->out_vl + dst + pos, vl[k]);
                _mm512_store_si512(ctx->out_vh + dst + pos, vh[k]);
            }
            __m512i eu, ou, euh, ouh, ev, ov, evh, ovh, wl, wh, pl, ph;
            deinterleave_x4(ul[0], ul[1], &eu, &ou);
            deinterleave_x4(uh[0], uh[1], &euh, &ouh);
            deinterleave_x4(vl[0], vl[1], &ev, &ov);
            deinterleave_x4(vh[0], vh[1], &evh, &ovh);
            deinterleave_x4(_mm512_loadu_si512(ctx->eq+h), _mm512_loadu_si512(ctx->eq+h+2), &wl, &wh);
            m_gf256_mul_fast_x4(ctx->use_alt ? ou : eu, ctx->use_alt ? ouh : euh,
                                ctx->use_alt ? ov : ev, ctx->use_alt ? ovh : evh, &pl, &ph);
            p1_madd_unred_x4(pl, ph, wl, wh, &a0);
            m_gf256_mul_fast_x4(_mm512_xor_si512(eu, ou), _mm512_xor_si512(euh, ouh),
                                _mm512_xor_si512(ev, ov), _mm512_xor_si512(evh, ovh), &pl, &ph);
            p1_madd_unred_x4(pl, ph, wl, wh, &ai);
        }
        p1_fe_t s0 = p1_acc_finish(&a0), si = p1_acc_finish(&ai);
        for (; h < count/2; h++) {
            p1_fe_t u[2], v[2];
            for (int k = 0; k < 2; k++) {
                uint32_t pos = 2*h+k;
                size_t j = src + 2*pos;
                p1_fe_t u0 = {ctx->ul[j], ctx->uh[j]}, u1 = {ctx->ul[j+1], ctx->uh[j+1]};
                p1_fe_t v0 = {ctx->vl[j], ctx->vh[j]}, v1 = {ctx->vl[j+1], ctx->vh[j+1]};
                u[k] = p1_add(u0, p1_mul(ctx->previous, p1_add(u0, u1)));
                v[k] = p1_add(v0, p1_mul(ctx->previous, p1_add(v0, v1)));
                ctx->out_ul[dst+pos] = u[k].lo; ctx->out_uh[dst+pos] = u[k].hi;
                ctx->out_vl[dst+pos] = v[k].lo; ctx->out_vh[dst+pos] = v[k].hi;
            }
            s0 = p1_add(s0, p1_mul(ctx->eq[h], p1_mul(u[ctx->use_alt], v[ctx->use_alt])));
            si = p1_add(si, p1_mul(ctx->eq[h], p1_mul(p1_add(u[0], u[1]), p1_add(v[0], v[1]))));
        }
        ctx->s0[r] = s0; ctx->sinf[r] = si;
    }
}

/* ==================== 4. STAGE 4: SINGLE-PASS 256-BIT O1, FAST BRIDGE, 7R/RADIX/LEGACY, COMMON-MASK WIRING ==================== */
/* Workload descriptor (public, application-independent):
 *   wl_mode=0: Independent permutations
 *   wl_mode=1: Fixed 16-step connected chains (M(s+1,g,l) == O(s,g,l) for s=0..14)
 *   wl_mode=2: Variable-length connected chains (active[s,g] in {0,1}; active[s,g]*(M(s+1,g,l)+O(s,g,l))==0)
 *   wl_mode=3: Generic binary Merkle paths (dir[s,g] in {0,1}; M[dir?32..63:0..31](s+1,g,l) == O[0..31](s,g,l)) */
#define M_N_STEPS 16u
#define M_N_GRPS  (P1_N_HH >> 4) /* 4 at 8K, 8 at 16K, 32 at 64K, 128 at 262K */

static inline int m_var_active(uint32_t s, uint32_t g) {
    /* Deterministic public variable-length profile: chain lengths vary cleanly across 2..16! */
    uint32_t len = 2u + ((g * 7u + 3u) % 15u); /* length in [2..16] => active transitions s in [0..len-2] */
    return (s + 1u < len) ? 1 : 0;
}
static inline int m_merkle_dir(uint32_t s, uint32_t g) {
    return (int)(((g * 13u + s * 5u + 1u) >> 1) & 1u); /* 0 = left child (bytes 0..31), 1 = right child (bytes 32..63) */
}

static inline void m_collapse_256_fast(__m256i *bkt, p1_fe_t out[8]) {
    __m256i r[8]; for (int i = 0; i < 8; i++) r[i] = _mm256_setzero_si256();
    for (int i=0;i<128;i++){r[7]=_mm256_xor_si256(r[7],bkt[i+128]);bkt[i]=_mm256_xor_si256(bkt[i],bkt[i+128]);}
    for (int i=0;i< 64;i++){r[6]=_mm256_xor_si256(r[6],bkt[i+ 64]);bkt[i]=_mm256_xor_si256(bkt[i],bkt[i+ 64]);}
    for (int i=0;i< 32;i++){r[5]=_mm256_xor_si256(r[5],bkt[i+ 32]);bkt[i]=_mm256_xor_si256(bkt[i],bkt[i+ 32]);}
    for (int i=0;i< 16;i++){r[4]=_mm256_xor_si256(r[4],bkt[i+ 16]);bkt[i]=_mm256_xor_si256(bkt[i],bkt[i+ 16]);}
    for (int i=0;i<  8;i++){r[3]=_mm256_xor_si256(r[3],bkt[i+  8]);bkt[i]=_mm256_xor_si256(bkt[i],bkt[i+  8]);}
    for (int i=0;i<  4;i++){r[2]=_mm256_xor_si256(r[2],bkt[i+  4]);bkt[i]=_mm256_xor_si256(bkt[i],bkt[i+  4]);}
    for (int i=0;i<  2;i++){r[1]=_mm256_xor_si256(r[1],bkt[i+  2]);bkt[i]=_mm256_xor_si256(bkt[i],bkt[i+  2]);}
    r[0] = bkt[1];
    for (int i=0;i<8;i++) _mm256_storeu_si256((__m256i *)&out[i], r[i]);
}

static inline void m_bkt_accum_512(const uint64_t *pm64, const __m256i *wm, uint32_t cnt, __m256i bkt[8][256]) {
    for (uint32_t u = 0; u < cnt; u++) {
        uint64_t w = pm64[(size_t)u * 2u];
        __m256i ek = _mm256_load_si256(&wm[u]);
        bkt[0][(uint8_t)(w)]       = _mm256_xor_si256(bkt[0][(uint8_t)(w)],       ek);
        bkt[1][(uint8_t)(w >> 8)]  = _mm256_xor_si256(bkt[1][(uint8_t)(w >> 8)],  ek);
        bkt[2][(uint8_t)(w >> 16)] = _mm256_xor_si256(bkt[2][(uint8_t)(w >> 16)], ek);
        bkt[3][(uint8_t)(w >> 24)] = _mm256_xor_si256(bkt[3][(uint8_t)(w >> 24)], ek);
        bkt[4][(uint8_t)(w >> 32)] = _mm256_xor_si256(bkt[4][(uint8_t)(w >> 32)], ek);
        bkt[5][(uint8_t)(w >> 40)] = _mm256_xor_si256(bkt[5][(uint8_t)(w >> 40)], ek);
        bkt[6][(uint8_t)(w >> 48)] = _mm256_xor_si256(bkt[6][(uint8_t)(w >> 48)], ek);
        bkt[7][(uint8_t)(w >> 56)] = _mm256_xor_si256(bkt[7][(uint8_t)(w >> 56)], ek);
    }
}

static inline void m_mul_accum_64(const p1_fe_t tmp[64], __m512i ehl, __m512i ehh, p1_fe_t *dst) {
    for (int j = 0; j < 64; j += 4) {
        gf128_t tl[4]={tmp[j].lo,tmp[j+1].lo,tmp[j+2].lo,tmp[j+3].lo}, th[4]={tmp[j].hi,tmp[j+1].hi,tmp[j+2].hi,tmp[j+3].hi};
        __m512i ml, mh; gf256_mul_soa_x4(ehl, ehh, _mm512_loadu_si512(tl), _mm512_loadu_si512(th), &ml, &mh);
        gf128_t ol[4], oh[4]; _mm512_storeu_si512(ol, ml); _mm512_storeu_si512(oh, mh);
        for (int k = 0; k < 4; k++) { dst[j+k].lo = gf128_add(dst[j+k].lo, ol[k]); dst[j+k].hi = gf128_add(dst[j+k].hi, oh[k]); }
    }
}

#ifdef MITHRIL_O1_PARITY
#include "o1/dense_cpu.h"
#endif

typedef struct {
    int            wl_mode;
    const uint8_t *polys[N_POLYS];
    const p1_fe_t *W_az;        /* [N_POLYS * 2048] */
    const p1_fe_t *W_link_M0;   /* [512] full (wl=1,2) or lo32 (wl=3 dir=0) */
    const p1_fe_t *W_link_M1;   /* [512] hi32 (wl=3 dir=1) */
    const p1_fe_t *W_link_O;    /* [512] full (wl=1,2) or lo32 (wl=3) */
    const p1_fe_t *eq_hh_z, *eq_lM0, *eq_lM1, *eq_lO;
    p1_fe_t        partial_s[MAX_WORKERS][128];
#ifdef MITHRIL_O1_PARITY
    o1_row_bits packed_weights[256];
#endif
} m_o1_ctx_t;

static void m_o1_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    m_o1_ctx_t *ctx = (m_o1_ctx_t *)vctx;
    uint32_t hh_per = P1_N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = (tid == nt - 1) ? P1_N_HH : hh0 + hh_per;
    __m256i bkt[8][256] __attribute__((aligned(64)));
    p1_fe_t *ps = ctx->partial_s[tid]; memset(ps, 0, 128 * sizeof(p1_fe_t));
    p1_fe_t tmp[64] __attribute__((aligned(64)));
    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i ehl = gf128_bcast_x4(ctx->eq_hh_z[hh].lo), ehh = gf128_bcast_x4(ctx->eq_hh_z[hh].hi);
        uint32_t v_base = hh << 11;
        for (int half = 0; half < 2; half++) {
#ifdef MITHRIL_O1_PARITY
            o1_project_half(ctx->polys, hh, half, ctx->packed_weights, tmp);
#else
            memset(bkt, 0, sizeof(bkt));
            for (int m = 0; m < N_POLYS; m++)
                m_bkt_accum_512((const uint64_t *)ctx->polys[m] + (size_t)v_base*2u + (size_t)half,
                                (const __m256i *)(ctx->W_az + (size_t)m * 2048u), 2048u, bkt);
            for (int b = 0; b < 8; b++) m_collapse_256_fast(bkt[b], &tmp[b * 8]);
#endif
            m_mul_accum_64(tmp, ehl, ehh, ps + half * 64);

            if (ctx->wl_mode != 0) {
                if (!p1_eq(ctx->eq_lM0[hh], p1_zero())) {
                    memset(bkt, 0, sizeof(bkt));
                    m_bkt_accum_512((const uint64_t *)ctx->polys[0] + (size_t)v_base*2u + (size_t)half,
                                    (const __m256i *)ctx->W_link_M0, 512u, bkt);
                    for (int b = 0; b < 8; b++) m_collapse_256_fast(bkt[b], &tmp[b * 8]);
                    m_mul_accum_64(tmp, gf128_bcast_x4(ctx->eq_lM0[hh].lo), gf128_bcast_x4(ctx->eq_lM0[hh].hi), ps + half * 64);
                }
                if (ctx->wl_mode == 3 && !p1_eq(ctx->eq_lM1[hh], p1_zero())) {
                    memset(bkt, 0, sizeof(bkt));
                    m_bkt_accum_512((const uint64_t *)ctx->polys[0] + (size_t)v_base*2u + (size_t)half,
                                    (const __m256i *)ctx->W_link_M1, 512u, bkt);
                    for (int b = 0; b < 8; b++) m_collapse_256_fast(bkt[b], &tmp[b * 8]);
                    m_mul_accum_64(tmp, gf128_bcast_x4(ctx->eq_lM1[hh].lo), gf128_bcast_x4(ctx->eq_lM1[hh].hi), ps + half * 64);
                }
                if (!p1_eq(ctx->eq_lO[hh], p1_zero())) {
                    memset(bkt, 0, sizeof(bkt));
                    m_bkt_accum_512((const uint64_t *)ctx->polys[2] + (size_t)(v_base + 1536u)*2u + (size_t)half,
                                    (const __m256i *)ctx->W_link_O, 512u, bkt);
                    for (int b = 0; b < 8; b++) m_collapse_256_fast(bkt[b], &tmp[b * 8]);
                    m_mul_accum_64(tmp, gf128_bcast_x4(ctx->eq_lO[hh].lo), gf128_bcast_x4(ctx->eq_lO[hh].hi), ps + half * 64);
                }
            }
        }
    }
}

/* Fast VPSHUFB-Seek + 4-way AVX-512 p_k Bridge (works for both 8T and 16T!) */
static inline void m_apply_frob_128(gf128_t lo[128], gf128_t hi[128], const p1_frob_lut_t *fb) {
    for (int blk = 0; blk < 128; blk += 16) {
        __m512i il[4], ih[4], ol[4], oh[4];
        for (int k = 0; k < 4; k++) { il[k]=_mm512_load_si512(&lo[blk+4*k]); ih[k]=_mm512_load_si512(&hi[blk+4*k]); }
        p1_apply_frob256_16x_soa(il, ih, fb, ol, oh);
        for (int k = 0; k < 4; k++) { _mm512_store_si512(&lo[blk+4*k], ol[k]); _mm512_store_si512(&hi[blk+4*k], oh[k]); }
    }
}

static inline p1_fe_t m_dot_fe_base_128(const gf128_t lo[128], const gf128_t hi[128], const gf128_t base[128]) {
    __m512i al0=_mm512_setzero_si512(), al1=_mm512_setzero_si512(), ah0=_mm512_setzero_si512(), ah1=_mm512_setzero_si512();
    for (int j = 0; j < 128; j += 4) {
        __m512i vb = _mm512_loadu_si512(&base[j]);
        gf128_madd_unred_x4(_mm512_load_si512(&lo[j]), vb, &al0, &al1);
        gf128_madd_unred_x4(_mm512_load_si512(&hi[j]), vb, &ah0, &ah1);
    }
    return (p1_fe_t){ gf128_hsum_x4(gf128_reduce_x4(al0, al1)), gf128_hsum_x4(gf128_reduce_x4(ah0, ah1)) };
}

typedef struct { const p1_fe_t *g_vec, *d_vec; p1_fe_t *p_k, *s_g; } m_pk_ctx_t;
static void m_pk_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    m_pk_ctx_t *ctx = (m_pk_ctx_t *)vctx;
    int per = 128 / nt, s0 = tid * per, s1 = s0 + per;
    const p1_frob_lut_t *seek = (nt == 16) ? &g_m_frob_seek16[tid] : &g_m_frob_seek8[tid];
    gf128_t cgl[128] __attribute__((aligned(64))), cgh[128] __attribute__((aligned(64)));
    gf128_t cdl[128] __attribute__((aligned(64))), cdh[128] __attribute__((aligned(64)));
    for (int j = 0; j < 128; j++) {
        cgl[j] = ctx->g_vec[j].lo; cgh[j] = ctx->g_vec[j].hi;
        cdl[j] = ctx->d_vec[j].lo; cdh[j] = ctx->d_vec[j].hi;
    }
    m_apply_frob_128(cgl, cgh, seek);
    m_apply_frob_128(cdl, cdh, seek);
    for (int step = s0; step < s1; step++) {
        int k = 127 - step;
        p1_fe_t sg = m_dot_fe_base_128(cgl, cgh, g_m_beta_dual);
        p1_fe_t sd = m_dot_fe_base_128(cdl, cdh, g_beta);
        ctx->s_g[k] = sg; ctx->p_k[k] = p1_mul(sg, sd);
        if (step + 1 < s1) { m_square_128(cgl, cgh); m_square_128(cdl, cdh); }
    }
}

typedef struct { const p1_fe_t *C; int is_128; p1_frob_lut_t *fb; } m_lut_ctx_t;
static void m_lut_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    m_lut_ctx_t *ctx = (m_lut_ctx_t *)vctx;
    int r0 = (16 * tid) / nt, r1 = (16 * (tid + 1)) / nt;
    for (int row = r0; row < r1; row++) {
        gf128_t ll[8], lh[8], hl[8], hh[8];
        for (int i = 0; i < 8; i++) {
            int w = row * 8 + i;
            p1_fe_t al = p1_zero(), ah = p1_zero();
            if (ctx->is_128) {
                gf128_t bl = g_m_blo_m127[w]; p1_fe_t bh = g_m_bhi_m127[w];
                for (int step = 0; step < 128; step++) {
                    int k = 127 - step;
                    al = p1_add(al, p1_mul_base(ctx->C[k], bl));
                    ah = p1_add(ah, p1_mul(ctx->C[k], bh));
                    bl = gf128_sq(bl); bh = p1_sq(bh);
                }
            } else {
                gf128_t bl = gf128_zero(); bl.w[w >> 5] = 1u << (w & 31);
                p1_fe_t bh = p1_zero();    bh.hi.w[w >> 5] = 1u << (w & 31);
                for (int k = 0; k < 256; k++) {
                    al = p1_add(al, p1_mul_base(ctx->C[k], bl));
                    ah = p1_add(ah, p1_mul(ctx->C[k], bh));
                    bl = gf128_sq(bl); bh = p1_sq(bh);
                }
            }
            ll[i] = al.lo; lh[i] = al.hi; hl[i] = ah.lo; hh[i] = ah.hi;
        }
        build_vpshufb_byte_row(ll, ctx->fb->ll_lo[row], ctx->fb->ll_hi[row]);
        build_vpshufb_byte_row(lh, ctx->fb->lh_lo[row], ctx->fb->lh_hi[row]);
        build_vpshufb_byte_row(hl, ctx->fb->hl_lo[row], ctx->fb->hl_hi[row]);
        build_vpshufb_byte_row(hh, ctx->fb->hh_lo[row], ctx->fb->hh_hi[row]);
    }
}

/* Vectorized Multi-Selector O2 Moore + WSC R0 Worker (supports Proj-Res + Chain/Merkle!) */
typedef struct {
    int                  wl_mode;
    const uint8_t       *polys[N_POLYS];
    const gf128_t       *Wpz_l, *Wpz_h, *Wpr_l, *Wpr_h;
    const gf128_t       *Wlm0_l, *Wlm0_h, *Wlm1_l, *Wlm1_h, *Wlo_l, *Wlo_h;
    const p1_fe_t       *eq_hh_z, *eq_hh_r, *eq_lM0, *eq_lM1, *eq_lO;
    const p1_frob_lut_t *fb;
    gf128_t             *T_lo[N_POLYS], *E_lo[N_POLYS], *E_hi[N_POLYS];
    p1_fe_t              p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
    int accumulate_odd;
} m_o2_ctx_t;

static void m_o2_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    m_o2_ctx_t *ctx = (m_o2_ctx_t *)vctx;
    uint32_t hh_per = P1_N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = (tid == nt - 1) ? P1_N_HH : hh0 + hh_per;
    __m512i a0_lo=_mm512_setzero_si512(), a0_hi=_mm512_setzero_si512(), b0_lo=_mm512_setzero_si512(), b0_hi=_mm512_setzero_si512();
    __m512i a1_lo=_mm512_setzero_si512(), a1_hi=_mm512_setzero_si512(), b1_lo=_mm512_setzero_si512(), b1_hi=_mm512_setzero_si512();
    __m512i a2_lo=_mm512_setzero_si512(), a2_hi=_mm512_setzero_si512(), b2_lo=_mm512_setzero_si512(), b2_hi=_mm512_setzero_si512();
    for (uint32_t hh = hh0; hh < hh1; hh++) {
        m_gf256_pre_x4_t ehzp = m_gf256_prep_x4(ctx->eq_hh_z[hh]);
        m_gf256_pre_x4_t ehrp = m_gf256_prep_x4(ctx->eq_hh_r[hh]);
        __m512i elm0l=gf128_bcast_x4(ctx->eq_lM0[hh].lo), elm0h=gf128_bcast_x4(ctx->eq_lM0[hh].hi);
        __m512i elm1l=gf128_bcast_x4(ctx->eq_lM1[hh].lo), elm1h=gf128_bcast_x4(ctx->eq_lM1[hh].hi);
        __m512i elol =gf128_bcast_x4(ctx->eq_lO[hh].lo),  eloh =gf128_bcast_x4(ctx->eq_lO[hh].hi);
        int has_m0 = (ctx->wl_mode != 0 && !p1_eq(ctx->eq_lM0[hh], p1_zero()));
        int has_m1 = (ctx->wl_mode == 3 && !p1_eq(ctx->eq_lM1[hh], p1_zero()));
        int has_o  = (ctx->wl_mode != 0 && !p1_eq(ctx->eq_lO[hh],  p1_zero()));
        uint32_t v_base = hh << 11;
        for (int m = 0; m < N_POLYS; m++) {
            const __m512i *pm512 = (const __m512i *)ctx->polys[m];
            const gf128_t *wpzl=ctx->Wpz_l+(size_t)m*2048u, *wpzh=ctx->Wpz_h+(size_t)m*2048u;
            const gf128_t *wprl=ctx->Wpr_l+(size_t)m*2048u, *wprh=ctx->Wpr_h+(size_t)m*2048u;
            for (uint32_t u = 0; u < 2048; u += 16) {
                uint32_t blk = v_base + u;
                __m512i pin[4] = { _mm512_load_si512(&pm512[(blk>>2)+0]), _mm512_load_si512(&pm512[(blk>>2)+1]),
                                   _mm512_load_si512(&pm512[(blk>>2)+2]), _mm512_load_si512(&pm512[(blk>>2)+3]) };
                __m512i t_out[4]; apply_vpshufb_16x_zmm4(pin, g_beta_vpshufb_lo, g_beta_vpshufb_hi, t_out);
                __m512i wal[4], wah[4], wrl, wrh, eol[4], eoh[4];
                for (int k = 0; k < 4; k++) {
                    m_gf256_mul_pre_x4(&ehzp, _mm512_load_si512(&wpzl[u+4*k]), _mm512_load_si512(&wpzh[u+4*k]), &wal[k], &wah[k]);
                    m_gf256_mul_pre_x4(&ehrp, _mm512_load_si512(&wprl[u+4*k]), _mm512_load_si512(&wprh[u+4*k]), &wrl, &wrh);
                    wal[k] = _mm512_xor_si512(wal[k], wrl); wah[k] = _mm512_xor_si512(wah[k], wrh);
                    if (m == 0 && u < 512u) {
                        if (has_m0) { gf256_mul_soa_x4(elm0l,elm0h,_mm512_load_si512(&ctx->Wlm0_l[u+4*k]),_mm512_load_si512(&ctx->Wlm0_h[u+4*k]),&wrl,&wrh); wal[k]=_mm512_xor_si512(wal[k],wrl); wah[k]=_mm512_xor_si512(wah[k],wrh); }
                        if (has_m1) { gf256_mul_soa_x4(elm1l,elm1h,_mm512_load_si512(&ctx->Wlm1_l[u+4*k]),_mm512_load_si512(&ctx->Wlm1_h[u+4*k]),&wrl,&wrh); wal[k]=_mm512_xor_si512(wal[k],wrl); wah[k]=_mm512_xor_si512(wah[k],wrh); }
                    } else if (m == 2 && u >= 1536u && has_o) {
                        gf256_mul_soa_x4(elol,eloh,_mm512_load_si512(&ctx->Wlo_l[(u-1536u)+4*k]),_mm512_load_si512(&ctx->Wlo_h[(u-1536u)+4*k]),&wrl,&wrh);
                        wal[k]=_mm512_xor_si512(wal[k],wrl); wah[k]=_mm512_xor_si512(wah[k],wrh);
                    }
                }
                p1_apply_frob256_16x_soa(wal, wah, ctx->fb, eol, eoh);
#if P1_LOG_HASHES == 18
                /* The first fold reuses the converted terms and weights after the challenge. */
                for (int k = 0; k < 4; k++) {
                    _mm512_stream_si512((__m512i *)&ctx->T_lo[m][blk + 4*k], t_out[k]);
                    _mm512_stream_si512((__m512i *)&ctx->E_lo[m][blk + 4*k], eol[k]);
                    _mm512_stream_si512((__m512i *)&ctx->E_hi[m][blk + 4*k], eoh[k]);
                }
#endif
                for (int pair = 0; pair < 4; pair += 2) {
                    __m512i tev, tod, eel, eol2, eeh, eoh2;
                    deinterleave_x4(t_out[pair], t_out[pair+1], &tev, &tod);
                    deinterleave_x4(eol[pair], eol[pair+1], &eel, &eol2);
                    deinterleave_x4(eoh[pair], eoh[pair+1], &eeh, &eoh2);
                    __m512i td = _mm512_xor_si512(tev, tod);
                    gf128_madd_unred_x4(tev, eel,  &a0_lo, &a0_hi); gf128_madd_unred_x4(tev, eeh,  &b0_lo, &b0_hi);
                    if (ctx->accumulate_odd) {
                        gf128_madd_unred_x4(tod, eol2, &a1_lo, &a1_hi);
                        gf128_madd_unred_x4(tod, eoh2, &b1_lo, &b1_hi);
                    }
                    gf128_madd_unred_x4(td, _mm512_xor_si512(eel, eol2), &a2_lo, &a2_hi);
                    gf128_madd_unred_x4(td, _mm512_xor_si512(eeh, eoh2), &b2_lo, &b2_hi);
                }
            }
        }
    }
#if P1_LOG_HASHES == 18
    _mm_sfence();
#endif
    ctx->p_s0[tid] = (p1_fe_t){ gf128_hsum_x4(gf128_reduce_x4(a0_lo,a0_hi)), gf128_hsum_x4(gf128_reduce_x4(b0_lo,b0_hi)) };
    ctx->p_s1[tid] = (p1_fe_t){ gf128_hsum_x4(gf128_reduce_x4(a1_lo,a1_hi)), gf128_hsum_x4(gf128_reduce_x4(b1_lo,b1_hi)) };
    ctx->p_s2[tid] = (p1_fe_t){ gf128_hsum_x4(gf128_reduce_x4(a2_lo,a2_hi)), gf128_hsum_x4(gf128_reduce_x4(b2_lo,b2_hi)) };
}



typedef struct {
    int                  wl_mode;
    const uint8_t       *polys[N_POLYS];
    const gf128_t       *Wpz_l, *Wpz_h, *Wpr_l, *Wpr_h;
    const gf128_t       *Wlm0_l, *Wlm0_h, *Wlm1_l, *Wlm1_h, *Wlo_l, *Wlo_h;
    const p1_fe_t       *eq_hh_z, *eq_hh_r, *eq_lM0, *eq_lM1, *eq_lO;
    const p1_frob_lut_t *fb;
    p1_fe_t              ch;
    gf128_t             *T_lo_out[N_POLYS], *T_hi_out[N_POLYS], *E_lo_out[N_POLYS], *E_hi_out[N_POLYS];
    gf128_t             *const *weight_lo, *const *weight_hi, *const *term_lo;
    p1_fe_t              p_s0[MAX_WORKERS], p_s2[MAX_WORKERS];
} m_o2_fold1_ctx_t;

static void m_o2_fold1_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    m_o2_fold1_ctx_t *ctx = (m_o2_fold1_ctx_t *)vctx;
    uint32_t hh_per = P1_N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = (tid == nt - 1) ? P1_N_HH : hh0 + hh_per;
    m_gf256_pre_x4_t chp = m_gf256_prep_x4(ctx->ch);
    p1_unred_acc_t a0, a2; p1_acc_zero(&a0); p1_acc_zero(&a2);
    for (uint32_t hh = hh0; hh < hh1; hh++) {
        m_gf256_pre_x4_t ehzp = m_gf256_prep_x4(ctx->eq_hh_z[hh]);
        m_gf256_pre_x4_t ehrp = m_gf256_prep_x4(ctx->eq_hh_r[hh]);
        __m512i elm0l=gf128_bcast_x4(ctx->eq_lM0[hh].lo), elm0h=gf128_bcast_x4(ctx->eq_lM0[hh].hi);
        __m512i elm1l=gf128_bcast_x4(ctx->eq_lM1[hh].lo), elm1h=gf128_bcast_x4(ctx->eq_lM1[hh].hi);
        __m512i elol =gf128_bcast_x4(ctx->eq_lO[hh].lo),  eloh =gf128_bcast_x4(ctx->eq_lO[hh].hi);
        int has_m0 = (ctx->wl_mode != 0 && !p1_eq(ctx->eq_lM0[hh], p1_zero()));
        int has_m1 = (ctx->wl_mode == 3 && !p1_eq(ctx->eq_lM1[hh], p1_zero()));
        int has_o  = (ctx->wl_mode != 0 && !p1_eq(ctx->eq_lO[hh],  p1_zero()));
        uint32_t v_base = hh << 11;
        for (int m = 0; m < N_POLYS; m++) {
            const __m512i *pm512 = (const __m512i *)ctx->polys[m];
            gf128_t *tlo = ctx->T_lo_out[m], *tho = ctx->T_hi_out[m];
            gf128_t *elo = ctx->E_lo_out[m], *eho = ctx->E_hi_out[m];
            const gf128_t *wpzl = ctx->Wpz_l + (size_t)m * 2048u, *wpzh = ctx->Wpz_h + (size_t)m * 2048u;
            const gf128_t *wprl = ctx->Wpr_l + (size_t)m * 2048u, *wprh = ctx->Wpr_h + (size_t)m * 2048u;
            for (uint32_t u = 0; u < 2048; u += 16) {
                uint32_t blk = v_base + u;
                uint32_t o   = blk >> 1;
                __m512i t_out[4];
#if P1_LOG_HASHES == 18
                __m512i eol[4], eoh[4];
                for (int k = 0; k < 4; k++) {
                    uint32_t offset = blk + 4u*k;
                    t_out[k] = _mm512_load_si512(ctx->term_lo[m] + offset);
                    eol[k] = _mm512_load_si512(ctx->weight_lo[m] + offset);
                    eoh[k] = _mm512_load_si512(ctx->weight_hi[m] + offset);
                }
#else
                __m512i pin[4];
                for (int k = 0; k < 4; k++) pin[k] = _mm512_load_si512(pm512 + (blk >> 2) + k);
                apply_vpshufb_16x_zmm4(pin, g_beta_vpshufb_lo, g_beta_vpshufb_hi, t_out);
                __m512i wal[4], wah[4], wrl, wrh, eol[4], eoh[4];
                for (int k = 0; k < 4; k++) {
                    m_gf256_mul_pre_x4(&ehzp, _mm512_load_si512(&wpzl[u+4*k]), _mm512_load_si512(&wpzh[u+4*k]), &wal[k], &wah[k]);
                    m_gf256_mul_pre_x4(&ehrp, _mm512_load_si512(&wprl[u+4*k]), _mm512_load_si512(&wprh[u+4*k]), &wrl, &wrh);
                    wal[k] = _mm512_xor_si512(wal[k], wrl); wah[k] = _mm512_xor_si512(wah[k], wrh);
                    if (m == 0 && u < 512u) {
                        if (has_m0) { gf256_mul_soa_x4(elm0l,elm0h,_mm512_load_si512(&ctx->Wlm0_l[u+4*k]),_mm512_load_si512(&ctx->Wlm0_h[u+4*k]),&wrl,&wrh); wal[k]=_mm512_xor_si512(wal[k],wrl); wah[k]=_mm512_xor_si512(wah[k],wrh); }
                        if (has_m1) { gf256_mul_soa_x4(elm1l,elm1h,_mm512_load_si512(&ctx->Wlm1_l[u+4*k]),_mm512_load_si512(&ctx->Wlm1_h[u+4*k]),&wrl,&wrh); wal[k]=_mm512_xor_si512(wal[k],wrl); wah[k]=_mm512_xor_si512(wah[k],wrh); }
                    } else if (m == 2 && u >= 1536u && has_o) {
                        gf256_mul_soa_x4(elol,eloh,_mm512_load_si512(&ctx->Wlo_l[(u-1536u)+4*k]),_mm512_load_si512(&ctx->Wlo_h[(u-1536u)+4*k]),&wrl,&wrh);
                        wal[k]=_mm512_xor_si512(wal[k],wrl); wah[k]=_mm512_xor_si512(wah[k],wrh);
                    }
                }
                p1_apply_frob256_16x_soa(wal, wah, ctx->fb, eol, eoh);
#endif
                __m512i tl[2], th[2], el[2], eh[2];
                for (int hf = 0; hf < 2; hf++) {
                    __m512i t0l, t1l, e0l, e1l, e0h, e1h, ml, mh;
                    deinterleave_x4(t_out[2*hf], t_out[2*hf+1], &t0l, &t1l);
                    deinterleave_x4(eol[2*hf],   eol[2*hf+1],   &e0l, &e1l);
                    deinterleave_x4(eoh[2*hf],   eoh[2*hf+1],   &e0h, &e1h);
                    m_gf256_mul_pre_x4(&chp, _mm512_xor_si512(e0l, e1l), _mm512_xor_si512(e0h, e1h), &ml, &mh);
                    el[hf] = _mm512_xor_si512(e0l, ml); eh[hf] = _mm512_xor_si512(e0h, mh);
                    __m512i td = _mm512_xor_si512(t0l, t1l);
                    tl[hf] = _mm512_xor_si512(t0l, gf128_mul_x4(chp.lo, td));
                    th[hf] = gf128_mul_x4(chp.hi, td);
#if N_OUTER >= 524288
                    _mm512_stream_si512((__m512i *)&tlo[o + 4*hf], tl[hf]);
                    _mm512_stream_si512((__m512i *)&tho[o + 4*hf], th[hf]);
                    _mm512_stream_si512((__m512i *)&elo[o + 4*hf], el[hf]);
                    _mm512_stream_si512((__m512i *)&eho[o + 4*hf], eh[hf]);
#else
                    _mm512_store_si512(&tlo[o + 4*hf], tl[hf]);
                    _mm512_store_si512(&tho[o + 4*hf], th[hf]);
                    _mm512_store_si512(&elo[o + 4*hf], el[hf]);
                    _mm512_store_si512(&eho[o + 4*hf], eh[hf]);
#endif
                }
                __m512i tel, tol, eel, eol2, teh, toh, eeh, eoh2;
                deinterleave_x4(tl[0], tl[1], &tel, &tol); deinterleave_x4(el[0], el[1], &eel, &eol2);
                deinterleave_x4(th[0], th[1], &teh, &toh); deinterleave_x4(eh[0], eh[1], &eeh, &eoh2);
                p1_madd_unred_x4(tel, teh, eel, eeh, &a0);
                p1_madd_unred_x4(_mm512_xor_si512(tel, tol), _mm512_xor_si512(teh, toh),
                                 _mm512_xor_si512(eel, eol2), _mm512_xor_si512(eeh, eoh2), &a2);
            }
        }
    }
    ctx->p_s0[tid] = p1_acc_finish(&a0);
    ctx->p_s2[tid] = p1_acc_finish(&a2);
}

typedef struct {
    p1_fe_t c_b1_z[12], c_b1sq_z[12], c_b1sr_z[12], c_m1_z[12];
    p1_fe_t c_b1_r[12], c_b1sr_r[12], c_msr_r[12];
    p1_fe_t eq_c[64], W_mix[64], W_mix_sr[64];
    p1_fe_t eq_hh_z[P1_N_HH], eq_hh_r[P1_N_HH];
    p1_fe_t eq_lM0[P1_N_HH], eq_lM1[P1_N_HH], eq_lO[P1_N_HH];
    p1_fe_t az_scb[12][64][8], ar_scb[12][64][8];
    p1_fe_t W_link_M0[512], W_link_M1[512], W_link_O[512];
} m_s4_weights_t;

#include "mithril_dense_weights.h"

static void m_build_s4_weights(
    int wl_mode, p1_fe_t eta, p1_fe_t kappa_l, p1_fe_t tau_l,
    const p1_fe_t gam[N_ROUNDS], const p1_fe_t a_j[N_ROUNDS],
    p1_fe_t K_carry, const p1_fe_t z_zc[LOG_ZC], const p1_fe_t r_zc[LOG_ZC],
    m_s4_weights_t *W, p1_fe_t *pub_const_out, p1_fe_t *w_pub_unsc_out
) {
    memset(W, 0, sizeof(*W));
    p1_fe_t ep[12], epc = p1_one();
    for (int i = 0; i < 12; i++) { ep[i] = epc; epc = p1_mul(epc, eta); }
    p1_fe_t d = ep[10], kap = ep[11];
    p1_fe_t tj[N_ROUNDS], tWj[N_ROUNDS];
    for (int j = 0; j < N_ROUNDS; j++) { tj[j] = p1_mul(d, gam[j]); tWj[j] = p1_mul(tj[j], K_carry); }

    p1_build_eq_lsb(z_zc, LOG_CELLS, W->eq_c);
    m_compute_grostl_wmix_sr(W->eq_c, W->W_mix, W->W_mix_sr);
    p1_build_eq_lsb(z_zc + LOG_CELLS + 7, P1_LOG_HH, W->eq_hh_z);
    p1_build_eq_lsb(r_zc + LOG_CELLS + 7, P1_LOG_HH, W->eq_hh_r);

    W->c_b1_z[0] = p1_add(ep[0], kap); W->c_b1_z[11] = kap; W->c_m1_z[10] = kap;
    for (int j = 0; j < N_ROUNDS; j++) {
        p1_fe_t tja = p1_mul(tj[j], a_j[j]);
        W->c_b1sq_z[j + 1] = tja; W->c_b1sr_z[j + 1] = p1_mul_base(tja, g_m_theta);
        if (j + 1 < N_ROUNDS) W->c_m1_z[j + 1] = ep[j + 1];
    }
    W->c_b1sr_r[0] = p1_mul_base(tWj[0], g_m_theta);
    for (int j = 0; j < N_ROUNDS; j++) {
        W->c_b1_r[j + 1] = tWj[j];
        if (j + 1 < N_ROUNDS) W->c_msr_r[j + 1] = p1_mul_base(tWj[j + 1], g_m_theta);
    }


    if (wl_mode != 0) {
        int log_grp = P1_LOG_HH - 4; /* 2 at 8K, 3 at 16K, 5 at 64K, 7 at 262K */
        p1_fe_t eq_grp[256]; p1_build_eq_lsb(z_zc + LOG_CELLS + 7, log_grp, eq_grp);
        p1_fe_t tp[15], cur = p1_one();
        for (int s = 0; s < 15; s++) { tp[s] = cur; cur = p1_mul(cur, tau_l); }
        for (uint32_t s = 0; s < M_N_STEPS; s++) {
            for (uint32_t g = 0; g < M_N_GRPS; g++) {
                uint32_t hh = (s << log_grp) | g;
                p1_fe_t kg = p1_mul(kappa_l, eq_grp[g]);
                if (wl_mode == 1 || wl_mode == 2) {
                    int act_prev = (s >= 1u)  && (wl_mode == 1 || m_var_active(s - 1u, g));
                    int act_cur  = (s <= 14u) && (wl_mode == 1 || m_var_active(s, g));
                    W->eq_lM0[hh] = act_prev ? p1_mul(kg, tp[s - 1u]) : p1_zero();
                    W->eq_lO[hh]  = act_cur  ? p1_mul(kg, tp[s])      : p1_zero();
                } else { /* wl_mode == 3: Binary Merkle path with L/R child routing! */
                    if (s >= 1u) {
                        int dir = m_merkle_dir(s - 1u, g);
                        p1_fe_t wt = p1_mul(kg, tp[s - 1u]);
                        if (dir == 0) W->eq_lM0[hh] = wt; else W->eq_lM1[hh] = wt;
                    }
                    if (s <= 14u) W->eq_lO[hh] = p1_mul(kg, tp[s]);
                }
            }
        }
        /* Compile cell-bit link weights (full 64B for chains; 32B lo/hi routed for Merkle!) */
        for (int c = 0; c < 64; c++) {
            for (int b = 0; b < 8; b++) {
                int idx = (c << 3) | b;
                if (wl_mode == 1 || wl_mode == 2) {
                    p1_fe_t wv = p1_mul_base(W->eq_c[c], IOTA16_BASIS[b]);
                    W->W_link_M0[idx] = wv; W->W_link_O[idx] = wv;
                } else {
                    /* Merkle: compare M[c] (dir=0) or M[c+32] (dir=1) against O[c] for c=0..31! */
                    if (c < 32) {
                        p1_fe_t wv = p1_mul_base(W->eq_c[c], IOTA16_BASIS[b]);
                        W->W_link_M0[idx] = wv; W->W_link_O[idx] = wv;
                    } else {
                        /* dir=1 maps O[c-32] -> M[c], so weight on M[c] uses eq_c[c-32]! */
                        W->W_link_M1[idx] = p1_mul_base(W->eq_c[c - 32], IOTA16_BASIS[b]);
                    }
                }
            }
        }
    }

    p1_fe_t c_pub = p1_zero(), c_w_unsc = p1_zero();
    for (int j = 0; j < N_ROUNDS; j++) {
        p1_fe_t rcp1 = p1_zero(), rcpsr = p1_zero();
        for (int col = 0; col < 8; col++) {
            uint8_t rc = (uint8_t)((col << 4) ^ j);
            rcp1  = p1_add(rcp1,  p1_mul_base(W->eq_c[8*col], iota8_gf128(rc)));
            rcpsr = p1_add(rcpsr, p1_mul_base(W->eq_c[8*col], iota8_gf128(g_m_sr_u8[rc])));
        }
        if (j > 0) { rcp1 = p1_add(rcp1, p1_from_base(iota8_gf128(0xA5))); rcpsr = p1_add(rcpsr, p1_from_base(g_m_a5_sr)); }
        c_pub    = p1_add(c_pub,    p1_mul(ep[j], rcp1));
        c_pub    = p1_add(c_pub,    p1_mul(p1_mul_base(tWj[j], g_m_theta), rcpsr));
        c_w_unsc = p1_add(c_w_unsc, p1_mul(p1_mul_base(gam[j], g_m_theta), rcpsr));
    }
    c_pub = p1_add(c_pub, p1_mul(kap, p1_from_base(iota8_gf128(0xA5))));
    *pub_const_out = c_pub;
    if (w_pub_unsc_out) *w_pub_unsc_out = c_w_unsc;
}


/* ==================== 9. SYNTHETIC APPLICATION-INDEPENDENT WORKLOAD GENERATORS ==================== */
static void m_fill_workload(uint8_t *inputs, int wl_mode, uint8_t seed_byte) {
    if (wl_mode == 0) {
        for (uint32_t h = 0; h < N_HASHES; h++)
            for (int b = 0; b < 64; b++) inputs[(size_t)h*64u+b] = (uint8_t)((h*131u + (uint32_t)b*17u + seed_byte) & 0xFFu);
        return;
    }
    uint32_t chains = N_HASHES / M_N_STEPS; /* M_N_GRPS * 128 */
    /* Step 0 seeds */
    for (uint32_t k = 0; k < chains; k++)
        for (int b = 0; b < 64; b++) inputs[(size_t)k*64u+b] = (uint8_t)((k*131u + (uint32_t)b*17u + seed_byte) & 0xFFu);
    for (uint32_t s = 0; s < M_N_STEPS - 1u; s++) {
        for (uint32_t k = 0; k < chains; k += 4u) {
            __m512i v0=_mm512_loadu_si512(inputs+(size_t)(s*chains+k+0u)*64u);
            __m512i v1=_mm512_loadu_si512(inputs+(size_t)(s*chains+k+1u)*64u);
            __m512i v2=_mm512_loadu_si512(inputs+(size_t)(s*chains+k+2u)*64u);
            __m512i v3=_mm512_loadu_si512(inputs+(size_t)(s*chains+k+3u)*64u);
            __m512i o0, o1, o2, o3; qg_grostl_p512_mmo_4x(v0, v1, v2, v3, &o0, &o1, &o2, &o3);
            uint8_t out4[4][64] __attribute__((aligned(64)));
            _mm512_store_si512(out4[0], o0); _mm512_store_si512(out4[1], o1);
            _mm512_store_si512(out4[2], o2); _mm512_store_si512(out4[3], o3);
            for (uint32_t j = 0; j < 4u; j++) {
                uint32_t kk = k + j, g = kk >> 7;
                uint8_t *dst = inputs + (size_t)((s + 1u)*chains + kk) * 64u;
                if (wl_mode == 1) {
                    memcpy(dst, out4[j], 64);
                } else if (wl_mode == 2) {
                    if (m_var_active(s, g)) memcpy(dst, out4[j], 64);
                    else for (int b=0;b<64;b++) dst[b] = (uint8_t)((kk*73u + s*19u + (uint32_t)b*11u + 0x3Cu) & 0xFFu);
                } else { /* wl_mode == 3: Binary Merkle path with 32B L/R child placement + 32B sibling */
                    int dir = m_merkle_dir(s, g);
                    uint8_t sib[32]; for (int b=0;b<32;b++) sib[b]=(uint8_t)((kk*41u + s*29u + (uint32_t)b*7u + 0x71u)&0xFFu);
                    if (dir == 0) { memcpy(dst, out4[j], 32); memcpy(dst + 32, sib, 32); }
                    else          { memcpy(dst, sib, 32);     memcpy(dst + 32, out4[j], 32); }
                }
            }
        }
    }
}


static void m_mut_sbox(p1_mem_t *m, void *ctx) { (void)ctx; m->Y_bytes[3u*64u*X_STRIDE + 17u] ^= 1u; }
static void m_mut_ff(p1_mem_t *m, void *ctx)   { (void)ctx; m->polys[2][1536u*16u + 5u] ^= 1u; }



/* ==================== 7. RS32 MEMORY ARENA, PROOF STRUCT & LOSSLESS CODEC ==================== */
typedef struct {
    uint8_t       *inputs, *X_bytes, *Y_bytes;
    uint8_t       *polys[N_POLYS];
    __m256i       *src_lo0[N_POLYS], *src_lo1[N_POLYS], *src_hi0[N_POLYS], *src_hi1[N_POLYS];
    __m256i       *ws_lo0[N_POLYS],  *ws_lo1[N_POLYS],  *ws_hi0[N_POLYS],  *ws_hi1[N_POLYS];
    uint8_t      (*tree0)[32];
    uint8_t      (*fri_trees[RS32_N_FRI_TREES])[32];
    p1_fe_t       *eq_hash_lvl[LOG_HASHES + 1];
    gf128_t       *eq_h_lo[LOG_HASHES + 1], *eq_h_hi[LOG_HASHES + 1];
    __m512i       *eq_psi_lo, *eq_psi_hi;
    gf128_t       *X_al, *X_ah, *Y_al, *Y_ah, *X_bl, *X_bh, *Y_bl, *Y_bh;
    gf128_t       *Tl_a[N_POLYS], *Tl_b[N_POLYS], *Th_a[N_POLYS], *Th_b[N_POLYS];
    gf128_t       *El_a[N_POLYS], *El_b[N_POLYS], *Eh_a[N_POLYS], *Eh_b[N_POLYS];
    gf128_t       *T_row_l[N_POLYS], *T_row_h[N_POLYS];
    gf128_t       *Tfl_a, *Tfl_b, *Tfh_a, *Tfh_b, *Efl_a, *Efl_b, *Efh_a, *Efh_b;
    p1_fe_t       *F_buf[RS32_R_STOP + 1];
    p1_frob_lut_t *fb;
    gf128_t       *Wp_l, *Wp_h;
} rs32_mem_t;

static void rs32_mem_init(rs32_mem_t *m) {
    memset(m, 0, sizeof(*m));
    m->inputs  = (uint8_t *)p1_alloc64((size_t)N_HASHES * 64u);
    m->X_bytes = (uint8_t *)p1_alloc64((size_t)N_ROUNDS * 64u * X_STRIDE);
    m->Y_bytes = (uint8_t *)p1_alloc64((size_t)N_ROUNDS * 64u * X_STRIDE);
    for (int p = 0; p < N_POLYS; p++) {
        m->polys[p]   = (uint8_t *)p1_alloc64(N_BYTES_POLY);
        size_t slab_bytes = (size_t)RS32_N_SLABS * RS32_SLAB_STRIDE * 32u;
        m->src_lo0[p] = (__m256i *)p1_alloc64(slab_bytes);
        m->src_lo1[p] = (__m256i *)p1_alloc64(slab_bytes);
        m->src_hi0[p] = (__m256i *)p1_alloc64(slab_bytes);
        m->src_hi1[p] = (__m256i *)p1_alloc64(slab_bytes);
        m->ws_lo0[p]  = (__m256i *)p1_alloc64(slab_bytes);
        m->ws_lo1[p]  = (__m256i *)p1_alloc64(slab_bytes);
        m->ws_hi0[p]  = (__m256i *)p1_alloc64(slab_bytes);
        m->ws_hi1[p]  = (__m256i *)p1_alloc64(slab_bytes);
    }
    m->tree0 = (uint8_t (*)[32])p1_alloc64((size_t)(2u * N_LEAVES0) * 32u);
    for (int r = 0; r < RS32_N_FRI_TREES; r++)
        m->fri_trees[r] = (uint8_t (*)[32])p1_alloc64((size_t)(2u * g_fri_tree_leaves[r]) * 32u);
    for (int d = 0; d <= LOG_HASHES; d++) {
        size_t cnt = (size_t)N_HASHES >> d; if (cnt < 16) cnt = 16;
        m->eq_hash_lvl[d] = (p1_fe_t *)p1_alloc64(cnt * sizeof(p1_fe_t));
        m->eq_h_lo[d]     = (gf128_t *)p1_alloc64(cnt * sizeof(gf128_t));
        m->eq_h_hi[d]     = (gf128_t *)p1_alloc64(cnt * sizeof(gf128_t));
    }
    m->eq_psi_lo = (__m512i *)p1_alloc64((N_HASHES >> 2) * sizeof(__m512i));
    m->eq_psi_hi = (__m512i *)p1_alloc64((N_HASHES >> 2) * sizeof(__m512i));
    size_t sza = (size_t)N_ROUNDS * 2u * N_HASHES * sizeof(gf128_t);
    size_t szb = (size_t)N_ROUNDS * N_HASHES * sizeof(gf128_t);
    m->X_al = (gf128_t *)p1_alloc64(sza); m->X_ah = (gf128_t *)p1_alloc64(sza);
    m->Y_al = (gf128_t *)p1_alloc64(sza); m->Y_ah = (gf128_t *)p1_alloc64(sza);
    m->X_bl = (gf128_t *)p1_alloc64(szb); m->X_bh = (gf128_t *)p1_alloc64(szb);
    m->Y_bl = (gf128_t *)p1_alloc64(szb); m->Y_bh = (gf128_t *)p1_alloc64(szb);
    size_t so = (size_t)N_OUTER * sizeof(gf128_t), sk = (size_t)N_K * sizeof(gf128_t);
    for (int p = 0; p < N_POLYS; p++) {
        m->Tl_a[p] = (gf128_t *)p1_alloc64(so);      m->Tl_b[p] = (gf128_t *)p1_alloc64(so >> 1);
        m->Th_a[p] = (gf128_t *)p1_alloc64(so >> 1); m->Th_b[p] = (gf128_t *)p1_alloc64(so >> 1);
        m->El_a[p] = (gf128_t *)p1_alloc64(so);      m->El_b[p] = (gf128_t *)p1_alloc64(so >> 1);
        m->Eh_a[p] = (gf128_t *)p1_alloc64(so);      m->Eh_b[p] = (gf128_t *)p1_alloc64(so >> 1);
        m->T_row_l[p] = (gf128_t *)p1_alloc64(sk);   m->T_row_h[p] = (gf128_t *)p1_alloc64(sk);
    }
    m->Tfl_a = (gf128_t *)p1_alloc64(sk); m->Tfl_b = (gf128_t *)p1_alloc64(sk >> 1);
    m->Tfh_a = (gf128_t *)p1_alloc64(sk); m->Tfh_b = (gf128_t *)p1_alloc64(sk >> 1);
    m->Efl_a = (gf128_t *)p1_alloc64(sk); m->Efl_b = (gf128_t *)p1_alloc64(sk >> 1);
    m->Efh_a = (gf128_t *)p1_alloc64(sk); m->Efh_b = (gf128_t *)p1_alloc64(sk >> 1);
    for (int i = 0; i <= RS32_R_STOP; i++)
        m->F_buf[i] = (p1_fe_t *)p1_alloc64((size_t)(N_RS >> i) * sizeof(p1_fe_t));
    m->fb   = (p1_frob_lut_t *)p1_alloc64(sizeof(p1_frob_lut_t));
    m->Wp_l = (gf128_t *)p1_alloc64(12u * 512u * sizeof(gf128_t));
    m->Wp_h = (gf128_t *)p1_alloc64(12u * 512u * sizeof(gf128_t));
}

static size_t rs32_live_mem_bytes(void) {
    size_t tot = (size_t)N_HASHES * 64u + 2u * (size_t)N_ROUNDS * 64u * X_STRIDE
               + (size_t)N_POLYS * N_BYTES_POLY
               + 2u * (size_t)N_POLYS * 4u * (size_t)N_K * 32u /* src + 1-coset ws */
               + (size_t)(2u * N_LEAVES0) * 32u;
    for (int r = 0; r < RS32_N_FRI_TREES; r++) tot += (size_t)(2u * g_fri_tree_leaves[r]) * 32u;
    tot += (size_t)N_POLYS * ((size_t)N_OUTER * 16u * 5u + (size_t)N_K * 32u);
    tot += (size_t)N_K * 16u * 6u;
    for (int i = 0; i <= RS32_R_STOP; i++) tot += (size_t)(N_RS >> i) * 32u;
    tot += 12u * (size_t)N_ROUNDS * N_HASHES * 16u;
    return tot;
}

typedef struct {
    uint32_t n_hashes, log_interleave, log_k, log_rs;
    uint32_t n_queries, pow_bits, wl_mode, rs_mode;
    uint32_t n_fri_trees, arity0, arity1, arity2, k_final;
} rs32_proto_hdr_t;

typedef struct {
    rs32_proto_hdr_t hdr;
    uint64_t pow_nonce;
    uint8_t  commit_root[32];
    p1_fe_t  zc_q0[LOG_ZC], zc_qinf[LOG_ZC];
    p1_fe_t  U_claim[N_ROUNDS];
    p1_fe_t  rs_data[128];
    p1_fe_t  wsc_s0[LOG_OUTER], wsc_s1[LOG_OUTER], wsc_s2[LOG_OUTER];
    p1_fe_t  t_claim[N_POLYS];
    p1_fe_t  fsc_s0[LOG_K], fsc_s1[LOG_K], fsc_s2[LOG_K];
    uint8_t  fri_roots[RS32_N_FRI_TREES][32];
    p1_fe_t  a_final[RS32_K_FINAL];
    uint32_t raw_q[MAX_QUERIES];
    uint32_t nu0;
    uint32_t u0_idx[MAX_QUERIES];
    uint8_t  u0_leaf0[MAX_QUERIES][768];
} rs32_proof_t;

typedef struct {
    size_t b_fixed, b_roots, b_final, b_leaf0, b_later_fri, b_merkle, b_total;
    uint32_t uniq_l0, uniq_fri_leaves[RS32_N_FRI_TREES], sent_fri_slots[RS32_N_FRI_TREES], merkle_nodes_total;
} rs32_wire_ledger_t;

typedef struct { uint8_t *buf; size_t cap, pos; int err; } m_w_t;
typedef struct { const uint8_t *buf; size_t len, pos; int err; } m_r_t;
static inline void mw_put(m_w_t *w, const void *p, size_t n) { if (w->err || w->pos + n > w->cap) { w->err = 1; return; } memcpy(w->buf + w->pos, p, n); w->pos += n; }
static inline int  mr_get(m_r_t *r, void *p, size_t n) { if (r->err || r->pos + n > r->len) { r->err = 1; return 0; } memcpy(p, r->buf + r->pos, n); r->pos += n; return 1; }
static int m_cmp_u32(const void *a, const void *b) { uint32_t x=*(const uint32_t*)a, y=*(const uint32_t*)b; return (x>y)-(x<y); }
static uint32_t m_dedup_sort(const uint32_t *in, int n, uint32_t *out) {
    memcpy(out, in, (size_t)n * sizeof(uint32_t)); qsort(out, (size_t)n, sizeof(uint32_t), m_cmp_u32);
    uint32_t u = 0; for (int i = 0; i < n; i++) if (i == 0 || out[i] != out[u - 1]) out[u++] = out[i]; return u;
}
static inline int m_rs_n_scalars(int rs_mode) { return (rs_mode == 4) ? 7 : (rs_mode == 3) ? 13 : 128; }

static size_t rs32_serialize_lossless(
    const rs32_proof_t *pf, const rs32_mem_t *m,
    uint8_t *out, size_t cap, rs32_wire_ledger_t *led
) {
    memset(led, 0, sizeof(*led));
    m_w_t w = { out, cap, 0, 0 };

    /* 1. Fixed arithmetic + framing prefix (recoverable WSC & FSC!) */
    size_t p_start = w.pos;
    mw_put(&w, &pf->hdr, sizeof(pf->hdr));
    mw_put(&w, &pf->pow_nonce, sizeof(uint64_t));
    mw_put(&w, pf->zc_q0, sizeof(pf->zc_q0));
    mw_put(&w, pf->zc_qinf, sizeof(pf->zc_qinf));
    mw_put(&w, pf->U_claim, sizeof(pf->U_claim));
    mw_put(&w, pf->rs_data, (size_t)m_rs_n_scalars((int)pf->hdr.rs_mode) * sizeof(p1_fe_t));
    mw_put(&w, pf->wsc_s0, sizeof(pf->wsc_s0));
    mw_put(&w, pf->wsc_s2, sizeof(pf->wsc_s2));
    mw_put(&w, pf->t_claim, sizeof(pf->t_claim));
    mw_put(&w, pf->fsc_s0, sizeof(pf->fsc_s0));
    mw_put(&w, pf->fsc_s2, sizeof(pf->fsc_s2));
    led->b_fixed = w.pos - p_start;

    /* 2. Roots (commit_root + RS32_N_FRI_TREES FRI roots) */
    size_t p_roots = w.pos;
    mw_put(&w, pf->commit_root, 32);
    mw_put(&w, pf->fri_roots, sizeof(pf->fri_roots));
    led->b_roots = w.pos - p_roots;

    /* 3. Final quotient-basis polynomial coefficients */
    size_t p_fin = w.pos;
    mw_put(&w, pf->a_final, sizeof(pf->a_final));
    led->b_final = w.pos - p_fin;

    /* 4. Initial 768 B leaves (deduplicated) + tree0 canonical multiproof */
    size_t p_l0 = w.pos;
    led->uniq_l0 = pf->nu0;
    for (uint32_t i = 0; i < pf->nu0; i++) mw_put(&w, pf->u0_leaf0[i], 768u);
    led->b_leaf0 = w.pos - p_l0;

    size_t p_mp = w.pos;
    {
        uint32_t cur[MAX_QUERIES], nxt[MAX_QUERIES], nc = pf->nu0;
        memcpy(cur, pf->u0_idx, (size_t)nc * sizeof(uint32_t));
        uint32_t lvl_off = N_LEAVES0;
        for (int d = 0; d < LOG_RS - 1; d++) {
            uint32_t nn = 0;
            for (uint32_t i = 0; i < nc; ) {
                uint32_t idx = cur[i], sib = idx ^ 1u;
                if (i + 1 < nc && cur[i + 1] == sib) { nxt[nn++] = idx >> 1; i += 2; }
                else { mw_put(&w, m->tree0[lvl_off + sib], 32); led->merkle_nodes_total++; nxt[nn++] = idx >> 1; i += 1; }
            }
            memcpy(cur, nxt, (size_t)nn * sizeof(uint32_t)); nc = nn; lvl_off >>= 1;
        }
    }
    led->b_merkle += w.pos - p_mp;

    /* 5. Grouped FRI rounds (inherited-slot elision + deduplicated multiproofs!) */
    uint32_t prev_pos[MAX_QUERIES]; uint32_t n_prev = pf->nu0;
    memcpy(prev_pos, pf->u0_idx, (size_t)n_prev * sizeof(uint32_t)); /* indices into F_1 after pair fold! */
    for (int r = 0; r < RS32_N_FRI_TREES; r++) {
        int a = RS32_ARITY[r];
        int log_a = (a == 8) ? 3 : (a == 4) ? 2 : 1;
        int f_idx = g_fri_commit_round[r];
        uint32_t grp_raw[MAX_QUERIES], grp_u[MAX_QUERIES];
        for (uint32_t i = 0; i < n_prev; i++) grp_raw[i] = prev_pos[i] >> log_a;
        uint32_t ng = m_dedup_sort(grp_raw, (int)n_prev, grp_u);
        led->uniq_fri_leaves[r] = ng;

        size_t p_fri = w.pos;
        for (uint32_t gi = 0; gi < ng; gi++) {
            uint32_t g = grp_u[gi]; uint8_t known = 0;
            for (uint32_t i = 0; i < n_prev; i++)
                if ((prev_pos[i] >> log_a) == g) known |= (uint8_t)(1u << (prev_pos[i] & (uint32_t)(a - 1)));
            for (int s = 0; s < a; s++) if (!((known >> s) & 1u)) {
                mw_put(&w, &m->F_buf[f_idx][(size_t)g * (size_t)a + (size_t)s], sizeof(p1_fe_t));
                led->sent_fri_slots[r]++;
            }
        }
        led->b_later_fri += w.pos - p_fri;

        size_t p_fmp = w.pos;
        uint32_t cur[MAX_QUERIES], nxt[MAX_QUERIES], nc = ng;
        memcpy(cur, grp_u, (size_t)nc * sizeof(uint32_t));
        uint32_t lvl_off = g_fri_tree_leaves[r];
        for (int d = 0; d < g_fri_tree_depth[r]; d++) {
            uint32_t nn = 0;
            for (uint32_t i = 0; i < nc; ) {
                uint32_t idx = cur[i], sib = idx ^ 1u;
                if (i + 1 < nc && cur[i + 1] == sib) { nxt[nn++] = idx >> 1; i += 2; }
                else { mw_put(&w, m->fri_trees[r][lvl_off + sib], 32); led->merkle_nodes_total++; nxt[nn++] = idx >> 1; i += 1; }
            }
            memcpy(cur, nxt, (size_t)nn * sizeof(uint32_t)); nc = nn; lvl_off >>= 1;
        }
        led->b_merkle += w.pos - p_fmp;
        memcpy(prev_pos, grp_u, (size_t)ng * sizeof(uint32_t)); n_prev = ng;
    }

    led->b_total = w.pos;
    return w.err ? 0 : w.pos;
}

/* ==================== 8. COMPLETE RS32 PROVER ==================== */
typedef struct { double s1, s2_pack, s2_enc, s2, s3a, s4, s5_f0, s5_fri, s5_replay, s5, ser, total; } rs32_prof_t;
typedef struct { double dec_zc, rs_frob, fri_mp, total; } rs32_vprof_t;

static rs32_pack_ctx_t rs32_pack_context(rs32_mem_t *m) {
    return (rs32_pack_ctx_t){ m->polys, m->src_lo0, m->src_lo1, m->src_hi0, m->src_hi1 };
}

typedef struct {
    p1_wit_ctx_t witness;
    rs32_pack_ctx_t pack;
} rs32_witness_pack_t;

static void rs32_witness_pack_worker(int tid, int nt, void *ptr, thread_scratch_t *scr) {
    rs32_witness_pack_t *ctx = ptr;
    /* Both existing workers partition the same polynomial rows. Run them on
     * one four-block slice at a time while its witness is still cache-hot. */
    const int chunks = P1_N_HH / 4;
    int first = (uint64_t)chunks * tid / nt, end = (uint64_t)chunks * (tid + 1) / nt;
    for (int chunk = first; chunk < end; chunk++) {
        p1_stage1_worker(chunk, chunks, &ctx->witness, scr);
        rs32_pack_worker(chunk, chunks, &ctx->pack, scr);
    }
}

static void rs32_commit_tree0(ccd_pool_t *pool, rs32_mem_t *m, int use_uniform, int already_packed, uint8_t root_out[32], double *t_pack, double *t_enc) {
    double t0 = now_sec();
    if (!already_packed) {
        rs32_pack_ctx_t pk = rs32_pack_context(m);
        pool_run(pool, rs32_pack_worker, &pk);
    }
    double t1 = now_sec();
    for (uint32_t cid = 0; cid < RS32_N_COSETS; cid++) {
        rs32_upper_ctx_t up = { use_uniform, cid,
            { m->src_lo0[0], m->src_lo0[1], m->src_lo0[2] }, { m->src_lo1[0], m->src_lo1[1], m->src_lo1[2] },
            { m->src_hi0[0], m->src_hi0[1], m->src_hi0[2] }, { m->src_hi1[0], m->src_hi1[1], m->src_hi1[2] },
            { m->ws_lo0[0],  m->ws_lo0[1],  m->ws_lo0[2]  }, { m->ws_lo1[0],  m->ws_lo1[1],  m->ws_lo1[2]  },
            { m->ws_hi0[0],  m->ws_hi0[1],  m->ws_hi0[2]  }, { m->ws_hi1[0],  m->ws_hi1[1],  m->ws_hi1[2]  } };
        pool_run(pool, rs32_upper_worker, &up);
        rs32_lower_ctx_t lo = { use_uniform, 0, cid,
            { m->ws_lo0[0],  m->ws_lo0[1],  m->ws_lo0[2]  }, { m->ws_lo1[0],  m->ws_lo1[1],  m->ws_lo1[2]  },
            { m->ws_hi0[0],  m->ws_hi0[1],  m->ws_hi0[2]  }, { m->ws_hi1[0],  m->ws_hi1[1],  m->ws_hi1[2]  },
            m->tree0, NULL, NULL, 0, NULL };
        pool_run(pool, rs32_lower_worker, &lo);
    }
    rs32_build_merkle_upper(m->tree0, N_LEAVES0, N_LEAVES0 >> RS32_SLAB_B);
    memcpy(root_out, m->tree0[1], 32);
    double t2 = now_sec();
    if (t_pack) *t_pack = already_packed ? 0.0 : (t1 - t0) * 1e3;
    if (t_enc)  *t_enc  = (t2 - t1) * 1e3;
}

static void rs32_build_fri_tree(ccd_pool_t *pool, const p1_fe_t *F, uint8_t (*tree)[32], uint32_t nl, int arity) {
    rs32_fmc_ctx_t mc = { F, tree, nl, arity };
    if (nl >= (uint32_t)(pool->n_threads * 16)) pool_run(pool, rs32_fri_mc_worker, &mc);
    else rs32_fri_mc_worker(0, 1, &mc, NULL);
    uint32_t lvl = nl >> 1;
    while (lvl >= 1) {
        if (lvl >= 16) for (uint32_t i = 0; i < lvl; i += 16) b3_hash_parents_16x(tree + 2*(lvl+i), tree + lvl+i);
        else           for (uint32_t i = 0; i < lvl; i++) b3_hash_parent_scalar(tree[2*(lvl+i)], tree[2*(lvl+i)+1], tree[lvl+i]);
        lvl >>= 1;
    }
}

static size_t rs32_prove(
    ccd_pool_t *pool, rs32_mem_t *m,
    int wl_mode, int rs_mode, int use_uniform, int n_queries, int pow_bits,
    rs32_proof_t *pf, uint8_t *wire_out, size_t wire_cap,
    rs32_wire_ledger_t *led, rs32_prof_t *prof
) {
    int nt = pool->n_threads;
    memset(pf, 0, sizeof(*pf));
    pf->hdr = (rs32_proto_hdr_t){
        N_HASHES, LOG_INTERLEAVE, LOG_K, LOG_RS,
        (uint32_t)n_queries, (uint32_t)pow_bits, (uint32_t)wl_mode, (uint32_t)rs_mode,
        RS32_N_FRI_TREES, (uint32_t)RS32_ARITY[0], (uint32_t)RS32_ARITY[1], (uint32_t)RS32_ARITY[2], RS32_K_FINAL
    };
    double t0 = now_sec();

    /* STAGE 1: Witness Generation */
    p1_wit_ctx_t wc = { m->inputs, m->X_bytes, m->Y_bytes, { m->polys[0], m->polys[1], m->polys[2] } };
    const int pack_with_witness = P1_LOG_HASHES == 18;
    if (pack_with_witness) {
        rs32_witness_pack_t ctx = { wc, rs32_pack_context(m) };
        pool_run(pool, rs32_witness_pack_worker, &ctx);
    } else {
        pool_run(pool, p1_stage1_worker, &wc);
    }
    double t1 = now_sec();

    /* STAGE 2: Blocked GF(2^32) Commitment (768 B standard single-chunk BLAKE3 leaves!) */
    double tp = 0, te = 0;
    rs32_commit_tree0(pool, m, use_uniform, pack_with_witness, pf->commit_root, &tp, &te);
    double t2 = now_sec();

    /* HARDENED FIAT-SHAMIR CONTRACT: bind full protocol geometry header BEFORE commit_root! */
    qrom_fs_t fs; qrom_fs_init(&fs, "MITHRIL-RS32-V1");
    qrom_fs_absorb(&fs, &pf->hdr, sizeof(pf->hdr));
    qrom_fs_absorb(&fs, pf->commit_root, 32);

    /* STAGE 3A: 2-Ch Raw-x Projected-Residual (19..24R ZC) */
    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = p1_fs_squeeze(&fs, 10u + (uint32_t)k);
    p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam[N_ROUNDS], gp = p1_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam[r] = gp; gp = p1_mul(gp, gamma); }

    p1_fe_t *eq_r_hi = (p1_fe_t *)p1_alloc64((size_t)P1_N_HH * sizeof(p1_fe_t));
    p1_fe_t *wh_j    = (p1_fe_t *)p1_alloc64((size_t)(P1_N_HH * 10u) * sizeof(p1_fe_t));
    uint8_t (*wl)[32] = (uint8_t (*)[32])p1_alloc64((size_t)(P1_N_HH * 10u) * 32u);
    p1_build_eq_lsb(r_zc + LOG_CELLS + 7, P1_LOG_HH, eq_r_hi);
    for (uint32_t H = 0; H < P1_N_HH; H++)
        for (int r = 0; r < N_ROUNDS; r++) {
            p1_fe_t v = p1_mul(gam[r], eq_r_hi[H]);
            wh_j[H * 10u + (uint32_t)r] = v; m_fe_to_psi_limbs(v, wl[H * 10u + (uint32_t)r]);
        }
    p1_fe_t *eq_low_buf = (p1_fe_t *)p1_alloc64(13u * 4096u * sizeof(p1_fe_t));
    p1_fe_t (*eq_low)[4096] = (p1_fe_t (*)[4096])eq_low_buf;
    for (int rk = 0; rk < 13; rk++) {
        int rem = 12 - rk;
        if (rem == 0) eq_low[rk][0] = p1_one(); else p1_build_eq_lsb(r_zc + rk + 1, rem, eq_low[rk]);
    }
    p1_fe_t *J_arr = (p1_fe_t *)p1_alloc64(8192u * sizeof(p1_fe_t));
    p1_fe_t *G_arr = (p1_fe_t *)p1_alloc64(4096u * sizeof(p1_fe_t));
    m_proj_stream_ctx_t *sc = (m_proj_stream_ctx_t *)p1_alloc64(sizeof(m_proj_stream_ctx_t));
    m_proj_low_ctx_t    *lc = (m_proj_low_ctx_t    *)p1_alloc64(sizeof(m_proj_low_ctx_t));

    /* R0, R1, R2: 64-lane 2-channel GFNI */
    for (int rk = 0; rk <= 2; rk++) {
        m_gfni_proj_ctx_t gc;
        gc.X_bytes = m->X_bytes; gc.Y_bytes = m->Y_bytes; gc.wl = wl; gc.rk = rk; gc.G_out = G_arr;
        if (rk == 0) gc.L_w[0] = p1_one();
        else if (rk == 1) { p1_fe_t z0=z_zc[0]; gc.L_w[0]=p1_add(p1_one(),z0); gc.L_w[1]=z0; gc.L_w[2]=p1_add(p1_sq(z0),z0); }
        else {
            p1_fe_t z0=z_zc[0], z1=z_zc[1];
            p1_fe_t a0[3]={p1_add(p1_one(),z0),z0,p1_add(p1_sq(z0),z0)}, a1[3]={p1_add(p1_one(),z1),z1,p1_add(p1_sq(z1),z1)};
            for(int d1=0;d1<3;d1++) for(int d0=0;d0<3;d0++) gc.L_w[3*d1+d0]=p1_mul(a1[d1],a0[d0]);
        }
        pool_run(pool, m_gfni_proj_worker, &gc);
        int nb = 1 << (12 - rk), use_alt = p1_eq(r_zc[rk], p1_zero());
        p1_fe_t q0 = p1_zero(), qinf = p1_zero();
        if (rk > 0) for (int b=0;b<nb;b++) q0 = p1_add(q0, p1_mul(eq_low[rk][b], J_arr[2*b + use_alt]));
        for (int b=0;b<nb;b++) qinf = p1_add(qinf, p1_mul(eq_low[rk][b], G_arr[b]));
        pf->zc_q0[rk] = q0; pf->zc_qinf[rk] = qinf;
        p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        p1_fe_t z = p1_fs_squeeze(&fs, 100u + (uint32_t)rk); z_zc[rk] = z;
        p1_fe_t z2_z = p1_add(p1_sq(z), z);
        if (rk == 0) for (int b=0;b<nb;b++) J_arr[b] = p1_mul(z2_z, G_arr[b]);
        else for (int b=0;b<nb;b++) J_arr[b] = p1_add(p1_add(J_arr[2*b], p1_mul(z, p1_add(J_arr[2*b], J_arr[2*b+1]))), p1_mul(z2_z, G_arr[b]));
    }
    /* R3, R4 (delta-only) + R5 (materialize U, V) */
    for (int rk = 3; rk <= 5; rk++) {
        int K = 1 << rk; p1_fe_t ef[32]; p1_build_eq_lsb(z_zc, rk, ef);
        sc->X_bytes=m->X_bytes; sc->Y_bytes=m->Y_bytes; sc->wh_j=wh_j; sc->rk=rk;
        sc->Ul_out=m->X_al; sc->Uh_out=m->X_ah; sc->Vl_out=m->Y_al; sc->Vh_out=m->Y_ah;
        rs32_projection_matrices(ef, K, g_m_map_x, sc->u_matrix);
        rs32_projection_matrices(ef, K, g_m_map_V, sc->v_matrix);
        pool_run(pool, m_proj_stream_worker, sc);
        int nb = 1 << (12 - rk), use_alt = p1_eq(r_zc[rk], p1_zero());
        for (int b=0;b<nb;b++){p1_fe_t s=p1_zero(); for(int t=0;t<nt;t++) s=p1_add(s,sc->p_G[t][b]); G_arr[b]=s;}
        p1_fe_t q0=p1_zero(), qinf=p1_zero();
        for (int b=0;b<nb;b++){q0=p1_add(q0,p1_mul(eq_low[rk][b],J_arr[2*b+use_alt])); qinf=p1_add(qinf,p1_mul(eq_low[rk][b],G_arr[b]));}
        pf->zc_q0[rk]=q0; pf->zc_qinf[rk]=qinf;
        p1_fe_t msg[2]={q0,qinf}; qrom_fs_absorb(&fs,msg,sizeof(msg));
        p1_fe_t z=p1_fs_squeeze(&fs,100u+(uint32_t)rk); z_zc[rk]=z; p1_fe_t z2_z=p1_add(p1_sq(z),z);
        for (int b=0;b<nb;b++) J_arr[b]=p1_add(p1_add(J_arr[2*b],p1_mul(z,p1_add(J_arr[2*b],J_arr[2*b+1]))),p1_mul(z2_z,G_arr[b]));
    }
    p1_fe_t J6_saved[128], W_l_proj[128]; memcpy(J6_saved, J_arr, sizeof(J6_saved));
    gf128_t *Ucl=m->X_al,*Uch=m->X_ah,*Vcl=m->Y_al,*Vch=m->Y_ah,*Unl=m->X_bl,*Unh=m->X_bh,*Vnl=m->Y_bl,*Vnh=m->Y_bh;
    for (int rk = 6; rk <= 12; rk++) {
        int nb = 1 << (12 - rk), use_alt = p1_eq(r_zc[rk], p1_zero());
        lc->Ucl=Ucl; lc->Uch=Uch; lc->Vcl=Vcl; lc->Vch=Vch; lc->Unl=Unl; lc->Unh=Unh; lc->Vnl=Vnl; lc->Vnh=Vnh;
        lc->wh_j=wh_j; lc->z_prev=z_zc[rk-1]; lc->rk=rk; lc->n_b=nb;
        pool_run(pool, m_proj_low_worker, lc);
        for (int b=0;b<nb;b++){p1_fe_t s=p1_zero(); for(int t=0;t<nt;t++) s=p1_add(s,lc->p_G[t][b]); G_arr[b]=s;}
        if (rk == 6) for (int l=0;l<128;l++){p1_fe_t p6=p1_zero(); for(int t=0;t<nt;t++) p6=p1_add(p6,lc->p_P6[t][l]); W_l_proj[l]=p1_add(J6_saved[l],p6);}
        p1_fe_t q0=p1_zero(), qinf=p1_zero();
        for (int b=0;b<nb;b++){q0=p1_add(q0,p1_mul(eq_low[rk][b],J_arr[2*b+use_alt])); qinf=p1_add(qinf,p1_mul(eq_low[rk][b],G_arr[b]));}
        pf->zc_q0[rk]=q0; pf->zc_qinf[rk]=qinf;
        p1_fe_t msg[2]={q0,qinf}; qrom_fs_absorb(&fs,msg,sizeof(msg));
        p1_fe_t z=p1_fs_squeeze(&fs,100u+(uint32_t)rk); z_zc[rk]=z; p1_fe_t z2_z=p1_add(p1_sq(z),z);
        for (int b=0;b<nb;b++) J_arr[b]=p1_add(p1_add(J_arr[2*b],p1_mul(z,p1_add(J_arr[2*b],J_arr[2*b+1]))),p1_mul(z2_z,G_arr[b]));
        gf128_t *t; t=Ucl;Ucl=Unl;Unl=t; t=Uch;Uch=Unh;Unh=t; t=Vcl;Vcl=Vnl;Vnl=t; t=Vch;Vch=Vnh;Vnh=t;
    }
    free(lc); free(sc); free(G_arr); free(J_arr); free(eq_low_buf); free(wl); free(wh_j); free(eq_r_hi);

    /* R13..LOG_ZC-1: High-hash axes + implicit K_carry */
    p1_fe_t *eq_rh = (p1_fe_t *)p1_alloc64((size_t)P1_N_HH * sizeof(p1_fe_t));
    p1_fe_t K_carry = p1_one();
    uint32_t cur_H = P1_N_HH;
    for (int rk = 13; rk < LOG_ZC; rk++) {
        int rem = (LOG_ZC - 1) - rk, use_alt = p1_eq(r_zc[rk], p1_zero());
        if (rem == 0) eq_rh[0] = p1_one(); else p1_build_eq_lsb(r_zc + rk + 1, rem, eq_rh);
        uint32_t half = cur_H >> 1;
        p1_fe_t q0 = p1_zero(), qinf = p1_zero();
        rs32_high_fold_t fold = {
            .ul=Ucl, .uh=Uch, .vl=Vcl, .vh=Vch,
            .out_ul=Unl, .out_uh=Unh, .out_vl=Vnl, .out_vh=Vnh,
            .eq=eq_rh, .previous=z_zc[rk-1], .count=cur_H, .use_alt=use_alt
        };
        if (half >= 32) pool_run(pool, rs32_high_fold_worker, &fold);
        else rs32_high_fold_worker(0, 1, &fold, NULL);
        for (int r = 0; r < N_ROUNDS; r++) {
            q0 = p1_add(q0, p1_mul(gam[r], fold.s0[r]));
            qinf = p1_add(qinf, p1_mul(gam[r], fold.sinf[r]));
        }
        pf->zc_q0[rk] = q0; pf->zc_qinf[rk] = qinf;
        p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        p1_fe_t z = p1_fs_squeeze(&fs, 100u + (uint32_t)rk); z_zc[rk] = z;
        K_carry = p1_mul(K_carry, use_alt ? p1_add(p1_one(), z) : p1_mul(z, p1_inv(r_zc[rk])));
        gf128_t *tmp = Ucl; Ucl = Unl; Unl = tmp;
        tmp = Uch; Uch = Unh; Unh = tmp;
        tmp = Vcl; Vcl = Vnl; Vnl = tmp;
        tmp = Vch; Vch = Vnh; Vnh = tmp;
        cur_H = half;
    }
    for (int r = 0; r < N_ROUNDS; r++) {
        p1_fe_t u0 = {Ucl[2*r], Uch[2*r]}, u1 = {Ucl[2*r+1], Uch[2*r+1]};
        pf->U_claim[r] = p1_add(u0, p1_mul(z_zc[LOG_ZC-1], p1_add(u0, u1)));
    }
    free(eq_rh);
    qrom_fs_absorb(&fs, pf->U_claim, sizeof(pf->U_claim));
    double t3 = now_sec();

    /* STAGE 4: Single-Pass O1 + Fast Bridge + Radix(4,4,8)/7R + Parallel LUT + O2 + WSC */
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t kappa_l = (wl_mode != 0) ? p1_fs_squeeze(&fs, 205) : p1_zero();
    p1_fe_t tau_l   = (wl_mode != 0) ? p1_fs_squeeze(&fs, 206) : p1_zero();
    m_s4_weights_t *W = (m_s4_weights_t *)p1_alloc64(sizeof(m_s4_weights_t));
    p1_fe_t pub_const, w_pub_unsc;
    m_build_s4_weights(wl_mode, eta, kappa_l, tau_l, gam, pf->U_claim, K_carry, z_zc, r_zc, W, &pub_const, &w_pub_unsc);
    m_build_dense_weights(W);
    p1_fe_t *W_az  = (p1_fe_t *)p1_alloc64((size_t)(N_POLYS * 2048u) * sizeof(p1_fe_t));
    gf128_t *Wpr_l = (gf128_t *)p1_alloc64((size_t)(N_POLYS * 2048u) * sizeof(gf128_t));
    gf128_t *Wpr_h = (gf128_t *)p1_alloc64((size_t)(N_POLYS * 2048u) * sizeof(gf128_t));
    for (int pm = 0; pm < N_POLYS; pm++) for (int st = 0; st < 4; st++) {
        int s = 4 * pm + st;
        for (int c = 0; c < 64; c++) for (int b = 0; b < 8; b++) {
            int idx = (pm << 11) | (st << 9) | (c << 3) | b;
            W_az[idx] = W->az_scb[s][c][b];
            m->Wp_l[idx] = W->az_scb[s][c][b].lo; m->Wp_h[idx] = W->az_scb[s][c][b].hi;
            Wpr_l[idx]   = W->ar_scb[s][c][b].lo; Wpr_h[idx]   = W->ar_scb[s][c][b].hi;
        }
    }
    gf128_t Wlm0_l[512] __attribute__((aligned(64))), Wlm0_h[512] __attribute__((aligned(64)));
    gf128_t Wlm1_l[512] __attribute__((aligned(64))), Wlm1_h[512] __attribute__((aligned(64)));
    gf128_t Wlo_l[512]  __attribute__((aligned(64))), Wlo_h[512]  __attribute__((aligned(64)));
    if (wl_mode != 0) for (int i = 0; i < 512; i++) {
        Wlm0_l[i]=W->W_link_M0[i].lo; Wlm0_h[i]=W->W_link_M0[i].hi;
        Wlm1_l[i]=W->W_link_M1[i].lo; Wlm1_h[i]=W->W_link_M1[i].hi;
        Wlo_l[i] =W->W_link_O[i].lo;  Wlo_h[i] =W->W_link_O[i].hi;
    }

    m_o1_ctx_t *o1c = (m_o1_ctx_t *)p1_alloc64(sizeof(m_o1_ctx_t));
    o1c->wl_mode = wl_mode; for (int p=0;p<N_POLYS;p++) o1c->polys[p]=m->polys[p];
    o1c->W_az = W_az; o1c->W_link_M0 = W->W_link_M0; o1c->W_link_M1 = W->W_link_M1; o1c->W_link_O = W->W_link_O;
    o1c->eq_hh_z = W->eq_hh_z; o1c->eq_lM0 = W->eq_lM0; o1c->eq_lM1 = W->eq_lM1; o1c->eq_lO = W->eq_lO;
#ifdef MITHRIL_O1_PARITY
    o1_pack_weights(W_az, o1c->packed_weights);
#endif
    pool_run(pool, m_o1_worker, o1c);
    p1_fe_t d_part[128], ep10 = p1_one();
    for (int k = 0; k < 10; k++) ep10 = p1_mul(ep10, eta);
    p1_fe_t dK = p1_mul(ep10, K_carry);
    for (int u = 0; u < 128; u++) {
        p1_fe_t sv = p1_zero(); for (int t = 0; t < nt; t++) sv = p1_add(sv, o1c->partial_s[t][u]);
        d_part[u] = p1_add(sv, p1_mul(dK, p1_add(W_l_proj[u], w_pub_unsc)));
    }
    free(o1c); free(W_az);

    p1_fe_t radix_claim = p1_zero();
    if (rs_mode == 0) {
        memcpy(pf->rs_data, d_part, 128 * sizeof(p1_fe_t));
        qrom_fs_absorb(&fs, pf->rs_data, 128 * sizeof(p1_fe_t));
        p1_fe_t alpha = p1_fs_squeeze(&fs, 210), cf[256], cur = p1_one();
        for (int k = 0; k < 256; k++) { cf[k] = cur; cur = p1_mul(cur, alpha); }
        m_lut_ctx_t lc0 = { cf, 0, m->fb }; pool_run(pool, m_lut_worker, &lc0);
    } else {
        static const int g4[7]={2,2,2,2,2,2,2}, g3[3]={4,4,8};
        int ns = (rs_mode == 4) ? 7 : 3; const int *gs = (rs_mode == 4) ? g4 : g3;
        p1_fe_t g_lo[128], U[128], s_g[128]; p1_build_eq_lsb(z_zc + LOG_CELLS, 7, g_lo);
        m_pk_ctx_t pkc = { g_lo, d_part, U, s_g }; pool_run(pool, m_pk_worker, &pkc);
        p1_fe_t gam_st[7]; int cur_n = 128, r_off = 0;
        for (int st = 0; st < ns; st++) {
            int g = gs[st], b = cur_n / g;
            for (int j = 1; j < g; j++) {
                p1_fe_t Rj = p1_zero();
                for (int k = 0; k < b; k++) Rj = p1_add(Rj, m_sigma_pow(U[j*b + k], k));
                pf->rs_data[r_off + j - 1] = Rj;
            }
            qrom_fs_absorb(&fs, &pf->rs_data[r_off], (size_t)(g - 1) * sizeof(p1_fe_t));
            p1_fe_t gr = p1_fs_squeeze(&fs, 220u + (uint32_t)st); gam_st[st] = gr; r_off += (g - 1);
            if (b > 1) {
                p1_fe_t gp2[16]; gp2[0]=p1_one(); for(int j=1;j<g;j++) gp2[j]=p1_mul(gp2[j-1],gr);
                for (int j = 1; j < g; j++) {
                    p1_fe_t sig_g[64], cur = m_sigma_pow(gp2[j], 256 - (b - 1));
                    for (int s=0;s<b;s++){sig_g[(b-1)-s]=cur; cur=p1_sq(cur);}
                    for (int k=0;k<b;k++) U[k] = p1_add(U[k], p1_mul(sig_g[k], U[j*b + k]));
                }
            } else {
                /* Evaluating the final radix block at gr gives the initial
                 * witness-sumcheck claim, the sum of the even and odd terms. */
                radix_claim = U[g - 1];
                for (int j = g - 2; j >= 0; j--)
                    radix_claim = p1_add(U[j], p1_mul(gr, radix_claim));
            }
            cur_n = b;
        }
        p1_fe_t c_coeff[128], M_k[128]; m_build_c_rs(rs_mode, gam_st, c_coeff);
        for (int k = 0; k < 128; k++) M_k[k] = p1_mul(c_coeff[k], s_g[k]);
        m_lut_ctx_t lc0 = { M_k, 1, m->fb }; pool_run(pool, m_lut_worker, &lc0);
    }

    m_o2_ctx_t o2 = {
        wl_mode, { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, Wpr_l, Wpr_h,
        Wlm0_l, Wlm0_h, Wlm1_l, Wlm1_h, Wlo_l, Wlo_h, W->eq_hh_z, W->eq_hh_r, W->eq_lM0, W->eq_lM1, W->eq_lO, m->fb,
        { m->Tl_a[0], m->Tl_a[1], m->Tl_a[2] }, { m->El_a[0], m->El_a[1], m->El_a[2] }, { m->Eh_a[0], m->Eh_a[1], m->Eh_a[2] }
    };
    o2.accumulate_odd = (rs_mode == 0);
    pool_run(pool, m_o2_worker, &o2);
    p1_fe_t s0=p1_zero(), s1=p1_zero(), s2=p1_zero();
    for (int t = 0; t < nt; t++) { s0=p1_add(s0,o2.p_s0[t]); s1=p1_add(s1,o2.p_s1[t]); s2=p1_add(s2,o2.p_s2[t]); }
    if (rs_mode != 0) s1 = p1_add(radix_claim, s0);
    pf->wsc_s0[0]=s0; pf->wsc_s1[0]=s1; pf->wsc_s2[0]=s2;
    p1_fe_t z_open[LOG_OUTER];
    p1_fe_t wsc_claim = p1_add(s0, s1);
    { p1_fe_t msg[3]={s0,s1,s2}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_open[0]=p1_fs_squeeze(&fs,300); }
    { p1_fe_t z = z_open[0]; wsc_claim = p1_add(s0, p1_add(p1_mul(z, p1_add(wsc_claim, s2)), p1_mul(p1_sq(z), s2))); }

    uint32_t cur_n = N_OUTER >> 1;
    {
        m_o2_fold1_ctx_t f1 = {
            wl_mode, { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, Wpr_l, Wpr_h,
            Wlm0_l, Wlm0_h, Wlm1_l, Wlm1_h, Wlo_l, Wlo_h, W->eq_hh_z, W->eq_hh_r, W->eq_lM0, W->eq_lM1, W->eq_lO, m->fb,
            z_open[0],
            { (1==LOG_INTERLEAVE)?m->T_row_l[0]:m->Tl_b[0], (1==LOG_INTERLEAVE)?m->T_row_l[1]:m->Tl_b[1], (1==LOG_INTERLEAVE)?m->T_row_l[2]:m->Tl_b[2] },
            { (1==LOG_INTERLEAVE)?m->T_row_h[0]:m->Th_b[0], (1==LOG_INTERLEAVE)?m->T_row_h[1]:m->Th_b[1], (1==LOG_INTERLEAVE)?m->T_row_h[2]:m->Th_b[2] },
            { m->El_b[0], m->El_b[1], m->El_b[2] }, { m->Eh_b[0], m->Eh_b[1], m->Eh_b[2] },
            m->El_a, m->Eh_a, m->Tl_a
        };
        pool_run(pool, m_o2_fold1_worker, &f1);
        s0 = s2 = p1_zero();
        for (int t = 0; t < nt; t++) { s0 = p1_add(s0, f1.p_s0[t]); s2 = p1_add(s2, f1.p_s2[t]); }
        s1 = p1_add(wsc_claim, s0);
        pf->wsc_s0[1] = s0; pf->wsc_s1[1] = s1; pf->wsc_s2[1] = s2;
        p1_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg)); z_open[1] = p1_fs_squeeze(&fs, 301u);
        { p1_fe_t z = z_open[1]; wsc_claim = p1_add(s0, p1_add(p1_mul(z, p1_add(wsc_claim, s2)), p1_mul(p1_sq(z), s2))); }
    }
    free(Wpr_l); free(Wpr_h); free(W);

    gf128_t *Tcl[3]={m->Tl_b[0],m->Tl_b[1],m->Tl_b[2]}, *Tch[3]={m->Th_b[0],m->Th_b[1],m->Th_b[2]};
    gf128_t *Tnl[3]={m->Tl_a[0],m->Tl_a[1],m->Tl_a[2]}, *Tnh[3]={m->Th_a[0],m->Th_a[1],m->Th_a[2]};
    gf128_t *Ecl[3]={m->El_b[0],m->El_b[1],m->El_b[2]}, *Ech[3]={m->Eh_b[0],m->Eh_b[1],m->Eh_b[2]};
    gf128_t *Enl[3]={m->El_a[0],m->El_a[1],m->El_a[2]}, *Enh[3]={m->Eh_a[0],m->Eh_a[1],m->Eh_a[2]};
    for (int r = 2; r < LOG_OUTER; r++) {
        cur_n >>= 1;
        gf128_t *Tdl[3]={(r==LOG_INTERLEAVE)?m->T_row_l[0]:Tnl[0],(r==LOG_INTERLEAVE)?m->T_row_l[1]:Tnl[1],(r==LOG_INTERLEAVE)?m->T_row_l[2]:Tnl[2]};
        gf128_t *Tdh[3]={(r==LOG_INTERLEAVE)?m->T_row_h[0]:Tnh[0],(r==LOG_INTERLEAVE)?m->T_row_h[1]:Tnh[1],(r==LOG_INTERLEAVE)?m->T_row_h[2]:Tnh[2]};
        p1_sc_ctx_t scc = { .n_polys=N_POLYS, .t_is_base=0, .n_out=cur_n, .ch=z_open[r-1] };
        for(int p=0;p<N_POLYS;p++){scc.T_lo_in[p]=Tcl[p];scc.T_hi_in[p]=Tch[p];scc.E_lo_in[p]=Ecl[p];scc.E_hi_in[p]=Ech[p];scc.T_lo_out[p]=Tdl[p];scc.T_hi_out[p]=Tdh[p];scc.E_lo_out[p]=Enl[p];scc.E_hi_out[p]=Enh[p];}
        s0=s2=p1_zero();
        if(cur_n>=(uint32_t)(nt*8)){pool_run(pool,m_sc_worker_fast,&scc);for(int t=0;t<nt;t++){s0=p1_add(s0,scc.p_s0[t]);s2=p1_add(s2,scc.p_s2[t]);}}
        else{m_sc_worker_fast(0,1,&scc,NULL);s0=scc.p_s0[0];s2=scc.p_s2[0];}
        s1 = p1_add(wsc_claim, s0);
        pf->wsc_s0[r]=s0; pf->wsc_s1[r]=s1; pf->wsc_s2[r]=s2;
        p1_fe_t msg[3]={s0,s1,s2}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_open[r]=p1_fs_squeeze(&fs,300u+(uint32_t)r);
        { p1_fe_t z = z_open[r]; wsc_claim = p1_add(s0, p1_add(p1_mul(z, p1_add(wsc_claim, s2)), p1_mul(p1_sq(z), s2))); }
        for(int p=0;p<N_POLYS;p++){
            if(r==LOG_INTERLEAVE){Tcl[p]=m->T_row_l[p];Tch[p]=m->T_row_h[p];Tnl[p]=m->Tl_a[p];Tnh[p]=m->Th_a[p];}
            else if(r==LOG_INTERLEAVE+1){Tcl[p]=m->Tl_a[p];Tch[p]=m->Th_a[p];Tnl[p]=m->Tl_b[p];Tnh[p]=m->Th_b[p];}
            else{gf128_t *t;t=Tcl[p];Tcl[p]=Tnl[p];Tnl[p]=t;t=Tch[p];Tch[p]=Tnh[p];Tnh[p]=t;}
            gf128_t *et;et=Ecl[p];Ecl[p]=Enl[p];Enl[p]=et;et=Ech[p];Ech[p]=Enh[p];Enh[p]=et;
        }
    }
    for(int p=0;p<N_POLYS;p++){p1_fe_t t0v={Tcl[p][0],Tch[p][0]},t1v={Tcl[p][1],Tch[p][1]};pf->t_claim[p]=p1_add(t0v,p1_mul(z_open[LOG_OUTER-1],p1_add(t0v,t1v)));}
    qrom_fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    double t4 = now_sec();

    /* STAGE 5: GF(2^32) F0 NTT + 8-Way FRI + 512-Coeff Tail + PoW + Selective Slab Replay */
    p1_fe_t lam_f=p1_fs_squeeze(&fs,400), lam2_f=p1_sq(lam_f);
    m_build_eq_lsb_fast(z_open+LOG_INTERLEAVE, LOG_K, m->Efl_a, m->Efh_a);
    {
        m_f0_init_ctx_t ic = {
            .Trl = { m->T_row_l[0], m->T_row_l[1], m->T_row_l[2] },
            .Trh = { m->T_row_h[0], m->T_row_h[1], m->T_row_h[2] },
            .Efl = m->Efl_a, .Efh = m->Efh_a, .Tfl = m->Tfl_a, .Tfh = m->Tfh_a,
            .lam = lam_f, .lam2 = lam2_f, .n_k = N_K
        };
        pool_run(pool, m_f0_init_worker, &ic);
        s0 = s1 = s2 = p1_zero();
        for (int t = 0; t < nt; t++) {
            s0 = p1_add(s0, ic.p_s0[t]); s1 = p1_add(s1, ic.p_s1[t]); s2 = p1_add(s2, ic.p_s2[t]);
        }
    }
    pf->fsc_s0[0]=s0; pf->fsc_s1[0]=s1; pf->fsc_s2[0]=s2;
    /* Encode bar_a on V (M = 4 * N_K points in K) */
    for (uint32_t cid = 0; cid < RS32_N_COSETS; cid++) {
        rs32_f0_up_ctx_t f0c = { cid, m->Tfl_a, m->Tfh_a, m->F_buf[0] + (size_t)cid * N_K };
        pool_run(pool, rs32_f0_upper_worker, &f0c);
        pool_run(pool, rs32_f0_lower_worker, &f0c);
    }
    double t5_f0 = now_sec();

    gf128_t *Tfcl=m->Tfl_a,*Tfch=m->Tfh_a,*Tfnl=m->Tfl_b,*Tfnh=m->Tfh_b;
    gf128_t *Efcl=m->Efl_a,*Efch=m->Efh_a,*Efnl=m->Efl_b,*Efnh=m->Efh_b;
    uint32_t fcur = N_K; int fri_r = 0;
    p1_fe_t fsc_claim = p1_add(pf->fsc_s0[0], pf->fsc_s1[0]);
    for (int i = 0; i < LOG_K; i++) {
        if (i < RS32_R_STOP && fri_r < RS32_N_FRI_TREES && i == g_fri_commit_round[fri_r]) {
            rs32_build_fri_tree(pool, m->F_buf[i], m->fri_trees[fri_r], g_fri_tree_leaves[fri_r], RS32_ARITY[fri_r]);
            memcpy(pf->fri_roots[fri_r], m->fri_trees[fri_r][1], 32);
            qrom_fs_absorb(&fs, pf->fri_roots[fri_r], 32);
            fri_r++;
        }
        p1_fe_t msg[3] = { pf->fsc_s0[i], pf->fsc_s1[i], pf->fsc_s2[i] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        p1_fe_t zi = p1_fs_squeeze(&fs, 500u + (uint32_t)i);

        if (i < RS32_R_STOP) {
            uint32_t fnout = N_RS >> (i + 1);
            rs32_fold_ctx_t fc = { m->F_buf[i], m->F_buf[i + 1], fnout, i, zi };
            if (fnout >= (uint32_t)(nt * 16)) pool_run(pool, rs32_fold_worker, &fc);
            else rs32_fold_worker(0, 1, &fc, NULL);
        }
        { p1_fe_t s0c=pf->fsc_s0[i], s2c=pf->fsc_s2[i]; fsc_claim = p1_add(s0c, p1_add(p1_mul(zi, p1_add(fsc_claim, s2c)), p1_mul(p1_sq(zi), s2c))); }
        if (i + 1 < LOG_K) {
            fcur >>= 1;
            p1_sc_ctx_t fsc = { .n_polys=1, .t_is_base=0, .n_out=fcur, .ch=zi };
            fsc.T_lo_in[0]=Tfcl; fsc.T_hi_in[0]=Tfch; fsc.E_lo_in[0]=Efcl; fsc.E_hi_in[0]=Efch;
            fsc.T_lo_out[0]=Tfnl; fsc.T_hi_out[0]=Tfnh; fsc.E_lo_out[0]=Efnl; fsc.E_hi_out[0]=Efnh;
            if (fcur >= (uint32_t)(nt * 8)) {
                pool_run(pool, m_sc_worker_fast, &fsc);
                s0=s2=p1_zero(); for(int t=0;t<nt;t++){s0=p1_add(s0,fsc.p_s0[t]);s2=p1_add(s2,fsc.p_s2[t]);}
            } else { m_sc_worker_fast(0, 1, &fsc, NULL); s0=fsc.p_s0[0]; s2=fsc.p_s2[0]; }
            s1 = p1_add(fsc_claim, s0);
            pf->fsc_s0[i+1]=s0; pf->fsc_s1[i+1]=s1; pf->fsc_s2[i+1]=s2;
            gf128_t *t; t=Tfcl;Tfcl=Tfnl;Tfnl=t; t=Tfch;Tfch=Tfnh;Tfnh=t; t=Efcl;Efcl=Efnl;Efnl=t; t=Efch;Efch=Efnh;Efnh=t;
            if (i + 1 == RS32_R_STOP) {
                /* Capture exact RS32_K_FINAL terminal coefficients and bind into FS before suffix! */
                for (uint32_t k = 0; k < RS32_K_FINAL; k++) pf->a_final[k] = (p1_fe_t){ Tfcl[k], Tfch[k] };
                qrom_fs_absorb(&fs, pf->a_final, sizeof(pf->a_final));
            }
        }
    }
    if (pow_bits > 0) {
        p1_pow_ctx_t pc; memcpy(pc.fs_rate, fs.st, 32); pc.pow_bits = pow_bits;
        atomic_store(&pc.found, 0); pc.winner_nonce = 0; pool_run(pool, p1_pow_worker, &pc);
        pf->pow_nonce = pc.winner_nonce; qrom_fs_absorb(&fs, &pf->pow_nonce, sizeof(uint64_t));
    }
    for (int qi = 0; qi < n_queries; qi++) pf->raw_q[qi] = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)qi) & (N_LEAVES0 - 1u);
    pf->nu0 = m_dedup_sort(pf->raw_q, n_queries, pf->u0_idx);
    double t5_fri = now_sec();

    /* Selective Slab Replay: fused single-read 4-coset path when total_hits <= RS32_N_SLABS */
    {
        uint32_t total_hits = 0;
        uint8_t hit_all[RS32_N_COSETS][RS32_N_SLABS]; memset(hit_all, 0, sizeof(hit_all));
        uint8_t coset_any[RS32_N_COSETS]; memset(coset_any, 0, sizeof(coset_any));
        for (uint32_t cid = 0; cid < RS32_N_COSETS; cid++) {
            uint32_t c_lo = (cid << LOG_K) >> 1, c_hi = c_lo + (N_K >> 1);
            for (uint32_t q = 0; q < pf->nu0; q++) {
                uint32_t idx = pf->u0_idx[q];
                if (idx >= c_lo && idx < c_hi) {
                    uint32_t sl = (idx - c_lo) >> (RS32_SLAB_B - 1);
                    if (!hit_all[cid][sl]) { hit_all[cid][sl] = 1; total_hits++; coset_any[cid] = 1; }
                }
            }
        }
        int all_f16_up = !use_uniform;
        if (all_f16_up) {
            for (uint32_t cid = 0; cid < RS32_N_COSETS && all_f16_up; cid++) {
                uint32_t x_coset = cid << LOG_K;
                for (int i = LOG_K - 1; i >= RS32_SLAB_B && all_f16_up; i--) {
                    uint32_t stride = 1u << (i - RS32_SLAB_B + 1);
                    for (uint32_t blk = 0; blk < RS32_N_SLABS; blk += stride)
                        if (!g_tw_stage[i][(x_coset | (blk << RS32_SLAB_B)) >> (i + 1)].is_small) { all_f16_up = 0; break; }
                }
            }
        }
        if (all_f16_up && total_hits > 0 && total_hits <= RS32_N_SLABS) {
            rs32_replay4_ctx_t r4 = {
                { m->src_lo0[0], m->src_lo0[1], m->src_lo0[2] }, { m->src_lo1[0], m->src_lo1[1], m->src_lo1[2] },
                { m->src_hi0[0], m->src_hi0[1], m->src_hi0[2] }, { m->src_hi1[0], m->src_hi1[1], m->src_hi1[2] },
                { m->ws_lo0[0],  m->ws_lo0[1],  m->ws_lo0[2]  }, { m->ws_lo1[0],  m->ws_lo1[1],  m->ws_lo1[2]  },
                { m->ws_hi0[0],  m->ws_hi0[1],  m->ws_hi0[2]  }, { m->ws_hi1[0],  m->ws_hi1[1],  m->ws_hi1[2]  },
                {{0}}, {0}, total_hits, {0}, {0}, pf->u0_idx, pf->nu0, pf->u0_leaf0
            };
            uint32_t sid = 0;
            for (uint32_t cid = 0; cid < RS32_N_COSETS; cid++) {
                r4.coset_any[cid] = coset_any[cid];
                for (uint32_t sl = 0; sl < RS32_N_SLABS; sl++) {
                    if (hit_all[cid][sl]) {
                        r4.slot_map[cid][sl] = (uint16_t)sid;
                        r4.slot_cid[sid] = cid; r4.slot_slab[sid] = sl; sid++;
                    } else r4.slot_map[cid][sl] = 0xFFFFu;
                }
            }
            pool_run(pool, rs32_upper_replay4_worker, &r4);
            pool_run(pool, rs32_lower_replay4_worker, &r4);
        } else {
            for (uint32_t cid = 0; cid < RS32_N_COSETS; cid++) {
                if (!coset_any[cid]) continue;
                rs32_upper_ctx_t up = { use_uniform, cid,
                    { m->src_lo0[0], m->src_lo0[1], m->src_lo0[2] }, { m->src_lo1[0], m->src_lo1[1], m->src_lo1[2] },
                    { m->src_hi0[0], m->src_hi0[1], m->src_hi0[2] }, { m->src_hi1[0], m->src_hi1[1], m->src_hi1[2] },
                    { m->ws_lo0[0],  m->ws_lo0[1],  m->ws_lo0[2]  }, { m->ws_lo1[0],  m->ws_lo1[1],  m->ws_lo1[2]  },
                    { m->ws_hi0[0],  m->ws_hi0[1],  m->ws_hi0[2]  }, { m->ws_hi1[0],  m->ws_hi1[1],  m->ws_hi1[2]  }, hit_all[cid] };
                pool_run(pool, rs32_upper_worker, &up);
                rs32_lower_ctx_t lo = { use_uniform, 1, cid,
                    { m->ws_lo0[0],  m->ws_lo0[1],  m->ws_lo0[2]  }, { m->ws_lo1[0],  m->ws_lo1[1],  m->ws_lo1[2]  },
                    { m->ws_hi0[0],  m->ws_hi0[1],  m->ws_hi0[2]  }, { m->ws_hi1[0],  m->ws_hi1[1],  m->ws_hi1[2]  },
                    NULL, hit_all[cid], pf->u0_idx, pf->nu0, pf->u0_leaf0 };
                pool_run(pool, rs32_lower_worker, &lo);
            }
        }
    }
    double t5 = now_sec();
    size_t wlen = rs32_serialize_lossless(pf, m, wire_out, wire_cap, led);
    double t6 = now_sec();

    if (prof) {
        prof->s1=(t1-t0)*1e3; prof->s2_pack=tp; prof->s2_enc=te; prof->s2=(t2-t1)*1e3;
        prof->s3a=(t3-t2)*1e3; prof->s4=(t4-t3)*1e3;
        prof->s5_f0=(t5_f0-t4)*1e3; prof->s5_fri=(t5_fri-t5_f0)*1e3; prof->s5_replay=(t5-t5_fri)*1e3;
        prof->s5=(t5-t4)*1e3; prof->ser=(t6-t5)*1e3; prof->total=(t6-t0)*1e3;
    }
    return wlen;
}

/* ==================== 9. HARDENED 1-CORE LOSSLESS VERIFIER-DECODER ==================== */
static mithril_protocol_profile_t rs32_make_expected_profile(int min_queries, int min_pow, int wl_mode, int rs_mode) {
    mithril_protocol_profile_t p; memset(&p, 0, sizeof(p));
    p.expected_wire_version      = MITHRIL_WIRE_RS32_V1;
    p.expected_field_bits        = 256u;
    p.expected_base_field_bits   = 128u;
    p.expected_commit_field_bits = 32u;
    p.expected_hash_id           = MITHRIL_HASH_BLAKE3_STD;
    p.expected_digest_bytes      = 32u;
    p.expected_n_hashes          = (uint32_t)N_HASHES;
    p.expected_log_interleave    = (uint32_t)LOG_INTERLEAVE;
    p.expected_log_k             = (uint32_t)LOG_K;
    p.expected_log_rs            = (uint32_t)LOG_RS;
    p.expected_leaf_bytes        = 768u;
    p.expected_n_fri_trees       = (uint32_t)RS32_N_FRI_TREES;
    for (uint32_t i = 0; i < 4u; i++) p.expected_fri_arities[i] = (i < (uint32_t)RS32_N_FRI_TREES) ? (uint32_t)RS32_ARITY[i] : 1u;
    p.expected_k_final           = (uint32_t)RS32_K_FINAL;
    p.min_n_queries              = (uint32_t)min_queries;
    p.max_n_queries              = (uint32_t)MAX_QUERIES;
    p.min_pow_bits               = (uint32_t)min_pow;
    p.expected_wl_mode           = (uint32_t)wl_mode;
    p.expected_rs_mode           = (uint32_t)rs_mode;
    return p;
}

/* Four consecutive coefficient/weight pairs per register. The equality
 * coefficients stay fixed across Frobenius rounds. */
typedef struct {
    __m512i eq_lo, eq_hi, mix_lo, mix_hi, sr_lo, sr_hi;
} rs32_mix_quad_t;

static inline void rs32_split_quad(const p1_fe_t *src, __m512i *lo, __m512i *hi) {
    deinterleave_x4(_mm512_loadu_si512(src), _mm512_loadu_si512(src + 2), lo, hi);
}

static void rs32_mix_dots_and_square(rs32_mix_quad_t quads[16], p1_fe_t *mix, p1_fe_t *sr) {
    p1_unred_acc_t a, b;
    p1_acc_zero(&a);
    p1_acc_zero(&b);
    for (int i = 0; i < 16; i++) {
        rs32_mix_quad_t *q = &quads[i];
        p1_madd_unred_x4(q->eq_lo, q->eq_hi, q->mix_lo, q->mix_hi, &a);
        p1_madd_unred_x4(q->eq_lo, q->eq_hi, q->sr_lo, q->sr_hi, &b);
        gf256_sq_soa_x4(q->mix_lo, q->mix_hi, &q->mix_lo, &q->mix_hi);
        gf256_sq_soa_x4(q->sr_lo, q->sr_hi, &q->sr_lo, &q->sr_hi);
    }
    *mix = p1_acc_finish(&a);
    *sr = p1_acc_finish(&b);
}

/* Group independent parent compressions within a single authenticated level.
 * Both inputs keep their canonical left/right positions and wire read order. */
static int rs32_verify_parent_level(m_r_t *r, const uint32_t *indices,
    const uint8_t digests[][32], uint32_t count, uint32_t *parents, uint8_t hashes[][32]) {
    uint8_t pairs[32][32] __attribute__((aligned(64)));
    uint32_t written = 0, pending = 0;
    for (uint32_t i = 0; i < count; ) {
        uint32_t index = indices[i];
        uint8_t (*pair)[32] = pairs + 2 * pending;
        memcpy(pair[index & 1u], digests[i], 32);
        i++;
        if (i < count && indices[i] == (index ^ 1u)) {
            memcpy(pair[(index & 1u) ^ 1u], digests[i], 32);
            i++;
        } else if (!mr_get(r, pair[(index & 1u) ^ 1u], 32)) {
            return -1;
        }
        parents[written + pending++] = index >> 1;
        if (pending == 16) {
            b3_hash_parents_16x(pairs, hashes + written);
            written += 16;
            pending = 0;
        }
    }
    for (uint32_t j = 0; j < pending; j++)
        b3_hash_parent_scalar(pairs[2*j], pairs[2*j+1], hashes[written+j]);
    return (int)(written + pending);
}

static int rs32_verify_lossless(
    const uint8_t *wire, size_t wire_len,
    const mithril_protocol_profile_t *prof,
    int *err_code, rs32_vprof_t *vp
) {
    double tv0 = now_sec();
    m_r_t r = { wire, wire_len, 0, 0 };
    rs32_proto_hdr_t hdr; uint64_t pow_nonce = 0; uint8_t commit_root[32], fri_roots[RS32_N_FRI_TREES][32];
    if (!mr_get(&r, &hdr, sizeof(hdr)) || !mr_get(&r, &pow_nonce, 8)) { *err_code = 101; return 0; }
    mithril_canonical_hdr_t chdr; memset(&chdr, 0, sizeof(chdr));
    chdr.wire_version      = MITHRIL_WIRE_RS32_V1;
    chdr.field_bits        = 256u;
    chdr.base_field_bits   = 128u;
    chdr.commit_field_bits = 32u;
    chdr.hash_id           = MITHRIL_HASH_BLAKE3_STD;
    chdr.digest_bytes      = 32u;
    chdr.n_hashes          = hdr.n_hashes;
    chdr.log_interleave    = hdr.log_interleave;
    chdr.log_k             = hdr.log_k;
    chdr.log_rs            = hdr.log_rs;
    chdr.leaf_bytes        = 768u;
    chdr.n_fri_trees       = hdr.n_fri_trees;
    for (uint32_t i = 0; i < 4u; i++) chdr.fri_arities[i] = (i < (uint32_t)RS32_N_FRI_TREES) ? (uint32_t)RS32_ARITY[i] : 1u;
    chdr.k_final           = hdr.k_final;
    chdr.n_queries         = hdr.n_queries;
    chdr.pow_bits          = hdr.pow_bits;
    chdr.wl_mode           = hdr.wl_mode;
    chdr.rs_mode           = hdr.rs_mode;
    /* Enforce caller's complete canonical security profile BEFORE decoding the proof body! */
    if (!mithril_profile_validate_hdr(&chdr, prof, err_code)) return 0;
    int n_queries=(int)hdr.n_queries, pow_bits=(int)hdr.pow_bits, wl_mode=(int)hdr.wl_mode, rs_mode=(int)hdr.rs_mode;

    p1_fe_t zc_q0[LOG_ZC], zc_qinf[LOG_ZC], U_claim[N_ROUNDS], rs_data[128];
    p1_fe_t wsc_s0[LOG_OUTER], wsc_s2[LOG_OUTER], t_claim[N_POLYS], fsc_s0[LOG_K], fsc_s2[LOG_K];
    p1_fe_t a_final[RS32_K_FINAL];
    if (!mr_get(&r, zc_q0, sizeof(zc_q0)) || !mr_get(&r, zc_qinf, sizeof(zc_qinf)) || !mr_get(&r, U_claim, sizeof(U_claim)) ||
        !mr_get(&r, rs_data, (size_t)m_rs_n_scalars(rs_mode)*sizeof(p1_fe_t)) ||
        !mr_get(&r, wsc_s0, sizeof(wsc_s0)) || !mr_get(&r, wsc_s2, sizeof(wsc_s2)) || !mr_get(&r, t_claim, sizeof(t_claim)) ||
        !mr_get(&r, fsc_s0, sizeof(fsc_s0)) || !mr_get(&r, fsc_s2, sizeof(fsc_s2)) ||
        !mr_get(&r, commit_root, 32) || !mr_get(&r, fri_roots, sizeof(fri_roots)) ||
        !mr_get(&r, a_final, sizeof(a_final))) { *err_code = 103; return 0; }

    /* Replay Hardened Fiat-Shamir (geometry header bound BEFORE commit_root!) */
    qrom_fs_t fs; qrom_fs_init(&fs, "MITHRIL-RS32-V1");
    qrom_fs_absorb(&fs, &hdr, sizeof(hdr));
    qrom_fs_absorb(&fs, commit_root, 32);

    /* Stage 3A Zerocheck replay */
    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = p1_fs_squeeze(&fs, 10u + (uint32_t)k);
    p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam[N_ROUNDS], gp = p1_one();
    for (int j = 0; j < N_ROUNDS; j++) { gam[j] = gp; gp = p1_mul(gp, gamma); }

    p1_fe_t zc_claim = p1_zero(), K_carry = p1_one();
    for (int k = 0; k < LOG_ZC; k++) {
        p1_fe_t q_ep = zc_q0[k], qinf = zc_qinf[k];
        int use_alt = p1_eq(r_zc[k], p1_zero());
        p1_fe_t q0 = use_alt ? zc_claim : q_ep;
        p1_fe_t q1 = use_alt ? q_ep : p1_mul(p1_add(zc_claim, p1_mul(p1_add(p1_one(), r_zc[k]), q0)), p1_inv(r_zc[k]));
        if (k == 0 && (!p1_eq(q0, p1_zero()) || !p1_eq(q1, p1_zero()))) { *err_code = 1; return 0; }
        p1_fe_t msg[2] = { q_ep, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        p1_fe_t z = p1_fs_squeeze(&fs, 100u + (uint32_t)k); z_zc[k] = z;
        zc_claim = p1_add(p1_add(p1_mul(p1_add(p1_one(), z), q0), p1_mul(z, q1)), p1_mul(p1_add(p1_sq(z), z), qinf));
        if (k >= 13) K_carry = p1_mul(K_carry, use_alt ? p1_add(p1_one(), z) : p1_mul(z, p1_inv(r_zc[k])));
    }
    qrom_fs_absorb(&fs, U_claim, sizeof(U_claim));
    double tv1 = now_sec();

    /* Stage 4: Weights + Ring-Switch + Recoverable WSC + Factored O(log N)/O(M_N_GRPS) Verifier */
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t kappa_l = (wl_mode != 0) ? p1_fs_squeeze(&fs, 205) : p1_zero();
    p1_fe_t tau_l   = (wl_mode != 0) ? p1_fs_squeeze(&fs, 206) : p1_zero();
    m_s4_weights_t *W = (m_s4_weights_t *)p1_alloc64(sizeof(m_s4_weights_t));
    p1_fe_t pub_const;
    m_build_s4_weights(wl_mode, eta, kappa_l, tau_l, gam, U_claim, K_carry, z_zc, r_zc, W, &pub_const, NULL);
    p1_fe_t ep = p1_one(), y_exp = pub_const;
    for (int j = 0; j < N_ROUNDS; j++) { y_exp = p1_add(y_exp, p1_mul(ep, U_claim[j])); ep = p1_mul(ep, eta); }
    y_exp = p1_add(y_exp, p1_mul(ep, zc_claim));

    p1_fe_t eq_lo[128]; p1_build_eq_lsb(z_zc + LOG_CELLS, 7, eq_lo);
    p1_fe_t wsc_claim = p1_zero(), c_frob[256], M_k[128];
    int n_frob_steps = (rs_mode == 0) ? 256 : 128;
    if (rs_mode == 0) {
        p1_fe_t y_got = p1_zero();
        for (int u = 0; u < 128; u++) y_got = p1_add(y_got, p1_mul(eq_lo[u], rs_data[u]));
        if (!p1_eq(y_got, y_exp)) { free(W); *err_code = 3; return 0; }
        qrom_fs_absorb(&fs, rs_data, 128 * sizeof(p1_fe_t));
        p1_fe_t alpha = p1_fs_squeeze(&fs, 210), cf = p1_one();
        for (int k = 0; k < 256; k++) { c_frob[k] = cf; cf = p1_mul(cf, alpha); }
        for (int u = 0; u < 128; u++) {
            p1_fe_t su = rs_data[u], ph = p1_zero();
            for (int k = 0; k < 256; k++) { ph = p1_add(ph, p1_mul(c_frob[k], su)); su = p1_sq(su); }
            wsc_claim = p1_add(wsc_claim, p1_mul_base(ph, g_beta[u]));
        }
    } else {
        static const int g4[7]={2,2,2,2,2,2,2}, g3[3]={4,4,8};
        int ns = (rs_mode == 4) ? 7 : 3; const int *gs = (rs_mode == 4) ? g4 : g3;
        p1_fe_t Y = y_exp, gam_st[7]; int cur_n = 128, r_off = 0;
        for (int st = 0; st < ns; st++) {
            int g = gs[st], b = cur_n / g; p1_fe_t R0 = Y;
            for (int j = 1; j < g; j++) R0 = p1_add(R0, m_sigma_pow(rs_data[r_off + j - 1], j * b));
            qrom_fs_absorb(&fs, &rs_data[r_off], (size_t)(g - 1) * sizeof(p1_fe_t));
            p1_fe_t gr = p1_fs_squeeze(&fs, 220u + (uint32_t)st); gam_st[st] = gr;
            p1_fe_t Yn = R0, gpow = gr;
            for (int j = 1; j < g; j++) { Yn = p1_add(Yn, p1_mul(gpow, rs_data[r_off + j - 1])); gpow = p1_mul(gpow, gr); }
            Y = Yn; r_off += (g - 1); cur_n = b;
        }
        wsc_claim = Y;
        p1_fe_t c_coeff[128]; m_build_c_rs(rs_mode, gam_st, c_coeff);
        gf128_t cgl[128] __attribute__((aligned(64))), cgh[128] __attribute__((aligned(64)));
        for (int j = 0; j < 128; j++) { cgl[j] = eq_lo[j].lo; cgh[j] = eq_lo[j].hi; }
        m_apply_frob_128(cgl, cgh, &g_m_frob_seek8[0]);
        for (int step = 0; step < 128; step++) {
            int k = 127 - step;
            M_k[k] = p1_mul(c_coeff[k], m_dot_fe_base_128(cgl, cgh, g_m_beta_dual));
            if (step + 1 < 128) m_square_128(cgl, cgh);
        }
    }
    p1_fe_t z_open[LOG_OUTER];
    for (int rd = 0; rd < LOG_OUTER; rd++) {
        p1_fe_t s0v = wsc_s0[rd], s2v = wsc_s2[rd], s1v = p1_add(wsc_claim, s0v);
        p1_fe_t msg[3] = { s0v, s1v, s2v }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_open[rd] = p1_fs_squeeze(&fs, 300u + (uint32_t)rd); p1_fe_t z = z_open[rd];
        wsc_claim = p1_add(s0v, p1_add(p1_mul(z, p1_add(wsc_claim, s2v)), p1_mul(p1_sq(z), s2v)));
    }

    p1_fe_t eq_b[8], eq_oc[64], eq_s[4];
    p1_build_eq_lsb(z_open, 3, eq_b); p1_build_eq_lsb(z_open+3, 6, eq_oc); p1_build_eq_lsb(z_open+9, 2, eq_s);
    int p0 = (rs_mode == 0) ? 0 : 129;
    p1_fe_t c_b1_z[12], c_b1sq_z[12], c_b1sr_z[12], c_m1_z[12], c_b1_r[12], c_b1sr_r[12], c_msr_r[12];
    p1_fe_t wm1[64], wmsr[64], zc_c[6], zhz_c[P1_LOG_HH], zhr_c[P1_LOG_HH], b1[8], b1sq[8], b1sr[8], b2[8], b2sr[8];
    for (int s = 0; s < 12; s++) {
        c_b1_z[s]=m_sigma_pow(W->c_b1_z[s],p0); c_b1sq_z[s]=m_sigma_pow(W->c_b1sq_z[s],p0);
        c_b1sr_z[s]=m_sigma_pow(W->c_b1sr_z[s],p0); c_m1_z[s]=m_sigma_pow(W->c_m1_z[s],p0);
        c_b1_r[s]=m_sigma_pow(W->c_b1_r[s],p0); c_b1sr_r[s]=m_sigma_pow(W->c_b1sr_r[s],p0); c_msr_r[s]=m_sigma_pow(W->c_msr_r[s],p0);
    }
    for (int c = 0; c < 64; c++) { wm1[c]=m_sigma_pow(W->W_mix[c],p0); wmsr[c]=m_sigma_pow(W->W_mix_sr[c],p0); }
    for (int j = 0; j < 6; j++) zc_c[j] = m_sigma_pow(z_zc[j], p0);
    for (int j = 0; j < P1_LOG_HH; j++) { zhz_c[j]=m_sigma_pow(z_zc[LOG_CELLS+7+j],p0); zhr_c[j]=m_sigma_pow(r_zc[LOG_CELLS+7+j],p0); }
    for (int b = 0; b < 8; b++) {
        b1[b]=m_sigma_pow(p1_from_base(IOTA16_BASIS[b]),p0); b1sq[b]=m_sigma_pow(p1_from_base(g_m_b1_sq[b]),p0);
        b1sr[b]=m_sigma_pow(p1_from_base(g_m_b1_sr[b]),p0);  b2[b]=m_sigma_pow(p1_from_base(g_omega_tilde[b]),p0);
        b2sr[b]=m_sigma_pow(p1_from_base(g_m_b2_sr[b]),p0);
    }
    const int log_grp = P1_LOG_HH - 4;
    p1_fe_t eq_oh_g[256], eq_oh_s[16], eq_grp_c[256], tp_c[15], kap_c = p1_zero();
    uint8_t pub_mask[15][256];
    if (wl_mode != 0) {
        p1_build_eq_lsb(z_open + 11, log_grp, eq_oh_g);
        p1_build_eq_lsb(z_open + 11 + log_grp, 4, eq_oh_s);
        kap_c = m_sigma_pow(kappa_l, p0);
        p1_fe_t tc = p1_one();
        for (int s = 0; s < 15; s++) { tp_c[s] = m_sigma_pow(tc, p0); tc = p1_mul(tc, tau_l); }
        if (wl_mode >= 2) {
            p1_fe_t eq_grp[256]; p1_build_eq_lsb(z_zc + LOG_CELLS + 7, log_grp, eq_grp);
            for (uint32_t g = 0; g < M_N_GRPS; g++) eq_grp_c[g] = m_sigma_pow(eq_grp[g], p0);
            for (uint32_t s = 0; s < 15; s++)
                for (uint32_t g = 0; g < M_N_GRPS; g++)
                    pub_mask[s][g] = (uint8_t)((wl_mode == 2) ? m_var_active(s, g) : (m_merkle_dir(s, g) == 0));
        }
    }
    free(W);

    rs32_mix_quad_t quads[16];
    for (int i = 0; i < 16; i++) {
        rs32_split_quad(eq_oc + 4*i, &quads[i].eq_lo, &quads[i].eq_hi);
        rs32_split_quad(wm1 + 4*i, &quads[i].mix_lo, &quads[i].mix_hi);
        rs32_split_quad(wmsr + 4*i, &quads[i].sr_lo, &quads[i].sr_hi);
    }
    p1_fe_t E_eval[N_POLYS] = { p1_zero(), p1_zero(), p1_zero() };
    for (int step = 0; step < n_frob_steps; step++) {
        p1_fe_t cf = (rs_mode == 0) ? c_frob[step] : M_k[127 - step];
        p1_fe_t eh_z = p1_one(), eh_r = p1_one(), C1 = p1_one(), Cm1 = p1_zero(), Cmsr = p1_zero(), G_all = p1_one();
        for (int j = 0; j < P1_LOG_HH; j++) {
            p1_fe_t tz = p1_add(p1_one(), p1_add(zhz_c[j], z_open[11 + j]));
            eh_z = p1_mul(eh_z, tz); if (j < log_grp) G_all = p1_mul(G_all, tz);
            eh_r = p1_mul(eh_r, p1_add(p1_one(), p1_add(zhr_c[j], z_open[11 + j])));
        }
        for (int j = 0; j < 6; j++) C1 = p1_mul(C1, p1_add(p1_one(), p1_add(zc_c[j], z_open[3 + j])));
        rs32_mix_dots_and_square(quads, &Cm1, &Cmsr);
        p1_fe_t B1=p1_zero(), B1sq=p1_zero(), B1sr=p1_zero(), B2=p1_zero(), B2sr=p1_zero();
        for (int b = 0; b < 8; b++) {
            B1=p1_add(B1,p1_mul(eq_b[b],b1[b])); B1sq=p1_add(B1sq,p1_mul(eq_b[b],b1sq[b]));
            B1sr=p1_add(B1sr,p1_mul(eq_b[b],b1sr[b])); B2=p1_add(B2,p1_mul(eq_b[b],b2[b])); B2sr=p1_add(B2sr,p1_mul(eq_b[b],b2sr[b]));
        }
        p1_fe_t cz = p1_mul(cf, eh_z), cr = p1_mul(cf, eh_r);
        p1_fe_t BC1_z=p1_mul(cz,p1_mul(B1,C1)), BC1sq_z=p1_mul(cz,p1_mul(B1sq,C1)), BC1sr_z=p1_mul(cz,p1_mul(B1sr,C1)), BM1_z=p1_mul(cz,p1_mul(B2,Cm1));
        p1_fe_t BC1_r=p1_mul(cr,p1_mul(B1,C1)), BC1sr_r=p1_mul(cr,p1_mul(B1sr,C1)), BMsr_r=p1_mul(cr,p1_mul(B2sr,Cmsr));
        for (int m = 0; m < N_POLYS; m++) {
            p1_fe_t a1=p1_zero(),a1q=p1_zero(),a1s=p1_zero(),am1=p1_zero(),r1=p1_zero(),r1s=p1_zero(),ams=p1_zero();
            for (int st = 0; st < 4; st++) {
                int s = 4 * m + st;
                a1=p1_add(a1,p1_mul(eq_s[st],c_b1_z[s])); a1q=p1_add(a1q,p1_mul(eq_s[st],c_b1sq_z[s]));
                a1s=p1_add(a1s,p1_mul(eq_s[st],c_b1sr_z[s])); am1=p1_add(am1,p1_mul(eq_s[st],c_m1_z[s]));
                r1=p1_add(r1,p1_mul(eq_s[st],c_b1_r[s])); r1s=p1_add(r1s,p1_mul(eq_s[st],c_b1sr_r[s])); ams=p1_add(ams,p1_mul(eq_s[st],c_msr_r[s]));
            }
            p1_fe_t acc = p1_add(p1_add(p1_mul(a1,BC1_z),p1_mul(a1q,BC1sq_z)), p1_add(p1_mul(a1s,BC1sr_z),p1_mul(am1,BM1_z)));
            acc = p1_add(acc, p1_add(p1_mul(ams,BMsr_r), p1_add(p1_mul(r1,BC1_r),p1_mul(r1s,BC1sr_r))));
            E_eval[m] = p1_add(E_eval[m], acc);
        }
        if (wl_mode != 0) {
            p1_fe_t elm0 = p1_zero(), elm1 = p1_zero(), elo = p1_zero();
            if (wl_mode == 1) {
                p1_fe_t sm0=p1_zero(), so=p1_zero();
                for (int s = 0; s < 15; s++) { sm0=p1_add(sm0,p1_mul(eq_oh_s[s+1],tp_c[s])); so=p1_add(so,p1_mul(eq_oh_s[s],tp_c[s])); }
                p1_fe_t kG = p1_mul(kap_c, G_all); elm0 = p1_mul(kG, sm0); elo = p1_mul(kG, so);
            } else {
                p1_fe_t vg[256]; for (uint32_t g = 0; g < M_N_GRPS; g++) vg[g] = p1_mul(eq_oh_g[g], eq_grp_c[g]);
                p1_fe_t sm0=p1_zero(), sm1=p1_zero(), so=p1_zero();
                for (int s = 0; s < 15; s++) {
                    p1_fe_t gm = p1_zero();
                    for (uint32_t g = 0; g < M_N_GRPS; g++) if (pub_mask[s][g]) gm = p1_add(gm, vg[g]);
                    p1_fe_t tm_m = p1_mul(eq_oh_s[s+1], tp_c[s]), tm_o = p1_mul(eq_oh_s[s], tp_c[s]);
                    sm0 = p1_add(sm0, p1_mul(tm_m, gm));
                    if (wl_mode == 2) so = p1_add(so, p1_mul(tm_o, gm));
                    else { sm1 = p1_add(sm1, p1_mul(tm_m, p1_add(G_all, gm))); so = p1_add(so, tm_o); }
                }
                elm0 = p1_mul(kap_c, sm0);
                if (wl_mode == 2) elo = p1_mul(kap_c, so);
                else { elm1 = p1_mul(kap_c, sm1); elo = p1_mul(p1_mul(kap_c, G_all), so); }
                for (uint32_t g = 0; g < M_N_GRPS; g++) eq_grp_c[g] = p1_sq(eq_grp_c[g]);
            }
            if (wl_mode == 1 || wl_mode == 2) {
                p1_fe_t bc = p1_mul(cf, p1_mul(B1, C1));
                E_eval[0] = p1_add(E_eval[0], p1_mul(bc, p1_mul(eq_s[0], elm0)));
                E_eval[2] = p1_add(E_eval[2], p1_mul(bc, p1_mul(eq_s[3], elo)));
            } else {
                p1_fe_t C5 = p1_one();
                for (int j = 0; j < 5; j++) C5 = p1_mul(C5, p1_add(p1_one(), p1_add(zc_c[j], z_open[3 + j])));
                p1_fe_t zc5_0 = p1_add(p1_one(), zc_c[5]);
                p1_fe_t c_lo = p1_mul(C5, p1_mul(zc5_0, p1_add(p1_one(), z_open[8])));
                p1_fe_t c_hi = p1_mul(C5, p1_mul(zc5_0, z_open[8]));
                p1_fe_t cfB  = p1_mul(cf, B1);
                E_eval[0] = p1_add(E_eval[0], p1_mul(cfB, p1_mul(eq_s[0], p1_add(p1_mul(elm0, c_lo), p1_mul(elm1, c_hi)))));
                E_eval[2] = p1_add(E_eval[2], p1_mul(cfB, p1_mul(eq_s[3], p1_mul(elo, c_lo))));
            }
            kap_c = p1_sq(kap_c); for (int s = 0; s < 15; s++) tp_c[s] = p1_sq(tp_c[s]);
        }
        for (int s = 0; s < 12; s++) {
            c_b1_z[s]=p1_sq(c_b1_z[s]); c_b1sq_z[s]=p1_sq(c_b1sq_z[s]); c_b1sr_z[s]=p1_sq(c_b1sr_z[s]); c_m1_z[s]=p1_sq(c_m1_z[s]);
            c_b1_r[s]=p1_sq(c_b1_r[s]); c_b1sr_r[s]=p1_sq(c_b1sr_r[s]); c_msr_r[s]=p1_sq(c_msr_r[s]);
        }
        for (int b = 0; b < 8; b++) { b1[b]=p1_sq(b1[b]); b1sq[b]=p1_sq(b1sq[b]); b1sr[b]=p1_sq(b1sr[b]); b2[b]=p1_sq(b2[b]); b2sr[b]=p1_sq(b2sr[b]); }
        for (int j = 0; j < 6; j++) zc_c[j] = p1_sq(zc_c[j]);
        for (int j = 0; j < P1_LOG_HH; j++) { zhz_c[j]=p1_sq(zhz_c[j]); zhr_c[j]=p1_sq(zhr_c[j]); }
    }
    p1_fe_t wsc_rhs = p1_zero();
    for (int m = 0; m < N_POLYS; m++) wsc_rhs = p1_add(wsc_rhs, p1_mul(t_claim[m], E_eval[m]));
    if (!p1_eq(wsc_claim, wsc_rhs)) { *err_code = 5; return 0; }
    qrom_fs_absorb(&fs, t_claim, sizeof(t_claim));
    double tv2 = now_sec();

    /* Stage 5: Recoverable FSC + Quotient-Basis Tail Check + PoW + 768B Leaf0 & 8-Way FRI Multiproofs! */
    p1_fe_t lam_f = p1_fs_squeeze(&fs, 400), lam2_f = p1_sq(lam_f);
    p1_fe_t fsc_claim = p1_add(t_claim[0], p1_add(p1_mul(lam_f, t_claim[1]), p1_mul(lam2_f, t_claim[2])));
    p1_fe_t z_fri[LOG_K]; int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        if (i < RS32_R_STOP && fri_r < RS32_N_FRI_TREES && i == g_fri_commit_round[fri_r]) {
            qrom_fs_absorb(&fs, fri_roots[fri_r], 32); fri_r++;
        }
        p1_fe_t s0v = fsc_s0[i], s2v = fsc_s2[i], s1v = p1_add(fsc_claim, s0v);
        p1_fe_t msg[3] = { s0v, s1v, s2v }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_fri[i] = p1_fs_squeeze(&fs, 500u + (uint32_t)i); p1_fe_t z = z_fri[i];
        fsc_claim = p1_add(s0v, p1_add(p1_mul(z, p1_add(fsc_claim, s2v)), p1_mul(p1_sq(z), s2v)));
        if (i + 1 == RS32_R_STOP) qrom_fs_absorb(&fs, a_final, sizeof(a_final));
    }
    /* Check terminal FSC claim directly against a_final[RS32_K_FINAL]! */
    p1_fe_t eq_col_eval = p1_one();
    for (int i = 0; i < LOG_K; i++) eq_col_eval = p1_mul(eq_col_eval, p1_add(p1_one(), p1_add(z_open[LOG_INTERLEAVE + i], z_fri[i])));
    p1_fe_t eq_tail[RS32_K_FINAL]; p1_build_eq_lsb(z_fri + RS32_R_STOP, LOG_K - RS32_R_STOP, eq_tail);
    p1_fe_t c_star = p1_zero();
    for (uint32_t k = 0; k < RS32_K_FINAL; k++) c_star = p1_add(c_star, p1_mul(a_final[k], eq_tail[k]));
    if (!p1_eq(fsc_claim, p1_mul(c_star, eq_col_eval))) { *err_code = 8; return 0; }

    /* Evaluate a_final on the quotient domain (RS32_N_FINAL points) */
    p1_fe_t F_final[RS32_N_FINAL];
    rs32_eval_final_poly(a_final, F_final);

    if (pow_bits > 0) {
        uint8_t blk[64] __attribute__((aligned(64))); memset(blk, 0, 64);
        memcpy(blk, fs.st, 32); memcpy(blk + 32, &pow_nonce, 8); blk[40] = 0x80;
        uint8_t dig[32]; qrom_hash_64_to_dig(blk, dig); uint64_t h0; memcpy(&h0, dig, 8);
        if ((h0 & ((1ULL << pow_bits) - 1ULL)) != 0) { *err_code = 9; return 0; }
        qrom_fs_absorb(&fs, &pow_nonce, sizeof(uint64_t));
    }

    /* Full 32-bit query sampling (never truncates RS17/RS19/RS21!) */
    uint32_t raw_q[MAX_QUERIES], u0[MAX_QUERIES];
    for (int qi = 0; qi < n_queries; qi++) raw_q[qi] = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)qi) & (N_LEAVES0 - 1u);
    uint32_t nu0 = m_dedup_sort(raw_q, n_queries, u0);

    p1_fe_t eq_row[8]; p1_build_eq_lsb(z_open, 3, eq_row);
    p1_fe_t lw[3] = { p1_one(), lam_f, lam2_f };
    uint8_t l0_digs[MAX_QUERIES][32];
    p1_fe_t cur_vals[MAX_QUERIES];
    for (uint32_t i = 0; i < nu0; i++) {
        uint8_t leaf0[768];
        if (!mr_get(&r, leaf0, 768u)) { *err_code = 107; return 0; }
        rs32_hash_leaf0_scalar(leaf0, l0_digs[i]);
        p1_fe_t f0_pt[2] = { p1_zero(), p1_zero() };
        for (int p = 0; p < N_POLYS; p++) {
            for (int s = 0; s < 2; s++) {
                const uint8_t *blk = leaf0 + ((size_t)p * 2u + (size_t)s) * 128u;
                p1_fe_t pv = p1_zero();
                for (int l = 0; l < 8; l++) {
                    uint8_t wb[16];
                    memcpy(wb + 0,  blk +  0 + 4*l, 4); memcpy(wb + 4,  blk + 32 + 4*l, 4);
                    memcpy(wb + 8,  blk + 64 + 4*l, 4); memcpy(wb + 12, blk + 96 + 4*l, 4);
                    pv = p1_add(pv, p1_mul_base(eq_row[l], rs32_blimb_word_to_e(wb)));
                }
                f0_pt[s] = p1_add(f0_pt[s], p1_mul(lw[p], pv));
            }
        }
        cur_vals[i] = rs32_fri_fold_pair(f0_pt[0], f0_pt[1], 0, u0[i], z_fri[0]);
    }
    /* Verify tree0 canonical multiproof */
    {
        uint32_t cur_i[MAX_QUERIES], nxt_i[MAX_QUERIES], nc = nu0;
        uint8_t  cur_d[MAX_QUERIES][32], nxt_d[MAX_QUERIES][32];
        memcpy(cur_i, u0, (size_t)nc * sizeof(uint32_t));
        memcpy(cur_d, l0_digs, (size_t)nc * 32u);
        for (int d = 0; d < LOG_RS - 1; d++) {
            int nn = rs32_verify_parent_level(&r, cur_i, cur_d, nc, nxt_i, nxt_d);
            if (nn < 0) { *err_code = 108; return 0; }
            memcpy(cur_i, nxt_i, (size_t)nn * sizeof(uint32_t));
            memcpy(cur_d, nxt_d, (size_t)nn * 32u); nc = nn;
        }
        if (nc != 1 || memcmp(cur_d[0], commit_root, 32) != 0) { *err_code = 10; return 0; }
    }

    /* Verify grouped FRI trees (arity 8 / 4 / 2) with exact inherited-slot reconstruction! */
    uint32_t prev_pos[MAX_QUERIES]; uint32_t n_prev = nu0;
    memcpy(prev_pos, u0, (size_t)n_prev * sizeof(uint32_t));
    for (int fr = 0; fr < RS32_N_FRI_TREES; fr++) {
        int a = RS32_ARITY[fr];
        int log_a = (a == 8) ? 3 : (a == 4) ? 2 : 1;
        int f_rd0 = g_fri_commit_round[fr];
        uint32_t grp_raw[MAX_QUERIES], grp_u[MAX_QUERIES];
        for (uint32_t i = 0; i < n_prev; i++) grp_raw[i] = prev_pos[i] >> log_a;
        uint32_t ng = m_dedup_sort(grp_raw, (int)n_prev, grp_u);
        uint8_t f_digs[MAX_QUERIES][32];
        p1_fe_t nxt_vals[MAX_QUERIES];
        for (uint32_t gi = 0; gi < ng; gi++) {
            uint32_t g = grp_u[gi]; p1_fe_t leaf[8]; uint8_t known = 0;
            for (uint32_t i = 0; i < n_prev; i++) if ((prev_pos[i] >> log_a) == g) {
                int s = (int)(prev_pos[i] & (uint32_t)(a - 1));
                leaf[s] = cur_vals[i]; known |= (uint8_t)(1u << s);
            }
            for (int s = 0; s < a; s++) if (!((known >> s) & 1u)) {
                if (!mr_get(&r, &leaf[s], sizeof(p1_fe_t))) { *err_code = 109; return 0; }
            }
            rs32_hash_fri_leaf_scalar(leaf, a, f_digs[gi]);
            /* Fold this a-element group across log_a binary rounds */
            p1_fe_t tmp[8]; memcpy(tmp, leaf, (size_t)a * sizeof(p1_fe_t));
            int cur_a = a; uint32_t cur_g = g;
            for (int step = 0; step < log_a; step++) {
                int half = cur_a >> 1;
                for (int k = 0; k < half; k++)
                    tmp[k] = rs32_fri_fold_pair(tmp[2*k], tmp[2*k + 1], f_rd0 + step, (cur_g * (uint32_t)half) + (uint32_t)k, z_fri[f_rd0 + step]);
                cur_a = half;
            }
            nxt_vals[gi] = tmp[0];
        }
        /* Verify fri_trees[fr] multiproof */
        uint32_t cur_i[MAX_QUERIES], nxt_i[MAX_QUERIES], nc = ng;
        uint8_t  cur_d[MAX_QUERIES][32], nxt_d[MAX_QUERIES][32];
        memcpy(cur_i, grp_u, (size_t)nc * sizeof(uint32_t));
        memcpy(cur_d, f_digs, (size_t)nc * 32u);
        for (int d = 0; d < g_fri_tree_depth[fr]; d++) {
            int nn = rs32_verify_parent_level(&r, cur_i, cur_d, nc, nxt_i, nxt_d);
            if (nn < 0) { *err_code = 110; return 0; }
            memcpy(cur_i, nxt_i, (size_t)nn * sizeof(uint32_t));
            memcpy(cur_d, nxt_d, (size_t)nn * 32u); nc = nn;
        }
        if (nc != 1 || memcmp(cur_d[0], fri_roots[fr], 32) != 0) { *err_code = 11 + fr; return 0; }
        memcpy(prev_pos, grp_u, (size_t)ng * sizeof(uint32_t)); n_prev = ng;
        memcpy(cur_vals, nxt_vals, (size_t)ng * sizeof(p1_fe_t));
    }
    /* Final check: every surviving terminal trajectory must match F_final[idx]! */
    for (uint32_t i = 0; i < n_prev; i++)
        if (!p1_eq(cur_vals[i], F_final[prev_pos[i]])) { *err_code = 20; return 0; }
    if (r.pos != wire_len) { *err_code = 111; return 0; }
    double tv3 = now_sec();
    if (vp) { vp->dec_zc=(tv1-tv0)*1e3; vp->rs_frob=(tv2-tv1)*1e3; vp->fri_mp=(tv3-tv2)*1e3; vp->total=(tv3-tv0)*1e3; }
    *err_code = 0; return 1;
}

/* ==================== 10. DIRECT HIGH-COSET NOVEL-BASIS SELF-TEST & MAIN ==================== */
static int rs32_selftest_high_coset(ccd_pool_t *pool, rs32_mem_t *m) {
    /* Fill deterministic non-trivial polynomials, encode with BOTH mixed and uniform, check:
     *   1. Bit-exact root equality (mixed vs uniform)
     *   2. Direct O(D) novel-basis evaluation at high-coset point x_hi >= 65536 (exercises wide B32 twiddles!) */
    m_fill_workload(m->inputs, 0, 0xA7);
    p1_wit_ctx_t wc = { m->inputs, m->X_bytes, m->Y_bytes, { m->polys[0], m->polys[1], m->polys[2] } };
    pool_run(pool, p1_stage1_worker, &wc);
    uint8_t root_mix[32], root_uni[32];
    rs32_commit_tree0(pool, m, 0, 0, root_mix, NULL, NULL);
    /* Grab high-coset point x_hi = (3 * N_K) + 17 (last coset!) from ws after uniform run */
    rs32_commit_tree0(pool, m, 1, 0, root_uni, NULL, NULL);
    if (memcmp(root_mix, root_uni, 32) != 0) { fprintf(stderr, "FATAL mixed != uniform root!\n"); return 0; }
    /* Direct novel-basis evaluation at x_pt = 3*N_K + 17 (which is STILL in ws_lo0/lo1/hi0/hi1 from cid=3!) */
    uint32_t loc_pt = 17u, x_pt = (3u << LOG_K) | loc_pt;
    uint8_t got_b[16];
    const uint8_t *pl0=(const uint8_t *)&m->ws_lo0[0][loc_pt], *pl1=(const uint8_t *)&m->ws_lo1[0][loc_pt];
    const uint8_t *ph0=(const uint8_t *)&m->ws_hi0[0][loc_pt], *ph1=(const uint8_t *)&m->ws_hi1[0][loc_pt];
    memcpy(got_b+0, pl0, 4); memcpy(got_b+4, pl1, 4); memcpy(got_b+8, ph0, 4); memcpy(got_b+12, ph1, 4);
    gf128_t got_e = rs32_blimb_word_to_e(got_b);
    /* Compute T_i(x_pt) for i=0..LOG_K-1, then X_j(x_pt) = prod_{i:j_i=1} T_i(x_pt) */
    gf128_t Ti_x[LOG_K];
    for (int i = 0; i < LOG_K; i++) {
        gf128_t v = gf128_zero();
        for (int m_bit = i; m_bit < LOG_RS; m_bit++) if ((x_pt >> m_bit) & 1u) v = gf128_add(v, g_wb_e[i][m_bit]);
        Ti_x[i] = v;
    }
    gf128_t *Xj = (gf128_t *)p1_alloc64((size_t)N_K * sizeof(gf128_t));
    Xj[0] = gf128_one();
    for (int i = 0; i < LOG_K; i++) {
        uint32_t half = 1u << i; gf128_t ti = Ti_x[i];
        for (uint32_t j = 0; j < half; j++) Xj[j + half] = gf128_mul(Xj[j], ti);
    }
    gf128_t ref_e = gf128_zero();
    for (uint32_t j = 0; j < N_K; j++) {
        uint8_t cb[16];
        size_t j_idx = (size_t)(j >> RS32_SLAB_B) * RS32_SLAB_STRIDE + (size_t)(j & (RS32_SLAB_PTS - 1u));
        const uint8_t *sl0=(const uint8_t *)&m->src_lo0[0][j_idx], *sl1=(const uint8_t *)&m->src_lo1[0][j_idx];
        const uint8_t *sh0=(const uint8_t *)&m->src_hi0[0][j_idx], *sh1=(const uint8_t *)&m->src_hi1[0][j_idx];
        memcpy(cb+0, sl0, 4); memcpy(cb+4, sl1, 4); memcpy(cb+8, sh0, 4); memcpy(cb+12, sh1, 4);
        ref_e = gf128_add(ref_e, gf128_mul(rs32_blimb_word_to_e(cb), Xj[j]));
    }
    free(Xj);
    if (!gf128_eq(got_e, ref_e)) { fprintf(stderr, "FATAL direct high-coset eval mismatch at x=%u!\n", x_pt); return 0; }
    return 1;
}

static double rs32_rss_mb(void) { struct rusage ru; getrusage(RUSAGE_SELF, &ru); return (double)ru.ru_maxrss / 1024.0; }

int main(int argc, char **argv) {
    int wl_mode = 0, rs_mode = 3, use_uniform = 0, pow_bits = 0, n_iters = 5, n_queries = 156;
    int nt = (N_HASHES <= 8192) ? 8 : 16;
    const char *dump_proof_path = NULL, *verify_proof_path = NULL, *dump_diff_path = NULL;
    for (int i = 1; i < argc; i++) {
        if      (!strncmp(argv[i], "--wl=", 5))            wl_mode = atoi(argv[i] + 5);
        else if (!strncmp(argv[i], "--rs=", 5))            rs_mode = atoi(argv[i] + 5);
        else if (!strcmp(argv[i],  "--enc=uniform"))       use_uniform = 1;
        else if (!strcmp(argv[i],  "--enc=mixed"))         use_uniform = 0;
        else if (!strncmp(argv[i], "--pow=", 6))           pow_bits = atoi(argv[i] + 6);
        else if (!strncmp(argv[i], "--queries=", 10))      n_queries = atoi(argv[i] + 10);
        else if (!strncmp(argv[i], "--iters=", 8))         n_iters = atoi(argv[i] + 8);
        else if (!strncmp(argv[i], "--nt=", 5))            nt = atoi(argv[i] + 5);
        else if (!strncmp(argv[i], "--dump-proof=", 13))   dump_proof_path = argv[i] + 13;
        else if (!strncmp(argv[i], "--verify-proof=", 15)) verify_proof_path = argv[i] + 15;
        else if (!strncmp(argv[i], "--dump-diff=", 12))    dump_diff_path = argv[i] + 12;
    }
    init_algebra_tables(); if (!init_gf256_tower() || !rs32_init_all_tables()) { fprintf(stderr, "FATAL init\n"); return 1; }
    const mithril_protocol_profile_t prof_run = rs32_make_expected_profile(n_queries, pow_bits, wl_mode, rs_mode);

    /* Standalone proof verifier mode (used to cross-verify serialized fixtures & GPU proofs!) */
    if (verify_proof_path) {
        FILE *fp = fopen(verify_proof_path, "rb");
        if (!fp) { fprintf(stderr, "FATAL cannot open %s\n", verify_proof_path); return 1; }
        fseek(fp, 0, SEEK_END); long fsz = ftell(fp); fseek(fp, 0, SEEK_SET);
        if (fsz <= 0) { fclose(fp); fprintf(stderr, "FATAL empty proof %s\n", verify_proof_path); return 1; }
        uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
        if (!buf || fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) { fclose(fp); free(buf); fprintf(stderr, "FATAL read %s\n", verify_proof_path); return 1; }
        fclose(fp);
        int err = 0; rs32_vprof_t vp; memset(&vp, 0, sizeof(vp));
        int ok = rs32_verify_lossless(buf, (size_t)fsz, &prof_run, &err, &vp);
        free(buf);
        printf("[VERIFY-FILE] %s (%ld B) -> %s (err=%d) | 1-Core=%.3f ms [Dec+ZC=%.3f | RS+Frob=%.3f | FRI+MP=%.3f]\n",
               verify_proof_path, fsz, ok ? "PASS" : "FAIL", err, vp.total, vp.dec_zc, vp.rs_frob, vp.fri_mp);
        return ok ? 0 : 1;
    }

    static const char *wl_names[4] = { "Indep-Perms", "Fixed-16Step-Chains", "VarLen-Chains(Masked)", "Binary-Merkle-Paths" };
    const char *rs_name = (rs_mode==4) ? "7-Round(224B)" : (rs_mode==3) ? "Radix448(416B)" : "Legacy(4096B)";
    const char *enc_name = use_uniform ? "Uniform-GF32" : "Mixed-GF16/32";

    ccd_pool_t pool; pool_init_pinned(&pool, 0, nt);
    rs32_mem_t *m = (rs32_mem_t *)p1_alloc64(sizeof(rs32_mem_t)); rs32_mem_init(m);

    if (!rs32_selftest_high_coset(&pool, m)) return 1;

    rs32_proof_t *pf = (rs32_proof_t *)p1_alloc64(sizeof(rs32_proof_t));
    size_t wcap = 2u * 1024u * 1024u;
    uint8_t *wbuf = (uint8_t *)malloc(wcap);
    rs32_wire_ledger_t led; rs32_prof_t pr; rs32_vprof_t vp; int err = 0;

    m_fill_workload(m->inputs, wl_mode, 0x42);
    size_t wlen = rs32_prove(&pool, m, wl_mode, rs_mode, use_uniform, n_queries, pow_bits, pf, wbuf, wcap, &led, &pr);
    if (!wlen || !rs32_verify_lossless(wbuf, wlen, &prof_run, &err, &vp)) { fprintf(stderr, "FATAL honest verify err=%d wlen=%zu\n", err, wlen); return 1; }

    if (dump_proof_path) {
        FILE *fp = fopen(dump_proof_path, "wb");
        if (!fp || fwrite(wbuf, 1, wlen, fp) != wlen) { fprintf(stderr, "FATAL write %s\n", dump_proof_path); return 1; }
        fclose(fp);
        printf("[DUMP-PROOF] Wrote %zu B -> %s\n", wlen, dump_proof_path);
    }
    if (dump_diff_path) {
        FILE *fp = fopen(dump_diff_path, "wb");
        if (!fp) { fprintf(stderr, "FATAL write %s\n", dump_diff_path); return 1; }
        uint32_t meta[8] = { 0x4D544431u, (uint32_t)N_HASHES, (uint32_t)LOG_RS, (uint32_t)wl_mode,
                             (uint32_t)rs_mode, (uint32_t)n_queries, (uint32_t)pow_bits, (uint32_t)wlen };
        fwrite(meta, sizeof(uint32_t), 8, fp);
        fwrite(&pf->hdr, sizeof(rs32_proto_hdr_t), 1, fp);
        fwrite(pf->commit_root, 1, 32, fp);
        fwrite(pf->fri_roots, 32, RS32_N_FRI_TREES, fp);
        fwrite(pf->zc_q0, sizeof(p1_fe_t), LOG_ZC, fp);
        fwrite(pf->zc_qinf, sizeof(p1_fe_t), LOG_ZC, fp);
        fwrite(pf->U_claim, sizeof(p1_fe_t), N_ROUNDS, fp);
        fwrite(pf->t_claim, sizeof(p1_fe_t), N_POLYS, fp);
        fwrite(pf->a_final, sizeof(p1_fe_t), RS32_K_FINAL, fp);
        fwrite(m->inputs, 64, N_HASHES, fp);
        fwrite(wbuf, 1, wlen, fp);
        fclose(fp);
        printf("[DUMP-DIFF] Wrote differential vector (N=%u, wire=%zu B) -> %s\n", N_HASHES, wlen, dump_diff_path);
    }

    /* Adversarial tamper suite (5 core + 2 profile-downgrade + 1 cross-permutation link tamper!) */
    int n_tamper = (wl_mode == 0) ? 7 : 8, rej = 0;
    uint8_t *tbuf = (uint8_t *)malloc(wcap);
    size_t offs[5] = {
        sizeof(rs32_proto_hdr_t) + 8,                        /* #1: ZC q0 */
        sizeof(rs32_proto_hdr_t) + 8 + sizeof(pf->zc_q0)*2,  /* #2: U_claim */
        led.b_fixed + 1,                                     /* #3: commit_root */
        led.b_fixed + led.b_roots + 16,                      /* #4: a_final coeff */
        wlen - 17                                            /* #5: FRI Merkle node */
    };
    for (int tc = 0; tc < 5; tc++) {
        memcpy(tbuf, wbuf, wlen); tbuf[offs[tc]] ^= 0x01;
        int te = 0; if (!rs32_verify_lossless(tbuf, wlen, &prof_run, &te, NULL)) rej++;
    }
    /* #6 & #7: Profile-downgrade rejections (require higher PoW or reject 1-query proof!) */
    {
        mithril_protocol_profile_t prof_hi_pow = rs32_make_expected_profile(n_queries, pow_bits + 1, wl_mode, rs_mode);
        int te = 0; if (!rs32_verify_lossless(wbuf, wlen, &prof_hi_pow, &te, NULL) && te == MITHRIL_ERR_SECURITY_DOWNGRADE) rej++;
        rs32_wire_ledger_t tl_q;
        size_t tw_q = rs32_prove(&pool, m, wl_mode, rs_mode, use_uniform, 1, pow_bits, pf, tbuf, wcap, &tl_q, NULL);
        te = 0; if (tw_q && !rs32_verify_lossless(tbuf, tw_q, &prof_run, &te, NULL) && te == MITHRIL_ERR_SECURITY_DOWNGRADE) rej++;
    }
    if (wl_mode != 0) {
        m_fill_workload(m->inputs, wl_mode, 0x42);
        uint32_t bad_h = (1u << (P1_LOG_HH - 4 + 7)) | (0u << 7) | 3u;
        m->inputs[(size_t)bad_h * 64u + 2u] ^= 0x80;
        rs32_wire_ledger_t tl; size_t tw = rs32_prove(&pool, m, wl_mode, rs_mode, use_uniform, n_queries, pow_bits, pf, tbuf, wcap, &tl, NULL);
        int te = 0; if (!tw || !rs32_verify_lossless(tbuf, tw, &prof_run, &te, NULL)) rej++;
    }
    free(tbuf);
    if (rej != n_tamper) { fprintf(stderr, "FATAL tamper rej=%d/%d\n", rej, n_tamper); return 1; }

    /* Timed benchmark runs */
    m_fill_workload(m->inputs, wl_mode, 0x42);
    double pt_tot[64], vt_tot[64]; rs32_prof_t pr_arr[64]; rs32_vprof_t vp_arr[64];
    int ni = (n_iters > 64) ? 64 : n_iters;
    for (int it = 0; it < ni; it++) {
        wlen = rs32_prove(&pool, m, wl_mode, rs_mode, use_uniform, n_queries, pow_bits, pf, wbuf, wcap, &led, &pr_arr[it]);
        if (!wlen || !rs32_verify_lossless(wbuf, wlen, &prof_run, &err, &vp_arr[it])) { fprintf(stderr, "FATAL verify it=%d err=%d\n", it, err); return 1; }
        pt_tot[it] = pr_arr[it].total; vt_tot[it] = vp_arr[it].total;
    }
    double pt_s[64], vt_s[64]; memcpy(pt_s, pt_tot, (size_t)ni*sizeof(double)); memcpy(vt_s, vt_tot, (size_t)ni*sizeof(double));
    qsort(pt_s, (size_t)ni, sizeof(double), cmp_dbl); qsort(vt_s, (size_t)ni, sizeof(double), cmp_dbl);
    int mid = ni / 2, p95 = (ni * 95) / 100, p99 = (ni * 99) / 100; if (p95 >= ni) p95 = ni - 1; if (p99 >= ni) p99 = ni - 1;
    int bi = 0; for (int it = 0; it < ni; it++) if (pt_tot[it] == pt_s[mid]) { bi = it; break; }
    int bv = 0; for (int it = 0; it < ni; it++) if (vt_tot[it] == vt_s[mid]) { bv = it; break; }

#if P1_LOG_HASHES == 18
    printf("  S1 includes witness generation and packing; S2 starts with packed coefficients.\n");
#endif
    printf("[RS%d Narrow-768B | N=%6u | %-21s | %-14s | %-13s | pow=%2d | %2dT]\n",
           LOG_RS, N_HASHES, wl_names[wl_mode], rs_name, enc_name, pow_bits, nt);
    printf("  Verify: PASS (err=0) | RootEq(Mix==Uni)+HighCoset: PASS | Tamper: %d/%d\n", rej, n_tamper);
    printf("  Exact Lossless Wire = %zu B (%.2f KiB) | Ledger: Fixed=%zu Roots=%zu Final=%zu Leaf0=%zu(%u) LaterFRI=%zu Merkle=%zu(%u nodes)\n",
           led.b_total, (double)led.b_total / 1024.0, led.b_fixed, led.b_roots, led.b_final,
           led.b_leaf0, led.uniq_l0, led.b_later_fri, led.b_merkle, led.merkle_nodes_total);
    printf("  Prover: p50=%7.2f ms (p95=%7.2f ms, p99=%7.2f ms) | Useful Proven Perms/s = %7.1fK/s | Live=%.1f MB | PeakRSS=%.1f MB\n",
           pt_s[mid], pt_s[p95], pt_s[p99], (double)N_HASHES / (pt_s[mid] * 1e-3) / 1e3,
           (double)rs32_live_mem_bytes() / (1024.0 * 1024.0), rs32_rss_mb());
    printf("  Stages: S1=%.2f | S2=%.2f [pack=%.2f enc+hash=%.2f] | S3A=%.2f | S4=%.2f | S5=%.2f [F0=%.2f fri=%.2f replay=%.2f] | Ser=%.2f ms\n",
           pr_arr[bi].s1, pr_arr[bi].s2, pr_arr[bi].s2_pack, pr_arr[bi].s2_enc,
           pr_arr[bi].s3a, pr_arr[bi].s4, pr_arr[bi].s5, pr_arr[bi].s5_f0, pr_arr[bi].s5_fri, pr_arr[bi].s5_replay, pr_arr[bi].ser);
    printf("  1-Core Verify+Decode: p50=%.3f ms (p95=%.3f ms) [Dec+ZC=%.3f | RS+Frob=%.3f | FRI+MP=%.3f ms]\n",
           vt_s[mid], vt_s[p95], vp_arr[bv].dec_zc, vp_arr[bv].rs_frob, vp_arr[bv].fri_mp);
    return 0;
}
