/* ============================================================================
 * MITHRIL FINAL INTEGRATED CPU PROVER, LOSSLESS CODEC & VERIFIER
 *   Combines all verified winning mathematical & systems optimizations:
 *     1. Two-Channel Raw-x Projected-Residual Zerocheck (U=x, V=y^2+theta*s(y),
 *        W=y+theta*s(x); 64-lane GFNI R0-R2, delta-only R3-R5, Choice III fused
 *        W_l in R6, implicit K_carry in high axes, 320 B U-only 1-factor terminal)
 *     2. Single-Pass 256-bit AVX2/AVX-512 O1 Projection + Fast VPSHUFB-Seek
 *        4-Way AVX-512 p_k Bridge + 7-Round Frobenius Ring-Switch (224 B total!)
 *        + 8T/16T-Parallel 128-Step Frobenius LUT + Two-Selector AVX-512 O2
 *     3. Common-Mask Geometric Connectivity (Low-Lane Rank = 1, +0 B wiring!):
 *          wl=0: Independent Grøstl-P512 Permutations
 *          wl=1: Fixed-Length 16-Step Connected Hash Chains
 *          wl=2: Variable-Length Connected Hash Chains (public active-link mask)
 *          wl=3: Generic 256-bit Binary Merkle Authentication Paths (L/R routing)
 *     4. UltraFold-Bailey 2-CCD Global Commitment (j = 2u + w) + O(1) Local
 *        Bailey leaf0 Query Opening (with bit-exact tree0[1] root assertion!)
 *     5. Real Lossless Proof Serializer & Integrated Verifier-Decoder (unique
 *        leaf0, inherited 3/4 FRI siblings, deduplicated Merkle multiproofs,
 *        recoverable WSC/FSC sumcheck, 32-coeff terminal F_final NTT)
 *
 *   Compile across scales:
 *     -DP1_LOG_HASHES=13 (8K) | 14 (16K) | 16 (64K) | 18 (262K)
 *     -DRS_MODE=4 (7-Round 224 B, default) | 3 (Radix 4,4,8 416 B) | 0 (Legacy)
 *   Security: Cat1-256F (GF(2^256), rate 1/4, 156q, BLAKE3 Merkle, pow=0 or 20).
 *   Zero consensus logic; `binius_gpu/` untouched. Strictly unprivileged offline.
 * ============================================================================ */
#define _GNU_SOURCE
#ifndef P1_LOG_HASHES
#define P1_LOG_HASHES 13
#endif
#ifndef RS_MODE
#define RS_MODE 4 /* 4 = 7-Round (224 B), 3 = Radix (4,4,8) (416 B), 0 = Legacy (4096 B) */
#endif
#define P1_CAT1_256  1
#define P1_GF8_R1    1
#define P1_GF8_R2    1
#define P1_AVX512_S5 1

#define main p1_orig_main
#include "../engine/grostl_p1_engine.c"
#undef main
#include "mithril_protocol_profile.h"

#define M_N_FINAL     (N_RS >> 9)    /* 128 */
#define M_K_FINAL     (N_K >> 9)     /* 32  */
#define M_FINAL_BITS  (LOG_K - 9)    /* 5   */
#define UF_HALF_K     (N_K >> 1)     /* 8192 */
#define UF_HALF_L0    (N_LEAVES0 >> 1) /* 16384 */

static void m_compute_public_stmt_hash(int wl_mode, uint8_t out32[32]) {
    uint8_t msg[32]; memset(msg, 0, sizeof(msg));
    memcpy(msg, "MITHRIL-STMT-V2", 15);
    uint32_t w = (uint32_t)wl_mode, n = (uint32_t)N_HASHES;
    memcpy(msg + 16, &w, 4); memcpy(msg + 20, &n, 4);
    b3_hash_std(msg, sizeof(msg), out32, 32);
}

static mithril_canonical_hdr_t m_make_canonical_hdr(int n_queries, int pow_bits, int wl_mode, int rs_mode) {
    mithril_canonical_hdr_t h; memset(&h, 0, sizeof(h));
    h.wire_version      = MITHRIL_WIRE_WIDE_V2;
    h.field_bits        = 256u;
    h.base_field_bits   = 128u;
    h.commit_field_bits = 16u;
#ifdef P1_MERKLE_GROSTL
    h.hash_id           = MITHRIL_HASH_GROSTL_P512;
#else
    h.hash_id           = MITHRIL_HASH_BLAKE3_STD;
#endif
    h.digest_bytes      = 32u;
    h.n_hashes          = (uint32_t)N_HASHES;
    h.log_interleave    = (uint32_t)LOG_INTERLEAVE;
    h.log_k             = (uint32_t)LOG_K;
    h.log_rs            = (uint32_t)LOG_RS;
    h.leaf_bytes        = (uint32_t)(256u * P1_N_CHUNKS);
    h.n_fri_trees       = (uint32_t)FRI_COMMIT_ROUNDS;
    for (uint32_t i = 0; i < 4u; i++) h.fri_arities[i] = (i < (uint32_t)FRI_COMMIT_ROUNDS) ? 4u : 1u;
    h.k_final           = (uint32_t)M_K_FINAL;
    h.n_queries         = (uint32_t)n_queries;
    h.pow_bits          = (uint32_t)pow_bits;
    h.wl_mode           = (uint32_t)wl_mode;
    h.rs_mode           = (uint32_t)rs_mode;
    m_compute_public_stmt_hash(wl_mode, h.public_stmt_hash);
    return h;
}

static mithril_protocol_profile_t m_make_expected_profile(int min_queries, int min_pow, int wl_mode, int rs_mode) {
    mithril_canonical_hdr_t h = m_make_canonical_hdr(min_queries, min_pow, wl_mode, rs_mode);
    mithril_protocol_profile_t p; memset(&p, 0, sizeof(p));
    p.expected_wire_version      = h.wire_version;
    p.expected_field_bits        = h.field_bits;
    p.expected_base_field_bits   = h.base_field_bits;
    p.expected_commit_field_bits = h.commit_field_bits;
    p.expected_hash_id           = h.hash_id;
    p.expected_digest_bytes      = h.digest_bytes;
    p.expected_n_hashes          = h.n_hashes;
    p.expected_log_interleave    = h.log_interleave;
    p.expected_log_k             = h.log_k;
    p.expected_log_rs            = h.log_rs;
    p.expected_leaf_bytes        = h.leaf_bytes;
    p.expected_n_fri_trees       = h.n_fri_trees;
    for (uint32_t i = 0; i < 4u; i++) p.expected_fri_arities[i] = h.fri_arities[i];
    p.expected_k_final           = h.k_final;
    p.min_n_queries              = (uint32_t)min_queries;
    p.max_n_queries              = (uint32_t)MAX_QUERIES;
    p.min_pow_bits               = (uint32_t)min_pow;
    p.expected_wl_mode           = (uint32_t)wl_mode;
    p.expected_rs_mode           = (uint32_t)rs_mode;
    memcpy(p.expected_public_stmt_hash, h.public_stmt_hash, 32);
    return p;
}

/* ==================== 1. TWO-CHANNEL RAW-X & FROBENIUS TRACE-DUAL TABLES ==================== */
static gf128_t g_m_theta;
static uint8_t g_m_sq_u8[256], g_m_sr_u8[256];
static uint64_t g_m_mat_sq, g_m_mat_sr;
static gf128_t g_m_map_x[256], g_m_map_V[256];
static gf128_t g_m_b1_sq[8], g_m_b1_sr[8], g_m_b2_sr[8], g_m_a5_sr;
static gf128_t g_m_beta_dual[128], g_m_blo_m127[128];
static p1_fe_t g_m_bhi_m127[128];
static p1_frob_lut_t g_m_frob_seek8[8], g_m_frob_seek16[16], g_m_frob_sq1;

static inline p1_fe_t m_sigma_pow(p1_fe_t x, int p) {
    int s = ((p % 256) + 256) % 256;
    for (int i = 0; i < s; i++) x = p1_sq(x);
    return x;
}

static inline int m_gf128_trace(gf128_t x) {
    gf128_t s = x, c = x;
    for (int i = 1; i < 128; i++) { c = gf128_sq(c); s = gf128_add(s, c); }
    return (int)(s.w[0] & 1u);
}

static uint64_t m_build_gfni_affine(const uint8_t img[8]) {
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

static int m_init_all_tables(void) {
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
    /* Verify GFNI VGF2P8AFFINEQB matrices against scalar GF(2^8) tables */
    const __m512i msq = _mm512_set1_epi64((long long)g_m_mat_sq);
    const __m512i msr = _mm512_set1_epi64((long long)g_m_mat_sr);
    for (int blk = 0; blk < 256; blk += 64) {
        uint8_t in[64], oq[64], os[64];
        for (int i = 0; i < 64; i++) in[i] = (uint8_t)(blk + i);
        __m512i v = _mm512_loadu_si512(in);
        _mm512_storeu_si512(oq, _mm512_gf2p8affine_epi64_epi8(v, msq, 0));
        _mm512_storeu_si512(os, _mm512_gf2p8affine_epi64_epi8(v, msr, 0));
        for (int i = 0; i < 64; i++) if (oq[i] != g_m_sq_u8[blk+i] || os[i] != g_m_sr_u8[blk+i]) return 0;
    }
    for (int b = 0; b < 256; b++) {
        gf128_t xb = iota8_gf128((uint8_t)b), x2 = iota8_gf128(g_m_sq_u8[b]), xs = iota8_gf128(g_m_sr_u8[b]);
        g_m_map_x[b] = xb;
        g_m_map_V[b] = gf128_add(x2, gf128_mul(g_m_theta, xs));
    }
    for (int b = 0; b < 8; b++) {
        g_m_b1_sq[b] = iota8_gf128(g_m_sq_u8[1u << b]);
        g_m_b1_sr[b] = iota8_gf128(g_m_sr_u8[1u << b]);
        gf128_t om = g_omega_tilde[b];
        for (int k = 0; k < 7; k++) om = gf128_sq(om);
        g_m_b2_sr[b] = om;
    }
    g_m_a5_sr = iota8_gf128(g_m_sr_u8[0xA5]);

    /* 128x128 Trace-dual basis */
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
    for (int j = 0; j < 128; j++) for (int k = 0; k < 128; k++)
        if (m_gf128_trace(gf128_mul(g_m_beta_dual[j], g_beta[k])) != (j == k)) return 0;
    for (int w = 0; w < 128; w++) {
        p1_fe_t bl = p1_zero(), bh = p1_zero();
        bl.lo.w[w >> 5] = 1u << (w & 31); bh.hi.w[w >> 5] = 1u << (w & 31);
        g_m_blo_m127[w] = gf128_sq(bl.lo);
        g_m_bhi_m127[w] = m_sigma_pow(bh, 129);
    }
    for (int tid = 0; tid < 8;  tid++) m_build_single_frob_lut(129 + 16 * tid, &g_m_frob_seek8[tid]);
    for (int tid = 0; tid < 16; tid++) m_build_single_frob_lut(129 +  8 * tid, &g_m_frob_seek16[tid]);
    m_build_single_frob_lut(1, &g_m_frob_sq1);
    return 1;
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

static void m_build_vpshufb_map_lut(
    const gf128_t *ef, int K, const gf128_t map[256],
    __m512i lut_lo[32][4], __m512i lut_hi[32][4]
) {
    for (int k = 0; k < K; k++) {
        gf128_t bvals[8];
        for (int bit = 0; bit < 8; bit++) bvals[bit] = gf128_mul(ef[k], map[1u << bit]);
        build_vpshufb_byte_row(bvals, lut_lo[k], lut_hi[k]);
    }
}

/* ==================== 2. STAGE 2 ULTRAFOLD-BAILEY 2-CCD ARENA & WORKERS ==================== */
typedef struct {
    __m512i *M_lo[2][P1_N_CHUNKS], *M_hi[2][P1_N_CHUNKS];
    __m512i *H_lo[2][P1_N_CHUNKS], *H_hi[2][P1_N_CHUNKS];
    __m512i *H_rx_lo[2][P1_N_CHUNKS], *H_rx_hi[2][P1_N_CHUNKS];
    size_t   bytes_alloc;
} m_bailey_t;

static void m_bailey_init(m_bailey_t *b) {
    b->bytes_alloc = 0;
    for (int w = 0; w < 2; w++) {
        for (int c = 0; c < P1_N_CHUNKS; c++) {
            size_t sM = (size_t)UF_HALF_K * sizeof(__m512i);
            size_t sH = (size_t)(N_RS >> 1) * sizeof(__m512i);
            size_t sR = (size_t)UF_HALF_L0 * sizeof(__m512i);
            b->M_lo[w][c] = (__m512i *)p1_alloc64(sM); b->M_hi[w][c] = (__m512i *)p1_alloc64(sM);
            b->H_lo[w][c] = (__m512i *)p1_alloc64(sH); b->H_hi[w][c] = (__m512i *)p1_alloc64(sH);
            b->H_rx_lo[w][c] = NULL; b->H_rx_hi[w][c] = NULL;
            b->bytes_alloc += 2u * (sM + sH);
        }
    }
}

typedef struct { const uint8_t *polys[N_POLYS]; m_bailey_t *b; } m_bsplit_ctx_t;
static void m_bailey_split_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr; (void)nt;
    m_bsplit_ctx_t *ctx = (m_bsplit_ctx_t *)vctx;
    int w = tid >> 3, lt = tid & 7;
    uint32_t u0 = (uint32_t)lt * (UF_HALF_K >> 3), u1 = u0 + (UF_HALF_K >> 3);
    const __m512i idx_lo = _mm512_setr_epi64(0x0E0C0A0806040200ULL,0x1E1C1A1816141210ULL,0x2E2C2A2826242220ULL,0x3E3C3A3836343230ULL,
                                             0x4E4C4A4846444240ULL,0x5E5C5A5856545250ULL,0x6E6C6A6866646260ULL,0x7E7C7A7876747270ULL);
    const __m512i idx_hi = _mm512_setr_epi64(0x0F0D0B0907050301ULL,0x1F1D1B1917151311ULL,0x2F2D2B2927252321ULL,0x3F3D3B3937353331ULL,
                                             0x4F4D4B4947454341ULL,0x5F5D5B5957555351ULL,0x6F6D6B6967656361ULL,0x7F7D7B7977757371ULL);
    const int cpm = P1_N_CHUNKS / N_POLYS;
    for (int m = 0; m < N_POLYS; m++) {
        const uint8_t *src = ctx->polys[m];
        for (int sub = 0; sub < cpm; sub++) {
            __m512i *dlo = ctx->b->M_lo[w][m * cpm + sub], *dhi = ctx->b->M_hi[w][m * cpm + sub];
            for (uint32_t u = u0; u < u1; u++) {
                uint32_t j = (u << 1) | (uint32_t)w;
                size_t off = (((size_t)j << LOG_INTERLEAVE) + (size_t)sub * 8u) * 16u;
                __m512i a = _mm512_loadu_si512(src + off), b = _mm512_loadu_si512(src + off + 64);
                dlo[u] = _mm512_permutex2var_epi8(a, idx_lo, b);
                dhi[u] = _mm512_permutex2var_epi8(a, idx_hi, b);
            }
        }
    }
}

static void m_eval_bailey_top_coset(
    const __m512i *mw_lo, const __m512i *mw_hi, uint32_t cid,
    __m512i *hlo, __m512i *hhi, __m512i *tlo, __m512i *thi
) {
    const uint32_t x_base = cid << 12;
    const uint16_t c13 = g_what_flat[13][x_base >> 14] ^ (uint16_t)((cid >> 1) & 1u);
    const uint16_t c12 = g_what_flat[12][x_base >> 13] ^ (uint16_t)(cid & 1u);
    const uint16_t c12_13 = gf16_mul_s(c12, c13);
    const gfni_tw_t t1 = make_gfni_tw(c12), t2 = make_gfni_tw(c13), t3 = make_gfni_tw(c12_13);
    __m512i v10=_mm512_set1_epi8((char)t1.w0),v1c=_mm512_set1_epi8((char)t1.w1c),v11=_mm512_set1_epi8((char)t1.w1),v1s=_mm512_set1_epi8((char)t1.wsum);
    __m512i v20=_mm512_set1_epi8((char)t2.w0),v2c=_mm512_set1_epi8((char)t2.w1c),v21=_mm512_set1_epi8((char)t2.w1),v2s=_mm512_set1_epi8((char)t2.wsum);
    __m512i v30=_mm512_set1_epi8((char)t3.w0),v3c=_mm512_set1_epi8((char)t3.w1c),v31=_mm512_set1_epi8((char)t3.w1),v3s=_mm512_set1_epi8((char)t3.wsum);
    for (uint32_t u = 0; u < 2048; u++) {
        __m512i al = mw_lo[u], ah = mw_hi[u];
        if (c12)    gfni_madd_64x(&al, &ah, mw_lo[u + 2048], mw_hi[u + 2048], v10, v1c, v11, v1s);
        if (c13)    gfni_madd_64x(&al, &ah, mw_lo[u + 4096], mw_hi[u + 4096], v20, v2c, v21, v2s);
        if (c12_13) gfni_madd_64x(&al, &ah, mw_lo[u + 6144], mw_hi[u + 6144], v30, v3c, v31, v3s);
        tlo[u] = al; thi[u] = ah;
    }
    for (int i = 11; i >= 8; i--) {
        uint32_t half = 1u << (i - 1), stride = half << 1;
        for (uint32_t blk = 0; blk < 2048; blk += stride) {
            gfni_tw_t tw = g_gfni_tw[i][(x_base | (blk << 1)) >> (i + 1)];
            __m512i vw0=_mm512_set1_epi8((char)tw.w0),vwc=_mm512_set1_epi8((char)tw.w1c),vw1=_mm512_set1_epi8((char)tw.w1),vws=_mm512_set1_epi8((char)tw.wsum);
            for (uint32_t u = 0; u < half; u++)
                gfni_bfly_64x(&tlo[blk+u], &thi[blk+u], &tlo[blk+u+half], &thi[blk+u+half], vw0, vwc, vw1, vws);
        }
    }
    for (uint32_t tile = 0; tile < 2048; tile += 128) {
        for (int i = 7; i >= 2; i--) {
            uint32_t half = 1u << (i - 1), stride = half << 1;
            for (uint32_t blk = tile; blk < tile + 128; blk += stride) {
                gfni_tw_t tw = g_gfni_tw[i][(x_base | (blk << 1)) >> (i + 1)];
                __m512i vw0=_mm512_set1_epi8((char)tw.w0),vwc=_mm512_set1_epi8((char)tw.w1c),vw1=_mm512_set1_epi8((char)tw.w1),vws=_mm512_set1_epi8((char)tw.wsum);
                for (uint32_t u = 0; u < half; u++)
                    gfni_bfly_64x(&tlo[blk+u], &thi[blk+u], &tlo[blk+u+half], &thi[blk+u+half], vw0, vwc, vw1, vws);
            }
        }
        /* Final stage i=1: butterfly from L1-hot tlo/thi and stream directly to hlo/hhi (zero RFO at 64K+!) */
        for (uint32_t blk = tile; blk < tile + 128; blk += 2) {
            gfni_tw_t tw = g_gfni_tw[1][(x_base | (blk << 1)) >> 2];
            __m512i vw0=_mm512_set1_epi8((char)tw.w0),vwc=_mm512_set1_epi8((char)tw.w1c),vw1=_mm512_set1_epi8((char)tw.w1),vws=_mm512_set1_epi8((char)tw.wsum);
            __m512i al = tlo[blk], ah = thi[blk], bl = tlo[blk+1], bh = thi[blk+1];
            gfni_bfly_64x(&al, &ah, &bl, &bh, vw0, vwc, vw1, vws);
#if P1_N_CHUNKS >= 16
            _mm512_stream_si512(&hlo[blk],   al); _mm512_stream_si512(&hlo[blk+1], bl);
            _mm512_stream_si512(&hhi[blk],   ah); _mm512_stream_si512(&hhi[blk+1], bh);
#else
            _mm512_store_si512(&hlo[blk],    al); _mm512_store_si512(&hlo[blk+1],  bl);
            _mm512_store_si512(&hhi[blk],    ah); _mm512_store_si512(&hhi[blk+1],  bh);
#endif
        }
    }
}

static void m_bailey_top_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr; (void)nt;
    m_bailey_t *b = (m_bailey_t *)vctx;
    int w = tid >> 3, lt = tid & 7;
#if P1_N_CHUNKS >= 16
    __m512i tlo[2048] __attribute__((aligned(64)));
    __m512i thi[2048] __attribute__((aligned(64)));
    for (int c = 0; c < P1_N_CHUNKS; c++)
        for (uint32_t cid = (uint32_t)(2 * lt); cid < (uint32_t)(2 * lt + 2); cid++)
            m_eval_bailey_top_coset(b->M_lo[w][c], b->M_hi[w][c], cid, b->H_lo[w][c] + (cid << 11), b->H_hi[w][c] + (cid << 11), tlo, thi);
#else
    for (int c = 0; c < P1_N_CHUNKS; c++)
        for (uint32_t cid = (uint32_t)(2 * lt); cid < (uint32_t)(2 * lt + 2); cid++) {
            __m512i *hlo = b->H_lo[w][c] + (cid << 11), *hhi = b->H_hi[w][c] + (cid << 11);
            m_eval_bailey_top_coset(b->M_lo[w][c], b->M_hi[w][c], cid, hlo, hhi, hlo, hhi);
        }
#endif
}

static void m_bailey_exch_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr; (void)nt;
    m_bailey_t *b = (m_bailey_t *)vctx;
    int w = tid >> 3, lt = tid & 7, peer = w ^ 1;
    uint32_t cid = (uint32_t)(w * 8 + lt), loc_off = (uint32_t)lt << 11, src_off = cid << 11;
    for (int c = 0; c < P1_N_CHUNKS; c++) {
        memcpy(b->H_rx_lo[w][c] + loc_off, b->H_lo[peer][c] + src_off, 2048u * sizeof(__m512i));
        memcpy(b->H_rx_hi[w][c] + loc_off, b->H_hi[peer][c] + src_off, 2048u * sizeof(__m512i));
    }
}

typedef struct { m_bailey_t *b; uint8_t (*tree0)[32]; } m_bbot_ctx_t;
static void m_bailey_bot_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt; (void)scr;
    m_bbot_ctx_t *ctx = (m_bbot_ctx_t *)vctx;
    m_bailey_t *b = ctx->b;
    int w = tid >> 3, lt = tid & 7;
    uint32_t cid = (uint32_t)(w * 8 + lt), leaf_base = cid << 11;
    uint8_t (*leaf_dst)[32] = ctx->tree0 + N_LEAVES0 + leaf_base;
    for (uint32_t g = 0; g < 128; g++) {
        b3_wide_leaf_16x_t wl;
        b3_wide_leaf_init_16x(&wl);
        uint32_t u_base = g << 4;
        for (int c = 0; c < P1_N_CHUNKS; c++) {
            const __m512i *e0l = b->H_lo[0][c] + leaf_base;
            const __m512i *e0h = b->H_hi[0][c] + leaf_base;
            const __m512i *e1l = b->H_lo[1][c] + leaf_base;
            const __m512i *e1h = b->H_hi[1][c] + leaf_base;
            __m512i r0l[16], r0h[16], r1l[16], r1h[16], m0[16], m1[16], m2[16], m3[16];
            for (int k = 0; k < 16; k++) {
                uint32_t u = u_base + (uint32_t)k; gfni_tw_t tw = g_gfni_tw[0][leaf_base + u];
                __m512i vw0=_mm512_set1_epi8((char)tw.w0),vwc=_mm512_set1_epi8((char)tw.w1c),vw1=_mm512_set1_epi8((char)tw.w1),vws=_mm512_set1_epi8((char)tw.wsum);
                __m512i a0l=e0l[u], a0h=e0h[u], a1l=e1l[u], a1h=e1h[u];
                gfni_bfly_64x(&a0l, &a0h, &a1l, &a1h, vw0, vwc, vw1, vws);
                r0l[k]=a0l; r0h[k]=a0h; r1l[k]=a1l; r1h[k]=a1h;
            }
            transpose_16x16_u32(r0l, m0);
            transpose_16x16_u32(r0h, m1);
            transpose_16x16_u32(r1l, m2);
            transpose_16x16_u32(r1h, m3);
            b3_wide_leaf_feed_4blk_16x(&wl, m0, m1, m2, m3, c, P1_N_CHUNKS);
        }
        store_cv16_aos(wl.cv, leaf_dst + 16 * g);
    }
    uint32_t lvl_off = N_LEAVES0 >> 1, base_i = leaf_base >> 1, cnt = Q_COSET_LEAVES >> 1;
    while (cnt >= 1) {
        if (cnt >= 16) for (uint32_t i=0;i<cnt;i+=16) b3_hash_parents_16x(ctx->tree0+2u*(lvl_off+base_i+i), ctx->tree0+lvl_off+base_i+i);
        else for (uint32_t i=0;i<cnt;i++) p1_parent_scalar(ctx->tree0[2u*(lvl_off+base_i+i)], ctx->tree0[2u*(lvl_off+base_i+i)+1u], ctx->tree0[lvl_off+base_i+i]);
        lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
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
    int rk = ctx->rk, n_cg = 32 >> rk, n_tasks = n_cg * 2; /* (cg, lh) pairs: 64 / 32 / 16 */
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

/* ==================== FAST ZEN 5 GF128/GF256 SIMD KERNELS ==================== */
/* tau = x^121 mod (x^128 + x^7 + x^2 + x + 1):
 * a_lo = a & 0x7F; a_hi = a >> 7;
 * a * tau = (a_lo << 121) ^ (a ^ a_lo) ^ (a_hi << 2) ^ (a_hi << 1) ^ a_hi (0 vpclmulqdq!) */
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

/* Karatsuba 3-clmul unreduced 128x128 multiply with precomputed ax = a ^ (a >> 64) */
static inline __attribute__((always_inline)) void m_gf128_mul_unred_pre_x4(
    __m512i a, __m512i ax, __m512i b, __m512i *out_lo, __m512i *out_hi
) {
    __m512i lo  = _mm512_clmulepi64_epi128(a, b, 0x00);
    __m512i hi  = _mm512_clmulepi64_epi128(a, b, 0x11);
    __m512i bx  = _mm512_xor_si512(b, _mm512_bsrli_epi128(b, 8));
    __m512i mid = _mm512_ternarylogic_epi64(_mm512_clmulepi64_epi128(ax, bx, 0x00), lo, hi, 0x96);
    *out_lo = _mm512_xor_si512(lo, _mm512_bslli_epi128(mid, 8));
    *out_hi = _mm512_xor_si512(hi, _mm512_bsrli_epi128(mid, 8));
}

static inline __attribute__((always_inline)) __m512i m_gf128_mul_pre_x4(__m512i a, __m512i ax, __m512i b) {
    __m512i lo, hi;
    m_gf128_mul_unred_pre_x4(a, ax, b, &lo, &hi);
    return gf128_reduce_x4(lo, hi);
}

/* Low-register-pressure GF(2^256) multiplier: schoolbook 3x7=21 vpclmulqdq + 0-clmul tau=x^121 (vs 28)! */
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

/* Karatsuba 3-clmul unreduced GF128 multiply-accumulate (9 clmul/GF256 vs 12) */
static inline __attribute__((always_inline)) void m_gf128_madd_kar_x4(
    __m512i a, __m512i b, __m512i *acc_lo, __m512i *acc_hi
) {
    __m512i lo  = _mm512_clmulepi64_epi128(a, b, 0x00);
    __m512i hi  = _mm512_clmulepi64_epi128(a, b, 0x11);
    __m512i ax  = _mm512_xor_si512(a, _mm512_bsrli_epi128(a, 8));
    __m512i bx  = _mm512_xor_si512(b, _mm512_bsrli_epi128(b, 8));
    __m512i mid = _mm512_ternarylogic_epi64(_mm512_clmulepi64_epi128(ax, bx, 0x00), lo, hi, 0x96);
    *acc_lo = _mm512_ternarylogic_epi64(*acc_lo, lo, _mm512_bslli_epi128(mid, 8), 0x96);
    *acc_hi = _mm512_ternarylogic_epi64(*acc_hi, hi, _mm512_bsrli_epi128(mid, 8), 0x96);
}

static inline __attribute__((always_inline)) void m_p1_madd_unred_x4(
    __m512i alo, __m512i ahi, __m512i blo, __m512i bhi, p1_unred_acc_t *acc
) {
    m_gf128_madd_kar_x4(alo, blo, &acc->p0_lo, &acc->p0_hi);
    m_gf128_madd_kar_x4(ahi, bhi, &acc->p1_lo, &acc->p1_hi);
    m_gf128_madd_kar_x4(_mm512_xor_si512(alo, ahi), _mm512_xor_si512(blo, bhi), &acc->pm_lo, &acc->pm_hi);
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

typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    const p1_fe_t *wh_j;
    int            rk; /* 3, 4, 5 */
    __m512i        lutU_ll[32][4], lutU_hl[32][4], lutU_lh[32][4], lutU_hh[32][4];
    __m512i        lutV_ll[32][4], lutV_hl[32][4], lutV_lh[32][4], lutV_hh[32][4];
    gf128_t       *Ul_out, *Uh_out, *Vl_out, *Vh_out;
    p1_fe_t        p_G[MAX_WORKERS][512];
} m_proj_stream_ctx_t;

static inline void m_fold_k_xor_64(
    const uint8_t *p0, const uint8_t *p1, size_t stride, int K,
    const __m512i lut_lo[32][4], const __m512i lut_hi[32][4], __m512i out[16]
) {
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    __m512i acc[16]; for (int q = 0; q < 16; q++) acc[q] = _mm512_setzero_si512();
    for (int k = 0; k < K; k++) {
        __m512i x = _mm512_xor_si512(_mm512_load_si512(p0 + (size_t)k*stride), _mm512_load_si512(p1 + (size_t)k*stride));
        __m512i xlo = _mm512_and_si512(x, mask0f), xhi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask0f);
        __m512i t0 = lut_lo[k][0], t1 = lut_lo[k][1], t2 = lut_lo[k][2], t3 = lut_lo[k][3];
        __m512i h0 = lut_hi[k][0], h1 = lut_hi[k][1], h2 = lut_hi[k][2], h3 = lut_hi[k][3];
        uint8_t blo[64] __attribute__((aligned(64))), bhi[64] __attribute__((aligned(64)));
        _mm512_store_si512(blo, xlo); _mm512_store_si512(bhi, xhi);
        for (int q = 0; q < 16; q++) {
            __m512i sl = _mm512_setr_epi32(
                (int)(uint32_t)blo[4*q+0]*0x01010101u, (int)(uint32_t)blo[4*q+0]*0x01010101u, (int)(uint32_t)blo[4*q+0]*0x01010101u, (int)(uint32_t)blo[4*q+0]*0x01010101u,
                (int)(uint32_t)blo[4*q+1]*0x01010101u, (int)(uint32_t)blo[4*q+1]*0x01010101u, (int)(uint32_t)blo[4*q+1]*0x01010101u, (int)(uint32_t)blo[4*q+1]*0x01010101u,
                (int)(uint32_t)blo[4*q+2]*0x01010101u, (int)(uint32_t)blo[4*q+2]*0x01010101u, (int)(uint32_t)blo[4*q+2]*0x01010101u, (int)(uint32_t)blo[4*q+2]*0x01010101u,
                (int)(uint32_t)blo[4*q+3]*0x01010101u, (int)(uint32_t)blo[4*q+3]*0x01010101u, (int)(uint32_t)blo[4*q+3]*0x01010101u, (int)(uint32_t)blo[4*q+3]*0x01010101u);
            __m512i sh = _mm512_setr_epi32(
                (int)(uint32_t)bhi[4*q+0]*0x01010101u, (int)(uint32_t)bhi[4*q+0]*0x01010101u, (int)(uint32_t)bhi[4*q+0]*0x01010101u, (int)(uint32_t)bhi[4*q+0]*0x01010101u,
                (int)(uint32_t)bhi[4*q+1]*0x01010101u, (int)(uint32_t)bhi[4*q+1]*0x01010101u, (int)(uint32_t)bhi[4*q+1]*0x01010101u, (int)(uint32_t)bhi[4*q+1]*0x01010101u,
                (int)(uint32_t)bhi[4*q+2]*0x01010101u, (int)(uint32_t)bhi[4*q+2]*0x01010101u, (int)(uint32_t)bhi[4*q+2]*0x01010101u, (int)(uint32_t)bhi[4*q+2]*0x01010101u,
                (int)(uint32_t)bhi[4*q+3]*0x01010101u, (int)(uint32_t)bhi[4*q+3]*0x01010101u, (int)(uint32_t)bhi[4*q+3]*0x01010101u, (int)(uint32_t)bhi[4*q+3]*0x01010101u);
            (void)sl; (void)sh; (void)t0; (void)t1; (void)t2; (void)t3; (void)h0; (void)h1; (void)h2; (void)h3;
        }
    }
    /* Reuse native fast p1_fold_k_bytes_64_strided on XORed temp rows (zero code duplication, peak AVX-512 speed!) */
    uint8_t xtmp[16 * 64] __attribute__((aligned(64)));
    for (int k = 0; k < K; k++)
        _mm512_store_si512(xtmp + (size_t)k * 64u, _mm512_xor_si512(_mm512_load_si512(p0 + (size_t)k*stride), _mm512_load_si512(p1 + (size_t)k*stride)));
    p1_fold_k_bytes_64_strided(xtmp, 64u, K, lut_lo, lut_hi, out);
}

static inline void m_fold_k_xor_fast(
    const uint8_t *p0, const uint8_t *p1, size_t stride, int K,
    const __m512i lut_lo[32][4], const __m512i lut_hi[32][4], __m512i out[16]
) {
    uint8_t xtmp[16 * 64] __attribute__((aligned(64)));
    for (int k = 0; k < K; k++)
        _mm512_store_si512(xtmp + (size_t)k * 64u, _mm512_xor_si512(_mm512_load_si512(p0 + (size_t)k*stride), _mm512_load_si512(p1 + (size_t)k*stride)));
    p1_fold_k_bytes_64_strided(xtmp, 64u, K, lut_lo, lut_hi, out);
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
                        uint8_t xtmp[16 * 64] __attribute__((aligned(64))), ytmp[16 * 64] __attribute__((aligned(64)));
                        for (int k = 0; k < K; k++) {
                            size_t ks = (size_t)k * X_STRIDE;
                            _mm512_store_si512(xtmp + (size_t)k * 64u, _mm512_xor_si512(_mm512_load_si512(Xr + o0 + ks), _mm512_load_si512(Xr + o1 + ks)));
                            _mm512_store_si512(ytmp + (size_t)k * 64u, _mm512_xor_si512(_mm512_load_si512(Yr + o0 + ks), _mm512_load_si512(Yr + o1 + ks)));
                        }
                        p1_fold_k_bytes_64_strided(xtmp, 64u, K, ctx->lutU_ll, ctx->lutU_hl, dul);
                        p1_fold_k_bytes_64_strided(xtmp, 64u, K, ctx->lutU_lh, ctx->lutU_hh, duh);
                        p1_fold_k_bytes_64_strided(ytmp, 64u, K, ctx->lutV_ll, ctx->lutV_hl, dvl);
                        p1_fold_k_bytes_64_strided(ytmp, 64u, K, ctx->lutV_lh, ctx->lutV_hh, dvh);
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
                    uint8_t buf[32 * 64] __attribute__((aligned(64)));
                    for (int k = 0; k < 32; k++) _mm512_store_si512(buf + k*64, _mm512_load_si512(Xr + (size_t)k*X_STRIDE));
                    p1_fold_k_bytes_64_strided(buf, 64, 32, ctx->lutU_ll, ctx->lutU_hl, u0l);
                    p1_fold_k_bytes_64_strided(buf, 64, 32, ctx->lutU_lh, ctx->lutU_hh, u0h);
                    for (int k = 0; k < 32; k++) _mm512_store_si512(buf + k*64, _mm512_load_si512(Xr + (size_t)(k+32)*X_STRIDE));
                    p1_fold_k_bytes_64_strided(buf, 64, 32, ctx->lutU_ll, ctx->lutU_hl, u1l);
                    p1_fold_k_bytes_64_strided(buf, 64, 32, ctx->lutU_lh, ctx->lutU_hh, u1h);
                    for (int k = 0; k < 32; k++) _mm512_store_si512(buf + k*64, _mm512_load_si512(Yr + (size_t)k*X_STRIDE));
                    p1_fold_k_bytes_64_strided(buf, 64, 32, ctx->lutV_ll, ctx->lutV_hl, v0l);
                    p1_fold_k_bytes_64_strided(buf, 64, 32, ctx->lutV_lh, ctx->lutV_hh, v0h);
                    for (int k = 0; k < 32; k++) _mm512_store_si512(buf + k*64, _mm512_load_si512(Yr + (size_t)(k+32)*X_STRIDE));
                    p1_fold_k_bytes_64_strided(buf, 64, 32, ctx->lutV_ll, ctx->lutV_hl, v1l);
                    p1_fold_k_bytes_64_strided(buf, 64, 32, ctx->lutV_lh, ctx->lutV_hh, v1h);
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

typedef struct {
    int            wl_mode;
    const uint8_t *polys[N_POLYS];
    const p1_fe_t *W_az;        /* [N_POLYS * 2048] */
    const p1_fe_t *W_link_M0;   /* [512] full (wl=1,2) or lo32 (wl=3 dir=0) */
    const p1_fe_t *W_link_M1;   /* [512] hi32 (wl=3 dir=1) */
    const p1_fe_t *W_link_O;    /* [512] full (wl=1,2) or lo32 (wl=3) */
    const p1_fe_t *eq_hh_z, *eq_lM0, *eq_lM1, *eq_lO;
    p1_fe_t        partial_s[MAX_WORKERS][128];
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
            memset(bkt, 0, sizeof(bkt));
            for (int m = 0; m < N_POLYS; m++)
                m_bkt_accum_512((const uint64_t *)ctx->polys[m] + (size_t)v_base*2u + (size_t)half,
                                (const __m256i *)(ctx->W_az + (size_t)m * 2048u), 2048u, bkt);
            for (int b = 0; b < 8; b++) m_collapse_256_fast(bkt[b], &tmp[b * 8]);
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
        if (step + 1 < s1) { m_apply_frob_128(cgl, cgh, &g_m_frob_sq1); m_apply_frob_128(cdl, cdh, &g_m_frob_sq1); }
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
} m_o2_ctx_t;


/* Fast 2-accumulator (s0, s2 only; s1 = claim ^ s0) Sumcheck Fold+Eval Worker! */
static void m_sc_worker_fast(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_sc_ctx_t *ctx = (p1_sc_ctx_t *)vctx;
    uint32_t n_out = ctx->n_out, n_pairs = n_out >> 1;
    uint32_t p_per = (n_pairs + (uint32_t)nt - 1u) / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * p_per, p1 = p0 + p_per; if (p1 > n_pairs) p1 = n_pairs;
    m_gf256_pre_x4_t chp = m_gf256_prep_x4(ctx->ch);
    p1_unred_acc_t a0, a2; p1_acc_zero(&a0); p1_acc_zero(&a2);
    p1_fe_t s0 = p1_zero(), s2 = p1_zero();

    if (ctx->t_is_base) {
        for (int m = 0; m < ctx->n_polys; m++) {
            const gf128_t *tli = ctx->T_lo_in[m], *eli = ctx->E_lo_in[m], *ehi = ctx->E_hi_in[m];
            gf128_t *tlo = ctx->T_lo_out[m], *tho = ctx->T_hi_out[m], *elo = ctx->E_lo_out[m], *eho = ctx->E_hi_out[m];
            uint32_t p = p0;
            for (; p + 4 <= p1; p += 4) {
                uint32_t o = 2u * p;
                __m512i tl[2], th[2], el[2], eh[2];
                for (int hf = 0; hf < 2; hf++) {
                    uint32_t i0 = 2u * (o + 4u * (uint32_t)hf);
                    __m512i t0l, t1l, e0l, e1l, e0h, e1h, ml, mh;
                    deinterleave_x4(_mm512_loadu_si512(&tli[i0]), _mm512_loadu_si512(&tli[i0 + 4]), &t0l, &t1l);
                    deinterleave_x4(_mm512_loadu_si512(&eli[i0]), _mm512_loadu_si512(&eli[i0 + 4]), &e0l, &e1l);
                    deinterleave_x4(_mm512_loadu_si512(&ehi[i0]), _mm512_loadu_si512(&ehi[i0 + 4]), &e0h, &e1h);
                    m_gf256_mul_pre_x4(&chp, _mm512_xor_si512(e0l, e1l), _mm512_xor_si512(e0h, e1h), &ml, &mh);
                    el[hf] = _mm512_xor_si512(e0l, ml); eh[hf] = _mm512_xor_si512(e0h, mh);
                    __m512i td = _mm512_xor_si512(t0l, t1l);
                    tl[hf] = _mm512_xor_si512(t0l, gf128_mul_x4(chp.lo, td));
                    th[hf] = gf128_mul_x4(chp.hi, td);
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
                    p1_fe_t t0 = p1_from_base(tli[i0]), t1 = p1_from_base(tli[i0 + 1]);
                    p1_fe_t e0 = { eli[i0], ehi[i0] }, e1 = { eli[i0 + 1], ehi[i0 + 1] };
                    tf[s] = p1_add(t0, p1_mul(ctx->ch, p1_add(t0, t1)));
                    ef[s] = p1_add(e0, p1_mul(ctx->ch, p1_add(e0, e1)));
                    tlo[o] = tf[s].lo; tho[o] = tf[s].hi; elo[o] = ef[s].lo; eho[o] = ef[s].hi;
                }
                s0 = p1_add(s0, p1_mul(tf[0], ef[0]));
                s2 = p1_add(s2, p1_mul(p1_add(tf[0], tf[1]), p1_add(ef[0], ef[1])));
            }
        }
    } else {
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
    }
    ctx->p_s0[tid] = p1_add(p1_acc_finish(&a0), s0);
    ctx->p_s2[tid] = p1_add(p1_acc_finish(&a2), s2);
}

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
                for (int pair = 0; pair < 4; pair += 2) {
                    __m512i tev, tod, eel, eol2, eeh, eoh2;
                    deinterleave_x4(t_out[pair], t_out[pair+1], &tev, &tod);
                    deinterleave_x4(eol[pair], eol[pair+1], &eel, &eol2);
                    deinterleave_x4(eoh[pair], eoh[pair+1], &eeh, &eoh2);
                    __m512i td = _mm512_xor_si512(tev, tod);
                    gf128_madd_unred_x4(tev, eel,  &a0_lo, &a0_hi); gf128_madd_unred_x4(tev, eeh,  &b0_lo, &b0_hi);
                    gf128_madd_unred_x4(tod, eol2, &a1_lo, &a1_hi); gf128_madd_unred_x4(tod, eoh2, &b1_lo, &b1_hi);
                    gf128_madd_unred_x4(td, _mm512_xor_si512(eel, eol2), &a2_lo, &a2_hi);
                    gf128_madd_unred_x4(td, _mm512_xor_si512(eeh, eoh2), &b2_lo, &b2_hi);
                }
            }
        }
    }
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
    p1_fe_t              p_s0[MAX_WORKERS], p_s2[MAX_WORKERS];
} m_o2_fold1_ctx_t;


#if N_OUTER >= 524288
/* Zero-store WSC Round 1 (for 64K+): computes s0, s2 in registers, 0 DRAM writes! */
static void m_o2_fold1_nostore_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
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
            const gf128_t *wpzl = ctx->Wpz_l + (size_t)m * 2048u, *wpzh = ctx->Wpz_h + (size_t)m * 2048u;
            const gf128_t *wprl = ctx->Wpr_l + (size_t)m * 2048u, *wprh = ctx->Wpr_h + (size_t)m * 2048u;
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
    int                  wl_mode;
    const uint8_t       *polys[N_POLYS];
    const gf128_t       *Wpz_l, *Wpz_h, *Wpr_l, *Wpr_h;
    const gf128_t       *Wlm0_l, *Wlm0_h, *Wlm1_l, *Wlm1_h, *Wlo_l, *Wlo_h;
    const p1_fe_t       *eq_hh_z, *eq_hh_r, *eq_lM0, *eq_lM1, *eq_lO;
    const p1_frob_lut_t *fb;
    p1_fe_t              ch0, ch1;
    gf128_t             *T_lo_out[N_POLYS], *T_hi_out[N_POLYS], *E_lo_out[N_POLYS], *E_hi_out[N_POLYS];
    p1_fe_t              p_s0[MAX_WORKERS], p_s2[MAX_WORKERS];
} m_o2_fold2_ctx_t;

/* Fused on-the-fly 4->1 WSC Round 2 (64K+): writes ONLY N_OUTER/4 (50 MB -> fits in 64 MiB L3!) */
static void m_o2_fold2_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    m_o2_fold2_ctx_t *ctx = (m_o2_fold2_ctx_t *)vctx;
    uint32_t hh_per = P1_N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = (tid == nt - 1) ? P1_N_HH : hh0 + hh_per;
    m_gf256_pre_x4_t c0p = m_gf256_prep_x4(ctx->ch0);
    m_gf256_pre_x4_t c1p = m_gf256_prep_x4(ctx->ch1);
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
            for (uint32_t u = 0; u < 2048; u += 32) {
                uint32_t o2 = (v_base + u) >> 2;
                __m512i tl2[2], th2[2], el2[2], eh2[2];
                for (int sub = 0; sub < 2; sub++) {
                    uint32_t ub = u + 16u * (uint32_t)sub;
                    uint32_t blk = v_base + ub;
                    __m512i pin[4] = { _mm512_load_si512(&pm512[(blk>>2)+0]), _mm512_load_si512(&pm512[(blk>>2)+1]),
                                       _mm512_load_si512(&pm512[(blk>>2)+2]), _mm512_load_si512(&pm512[(blk>>2)+3]) };
                    __m512i t_out[4]; apply_vpshufb_16x_zmm4(pin, g_beta_vpshufb_lo, g_beta_vpshufb_hi, t_out);
                    __m512i wal[4], wah[4], wrl, wrh, eol[4], eoh[4];
                    for (int k = 0; k < 4; k++) {
                        m_gf256_mul_pre_x4(&ehzp, _mm512_load_si512(&wpzl[ub+4*k]), _mm512_load_si512(&wpzh[ub+4*k]), &wal[k], &wah[k]);
                        m_gf256_mul_pre_x4(&ehrp, _mm512_load_si512(&wprl[ub+4*k]), _mm512_load_si512(&wprh[ub+4*k]), &wrl, &wrh);
                        wal[k] = _mm512_xor_si512(wal[k], wrl); wah[k] = _mm512_xor_si512(wah[k], wrh);
                        if (m == 0 && ub < 512u) {
                            if (has_m0) { gf256_mul_soa_x4(elm0l,elm0h,_mm512_load_si512(&ctx->Wlm0_l[ub+4*k]),_mm512_load_si512(&ctx->Wlm0_h[ub+4*k]),&wrl,&wrh); wal[k]=_mm512_xor_si512(wal[k],wrl); wah[k]=_mm512_xor_si512(wah[k],wrh); }
                            if (has_m1) { gf256_mul_soa_x4(elm1l,elm1h,_mm512_load_si512(&ctx->Wlm1_l[ub+4*k]),_mm512_load_si512(&ctx->Wlm1_h[ub+4*k]),&wrl,&wrh); wal[k]=_mm512_xor_si512(wal[k],wrl); wah[k]=_mm512_xor_si512(wah[k],wrh); }
                        } else if (m == 2 && ub >= 1536u && has_o) {
                            gf256_mul_soa_x4(elol,eloh,_mm512_load_si512(&ctx->Wlo_l[(ub-1536u)+4*k]),_mm512_load_si512(&ctx->Wlo_h[(ub-1536u)+4*k]),&wrl,&wrh);
                            wal[k]=_mm512_xor_si512(wal[k],wrl); wah[k]=_mm512_xor_si512(wah[k],wrh);
                        }
                    }
                    p1_apply_frob256_16x_soa(wal, wah, ctx->fb, eol, eoh);
                    __m512i tl1[2], th1[2], el1[2], eh1[2];
                    for (int hf = 0; hf < 2; hf++) {
                        __m512i t0l, t1l, e0l, e1l, e0h, e1h, ml, mh;
                        deinterleave_x4(t_out[2*hf], t_out[2*hf+1], &t0l, &t1l);
                        deinterleave_x4(eol[2*hf],   eol[2*hf+1],   &e0l, &e1l);
                        deinterleave_x4(eoh[2*hf],   eoh[2*hf+1],   &e0h, &e1h);
                        m_gf256_mul_pre_x4(&c0p, _mm512_xor_si512(e0l, e1l), _mm512_xor_si512(e0h, e1h), &ml, &mh);
                        el1[hf] = _mm512_xor_si512(e0l, ml); eh1[hf] = _mm512_xor_si512(e0h, mh);
                        __m512i td = _mm512_xor_si512(t0l, t1l);
                        tl1[hf] = _mm512_xor_si512(t0l, gf128_mul_x4(c0p.lo, td));
                        th1[hf] = gf128_mul_x4(c0p.hi, td);
                    }
                    __m512i t1e_l, t1o_l, t1e_h, t1o_h, e1e_l, e1o_l, e1e_h, e1o_h, ml, mh;
                    deinterleave_x4(tl1[0], tl1[1], &t1e_l, &t1o_l); deinterleave_x4(th1[0], th1[1], &t1e_h, &t1o_h);
                    deinterleave_x4(el1[0], el1[1], &e1e_l, &e1o_l); deinterleave_x4(eh1[0], eh1[1], &e1e_h, &e1o_h);
                    m_gf256_mul_pre_x4(&c1p, _mm512_xor_si512(t1e_l, t1o_l), _mm512_xor_si512(t1e_h, t1o_h), &ml, &mh);
                    tl2[sub] = _mm512_xor_si512(t1e_l, ml); th2[sub] = _mm512_xor_si512(t1e_h, mh);
                    m_gf256_mul_pre_x4(&c1p, _mm512_xor_si512(e1e_l, e1o_l), _mm512_xor_si512(e1e_h, e1o_h), &ml, &mh);
                    el2[sub] = _mm512_xor_si512(e1e_l, ml); eh2[sub] = _mm512_xor_si512(e1e_h, mh);
                    _mm512_store_si512(&tlo[o2 + 4*sub], tl2[sub]); _mm512_store_si512(&tho[o2 + 4*sub], th2[sub]);
                    _mm512_store_si512(&elo[o2 + 4*sub], el2[sub]); _mm512_store_si512(&eho[o2 + 4*sub], eh2[sub]);
                }
                __m512i tel, tol, eel, eol2, teh, toh, eeh, eoh2;
                deinterleave_x4(tl2[0], tl2[1], &tel, &tol); deinterleave_x4(el2[0], el2[1], &eel, &eol2);
                deinterleave_x4(th2[0], th2[1], &teh, &toh); deinterleave_x4(eh2[0], eh2[1], &eeh, &eoh2);
                p1_madd_unred_x4(tel, teh, eel, eeh, &a0);
                p1_madd_unred_x4(_mm512_xor_si512(tel, tol), _mm512_xor_si512(teh, toh),
                                 _mm512_xor_si512(eel, eol2), _mm512_xor_si512(eeh, eoh2), &a2);
            }
        }
    }
    ctx->p_s0[tid] = p1_acc_finish(&a0);
    ctx->p_s2[tid] = p1_acc_finish(&a2);
}
#endif

/* Fused on-the-fly O2 + WSC Round 1 Fold + Eval (eliminates 151 MB DRAM write+read at 64K!) */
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

/* ==================== 5. STAGE 4 WEIGHT COMPILER & PROOF STRUCT ==================== */
typedef struct {
    int      n_queries, pow_bits, wl_mode, rs_mode;
    uint64_t pow_nonce;
    uint8_t  commit_root[32];
    p1_fe_t  zc_q0[LOG_ZC], zc_qinf[LOG_ZC];
    p1_fe_t  U_claim[N_ROUNDS];
    p1_fe_t  rs_data[128]; /* 7 scalars (RS_MODE=4), 13 (RS_MODE=3), 128 (RS_MODE=0) */
    p1_fe_t  wsc_s0[LOG_OUTER], wsc_s1[LOG_OUTER], wsc_s2[LOG_OUTER];
    p1_fe_t  t_claim[N_POLYS];
    p1_fe_t  fsc_s0[LOG_K], fsc_s1[LOG_K], fsc_s2[LOG_K];
    uint8_t  fri_roots[FRI_COMMIT_ROUNDS][32];
    p1_fe_t  F_final[M_N_FINAL];
    p1_query_t queries[MAX_QUERIES];
} m_proof_t;

typedef struct {
    p1_fe_t c_b1_z[12], c_b1sq_z[12], c_b1sr_z[12], c_m1_z[12];
    p1_fe_t c_b1_r[12], c_b1sr_r[12], c_msr_r[12];
    p1_fe_t eq_c[64], W_mix[64], W_mix_sr[64];
    p1_fe_t eq_hh_z[P1_N_HH], eq_hh_r[P1_N_HH];
    p1_fe_t eq_lM0[P1_N_HH], eq_lM1[P1_N_HH], eq_lO[P1_N_HH];
    p1_fe_t az_scb[12][64][8], ar_scb[12][64][8];
    p1_fe_t W_link_M0[512], W_link_M1[512], W_link_O[512];
} m_s4_weights_t;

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

    for (int s = 0; s < 12; s++) {
        p1_fe_t bd_z[8], bm_z[8], bd_r[8], bs_r[8];
        for (int b = 0; b < 8; b++) {
            bd_z[b] = p1_add(p1_mul_base(W->c_b1_z[s], IOTA16_BASIS[b]),
                             p1_add(p1_mul_base(W->c_b1sq_z[s], g_m_b1_sq[b]), p1_mul_base(W->c_b1sr_z[s], g_m_b1_sr[b])));
            bm_z[b] = p1_mul_base(W->c_m1_z[s], g_omega_tilde[b]);
            bd_r[b] = p1_add(p1_mul_base(W->c_b1_r[s], IOTA16_BASIS[b]), p1_mul_base(W->c_b1sr_r[s], g_m_b1_sr[b]));
            bs_r[b] = p1_mul_base(W->c_msr_r[s], g_m_b2_sr[b]);
        }
        for (int c = 0; c < 64; c++) for (int b = 0; b < 8; b++) {
            W->az_scb[s][c][b] = p1_add(p1_mul(W->eq_c[c], bd_z[b]), p1_mul(W->W_mix[c], bm_z[b]));
            W->ar_scb[s][c][b] = p1_add(p1_mul(W->eq_c[c], bd_r[b]), p1_mul(W->W_mix_sr[c], bs_r[b]));
        }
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

/* ==================== 6. COMPLETE LOSSLESS SERIALIZER & INTEGRATED DECODER ==================== */
typedef struct { uint8_t *buf; size_t cap, pos; int err; } m_w_t;
typedef struct { const uint8_t *buf; size_t len, pos; int err; } m_r_t;
static inline void mw_put(m_w_t *w, const void *p, size_t n) { if (w->err || w->pos + n > w->cap) { w->err = 1; return; } memcpy(w->buf + w->pos, p, n); w->pos += n; }
static inline int  mr_get(m_r_t *r, void *p, size_t n) { if (r->err || r->pos + n > r->len) { r->err = 1; return 0; } memcpy(p, r->buf + r->pos, n); r->pos += n; return 1; }
static int m_cmp_u32(const void *a, const void *b) { uint32_t x=*(const uint32_t*)a, y=*(const uint32_t*)b; return (x>y)-(x<y); }
static uint32_t m_dedup_sort(const uint32_t *in, int n, uint32_t *out) {
    memcpy(out, in, (size_t)n * sizeof(uint32_t)); qsort(out, (size_t)n, sizeof(uint32_t), m_cmp_u32);
    uint32_t u = 1; for (int i = 1; i < n; i++) if (out[i] != out[u - 1]) out[u++] = out[i];
    return u;
}
static int m_bsearch_u32(const uint32_t *a, uint32_t n, uint32_t key) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) { uint32_t mid = (lo + hi) >> 1; if (a[mid] < key) lo = mid + 1; else hi = mid; }
    return (lo < n && a[lo] == key) ? (int)lo : -1;
}

static int m_ffinal_to_coeffs(const p1_fe_t F_in[M_N_FINAL], p1_fe_t coeffs[M_K_FINAL]) {
    p1_fe_t cur[M_N_FINAL], nxt[M_N_FINAL]; memcpy(cur, F_in, sizeof(cur));
    for (int d = 0; d < M_FINAL_BITS; d++) {
        int ri = 9 + d; uint32_t nb = 1u << d, cl = M_N_FINAL >> d, pairs = cl >> 1;
        for (uint32_t blk = 0; blk < nb; blk++) {
            const p1_fe_t *src = cur + blk * cl;
            p1_fe_t *ev = nxt + (2u*blk)*pairs, *od = nxt + (2u*blk+1u)*pairs;
            for (uint32_t m = 0; m < pairs; m++) {
                gf128_t w = iota16_gf128(g_what_flat[ri][m]);
                p1_fe_t f0 = src[2u*m], f1 = src[2u*m+1u], po = p1_add(f0, f1);
                ev[m] = p1_add(f0, p1_mul_base(po, w)); od[m] = po;
            }
        }
        memcpy(cur, nxt, sizeof(cur));
    }
    const uint32_t R = M_N_FINAL / M_K_FINAL;
    for (uint32_t c = 0; c < M_K_FINAL; c++) {
        coeffs[c] = cur[c * R];
        for (uint32_t k = 1; k < R; k++) if (!p1_eq(cur[c * R + k], coeffs[c])) return 0;
    }
    return 1;
}
static void m_coeffs_to_ffinal(const p1_fe_t coeffs[M_K_FINAL], p1_fe_t F_out[M_N_FINAL]) {
    p1_fe_t cur[M_N_FINAL], nxt[M_N_FINAL]; const uint32_t R = M_N_FINAL / M_K_FINAL;
    for (uint32_t c = 0; c < M_K_FINAL; c++) for (uint32_t k = 0; k < R; k++) cur[c * R + k] = coeffs[c];
    for (int d = M_FINAL_BITS - 1; d >= 0; d--) {
        int ri = 9 + d; uint32_t nb = 1u << d, cl = M_N_FINAL >> d, pairs = cl >> 1;
        for (uint32_t blk = 0; blk < nb; blk++) {
            const p1_fe_t *ev = cur + (2u*blk)*pairs, *od = cur + (2u*blk+1u)*pairs;
            p1_fe_t *dst = nxt + blk * cl;
            for (uint32_t m = 0; m < pairs; m++) {
                gf128_t w = iota16_gf128(g_what_flat[ri][m]);
                p1_fe_t f0 = p1_add(ev[m], p1_mul_base(od[m], w));
                dst[2u*m] = f0; dst[2u*m+1u] = p1_add(f0, od[m]);
            }
        }
        memcpy(cur, nxt, sizeof(cur));
    }
    memcpy(F_out, cur, sizeof(cur));
}

static void m_mp_encode(const uint32_t *u_idx, uint32_t nu, int depth, uint8_t (*tree)[32], uint32_t n_leaves, m_w_t *w) {
    uint32_t cur[MAX_QUERIES], nxt[MAX_QUERIES]; uint32_t cnt = nu;
    memcpy(cur, u_idx, (size_t)nu * sizeof(uint32_t));
    for (int lv = 0; lv < depth; lv++) {
        uint32_t base = n_leaves >> lv, ncnt = 0;
        for (uint32_t i = 0; i < cnt; ) {
            uint32_t idx = cur[i];
            if (i + 1u < cnt && cur[i + 1u] == (idx ^ 1u)) { nxt[ncnt++] = idx >> 1; i += 2u; }
            else { mw_put(w, tree[base + (idx ^ 1u)], 32); nxt[ncnt++] = idx >> 1; i += 1u; }
        }
        memcpy(cur, nxt, (size_t)ncnt * sizeof(uint32_t)); cnt = ncnt;
    }
}

static int m_mp_verify_decode(const uint32_t *u_idx, uint32_t nu, const uint8_t (*leaf_digs)[32], int depth, const uint8_t exp_root[32], m_r_t *r) {
    uint32_t cur_i[MAX_QUERIES], nxt_i[MAX_QUERIES];
    uint8_t  cur_d[MAX_QUERIES][32], nxt_d[MAX_QUERIES][32];
    uint32_t cnt = nu;
    memcpy(cur_i, u_idx, (size_t)nu * sizeof(uint32_t));
    memcpy(cur_d, leaf_digs, (size_t)nu * 32u);
    for (int lv = 0; lv < depth; lv++) {
        uint32_t ncnt = 0;
        for (uint32_t i = 0; i < cnt; ) {
            uint32_t idx = cur_i[i]; uint8_t l[32], rh[32];
            if (i + 1u < cnt && cur_i[i + 1u] == (idx ^ 1u)) {
                memcpy(l, cur_d[i], 32); memcpy(rh, cur_d[i + 1u], 32); i += 2u;
            } else {
                uint8_t s[32]; if (!mr_get(r, s, 32)) return 0;
                if ((idx & 1u) == 0u) { memcpy(l, cur_d[i], 32); memcpy(rh, s, 32); }
                else                  { memcpy(l, s, 32); memcpy(rh, cur_d[i], 32); }
                i += 1u;
            }
            nxt_i[ncnt] = idx >> 1; p1_parent_scalar(l, rh, nxt_d[ncnt]); ncnt++;
        }
        memcpy(cur_i, nxt_i, (size_t)ncnt * sizeof(uint32_t));
        memcpy(cur_d, nxt_d, (size_t)ncnt * 32u);
        cnt = ncnt;
    }
    return (cnt == 1u && memcmp(cur_d[0], exp_root, 32) == 0);
}

static inline int m_rs_n_scalars(int rs_mode) { return (rs_mode == 4) ? 7 : (rs_mode == 3 ? 13 : 128); }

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

/* Serialize complete proof into exact lossless canonical byte buffer! */
static size_t m_serialize_lossless(const m_proof_t *pf, const p1_mem_t *m, uint8_t *buf, size_t cap) {
    m_w_t w = { buf, cap, 0, 0 };
    mithril_canonical_hdr_t hdr = m_make_canonical_hdr(pf->n_queries, pf->pow_bits, pf->wl_mode, pf->rs_mode);
    mw_put(&w, &hdr, sizeof(hdr));
    mw_put(&w, &pf->pow_nonce, sizeof(uint64_t));
    mw_put(&w, pf->commit_root, 32);
    mw_put(&w, pf->zc_q0, sizeof(pf->zc_q0)); mw_put(&w, pf->zc_qinf, sizeof(pf->zc_qinf));
    mw_put(&w, pf->U_claim, sizeof(pf->U_claim));
    mw_put(&w, pf->rs_data, (size_t)m_rs_n_scalars(pf->rs_mode) * sizeof(p1_fe_t));
    /* Recoverable WSC & FSC: transmit s0 & s2 ONLY (verifier reconstructs s1 = claim + s0!) */
    mw_put(&w, pf->wsc_s0, sizeof(pf->wsc_s0)); mw_put(&w, pf->wsc_s2, sizeof(pf->wsc_s2));
    mw_put(&w, pf->t_claim, sizeof(pf->t_claim));
    mw_put(&w, pf->fsc_s0, sizeof(pf->fsc_s0)); mw_put(&w, pf->fsc_s2, sizeof(pf->fsc_s2));
    mw_put(&w, pf->fri_roots, sizeof(pf->fri_roots));
    /* Terminal F_final as 32 RS coefficients (saves 3,072 B!) */
    p1_fe_t coeffs[M_K_FINAL];
    if (!m_ffinal_to_coeffs(pf->F_final, coeffs)) {
        /* Fallback flag 0 if corrupted/tampered F_final isn't low-degree -> emit raw 128 evals */
        uint8_t flag = 0; mw_put(&w, &flag, 1); mw_put(&w, pf->F_final, sizeof(pf->F_final));
    } else {
        uint8_t flag = 1; mw_put(&w, &flag, 1); mw_put(&w, coeffs, sizeof(coeffs));
    }
    /* Deduplicated unique leaf0 values + dedup Merkle multiproof for tree0 */
    uint32_t raw_q[MAX_QUERIES], u0[MAX_QUERIES];
    for (int qi = 0; qi < pf->n_queries; qi++) raw_q[qi] = pf->queries[qi].leaf_idx0;
    uint32_t nu0 = m_dedup_sort(raw_q, pf->n_queries, u0);
    for (uint32_t u = 0; u < nu0; u++) {
        int found = -1;
        for (int qi = 0; qi < pf->n_queries; qi++) if (pf->queries[qi].leaf_idx0 == u0[u]) { found = qi; break; }
        mw_put(&w, pf->queries[found].leaf0, sizeof(pf->queries[found].leaf0));
    }
    m_mp_encode(u0, nu0, LOG_RS - 1, m->tree0, N_LEAVES0, &w);

    /* Inherited FRI siblings (ONLY non-inherited slots in unique groups!) + dedup FRI multiproofs */
    uint32_t prev_u[MAX_QUERIES]; uint32_t prev_nu = nu0;
    memcpy(prev_u, u0, (size_t)nu0 * sizeof(uint32_t));
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
        uint32_t grps_raw[MAX_QUERIES], ug[MAX_QUERIES];
        for (uint32_t i = 0; i < prev_nu; i++) grps_raw[i] = prev_u[i] >> 2;
        uint32_t nug = m_dedup_sort(grps_raw, (int)prev_nu, ug);
        for (uint32_t u = 0; u < nug; u++) {
            uint32_t grp = ug[u];
            uint8_t inh_mask = 0;
            for (uint32_t i = 0; i < prev_nu; i++) if ((prev_u[i] >> 2) == grp) inh_mask |= (uint8_t)(1u << (prev_u[i] & 3u));
            /* Emit ONLY the non-inherited slots of group `grp`! */
            for (uint32_t pos = 0; pos < 4u; pos++)
                if (!((inh_mask >> pos) & 1u)) mw_put(&w, &m->F_buf[2*r + 1][4u*grp + pos], sizeof(p1_fe_t));
        }
        m_mp_encode(ug, nug, P1_FRI_DEPTH[r], m->fri_trees[r], P1_FRI_N_LEAVES[r], &w);
        memcpy(prev_u, ug, (size_t)nug * sizeof(uint32_t)); prev_nu = nug;
    }
    return w.err ? 0 : w.pos;
}

/* ==================== 7. COMPLETE INTEGRATED PROVER ==================== */
typedef struct {
    double s1, s2_top, s2_exch, s2_bot, s2, s3a, s4_o1, s4_br, s4_lut, s4_o2, s4_wsc, s4, s5, ser, total;
} m_prof_t;

typedef struct { const m_bailey_t *b; m_proof_t *pf; } m_bqeval_ctx_t;
static void m_bailey_qeval_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    m_bqeval_ctx_t *ctx = (m_bqeval_ctx_t *)vctx;
    int nq = ctx->pf->n_queries;
    for (int qi = tid; qi < nq; qi += nt) {
        p1_query_t *qr = &ctx->pf->queries[qi];
        uint32_t idx0 = qr->leaf_idx0; int w = (idx0 >= UF_HALF_L0) ? 1 : 0;
        uint32_t loc = idx0 - (uint32_t)w * UF_HALF_L0;
        gfni_tw_t tw = g_gfni_tw[0][idx0];
        __m512i vw0=_mm512_set1_epi8((char)tw.w0),vwc=_mm512_set1_epi8((char)tw.w1c),vw1=_mm512_set1_epi8((char)tw.w1),vws=_mm512_set1_epi8((char)tw.wsum);
        for (int c = 0; c < P1_N_CHUNKS; c++) {
            (void)w; (void)loc;
            __m512i u0l=ctx->b->H_lo[0][c][idx0], u0h=ctx->b->H_hi[0][c][idx0];
            __m512i u1l=ctx->b->H_lo[1][c][idx0], u1h=ctx->b->H_hi[1][c][idx0];
            gfni_bfly_64x(&u0l, &u0h, &u1l, &u1h, vw0, vwc, vw1, vws);
            _mm512_storeu_si512(qr->leaf0[c][0], u0l); _mm512_storeu_si512(qr->leaf0[c][0]+64, u0h);
            _mm512_storeu_si512(qr->leaf0[c][1], u1l); _mm512_storeu_si512(qr->leaf0[c][1]+64, u1h);
        }
    }
}

static size_t m_prove_and_serialize(
    ccd_pool_t *pool, p1_mem_t *m, m_bailey_t *bailey,
    int use_bailey, int wl_mode, int rs_mode, int n_queries, int pow_bits,
    p1_mut_fn mut_fn, void *mut_ctx,
    m_proof_t *pf, uint8_t *wire_buf, size_t wire_cap, m_prof_t *pr
) {
    double t0 = now_sec();
    int nt = pool->n_threads;
    memset(pf, 0, sizeof(*pf)); if (pr) memset(pr, 0, sizeof(*pr));
    pf->n_queries = n_queries; pf->pow_bits = pow_bits; pf->wl_mode = wl_mode; pf->rs_mode = rs_mode;

    /* Stage 1: Witness */
    p1_wit_ctx_t wctx = { m->inputs, m->X_bytes, m->Y_bytes, { m->polys[0], m->polys[1], m->polys[2] } };
    pool_run(pool, p1_stage1_worker, &wctx);
    if (mut_fn) mut_fn(m, mut_ctx);
    double t1 = now_sec();

    /* Stage 2: Local/Monolithic OR UltraFold-Bailey 2x8 */
    double ts2_top = t1, ts2_ex = t1;
    if (!use_bailey) {
        p1_split_ctx_t sp; for (int p=0;p<N_POLYS;p++) sp.polys[p]=m->polys[p];
        for (int c=0;c<P1_N_CHUNKS;c++){sp.polys_lo[c]=m->polys_lo[c];sp.polys_hi[c]=m->polys_hi[c];}
        pool_run(pool, p1_split_polys_worker, &sp);
        p1_commit_ctx_t cc; for (int c=0;c<P1_N_CHUNKS;c++){cc.polys_lo[c]=m->polys_lo[c];cc.polys_hi[c]=m->polys_hi[c];}
        cc.tree0 = m->tree0; cc.chunk_roots = NULL;
        pool_run(pool, p1_commit_worker, &cc);
    } else {
        m_bsplit_ctx_t bs = { { m->polys[0], m->polys[1], m->polys[2] }, bailey };
        pool_run(pool, m_bailey_split_worker, &bs);
        pool_run(pool, m_bailey_top_worker, bailey);
        ts2_top = now_sec();
        /* zero-copy direct peer read */
        ts2_ex = now_sec();
        m_bbot_ctx_t bc = { bailey, m->tree0 };
        pool_run(pool, m_bailey_bot_worker, &bc);
    }
    for (uint32_t lv = (uint32_t)(P1_N_COSETS >> 1); lv >= 1; lv >>= 1)
        for (uint32_t i = 0; i < lv; i++)
            p1_parent_scalar(m->tree0[2*(lv+i)], m->tree0[2*(lv+i)+1], m->tree0[lv+i]);
    memcpy(pf->commit_root, m->tree0[1], 32);
    double t2 = now_sec();

    /* Stage 3A: Two-Channel Raw-x Projected-Residual (R0-R12 J_i/G_i + Choice III + R13+ K_carry!) */
    qrom_fs_t fs; qrom_fs_init(&fs, "MITHRIL-CPU-FINAL-V2");
    mithril_canonical_hdr_t chdr = m_make_canonical_hdr(n_queries, pow_bits, wl_mode, rs_mode);
    qrom_fs_absorb(&fs, &chdr, sizeof(chdr)); qrom_fs_absorb(&fs, pf->commit_root, 32);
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
        int K = 1 << rk; p1_fe_t ef[32]; gf128_t efl[32], efh[32]; p1_build_eq_lsb(z_zc, rk, ef);
        for (int i=0;i<K;i++){efl[i]=ef[i].lo; efh[i]=ef[i].hi;}
        sc->X_bytes=m->X_bytes; sc->Y_bytes=m->Y_bytes; sc->wh_j=wh_j; sc->rk=rk;
        sc->Ul_out=m->X_al; sc->Uh_out=m->X_ah; sc->Vl_out=m->Y_al; sc->Vh_out=m->Y_ah;
        m_build_vpshufb_map_lut(efl, K, g_m_map_x, sc->lutU_ll, sc->lutU_hl);
        m_build_vpshufb_map_lut(efh, K, g_m_map_x, sc->lutU_lh, sc->lutU_hh);
        m_build_vpshufb_map_lut(efl, K, g_m_map_V, sc->lutV_ll, sc->lutV_hl);
        m_build_vpshufb_map_lut(efh, K, g_m_map_V, sc->lutV_lh, sc->lutV_hh);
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
    p1_fe_t *U_hi = (p1_fe_t *)p1_alloc64((size_t)(N_ROUNDS * P1_N_HH) * sizeof(p1_fe_t));
    p1_fe_t *V_hi = (p1_fe_t *)p1_alloc64((size_t)(N_ROUNDS * P1_N_HH) * sizeof(p1_fe_t));
    p1_fe_t *eq_rh = (p1_fe_t *)p1_alloc64((size_t)P1_N_HH * sizeof(p1_fe_t));
    p1_fe_t z12 = z_zc[12];
    for (int r = 0; r < N_ROUNDS; r++) {
        const gf128_t *ucl_r=Ucl+(size_t)r*(2u*P1_N_HH), *uch_r=Uch+(size_t)r*(2u*P1_N_HH);
        const gf128_t *vcl_r=Vcl+(size_t)r*(2u*P1_N_HH), *vch_r=Vch+(size_t)r*(2u*P1_N_HH);
        for (uint32_t H = 0; H < P1_N_HH; H++) {
            p1_fe_t u0={ucl_r[2*H],uch_r[2*H]}, u1={ucl_r[2*H+1],uch_r[2*H+1]};
            p1_fe_t v0={vcl_r[2*H],vch_r[2*H]}, v1={vcl_r[2*H+1],vch_r[2*H+1]};
            U_hi[(size_t)r*P1_N_HH+H] = p1_add(u0, p1_mul(z12, p1_add(u0, u1)));
            V_hi[(size_t)r*P1_N_HH+H] = p1_add(v0, p1_mul(z12, p1_add(v0, v1)));
        }
    }
    p1_fe_t K_carry = p1_one();
    uint32_t cur_H = P1_N_HH;
    for (int rk = 13; rk < LOG_ZC; rk++) {
        int rem = (LOG_ZC - 1) - rk, use_alt = p1_eq(r_zc[rk], p1_zero());
        if (rem == 0) eq_rh[0] = p1_one(); else p1_build_eq_lsb(r_zc + rk + 1, rem, eq_rh);
        uint32_t half = cur_H >> 1;
        p1_fe_t q0 = p1_zero(), qinf = p1_zero();
        for (int r = 0; r < N_ROUNDS; r++) {
            p1_fe_t *Ur = U_hi + (size_t)r * P1_N_HH, *Vr = V_hi + (size_t)r * P1_N_HH;
            p1_fe_t s0 = p1_zero(), sinf = p1_zero();
            for (uint32_t h = 0; h < half; h++) {
                p1_fe_t u0=Ur[2*h], u1=Ur[2*h+1], v0=Vr[2*h], v1=Vr[2*h+1];
                p1_fe_t ue=use_alt?u1:u0, ve=use_alt?v1:v0;
                s0   = p1_add(s0,   p1_mul(eq_rh[h], p1_mul(ue, ve)));
                sinf = p1_add(sinf, p1_mul(eq_rh[h], p1_mul(p1_add(u0,u1), p1_add(v0,v1))));
            }
            q0 = p1_add(q0, p1_mul(gam[r], s0)); qinf = p1_add(qinf, p1_mul(gam[r], sinf));
        }
        pf->zc_q0[rk] = q0; pf->zc_qinf[rk] = qinf;
        p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        p1_fe_t z = p1_fs_squeeze(&fs, 100u + (uint32_t)rk); z_zc[rk] = z;
        K_carry = p1_mul(K_carry, use_alt ? p1_add(p1_one(), z) : p1_mul(z, p1_inv(r_zc[rk])));
        for (int r = 0; r < N_ROUNDS; r++) {
            p1_fe_t *Ur = U_hi + (size_t)r * P1_N_HH, *Vr = V_hi + (size_t)r * P1_N_HH;
            for (uint32_t h = 0; h < half; h++) {
                Ur[h] = p1_add(Ur[2*h], p1_mul(z, p1_add(Ur[2*h], Ur[2*h+1])));
                Vr[h] = p1_add(Vr[2*h], p1_mul(z, p1_add(Vr[2*h], Vr[2*h+1])));
            }
        }
        cur_H = half;
    }
    for (int r = 0; r < N_ROUNDS; r++) pf->U_claim[r] = U_hi[(size_t)r * P1_N_HH];
    free(eq_rh); free(V_hi); free(U_hi);
    qrom_fs_absorb(&fs, pf->U_claim, sizeof(pf->U_claim));
    double t3 = now_sec();

    /* ==================== STAGE 4: SINGLE-PASS O1 + FAST BRIDGE + 7R/RADIX/LEGACY + PARALLEL LUT + O2 + WSC ==================== */
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t kappa_l = (wl_mode != 0) ? p1_fs_squeeze(&fs, 205) : p1_zero();
    p1_fe_t tau_l   = (wl_mode != 0) ? p1_fs_squeeze(&fs, 206) : p1_zero();
    m_s4_weights_t *W = (m_s4_weights_t *)p1_alloc64(sizeof(m_s4_weights_t));
    p1_fe_t pub_const, w_pub_unsc;
    m_build_s4_weights(wl_mode, eta, kappa_l, tau_l, gam, pf->U_claim, K_carry, z_zc, r_zc, W, &pub_const, &w_pub_unsc);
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
    pool_run(pool, m_o1_worker, o1c);
    p1_fe_t d_part[128];
    p1_fe_t ep10 = p1_one(); for (int k = 0; k < 10; k++) ep10 = p1_mul(ep10, eta);
    p1_fe_t dK = p1_mul(ep10, K_carry);
    for (int u = 0; u < 128; u++) {
        p1_fe_t sv = p1_zero(); for (int t = 0; t < nt; t++) sv = p1_add(sv, o1c->partial_s[t][u]);
        d_part[u] = p1_add(sv, p1_mul(dK, p1_add(W_l_proj[u], w_pub_unsc)));
    }
    free(o1c); free(W_az);
    double ts4_o1 = now_sec();

    double ts4_br = ts4_o1, ts4_lut = ts4_o1;
    if (rs_mode == 0) {
        memcpy(pf->rs_data, d_part, 128 * sizeof(p1_fe_t));
        qrom_fs_absorb(&fs, pf->rs_data, 128 * sizeof(p1_fe_t));
        p1_fe_t alpha = p1_fs_squeeze(&fs, 210), cf[256], cur = p1_one();
        for (int k = 0; k < 256; k++) { cf[k] = cur; cur = p1_mul(cur, alpha); }
        ts4_br = now_sec();
        m_lut_ctx_t lc0 = { cf, 0, m->fb }; pool_run(pool, m_lut_worker, &lc0);
        ts4_lut = now_sec();
    } else {
        static const int g4[7] = {2,2,2,2,2,2,2}, g3[3] = {4,4,8};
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
                p1_fe_t gp2[16]; gp2[0] = p1_one(); for (int j=1;j<g;j++) gp2[j]=p1_mul(gp2[j-1],gr);
                for (int j = 1; j < g; j++) {
                    p1_fe_t sig_g[64], cur = m_sigma_pow(gp2[j], 256 - (b - 1));
                    for (int s=0;s<b;s++){sig_g[(b-1)-s]=cur; cur=p1_sq(cur);}
                    for (int k=0;k<b;k++) U[k] = p1_add(U[k], p1_mul(sig_g[k], U[j*b + k]));
                }
            }
            cur_n = b;
        }
        p1_fe_t c_coeff[128], M_k[128]; m_build_c_rs(rs_mode, gam_st, c_coeff);
        for (int k = 0; k < 128; k++) M_k[k] = p1_mul(c_coeff[k], s_g[k]);
        ts4_br = now_sec();
        m_lut_ctx_t lc0 = { M_k, 1, m->fb }; pool_run(pool, m_lut_worker, &lc0);
        ts4_lut = now_sec();
    }

    /* O2 + WSC Round 0 */
    m_o2_ctx_t o2 = {
        wl_mode, { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, Wpr_l, Wpr_h,
        Wlm0_l, Wlm0_h, Wlm1_l, Wlm1_h, Wlo_l, Wlo_h, W->eq_hh_z, W->eq_hh_r, W->eq_lM0, W->eq_lM1, W->eq_lO, m->fb,
        { m->Tl_a[0], m->Tl_a[1], m->Tl_a[2] }, { m->El_a[0], m->El_a[1], m->El_a[2] }, { m->Eh_a[0], m->Eh_a[1], m->Eh_a[2] }
    };
    pool_run(pool, m_o2_worker, &o2);
    p1_fe_t s0 = p1_zero(), s1 = p1_zero(), s2 = p1_zero();
    for (int t = 0; t < nt; t++) { s0=p1_add(s0,o2.p_s0[t]); s1=p1_add(s1,o2.p_s1[t]); s2=p1_add(s2,o2.p_s2[t]); }
    double ts4_o2 = now_sec();

    pf->wsc_s0[0] = s0; pf->wsc_s1[0] = s1; pf->wsc_s2[0] = s2;
    p1_fe_t z_open[LOG_OUTER];
    p1_fe_t wsc_claim = p1_add(s0, s1);
    { p1_fe_t msg[3]={s0,s1,s2}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_open[0]=p1_fs_squeeze(&fs,300); }
    { p1_fe_t z = z_open[0]; wsc_claim = p1_add(s0, p1_add(p1_mul(z, p1_add(wsc_claim, s2)), p1_mul(p1_sq(z), s2))); }

#if 0 /* fold2 wash vs fold1 */
    /* Zero-store R1 + Fused 4->1 R2 (64K+): writes ONLY N_OUTER/4 (50 MB -> fits in 64 MiB L3!) */
    uint32_t cur_n = N_OUTER >> 2;
    {
        m_o2_fold1_ctx_t f1 = {
            wl_mode, { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, Wpr_l, Wpr_h,
            Wlm0_l, Wlm0_h, Wlm1_l, Wlm1_h, Wlo_l, Wlo_h, W->eq_hh_z, W->eq_hh_r, W->eq_lM0, W->eq_lM1, W->eq_lO, m->fb,
            z_open[0], { NULL, NULL, NULL }, { NULL, NULL, NULL }, { NULL, NULL, NULL }, { NULL, NULL, NULL }
        };
        pool_run(pool, m_o2_fold1_nostore_worker, &f1);
        s0 = s2 = p1_zero();
        for (int t = 0; t < nt; t++) { s0 = p1_add(s0, f1.p_s0[t]); s2 = p1_add(s2, f1.p_s2[t]); }
        s1 = p1_add(wsc_claim, s0);
        pf->wsc_s0[1] = s0; pf->wsc_s1[1] = s1; pf->wsc_s2[1] = s2;
        p1_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg)); z_open[1] = p1_fs_squeeze(&fs, 301u);
        { p1_fe_t z = z_open[1]; wsc_claim = p1_add(s0, p1_add(p1_mul(z, p1_add(wsc_claim, s2)), p1_mul(p1_sq(z), s2))); }
    }
    {
        m_o2_fold2_ctx_t f2 = {
            wl_mode, { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, Wpr_l, Wpr_h,
            Wlm0_l, Wlm0_h, Wlm1_l, Wlm1_h, Wlo_l, Wlo_h, W->eq_hh_z, W->eq_hh_r, W->eq_lM0, W->eq_lM1, W->eq_lO, m->fb,
            z_open[0], z_open[1],
            { m->Tl_a[0], m->Tl_a[1], m->Tl_a[2] }, { m->Th_a[0], m->Th_a[1], m->Th_a[2] },
            { m->El_a[0], m->El_a[1], m->El_a[2] }, { m->Eh_a[0], m->Eh_a[1], m->Eh_a[2] }
        };
        pool_run(pool, m_o2_fold2_worker, &f2);
        s0 = s2 = p1_zero();
        for (int t = 0; t < nt; t++) { s0 = p1_add(s0, f2.p_s0[t]); s2 = p1_add(s2, f2.p_s2[t]); }
        s1 = p1_add(wsc_claim, s0);
        pf->wsc_s0[2] = s0; pf->wsc_s1[2] = s1; pf->wsc_s2[2] = s2;
        p1_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg)); z_open[2] = p1_fs_squeeze(&fs, 302u);
        { p1_fe_t z = z_open[2]; wsc_claim = p1_add(s0, p1_add(p1_mul(z, p1_add(wsc_claim, s2)), p1_mul(p1_sq(z), s2))); }
    }
    free(Wpr_l); free(Wpr_h); free(W);

    gf128_t *Tcl[3]={m->Tl_a[0],m->Tl_a[1],m->Tl_a[2]}, *Tch[3]={m->Th_a[0],m->Th_a[1],m->Th_a[2]};
    gf128_t *Tnl[3]={m->Tl_b[0],m->Tl_b[1],m->Tl_b[2]}, *Tnh[3]={m->Th_b[0],m->Th_b[1],m->Th_b[2]};
    gf128_t *Ecl[3]={m->El_a[0],m->El_a[1],m->El_a[2]}, *Ech[3]={m->Eh_a[0],m->Eh_a[1],m->Eh_a[2]};
    gf128_t *Enl[3]={m->El_b[0],m->El_b[1],m->El_b[2]}, *Enh[3]={m->Eh_b[0],m->Eh_b[1],m->Eh_b[2]};
    for (int r = 3; r < LOG_OUTER; r++) {
#else
    /* Fused on-the-fly WSC Round 1: reads polys (L3) + Wpz/Wpr (L2), writes N_OUTER/2 directly to *_b! */
    uint32_t cur_n = N_OUTER >> 1;
    {
        m_o2_fold1_ctx_t f1 = {
            wl_mode, { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, Wpr_l, Wpr_h,
            Wlm0_l, Wlm0_h, Wlm1_l, Wlm1_h, Wlo_l, Wlo_h, W->eq_hh_z, W->eq_hh_r, W->eq_lM0, W->eq_lM1, W->eq_lO, m->fb,
            z_open[0],
            { (1==LOG_INTERLEAVE)?m->T_row_l[0]:m->Tl_b[0], (1==LOG_INTERLEAVE)?m->T_row_l[1]:m->Tl_b[1], (1==LOG_INTERLEAVE)?m->T_row_l[2]:m->Tl_b[2] },
            { (1==LOG_INTERLEAVE)?m->T_row_h[0]:m->Th_b[0], (1==LOG_INTERLEAVE)?m->T_row_h[1]:m->Th_b[1], (1==LOG_INTERLEAVE)?m->T_row_h[2]:m->Th_b[2] },
            { m->El_b[0], m->El_b[1], m->El_b[2] }, { m->Eh_b[0], m->Eh_b[1], m->Eh_b[2] }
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
#endif
        cur_n >>= 1;
        gf128_t *Tdl[3]={(r==LOG_INTERLEAVE)?m->T_row_l[0]:Tnl[0],(r==LOG_INTERLEAVE)?m->T_row_l[1]:Tnl[1],(r==LOG_INTERLEAVE)?m->T_row_l[2]:Tnl[2]};
        gf128_t *Tdh[3]={(r==LOG_INTERLEAVE)?m->T_row_h[0]:Tnh[0],(r==LOG_INTERLEAVE)?m->T_row_h[1]:Tnh[1],(r==LOG_INTERLEAVE)?m->T_row_h[2]:Tnh[2]};
        p1_sc_ctx_t scc = { .n_polys=N_POLYS, .t_is_base=(r==1), .n_out=cur_n, .ch=z_open[r-1] };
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

    /* ==================== STAGE 5: FRI-4 + PoW + QUERIES (O(1) BAILEY LEAF0!) ==================== */
    p1_fe_t lam_f=p1_fs_squeeze(&fs,400), lam2_f=p1_sq(lam_f);
    p1_fe_t *eq_col=(p1_fe_t *)p1_alloc64((size_t)N_K*sizeof(p1_fe_t)); p1_build_eq_lsb(z_open+LOG_INTERLEAVE,LOG_K,eq_col);
    s0=s1=s2=p1_zero();
    for(uint32_t j=0;j<N_K;j+=2){p1_fe_t tv[2],ev[2];for(uint32_t s=0;s<2;s++){uint32_t i=j+s;p1_fe_t p0v={m->T_row_l[0][i],m->T_row_h[0][i]},p1v={m->T_row_l[1][i],m->T_row_h[1][i]},p2v={m->T_row_l[2][i],m->T_row_h[2][i]};tv[s]=p1_add(p0v,p1_add(p1_mul(lam_f,p1v),p1_mul(lam2_f,p2v)));ev[s]=eq_col[i];m->Tfl_a[i]=tv[s].lo;m->Tfh_a[i]=tv[s].hi;m->Efl_a[i]=ev[s].lo;m->Efh_a[i]=ev[s].hi;}s0=p1_add(s0,p1_mul(tv[0],ev[0]));s1=p1_add(s1,p1_mul(tv[1],ev[1]));s2=p1_add(s2,p1_mul(p1_add(tv[0],tv[1]),p1_add(ev[0],ev[1])));}
    free(eq_col); pf->fsc_s0[0]=s0; pf->fsc_s1[0]=s1; pf->fsc_s2[0]=s2;
    p1_f0_ntt_ctx_t fc={m->Tfl_a,m->Tfh_a,m->F_buf[0]}; pool_run(pool,p1_f0_ntt_worker,&fc);
    gf128_t *Tfcl=m->Tfl_a,*Tfch=m->Tfh_a,*Tfnl=m->Tfl_b,*Tfnh=m->Tfh_b,*Efcl=m->Efl_a,*Efch=m->Efh_a,*Efnl=m->Efl_b,*Efnh=m->Efh_b;
    uint32_t fcur=N_K; int fri_r=0;
    for(int i=0;i<LOG_K;i++){
        p1_fe_t msg[3]={pf->fsc_s0[i],pf->fsc_s1[i],pf->fsc_s2[i]}; qrom_fs_absorb(&fs,msg,sizeof(msg));
        p1_fe_t zi=p1_fs_squeeze(&fs,500u+(uint32_t)i); uint32_t fnout=N_RS>>(i+1);
        p1_fri_fold_ctx_t ffc={m->F_buf[i],m->F_buf[i+1],fnout,i,zi};
        if(fnout>=(uint32_t)(nt*16)) pool_run(pool,p1_fri_fold_worker,&ffc); else p1_fri_fold_worker(0,1,&ffc,NULL);
        if((i%2==0)&&fri_r<FRI_COMMIT_ROUNDS){
            uint32_t nl=fnout>>2; p1_fri_mc_ctx_t mc={m->F_buf[i+1],m->fri_trees[fri_r],nl}; pool_run(pool,p1_fri_mc_worker,&mc);
            for(uint32_t lv=(uint32_t)(nt>>1);lv>=1;lv>>=1) for(uint32_t k=0;k<lv;k++) p1_parent_scalar(m->fri_trees[fri_r][2*(lv+k)],m->fri_trees[fri_r][2*(lv+k)+1],m->fri_trees[fri_r][lv+k]);
            memcpy(pf->fri_roots[fri_r],m->fri_trees[fri_r][1],32); qrom_fs_absorb(&fs,pf->fri_roots[fri_r],32); fri_r++;
        }
        if(i+1<LOG_K){
            fcur>>=1; p1_sc_ctx_t fsc={.n_polys=1,.t_is_base=0,.n_out=fcur,.ch=zi};
            fsc.T_lo_in[0]=Tfcl;fsc.T_hi_in[0]=Tfch;fsc.E_lo_in[0]=Efcl;fsc.E_hi_in[0]=Efch;fsc.T_lo_out[0]=Tfnl;fsc.T_hi_out[0]=Tfnh;fsc.E_lo_out[0]=Efnl;fsc.E_hi_out[0]=Efnh;
            s0=s1=s2=p1_zero();
            if(fcur>=(uint32_t)(nt*8)){pool_run(pool,p1_sc_worker,&fsc);for(int t=0;t<nt;t++){s0=p1_add(s0,fsc.p_s0[t]);s1=p1_add(s1,fsc.p_s1[t]);s2=p1_add(s2,fsc.p_s2[t]);}}
            else{p1_sc_worker(0,1,&fsc,NULL);s0=fsc.p_s0[0];s1=fsc.p_s1[0];s2=fsc.p_s2[0];}
            pf->fsc_s0[i+1]=s0;pf->fsc_s1[i+1]=s1;pf->fsc_s2[i+1]=s2;
            gf128_t *t;t=Tfcl;Tfcl=Tfnl;Tfnl=t;t=Tfch;Tfch=Tfnh;Tfnh=t;t=Efcl;Efcl=Efnl;Efnl=t;t=Efch;Efch=Efnh;Efnh=t;
        }
    }
    memcpy(pf->F_final,m->F_buf[9],sizeof(pf->F_final)); qrom_fs_absorb(&fs,pf->F_final,sizeof(pf->F_final));
    if (pow_bits > 0) {
        p1_pow_ctx_t pc; memcpy(pc.fs_rate, fs.st, 32); pc.pow_bits = pow_bits;
        atomic_store(&pc.found, 0); pc.winner_nonce = 0; pool_run(pool, p1_pow_worker, &pc);
        pf->pow_nonce = pc.winner_nonce; qrom_fs_absorb(&fs, &pf->pow_nonce, sizeof(uint64_t));
    } else pf->pow_nonce = 0;
    for (int qi = 0; qi < n_queries; qi++) pf->queries[qi].leaf_idx0 = qrom_fs_squeeze_u32(&fs, 1000u+(uint32_t)qi) & (N_LEAVES0 - 1u);
    if (!use_bailey) {
        p1_proof_t *tmp_q = (p1_proof_t *)calloc(1, sizeof(p1_proof_t)); tmp_q->n_queries = n_queries;
        for (int qi = 0; qi < n_queries; qi++) tmp_q->queries[qi].leaf_idx0 = pf->queries[qi].leaf_idx0;
        p1_qeval_ctx_t qe; for (int c=0;c<P1_N_CHUNKS;c++){qe.polys_lo[c]=m->polys_lo[c];qe.polys_hi[c]=m->polys_hi[c];} qe.pf = tmp_q;
        pool_run(pool, p1_qeval_worker, &qe);
        for (int qi = 0; qi < n_queries; qi++) memcpy(pf->queries[qi].leaf0, tmp_q->queries[qi].leaf0, sizeof(pf->queries[qi].leaf0));
        free(tmp_q);
    } else {
        m_bqeval_ctx_t bqe = { bailey, pf }; pool_run(pool, m_bailey_qeval_worker, &bqe);
    }
    double t5 = now_sec();
    size_t wlen = m_serialize_lossless(pf, m, wire_buf, wire_cap);
    double t6 = now_sec();
    if (pr) {
        pr->s1=(t1-t0)*1e3; pr->s2_top=(ts2_top-t1)*1e3; pr->s2_exch=(ts2_ex-ts2_top)*1e3; pr->s2_bot=(t2-ts2_ex)*1e3; pr->s2=(t2-t1)*1e3;
        pr->s3a=(t3-t2)*1e3; pr->s4_o1=(ts4_o1-t3)*1e3; pr->s4_br=(ts4_br-ts4_o1)*1e3; pr->s4_lut=(ts4_lut-ts4_br)*1e3;
        pr->s4_o2=(ts4_o2-ts4_lut)*1e3; pr->s4_wsc=(t4-ts4_o2)*1e3; pr->s4=(t4-t3)*1e3;
        pr->s5=(t5-t4)*1e3; pr->ser=(t6-t5)*1e3; pr->total=(t6-t0)*1e3;
    }
    return wlen;
}

/* ==================== 8. INTEGRATED 1-CORE LOSSLESS VERIFIER-DECODER ==================== */
typedef struct { double v_decode_hdr, v_rs_frob, v_fri_mp, total; } m_vprof_t;

static int m_verify_lossless(
    const uint8_t *wire, size_t wire_len,
    const mithril_protocol_profile_t *prof,
    int *err_code, m_vprof_t *vp
) {
    double tv0 = now_sec();
    m_r_t r = { wire, wire_len, 0, 0 };
    mithril_canonical_hdr_t hdr; uint64_t pow_nonce; uint8_t commit_root[32];
    if (!mr_get(&r, &hdr, sizeof(hdr)) || !mr_get(&r, &pow_nonce, 8) || !mr_get(&r, commit_root, 32)) { *err_code = 101; return 0; }
    /* Enforce caller's complete canonical security profile BEFORE decoding the proof body! */
    if (!mithril_profile_validate_hdr(&hdr, prof, err_code)) return 0;
    int n_queries=(int)hdr.n_queries, pow_bits=(int)hdr.pow_bits, wl_mode=(int)hdr.wl_mode, rs_mode=(int)hdr.rs_mode;

    p1_fe_t zc_q0[LOG_ZC], zc_qinf[LOG_ZC], U_claim[N_ROUNDS], rs_data[128];
    p1_fe_t wsc_s0[LOG_OUTER], wsc_s2[LOG_OUTER], t_claim[N_POLYS], fsc_s0[LOG_K], fsc_s2[LOG_K];
    uint8_t fri_roots[FRI_COMMIT_ROUNDS][32]; p1_fe_t F_final[M_N_FINAL];
    if (!mr_get(&r, zc_q0, sizeof(zc_q0)) || !mr_get(&r, zc_qinf, sizeof(zc_qinf)) || !mr_get(&r, U_claim, sizeof(U_claim)) ||
        !mr_get(&r, rs_data, (size_t)m_rs_n_scalars(rs_mode)*sizeof(p1_fe_t)) ||
        !mr_get(&r, wsc_s0, sizeof(wsc_s0)) || !mr_get(&r, wsc_s2, sizeof(wsc_s2)) || !mr_get(&r, t_claim, sizeof(t_claim)) ||
        !mr_get(&r, fsc_s0, sizeof(fsc_s0)) || !mr_get(&r, fsc_s2, sizeof(fsc_s2)) || !mr_get(&r, fri_roots, sizeof(fri_roots))) {
        *err_code = 103; return 0;
    }
    uint8_t ff_flag = 0; if (!mr_get(&r, &ff_flag, 1)) { *err_code = 104; return 0; }
    if (ff_flag == 1) {
        p1_fe_t coeffs[M_K_FINAL]; if (!mr_get(&r, coeffs, sizeof(coeffs))) { *err_code = 105; return 0; }
        m_coeffs_to_ffinal(coeffs, F_final);
    } else {
        if (!mr_get(&r, F_final, sizeof(F_final))) { *err_code = 106; return 0; }
    }

    /* Replay Stage 3A Zerocheck */
    qrom_fs_t fs; qrom_fs_init(&fs, "MITHRIL-CPU-FINAL-V2");
    qrom_fs_absorb(&fs, &hdr, sizeof(hdr)); qrom_fs_absorb(&fs, commit_root, 32);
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

    /* Stage 4: Weights + Ring-Switch + Recoverable WSC + Succinct Frobenius Check */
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
        static const int g4[7] = {2,2,2,2,2,2,2}, g3[3] = {4,4,8};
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
            if (step + 1 < 128) m_apply_frob_128(cgl, cgh, &g_m_frob_sq1);
        }
    }
    p1_fe_t z_open[LOG_OUTER];
    for (int rd = 0; rd < LOG_OUTER; rd++) {
        p1_fe_t s0v = wsc_s0[rd], s2v = wsc_s2[rd], s1v = p1_add(wsc_claim, s0v);
        p1_fe_t msg[3] = { s0v, s1v, s2v }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_open[rd] = p1_fs_squeeze(&fs, 300u + (uint32_t)rd); p1_fe_t z = z_open[rd];
        wsc_claim = p1_add(s0v, p1_add(p1_mul(z, p1_add(wsc_claim, s2v)), p1_mul(p1_sq(z), s2v)));
    }

    /* Succinct 128-step (or 256-step) Frobenius verifier */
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
    /* Factored link-weight verifier state: O(log N) for fixed chains, O(M_N_GRPS) + GF(2)-XOR for arbitrary public masks! */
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

    p1_fe_t E_eval[N_POLYS] = { p1_zero(), p1_zero(), p1_zero() };
    for (int step = 0; step < n_frob_steps; step++) {
        p1_fe_t cf = (rs_mode == 0) ? c_frob[step] : M_k[127 - step];
        p1_fe_t eh_z = p1_one(), eh_r = p1_one(), C1 = p1_one(), Cm1 = p1_zero(), Cmsr = p1_zero();
        p1_fe_t G_all = p1_one();
        for (int j = 0; j < P1_LOG_HH; j++) {
            p1_fe_t tz = p1_add(p1_one(), p1_add(zhz_c[j], z_open[11 + j]));
            eh_z = p1_mul(eh_z, tz);
            if (j < log_grp) G_all = p1_mul(G_all, tz);
            eh_r = p1_mul(eh_r, p1_add(p1_one(), p1_add(zhr_c[j], z_open[11 + j])));
        }
        for (int j = 0; j < 6; j++) C1 = p1_mul(C1, p1_add(p1_one(), p1_add(zc_c[j], z_open[3 + j])));
        for (int c = 0; c < 64; c++) { Cm1 = p1_add(Cm1, p1_mul(eq_oc[c], wm1[c])); Cmsr = p1_add(Cmsr, p1_mul(eq_oc[c], wmsr[c])); }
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
                p1_fe_t sm0 = p1_zero(), so = p1_zero();
                for (int s = 0; s < 15; s++) {
                    sm0 = p1_add(sm0, p1_mul(eq_oh_s[s + 1], tp_c[s]));
                    so  = p1_add(so,  p1_mul(eq_oh_s[s],     tp_c[s]));
                }
                p1_fe_t kG = p1_mul(kap_c, G_all);
                elm0 = p1_mul(kG, sm0); elo = p1_mul(kG, so);
            } else {
                p1_fe_t vg[256];
                for (uint32_t g = 0; g < M_N_GRPS; g++) vg[g] = p1_mul(eq_oh_g[g], eq_grp_c[g]);
                p1_fe_t sm0 = p1_zero(), sm1 = p1_zero(), so = p1_zero();
                for (int s = 0; s < 15; s++) {
                    p1_fe_t gm = p1_zero();
                    for (uint32_t g = 0; g < M_N_GRPS; g++) if (pub_mask[s][g]) gm = p1_add(gm, vg[g]);
                    p1_fe_t tm_m = p1_mul(eq_oh_s[s + 1], tp_c[s]);
                    p1_fe_t tm_o = p1_mul(eq_oh_s[s],     tp_c[s]);
                    sm0 = p1_add(sm0, p1_mul(tm_m, gm));
                    if (wl_mode == 2) so  = p1_add(so,  p1_mul(tm_o, gm));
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
            kap_c = p1_sq(kap_c);
            for (int s = 0; s < 15; s++) tp_c[s] = p1_sq(tp_c[s]);
        }
        for (int s = 0; s < 12; s++) {
            c_b1_z[s]=p1_sq(c_b1_z[s]); c_b1sq_z[s]=p1_sq(c_b1sq_z[s]); c_b1sr_z[s]=p1_sq(c_b1sr_z[s]); c_m1_z[s]=p1_sq(c_m1_z[s]);
            c_b1_r[s]=p1_sq(c_b1_r[s]); c_b1sr_r[s]=p1_sq(c_b1sr_r[s]); c_msr_r[s]=p1_sq(c_msr_r[s]);
        }
        for (int b = 0; b < 8; b++) { b1[b]=p1_sq(b1[b]); b1sq[b]=p1_sq(b1sq[b]); b1sr[b]=p1_sq(b1sr[b]); b2[b]=p1_sq(b2[b]); b2sr[b]=p1_sq(b2sr[b]); }
        for (int c = 0; c < 64; c++) { wm1[c]=p1_sq(wm1[c]); wmsr[c]=p1_sq(wmsr[c]); }
        for (int j = 0; j < 6; j++) zc_c[j] = p1_sq(zc_c[j]);
        for (int j = 0; j < P1_LOG_HH; j++) { zhz_c[j]=p1_sq(zhz_c[j]); zhr_c[j]=p1_sq(zhr_c[j]); }
    }
    p1_fe_t wsc_rhs = p1_zero();
    for (int m = 0; m < N_POLYS; m++) wsc_rhs = p1_add(wsc_rhs, p1_mul(t_claim[m], E_eval[m]));
    if (!p1_eq(wsc_claim, wsc_rhs)) { *err_code = 5; return 0; }
    qrom_fs_absorb(&fs, t_claim, sizeof(t_claim));
    double tv2 = now_sec();

    /* Stage 5: Recoverable FSC + F_final low-degree check + PoW + Deduplicated Merkle Multiproofs & Inherited FRI! */
    p1_fe_t lam_f = p1_fs_squeeze(&fs, 400), lam2_f = p1_sq(lam_f);
    p1_fe_t fsc_claim = p1_add(t_claim[0], p1_add(p1_mul(lam_f, t_claim[1]), p1_mul(lam2_f, t_claim[2])));
    p1_fe_t z_fri[LOG_K]; int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        p1_fe_t s0v = fsc_s0[i], s2v = fsc_s2[i], s1v = p1_add(fsc_claim, s0v);
        p1_fe_t msg[3] = { s0v, s1v, s2v }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_fri[i] = p1_fs_squeeze(&fs, 500u + (uint32_t)i); p1_fe_t z = z_fri[i];
        fsc_claim = p1_add(s0v, p1_add(p1_mul(z, p1_add(fsc_claim, s2v)), p1_mul(p1_sq(z), s2v)));
        if ((i % 2 == 0) && fri_r < FRI_COMMIT_ROUNDS) { qrom_fs_absorb(&fs, fri_roots[fri_r], 32); fri_r++; }
    }
    qrom_fs_absorb(&fs, F_final, sizeof(F_final));
    p1_fe_t eq_col_eval = p1_one();
    for (int i = 0; i < LOG_K; i++) eq_col_eval = p1_mul(eq_col_eval, p1_add(p1_one(), p1_add(z_open[LOG_INTERLEAVE + i], z_fri[i])));
    p1_fe_t f_cur[M_N_FINAL]; memcpy(f_cur, F_final, sizeof(f_cur)); uint32_t fn = M_N_FINAL;
    for (int i = 9; i < LOG_K; i++) { fn >>= 1; for (uint32_t m = 0; m < fn; m++) f_cur[m] = p1_fri_fold_pair(f_cur[2*m], f_cur[2*m+1], i, m, z_fri[i]); }
    for (uint32_t m = 1; m < fn; m++) if (!p1_eq(f_cur[m], f_cur[0])) { *err_code = 7; return 0; }
    if (!p1_eq(fsc_claim, p1_mul(f_cur[0], eq_col_eval))) { *err_code = 8; return 0; }
    if (pow_bits > 0) {
        uint8_t blk[64] __attribute__((aligned(64))); memset(blk, 0, 64);
        memcpy(blk, fs.st, 32); memcpy(blk + 32, &pow_nonce, 8); blk[40] = 0x80;
        uint8_t dig[32]; qrom_hash_64_to_dig(blk, dig); uint64_t h0; memcpy(&h0, dig, 8);
        if ((h0 & ((1ULL << pow_bits) - 1ULL)) != 0) { *err_code = 9; return 0; }
        qrom_fs_absorb(&fs, &pow_nonce, sizeof(uint64_t));
    }

    uint32_t raw_q[MAX_QUERIES], u0[MAX_QUERIES];
    for (int qi = 0; qi < n_queries; qi++) raw_q[qi] = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)qi) & (N_LEAVES0 - 1u);
    uint32_t nu0 = m_dedup_sort(raw_q, n_queries, u0);

    p1_fe_t eq_row[1u << LOG_INTERLEAVE]; p1_build_eq_lsb(z_open, LOG_INTERLEAVE, eq_row);
    p1_fe_t lw[3] = { p1_one(), lam_f, lam2_f };
    uint8_t (*l0_digs)[32] = (uint8_t (*)[32])malloc((size_t)nu0 * 32u);
    p1_fe_t cur_vals[MAX_QUERIES];
    uint8_t *leaf0_tmp = (uint8_t *)malloc((size_t)P1_N_CHUNKS * 256u);
    const int cpm = P1_N_CHUNKS / N_POLYS;
    for (uint32_t u = 0; u < nu0; u++) {
        if (!mr_get(&r, leaf0_tmp, (size_t)P1_N_CHUNKS * 256u)) { free(leaf0_tmp); free(l0_digs); *err_code = 107; return 0; }
        p1_hash_leaf0_scalar((const uint8_t (*)[2][128])leaf0_tmp, l0_digs[u]);
        p1_fe_t f0 = p1_zero(), f1 = p1_zero();
        for (int m = 0; m < N_POLYS; m++) {
            p1_fe_t pm0 = p1_zero(), pm1 = p1_zero();
            for (int sub = 0; sub < cpm; sub++) {
                const uint8_t *ch = leaf0_tmp + (size_t)(m * cpm + sub) * 256u;
                for (int row = 0; row < 8; row++) {
                    uint8_t b0[16], b1[16];
                    for (int k = 0; k < 8; k++) { b0[2*k]=ch[row*8+k]; b0[2*k+1]=ch[64+row*8+k]; b1[2*k]=ch[128+row*8+k]; b1[2*k+1]=ch[192+row*8+k]; }
                    gf128_t e0, e1; _mm_storeu_si128((__m128i*)e0.w, phi_16bytes(b0)); _mm_storeu_si128((__m128i*)e1.w, phi_16bytes(b1));
                    pm0 = p1_add(pm0, p1_mul_base(eq_row[sub*8+row], e0));
                    pm1 = p1_add(pm1, p1_mul_base(eq_row[sub*8+row], e1));
                }
            }
            f0 = p1_add(f0, p1_mul(lw[m], pm0)); f1 = p1_add(f1, p1_mul(lw[m], pm1));
        }
        cur_vals[u] = p1_fri_fold_pair(f0, f1, 0, u0[u], z_fri[0]);
    }
    free(leaf0_tmp);
    if (!m_mp_verify_decode(u0, nu0, l0_digs, LOG_RS - 1, commit_root, &r)) { free(l0_digs); *err_code = 11; return 0; }
    free(l0_digs);

    uint32_t prev_u[MAX_QUERIES]; uint32_t prev_nu = nu0;
    memcpy(prev_u, u0, (size_t)nu0 * sizeof(uint32_t));
    for (int rd = 0; rd < FRI_COMMIT_ROUNDS; rd++) {
        uint32_t grps_raw[MAX_QUERIES], ug[MAX_QUERIES];
        for (uint32_t i = 0; i < prev_nu; i++) grps_raw[i] = prev_u[i] >> 2;
        uint32_t nug = m_dedup_sort(grps_raw, (int)prev_nu, ug);
        uint8_t fl_digs[MAX_QUERIES][32]; p1_fe_t nxt_vals[MAX_QUERIES];
        for (uint32_t u = 0; u < nug; u++) {
            uint32_t grp = ug[u]; p1_fe_t fl[4]; uint8_t inh = 0;
            for (uint32_t i = 0; i < prev_nu; i++)
                if ((prev_u[i] >> 2) == grp) { uint32_t pos = prev_u[i] & 3u; fl[pos] = cur_vals[i]; inh |= (uint8_t)(1u << pos); }
            for (uint32_t pos = 0; pos < 4u; pos++)
                if (!((inh >> pos) & 1u)) { if (!mr_get(&r, &fl[pos], sizeof(p1_fe_t))) { *err_code = 108; return 0; } }
            p1_hash_fri_leaf_scalar(fl, fl_digs[u]);
            p1_fe_t m0 = p1_fri_fold_pair(fl[0], fl[1], 2*rd+1, 2*grp+0, z_fri[2*rd+1]);
            p1_fe_t m1 = p1_fri_fold_pair(fl[2], fl[3], 2*rd+1, 2*grp+1, z_fri[2*rd+1]);
            nxt_vals[u] = p1_fri_fold_pair(m0, m1, 2*rd+2, grp, z_fri[2*rd+2]);
        }
        if (!m_mp_verify_decode(ug, nug, fl_digs, P1_FRI_DEPTH[rd], fri_roots[rd], &r)) { *err_code = 20 + rd; return 0; }
        memcpy(prev_u, ug, (size_t)nug * sizeof(uint32_t)); memcpy(cur_vals, nxt_vals, (size_t)nug * sizeof(p1_fe_t));
        prev_nu = nug;
    }
    for (uint32_t u = 0; u < prev_nu; u++) if (!p1_eq(cur_vals[u], F_final[prev_u[u]])) { *err_code = 30; return 0; }
    if (r.pos != wire_len) { *err_code = 31; return 0; } /* Strict trailing-byte check! */
    double tv3 = now_sec();
    if (vp) { vp->v_decode_hdr=(tv1-tv0)*1e3; vp->v_rs_frob=(tv2-tv1)*1e3; vp->v_fri_mp=(tv3-tv2)*1e3; vp->total=(tv3-tv0)*1e3; }
    *err_code = 0; return 1;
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

static size_t m_live_mem_bytes(int use_bailey, const m_bailey_t *b) {
    /* Exact sum of simultaneously live working-set allocations in p1_mem_t (+ bailey if enabled) */
    size_t sz = (size_t)N_HASHES * 64u                                          /* inputs */
              + 2u * (size_t)N_ROUNDS * 64u * X_STRIDE                          /* X_bytes, Y_bytes */
              + (size_t)N_POLYS * N_BYTES_POLY                                  /* polys[3] */
              + (use_bailey ? b->bytes_alloc : 2u * (size_t)P1_N_CHUNKS * N_K * 64u) /* Stage 2 NTT/Bailey */
              + 2u * (size_t)N_LEAVES0 * 32u                                    /* tree0 */
              + 4u * (size_t)N_ROUNDS * 2u * N_HASHES * 16u                     /* Stage 3A U/V double-buf */
              + (size_t)N_POLYS * 2u * (size_t)N_OUTER * 16u * 3u               /* Stage 4 T/E_lo/E_hi (double-buf ~1.5x) */
              + (size_t)N_RS * 32u * 2u;                                        /* Stage 5 FRI layers + trees */
    return sz;
}

static void m_mut_sbox(p1_mem_t *m, void *ctx) { (void)ctx; m->Y_bytes[3u*64u*X_STRIDE + 17u] ^= 1u; }
static void m_mut_ff(p1_mem_t *m, void *ctx)   { (void)ctx; m->polys[2][1536u*16u + 5u] ^= 1u; }

/* ==================== 10. PERSISTENT 2x8 DUAL-CCD LOCAL PROVER HARNESS ==================== */
typedef struct {
    int wl_mode, rs_mode, pow_bits, n_iters, done;
    mithril_protocol_profile_t prof;
    pthread_barrier_t b_start, b_go, b_end;
    double wall_ms[2], p95_ms[2], ver_ms[2];
    size_t wire_len[2];
    int verify_ok[2], ser_fail[2], err_code[2];
} m_dual_t;

static void *m_ccd1_local_loop(void *varg) {
    m_dual_t *c = (m_dual_t *)varg;
    set_single_core_affinity(8);
    ccd_pool_t pool1; pool_init_pinned(&pool1, 8, 8);
    p1_mem_t *m1 = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(m1);
    m_proof_t *pf1 = (m_proof_t *)calloc(1, sizeof(m_proof_t));
    size_t wcap = (size_t)P1_N_CHUNKS * 256u * 200u + 256u * 1024u;
    uint8_t *wbuf = (uint8_t *)malloc(wcap);
    for (;;) {
        pthread_barrier_wait(&c->b_start);
        if (c->done) break;
        m_fill_workload(m1->inputs, c->wl_mode, 0x9Au);
        size_t wl_warm = m_prove_and_serialize(&pool1, m1, NULL, 0, c->wl_mode, c->rs_mode, 156, c->pow_bits, NULL, NULL, pf1, wbuf, wcap, NULL);
        int err_w = 0; m_vprof_t vp_w;
        int warm_ok = (wl_warm > 0) && m_verify_lossless(wbuf, wl_warm, &c->prof, &err_w, &vp_w);
        pthread_barrier_wait(&c->b_go);
        double *ts = (double *)malloc((size_t)c->n_iters * sizeof(double));
        double t0 = now_sec(); size_t wl = 0; int sfail = 0;
        for (int it = 0; it < c->n_iters; it++) {
            m_prof_t pr;
            wl = m_prove_and_serialize(&pool1, m1, NULL, 0, c->wl_mode, c->rs_mode, 156, c->pow_bits, NULL, NULL, pf1, wbuf, wcap, &pr);
            if (wl == 0) sfail = 1;
            ts[it] = pr.total;
        }
        c->wall_ms[1] = (now_sec() - t0) * 1e3 / c->n_iters;
        qsort(ts, (size_t)c->n_iters, sizeof(double), cmp_dbl);
        c->p95_ms[1] = ts[(c->n_iters * 95) / 100];
        c->wire_len[1] = wl;
        /* Verify measured proof outside the timed region! */
        int err_m = 0; m_vprof_t vp_m; memset(&vp_m, 0, sizeof(vp_m));
        int meas_ok = (!sfail) && (wl > 0) && m_verify_lossless(wbuf, wl, &c->prof, &err_m, &vp_m);
        c->ser_fail[1]  = sfail;
        c->verify_ok[1] = (warm_ok && meas_ok) ? 1 : 0;
        c->err_code[1]  = !warm_ok ? err_w : err_m;
        c->ver_ms[1]    = vp_m.total;
        free(ts);
        pthread_barrier_wait(&c->b_end);
    }
    return NULL;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int mode_global = 1, use_bailey = 1, wl_mode = 0, pow_bits = 0, n_iters = 9, rs_mode = RS_MODE;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--local2x8") == 0) { mode_global = 0; use_bailey = 0; }
        else if (strcmp(argv[i], "--mono") == 0) { mode_global = 1; use_bailey = 0; }
        else if (strcmp(argv[i], "--global") == 0) { mode_global = 1; use_bailey = 1; }
        else if (strncmp(argv[i], "--wl=", 5) == 0) wl_mode = atoi(argv[i] + 5);
        else if (strncmp(argv[i], "--pow=", 6) == 0) pow_bits = atoi(argv[i] + 6);
        else if (strncmp(argv[i], "--iters=", 8) == 0) n_iters = atoi(argv[i] + 8);
        else if (strncmp(argv[i], "--rs=", 5) == 0) rs_mode = atoi(argv[i] + 5);
    }
    init_algebra_tables();
    if (!init_gf256_tower() || !m_init_all_tables()) { fprintf(stderr, "FATAL init\n"); return 1; }

    const char *wlnames[4] = { "Indep-Perms", "Fixed-16Step-Chains", "VarLen-Chains(Masked)", "Binary-Merkle-Paths" };
    const char *rsnames[5] = { "Legacy(4096B)", "", "", "Radix448(416B)", "7-Round(224B)" };
    const mithril_protocol_profile_t prof_run  = m_make_expected_profile(156, pow_bits, wl_mode, rs_mode);
    const mithril_protocol_profile_t prof_pow0 = m_make_expected_profile(156, 0,        wl_mode, rs_mode);
    size_t wcap = (size_t)P1_N_CHUNKS * 256u * 200u + 256u * 1024u;
    uint8_t *wbuf = (uint8_t *)malloc(wcap);
    m_proof_t *pf = (m_proof_t *)calloc(1, sizeof(m_proof_t));

    if (mode_global) {
        set_single_core_affinity(0);
        int nt = (use_bailey || N_HASHES >= 16384u) ? 16 : 8;
        ccd_pool_t pool; pool_init_pinned(&pool, 0, nt);
        p1_mem_t *m = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(m);
        m_bailey_t *bailey = NULL;
        if (use_bailey) { bailey = (m_bailey_t *)p1_alloc64(sizeof(m_bailey_t)); m_bailey_init(bailey); }
        m_fill_workload(m->inputs, wl_mode, 0x5Au);

        /* Bit-exact tree0[1] root assertion vs monolithic when use_bailey=1 and N<=64K */
        int root_status = 0; /* 0 = SKIPPED, 1 = PASS, -1 = FAIL */
        if (use_bailey && N_HASHES <= 65536u) {
            uint8_t r_mono[32];
            m_prove_and_serialize(&pool, m, NULL, 0, wl_mode, rs_mode, 156, 0, NULL, NULL, pf, wbuf, wcap, NULL);
            memcpy(r_mono, pf->commit_root, 32);
            m_prove_and_serialize(&pool, m, bailey, 1, wl_mode, rs_mode, 156, 0, NULL, NULL, pf, wbuf, wcap, NULL);
            root_status = (memcmp(r_mono, pf->commit_root, 32) == 0) ? 1 : -1;
            if (root_status != 1) { fprintf(stderr, "FATAL: Bailey tree0[1] root mismatch!\n"); return 1; }
        }

        /* Honest verify + tamper rejections (including canonical profile-downgrade rejections!) */
        size_t wlen = m_prove_and_serialize(&pool, m, bailey, use_bailey, wl_mode, rs_mode, 156, pow_bits, NULL, NULL, pf, wbuf, wcap, NULL);
        int err = 0; m_vprof_t vp;
        if (!wlen || !m_verify_lossless(wbuf, wlen, &prof_run, &err, &vp)) { fprintf(stderr, "FATAL honest verify FAIL err=%d\n", err); return 1; }

        const size_t body_off = sizeof(mithril_canonical_hdr_t) + 8u + 32u;
        int rej = 0, n_tamper = (wl_mode == 0) ? 7 : 8;
        size_t wl_bad = m_prove_and_serialize(&pool, m, bailey, use_bailey, wl_mode, rs_mode, 156, 0, m_mut_sbox, NULL, pf, wbuf, wcap, NULL);
        if (!m_verify_lossless(wbuf, wl_bad, &prof_pow0, &err, NULL)) rej++;
        wl_bad = m_prove_and_serialize(&pool, m, bailey, use_bailey, wl_mode, rs_mode, 156, 0, m_mut_ff, NULL, pf, wbuf, wcap, NULL);
        if (!m_verify_lossless(wbuf, wl_bad, &prof_pow0, &err, NULL)) rej++;
        wl_bad = m_prove_and_serialize(&pool, m, bailey, use_bailey, wl_mode, rs_mode, 156, 0, NULL, NULL, pf, wbuf, wcap, NULL);
        wbuf[body_off + 4u] ^= 1u; if (!m_verify_lossless(wbuf, wl_bad, &prof_pow0, &err, NULL)) rej++; wbuf[body_off + 4u] ^= 1u; /* ZC q0 bit */
        wbuf[wl_bad - 17u] ^= 1u; if (!m_verify_lossless(wbuf, wl_bad, &prof_pow0, &err, NULL)) rej++; wbuf[wl_bad - 17u] ^= 1u; /* Merkle node bit */
        wbuf[body_off + 2u*LOG_ZC*32u + 16u] ^= 1u; if (!m_verify_lossless(wbuf, wl_bad, &prof_pow0, &err, NULL)) rej++; wbuf[body_off + 2u*LOG_ZC*32u + 16u] ^= 1u; /* U_claim bit */
        /* Profile-downgrade checks: reject proof with lower PoW (0 < 20) or fewer queries (1 < 156) */
        {
            mithril_protocol_profile_t prof_req_pow20 = m_make_expected_profile(156, 20, wl_mode, rs_mode);
            if (!m_verify_lossless(wbuf, wl_bad, &prof_req_pow20, &err, NULL) && err == MITHRIL_ERR_SECURITY_DOWNGRADE) rej++;
            size_t wl_lowq = m_prove_and_serialize(&pool, m, bailey, use_bailey, wl_mode, rs_mode, 1, 0, NULL, NULL, pf, wbuf, wcap, NULL);
            if (!m_verify_lossless(wbuf, wl_lowq, &prof_pow0, &err, NULL) && err == MITHRIL_ERR_SECURITY_DOWNGRADE) rej++;
        }
        if (wl_mode != 0) {
            /* Break 1 active link in inputs BEFORE Stage 1 -> every Grøstl perm is 100% locally valid, ONLY link fails! */
            uint32_t chains = N_HASHES / M_N_STEPS;
            uint32_t g_brk = 0, s_brk = 0; /* step 0->1 is always active since len >= 2! */
            uint32_t byte_off = (wl_mode == 3 && m_merkle_dir(s_brk, g_brk) == 1) ? 35u : 5u;
            size_t brk_pos = (size_t)((s_brk + 1u) * chains + (g_brk << 7) + 3u) * 64u + byte_off;
            m->inputs[brk_pos] ^= 1u;
            wl_bad = m_prove_and_serialize(&pool, m, bailey, use_bailey, wl_mode, rs_mode, 156, 0, NULL, NULL, pf, wbuf, wcap, NULL);
            if (!m_verify_lossless(wbuf, wl_bad, &prof_pow0, &err, NULL)) rej++;
            m->inputs[brk_pos] ^= 1u;
        }
        if (rej != n_tamper) { fprintf(stderr, "FATAL tamper rej=%d/%d\n", rej, n_tamper); return 1; }

        /* Timed runs */
        double *tot=(double*)malloc((size_t)n_iters*8), *s1=(double*)malloc((size_t)n_iters*8), *s2=(double*)malloc((size_t)n_iters*8);
        double *s2t=(double*)malloc((size_t)n_iters*8), *s2x=(double*)malloc((size_t)n_iters*8), *s2b=(double*)malloc((size_t)n_iters*8);
        double *s3=(double*)malloc((size_t)n_iters*8), *s4=(double*)malloc((size_t)n_iters*8), *s5=(double*)malloc((size_t)n_iters*8);
        double *ser=(double*)malloc((size_t)n_iters*8), *vt=(double*)malloc((size_t)n_iters*8), *vd=(double*)malloc((size_t)n_iters*8);
        double *vr=(double*)malloc((size_t)n_iters*8), *vf=(double*)malloc((size_t)n_iters*8);
        size_t wlen_med = 0;
        for (int it = 0; it < n_iters; it++) {
            m_prof_t pr;
            wlen_med = m_prove_and_serialize(&pool, m, bailey, use_bailey, wl_mode, rs_mode, 156, pow_bits, NULL, NULL, pf, wbuf, wcap, &pr);
            if (wlen_med == 0) { fprintf(stderr, "FAIL serialize it=%d\n", it); return 1; }
            tot[it]=pr.total; s1[it]=pr.s1; s2[it]=pr.s2; s2t[it]=pr.s2_top; s2x[it]=pr.s2_exch; s2b[it]=pr.s2_bot;
            s3[it]=pr.s3a; s4[it]=pr.s4; s5[it]=pr.s5; ser[it]=pr.ser;
            if (!m_verify_lossless(wbuf, wlen_med, &prof_run, &err, &vp)) { fprintf(stderr, "FAIL verify it=%d err=%d\n", it, err); return 1; }
            vt[it]=vp.total; vd[it]=vp.v_decode_hdr; vr[it]=vp.v_rs_frob; vf[it]=vp.v_fri_mp;
        }
        qsort(tot,(size_t)n_iters,8,cmp_dbl); qsort(s1,(size_t)n_iters,8,cmp_dbl); qsort(s2,(size_t)n_iters,8,cmp_dbl);
        qsort(s2t,(size_t)n_iters,8,cmp_dbl); qsort(s2x,(size_t)n_iters,8,cmp_dbl); qsort(s2b,(size_t)n_iters,8,cmp_dbl);
        qsort(s3,(size_t)n_iters,8,cmp_dbl);  qsort(s4,(size_t)n_iters,8,cmp_dbl); qsort(s5,(size_t)n_iters,8,cmp_dbl);
        qsort(ser,(size_t)n_iters,8,cmp_dbl); qsort(vt,(size_t)n_iters,8,cmp_dbl); qsort(vd,(size_t)n_iters,8,cmp_dbl);
        qsort(vr,(size_t)n_iters,8,cmp_dbl);  qsort(vf,(size_t)n_iters,8,cmp_dbl);
        int mid = n_iters / 2, p95 = (n_iters * 95) / 100; if (p95 >= n_iters) p95 = n_iters - 1;
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        double live_mb = (double)m_live_mem_bytes(use_bailey, bailey) / (1024.0 * 1024.0);
        const char *root_str = (root_status == 1) ? "PASS" : (root_status == 0 ? "SKIPPED" : "FAIL");
        printf("[GLOBAL %s | N=%6u (LI=%d,Ch=%2d) | %-21s | %-13s | pow=%2d | %2dT]\n",
               use_bailey ? "UF-Bailey" : "Monolith ", N_HASHES, LOG_INTERLEAVE, P1_N_CHUNKS, wlnames[wl_mode], rsnames[rs_mode], pow_bits, nt);
        printf("  Verify: PASS (err=0) | RootEq: %s | Tamper: %d/%d | Exact Lossless Wire = %zu B (%.2f KiB)\n",
               root_str, rej, n_tamper, wlen_med, (double)wlen_med / 1024.0);
        printf("  Prover: p50=%7.2f ms (p95=%7.2f ms) | Useful Proven Perms/s = %7.1fK/s | Live=%.1f MB | PeakRSS=%.1f MB\n",
               tot[mid], tot[p95], (double)N_HASHES / (tot[mid] * 1e-3) / 1e3, live_mb, ru.ru_maxrss / 1024.0);
        printf("  Stages: S1=%.2f | S2=%.2f [top=%.2f exch=%.2f bot=%.2f] | S3A=%.2f | S4=%.2f | S5=%.2f | Ser=%.2f ms\n",
               s1[mid], s2[mid], use_bailey?s2t[mid]:0.0, use_bailey?s2x[mid]:0.0, use_bailey?s2b[mid]:0.0, s3[mid], s4[mid], s5[mid], ser[mid]);
        printf("  1-Core Verify+Decode: p50=%.3f ms (p95=%.3f ms) [Dec+ZC=%.3f | RS+Frob=%.3f | FRI+MP=%.3f ms]\n",
               vt[mid], vt[p95], vd[mid], vr[mid], vf[mid]);
    } else {
        /* REAL 2x8 INDEPENDENT LOCAL PROOFS (2 concurrent 8-core provers on CCD0 + CCD1!) */
        set_single_core_affinity(0);
        ccd_pool_t pool0; pool_init_pinned(&pool0, 0, 8);
        p1_mem_t *m0 = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(m0);
        m_dual_t ctrl; memset(&ctrl, 0, sizeof(ctrl));
        pthread_barrier_init(&ctrl.b_start, NULL, 2); pthread_barrier_init(&ctrl.b_go, NULL, 2); pthread_barrier_init(&ctrl.b_end, NULL, 2);
        pthread_t th1; pthread_create(&th1, NULL, m_ccd1_local_loop, &ctrl);

        ctrl.wl_mode = wl_mode; ctrl.rs_mode = rs_mode; ctrl.pow_bits = pow_bits; ctrl.n_iters = n_iters; ctrl.done = 0;
        ctrl.prof = prof_run;
        pthread_barrier_wait(&ctrl.b_start);
        m_fill_workload(m0->inputs, wl_mode, 0x5Au);
        size_t wl0 = m_prove_and_serialize(&pool0, m0, NULL, 0, wl_mode, rs_mode, 156, pow_bits, NULL, NULL, pf, wbuf, wcap, NULL);
        int err = 0; m_vprof_t vp;
        int warm0_ok = (wl0 > 0) && m_verify_lossless(wbuf, wl0, &prof_run, &err, &vp);
        pthread_barrier_wait(&ctrl.b_go);
        double *ts = (double *)malloc((size_t)n_iters * sizeof(double));
        double t0 = now_sec(); int sfail0 = 0;
        for (int it = 0; it < n_iters; it++) {
            m_prof_t pr;
            wl0 = m_prove_and_serialize(&pool0, m0, NULL, 0, wl_mode, rs_mode, 156, pow_bits, NULL, NULL, pf, wbuf, wcap, &pr);
            if (wl0 == 0) sfail0 = 1;
            ts[it] = pr.total;
        }
        ctrl.wall_ms[0] = (now_sec() - t0) * 1e3 / n_iters;
        qsort(ts, (size_t)n_iters, sizeof(double), cmp_dbl);
        ctrl.p95_ms[0] = ts[(n_iters * 95) / 100]; ctrl.wire_len[0] = wl0;
        /* Verify worker 0's measured proof outside the timed region! */
        int err0_m = 0; m_vprof_t vp0_m; memset(&vp0_m, 0, sizeof(vp0_m));
        int meas0_ok = (!sfail0) && (wl0 > 0) && m_verify_lossless(wbuf, wl0, &prof_run, &err0_m, &vp0_m);
        ctrl.ser_fail[0]  = sfail0;
        ctrl.verify_ok[0] = (warm0_ok && meas0_ok) ? 1 : 0;
        ctrl.err_code[0]  = !warm0_ok ? err : err0_m;
        ctrl.ver_ms[0]    = vp0_m.total;
        pthread_barrier_wait(&ctrl.b_end);
        ctrl.done = 1; pthread_barrier_wait(&ctrl.b_start); pthread_join(th1, NULL);
        if (!ctrl.verify_ok[0] || !ctrl.verify_ok[1] || ctrl.ser_fail[0] || ctrl.ser_fail[1]) {
            fprintf(stderr, "FATAL 2x8 verification/serialization failure: w0(ok=%d,sfail=%d,err=%d) w1(ok=%d,sfail=%d,err=%d)\n",
                    ctrl.verify_ok[0], ctrl.ser_fail[0], ctrl.err_code[0],
                    ctrl.verify_ok[1], ctrl.ser_fail[1], ctrl.err_code[1]);
            free(ts);
            return 1;
        }
        double wmax = (ctrl.wall_ms[0] > ctrl.wall_ms[1]) ? ctrl.wall_ms[0] : ctrl.wall_ms[1];
        double p95m = (ctrl.p95_ms[0]  > ctrl.p95_ms[1])  ? ctrl.p95_ms[0]  : ctrl.p95_ms[1];
        double vmax = (ctrl.ver_ms[0]  > ctrl.ver_ms[1])  ? ctrl.ver_ms[0]  : ctrl.ver_ms[1];
        double agg  = (2.0 * (double)N_HASHES) / (wmax * 1e-3) / 1e3;
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        double live_mb = 2.0 * (double)m_live_mem_bytes(0, NULL) / (1024.0 * 1024.0);
        printf("[LOCAL 2x8 | 2x %u = %u | %-21s | %-13s | pow=%2d]\n", N_HASHES, 2u*N_HASHES, wlnames[wl_mode], rsnames[rs_mode], pow_bits);
        printf("  Verify(W0+W1): PASS (err=0) | Wall/pf=%.2f ms (p95=%.2f ms) | Amort=%.2f ms/chk | Useful Proven Perms/s = %.1fK/s\n", wmax, p95m, wmax*0.5, agg);
        printf("  Exact Lossless Wire = %zu/%zu B (%.2f KiB) | 1-Core Verify+Decode = %.3f ms | Live=%.1f MB | PeakRSS=%.1f MB\n",
               ctrl.wire_len[0], ctrl.wire_len[1], (double)ctrl.wire_len[0] / 1024.0, vmax, live_mb, ru.ru_maxrss / 1024.0);
        free(ts);
    }
    fflush(stdout); _Exit(0);
    return 0;
}
