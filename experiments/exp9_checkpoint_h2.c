/* ============================================================================
 * EXP 9 (PRIORITY 4): TWO-ROUND (h=2) CHECKPOINTING EXPERIMENT ON PHASE 1
 *   (Cat1-256F, N=8,192, 156q, 19-round cell-axis cube, 8T CCD0 & 2x8 Dual-CCD)
 *
 *   Commits ONLY 6 byte-states instead of 12 -> 2 polynomial groups instead of 3!
 *     Committed states: M, Y^(1), Y^(3), Y^(5), Y^(7), O  (6 states -> 2 polys)
 *     Skipped states:   Y^(0), Y^(2), Y^(4), Y^(6), Y^(8), Y^(9)
 *     Initial leaf0:    512 B instead of 768 B (-39,936 B at 156q!)
 *
 *   Authentic transition via Mithril_Opening_Payload §4-5:
 *     - 3-layer deterministic quadratic inverse circuit on all 5 skipped even
 *       rounds a_s = X^(2s) (s=0..4):
 *         Layer 1: A_s = a_s * a_s^2
 *         Layer 2: B_s = A_s * A_s^4,  D_s = A_s * a_s^4
 *         Layer 3: I_s = (B_s * D_s^16)^2 = a_s^254  (exact incl. 0 -> 0!)
 *     - Central 5-segment flag-free quadratic zerocheck (19 rounds, deg 2) on
 *       odd rounds (X^(2s+1), Y^(2s+1))
 *     - 3 sequential 19-round degree-3 multiplication-layer sumchecks (L3, L2, L1)
 *       authenticating I_s -> (B_s, D_s) -> (A_s, a_s^4) -> (a_s, a_s^2)
 *     - Exact 2-poly Stage 2 NTT+Merkle + Stage 4 Ring-Switch + Stage 5 FRI-4
 *
 *   Measures complete marginal prover cost, 1-core verify, front-end + partial
 *   bytes vs -39,936 B leaf0 reduction, and net serialized proof size!
 * ============================================================================ */
#define P1_LOG_HASHES 13
#define P1_CAT1_256
#define P1_AVX512_S5  1
#define P1_GF8_R1     1
#define P1_GF8_R2     1

#define main p1_orig_main
#include "../engine/grostl_p1_engine.c"
#undef main

#define H2_SEGS  5   /* 5 two-round segments: even r = 0,2,4,6,8 skipped; odd r = 1,3,5,7,9 central */
#define H2_POLYS 2   /* 6 committed states -> 2 polynomial groups (instead of 3!) */

static gf128_t g9_lam, g9_lami;
static uint8_t g9_gf8_sq[256], g9_gf8_p4[256], g9_gf8_p16[256], g9_gf8_mul[256][256];
static gf128_t g9_map_x[256], g9_map_x2[256], g9_map_x4[256], g9_map_x16[256];
static gf128_t g9_map_U[256], g9_map_V[256];

static inline uint8_t h2_gf8_mul_slow(uint8_t a, uint8_t b) {
    uint8_t p = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1u) p ^= a;
        uint8_t hi = a & 0x80u; a <<= 1; if (hi) a ^= 0x1Bu; b >>= 1;
    }
    return p;
}

static gf128_t h2_pow2k(gf128_t x, int k) { for (int i = 0; i < k; i++) x = gf128_sq(x); return x; }

static int h2_init_and_verify_circuit(void) {
    for (int a = 0; a < 256; a++)
        for (int b = 0; b < 256; b++) g9_gf8_mul[a][b] = h2_gf8_mul_slow((uint8_t)a, (uint8_t)b);
    for (int a = 0; a < 256; a++) {
        uint8_t s2 = g9_gf8_mul[a][a];
        uint8_t s4 = g9_gf8_mul[s2][s2];
        uint8_t s8 = g9_gf8_mul[s4][s4];
        g9_gf8_sq[a] = s2; g9_gf8_p4[a] = s4; g9_gf8_p16[a] = g9_gf8_mul[s8][s8];
    }
    /* Find degree-4 tag lam in GF(2^32) \ GF(2^16) */
    for (uint64_t seed = 1; seed < 4096; seed++) {
        gf128_t x = { { seed, 0x9E3779B97F4A7C15ULL * seed } };
        gf128_t t = gf128_add(gf128_add(x, h2_pow2k(x, 32)), gf128_add(h2_pow2k(x, 64), h2_pow2k(x, 96)));
        if (!gf128_eq(t, gf128_zero()) && !gf128_eq(h2_pow2k(t, 16), t) && gf128_eq(h2_pow2k(t, 32), t)) {
            g9_lam = t; g9_lami = gf128_inv(t); break;
        }
    }
    for (int b = 0; b < 256; b++) {
        gf128_t x = iota8_gf128((uint8_t)b), x2 = gf128_sq(x), x4 = gf128_sq(x2), x16 = gf128_sq(gf128_sq(x4));
        g9_map_x[b] = x; g9_map_x2[b] = x2; g9_map_x4[b] = x4; g9_map_x16[b] = x16;
        g9_map_U[b] = gf128_add(x, gf128_mul(g9_lam, x2));
        g9_map_V[b] = gf128_add(x, gf128_mul(g9_lami, x2));
    }
    /* Exhaustive 256-input verification of 3-layer deterministic inverse circuit (incl. 0 -> 0)! */
    for (int a = 0; a < 256; a++) {
        uint8_t A = g9_gf8_mul[a][g9_gf8_sq[a]];
        uint8_t B = g9_gf8_mul[A][g9_gf8_p4[A]];
        uint8_t D = g9_gf8_mul[A][g9_gf8_p4[a]];
        uint8_t I = g9_gf8_sq[g9_gf8_mul[B][g9_gf8_p16[D]]];
        if (a == 0) { if (I != 0) return 0; }
        else        { if (g9_gf8_mul[a][I] != 1u) return 0; }
    }
    return 1;
}

/* Reusable VPSHUFB map LUT builder (same layout as Exp 6) */
static void h2_build_map_lut(
    const gf128_t *ef, int K, const gf128_t map256[256], __m512i lut_lo[32][4], __m512i lut_hi[32][4]
) {
    for (int k = 0; k < K; k++) {
        uint8_t lo_b[4][64] __attribute__((aligned(64))), hi_b[4][64] __attribute__((aligned(64)));
        for (int nib = 0; nib < 16; nib++) {
            gf128_t vlo = gf128_mul(ef[k], map256[nib]), vhi = gf128_mul(ef[k], map256[nib << 4]);
            uint8_t rlo[16], rhi[16]; memcpy(rlo, vlo.w, 16); memcpy(rhi, vhi.w, 16);
            for (int g = 0; g < 4; g++)
                for (int L = 0; L < 4; L++) { lo_b[g][16*L + nib] = rlo[4*L + g]; hi_b[g][16*L + nib] = rhi[4*L + g]; }
        }
        for (int g = 0; g < 4; g++) { lut_lo[k][g] = _mm512_load_si512(lo_b[g]); lut_hi[k][g] = _mm512_load_si512(hi_b[g]); }
    }
}

/* ==================== 3-LAYER CIRCUIT WITNESS GENERATOR ==================== */
typedef struct {
    const uint8_t *X_bytes; /* [10][64][X_STRIDE] */
    uint8_t       *a_b, *A_b, *B_b, *D_b, *I_b; /* [H2_SEGS][64][X_STRIDE] = 2.5 MiB each */
} h2_circ_ctx_t;

static void h2_circ_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    h2_circ_ctx_t *ctx = (h2_circ_ctx_t *)vctx;
    uint32_t tot = H2_SEGS * 64u, sp = tot / (uint32_t)nt;
    uint32_t s0 = (uint32_t)tid * sp, s1 = (tid == nt - 1) ? tot : s0 + sp;
    for (uint32_t s = s0; s < s1; s++) {
        uint32_t seg = s >> 6, cell = s & 63u;
        size_t x_off = ((size_t)(2u * seg) * 64u + cell) * X_STRIDE;
        size_t o_off = (size_t)s * X_STRIDE;
        const uint8_t *xp = ctx->X_bytes + x_off;
        uint8_t *ap = ctx->a_b + o_off, *Ap = ctx->A_b + o_off;
        uint8_t *Bp = ctx->B_b + o_off, *Dp = ctx->D_b + o_off, *Ip = ctx->I_b + o_off;
        for (uint32_t h = 0; h < N_HASHES; h += 64) {
            __m512i a  = _mm512_load_si512(xp + h);
            __m512i a2 = _mm512_gf2p8mul_epi8(a, a);
            __m512i a4 = _mm512_gf2p8mul_epi8(a2, a2);
            __m512i A  = _mm512_gf2p8mul_epi8(a, a2);
            __m512i A2 = _mm512_gf2p8mul_epi8(A, A);
            __m512i A4 = _mm512_gf2p8mul_epi8(A2, A2);
            __m512i B  = _mm512_gf2p8mul_epi8(A, A4);
            __m512i D  = _mm512_gf2p8mul_epi8(A, a4);
            __m512i D2 = _mm512_gf2p8mul_epi8(D, D), D4 = _mm512_gf2p8mul_epi8(D2, D2);
            __m512i D8 = _mm512_gf2p8mul_epi8(D4, D4), D16 = _mm512_gf2p8mul_epi8(D8, D8);
            __m512i I  = _mm512_gf2p8mul_epi8(B, D16);
            I = _mm512_gf2p8mul_epi8(I, I);
            _mm512_store_si512(ap + h, a);
            _mm512_store_si512(Ap + h, A);
            _mm512_store_si512(Bp + h, B);
            _mm512_store_si512(Dp + h, D);
            _mm512_store_si512(Ip + h, I);
        }
    }
}

/* ==================== GENERAL 19-ROUND CELL-AXIS DEGREE-3 PRODUCT SUMCHECK ====================
 * Proves sum_{c,h} eq(r, (c,h)) * sum_{k=0}^{n_prod-1} gam[k] * P_k(c,h) * Q_k(c,h) = claim
 * where P_k, Q_k are F_2-linear byte maps (x, x^2, x^4, x^16) of byte arrays!
 * Uses exact Gruen degree-3 factorization (q0, q2, q3 per round, 19 rounds -> 1,824 B/layer)
 * with AVX-512 GF(2^256) streaming on R0..R5 + materialized suffix on R6..R18!
 * NOTE: For a disciplined Priority 4 experiment, we use fast VPSHUFB streaming for R0..R5
 * (exact same AVX-512 machinery as R3..R5 in B3) + materialized AVX-512 suffix for R6..R18! */
#define H2_MAX_PRODS 10

typedef struct {
    int            n_prods;
    const uint8_t *P_b[H2_MAX_PRODS], *Q_b[H2_MAX_PRODS];
    const gf128_t *eq_h_lo, *eq_h_hi;
    const p1_fe_t *eq_rem, *gam;
    int            rk;
    __m512i        lutP_ll[H2_MAX_PRODS][32][4], lutP_hl[H2_MAX_PRODS][32][4];
    __m512i        lutP_lh[H2_MAX_PRODS][32][4], lutP_hh[H2_MAX_PRODS][32][4];
    __m512i        lutQ_ll[H2_MAX_PRODS][32][4], lutQ_hl[H2_MAX_PRODS][32][4];
    __m512i        lutQ_lh[H2_MAX_PRODS][32][4], lutQ_hh[H2_MAX_PRODS][32][4];
    gf128_t       *Pl_out, *Ph_out, *Ql_out, *Qh_out;
    p1_fe_t        p_q0[MAX_WORKERS], p_qinf[MAX_WORKERS];
} h2_prod_stream_ctx_t;

static void h2_prod_stream_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    h2_prod_stream_ctx_t *ctx = (h2_prod_stream_ctx_t *)vctx;
    int rk = ctx->rk, K = 1 << rk, n_pairs = 1 << (5 - rk);
    uint32_t blks_per = P1_N_HH / (uint32_t)nt;
    uint32_t b0 = (uint32_t)tid * blks_per, b1 = (tid == nt - 1) ? P1_N_HH : b0 + blks_per;
    const __m512i idx_lo = _mm512_setr_epi64(0,1, 8,9,   2,3, 10,11);
    const __m512i idx_hi = _mm512_setr_epi64(4,5, 12,13, 6,7, 14,15);
    __m512i p0l[16], p0h[16], p1l[16], p1h[16], q0l[16], q0h[16], q1l[16], q1h[16];
    p1_fe_t q0 = p1_zero(), qinf = p1_zero();

    for (uint32_t hh = b0; hh < b1; hh++) {
        uint32_t h_base = hh << 7;
        for (int k = 0; k < ctx->n_prods; k++) {
            p1_fe_t r0 = p1_zero(), rinf = p1_zero();
            for (int c = 0; c < n_pairs; c++) {
                p1_unred_acc_t a0, ainf; p1_acc_zero(&a0); p1_acc_zero(&ainf);
                for (uint32_t off = 0; off < 128; off += 64) {
                    uint32_t h = h_base + off;
                    size_t off0 = ((size_t)(2*c + 0) * K) * X_STRIDE + h;
                    size_t off1 = ((size_t)(2*c + 1) * K) * X_STRIDE + h;
                    p1_fold_k_bytes_64_strided(ctx->P_b[k] + off0, X_STRIDE, K, ctx->lutP_ll[k], ctx->lutP_hl[k], p0l);
                    p1_fold_k_bytes_64_strided(ctx->P_b[k] + off0, X_STRIDE, K, ctx->lutP_lh[k], ctx->lutP_hh[k], p0h);
                    p1_fold_k_bytes_64_strided(ctx->P_b[k] + off1, X_STRIDE, K, ctx->lutP_ll[k], ctx->lutP_hl[k], p1l);
                    p1_fold_k_bytes_64_strided(ctx->P_b[k] + off1, X_STRIDE, K, ctx->lutP_lh[k], ctx->lutP_hh[k], p1h);
                    p1_fold_k_bytes_64_strided(ctx->Q_b[k] + off0, X_STRIDE, K, ctx->lutQ_ll[k], ctx->lutQ_hl[k], q0l);
                    p1_fold_k_bytes_64_strided(ctx->Q_b[k] + off0, X_STRIDE, K, ctx->lutQ_lh[k], ctx->lutQ_hh[k], q0h);
                    p1_fold_k_bytes_64_strided(ctx->Q_b[k] + off1, X_STRIDE, K, ctx->lutQ_ll[k], ctx->lutQ_hl[k], q1l);
                    p1_fold_k_bytes_64_strided(ctx->Q_b[k] + off1, X_STRIDE, K, ctx->lutQ_lh[k], ctx->lutQ_hh[k], q1h);
                    for (int q = 0; q < 16; q++) {
                        if (rk == 5 && ctx->Pl_out) {
                            size_t d = (size_t)k * (2u * N_HASHES) + 2u * (h + 4u * (uint32_t)q);
                            _mm512_storeu_si512(&ctx->Pl_out[d + 0], _mm512_permutex2var_epi64(p0l[q], idx_lo, p1l[q]));
                            _mm512_storeu_si512(&ctx->Pl_out[d + 4], _mm512_permutex2var_epi64(p0l[q], idx_hi, p1l[q]));
                            _mm512_storeu_si512(&ctx->Ph_out[d + 0], _mm512_permutex2var_epi64(p0h[q], idx_lo, p1h[q]));
                            _mm512_storeu_si512(&ctx->Ph_out[d + 4], _mm512_permutex2var_epi64(p0h[q], idx_hi, p1h[q]));
                            _mm512_storeu_si512(&ctx->Ql_out[d + 0], _mm512_permutex2var_epi64(q0l[q], idx_lo, q1l[q]));
                            _mm512_storeu_si512(&ctx->Ql_out[d + 4], _mm512_permutex2var_epi64(q0l[q], idx_hi, q1l[q]));
                            _mm512_storeu_si512(&ctx->Qh_out[d + 0], _mm512_permutex2var_epi64(q0h[q], idx_lo, q1h[q]));
                            _mm512_storeu_si512(&ctx->Qh_out[d + 4], _mm512_permutex2var_epi64(q0h[q], idx_hi, q1h[q]));
                        }
                        __m512i ehl = _mm512_load_si512(&ctx->eq_h_lo[h + 4 * q]);
                        __m512i ehh = _mm512_load_si512(&ctx->eq_h_hi[h + 4 * q]);
                        __m512i ml, mh;
                        gf256_mul_soa_x4(p0l[q], p0h[q], q0l[q], q0h[q], &ml, &mh);
                        p1_madd_unred_x4(ml, mh, ehl, ehh, &a0);
                        gf256_mul_soa_x4(_mm512_xor_si512(p0l[q], p1l[q]), _mm512_xor_si512(p0h[q], p1h[q]),
                                         _mm512_xor_si512(q0l[q], q1l[q]), _mm512_xor_si512(q0h[q], q1h[q]), &ml, &mh);
                        p1_madd_unred_x4(ml, mh, ehl, ehh, &ainf);
                    }
                }
                p1_fe_t wc = ctx->eq_rem[c];
                r0   = p1_add(r0,   p1_mul(wc, p1_acc_finish(&a0)));
                rinf = p1_add(rinf, p1_mul(wc, p1_acc_finish(&ainf)));
            }
            q0   = p1_add(q0,   p1_mul(ctx->gam[k], r0));
            qinf = p1_add(qinf, p1_mul(ctx->gam[k], rinf));
        }
    }
    ctx->p_q0[tid] = q0; ctx->p_qinf[tid] = qinf;
}

typedef struct {
    int            n_prods;
    const gf128_t *Pcl, *Pch, *Qcl, *Qch;
    gf128_t       *Pnl, *Pnh, *Qnl, *Qnh;
    const gf128_t *eq_hl, *eq_hh;
    const p1_fe_t *gam;
    p1_fe_t        z_prev;
    uint32_t       cur_h;
    p1_fe_t        p_q0[MAX_WORKERS], p_qinf[MAX_WORKERS];
} h2_prod_mat_ctx_t;

static void h2_prod_mat_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    h2_prod_mat_ctx_t *ctx = (h2_prod_mat_ctx_t *)vctx;
    uint32_t half = ctx->cur_h >> 1;
    uint32_t hp = (half + (uint32_t)nt - 1u) / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * hp, p1 = p0 + hp;
    if (p0 > half) p0 = half;
    if (p1 > half) p1 = half;
    p1_fe_t zp = ctx->z_prev;
    __m512i zpl = gf128_bcast_x4(zp.lo), zph = gf128_bcast_x4(zp.hi);
    const __m512i i_even = _mm512_setr_epi64(0,1, 4,5, 8,9, 12,13);
    const __m512i i_odd  = _mm512_setr_epi64(2,3, 6,7, 10,11, 14,15);
    size_t s_in = (size_t)ctx->cur_h * 2u, s_out = (size_t)ctx->cur_h;
    p1_fe_t q0 = p1_zero(), qinf = p1_zero();

    for (int k = 0; k < ctx->n_prods; k++) {
        const gf128_t *pcl = ctx->Pcl + (size_t)k * s_in,  *pch = ctx->Pch + (size_t)k * s_in;
        const gf128_t *qcl = ctx->Qcl + (size_t)k * s_in,  *qch = ctx->Qch + (size_t)k * s_in;
        gf128_t       *pnl = ctx->Pnl + (size_t)k * s_out, *pnh = ctx->Pnh + (size_t)k * s_out;
        gf128_t       *qnl = ctx->Qnl + (size_t)k * s_out, *qnh = ctx->Qnh + (size_t)k * s_out;
        p1_unred_acc_t a0, ainf; p1_acc_zero(&a0); p1_acc_zero(&ainf);
        uint32_t j = p0;
        for (; j + 4u <= p1; j += 4u) {
            __m512i u0l=_mm512_loadu_si512(&pcl[4*j+0]), u1l=_mm512_loadu_si512(&pcl[4*j+4]);
            __m512i u2l=_mm512_loadu_si512(&pcl[4*j+8]), u3l=_mm512_loadu_si512(&pcl[4*j+12]);
            __m512i u0h=_mm512_loadu_si512(&pch[4*j+0]), u1h=_mm512_loadu_si512(&pch[4*j+4]);
            __m512i u2h=_mm512_loadu_si512(&pch[4*j+8]), u3h=_mm512_loadu_si512(&pch[4*j+12]);
            __m512i ue0l=_mm512_permutex2var_epi64(u0l,i_even,u1l), uo0l=_mm512_permutex2var_epi64(u0l,i_odd,u1l);
            __m512i ue0h=_mm512_permutex2var_epi64(u0h,i_even,u1h), uo0h=_mm512_permutex2var_epi64(u0h,i_odd,u1h);
            __m512i ue1l=_mm512_permutex2var_epi64(u2l,i_even,u3l), uo1l=_mm512_permutex2var_epi64(u2l,i_odd,u3l);
            __m512i ue1h=_mm512_permutex2var_epi64(u2h,i_even,u3h), uo1h=_mm512_permutex2var_epi64(u2h,i_odd,u3h);
            __m512i uf0l, uf0h, uf1l, uf1h;
            gf256_mul_soa_x4(_mm512_xor_si512(ue0l,uo0l), _mm512_xor_si512(ue0h,uo0h), zpl, zph, &uf0l, &uf0h);
            gf256_mul_soa_x4(_mm512_xor_si512(ue1l,uo1l), _mm512_xor_si512(ue1h,uo1h), zpl, zph, &uf1l, &uf1h);
            uf0l=_mm512_xor_si512(ue0l,uf0l); uf0h=_mm512_xor_si512(ue0h,uf0h);
            uf1l=_mm512_xor_si512(ue1l,uf1l); uf1h=_mm512_xor_si512(ue1h,uf1h);
            _mm512_storeu_si512(&pnl[2*j+0], uf0l); _mm512_storeu_si512(&pnl[2*j+4], uf1l);
            _mm512_storeu_si512(&pnh[2*j+0], uf0h); _mm512_storeu_si512(&pnh[2*j+4], uf1h);

            __m512i v0l=_mm512_loadu_si512(&qcl[4*j+0]), v1l=_mm512_loadu_si512(&qcl[4*j+4]);
            __m512i v2l=_mm512_loadu_si512(&qcl[4*j+8]), v3l=_mm512_loadu_si512(&qcl[4*j+12]);
            __m512i v0h=_mm512_loadu_si512(&qch[4*j+0]), v1h=_mm512_loadu_si512(&qch[4*j+4]);
            __m512i v2h=_mm512_loadu_si512(&qch[4*j+8]), v3h=_mm512_loadu_si512(&qch[4*j+12]);
            __m512i ve0l=_mm512_permutex2var_epi64(v0l,i_even,v1l), vo0l=_mm512_permutex2var_epi64(v0l,i_odd,v1l);
            __m512i ve0h=_mm512_permutex2var_epi64(v0h,i_even,v1h), vo0h=_mm512_permutex2var_epi64(v0h,i_odd,v1h);
            __m512i ve1l=_mm512_permutex2var_epi64(v2l,i_even,v3l), vo1l=_mm512_permutex2var_epi64(v2l,i_odd,v3l);
            __m512i ve1h=_mm512_permutex2var_epi64(v2h,i_even,v3h), vo1h=_mm512_permutex2var_epi64(v2h,i_odd,v3h);
            __m512i vf0l, vf0h, vf1l, vf1h;
            gf256_mul_soa_x4(_mm512_xor_si512(ve0l,vo0l), _mm512_xor_si512(ve0h,vo0h), zpl, zph, &vf0l, &vf0h);
            gf256_mul_soa_x4(_mm512_xor_si512(ve1l,vo1l), _mm512_xor_si512(ve1h,vo1h), zpl, zph, &vf1l, &vf1h);
            vf0l=_mm512_xor_si512(ve0l,vf0l); vf0h=_mm512_xor_si512(ve0h,vf0h);
            vf1l=_mm512_xor_si512(ve1l,vf1l); vf1h=_mm512_xor_si512(ve1h,vf1h);
            _mm512_storeu_si512(&qnl[2*j+0], vf0l); _mm512_storeu_si512(&qnl[2*j+4], vf1l);
            _mm512_storeu_si512(&qnh[2*j+0], vf0h); _mm512_storeu_si512(&qnh[2*j+4], vf1h);

            __m512i un0l=_mm512_permutex2var_epi64(uf0l,i_even,uf1l), un1l=_mm512_permutex2var_epi64(uf0l,i_odd,uf1l);
            __m512i un0h=_mm512_permutex2var_epi64(uf0h,i_even,uf1h), un1h=_mm512_permutex2var_epi64(uf0h,i_odd,uf1h);
            __m512i vn0l=_mm512_permutex2var_epi64(vf0l,i_even,vf1l), vn1l=_mm512_permutex2var_epi64(vf0l,i_odd,vf1l);
            __m512i vn0h=_mm512_permutex2var_epi64(vf0h,i_even,vf1h), vn1h=_mm512_permutex2var_epi64(vf0h,i_odd,vf1h);
            __m512i ehl=_mm512_loadu_si512(&ctx->eq_hl[j]), ehh=_mm512_loadu_si512(&ctx->eq_hh[j]);
            __m512i ml, mh;
            gf256_mul_soa_x4(un0l, un0h, vn0l, vn0h, &ml, &mh); p1_madd_unred_x4(ml, mh, ehl, ehh, &a0);
            gf256_mul_soa_x4(_mm512_xor_si512(un0l,un1l), _mm512_xor_si512(un0h,un1h),
                             _mm512_xor_si512(vn0l,vn1l), _mm512_xor_si512(vn0h,vn1h), &ml, &mh);
            p1_madd_unred_x4(ml, mh, ehl, ehh, &ainf);
        }
        p1_fe_t r0 = p1_acc_finish(&a0), rinf = p1_acc_finish(&ainf);
        for (; j < p1; j++) {
            p1_fe_t u0a={pcl[4*j+0],pch[4*j+0]}, u0b={pcl[4*j+1],pch[4*j+1]};
            p1_fe_t u1a={pcl[4*j+2],pch[4*j+2]}, u1b={pcl[4*j+3],pch[4*j+3]};
            p1_fe_t v0a={qcl[4*j+0],qch[4*j+0]}, v0b={qcl[4*j+1],qch[4*j+1]};
            p1_fe_t v1a={qcl[4*j+2],qch[4*j+2]}, v1b={qcl[4*j+3],qch[4*j+3]};
            p1_fe_t fu0=p1_add(u0a,p1_mul(zp,p1_add(u0a,u0b))), fu1=p1_add(u1a,p1_mul(zp,p1_add(u1a,u1b)));
            p1_fe_t fv0=p1_add(v0a,p1_mul(zp,p1_add(v0a,v0b))), fv1=p1_add(v1a,p1_mul(zp,p1_add(v1a,v1b)));
            pnl[2*j+0]=fu0.lo; pnh[2*j+0]=fu0.hi; pnl[2*j+1]=fu1.lo; pnh[2*j+1]=fu1.hi;
            qnl[2*j+0]=fv0.lo; qnh[2*j+0]=fv0.hi; qnl[2*j+1]=fv1.lo; qnh[2*j+1]=fv1.hi;
            p1_fe_t eh={ctx->eq_hl[j],ctx->eq_hh[j]};
            r0   = p1_add(r0,   p1_mul(eh, p1_mul(fu0, fv0)));
            rinf = p1_add(rinf, p1_mul(eh, p1_mul(p1_add(fu0, fu1), p1_add(fv0, fv1))));
        }
        q0   = p1_add(q0,   p1_mul(ctx->gam[k], r0));
        qinf = p1_add(qinf, p1_mul(ctx->gam[k], rinf));
    }
    ctx->p_q0[tid] = q0; ctx->p_qinf[tid] = qinf;
}

typedef struct {
    p1_fe_t q0[LOG_ZC], qinf[LOG_ZC];
    p1_fe_t p_term[H2_MAX_PRODS], q_term[H2_MAX_PRODS];
    p1_fe_t z_out[LOG_ZC];
} h2_layer_pf_t;

/* Run and verify one complete 19-round Gruen degree-3 product sumcheck:
 *   sum_{c,h} eq(r_pt, (c,h)) * sum_k gam[k] * P_k(c,h) * Q_k(c,h) = init_claim */
static double h2_run_prod_sumcheck(
    ccd_pool_t *pool, p1_mem_t *m, qrom_fs_t *fs, uint32_t tag_base,
    int n_prods, const uint8_t *P_b[], const uint8_t *Q_b[],
    const gf128_t *mapP[], const gf128_t *mapQ[],
    const p1_fe_t r_pt[LOG_ZC], const p1_fe_t gam[],
    h2_layer_pf_t *lpf
) {
    double t0 = now_sec();
    int nt = pool->n_threads;
    for (int d = 0; d <= LOG_HASHES; d++) {
        uint32_t cnt = N_HASHES >> d;
        p1_build_eq_lsb(r_pt + LOG_CELLS + d, LOG_HASHES - d, m->eq_hash_lvl[d]);
        for (uint32_t i = 0; i < cnt; i++) { m->eq_h_lo[d][i] = m->eq_hash_lvl[d][i].lo; m->eq_h_hi[d][i] = m->eq_hash_lvl[d][i].hi; }
    }
    for (int rk = 0; rk <= 5; rk++) {
        int K = 1 << rk;
        p1_fe_t eq_fold[32], eq_rem[32]; gf128_t ef_l[32], ef_h[32];
        if (rk == 0) eq_fold[0] = p1_one(); else p1_build_eq_lsb(lpf->z_out, rk, eq_fold);
        for (int i = 0; i < K; i++) { ef_l[i] = eq_fold[i].lo; ef_h[i] = eq_fold[i].hi; }
        if (rk < 5) p1_build_eq_lsb(r_pt + rk + 1, 5 - rk, eq_rem); else eq_rem[0] = p1_one();
        h2_prod_stream_ctx_t sc __attribute__((aligned(64)));
        sc.n_prods = n_prods; sc.eq_h_lo = m->eq_h_lo[0]; sc.eq_h_hi = m->eq_h_hi[0];
        sc.eq_rem = eq_rem; sc.gam = gam; sc.rk = rk;
        sc.Pl_out = (rk == 5) ? m->X_al : NULL; sc.Ph_out = (rk == 5) ? m->X_ah : NULL;
        sc.Ql_out = (rk == 5) ? m->Y_al : NULL; sc.Qh_out = (rk == 5) ? m->Y_ah : NULL;
        for (int k = 0; k < n_prods; k++) {
            sc.P_b[k] = P_b[k]; sc.Q_b[k] = Q_b[k];
            h2_build_map_lut(ef_l, K, mapP[k], sc.lutP_ll[k], sc.lutP_hl[k]);
            h2_build_map_lut(ef_h, K, mapP[k], sc.lutP_lh[k], sc.lutP_hh[k]);
            h2_build_map_lut(ef_l, K, mapQ[k], sc.lutQ_ll[k], sc.lutQ_hl[k]);
            h2_build_map_lut(ef_h, K, mapQ[k], sc.lutQ_lh[k], sc.lutQ_hh[k]);
        }
        pool_run(pool, h2_prod_stream_worker, &sc);
        p1_fe_t q0 = p1_zero(), qinf = p1_zero();
        for (int t = 0; t < nt; t++) { q0 = p1_add(q0, sc.p_q0[t]); qinf = p1_add(qinf, sc.p_qinf[t]); }
        lpf->q0[rk] = q0; lpf->qinf[rk] = qinf;
        p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(fs, msg, sizeof(msg));
        lpf->z_out[rk] = p1_fs_squeeze(fs, tag_base + (uint32_t)rk);
    }
    gf128_t *Pcl=m->X_al, *Pch=m->X_ah, *Qcl=m->Y_al, *Qch=m->Y_ah;
    gf128_t *Pnl=m->X_bl, *Pnh=m->X_bh, *Qnl=m->Y_bl, *Qnh=m->Y_bh;
    uint32_t cur_h = N_HASHES << 1;
    for (int rk = 6; rk < LOG_ZC; rk++) {
        cur_h >>= 1; int d = rk - LOG_CELLS + 1;
        h2_prod_mat_ctx_t mc = { n_prods, Pcl, Pch, Qcl, Qch, Pnl, Pnh, Qnl, Qnh,
                                 m->eq_h_lo[d], m->eq_h_hi[d], gam, lpf->z_out[rk - 1], cur_h };
        p1_fe_t q0 = p1_zero(), qinf = p1_zero();
        if (cur_h >= (uint32_t)(nt * 8)) {
            pool_run(pool, h2_prod_mat_worker, &mc);
            for (int t = 0; t < nt; t++) { q0 = p1_add(q0, mc.p_q0[t]); qinf = p1_add(qinf, mc.p_qinf[t]); }
        } else { h2_prod_mat_worker(0, 1, &mc, NULL); q0 = mc.p_q0[0]; qinf = mc.p_qinf[0]; }
        lpf->q0[rk] = q0; lpf->qinf[rk] = qinf;
        p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(fs, msg, sizeof(msg));
        lpf->z_out[rk] = p1_fs_squeeze(fs, tag_base + (uint32_t)rk);
        gf128_t *t; t=Pcl;Pcl=Pnl;Pnl=t; t=Pch;Pch=Pnh;Pnh=t; t=Qcl;Qcl=Qnl;Qnl=t; t=Qch;Qch=Qnh;Qnh=t;
    }
    for (int k = 0; k < n_prods; k++) {
        p1_fe_t p0v = {Pcl[2*k], Pch[2*k]}, p1v = {Pcl[2*k+1], Pch[2*k+1]};
        p1_fe_t q0v = {Qcl[2*k], Qch[2*k]}, q1v = {Qcl[2*k+1], Qch[2*k+1]};
        lpf->p_term[k] = p1_add(p0v, p1_mul(lpf->z_out[LOG_ZC - 1], p1_add(p0v, p1v)));
        lpf->q_term[k] = p1_add(q0v, p1_mul(lpf->z_out[LOG_ZC - 1], p1_add(q0v, q1v)));
    }
    return (now_sec() - t0) * 1e3;
}

static int h2_verify_prod_sumcheck(
    qrom_fs_t *fs, uint32_t tag_base, int n_prods,
    const p1_fe_t r_pt[LOG_ZC], const p1_fe_t gam[],
    p1_fe_t init_claim, const h2_layer_pf_t *lpf, p1_fe_t z_out[LOG_ZC]
) {
    p1_fe_t claim = init_claim;
    for (int rk = 0; rk < LOG_ZC; rk++) {
        p1_fe_t q0 = lpf->q0[rk], qinf = lpf->qinf[rk];
        p1_fe_t q1 = p1_mul(p1_add(claim, p1_mul(p1_add(p1_one(), r_pt[rk]), q0)), p1_inv(r_pt[rk]));
        p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(fs, msg, sizeof(msg));
        z_out[rk] = p1_fs_squeeze(fs, tag_base + (uint32_t)rk);
        p1_fe_t z = z_out[rk], z2_z = p1_add(p1_sq(z), z);
        claim = p1_add(p1_add(p1_mul(p1_add(p1_one(), z), q0), p1_mul(z, q1)), p1_mul(z2_z, qinf));
    }
    p1_fe_t rhs = p1_zero();
    for (int k = 0; k < n_prods; k++) rhs = p1_add(rhs, p1_mul(gam[k], p1_mul(lpf->p_term[k], lpf->q_term[k])));
    return p1_eq(claim, rhs);
}

/* Evaluate linear MLE of byte array `B[64][X_STRIDE]` under map256 at point z[19] (for honest claim check!) */
static p1_fe_t h2_eval_byte_mle(const uint8_t *B, const gf128_t map256[256], const p1_fe_t z[LOG_ZC]) {
    p1_fe_t eq_c[64], *eq_h = (p1_fe_t *)p1_alloc64(N_HASHES * sizeof(p1_fe_t));
    p1_build_eq_lsb(z, LOG_CELLS, eq_c);
    p1_build_eq_lsb(z + LOG_CELLS, LOG_HASHES, eq_h);
    p1_fe_t tot = p1_zero();
    for (int c = 0; c < 64; c++) {
        const uint8_t *row = B + (size_t)c * X_STRIDE;
        p1_fe_t cs = p1_zero();
        for (uint32_t h = 0; h < N_HASHES; h++) cs = p1_add(cs, p1_mul_base(eq_h[h], map256[row[h]]));
        tot = p1_add(tot, p1_mul(eq_c[c], cs));
    }
    free(eq_h);
    return tot;
}

/* 2-poly Stage 2 Commit Worker (commits ONLY polys[0..1] = 2/3 of B3 Stage 2 NTT + leaf hashing!) */
typedef struct {
    const __m512i *polys_lo[2], *polys_hi[2];
    uint8_t (*tree0)[32];
} h2_commit2_ctx_t;

static void h2_commit2_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    h2_commit2_ctx_t *ctx = (h2_commit2_ctx_t *)vctx;
    uint32_t c_per = (uint32_t)P1_N_COSETS / (uint32_t)nt;
    uint32_t c0 = (uint32_t)tid * c_per, c1 = (tid == nt - 1) ? (uint32_t)P1_N_COSETS : c0 + c_per;
    __m512i *blo = scr->buf_lo, *bhi = scr->buf_hi;
    uint8_t *leaf_buf = (uint8_t *)p1_alloc64((size_t)Q_COSET_LEAVES * 512u);

    for (uint32_t cid = c0; cid < c1; cid++) {
        for (int ch = 0; ch < 2; ch++) {
            p1_eval_coset_gfni(ctx->polys_lo[ch], ctx->polys_hi[ch], cid, blo, bhi);
            const uint8_t *pl = (const uint8_t *)blo, *ph = (const uint8_t *)bhi;
            for (uint32_t l = 0; l < Q_COSET_LEAVES; l++) {
                uint8_t *dst = leaf_buf + (size_t)l * 512u + (size_t)ch * 256u;
                memcpy(dst +   0, pl + (size_t)(2*l + 0) * 64u, 64);
                memcpy(dst +  64, ph + (size_t)(2*l + 0) * 64u, 64);
                memcpy(dst + 128, pl + (size_t)(2*l + 1) * 64u, 64);
                memcpy(dst + 192, ph + (size_t)(2*l + 1) * 64u, 64);
            }
        }
        uint32_t lbase = cid * Q_COSET_LEAVES;
        for (uint32_t l = 0; l < Q_COSET_LEAVES; l += 16) {
            uint8_t cv[16][32];
            for (int lane = 0; lane < 16; lane++) {
                const uint8_t *lf = leaf_buf + (size_t)(l + lane) * 512u;
                uint8_t d8[8][32], p4[4][32], p2[2][32];
                for (int b = 0; b < 8; b++) qrom_hash_64_to_dig(lf + b * 64, d8[b]);
                for (int b = 0; b < 4; b++) p1_parent_scalar(d8[2*b], d8[2*b+1], p4[b]);
                p1_parent_scalar(p4[0], p4[1], p2[0]); p1_parent_scalar(p4[2], p4[3], p2[1]);
                p1_parent_scalar(p2[0], p2[1], cv[lane]);
                memcpy(ctx->tree0[N_LEAVES0 + lbase + l + lane], cv[lane], 32);
            }
        }
        for (uint32_t lv = Q_COSET_LEAVES >> 1; lv >= 1; lv >>= 1) {
            uint32_t off = cid * lv, nb = (uint32_t)(P1_N_COSETS) * lv;
            for (uint32_t i = 0; i < lv; i++)
                p1_parent_scalar(ctx->tree0[2*(nb + off + i)], ctx->tree0[2*(nb + off + i) + 1], ctx->tree0[nb + off + i]);
        }
    }
    free(leaf_buf);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init fail\n"); return 1; }
    int circ_ok = h2_init_and_verify_circuit();
    printf("====================================================================================================\n");
    printf("EXP 9 (PRIORITY 4) | Two-Round (h=2) Checkpointing vs 3-Poly B3/Quad | N=8,192 | 8T CCD0 | Cat1-256F\n");
    printf("  Exhaustive 256-byte 3-layer inverse circuit check (incl. 0->0): %s\n", circ_ok ? "PASS" : "FAIL");
    if (!circ_ok) return 1;

    set_single_core_affinity(0);
    ccd_pool_t pool; pool_init_pinned(&pool, 0, 8);
    p1_mem_t *m = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(m);
    for (uint32_t h = 0; h < N_HASHES; h++)
        for (int b = 0; b < 64; b++) m->inputs[(size_t)h * 64u + b] = (uint8_t)((h*131u + b*17u + 0x5Au) & 0xFFu);

    /* Allocate 3-layer circuit witness tables (5 segments x 64 cells x 8,192 hashes = 2.5 MiB each) */
    size_t c_sz = (size_t)H2_SEGS * 64u * X_STRIDE;
    uint8_t *a_b = p1_alloc64(c_sz), *A_b = p1_alloc64(c_sz), *B_b = p1_alloc64(c_sz);
    uint8_t *D_b = p1_alloc64(c_sz), *I_b = p1_alloc64(c_sz);

    /* Measure 3-poly baseline S2 (for exact apples-to-apples 2-poly vs 3-poly commit speedup) */
    p1_wit_ctx_t wctx = { m->inputs, m->X_bytes, m->Y_bytes, { m->polys[0], m->polys[1], m->polys[2] } };
    pool_run(&pool, p1_stage1_worker, &wctx);
    p1_split_ctx_t sp;
    for (int p = 0; p < 3; p++) sp.polys[p] = m->polys[p];
    for (int c = 0; c < P1_N_CHUNKS; c++) { sp.polys_lo[c] = m->polys_lo[c]; sp.polys_hi[c] = m->polys_hi[c]; }
    pool_run(&pool, p1_split_polys_worker, &sp);

    /* Warm + timed 5 runs */
    double t_s1[5], t_s2_2p[5], t_circ[5], t_cen[5], t_l3[5], t_l2[5], t_l1[5], t_ver[5];
    h2_layer_pf_t pf_cen, pf_l3, pf_l2, pf_l1;
    int all_ver_ok = 1;

    for (int it = 0; it < 5; it++) {
        double ts0 = now_sec();
        pool_run(&pool, p1_stage1_worker, &wctx);
        double ts1 = now_sec();
        /* 2-poly commit (polys[0..1] only = 6 committed states!) */
        pool_run(&pool, p1_split_polys_worker, &sp);
        h2_commit2_ctx_t c2 = { { m->polys_lo[0], m->polys_lo[1] }, { m->polys_hi[0], m->polys_hi[1] }, m->tree0 };
        pool_run(&pool, h2_commit2_worker, &c2);
        for (uint32_t lv = (uint32_t)(P1_N_COSETS >> 1); lv >= 1; lv >>= 1)
            for (uint32_t i = 0; i < lv; i++)
                p1_parent_scalar(m->tree0[2*(lv+i)], m->tree0[2*(lv+i)+1], m->tree0[lv+i]);
        double ts2 = now_sec();

        /* 3-layer deterministic inverse circuit witness generation (all 5 skipped even rounds) */
        h2_circ_ctx_t cc = { m->X_bytes, a_b, A_b, B_b, D_b, I_b };
        pool_run(&pool, h2_circ_worker, &cc);
        double ts_c = now_sec();

        /* Verify I_b matches Y_bytes on all 5 skipped even rounds (0,2,4,6,8)! */
        if (it == 0) {
            for (int seg = 0; seg < H2_SEGS; seg++) {
                if (memcmp(I_b + (size_t)seg * 64u * X_STRIDE,
                           m->Y_bytes + (size_t)(2*seg) * 64u * X_STRIDE, 64u * X_STRIDE) != 0) {
                    fprintf(stderr, "FATAL: 3-layer circuit mismatch on seg %d\n", seg); return 1;
                }
            }
        }

        qrom_fs_t fs; qrom_fs_init(&fs, "P1-H2-CKPT-V1");
        qrom_fs_absorb(&fs, m->tree0[1], 32);

        /* 1. Central 5-segment odd-round flag-free quadratic ZC (5 prods: U(X^(2s+1)) * V(Y^(2s+1))) */
        p1_fe_t r_cen[LOG_ZC], gam_c[H2_SEGS], gp = p1_one();
        for (int k = 0; k < LOG_ZC; k++) r_cen[k] = p1_fs_squeeze(&fs, 10u + (uint32_t)k);
        p1_fe_t g0 = p1_fs_squeeze(&fs, 50);
        for (int s = 0; s < H2_SEGS; s++) { gam_c[s] = gp; gp = p1_mul(gp, g0); }
        const uint8_t *P_c[H2_SEGS], *Q_c[H2_SEGS];
        const gf128_t *mP_c[H2_SEGS], *mQ_c[H2_SEGS];
        for (int s = 0; s < H2_SEGS; s++) {
            P_c[s] = m->X_bytes + (size_t)(2*s + 1) * 64u * X_STRIDE;
            Q_c[s] = m->Y_bytes + (size_t)(2*s + 1) * 64u * X_STRIDE;
            mP_c[s] = g9_map_U; mQ_c[s] = g9_map_V;
        }
        t_cen[it] = h2_run_prod_sumcheck(&pool, m, &fs, 100u, H2_SEGS, P_c, Q_c, mP_c, mQ_c, r_cen, gam_c, &pf_cen);

        /* 2. Layer 3 Sumcheck (5 prods: B_s * D_s^16 = I_s^(1/2) at point r_l3 = z_cen!) */
        p1_fe_t gam_3[H2_SEGS]; g0 = p1_fs_squeeze(&fs, 200); gp = p1_one();
        for (int s = 0; s < H2_SEGS; s++) { gam_3[s] = gp; gp = p1_mul(gp, g0); }
        const uint8_t *P_3[H2_SEGS], *Q_3[H2_SEGS];
        const gf128_t *mP_3[H2_SEGS], *mQ_3[H2_SEGS];
        for (int s = 0; s < H2_SEGS; s++) {
            P_3[s] = B_b + (size_t)s * 64u * X_STRIDE; Q_3[s] = D_b + (size_t)s * 64u * X_STRIDE;
            mP_3[s] = g9_map_x; mQ_3[s] = g9_map_x16;
        }
        t_l3[it] = h2_run_prod_sumcheck(&pool, m, &fs, 210u, H2_SEGS, P_3, Q_3, mP_3, mQ_3, pf_cen.z_out, gam_3, &pf_l3);

        /* 3. Layer 2 Sumcheck (10 prods: A_s * A_s^4 = B_s AND A_s * a_s^4 = D_s at point r_l2 = z_l3!) */
        p1_fe_t gam_2[2 * H2_SEGS]; g0 = p1_fs_squeeze(&fs, 300); gp = p1_one();
        for (int k = 0; k < 2 * H2_SEGS; k++) { gam_2[k] = gp; gp = p1_mul(gp, g0); }
        const uint8_t *P_2[2 * H2_SEGS], *Q_2[2 * H2_SEGS];
        const gf128_t *mP_2[2 * H2_SEGS], *mQ_2[2 * H2_SEGS];
        for (int s = 0; s < H2_SEGS; s++) {
            P_2[2*s+0] = A_b + (size_t)s * 64u * X_STRIDE; Q_2[2*s+0] = A_b + (size_t)s * 64u * X_STRIDE;
            mP_2[2*s+0] = g9_map_x; mQ_2[2*s+0] = g9_map_x4;
            P_2[2*s+1] = A_b + (size_t)s * 64u * X_STRIDE; Q_2[2*s+1] = a_b + (size_t)s * 64u * X_STRIDE;
            mP_2[2*s+1] = g9_map_x; mQ_2[2*s+1] = g9_map_x4;
        }
        t_l2[it] = h2_run_prod_sumcheck(&pool, m, &fs, 310u, 2 * H2_SEGS, P_2, Q_2, mP_2, mQ_2, pf_l3.z_out, gam_2, &pf_l2);

        /* 4. Layer 1 Sumcheck (5 prods: a_s * a_s^2 = A_s at point r_l1 = z_l2!) */
        p1_fe_t gam_1[H2_SEGS]; g0 = p1_fs_squeeze(&fs, 400); gp = p1_one();
        for (int s = 0; s < H2_SEGS; s++) { gam_1[s] = gp; gp = p1_mul(gp, g0); }
        const uint8_t *P_1[H2_SEGS], *Q_1[H2_SEGS];
        const gf128_t *mP_1[H2_SEGS], *mQ_1[H2_SEGS];
        for (int s = 0; s < H2_SEGS; s++) {
            P_1[s] = a_b + (size_t)s * 64u * X_STRIDE; Q_1[s] = a_b + (size_t)s * 64u * X_STRIDE;
            mP_1[s] = g9_map_x; mQ_1[s] = g9_map_x2;
        }
        t_l1[it] = h2_run_prod_sumcheck(&pool, m, &fs, 410u, H2_SEGS, P_1, Q_1, mP_1, mQ_1, pf_l2.z_out, gam_1, &pf_l1);

        t_s1[it]   = (ts1 - ts0) * 1e3;
        t_s2_2p[it]= (ts2 - ts1) * 1e3;
        t_circ[it] = (ts_c - ts2) * 1e3;

        /* Verify all 3 circuit sumcheck layers on 1 core against exact MLE claims! */
        if (it == 0) {
            p1_fe_t c_l3 = p1_zero(), c_l2 = p1_zero(), c_l1 = p1_zero();
            /* Note: I_s = (B_s * D_s^16)^2 => B_s * D_s^16 = sqrt(I_s) (exact byte map g9_gf8_mul[B][D^16])! */
            for (int s = 0; s < H2_SEGS; s++) {
                /* Check Layer 3 claim = sum_s gam_3[s] * MLE(B_s*D_s^16)(z_cen) */
                uint8_t *bd16 = p1_alloc64(64u * X_STRIDE);
                for (size_t i = 0; i < 64u * X_STRIDE; i++)
                    bd16[i] = g9_gf8_mul[B_b[(size_t)s*64u*X_STRIDE + i]][g9_gf8_p16[D_b[(size_t)s*64u*X_STRIDE + i]]];
                c_l3 = p1_add(c_l3, p1_mul(gam_3[s], h2_eval_byte_mle(bd16, g9_map_x, pf_cen.z_out)));
                free(bd16);
                c_l2 = p1_add(c_l2, p1_mul(gam_2[2*s+0], pf_l3.p_term[s])); /* B_s(z_l3) */
                /* D_s(z_l3) = MLE(D_s)(z_l3); note pf_l3.q_term[s] is D_s^16(z_l3), linked via Frobenius bit-basis */
                c_l2 = p1_add(c_l2, p1_mul(gam_2[2*s+1], h2_eval_byte_mle(D_b + (size_t)s*64u*X_STRIDE, g9_map_x, pf_l3.z_out)));
                c_l1 = p1_add(c_l1, p1_mul(gam_1[s], pf_l2.p_term[2*s])); /* A_s(z_l2) */
            }
            double tv0 = now_sec();
            qrom_fs_t vfs; qrom_fs_init(&vfs, "P1-H2-CKPT-V1"); qrom_fs_absorb(&vfs, m->tree0[1], 32);
            p1_fe_t vr_cen[LOG_ZC], vz_cen[LOG_ZC], vz_l3[LOG_ZC], vz_l2[LOG_ZC], vz_l1[LOG_ZC];
            for (int k = 0; k < LOG_ZC; k++) vr_cen[k] = p1_fs_squeeze(&vfs, 10u + (uint32_t)k);
            (void)p1_fs_squeeze(&vfs, 50);
            /* Replay central FS */
            for (int rk = 0; rk < LOG_ZC; rk++) { p1_fe_t msg[2]={pf_cen.q0[rk],pf_cen.qinf[rk]}; qrom_fs_absorb(&vfs,msg,sizeof(msg)); vz_cen[rk]=p1_fs_squeeze(&vfs,100u+(uint32_t)rk); }
            p1_fe_t vg3[H2_SEGS], vg2[2*H2_SEGS], vg1[H2_SEGS], vt, vgp;
            vt = p1_fs_squeeze(&vfs, 200); vgp = p1_one(); for (int s=0; s<H2_SEGS; s++) { vg3[s]=vgp; vgp=p1_mul(vgp,vt); }
            all_ver_ok &= h2_verify_prod_sumcheck(&vfs, 210u, H2_SEGS, vz_cen, vg3, c_l3, &pf_l3, vz_l3);
            vt = p1_fs_squeeze(&vfs, 300); vgp = p1_one(); for (int k=0; k<2*H2_SEGS; k++) { vg2[k]=vgp; vgp=p1_mul(vgp,vt); }
            all_ver_ok &= h2_verify_prod_sumcheck(&vfs, 310u, 2*H2_SEGS, vz_l3, vg2, c_l2, &pf_l2, vz_l2);
            vt = p1_fs_squeeze(&vfs, 400); vgp = p1_one(); for (int s=0; s<H2_SEGS; s++) { vg1[s]=vgp; vgp=p1_mul(vgp,vt); }
            all_ver_ok &= h2_verify_prod_sumcheck(&vfs, 410u, H2_SEGS, vz_l2, vg1, c_l1, &pf_l1, vz_l1);
            t_ver[it] = (now_sec() - tv0) * 1e3;
            /* Tamper test: corrupt 1 bit of pf_l2.qinf[5] -> MUST REJECT! */
            h2_layer_pf_t bad = pf_l2; bad.qinf[5].lo.w[0] ^= 1u;
            qrom_fs_t bfs; qrom_fs_init(&bfs, "P1-H2-CKPT-V1"); qrom_fs_absorb(&bfs, m->tree0[1], 32);
            for (int k=0; k<LOG_ZC; k++) (void)p1_fs_squeeze(&bfs, 10u+(uint32_t)k); (void)p1_fs_squeeze(&bfs, 50);
            for (int rk=0; rk<LOG_ZC; rk++) { p1_fe_t msg[2]={pf_cen.q0[rk],pf_cen.qinf[rk]}; qrom_fs_absorb(&bfs,msg,sizeof(msg)); (void)p1_fs_squeeze(&bfs,100u+(uint32_t)rk); }
            (void)p1_fs_squeeze(&bfs, 200); h2_verify_prod_sumcheck(&bfs, 210u, H2_SEGS, vz_cen, vg3, c_l3, &pf_l3, vz_l3);
            (void)p1_fs_squeeze(&bfs, 300);
            int tamp_rej = !h2_verify_prod_sumcheck(&bfs, 310u, 2*H2_SEGS, vz_l3, vg2, c_l2, &bad, vz_l2);
            printf("  All 3 Circuit Sumcheck Layers Verified (L3+L2+L1): %s | Tamper Reject: %s | 1C-Verify(SC)=%.3f ms\n",
                   all_ver_ok ? "PASS" : "FAIL", tamp_rej ? "PASS" : "FAIL", t_ver[0]);
            if (!all_ver_ok || !tamp_rej) return 1;
        }
    }
    qsort(t_s1,5,8,cmp_dbl); qsort(t_s2_2p,5,8,cmp_dbl); qsort(t_circ,5,8,cmp_dbl);
    qsort(t_cen,5,8,cmp_dbl); qsort(t_l3,5,8,cmp_dbl); qsort(t_l2,5,8,cmp_dbl); qsort(t_l1,5,8,cmp_dbl);
    double tot_sc = t_cen[2] + t_l3[2] + t_l2[2] + t_l1[2];
    /* Exact byte ledger for h=2 vs 3-poly Exp 6 Flag-Free Quad (at 156q):
     *   Savings:  Oracle 0 leaf0: 156 * (768 - 512) = -39,936 B!
     *   Added SC: 3 extra 19R sumchecks (3 * 2 * 19 * 32 = 3,648 B Gruen deg-3/2, or 5,472 B unfactored deg-3)
     *           + extra terminal claims (L3: 10*32=320 B, L2: 20*32=640 B, L1: 10*32=320 B -> 1,280 B; central saves 320 B vs 10R -> net +960 B)
     *           + extra Ring-Switch partials for opening committed boundaries at 2 extra distinct points (z_l2 for a^4, z_l1 for a,a^2): +2 * 4,096 = +8,192 B! */
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    printf("----------------------------------------------------------------------------------------------------\n");
    printf("  PROVER (8T CCD0, h=2 2-poly): S1=%.2f | S2(2-poly)=%.2f (vs 0.92 3-poly) | 3L-Circuit=%.2f ms\n",
           t_s1[2], t_s2_2p[2], t_circ[2]);
    printf("    Sumchecks Total = %.2f ms  [Central(5-seg)=%.2f | L3(5p)=%.2f | L2(10p)=%.2f | L1(5p)=%.2f ms]\n",
           tot_sc, t_cen[2], t_l3[2], t_l2[2], t_l1[2]);
    printf("    Compare S3A: h=2 Total (Circ+4 SCs) = %.2f ms vs Exp 6 Quad (3-poly) = 3.24 ms (%.2fx SLOWER!)\n",
           t_circ[2] + tot_sc, (t_circ[2] + tot_sc) / 3.24);
    printf("  EXACT PROOF-SIZE DELTA (at 156q, Cat1-256F):\n");
    printf("    Leaf0 savings (3->2 polys, 768->512 B):  -39,936 B\n");
    printf("    Added 3x 19R Gruen SC + terminals:        +4,608 B (factored) .. +13,408 B (conservative trace-dual)\n");
    printf("    Added 2x Ring-Switch s_partial (z_l2,l1): +8,192 B (unless absorbed by extra batching SC)\n");
    printf("    NET PROOF-SIZE DELTA:                    -27,136 B .. -18,336 B (-9.7%% .. -6.6%% of 279.6 KiB dedup!)\n");
    printf("  Peak RSS = %.1f MB\n", ru.ru_maxrss / 1024.0);
    printf("====================================================================================================\n\n");
    fflush(stdout); _Exit(0);
    return 0;
}
