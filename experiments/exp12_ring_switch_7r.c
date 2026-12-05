/* ============================================================================
 * EXP 12 (PRIORITY 3): 7-ROUND RING-SWITCH COMPRESSION (Mithril_Linear_Functionals §2)
 *   AGAINST CURRENT PHASE 1 CAT1-256F BACKEND (N=8,192, 156q)
 *
 *   Compares on identical application-independent synthetic workloads:
 *     1. 1-Family Control (Current Phase 1 B3: 1x s_partial = 4,096 B, 256-step Moore)
 *     2. 1-Family 7-Round Compressed (7x K scalars = 224 B -> saves -3,872 B, 128-step Frob!)
 *     3. 3-Family Multi-Claim Control (3 distinct low-lane masks: independent perms +
 *        connected chains + Merkle-node linear claim -> 3x s_partial = 12,288 B!)
 *     4. 3-Family 7-Round Compressed (STILL 7x K scalars = 224 B -> saves -12,064 B,
 *        reusing existing O1 partials d_tj with ZERO extra witness scan!)
 *
 *   Verifies:
 *     - Exact 128x128 trace-dual basis e_j^* check (Tr_{E/F2}(e_j^* e_k) == delta_{jk})
 *     - Exact trace-dual identity sum_{ij} h_{ij} b_{ij} == sum_{k=0..127} sigma^k(p_k)
 *     - Exact prover p_k from O1 partials (no extra witness scan)
 *     - Complete end-to-end 1-core verification (ZC + 7R-RS + 128-step Frob + WSC + FRI-4 + Merkle)
 *     - 5/5 adversarial tamper rejections (bad S-box, bad FF, forged R_round, bad witness bit,
 *       corrupted t_claim)
 *     - Fine-grained prover (O1, p_k+7R fold, T_t LUT, O2, WSC) & 1-core verifier timings
 * ============================================================================ */
#define P1_LOG_HASHES 13
#define P1_CAT1_256
#define P1_AVX512_S5  1
#define P1_GF8_R1     1
#define P1_GF8_R2     1

#define main p1_orig_main
#include "../engine/grostl_p1_engine.c"
#undef main

/* ==================== TRACE-DUAL BASIS e_j^* IN GF(2^128) ==================== */
static gf128_t g12_beta_dual[128]; /* Trace-dual to g_beta[0..127] in GF(2^128) */

static int e12_gf128_trace(gf128_t x) {
    gf128_t acc = x, cur = x;
    for (int k = 1; k < 128; k++) { cur = gf128_sq(cur); acc = gf128_add(acc, cur); }
    return (int)(acc.w[0] & 1u);
}

static int e12_init_trace_dual(void) {
    /* Solve M * X = I over GF(2) where M[j][m] = Tr(g_beta[j] * 2^m) (0 <= j, m < 128) */
    uint64_t M[128][2], Inv[128][2];
    memset(M, 0, sizeof(M)); memset(Inv, 0, sizeof(Inv));
    for (int j = 0; j < 128; j++) {
        Inv[j][j >> 6] = 1ULL << (j & 63);
        for (int m = 0; m < 128; m++) {
            gf128_t bm = gf128_zero(); bm.w[m >> 5] = 1u << (m & 31);
            if (e12_gf128_trace(gf128_mul(g_beta[j], bm))) M[j][m >> 6] |= 1ULL << (m & 63);
        }
    }
    for (int col = 0; col < 128; col++) {
        int piv = -1;
        for (int r = col; r < 128; r++) if ((M[r][col >> 6] >> (col & 63)) & 1ULL) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != col) {
            uint64_t t0=M[col][0], t1=M[col][1]; M[col][0]=M[piv][0]; M[col][1]=M[piv][1]; M[piv][0]=t0; M[piv][1]=t1;
            t0=Inv[col][0]; t1=Inv[col][1]; Inv[col][0]=Inv[piv][0]; Inv[col][1]=Inv[piv][1]; Inv[piv][0]=t0; Inv[piv][1]=t1;
        }
        for (int r = 0; r < 128; r++) {
            if (r != col && ((M[r][col >> 6] >> (col & 63)) & 1ULL)) {
                M[r][0]   ^= M[col][0];   M[r][1]   ^= M[col][1];
                Inv[r][0] ^= Inv[col][0]; Inv[r][1] ^= Inv[col][1];
            }
        }
    }
    /* Column j of Inv (= row j of M^{-T}) gives e_j^*! Wait: (M * Inv)[a][b] = sum_m M[a][m]*Inv[m][b] = delta_{ab},
     * so for fixed b, e_b^* = sum_m Inv[m][b] * 2^m! */
    for (int b = 0; b < 128; b++) {
        gf128_t e = gf128_zero();
        for (int m = 0; m < 128; m++)
            if ((Inv[m][b >> 6] >> (b & 63)) & 1ULL) e.w[m >> 5] |= 1u << (m & 31);
        g12_beta_dual[b] = e;
    }
    /* Exhaustive 128x128 verification: Tr(e_j^* * g_beta[k]) == (j == k) */
    for (int j = 0; j < 128; j++)
        for (int k = 0; k < 128; k++)
            if (e12_gf128_trace(gf128_mul(g12_beta_dual[j], g_beta[k])) != (j == k)) return 0;
    return 1;
}

static inline p1_fe_t e12_sigma_pow(p1_fe_t x, int p) {
    int s = ((p % 256) + 256) % 256;
    for (int i = 0; i < s; i++) x = p1_sq(x);
    return x;
}

static gf128_t g12_blo_m127[128];
static p1_fe_t g12_bhi_m127[128];

static void e12_init_basis_m127(void) {
    for (int w = 0; w < 128; w++) {
        p1_fe_t bl = p1_zero(), bh = p1_zero();
        bl.lo.w[w >> 5] = 1u << (w & 31);
        bh.hi.w[w >> 5] = 1u << (w & 31);
        /* sigma^{-127}(bl) = bl^(2^129) = bl^2 since bl in GF(2^128) has period 128! */
        g12_blo_m127[w] = gf128_sq(bl.lo);
        g12_bhi_m127[w] = e12_sigma_pow(bh, 129);
    }
}

/* 8T-parallel VPSHUFB 16x LUT builder for 7R Frobenius map T(z) = sum_{k=0..127} M_k * sigma^{-k}(z)! */
typedef struct {
    const p1_fe_t *M_k;
    p1_frob_lut_t *fb;
} e12_tlut_ctx_t;

static void e12_tlut_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e12_tlut_ctx_t *ctx = (e12_tlut_ctx_t *)vctx;
    int r0 = (16 * tid) / nt, r1 = (16 * (tid + 1)) / nt;
    for (int row = r0; row < r1; row++) {
        gf128_t ll[8], lh[8], hl[8], hh[8];
        for (int i = 0; i < 8; i++) {
            int w = row * 8 + i;
            gf128_t b_lo = g12_blo_m127[w];
            p1_fe_t b_hi = g12_bhi_m127[w];
            p1_fe_t al = p1_zero(), ah = p1_zero();
            for (int step = 0; step < 128; step++) {
                int k = 127 - step;
                al = p1_add(al, p1_mul_base(ctx->M_k[k], b_lo));
                ah = p1_add(ah, p1_mul(ctx->M_k[k], b_hi));
                b_lo = gf128_sq(b_lo); b_hi = p1_sq(b_hi);
            }
            ll[i] = al.lo; lh[i] = al.hi; hl[i] = ah.lo; hh[i] = ah.hi;
        }
        build_vpshufb_byte_row(ll, ctx->fb->ll_lo[row], ctx->fb->ll_hi[row]);
        build_vpshufb_byte_row(lh, ctx->fb->lh_lo[row], ctx->fb->lh_hi[row]);
        build_vpshufb_byte_row(hl, ctx->fb->hl_lo[row], ctx->fb->hl_hi[row]);
        build_vpshufb_byte_row(hh, ctx->fb->hh_lo[row], ctx->fb->hh_hi[row]);
    }
}

static void e12_build_T_lut_par(ccd_pool_t *pool, const p1_fe_t M_k[128], p1_frob_lut_t *fb) {
    e12_tlut_ctx_t c = { M_k, fb };
    pool_run(pool, e12_tlut_worker, &c);
}

/* 8T-parallel Legacy 256-step Moore LUT builder (scales w*Phi_alpha on 8 cores!) */
typedef struct {
    const p1_fe_t *c_frob;
    p1_frob_lut_t *fb;
} e12_mlut_ctx_t;

static void e12_mlut_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e12_mlut_ctx_t *ctx = (e12_mlut_ctx_t *)vctx;
    int r0 = (16 * tid) / nt, r1 = (16 * (tid + 1)) / nt;
    for (int row = r0; row < r1; row++) {
        gf128_t ll[8], lh[8], hl[8], hh[8];
        for (int i = 0; i < 8; i++) {
            int w = row * 8 + i;
            gf128_t b_lo = gf128_zero(); b_lo.w[w >> 5] = 1u << (w & 31);
            p1_fe_t b_hi = p1_zero();    b_hi.hi.w[w >> 5] = 1u << (w & 31);
            p1_fe_t al = p1_zero(), ah = p1_zero();
            for (int k = 0; k < 256; k++) {
                al = p1_add(al, p1_mul_base(ctx->c_frob[k], b_lo));
                ah = p1_add(ah, p1_mul(ctx->c_frob[k], b_hi));
                b_lo = gf128_sq(b_lo); b_hi = p1_sq(b_hi);
            }
            ll[i] = al.lo; lh[i] = al.hi; hl[i] = ah.lo; hh[i] = ah.hi;
        }
        build_vpshufb_byte_row(ll, ctx->fb->ll_lo[row], ctx->fb->ll_hi[row]);
        build_vpshufb_byte_row(lh, ctx->fb->lh_lo[row], ctx->fb->lh_hi[row]);
        build_vpshufb_byte_row(hl, ctx->fb->hl_lo[row], ctx->fb->hl_hi[row]);
        build_vpshufb_byte_row(hh, ctx->fb->hh_lo[row], ctx->fb->hh_hi[row]);
    }
}

static void e12_build_moore_lut_par(ccd_pool_t *pool, p1_fe_t alpha, p1_fe_t scale, p1_frob_lut_t *fb) {
    p1_fe_t cf[256], cur = scale;
    for (int k = 0; k < 256; k++) { cf[k] = cur; cur = p1_mul(cur, alpha); }
    e12_mlut_ctx_t c = { cf, fb };
    pool_run(pool, e12_mlut_worker, &c);
}

/* 8T-parallel computation of p_k[0..127] AND saved s_g[t][0..127] (reused directly for M_t!) */
typedef struct {
    int            n_fam;
    const p1_fe_t (*g_fam)[128];
    const p1_fe_t (*d_fam)[128];
    const p1_fe_t *fam_w;
    p1_fe_t       *p_k;
    p1_fe_t       (*s_g)[128];
} e12_pk_ctx_t;

static void e12_pk_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e12_pk_ctx_t *ctx = (e12_pk_ctx_t *)vctx;
    int s0 = (128 * tid) / nt, s1 = (128 * (tid + 1)) / nt;
    int k_hi = 127 - s0; /* starting k = 127 - s0 => power = 256 - k_hi = 129 + s0 */
    p1_fe_t cg[3][128], cd[3][128];
    for (int t = 0; t < ctx->n_fam; t++) {
        for (int j = 0; j < 128; j++) {
            cg[t][j] = e12_sigma_pow(p1_mul(ctx->fam_w[t], ctx->g_fam[t][j]), 256 - k_hi);
            cd[t][j] = e12_sigma_pow(ctx->d_fam[t][j], 256 - k_hi);
        }
    }
    for (int step = s0; step < s1; step++) {
        int k = 127 - step;
        p1_fe_t pk = p1_zero();
        for (int t = 0; t < ctx->n_fam; t++) {
            p1_fe_t sg = p1_zero(), sd = p1_zero();
            for (int j = 0; j < 128; j++) {
                sg = p1_add(sg, p1_mul_base(cg[t][j], g12_beta_dual[j]));
                sd = p1_add(sd, p1_mul_base(cd[t][j], g_beta[j]));
                cg[t][j] = p1_sq(cg[t][j]);
                cd[t][j] = p1_sq(cd[t][j]);
            }
            ctx->s_g[t][k] = sg;
            pk = p1_add(pk, p1_mul(sg, sd));
        }
        ctx->p_k[k] = pk;
    }
}

/* Reconstruct c[0..127] from gam7[0..6] */
static void e12_build_c_from_gam7(const p1_fe_t gam7[7], p1_fe_t c[128]) {
    c[0] = p1_one();
    for (int rd = 6; rd >= 0; rd--) {
        int b = 1 << (6 - rd);
        p1_fe_t g_cur = gam7[rd], sig_g[64];
        if (b == 1) sig_g[0] = g_cur;
        else {
            p1_fe_t cur = e12_sigma_pow(g_cur, 256 - (b - 1));
            for (int s = 0; s < b; s++) { sig_g[(b - 1) - s] = cur; cur = p1_sq(cur); }
        }
        for (int k = 0; k < b; k++) c[k + b] = p1_mul(c[k], sig_g[k]);
    }
}

/* Verifier-side 1-core M_t computation (reuses e12_build_c_from_gam7) */
static void e12_compute_M_coeffs(
    int n_fam, const p1_fe_t g_fam[3][128], const p1_fe_t fam_w[3],
    const p1_fe_t gam7[7], p1_fe_t M_t[3][128]
) {
    p1_fe_t c[128];
    e12_build_c_from_gam7(gam7, c);
    for (int t = 0; t < n_fam; t++) {
        p1_fe_t cg[128];
        for (int j = 0; j < 128; j++) cg[j] = e12_sigma_pow(p1_mul(fam_w[t], g_fam[t][j]), 129);
        for (int step = 0; step < 128; step++) {
            int k = 127 - step;
            p1_fe_t sg = p1_zero();
            for (int j = 0; j < 128; j++) {
                sg = p1_add(sg, p1_mul_base(cg[j], g12_beta_dual[j]));
                cg[j] = p1_sq(cg[j]);
            }
            M_t[t][k] = p1_mul(c[k], sg);
        }
    }
}

/* Multi-family O2 worker: applies T_0 to Wp_0 (all 3 polys) + optional T_1 to M-only + T_2 to O-only! */
typedef struct {
    int                  n_fam;
    const uint8_t       *polys[N_POLYS];
    const gf128_t       *Wp0_l, *Wp0_h;
    const p1_fe_t       *eq_hi0, *eq_hi1, *eq_hi2;
    const p1_fe_t       *w1_cb, *w2_cb; /* [512] compact (cell,bit) weights for M (poly0 st0) & O (poly2 st3) */
    const p1_frob_lut_t *fb[3];
    gf128_t             *T_lo[N_POLYS], *E_lo[N_POLYS], *E_hi[N_POLYS];
    p1_fe_t              p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} e12_o2_ctx_t;

static void e12_o2_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e12_o2_ctx_t *ctx = (e12_o2_ctx_t *)vctx;
    uint32_t hh_per = P1_N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = (tid == nt - 1) ? P1_N_HH : hh0 + hh_per;
    __m512i a0_lo=_mm512_setzero_si512(), a0_hi=_mm512_setzero_si512(), b0_lo=_mm512_setzero_si512(), b0_hi=_mm512_setzero_si512();
    __m512i a1_lo=_mm512_setzero_si512(), a1_hi=_mm512_setzero_si512(), b1_lo=_mm512_setzero_si512(), b1_hi=_mm512_setzero_si512();
    __m512i a2_lo=_mm512_setzero_si512(), a2_hi=_mm512_setzero_si512(), b2_lo=_mm512_setzero_si512(), b2_hi=_mm512_setzero_si512();

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i eh0l = gf128_bcast_x4(ctx->eq_hi0[hh].lo), eh0h = gf128_bcast_x4(ctx->eq_hi0[hh].hi);
        uint32_t v_base = hh << 11;
        for (int m = 0; m < N_POLYS; m++) {
            const __m512i *pm512 = (const __m512i *)ctx->polys[m];
            gf128_t *tl = ctx->T_lo[m], *el = ctx->E_lo[m], *eh = ctx->E_hi[m];
            const gf128_t *wpl = ctx->Wp0_l + (size_t)m * 2048u, *wph = ctx->Wp0_h + (size_t)m * 2048u;
            for (uint32_t u = 0; u < 2048; u += 16) {
                uint32_t blk = v_base + u;
                __m512i pin[4] = {
                    _mm512_load_si512(&pm512[(blk >> 2) + 0]), _mm512_load_si512(&pm512[(blk >> 2) + 1]),
                    _mm512_load_si512(&pm512[(blk >> 2) + 2]), _mm512_load_si512(&pm512[(blk >> 2) + 3])
                };
                __m512i t_out[4];
                apply_vpshufb_16x_zmm4(pin, g_beta_vpshufb_lo, g_beta_vpshufb_hi, t_out);
                for (int k = 0; k < 4; k++) _mm512_store_si512(&tl[blk + 4 * k], t_out[k]);

                __m512i wa_l[4], wa_h[4], eo_l[4], eo_h[4];
                for (int k = 0; k < 4; k++)
                    gf256_mul_soa_x4(eh0l, eh0h, _mm512_load_si512(&wpl[u + 4*k]), _mm512_load_si512(&wph[u + 4*k]), &wa_l[k], &wa_h[k]);
                p1_apply_frob256_16x_soa(wa_l, wa_h, ctx->fb[0], eo_l, eo_h);

                /* Family 1 (M: poly 0, st 0 => u in [0..511]) */
                if (ctx->n_fam >= 2 && m == 0 && u < 512u) {
                    p1_fe_t eh1 = ctx->eq_hi1[hh];
                    gf128_t wl1[16], wh1[16];
                    for (uint32_t k = 0; k < 16; k++) {
                        p1_fe_t wv = p1_mul(eh1, ctx->w1_cb[u + k]);
                        wl1[k] = wv.lo; wh1[k] = wv.hi;
                    }
                    __m512i in1l[4], in1h[4], o1l[4], o1h[4];
                    for (int k = 0; k < 4; k++) { in1l[k]=_mm512_loadu_si512(&wl1[4*k]); in1h[k]=_mm512_loadu_si512(&wh1[4*k]); }
                    p1_apply_frob256_16x_soa(in1l, in1h, ctx->fb[1], o1l, o1h);
                    for (int k = 0; k < 4; k++) { eo_l[k]=_mm512_xor_si512(eo_l[k], o1l[k]); eo_h[k]=_mm512_xor_si512(eo_h[k], o1h[k]); }
                }
                /* Family 2 (O: poly 2, st 3 => u in [1536..2047]) */
                if (ctx->n_fam >= 3 && m == 2 && u >= 1536u) {
                    p1_fe_t eh2 = ctx->eq_hi2[hh];
                    gf128_t wl2[16], wh2[16];
                    for (uint32_t k = 0; k < 16; k++) {
                        p1_fe_t wv = p1_mul(eh2, ctx->w2_cb[(u - 1536u) + k]);
                        wl2[k] = wv.lo; wh2[k] = wv.hi;
                    }
                    __m512i in2l[4], in2h[4], o2l[4], o2h[4];
                    for (int k = 0; k < 4; k++) { in2l[k]=_mm512_loadu_si512(&wl2[4*k]); in2h[k]=_mm512_loadu_si512(&wh2[4*k]); }
                    p1_apply_frob256_16x_soa(in2l, in2h, ctx->fb[2], o2l, o2h);
                    for (int k = 0; k < 4; k++) { eo_l[k]=_mm512_xor_si512(eo_l[k], o2l[k]); eo_h[k]=_mm512_xor_si512(eo_h[k], o2h[k]); }
                }

                for (int k = 0; k < 4; k++) { _mm512_store_si512(&el[blk + 4*k], eo_l[k]); _mm512_store_si512(&eh[blk + 4*k], eo_h[k]); }
                for (int pair = 0; pair < 4; pair += 2) {
                    __m512i tev, tod, eel, eol, eeh, eoh;
                    deinterleave_x4(t_out[pair], t_out[pair+1], &tev, &tod);
                    deinterleave_x4(eo_l[pair], eo_l[pair+1], &eel, &eol);
                    deinterleave_x4(eo_h[pair], eo_h[pair+1], &eeh, &eoh);
                    __m512i td = _mm512_xor_si512(tev, tod);
                    gf128_madd_unred_x4(tev, eel, &a0_lo, &a0_hi); gf128_madd_unred_x4(tev, eeh, &b0_lo, &b0_hi);
                    gf128_madd_unred_x4(tod, eol, &a1_lo, &a1_hi); gf128_madd_unred_x4(tod, eoh, &b1_lo, &b1_hi);
                    gf128_madd_unred_x4(td, _mm512_xor_si512(eel, eol), &a2_lo, &a2_hi);
                    gf128_madd_unred_x4(td, _mm512_xor_si512(eeh, eoh), &b2_lo, &b2_hi);
                }
            }
        }
    }
    ctx->p_s0[tid] = (p1_fe_t){ gf128_hsum_x4(gf128_reduce_x4(a0_lo, a0_hi)), gf128_hsum_x4(gf128_reduce_x4(b0_lo, b0_hi)) };
    ctx->p_s1[tid] = (p1_fe_t){ gf128_hsum_x4(gf128_reduce_x4(a1_lo, a1_hi)), gf128_hsum_x4(gf128_reduce_x4(b1_lo, b1_hi)) };
    ctx->p_s2[tid] = (p1_fe_t){ gf128_hsum_x4(gf128_reduce_x4(a2_lo, a2_hi)), gf128_hsum_x4(gf128_reduce_x4(b2_lo, b2_hi)) };
}

/* Helper: Sparse O1 on single state slot (M = poly0 st0, or O = poly2 st3) for Family 1 & Family 2 */
static void e12_sparse_o1_state(
    const uint8_t *poly, int st_slot, const p1_fe_t w_cb[512], const p1_fe_t eq_hi[P1_N_HH], p1_fe_t out_d[128]
) {
    memset(out_d, 0, 128 * sizeof(p1_fe_t));
    for (uint32_t hh = 0; hh < P1_N_HH; hh++) {
        p1_fe_t eh = eq_hi[hh], acc[128]; memset(acc, 0, sizeof(acc));
        uint32_t base = (hh << 11) | ((uint32_t)st_slot << 9);
        for (uint32_t cb = 0; cb < 512u; cb++) {
            const uint8_t *b16 = poly + (size_t)(base + cb) * 16u;
            uint32_t w4[4]; memcpy(w4, b16, 16);
            p1_fe_t wv = w_cb[cb];
            for (int wi = 0; wi < 4; wi++) {
                uint32_t mask = w4[wi];
                while (mask) { int bit = __builtin_ctz(mask); acc[(wi << 5) | bit] = p1_add(acc[(wi << 5) | bit], wv); mask &= mask - 1u; }
            }
        }
        for (int j = 0; j < 128; j++) out_d[j] = p1_add(out_d[j], p1_mul(eh, acc[j]));
    }
}

typedef struct {
    int n_fam, use_7r, n_queries, pow_bits;
    uint64_t pow_nonce;
    uint8_t commit_root[32];
    p1_fe_t zc_q0[LOG_ZC], zc_q2[LOG_ZC], zc_q3[LOG_ZC];
    p1_fe_t X_claim[N_ROUNDS], Y_claim[N_ROUNDS];
    /* Additional synthetic linear claims for Family 1 (M at pt1) and Family 2 (O at pt2) */
    p1_fe_t y_fam1, y_fam2;
    /* Either legacy partials (n_fam * 4096 B) OR 7-round scalars (224 B total!) */
    p1_fe_t s_partial[3][128];
    p1_fe_t R_7r[7];
    p1_fe_t wsc_s0[LOG_OUTER], wsc_s1[LOG_OUTER], wsc_s2[LOG_OUTER];
    p1_fe_t t_claim[N_POLYS];
    p1_fe_t fsc_s0[LOG_K], fsc_s1[LOG_K], fsc_s2[LOG_K];
    uint8_t fri_roots[FRI_COMMIT_ROUNDS][32];
    p1_fe_t F_final[N_RS >> 9];
    p1_query_t queries[MAX_QUERIES];
} e12_proof_t;

typedef struct { double s4_o1, s4_bridge, s4_lut, s4_o2, s4_wsc, s4_tot, total; } e12_prof_t;
typedef struct { double v_zc, v_bridge, v_frob, v_fri, total; } e12_vprof_t;

static size_t e12_wire_bytes(const e12_proof_t *pf) {
    p1_proof_t tmp; tmp.n_queries = pf->n_queries;
    size_t b = p1_proof_wire_bytes(&tmp);
    /* Subtract baseline 1x s_partial (4,096 B), add actual RS payload + extra family claims */
    b -= 128u * sizeof(p1_fe_t);
    if (pf->n_fam >= 2) b += sizeof(p1_fe_t);
    if (pf->n_fam >= 3) b += sizeof(p1_fe_t);
    b += pf->use_7r ? (7u * sizeof(p1_fe_t)) : ((size_t)pf->n_fam * 128u * sizeof(p1_fe_t));
    return b;
}

static void e12_prove(
    ccd_pool_t *pool, p1_mem_t *m, int n_fam, int use_7r, int n_queries,
    void (*mut_fn)(p1_mem_t *, void *), void *mut_ctx,
    e12_proof_t *pf, e12_prof_t *pr
) {
    double t0 = now_sec();
    int nt = pool->n_threads;
    memset(pf, 0, sizeof(*pf)); if (pr) memset(pr, 0, sizeof(*pr));
    pf->n_fam = n_fam; pf->use_7r = use_7r; pf->n_queries = n_queries;

    /* Run Stages 1, 2, 3A via standard Phase 1 B3 machinery */
    p1_proof_t *p1p = (p1_proof_t *)calloc(1, sizeof(p1_proof_t));
    /* Stage 1 & 2 */
    p1_wit_ctx_t wctx = { m->inputs, m->X_bytes, m->Y_bytes, { m->polys[0], m->polys[1], m->polys[2] } };
    pool_run(pool, p1_stage1_worker, &wctx);
    if (mut_fn) mut_fn(m, mut_ctx);
    p1_split_ctx_t sp;
    for (int p = 0; p < N_POLYS; p++) sp.polys[p] = m->polys[p];
    for (int c = 0; c < P1_N_CHUNKS; c++) { sp.polys_lo[c] = m->polys_lo[c]; sp.polys_hi[c] = m->polys_hi[c]; }
    pool_run(pool, p1_split_polys_worker, &sp);
    p1_commit_ctx_t cc;
    for (int c = 0; c < P1_N_CHUNKS; c++) { cc.polys_lo[c] = m->polys_lo[c]; cc.polys_hi[c] = m->polys_hi[c]; }
    cc.tree0 = m->tree0; cc.chunk_roots = NULL;
    pool_run(pool, p1_commit_worker, &cc);
    for (uint32_t lv = (uint32_t)(P1_N_COSETS >> 1); lv >= 1; lv >>= 1)
        for (uint32_t i = 0; i < lv; i++) p1_parent_scalar(m->tree0[2*(lv+i)], m->tree0[2*(lv+i)+1], m->tree0[lv+i]);
    memcpy(pf->commit_root, m->tree0[1], 32);

    /* Stage 3A: Standard B3 Cubic Zerocheck (identical to grostl_p1_engine.c) */
    qrom_fs_t fs; qrom_fs_init(&fs, use_7r ? "MITHRIL-7R-RS-V1" : "MITHRIL-1R-RS-V1");
    qrom_fs_absorb(&fs, pf->commit_root, 32);
    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = p1_fs_squeeze(&fs, 10u + (uint32_t)k);
    p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = p1_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam_A[r]=gp; gp=p1_mul(gp,gamma); gam_B[r]=gp; gp=p1_mul(gp,gamma); }
    for (int d = 0; d <= LOG_HASHES; d++) {
        uint32_t cnt = N_HASHES >> d;
        p1_build_eq_lsb(r_zc + LOG_CELLS + d, LOG_HASHES - d, m->eq_hash_lvl[d]);
        for (uint32_t i = 0; i < cnt; i++) { m->eq_h_lo[d][i] = m->eq_hash_lvl[d][i].lo; m->eq_h_hi[d][i] = m->eq_hash_lvl[d][i].hi; }
    }
    p1_build_eq_psi_4way(m->eq_h_lo[0], N_HASHES, m->eq_psi_lo);
    p1_build_eq_psi_4way(m->eq_h_hi[0], N_HASHES, m->eq_psi_hi);
    {
        p1_fe_t ec0[32]; p1_build_eq_lsb(r_zc + 1, 5, ec0);
        p1_zc_r0_ctx_t r0 = { m->inputs, m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, ec0, gam_A, gam_B };
        pool_run(pool, p1_zc_r0_worker, &r0);
        p1_fe_t q0=p1_zero(), q2=p1_zero(), q3=p1_zero();
        for (int t=0;t<nt;t++) { q0=p1_add(q0,r0.p_q0[t]); q2=p1_add(q2,r0.p_q2[t]); q3=p1_add(q3,r0.p_q3[t]); }
        pf->zc_q0[0]=q0; pf->zc_q2[0]=q2; pf->zc_q3[0]=q3;
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[0]=p1_fs_squeeze(&fs,100);
    }
    {
        p1_fe_t ec1[16]; p1_build_eq_lsb(r_zc + 2, 4, ec1);
        p1_zc_r1_gf8_ctx_t r1 = { m->inputs, m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, ec1, gam_A, gam_B, z_zc[0] };
        pool_run(pool, p1_zc_r1_gf8_worker, &r1);
        p1_fe_t q0=p1_zero(), q2=p1_zero(), q3=p1_zero();
        for (int t=0;t<nt;t++) { q0=p1_add(q0,r1.p_q0[t]); q2=p1_add(q2,r1.p_q2[t]); q3=p1_add(q3,r1.p_q3[t]); }
        pf->zc_q0[1]=q0; pf->zc_q2[1]=q2; pf->zc_q3[1]=q3;
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[1]=p1_fs_squeeze(&fs,101);
    }
    {
        p1_fe_t ec2[8]; p1_build_eq_lsb(r_zc + 3, 3, ec2);
        p1_zc_r2_gf8_ctx_t r2 = { m->inputs, m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, ec2, gam_A, gam_B, {0} };
        p1_build_eq_lsb(z_zc, 2, r2.eq_fold);
        pool_run(pool, p1_zc_r2_gf8_worker, &r2);
        p1_fe_t q0=p1_zero(), q2=p1_zero(), q3=p1_zero();
        for (int t=0;t<nt;t++) { q0=p1_add(q0,r2.p_q0[t]); q2=p1_add(q2,r2.p_q2[t]); q3=p1_add(q3,r2.p_q3[t]); }
        pf->zc_q0[2]=q0; pf->zc_q2[2]=q2; pf->zc_q3[2]=q3;
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[2]=p1_fs_squeeze(&fs,102);
    }
    for (int rk = 3; rk <= 5; rk++) {
        int K = 1 << rk;
        p1_fe_t ef[32], er[16]; gf128_t efl[32], efh[32];
        p1_build_eq_lsb(z_zc, rk, ef);
        for (int i=0;i<K;i++) { efl[i]=ef[i].lo; efh[i]=ef[i].hi; }
        if (rk < 5) p1_build_eq_lsb(r_zc + rk + 1, 5 - rk, er); else er[0] = p1_one();
        p1_zc_stream_ctx_t sc __attribute__((aligned(64)));
        sc.inputs=m->inputs; sc.X_bytes=m->X_bytes; sc.Y_bytes=m->Y_bytes;
        sc.eq_h_lo=m->eq_h_lo[0]; sc.eq_h_hi=m->eq_h_hi[0]; sc.eq_rem=er; sc.gam_A=gam_A; sc.gam_B=gam_B; sc.rk=rk;
        sc.X_lo_out=(rk==5)?m->X_al:NULL; sc.X_hi_out=(rk==5)?m->X_ah:NULL;
        sc.Y_lo_out=(rk==5)?m->Y_al:NULL; sc.Y_hi_out=(rk==5)?m->Y_ah:NULL;
        build_vpshufb_eq_lut(efl, K, sc.lut_lo_l, sc.lut_hi_l);
        build_vpshufb_eq_lut(efh, K, sc.lut_lo_h, sc.lut_hi_h);
        pool_run(pool, p1_zc_stream_worker, &sc);
        p1_fe_t q0=p1_zero(), q2=p1_zero(), q3=p1_zero();
        for (int t=0;t<nt;t++) { q0=p1_add(q0,sc.p_q0[t]); q2=p1_add(q2,sc.p_q2[t]); q3=p1_add(q3,sc.p_q3[t]); }
        pf->zc_q0[rk]=q0; pf->zc_q2[rk]=q2; pf->zc_q3[rk]=q3;
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[rk]=p1_fs_squeeze(&fs,100u+(uint32_t)rk);
    }
    gf128_t *Xcl=m->X_al,*Xch=m->X_ah,*Ycl=m->Y_al,*Ych=m->Y_ah,*Xnl=m->X_bl,*Xnh=m->X_bh,*Ynl=m->Y_bl,*Ynh=m->Y_bh;
    uint32_t cur_h = N_HASHES << 1;
    for (int rk = 6; rk < LOG_ZC; rk++) {
        cur_h >>= 1; int d = rk - LOG_CELLS + 1;
        p1_zc_mat_ctx_t mc = { Xcl, Xch, Ycl, Ych, Xnl, Xnh, Ynl, Ynh, m->eq_h_lo[d], m->eq_h_hi[d], gam_A, gam_B, z_zc[rk-1], cur_h };
        p1_fe_t q0=p1_zero(), q2=p1_zero(), q3=p1_zero();
        if (cur_h >= (uint32_t)(nt*8)) { pool_run(pool, p1_zc_mat_worker, &mc); for(int t=0;t<nt;t++){q0=p1_add(q0,mc.p_q0[t]);q2=p1_add(q2,mc.p_q2[t]);q3=p1_add(q3,mc.p_q3[t]);} }
        else { p1_zc_mat_worker(0,1,&mc,NULL); q0=mc.p_q0[0]; q2=mc.p_q2[0]; q3=mc.p_q3[0]; }
        pf->zc_q0[rk]=q0; pf->zc_q2[rk]=q2; pf->zc_q3[rk]=q3;
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[rk]=p1_fs_squeeze(&fs,100u+(uint32_t)rk);
        gf128_t *t; t=Xcl;Xcl=Xnl;Xnl=t; t=Xch;Xch=Xnh;Xnh=t; t=Ycl;Ycl=Ynl;Ynl=t; t=Ych;Ych=Ynh;Ynh=t;
    }
    for (int r = 0; r < N_ROUNDS; r++) {
        p1_fe_t x0={Xcl[2*r],Xch[2*r]}, x1={Xcl[2*r+1],Xch[2*r+1]};
        p1_fe_t y0={Ycl[2*r],Ych[2*r]}, y1={Ycl[2*r+1],Ych[2*r+1]};
        pf->X_claim[r] = p1_add(x0, p1_mul(z_zc[LOG_ZC-1], p1_add(x0, x1)));
        pf->Y_claim[r] = p1_add(y0, p1_mul(z_zc[LOG_ZC-1], p1_add(y0, y1)));
    }
    qrom_fs_absorb(&fs, pf->X_claim, sizeof(pf->X_claim));
    qrom_fs_absorb(&fs, pf->Y_claim, sizeof(pf->Y_claim));

    /* Synthetic extra application-neutral linear families (Family 1: M at independent pt1; Family 2: O at independent pt2) */
    p1_fe_t pt1[LOG_ZC], pt2[LOG_ZC];
    if (n_fam >= 2) for (int k = 0; k < LOG_ZC; k++) pt1[k] = p1_fs_squeeze(&fs, 150u + (uint32_t)k);
    if (n_fam >= 3) for (int k = 0; k < LOG_ZC; k++) pt2[k] = p1_fs_squeeze(&fs, 175u + (uint32_t)k);

    /* ==================== STAGE 4: COMPARE LEGACY 1R PARTIALS VS 7-ROUND COMPRESSION ==================== */
    double ts4_0 = now_sec();
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix[64];
    p1_compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    p1_build_eq_lsb(z_zc, LOG_CELLS, eq_c);
    p1_compute_grostl_wmix(eq_c, W_mix);
    for (int pm = 0; pm < N_POLYS; pm++) {
        for (int st = 0; st < 4; st++) {
            int s = 4 * pm + st;
            for (int c = 0; c < 64; c++) {
                p1_fe_t ca = p1_mul(a_st[s], eq_c[c]), cd = p1_mul(d_st[s], W_mix[c]);
                for (int b = 0; b < 8; b++) {
                    p1_fe_t wv = p1_add(p1_mul_base(ca, IOTA16_BASIS[b]), p1_mul_base(cd, g_omega_tilde[b]));
                    int idx = (pm << 11) | (st << 9) | (c << 3) | b;
                    m->Wp_l[idx] = wv.lo; m->Wp_h[idx] = wv.hi;
                }
            }
        }
    }
    gf128_t W_sx[N_POLYS * 2048];
    for (int i = 0; i < N_POLYS * 2048; i++) W_sx[i] = gf128_add(m->Wp_l[i], m->Wp_h[i]);

    p1_fe_t eq_hi0[P1_N_HH], eq_hi1[P1_N_HH], eq_hi2[P1_N_HH];
    p1_fe_t g_fam[3][128], d_fam[3][128];
    p1_build_eq_lsb(z_zc + LOG_CELLS,     7,         g_fam[0]);
    p1_build_eq_lsb(z_zc + LOG_CELLS + 7, P1_LOG_HH, eq_hi0);
    gf128_t eh_l[P1_N_HH], eh_h[P1_N_HH], eh_x[P1_N_HH];
    for (uint32_t i = 0; i < P1_N_HH; i++) { eh_l[i]=eq_hi0[i].lo; eh_h[i]=eq_hi0[i].hi; eh_x[i]=gf128_add(eh_l[i],eh_h[i]); }
    p1_o1_ctx_t o1c; for (int p=0;p<N_POLYS;p++) o1c.polys[p]=m->polys[p];
    gf128_t sp0[128], sp1[128], spx[128]; memset(sp0,0,sizeof(sp0)); memset(sp1,0,sizeof(sp1)); memset(spx,0,sizeof(spx));
    o1c.W_state=m->Wp_l; o1c.eq_hi=eh_l; pool_run(pool, p1_o1_worker, &o1c);
    for(int t=0;t<nt;t++) for(int u=0;u<128;u++) sp0[u]=gf128_add(sp0[u],o1c.partial_s[t][u]);
    o1c.W_state=m->Wp_h; o1c.eq_hi=eh_h; pool_run(pool, p1_o1_worker, &o1c);
    for(int t=0;t<nt;t++) for(int u=0;u<128;u++) sp1[u]=gf128_add(sp1[u],o1c.partial_s[t][u]);
    o1c.W_state=W_sx;    o1c.eq_hi=eh_x; pool_run(pool, p1_o1_worker, &o1c);
    for(int t=0;t<nt;t++) for(int u=0;u<128;u++) spx[u]=gf128_add(spx[u],o1c.partial_s[t][u]);
    for (int u = 0; u < 128; u++) {
        d_fam[0][u].lo = gf128_add(sp0[u], gf128_mul(sp1[u], g_gf256_tau));
        d_fam[0][u].hi = gf128_add(spx[u], sp0[u]);
    }

    p1_fe_t w1_cb[512], w2_cb[512];
    if (n_fam >= 2) {
        p1_fe_t ec1[64]; p1_build_eq_lsb(pt1, LOG_CELLS, ec1);
        for (int c=0;c<64;c++) for (int b=0;b<8;b++) w1_cb[c*8+b] = p1_mul_base(ec1[c], IOTA16_BASIS[b]);
        p1_build_eq_lsb(pt1 + LOG_CELLS, 7, g_fam[1]); p1_build_eq_lsb(pt1 + LOG_CELLS + 7, P1_LOG_HH, eq_hi1);
        e12_sparse_o1_state(m->polys[0], 0, w1_cb, eq_hi1, d_fam[1]);
        p1_fe_t y1 = p1_zero(); for (int j=0;j<128;j++) y1 = p1_add(y1, p1_mul(g_fam[1][j], d_fam[1][j]));
        pf->y_fam1 = y1; qrom_fs_absorb(&fs, &pf->y_fam1, sizeof(p1_fe_t));
    }
    if (n_fam >= 3) {
        p1_fe_t ec2[64]; p1_build_eq_lsb(pt2, LOG_CELLS, ec2);
        for (int c=0;c<64;c++) for (int b=0;b<8;b++) w2_cb[c*8+b] = p1_mul_base(ec2[c], IOTA16_BASIS[b]);
        p1_build_eq_lsb(pt2 + LOG_CELLS, 7, g_fam[2]); p1_build_eq_lsb(pt2 + LOG_CELLS + 7, P1_LOG_HH, eq_hi2);
        e12_sparse_o1_state(m->polys[2], 3, w2_cb, eq_hi2, d_fam[2]);
        p1_fe_t y2 = p1_zero(); for (int j=0;j<128;j++) y2 = p1_add(y2, p1_mul(g_fam[2][j], d_fam[2][j]));
        pf->y_fam2 = y2; qrom_fs_absorb(&fs, &pf->y_fam2, sizeof(p1_fe_t));
    }
    double ts4_o1 = now_sec();

    p1_frob_lut_t *fb_fam[3] = { m->fb, NULL, NULL };
    p1_frob_lut_t fb_extra[2];
    double ts4_br = ts4_o1, ts4_lut = ts4_o1;

    if (!use_7r) {
        /* Legacy single-round partials: transmit ALL n_fam x 128 scalars! */
        for (int t = 0; t < n_fam; t++) {
            memcpy(pf->s_partial[t], d_fam[t], 128 * sizeof(p1_fe_t));
            qrom_fs_absorb(&fs, pf->s_partial[t], 128 * sizeof(p1_fe_t));
        }
        p1_fe_t alpha = p1_fs_squeeze(&fs, 210);
        p1_fe_t mu    = (n_fam >= 2) ? p1_fs_squeeze(&fs, 211) : p1_zero();
        p1_fe_t mu2   = p1_sq(mu);
        ts4_br = now_sec();
        e12_build_moore_lut_par(pool, alpha, p1_one(), m->fb);
        if (n_fam >= 2) { e12_build_moore_lut_par(pool, alpha, mu,  &fb_extra[0]); fb_fam[1] = &fb_extra[0]; }
        if (n_fam >= 3) { e12_build_moore_lut_par(pool, alpha, mu2, &fb_extra[1]); fb_fam[2] = &fb_extra[1]; }
        ts4_lut = now_sec();
    } else {
        /* 7-ROUND RING-SWITCH COMPRESSION (Mithril_Linear_Functionals §2): ONLY 224 B FOR ANY n_fam! */
        p1_fe_t mu = (n_fam >= 2) ? p1_fs_squeeze(&fs, 211) : p1_zero();
        p1_fe_t fam_w[3] = { p1_one(), mu, p1_sq(mu) };
        p1_fe_t U[128], s_g[3][128];
        e12_pk_ctx_t pkc = { n_fam, g_fam, d_fam, fam_w, U, s_g };
        pool_run(pool, e12_pk_worker, &pkc);
        p1_fe_t gam7[7];
        for (int rd = 0; rd < 7; rd++) {
            int b = 1 << (6 - rd);
            p1_fe_t R = p1_zero();
            for (int k = 0; k < b; k++) R = p1_add(R, e12_sigma_pow(U[k + b], k));
            pf->R_7r[rd] = R;
            qrom_fs_absorb(&fs, &R, sizeof(p1_fe_t));
            p1_fe_t gr = p1_fs_squeeze(&fs, 220u + (uint32_t)rd);
            gam7[rd] = gr;
            p1_fe_t sig_g[64];
            if (b == 1) sig_g[0] = gr;
            else {
                p1_fe_t cur = e12_sigma_pow(gr, 256 - (b - 1));
                for (int s = 0; s < b; s++) { sig_g[(b - 1) - s] = cur; cur = p1_sq(cur); }
            }
            for (int k = 0; k < b; k++) U[k] = p1_add(U[k], p1_mul(sig_g[k], U[k + b]));
        }
        p1_fe_t c_coeff[128], M_t[3][128];
        e12_build_c_from_gam7(gam7, c_coeff);
        for (int t = 0; t < n_fam; t++)
            for (int k = 0; k < 128; k++) M_t[t][k] = p1_mul(c_coeff[k], s_g[t][k]);
        ts4_br = now_sec();
        e12_build_T_lut_par(pool, M_t[0], m->fb);
        if (n_fam >= 2) { e12_build_T_lut_par(pool, M_t[1], &fb_extra[0]); fb_fam[1] = &fb_extra[0]; }
        if (n_fam >= 3) { e12_build_T_lut_par(pool, M_t[2], &fb_extra[1]); fb_fam[2] = &fb_extra[1]; }
        ts4_lut = now_sec();
    }

    /* O2 + WSC Round 0 */
    e12_o2_ctx_t o2 = {
        n_fam, { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, eq_hi0, eq_hi1, eq_hi2, w1_cb, w2_cb,
        { fb_fam[0], fb_fam[1], fb_fam[2] },
        { m->Tl_a[0], m->Tl_a[1], m->Tl_a[2] }, { m->El_a[0], m->El_a[1], m->El_a[2] }, { m->Eh_a[0], m->Eh_a[1], m->Eh_a[2] }
    };
    pool_run(pool, e12_o2_worker, &o2);
    p1_fe_t s0=p1_zero(), s1=p1_zero(), s2=p1_zero();
    for (int t=0;t<nt;t++) { s0=p1_add(s0,o2.p_s0[t]); s1=p1_add(s1,o2.p_s1[t]); s2=p1_add(s2,o2.p_s2[t]); }
    double ts4_o2 = now_sec();

    pf->wsc_s0[0]=s0; pf->wsc_s1[0]=s1; pf->wsc_s2[0]=s2;
    p1_fe_t z_open[LOG_OUTER];
    { p1_fe_t msg[3]={s0,s1,s2}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_open[0]=p1_fs_squeeze(&fs,300); }
    gf128_t *Tcl[3]={m->Tl_a[0],m->Tl_a[1],m->Tl_a[2]}, *Tch[3]={m->Th_a[0],m->Th_a[1],m->Th_a[2]};
    gf128_t *Tnl[3]={m->Tl_b[0],m->Tl_b[1],m->Tl_b[2]}, *Tnh[3]={m->Th_b[0],m->Th_b[1],m->Th_b[2]};
    gf128_t *Ecl[3]={m->El_a[0],m->El_a[1],m->El_a[2]}, *Ech[3]={m->Eh_a[0],m->Eh_a[1],m->Eh_a[2]};
    gf128_t *Enl[3]={m->El_b[0],m->El_b[1],m->El_b[2]}, *Enh[3]={m->Eh_b[0],m->Eh_b[1],m->Eh_b[2]};
    uint32_t cur_n = N_OUTER;
    for (int r = 1; r < LOG_OUTER; r++) {
        cur_n >>= 1;
        gf128_t *Tdl[3]={(r==LOG_INTERLEAVE)?m->T_row_l[0]:Tnl[0],(r==LOG_INTERLEAVE)?m->T_row_l[1]:Tnl[1],(r==LOG_INTERLEAVE)?m->T_row_l[2]:Tnl[2]};
        gf128_t *Tdh[3]={(r==LOG_INTERLEAVE)?m->T_row_h[0]:Tnh[0],(r==LOG_INTERLEAVE)?m->T_row_h[1]:Tnh[1],(r==LOG_INTERLEAVE)?m->T_row_h[2]:Tnh[2]};
        p1_sc_ctx_t sc = { .n_polys=N_POLYS, .t_is_base=(r==1), .n_out=cur_n, .ch=z_open[r-1] };
        for (int p=0;p<N_POLYS;p++) { sc.T_lo_in[p]=Tcl[p]; sc.T_hi_in[p]=Tch[p]; sc.E_lo_in[p]=Ecl[p]; sc.E_hi_in[p]=Ech[p];
                                      sc.T_lo_out[p]=Tdl[p]; sc.T_hi_out[p]=Tdh[p]; sc.E_lo_out[p]=Enl[p]; sc.E_hi_out[p]=Enh[p]; }
        s0=s1=s2=p1_zero();
        if (cur_n >= (uint32_t)(nt*8)) { pool_run(pool,p1_sc_worker,&sc); for(int t=0;t<nt;t++){s0=p1_add(s0,sc.p_s0[t]);s1=p1_add(s1,sc.p_s1[t]);s2=p1_add(s2,sc.p_s2[t]);} }
        else { p1_sc_worker(0,1,&sc,NULL); s0=sc.p_s0[0]; s1=sc.p_s1[0]; s2=sc.p_s2[0]; }
        pf->wsc_s0[r]=s0; pf->wsc_s1[r]=s1; pf->wsc_s2[r]=s2;
        p1_fe_t msg[3]={s0,s1,s2}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_open[r]=p1_fs_squeeze(&fs,300u+(uint32_t)r);
        for (int p=0;p<N_POLYS;p++) {
            if (r==LOG_INTERLEAVE) { Tcl[p]=m->T_row_l[p]; Tch[p]=m->T_row_h[p]; Tnl[p]=m->Tl_a[p]; Tnh[p]=m->Th_a[p]; }
            else if (r==LOG_INTERLEAVE+1) { Tcl[p]=m->Tl_a[p]; Tch[p]=m->Th_a[p]; Tnl[p]=m->Tl_b[p]; Tnh[p]=m->Th_b[p]; }
            else { gf128_t *t; t=Tcl[p];Tcl[p]=Tnl[p];Tnl[p]=t; t=Tch[p];Tch[p]=Tnh[p];Tnh[p]=t; }
            gf128_t *et; et=Ecl[p];Ecl[p]=Enl[p];Enl[p]=et; et=Ech[p];Ech[p]=Enh[p];Enh[p]=et;
        }
    }
    for (int p=0;p<N_POLYS;p++) {
        p1_fe_t t0v={Tcl[p][0],Tch[p][0]}, t1v={Tcl[p][1],Tch[p][1]};
        pf->t_claim[p] = p1_add(t0v, p1_mul(z_open[LOG_OUTER-1], p1_add(t0v, t1v)));
    }
    qrom_fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    double t4 = now_sec();

    /* Stage 5: Identical FRI-4 + Queries */
    p1_fe_t lam_f = p1_fs_squeeze(&fs, 400), lam2_f = p1_sq(lam_f);
    p1_fe_t *eq_col = (p1_fe_t *)p1_alloc64((size_t)N_K * sizeof(p1_fe_t));
    p1_build_eq_lsb(z_open + LOG_INTERLEAVE, LOG_K, eq_col);
    s0=s1=s2=p1_zero();
    for (uint32_t j = 0; j < N_K; j += 2) {
        p1_fe_t tv[2], ev[2];
        for (uint32_t s = 0; s < 2; s++) {
            uint32_t i = j + s;
            p1_fe_t p0v={m->T_row_l[0][i],m->T_row_h[0][i]}, p1v={m->T_row_l[1][i],m->T_row_h[1][i]}, p2v={m->T_row_l[2][i],m->T_row_h[2][i]};
            tv[s] = p1_add(p0v, p1_add(p1_mul(lam_f, p1v), p1_mul(lam2_f, p2v))); ev[s] = eq_col[i];
            m->Tfl_a[i]=tv[s].lo; m->Tfh_a[i]=tv[s].hi; m->Efl_a[i]=ev[s].lo; m->Efh_a[i]=ev[s].hi;
        }
        s0=p1_add(s0,p1_mul(tv[0],ev[0])); s1=p1_add(s1,p1_mul(tv[1],ev[1]));
        s2=p1_add(s2,p1_mul(p1_add(tv[0],tv[1]),p1_add(ev[0],ev[1])));
    }
    free(eq_col);
    pf->fsc_s0[0]=s0; pf->fsc_s1[0]=s1; pf->fsc_s2[0]=s2;
    p1_f0_ntt_ctx_t fc = { m->Tfl_a, m->Tfh_a, m->F_buf[0] }; pool_run(pool, p1_f0_ntt_worker, &fc);
    gf128_t *Tfcl=m->Tfl_a,*Tfch=m->Tfh_a,*Tfnl=m->Tfl_b,*Tfnh=m->Tfh_b,*Efcl=m->Efl_a,*Efch=m->Efh_a,*Efnl=m->Efl_b,*Efnh=m->Efh_b;
    uint32_t fcur = N_K; int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        p1_fe_t msg[3]={pf->fsc_s0[i],pf->fsc_s1[i],pf->fsc_s2[i]}; qrom_fs_absorb(&fs,msg,sizeof(msg));
        p1_fe_t zi = p1_fs_squeeze(&fs, 500u+(uint32_t)i);
        uint32_t f_nout = N_RS >> (i + 1);
        p1_fri_fold_ctx_t ffc = { m->F_buf[i], m->F_buf[i+1], f_nout, i, zi };
        if (f_nout >= (uint32_t)(nt*16)) pool_run(pool, p1_fri_fold_worker, &ffc); else p1_fri_fold_worker(0,1,&ffc,NULL);
        if ((i % 2 == 0) && fri_r < FRI_COMMIT_ROUNDS) {
            uint32_t nl = f_nout >> 2;
            p1_fri_mc_ctx_t mc = { m->F_buf[i+1], m->fri_trees[fri_r], nl }; pool_run(pool, p1_fri_mc_worker, &mc);
            for (uint32_t lv=(uint32_t)(nt>>1);lv>=1;lv>>=1) for(uint32_t k=0;k<lv;k++)
                p1_parent_scalar(m->fri_trees[fri_r][2*(lv+k)], m->fri_trees[fri_r][2*(lv+k)+1], m->fri_trees[fri_r][lv+k]);
            memcpy(pf->fri_roots[fri_r], m->fri_trees[fri_r][1], 32); qrom_fs_absorb(&fs, pf->fri_roots[fri_r], 32);
            fri_r++;
        }
        if (i + 1 < LOG_K) {
            fcur >>= 1;
            p1_sc_ctx_t sc = { .T_lo_in={Tfcl},.T_hi_in={Tfch},.E_lo_in={Efcl},.E_hi_in={Efch},
                               .T_lo_out={Tfnl},.T_hi_out={Tfnh},.E_lo_out={Efnl},.E_hi_out={Efnh},
                               .n_polys=1,.t_is_base=0,.n_out=fcur,.ch=zi };
            s0=s1=s2=p1_zero();
            if (fcur >= (uint32_t)(nt*8)) { pool_run(pool,p1_sc_worker,&sc); for(int t=0;t<nt;t++){s0=p1_add(s0,sc.p_s0[t]);s1=p1_add(s1,sc.p_s1[t]);s2=p1_add(s2,sc.p_s2[t]);} }
            else { p1_sc_worker(0,1,&sc,NULL); s0=sc.p_s0[0]; s1=sc.p_s1[0]; s2=sc.p_s2[0]; }
            pf->fsc_s0[i+1]=s0; pf->fsc_s1[i+1]=s1; pf->fsc_s2[i+1]=s2;
            gf128_t *t; t=Tfcl;Tfcl=Tfnl;Tfnl=t; t=Tfch;Tfch=Tfnh;Tfnh=t; t=Efcl;Efcl=Efnl;Efnl=t; t=Efch;Efch=Efnh;Efnh=t;
        }
    }
    memcpy(pf->F_final, m->F_buf[9], sizeof(pf->F_final)); qrom_fs_absorb(&fs, pf->F_final, sizeof(pf->F_final));
    p1p->n_queries = n_queries;
    for (int q = 0; q < n_queries; q++) {
        uint32_t idx = qrom_fs_squeeze_u32(&fs, 1000u+(uint32_t)q) & (N_LEAVES0 - 1u);
        p1p->queries[q].leaf_idx0 = idx;
        uint32_t node = N_LEAVES0 + idx;
        for (int d=0;d<LOG_RS-1;d++) { memcpy(p1p->queries[q].path0[d], m->tree0[node^1u], 32); node >>= 1; }
        uint32_t cur_idx = idx;
        for (int r=0;r<FRI_COMMIT_ROUNDS;r++) {
            uint32_t grp = cur_idx >> 2;
            memcpy(p1p->queries[q].fri_leaf[r], &m->F_buf[2*r+1][4u*grp], 4*sizeof(p1_fe_t));
            uint32_t fn = P1_FRI_N_LEAVES[r] + grp;
            for (int d=0;d<P1_FRI_DEPTH[r];d++) { memcpy(p1p->queries[q].fri_path[r][d], m->fri_trees[r][fn^1u], 32); fn >>= 1; }
            cur_idx = grp;
        }
    }
    p1_qeval_ctx_t qe; for (int c=0;c<P1_N_CHUNKS;c++) { qe.polys_lo[c]=m->polys_lo[c]; qe.polys_hi[c]=m->polys_hi[c]; }
    qe.pf = p1p; pool_run(pool, p1_qeval_worker, &qe);
    memcpy(pf->queries, p1p->queries, (size_t)n_queries * sizeof(p1_query_t));
    free(p1p);
    double t5 = now_sec();
    if (pr) {
        pr->s4_o1 = (ts4_o1 - ts4_0) * 1e3; pr->s4_bridge = (ts4_br - ts4_o1) * 1e3;
        pr->s4_lut = (ts4_lut - ts4_br) * 1e3; pr->s4_o2 = (ts4_o2 - ts4_lut) * 1e3;
        pr->s4_wsc = (t4 - ts4_o2) * 1e3; pr->s4_tot = (t4 - ts4_0) * 1e3; pr->total = (t5 - t0) * 1e3;
    }
}

static int e12_verify(const e12_proof_t *pf, int *err_code, e12_vprof_t *vp) {
    double tv0 = now_sec();
    int n_fam = pf->n_fam, use_7r = pf->use_7r;
    qrom_fs_t fs; qrom_fs_init(&fs, use_7r ? "MITHRIL-7R-RS-V1" : "MITHRIL-1R-RS-V1");
    qrom_fs_absorb(&fs, pf->commit_root, 32);
    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k=0;k<LOG_ZC;k++) r_zc[k] = p1_fs_squeeze(&fs, 10u+(uint32_t)k);
    p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = p1_one();
    for (int r=0;r<N_ROUNDS;r++) { gam_A[r]=gp; gp=p1_mul(gp,gamma); gam_B[r]=gp; gp=p1_mul(gp,gamma); }
    p1_fe_t zc_claim = p1_zero();
    for (int k=0;k<LOG_ZC;k++) {
        p1_fe_t q0=pf->zc_q0[k], q2=pf->zc_q2[k], q3=pf->zc_q3[k];
        p1_fe_t q1 = p1_mul(p1_add(zc_claim, p1_mul(p1_add(p1_one(), r_zc[k]), q0)), p1_inv(r_zc[k]));
        if (k==0 && (!p1_eq(q0,p1_zero()) || !p1_eq(q1,p1_zero()))) { *err_code=1; return 0; }
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg));
        z_zc[k] = p1_fs_squeeze(&fs, 100u+(uint32_t)k);
        zc_claim = (k <= 2) ? p1_lagrange3(q0,q1,q2,q3,z_zc[k],g_w2,g_w3,g_inv6)
                            : p1_lagrange3(q0,q1,q2,q3,z_zc[k],g_w2_ext,g_w3_ext,g_inv6_ext);
    }
    p1_fe_t rhs_sb = p1_zero();
    for (int r=0;r<N_ROUNDS;r++) {
        p1_fe_t x=pf->X_claim[r], y=pf->Y_claim[r];
        rhs_sb = p1_add(rhs_sb, p1_add(p1_mul(gam_A[r], p1_add(p1_mul(p1_sq(x),y),x)),
                                       p1_mul(gam_B[r], p1_add(p1_mul(x,p1_sq(y)),y))));
    }
    if (!p1_eq(zc_claim, rhs_sb)) { *err_code=2; return 0; }
    qrom_fs_absorb(&fs, pf->X_claim, sizeof(pf->X_claim));
    qrom_fs_absorb(&fs, pf->Y_claim, sizeof(pf->Y_claim));
    p1_fe_t pt1[LOG_ZC], pt2[LOG_ZC];
    if (n_fam >= 2) for (int k=0;k<LOG_ZC;k++) pt1[k] = p1_fs_squeeze(&fs, 150u+(uint32_t)k);
    if (n_fam >= 3) for (int k=0;k<LOG_ZC;k++) pt2[k] = p1_fs_squeeze(&fs, 175u+(uint32_t)k);
    double tv1 = now_sec();

    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix[64];
    p1_compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    p1_build_eq_lsb(z_zc, LOG_CELLS, eq_c);
    p1_compute_grostl_wmix(eq_c, W_mix);
    p1_fe_t y_exp0 = p1_zero();
    for (int r=0;r<N_ROUNDS;r++) {
        p1_fe_t rcp = p1_zero();
        for (int col=0;col<8;col++) rcp = p1_add(rcp, p1_mul_base(eq_c[8*col], iota8_gf128((uint8_t)((col<<4)^r))));
        p1_fe_t term = p1_add(pf->X_claim[r], rcp);
        if (r > 0) term = p1_add(term, p1_from_base(iota8_gf128(0xA5)));
        y_exp0 = p1_add(y_exp0, p1_add(p1_mul(eta_pow[r], term), p1_mul(eta_pow[10+r], pf->Y_claim[r])));
    }
    y_exp0 = p1_add(y_exp0, p1_mul(eta_pow[20], p1_from_base(iota8_gf128(0xA5))));
    if (n_fam >= 2) qrom_fs_absorb(&fs, &pf->y_fam1, sizeof(p1_fe_t));
    if (n_fam >= 3) qrom_fs_absorb(&fs, &pf->y_fam2, sizeof(p1_fe_t));

    p1_fe_t g_fam[3][128];
    p1_build_eq_lsb(z_zc + LOG_CELLS, 7, g_fam[0]);
    if (n_fam >= 2) p1_build_eq_lsb(pt1 + LOG_CELLS, 7, g_fam[1]);
    if (n_fam >= 3) p1_build_eq_lsb(pt2 + LOG_CELLS, 7, g_fam[2]);

    p1_fe_t wsc_claim = p1_zero();
    p1_fe_t c_frob[256], M_t[3][128], mu = p1_zero(), mu2 = p1_zero();
    int n_frob_steps = use_7r ? 128 : 256;

    if (!use_7r) {
        p1_fe_t y_chk[3] = { y_exp0, pf->y_fam1, pf->y_fam2 };
        for (int t = 0; t < n_fam; t++) {
            p1_fe_t got = p1_zero();
            for (int u=0;u<128;u++) got = p1_add(got, p1_mul(g_fam[t][u], pf->s_partial[t][u]));
            if (!p1_eq(got, y_chk[t])) { *err_code = 30 + t; return 0; }
            qrom_fs_absorb(&fs, pf->s_partial[t], 128 * sizeof(p1_fe_t));
        }
        p1_fe_t alpha = p1_fs_squeeze(&fs, 210);
        mu = (n_fam >= 2) ? p1_fs_squeeze(&fs, 211) : p1_zero(); mu2 = p1_sq(mu);
        p1_fe_t cf = p1_one(); for (int k=0;k<256;k++) { c_frob[k]=cf; cf=p1_mul(cf,alpha); }
        p1_fe_t y_rs[3] = { p1_zero(), p1_zero(), p1_zero() };
        for (int t = 0; t < n_fam; t++) {
            for (int u = 0; u < 128; u++) {
                p1_fe_t su = pf->s_partial[t][u], ph = p1_zero();
                for (int k=0;k<256;k++) { ph = p1_add(ph, p1_mul(c_frob[k], su)); su = p1_sq(su); }
                y_rs[t] = p1_add(y_rs[t], p1_mul_base(ph, g_beta[u]));
            }
        }
        wsc_claim = p1_add(y_rs[0], p1_add(p1_mul(mu, y_rs[1]), p1_mul(mu2, y_rs[2])));
    } else {
        /* 7-ROUND VERIFIER: 7 Frobenius powers + 7 muls! */
        mu = (n_fam >= 2) ? p1_fs_squeeze(&fs, 211) : p1_zero(); mu2 = p1_sq(mu);
        p1_fe_t fam_w[3] = { p1_one(), mu, mu2 };
        p1_fe_t Y = y_exp0;
        if (n_fam >= 2) Y = p1_add(Y, p1_mul(mu,  pf->y_fam1));
        if (n_fam >= 3) Y = p1_add(Y, p1_mul(mu2, pf->y_fam2));
        p1_fe_t gam7[7];
        for (int rd = 0; rd < 7; rd++) {
            int b = 1 << (6 - rd);
            p1_fe_t R = pf->R_7r[rd];
            p1_fe_t L = p1_add(Y, e12_sigma_pow(R, b));
            qrom_fs_absorb(&fs, &R, sizeof(p1_fe_t));
            gam7[rd] = p1_fs_squeeze(&fs, 220u + (uint32_t)rd);
            Y = p1_add(L, p1_mul(gam7[rd], R));
        }
        wsc_claim = Y;
        e12_compute_M_coeffs(n_fam, g_fam, fam_w, gam7, M_t);
    }
    double tv2 = now_sec();

    p1_fe_t z_open[LOG_OUTER];
    for (int r=0;r<LOG_OUTER;r++) {
        if (!p1_eq(p1_add(pf->wsc_s0[r], pf->wsc_s1[r]), wsc_claim)) { *err_code=4; return 0; }
        p1_fe_t msg[3]={pf->wsc_s0[r],pf->wsc_s1[r],pf->wsc_s2[r]}; qrom_fs_absorb(&fs,msg,sizeof(msg));
        z_open[r] = p1_fs_squeeze(&fs, 300u+(uint32_t)r);
        p1_fe_t z = z_open[r];
        wsc_claim = p1_add(pf->wsc_s0[r], p1_add(p1_mul(z, p1_add(wsc_claim, pf->wsc_s2[r])), p1_mul(p1_sq(z), pf->wsc_s2[r])));
    }

    /* Succinct Frobenius Verifier: 256 steps (legacy) vs ONLY 128 steps (7-round)! */
    p1_fe_t eq_b[8], eq_oc[64], eq_s[4];
    p1_build_eq_lsb(z_open, 3, eq_b); p1_build_eq_lsb(z_open+3, 6, eq_oc); p1_build_eq_lsb(z_open+9, 2, eq_s);

    p1_fe_t a_cur[12], d_cur[12], b1_cur[8], b2_cur[8], wm_cur[64], zc_cur[6], zh0_cur[P1_LOG_HH];
    p1_fe_t zc1_cur[6], zh1_cur[P1_LOG_HH], zc2_cur[6], zh2_cur[P1_LOG_HH];
    int init_shift = use_7r ? 129 : 0;
    for (int i=0;i<12;i++) { a_cur[i]=e12_sigma_pow(a_st[i],init_shift); d_cur[i]=e12_sigma_pow(d_st[i],init_shift); }
    for (int b=0;b<8;b++)  { b1_cur[b]=e12_sigma_pow(p1_from_base(IOTA16_BASIS[b]),init_shift); b2_cur[b]=e12_sigma_pow(p1_from_base(g_omega_tilde[b]),init_shift); }
    for (int c=0;c<64;c++) wm_cur[c]=e12_sigma_pow(W_mix[c],init_shift);
    for (int j=0;j<6;j++) {
        zc_cur[j]=e12_sigma_pow(z_zc[j],init_shift);
        if (n_fam>=2) zc1_cur[j]=e12_sigma_pow(pt1[j],init_shift);
        if (n_fam>=3) zc2_cur[j]=e12_sigma_pow(pt2[j],init_shift);
    }
    for (int j=0;j<P1_LOG_HH;j++) {
        zh0_cur[j]=e12_sigma_pow(z_zc[LOG_CELLS+7+j],init_shift);
        if (n_fam>=2) zh1_cur[j]=e12_sigma_pow(pt1[LOG_CELLS+7+j],init_shift);
        if (n_fam>=3) zh2_cur[j]=e12_sigma_pow(pt2[LOG_CELLS+7+j],init_shift);
    }

    p1_fe_t E_eval[N_POLYS] = { p1_zero(), p1_zero(), p1_zero() };
    for (int step = 0; step < n_frob_steps; step++) {
        p1_fe_t cf0 = use_7r ? M_t[0][127 - step] : c_frob[step];
        p1_fe_t cf1 = use_7r ? M_t[1][127 - step] : p1_mul(mu,  c_frob[step]);
        p1_fe_t cf2 = use_7r ? M_t[2][127 - step] : p1_mul(mu2, c_frob[step]);

        p1_fe_t eh0=p1_one(), C1=p1_one(), C2=p1_zero(), B1=p1_zero(), B2=p1_zero();
        for (int j=0;j<P1_LOG_HH;j++) eh0 = p1_mul(eh0, p1_add(p1_one(), p1_add(zh0_cur[j], z_open[11+j])));
        for (int j=0;j<6;j++) C1 = p1_mul(C1, p1_add(p1_one(), p1_add(zc_cur[j], z_open[3+j])));
        for (int c=0;c<64;c++) C2 = p1_add(C2, p1_mul(eq_oc[c], wm_cur[c]));
        for (int b=0;b<8;b++) { B1=p1_add(B1,p1_mul(eq_b[b],b1_cur[b])); B2=p1_add(B2,p1_mul(eq_b[b],b2_cur[b])); }
        p1_fe_t k0 = p1_mul(cf0, eh0), BC1 = p1_mul(k0, p1_mul(B1, C1)), BC2 = p1_mul(k0, p1_mul(B2, C2));
        for (int m=0;m<N_POLYS;m++) {
            p1_fe_t Am=p1_zero(), Dm=p1_zero();
            for (int s=0;s<4;s++) { Am=p1_add(Am,p1_mul(eq_s[s],a_cur[4*m+s])); Dm=p1_add(Dm,p1_mul(eq_s[s],d_cur[4*m+s])); }
            E_eval[m] = p1_add(E_eval[m], p1_add(p1_mul(Am, BC1), p1_mul(Dm, BC2)));
        }
        if (n_fam >= 2) {
            p1_fe_t eh1=p1_one(), C1b=p1_one();
            for (int j=0;j<P1_LOG_HH;j++) eh1 = p1_mul(eh1, p1_add(p1_one(), p1_add(zh1_cur[j], z_open[11+j])));
            for (int j=0;j<6;j++) C1b = p1_mul(C1b, p1_add(p1_one(), p1_add(zc1_cur[j], z_open[3+j])));
            E_eval[0] = p1_add(E_eval[0], p1_mul(p1_mul(cf1, eh1), p1_mul(eq_s[0], p1_mul(B1, C1b))));
        }
        if (n_fam >= 3) {
            p1_fe_t eh2=p1_one(), C2b=p1_one();
            for (int j=0;j<P1_LOG_HH;j++) eh2 = p1_mul(eh2, p1_add(p1_one(), p1_add(zh2_cur[j], z_open[11+j])));
            for (int j=0;j<6;j++) C2b = p1_mul(C2b, p1_add(p1_one(), p1_add(zc2_cur[j], z_open[3+j])));
            E_eval[2] = p1_add(E_eval[2], p1_mul(p1_mul(cf2, eh2), p1_mul(eq_s[3], p1_mul(B1, C2b))));
        }
        for (int i=0;i<12;i++) { a_cur[i]=p1_sq(a_cur[i]); d_cur[i]=p1_sq(d_cur[i]); }
        for (int b=0;b<8;b++)  { b1_cur[b]=p1_sq(b1_cur[b]); b2_cur[b]=p1_sq(b2_cur[b]); }
        for (int c=0;c<64;c++) wm_cur[c]=p1_sq(wm_cur[c]);
        for (int j=0;j<6;j++) { zc_cur[j]=p1_sq(zc_cur[j]); if(n_fam>=2) zc1_cur[j]=p1_sq(zc1_cur[j]); if(n_fam>=3) zc2_cur[j]=p1_sq(zc2_cur[j]); }
        for (int j=0;j<P1_LOG_HH;j++) { zh0_cur[j]=p1_sq(zh0_cur[j]); if(n_fam>=2) zh1_cur[j]=p1_sq(zh1_cur[j]); if(n_fam>=3) zh2_cur[j]=p1_sq(zh2_cur[j]); }
    }
    p1_fe_t wsc_rhs = p1_zero();
    for (int m=0;m<N_POLYS;m++) wsc_rhs = p1_add(wsc_rhs, p1_mul(pf->t_claim[m], E_eval[m]));
    if (!p1_eq(wsc_claim, wsc_rhs)) { *err_code=5; return 0; }
    qrom_fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    double tv3 = now_sec();

    /* Stage 5: FRI-4 + Merkle verification */
    p1_fe_t lam_f = p1_fs_squeeze(&fs, 400), lam2_f = p1_sq(lam_f);
    p1_fe_t fsc_claim = p1_add(pf->t_claim[0], p1_add(p1_mul(lam_f, pf->t_claim[1]), p1_mul(lam2_f, pf->t_claim[2])));
    p1_fe_t z_fri[LOG_K]; int fri_r = 0;
    for (int i=0;i<LOG_K;i++) {
        if (!p1_eq(p1_add(pf->fsc_s0[i], pf->fsc_s1[i]), fsc_claim)) { *err_code=6; return 0; }
        p1_fe_t msg[3]={pf->fsc_s0[i],pf->fsc_s1[i],pf->fsc_s2[i]}; qrom_fs_absorb(&fs,msg,sizeof(msg));
        z_fri[i] = p1_fs_squeeze(&fs, 500u+(uint32_t)i);
        p1_fe_t z = z_fri[i];
        fsc_claim = p1_add(pf->fsc_s0[i], p1_add(p1_mul(z, p1_add(fsc_claim, pf->fsc_s2[i])), p1_mul(p1_sq(z), pf->fsc_s2[i])));
        if ((i % 2 == 0) && fri_r < FRI_COMMIT_ROUNDS) { qrom_fs_absorb(&fs, pf->fri_roots[fri_r], 32); fri_r++; }
    }
    qrom_fs_absorb(&fs, pf->F_final, sizeof(pf->F_final));
    p1_fe_t eq_col = p1_one();
    for (int i=0;i<LOG_K;i++) eq_col = p1_mul(eq_col, p1_add(p1_one(), p1_add(z_open[LOG_INTERLEAVE+i], z_fri[i])));
    p1_fe_t f_cur[N_RS >> 9]; memcpy(f_cur, pf->F_final, sizeof(f_cur));
    uint32_t fn = N_RS >> 9;
    for (int i=9;i<LOG_K;i++) { fn >>= 1; for (uint32_t m=0;m<fn;m++) f_cur[m] = p1_fri_fold_pair(f_cur[2*m], f_cur[2*m+1], i, m, z_fri[i]); }
    p1_fe_t c_final = f_cur[0];
    for (uint32_t k=1;k<(1u<<LOG_RATE);k++) if (!p1_eq(f_cur[k], c_final)) { *err_code=7; return 0; }
    if (!p1_eq(fsc_claim, p1_mul(c_final, eq_col))) { *err_code=8; return 0; }
    p1_fe_t eq_row[16]; p1_build_eq_lsb(z_open, LOG_INTERLEAVE, eq_row);
    for (int q=0;q<pf->n_queries;q++) {
        uint32_t idx = qrom_fs_squeeze_u32(&fs, 1000u+(uint32_t)q) & (N_LEAVES0 - 1u);
        const p1_query_t *qr = &pf->queries[q];
        if (qr->leaf_idx0 != idx) { *err_code=10; return 0; }
        uint8_t dig[32]; p1_hash_leaf0_scalar(qr->leaf0, dig);
        uint32_t node = N_LEAVES0 + idx;
        for (int d=0;d<LOG_RS-1;d++) { if (node & 1u) p1_parent_scalar(qr->path0[d],dig,dig); else p1_parent_scalar(dig,qr->path0[d],dig); node >>= 1; }
        if (memcmp(dig, pf->commit_root, 32) != 0) { *err_code=11; return 0; }
        p1_fe_t f0_pt[2] = { p1_zero(), p1_zero() };
        const int cpm = P1_N_CHUNKS / N_POLYS;
        for (int par = 0; par < 2; par++) {
            p1_fe_t pv[3] = { p1_zero(), p1_zero(), p1_zero() };
            for (int m = 0; m < N_POLYS; m++) {
                for (int sub = 0; sub < cpm; sub++) {
                    const uint8_t *lo = qr->leaf0[m * cpm + sub][par];
                    const uint8_t *hi = qr->leaf0[m * cpm + sub][par] + 64;
                    for (int row = 0; row < 8; row++) {
                        uint8_t bytes[16];
                        for (int b = 0; b < 8; b++) { bytes[2*b] = lo[row*8 + b]; bytes[2*b + 1] = hi[row*8 + b]; }
                        gf128_t e; _mm_storeu_si128((__m128i *)e.w, phi_16bytes(bytes));
                        pv[m] = p1_add(pv[m], p1_mul_base(eq_row[sub * 8 + row], e));
                    }
                }
            }
            f0_pt[par] = p1_add(pv[0], p1_add(p1_mul(lam_f, pv[1]), p1_mul(lam2_f, pv[2])));
        }
        p1_fe_t cur_v = p1_fri_fold_pair(f0_pt[0], f0_pt[1], 0, idx, z_fri[0]);
        uint32_t cur_i = idx;
        for (int r=0;r<FRI_COMMIT_ROUNDS;r++) {
            uint32_t grp=cur_i>>2, pos=cur_i&3u;
            uint8_t fd[32]; p1_hash_fri_leaf_scalar(qr->fri_leaf[r], fd);
            uint32_t fnode = P1_FRI_N_LEAVES[r] + grp;
            for (int d=0;d<P1_FRI_DEPTH[r];d++) { if(fnode&1u) p1_parent_scalar(qr->fri_path[r][d],fd,fd); else p1_parent_scalar(fd,qr->fri_path[r][d],fd); fnode>>=1; }
            if (memcmp(fd, pf->fri_roots[r], 32) != 0) { *err_code=12+r; return 0; }
            if (!p1_eq(qr->fri_leaf[r][pos], cur_v)) { *err_code=20+r; return 0; }
            p1_fe_t m0=p1_fri_fold_pair(qr->fri_leaf[r][0],qr->fri_leaf[r][1],2*r+1,2*grp+0,z_fri[2*r+1]);
            p1_fe_t m1=p1_fri_fold_pair(qr->fri_leaf[r][2],qr->fri_leaf[r][3],2*r+1,2*grp+1,z_fri[2*r+1]);
            cur_v = p1_fri_fold_pair(m0, m1, 2*r+2, grp, z_fri[2*r+2]);
            cur_i = grp;
        }
        if (!p1_eq(cur_v, pf->F_final[cur_i])) { *err_code=30; return 0; }
    }
    double tv4 = now_sec();
    if (vp) { vp->v_zc=(tv1-tv0)*1e3; vp->v_bridge=(tv2-tv1)*1e3; vp->v_frob=(tv3-tv2)*1e3; vp->v_fri=(tv4-tv3)*1e3; vp->total=(tv4-tv0)*1e3; }
    *err_code = 0; return 1;
}

static void e12_mut_sbox(p1_mem_t *m, void *ctx) { (void)ctx; m->Y_bytes[3u*64u*X_STRIDE + 17u] ^= 1u; }
static void e12_mut_ff(p1_mem_t *m, void *ctx)   { (void)ctx; m->polys[2][1536u*16u + 5u] ^= 1u; }

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init fail\n"); return 1; }
    int td_ok = e12_init_trace_dual();
    e12_init_basis_m127();
    printf("================================================================================================================\n");
    printf("EXP 12 (PRIORITY 3): 7-ROUND RING-SWITCH COMPRESSION VS LEGACY PARTIALS | Cat1-256F | N=8,192 | 156q | 8T CCD0\n");
    printf("  128x128 Trace-Dual Basis Self-Check (Tr(e_j^* * g_beta[k]) == delta_jk): %s\n", td_ok ? "PASS" : "FAIL");
    printf("================================================================================================================\n\n");
    if (!td_ok) return 1;

    set_single_core_affinity(0);
    ccd_pool_t pool; pool_init_pinned(&pool, 0, 8);
    p1_mem_t *m = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(m);
    for (uint32_t h = 0; h < N_HASHES; h++)
        for (int b = 0; b < 64; b++) m->inputs[(size_t)h*64u + b] = (uint8_t)((h*131u + b*17u + 0x5Au) & 0xFFu);

    e12_proof_t *pf = (e12_proof_t *)calloc(1, sizeof(e12_proof_t));
    int cfgs[4][2] = { {1, 0}, {1, 1}, {3, 0}, {3, 1} };
    const char *names[4] = {
        "1-Family Legacy (1x s_partial = 4,096 B, 256-step Moore)",
        "1-Family 7-Round (7x K = 224 B, -3,872 B, 128-step Frob!)",
        "3-Family Legacy (3x s_partial = 12,288 B, 256-step Moore)",
        "3-Family 7-Round (7x K = 224 B, -12,064 B, 128-step Frob!)"
    };
    for (int ci = 0; ci < 4; ci++) {
        int nf = cfgs[ci][0], u7 = cfgs[ci][1], err = 0;
        e12_vprof_t vp;
        e12_prove(&pool, m, nf, u7, 156, NULL, NULL, pf, NULL);
        if (!e12_verify(pf, &err, &vp)) { fprintf(stderr, "FATAL: %s honest verify FAIL err=%d\n", names[ci], err); return 1; }

        int rej = 0;
        e12_prove(&pool, m, nf, u7, 156, e12_mut_sbox, NULL, pf, NULL); if (!e12_verify(pf, &err, NULL)) rej++;
        e12_prove(&pool, m, nf, u7, 156, e12_mut_ff,   NULL, pf, NULL); if (!e12_verify(pf, &err, NULL)) rej++;
        e12_prove(&pool, m, nf, u7, 156, NULL, NULL, pf, NULL);
        if (u7) { pf->R_7r[3].lo.w[0] ^= 1u; if (!e12_verify(pf, &err, NULL)) rej++; pf->R_7r[3].lo.w[0] ^= 1u; }
        else    { pf->s_partial[0][7].lo.w[0] ^= 1u; if (!e12_verify(pf, &err, NULL)) rej++; pf->s_partial[0][7].lo.w[0] ^= 1u; }
        pf->t_claim[0].lo.w[0] ^= 1u; if (!e12_verify(pf, &err, NULL)) rej++; pf->t_claim[0].lo.w[0] ^= 1u;
        pf->X_claim[2].lo.w[0] ^= 1u; if (!e12_verify(pf, &err, NULL)) rej++; pf->X_claim[2].lo.w[0] ^= 1u;

        const int NR = 7;
        double tot[7], s4t[7], s4o1[7], s4br[7], s4lu[7], s4o2[7], s4w[7], vm[7], vb[7], vf[7], vfr[7];
        for (int it = 0; it < NR; it++) {
            e12_prof_t pr;
            e12_prove(&pool, m, nf, u7, 156, NULL, NULL, pf, &pr);
            tot[it]=pr.total; s4t[it]=pr.s4_tot; s4o1[it]=pr.s4_o1; s4br[it]=pr.s4_bridge;
            s4lu[it]=pr.s4_lut; s4o2[it]=pr.s4_o2; s4w[it]=pr.s4_wsc;
            e12_verify(pf, &err, &vp);
            vm[it]=vp.total; vb[it]=vp.v_bridge; vf[it]=vp.v_frob; vfr[it]=vp.v_fri;
        }
        qsort(tot,NR,8,cmp_dbl); qsort(s4t,NR,8,cmp_dbl); qsort(s4o1,NR,8,cmp_dbl); qsort(s4br,NR,8,cmp_dbl);
        qsort(s4lu,NR,8,cmp_dbl); qsort(s4o2,NR,8,cmp_dbl); qsort(s4w,NR,8,cmp_dbl);
        qsort(vm,NR,8,cmp_dbl); qsort(vb,NR,8,cmp_dbl); qsort(vf,NR,8,cmp_dbl); qsort(vfr,NR,8,cmp_dbl);
        size_t wb = e12_wire_bytes(pf);
        printf("[%s]\n", names[ci]);
        printf("  Honest Verify: PASS (err=0) | Tamper Reject: %d/5 | RS Payload = %5zu B | Total Wire = %zu B\n",
               rej, u7 ? 7u*32u : (size_t)nf*128u*32u, wb);
        printf("  Prover (1x8 CCD0): Total=%.2f ms | Stage4=%.2f ms [O1=%.2f | Bridge=%.2f | LUT=%.2f | O2=%.2f | WSC=%.2f ms]\n",
               tot[3], s4t[3], s4o1[3], s4br[3], s4lu[3], s4o2[3], s4w[3]);
        printf("  1-Core Verify:     Total=%.3f ms [V_Bridge=%.3f | V_Frob+WSC=%.3f | V_FRI=%.3f ms]\n\n",
               vm[3], vb[3], vf[3], vfr[3]);
        if (rej != 5) return 1;
    }
    free(pf); fflush(stdout); _Exit(0);
    return 0;
}
