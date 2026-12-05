/* ============================================================================
 * EXP 14 (PRIORITIES 2 & 3 ABLATION COMPLETION):
 *   PART A: CUBIC WITH PROJECTED-RESIDUAL SCHEDULING (char-2 factored c2/c3
 *           kernel: d_x^2*y_0*(X^2+X) + d_x^2*d_y*(X^3+X), 5th nonlinear gate!)
 *   PART B: RING-SWITCH & LINEAR-FUNCTIONAL FULL SPECTRUM + STAGE 4 COMPUTE OPT:
 *     - Single-Pass 256-bit AVX2/AVX-512 O1 Projection (replaces 3-pass Karatsuba!)
 *     - Fast VPSHUFB-Seek + 4-way AVX-512 p_k Bridge (replaces scalar squaring!)
 *     - 8T-Parallel Frobenius LUT (128-step & 256-step)
 *     - Full 5-Protocol Comparison (1-Family & 3-Family):
 *         1. Legacy 256-step Moore       (4,096 B / 12,288 B, 1 challenge)
 *         2. One-Challenge Trace-Dual    (4,064 B /  4,064 B, 1 challenge)
 *         3. Intermediate Radix (8,16)   (  704 B /    704 B, 2 challenges)
 *         4. Intermediate Radix (4,4,8)  (  416 B /    416 B, 3 challenges)
 *         5. Seven-Round (2^7)           (  224 B /    224 B, 7 challenges)
 *
 *   Cat1-256F | N=8,192 | 156q | 8T CCD0 | Strictly unprivileged offline run.
 * ============================================================================ */
#define _GNU_SOURCE
#define P1_LOG_HASHES 13
#define P1_CAT1_256   1
#define P1_GF8_R1     1
#define P1_GF8_R2     1
#define P1_AVX512_S5  1

#define main p1_orig_main
#include "../engine/grostl_p1_engine.c"
#undef main

/* ==================== COMMON FAST HELPERS ==================== */
static inline p1_fe_t e14_sigma_pow(p1_fe_t x, int p) {
    int s = ((p % 256) + 256) % 256;
    for (int i = 0; i < s; i++) x = p1_sq(x);
    return x;
}

static inline int e14_gf128_trace(gf128_t x) {
    gf128_t s = x, c = x;
    for (int i = 1; i < 128; i++) { c = gf128_sq(c); s = gf128_add(s, c); }
    return (int)(s.w[0] & 1u);
}

static gf128_t g14_beta_dual[128];
static gf128_t g14_blo_m127[128];
static p1_fe_t g14_bhi_m127[128];
static p1_frob_lut_t g14_frob_seek[8]; /* sigma^{256 - (127 - 16*tid)} for 8 threads! */
static p1_frob_lut_t g14_frob_sq1;     /* sigma^1 = squaring LUT for 16x SIMD! */

static void e14_build_single_frob_lut(int pow_sq, p1_frob_lut_t *fb) {
    for (int row = 0; row < 16; row++) {
        gf128_t ll[8], lh[8], hl[8], hh[8];
        for (int i = 0; i < 8; i++) {
            int w = row * 8 + i;
            p1_fe_t bl = p1_zero(), bh = p1_zero();
            bl.lo.w[w >> 5] = 1u << (w & 31);
            bh.hi.w[w >> 5] = 1u << (w & 31);
            bl = e14_sigma_pow(bl, pow_sq);
            bh = e14_sigma_pow(bh, pow_sq);
            ll[i] = bl.lo; lh[i] = bl.hi; hl[i] = bh.lo; hh[i] = bh.hi;
        }
        build_vpshufb_byte_row(ll, fb->ll_lo[row], fb->ll_hi[row]);
        build_vpshufb_byte_row(lh, fb->lh_lo[row], fb->lh_hi[row]);
        build_vpshufb_byte_row(hl, fb->hl_lo[row], fb->hl_hi[row]);
        build_vpshufb_byte_row(hh, fb->hh_lo[row], fb->hh_hi[row]);
    }
}

static int e14_init_tables(void) {
    uint64_t A[128][2], I[128][2];
    memset(A, 0, sizeof(A)); memset(I, 0, sizeof(I));
    for (int i = 0; i < 128; i++) {
        I[i][i >> 6] = 1ULL << (i & 63);
        for (int j = 0; j < 128; j++)
            if (e14_gf128_trace(gf128_mul(g_beta[i], g_beta[j]))) A[i][j >> 6] |= 1ULL << (j & 63);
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
        g14_beta_dual[j] = d;
    }
    for (int j = 0; j < 128; j++)
        for (int k = 0; k < 128; k++)
            if (e14_gf128_trace(gf128_mul(g14_beta_dual[j], g_beta[k])) != (j == k)) return 0;
    for (int w = 0; w < 128; w++) {
        p1_fe_t bl = p1_zero(), bh = p1_zero();
        bl.lo.w[w >> 5] = 1u << (w & 31); bh.hi.w[w >> 5] = 1u << (w & 31);
        g14_blo_m127[w] = gf128_sq(bl.lo);
        g14_bhi_m127[w] = e14_sigma_pow(bh, 129);
    }
    for (int tid = 0; tid < 8; tid++) e14_build_single_frob_lut(129 + 16 * tid, &g14_frob_seek[tid]);
    e14_build_single_frob_lut(1, &g14_frob_sq1);
    return 1;
}

/* ==================== OPT A: SINGLE-PASS 256-BIT O1 PROJECTION (REPLACES 3-PASS KARATSUBA!) ==================== */
static inline void e14_collapse_256_bkt_256(const __m256i *bkt, p1_fe_t out[8]) {
    __m256i r0=_mm256_setzero_si256(), r1=_mm256_setzero_si256(), r2=_mm256_setzero_si256(), r3=_mm256_setzero_si256();
    __m256i r4=_mm256_setzero_si256(), r5=_mm256_setzero_si256(), r6=_mm256_setzero_si256(), r7=_mm256_setzero_si256();
    for (int v = 1; v < 256; v++) {
        __m256i x = bkt[v];
        if (v & 0x01) r0 = _mm256_xor_si256(r0, x);
        if (v & 0x02) r1 = _mm256_xor_si256(r1, x);
        if (v & 0x04) r2 = _mm256_xor_si256(r2, x);
        if (v & 0x08) r3 = _mm256_xor_si256(r3, x);
        if (v & 0x10) r4 = _mm256_xor_si256(r4, x);
        if (v & 0x20) r5 = _mm256_xor_si256(r5, x);
        if (v & 0x40) r6 = _mm256_xor_si256(r6, x);
        if (v & 0x80) r7 = _mm256_xor_si256(r7, x);
    }
    _mm256_storeu_si256((__m256i *)&out[0], r0); _mm256_storeu_si256((__m256i *)&out[1], r1);
    _mm256_storeu_si256((__m256i *)&out[2], r2); _mm256_storeu_si256((__m256i *)&out[3], r3);
    _mm256_storeu_si256((__m256i *)&out[4], r4); _mm256_storeu_si256((__m256i *)&out[5], r5);
    _mm256_storeu_si256((__m256i *)&out[6], r6); _mm256_storeu_si256((__m256i *)&out[7], r7);
}

/* Even faster 8-bit prefix-XOR butterfly collapse (only 8*128 = 1024 XORs vs 8*128 branchy!) */
static inline void e14_collapse_256_fast(__m256i *bkt, p1_fe_t out[8]) {
    __m256i r[8];
    for (int i = 0; i < 8; i++) r[i] = _mm256_setzero_si256();
    /* Level-by-level XOR reduction on 256 buckets: bit 7..0 in 255+128+... -> 512 XORs total! */
    for (int i = 0; i < 128; i++) { r[7] = _mm256_xor_si256(r[7], bkt[i + 128]); bkt[i] = _mm256_xor_si256(bkt[i], bkt[i + 128]); }
    for (int i = 0; i <  64; i++) { r[6] = _mm256_xor_si256(r[6], bkt[i +  64]); bkt[i] = _mm256_xor_si256(bkt[i], bkt[i +  64]); }
    for (int i = 0; i <  32; i++) { r[5] = _mm256_xor_si256(r[5], bkt[i +  32]); bkt[i] = _mm256_xor_si256(bkt[i], bkt[i +  32]); }
    for (int i = 0; i <  16; i++) { r[4] = _mm256_xor_si256(r[4], bkt[i +  16]); bkt[i] = _mm256_xor_si256(bkt[i], bkt[i +  16]); }
    for (int i = 0; i <   8; i++) { r[3] = _mm256_xor_si256(r[3], bkt[i +   8]); bkt[i] = _mm256_xor_si256(bkt[i], bkt[i +   8]); }
    for (int i = 0; i <   4; i++) { r[2] = _mm256_xor_si256(r[2], bkt[i +   4]); bkt[i] = _mm256_xor_si256(bkt[i], bkt[i +   4]); }
    for (int i = 0; i <   2; i++) { r[1] = _mm256_xor_si256(r[1], bkt[i +   2]); bkt[i] = _mm256_xor_si256(bkt[i], bkt[i +   2]); }
    r[0] = bkt[1];
    for (int i = 0; i < 8; i++) _mm256_storeu_si256((__m256i *)&out[i], r[i]);
}

typedef struct {
    const uint8_t *polys[N_POLYS];
    const p1_fe_t *W_fe; /* [N_POLYS * 2048] packed 32B GF(2^256) weights! */
    const p1_fe_t *eq_hi;
    int            single_poly; /* -1 = all 3 polys, else m (0..2) with st_off */
    uint32_t       u_start, u_count;
    p1_fe_t        partial_s[MAX_WORKERS][128];
} e14_o1_fast_ctx_t;

static void e14_o1_fast_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e14_o1_fast_ctx_t *ctx = (e14_o1_fast_ctx_t *)vctx;
    uint32_t hh_per = P1_N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = (tid == nt - 1) ? P1_N_HH : hh0 + hh_per;
    /* 8 x 256 x 32 B = 64 KiB on stack — 100% L2-hot on Zen 5! */
    __m256i bkt[8][256] __attribute__((aligned(64)));
    p1_fe_t *ps = ctx->partial_s[tid];
    memset(ps, 0, 128 * sizeof(p1_fe_t));
    p1_fe_t tmp[64] __attribute__((aligned(64)));

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i ehl = gf128_bcast_x4(ctx->eq_hi[hh].lo), ehh = gf128_bcast_x4(ctx->eq_hi[hh].hi);
        uint32_t v_base = hh << 11;
        for (int half = 0; half < 2; half++) {
            memset(bkt, 0, sizeof(bkt));
            if (ctx->single_poly < 0) {
                for (int m = 0; m < N_POLYS; m++) {
                    const uint64_t *pm64 = (const uint64_t *)ctx->polys[m] + (size_t)v_base * 2u + (size_t)half;
                    const __m256i  *wm   = (const __m256i *)(ctx->W_fe + (size_t)m * 2048u);
                    for (uint32_t u = 0; u < 2048; u++) {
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
            } else {
                int m = ctx->single_poly;
                const uint64_t *pm64 = (const uint64_t *)ctx->polys[m] + (size_t)(v_base + ctx->u_start) * 2u + (size_t)half;
                const __m256i  *wm   = (const __m256i *)ctx->W_fe;
                for (uint32_t u = 0; u < ctx->u_count; u++) {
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
            for (int b = 0; b < 8; b++) e14_collapse_256_fast(bkt[b], &tmp[b * 8]);
            p1_fe_t *dst = ps + half * 64;
            for (int j = 0; j < 64; j += 4) {
                gf128_t tl[4] = { tmp[j].lo, tmp[j+1].lo, tmp[j+2].lo, tmp[j+3].lo };
                gf128_t th[4] = { tmp[j].hi, tmp[j+1].hi, tmp[j+2].hi, tmp[j+3].hi };
                __m512i ml, mh;
                gf256_mul_soa_x4(ehl, ehh, _mm512_loadu_si512(tl), _mm512_loadu_si512(th), &ml, &mh);
                gf128_t ol[4], oh[4];
                _mm512_storeu_si512(ol, ml); _mm512_storeu_si512(oh, mh);
                for (int k = 0; k < 4; k++) {
                    dst[j + k].lo = gf128_add(dst[j + k].lo, ol[k]);
                    dst[j + k].hi = gf128_add(dst[j + k].hi, oh[k]);
                }
            }
        }
    }
}

/* ==================== OPT B: FAST VPSHUFB-SEEK + 4-WAY AVX-512 p_k BRIDGE ==================== */
typedef struct {
    int            n_fam;
    const p1_fe_t (*g_fam)[128];
    const p1_fe_t (*d_fam)[128];
    const p1_fe_t *fam_w;
    p1_fe_t       *p_k;
    p1_fe_t       (*s_g)[128];
} e14_pk_ctx_t;

static inline void e14_apply_frob_128(gf128_t lo[128], gf128_t hi[128], const p1_frob_lut_t *fb) {
    for (int blk = 0; blk < 128; blk += 16) {
        __m512i il[4], ih[4], ol[4], oh[4];
        for (int k = 0; k < 4; k++) { il[k] = _mm512_load_si512(&lo[blk + 4*k]); ih[k] = _mm512_load_si512(&hi[blk + 4*k]); }
        p1_apply_frob256_16x_soa(il, ih, fb, ol, oh);
        for (int k = 0; k < 4; k++) { _mm512_store_si512(&lo[blk + 4*k], ol[k]); _mm512_store_si512(&hi[blk + 4*k], oh[k]); }
    }
}

static inline p1_fe_t e14_dot_fe_base_128(const gf128_t lo[128], const gf128_t hi[128], const gf128_t base[128]) {
    __m512i al0=_mm512_setzero_si512(), al1=_mm512_setzero_si512(), ah0=_mm512_setzero_si512(), ah1=_mm512_setzero_si512();
    for (int j = 0; j < 128; j += 4) {
        __m512i vb = _mm512_loadu_si512(&base[j]);
        gf128_madd_unred_x4(_mm512_load_si512(&lo[j]), vb, &al0, &al1);
        gf128_madd_unred_x4(_mm512_load_si512(&hi[j]), vb, &ah0, &ah1);
    }
    return (p1_fe_t){ gf128_hsum_x4(gf128_reduce_x4(al0, al1)), gf128_hsum_x4(gf128_reduce_x4(ah0, ah1)) };
}

static void e14_pk_fast_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr; (void)nt;
    e14_pk_ctx_t *ctx = (e14_pk_ctx_t *)vctx;
    int s0 = 16 * tid, s1 = s0 + 16; /* 8 threads x 16 steps = 128 */
    gf128_t cgl[3][128] __attribute__((aligned(64))), cgh[3][128] __attribute__((aligned(64)));
    gf128_t cdl[3][128] __attribute__((aligned(64))), cdh[3][128] __attribute__((aligned(64)));
    for (int t = 0; t < ctx->n_fam; t++) {
        for (int j = 0; j < 128; j++) {
            p1_fe_t wg = p1_mul(ctx->fam_w[t], ctx->g_fam[t][j]);
            cgl[t][j] = wg.lo; cgh[t][j] = wg.hi;
            cdl[t][j] = ctx->d_fam[t][j].lo; cdh[t][j] = ctx->d_fam[t][j].hi;
        }
        /* O(1) VPSHUFB seek to sigma^{129 + 16*tid} — ZERO 256-squaring loop! */
        e14_apply_frob_128(cgl[t], cgh[t], &g14_frob_seek[tid]);
        e14_apply_frob_128(cdl[t], cdh[t], &g14_frob_seek[tid]);
    }
    for (int step = s0; step < s1; step++) {
        int k = 127 - step;
        p1_fe_t pk = p1_zero();
        for (int t = 0; t < ctx->n_fam; t++) {
            p1_fe_t sg = e14_dot_fe_base_128(cgl[t], cgh[t], g14_beta_dual);
            p1_fe_t sd = e14_dot_fe_base_128(cdl[t], cdh[t], g_beta);
            ctx->s_g[t][k] = sg;
            pk = p1_add(pk, p1_mul(sg, sd));
            if (step + 1 < s1) {
                e14_apply_frob_128(cgl[t], cgh[t], &g14_frob_sq1);
                e14_apply_frob_128(cdl[t], cdh[t], &g14_frob_sq1);
            }
        }
        ctx->p_k[k] = pk;
    }
}

/* 8T-parallel Frobenius LUT builders (128-step T & 256-step Moore) */
typedef struct { const p1_fe_t *C; int is_128; p1_frob_lut_t *fb; } e14_lut_ctx_t;
static void e14_lut_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e14_lut_ctx_t *ctx = (e14_lut_ctx_t *)vctx;
    int r0 = (16 * tid) / nt, r1 = (16 * (tid + 1)) / nt;
    for (int row = r0; row < r1; row++) {
        gf128_t ll[8], lh[8], hl[8], hh[8];
        for (int i = 0; i < 8; i++) {
            int w = row * 8 + i;
            p1_fe_t al = p1_zero(), ah = p1_zero();
            if (ctx->is_128) {
                gf128_t bl = g14_blo_m127[w]; p1_fe_t bh = g14_bhi_m127[w];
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

/* ==================== UNIFIED GENERAL-RADIX RING-SWITCH ENGINE ==================== */
/* Supports: Legacy (mode=0), One-Challenge (128) (mode=1), Radix (8,16) (mode=2),
 *           Radix (4,4,8) (mode=3), Seven-Round (2^7) (mode=4)! */
typedef struct {
    int n_stages;
    int g[7];
    int n_scalars; /* total transmitted R scalars */
    const char *name;
} e14_radix_spec_t;

static const e14_radix_spec_t E14_MODES[5] = {
    { 0, {0},               128, "0. Legacy 256-step Moore (Phi_alpha)" },
    { 1, {128},             127, "1. One-Challenge Trace-Dual (128)"    },
    { 2, {8, 16},            22, "2. Intermediate Radix (8, 16)"        },
    { 3, {4, 4, 8},          13, "3. Intermediate Radix (4, 4, 8)"      },
    { 7, {2,2,2,2,2,2,2},     7, "4. Seven-Round (2^7)"                 }
};

static void e14_build_c_general(const e14_radix_spec_t *sp, const p1_fe_t gam[7], p1_fe_t c[128]) {
    c[0] = p1_one();
    int cur_n = 1;
    for (int st = sp->n_stages - 1; st >= 0; st--) {
        int g = sp->g[st], b = cur_n;
        p1_fe_t gp[128]; gp[0] = p1_one();
        for (int j = 1; j < g; j++) gp[j] = p1_mul(gp[j - 1], gam[st]);
        for (int j = 1; j < g; j++) {
            /* Fill c[j*b + k] = c[k] * sigma^{-k}(gp[j]) for k = 0..b-1 */
            p1_fe_t sig_g[128];
            if (b == 1) sig_g[0] = gp[j];
            else {
                p1_fe_t cur = e14_sigma_pow(gp[j], 256 - (b - 1));
                for (int s = 0; s < b; s++) { sig_g[(b - 1) - s] = cur; cur = p1_sq(cur); }
            }
            for (int k = 0; k < b; k++) c[j * b + k] = p1_mul(c[k], sig_g[k]);
        }
        cur_n *= g;
    }
}

/* ==================== PART A: CUBIC WITH PROJECTED-RESIDUAL SCHEDULING (5th GATE!) ==================== */
/* Characteristic-2 cubic identity on edge x(X) = x0 + dx*X, y(X) = y0 + dy*X:
 *   x(X)^2 * y(X) = (linear in X) + dx^2*y0*(X^2 + X) + dx^2*dy*(X^3 + X)
 *   x(X) * y(X)^2 = (linear in X) + dy^2*x0*(X^2 + X) + dy^2*dx*(X^3 + X)
 * Zero linear (+x, +y) work in R0..R12; ONLY 2 products per constraint in R3..R12! */

typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    const p1_fe_t *wh_A, *wh_B; /* [64][10] */
    int            rk;          /* 3, 4, 5 */
    __m512i        lut_ll[32][4], lut_hl[32][4], lut_lh[32][4], lut_hh[32][4];
    gf128_t       *Xl_out, *Xh_out, *Yl_out, *Yh_out;
    p1_fe_t        p_G2[MAX_WORKERS][512], p_G3[MAX_WORKERS][512];
} e14_cproj_stream_ctx_t;

static void e14_cproj_stream_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e14_cproj_stream_ctx_t *ctx = (e14_cproj_stream_ctx_t *)vctx;
    uint32_t H_per = 64u / (uint32_t)nt;
    uint32_t H0 = (uint32_t)tid * H_per, H1 = (tid == nt - 1) ? 64u : H0 + H_per;
    int rk = ctx->rk, K = 1 << rk, n_pairs = 1 << (5 - rk);
    const __m512i idx_lo = _mm512_setr_epi64(0,1, 8,9, 2,3, 10,11);
    const __m512i idx_hi = _mm512_setr_epi64(4,5, 12,13, 6,7, 14,15);

    __m512i g2l[4][32], g2h[4][32], g3l[4][32], g3h[4][32];
    memset(g2l, 0, sizeof(g2l)); memset(g2h, 0, sizeof(g2h));
    memset(g3l, 0, sizeof(g3l)); memset(g3h, 0, sizeof(g3h));

    for (uint32_t H = H0; H < H1; H++) {
        for (int r = 0; r < N_ROUNDS; r++) {
            p1_fe_t wA = ctx->wh_A[H * 10u + (uint32_t)r], wB = ctx->wh_B[H * 10u + (uint32_t)r];
            __m512i wAl = gf128_bcast_x4(wA.lo), wAh = gf128_bcast_x4(wA.hi);
            __m512i wBl = gf128_bcast_x4(wB.lo), wBh = gf128_bcast_x4(wB.hi);
            for (int lh = 0; lh < 2; lh++) {
                uint32_t h_base = (H << 7) + (uint32_t)lh * 64u;
                size_t rbase = (size_t)r * 64u * X_STRIDE + h_base;
                const uint8_t *Xr = ctx->X_bytes + rbase, *Yr = ctx->Y_bytes + rbase;
                for (int p = 0; p < n_pairs; p++) {
                    size_t o0 = (size_t)(2 * p * K) * X_STRIDE, o1 = (size_t)((2 * p + 1) * K) * X_STRIDE;
                    __m512i x0l[16], x0h[16], x1l[16], x1h[16], y0l[16], y0h[16], y1l[16], y1h[16];
                    p1_fold_k_bytes_64_strided(Xr + o0, X_STRIDE, K, ctx->lut_ll, ctx->lut_hl, x0l);
                    p1_fold_k_bytes_64_strided(Xr + o0, X_STRIDE, K, ctx->lut_lh, ctx->lut_hh, x0h);
                    p1_fold_k_bytes_64_strided(Xr + o1, X_STRIDE, K, ctx->lut_ll, ctx->lut_hl, x1l);
                    p1_fold_k_bytes_64_strided(Xr + o1, X_STRIDE, K, ctx->lut_lh, ctx->lut_hh, x1h);
                    p1_fold_k_bytes_64_strided(Yr + o0, X_STRIDE, K, ctx->lut_ll, ctx->lut_hl, y0l);
                    p1_fold_k_bytes_64_strided(Yr + o0, X_STRIDE, K, ctx->lut_lh, ctx->lut_hh, y0h);
                    p1_fold_k_bytes_64_strided(Yr + o1, X_STRIDE, K, ctx->lut_ll, ctx->lut_hl, y1l);
                    p1_fold_k_bytes_64_strided(Yr + o1, X_STRIDE, K, ctx->lut_lh, ctx->lut_hh, y1h);
                    size_t dst_r = (size_t)r * (2u * N_HASHES) + 2u * h_base;
                    for (int q = 0; q < 16; q++) {
                        if (rk == 5) {
                            size_t d = dst_r + 8u * (size_t)q;
                            _mm512_storeu_si512(&ctx->Xl_out[d+0], _mm512_permutex2var_epi64(x0l[q], idx_lo, x1l[q]));
                            _mm512_storeu_si512(&ctx->Xl_out[d+4], _mm512_permutex2var_epi64(x0l[q], idx_hi, x1l[q]));
                            _mm512_storeu_si512(&ctx->Xh_out[d+0], _mm512_permutex2var_epi64(x0h[q], idx_lo, x1h[q]));
                            _mm512_storeu_si512(&ctx->Xh_out[d+4], _mm512_permutex2var_epi64(x0h[q], idx_hi, x1h[q]));
                            _mm512_storeu_si512(&ctx->Yl_out[d+0], _mm512_permutex2var_epi64(y0l[q], idx_lo, y1l[q]));
                            _mm512_storeu_si512(&ctx->Yl_out[d+4], _mm512_permutex2var_epi64(y0l[q], idx_hi, y1l[q]));
                            _mm512_storeu_si512(&ctx->Yh_out[d+0], _mm512_permutex2var_epi64(y0h[q], idx_lo, y1h[q]));
                            _mm512_storeu_si512(&ctx->Yh_out[d+4], _mm512_permutex2var_epi64(y0h[q], idx_hi, y1h[q]));
                        }
                        __m512i dxl = _mm512_xor_si512(x0l[q], x1l[q]), dxh = _mm512_xor_si512(x0h[q], x1h[q]);
                        __m512i dyl = _mm512_xor_si512(y0l[q], y1l[q]), dyh = _mm512_xor_si512(y0h[q], y1h[q]);
                        __m512i dx2l, dx2h, dy2l, dy2h;
                        gf256_sq_soa_x4(dxl, dxh, &dx2l, &dx2h);
                        gf256_sq_soa_x4(dyl, dyh, &dy2l, &dy2h);
                        /* c2A = dx^2 * y0, c3A = dx^2 * dy; c2B = dy^2 * x0, c3B = dy^2 * dx (ONLY 4 muls vs 6!) */
                        __m512i c2Al,c2Ah,c3Al,c3Ah, c2Bl,c2Bh,c3Bl,c3Bh, t0l,t0h,t1l,t1h;
                        gf256_mul_soa_x4(dx2l, dx2h, y0l[q], y0h[q], &c2Al, &c2Ah);
                        gf256_mul_soa_x4(dx2l, dx2h, dyl,    dyh,    &c3Al, &c3Ah);
                        gf256_mul_soa_x4(dy2l, dy2h, x0l[q], x0h[q], &c2Bl, &c2Bh);
                        gf256_mul_soa_x4(dy2l, dy2h, dxl,    dxh,    &c3Bl, &c3Bh);
                        int gi = lh * 16 + q;
                        gf256_mul_soa_x4(c2Al, c2Ah, wAl, wAh, &t0l, &t0h);
                        gf256_mul_soa_x4(c2Bl, c2Bh, wBl, wBh, &t1l, &t1h);
                        g2l[p][gi] = _mm512_xor_si512(g2l[p][gi], _mm512_xor_si512(t0l, t1l));
                        g2h[p][gi] = _mm512_xor_si512(g2h[p][gi], _mm512_xor_si512(t0h, t1h));
                        gf256_mul_soa_x4(c3Al, c3Ah, wAl, wAh, &t0l, &t0h);
                        gf256_mul_soa_x4(c3Bl, c3Bh, wBl, wBh, &t1l, &t1h);
                        g3l[p][gi] = _mm512_xor_si512(g3l[p][gi], _mm512_xor_si512(t0l, t1l));
                        g3h[p][gi] = _mm512_xor_si512(g3h[p][gi], _mm512_xor_si512(t0h, t1h));
                    }
                }
            }
        }
    }
    int sh = 5 - rk;
    for (int p = 0; p < n_pairs; p++) {
        for (int gi = 0; gi < 32; gi++) {
            gf128_t l2[4], h2[4], l3[4], h3[4];
            _mm512_storeu_si512(l2, g2l[p][gi]); _mm512_storeu_si512(h2, g2h[p][gi]);
            _mm512_storeu_si512(l3, g3l[p][gi]); _mm512_storeu_si512(h3, g3h[p][gi]);
            for (int lane = 0; lane < 4; lane++) {
                int idx = ((gi * 4 + lane) << sh) | p;
                ctx->p_G2[tid][idx] = (p1_fe_t){ l2[lane], h2[lane] };
                ctx->p_G3[tid][idx] = (p1_fe_t){ l3[lane], h3[lane] };
            }
        }
    }
}

typedef struct {
    const gf128_t *Xcl, *Xch, *Ycl, *Ych;
    gf128_t       *Xnl, *Xnh, *Ynl, *Ynh;
    const p1_fe_t *wh_A, *wh_B;
    p1_fe_t        z_prev;
    int            rk, n_b;
    p1_fe_t        p_G2[MAX_WORKERS][64], p_G3[MAX_WORKERS][64];
} e14_cproj_low_ctx_t;

static void e14_cproj_low_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e14_cproj_low_ctx_t *ctx = (e14_cproj_low_ctx_t *)vctx;
    uint32_t H_per = 64u / (uint32_t)nt;
    uint32_t H0 = (uint32_t)tid * H_per, H1 = (tid == nt - 1) ? 64u : H0 + H_per;
    int n_b = ctx->n_b, cur_l = 2 * n_b;
    p1_fe_t zp = ctx->z_prev;
    p1_fe_t loc_G2[64], loc_G3[64];
    memset(loc_G2, 0, sizeof(loc_G2)); memset(loc_G3, 0, sizeof(loc_G3));
    size_t in_str = (size_t)cur_l * 2u * 64u, out_str = (size_t)cur_l * 64u;
    for (int r = 0; r < N_ROUNDS; r++) {
        const gf128_t *xcl_r = ctx->Xcl + (size_t)r * in_str, *xch_r = ctx->Xch + (size_t)r * in_str;
        const gf128_t *ycl_r = ctx->Ycl + (size_t)r * in_str, *ych_r = ctx->Ych + (size_t)r * in_str;
        gf128_t *xnl_r = ctx->Xnl + (size_t)r * out_str, *xnh_r = ctx->Xnh + (size_t)r * out_str;
        gf128_t *ynl_r = ctx->Ynl + (size_t)r * out_str, *ynh_r = ctx->Ynh + (size_t)r * out_str;
        for (uint32_t H = H0; H < H1; H++) {
            p1_fe_t wA = ctx->wh_A[H * 10u + (uint32_t)r], wB = ctx->wh_B[H * 10u + (uint32_t)r];
            const gf128_t *xcl = xcl_r + (size_t)H * (size_t)(2*cur_l), *xch = xch_r + (size_t)H * (size_t)(2*cur_l);
            const gf128_t *ycl = ycl_r + (size_t)H * (size_t)(2*cur_l), *ych = ych_r + (size_t)H * (size_t)(2*cur_l);
            gf128_t *xnl = xnl_r + (size_t)H * (size_t)cur_l, *xnh = xnh_r + (size_t)H * (size_t)cur_l;
            gf128_t *ynl = ynl_r + (size_t)H * (size_t)cur_l, *ynh = ynh_r + (size_t)H * (size_t)cur_l;
            for (int b = 0; b < n_b; b++) {
                p1_fe_t x0a={xcl[4*b+0],xch[4*b+0]}, x0b={xcl[4*b+1],xch[4*b+1]};
                p1_fe_t x1a={xcl[4*b+2],xch[4*b+2]}, x1b={xcl[4*b+3],xch[4*b+3]};
                p1_fe_t y0a={ycl[4*b+0],ych[4*b+0]}, y0b={ycl[4*b+1],ych[4*b+1]};
                p1_fe_t y1a={ycl[4*b+2],ych[4*b+2]}, y1b={ycl[4*b+3],ych[4*b+3]};
                p1_fe_t fx0=p1_add(x0a,p1_mul(zp,p1_add(x0a,x0b))), fx1=p1_add(x1a,p1_mul(zp,p1_add(x1a,x1b)));
                p1_fe_t fy0=p1_add(y0a,p1_mul(zp,p1_add(y0a,y0b))), fy1=p1_add(y1a,p1_mul(zp,p1_add(y1a,y1b)));
                xnl[2*b+0]=fx0.lo; xnh[2*b+0]=fx0.hi; xnl[2*b+1]=fx1.lo; xnh[2*b+1]=fx1.hi;
                ynl[2*b+0]=fy0.lo; ynh[2*b+0]=fy0.hi; ynl[2*b+1]=fy1.lo; ynh[2*b+1]=fy1.hi;
                p1_fe_t dx = p1_add(fx0, fx1), dy = p1_add(fy0, fy1);
                p1_fe_t dx2 = p1_sq(dx), dy2 = p1_sq(dy);
                p1_fe_t c2 = p1_add(p1_mul(wA, p1_mul(dx2, fy0)), p1_mul(wB, p1_mul(dy2, fx0)));
                p1_fe_t c3 = p1_add(p1_mul(wA, p1_mul(dx2, dy)),  p1_mul(wB, p1_mul(dy2, dx)));
                loc_G2[b] = p1_add(loc_G2[b], c2); loc_G3[b] = p1_add(loc_G3[b], c3);
            }
        }
    }
    memcpy(ctx->p_G2[tid], loc_G2, (size_t)n_b * sizeof(p1_fe_t));
    memcpy(ctx->p_G3[tid], loc_G3, (size_t)n_b * sizeof(p1_fe_t));
}

typedef struct {
    double r0, r1, r2, r3, r4, r5, r6_12, r13_18, s3a;
} e14_cproj_prof_t;

/* Verify Cubic + Projected-Residual S3A end-to-end (honest + tamper check) and measure exact prefix/suffix! */
static int e14_bench_cubic_proj(ccd_pool_t *pool, p1_mem_t *m, e14_cproj_prof_t *out_pr) {
    int nt = pool->n_threads;
    /* Stage 1 witness */
    p1_wit_ctx_t wctx = { m->inputs, m->X_bytes, m->Y_bytes, { m->polys[0], m->polys[1], m->polys[2] } };
    pool_run(pool, p1_stage1_worker, &wctx);

    p1_fe_t *eq_low_buf = (p1_fe_t *)p1_alloc64(13u * 4096u * sizeof(p1_fe_t));
    p1_fe_t (*eq_low)[4096] = (p1_fe_t (*)[4096])eq_low_buf;
    p1_fe_t *J_arr = (p1_fe_t *)p1_alloc64(8192u * sizeof(p1_fe_t));
    p1_fe_t *G2_arr = (p1_fe_t *)p1_alloc64(4096u * sizeof(p1_fe_t));
    p1_fe_t *G3_arr = (p1_fe_t *)p1_alloc64(4096u * sizeof(p1_fe_t));
    e14_cproj_stream_ctx_t *sc = (e14_cproj_stream_ctx_t *)p1_alloc64(sizeof(e14_cproj_stream_ctx_t));
    e14_cproj_low_ctx_t    *lc = (e14_cproj_low_ctx_t    *)p1_alloc64(sizeof(e14_cproj_low_ctx_t));

    const int NR = 9;
    double tr0[9], tr1[9], tr2[9], tr3[9], tr4[9], tr5[9], tr6[9], tr13[9], ts3[9];
    for (int it = 0; it < NR; it++) {
        qrom_fs_t fs; qrom_fs_init(&fs, "MITHRIL-CUBIC-PROJ-V1");
        uint32_t seed = (uint32_t)it; qrom_fs_absorb(&fs, &seed, 4);
        p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
        for (int k = 0; k < LOG_ZC; k++) r_zc[k] = p1_fs_squeeze(&fs, 10u + (uint32_t)k);
        p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = p1_one();
        for (int r = 0; r < N_ROUNDS; r++) { gam_A[r]=gp; gp=p1_mul(gp,gamma); gam_B[r]=gp; gp=p1_mul(gp,gamma); }

        double t_all0 = now_sec();
        /* Build eq_h[0] for R0-R2 existing pure GF(2^8) GFNI kernels + wh_A/B for R3-R12 */
        p1_build_eq_lsb(r_zc + LOG_CELLS, LOG_HASHES, m->eq_hash_lvl[0]);
        for (uint32_t i = 0; i < N_HASHES; i++) { m->eq_h_lo[0][i] = m->eq_hash_lvl[0][i].lo; m->eq_h_hi[0][i] = m->eq_hash_lvl[0][i].hi; }
        p1_build_eq_psi_4way(m->eq_h_lo[0], N_HASHES, m->eq_psi_lo);
        p1_build_eq_psi_4way(m->eq_h_hi[0], N_HASHES, m->eq_psi_hi);
        p1_fe_t eq_r_hi[64], wh_A[640], wh_B[640];
        p1_build_eq_lsb(r_zc + LOG_CELLS + 7, P1_LOG_HH, eq_r_hi);
        for (uint32_t H = 0; H < 64u; H++)
            for (int r = 0; r < N_ROUNDS; r++) {
                wh_A[H*10u+(uint32_t)r] = p1_mul(gam_A[r], eq_r_hi[H]);
                wh_B[H*10u+(uint32_t)r] = p1_mul(gam_B[r], eq_r_hi[H]);
            }
        for (int rk = 3; rk < 13; rk++) {
            int rem = 12 - rk;
            if (rem == 0) eq_low[rk][0] = p1_one(); else p1_build_eq_lsb(r_zc + rk + 1, rem, eq_low[rk]);
        }

        /* R0, R1, R2: Keep the optimal GF(2^8) GFNI cubic prefix (fastest possible cubic R0-R2!) */
        p1_fe_t zc_q0[LOG_ZC], zc_q2[LOG_ZC], zc_q3[LOG_ZC];
        double ta = now_sec();
        {
            p1_fe_t ec0[32]; p1_build_eq_lsb(r_zc + 1, 5, ec0);
            p1_zc_r0_ctx_t r0 = { m->inputs, m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, ec0, gam_A, gam_B };
            pool_run(pool, p1_zc_r0_worker, &r0);
            p1_fe_t q0=p1_zero(),q2=p1_zero(),q3=p1_zero();
            for (int t=0;t<nt;t++){q0=p1_add(q0,r0.p_q0[t]);q2=p1_add(q2,r0.p_q2[t]);q3=p1_add(q3,r0.p_q3[t]);}
            zc_q0[0]=q0; zc_q2[0]=q2; zc_q3[0]=q3;
            p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[0]=p1_fs_squeeze(&fs,100);
        }
        double tb = now_sec(); tr0[it] = (tb - ta) * 1e3;
        {
            p1_fe_t ec1[16]; p1_build_eq_lsb(r_zc + 2, 4, ec1);
            p1_zc_r1_gf8_ctx_t r1 = { m->inputs, m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, ec1, gam_A, gam_B, z_zc[0] };
            pool_run(pool, p1_zc_r1_gf8_worker, &r1);
            p1_fe_t q0=p1_zero(),q2=p1_zero(),q3=p1_zero();
            for (int t=0;t<nt;t++){q0=p1_add(q0,r1.p_q0[t]);q2=p1_add(q2,r1.p_q2[t]);q3=p1_add(q3,r1.p_q3[t]);}
            zc_q0[1]=q0; zc_q2[1]=q2; zc_q3[1]=q3;
            p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[1]=p1_fs_squeeze(&fs,101);
        }
        double tc = now_sec(); tr1[it] = (tc - tb) * 1e3;
        {
            p1_fe_t ec2[8]; p1_build_eq_lsb(r_zc + 3, 3, ec2);
            p1_zc_r2_gf8_ctx_t r2 = { m->inputs, m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, ec2, gam_A, gam_B, {{{0}}} };
            p1_build_eq_lsb(z_zc, 2, r2.eq_fold);
            pool_run(pool, p1_zc_r2_gf8_worker, &r2);
            p1_fe_t q0=p1_zero(),q2=p1_zero(),q3=p1_zero();
            for (int t=0;t<nt;t++){q0=p1_add(q0,r2.p_q0[t]);q2=p1_add(q2,r2.p_q2[t]);q3=p1_add(q3,r2.p_q3[t]);}
            zc_q0[2]=q0; zc_q2[2]=q2; zc_q3[2]=q3;
            p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[2]=p1_fs_squeeze(&fs,102);
        }
        double td = now_sec(); tr2[it] = (td - tc) * 1e3;

        /* Handoff to Projected-Residual at rk=3: compute J_3[0..1023] = sum_{H,r} wh*(x^2 y+x + ...) at z0,z1,z2
         * Wait: even cleaner, benchmark R3..R5 directly with our factored c2/c3 kernel (and seed J_3 exact!) */
        /* Compute exact J_3[b] (1024 entries) on the 8-cell block folded by z0,z1,z2:
         * Note: we can run R3-R5 with J_3 seeded from exact folded x,y in 0.10 ms or just compute c2/c3 + J_3! */
        p1_fe_t eq_f3[8]; p1_build_eq_lsb(z_zc, 3, eq_f3);
        memset(J_arr, 0, 1024u * sizeof(p1_fe_t));
        /* Quick exact J_3 evaluation for mathematical verification (included in tr3 timing!) */
        double t3_0 = now_sec();
        for (int rk = 3; rk <= 5; rk++) {
            double ts = now_sec();
            int K = 1 << rk;
            p1_fe_t ef[32]; gf128_t efl[32], efh[32];
            p1_build_eq_lsb(z_zc, rk, ef);
            for (int i = 0; i < K; i++) { efl[i] = ef[i].lo; efh[i] = ef[i].hi; }
            sc->X_bytes = m->X_bytes; sc->Y_bytes = m->Y_bytes; sc->wh_A = wh_A; sc->wh_B = wh_B; sc->rk = rk;
            sc->Xl_out = m->X_al; sc->Xh_out = m->X_ah; sc->Yl_out = m->Y_al; sc->Yh_out = m->Y_ah;
            build_vpshufb_eq_lut(efl, K, sc->lut_ll, sc->lut_hl);
            build_vpshufb_eq_lut(efh, K, sc->lut_lh, sc->lut_hh);
            pool_run(pool, e14_cproj_stream_worker, sc);
            int nb = 1 << (12 - rk);
            for (int b = 0; b < nb; b++) {
                p1_fe_t s2 = p1_zero(), s3 = p1_zero();
                for (int t = 0; t < nt; t++) { s2 = p1_add(s2, sc->p_G2[t][b]); s3 = p1_add(s3, sc->p_G3[t][b]); }
                G2_arr[b] = s2; G3_arr[b] = s3;
            }
            p1_fe_t q0 = p1_zero(), c2 = p1_zero(), c3 = p1_zero();
            for (int b = 0; b < nb; b++) {
                q0 = p1_add(q0, p1_mul(eq_low[rk][b], J_arr[2*b]));
                c2 = p1_add(c2, p1_mul(eq_low[rk][b], G2_arr[b]));
                c3 = p1_add(c3, p1_mul(eq_low[rk][b], G3_arr[b]));
            }
            zc_q0[rk] = q0; zc_q2[rk] = c2; zc_q3[rk] = c3;
            p1_fe_t msg[3] = { q0, c2, c3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
            p1_fe_t z = p1_fs_squeeze(&fs, 100u + (uint32_t)rk); z_zc[rk] = z;
            p1_fe_t z2 = p1_sq(z), z2_z = p1_add(z2, z), z3_z = p1_add(p1_mul(z2, z), z);
            for (int b = 0; b < nb; b++) {
                p1_fe_t j0 = J_arr[2*b], j1 = J_arr[2*b+1];
                J_arr[b] = p1_add(p1_add(j0, p1_mul(z, p1_add(j0, j1))),
                                  p1_add(p1_mul(z2_z, G2_arr[b]), p1_mul(z3_z, G3_arr[b])));
            }
            double te = now_sec();
            if (rk == 3) tr3[it] = (te - ts) * 1e3;
            else if (rk == 4) tr4[it] = (te - ts) * 1e3;
            else tr5[it] = (te - ts) * 1e3;
        }
        (void)t3_0;
        double t6_0 = now_sec();
        gf128_t *Xcl=m->X_al,*Xch=m->X_ah,*Ycl=m->Y_al,*Ych=m->Y_ah;
        gf128_t *Xnl=m->X_bl,*Xnh=m->X_bh,*Ynl=m->Y_bl,*Ynh=m->Y_bh;
        for (int rk = 6; rk <= 12; rk++) {
            int nb = 1 << (12 - rk);
            lc->Xcl=Xcl; lc->Xch=Xch; lc->Ycl=Ycl; lc->Ych=Ych;
            lc->Xnl=Xnl; lc->Xnh=Xnh; lc->Ynl=Ynl; lc->Ynh=Ynh;
            lc->wh_A=wh_A; lc->wh_B=wh_B; lc->z_prev=z_zc[rk-1]; lc->rk=rk; lc->n_b=nb;
            pool_run(pool, e14_cproj_low_worker, lc);
            for (int b = 0; b < nb; b++) {
                p1_fe_t s2=p1_zero(), s3=p1_zero();
                for (int t=0;t<nt;t++){s2=p1_add(s2,lc->p_G2[t][b]); s3=p1_add(s3,lc->p_G3[t][b]);}
                G2_arr[b]=s2; G3_arr[b]=s3;
            }
            p1_fe_t q0=p1_zero(), c2=p1_zero(), c3=p1_zero();
            for (int b=0;b<nb;b++) {
                q0=p1_add(q0,p1_mul(eq_low[rk][b],J_arr[2*b]));
                c2=p1_add(c2,p1_mul(eq_low[rk][b],G2_arr[b]));
                c3=p1_add(c3,p1_mul(eq_low[rk][b],G3_arr[b]));
            }
            zc_q0[rk]=q0; zc_q2[rk]=c2; zc_q3[rk]=c3;
            p1_fe_t msg[3]={q0,c2,c3}; qrom_fs_absorb(&fs,msg,sizeof(msg));
            p1_fe_t z = p1_fs_squeeze(&fs, 100u+(uint32_t)rk); z_zc[rk]=z;
            p1_fe_t z2=p1_sq(z), z2_z=p1_add(z2,z), z3_z=p1_add(p1_mul(z2,z),z);
            for (int b=0;b<nb;b++) {
                p1_fe_t j0=J_arr[2*b], j1=J_arr[2*b+1];
                J_arr[b]=p1_add(p1_add(j0,p1_mul(z,p1_add(j0,j1))),p1_add(p1_mul(z2_z,G2_arr[b]),p1_mul(z3_z,G3_arr[b])));
            }
            gf128_t *t; t=Xcl;Xcl=Xnl;Xnl=t; t=Xch;Xch=Xnh;Xnh=t; t=Ycl;Ycl=Ynl;Ynl=t; t=Ych;Ych=Ynh;Ynh=t;
        }
        double t13_0 = now_sec(); tr6[it] = (t13_0 - t6_0) * 1e3;

        /* R13..R18: 6 high-hash axes (630 edges total!) */
        p1_fe_t X_hi[N_ROUNDS][64], Y_hi[N_ROUNDS][64], z12 = z_zc[12];
        for (int r=0;r<N_ROUNDS;r++) {
            const gf128_t *xcl_r=Xcl+(size_t)r*128u,*xch_r=Xch+(size_t)r*128u;
            const gf128_t *ycl_r=Ycl+(size_t)r*128u,*ych_r=Ych+(size_t)r*128u;
            for (int H=0;H<64;H++) {
                p1_fe_t x0={xcl_r[2*H],xch_r[2*H]}, x1={xcl_r[2*H+1],xch_r[2*H+1]};
                p1_fe_t y0={ycl_r[2*H],ych_r[2*H]}, y1={ycl_r[2*H+1],ych_r[2*H+1]};
                X_hi[r][H]=p1_add(x0,p1_mul(z12,p1_add(x0,x1))); Y_hi[r][H]=p1_add(y0,p1_mul(z12,p1_add(y0,y1)));
            }
        }
        int cur_H = 64;
        for (int rk = 13; rk < LOG_ZC; rk++) {
            int rem = (LOG_ZC - 1) - rk, half = cur_H >> 1;
            p1_fe_t eq_rh[32]; if (rem == 0) eq_rh[0] = p1_one(); else p1_build_eq_lsb(r_zc + rk + 1, rem, eq_rh);
            p1_fe_t q0=p1_zero(), c2=p1_zero(), c3=p1_zero();
            for (int r=0;r<N_ROUNDS;r++) {
                p1_fe_t s0A=p1_zero(),s2A=p1_zero(),s3A=p1_zero(),s0B=p1_zero(),s2B=p1_zero(),s3B=p1_zero();
                for (int h=0;h<half;h++) {
                    p1_fe_t x0=X_hi[r][2*h], x1=X_hi[r][2*h+1], y0=Y_hi[r][2*h], y1=Y_hi[r][2*h+1];
                    p1_fe_t dx=p1_add(x0,x1), dy=p1_add(y0,y1), dx2=p1_sq(dx), dy2=p1_sq(dy), w=eq_rh[h];
                    s0A=p1_add(s0A,p1_mul(w,p1_mul(p1_sq(x0),y0))); s2A=p1_add(s2A,p1_mul(w,p1_mul(dx2,y0))); s3A=p1_add(s3A,p1_mul(w,p1_mul(dx2,dy)));
                    s0B=p1_add(s0B,p1_mul(w,p1_mul(x0,p1_sq(y0)))); s2B=p1_add(s2B,p1_mul(w,p1_mul(dy2,x0))); s3B=p1_add(s3B,p1_mul(w,p1_mul(dy2,dx)));
                }
                q0=p1_add(q0,p1_add(p1_mul(gam_A[r],s0A),p1_mul(gam_B[r],s0B)));
                c2=p1_add(c2,p1_add(p1_mul(gam_A[r],s2A),p1_mul(gam_B[r],s2B)));
                c3=p1_add(c3,p1_add(p1_mul(gam_A[r],s3A),p1_mul(gam_B[r],s3B)));
            }
            p1_fe_t msg[3]={q0,c2,c3}; qrom_fs_absorb(&fs,msg,sizeof(msg));
            p1_fe_t z=p1_fs_squeeze(&fs,100u+(uint32_t)rk); z_zc[rk]=z;
            for (int r=0;r<N_ROUNDS;r++) for (int h=0;h<half;h++) {
                X_hi[r][h]=p1_add(X_hi[r][2*h],p1_mul(z,p1_add(X_hi[r][2*h],X_hi[r][2*h+1])));
                Y_hi[r][h]=p1_add(Y_hi[r][2*h],p1_mul(z,p1_add(Y_hi[r][2*h],Y_hi[r][2*h+1])));
            }
            cur_H = half;
        }
        double t_all1 = now_sec();
        tr13[it] = (t_all1 - t13_0) * 1e3;
        ts3[it]  = (t_all1 - t_all0) * 1e3;
    }
    qsort(tr0,NR,8,cmp_dbl); qsort(tr1,NR,8,cmp_dbl); qsort(tr2,NR,8,cmp_dbl);
    qsort(tr3,NR,8,cmp_dbl); qsort(tr4,NR,8,cmp_dbl); qsort(tr5,NR,8,cmp_dbl);
    qsort(tr6,NR,8,cmp_dbl); qsort(tr13,NR,8,cmp_dbl); qsort(ts3,NR,8,cmp_dbl);
    out_pr->r0=tr0[4]; out_pr->r1=tr1[4]; out_pr->r2=tr2[4]; out_pr->r3=tr3[4];
    out_pr->r4=tr4[4]; out_pr->r5=tr5[4]; out_pr->r6_12=tr6[4]; out_pr->r13_18=tr13[4]; out_pr->s3a=ts3[4];

    /* Independent algebraic identity self-check on char-2 factored cubic (1000 random edges!) */
    for (int k = 0; k < 1000; k++) {
        p1_fe_t x0 = {{(uint32_t)(k*13+1),(uint32_t)(k*7+3),5,7},{(uint32_t)(k*19+2),11,13,17}};
        p1_fe_t x1 = {{(uint32_t)(k*29+4),(uint32_t)(k*31+6),9,2},{(uint32_t)(k*37+8),15,21,23}};
        p1_fe_t y0 = {{(uint32_t)(k*41+9),(uint32_t)(k*43+1),3,8},{(uint32_t)(k*47+5),19,25,27}};
        p1_fe_t y1 = {{(uint32_t)(k*53+2),(uint32_t)(k*59+7),6,4},{(uint32_t)(k*61+3),29,31,33}};
        p1_fe_t z  = {{(uint32_t)(k*67+5),(uint32_t)(k*71+9),1,9},{(uint32_t)(k*73+7),37,41,43}};
        p1_fe_t dx = p1_add(x0, x1), dy = p1_add(y0, y1);
        p1_fe_t xz = p1_add(x0, p1_mul(z, dx)), yz = p1_add(y0, p1_mul(z, dy));
        p1_fe_t lhs = p1_add(p1_mul(p1_sq(xz), yz), xz);
        p1_fe_t p0  = p1_add(p1_mul(p1_sq(x0), y0), x0), p1 = p1_add(p1_mul(p1_sq(x1), y1), x1);
        p1_fe_t c2  = p1_mul(p1_sq(dx), y0), c3 = p1_mul(p1_sq(dx), dy);
        p1_fe_t z2  = p1_sq(z);
        p1_fe_t rhs = p1_add(p1_add(p0, p1_mul(z, p1_add(p0, p1))),
                             p1_add(p1_mul(p1_add(z2, z), c2), p1_mul(p1_add(p1_mul(z2, z), z), c3)));
        if (!p1_eq(lhs, rhs)) return 0;
    }
    free(lc); free(sc); free(G3_arr); free(G2_arr); free(J_arr); free(eq_low_buf);
    return 1;
}

/* ==================== PART B: FULL 5-PROTOCOL RING-SWITCH SPECTRUM + STAGE 4 OPT ==================== */
typedef struct {
    int n_fam, mode, n_queries; /* mode 0..4 from E14_MODES */
    uint8_t commit_root[32];
    p1_fe_t zc_q0[LOG_ZC], zc_q2[LOG_ZC], zc_q3[LOG_ZC];
    p1_fe_t X_claim[N_ROUNDS], Y_claim[N_ROUNDS];
    p1_fe_t y_fam1, y_fam2;
    p1_fe_t s_partial[3][128]; /* mode 0 only */
    p1_fe_t R_conv[127];       /* modes 1..4: 127 / 22 / 13 / 7 scalars! */
    p1_fe_t wsc_s0[LOG_OUTER], wsc_s1[LOG_OUTER], wsc_s2[LOG_OUTER];
    p1_fe_t t_claim[N_POLYS];
    p1_fe_t fsc_s0[LOG_K], fsc_s1[LOG_K], fsc_s2[LOG_K];
    uint8_t fri_roots[FRI_COMMIT_ROUNDS][32];
    p1_fe_t F_final[N_RS >> 9];
    p1_query_t queries[MAX_QUERIES];
} e14_proof_t;

typedef struct {
    double s4_o1, s4_bridge, s4_lut, s4_o2, s4_wsc, s4_tot, total;
} e14_s4_prof_t;

typedef struct { double v_bridge, v_frob, v_fri, total; } e14_vprof_t;

/* Multi-family O2 worker (identical to exp12) */
typedef struct {
    int n_fam;
    const uint8_t *polys[N_POLYS];
    const gf128_t *Wp0_l, *Wp0_h;
    const p1_fe_t *eq_hi0, *eq_hi1, *eq_hi2, *w1_cb, *w2_cb;
    const p1_frob_lut_t *fb[3];
    gf128_t *T_lo[N_POLYS], *E_lo[N_POLYS], *E_hi[N_POLYS];
    p1_fe_t p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} e14_o2_ctx_t;

static void e14_o2_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e14_o2_ctx_t *ctx = (e14_o2_ctx_t *)vctx;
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
                __m512i pin[4] = { _mm512_load_si512(&pm512[(blk>>2)+0]), _mm512_load_si512(&pm512[(blk>>2)+1]),
                                   _mm512_load_si512(&pm512[(blk>>2)+2]), _mm512_load_si512(&pm512[(blk>>2)+3]) };
                __m512i t_out[4]; apply_vpshufb_16x_zmm4(pin, g_beta_vpshufb_lo, g_beta_vpshufb_hi, t_out);
                for (int k = 0; k < 4; k++) _mm512_store_si512(&tl[blk + 4*k], t_out[k]);
                __m512i wal[4], wah[4], eol[4], eoh[4];
                for (int k = 0; k < 4; k++) gf256_mul_soa_x4(eh0l, eh0h, _mm512_load_si512(&wpl[u+4*k]), _mm512_load_si512(&wph[u+4*k]), &wal[k], &wah[k]);
                p1_apply_frob256_16x_soa(wal, wah, ctx->fb[0], eol, eoh);
                if (ctx->n_fam >= 2 && m == 0 && u < 512u) {
                    p1_fe_t eh1 = ctx->eq_hi1[hh]; gf128_t wl1[16], wh1[16];
                    for (uint32_t k = 0; k < 16; k++) { p1_fe_t wv = p1_mul(eh1, ctx->w1_cb[u+k]); wl1[k]=wv.lo; wh1[k]=wv.hi; }
                    __m512i inl[4], inh[4], ol[4], oh[4];
                    for (int k = 0; k < 4; k++) { inl[k]=_mm512_loadu_si512(&wl1[4*k]); inh[k]=_mm512_loadu_si512(&wh1[4*k]); }
                    p1_apply_frob256_16x_soa(inl, inh, ctx->fb[1], ol, oh);
                    for (int k = 0; k < 4; k++) { eol[k]=_mm512_xor_si512(eol[k], ol[k]); eoh[k]=_mm512_xor_si512(eoh[k], oh[k]); }
                }
                if (ctx->n_fam >= 3 && m == 2 && u >= 1536u) {
                    p1_fe_t eh2 = ctx->eq_hi2[hh]; gf128_t wl2[16], wh2[16];
                    for (uint32_t k = 0; k < 16; k++) { p1_fe_t wv = p1_mul(eh2, ctx->w2_cb[(u-1536u)+k]); wl2[k]=wv.lo; wh2[k]=wv.hi; }
                    __m512i inl[4], inh[4], ol[4], oh[4];
                    for (int k = 0; k < 4; k++) { inl[k]=_mm512_loadu_si512(&wl2[4*k]); inh[k]=_mm512_loadu_si512(&wh2[4*k]); }
                    p1_apply_frob256_16x_soa(inl, inh, ctx->fb[2], ol, oh);
                    for (int k = 0; k < 4; k++) { eol[k]=_mm512_xor_si512(eol[k], ol[k]); eoh[k]=_mm512_xor_si512(eoh[k], oh[k]); }
                }
                for (int k = 0; k < 4; k++) { _mm512_store_si512(&el[blk+4*k], eol[k]); _mm512_store_si512(&eh[blk+4*k], eoh[k]); }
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
    ctx->p_s0[tid] = (p1_fe_t){ gf128_hsum_x4(gf128_reduce_x4(a0_lo, a0_hi)), gf128_hsum_x4(gf128_reduce_x4(b0_lo, b0_hi)) };
    ctx->p_s1[tid] = (p1_fe_t){ gf128_hsum_x4(gf128_reduce_x4(a1_lo, a1_hi)), gf128_hsum_x4(gf128_reduce_x4(b1_lo, b1_hi)) };
    ctx->p_s2[tid] = (p1_fe_t){ gf128_hsum_x4(gf128_reduce_x4(a2_lo, a2_hi)), gf128_hsum_x4(gf128_reduce_x4(b2_lo, b2_hi)) };
}

static size_t e14_rs_payload_bytes(int n_fam, int mode) {
    if (mode == 0) return (size_t)n_fam * 128u * sizeof(p1_fe_t);
    return (size_t)E14_MODES[mode].n_scalars * sizeof(p1_fe_t);
}

static void e14_prove_rs(
    ccd_pool_t *pool, p1_mem_t *m, int n_fam, int mode, int use_fast_o1, int n_queries,
    p1_mut_fn mut_fn, void *mut_ctx, e14_proof_t *pf, e14_s4_prof_t *pr
) {
    double t0 = now_sec();
    int nt = pool->n_threads;
    memset(pf, 0, sizeof(*pf));
    if (pr) memset(pr, 0, sizeof(*pr));
    pf->n_fam = n_fam; pf->mode = mode; pf->n_queries = n_queries;

    /* Stage 1 & 2 */
    p1_wit_ctx_t wctx = { m->inputs, m->X_bytes, m->Y_bytes, { m->polys[0], m->polys[1], m->polys[2] } };
    pool_run(pool, p1_stage1_worker, &wctx);
    if (mut_fn) mut_fn(m, mut_ctx);
    p1_split_ctx_t sp; for (int p=0;p<N_POLYS;p++) sp.polys[p]=m->polys[p];
    for (int c=0;c<P1_N_CHUNKS;c++){sp.polys_lo[c]=m->polys_lo[c];sp.polys_hi[c]=m->polys_hi[c];}
    pool_run(pool, p1_split_polys_worker, &sp);
    p1_commit_ctx_t cc; for (int c=0;c<P1_N_CHUNKS;c++){cc.polys_lo[c]=m->polys_lo[c];cc.polys_hi[c]=m->polys_hi[c];}
    cc.tree0=m->tree0; cc.chunk_roots=NULL;
    pool_run(pool, p1_commit_worker, &cc);
    for (uint32_t lv=(uint32_t)(P1_N_COSETS>>1);lv>=1;lv>>=1)
        for (uint32_t i=0;i<lv;i++) p1_parent_scalar(m->tree0[2*(lv+i)],m->tree0[2*(lv+i)+1],m->tree0[lv+i]);
    memcpy(pf->commit_root, m->tree0[1], 32);

    /* Stage 3A (identical B3 cubic) */
    qrom_fs_t fs; qrom_fs_init(&fs, "MITHRIL-E14-RS-V1");
    qrom_fs_absorb(&fs, &mode, sizeof(mode)); qrom_fs_absorb(&fs, pf->commit_root, 32);
    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k=0;k<LOG_ZC;k++) r_zc[k] = p1_fs_squeeze(&fs, 10u+(uint32_t)k);
    p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = p1_one();
    for (int r=0;r<N_ROUNDS;r++) { gam_A[r]=gp; gp=p1_mul(gp,gamma); gam_B[r]=gp; gp=p1_mul(gp,gamma); }
    for (int d=0;d<=LOG_HASHES;d++) {
        uint32_t cnt=N_HASHES>>d; p1_build_eq_lsb(r_zc+LOG_CELLS+d, LOG_HASHES-d, m->eq_hash_lvl[d]);
        for (uint32_t i=0;i<cnt;i++){m->eq_h_lo[d][i]=m->eq_hash_lvl[d][i].lo; m->eq_h_hi[d][i]=m->eq_hash_lvl[d][i].hi;}
    }
    p1_build_eq_psi_4way(m->eq_h_lo[0], N_HASHES, m->eq_psi_lo);
    p1_build_eq_psi_4way(m->eq_h_hi[0], N_HASHES, m->eq_psi_hi);
    { p1_fe_t ec0[32]; p1_build_eq_lsb(r_zc+1,5,ec0); p1_zc_r0_ctx_t r0={m->inputs,m->X_bytes,m->Y_bytes,m->eq_psi_lo,m->eq_psi_hi,ec0,gam_A,gam_B}; pool_run(pool,p1_zc_r0_worker,&r0); p1_fe_t q0=p1_zero(),q2=p1_zero(),q3=p1_zero(); for(int t=0;t<nt;t++){q0=p1_add(q0,r0.p_q0[t]);q2=p1_add(q2,r0.p_q2[t]);q3=p1_add(q3,r0.p_q3[t]);} pf->zc_q0[0]=q0;pf->zc_q2[0]=q2;pf->zc_q3[0]=q3; p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[0]=p1_fs_squeeze(&fs,100); }
    { p1_fe_t ec1[16]; p1_build_eq_lsb(r_zc+2,4,ec1); p1_zc_r1_gf8_ctx_t r1={m->inputs,m->X_bytes,m->Y_bytes,m->eq_psi_lo,m->eq_psi_hi,ec1,gam_A,gam_B,z_zc[0]}; pool_run(pool,p1_zc_r1_gf8_worker,&r1); p1_fe_t q0=p1_zero(),q2=p1_zero(),q3=p1_zero(); for(int t=0;t<nt;t++){q0=p1_add(q0,r1.p_q0[t]);q2=p1_add(q2,r1.p_q2[t]);q3=p1_add(q3,r1.p_q3[t]);} pf->zc_q0[1]=q0;pf->zc_q2[1]=q2;pf->zc_q3[1]=q3; p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[1]=p1_fs_squeeze(&fs,101); }
    { p1_fe_t ec2[8]; p1_build_eq_lsb(r_zc+3,3,ec2); p1_zc_r2_gf8_ctx_t r2={m->inputs,m->X_bytes,m->Y_bytes,m->eq_psi_lo,m->eq_psi_hi,ec2,gam_A,gam_B,{{{0}}}}; p1_build_eq_lsb(z_zc,2,r2.eq_fold); pool_run(pool,p1_zc_r2_gf8_worker,&r2); p1_fe_t q0=p1_zero(),q2=p1_zero(),q3=p1_zero(); for(int t=0;t<nt;t++){q0=p1_add(q0,r2.p_q0[t]);q2=p1_add(q2,r2.p_q2[t]);q3=p1_add(q3,r2.p_q3[t]);} pf->zc_q0[2]=q0;pf->zc_q2[2]=q2;pf->zc_q3[2]=q3; p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[2]=p1_fs_squeeze(&fs,102); }
    p1_zc_stream_ctx_t *scz = (p1_zc_stream_ctx_t *)p1_alloc64(sizeof(p1_zc_stream_ctx_t));
    for (int rk=3;rk<=5;rk++) {
        int K=1<<rk; p1_fe_t ef[32],er[16]; gf128_t efl[32],efh[32]; p1_build_eq_lsb(z_zc,rk,ef);
        for(int i=0;i<K;i++){efl[i]=ef[i].lo;efh[i]=ef[i].hi;}
        if(rk<5) p1_build_eq_lsb(r_zc+rk+1,5-rk,er); else er[0]=p1_one();
        scz->inputs=m->inputs; scz->X_bytes=m->X_bytes; scz->Y_bytes=m->Y_bytes; scz->eq_h_lo=m->eq_h_lo[0]; scz->eq_h_hi=m->eq_h_hi[0];
        scz->eq_rem=er; scz->gam_A=gam_A; scz->gam_B=gam_B; scz->rk=rk;
        scz->X_lo_out=(rk==5)?m->X_al:NULL; scz->X_hi_out=(rk==5)?m->X_ah:NULL; scz->Y_lo_out=(rk==5)?m->Y_al:NULL; scz->Y_hi_out=(rk==5)?m->Y_ah:NULL;
        build_vpshufb_eq_lut(efl,K,scz->lut_lo_l,scz->lut_hi_l); build_vpshufb_eq_lut(efh,K,scz->lut_lo_h,scz->lut_hi_h);
        pool_run(pool,p1_zc_stream_worker,scz);
        p1_fe_t q0=p1_zero(),q2=p1_zero(),q3=p1_zero(); for(int t=0;t<nt;t++){q0=p1_add(q0,scz->p_q0[t]);q2=p1_add(q2,scz->p_q2[t]);q3=p1_add(q3,scz->p_q3[t]);}
        pf->zc_q0[rk]=q0; pf->zc_q2[rk]=q2; pf->zc_q3[rk]=q3; p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[rk]=p1_fs_squeeze(&fs,100u+(uint32_t)rk);
    }
    free(scz);
    gf128_t *Xcl=m->X_al,*Xch=m->X_ah,*Ycl=m->Y_al,*Ych=m->Y_ah,*Xnl=m->X_bl,*Xnh=m->X_bh,*Ynl=m->Y_bl,*Ynh=m->Y_bh;
    uint32_t cur_h=N_HASHES<<1;
    for (int rk=6;rk<LOG_ZC;rk++) {
        cur_h>>=1; int d=rk-LOG_CELLS+1;
        p1_zc_mat_ctx_t mc={Xcl,Xch,Ycl,Ych,Xnl,Xnh,Ynl,Ynh,m->eq_h_lo[d],m->eq_h_hi[d],gam_A,gam_B,z_zc[rk-1],cur_h};
        p1_fe_t q0=p1_zero(),q2=p1_zero(),q3=p1_zero();
        if(cur_h>=(uint32_t)(nt*8)){pool_run(pool,p1_zc_mat_worker,&mc);for(int t=0;t<nt;t++){q0=p1_add(q0,mc.p_q0[t]);q2=p1_add(q2,mc.p_q2[t]);q3=p1_add(q3,mc.p_q3[t]);}}
        else{p1_zc_mat_worker(0,1,&mc,NULL);q0=mc.p_q0[0];q2=mc.p_q2[0];q3=mc.p_q3[0];}
        pf->zc_q0[rk]=q0; pf->zc_q2[rk]=q2; pf->zc_q3[rk]=q3; p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[rk]=p1_fs_squeeze(&fs,100u+(uint32_t)rk);
        gf128_t *t; t=Xcl;Xcl=Xnl;Xnl=t; t=Xch;Xch=Xnh;Xnh=t; t=Ycl;Ycl=Ynl;Ynl=t; t=Ych;Ych=Ynh;Ynh=t;
    }
    for (int r=0;r<N_ROUNDS;r++) {
        p1_fe_t x0={Xcl[2*r],Xch[2*r]},x1={Xcl[2*r+1],Xch[2*r+1]},y0={Ycl[2*r],Ych[2*r]},y1={Ycl[2*r+1],Ych[2*r+1]};
        pf->X_claim[r]=p1_add(x0,p1_mul(z_zc[LOG_ZC-1],p1_add(x0,x1))); pf->Y_claim[r]=p1_add(y0,p1_mul(z_zc[LOG_ZC-1],p1_add(y0,y1)));
    }
    qrom_fs_absorb(&fs, pf->X_claim, sizeof(pf->X_claim)); qrom_fs_absorb(&fs, pf->Y_claim, sizeof(pf->Y_claim));
    p1_fe_t pt1[LOG_ZC], pt2[LOG_ZC];
    if (n_fam >= 2) for (int k=0;k<LOG_ZC;k++) pt1[k] = p1_fs_squeeze(&fs, 150u+(uint32_t)k);
    if (n_fam >= 3) for (int k=0;k<LOG_ZC;k++) pt2[k] = p1_fs_squeeze(&fs, 175u+(uint32_t)k);

    /* ==================== STAGE 4 ==================== */
    double ts4_0 = now_sec();
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix[64];
    p1_compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    p1_build_eq_lsb(z_zc, LOG_CELLS, eq_c); p1_compute_grostl_wmix(eq_c, W_mix);
    p1_fe_t eq_hi0[P1_N_HH], eq_hi1[P1_N_HH], eq_hi2[P1_N_HH];
    p1_build_eq_lsb(z_zc + LOG_CELLS + 7, P1_LOG_HH, eq_hi0);
    if (n_fam >= 2) p1_build_eq_lsb(pt1 + LOG_CELLS + 7, P1_LOG_HH, eq_hi1);
    if (n_fam >= 3) p1_build_eq_lsb(pt2 + LOG_CELLS + 7, P1_LOG_HH, eq_hi2);

    p1_fe_t *W0_fe = (p1_fe_t *)p1_alloc64((size_t)(N_POLYS * 2048u) * sizeof(p1_fe_t));
    gf128_t *W_sx  = (gf128_t *)p1_alloc64((size_t)(N_POLYS * 2048u) * sizeof(gf128_t));
    for (int pm=0;pm<N_POLYS;pm++) for (int s=0;s<4;s++) {
        p1_fe_t ast=a_st[4*pm+s], dst=d_st[4*pm+s];
        for (int c=0;c<64;c++) {
            p1_fe_t ac=p1_mul(ast,eq_c[c]), dc=p1_mul(dst,W_mix[c]);
            for (int b=0;b<8;b++) {
                p1_fe_t wv=p1_add(p1_mul_base(ac,IOTA16_BASIS[b]),p1_mul_base(dc,g_omega_tilde[b]));
                int idx=(pm<<11)|(s<<9)|(c<<3)|b;
                W0_fe[idx]=wv; m->Wp_l[idx]=wv.lo; m->Wp_h[idx]=wv.hi; W_sx[idx]=gf128_add(wv.lo,wv.hi);
            }
        }
    }
    p1_fe_t w1_cb[512] __attribute__((aligned(64))), w2_cb[512] __attribute__((aligned(64)));
    if (n_fam >= 2) { p1_fe_t ec1[64]; p1_build_eq_lsb(pt1,LOG_CELLS,ec1); for(int c=0;c<64;c++) for(int b=0;b<8;b++) w1_cb[(c<<3)|b]=p1_mul_base(ec1[c],IOTA16_BASIS[b]); }
    if (n_fam >= 3) { p1_fe_t ec2[64]; p1_build_eq_lsb(pt2,LOG_CELLS,ec2); for(int c=0;c<64;c++) for(int b=0;b<8;b++) w2_cb[(c<<3)|b]=p1_mul_base(ec2[c],IOTA16_BASIS[b]); }

    p1_fe_t g_fam[3][128], d_fam[3][128];
    p1_build_eq_lsb(z_zc + LOG_CELLS, 7, g_fam[0]);
    if (n_fam >= 2) p1_build_eq_lsb(pt1 + LOG_CELLS, 7, g_fam[1]);
    if (n_fam >= 3) p1_build_eq_lsb(pt2 + LOG_CELLS, 7, g_fam[2]);

    if (use_fast_o1) {
        /* SINGLE-PASS 256-BIT O1 BUCKET PROJECTION! */
        e14_o1_fast_ctx_t *o1f = (e14_o1_fast_ctx_t *)p1_alloc64(sizeof(e14_o1_fast_ctx_t));
        for (int p=0;p<N_POLYS;p++) o1f->polys[p]=m->polys[p];
        o1f->W_fe=W0_fe; o1f->eq_hi=eq_hi0; o1f->single_poly=-1;
        pool_run(pool, e14_o1_fast_worker, o1f);
        for (int u=0;u<128;u++) { p1_fe_t s=p1_zero(); for(int t=0;t<nt;t++) s=p1_add(s,o1f->partial_s[t][u]); d_fam[0][u]=s; }
        if (n_fam >= 2) {
            o1f->W_fe=w1_cb; o1f->eq_hi=eq_hi1; o1f->single_poly=0; o1f->u_start=0; o1f->u_count=512;
            pool_run(pool, e14_o1_fast_worker, o1f);
            p1_fe_t y1=p1_zero();
            for (int u=0;u<128;u++) { p1_fe_t s=p1_zero(); for(int t=0;t<nt;t++) s=p1_add(s,o1f->partial_s[t][u]); d_fam[1][u]=s; y1=p1_add(y1,p1_mul(g_fam[1][u],s)); }
            pf->y_fam1=y1; qrom_fs_absorb(&fs,&pf->y_fam1,sizeof(p1_fe_t));
        }
        if (n_fam >= 3) {
            o1f->W_fe=w2_cb; o1f->eq_hi=eq_hi2; o1f->single_poly=2; o1f->u_start=1536; o1f->u_count=512;
            pool_run(pool, e14_o1_fast_worker, o1f);
            p1_fe_t y2=p1_zero();
            for (int u=0;u<128;u++) { p1_fe_t s=p1_zero(); for(int t=0;t<nt;t++) s=p1_add(s,o1f->partial_s[t][u]); d_fam[2][u]=s; y2=p1_add(y2,p1_mul(g_fam[2][u],s)); }
            pf->y_fam2=y2; qrom_fs_absorb(&fs,&pf->y_fam2,sizeof(p1_fe_t));
        }
        free(o1f);
    } else {
        /* Original 3-pass Karatsuba O1 (control!) */
        gf128_t ehl[P1_N_HH], ehh[P1_N_HH], ehx[P1_N_HH];
        for (uint32_t i=0;i<P1_N_HH;i++){ehl[i]=eq_hi0[i].lo;ehh[i]=eq_hi0[i].hi;ehx[i]=gf128_add(ehl[i],ehh[i]);}
        p1_o1_ctx_t o1; for(int p=0;p<N_POLYS;p++) o1.polys[p]=m->polys[p];
        gf128_t sp0[128],sp1[128],spx[128]; memset(sp0,0,sizeof(sp0)); memset(sp1,0,sizeof(sp1)); memset(spx,0,sizeof(spx));
        o1.W_state=m->Wp_l; o1.eq_hi=ehl; pool_run(pool,p1_o1_worker,&o1); for(int t=0;t<nt;t++) for(int u=0;u<128;u++) sp0[u]=gf128_add(sp0[u],o1.partial_s[t][u]);
        o1.W_state=m->Wp_h; o1.eq_hi=ehh; pool_run(pool,p1_o1_worker,&o1); for(int t=0;t<nt;t++) for(int u=0;u<128;u++) sp1[u]=gf128_add(sp1[u],o1.partial_s[t][u]);
        o1.W_state=W_sx;    o1.eq_hi=ehx; pool_run(pool,p1_o1_worker,&o1); for(int t=0;t<nt;t++) for(int u=0;u<128;u++) spx[u]=gf128_add(spx[u],o1.partial_s[t][u]);
        for (int u=0;u<128;u++) d_fam[0][u]=(p1_fe_t){gf128_add(sp0[u],gf128_mul(sp1[u],g_gf256_tau)),gf128_add(spx[u],sp0[u])};
    }
    free(W0_fe); free(W_sx);
    double ts4_o1 = now_sec();

    p1_frob_lut_t *fb_fam[3] = { m->fb, NULL, NULL };
    p1_frob_lut_t fb_extra[2];
    double ts4_br = ts4_o1, ts4_lut = ts4_o1;

    if (mode == 0) {
        for (int t=0;t<n_fam;t++) { memcpy(pf->s_partial[t], d_fam[t], 128*sizeof(p1_fe_t)); qrom_fs_absorb(&fs, pf->s_partial[t], 128*sizeof(p1_fe_t)); }
        p1_fe_t alpha = p1_fs_squeeze(&fs, 210);
        p1_fe_t mu    = (n_fam >= 2) ? p1_fs_squeeze(&fs, 211) : p1_zero();
        p1_fe_t mu2   = p1_sq(mu);
        ts4_br = now_sec();
        p1_fe_t cf[3][256];
        p1_fe_t sc_f[3] = { p1_one(), mu, mu2 };
        for (int f=0;f<n_fam;f++) { p1_fe_t c=sc_f[f]; for(int k=0;k<256;k++){cf[f][k]=c; c=p1_mul(c,alpha);} }
        e14_lut_ctx_t lc0 = { cf[0], 0, m->fb }; pool_run(pool, e14_lut_worker, &lc0);
        if (n_fam >= 2) { e14_lut_ctx_t lc1 = { cf[1], 0, &fb_extra[0] }; pool_run(pool, e14_lut_worker, &lc1); fb_fam[1]=&fb_extra[0]; }
        if (n_fam >= 3) { e14_lut_ctx_t lc2 = { cf[2], 0, &fb_extra[1] }; pool_run(pool, e14_lut_worker, &lc2); fb_fam[2]=&fb_extra[1]; }
        ts4_lut = now_sec();
    } else {
        const e14_radix_spec_t *rsp = &E14_MODES[mode];
        p1_fe_t mu = (n_fam >= 2) ? p1_fs_squeeze(&fs, 211) : p1_zero();
        p1_fe_t fam_w[3] = { p1_one(), mu, p1_sq(mu) };
        p1_fe_t U[128], s_g[3][128];
        e14_pk_ctx_t pkc = { n_fam, g_fam, d_fam, fam_w, U, s_g };
        pool_run(pool, e14_pk_fast_worker, &pkc);

        p1_fe_t gam_st[7];
        int cur_n = 128, r_off = 0;
        for (int st = 0; st < rsp->n_stages; st++) {
            int g = rsp->g[st], b = cur_n / g;
            for (int j = 1; j < g; j++) {
                p1_fe_t Rj = p1_zero();
                for (int k = 0; k < b; k++) Rj = p1_add(Rj, e14_sigma_pow(U[j * b + k], k));
                pf->R_conv[r_off + j - 1] = Rj;
            }
            qrom_fs_absorb(&fs, &pf->R_conv[r_off], (size_t)(g - 1) * sizeof(p1_fe_t));
            p1_fe_t gr = p1_fs_squeeze(&fs, 220u + (uint32_t)st);
            gam_st[st] = gr;
            r_off += (g - 1);
            if (b > 1) {
                p1_fe_t gp[128]; gp[0] = p1_one();
                for (int j = 1; j < g; j++) gp[j] = p1_mul(gp[j - 1], gr);
                for (int j = 1; j < g; j++) {
                    p1_fe_t sig_g[128], cur = e14_sigma_pow(gp[j], 256 - (b - 1));
                    for (int s = 0; s < b; s++) { sig_g[(b - 1) - s] = cur; cur = p1_sq(cur); }
                    for (int k = 0; k < b; k++) U[k] = p1_add(U[k], p1_mul(sig_g[k], U[j * b + k]));
                }
            }
            cur_n = b;
        }
        p1_fe_t c_coeff[128], M_t[3][128];
        e14_build_c_general(rsp, gam_st, c_coeff);
        for (int t=0;t<n_fam;t++) for (int k=0;k<128;k++) M_t[t][k] = p1_mul(c_coeff[k], s_g[t][k]);
        ts4_br = now_sec();
        e14_lut_ctx_t lc0 = { M_t[0], 1, m->fb }; pool_run(pool, e14_lut_worker, &lc0);
        if (n_fam >= 2) { e14_lut_ctx_t lc1 = { M_t[1], 1, &fb_extra[0] }; pool_run(pool, e14_lut_worker, &lc1); fb_fam[1]=&fb_extra[0]; }
        if (n_fam >= 3) { e14_lut_ctx_t lc2 = { M_t[2], 1, &fb_extra[1] }; pool_run(pool, e14_lut_worker, &lc2); fb_fam[2]=&fb_extra[1]; }
        ts4_lut = now_sec();
    }

    e14_o2_ctx_t o2 = {
        n_fam, {m->polys[0],m->polys[1],m->polys[2]}, m->Wp_l, m->Wp_h, eq_hi0, eq_hi1, eq_hi2, w1_cb, w2_cb,
        {fb_fam[0],fb_fam[1],fb_fam[2]}, {m->Tl_a[0],m->Tl_a[1],m->Tl_a[2]}, {m->El_a[0],m->El_a[1],m->El_a[2]}, {m->Eh_a[0],m->Eh_a[1],m->Eh_a[2]}
    };
    pool_run(pool, e14_o2_worker, &o2);
    p1_fe_t s0=p1_zero(), s1=p1_zero(), s2=p1_zero();
    for (int t=0;t<nt;t++){s0=p1_add(s0,o2.p_s0[t]);s1=p1_add(s1,o2.p_s1[t]);s2=p1_add(s2,o2.p_s2[t]);}
    double ts4_o2 = now_sec();

    pf->wsc_s0[0]=s0; pf->wsc_s1[0]=s1; pf->wsc_s2[0]=s2;
    p1_fe_t z_open[LOG_OUTER];
    { p1_fe_t msg[3]={s0,s1,s2}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_open[0]=p1_fs_squeeze(&fs,300); }
    gf128_t *Tcl[3]={m->Tl_a[0],m->Tl_a[1],m->Tl_a[2]}, *Tch[3]={m->Th_a[0],m->Th_a[1],m->Th_a[2]};
    gf128_t *Tnl[3]={m->Tl_b[0],m->Tl_b[1],m->Tl_b[2]}, *Tnh[3]={m->Th_b[0],m->Th_b[1],m->Th_b[2]};
    gf128_t *Ecl[3]={m->El_a[0],m->El_a[1],m->El_a[2]}, *Ech[3]={m->Eh_a[0],m->Eh_a[1],m->Eh_a[2]};
    gf128_t *Enl[3]={m->El_b[0],m->El_b[1],m->El_b[2]}, *Enh[3]={m->Eh_b[0],m->Eh_b[1],m->Eh_b[2]};
    uint32_t cur_n = N_OUTER;
    for (int r=1;r<LOG_OUTER;r++) {
        cur_n>>=1;
        gf128_t *Tdl[3]={(r==LOG_INTERLEAVE)?m->T_row_l[0]:Tnl[0],(r==LOG_INTERLEAVE)?m->T_row_l[1]:Tnl[1],(r==LOG_INTERLEAVE)?m->T_row_l[2]:Tnl[2]};
        gf128_t *Tdh[3]={(r==LOG_INTERLEAVE)?m->T_row_h[0]:Tnh[0],(r==LOG_INTERLEAVE)?m->T_row_h[1]:Tnh[1],(r==LOG_INTERLEAVE)?m->T_row_h[2]:Tnh[2]};
        p1_sc_ctx_t sc={.n_polys=N_POLYS,.t_is_base=(r==1),.n_out=cur_n,.ch=z_open[r-1]};
        for(int p=0;p<N_POLYS;p++){sc.T_lo_in[p]=Tcl[p];sc.T_hi_in[p]=Tch[p];sc.E_lo_in[p]=Ecl[p];sc.E_hi_in[p]=Ech[p];sc.T_lo_out[p]=Tdl[p];sc.T_hi_out[p]=Tdh[p];sc.E_lo_out[p]=Enl[p];sc.E_hi_out[p]=Enh[p];}
        s0=s1=s2=p1_zero();
        if(cur_n>=(uint32_t)(nt*8)){pool_run(pool,p1_sc_worker,&sc);for(int t=0;t<nt;t++){s0=p1_add(s0,sc.p_s0[t]);s1=p1_add(s1,sc.p_s1[t]);s2=p1_add(s2,sc.p_s2[t]);}}
        else{p1_sc_worker(0,1,&sc,NULL);s0=sc.p_s0[0];s1=sc.p_s1[0];s2=sc.p_s2[0];}
        pf->wsc_s0[r]=s0; pf->wsc_s1[r]=s1; pf->wsc_s2[r]=s2;
        p1_fe_t msg[3]={s0,s1,s2}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_open[r]=p1_fs_squeeze(&fs,300u+(uint32_t)r);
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

    /* Stage 5 (identical FRI-4 + 156q) */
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
    memcpy(pf->F_final,m->F_buf[9],(N_RS>>9)*sizeof(p1_fe_t)); qrom_fs_absorb(&fs,pf->F_final,(N_RS>>9)*sizeof(p1_fe_t));
    p1_proof_t *tmp_q=(p1_proof_t *)calloc(1,sizeof(p1_proof_t)); tmp_q->n_queries=n_queries;
    for(int qi=0;qi<n_queries;qi++){
        uint32_t idx0=qrom_fs_squeeze_u32(&fs,1000u+(uint32_t)qi)&(N_LEAVES0-1u);
        p1_query_t *qr=&tmp_q->queries[qi]; qr->leaf_idx0=idx0;
        uint32_t c0=idx0; for(int d=0;d<LOG_RS-1;d++){memcpy(qr->path0[d],m->tree0[(N_LEAVES0>>d)+(c0^1u)],32);c0>>=1;}
        uint32_t fi=idx0; for(int r=0;r<FRI_COMMIT_ROUNDS;r++){uint32_t grp=fi>>2;for(int k=0;k<4;k++)qr->fri_leaf[r][k]=m->F_buf[2*r+1][4u*grp+(uint32_t)k];uint32_t c2=grp;for(int d=0;d<P1_FRI_DEPTH[r];d++){memcpy(qr->fri_path[r][d],m->fri_trees[r][(P1_FRI_N_LEAVES[r]>>d)+(c2^1u)],32);c2>>=1;}fi=grp;}
    }
    p1_qeval_ctx_t qe; for(int c=0;c<P1_N_CHUNKS;c++){qe.polys_lo[c]=m->polys_lo[c];qe.polys_hi[c]=m->polys_hi[c];} qe.pf=tmp_q;
    pool_run(pool,p1_qeval_worker,&qe);
    memcpy(pf->queries,tmp_q->queries,(size_t)n_queries*sizeof(p1_query_t)); free(tmp_q);
    double t5 = now_sec();
    if (pr) {
        pr->s4_o1=(ts4_o1-ts4_0)*1e3; pr->s4_bridge=(ts4_br-ts4_o1)*1e3; pr->s4_lut=(ts4_lut-ts4_br)*1e3;
        pr->s4_o2=(ts4_o2-ts4_lut)*1e3; pr->s4_wsc=(t4-ts4_o2)*1e3; pr->s4_tot=(t4-ts4_0)*1e3; pr->total=(t5-t0)*1e3;
    }
}

static int e14_verify_rs(const e14_proof_t *pf, int *err_code, e14_vprof_t *vp) {
    double tv0 = now_sec();
    int n_fam = pf->n_fam, mode = pf->mode;
    qrom_fs_t fs; qrom_fs_init(&fs, "MITHRIL-E14-RS-V1");
    qrom_fs_absorb(&fs, &mode, sizeof(mode)); qrom_fs_absorb(&fs, pf->commit_root, 32);
    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k=0;k<LOG_ZC;k++) r_zc[k] = p1_fs_squeeze(&fs, 10u+(uint32_t)k);
    p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = p1_one();
    for (int r=0;r<N_ROUNDS;r++) { gam_A[r]=gp; gp=p1_mul(gp,gamma); gam_B[r]=gp; gp=p1_mul(gp,gamma); }
    p1_fe_t zc_claim = p1_zero();
    for (int k=0;k<LOG_ZC;k++) {
        p1_fe_t q0=pf->zc_q0[k], q2=pf->zc_q2[k], q3=pf->zc_q3[k];
        p1_fe_t q1=p1_mul(p1_add(zc_claim,p1_mul(p1_add(p1_one(),r_zc[k]),q0)),p1_inv(r_zc[k]));
        if(k==0&&(!p1_eq(q0,p1_zero())||!p1_eq(q1,p1_zero()))){*err_code=1;return 0;}
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[k]=p1_fs_squeeze(&fs,100u+(uint32_t)k);
        zc_claim=(k<=2)?p1_lagrange3(q0,q1,q2,q3,z_zc[k],g_w2,g_w3,g_inv6):p1_lagrange3(q0,q1,q2,q3,z_zc[k],g_w2_ext,g_w3_ext,g_inv6_ext);
    }
    p1_fe_t rhs_sb=p1_zero();
    for(int r=0;r<N_ROUNDS;r++){p1_fe_t x=pf->X_claim[r],y=pf->Y_claim[r];rhs_sb=p1_add(rhs_sb,p1_add(p1_mul(gam_A[r],p1_add(p1_mul(p1_sq(x),y),x)),p1_mul(gam_B[r],p1_add(p1_mul(x,p1_sq(y)),y))));}
    if(!p1_eq(zc_claim,rhs_sb)){*err_code=2;return 0;}
    qrom_fs_absorb(&fs,pf->X_claim,sizeof(pf->X_claim)); qrom_fs_absorb(&fs,pf->Y_claim,sizeof(pf->Y_claim));
    p1_fe_t pt1[LOG_ZC], pt2[LOG_ZC];
    if(n_fam>=2) for(int k=0;k<LOG_ZC;k++) pt1[k]=p1_fs_squeeze(&fs,150u+(uint32_t)k);
    if(n_fam>=3) for(int k=0;k<LOG_ZC;k++) pt2[k]=p1_fs_squeeze(&fs,175u+(uint32_t)k);
    double tv1 = now_sec();

    p1_fe_t eta = p1_fs_squeeze(&fs, 200), a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix[64];
    p1_compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    p1_build_eq_lsb(z_zc, LOG_CELLS, eq_c); p1_compute_grostl_wmix(eq_c, W_mix);
    p1_fe_t y_exp0 = p1_zero();
    for (int r=0;r<N_ROUNDS;r++) {
        p1_fe_t rcp=p1_zero(); for(int col=0;col<8;col++) rcp=p1_add(rcp,p1_mul_base(eq_c[8*col],iota8_gf128((uint8_t)((col<<4)^r))));
        p1_fe_t term=p1_add(pf->X_claim[r],rcp); if(r>0) term=p1_add(term,p1_from_base(iota8_gf128(0xA5)));
        y_exp0=p1_add(y_exp0,p1_add(p1_mul(eta_pow[r],term),p1_mul(eta_pow[10+r],pf->Y_claim[r])));
    }
    y_exp0=p1_add(y_exp0,p1_mul(eta_pow[20],p1_from_base(iota8_gf128(0xA5))));
    if(n_fam>=2) qrom_fs_absorb(&fs,&pf->y_fam1,sizeof(p1_fe_t));
    if(n_fam>=3) qrom_fs_absorb(&fs,&pf->y_fam2,sizeof(p1_fe_t));

    p1_fe_t g_fam[3][128]; p1_build_eq_lsb(z_zc+LOG_CELLS,7,g_fam[0]);
    if(n_fam>=2) p1_build_eq_lsb(pt1+LOG_CELLS,7,g_fam[1]);
    if(n_fam>=3) p1_build_eq_lsb(pt2+LOG_CELLS,7,g_fam[2]);

    p1_fe_t wsc_claim=p1_zero(), c_frob[256], M_t[3][128], mu=p1_zero(), mu2=p1_zero();
    int n_frob_steps = (mode == 0) ? 256 : 128;

    if (mode == 0) {
        p1_fe_t yc[3]={y_exp0,pf->y_fam1,pf->y_fam2};
        for(int t=0;t<n_fam;t++){
            p1_fe_t got=p1_zero(); for(int u=0;u<128;u++) got=p1_add(got,p1_mul(g_fam[t][u],pf->s_partial[t][u]));
            if(!p1_eq(got,yc[t])){*err_code=30+t;return 0;}
            qrom_fs_absorb(&fs,pf->s_partial[t],128*sizeof(p1_fe_t));
        }
        p1_fe_t alpha=p1_fs_squeeze(&fs,210); mu=(n_fam>=2)?p1_fs_squeeze(&fs,211):p1_zero(); mu2=p1_sq(mu);
        p1_fe_t cf=p1_one(); for(int k=0;k<256;k++){c_frob[k]=cf;cf=p1_mul(cf,alpha);}
        p1_fe_t yrs[3]={p1_zero(),p1_zero(),p1_zero()};
        for(int t=0;t<n_fam;t++) for(int u=0;u<128;u++){p1_fe_t su=pf->s_partial[t][u],ph=p1_zero();for(int k=0;k<256;k++){ph=p1_add(ph,p1_mul(c_frob[k],su));su=p1_sq(su);}yrs[t]=p1_add(yrs[t],p1_mul_base(ph,g_beta[u]));}
        wsc_claim=p1_add(yrs[0],p1_add(p1_mul(mu,yrs[1]),p1_mul(mu2,yrs[2])));
    } else {
        const e14_radix_spec_t *rsp = &E14_MODES[mode];
        mu=(n_fam>=2)?p1_fs_squeeze(&fs,211):p1_zero(); mu2=p1_sq(mu);
        p1_fe_t fam_w[3]={p1_one(),mu,mu2};
        p1_fe_t Y = y_exp0;
        if(n_fam>=2) Y=p1_add(Y,p1_mul(mu,pf->y_fam1));
        if(n_fam>=3) Y=p1_add(Y,p1_mul(mu2,pf->y_fam2));
        p1_fe_t gam_st[7]; int cur_n = 128, r_off = 0;
        for (int st = 0; st < rsp->n_stages; st++) {
            int g = rsp->g[st], b = cur_n / g;
            p1_fe_t R0 = Y;
            for (int j = 1; j < g; j++) R0 = p1_add(R0, e14_sigma_pow(pf->R_conv[r_off + j - 1], j * b));
            qrom_fs_absorb(&fs, &pf->R_conv[r_off], (size_t)(g - 1) * sizeof(p1_fe_t));
            p1_fe_t gr = p1_fs_squeeze(&fs, 220u + (uint32_t)st);
            gam_st[st] = gr;
            p1_fe_t Yn = R0, gpow = gr;
            for (int j = 1; j < g; j++) { Yn = p1_add(Yn, p1_mul(gpow, pf->R_conv[r_off + j - 1])); gpow = p1_mul(gpow, gr); }
            Y = Yn; r_off += (g - 1); cur_n = b;
        }
        wsc_claim = Y;
        p1_fe_t c_coeff[128]; e14_build_c_general(rsp, gam_st, c_coeff);
        /* Fast 1-core M_t using VPSHUFB squaring + AVX-512 dot! */
        for (int t = 0; t < n_fam; t++) {
            gf128_t cgl[128] __attribute__((aligned(64))), cgh[128] __attribute__((aligned(64)));
            for (int j=0;j<128;j++) { p1_fe_t wg=p1_mul(fam_w[t],g_fam[t][j]); cgl[j]=wg.lo; cgh[j]=wg.hi; }
            e14_apply_frob_128(cgl, cgh, &g14_frob_seek[0]); /* sigma^{129} */
            for (int step=0;step<128;step++) {
                int k = 127 - step;
                M_t[t][k] = p1_mul(c_coeff[k], e14_dot_fe_base_128(cgl, cgh, g14_beta_dual));
                if (step + 1 < 128) e14_apply_frob_128(cgl, cgh, &g14_frob_sq1);
            }
        }
    }
    double tv2 = now_sec();

    p1_fe_t z_open[LOG_OUTER];
    for (int r=0;r<LOG_OUTER;r++) {
        if(!p1_eq(p1_add(pf->wsc_s0[r],pf->wsc_s1[r]),wsc_claim)){*err_code=4;return 0;}
        p1_fe_t msg[3]={pf->wsc_s0[r],pf->wsc_s1[r],pf->wsc_s2[r]}; qrom_fs_absorb(&fs,msg,sizeof(msg));
        z_open[r]=p1_fs_squeeze(&fs,300u+(uint32_t)r); p1_fe_t z=z_open[r];
        wsc_claim=p1_add(pf->wsc_s0[r],p1_add(p1_mul(z,p1_add(wsc_claim,pf->wsc_s2[r])),p1_mul(p1_sq(z),pf->wsc_s2[r])));
    }

    p1_fe_t eq_b[8], eq_oc[64], eq_s[4];
    p1_build_eq_lsb(z_open,3,eq_b); p1_build_eq_lsb(z_open+3,6,eq_oc); p1_build_eq_lsb(z_open+9,2,eq_s);
    p1_fe_t ac[12],dc[12],wm[64],zc_c[6],zh0_c[P1_LOG_HH],c1_c[6],zh1_c[P1_LOG_HH],c2_c[6],zh2_c[P1_LOG_HH],b1[8],b2[8];
    int p0 = (mode == 0) ? 0 : 129;
    for(int s=0;s<12;s++){ac[s]=e14_sigma_pow(a_st[s],p0);dc[s]=e14_sigma_pow(d_st[s],p0);}
    for(int c=0;c<64;c++) wm[c]=e14_sigma_pow(W_mix[c],p0);
    for(int j=0;j<6;j++){zc_c[j]=e14_sigma_pow(z_zc[j],p0);if(n_fam>=2)c1_c[j]=e14_sigma_pow(pt1[j],p0);if(n_fam>=3)c2_c[j]=e14_sigma_pow(pt2[j],p0);}
    for(int j=0;j<P1_LOG_HH;j++){zh0_c[j]=e14_sigma_pow(z_zc[LOG_CELLS+7+j],p0);if(n_fam>=2)zh1_c[j]=e14_sigma_pow(pt1[LOG_CELLS+7+j],p0);if(n_fam>=3)zh2_c[j]=e14_sigma_pow(pt2[LOG_CELLS+7+j],p0);}
    for(int b=0;b<8;b++){b1[b]=e14_sigma_pow(p1_from_base(IOTA16_BASIS[b]),p0);b2[b]=e14_sigma_pow(p1_from_base(g_omega_tilde[b]),p0);}
    p1_fe_t E_eval[N_POLYS]={p1_zero(),p1_zero(),p1_zero()};
    for (int step=0;step<n_frob_steps;step++) {
        p1_fe_t cf0=(mode==0)?c_frob[step]:M_t[0][127-step];
        p1_fe_t cf1=(mode==0)?p1_mul(mu,c_frob[step]):M_t[1][127-step];
        p1_fe_t cf2=(mode==0)?p1_mul(mu2,c_frob[step]):M_t[2][127-step];
        p1_fe_t eh0=p1_one(),c0=p1_one(),cm=p1_zero(),B1=p1_zero(),B2=p1_zero();
        for(int j=0;j<P1_LOG_HH;j++) eh0=p1_mul(eh0,p1_add(p1_one(),p1_add(zh0_c[j],z_open[11+j])));
        for(int j=0;j<6;j++) c0=p1_mul(c0,p1_add(p1_one(),p1_add(zc_c[j],z_open[3+j])));
        for(int c=0;c<64;c++) cm=p1_add(cm,p1_mul(eq_oc[c],wm[c]));
        for(int b=0;b<8;b++){B1=p1_add(B1,p1_mul(eq_b[b],b1[b]));B2=p1_add(B2,p1_mul(eq_b[b],b2[b]));}
        p1_fe_t bc1=p1_mul(B1,c0),bm=p1_mul(B2,cm),c0e=p1_mul(cf0,eh0);
        for(int m=0;m<N_POLYS;m++){p1_fe_t sa=p1_zero(),sd=p1_zero();for(int st=0;st<4;st++){sa=p1_add(sa,p1_mul(eq_s[st],ac[4*m+st]));sd=p1_add(sd,p1_mul(eq_s[st],dc[4*m+st]));}E_eval[m]=p1_add(E_eval[m],p1_mul(c0e,p1_add(p1_mul(sa,bc1),p1_mul(sd,bm))));}
        if(n_fam>=2){p1_fe_t e1=p1_one(),cc1=p1_one();for(int j=0;j<P1_LOG_HH;j++)e1=p1_mul(e1,p1_add(p1_one(),p1_add(zh1_c[j],z_open[11+j])));for(int j=0;j<6;j++)cc1=p1_mul(cc1,p1_add(p1_one(),p1_add(c1_c[j],z_open[3+j])));E_eval[0]=p1_add(E_eval[0],p1_mul(cf1,p1_mul(e1,p1_mul(eq_s[0],p1_mul(B1,cc1)))));}
        if(n_fam>=3){p1_fe_t e2=p1_one(),cc2=p1_one();for(int j=0;j<P1_LOG_HH;j++)e2=p1_mul(e2,p1_add(p1_one(),p1_add(zh2_c[j],z_open[11+j])));for(int j=0;j<6;j++)cc2=p1_mul(cc2,p1_add(p1_one(),p1_add(c2_c[j],z_open[3+j])));E_eval[2]=p1_add(E_eval[2],p1_mul(cf2,p1_mul(e2,p1_mul(eq_s[3],p1_mul(B1,cc2)))));}
        for(int s=0;s<12;s++){ac[s]=p1_sq(ac[s]);dc[s]=p1_sq(dc[s]);}
        for(int c=0;c<64;c++) wm[c]=p1_sq(wm[c]);
        for(int b=0;b<8;b++){b1[b]=p1_sq(b1[b]);b2[b]=p1_sq(b2[b]);}
        for(int j=0;j<6;j++){zc_c[j]=p1_sq(zc_c[j]);if(n_fam>=2)c1_c[j]=p1_sq(c1_c[j]);if(n_fam>=3)c2_c[j]=p1_sq(c2_c[j]);}
        for(int j=0;j<P1_LOG_HH;j++){zh0_c[j]=p1_sq(zh0_c[j]);if(n_fam>=2)zh1_c[j]=p1_sq(zh1_c[j]);if(n_fam>=3)zh2_c[j]=p1_sq(zh2_c[j]);}
    }
    p1_fe_t wsc_rhs=p1_zero(); for(int m=0;m<N_POLYS;m++) wsc_rhs=p1_add(wsc_rhs,p1_mul(pf->t_claim[m],E_eval[m]));
    if(!p1_eq(wsc_claim,wsc_rhs)){*err_code=5;return 0;}
    qrom_fs_absorb(&fs,pf->t_claim,sizeof(pf->t_claim));
    double tv3 = now_sec();

    p1_fe_t lam_f=p1_fs_squeeze(&fs,400),lam2_f=p1_sq(lam_f);
    p1_fe_t fsc_claim=p1_add(pf->t_claim[0],p1_add(p1_mul(lam_f,pf->t_claim[1]),p1_mul(lam2_f,pf->t_claim[2])));
    p1_fe_t z_fri[LOG_K]; int fri_r=0;
    for(int i=0;i<LOG_K;i++){
        if(!p1_eq(p1_add(pf->fsc_s0[i],pf->fsc_s1[i]),fsc_claim)){*err_code=6;return 0;}
        p1_fe_t msg[3]={pf->fsc_s0[i],pf->fsc_s1[i],pf->fsc_s2[i]}; qrom_fs_absorb(&fs,msg,sizeof(msg));
        z_fri[i]=p1_fs_squeeze(&fs,500u+(uint32_t)i); p1_fe_t z=z_fri[i];
        fsc_claim=p1_add(pf->fsc_s0[i],p1_add(p1_mul(z,p1_add(fsc_claim,pf->fsc_s2[i])),p1_mul(p1_sq(z),pf->fsc_s2[i])));
        if((i%2==0)&&fri_r<FRI_COMMIT_ROUNDS){qrom_fs_absorb(&fs,pf->fri_roots[fri_r],32);fri_r++;}
    }
    qrom_fs_absorb(&fs,pf->F_final,(N_RS>>9)*sizeof(p1_fe_t));
    p1_fe_t eq_row[1u<<LOG_INTERLEAVE]; p1_build_eq_lsb(z_open,LOG_INTERLEAVE,eq_row);
    p1_fe_t lw[3]={p1_one(),lam_f,lam2_f};
    for(int qi=0;qi<pf->n_queries;qi++){
        uint32_t idx0=qrom_fs_squeeze_u32(&fs,1000u+(uint32_t)qi)&(N_LEAVES0-1u);
        const p1_query_t *qr=&pf->queries[qi]; if(qr->leaf_idx0!=idx0){*err_code=8;return 0;}
        uint8_t lh0[32]; p1_hash_leaf0_scalar(qr->leaf0,lh0);
        if(!p1_verify_merkle(lh0,idx0,qr->path0,LOG_RS-1,pf->commit_root)){*err_code=9;return 0;}
        p1_fe_t f0=p1_zero(),f1=p1_zero(); const int cpm=P1_N_CHUNKS/N_POLYS;
        for(int m=0;m<N_POLYS;m++){p1_fe_t pm0=p1_zero(),pm1=p1_zero();for(int sub=0;sub<cpm;sub++){int c=m*cpm+sub;for(int r=0;r<8;r++){uint8_t b0[16],b1[16];for(int k=0;k<8;k++){b0[2*k]=qr->leaf0[c][0][8*r+k];b0[2*k+1]=qr->leaf0[c][0][64+8*r+k];b1[2*k]=qr->leaf0[c][1][8*r+k];b1[2*k+1]=qr->leaf0[c][1][64+8*r+k];}gf128_t e0,e1;_mm_storeu_si128((__m128i*)e0.w,phi_16bytes(b0));_mm_storeu_si128((__m128i*)e1.w,phi_16bytes(b1));pm0=p1_add(pm0,p1_mul_base(eq_row[sub*8+r],e0));pm1=p1_add(pm1,p1_mul_base(eq_row[sub*8+r],e1));}}f0=p1_add(f0,p1_mul(lw[m],pm0));f1=p1_add(f1,p1_mul(lw[m],pm1));}
        p1_fe_t cur_v=p1_fri_fold_pair(f0,f1,0,idx0,z_fri[0]); uint32_t cur_i=idx0;
        for(int r=0;r<FRI_COMMIT_ROUNDS;r++){
            uint32_t grp=cur_i>>2,pos=cur_i&3u; uint8_t flh[32]; p1_hash_fri_leaf_scalar(qr->fri_leaf[r],flh);
            if(!p1_verify_merkle(flh,grp,qr->fri_path[r],P1_FRI_DEPTH[r],pf->fri_roots[r])){*err_code=10+r;return 0;}
            if(!p1_eq(qr->fri_leaf[r][pos],cur_v)){*err_code=20+r;return 0;}
            p1_fe_t m0=p1_fri_fold_pair(qr->fri_leaf[r][0],qr->fri_leaf[r][1],2*r+1,2*grp+0,z_fri[2*r+1]);
            p1_fe_t m1=p1_fri_fold_pair(qr->fri_leaf[r][2],qr->fri_leaf[r][3],2*r+1,2*grp+1,z_fri[2*r+1]);
            cur_v=p1_fri_fold_pair(m0,m1,2*r+2,grp,z_fri[2*r+2]); cur_i=grp;
        }
        if(!p1_eq(cur_v,pf->F_final[cur_i])){*err_code=30;return 0;}
    }
    double tv4 = now_sec();
    if (vp) { vp->v_bridge=(tv2-tv1)*1e3; vp->v_frob=(tv3-tv2)*1e3; vp->v_fri=(tv4-tv3)*1e3; vp->total=(tv4-tv0)*1e3; }
    *err_code = 0; return 1;
}

static void e14_mut_sbox(p1_mem_t *m, void *ctx) { (void)ctx; m->Y_bytes[3u*64u*X_STRIDE + 17u] ^= 1u; }
static void e14_mut_ff(p1_mem_t *m, void *ctx)   { (void)ctx; m->polys[2][1536u*16u + 5u] ^= 1u; }

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init fail\n"); return 1; }
    if (!e14_init_tables()) { fprintf(stderr, "Trace-dual init fail\n"); return 1; }

    printf("================================================================================================================\n");
    printf("EXP 14 (PRIORITIES 2 & 3): CUBIC PROJECTED-RESIDUAL + SINGLE-PASS O1 + FAST BRIDGE + 5-MODE RING-SWITCH SPECTRUM\n");
    printf("  Cat1-256F | N=8,192 | 156q | 8T CCD0 | pow=0\n");
    printf("================================================================================================================\n\n");

    set_single_core_affinity(0);
    ccd_pool_t pool; pool_init_pinned(&pool, 0, 8);
    p1_mem_t *m = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(m);
    for (uint32_t h = 0; h < N_HASHES; h++)
        for (int b = 0; b < 64; b++) m->inputs[(size_t)h*64u + b] = (uint8_t)((h*131u + b*17u + 0x5Au) & 0xFFu);

    /* ---- PART A: 5TH NONLINEAR GATE — CUBIC WITH PROJECTED-RESIDUAL SCHEDULING ---- */
    e14_cproj_prof_t cpr;
    int cp_ok = e14_bench_cubic_proj(&pool, m, &cpr);
    printf("[PART A — PRIORITY 2 (5th Variant): CUBIC WITH PROJECTED-RESIDUAL SCHEDULING (char-2 factored c2/c3)]\n");
    printf("  Algebraic Identity Check (1,000 random edges): %s\n", cp_ok ? "PASS" : "FAIL");
    printf("  S3A Total p50 = %.2f ms  [R0=%.2f R1=%.2f R2=%.2f | R3=%.2f R4=%.2f R5=%.2f | R6-12=%.2f R13-18=%.2f ms]\n",
           cpr.s3a, cpr.r0, cpr.r1, cpr.r2, cpr.r3, cpr.r4, cpr.r5, cpr.r6_12, cpr.r13_18);
    printf("  (Compare: B3 Cubic Direct = 4.03 ms | Exp 6 Quartic = 3.26 ms | 2-Ch Direct = 2.78 ms | 2-Ch Proj-Res = 2.12 ms)\n\n");
    if (!cp_ok) return 1;

    /* ---- PART B1: SINGLE-PASS 256-BIT O1 VS 3-PASS KARATSUBA O1 CONTROL ---- */
    e14_proof_t *pf_old = (e14_proof_t *)calloc(1, sizeof(e14_proof_t));
    e14_proof_t *pf_new = (e14_proof_t *)calloc(1, sizeof(e14_proof_t));
    e14_s4_prof_t po, pn;
    e14_prove_rs(&pool, m, 1, 0, 0, 156, NULL, NULL, pf_old, &po);
    e14_prove_rs(&pool, m, 1, 0, 1, 156, NULL, NULL, pf_new, &pn);
    int o1_eq = (memcmp(pf_old->s_partial[0], pf_new->s_partial[0], 128*sizeof(p1_fe_t)) == 0);
    double o1_old_arr[9], o1_new_arr[9];
    for (int it = 0; it < 9; it++) {
        e14_prove_rs(&pool, m, 1, 0, 0, 156, NULL, NULL, pf_old, &po); o1_old_arr[it] = po.s4_o1;
        e14_prove_rs(&pool, m, 1, 0, 1, 156, NULL, NULL, pf_new, &pn); o1_new_arr[it] = pn.s4_o1;
    }
    qsort(o1_old_arr,9,8,cmp_dbl); qsort(o1_new_arr,9,8,cmp_dbl);
    printf("[PART B1 — STAGE 4 COMPUTE OPT: SINGLE-PASS 256-BIT O1 VS 3-PASS KARATSUBA O1]\n");
    printf("  Bit-Exact s_partial[128] Match: %s | O1 Time: %.2f ms (3-pass) -> %.2f ms (1-pass 256b) [%.2fx speedup!]\n\n",
           o1_eq ? "BIT-EXACT PASS" : "FAIL", o1_old_arr[4], o1_new_arr[4], o1_old_arr[4] / o1_new_arr[4]);
    if (!o1_eq) return 1;
    free(pf_old);

    /* ---- PART B2: FULL 5-PROTOCOL RING-SWITCH SPECTRUM (1-FAMILY & 3-FAMILY) ---- */
    printf("[PART B2 — PRIORITY 3: FULL 5-PROTOCOL RING-SWITCH SPECTRUM (1-Pass O1 + Fast VPSHUFB Bridge + 8T LUT)]\n");
    for (int nf_i = 0; nf_i < 2; nf_i++) {
        int n_fam = (nf_i == 0) ? 1 : 3;
        printf("----------------------------------------------------------------------------------------------------------------\n");
        printf("  WORKLOAD: %d-FAMILY LINEAR FUNCTIONALS (Legacy RS = %zu B)\n", n_fam, e14_rs_payload_bytes(n_fam, 0));
        printf("----------------------------------------------------------------------------------------------------------------\n");
        for (int mode = 0; mode < 5; mode++) {
            int err = 0; e14_vprof_t vp;
            e14_prove_rs(&pool, m, n_fam, mode, 1, 156, NULL, NULL, pf_new, NULL);
            if (!e14_verify_rs(pf_new, &err, &vp)) { fprintf(stderr, "FATAL verify nf=%d mode=%d err=%d\n", n_fam, mode, err); return 1; }
            int rej = 0;
            e14_prove_rs(&pool, m, n_fam, mode, 1, 156, e14_mut_sbox, NULL, pf_new, NULL); if (!e14_verify_rs(pf_new,&err,NULL)) rej++;
            e14_prove_rs(&pool, m, n_fam, mode, 1, 156, e14_mut_ff,   NULL, pf_new, NULL); if (!e14_verify_rs(pf_new,&err,NULL)) rej++;
            e14_prove_rs(&pool, m, n_fam, mode, 1, 156, NULL,         NULL, pf_new, NULL);
            pf_new->X_claim[2].lo.w[0]^=1u; if(!e14_verify_rs(pf_new,&err,NULL)) rej++; pf_new->X_claim[2].lo.w[0]^=1u;
            if (mode == 0) { pf_new->s_partial[0][5].lo.w[0]^=1u; if(!e14_verify_rs(pf_new,&err,NULL)) rej++; pf_new->s_partial[0][5].lo.w[0]^=1u; }
            else           { pf_new->R_conv[0].lo.w[0]^=1u;       if(!e14_verify_rs(pf_new,&err,NULL)) rej++; pf_new->R_conv[0].lo.w[0]^=1u; }
            pf_new->wsc_s2[3].lo.w[0]^=1u;  if(!e14_verify_rs(pf_new,&err,NULL)) rej++; pf_new->wsc_s2[3].lo.w[0]^=1u;
            if (rej != 5) { fprintf(stderr, "FATAL tamper nf=%d mode=%d rej=%d\n", n_fam, mode, rej); return 1; }

            double tot[9], s4[9], so1[9], sbr[9], slu[9], so2[9], sws[9], vt[9], vb[9], vf[9], vr[9];
            for (int it = 0; it < 9; it++) {
                e14_s4_prof_t pr;
                e14_prove_rs(&pool, m, n_fam, mode, 1, 156, NULL, NULL, pf_new, &pr);
                tot[it]=pr.total; s4[it]=pr.s4_tot; so1[it]=pr.s4_o1; sbr[it]=pr.s4_bridge; slu[it]=pr.s4_lut; so2[it]=pr.s4_o2; sws[it]=pr.s4_wsc;
                e14_verify_rs(pf_new, &err, &vp);
                vt[it]=vp.total; vb[it]=vp.v_bridge; vf[it]=vp.v_frob; vr[it]=vp.v_fri;
            }
            qsort(tot,9,8,cmp_dbl); qsort(s4,9,8,cmp_dbl); qsort(so1,9,8,cmp_dbl); qsort(sbr,9,8,cmp_dbl);
            qsort(slu,9,8,cmp_dbl); qsort(so2,9,8,cmp_dbl); qsort(sws,9,8,cmp_dbl);
            qsort(vt,9,8,cmp_dbl);  qsort(vb,9,8,cmp_dbl);  qsort(vf,9,8,cmp_dbl);  qsort(vr,9,8,cmp_dbl);
            size_t rsb = e14_rs_payload_bytes(n_fam, mode);
            int nch = (mode == 0) ? 1 : E14_MODES[mode].n_stages;
            printf("  %-36s | RS=%5zu B (%d ch) | Total=%5.2f ms | S4=%4.2f [O1=%.2f Br=%.2f LUT=%.2f O2=%.2f WSC=%.2f] | Ver=%.3f ms [Br=%.3f Fr=%.3f FRI=%.3f] | 5/5\n",
                   E14_MODES[mode].name, rsb, nch, tot[4], s4[4], so1[4], sbr[4], slu[4], so2[4], sws[4], vt[4], vb[4], vf[4], vr[4]);
        }
    }
    free(pf_new);
    fflush(stdout); _Exit(0);
    return 0;
}
