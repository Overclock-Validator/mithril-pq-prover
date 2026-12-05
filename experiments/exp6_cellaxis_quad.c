/* ============================================================================
 * EXP 6 (PRIORITY 1): FLAG-FREE QUADRATIC S-BOX INSIDE THE EXISTING 19-ROUND
 *   CELL-AXIS CUBE ON PHASE 1 B3 (Cat1-256F, N=8,192, 156q)
 *
 *   Retains:
 *     - Exact 19-round cell-axis geometry (6 cell vars + 13 hash vars)
 *     - Exact 640-byte terminal payload (U_claim[10] + V_claim[10]; W_agg derived!)
 *     - ZERO extra committed columns (same 3 polys, 12 states, 768 B leaf0)
 *     - ZERO extra FRI queries (156q)
 *     - ZERO extra Ring-Switch partial vectors (Rank = 1 across 128 low hash lanes!)
 *     - -608 B smaller zerocheck (2 scalars/round instead of 3 across 19 rounds!)
 *
 *   Algebra (Mithril_Opening_Payload §3 & §11):
 *     Fix degree-4 tag lam in GF(2^32) \ GF(2^16) subset GF(2^128).
 *     U_r = x_r + lam * x_r^2,  V_r = y_r + lam^{-1} * y_r^2,  W_r = lam*x_r + lam^{-1}*y_r
 *     U_r * V_r + W_r = (x_r*y_r + 1)(x_r*y_r + lam*x_r + lam^{-1}*y_r) = 0 <=> y_r = inv(x_r)
 *     Squared MixBytes transpose weights: W_mix2[c'] = sum_c eq_c[c] * iota8(D_{c,c'}^2).
 *
 *   Verifies:
 *     - Exhaustive 65,536 byte-pair check (including (0,0), 0 false positives)
 *     - Complete end-to-end 1-core verification (ZC + Ring-Switch + WSC + FRI + Merkle)
 *     - 5/5 adversarial tamper rejections (corrupt S-box, corrupt O, forged U_claim,
 *       corrupt s_partial, corrupt ZC round poly)
 *     - Matched 1x8 CCD0 (per-round R0/R1/R2/R3-5/R6-18 timings!) & real 2x8 Dual-CCD
 * ============================================================================ */
#define P1_LOG_HASHES 13
#define P1_CAT1_256
#define P1_AVX512_S5  1
#define P1_GF8_R1     1
#define P1_GF8_R2     1

#define main p1_orig_main
#include "../engine/grostl_p1_engine.c"
#undef main

/* ==================== DEGREE-4 TAG lam IN GF(2^32) \ GF(2^16) ==================== */
static gf128_t g_lam, g_lami;
static gf128_t g_b1_sq[8], g_b2_sq[8]; /* iota8(2^b)^2 and g_omega_tilde[b]^2 */
static gf128_t g_a5_1, g_a5_2;
static gf128_t g_map_U[256], g_map_V[256], g_map_Wx[256], g_map_Wy[256];

static gf128_t q6_gf128_pow2k(gf128_t x, int k) {
    for (int i = 0; i < k; i++) x = gf128_sq(x);
    return x;
}

static void q6_init_quad_tables(void) {
    gf128_t found = gf128_zero();
    for (uint64_t seed = 1; seed < 4096; seed++) {
        gf128_t x = { { seed, 0x9E3779B97F4A7C15ULL * seed } };
        gf128_t t = gf128_add(gf128_add(x, q6_gf128_pow2k(x, 32)),
                              gf128_add(q6_gf128_pow2k(x, 64), q6_gf128_pow2k(x, 96)));
        gf128_t t16 = q6_gf128_pow2k(t, 16);
        gf128_t t32 = q6_gf128_pow2k(t, 32);
        if (!gf128_eq(t, gf128_zero()) && !gf128_eq(t16, t) && gf128_eq(t32, t)) {
            found = t;
            break;
        }
    }
    if (gf128_eq(found, gf128_zero())) { fprintf(stderr, "FATAL: deg-4 lam not found\n"); abort(); }
    g_lam  = found;
    g_lami = gf128_inv(g_lam);
    for (int b = 0; b < 8; b++) {
        g_b1_sq[b] = gf128_sq(IOTA16_BASIS[b]);
        g_b2_sq[b] = gf128_sq(g_omega_tilde[b]);
    }
    g_a5_1 = iota8_gf128(0xA5);
    g_a5_2 = gf128_sq(g_a5_1);
    for (int b = 0; b < 256; b++) {
        gf128_t x  = iota8_gf128((uint8_t)b);
        gf128_t x2 = gf128_sq(x);
        g_map_U[b]  = gf128_add(x, gf128_mul(g_lam,  x2));
        g_map_V[b]  = gf128_add(x, gf128_mul(g_lami, x2));
        g_map_Wx[b] = gf128_mul(g_lam,  x);
        g_map_Wy[b] = gf128_mul(g_lami, x);
    }
}

static int q6_exhaustive_byte_check(void) {
    int pass_cnt = 0, fp = 0, fn = 0;
    for (int xi = 0; xi < 256; xi++) {
        gf128_t x = iota8_gf128((uint8_t)xi);
        uint8_t exp_y = 0;
        if (xi != 0) {
            gf128_t xi_inv = gf128_inv(x);
            for (int yi = 1; yi < 256; yi++) if (gf128_eq(iota8_gf128((uint8_t)yi), xi_inv)) { exp_y = (uint8_t)yi; break; }
        }
        for (int yi = 0; yi < 256; yi++) {
            gf128_t res = gf128_add(gf128_mul(g_map_U[xi], g_map_V[yi]), gf128_add(g_map_Wx[xi], g_map_Wy[yi]));
            int is_zero = gf128_eq(res, gf128_zero());
            if (yi == exp_y) { if (is_zero) pass_cnt++; else fn++; }
            else             { if (is_zero) fp++; }
        }
    }
    return (pass_cnt == 256 && fp == 0 && fn == 0);
}

/* Build VPSHUFB Nibble-LUT for ANY F_2-linear byte map `map256` (exact layout of build_vpshufb_eq_lut!) */
static void q6_build_vpshufb_map_lut(
    const gf128_t *eq_fold, int n_fold, const gf128_t map256[256],
    __m512i lut_lo[32][4], __m512i lut_hi[32][4]
) {
    for (int k = 0; k < n_fold; k++) {
        uint8_t lo_b[4][64] __attribute__((aligned(64)));
        uint8_t hi_b[4][64] __attribute__((aligned(64)));
        for (int nib = 0; nib < 16; nib++) {
            gf128_t vlo = gf128_mul(eq_fold[k], map256[nib]);
            gf128_t vhi = gf128_mul(eq_fold[k], map256[nib << 4]);
            uint8_t rlo[16], rhi[16];
            memcpy(rlo, vlo.w, 16); memcpy(rhi, vhi.w, 16);
            for (int g = 0; g < 4; g++) {
                for (int L = 0; L < 4; L++) {
                    lo_b[g][16 * L + nib] = rlo[4 * L + g];
                    hi_b[g][16 * L + nib] = rhi[4 * L + g];
                }
            }
        }
        for (int g = 0; g < 4; g++) {
            lut_lo[k][g] = _mm512_load_si512(lo_b[g]);
            lut_hi[k][g] = _mm512_load_si512(hi_b[g]);
        }
    }
}

/* ==================== SQUARED MIXBYTES TRANSPOSE WEIGHTS ==================== */
static void q6_compute_grostl_wmix_pair(const p1_fe_t eq_c[64], p1_fe_t W_mix[64], p1_fe_t W_mix2[64]) {
    gf128_t circ1[8], circ2[8];
    for (int i = 0; i < 8; i++) {
        circ1[i] = iota8_gf128(GROSTL_CIRC[i]);
        circ2[i] = gf128_sq(circ1[i]);
    }
    for (int col_src = 0; col_src < 8; col_src++) {
        for (int k = 0; k < 8; k++) {
            int c_src = 8 * col_src + k, col_dst = (col_src - k + 8) & 7;
            p1_fe_t w1 = p1_zero(), w2 = p1_zero();
            for (int i = 0; i < 8; i++) {
                int idx = (k - i + 8) & 7;
                p1_fe_t ec = eq_c[8 * col_dst + i];
                w1 = p1_add(w1, p1_mul_base(ec, circ1[idx]));
                w2 = p1_add(w2, p1_mul_base(ec, circ2[idx]));
            }
            W_mix[c_src]  = w1;
            W_mix2[c_src] = w2;
        }
    }
}

/* Map 22 linear functionals (U[0..9], V[0..9], W_agg, FF) -> 12 committed states (RANK 1 on low lanes!) */
static void q6_compute_quad_wiring_coeffs(
    p1_fe_t eta, const p1_fe_t gam[N_ROUNDS],
    p1_fe_t a1[12], p1_fe_t a2[12], p1_fe_t d1[12], p1_fe_t d2[12],
    p1_fe_t wx1[N_ROUNDS], p1_fe_t wx2[N_ROUNDS], p1_fe_t eta_pow[22]
) {
    eta_pow[0] = p1_one();
    for (int i = 1; i <= 21; i++) eta_pow[i] = p1_mul(eta_pow[i - 1], eta);
    p1_fe_t wy1[N_ROUNDS], wy2[N_ROUNDS];
    for (int r = 0; r < N_ROUNDS; r++) {
        p1_fe_t ar = eta_pow[r];
        p1_fe_t br = eta_pow[10 + r];
        p1_fe_t cr = p1_mul(eta_pow[20], gam[r]);
        wx1[r] = p1_add(ar, p1_mul_base(cr, g_lam));
        wx2[r] = p1_mul_base(ar, g_lam);
        wy1[r] = p1_add(br, p1_mul_base(cr, g_lami));
        wy2[r] = p1_mul_base(br, g_lami);
    }
    a1[0] = p1_add(wx1[0], eta_pow[21]); a2[0] = wx2[0];
    d1[0] = p1_zero();                   d2[0] = p1_zero();
    for (int r = 0; r < 9; r++) {
        a1[1 + r] = wy1[r];     a2[1 + r] = wy2[r];
        d1[1 + r] = wx1[r + 1]; d2[1 + r] = wx2[r + 1];
    }
    a1[10] = wy1[9];      a2[10] = wy2[9];
    d1[10] = eta_pow[21]; d2[10] = p1_zero();
    a1[11] = eta_pow[21]; a2[11] = p1_zero();
    d1[11] = p1_zero();   d2[11] = p1_zero();
}

static inline p1_fe_t q6_combine_lam3(p1_fe_t c1, p1_fe_t cl, p1_fe_t ci) {
    return p1_add(c1, p1_add(p1_mul_base(cl, g_lam), p1_mul_base(ci, g_lami)));
}

/* ==================== R0 PURE GF(2^8) VGF2P8MULB (1 PASS, 3 ACCS!) ==================== */
static __attribute__((noinline)) void q6_r0_subpass_gf8(
    const uint8_t * __restrict__ xp, const uint8_t * __restrict__ yp,
    const __m512i * __restrict__ eq_psi, uint32_t n_hashes,
    __m512i acc_inf[3], __m512i acc_0[3], int *has_nz0
) {
    const __m512i v1 = _mm512_set1_epi8(1);
    __m512i i0 = acc_inf[0], i1 = acc_inf[1], i2 = acc_inf[2];
    __m512i z0 = acc_0[0],   z1 = acc_0[1],   z2 = acc_0[2];
    for (uint32_t h = 0; h < n_hashes; h += 64) {
        __m512i x0 = _mm512_load_si512(xp + h);
        __m512i x1 = _mm512_load_si512(xp + X_STRIDE + h);
        __m512i y0 = _mm512_load_si512(yp + h);
        __m512i y1 = _mm512_load_si512(yp + X_STRIDE + h);
        __m512i dx = _mm512_xor_si512(x0, x1);
        __m512i dy = _mm512_xor_si512(y0, y1);
        const __m512i *ep = eq_psi + (h >> 2);

        __m512i x0y0 = _mm512_gf2p8mul_epi8(x0, y0);
        __m512i t0_c1 = _mm512_xor_si512(x0y0, _mm512_gf2p8mul_epi8(x0y0, x0y0));
        __m512i t0_cl = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0y0, x0), x0);
        __m512i t0_ci = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0y0, y0), y0);
        if (__builtin_expect((_mm512_test_epi8_mask(t0_c1, t0_c1) |
                              _mm512_test_epi8_mask(t0_cl, t0_cl) |
                              _mm512_test_epi8_mask(t0_ci, t0_ci)) != 0, 0)) {
            *has_nz0 = 1;
            __m512i vq = _mm512_setzero_si512();
            for (int q = 0; q < 16; q++) {
                __m512i eq = ep[q];
                z0 = _mm512_xor_si512(z0, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(t0_c1, vq), eq));
                z1 = _mm512_xor_si512(z1, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(t0_cl, vq), eq));
                z2 = _mm512_xor_si512(z2, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(t0_ci, vq), eq));
                vq = _mm512_add_epi8(vq, v1);
            }
        }
        __m512i dxdy = _mm512_gf2p8mul_epi8(dx, dy);
        __m512i c1 = _mm512_xor_si512(dxdy, _mm512_gf2p8mul_epi8(dxdy, dxdy));
        __m512i cl = _mm512_gf2p8mul_epi8(dxdy, dx);
        __m512i ci = _mm512_gf2p8mul_epi8(dxdy, dy);
        __m512i vq = _mm512_setzero_si512();
        for (int q = 0; q < 16; q++) {
            __m512i eq = ep[q];
            i0 = _mm512_xor_si512(i0, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(c1, vq), eq));
            i1 = _mm512_xor_si512(i1, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(cl, vq), eq));
            i2 = _mm512_xor_si512(i2, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(ci, vq), eq));
            vq = _mm512_add_epi8(vq, v1);
        }
    }
    acc_inf[0] = i0; acc_inf[1] = i1; acc_inf[2] = i2;
    acc_0[0]   = z0; acc_0[1]   = z1; acc_0[2]   = z2;
}

typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    const __m512i *eq_psi_lo, *eq_psi_hi;
    const p1_fe_t *eq_c; /* 32 */
    const p1_fe_t *gam;  /* 10 */
    p1_fe_t        p_q0[MAX_WORKERS], p_qinf[MAX_WORKERS];
} q6_r0_ctx_t;

static void q6_r0_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    q6_r0_ctx_t *ctx = (q6_r0_ctx_t *)vctx;
    uint32_t tot_slots = N_ROUNDS * 32u;
    uint32_t sp = tot_slots / (uint32_t)nt;
    uint32_t s0 = (uint32_t)tid * sp, s1 = (tid == nt - 1) ? tot_slots : s0 + sp;
    p1_fe_t q0 = p1_zero(), qinf = p1_zero();
    for (uint32_t slot = s0; slot < s1; slot++) {
        uint32_t r = slot >> 5, p = slot & 31u;
        size_t off = ((size_t)r * 64u + 2u * p) * X_STRIDE;
        __m512i il[3], zl[3], ih[3], zh[3];
        memset(il, 0, sizeof(il)); memset(zl, 0, sizeof(zl));
        memset(ih, 0, sizeof(ih)); memset(zh, 0, sizeof(zh));
        int nz = 0;
        q6_r0_subpass_gf8(ctx->X_bytes + off, ctx->Y_bytes + off, ctx->eq_psi_lo, N_HASHES, il, zl, &nz);
        q6_r0_subpass_gf8(ctx->X_bytes + off, ctx->Y_bytes + off, ctx->eq_psi_hi, N_HASHES, ih, zh, &nz);
        p1_fe_t c1 = { psi_inv_zmm(il[0]), psi_inv_zmm(ih[0]) };
        p1_fe_t cl = { psi_inv_zmm(il[1]), psi_inv_zmm(ih[1]) };
        p1_fe_t ci = { psi_inv_zmm(il[2]), psi_inv_zmm(ih[2]) };
        p1_fe_t w = p1_mul(ctx->gam[r], ctx->eq_c[p]);
        qinf = p1_add(qinf, p1_mul(w, q6_combine_lam3(c1, cl, ci)));
        if (__builtin_expect(nz, 0)) {
            p1_fe_t z1 = { psi_inv_zmm(zl[0]), psi_inv_zmm(zh[0]) };
            p1_fe_t z2 = { psi_inv_zmm(zl[1]), psi_inv_zmm(zh[1]) };
            p1_fe_t z3 = { psi_inv_zmm(zl[2]), psi_inv_zmm(zh[2]) };
            q0 = p1_add(q0, p1_mul(w, q6_combine_lam3(z1, z2, z3)));
        }
    }
    ctx->p_q0[tid] = q0; ctx->p_qinf[tid] = qinf;
}

/* ==================== R1 PURE GF(2^8) VGF2P8MULB (1 PASS, 12 ACCS!) ==================== */
static __attribute__((noinline)) void q6_r1_subpass_gf8(
    const uint8_t * __restrict__ xp, const uint8_t * __restrict__ yp,
    const __m512i * __restrict__ eq_psi, uint32_t n_hashes,
    __m512i acc[12], __m512i t_nz[6], int *has_nz0
) {
    const __m512i v1 = _mm512_set1_epi8(1);
    __m512i a0=acc[0], a1=acc[1], a2=acc[2], a3=acc[3], a4=acc[4], a5=acc[5];
    __m512i a6=acc[6], a7=acc[7], a8=acc[8], a9=acc[9], a10=acc[10], a11=acc[11];
    for (uint32_t h = 0; h < n_hashes; h += 64) {
        __m512i x00 = _mm512_load_si512(xp + 0u * X_STRIDE + h);
        __m512i x01 = _mm512_load_si512(xp + 1u * X_STRIDE + h);
        __m512i x10 = _mm512_load_si512(xp + 2u * X_STRIDE + h);
        __m512i x11 = _mm512_load_si512(xp + 3u * X_STRIDE + h);
        __m512i y00 = _mm512_load_si512(yp + 0u * X_STRIDE + h);
        __m512i y01 = _mm512_load_si512(yp + 1u * X_STRIDE + h);
        __m512i y10 = _mm512_load_si512(yp + 2u * X_STRIDE + h);
        __m512i y11 = _mm512_load_si512(yp + 3u * X_STRIDE + h);

        __m512i b0 = _mm512_xor_si512(x00, x01), b1 = _mm512_xor_si512(x10, x11);
        __m512i d0 = _mm512_xor_si512(y00, y01), d1 = _mm512_xor_si512(y10, y11);
        __m512i da = _mm512_xor_si512(x00, x10), db = _mm512_xor_si512(b0, b1);
        __m512i dc = _mm512_xor_si512(y00, y10), dd = _mm512_xor_si512(d0, d1);
        const __m512i *ep = eq_psi + (h >> 2);

        __m512i p00 = _mm512_gf2p8mul_epi8(x00, y00), p01 = _mm512_gf2p8mul_epi8(x01, y01);
        __m512i f0_1 = _mm512_xor_si512(p00, _mm512_gf2p8mul_epi8(p00, p00));
        __m512i f0_l = _mm512_xor_si512(_mm512_gf2p8mul_epi8(p00, x00), x00);
        __m512i f0_i = _mm512_xor_si512(_mm512_gf2p8mul_epi8(p00, y00), y00);
        __m512i f1_1 = _mm512_xor_si512(p01, _mm512_gf2p8mul_epi8(p01, p01));
        __m512i f1_l = _mm512_xor_si512(_mm512_gf2p8mul_epi8(p01, x01), x01);
        __m512i f1_i = _mm512_xor_si512(_mm512_gf2p8mul_epi8(p01, y01), y01);
        __m512i any_nz = _mm512_or_si512(_mm512_or_si512(_mm512_or_si512(f0_1, f0_l), _mm512_or_si512(f0_i, f1_1)),
                                         _mm512_or_si512(f1_l, f1_i));
        if (__builtin_expect(_mm512_test_epi8_mask(any_nz, any_nz) != 0, 0)) {
            *has_nz0 = 1;
            __m512i vq = _mm512_setzero_si512();
            for (int q = 0; q < 16; q++) {
                __m512i eq = ep[q];
                t_nz[0] = _mm512_xor_si512(t_nz[0], _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(f0_1, vq), eq));
                t_nz[1] = _mm512_xor_si512(t_nz[1], _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(f0_l, vq), eq));
                t_nz[2] = _mm512_xor_si512(t_nz[2], _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(f0_i, vq), eq));
                t_nz[3] = _mm512_xor_si512(t_nz[3], _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(f1_1, vq), eq));
                t_nz[4] = _mm512_xor_si512(t_nz[4], _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(f1_l, vq), eq));
                t_nz[5] = _mm512_xor_si512(t_nz[5], _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(f1_i, vq), eq));
                vq = _mm512_add_epi8(vq, v1);
            }
        }

        __m512i m0  = _mm512_gf2p8mul_epi8(b0, d0);
        __m512i v0  = _mm512_xor_si512(m0, _mm512_gf2p8mul_epi8(m0, m0));
        __m512i v1r = _mm512_gf2p8mul_epi8(m0, b0);
        __m512i v2r = _mm512_gf2p8mul_epi8(m0, d0);

        __m512i mac = _mm512_gf2p8mul_epi8(da, dc);
        __m512i v3  = _mm512_xor_si512(mac, _mm512_gf2p8mul_epi8(mac, mac));
        __m512i v4  = _mm512_gf2p8mul_epi8(mac, da);
        __m512i v5  = _mm512_gf2p8mul_epi8(mac, dc);

        __m512i mad = _mm512_gf2p8mul_epi8(da, dd), mbc = _mm512_gf2p8mul_epi8(db, dc);
        __m512i m_x = _mm512_xor_si512(mad, mbc);
        __m512i v6  = _mm512_xor_si512(m_x, _mm512_gf2p8mul_epi8(m_x, m_x));
        __m512i v7  = _mm512_xor_si512(_mm512_gf2p8mul_epi8(mad, da), _mm512_gf2p8mul_epi8(mbc, db));
        __m512i v8  = _mm512_xor_si512(_mm512_gf2p8mul_epi8(mad, dd), _mm512_gf2p8mul_epi8(mbc, dc));

        __m512i mbd = _mm512_gf2p8mul_epi8(db, dd);
        __m512i v9  = _mm512_xor_si512(mbd, _mm512_gf2p8mul_epi8(mbd, mbd));
        __m512i v10 = _mm512_gf2p8mul_epi8(mbd, db);
        __m512i v11 = _mm512_gf2p8mul_epi8(mbd, dd);

        __m512i vq = _mm512_setzero_si512();
        for (int q = 0; q < 16; q++) {
            __m512i eq = ep[q];
            a0  = _mm512_xor_si512(a0,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v0,  vq), eq));
            a1  = _mm512_xor_si512(a1,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v1r, vq), eq));
            a2  = _mm512_xor_si512(a2,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v2r, vq), eq));
            a3  = _mm512_xor_si512(a3,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v3,  vq), eq));
            a4  = _mm512_xor_si512(a4,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v4,  vq), eq));
            a5  = _mm512_xor_si512(a5,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v5,  vq), eq));
            a6  = _mm512_xor_si512(a6,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v6,  vq), eq));
            a7  = _mm512_xor_si512(a7,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v7,  vq), eq));
            a8  = _mm512_xor_si512(a8,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v8,  vq), eq));
            a9  = _mm512_xor_si512(a9,  _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v9,  vq), eq));
            a10 = _mm512_xor_si512(a10, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v10, vq), eq));
            a11 = _mm512_xor_si512(a11, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v11, vq), eq));
            vq = _mm512_add_epi8(vq, v1);
        }
    }
    acc[0]=a0; acc[1]=a1; acc[2]=a2; acc[3]=a3; acc[4]=a4; acc[5]=a5;
    acc[6]=a6; acc[7]=a7; acc[8]=a8; acc[9]=a9; acc[10]=a10; acc[11]=a11;
}

typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    const __m512i *eq_psi_lo, *eq_psi_hi;
    const p1_fe_t *eq_c; /* 16 */
    const p1_fe_t *gam;  /* 10 */
    p1_fe_t        z0;
    p1_fe_t        p_q0[MAX_WORKERS], p_qinf[MAX_WORKERS];
} q6_r1_ctx_t;

static void q6_r1_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    q6_r1_ctx_t *ctx = (q6_r1_ctx_t *)vctx;
    uint32_t tot_slots = N_ROUNDS * 16u;
    uint32_t sp = tot_slots / (uint32_t)nt;
    uint32_t s0 = (uint32_t)tid * sp, s1 = (tid == nt - 1) ? tot_slots : s0 + sp;
    p1_fe_t z1 = ctx->z0, z2 = p1_sq(z1), z12 = p1_add(z1, z2), oz1 = p1_add(p1_one(), z1);
    p1_fe_t q0 = p1_zero(), qinf = p1_zero();
    for (uint32_t slot = s0; slot < s1; slot++) {
        uint32_t r = slot >> 4, p = slot & 15u;
        size_t off = ((size_t)r * 64u + 4u * p) * X_STRIDE;
        __m512i al[12], ah[12], tl[6], th[6];
        memset(al, 0, sizeof(al)); memset(ah, 0, sizeof(ah));
        memset(tl, 0, sizeof(tl)); memset(th, 0, sizeof(th));
        int nz = 0;
        q6_r1_subpass_gf8(ctx->X_bytes + off, ctx->Y_bytes + off, ctx->eq_psi_lo, N_HASHES, al, tl, &nz);
        q6_r1_subpass_gf8(ctx->X_bytes + off, ctx->Y_bytes + off, ctx->eq_psi_hi, N_HASHES, ah, th, &nz);
        p1_fe_t v[12];
        for (int i = 0; i < 12; i++) v[i] = (p1_fe_t){ psi_inv_zmm(al[i]), psi_inv_zmm(ah[i]) };
        p1_fe_t c_b0 = q6_combine_lam3(v[0], v[1], v[2]);
        p1_fe_t c_ac = q6_combine_lam3(v[3], v[4], v[5]);
        p1_fe_t c_x  = q6_combine_lam3(v[6], v[7], v[8]);
        p1_fe_t c_bd = q6_combine_lam3(v[9], v[10], v[11]);

        p1_fe_t s0v = p1_mul(z12, c_b0);
        if (__builtin_expect(nz, 0)) {
            p1_fe_t t[6];
            for (int i = 0; i < 6; i++) t[i] = (p1_fe_t){ psi_inv_zmm(tl[i]), psi_inv_zmm(th[i]) };
            p1_fe_t f00 = q6_combine_lam3(t[0], t[1], t[2]);
            p1_fe_t f01 = q6_combine_lam3(t[3], t[4], t[5]);
            s0v = p1_add(s0v, p1_add(p1_mul(oz1, f00), p1_mul(z1, f01)));
        }
        p1_fe_t sinf = p1_add(c_ac, p1_add(p1_mul(z1, c_x), p1_mul(z2, c_bd)));
        p1_fe_t w = p1_mul(ctx->gam[r], ctx->eq_c[p]);
        q0   = p1_add(q0,   p1_mul(w, s0v));
        qinf = p1_add(qinf, p1_mul(w, sinf));
    }
    ctx->p_q0[tid] = q0; ctx->p_qinf[tid] = qinf;
}

/* ==================== R2..R5 STREAMING VPSHUFB FOLD -> QUADRATIC U*V + W ==================== */
typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    const gf128_t *eq_h_lo, *eq_h_hi;
    const p1_fe_t *eq_rem;
    const p1_fe_t *gam; /* 10 */
    int            rk;  /* 2, 3, 4, or 5 */
    __m512i        lutU_ll[32][4], lutU_hl[32][4], lutU_lh[32][4], lutU_hh[32][4];
    __m512i        lutV_ll[32][4], lutV_hl[32][4], lutV_lh[32][4], lutV_hh[32][4];
    __m512i        lutWx_ll[32][4], lutWx_hl[32][4], lutWx_lh[32][4], lutWx_hh[32][4];
    __m512i        lutWy_ll[32][4], lutWy_hl[32][4], lutWy_lh[32][4], lutWy_hh[32][4];
    gf128_t       *U_lo_out, *U_hi_out, *V_lo_out, *V_hi_out; /* [10][2*N_HASHES] at rk==5 */
    gf128_t       *W_lo_out, *W_hi_out;                       /* [2*N_HASHES] at rk==5 */
    p1_fe_t        p_q0[MAX_WORKERS], p_qinf[MAX_WORKERS];
} q6_stream_ctx_t;

static inline __attribute__((always_inline)) void q6_acc_quad_x4(
    __m512i ul, __m512i uh, __m512i vl, __m512i vh,
    __m512i ehl, __m512i ehh, p1_unred_acc_t *acc
) {
    __m512i pl, ph;
    gf256_mul_soa_x4(ul, uh, vl, vh, &pl, &ph);
    p1_madd_unred_x4(pl, ph, ehl, ehh, acc);
}

static inline __attribute__((always_inline)) void q6_acc_lin_x4(
    __m512i wl, __m512i wh, __m512i ehl, __m512i ehh, p1_unred_acc_t *acc
) {
    p1_madd_unred_x4(wl, wh, ehl, ehh, acc);
}

static void q6_stream_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    q6_stream_ctx_t *ctx = (q6_stream_ctx_t *)vctx;
    int rk = ctx->rk, K = 1 << rk, n_pairs = 1 << (5 - rk);
    uint32_t blks_per = P1_N_HH / (uint32_t)nt;
    uint32_t b0 = (uint32_t)tid * blks_per, b1 = (tid == nt - 1) ? P1_N_HH : b0 + blks_per;
    const __m512i idx_lo = _mm512_setr_epi64(0,1, 8,9,   2,3, 10,11);
    const __m512i idx_hi = _mm512_setr_epi64(4,5, 12,13, 6,7, 14,15);

    __m512i u0l[16], u0h[16], u1l[16], u1h[16], v0l[16], v0h[16], v1l[16], v1h[16];
    __m512i w0l[16], w0h[16], wy0l[16], wy0h[16];
    __m512i w1l[16], w1h[16], wy1l[16], wy1h[16];
    p1_fe_t q0 = p1_zero(), qinf = p1_zero();

    if (rk == 5 && ctx->W_lo_out) {
        size_t h_start = (size_t)(b0 << 7), h_cnt = (size_t)((b1 - b0) << 7);
        memset(ctx->W_lo_out + 2u * h_start, 0, 2u * h_cnt * sizeof(gf128_t));
        memset(ctx->W_hi_out + 2u * h_start, 0, 2u * h_cnt * sizeof(gf128_t));
    }

    for (uint32_t hh = b0; hh < b1; hh++) {
        uint32_t h_base = hh << 7;
        for (int r = 0; r < N_ROUNDS; r++) {
            __m512i gl = gf128_bcast_x4(ctx->gam[r].lo), gh = gf128_bcast_x4(ctx->gam[r].hi);
            p1_fe_t r0 = p1_zero(), rinf = p1_zero();
            for (int c = 0; c < n_pairs; c++) {
                p1_unred_acc_t a0, ainf;
                p1_acc_zero(&a0); p1_acc_zero(&ainf);
                for (uint32_t off = 0; off < 128; off += 64) {
                    uint32_t h = h_base + off;
                    size_t off0 = ((size_t)r * 64u + (size_t)(2*c + 0) * K) * X_STRIDE + h;
                    size_t off1 = ((size_t)r * 64u + (size_t)(2*c + 1) * K) * X_STRIDE + h;
                    p1_fold_k_bytes_64_strided(ctx->X_bytes + off0, X_STRIDE, K, ctx->lutU_ll,  ctx->lutU_hl,  u0l);
                    p1_fold_k_bytes_64_strided(ctx->X_bytes + off0, X_STRIDE, K, ctx->lutU_lh,  ctx->lutU_hh,  u0h);
                    p1_fold_k_bytes_64_strided(ctx->X_bytes + off1, X_STRIDE, K, ctx->lutU_ll,  ctx->lutU_hl,  u1l);
                    p1_fold_k_bytes_64_strided(ctx->X_bytes + off1, X_STRIDE, K, ctx->lutU_lh,  ctx->lutU_hh,  u1h);
                    p1_fold_k_bytes_64_strided(ctx->Y_bytes + off0, X_STRIDE, K, ctx->lutV_ll,  ctx->lutV_hl,  v0l);
                    p1_fold_k_bytes_64_strided(ctx->Y_bytes + off0, X_STRIDE, K, ctx->lutV_lh,  ctx->lutV_hh,  v0h);
                    p1_fold_k_bytes_64_strided(ctx->Y_bytes + off1, X_STRIDE, K, ctx->lutV_ll,  ctx->lutV_hl,  v1l);
                    p1_fold_k_bytes_64_strided(ctx->Y_bytes + off1, X_STRIDE, K, ctx->lutV_lh,  ctx->lutV_hh,  v1h);
                    if (rk == 5 && ctx->W_lo_out) {
                        p1_fold_k_bytes_64_strided(ctx->X_bytes + off0, X_STRIDE, K, ctx->lutWx_ll, ctx->lutWx_hl, w0l);
                        p1_fold_k_bytes_64_strided(ctx->X_bytes + off0, X_STRIDE, K, ctx->lutWx_lh, ctx->lutWx_hh, w0h);
                        p1_fold_k_bytes_64_strided(ctx->Y_bytes + off0, X_STRIDE, K, ctx->lutWy_ll, ctx->lutWy_hl, wy0l);
                        p1_fold_k_bytes_64_strided(ctx->Y_bytes + off0, X_STRIDE, K, ctx->lutWy_lh, ctx->lutWy_hh, wy0h);
                        p1_fold_k_bytes_64_strided(ctx->X_bytes + off1, X_STRIDE, K, ctx->lutWx_ll, ctx->lutWx_hl, w1l);
                        p1_fold_k_bytes_64_strided(ctx->X_bytes + off1, X_STRIDE, K, ctx->lutWx_lh, ctx->lutWx_hh, w1h);
                        p1_fold_k_bytes_64_strided(ctx->Y_bytes + off1, X_STRIDE, K, ctx->lutWy_ll, ctx->lutWy_hl, wy1l);
                        p1_fold_k_bytes_64_strided(ctx->Y_bytes + off1, X_STRIDE, K, ctx->lutWy_lh, ctx->lutWy_hh, wy1h);
                    }
                    for (int q = 0; q < 16; q++) {
                        if (rk == 5 && ctx->U_lo_out) {
                            size_t d = (size_t)r * (2u * N_HASHES) + 2u * (h + 4u * (uint32_t)q);
                            _mm512_storeu_si512(&ctx->U_lo_out[d + 0], _mm512_permutex2var_epi64(u0l[q], idx_lo, u1l[q]));
                            _mm512_storeu_si512(&ctx->U_lo_out[d + 4], _mm512_permutex2var_epi64(u0l[q], idx_hi, u1l[q]));
                            _mm512_storeu_si512(&ctx->U_hi_out[d + 0], _mm512_permutex2var_epi64(u0h[q], idx_lo, u1h[q]));
                            _mm512_storeu_si512(&ctx->U_hi_out[d + 4], _mm512_permutex2var_epi64(u0h[q], idx_hi, u1h[q]));
                            _mm512_storeu_si512(&ctx->V_lo_out[d + 0], _mm512_permutex2var_epi64(v0l[q], idx_lo, v1l[q]));
                            _mm512_storeu_si512(&ctx->V_lo_out[d + 4], _mm512_permutex2var_epi64(v0l[q], idx_hi, v1l[q]));
                            _mm512_storeu_si512(&ctx->V_hi_out[d + 0], _mm512_permutex2var_epi64(v0h[q], idx_lo, v1h[q]));
                            _mm512_storeu_si512(&ctx->V_hi_out[d + 4], _mm512_permutex2var_epi64(v0h[q], idx_hi, v1h[q]));
                            __m512i wl0 = _mm512_xor_si512(w0l[q], wy0l[q]), wh0 = _mm512_xor_si512(w0h[q], wy0h[q]);
                            __m512i wl1 = _mm512_xor_si512(w1l[q], wy1l[q]), wh1 = _mm512_xor_si512(w1h[q], wy1h[q]);
                            __m512i gw0l, gw0h, gw1l, gw1h;
                            gf256_mul_soa_x4(wl0, wh0, gl, gh, &gw0l, &gw0h);
                            gf256_mul_soa_x4(wl1, wh1, gl, gh, &gw1l, &gw1h);
                            size_t dw = 2u * (h + 4u * (uint32_t)q);
                            _mm512_storeu_si512(&ctx->W_lo_out[dw + 0], _mm512_xor_si512(_mm512_loadu_si512(&ctx->W_lo_out[dw + 0]), _mm512_permutex2var_epi64(gw0l, idx_lo, gw1l)));
                            _mm512_storeu_si512(&ctx->W_lo_out[dw + 4], _mm512_xor_si512(_mm512_loadu_si512(&ctx->W_lo_out[dw + 4]), _mm512_permutex2var_epi64(gw0l, idx_hi, gw1l)));
                            _mm512_storeu_si512(&ctx->W_hi_out[dw + 0], _mm512_xor_si512(_mm512_loadu_si512(&ctx->W_hi_out[dw + 0]), _mm512_permutex2var_epi64(gw0h, idx_lo, gw1h)));
                            _mm512_storeu_si512(&ctx->W_hi_out[dw + 4], _mm512_xor_si512(_mm512_loadu_si512(&ctx->W_hi_out[dw + 4]), _mm512_permutex2var_epi64(gw0h, idx_hi, gw1h)));
                        }
                        __m512i ehl = _mm512_load_si512(&ctx->eq_h_lo[h + 4 * q]);
                        __m512i ehh = _mm512_load_si512(&ctx->eq_h_hi[h + 4 * q]);
                        q6_acc_quad_x4(u0l[q], u0h[q], v0l[q], v0h[q], ehl, ehh, &a0);
                        __m512i dul = _mm512_xor_si512(u0l[q], u1l[q]), duh = _mm512_xor_si512(u0h[q], u1h[q]);
                        __m512i dvl = _mm512_xor_si512(v0l[q], v1l[q]), dvh = _mm512_xor_si512(v0h[q], v1h[q]);
                        q6_acc_quad_x4(dul, duh, dvl, dvh, ehl, ehh, &ainf);
                    }
                }
                p1_fe_t w_c = ctx->eq_rem[c];
                r0   = p1_add(r0,   p1_mul(w_c, p1_acc_finish(&a0)));
                rinf = p1_add(rinf, p1_mul(w_c, p1_acc_finish(&ainf)));
            }
            q0   = p1_add(q0,   p1_mul(ctx->gam[r], r0));
            qinf = p1_add(qinf, p1_mul(ctx->gam[r], rinf));
        }
    }
    ctx->p_q0[tid] = q0; ctx->p_qinf[tid] = qinf;
}

typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    const __m512i *eq_psi_lo, *eq_psi_hi;
    p1_fe_t        W_cell[N_ROUNDS][64];
} q6_wcell_ctx_t;

static void q6_wcell_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    q6_wcell_ctx_t *ctx = (q6_wcell_ctx_t *)vctx;
    uint32_t tot = N_ROUNDS * 64u, sp = tot / (uint32_t)nt;
    uint32_t s0 = (uint32_t)tid * sp, s1 = (tid == nt - 1) ? tot : s0 + sp;
    const __m512i v1 = _mm512_set1_epi8(1);
    for (uint32_t s = s0; s < s1; s++) {
        uint32_t r = s >> 6, c = s & 63u;
        const uint8_t *xp = ctx->X_bytes + (size_t)s * X_STRIDE;
        const uint8_t *yp = ctx->Y_bytes + (size_t)s * X_STRIDE;
        __m512i xl = _mm512_setzero_si512(), xh = _mm512_setzero_si512();
        __m512i yl = _mm512_setzero_si512(), yh = _mm512_setzero_si512();
        for (uint32_t h = 0; h < N_HASHES; h += 64) {
            __m512i xb = _mm512_load_si512(xp + h), yb = _mm512_load_si512(yp + h);
            const __m512i *epl = ctx->eq_psi_lo + (h >> 2), *eph = ctx->eq_psi_hi + (h >> 2);
            __m512i vq = _mm512_setzero_si512();
            for (int q = 0; q < 16; q++) {
                __m512i xs = _mm512_shuffle_epi8(xb, vq), ys = _mm512_shuffle_epi8(yb, vq);
                __m512i el = epl[q], eh = eph[q];
                xl = _mm512_xor_si512(xl, _mm512_gf2p8mul_epi8(xs, el));
                xh = _mm512_xor_si512(xh, _mm512_gf2p8mul_epi8(xs, eh));
                yl = _mm512_xor_si512(yl, _mm512_gf2p8mul_epi8(ys, el));
                yh = _mm512_xor_si512(yh, _mm512_gf2p8mul_epi8(ys, eh));
                vq = _mm512_add_epi8(vq, v1);
            }
        }
        p1_fe_t sx = { psi_inv_zmm(xl), psi_inv_zmm(xh) };
        p1_fe_t sy = { psi_inv_zmm(yl), psi_inv_zmm(yh) };
        ctx->W_cell[r][c] = p1_add(p1_mul_base(sx, g_lam), p1_mul_base(sy, g_lami));
    }
}

/* ==================== R6..R18 MATERIALIZED SUFFIX (2.5 MiB U/V + 256 KiB W_agg!) ==================== */
/* ONLY 2 GF(2^256) muls and 0 squarings per round per pair (vs 6 sq + 8 mul in B3 cubic!) */
typedef struct {
    const gf128_t *Ucl, *Uch, *Vcl, *Vch, *Wcl, *Wch;
    gf128_t       *Unl, *Unh, *Vnl, *Vnh, *Wnl, *Wnh;
    const gf128_t *eq_hl, *eq_hh;
    const p1_fe_t *gam; /* 10 */
    p1_fe_t        z_prev;
    uint32_t       cur_h; /* pairs count = cur_h / 2 */
    p1_fe_t        p_q0[MAX_WORKERS], p_qinf[MAX_WORKERS];
} q6_mat_ctx_t;

static void q6_mat_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    q6_mat_ctx_t *ctx = (q6_mat_ctx_t *)vctx;
    uint32_t half = ctx->cur_h >> 1; /* number of hash pairs */
    uint32_t hp = (half + (uint32_t)nt - 1u) / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * hp, p1 = p0 + hp;
    if (p0 > half) p0 = half;
    if (p1 > half) p1 = half;
    p1_fe_t zp = ctx->z_prev;
    __m512i zpl = gf128_bcast_x4(zp.lo), zph = gf128_bcast_x4(zp.hi);
    const __m512i i_even = _mm512_setr_epi64(0,1, 4,5, 8,9, 12,13);
    const __m512i i_odd  = _mm512_setr_epi64(2,3, 6,7, 10,11, 14,15);
    const __m512i i_lo   = _mm512_setr_epi64(0,1, 8,9,   2,3, 10,11);
    const __m512i i_hi   = _mm512_setr_epi64(4,5, 12,13, 6,7, 14,15);

    /* Fold W_agg[2*h] -> W_next[h] and accumulate linear eq_h * W_next(0) into q0! */
    p1_unred_acc_t aw; p1_acc_zero(&aw);
    uint32_t p = p0;
    for (; p + 4u <= p1; p += 4u) {
        __m512i w0l = _mm512_loadu_si512(&ctx->Wcl[4*p + 0]), w1l = _mm512_loadu_si512(&ctx->Wcl[4*p + 4]);
        __m512i w2l = _mm512_loadu_si512(&ctx->Wcl[4*p + 8]), w3l = _mm512_loadu_si512(&ctx->Wcl[4*p + 12]);
        __m512i w0h = _mm512_loadu_si512(&ctx->Wch[4*p + 0]), w1h = _mm512_loadu_si512(&ctx->Wch[4*p + 4]);
        __m512i w2h = _mm512_loadu_si512(&ctx->Wch[4*p + 8]), w3h = _mm512_loadu_si512(&ctx->Wch[4*p + 12]);
        __m512i e0l = _mm512_permutex2var_epi64(w0l, i_even, w1l), o0l = _mm512_permutex2var_epi64(w0l, i_odd, w1l);
        __m512i e0h = _mm512_permutex2var_epi64(w0h, i_even, w1h), o0h = _mm512_permutex2var_epi64(w0h, i_odd, w1h);
        __m512i e1l = _mm512_permutex2var_epi64(w2l, i_even, w3l), o1l = _mm512_permutex2var_epi64(w2l, i_odd, w3l);
        __m512i e1h = _mm512_permutex2var_epi64(w2h, i_even, w3h), o1h = _mm512_permutex2var_epi64(w2h, i_odd, w3h);
        __m512i f0l, f0h, f1l, f1h;
        gf256_mul_soa_x4(_mm512_xor_si512(e0l, o0l), _mm512_xor_si512(e0h, o0h), zpl, zph, &f0l, &f0h);
        gf256_mul_soa_x4(_mm512_xor_si512(e1l, o1l), _mm512_xor_si512(e1h, o1h), zpl, zph, &f1l, &f1h);
        f0l = _mm512_xor_si512(e0l, f0l); f0h = _mm512_xor_si512(e0h, f0h);
        f1l = _mm512_xor_si512(e1l, f1l); f1h = _mm512_xor_si512(e1h, f1h);
        /* f0 = even pairs (h = 2p, 2p+2, 2p+4, 2p+6)? Wait: w0 holds [4p+0..3] = (2p_0, 2p_1, 2p+1_0, 2p+1_1)!
         * So e0l holds [2p_0, 2p+1_0, 2p+2_0, 2p+3_0], o0l holds [2p_1, 2p+1_1, 2p+2_1, 2p+3_1]!
         * Wait: f0 has 4 folded values for indices [2p, 2p+1, 2p+2, 2p+3], and f1 has [2p+4, 2p+5, 2p+6, 2p+7]!
         * Therefore even-index (t=0) values of the NEXT round are EVEN lanes of (f0, f1) -> permutex2var(f0, i_even, f1)! */
        _mm512_storeu_si512(&ctx->Wnl[2*p + 0], f0l); _mm512_storeu_si512(&ctx->Wnl[2*p + 4], f1l);
        _mm512_storeu_si512(&ctx->Wnh[2*p + 0], f0h); _mm512_storeu_si512(&ctx->Wnh[2*p + 4], f1h);
        __m512i wn0l = _mm512_permutex2var_epi64(f0l, i_even, f1l);
        __m512i wn0h = _mm512_permutex2var_epi64(f0h, i_even, f1h);
        __m512i ehl = _mm512_loadu_si512(&ctx->eq_hl[p]), ehh = _mm512_loadu_si512(&ctx->eq_hh[p]);
        q6_acc_lin_x4(wn0l, wn0h, ehl, ehh, &aw);
    }
    p1_fe_t q0 = p1_acc_finish(&aw), qinf = p1_zero();
    for (; p < p1; p++) {
        p1_fe_t a0 = {ctx->Wcl[4*p+0], ctx->Wch[4*p+0]}, a1 = {ctx->Wcl[4*p+1], ctx->Wch[4*p+1]};
        p1_fe_t b0 = {ctx->Wcl[4*p+2], ctx->Wch[4*p+2]}, b1 = {ctx->Wcl[4*p+3], ctx->Wch[4*p+3]};
        p1_fe_t fa = p1_add(a0, p1_mul(zp, p1_add(a0, a1)));
        p1_fe_t fb = p1_add(b0, p1_mul(zp, p1_add(b0, b1)));
        ctx->Wnl[2*p+0]=fa.lo; ctx->Wnh[2*p+0]=fa.hi; ctx->Wnl[2*p+1]=fb.lo; ctx->Wnh[2*p+1]=fb.hi;
        p1_fe_t eh = {ctx->eq_hl[p], ctx->eq_hh[p]};
        q0 = p1_add(q0, p1_mul(eh, fa));
    }

    /* Fold U[r], V[r] and compute ONLY U0*V0 and dU*dV (2 muls, 0 squarings!) */
    size_t stride_in  = (size_t)ctx->cur_h * 2u;
    size_t stride_out = (size_t)ctx->cur_h;
    for (int r = 0; r < N_ROUNDS; r++) {
        const gf128_t *ucl = ctx->Ucl + (size_t)r * stride_in,  *uch = ctx->Uch + (size_t)r * stride_in;
        const gf128_t *vcl = ctx->Vcl + (size_t)r * stride_in,  *vch = ctx->Vch + (size_t)r * stride_in;
        gf128_t       *unl = ctx->Unl + (size_t)r * stride_out, *unh = ctx->Unh + (size_t)r * stride_out;
        gf128_t       *vnl = ctx->Vnl + (size_t)r * stride_out, *vnh = ctx->Vnh + (size_t)r * stride_out;
        p1_unred_acc_t a0, ainf; p1_acc_zero(&a0); p1_acc_zero(&ainf);
        uint32_t j = p0;
        for (; j + 4u <= p1; j += 4u) {
            __m512i u0l=_mm512_loadu_si512(&ucl[4*j+0]), u1l=_mm512_loadu_si512(&ucl[4*j+4]);
            __m512i u2l=_mm512_loadu_si512(&ucl[4*j+8]), u3l=_mm512_loadu_si512(&ucl[4*j+12]);
            __m512i u0h=_mm512_loadu_si512(&uch[4*j+0]), u1h=_mm512_loadu_si512(&uch[4*j+4]);
            __m512i u2h=_mm512_loadu_si512(&uch[4*j+8]), u3h=_mm512_loadu_si512(&uch[4*j+12]);
            __m512i ue0l=_mm512_permutex2var_epi64(u0l,i_even,u1l), uo0l=_mm512_permutex2var_epi64(u0l,i_odd,u1l);
            __m512i ue0h=_mm512_permutex2var_epi64(u0h,i_even,u1h), uo0h=_mm512_permutex2var_epi64(u0h,i_odd,u1h);
            __m512i ue1l=_mm512_permutex2var_epi64(u2l,i_even,u3l), uo1l=_mm512_permutex2var_epi64(u2l,i_odd,u3l);
            __m512i ue1h=_mm512_permutex2var_epi64(u2h,i_even,u3h), uo1h=_mm512_permutex2var_epi64(u2h,i_odd,u3h);
            __m512i uf0l, uf0h, uf1l, uf1h;
            gf256_mul_soa_x4(_mm512_xor_si512(ue0l,uo0l), _mm512_xor_si512(ue0h,uo0h), zpl, zph, &uf0l, &uf0h);
            gf256_mul_soa_x4(_mm512_xor_si512(ue1l,uo1l), _mm512_xor_si512(ue1h,uo1h), zpl, zph, &uf1l, &uf1h);
            uf0l=_mm512_xor_si512(ue0l,uf0l); uf0h=_mm512_xor_si512(ue0h,uf0h);
            uf1l=_mm512_xor_si512(ue1l,uf1l); uf1h=_mm512_xor_si512(ue1h,uf1h);
            _mm512_storeu_si512(&unl[2*j+0], uf0l); _mm512_storeu_si512(&unl[2*j+4], uf1l);
            _mm512_storeu_si512(&unh[2*j+0], uf0h); _mm512_storeu_si512(&unh[2*j+4], uf1h);

            __m512i v0l=_mm512_loadu_si512(&vcl[4*j+0]), v1l=_mm512_loadu_si512(&vcl[4*j+4]);
            __m512i v2l=_mm512_loadu_si512(&vcl[4*j+8]), v3l=_mm512_loadu_si512(&vcl[4*j+12]);
            __m512i v0h=_mm512_loadu_si512(&vch[4*j+0]), v1h=_mm512_loadu_si512(&vch[4*j+4]);
            __m512i v2h=_mm512_loadu_si512(&vch[4*j+8]), v3h=_mm512_loadu_si512(&vch[4*j+12]);
            __m512i ve0l=_mm512_permutex2var_epi64(v0l,i_even,v1l), vo0l=_mm512_permutex2var_epi64(v0l,i_odd,v1l);
            __m512i ve0h=_mm512_permutex2var_epi64(v0h,i_even,v1h), vo0h=_mm512_permutex2var_epi64(v0h,i_odd,v1h);
            __m512i ve1l=_mm512_permutex2var_epi64(v2l,i_even,v3l), vo1l=_mm512_permutex2var_epi64(v2l,i_odd,v3l);
            __m512i ve1h=_mm512_permutex2var_epi64(v2h,i_even,v3h), vo1h=_mm512_permutex2var_epi64(v2h,i_odd,v3h);
            __m512i vf0l, vf0h, vf1l, vf1h;
            gf256_mul_soa_x4(_mm512_xor_si512(ve0l,vo0l), _mm512_xor_si512(ve0h,vo0h), zpl, zph, &vf0l, &vf0h);
            gf256_mul_soa_x4(_mm512_xor_si512(ve1l,vo1l), _mm512_xor_si512(ve1h,vo1h), zpl, zph, &vf1l, &vf1h);
            vf0l=_mm512_xor_si512(ve0l,vf0l); vf0h=_mm512_xor_si512(ve0h,vf0h);
            vf1l=_mm512_xor_si512(ve1l,vf1l); vf1h=_mm512_xor_si512(ve1h,vf1h);
            _mm512_storeu_si512(&vnl[2*j+0], vf0l); _mm512_storeu_si512(&vnl[2*j+4], vf1l);
            _mm512_storeu_si512(&vnh[2*j+0], vf0h); _mm512_storeu_si512(&vnh[2*j+4], vf1h);

            __m512i un0l=_mm512_permutex2var_epi64(uf0l,i_even,uf1l), un1l=_mm512_permutex2var_epi64(uf0l,i_odd,uf1l);
            __m512i un0h=_mm512_permutex2var_epi64(uf0h,i_even,uf1h), un1h=_mm512_permutex2var_epi64(uf0h,i_odd,uf1h);
            __m512i vn0l=_mm512_permutex2var_epi64(vf0l,i_even,vf1l), vn1l=_mm512_permutex2var_epi64(vf0l,i_odd,vf1l);
            __m512i vn0h=_mm512_permutex2var_epi64(vf0h,i_even,vf1h), vn1h=_mm512_permutex2var_epi64(vf0h,i_odd,vf1h);
            __m512i ehl=_mm512_loadu_si512(&ctx->eq_hl[j]), ehh=_mm512_loadu_si512(&ctx->eq_hh[j]);
            q6_acc_quad_x4(un0l, un0h, vn0l, vn0h, ehl, ehh, &a0);
            q6_acc_quad_x4(_mm512_xor_si512(un0l,un1l), _mm512_xor_si512(un0h,un1h),
                           _mm512_xor_si512(vn0l,vn1l), _mm512_xor_si512(vn0h,vn1h), ehl, ehh, &ainf);
        }
        p1_fe_t r0 = p1_acc_finish(&a0), rinf = p1_acc_finish(&ainf);
        for (; j < p1; j++) {
            p1_fe_t u0a={ucl[4*j+0],uch[4*j+0]}, u0b={ucl[4*j+1],uch[4*j+1]};
            p1_fe_t u1a={ucl[4*j+2],uch[4*j+2]}, u1b={ucl[4*j+3],uch[4*j+3]};
            p1_fe_t v0a={vcl[4*j+0],vch[4*j+0]}, v0b={vcl[4*j+1],vch[4*j+1]};
            p1_fe_t v1a={vcl[4*j+2],vch[4*j+2]}, v1b={vcl[4*j+3],vch[4*j+3]};
            p1_fe_t fu0=p1_add(u0a,p1_mul(zp,p1_add(u0a,u0b))), fu1=p1_add(u1a,p1_mul(zp,p1_add(u1a,u1b)));
            p1_fe_t fv0=p1_add(v0a,p1_mul(zp,p1_add(v0a,v0b))), fv1=p1_add(v1a,p1_mul(zp,p1_add(v1a,v1b)));
            unl[2*j+0]=fu0.lo; unh[2*j+0]=fu0.hi; unl[2*j+1]=fu1.lo; unh[2*j+1]=fu1.hi;
            vnl[2*j+0]=fv0.lo; vnh[2*j+0]=fv0.hi; vnl[2*j+1]=fv1.lo; vnh[2*j+1]=fv1.hi;
            p1_fe_t eh={ctx->eq_hl[j],ctx->eq_hh[j]};
            r0   = p1_add(r0,   p1_mul(eh, p1_mul(fu0, fv0)));
            rinf = p1_add(rinf, p1_mul(eh, p1_mul(p1_add(fu0, fu1), p1_add(fv0, fv1))));
        }
        q0   = p1_add(q0,   p1_mul(ctx->gam[r], r0));
        qinf = p1_add(qinf, p1_mul(ctx->gam[r], rinf));
    }
    (void)i_lo; (void)i_hi;
    ctx->p_q0[tid] = q0; ctx->p_qinf[tid] = qinf;
}

/* ==================== PROOF STRUCT, TIMINGS & COMPLETE PROVER ==================== */
typedef struct {
    p1_proof_t base; /* Reuses commit_root, s_partial[128], wsc, t_claim, fsc, fri_roots, F_final, queries! */
    p1_fe_t    q_q0[LOG_ZC], q_qinf[LOG_ZC]; /* ONLY 2 scalars/round (-608 B vs B3 cubic!) */
    p1_fe_t    U_claim[N_ROUNDS], V_claim[N_ROUNDS]; /* Exact 640 B terminal payload! */
} q6_proof_t;

typedef struct {
    double s1_ms, s2_ms, r0_ms, r1_ms, r2_ms, r35_ms, r618_ms, s3a_ms, s4_ms, s5_ms, total_ms;
} q6_timings_t;

typedef struct {
    double v_zc_ms, v_rs_ms, v_fri_ms, v_tot_ms;
} q6_vtimings_t;

static size_t q6_proof_wire_bytes(const q6_proof_t *qpf) {
    /* Identical to p1_proof_wire_bytes minus 19 * 32 = 608 B (deg-2 ZC sends 2 scalars/round instead of 3!) */
    return p1_proof_wire_bytes(&qpf->base) - (size_t)LOG_ZC * sizeof(p1_fe_t);
}

static void q6_prove(
    ccd_pool_t *pool, p1_mem_t *m, gf128_t *W_al, gf128_t *W_ah, gf128_t *W_bl, gf128_t *W_bh,
    int n_queries, int pow_bits, q6_proof_t *qpf, q6_timings_t *tm,
    void (*tamper_fn)(p1_mem_t *m, void *ctx), void *tamper_ctx
) {
    p1_proof_t *pf = &qpf->base;
    pf->n_queries = n_queries; pf->pow_bits = pow_bits; pf->pow_nonce = 0;
    int nt = pool->n_threads;

    /* STAGE 1 & STAGE 2: 100% IDENTICAL TO PHASE 1 B3! */
    double t0 = now_sec();
    p1_wit_ctx_t s1c = { m->inputs, m->X_bytes, m->Y_bytes, { m->polys[0], m->polys[1], m->polys[2] } };
    pool_run(pool, p1_stage1_worker, &s1c);
    if (tamper_fn) tamper_fn(m, tamper_ctx);
    double t1 = now_sec();

    p1_split_ctx_t sp;
    for (int p = 0; p < N_POLYS; p++) sp.polys[p] = m->polys[p];
    for (int c = 0; c < P1_N_CHUNKS; c++) { sp.polys_lo[c] = m->polys_lo[c]; sp.polys_hi[c] = m->polys_hi[c]; }
    pool_run(pool, p1_split_polys_worker, &sp);
    p1_commit_ctx_t cc;
    for (int c = 0; c < P1_N_CHUNKS; c++) { cc.polys_lo[c] = m->polys_lo[c]; cc.polys_hi[c] = m->polys_hi[c]; }
    cc.tree0 = m->tree0; cc.chunk_roots = m->chunk_roots;
    pool_run(pool, p1_commit_worker, &cc);
    for (uint32_t lv = (uint32_t)(P1_N_COSETS >> 1); lv >= 1; lv >>= 1)
        for (uint32_t i = 0; i < lv; i++)
            p1_parent_scalar(m->tree0[2*(lv+i)], m->tree0[2*(lv+i)+1], m->tree0[lv+i]);
    memcpy(pf->commit_root, m->tree0[1], 32);
    double t2 = now_sec();

    /* STAGE 3A: FLAG-FREE QUADRATIC ZEROCHECK INSIDE EXISTING 19-ROUND CELL-AXIS CUBE! */
    qrom_fs_t fs; qrom_fs_init(&fs, "P1-QUAD-CELLAXIS-V1");
    qrom_fs_absorb(&fs, pf->commit_root, 32);
    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = p1_fs_squeeze(&fs, 10u + (uint32_t)k);
    p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam[N_ROUNDS], gp = p1_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam[r] = gp; gp = p1_mul(gp, gamma); }

    for (int d = 0; d <= LOG_HASHES; d++) {
        uint32_t cnt = N_HASHES >> d;
        p1_build_eq_lsb(r_zc + LOG_CELLS + d, LOG_HASHES - d, m->eq_hash_lvl[d]);
        for (uint32_t i = 0; i < cnt; i++) { m->eq_h_lo[d][i] = m->eq_hash_lvl[d][i].lo; m->eq_h_hi[d][i] = m->eq_hash_lvl[d][i].hi; }
    }
    p1_build_eq_psi_4way(m->eq_h_lo[0], N_HASHES, m->eq_psi_lo);
    p1_build_eq_psi_4way(m->eq_h_hi[0], N_HASHES, m->eq_psi_hi);
    double tr0_0 = now_sec();

    { /* R0 GF8 (1 pass, 3 accs!) */
        p1_fe_t eq_c[32]; p1_build_eq_lsb(r_zc + 1, 5, eq_c);
        q6_r0_ctx_t rc = { m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, eq_c, gam };
        pool_run(pool, q6_r0_worker, &rc);
        p1_fe_t q0 = p1_zero(), qinf = p1_zero();
        for (int t = 0; t < nt; t++) { q0 = p1_add(q0, rc.p_q0[t]); qinf = p1_add(qinf, rc.p_qinf[t]); }
        qpf->q_q0[0] = q0; qpf->q_qinf[0] = qinf;
        p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg)); z_zc[0] = p1_fs_squeeze(&fs, 100);
    }
    double tr1_0 = now_sec();

    { /* R1 GF8 (1 pass, 12 accs!) */
        p1_fe_t eq_c[16]; p1_build_eq_lsb(r_zc + 2, 4, eq_c);
        q6_r1_ctx_t rc = { m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, eq_c, gam, z_zc[0] };
        pool_run(pool, q6_r1_worker, &rc);
        p1_fe_t q0 = p1_zero(), qinf = p1_zero();
        for (int t = 0; t < nt; t++) { q0 = p1_add(q0, rc.p_q0[t]); qinf = p1_add(qinf, rc.p_qinf[t]); }
        qpf->q_q0[1] = q0; qpf->q_qinf[1] = qinf;
        p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg)); z_zc[1] = p1_fs_squeeze(&fs, 101);
    }
    /* Precompute linear W_cell[10][64] = sum_h eq_h[h]*(lam*X + lami*Y) ONCE via VGF2P8MULB (~0.05 ms)! */
    q6_wcell_ctx_t wcc = { m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi };
    pool_run(pool, q6_wcell_worker, &wcc);
    double tr2_0 = now_sec(), tr3_0 = tr2_0;

    /* R2..R5: Streaming VPSHUFB fold (U, V only for R2..R4; W_0 from W_cell in <2 us!) */
    for (int rk = 2; rk <= 5; rk++) {
        if (rk == 3) tr3_0 = now_sec();
        int K = 1 << rk, n_pairs = 1 << (5 - rk);
        p1_fe_t eq_fold[32], eq_rem[16]; gf128_t ef_l[32], ef_h[32];
        p1_build_eq_lsb(z_zc, rk, eq_fold);
        for (int k = 0; k < K; k++) { ef_l[k] = eq_fold[k].lo; ef_h[k] = eq_fold[k].hi; }
        if (rk < 5) p1_build_eq_lsb(r_zc + rk + 1, 5 - rk, eq_rem); else eq_rem[0] = p1_one();
        q6_stream_ctx_t sc __attribute__((aligned(64)));
        sc.X_bytes = m->X_bytes; sc.Y_bytes = m->Y_bytes;
        sc.eq_h_lo = m->eq_h_lo[0]; sc.eq_h_hi = m->eq_h_hi[0];
        sc.eq_rem = eq_rem; sc.gam = gam; sc.rk = rk;
        sc.U_lo_out = (rk == 5) ? m->X_al : NULL; sc.U_hi_out = (rk == 5) ? m->X_ah : NULL;
        sc.V_lo_out = (rk == 5) ? m->Y_al : NULL; sc.V_hi_out = (rk == 5) ? m->Y_ah : NULL;
        sc.W_lo_out = (rk == 5) ? W_al    : NULL; sc.W_hi_out = (rk == 5) ? W_ah    : NULL;
        q6_build_vpshufb_map_lut(ef_l, K, g_map_U, sc.lutU_ll, sc.lutU_hl);
        q6_build_vpshufb_map_lut(ef_h, K, g_map_U, sc.lutU_lh, sc.lutU_hh);
        q6_build_vpshufb_map_lut(ef_l, K, g_map_V, sc.lutV_ll, sc.lutV_hl);
        q6_build_vpshufb_map_lut(ef_h, K, g_map_V, sc.lutV_lh, sc.lutV_hh);
        if (rk == 5) {
            q6_build_vpshufb_map_lut(ef_l, K, g_map_Wx, sc.lutWx_ll, sc.lutWx_hl);
            q6_build_vpshufb_map_lut(ef_h, K, g_map_Wx, sc.lutWx_lh, sc.lutWx_hh);
            q6_build_vpshufb_map_lut(ef_l, K, g_map_Wy, sc.lutWy_ll, sc.lutWy_hl);
            q6_build_vpshufb_map_lut(ef_h, K, g_map_Wy, sc.lutWy_lh, sc.lutWy_hh);
        }
        pool_run(pool, q6_stream_worker, &sc);
        p1_fe_t q0 = p1_zero(), qinf = p1_zero();
        for (int t = 0; t < nt; t++) { q0 = p1_add(q0, sc.p_q0[t]); qinf = p1_add(qinf, sc.p_qinf[t]); }
        /* Add exact linear W_0 contribution to q0 from W_cell[10][64] (<2 microseconds!) */
        for (int r = 0; r < N_ROUNDS; r++) {
            p1_fe_t wr0 = p1_zero();
            for (int c = 0; c < n_pairs; c++) {
                p1_fe_t wc = p1_zero();
                int base = (2 * c) * K;
                for (int k = 0; k < K; k++) wc = p1_add(wc, p1_mul(eq_fold[k], wcc.W_cell[r][base + k]));
                wr0 = p1_add(wr0, p1_mul(eq_rem[c], wc));
            }
            q0 = p1_add(q0, p1_mul(gam[r], wr0));
        }
        qpf->q_q0[rk] = q0; qpf->q_qinf[rk] = qinf;
        p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg)); z_zc[rk] = p1_fs_squeeze(&fs, 100u + (uint32_t)rk);
    }
    double tr6_0 = now_sec();

    /* R6..R18: Materialized Hash-Axis Suffix (2.5 MiB U/V + 256 KiB W_agg) */
    gf128_t *Ucl = m->X_al, *Uch = m->X_ah, *Vcl = m->Y_al, *Vch = m->Y_ah, *Wcl = W_al, *Wch = W_ah;
    gf128_t *Unl = m->X_bl, *Unh = m->X_bh, *Vnl = m->Y_bl, *Vnh = m->Y_bh, *Wnl = W_bl, *Wnh = W_bh;
    uint32_t cur_h = N_HASHES << 1;
    for (int rk = 6; rk < LOG_ZC; rk++) {
        cur_h >>= 1;
        int d = rk - LOG_CELLS + 1;
        q6_mat_ctx_t mc = { Ucl, Uch, Vcl, Vch, Wcl, Wch, Unl, Unh, Vnl, Vnh, Wnl, Wnh,
                            m->eq_h_lo[d], m->eq_h_hi[d], gam, z_zc[rk - 1], cur_h };
        p1_fe_t q0 = p1_zero(), qinf = p1_zero();
        if (cur_h >= (uint32_t)(nt * 8)) {
            pool_run(pool, q6_mat_worker, &mc);
            for (int t = 0; t < nt; t++) { q0 = p1_add(q0, mc.p_q0[t]); qinf = p1_add(qinf, mc.p_qinf[t]); }
        } else { q6_mat_worker(0, 1, &mc, NULL); q0 = mc.p_q0[0]; qinf = mc.p_qinf[0]; }
        qpf->q_q0[rk] = q0; qpf->q_qinf[rk] = qinf;
        p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg)); z_zc[rk] = p1_fs_squeeze(&fs, 100u + (uint32_t)rk);
        gf128_t *t;
        t=Ucl; Ucl=Unl; Unl=t; t=Uch; Uch=Unh; Unh=t;
        t=Vcl; Vcl=Vnl; Vnl=t; t=Vch; Vch=Vnh; Vnh=t;
        t=Wcl; Wcl=Wnl; Wnl=t; t=Wch; Wch=Wnh; Wnh=t;
    }
    /* Terminal 640-byte payload: U_claim[10] + V_claim[10] (W_agg derived by verifier!) */
    for (int r = 0; r < N_ROUNDS; r++) {
        p1_fe_t u0 = {Ucl[2*r], Uch[2*r]}, u1 = {Ucl[2*r+1], Uch[2*r+1]};
        p1_fe_t v0 = {Vcl[2*r], Vch[2*r]}, v1 = {Vcl[2*r+1], Vch[2*r+1]};
        qpf->U_claim[r] = p1_add(u0, p1_mul(z_zc[LOG_ZC - 1], p1_add(u0, u1)));
        qpf->V_claim[r] = p1_add(v0, p1_mul(z_zc[LOG_ZC - 1], p1_add(v0, v1)));
    }
    qrom_fs_absorb(&fs, qpf->U_claim, sizeof(qpf->U_claim));
    qrom_fs_absorb(&fs, qpf->V_claim, sizeof(qpf->V_claim));
    double t3a = now_sec();

    /* STAGE 4: EXISTING UNMODIFIED RING-SWITCH O1 + O2 + WSC (ZERO EXTRA PARTIALS!) */
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t a1[12], a2[12], d1[12], d2[12], wx1[N_ROUNDS], wx2[N_ROUNDS], eta_pow[22];
    q6_compute_quad_wiring_coeffs(eta, gam, a1, a2, d1, d2, wx1, wx2, eta_pow);
    p1_fe_t eq_c[64], W_mix[64], W_mix2[64];
    p1_build_eq_lsb(z_zc, LOG_CELLS, eq_c);
    q6_compute_grostl_wmix_pair(eq_c, W_mix, W_mix2);

    p1_fe_t W_state[12][512];
    for (int st = 0; st < 12; st++) {
        for (int c = 0; c < 64; c++) {
            p1_fe_t c1a1 = p1_mul(a1[st], eq_c[c]);
            p1_fe_t c1a2 = p1_mul(a2[st], eq_c[c]);
            p1_fe_t c2d1 = p1_mul(d1[st], W_mix[c]);
            p1_fe_t c2d2 = p1_mul(d2[st], W_mix2[c]);
            for (int b = 0; b < 8; b++) {
                p1_fe_t t1v = p1_add(p1_mul_base(c1a1, IOTA16_BASIS[b]), p1_mul_base(c1a2, g_b1_sq[b]));
                p1_fe_t t2v = p1_add(p1_mul_base(c2d1, g_omega_tilde[b]), p1_mul_base(c2d2, g_b2_sq[b]));
                W_state[st][8 * c + b] = p1_add(t1v, t2v);
            }
        }
    }
    p1_fe_t eq_hi[P1_N_HH];
    p1_build_eq_lsb(z_zc + LOG_CELLS + 7, P1_LOG_HH, eq_hi);

    gf128_t W_sx[12 * 512];
    for (int i = 0; i < 12 * 512; i++) {
        m->Wp_l[i] = W_state[i / 512][i % 512].lo;
        m->Wp_h[i] = W_state[i / 512][i % 512].hi;
        W_sx[i]    = gf128_add(m->Wp_l[i], m->Wp_h[i]);
    }
    gf128_t eh_l[P1_N_HH], eh_h[P1_N_HH], eh_x[P1_N_HH];
    for (uint32_t i = 0; i < P1_N_HH; i++) { eh_l[i] = eq_hi[i].lo; eh_h[i] = eq_hi[i].hi; eh_x[i] = gf128_add(eh_l[i], eh_h[i]); }
    p1_o1_ctx_t o1c;
    for (int p = 0; p < N_POLYS; p++) o1c.polys[p] = m->polys[p];
    gf128_t s_p0[128], s_p1[128], s_px[128];
    memset(s_p0, 0, sizeof(s_p0)); memset(s_p1, 0, sizeof(s_p1)); memset(s_px, 0, sizeof(s_px));
    o1c.W_state = m->Wp_l; o1c.eq_hi = eh_l; pool_run(pool, p1_o1_worker, &o1c);
    for (int t = 0; t < nt; t++) for (int u = 0; u < 128; u++) s_p0[u] = gf128_add(s_p0[u], o1c.partial_s[t][u]);
    o1c.W_state = m->Wp_h; o1c.eq_hi = eh_h; pool_run(pool, p1_o1_worker, &o1c);
    for (int t = 0; t < nt; t++) for (int u = 0; u < 128; u++) s_p1[u] = gf128_add(s_p1[u], o1c.partial_s[t][u]);
    o1c.W_state = W_sx;    o1c.eq_hi = eh_x; pool_run(pool, p1_o1_worker, &o1c);
    for (int t = 0; t < nt; t++) for (int u = 0; u < 128; u++) s_px[u] = gf128_add(s_px[u], o1c.partial_s[t][u]);
    for (int u = 0; u < 128; u++) {
        gf128_t p1y = gf128_mul(s_p1[u], g_gf256_tau);
        pf->s_partial[u].lo = gf128_add(s_p0[u], p1y);
        pf->s_partial[u].hi = gf128_add(s_px[u], s_p0[u]);
    }
    qrom_fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));

    /* Exact same O2 + WSC using unmodified p1_o2_worker and p1_sc_worker! */
    p1_fe_t alpha = p1_fs_squeeze(&fs, 210);
    p1_build_frob_lut(alpha, m->fb);
    p1_o2_ctx_t o2 = {
        { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, eq_hi, m->fb,
        { m->Tl_a[0], m->Tl_a[1], m->Tl_a[2] }, { m->El_a[0], m->El_a[1], m->El_a[2] }, { m->Eh_a[0], m->Eh_a[1], m->Eh_a[2] }
    };
    pool_run(pool, p1_o2_worker, &o2);
    p1_fe_t s0 = p1_zero(), s1 = p1_zero(), s2 = p1_zero();
    for (int t = 0; t < nt; t++) { s0 = p1_add(s0, o2.p_s0[t]); s1 = p1_add(s1, o2.p_s1[t]); s2 = p1_add(s2, o2.p_s2[t]); }
    pf->wsc_s0[0] = s0; pf->wsc_s1[0] = s1; pf->wsc_s2[0] = s2;
    p1_fe_t z_open[LOG_OUTER];
    { p1_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg)); z_open[0] = p1_fs_squeeze(&fs, 300); }

    gf128_t *Tcl[3] = { m->Tl_a[0], m->Tl_a[1], m->Tl_a[2] }, *Tch[3] = { m->Th_a[0], m->Th_a[1], m->Th_a[2] };
    gf128_t *Tnl[3] = { m->Tl_b[0], m->Tl_b[1], m->Tl_b[2] }, *Tnh[3] = { m->Th_b[0], m->Th_b[1], m->Th_b[2] };
    gf128_t *Ecl[3] = { m->El_a[0], m->El_a[1], m->El_a[2] }, *Ech[3] = { m->Eh_a[0], m->Eh_a[1], m->Eh_a[2] };
    gf128_t *Enl[3] = { m->El_b[0], m->El_b[1], m->El_b[2] }, *Enh[3] = { m->Eh_b[0], m->Eh_b[1], m->Eh_b[2] };
    uint32_t cur_n = N_OUTER;
    for (int r = 1; r < LOG_OUTER; r++) {
        cur_n >>= 1;
        gf128_t *Tdl[3] = { (r == LOG_INTERLEAVE) ? m->T_row_l[0] : Tnl[0], (r == LOG_INTERLEAVE) ? m->T_row_l[1] : Tnl[1], (r == LOG_INTERLEAVE) ? m->T_row_l[2] : Tnl[2] };
        gf128_t *Tdh[3] = { (r == LOG_INTERLEAVE) ? m->T_row_h[0] : Tnh[0], (r == LOG_INTERLEAVE) ? m->T_row_h[1] : Tnh[1], (r == LOG_INTERLEAVE) ? m->T_row_h[2] : Tnh[2] };
        p1_sc_ctx_t sc = { .n_polys = N_POLYS, .t_is_base = (r == 1), .n_out = cur_n, .ch = z_open[r - 1] };
        for (int p = 0; p < N_POLYS; p++) {
            sc.T_lo_in[p]=Tcl[p]; sc.T_hi_in[p]=Tch[p]; sc.E_lo_in[p]=Ecl[p]; sc.E_hi_in[p]=Ech[p];
            sc.T_lo_out[p]=Tdl[p]; sc.T_hi_out[p]=Tdh[p]; sc.E_lo_out[p]=Enl[p]; sc.E_hi_out[p]=Enh[p];
        }
        s0=s1=s2=p1_zero();
        if (cur_n >= (uint32_t)(nt * 8)) {
            pool_run(pool, p1_sc_worker, &sc);
            for (int t = 0; t < nt; t++) { s0 = p1_add(s0, sc.p_s0[t]); s1 = p1_add(s1, sc.p_s1[t]); s2 = p1_add(s2, sc.p_s2[t]); }
        } else { p1_sc_worker(0, 1, &sc, NULL); s0 = sc.p_s0[0]; s1 = sc.p_s1[0]; s2 = sc.p_s2[0]; }
        pf->wsc_s0[r]=s0; pf->wsc_s1[r]=s1; pf->wsc_s2[r]=s2;
        p1_fe_t msg[3]={s0,s1,s2}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_open[r]=p1_fs_squeeze(&fs,300u+(uint32_t)r);
        for (int p = 0; p < N_POLYS; p++) {
            if (r == LOG_INTERLEAVE)          { Tcl[p]=m->T_row_l[p]; Tch[p]=m->T_row_h[p]; Tnl[p]=m->Tl_a[p]; Tnh[p]=m->Th_a[p]; }
            else if (r == LOG_INTERLEAVE + 1) { Tcl[p]=m->Tl_a[p];    Tch[p]=m->Th_a[p];    Tnl[p]=m->Tl_b[p]; Tnh[p]=m->Th_b[p]; }
            else                              { gf128_t *t; t=Tcl[p]; Tcl[p]=Tnl[p]; Tnl[p]=t; t=Tch[p]; Tch[p]=Tnh[p]; Tnh[p]=t; }
            gf128_t *et; et=Ecl[p]; Ecl[p]=Enl[p]; Enl[p]=et; et=Ech[p]; Ech[p]=Enh[p]; Enh[p]=et;
        }
    }
    for (int p = 0; p < N_POLYS; p++) {
        p1_fe_t t0v = { Tcl[p][0], Tch[p][0] }, t1v = { Tcl[p][1], Tch[p][1] };
        pf->t_claim[p] = p1_add(t0v, p1_mul(z_open[LOG_OUTER - 1], p1_add(t0v, t1v)));
    }
    qrom_fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    double t4 = now_sec();

    /* STAGE 5: 100% IDENTICAL FRI-4 + PoW + 156 MERKLE QUERIES! */
    p1_fe_t lam = p1_fs_squeeze(&fs, 400), lam2 = p1_sq(lam);
    p1_fe_t *eq_col = (p1_fe_t *)p1_alloc64((size_t)N_K * sizeof(p1_fe_t));
    p1_build_eq_lsb(z_open + LOG_INTERLEAVE, LOG_K, eq_col);
    s0 = s1 = s2 = p1_zero();
    for (uint32_t j = 0; j < N_K; j += 2) {
        p1_fe_t tv[2], ev[2];
        for (uint32_t s = 0; s < 2; s++) {
            uint32_t i = j + s;
            p1_fe_t p0v = { m->T_row_l[0][i], m->T_row_h[0][i] };
            p1_fe_t p1v = { m->T_row_l[1][i], m->T_row_h[1][i] };
            p1_fe_t p2v = { m->T_row_l[2][i], m->T_row_h[2][i] };
            tv[s] = p1_add(p0v, p1_add(p1_mul(lam, p1v), p1_mul(lam2, p2v)));
            ev[s] = eq_col[i];
            m->Tfl_a[i] = tv[s].lo; m->Tfh_a[i] = tv[s].hi; m->Efl_a[i] = ev[s].lo; m->Efh_a[i] = ev[s].hi;
        }
        s0 = p1_add(s0, p1_mul(tv[0], ev[0]));
        s1 = p1_add(s1, p1_mul(tv[1], ev[1]));
        s2 = p1_add(s2, p1_mul(p1_add(tv[0], tv[1]), p1_add(ev[0], ev[1])));
    }
    free(eq_col);
    pf->fsc_s0[0] = s0; pf->fsc_s1[0] = s1; pf->fsc_s2[0] = s2;

    p1_f0_ntt_ctx_t fc = { m->Tfl_a, m->Tfh_a, m->F_buf[0] };
    pool_run(pool, p1_f0_ntt_worker, &fc);

    gf128_t *Tfcl = m->Tfl_a, *Tfch = m->Tfh_a, *Tfnl = m->Tfl_b, *Tfnh = m->Tfh_b;
    gf128_t *Efcl = m->Efl_a, *Efch = m->Efh_a, *Efnl = m->Efl_b, *Efnh = m->Efh_b;
    uint32_t fcur = N_K;
    int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        p1_fe_t msg[3] = { pf->fsc_s0[i], pf->fsc_s1[i], pf->fsc_s2[i] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        p1_fe_t zi = p1_fs_squeeze(&fs, 500u + (uint32_t)i);
        uint32_t f_nout = N_RS >> (i + 1);
        p1_fri_fold_ctx_t ffc = { m->F_buf[i], m->F_buf[i + 1], f_nout, i, zi };
        if (f_nout >= (uint32_t)(nt * 16)) pool_run(pool, p1_fri_fold_worker, &ffc);
        else                               p1_fri_fold_worker(0, 1, &ffc, NULL);

        if ((i % 2 == 0) && fri_r < FRI_COMMIT_ROUNDS) {
            uint32_t nl = f_nout >> 2;
            p1_fri_mc_ctx_t mc = { m->F_buf[i + 1], m->fri_trees[fri_r], nl };
            pool_run(pool, p1_fri_mc_worker, &mc);
            for (uint32_t lv = (uint32_t)(nt >> 1); lv >= 1; lv >>= 1)
                for (uint32_t k = 0; k < lv; k++)
                    p1_parent_scalar(m->fri_trees[fri_r][2*(lv+k)], m->fri_trees[fri_r][2*(lv+k)+1], m->fri_trees[fri_r][lv+k]);
            memcpy(pf->fri_roots[fri_r], m->fri_trees[fri_r][1], 32);
            qrom_fs_absorb(&fs, pf->fri_roots[fri_r], 32);
            fri_r++;
        }
        if (i + 1 < LOG_K) {
            fcur >>= 1;
            p1_sc_ctx_t sc = { .T_lo_in = { Tfcl }, .T_hi_in = { Tfch }, .E_lo_in = { Efcl }, .E_hi_in = { Efch },
                               .T_lo_out = { Tfnl }, .T_hi_out = { Tfnh }, .E_lo_out = { Efnl }, .E_hi_out = { Efnh },
                               .n_polys = 1, .t_is_base = 0, .n_out = fcur, .ch = zi };
            s0 = s1 = s2 = p1_zero();
            if (fcur >= (uint32_t)(nt * 8)) {
                pool_run(pool, p1_sc_worker, &sc);
                for (int t = 0; t < nt; t++) { s0 = p1_add(s0, sc.p_s0[t]); s1 = p1_add(s1, sc.p_s1[t]); s2 = p1_add(s2, sc.p_s2[t]); }
            } else { p1_sc_worker(0, 1, &sc, NULL); s0 = sc.p_s0[0]; s1 = sc.p_s1[0]; s2 = sc.p_s2[0]; }
            pf->fsc_s0[i + 1] = s0; pf->fsc_s1[i + 1] = s1; pf->fsc_s2[i + 1] = s2;
            gf128_t *t; t = Tfcl; Tfcl = Tfnl; Tfnl = t; t = Efcl; Efcl = Efnl; Efnl = t;
            t = Tfch; Tfch = Tfnh; Tfnh = t; t = Efch; Efch = Efnh; Efnh = t;
        }
    }
    memcpy(pf->F_final, m->F_buf[9], sizeof(pf->F_final));
    qrom_fs_absorb(&fs, pf->F_final, sizeof(pf->F_final));

    if (pow_bits > 0) {
        p1_pow_ctx_t pc; memcpy(pc.fs_rate, fs.st, 32); pc.pow_bits = pow_bits;
        atomic_store(&pc.found, 0); pc.winner_nonce = 0;
        pool_run(pool, p1_pow_worker, &pc);
        pf->pow_nonce = pc.winner_nonce;
        qrom_fs_absorb(&fs, &pf->pow_nonce, sizeof(uint64_t));
    } else pf->pow_nonce = 0;

    for (int q = 0; q < n_queries; q++) {
        uint32_t idx = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        pf->queries[q].leaf_idx0 = idx;
        uint32_t node = N_LEAVES0 + idx;
        for (int d = 0; d < LOG_RS - 1; d++) { memcpy(pf->queries[q].path0[d], m->tree0[node ^ 1u], 32); node >>= 1; }
        uint32_t cur_idx = idx;
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = cur_idx >> 2;
            memcpy(pf->queries[q].fri_leaf[r], &m->F_buf[2*r + 1][4u * grp], 4 * sizeof(p1_fe_t));
            uint32_t fn = P1_FRI_N_LEAVES[r] + grp;
            for (int d = 0; d < P1_FRI_DEPTH[r]; d++) { memcpy(pf->queries[q].fri_path[r][d], m->fri_trees[r][fn ^ 1u], 32); fn >>= 1; }
            cur_idx = grp;
        }
    }
    p1_qeval_ctx_t qe;
    for (int c = 0; c < P1_N_CHUNKS; c++) { qe.polys_lo[c] = m->polys_lo[c]; qe.polys_hi[c] = m->polys_hi[c]; }
    qe.pf = pf;
    pool_run(pool, p1_qeval_worker, &qe);
    double t5 = now_sec();
    if (tm) {
        tm->s1_ms   = (t1 - t0) * 1e3;
        tm->s2_ms   = (t2 - t1) * 1e3;
        tm->r0_ms   = (tr1_0 - tr0_0) * 1e3;
        tm->r1_ms   = (tr2_0 - tr1_0) * 1e3;
        tm->r2_ms   = (tr3_0 - tr2_0) * 1e3;
        tm->r35_ms  = (tr6_0 - tr3_0) * 1e3;
        tm->r618_ms = (t3a - tr6_0) * 1e3;
        tm->s3a_ms  = (t3a - t2) * 1e3;
        tm->s4_ms   = (t4 - t3a) * 1e3;
        tm->s5_ms   = (t5 - t4) * 1e3;
        tm->total_ms= (t5 - t0) * 1e3;
    }
}

/* ==================== COMPLETE 1-CORE END-TO-END VERIFIER ==================== */
static int q6_verify(const q6_proof_t *qpf, int *err_code, q6_vtimings_t *vt) {
    double tv0 = now_sec();
    const p1_proof_t *pf = &qpf->base;
    qrom_fs_t fs; qrom_fs_init(&fs, "P1-QUAD-CELLAXIS-V1");
    qrom_fs_absorb(&fs, pf->commit_root, 32);

    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = p1_fs_squeeze(&fs, 10u + (uint32_t)k);
    p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam[N_ROUNDS], gp = p1_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam[r] = gp; gp = p1_mul(gp, gamma); }

    p1_fe_t claim = p1_zero();
    for (int rk = 0; rk < LOG_ZC; rk++) {
        p1_fe_t q0 = qpf->q_q0[rk], qinf = qpf->q_qinf[rk];
        if (p1_eq(r_zc[rk], p1_zero())) { *err_code = 20; return 0; }
        p1_fe_t q1 = p1_mul(p1_add(claim, p1_mul(p1_add(p1_one(), r_zc[rk]), q0)), p1_inv(r_zc[rk]));
        if (rk == 0 && (!p1_eq(q0, p1_zero()) || !p1_eq(q1, p1_zero()))) { *err_code = 1; return 0; }
        p1_fe_t msg[2] = { q0, qinf };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[rk] = p1_fs_squeeze(&fs, 100u + (uint32_t)rk);
        p1_fe_t z = z_zc[rk], z2_z = p1_add(p1_sq(z), z);
        claim = p1_add(p1_add(p1_mul(p1_add(p1_one(), z), q0), p1_mul(z, q1)), p1_mul(z2_z, qinf));
    }
    /* Derive W_agg_claim directly from terminal zerocheck claim c! */
    p1_fe_t uv_sum = p1_zero();
    for (int r = 0; r < N_ROUNDS; r++) uv_sum = p1_add(uv_sum, p1_mul(gam[r], p1_mul(qpf->U_claim[r], qpf->V_claim[r])));
    p1_fe_t W_agg_claim = p1_add(claim, uv_sum);
    qrom_fs_absorb(&fs, qpf->U_claim, sizeof(qpf->U_claim));
    qrom_fs_absorb(&fs, qpf->V_claim, sizeof(qpf->V_claim));
    double tv1 = now_sec();

    /* Stage 4: Single-partial Ring-Switch verification with squared MixBytes weights! */
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t a1[12], a2[12], d1[12], d2[12], wx1[N_ROUNDS], wx2[N_ROUNDS], eta_pow[22];
    q6_compute_quad_wiring_coeffs(eta, gam, a1, a2, d1, d2, wx1, wx2, eta_pow);
    p1_fe_t eq_c[64], W_mix[64], W_mix2[64];
    p1_build_eq_lsb(z_zc, LOG_CELLS, eq_c);
    q6_compute_grostl_wmix_pair(eq_c, W_mix, W_mix2);

    p1_fe_t y_exp = p1_mul(eta_pow[20], W_agg_claim);
    for (int r = 0; r < N_ROUNDS; r++) {
        y_exp = p1_add(y_exp, p1_mul(eta_pow[r],      qpf->U_claim[r]));
        y_exp = p1_add(y_exp, p1_mul(eta_pow[10 + r], qpf->V_claim[r]));
        p1_fe_t rcp1 = p1_zero(), rcp2 = p1_zero();
        for (int col = 0; col < 8; col++) {
            gf128_t rc1 = iota8_gf128((uint8_t)((col << 4) ^ r));
            gf128_t rc2 = gf128_sq(rc1);
            rcp1 = p1_add(rcp1, p1_mul_base(eq_c[8 * col], rc1));
            rcp2 = p1_add(rcp2, p1_mul_base(eq_c[8 * col], rc2));
        }
        if (r > 0) { rcp1 = p1_add(rcp1, p1_from_base(g_a5_1)); rcp2 = p1_add(rcp2, p1_from_base(g_a5_2)); }
        y_exp = p1_add(y_exp, p1_add(p1_mul(wx1[r], rcp1), p1_mul(wx2[r], rcp2)));
    }
    y_exp = p1_add(y_exp, p1_mul(eta_pow[21], p1_from_base(g_a5_1)));

    p1_fe_t eq_lo[128]; p1_build_eq_lsb(z_zc + LOG_CELLS, 7, eq_lo);
    p1_fe_t y_got = p1_zero();
    for (int u = 0; u < 128; u++) y_got = p1_add(y_got, p1_mul(eq_lo[u], pf->s_partial[u]));
    if (!p1_eq(y_got, y_exp)) { *err_code = 3; return 0; }
    qrom_fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));

    p1_fe_t alpha = p1_fs_squeeze(&fs, 210);
    p1_fe_t c_frob[256], cf = p1_one();
    for (int k = 0; k < 256; k++) { c_frob[k] = cf; cf = p1_mul(cf, alpha); }
    p1_fe_t wsc_claim = p1_zero();
    for (int u = 0; u < 128; u++) {
        p1_fe_t su = pf->s_partial[u], phi_su = p1_zero();
        for (int k = 0; k < 256; k++) { phi_su = p1_add(phi_su, p1_mul(c_frob[k], su)); su = p1_sq(su); }
        wsc_claim = p1_add(wsc_claim, p1_mul_base(phi_su, g_beta[u]));
    }
    p1_fe_t z_open[LOG_OUTER];
    for (int r = 0; r < LOG_OUTER; r++) {
        if (!p1_eq(p1_add(pf->wsc_s0[r], pf->wsc_s1[r]), wsc_claim)) { *err_code = 4; return 0; }
        p1_fe_t msg[3] = { pf->wsc_s0[r], pf->wsc_s1[r], pf->wsc_s2[r] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_open[r] = p1_fs_squeeze(&fs, 300u + (uint32_t)r);
        p1_fe_t z = z_open[r];
        wsc_claim = p1_add(pf->wsc_s0[r], p1_add(p1_mul(z, p1_add(wsc_claim, pf->wsc_s2[r])), p1_mul(p1_sq(z), pf->wsc_s2[r])));
    }

    /* Succinct Frobenius Verifier evaluation of E_tilde_m(z_open) with 4 rank-1 terms (A1, A2, D1, D2)! */
    p1_fe_t eq_b[8], eq_oc[64], eq_s[4];
    p1_build_eq_lsb(z_open, 3, eq_b); p1_build_eq_lsb(z_open + 3, 6, eq_oc); p1_build_eq_lsb(z_open + 9, 2, eq_s);
    p1_fe_t a1_c[12], a2_c[12], d1_c[12], d2_c[12], b1_c[8], b1s_c[8], b2_c[8], b2s_c[8];
    p1_fe_t wm1_c[64], wm2_c[64], zc_c[6], zh_c[P1_LOG_HH];
    memcpy(a1_c, a1, sizeof(a1_c)); memcpy(a2_c, a2, sizeof(a2_c));
    memcpy(d1_c, d1, sizeof(d1_c)); memcpy(d2_c, d2, sizeof(d2_c));
    for (int b = 0; b < 8; b++) {
        b1_c[b]  = p1_from_base(IOTA16_BASIS[b]); b1s_c[b] = p1_from_base(g_b1_sq[b]);
        b2_c[b]  = p1_from_base(g_omega_tilde[b]); b2s_c[b] = p1_from_base(g_b2_sq[b]);
    }
    memcpy(wm1_c, W_mix, sizeof(wm1_c)); memcpy(wm2_c, W_mix2, sizeof(wm2_c));
    for (int j = 0; j < 6; j++) zc_c[j] = z_zc[j];
    for (int j = 0; j < P1_LOG_HH; j++) zh_c[j] = z_zc[LOG_CELLS + 7 + j];

    p1_fe_t E_eval[N_POLYS] = { p1_zero(), p1_zero(), p1_zero() };
    for (int k = 0; k < 256; k++) {
        p1_fe_t eq_hh = p1_one();
        for (int j = 0; j < P1_LOG_HH; j++) eq_hh = p1_mul(eq_hh, p1_add(p1_one(), p1_add(zh_c[j], z_open[11 + j])));
        p1_fe_t C1 = p1_one();
        for (int j = 0; j < 6; j++) C1 = p1_mul(C1, p1_add(p1_one(), p1_add(zc_c[j], z_open[3 + j])));
        p1_fe_t C2 = p1_zero(), C2s = p1_zero();
        for (int c = 0; c < 64; c++) {
            C2  = p1_add(C2,  p1_mul(eq_oc[c], wm1_c[c]));
            C2s = p1_add(C2s, p1_mul(eq_oc[c], wm2_c[c]));
        }
        p1_fe_t B1 = p1_zero(), B1s = p1_zero(), B2 = p1_zero(), B2s = p1_zero();
        for (int b = 0; b < 8; b++) {
            B1  = p1_add(B1,  p1_mul(eq_b[b], b1_c[b]));
            B1s = p1_add(B1s, p1_mul(eq_b[b], b1s_c[b]));
            B2  = p1_add(B2,  p1_mul(eq_b[b], b2_c[b]));
            B2s = p1_add(B2s, p1_mul(eq_b[b], b2s_c[b]));
        }
        p1_fe_t ck = p1_mul(c_frob[k], eq_hh);
        p1_fe_t BC1  = p1_mul(ck, p1_mul(B1,  C1));
        p1_fe_t BC1s = p1_mul(ck, p1_mul(B1s, C1));
        p1_fe_t BC2  = p1_mul(ck, p1_mul(B2,  C2));
        p1_fe_t BC2s = p1_mul(ck, p1_mul(B2s, C2s));
        for (int m = 0; m < N_POLYS; m++) {
            p1_fe_t Am1=p1_zero(), Am2=p1_zero(), Dm1=p1_zero(), Dm2=p1_zero();
            for (int s = 0; s < 4; s++) {
                Am1 = p1_add(Am1, p1_mul(eq_s[s], a1_c[4*m+s]));
                Am2 = p1_add(Am2, p1_mul(eq_s[s], a2_c[4*m+s]));
                Dm1 = p1_add(Dm1, p1_mul(eq_s[s], d1_c[4*m+s]));
                Dm2 = p1_add(Dm2, p1_mul(eq_s[s], d2_c[4*m+s]));
            }
            p1_fe_t term = p1_add(p1_add(p1_mul(Am1, BC1), p1_mul(Am2, BC1s)),
                                  p1_add(p1_mul(Dm1, BC2), p1_mul(Dm2, BC2s)));
            E_eval[m] = p1_add(E_eval[m], term);
        }
        for (int i = 0; i < 12; i++) { a1_c[i]=p1_sq(a1_c[i]); a2_c[i]=p1_sq(a2_c[i]); d1_c[i]=p1_sq(d1_c[i]); d2_c[i]=p1_sq(d2_c[i]); }
        for (int i = 0; i < 8; i++)  { b1_c[i]=p1_sq(b1_c[i]); b1s_c[i]=p1_sq(b1s_c[i]); b2_c[i]=p1_sq(b2_c[i]); b2s_c[i]=p1_sq(b2s_c[i]); }
        for (int i = 0; i < 64; i++) { wm1_c[i]=p1_sq(wm1_c[i]); wm2_c[i]=p1_sq(wm2_c[i]); }
        for (int j = 0; j < 6; j++) zc_c[j] = p1_sq(zc_c[j]);
        for (int j = 0; j < P1_LOG_HH; j++) zh_c[j] = p1_sq(zh_c[j]);
    }
    p1_fe_t wsc_rhs = p1_zero();
    for (int m = 0; m < N_POLYS; m++) wsc_rhs = p1_add(wsc_rhs, p1_mul(pf->t_claim[m], E_eval[m]));
    if (!p1_eq(wsc_claim, wsc_rhs)) { *err_code = 5; return 0; }
    qrom_fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    double tv2 = now_sec();

    /* Stage 5: FRI + PoW + 156 Merkle Query Openings (100% identical to Phase 1!) */
    p1_fe_t lam = p1_fs_squeeze(&fs, 400), lam2 = p1_sq(lam);
    p1_fe_t fsc_claim = p1_add(pf->t_claim[0], p1_add(p1_mul(lam, pf->t_claim[1]), p1_mul(lam2, pf->t_claim[2])));
    p1_fe_t z_fri[LOG_K]; int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        if (!p1_eq(p1_add(pf->fsc_s0[i], pf->fsc_s1[i]), fsc_claim)) { *err_code = 6; return 0; }
        p1_fe_t msg[3] = { pf->fsc_s0[i], pf->fsc_s1[i], pf->fsc_s2[i] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_fri[i] = p1_fs_squeeze(&fs, 500u + (uint32_t)i);
        p1_fe_t z = z_fri[i];
        fsc_claim = p1_add(pf->fsc_s0[i], p1_add(p1_mul(z, p1_add(fsc_claim, pf->fsc_s2[i])), p1_mul(p1_sq(z), pf->fsc_s2[i])));
        if ((i % 2 == 0) && fri_r < FRI_COMMIT_ROUNDS) { qrom_fs_absorb(&fs, pf->fri_roots[fri_r], 32); fri_r++; }
    }
    qrom_fs_absorb(&fs, pf->F_final, sizeof(pf->F_final));
    p1_fe_t eq_col_eval = p1_one();
    for (int i = 0; i < LOG_K; i++) eq_col_eval = p1_mul(eq_col_eval, p1_add(p1_one(), p1_add(z_open[LOG_INTERLEAVE + i], z_fri[i])));
    p1_fe_t f_cur[N_RS >> 9]; memcpy(f_cur, pf->F_final, sizeof(f_cur));
    uint32_t fn = N_RS >> 9;
    for (int i = 9; i < LOG_K; i++) {
        fn >>= 1;
        for (uint32_t m = 0; m < fn; m++) f_cur[m] = p1_fri_fold_pair(f_cur[2*m], f_cur[2*m + 1], i, m, z_fri[i]);
    }
    for (uint32_t m = 1; m < fn; m++) if (!p1_eq(f_cur[m], f_cur[0])) { *err_code = 7; return 0; }
    if (!p1_eq(fsc_claim, p1_mul(f_cur[0], eq_col_eval))) { *err_code = 8; return 0; }

    if (pf->pow_bits > 0) {
        uint8_t blk[64]; memset(blk, 0, 64);
        memcpy(blk, fs.st, 32); memcpy(blk + 32, &pf->pow_nonce, 8); blk[40] = 0x80;
        uint8_t dig[32]; qrom_hash_64_to_dig(blk, dig);
        uint64_t h0; memcpy(&h0, dig, 8);
        uint64_t mask = (pf->pow_bits >= 64) ? ~0ULL : ((1ULL << pf->pow_bits) - 1ULL);
        if ((h0 & mask) != 0) { *err_code = 9; return 0; }
        qrom_fs_absorb(&fs, &pf->pow_nonce, sizeof(uint64_t));
    }

    p1_fe_t eq_row[16]; p1_build_eq_lsb(z_open, LOG_INTERLEAVE, eq_row);
    for (int q = 0; q < pf->n_queries; q++) {
        const p1_query_t *qr = &pf->queries[q];
        uint32_t exp_idx = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        if (qr->leaf_idx0 != exp_idx) { *err_code = 10; return 0; }
        uint8_t lh[32]; p1_hash_leaf0_scalar(qr->leaf0, lh);
        if (!p1_verify_merkle(lh, exp_idx, qr->path0, LOG_RS - 1, pf->commit_root)) { *err_code = 11; return 0; }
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
            f0_pt[par] = p1_add(pv[0], p1_add(p1_mul(lam, pv[1]), p1_mul(lam2, pv[2])));
        }
        p1_fe_t cur_val = p1_fri_fold_pair(f0_pt[0], f0_pt[1], 0, exp_idx, z_fri[0]);
        uint32_t cur_idx = exp_idx;
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = cur_idx >> 2, pos = cur_idx & 3u;
            uint8_t flh[32]; p1_hash_fri_leaf_scalar(qr->fri_leaf[r], flh);
            if (!p1_verify_merkle(flh, grp, qr->fri_path[r], P1_FRI_DEPTH[r], pf->fri_roots[r])) { *err_code = 12; return 0; }
            if (!p1_eq(qr->fri_leaf[r][pos], cur_val)) { *err_code = 13; return 0; }
            p1_fe_t a0 = p1_fri_fold_pair(qr->fri_leaf[r][0], qr->fri_leaf[r][1], 2*r + 1, 2*grp + 0, z_fri[2*r + 1]);
            p1_fe_t a1 = p1_fri_fold_pair(qr->fri_leaf[r][2], qr->fri_leaf[r][3], 2*r + 1, 2*grp + 1, z_fri[2*r + 1]);
            cur_val = p1_fri_fold_pair(a0, a1, 2*r + 2, grp, z_fri[2*r + 2]);
            cur_idx = grp;
        }
        if (!p1_eq(cur_val, pf->F_final[cur_idx])) { *err_code = 14; return 0; }
    }
    double tv3 = now_sec();
    if (vt) {
        vt->v_zc_ms  = (tv1 - tv0) * 1e3;
        vt->v_rs_ms  = (tv2 - tv1) * 1e3;
        vt->v_fri_ms = (tv3 - tv2) * 1e3;
        vt->v_tot_ms = (tv3 - tv0) * 1e3;
    }
    *err_code = 0;
    return 1;
}

static void q6_mut_sbox(p1_mem_t *m, void *ctx) { (void)ctx; m->Y_bytes[3u * 64u * X_STRIDE + 17u] ^= 0x01u; }
static void q6_mut_ff(p1_mem_t *m, void *ctx)   { (void)ctx; m->polys[2][1536u * 16u + 5u] ^= 0x01u; }

typedef struct {
    int id, base_core, nt, pow_bits, iters, use_quad;
    pthread_barrier_t *bar;
    double wall_ms;
    double med_s3a_ms;
} q6_mp_arg_t;

static void *q6_mp_worker(void *varg) {
    q6_mp_arg_t *a = (q6_mp_arg_t *)varg;
    set_single_core_affinity(a->base_core);
    ccd_pool_t pool; pool_init_pinned(&pool, a->base_core, a->nt);
    p1_mem_t *m = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(m);
    gf128_t *W_al = (gf128_t *)p1_alloc64(2u * N_HASHES * sizeof(gf128_t));
    gf128_t *W_ah = (gf128_t *)p1_alloc64(2u * N_HASHES * sizeof(gf128_t));
    gf128_t *W_bl = (gf128_t *)p1_alloc64(2u * N_HASHES * sizeof(gf128_t));
    gf128_t *W_bh = (gf128_t *)p1_alloc64(2u * N_HASHES * sizeof(gf128_t));
    uint64_t rng = 0x123456789ABCDEF0ULL + (uint64_t)a->id * 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < (size_t)N_HASHES * 64u; i++) { rng = rng * 6364136223846793005ULL + 1ULL; m->inputs[i] = (uint8_t)(rng >> 56); }
    q6_proof_t *qpf = (q6_proof_t *)calloc(1, sizeof(q6_proof_t));
    p1_proof_t *ppf = (p1_proof_t *)calloc(1, sizeof(p1_proof_t));
    q6_timings_t qtm; p1_timings_t ptm;
    int verr = 0;
    if (a->use_quad) {
        q6_prove(&pool, m, W_al, W_ah, W_bl, W_bh, P1_DEFAULT_Q, a->pow_bits, qpf, &qtm, NULL, NULL);
        if (!q6_verify(qpf, &verr, NULL)) { fprintf(stderr, "2x8 quad verify fail %d\n", verr); _Exit(2); }
    } else {
        p1_prove(&pool, m, P1_DEFAULT_Q, a->pow_bits, NULL, NULL, ppf, &ptm);
        if (!p1_verify(ppf, &verr)) { fprintf(stderr, "2x8 b3 verify fail %d\n", verr); _Exit(2); }
    }
    double s3a_arr[16];
    pthread_barrier_wait(a->bar);
    double t0 = now_sec();
    for (int it = 0; it < a->iters; it++) {
        if (a->pow_bits > 0 && it > 0) m->inputs[0] ^= (uint8_t)it;
        if (a->use_quad) { q6_prove(&pool, m, W_al, W_ah, W_bl, W_bh, P1_DEFAULT_Q, a->pow_bits, qpf, &qtm, NULL, NULL); s3a_arr[it] = qtm.s3a_ms; }
        else             { p1_prove(&pool, m, P1_DEFAULT_Q, a->pow_bits, NULL, NULL, ppf, &ptm); s3a_arr[it] = ptm.s3a_ms; }
    }
    pthread_barrier_wait(a->bar);
    a->wall_ms = (now_sec() - t0) * 1e3;
    qsort(s3a_arr, (size_t)a->iters, sizeof(double), cmp_dbl);
    a->med_s3a_ms = s3a_arr[a->iters / 2];
    return NULL;
}

#ifndef EXP6_NO_MAIN
int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int pow_bits  = (argc >= 2) ? atoi(argv[1]) : 0;
    int n_threads = (argc >= 3) ? atoi(argv[2]) : 8;
    int n_provers = (argc >= 4) ? atoi(argv[3]) : 1; /* 1=1x8 CCD0, 2=2x8 Dual-CCD */
    int use_quad  = (argc >= 5) ? atoi(argv[4]) : 1; /* 1=Quad, 0=B3 Cubic Control */
    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init failed\n"); return 1; }
    q6_init_quad_tables();

    if (n_provers == 2) {
        const int MP_IT = 12;
        pthread_barrier_t bar; pthread_barrier_init(&bar, NULL, 2);
        q6_mp_arg_t args[2] = {
            { 0, 0, n_threads, pow_bits, MP_IT, use_quad, &bar, 0.0, 0.0 },
            { 1, 8, n_threads, pow_bits, MP_IT, use_quad, &bar, 0.0, 0.0 }
        };
        pthread_t th[2];
        for (int p = 0; p < 2; p++) pthread_create(&th[p], NULL, q6_mp_worker, &args[p]);
        for (int p = 0; p < 2; p++) pthread_join(th[p], NULL);
        double max_wall = (args[0].wall_ms > args[1].wall_ms) ? args[0].wall_ms : args[1].wall_ms;
        double agg_tput = (2.0 * (double)MP_IT * (double)N_HASHES) / (max_wall * 1e-3);
        double s3a_avg = 0.5 * (args[0].med_s3a_ms + args[1].med_s3a_ms);
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        printf("EXP 6 [2x%d Dual-CCD] | %s | pow=%d | S3A=%.2f ms/prover | Wall/pf=%.2f ms | Amort=%.2f ms/chk | Agg=%.1fK perms/s | RSS=%.1f MB\n",
               n_threads, use_quad ? "Flag-Free Quad (19R Cell-Axis)" : "B3 Cubic Control (19R Cell-Axis)",
               pow_bits, s3a_avg, max_wall / MP_IT, max_wall / (2.0 * MP_IT), agg_tput / 1e3, ru.ru_maxrss / 1024.0);
        fflush(stdout); _Exit(0);
    }

    set_single_core_affinity(0);
    ccd_pool_t pool; pool_init_pinned(&pool, 0, n_threads);
    p1_mem_t *m = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(m);
    gf128_t *W_al = (gf128_t *)p1_alloc64(2u * N_HASHES * sizeof(gf128_t));
    gf128_t *W_ah = (gf128_t *)p1_alloc64(2u * N_HASHES * sizeof(gf128_t));
    gf128_t *W_bl = (gf128_t *)p1_alloc64(2u * N_HASHES * sizeof(gf128_t));
    gf128_t *W_bh = (gf128_t *)p1_alloc64(2u * N_HASHES * sizeof(gf128_t));
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (size_t i = 0; i < (size_t)N_HASHES * 64u; i++) { rng = rng * 6364136223846793005ULL + 1ULL; m->inputs[i] = (uint8_t)(rng >> 56); }

    if (use_quad) {
        int ex_ok = q6_exhaustive_byte_check();
        q6_proof_t *qpf = (q6_proof_t *)calloc(1, sizeof(q6_proof_t));
        q6_timings_t tm; q6_vtimings_t vt; int verr = 0;
        q6_prove(&pool, m, W_al, W_ah, W_bl, W_bh, P1_DEFAULT_Q, pow_bits, qpf, &tm, NULL, NULL);
        int hon = q6_verify(qpf, &verr, &vt);
        printf("====================================================================================================\n");
        printf("EXP 6 | Flag-Free Quadratic (19R Cell-Axis, 640B Term, 1 s_partial) | N=8,192 | %dT | Q=%d | pow=%d\n",
               n_threads, P1_DEFAULT_Q, pow_bits);
        printf("  Exhaustive 65,536 byte-pair check (incl. (0,0)): %s | Honest End-to-End Verify: %s (err=%d)\n",
               ex_ok ? "PASS" : "FAIL", hon ? "PASS" : "FAIL", verr);
        if (!ex_ok || !hon) return 1;

        /* 5/5 Adversarial Tamper Rejections */
        int rej = 0;
        q6_proof_t *bpf = (q6_proof_t *)calloc(1, sizeof(q6_proof_t));
        q6_prove(&pool, m, W_al, W_ah, W_bl, W_bh, P1_DEFAULT_Q, 0, bpf, NULL, q6_mut_sbox, NULL);
        if (!q6_verify(bpf, &verr, NULL)) rej++;
        q6_prove(&pool, m, W_al, W_ah, W_bl, W_bh, P1_DEFAULT_Q, 0, bpf, NULL, q6_mut_ff, NULL);
        if (!q6_verify(bpf, &verr, NULL)) rej++;
        memcpy(bpf, qpf, sizeof(*bpf)); bpf->U_claim[2].lo.w[0] ^= 1u;
        if (!q6_verify(bpf, &verr, NULL)) rej++;
        memcpy(bpf, qpf, sizeof(*bpf)); bpf->base.s_partial[0].lo.w[0] ^= 1u;
        if (!q6_verify(bpf, &verr, NULL)) rej++;
        memcpy(bpf, qpf, sizeof(*bpf)); bpf->q_qinf[4].lo.w[0] ^= 1u;
        if (!q6_verify(bpf, &verr, NULL)) rej++;
        printf("  Adversarial Tamper Rejections: %d/5 (bad-Sbox, bad-FF, forged-U_claim, forged-s_partial, bad-ZC-poly)\n", rej);
        free(bpf);
        if (rej != 5) return 1;

        const int IT = 9;
        double s1[9], s2[9], r0[9], r1[9], r2[9], r35[9], r618[9], s3a[9], s4[9], s5[9], tot[9];
        double vzc[9], vrs[9], vfr[9], vm[9];
        for (int it = 0; it < IT; it++) {
            if (pow_bits > 0 && it > 0) m->inputs[0] ^= (uint8_t)(it * 19);
            q6_prove(&pool, m, W_al, W_ah, W_bl, W_bh, P1_DEFAULT_Q, pow_bits, qpf, &tm, NULL, NULL);
            if (!q6_verify(qpf, &verr, &vt)) { fprintf(stderr, "verify failed it=%d err=%d\n", it, verr); return 1; }
            s1[it]=tm.s1_ms; s2[it]=tm.s2_ms; r0[it]=tm.r0_ms; r1[it]=tm.r1_ms; r2[it]=tm.r2_ms;
            r35[it]=tm.r35_ms; r618[it]=tm.r618_ms; s3a[it]=tm.s3a_ms; s4[it]=tm.s4_ms; s5[it]=tm.s5_ms; tot[it]=tm.total_ms;
            vzc[it]=vt.v_zc_ms; vrs[it]=vt.v_rs_ms; vfr[it]=vt.v_fri_ms; vm[it]=vt.v_tot_ms;
        }
        qsort(s1,IT,8,cmp_dbl); qsort(s2,IT,8,cmp_dbl); qsort(r0,IT,8,cmp_dbl); qsort(r1,IT,8,cmp_dbl);
        qsort(r2,IT,8,cmp_dbl); qsort(r35,IT,8,cmp_dbl); qsort(r618,IT,8,cmp_dbl); qsort(s3a,IT,8,cmp_dbl);
        qsort(s4,IT,8,cmp_dbl); qsort(s5,IT,8,cmp_dbl); qsort(tot,IT,8,cmp_dbl);
        qsort(vzc,IT,8,cmp_dbl); qsort(vrs,IT,8,cmp_dbl); qsort(vfr,IT,8,cmp_dbl); qsort(vm,IT,8,cmp_dbl);
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        size_t wb = q6_proof_wire_bytes(qpf);
        printf("----------------------------------------------------------------------------------------------------\n");
        printf("  PROVER (%dT, 1x8K): Total p50=%6.2f ms (p95=%6.2f ms) | Per-worker=%.1fK perms/s\n",
               n_threads, tot[4], tot[8], 8192.0 / (tot[4] * 1e-3) / 1e3);
        printf("    Stages: S1=%.2f | S2=%.2f | S3A(Quad)=%.2f [R0=%.2f R1=%.2f R2=%.2f R3-5=%.2f R6-18=%.2f] | S4=%.2f | S5=%.2f ms\n",
               s1[4], s2[4], s3a[4], r0[4], r1[4], r2[4], r35[4], r618[4], s4[4], s5[4]);
        printf("  1-Core Verify p50 = %.3f ms (p95 = %.3f ms) [V_ZC=%.3f | V_RS+Frob=%.3f | V_FRI=%.3f ms]\n",
               vm[4], vm[8], vzc[4], vrs[4], vfr[4]);
        printf("  Wire = %zu B (%.2f KiB, -608 B vs B3!) | Low-Lane Rank = 1 (0 extra s_partial) | RSS = %.1f MB\n",
               wb, wb / 1024.0, ru.ru_maxrss / 1024.0);
        printf("====================================================================================================\n\n");
    } else {
        p1_proof_t *ppf = (p1_proof_t *)calloc(1, sizeof(p1_proof_t));
        p1_timings_t tm; int verr = 0;
        const int IT = 9;
        double s1[9], s2[9], s3a[9], s4[9], s5[9], tot[9], vm[9];
        for (int it = 0; it < IT; it++) {
            if (pow_bits > 0 && it > 0) m->inputs[0] ^= (uint8_t)(it * 19);
            p1_prove(&pool, m, P1_DEFAULT_Q, pow_bits, NULL, NULL, ppf, &tm);
            double tv0 = now_sec();
            if (!p1_verify(ppf, &verr)) { fprintf(stderr, "b3 verify fail %d\n", verr); return 1; }
            vm[it] = (now_sec() - tv0) * 1e3;
            s1[it]=tm.s1_ms; s2[it]=tm.s2_ms; s3a[it]=tm.s3a_ms; s4[it]=tm.s4_ms; s5[it]=tm.s5_ms; tot[it]=tm.total_ms;
        }
        qsort(s1,IT,8,cmp_dbl); qsort(s2,IT,8,cmp_dbl); qsort(s3a,IT,8,cmp_dbl);
        qsort(s4,IT,8,cmp_dbl); qsort(s5,IT,8,cmp_dbl); qsort(tot,IT,8,cmp_dbl); qsort(vm,IT,8,cmp_dbl);
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        size_t wb = p1_proof_wire_bytes(ppf);
        printf("====================================================================================================\n");
        printf("EXP 6 | B3 Cubic Control (19R Cell-Axis, 640B Term, 1 s_partial) | N=8,192 | %dT | Q=%d | pow=%d\n",
               n_threads, P1_DEFAULT_Q, pow_bits);
        printf("  PROVER (%dT, 1x8K): Total p50=%6.2f ms (p95=%6.2f ms) | Per-worker=%.1fK perms/s\n",
               n_threads, tot[4], tot[8], 8192.0 / (tot[4] * 1e-3) / 1e3);
        printf("    Stages: S1=%.2f | S2=%.2f | S3A(Cubic)=%.2f | S4=%.2f | S5=%.2f ms\n",
               s1[4], s2[4], s3a[4], s4[4], s5[4]);
        printf("  1-Core Verify p50 = %.3f ms (p95 = %.3f ms) | Wire = %zu B (%.2f KiB) | RSS = %.1f MB\n",
               vm[4], vm[8], wb, wb / 1024.0, ru.ru_maxrss / 1024.0);
        printf("====================================================================================================\n\n");
    }
    fflush(stdout); _Exit(0);
    return 0;
}
#endif

