/* ============================================================================
 * EXP 11 (PRIORITIES 2 & 5): COMPLETE TWO-CHANNEL QUADRATIC + PROJECTED-RESIDUAL
 *   BENCHMARK LADDER & STAGE 4 / SMALL-FIELD PREFIX PROFILER (Cat1-256F, 8K, 156q)
 *
 *   Application-independent synthetic 8,192-permutation benchmark ladder:
 *     Rung 0: Native Phase 1 B3 Cubic Baseline (GF8 R0-R2, 640 B term, 1 s_partial)
 *     Rung 1: Quartic-Tag Direct Quadratic (Exp 6, lam in GF(2^32)\GF(2^16), 640 B term)
 *     Rung 2: Two-Channel Raw-x Direct Quadratic (U=x, V=y^2+theta*s(y), W=y+theta*s(x),
 *             theta=IOTA16_BASIS[8], 2-ch GFNI R0-R2, fused W_cell/W_hash, 320 B U-only!)
 *     Rung 3: Two-Channel Raw-x Projected-Residual Recurrence (groestl_fused_correction:
 *             J_i/G_i across R0-R12, delta-only R3-R4, single-product R5-R12, K_carry R13-R18,
 *             Choice III hot U,V W_l recovery fused in R6 -> ZERO extra O1 scan, 320 B U-only,
 *             Rank-1 two-selector Ring-Switch w_a = chi(z_H) a_z + chi(r_H) a_r!)
 *
 *   Includes Priority 5 fine-grained profiler:
 *     - Small-field prefix: R0, R1, R2, R3, R4, R5, R6-12, R13-18
 *     - Stage 4 breakdown:  S4_tbl (compact weights), S4_O1 (bucket proj),
 *                           S4_Frob (O2 Moore transform), S4_WSC (17R outer SC)
 * ============================================================================ */
#define EXP6_NO_MAIN
#include "exp6_cellaxis_quad.c"

/* ==================== TWO-CHANNEL RAW-X ALGEBRA & GFNI AFFINE MATRICES ==================== */
static gf128_t g11_theta;                  /* IOTA16_BASIS[8] in GF(2^16)\GF(2^8) */
static gf128_t g11_b1_sq[8], g11_b1_sr[8]; /* iota8(2^b)^2, iota8(s(2^b)) */
static gf128_t g11_b2_sr[8];               /* iota8(s(AES_lin(2^b))) */
static gf128_t g11_a5_sr;                  /* iota8(s(0xA5)) */
static gf128_t g11_map_x[256], g11_map_V[256], g11_map_tsx[256];
static uint8_t g11_sqrt_u8[256], g11_sq_u8[256];
static uint64_t g11_mat_sq, g11_mat_sr;    /* VGF2P8AFFINEQB 8x8 bit matrices */

static uint8_t e11_aes_mul(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1u) r ^= a;
        uint8_t hi = a & 0x80u; a <<= 1; if (hi) a ^= 0x1Bu;
        b >>= 1;
    }
    return r;
}

static uint64_t e11_build_gfni_affine(const uint8_t img[8]) {
    uint8_t rows[8] = {0};
    for (int ob = 0; ob < 8; ob++) {
        uint8_t row = 0;
        for (int ib = 0; ib < 8; ib++) {
            if ((img[ib] >> ob) & 1u) row |= (uint8_t)(1u << ib);
        }
        rows[7 - ob] = row;
    }
    uint64_t M = 0;
    for (int i = 0; i < 8; i++) M |= ((uint64_t)rows[i]) << (8 * i);
    return M;
}

static int e11_init_tables(void) {
    g11_theta = IOTA16_BASIS[8];
    uint8_t img_sq[8], img_sr[8];
    for (int a = 0; a < 256; a++) {
        g11_sq_u8[a] = e11_aes_mul((uint8_t)a, (uint8_t)a);
        uint8_t r = (uint8_t)a;
        for (int k = 0; k < 7; k++) r = e11_aes_mul(r, r);
        g11_sqrt_u8[a] = r;
    }
    for (int b = 0; b < 8; b++) {
        img_sq[b]    = g11_sq_u8[1u << b];
        img_sr[b]    = g11_sqrt_u8[1u << b];
        g11_b1_sq[b] = iota8_gf128(img_sq[b]);
        g11_b1_sr[b] = iota8_gf128(img_sr[b]);
        g11_b2_sr[b] = q6_gf128_pow2k(g_omega_tilde[b], 7);
    }
    g11_a5_sr  = iota8_gf128(g11_sqrt_u8[0xA5u]);
    g11_mat_sq = e11_build_gfni_affine(img_sq);
    g11_mat_sr = e11_build_gfni_affine(img_sr);

    __m512i msq = _mm512_set1_epi64((long long)g11_mat_sq);
    __m512i msr = _mm512_set1_epi64((long long)g11_mat_sr);
    uint8_t in_b[256] __attribute__((aligned(64)));
    uint8_t out_sq[256] __attribute__((aligned(64))), out_sr[256] __attribute__((aligned(64)));
    for (int i = 0; i < 256; i++) in_b[i] = (uint8_t)i;
    for (int blk = 0; blk < 256; blk += 64) {
        __m512i v = _mm512_load_si512(in_b + blk);
        _mm512_store_si512(out_sq + blk, _mm512_gf2p8affine_epi64_epi8(v, msq, 0));
        _mm512_store_si512(out_sr + blk, _mm512_gf2p8affine_epi64_epi8(v, msr, 0));
    }
    for (int i = 0; i < 256; i++)
        if (out_sq[i] != g11_sq_u8[i] || out_sr[i] != g11_sqrt_u8[i]) return 0;

    for (int b = 0; b < 256; b++) {
        gf128_t x  = iota8_gf128((uint8_t)b);
        gf128_t x2 = iota8_gf128(g11_sq_u8[b]);
        gf128_t sx = iota8_gf128(g11_sqrt_u8[b]);
        g11_map_x[b]   = x;
        g11_map_V[b]   = gf128_add(x2, gf128_mul(g11_theta, sx));
        g11_map_tsx[b] = gf128_mul(g11_theta, sx);
    }
    return 1;
}

static void e11_compute_grostl_wmix_sr(const p1_fe_t eq_c[64], p1_fe_t W_mix[64], p1_fe_t W_mix_sr[64]) {
    gf128_t circ1[8], circ_sr[8];
    for (int i = 0; i < 8; i++) {
        circ1[i]   = iota8_gf128(GROSTL_CIRC[i]);
        circ_sr[i] = iota8_gf128(g11_sqrt_u8[GROSTL_CIRC[i]]);
    }
    for (int col_src = 0; col_src < 8; col_src++) {
        for (int k = 0; k < 8; k++) {
            int c_src = 8 * col_src + k, col_dst = (col_src - k + 8) & 7;
            p1_fe_t w1 = p1_zero(), ws = p1_zero();
            for (int r = 0; r < 8; r++) {
                int sh = (k - r + 8) & 7;
                p1_fe_t e = eq_c[8 * col_dst + r];
                w1 = p1_add(w1, p1_mul_base(e, circ1[sh]));
                ws = p1_add(ws, p1_mul_base(e, circ_sr[sh]));
            }
            W_mix[c_src]    = w1;
            W_mix_sr[c_src] = ws;
        }
    }
}

/* ==================== 64-LANE-PARALLEL 2-CHANNEL GFNI PREFIX (R0, R1, R2) ==================== */
static inline void e11_fe_to_psi_limbs(p1_fe_t v, uint8_t limbs[32]) {
    gf128_t in_arr[16]; memset(in_arr, 0, sizeof(in_arr));
    in_arr[0] = v.lo; in_arr[1] = v.hi;
    __m512i in[4], out[4];
    for (int k = 0; k < 4; k++) in[k] = _mm512_loadu_si512(&in_arr[4 * k]);
    apply_vpshufb_16x_zmm4(in, g_psi_vpshufb_lo, g_psi_vpshufb_hi, out);
    gf128_t res[4]; _mm512_storeu_si512(res, out[0]);
    memcpy(limbs,      res[0].w, 16);
    memcpy(limbs + 16, res[1].w, 16);
}

static void e11_zmm32_to_fe64(const __m512i acc[32], p1_fe_t out[64]) {
    uint8_t buf[32][64] __attribute__((aligned(64)));
    for (int k = 0; k < 32; k++) _mm512_store_si512(buf[k], acc[k]);
    for (int l = 0; l < 64; l++) {
        uint8_t blo[16], bhi[16];
        for (int k = 0; k < 16; k++) { blo[k] = buf[k][l]; bhi[k] = buf[16 + k][l]; }
        out[l].lo = psi_inv_16bytes(blo);
        out[l].hi = psi_inv_16bytes(bhi);
    }
}

static __attribute__((noinline)) void e11_contract_tile160(
    const __m512i *fa, const __m512i *fb,
    const uint8_t (*wl)[32], int n_faces,
    __m512i acc_a[32], __m512i acc_b[32]
) {
    for (int k0 = 0; k0 < 32; k0 += 8) {
        __m512i a0=acc_a[k0+0], a1=acc_a[k0+1], a2=acc_a[k0+2], a3=acc_a[k0+3];
        __m512i a4=acc_a[k0+4], a5=acc_a[k0+5], a6=acc_a[k0+6], a7=acc_a[k0+7];
        __m512i b0=acc_b[k0+0], b1=acc_b[k0+1], b2=acc_b[k0+2], b3=acc_b[k0+3];
        __m512i b4=acc_b[k0+4], b5=acc_b[k0+5], b6=acc_b[k0+6], b7=acc_b[k0+7];
        for (int f = 0; f < n_faces; f++) {
            __m512i va = fa[f], vb = fb[f];
            const uint8_t *w = wl[f] + k0;
            __m512i w0=_mm512_set1_epi8((char)w[0]), w1=_mm512_set1_epi8((char)w[1]);
            __m512i w2=_mm512_set1_epi8((char)w[2]), w3=_mm512_set1_epi8((char)w[3]);
            __m512i w4=_mm512_set1_epi8((char)w[4]), w5=_mm512_set1_epi8((char)w[5]);
            __m512i w6=_mm512_set1_epi8((char)w[6]), w7=_mm512_set1_epi8((char)w[7]);
            a0=_mm512_xor_si512(a0,_mm512_gf2p8mul_epi8(va,w0)); b0=_mm512_xor_si512(b0,_mm512_gf2p8mul_epi8(vb,w0));
            a1=_mm512_xor_si512(a1,_mm512_gf2p8mul_epi8(va,w1)); b1=_mm512_xor_si512(b1,_mm512_gf2p8mul_epi8(vb,w1));
            a2=_mm512_xor_si512(a2,_mm512_gf2p8mul_epi8(va,w2)); b2=_mm512_xor_si512(b2,_mm512_gf2p8mul_epi8(vb,w2));
            a3=_mm512_xor_si512(a3,_mm512_gf2p8mul_epi8(va,w3)); b3=_mm512_xor_si512(b3,_mm512_gf2p8mul_epi8(vb,w3));
            a4=_mm512_xor_si512(a4,_mm512_gf2p8mul_epi8(va,w4)); b4=_mm512_xor_si512(b4,_mm512_gf2p8mul_epi8(vb,w4));
            a5=_mm512_xor_si512(a5,_mm512_gf2p8mul_epi8(va,w5)); b5=_mm512_xor_si512(b5,_mm512_gf2p8mul_epi8(vb,w5));
            a6=_mm512_xor_si512(a6,_mm512_gf2p8mul_epi8(va,w6)); b6=_mm512_xor_si512(b6,_mm512_gf2p8mul_epi8(vb,w6));
            a7=_mm512_xor_si512(a7,_mm512_gf2p8mul_epi8(va,w7)); b7=_mm512_xor_si512(b7,_mm512_gf2p8mul_epi8(vb,w7));
        }
        acc_a[k0+0]=a0; acc_a[k0+1]=a1; acc_a[k0+2]=a2; acc_a[k0+3]=a3;
        acc_a[k0+4]=a4; acc_a[k0+5]=a5; acc_a[k0+6]=a6; acc_a[k0+7]=a7;
        acc_b[k0+0]=b0; acc_b[k0+1]=b1; acc_b[k0+2]=b2; acc_b[k0+3]=b3;
        acc_b[k0+4]=b4; acc_b[k0+5]=b5; acc_b[k0+6]=b6; acc_b[k0+7]=b7;
    }
}

/* Projected-Residual GFNI R0..R2 worker: produces G_i[c_rem][128] directly! */
typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    uint8_t (*wl)[32]; /* [640][32]: index (H * 10 + r) */
    int rk;            /* 0, 1, or 2 */
    p1_fe_t L_w[9];    /* 1 (R0), 3 (R1), 9 (R2) weights */
    p1_fe_t *G_out;    /* [(32 >> rk) * 128] */
} e11_gfni_proj_ctx_t;

static void e11_gfni_proj_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e11_gfni_proj_ctx_t *ctx = (e11_gfni_proj_ctx_t *)vctx;
    int rk = ctx->rk, n_cgrp = 32 >> rk, n_dig = (rk == 0) ? 1 : (rk == 1 ? 3 : 9);
    int n_tasks = n_cgrp * 2;
    int t0 = (tid * n_tasks) / nt, t1 = ((tid + 1) * n_tasks) / nt;
    __m512i msq = _mm512_set1_epi64((long long)g11_mat_sq);
    __m512i msr = _mm512_set1_epi64((long long)g11_mat_sr);
    __m512i fa[160], fb[160];

    for (int task = t0; task < t1; task++) {
        int cg = task >> 1, lh = task & 1;
        uint32_t l_off = (uint32_t)lh * 64u;
        p1_fe_t g_acc[64]; memset(g_acc, 0, sizeof(g_acc));

        for (int dig = 0; dig < n_dig; dig++) {
            __m512i acc_a[32], acc_b[32];
            memset(acc_a, 0, sizeof(acc_a)); memset(acc_b, 0, sizeof(acc_b));
            int d0 = dig % 3, d1 = dig / 3;

            for (uint32_t H0 = 0; H0 < 64u; H0 += 16u) {
                int f = 0;
                for (uint32_t dh = 0; dh < 16u; dh++) {
                    uint32_t H = H0 + dh, h_off = (H << 7) + l_off;
                    for (int r = 0; r < N_ROUNDS; r++) {
                        size_t rbase = (size_t)r * 64u * X_STRIDE + h_off;
                        const uint8_t *Xr = ctx->X_bytes + rbase, *Yr = ctx->Y_bytes + rbase;
                        __m512i dx, dy;
                        if (rk == 0) {
                            int c0 = 2 * cg, c1 = c0 + 1;
                            dx = _mm512_xor_si512(_mm512_loadu_si512(Xr+(size_t)c0*X_STRIDE), _mm512_loadu_si512(Xr+(size_t)c1*X_STRIDE));
                            dy = _mm512_xor_si512(_mm512_loadu_si512(Yr+(size_t)c0*X_STRIDE), _mm512_loadu_si512(Yr+(size_t)c1*X_STRIDE));
                        } else if (rk == 1) {
                            int cb = 4 * cg;
                            if (d0 < 2) {
                                int c0 = cb + d0, c1 = c0 + 2;
                                dx = _mm512_xor_si512(_mm512_loadu_si512(Xr+(size_t)c0*X_STRIDE), _mm512_loadu_si512(Xr+(size_t)c1*X_STRIDE));
                                dy = _mm512_xor_si512(_mm512_loadu_si512(Yr+(size_t)c0*X_STRIDE), _mm512_loadu_si512(Yr+(size_t)c1*X_STRIDE));
                            } else {
                                dx = _mm512_xor_si512(
                                        _mm512_xor_si512(_mm512_loadu_si512(Xr+(size_t)(cb+0)*X_STRIDE), _mm512_loadu_si512(Xr+(size_t)(cb+1)*X_STRIDE)),
                                        _mm512_xor_si512(_mm512_loadu_si512(Xr+(size_t)(cb+2)*X_STRIDE), _mm512_loadu_si512(Xr+(size_t)(cb+3)*X_STRIDE)));
                                dy = _mm512_xor_si512(
                                        _mm512_xor_si512(_mm512_loadu_si512(Yr+(size_t)(cb+0)*X_STRIDE), _mm512_loadu_si512(Yr+(size_t)(cb+1)*X_STRIDE)),
                                        _mm512_xor_si512(_mm512_loadu_si512(Yr+(size_t)(cb+2)*X_STRIDE), _mm512_loadu_si512(Yr+(size_t)(cb+3)*X_STRIDE)));
                            }
                        } else {
                            int cb = 8 * cg;
                            dx = _mm512_setzero_si512(); dy = _mm512_setzero_si512();
                            for (int b1 = 0; b1 < 2; b1++) {
                                if (d1 < 2 && b1 != d1) continue;
                                for (int b0 = 0; b0 < 2; b0++) {
                                    if (d0 < 2 && b0 != d0) continue;
                                    int c0 = cb + (b1 << 1) + b0, c1 = c0 + 4;
                                    dx = _mm512_xor_si512(dx, _mm512_xor_si512(_mm512_loadu_si512(Xr+(size_t)c0*X_STRIDE), _mm512_loadu_si512(Xr+(size_t)c1*X_STRIDE)));
                                    dy = _mm512_xor_si512(dy, _mm512_xor_si512(_mm512_loadu_si512(Yr+(size_t)c0*X_STRIDE), _mm512_loadu_si512(Yr+(size_t)c1*X_STRIDE)));
                                }
                            }
                        }
                        __m512i dy2 = _mm512_gf2p8affine_epi64_epi8(dy, msq, 0);
                        __m512i dsr = _mm512_gf2p8affine_epi64_epi8(dy, msr, 0);
                        fa[f] = _mm512_gf2p8mul_epi8(dx, dy2);
                        fb[f] = _mm512_gf2p8mul_epi8(dx, dsr);
                        f++;
                    }
                }
                e11_contract_tile160(fa, fb, &ctx->wl[H0 * 10u], 160, acc_a, acc_b);
            }
            p1_fe_t va[64], vb[64];
            e11_zmm32_to_fe64(acc_a, va); e11_zmm32_to_fe64(acc_b, vb);
            p1_fe_t lw = ctx->L_w[dig];
            for (int l = 0; l < 64; l++) {
                p1_fe_t val = p1_add(va[l], p1_mul_base(vb[l], g11_theta));
                g_acc[l] = p1_add(g_acc[l], p1_mul(lw, val));
            }
        }
        int sh = 5 - rk;
        for (uint32_t l = 0; l < 64u; l++)
            ctx->G_out[(((size_t)(l_off + l)) << sh) | (size_t)cg] = g_acc[l];
    }
}

/* ==================== 64-LANE ZERO-SPILL DELTA-ONLY VPSHUFB FOLDER (R3, R4) ==================== */
static __attribute__((noinline)) void e11_fold_k_xor_64(
    const uint8_t * __restrict__ base0, const uint8_t * __restrict__ base1,
    size_t stride, const int n_fold,
    const __m512i lut_lo[32][4], const __m512i lut_hi[32][4],
    __m512i dst[16]
) {
    const __m512i m0f     = _mm512_set1_epi8(0x0F);
    const __m512i idx_4x4 = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    __m512i a0[4], a1[4], a2[4], a3[4];
    for (int q = 0; q < 4; q++) {
        a0[q] = _mm512_setzero_si512(); a1[q] = _mm512_setzero_si512();
        a2[q] = _mm512_setzero_si512(); a3[q] = _mm512_setzero_si512();
    }
    for (int k = 0; k < n_fold; k++) {
        __m512i xb   = _mm512_xor_si512(_mm512_load_si512(base0 + (size_t)k * stride),
                                        _mm512_load_si512(base1 + (size_t)k * stride));
        __m512i lo64 = _mm512_and_si512(xb, m0f);
        __m512i hi64 = _mm512_and_si512(_mm512_srli_epi16(xb, 4), m0f);
        __m512i l0 = lut_lo[k][0], l1 = lut_lo[k][1], l2 = lut_lo[k][2], l3 = lut_lo[k][3];
        __m512i h0 = lut_hi[k][0], h1 = lut_hi[k][1], h2 = lut_hi[k][2], h3 = lut_hi[k][3];
#define E11_FOLD_Q(Q, IMM) do { \
    __m512i vlo_ = _mm512_shuffle_i32x4(lo64, lo64, (IMM)); \
    __m512i vhi_ = _mm512_shuffle_i32x4(hi64, hi64, (IMM)); \
    a0[(Q)] = _mm512_ternarylogic_epi64(a0[(Q)], _mm512_shuffle_epi8(l0, vlo_), _mm512_shuffle_epi8(h0, vhi_), 0x96); \
    a1[(Q)] = _mm512_ternarylogic_epi64(a1[(Q)], _mm512_shuffle_epi8(l1, vlo_), _mm512_shuffle_epi8(h1, vhi_), 0x96); \
    a2[(Q)] = _mm512_ternarylogic_epi64(a2[(Q)], _mm512_shuffle_epi8(l2, vlo_), _mm512_shuffle_epi8(h2, vhi_), 0x96); \
    a3[(Q)] = _mm512_ternarylogic_epi64(a3[(Q)], _mm512_shuffle_epi8(l3, vlo_), _mm512_shuffle_epi8(h3, vhi_), 0x96); \
} while (0)
        E11_FOLD_Q(0, 0x00); E11_FOLD_Q(1, 0x55); E11_FOLD_Q(2, 0xAA); E11_FOLD_Q(3, 0xFF);
#undef E11_FOLD_Q
    }
    for (int q = 0; q < 4; q++) {
        __m512i p0 = _mm512_unpacklo_epi8(a0[q], a1[q]), p1 = _mm512_unpackhi_epi8(a0[q], a1[q]);
        __m512i p2 = _mm512_unpacklo_epi8(a2[q], a3[q]), p3 = _mm512_unpackhi_epi8(a2[q], a3[q]);
        dst[4 * q + 0] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpacklo_epi16(p0, p2));
        dst[4 * q + 1] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpackhi_epi16(p0, p2));
        dst[4 * q + 2] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpacklo_epi16(p1, p3));
        dst[4 * q + 3] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpackhi_epi16(p1, p3));
    }
}

/* ==================== RUNG 3 (PROJECTED-RESIDUAL) R3-R5 WORKER ==================== */
typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    __m512i lutU_ll[32][4], lutU_hl[32][4], lutU_lh[32][4], lutU_hh[32][4];
    __m512i lutV_ll[32][4], lutV_hl[32][4], lutV_lh[32][4], lutV_hh[32][4];
    const p1_fe_t *wh_j; /* [64][10] */
    int rk;              /* 3, 4, or 5 */
    gf128_t *Ul_out, *Uh_out, *Vl_out, *Vh_out; /* R5 materialization (N_ROUNDS x 2*N_HASHES) */
    p1_fe_t p_G[MAX_WORKERS][512]; /* per-thread partial G_i[(32>>rk)*128] */
} e11_proj_stream_ctx_t;

static void e11_proj_stream_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e11_proj_stream_ctx_t *ctx = (e11_proj_stream_ctx_t *)vctx;
    int rk = ctx->rk, K = 1 << rk, n_pairs = 32 >> rk;
    uint32_t H_per = 64u / (uint32_t)nt;
    uint32_t H0 = (uint32_t)tid * H_per, H1 = (tid == nt - 1) ? 64u : H0 + H_per;
    const __m512i idx_lo = _mm512_setr_epi64(0,1, 8,9,   2,3, 10,11);
    const __m512i idx_hi = _mm512_setr_epi64(4,5, 12,13, 6,7, 14,15);

    __m512i g_lo[4][32], g_hi[4][32]; /* [p][32 groups of 4 lanes = 128 lanes] */
    memset(g_lo, 0, sizeof(g_lo)); memset(g_hi, 0, sizeof(g_hi));

    for (uint32_t H = H0; H < H1; H++) {
        for (int r = 0; r < N_ROUNDS; r++) {
            p1_fe_t w = ctx->wh_j[H * 10u + (uint32_t)r];
            __m512i wl = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)w.lo.w));
            __m512i wh = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)w.hi.w));

            for (int lh = 0; lh < 2; lh++) {
                uint32_t h_base = (H << 7) + (uint32_t)lh * 64u;
                size_t rbase = (size_t)r * 64u * X_STRIDE + h_base;
                const uint8_t *Xr = ctx->X_bytes + rbase, *Yr = ctx->Y_bytes + rbase;

                if (rk < 5) {
                    /* R3, R4: DELTA-ONLY (1 fold per port, 1 GF256 product per edge!) */
                    __m512i dul[16], duh[16], dvl[16], dvh[16];
                    for (int p = 0; p < n_pairs; p++) {
                        size_t o0 = (size_t)(2 * p * K) * X_STRIDE, o1 = (size_t)((2 * p + 1) * K) * X_STRIDE;
                        e11_fold_k_xor_64(Xr + o0, Xr + o1, X_STRIDE, K, ctx->lutU_ll, ctx->lutU_hl, dul);
                        e11_fold_k_xor_64(Xr + o0, Xr + o1, X_STRIDE, K, ctx->lutU_lh, ctx->lutU_hh, duh);
                        e11_fold_k_xor_64(Yr + o0, Yr + o1, X_STRIDE, K, ctx->lutV_ll, ctx->lutV_hl, dvl);
                        e11_fold_k_xor_64(Yr + o0, Yr + o1, X_STRIDE, K, ctx->lutV_lh, ctx->lutV_hh, dvh);
                        for (int q = 0; q < 16; q++) {
                            __m512i pl, ph, tl, th;
                            gf256_mul_soa_x4(dul[q], duh[q], dvl[q], dvh[q], &pl, &ph);
                            gf256_mul_soa_x4(pl, ph, wl, wh, &tl, &th);
                            int gi = lh * 16 + q;
                            g_lo[p][gi] = _mm512_xor_si512(g_lo[p][gi], tl);
                            g_hi[p][gi] = _mm512_xor_si512(g_hi[p][gi], th);
                        }
                    }
                } else {
                    /* R5: materialize U0,U1,V0,V1 + SINGLE product (U0^U1)*(V0^V1)! */
                    __m512i u0l[16], u0h[16], u1l[16], u1h[16], v0l[16], v0h[16], v1l[16], v1h[16];
                    p1_fold_k_bytes_64_strided(Xr,                   X_STRIDE, 32, ctx->lutU_ll, ctx->lutU_hl, u0l);
                    p1_fold_k_bytes_64_strided(Xr,                   X_STRIDE, 32, ctx->lutU_lh, ctx->lutU_hh, u0h);
                    p1_fold_k_bytes_64_strided(Xr + 32u * X_STRIDE,  X_STRIDE, 32, ctx->lutU_ll, ctx->lutU_hl, u1l);
                    p1_fold_k_bytes_64_strided(Xr + 32u * X_STRIDE,  X_STRIDE, 32, ctx->lutU_lh, ctx->lutU_hh, u1h);
                    p1_fold_k_bytes_64_strided(Yr,                   X_STRIDE, 32, ctx->lutV_ll, ctx->lutV_hl, v0l);
                    p1_fold_k_bytes_64_strided(Yr,                   X_STRIDE, 32, ctx->lutV_lh, ctx->lutV_hh, v0h);
                    p1_fold_k_bytes_64_strided(Yr + 32u * X_STRIDE,  X_STRIDE, 32, ctx->lutV_ll, ctx->lutV_hl, v1l);
                    p1_fold_k_bytes_64_strided(Yr + 32u * X_STRIDE,  X_STRIDE, 32, ctx->lutV_lh, ctx->lutV_hh, v1h);

                    size_t dst_r = (size_t)r * (2u * N_HASHES) + 2u * h_base;
                    for (int q = 0; q < 16; q++) {
                        size_t d = dst_r + 8u * (size_t)q;
                        _mm512_storeu_si512(&ctx->Ul_out[d + 0], _mm512_permutex2var_epi64(u0l[q], idx_lo, u1l[q]));
                        _mm512_storeu_si512(&ctx->Ul_out[d + 4], _mm512_permutex2var_epi64(u0l[q], idx_hi, u1l[q]));
                        _mm512_storeu_si512(&ctx->Uh_out[d + 0], _mm512_permutex2var_epi64(u0h[q], idx_lo, u1h[q]));
                        _mm512_storeu_si512(&ctx->Uh_out[d + 4], _mm512_permutex2var_epi64(u0h[q], idx_hi, u1h[q]));
                        _mm512_storeu_si512(&ctx->Vl_out[d + 0], _mm512_permutex2var_epi64(v0l[q], idx_lo, v1l[q]));
                        _mm512_storeu_si512(&ctx->Vl_out[d + 4], _mm512_permutex2var_epi64(v0l[q], idx_hi, v1l[q]));
                        _mm512_storeu_si512(&ctx->Vh_out[d + 0], _mm512_permutex2var_epi64(v0h[q], idx_lo, v1h[q]));
                        _mm512_storeu_si512(&ctx->Vh_out[d + 4], _mm512_permutex2var_epi64(v0h[q], idx_hi, v1h[q]));
                        __m512i pl, ph, tl, th;
                        gf256_mul_soa_x4(_mm512_xor_si512(u0l[q], u1l[q]), _mm512_xor_si512(u0h[q], u1h[q]),
                                         _mm512_xor_si512(v0l[q], v1l[q]), _mm512_xor_si512(v0h[q], v1h[q]), &pl, &ph);
                        gf256_mul_soa_x4(pl, ph, wl, wh, &tl, &th);
                        int gi = lh * 16 + q;
                        g_lo[0][gi] = _mm512_xor_si512(g_lo[0][gi], tl);
                        g_hi[0][gi] = _mm512_xor_si512(g_hi[0][gi], th);
                    }
                }
            }
        }
    }
    int sh = 5 - rk;
    for (int p = 0; p < n_pairs; p++) {
        for (int gi = 0; gi < 32; gi++) {
            gf128_t lo4[4], hi4[4];
            _mm512_storeu_si512(lo4, g_lo[p][gi]); _mm512_storeu_si512(hi4, g_hi[p][gi]);
            for (int lane = 0; lane < 4; lane++) {
                int idx = ((gi * 4 + lane) << sh) | p;
                ctx->p_G[tid][idx].lo = lo4[lane];
                ctx->p_G[tid][idx].hi = hi4[lane];
            }
        }
    }
}

/* ==================== RUNG 3 (PROJECTED-RESIDUAL) R6-R12 SUFFIX WORKER (WITH CHOICE III W_l IN R6!) ==================== */
typedef struct {
    const gf128_t *Ucl, *Uch, *Vcl, *Vch;
    gf128_t       *Unl, *Unh, *Vnl, *Vnh;
    const p1_fe_t *wh_j; /* [64][10] */
    p1_fe_t        z_prev;
    int            rk;   /* 6..12 */
    int            n_b;  /* 64 (R6), 32 (R7), ..., 1 (R12) */
    p1_fe_t        p_G[MAX_WORKERS][64];
    p1_fe_t        p_P6[MAX_WORKERS][128]; /* Choice III: sum_{H,j} wh_j * U(z_cell,l,H)*V(z_cell,l,H) (R6 only!) */
} e11_proj_low_mat_ctx_t;

static void e11_proj_low_mat_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e11_proj_low_mat_ctx_t *ctx = (e11_proj_low_mat_ctx_t *)vctx;
    uint32_t H_per = 64u / (uint32_t)nt;
    uint32_t H0 = (uint32_t)tid * H_per, H1 = (tid == nt - 1) ? 64u : H0 + H_per;
    int n_b = ctx->n_b, cur_l = 2 * n_b; /* 128 at R6, 64 at R7, ..., 2 at R12 */
    int do_p6 = (ctx->rk == 6);
    p1_fe_t zp = ctx->z_prev;
    __m512i zpl = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)zp.lo.w));
    __m512i zph = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)zp.hi.w));
    const __m512i i_even = _mm512_setr_epi64(0,1, 4,5, 8,9, 12,13);
    const __m512i i_odd  = _mm512_setr_epi64(2,3, 6,7, 10,11, 14,15);

    p1_fe_t loc_G[64];   memset(loc_G,  0, sizeof(loc_G));
    p1_fe_t loc_P6[128]; memset(loc_P6, 0, sizeof(loc_P6));

    size_t in_stride  = (size_t)cur_l * 2u * 64u; /* N_HASHES*2 at R6 */
    size_t out_stride = (size_t)cur_l * 64u;
    for (int r = 0; r < N_ROUNDS; r++) {
        const gf128_t *ucl_r = ctx->Ucl + (size_t)r * in_stride, *uch_r = ctx->Uch + (size_t)r * in_stride;
        const gf128_t *vcl_r = ctx->Vcl + (size_t)r * in_stride, *vch_r = ctx->Vch + (size_t)r * in_stride;
        gf128_t *unl_r = ctx->Unl + (size_t)r * out_stride, *unh_r = ctx->Unh + (size_t)r * out_stride;
        gf128_t *vnl_r = ctx->Vnl + (size_t)r * out_stride, *vnh_r = ctx->Vnh + (size_t)r * out_stride;

        for (uint32_t H = H0; H < H1; H++) {
            p1_fe_t w = ctx->wh_j[H * 10u + (uint32_t)r];
            __m512i wl = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)w.lo.w));
            __m512i wh = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)w.hi.w));
            const gf128_t *ucl = ucl_r + (size_t)H * (size_t)(2 * cur_l);
            const gf128_t *uch = uch_r + (size_t)H * (size_t)(2 * cur_l);
            const gf128_t *vcl = vcl_r + (size_t)H * (size_t)(2 * cur_l);
            const gf128_t *vch = vch_r + (size_t)H * (size_t)(2 * cur_l);
            gf128_t *unl = unl_r + (size_t)H * (size_t)cur_l, *unh = unh_r + (size_t)H * (size_t)cur_l;
            gf128_t *vnl = vnl_r + (size_t)H * (size_t)cur_l, *vnh = vnh_r + (size_t)H * (size_t)cur_l;

            int b = 0;
            for (; b + 4 <= n_b; b += 4) {
                /* Fold 8 pairs (4 b-edges = 8 cur_l entries) using z_prev */
                __m512i p0l=_mm512_loadu_si512(&ucl[4*b+0]),  p1l=_mm512_loadu_si512(&ucl[4*b+4]);
                __m512i p2l=_mm512_loadu_si512(&ucl[4*b+8]),  p3l=_mm512_loadu_si512(&ucl[4*b+12]);
                __m512i p0h=_mm512_loadu_si512(&uch[4*b+0]),  p1h=_mm512_loadu_si512(&uch[4*b+4]);
                __m512i p2h=_mm512_loadu_si512(&uch[4*b+8]),  p3h=_mm512_loadu_si512(&uch[4*b+12]);
                __m512i q0l=_mm512_loadu_si512(&vcl[4*b+0]),  q1l=_mm512_loadu_si512(&vcl[4*b+4]);
                __m512i q2l=_mm512_loadu_si512(&vcl[4*b+8]),  q3l=_mm512_loadu_si512(&vcl[4*b+12]);
                __m512i q0h=_mm512_loadu_si512(&vch[4*b+0]),  q1h=_mm512_loadu_si512(&vch[4*b+4]);
                __m512i q2h=_mm512_loadu_si512(&vch[4*b+8]),  q3h=_mm512_loadu_si512(&vch[4*b+12]);

                __m512i u0l=_mm512_permutex2var_epi64(p0l,i_even,p1l), u1l=_mm512_permutex2var_epi64(p0l,i_odd,p1l);
                __m512i u0h=_mm512_permutex2var_epi64(p0h,i_even,p1h), u1h=_mm512_permutex2var_epi64(p0h,i_odd,p1h);
                __m512i u2l=_mm512_permutex2var_epi64(p2l,i_even,p3l), u3l=_mm512_permutex2var_epi64(p2l,i_odd,p3l);
                __m512i u2h=_mm512_permutex2var_epi64(p2h,i_even,p3h), u3h=_mm512_permutex2var_epi64(p2h,i_odd,p3h);
                __m512i v0l=_mm512_permutex2var_epi64(q0l,i_even,q1l), v1l=_mm512_permutex2var_epi64(q0l,i_odd,q1l);
                __m512i v0h=_mm512_permutex2var_epi64(q0h,i_even,q1h), v1h=_mm512_permutex2var_epi64(q0h,i_odd,q1h);
                __m512i v2l=_mm512_permutex2var_epi64(q2l,i_even,q3l), v3l=_mm512_permutex2var_epi64(q2l,i_odd,q3l);
                __m512i v2h=_mm512_permutex2var_epi64(q2h,i_even,q3h), v3h=_mm512_permutex2var_epi64(q2h,i_odd,q3h);

                __m512i fl, fh;
                gf256_mul_soa_x4(_mm512_xor_si512(u0l,u1l), _mm512_xor_si512(u0h,u1h), zpl, zph, &fl, &fh);
                __m512i uf0l=_mm512_xor_si512(u0l,fl), uf0h=_mm512_xor_si512(u0h,fh);
                gf256_mul_soa_x4(_mm512_xor_si512(u2l,u3l), _mm512_xor_si512(u2h,u3h), zpl, zph, &fl, &fh);
                __m512i uf1l=_mm512_xor_si512(u2l,fl), uf1h=_mm512_xor_si512(u2h,fh);
                gf256_mul_soa_x4(_mm512_xor_si512(v0l,v1l), _mm512_xor_si512(v0h,v1h), zpl, zph, &fl, &fh);
                __m512i vf0l=_mm512_xor_si512(v0l,fl), vf0h=_mm512_xor_si512(v0h,fh);
                gf256_mul_soa_x4(_mm512_xor_si512(v2l,v3l), _mm512_xor_si512(v2h,v3h), zpl, zph, &fl, &fh);
                __m512i vf1l=_mm512_xor_si512(v2l,fl), vf1h=_mm512_xor_si512(v2h,fh);

                _mm512_storeu_si512(&unl[2*b+0], uf0l); _mm512_storeu_si512(&unl[2*b+4], uf1l);
                _mm512_storeu_si512(&unh[2*b+0], uf0h); _mm512_storeu_si512(&unh[2*b+4], uf1h);
                _mm512_storeu_si512(&vnl[2*b+0], vf0l); _mm512_storeu_si512(&vnl[2*b+4], vf1l);
                _mm512_storeu_si512(&vnh[2*b+0], vf0h); _mm512_storeu_si512(&vnh[2*b+4], vf1h);

                if (do_p6) {
                    /* Fused Choice III: accumulate P6[2*b + 0..7] while uf0/uf1/vf0/vf1 are hot in ZMMs! */
                    __m512i ml, mh, tl, th;
                    gf128_t lo4[4], hi4[4];
                    gf256_mul_soa_x4(uf0l, uf0h, vf0l, vf0h, &ml, &mh);
                    gf256_mul_soa_x4(ml, mh, wl, wh, &tl, &th);
                    _mm512_storeu_si512(lo4, tl); _mm512_storeu_si512(hi4, th);
                    for (int k = 0; k < 4; k++) {
                        loc_P6[2*b+k].lo = gf128_add(loc_P6[2*b+k].lo, lo4[k]);
                        loc_P6[2*b+k].hi = gf128_add(loc_P6[2*b+k].hi, hi4[k]);
                    }
                    gf256_mul_soa_x4(uf1l, uf1h, vf1l, vf1h, &ml, &mh);
                    gf256_mul_soa_x4(ml, mh, wl, wh, &tl, &th);
                    _mm512_storeu_si512(lo4, tl); _mm512_storeu_si512(hi4, th);
                    for (int k = 0; k < 4; k++) {
                        loc_P6[2*b+4+k].lo = gf128_add(loc_P6[2*b+4+k].lo, lo4[k]);
                        loc_P6[2*b+4+k].hi = gf128_add(loc_P6[2*b+4+k].hi, hi4[k]);
                    }
                }
                /* Single product dU * dV for 4 b-edges! */
                __m512i ue_l=_mm512_permutex2var_epi64(uf0l,i_even,uf1l), uo_l=_mm512_permutex2var_epi64(uf0l,i_odd,uf1l);
                __m512i ue_h=_mm512_permutex2var_epi64(uf0h,i_even,uf1h), uo_h=_mm512_permutex2var_epi64(uf0h,i_odd,uf1h);
                __m512i ve_l=_mm512_permutex2var_epi64(vf0l,i_even,vf1l), vo_l=_mm512_permutex2var_epi64(vf0l,i_odd,vf1l);
                __m512i ve_h=_mm512_permutex2var_epi64(vf0h,i_even,vf1h), vo_h=_mm512_permutex2var_epi64(vf0h,i_odd,vf1h);
                __m512i ml, mh, tl, th;
                gf256_mul_soa_x4(_mm512_xor_si512(ue_l,uo_l), _mm512_xor_si512(ue_h,uo_h),
                                 _mm512_xor_si512(ve_l,vo_l), _mm512_xor_si512(ve_h,vo_h), &ml, &mh);
                gf256_mul_soa_x4(ml, mh, wl, wh, &tl, &th);
                gf128_t lo4[4], hi4[4];
                _mm512_storeu_si512(lo4, tl); _mm512_storeu_si512(hi4, th);
                for (int k = 0; k < 4; k++) {
                    loc_G[b+k].lo = gf128_add(loc_G[b+k].lo, lo4[k]);
                    loc_G[b+k].hi = gf128_add(loc_G[b+k].hi, hi4[k]);
                }
            }
            for (; b < n_b; b++) {
                p1_fe_t u0a={ucl[4*b+0],uch[4*b+0]}, u0b={ucl[4*b+1],uch[4*b+1]};
                p1_fe_t u1a={ucl[4*b+2],uch[4*b+2]}, u1b={ucl[4*b+3],uch[4*b+3]};
                p1_fe_t v0a={vcl[4*b+0],vch[4*b+0]}, v0b={vcl[4*b+1],vch[4*b+1]};
                p1_fe_t v1a={vcl[4*b+2],vch[4*b+2]}, v1b={vcl[4*b+3],vch[4*b+3]};
                p1_fe_t fu0=p1_add(u0a,p1_mul(zp,p1_add(u0a,u0b))), fu1=p1_add(u1a,p1_mul(zp,p1_add(u1a,u1b)));
                p1_fe_t fv0=p1_add(v0a,p1_mul(zp,p1_add(v0a,v0b))), fv1=p1_add(v1a,p1_mul(zp,p1_add(v1a,v1b)));
                unl[2*b+0]=fu0.lo; unh[2*b+0]=fu0.hi; unl[2*b+1]=fu1.lo; unh[2*b+1]=fu1.hi;
                vnl[2*b+0]=fv0.lo; vnh[2*b+0]=fv0.hi; vnl[2*b+1]=fv1.lo; vnh[2*b+1]=fv1.hi;
                loc_G[b] = p1_add(loc_G[b], p1_mul(w, p1_mul(p1_add(fu0, fu1), p1_add(fv0, fv1))));
            }
        }
    }
    memcpy(ctx->p_G[tid],  loc_G,  (size_t)n_b * sizeof(p1_fe_t));
    if (do_p6) memcpy(ctx->p_P6[tid], loc_P6, 128 * sizeof(p1_fe_t));
}

/* ==================== UNIFIED TWO-CHANNEL RAW-X PROOF, STAGE 4 & VERIFIER ==================== */
typedef struct {
    int      n_queries, pow_bits, is_proj; /* 0 = Rung 2 Direct, 1 = Rung 3 Projected-Residual */
    uint64_t pow_nonce;
    uint8_t  commit_root[32];
    p1_fe_t  zc_q0[LOG_ZC], zc_qinf[LOG_ZC]; /* 2 scalars/round (1,216 B, -608 B vs B3!) */
    p1_fe_t  U_claim[N_ROUNDS];              /* ONLY 10 scalars (320 B, -320 B vs B3/Exp 6 -> -928 B total!) */
    p1_fe_t  s_partial[128];                 /* STILL Rank-1: 1 partial vector (4,096 B)! */
    p1_fe_t  wsc_s0[LOG_OUTER], wsc_s1[LOG_OUTER], wsc_s2[LOG_OUTER];
    p1_fe_t  t_claim[N_POLYS];
    p1_fe_t  fsc_s0[LOG_K], fsc_s1[LOG_K], fsc_s2[LOG_K];
    uint8_t  fri_roots[FRI_COMMIT_ROUNDS][32];
    p1_fe_t  F_final[N_RS >> 9];
    p1_query_t queries[MAX_QUERIES];
} e11_proof_t;

typedef struct {
    double s1, s2;
    double r0, r1, r2, r3, r4, r5, r6_12, r13_18, w_prep, s3a;
    double s4_tbl, s4_o1, s4_frob, s4_wsc, s4;
    double s5, total;
} e11_prof_t;

typedef struct { double v_zc, v_rs, v_fri, total; } e11_vprof_t;

static size_t e11_proof_wire_bytes(const e11_proof_t *pf) {
    /* Compare directly against p1_proof_wire_bytes: -19*32 (q3) - 10*32 (Y_claim) = -928 B! */
    p1_proof_t tmp; tmp.n_queries = pf->n_queries;
    return p1_proof_wire_bytes(&tmp) - (size_t)LOG_ZC * sizeof(p1_fe_t) - (size_t)N_ROUNDS * sizeof(p1_fe_t);
}

/* Physical weight tables for Stage 4 O1 & O2 (supports both single-selector Rung 2 and two-selector Rung 3!) */
typedef struct {
    int use_two_sel;
    /* Per-state direct bit-basis weights B_dir[12][8] & mixed cell/bit weights */
    p1_fe_t c_b1_z[12], c_b1sq_z[12], c_b1sr_z[12], c_m1_z[12], c_msr_z[12];
    p1_fe_t c_b1_r[12], c_b1sr_r[12], c_msr_r[12];
    p1_fe_t eq_c[64], W_mix[64], W_mix_sr[64];
    p1_fe_t eq_hh_z[P1_N_HH], eq_hh_r[P1_N_HH];
    /* Precompiled per-(state,cell,bit) compact weights: 12 * 64 * 8 = 6,144 entries (192 KiB each)! */
    p1_fe_t az_scb[12][64][8];
    p1_fe_t ar_scb[12][64][8];
} e11_s4_weights_t;

static void e11_build_s4_weights(
    int is_proj, p1_fe_t eta, const p1_fe_t gam[N_ROUNDS], const p1_fe_t a_j[N_ROUNDS],
    p1_fe_t K_carry, const p1_fe_t z_zc[LOG_ZC], const p1_fe_t r_zc[LOG_ZC],
    e11_s4_weights_t *W, p1_fe_t *pub_const_out, p1_fe_t *w_pub_unscaled_out
) {
    memset(W, 0, sizeof(*W));
    W->use_two_sel = is_proj;
    p1_fe_t ep[12], epc = p1_one();
    for (int i = 0; i < 12; i++) { ep[i] = epc; epc = p1_mul(epc, eta); }
    p1_fe_t d = ep[10], kap = ep[11];
    p1_fe_t tj[N_ROUNDS], tWj[N_ROUNDS];
    for (int j = 0; j < N_ROUNDS; j++) {
        tj[j]  = p1_mul(d, gam[j]);
        tWj[j] = is_proj ? p1_mul(tj[j], K_carry) : tj[j];
    }

    p1_build_eq_lsb(z_zc, LOG_CELLS, W->eq_c);
    e11_compute_grostl_wmix_sr(W->eq_c, W->W_mix, W->W_mix_sr);
    p1_build_eq_lsb(z_zc + LOG_CELLS + 7, P1_LOG_HH, W->eq_hh_z);
    if (is_proj) p1_build_eq_lsb(r_zc + LOG_CELLS + 7, P1_LOG_HH, W->eq_hh_r);

    /* State 0 = M, States 1..10 = Y_0..Y_9, State 11 = O */
    W->c_b1_z[0]  = p1_add(ep[0], kap);
    W->c_b1_z[11] = kap;
    W->c_m1_z[10] = kap;
    for (int j = 0; j < N_ROUNDS; j++) {
        p1_fe_t tja = p1_mul(tj[j], a_j[j]);
        W->c_b1sq_z[j + 1] = tja;
        W->c_b1sr_z[j + 1] = p1_mul_base(tja, g11_theta);
        if (j + 1 < N_ROUNDS) W->c_m1_z[j + 1] = ep[j + 1];
    }
    if (!is_proj) {
        /* Rung 2: W lives at z_H alongside U, V! */
        W->c_b1sr_z[0] = p1_mul_base(tj[0], g11_theta);
        for (int j = 0; j < N_ROUNDS; j++) {
            W->c_b1_z[j + 1] = tj[j];
            if (j + 1 < N_ROUNDS) W->c_msr_z[j + 1] = p1_mul_base(tj[j + 1], g11_theta);
        }
    } else {
        /* Rung 3: W lives at r_H! */
        W->c_b1sr_r[0] = p1_mul_base(tWj[0], g11_theta);
        for (int j = 0; j < N_ROUNDS; j++) {
            W->c_b1_r[j + 1] = tWj[j];
            if (j + 1 < N_ROUNDS) W->c_msr_r[j + 1] = p1_mul_base(tWj[j + 1], g11_theta);
        }
    }

    /* Compile compact 12x64x8 physical tables a_z and (if is_proj) a_r */
    for (int s = 0; s < 12; s++) {
        p1_fe_t bd_z[8], bm_z[8], bs_z[8];
        for (int b = 0; b < 8; b++) {
            bd_z[b] = p1_add(p1_mul_base(W->c_b1_z[s], IOTA16_BASIS[b]),
                             p1_add(p1_mul_base(W->c_b1sq_z[s], g11_b1_sq[b]),
                                    p1_mul_base(W->c_b1sr_z[s], g11_b1_sr[b])));
            bm_z[b] = p1_mul_base(W->c_m1_z[s],  g_omega_tilde[b]);
            bs_z[b] = p1_mul_base(W->c_msr_z[s], g11_b2_sr[b]);
        }
        for (int c = 0; c < 64; c++) {
            for (int b = 0; b < 8; b++) {
                p1_fe_t v = p1_add(p1_mul(W->eq_c[c], bd_z[b]), p1_mul(W->W_mix[c], bm_z[b]));
                if (!is_proj) v = p1_add(v, p1_mul(W->W_mix_sr[c], bs_z[b]));
                W->az_scb[s][c][b] = v;
            }
        }
        if (is_proj) {
            p1_fe_t bd_r[8], bs_r[8];
            for (int b = 0; b < 8; b++) {
                bd_r[b] = p1_add(p1_mul_base(W->c_b1_r[s], IOTA16_BASIS[b]),
                                 p1_mul_base(W->c_b1sr_r[s], g11_b1_sr[b]));
                bs_r[b] = p1_mul_base(W->c_msr_r[s], g11_b2_sr[b]);
            }
            for (int c = 0; c < 64; c++)
                for (int b = 0; b < 8; b++)
                    W->ar_scb[s][c][b] = p1_add(p1_mul(W->eq_c[c], bd_r[b]), p1_mul(W->W_mix_sr[c], bs_r[b]));
        }
    }

    /* Public affine constants (rcp_j and 0xA5 at z; rcp_sr_j and s(0xA5) for theta*s(X_j)) */
    p1_fe_t c_pub = p1_zero(), c_w_unsc = p1_zero();
    for (int j = 0; j < N_ROUNDS; j++) {
        p1_fe_t rcp1 = p1_zero(), rcpsr = p1_zero();
        for (int col = 0; col < 8; col++) {
            uint8_t rc = (uint8_t)((col << 4) ^ j);
            rcp1  = p1_add(rcp1,  p1_mul_base(W->eq_c[8 * col], iota8_gf128(rc)));
            rcpsr = p1_add(rcpsr, p1_mul_base(W->eq_c[8 * col], iota8_gf128(g11_sqrt_u8[rc])));
        }
        if (j > 0) {
            rcp1  = p1_add(rcp1,  p1_from_base(iota8_gf128(0xA5)));
            rcpsr = p1_add(rcpsr, p1_from_base(g11_a5_sr));
        }
        c_pub    = p1_add(c_pub,    p1_mul(ep[j], rcp1));
        c_pub    = p1_add(c_pub,    p1_mul(p1_mul_base(tWj[j], g11_theta), rcpsr));
        c_w_unsc = p1_add(c_w_unsc, p1_mul(p1_mul_base(gam[j], g11_theta), rcpsr));
    }
    c_pub = p1_add(c_pub, p1_mul(kap, p1_from_base(iota8_gf128(0xA5))));
    *pub_const_out = c_pub;
    if (w_pub_unscaled_out) *w_pub_unscaled_out = c_w_unsc;
}

/* Vectorized Two-Selector Stage 4 O2 Moore Transform + WSC Round-0 Worker (matches p1_o2_worker!) */
typedef struct {
    const uint8_t       *polys[N_POLYS];
    const gf128_t       *Wpz_l, *Wpz_h;
    const gf128_t       *Wpr_l, *Wpr_h;
    const p1_fe_t       *eq_hi_z, *eq_hi_r;
    const p1_frob_lut_t *fb;
    gf128_t             *T_lo[N_POLYS], *E_lo[N_POLYS], *E_hi[N_POLYS];
    p1_fe_t              p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} e11_o2_two_sel_ctx_t;

static void e11_o2_two_sel_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e11_o2_two_sel_ctx_t *ctx = (e11_o2_two_sel_ctx_t *)vctx;
    uint32_t hh_per = P1_N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = (tid == nt - 1) ? P1_N_HH : hh0 + hh_per;
    __m512i a0_lo=_mm512_setzero_si512(), a0_hi=_mm512_setzero_si512(), b0_lo=_mm512_setzero_si512(), b0_hi=_mm512_setzero_si512();
    __m512i a1_lo=_mm512_setzero_si512(), a1_hi=_mm512_setzero_si512(), b1_lo=_mm512_setzero_si512(), b1_hi=_mm512_setzero_si512();
    __m512i a2_lo=_mm512_setzero_si512(), a2_hi=_mm512_setzero_si512(), b2_lo=_mm512_setzero_si512(), b2_hi=_mm512_setzero_si512();

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i ehzl = gf128_bcast_x4(ctx->eq_hi_z[hh].lo), ehzh = gf128_bcast_x4(ctx->eq_hi_z[hh].hi);
        __m512i ehrl = gf128_bcast_x4(ctx->eq_hi_r[hh].lo), ehrh = gf128_bcast_x4(ctx->eq_hi_r[hh].hi);
        uint32_t v_base = hh << 11;
        for (int m = 0; m < N_POLYS; m++) {
            const __m512i *pm512 = (const __m512i *)ctx->polys[m];
            gf128_t *tl = ctx->T_lo[m], *el = ctx->E_lo[m], *eh = ctx->E_hi[m];
            const gf128_t *wpzl = ctx->Wpz_l + (size_t)m * 2048u, *wpzh = ctx->Wpz_h + (size_t)m * 2048u;
            const gf128_t *wprl = ctx->Wpr_l + (size_t)m * 2048u, *wprh = ctx->Wpr_h + (size_t)m * 2048u;
            for (uint32_t u = 0; u < 2048; u += 16) {
                uint32_t blk = v_base + u;
                __m512i pin[4] = {
                    _mm512_load_si512(&pm512[(blk >> 2) + 0]), _mm512_load_si512(&pm512[(blk >> 2) + 1]),
                    _mm512_load_si512(&pm512[(blk >> 2) + 2]), _mm512_load_si512(&pm512[(blk >> 2) + 3])
                };
                __m512i t_out[4];
                apply_vpshufb_16x_zmm4(pin, g_beta_vpshufb_lo, g_beta_vpshufb_hi, t_out);
                for (int k = 0; k < 4; k++) _mm512_store_si512(&tl[blk + 4 * k], t_out[k]);

                __m512i wa_l[4], wa_h[4], wr_l, wr_h, eo_l[4], eo_h[4];
                for (int k = 0; k < 4; k++) {
                    gf256_mul_soa_x4(ehzl, ehzh, _mm512_load_si512(&wpzl[u + 4*k]), _mm512_load_si512(&wpzh[u + 4*k]), &wa_l[k], &wa_h[k]);
                    gf256_mul_soa_x4(ehrl, ehrh, _mm512_load_si512(&wprl[u + 4*k]), _mm512_load_si512(&wprh[u + 4*k]), &wr_l, &wr_h);
                    wa_l[k] = _mm512_xor_si512(wa_l[k], wr_l);
                    wa_h[k] = _mm512_xor_si512(wa_h[k], wr_h);
                }
                p1_apply_frob256_16x_soa(wa_l, wa_h, ctx->fb, eo_l, eo_h);
                for (int k = 0; k < 4; k++) {
                    _mm512_store_si512(&el[blk + 4 * k], eo_l[k]);
                    _mm512_store_si512(&eh[blk + 4 * k], eo_h[k]);
                }
                for (int pair = 0; pair < 4; pair += 2) {
                    __m512i tev, tod, eel, eol, eeh, eoh;
                    deinterleave_x4(t_out[pair], t_out[pair + 1], &tev, &tod);
                    deinterleave_x4(eo_l[pair], eo_l[pair + 1], &eel, &eol);
                    deinterleave_x4(eo_h[pair], eo_h[pair + 1], &eeh, &eoh);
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

/* ==================== RUNG 2 (DIRECT 2-CH RAW-X) HELPERS ==================== */
typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    const __m512i *eq_psi_lo, *eq_psi_hi;
    p1_fe_t        W_cell[N_ROUNDS][64];
} e11_wcell_ctx_t;

static void e11_wcell_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e11_wcell_ctx_t *ctx = (e11_wcell_ctx_t *)vctx;
    uint32_t tot = N_ROUNDS * 64u, sp = tot / (uint32_t)nt;
    uint32_t s0 = (uint32_t)tid * sp, s1 = (tid == nt - 1) ? tot : s0 + sp;
    const __m512i v1  = _mm512_set1_epi8(1);
    const __m512i msr = _mm512_set1_epi64((long long)g11_mat_sr);
    for (uint32_t s = s0; s < s1; s++) {
        uint32_t r = s >> 6, c = s & 63u;
        const uint8_t *xp = ctx->X_bytes + (size_t)s * X_STRIDE;
        const uint8_t *yp = ctx->Y_bytes + (size_t)s * X_STRIDE;
        __m512i xl = _mm512_setzero_si512(), xh = _mm512_setzero_si512();
        __m512i yl = _mm512_setzero_si512(), yh = _mm512_setzero_si512();
        for (uint32_t h = 0; h < N_HASHES; h += 64u) {
            __m512i xb = _mm512_gf2p8affine_epi64_epi8(_mm512_load_si512(xp + h), msr, 0);
            __m512i yb = _mm512_load_si512(yp + h);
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
        p1_fe_t ssx = { psi_inv_zmm(xl), psi_inv_zmm(xh) };
        p1_fe_t sy  = { psi_inv_zmm(yl), psi_inv_zmm(yh) };
        ctx->W_cell[r][c] = p1_add(sy, p1_mul_base(ssx, g11_theta));
    }
}

/* ==================== COMPLETE PROVER FOR RUNG 2 (DIRECT) & RUNG 3 (PROJECTED-RESIDUAL) ==================== */
static void e11_prove(
    ccd_pool_t *pool, p1_mem_t *m, int is_proj, int n_queries, int pow_bits,
    int force_zero_pivot, void (*mut_fn)(p1_mem_t *, void *), void *mut_ctx,
    e11_proof_t *pf, e11_prof_t *pr
) {
    double t0 = now_sec();
    int nt = pool->n_threads;
    memset(pf, 0, sizeof(*pf));
    if (pr) memset(pr, 0, sizeof(*pr));
    pf->n_queries = n_queries; pf->pow_bits = pow_bits; pf->is_proj = is_proj;

    /* Stage 1: Witness */
    p1_wit_ctx_t wctx = { m->inputs, m->X_bytes, m->Y_bytes, { m->polys[0], m->polys[1], m->polys[2] } };
    pool_run(pool, p1_stage1_worker, &wctx);
    if (mut_fn) mut_fn(m, mut_ctx);
    double t1 = now_sec();

    /* Stage 2: Commit */
    p1_split_ctx_t sp;
    for (int p = 0; p < N_POLYS; p++) sp.polys[p] = m->polys[p];
    for (int c = 0; c < P1_N_CHUNKS; c++) { sp.polys_lo[c] = m->polys_lo[c]; sp.polys_hi[c] = m->polys_hi[c]; }
    pool_run(pool, p1_split_polys_worker, &sp);
    p1_commit_ctx_t cc;
    for (int c = 0; c < P1_N_CHUNKS; c++) { cc.polys_lo[c] = m->polys_lo[c]; cc.polys_hi[c] = m->polys_hi[c]; }
    cc.tree0 = m->tree0; cc.chunk_roots = NULL;
    pool_run(pool, p1_commit_worker, &cc);
    for (uint32_t lv = (uint32_t)(P1_N_COSETS >> 1); lv >= 1; lv >>= 1)
        for (uint32_t i = 0; i < lv; i++)
            p1_parent_scalar(m->tree0[2*(lv+i)], m->tree0[2*(lv+i)+1], m->tree0[lv+i]);
    memcpy(pf->commit_root, m->tree0[1], 32);
    double t2 = now_sec();

    /* Stage 3A: Transcript init */
    qrom_fs_t fs; qrom_fs_init(&fs, is_proj ? "MITHRIL-2CH-PROJ-V1" : "MITHRIL-2CH-DIR-V1");
    qrom_fs_absorb(&fs, pf->commit_root, 32);
    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = p1_fs_squeeze(&fs, 10u + (uint32_t)k);
    if (force_zero_pivot) r_zc[15] = p1_zero(); /* Zero-pivot test on a high axis! */
    p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam[N_ROUNDS], gp = p1_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam[r] = gp; gp = p1_mul(gp, gamma); }

    p1_fe_t W_l_proj[128]; memset(W_l_proj, 0, sizeof(W_l_proj));
    p1_fe_t K_carry = p1_one();

    if (is_proj) {
        /* ---------- RUNG 3: PROJECTED-RESIDUAL RECURRENCE (J_i/G_i R0-R12 + K_carry R13-R18) ---------- */
        p1_fe_t eq_r_hi[64], wh_j[640];
        uint8_t wl[640][32] __attribute__((aligned(64)));
        p1_build_eq_lsb(r_zc + LOG_CELLS + 7, P1_LOG_HH, eq_r_hi);
        for (uint32_t H = 0; H < 64u; H++) {
            for (int r = 0; r < N_ROUNDS; r++) {
                p1_fe_t v = p1_mul(gam[r], eq_r_hi[H]);
                wh_j[H * 10u + (uint32_t)r] = v;
                e11_fe_to_psi_limbs(v, wl[H * 10u + (uint32_t)r]);
            }
        }
        /* Precompute remaining low equality tables for J/G contractions (heap-allocated!) */
        p1_fe_t *eq_low_buf = (p1_fe_t *)p1_alloc64(13u * 4096u * sizeof(p1_fe_t));
        p1_fe_t (*eq_low)[4096] = (p1_fe_t (*)[4096])eq_low_buf;
        for (int rk = 0; rk < 13; rk++) {
            int rem = 12 - rk;
            if (rem == 0) eq_low[rk][0] = p1_one();
            else          p1_build_eq_lsb(r_zc + rk + 1, rem, eq_low[rk]);
        }
        p1_fe_t *J_arr = (p1_fe_t *)p1_alloc64(8192u * sizeof(p1_fe_t));
        p1_fe_t *G_arr = (p1_fe_t *)p1_alloc64(4096u * sizeof(p1_fe_t));
        e11_proj_stream_ctx_t *sc = (e11_proj_stream_ctx_t *)p1_alloc64(sizeof(e11_proj_stream_ctx_t));
        e11_proj_low_mat_ctx_t *lc = (e11_proj_low_mat_ctx_t *)p1_alloc64(sizeof(e11_proj_low_mat_ctx_t));
        /* Honest init J_0 = 0 (no write needed for R0!) */

        /* Rounds 0, 1, 2: Pure 2-channel 64-lane-parallel GFNI! */
        for (int rk = 0; rk <= 2; rk++) {
            double tr0 = now_sec();
            e11_gfni_proj_ctx_t gc;
            gc.X_bytes = m->X_bytes; gc.Y_bytes = m->Y_bytes; gc.wl = wl; gc.rk = rk; gc.G_out = G_arr;
            if (rk == 0) {
                gc.L_w[0] = p1_one();
            } else if (rk == 1) {
                p1_fe_t z0 = z_zc[0];
                gc.L_w[0] = p1_add(p1_one(), z0); gc.L_w[1] = z0; gc.L_w[2] = p1_add(p1_sq(z0), z0);
            } else {
                p1_fe_t z0 = z_zc[0], z1 = z_zc[1];
                p1_fe_t a0[3] = { p1_add(p1_one(), z0), z0, p1_add(p1_sq(z0), z0) };
                p1_fe_t a1[3] = { p1_add(p1_one(), z1), z1, p1_add(p1_sq(z1), z1) };
                for (int d1 = 0; d1 < 3; d1++)
                    for (int d0 = 0; d0 < 3; d0++) gc.L_w[3 * d1 + d0] = p1_mul(a1[d1], a0[d0]);
            }
            pool_run(pool, e11_gfni_proj_worker, &gc);

            int nb = 1 << (12 - rk); /* 4096, 2048, 1024 */
            p1_fe_t q0 = p1_zero(), qinf = p1_zero();
            int use_alt = p1_eq(r_zc[rk], p1_zero());
            if (rk > 0) {
                for (int b = 0; b < nb; b++)
                    q0 = p1_add(q0, p1_mul(eq_low[rk][b], J_arr[2 * b + use_alt]));
            }
            for (int b = 0; b < nb; b++) qinf = p1_add(qinf, p1_mul(eq_low[rk][b], G_arr[b]));
            pf->zc_q0[rk] = q0; pf->zc_qinf[rk] = qinf;
            p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg));
            p1_fe_t z = p1_fs_squeeze(&fs, 100u + (uint32_t)rk);
            z_zc[rk] = z;
            p1_fe_t z2_z = p1_add(p1_sq(z), z);
            if (rk == 0) {
                for (int b = 0; b < nb; b++) J_arr[b] = p1_mul(z2_z, G_arr[b]);
            } else {
                for (int b = 0; b < nb; b++) {
                    p1_fe_t j0 = J_arr[2 * b], j1 = J_arr[2 * b + 1];
                    J_arr[b] = p1_add(p1_add(j0, p1_mul(z, p1_add(j0, j1))), p1_mul(z2_z, G_arr[b]));
                }
            }
            double tr1 = now_sec();
            if (pr) {
                if (rk == 0) pr->r0 = (tr1 - tr0) * 1e3;
                else if (rk == 1) pr->r1 = (tr1 - tr0) * 1e3;
                else pr->r2 = (tr1 - tr0) * 1e3;
            }
        }

        /* Rounds 3, 4 (delta-only!) and 5 (single-product + materialize U,V!) */
        for (int rk = 3; rk <= 5; rk++) {
            double tr0 = now_sec();
            int K = 1 << rk;
            p1_fe_t eq_fold[32]; gf128_t ef_l[32], ef_h[32];
            p1_build_eq_lsb(z_zc, rk, eq_fold);
            for (int i = 0; i < K; i++) { ef_l[i] = eq_fold[i].lo; ef_h[i] = eq_fold[i].hi; }
            sc->X_bytes = m->X_bytes; sc->Y_bytes = m->Y_bytes; sc->wh_j = wh_j; sc->rk = rk;
            sc->Ul_out = m->X_al; sc->Uh_out = m->X_ah; sc->Vl_out = m->Y_al; sc->Vh_out = m->Y_ah;
            q6_build_vpshufb_map_lut(ef_l, K, g11_map_x, sc->lutU_ll, sc->lutU_hl);
            q6_build_vpshufb_map_lut(ef_h, K, g11_map_x, sc->lutU_lh, sc->lutU_hh);
            q6_build_vpshufb_map_lut(ef_l, K, g11_map_V, sc->lutV_ll, sc->lutV_hl);
            q6_build_vpshufb_map_lut(ef_h, K, g11_map_V, sc->lutV_lh, sc->lutV_hh);
            pool_run(pool, e11_proj_stream_worker, sc);
            int nb = 1 << (12 - rk); /* 512, 256, 128 */
            for (int b = 0; b < nb; b++) {
                p1_fe_t s = p1_zero();
                for (int t = 0; t < nt; t++) s = p1_add(s, sc->p_G[t][b]);
                G_arr[b] = s;
            }
            p1_fe_t q0 = p1_zero(), qinf = p1_zero();
            int use_alt = p1_eq(r_zc[rk], p1_zero());
            for (int b = 0; b < nb; b++) {
                q0   = p1_add(q0,   p1_mul(eq_low[rk][b], J_arr[2 * b + use_alt]));
                qinf = p1_add(qinf, p1_mul(eq_low[rk][b], G_arr[b]));
            }
            pf->zc_q0[rk] = q0; pf->zc_qinf[rk] = qinf;
            p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg));
            p1_fe_t z = p1_fs_squeeze(&fs, 100u + (uint32_t)rk);
            z_zc[rk] = z;
            p1_fe_t z2_z = p1_add(p1_sq(z), z);
            for (int b = 0; b < nb; b++) {
                p1_fe_t j0 = J_arr[2 * b], j1 = J_arr[2 * b + 1];
                J_arr[b] = p1_add(p1_add(j0, p1_mul(z, p1_add(j0, j1))), p1_mul(z2_z, G_arr[b]));
            }
            double tr1 = now_sec();
            if (pr) {
                if (rk == 3) pr->r3 = (tr1 - tr0) * 1e3;
                else if (rk == 4) pr->r4 = (tr1 - tr0) * 1e3;
                else pr->r5 = (tr1 - tr0) * 1e3;
            }
        }
        /* At this point, J_arr[0..127] holds J_6[l]! Save for Choice III W_l recovery in R6! */
        p1_fe_t J6_saved[128]; memcpy(J6_saved, J_arr, sizeof(J6_saved));

        /* Rounds 6..12: 7 low-hash bits, single-product dU*dV + fused Choice III P6 in R6! */
        double tr6 = now_sec();
        gf128_t *Ucl = m->X_al, *Uch = m->X_ah, *Vcl = m->Y_al, *Vch = m->Y_ah;
        gf128_t *Unl = m->X_bl, *Unh = m->X_bh, *Vnl = m->Y_bl, *Vnh = m->Y_bh;
        for (int rk = 6; rk <= 12; rk++) {
            int nb = 1 << (12 - rk); /* 64, 32, 16, 8, 4, 2, 1 */
            lc->Ucl = Ucl; lc->Uch = Uch; lc->Vcl = Vcl; lc->Vch = Vch;
            lc->Unl = Unl; lc->Unh = Unh; lc->Vnl = Vnl; lc->Vnh = Vnh;
            lc->wh_j = wh_j; lc->z_prev = z_zc[rk - 1]; lc->rk = rk; lc->n_b = nb;
            pool_run(pool, e11_proj_low_mat_worker, lc);
            for (int b = 0; b < nb; b++) {
                p1_fe_t s = p1_zero();
                for (int t = 0; t < nt; t++) s = p1_add(s, lc->p_G[t][b]);
                G_arr[b] = s;
            }
            if (rk == 6) {
                for (int l = 0; l < 128; l++) {
                    p1_fe_t p6 = p1_zero();
                    for (int t = 0; t < nt; t++) p6 = p1_add(p6, lc->p_P6[t][l]);
                    W_l_proj[l] = p1_add(J6_saved[l], p6); /* Exact Choice III W_l! */
                }
            }
            p1_fe_t q0 = p1_zero(), qinf = p1_zero();
            int use_alt = p1_eq(r_zc[rk], p1_zero());
            for (int b = 0; b < nb; b++) {
                q0   = p1_add(q0,   p1_mul(eq_low[rk][b], J_arr[2 * b + use_alt]));
                qinf = p1_add(qinf, p1_mul(eq_low[rk][b], G_arr[b]));
            }
            pf->zc_q0[rk] = q0; pf->zc_qinf[rk] = qinf;
            p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg));
            p1_fe_t z = p1_fs_squeeze(&fs, 100u + (uint32_t)rk);
            z_zc[rk] = z;
            p1_fe_t z2_z = p1_add(p1_sq(z), z);
            for (int b = 0; b < nb; b++) {
                p1_fe_t j0 = J_arr[2 * b], j1 = J_arr[2 * b + 1];
                J_arr[b] = p1_add(p1_add(j0, p1_mul(z, p1_add(j0, j1))), p1_mul(z2_z, G_arr[b]));
            }
            gf128_t *t; t=Ucl;Ucl=Unl;Unl=t; t=Uch;Uch=Unh;Unh=t; t=Vcl;Vcl=Vnl;Vnl=t; t=Vch;Vch=Vnh;Vnh=t;
        }
        free(lc); free(sc); free(G_arr); free(J_arr); free(eq_low_buf);
        double tr13 = now_sec();
        if (pr) pr->r6_12 = (tr13 - tr6) * 1e3;

        /* Rounds 13..18: 6 high-hash axes (ONLY 630 edges total!), product-only + K_carry! */
        p1_fe_t U_hi[N_ROUNDS][64], V_hi[N_ROUNDS][64];
        p1_fe_t z12 = z_zc[12];
        for (int r = 0; r < N_ROUNDS; r++) {
            const gf128_t *ucl_r = Ucl + (size_t)r * 128u, *uch_r = Uch + (size_t)r * 128u;
            const gf128_t *vcl_r = Vcl + (size_t)r * 128u, *vch_r = Vch + (size_t)r * 128u;
            for (int H = 0; H < 64; H++) {
                p1_fe_t u0={ucl_r[2*H],uch_r[2*H]}, u1={ucl_r[2*H+1],uch_r[2*H+1]};
                p1_fe_t v0={vcl_r[2*H],vch_r[2*H]}, v1={vcl_r[2*H+1],vch_r[2*H+1]};
                U_hi[r][H] = p1_add(u0, p1_mul(z12, p1_add(u0, u1)));
                V_hi[r][H] = p1_add(v0, p1_mul(z12, p1_add(v0, v1)));
            }
        }
        int cur_H = 64;
        for (int rk = 13; rk < LOG_ZC; rk++) {
            int rem = (LOG_ZC - 1) - rk; /* 5..0 */
            p1_fe_t eq_rh[32];
            if (rem == 0) eq_rh[0] = p1_one(); else p1_build_eq_lsb(r_zc + rk + 1, rem, eq_rh);
            int half = cur_H >> 1;
            int use_alt = p1_eq(r_zc[rk], p1_zero());
            p1_fe_t q0 = p1_zero(), qinf = p1_zero();
            for (int r = 0; r < N_ROUNDS; r++) {
                p1_fe_t s0 = p1_zero(), sinf = p1_zero();
                for (int h = 0; h < half; h++) {
                    p1_fe_t u0 = U_hi[r][2*h], u1 = U_hi[r][2*h+1];
                    p1_fe_t v0 = V_hi[r][2*h], v1 = V_hi[r][2*h+1];
                    p1_fe_t u_ep = use_alt ? u1 : u0, v_ep = use_alt ? v1 : v0;
                    s0   = p1_add(s0,   p1_mul(eq_rh[h], p1_mul(u_ep, v_ep)));
                    sinf = p1_add(sinf, p1_mul(eq_rh[h], p1_mul(p1_add(u0, u1), p1_add(v0, v1))));
                }
                q0   = p1_add(q0,   p1_mul(gam[r], s0));
                qinf = p1_add(qinf, p1_mul(gam[r], sinf));
            }
            pf->zc_q0[rk] = q0; pf->zc_qinf[rk] = qinf;
            p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg));
            p1_fe_t z = p1_fs_squeeze(&fs, 100u + (uint32_t)rk);
            z_zc[rk] = z;
            /* Update K_carry = prod ell_i(z_i) */
            p1_fe_t ell = use_alt ? p1_add(p1_one(), z) : p1_mul(z, p1_inv(r_zc[rk]));
            K_carry = p1_mul(K_carry, ell);
            for (int r = 0; r < N_ROUNDS; r++) {
                for (int h = 0; h < half; h++) {
                    U_hi[r][h] = p1_add(U_hi[r][2*h], p1_mul(z, p1_add(U_hi[r][2*h], U_hi[r][2*h+1])));
                    V_hi[r][h] = p1_add(V_hi[r][2*h], p1_mul(z, p1_add(V_hi[r][2*h], V_hi[r][2*h+1])));
                }
            }
            cur_H = half;
        }
        for (int r = 0; r < N_ROUNDS; r++) pf->U_claim[r] = U_hi[r][0];
        if (pr) pr->r13_18 = (now_sec() - tr13) * 1e3;
    } else {
        /* ---------- RUNG 2: TWO-CHANNEL RAW-X DIRECT (2-ch GFNI R0-R2 + fused W_cell/W_hash + 320 B U-only) ---------- */
        for (int d = 0; d <= LOG_HASHES; d++) {
            uint32_t cnt = N_HASHES >> d;
            p1_build_eq_lsb(r_zc + LOG_CELLS + d, LOG_HASHES - d, m->eq_hash_lvl[d]);
            for (uint32_t i = 0; i < cnt; i++) { m->eq_h_lo[d][i] = m->eq_hash_lvl[d][i].lo; m->eq_h_hi[d][i] = m->eq_hash_lvl[d][i].hi; }
        }
        /* Precompute 64-entry W_cell[r][c] for R3-R5 AND 640-entry wl for 2-ch GFNI R0-R2 */
        double tw0 = now_sec();
        p1_fe_t eq_r_hi[64], eq_r_lo[128], wh_j[640];
        uint8_t wl[640][32] __attribute__((aligned(64)));
        p1_build_eq_lsb(r_zc + LOG_CELLS,     7,         eq_r_lo);
        p1_build_eq_lsb(r_zc + LOG_CELLS + 7, P1_LOG_HH, eq_r_hi);
        for (uint32_t H = 0; H < 64u; H++)
            for (int r = 0; r < N_ROUNDS; r++) {
                wh_j[H * 10u + (uint32_t)r] = p1_mul(gam[r], eq_r_hi[H]);
                e11_fe_to_psi_limbs(wh_j[H * 10u + (uint32_t)r], wl[H * 10u + (uint32_t)r]);
            }
        p1_build_eq_psi_4way(m->eq_h_lo[0], N_HASHES, m->eq_psi_lo);
        p1_build_eq_psi_4way(m->eq_h_hi[0], N_HASHES, m->eq_psi_hi);
        e11_wcell_ctx_t wcc;
        wcc.X_bytes = m->X_bytes; wcc.Y_bytes = m->Y_bytes;
        wcc.eq_psi_lo = m->eq_psi_lo; wcc.eq_psi_hi = m->eq_psi_hi;
        pool_run(pool, e11_wcell_worker, &wcc);
        if (pr) pr->w_prep = (now_sec() - tw0) * 1e3;

        /* R0-R2: Reuse the exact 2-ch GFNI kernel + J/G recurrence (identical R0-R2 algebra, zero W in R0-R2!) */
        p1_fe_t *eq_low_buf = (p1_fe_t *)p1_alloc64(3u * 4096u * sizeof(p1_fe_t));
        p1_fe_t (*eq_low)[4096] = (p1_fe_t (*)[4096])eq_low_buf;
        p1_fe_t *J_arr = (p1_fe_t *)p1_alloc64(8192u * sizeof(p1_fe_t));
        p1_fe_t *G_arr = (p1_fe_t *)p1_alloc64(4096u * sizeof(p1_fe_t));
        for (int rk = 0; rk <= 2; rk++) p1_build_eq_lsb(r_zc + rk + 1, 12 - rk, eq_low[rk]);
        for (int rk = 0; rk <= 2; rk++) {
            double tr0 = now_sec();
            e11_gfni_proj_ctx_t gc;
            gc.X_bytes = m->X_bytes; gc.Y_bytes = m->Y_bytes; gc.wl = wl; gc.rk = rk; gc.G_out = G_arr;
            if (rk == 0) gc.L_w[0] = p1_one();
            else if (rk == 1) { p1_fe_t z0=z_zc[0]; gc.L_w[0]=p1_add(p1_one(),z0); gc.L_w[1]=z0; gc.L_w[2]=p1_add(p1_sq(z0),z0); }
            else {
                p1_fe_t z0=z_zc[0], z1=z_zc[1];
                p1_fe_t a0[3]={p1_add(p1_one(),z0),z0,p1_add(p1_sq(z0),z0)};
                p1_fe_t a1[3]={p1_add(p1_one(),z1),z1,p1_add(p1_sq(z1),z1)};
                for (int d1=0;d1<3;d1++) for (int d0=0;d0<3;d0++) gc.L_w[3*d1+d0]=p1_mul(a1[d1],a0[d0]);
            }
            pool_run(pool, e11_gfni_proj_worker, &gc);
            int nb = 1 << (12 - rk);
            p1_fe_t q0 = p1_zero(), qinf = p1_zero();
            if (rk > 0) for (int b = 0; b < nb; b++) q0 = p1_add(q0, p1_mul(eq_low[rk][b], J_arr[2*b]));
            for (int b = 0; b < nb; b++) qinf = p1_add(qinf, p1_mul(eq_low[rk][b], G_arr[b]));
            pf->zc_q0[rk] = q0; pf->zc_qinf[rk] = qinf;
            p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg));
            p1_fe_t z = p1_fs_squeeze(&fs, 100u + (uint32_t)rk); z_zc[rk] = z;
            p1_fe_t z2_z = p1_add(p1_sq(z), z);
            if (rk == 0) for (int b = 0; b < nb; b++) J_arr[b] = p1_mul(z2_z, G_arr[b]);
            else for (int b = 0; b < nb; b++) J_arr[b] = p1_add(p1_add(J_arr[2*b], p1_mul(z, p1_add(J_arr[2*b], J_arr[2*b+1]))), p1_mul(z2_z, G_arr[b]));
            double tr1 = now_sec();
            if (pr) { if (rk==0) pr->r0=(tr1-tr0)*1e3; else if (rk==1) pr->r1=(tr1-tr0)*1e3; else pr->r2=(tr1-tr0)*1e3; }
        }
        free(G_arr); free(J_arr); free(eq_low_buf);

        /* R3-R5: Direct 2-product streaming using q6_stream_worker with (map_x, map_V) + W_cell! */
        gf128_t *W_al = (gf128_t *)p1_alloc64((size_t)(2u * N_HASHES) * sizeof(gf128_t));
        gf128_t *W_ah = (gf128_t *)p1_alloc64((size_t)(2u * N_HASHES) * sizeof(gf128_t));
        gf128_t *W_bl = (gf128_t *)p1_alloc64((size_t)(2u * N_HASHES) * sizeof(gf128_t));
        gf128_t *W_bh = (gf128_t *)p1_alloc64((size_t)(2u * N_HASHES) * sizeof(gf128_t));
        q6_stream_ctx_t *sc = (q6_stream_ctx_t *)p1_alloc64(sizeof(q6_stream_ctx_t));
        for (int rk = 3; rk <= 5; rk++) {
            double tr0 = now_sec();
            int K = 1 << rk, n_pairs = 1 << (5 - rk);
            p1_fe_t eq_fold[32], eq_rem[16]; gf128_t ef_l[32], ef_h[32];
            p1_build_eq_lsb(z_zc, rk, eq_fold);
            for (int i = 0; i < K; i++) { ef_l[i] = eq_fold[i].lo; ef_h[i] = eq_fold[i].hi; }
            if (rk < 5) p1_build_eq_lsb(r_zc + rk + 1, 5 - rk, eq_rem); else eq_rem[0] = p1_one();
            sc->X_bytes = m->X_bytes; sc->Y_bytes = m->Y_bytes;
            sc->eq_h_lo = m->eq_h_lo[0]; sc->eq_h_hi = m->eq_h_hi[0];
            sc->eq_rem = eq_rem; sc->gam = gam; sc->rk = rk;
            sc->U_lo_out = (rk == 5) ? m->X_al : NULL; sc->U_hi_out = (rk == 5) ? m->X_ah : NULL;
            sc->V_lo_out = (rk == 5) ? m->Y_al : NULL; sc->V_hi_out = (rk == 5) ? m->Y_ah : NULL;
            sc->W_lo_out = (rk == 5) ? W_al    : NULL; sc->W_hi_out = (rk == 5) ? W_ah    : NULL;
            q6_build_vpshufb_map_lut(ef_l, K, g11_map_x,   sc->lutU_ll, sc->lutU_hl);
            q6_build_vpshufb_map_lut(ef_h, K, g11_map_x,   sc->lutU_lh, sc->lutU_hh);
            q6_build_vpshufb_map_lut(ef_l, K, g11_map_V,   sc->lutV_ll, sc->lutV_hl);
            q6_build_vpshufb_map_lut(ef_h, K, g11_map_V,   sc->lutV_lh, sc->lutV_hh);
            if (rk == 5) {
                q6_build_vpshufb_map_lut(ef_l, K, g11_map_tsx, sc->lutWx_ll, sc->lutWx_hl);
                q6_build_vpshufb_map_lut(ef_h, K, g11_map_tsx, sc->lutWx_lh, sc->lutWx_hh);
                q6_build_vpshufb_map_lut(ef_l, K, g11_map_x,   sc->lutWy_ll, sc->lutWy_hl);
                q6_build_vpshufb_map_lut(ef_h, K, g11_map_x,   sc->lutWy_lh, sc->lutWy_hh);
            }
            pool_run(pool, q6_stream_worker, sc);
            p1_fe_t q0 = p1_zero(), qinf = p1_zero();
            for (int t = 0; t < nt; t++) { q0 = p1_add(q0, sc->p_q0[t]); qinf = p1_add(qinf, sc->p_qinf[t]); }
            for (int r = 0; r < N_ROUNDS; r++) {
                p1_fe_t wr = p1_zero();
                for (int p = 0; p < n_pairs; p++) {
                    p1_fe_t w0 = p1_zero();
                    for (int k = 0; k < K; k++) w0 = p1_add(w0, p1_mul(eq_fold[k], wcc.W_cell[r][2 * p * K + k]));
                    wr = p1_add(wr, p1_mul(eq_rem[p], w0));
                }
                q0 = p1_add(q0, p1_mul(gam[r], wr));
            }
            pf->zc_q0[rk] = q0; pf->zc_qinf[rk] = qinf;
            p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg));
            z_zc[rk] = p1_fs_squeeze(&fs, 100u + (uint32_t)rk);
            double tr1 = now_sec();
            if (pr) { if (rk==3) pr->r3=(tr1-tr0)*1e3; else if (rk==4) pr->r4=(tr1-tr0)*1e3; else pr->r5=(tr1-tr0)*1e3; }
        }
        free(sc);

        /* R6..R18: Standard materialized suffix (reusing q6_mat_worker!) */
        double tr6 = now_sec(), tr13 = tr6;
        gf128_t *Ucl=m->X_al, *Uch=m->X_ah, *Vcl=m->Y_al, *Vch=m->Y_ah, *Wcl=W_al, *Wch=W_ah;
        gf128_t *Unl=m->X_bl, *Unh=m->X_bh, *Vnl=m->Y_bl, *Vnh=m->Y_bh, *Wnl=W_bl, *Wnh=W_bh;
        uint32_t cur_h = N_HASHES << 1;
        for (int rk = 6; rk < LOG_ZC; rk++) {
            if (rk == 13) tr13 = now_sec();
            cur_h >>= 1;
            int d = rk - LOG_CELLS + 1;
            q6_mat_ctx_t mc = { Ucl, Uch, Vcl, Vch, Wcl, Wch, Unl, Unh, Vnl, Vnh, Wnl, Wnh,
                                m->eq_h_lo[d], m->eq_h_hi[d], gam, z_zc[rk - 1], cur_h };
            p1_fe_t q0 = p1_zero(), qinf = p1_zero();
            if (cur_h >= (uint32_t)(nt * 8)) {
                pool_run(pool, q6_mat_worker, &mc);
                for (int t = 0; t < nt; t++) { q0 = p1_add(q0, mc.p_q0[t]); qinf = p1_add(qinf, mc.p_qinf[t]); }
            } else { q6_mat_worker(0, 1, &mc, NULL); q0 = mc.p_q0[0]; qinf = mc.p_qinf[0]; }
            pf->zc_q0[rk] = q0; pf->zc_qinf[rk] = qinf;
            p1_fe_t msg[2] = { q0, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg));
            z_zc[rk] = p1_fs_squeeze(&fs, 100u + (uint32_t)rk);
            gf128_t *t;
            t=Ucl;Ucl=Unl;Unl=t; t=Uch;Uch=Unh;Unh=t;
            t=Vcl;Vcl=Vnl;Vnl=t; t=Vch;Vch=Vnh;Vnh=t;
            t=Wcl;Wcl=Wnl;Wnl=t; t=Wch;Wch=Wnh;Wnh=t;
        }
        for (int r = 0; r < N_ROUNDS; r++) {
            p1_fe_t u0={Ucl[2*r],Uch[2*r]}, u1={Ucl[2*r+1],Uch[2*r+1]};
            pf->U_claim[r] = p1_add(u0, p1_mul(z_zc[LOG_ZC - 1], p1_add(u0, u1)));
        }
        double tr_end = now_sec();
        if (pr) { pr->r6_12 = (tr13 - tr6) * 1e3; pr->r13_18 = (tr_end - tr13) * 1e3; }
        free(W_al); free(W_ah); free(W_bl); free(W_bh);
    }

    qrom_fs_absorb(&fs, pf->U_claim, sizeof(pf->U_claim));
    double t3 = now_sec();

    /* ==================== STAGE 4: RING-SWITCH + WSC (FINE-GRAINED PROFILING!) ==================== */
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    double ts4_0 = now_sec();
    e11_s4_weights_t *W = (e11_s4_weights_t *)p1_alloc64(sizeof(e11_s4_weights_t));
    p1_fe_t pub_const, w_pub_unsc;
    e11_build_s4_weights(is_proj, eta, gam, pf->U_claim, K_carry, z_zc, r_zc, W, &pub_const, &w_pub_unsc);
    gf128_t *W_sx  = (gf128_t *)p1_alloc64((size_t)(N_POLYS * 2048u) * sizeof(gf128_t));
    gf128_t *Wpr_l = (gf128_t *)p1_alloc64((size_t)(N_POLYS * 2048u) * sizeof(gf128_t));
    gf128_t *Wpr_h = (gf128_t *)p1_alloc64((size_t)(N_POLYS * 2048u) * sizeof(gf128_t));
    for (int pm = 0; pm < N_POLYS; pm++) {
        for (int st = 0; st < 4; st++) {
            int s = 4 * pm + st;
            for (int c = 0; c < 64; c++) {
                for (int b = 0; b < 8; b++) {
                    int idx = (pm << 11) | (st << 9) | (c << 3) | b;
                    m->Wp_l[idx] = W->az_scb[s][c][b].lo;
                    m->Wp_h[idx] = W->az_scb[s][c][b].hi;
                    W_sx[idx]    = gf128_add(m->Wp_l[idx], m->Wp_h[idx]);
                    if (is_proj) {
                        Wpr_l[idx] = W->ar_scb[s][c][b].lo;
                        Wpr_h[idx] = W->ar_scb[s][c][b].hi;
                    }
                }
            }
        }
    }
    double ts4_tbl = now_sec();

    /* Native AVX-512 Karatsuba 3-pass O1 bucket projection */
    gf128_t eh_l[P1_N_HH], eh_h[P1_N_HH], eh_x[P1_N_HH];
    for (uint32_t i = 0; i < P1_N_HH; i++) {
        eh_l[i] = W->eq_hh_z[i].lo; eh_h[i] = W->eq_hh_z[i].hi; eh_x[i] = gf128_add(eh_l[i], eh_h[i]);
    }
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
    p1_fe_t ep10 = p1_one(); for (int k = 0; k < 10; k++) ep10 = p1_mul(ep10, eta);
    p1_fe_t dK = p1_mul(ep10, K_carry);
    for (int u = 0; u < 128; u++) {
        gf128_t p1y = gf128_mul(s_p1[u], g_gf256_tau);
        p1_fe_t sv = { gf128_add(s_p0[u], p1y), gf128_add(s_px[u], s_p0[u]) };
        if (is_proj) {
            /* Choice III: add d * K_carry * (W_l_proj[u] + w_pub_unsc) — ZERO second O1 scan! */
            sv = p1_add(sv, p1_mul(dK, p1_add(W_l_proj[u], w_pub_unsc)));
        }
        pf->s_partial[u] = sv;
    }
    double ts4_o1 = now_sec();
    qrom_fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));

    /* O2 Moore transform + WSC Round 0 */
    p1_fe_t alpha = p1_fs_squeeze(&fs, 210);
    p1_build_frob_lut(alpha, m->fb);
    p1_fe_t s0 = p1_zero(), s1 = p1_zero(), s2 = p1_zero();
    if (!is_proj) {
        p1_o2_ctx_t o2 = {
            { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, W->eq_hh_z, m->fb,
            { m->Tl_a[0], m->Tl_a[1], m->Tl_a[2] }, { m->El_a[0], m->El_a[1], m->El_a[2] }, { m->Eh_a[0], m->Eh_a[1], m->Eh_a[2] }
        };
        pool_run(pool, p1_o2_worker, &o2);
        for (int t = 0; t < nt; t++) { s0 = p1_add(s0, o2.p_s0[t]); s1 = p1_add(s1, o2.p_s1[t]); s2 = p1_add(s2, o2.p_s2[t]); }
    } else {
        e11_o2_two_sel_ctx_t o2 = {
            { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, Wpr_l, Wpr_h, W->eq_hh_z, W->eq_hh_r, m->fb,
            { m->Tl_a[0], m->Tl_a[1], m->Tl_a[2] }, { m->El_a[0], m->El_a[1], m->El_a[2] }, { m->Eh_a[0], m->Eh_a[1], m->Eh_a[2] }
        };
        pool_run(pool, e11_o2_two_sel_worker, &o2);
        for (int t = 0; t < nt; t++) { s0 = p1_add(s0, o2.p_s0[t]); s1 = p1_add(s1, o2.p_s1[t]); s2 = p1_add(s2, o2.p_s2[t]); }
    }
    free(W_sx); free(Wpr_l); free(Wpr_h);
    free(W);
    double ts4_frob = now_sec();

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

    /* ==================== STAGE 5: IDENTICAL FRI-4 + QUERIES ==================== */
    p1_fe_t lam_f = p1_fs_squeeze(&fs, 400), lam2_f = p1_sq(lam_f);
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
            tv[s] = p1_add(p0v, p1_add(p1_mul(lam_f, p1v), p1_mul(lam2_f, p2v)));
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
        else p1_fri_fold_worker(0, 1, &ffc, NULL);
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
    }
    p1_proof_t *tmp_q = (p1_proof_t *)calloc(1, sizeof(p1_proof_t));
    tmp_q->n_queries = n_queries;
    for (int q = 0; q < n_queries; q++) {
        uint32_t idx = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        tmp_q->queries[q].leaf_idx0 = idx;
        uint32_t node = N_LEAVES0 + idx;
        for (int d = 0; d < LOG_RS - 1; d++) { memcpy(tmp_q->queries[q].path0[d], m->tree0[node ^ 1u], 32); node >>= 1; }
        uint32_t cur_idx = idx;
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = cur_idx >> 2;
            memcpy(tmp_q->queries[q].fri_leaf[r], &m->F_buf[2*r + 1][4u * grp], 4 * sizeof(p1_fe_t));
            uint32_t fn = P1_FRI_N_LEAVES[r] + grp;
            for (int d = 0; d < P1_FRI_DEPTH[r]; d++) { memcpy(tmp_q->queries[q].fri_path[r][d], m->fri_trees[r][fn ^ 1u], 32); fn >>= 1; }
            cur_idx = grp;
        }
    }
    p1_qeval_ctx_t qe;
    for (int c = 0; c < P1_N_CHUNKS; c++) { qe.polys_lo[c] = m->polys_lo[c]; qe.polys_hi[c] = m->polys_hi[c]; }
    qe.pf = tmp_q;
    pool_run(pool, p1_qeval_worker, &qe);
    memcpy(pf->queries, tmp_q->queries, (size_t)n_queries * sizeof(p1_query_t));
    free(tmp_q);
    double t5 = now_sec();

    if (pr) {
        pr->s1 = (t1 - t0) * 1e3; pr->s2 = (t2 - t1) * 1e3; pr->s3a = (t3 - t2) * 1e3;
        pr->s4_tbl = (ts4_tbl - ts4_0) * 1e3; pr->s4_o1 = (ts4_o1 - ts4_tbl) * 1e3;
        pr->s4_frob = (ts4_frob - ts4_o1) * 1e3; pr->s4_wsc = (t4 - ts4_frob) * 1e3;
        pr->s4 = (t4 - t3) * 1e3; pr->s5 = (t5 - t4) * 1e3; pr->total = (t5 - t0) * 1e3;
    }
}

/* ==================== COMPLETE 1-CORE VERIFIER (RUNG 2 & RUNG 3, INCL. ZERO-PIVOT!) ==================== */
static int e11_verify(const e11_proof_t *pf, int force_zero_pivot, int *err_code, e11_vprof_t *vp) {
    double tv0 = now_sec();
    int is_proj = pf->is_proj;
    qrom_fs_t fs; qrom_fs_init(&fs, is_proj ? "MITHRIL-2CH-PROJ-V1" : "MITHRIL-2CH-DIR-V1");
    qrom_fs_absorb(&fs, pf->commit_root, 32);
    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = p1_fs_squeeze(&fs, 10u + (uint32_t)k);
    if (force_zero_pivot) r_zc[15] = p1_zero();
    p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam[N_ROUNDS], gp = p1_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam[r] = gp; gp = p1_mul(gp, gamma); }

    p1_fe_t zc_claim = p1_zero(), K_carry = p1_one();
    for (int k = 0; k < LOG_ZC; k++) {
        p1_fe_t q_ep = pf->zc_q0[k], qinf = pf->zc_qinf[k];
        int use_alt = p1_eq(r_zc[k], p1_zero());
        p1_fe_t q0, q1;
        if (!use_alt) {
            q0 = q_ep;
            q1 = p1_mul(p1_add(zc_claim, p1_mul(p1_add(p1_one(), r_zc[k]), q0)), p1_inv(r_zc[k]));
        } else {
            q1 = q_ep;
            q0 = zc_claim; /* Since (1+0)*q0 + 0*q1 = zc_claim! */
        }
        if (k == 0 && (!p1_eq(q0, p1_zero()) || !p1_eq(q1, p1_zero()))) { *err_code = 1; return 0; }
        p1_fe_t msg[2] = { q_ep, qinf }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        p1_fe_t z = p1_fs_squeeze(&fs, 100u + (uint32_t)k);
        z_zc[k] = z;
        p1_fe_t z2_z = p1_add(p1_sq(z), z);
        zc_claim = p1_add(p1_add(p1_mul(p1_add(p1_one(), z), q0), p1_mul(z, q1)), p1_mul(z2_z, qinf));
        if (is_proj && k >= 13) {
            p1_fe_t ell = use_alt ? p1_add(p1_one(), z) : p1_mul(z, p1_inv(r_zc[k]));
            K_carry = p1_mul(K_carry, ell);
        }
    }
    qrom_fs_absorb(&fs, pf->U_claim, sizeof(pf->U_claim));
    double tv1 = now_sec();

    /* Stage 4: Ring-Switch + Succinct Frobenius Verifier */
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    e11_s4_weights_t *W = (e11_s4_weights_t *)p1_alloc64(sizeof(e11_s4_weights_t));
    p1_fe_t pub_const;
    e11_build_s4_weights(is_proj, eta, gam, pf->U_claim, K_carry, z_zc, r_zc, W, &pub_const, NULL);

    p1_fe_t ep = p1_one(), y_exp = pub_const;
    for (int j = 0; j < N_ROUNDS; j++) { y_exp = p1_add(y_exp, p1_mul(ep, pf->U_claim[j])); ep = p1_mul(ep, eta); }
    y_exp = p1_add(y_exp, p1_mul(ep, zc_claim)); /* ep = eta^10! */

    p1_fe_t eq_lo[128], y_got = p1_zero();
    p1_build_eq_lsb(z_zc + LOG_CELLS, 7, eq_lo);
    for (int l = 0; l < 128; l++) y_got = p1_add(y_got, p1_mul(eq_lo[l], pf->s_partial[l]));
    if (!p1_eq(y_got, y_exp)) { free(W); *err_code = 3; return 0; }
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
        if (!p1_eq(p1_add(pf->wsc_s0[r], pf->wsc_s1[r]), wsc_claim)) { free(W); *err_code = 4; return 0; }
        p1_fe_t msg[3]={pf->wsc_s0[r],pf->wsc_s1[r],pf->wsc_s2[r]}; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_open[r] = p1_fs_squeeze(&fs, 300u + (uint32_t)r);
        p1_fe_t z = z_open[r];
        wsc_claim = p1_add(pf->wsc_s0[r], p1_add(p1_mul(z, p1_add(wsc_claim, pf->wsc_s2[r])), p1_mul(p1_sq(z), pf->wsc_s2[r])));
    }

    /* Succinct 256-step Frobenius evaluation of E_m(z_open) against ACTUAL committed trace weights! */
    p1_fe_t eq_b[8], eq_oc[64], eq_s[4];
    p1_build_eq_lsb(z_open,     3, eq_b);
    p1_build_eq_lsb(z_open + 3, 6, eq_oc);
    p1_build_eq_lsb(z_open + 9, 2, eq_s);

    p1_fe_t c_b1_z[12], c_b1sq_z[12], c_b1sr_z[12], c_m1_z[12], c_msr_z[12];
    p1_fe_t c_b1_r[12], c_b1sr_r[12], c_msr_r[12];
    p1_fe_t wm1[64], wmsr[64], zc_cur[6], zhz_cur[P1_LOG_HH], zhr_cur[P1_LOG_HH];
    p1_fe_t b1[8], b1sq[8], b1sr[8], b2[8], b2sr[8];
    memcpy(c_b1_z, W->c_b1_z, sizeof(c_b1_z)); memcpy(c_b1sq_z, W->c_b1sq_z, sizeof(c_b1sq_z));
    memcpy(c_b1sr_z, W->c_b1sr_z, sizeof(c_b1sr_z)); memcpy(c_m1_z, W->c_m1_z, sizeof(c_m1_z));
    memcpy(c_msr_z, W->c_msr_z, sizeof(c_msr_z));
    memcpy(c_b1_r, W->c_b1_r, sizeof(c_b1_r)); memcpy(c_b1sr_r, W->c_b1sr_r, sizeof(c_b1sr_r));
    memcpy(c_msr_r, W->c_msr_r, sizeof(c_msr_r));
    memcpy(wm1, W->W_mix, sizeof(wm1)); memcpy(wmsr, W->W_mix_sr, sizeof(wmsr));
    for (int j = 0; j < 6; j++) zc_cur[j] = z_zc[j];
    for (int j = 0; j < P1_LOG_HH; j++) { zhz_cur[j] = z_zc[LOG_CELLS + 7 + j]; zhr_cur[j] = r_zc[LOG_CELLS + 7 + j]; }
    for (int b = 0; b < 8; b++) {
        b1[b]   = p1_from_base(IOTA16_BASIS[b]); b1sq[b] = p1_from_base(g11_b1_sq[b]);
        b1sr[b] = p1_from_base(g11_b1_sr[b]);    b2[b]   = p1_from_base(g_omega_tilde[b]);
        b2sr[b] = p1_from_base(g11_b2_sr[b]);
    }
    free(W);

    p1_fe_t E_eval[N_POLYS] = { p1_zero(), p1_zero(), p1_zero() };
    for (int k = 0; k < 256; k++) {
        p1_fe_t eh_z = p1_one(), eh_r = p1_one();
        for (int j = 0; j < P1_LOG_HH; j++) {
            eh_z = p1_mul(eh_z, p1_add(p1_one(), p1_add(zhz_cur[j], z_open[11 + j])));
            if (is_proj) eh_r = p1_mul(eh_r, p1_add(p1_one(), p1_add(zhr_cur[j], z_open[11 + j])));
        }
        p1_fe_t C1 = p1_one(), Cm1 = p1_zero(), Cmsr = p1_zero();
        for (int j = 0; j < 6; j++) C1 = p1_mul(C1, p1_add(p1_one(), p1_add(zc_cur[j], z_open[3 + j])));
        for (int c = 0; c < 64; c++) {
            Cm1  = p1_add(Cm1,  p1_mul(eq_oc[c], wm1[c]));
            Cmsr = p1_add(Cmsr, p1_mul(eq_oc[c], wmsr[c]));
        }
        p1_fe_t B1=p1_zero(), B1sq=p1_zero(), B1sr=p1_zero(), B2=p1_zero(), B2sr=p1_zero();
        for (int b = 0; b < 8; b++) {
            B1   = p1_add(B1,   p1_mul(eq_b[b], b1[b]));   B1sq = p1_add(B1sq, p1_mul(eq_b[b], b1sq[b]));
            B1sr = p1_add(B1sr, p1_mul(eq_b[b], b1sr[b])); B2   = p1_add(B2,   p1_mul(eq_b[b], b2[b]));
            B2sr = p1_add(B2sr, p1_mul(eq_b[b], b2sr[b]));
        }
        p1_fe_t cz = p1_mul(c_frob[k], eh_z), cr = is_proj ? p1_mul(c_frob[k], eh_r) : cz;
        p1_fe_t BC1_z = p1_mul(cz, p1_mul(B1, C1)),   BC1sq_z = p1_mul(cz, p1_mul(B1sq, C1));
        p1_fe_t BC1sr_z = p1_mul(cz, p1_mul(B1sr, C1)), BM1_z = p1_mul(cz, p1_mul(B2, Cm1));
        p1_fe_t BMsr_r = p1_mul(cr, p1_mul(B2sr, Cmsr));
        p1_fe_t BC1_r = is_proj ? p1_mul(cr, p1_mul(B1, C1)) : p1_zero();
        p1_fe_t BC1sr_r = is_proj ? p1_mul(cr, p1_mul(B1sr, C1)) : p1_zero();

        for (int m = 0; m < N_POLYS; m++) {
            p1_fe_t a1=p1_zero(), a1q=p1_zero(), a1s=p1_zero(), am1=p1_zero(), ams=p1_zero();
            p1_fe_t r1=p1_zero(), r1s=p1_zero();
            for (int st = 0; st < 4; st++) {
                int s = 4 * m + st;
                a1  = p1_add(a1,  p1_mul(eq_s[st], c_b1_z[s]));
                a1q = p1_add(a1q, p1_mul(eq_s[st], c_b1sq_z[s]));
                a1s = p1_add(a1s, p1_mul(eq_s[st], c_b1sr_z[s]));
                am1 = p1_add(am1, p1_mul(eq_s[st], c_m1_z[s]));
                if (!is_proj) {
                    ams = p1_add(ams, p1_mul(eq_s[st], c_msr_z[s]));
                } else {
                    r1  = p1_add(r1,  p1_mul(eq_s[st], c_b1_r[s]));
                    r1s = p1_add(r1s, p1_mul(eq_s[st], c_b1sr_r[s]));
                    ams = p1_add(ams, p1_mul(eq_s[st], c_msr_r[s]));
                }
            }
            p1_fe_t acc = p1_add(p1_add(p1_mul(a1, BC1_z), p1_mul(a1q, BC1sq_z)),
                                 p1_add(p1_mul(a1s, BC1sr_z), p1_mul(am1, BM1_z)));
            acc = p1_add(acc, p1_mul(ams, BMsr_r));
            if (is_proj) acc = p1_add(acc, p1_add(p1_mul(r1, BC1_r), p1_mul(r1s, BC1sr_r)));
            E_eval[m] = p1_add(E_eval[m], acc);
        }
        for (int s = 0; s < 12; s++) {
            c_b1_z[s]=p1_sq(c_b1_z[s]); c_b1sq_z[s]=p1_sq(c_b1sq_z[s]); c_b1sr_z[s]=p1_sq(c_b1sr_z[s]);
            c_m1_z[s]=p1_sq(c_m1_z[s]); c_msr_z[s]=p1_sq(c_msr_z[s]);
            if (is_proj) { c_b1_r[s]=p1_sq(c_b1_r[s]); c_b1sr_r[s]=p1_sq(c_b1sr_r[s]); c_msr_r[s]=p1_sq(c_msr_r[s]); }
        }
        for (int b = 0; b < 8; b++) { b1[b]=p1_sq(b1[b]); b1sq[b]=p1_sq(b1sq[b]); b1sr[b]=p1_sq(b1sr[b]); b2[b]=p1_sq(b2[b]); b2sr[b]=p1_sq(b2sr[b]); }
        for (int c = 0; c < 64; c++) { wm1[c]=p1_sq(wm1[c]); wmsr[c]=p1_sq(wmsr[c]); }
        for (int j = 0; j < 6; j++) zc_cur[j]=p1_sq(zc_cur[j]);
        for (int j = 0; j < P1_LOG_HH; j++) { zhz_cur[j]=p1_sq(zhz_cur[j]); if (is_proj) zhr_cur[j]=p1_sq(zhr_cur[j]); }
    }
    p1_fe_t wsc_rhs = p1_zero();
    for (int m = 0; m < N_POLYS; m++) wsc_rhs = p1_add(wsc_rhs, p1_mul(pf->t_claim[m], E_eval[m]));
    if (!p1_eq(wsc_claim, wsc_rhs)) { *err_code = 5; return 0; }
    qrom_fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    double tv2 = now_sec();

    /* Stage 5: FRI-4 + Merkle verification */
    p1_fe_t lam_f = p1_fs_squeeze(&fs, 400), lam2_f = p1_sq(lam_f);
    p1_fe_t fsc_claim = p1_add(pf->t_claim[0], p1_add(p1_mul(lam_f, pf->t_claim[1]), p1_mul(lam2_f, pf->t_claim[2])));
    p1_fe_t z_fri[LOG_K]; int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        if (!p1_eq(p1_add(pf->fsc_s0[i], pf->fsc_s1[i]), fsc_claim)) { *err_code = 6; return 0; }
        p1_fe_t msg[3]={pf->fsc_s0[i],pf->fsc_s1[i],pf->fsc_s2[i]}; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_fri[i] = p1_fs_squeeze(&fs, 500u + (uint32_t)i);
        p1_fe_t z = z_fri[i];
        fsc_claim = p1_add(pf->fsc_s0[i], p1_add(p1_mul(z, p1_add(fsc_claim, pf->fsc_s2[i])), p1_mul(p1_sq(z), pf->fsc_s2[i])));
        if ((i % 2 == 0) && fri_r < FRI_COMMIT_ROUNDS) { qrom_fs_absorb(&fs, pf->fri_roots[fri_r], 32); fri_r++; }
    }
    qrom_fs_absorb(&fs, pf->F_final, sizeof(pf->F_final));
    p1_fe_t eq_col = p1_one();
    for (int i = 0; i < LOG_K; i++) eq_col = p1_mul(eq_col, p1_add(p1_one(), p1_add(z_open[LOG_INTERLEAVE + i], z_fri[i])));
    p1_fe_t f_cur[N_RS >> 9]; memcpy(f_cur, pf->F_final, sizeof(f_cur));
    uint32_t fn = N_RS >> 9;
    for (int i = 9; i < LOG_K; i++) {
        fn >>= 1;
        for (uint32_t m = 0; m < fn; m++) f_cur[m] = p1_fri_fold_pair(f_cur[2*m], f_cur[2*m + 1], i, m, z_fri[i]);
    }
    p1_fe_t c_final = f_cur[0];
    for (uint32_t k = 1; k < (1u << LOG_RATE); k++) if (!p1_eq(f_cur[k], c_final)) { *err_code = 7; return 0; }
    if (!p1_eq(fsc_claim, p1_mul(c_final, eq_col))) { *err_code = 8; return 0; }
    if (pf->pow_bits > 0) {
        uint8_t prate[32]; memcpy(prate, fs.st, 32);
        if (!qg_verify_pow(prate, pf->pow_nonce, pf->pow_bits)) { *err_code = 9; return 0; }
        qrom_fs_absorb(&fs, &pf->pow_nonce, sizeof(uint64_t));
    }
    p1_fe_t eq_row[16]; p1_build_eq_lsb(z_open, LOG_INTERLEAVE, eq_row);
    for (int q = 0; q < pf->n_queries; q++) {
        uint32_t idx = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        const p1_query_t *qr = &pf->queries[q];
        if (qr->leaf_idx0 != idx) { *err_code = 10; return 0; }
        uint8_t dig[32]; p1_hash_leaf0_scalar(qr->leaf0, dig);
        uint32_t node = N_LEAVES0 + idx;
        for (int d = 0; d < LOG_RS - 1; d++) {
            if (node & 1u) p1_parent_scalar(qr->path0[d], dig, dig); else p1_parent_scalar(dig, qr->path0[d], dig);
            node >>= 1;
        }
        if (memcmp(dig, pf->commit_root, 32) != 0) { *err_code = 11; return 0; }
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
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = cur_i >> 2, pos = cur_i & 3u;
            uint8_t fd[32]; p1_hash_fri_leaf_scalar(qr->fri_leaf[r], fd);
            uint32_t fnode = P1_FRI_N_LEAVES[r] + grp;
            for (int d = 0; d < P1_FRI_DEPTH[r]; d++) {
                if (fnode & 1u) p1_parent_scalar(qr->fri_path[r][d], fd, fd); else p1_parent_scalar(fd, qr->fri_path[r][d], fd);
                fnode >>= 1;
            }
            if (memcmp(fd, pf->fri_roots[r], 32) != 0) { *err_code = 12 + r; return 0; }
            if (!p1_eq(qr->fri_leaf[r][pos], cur_v)) { *err_code = 20 + r; return 0; }
            p1_fe_t m0 = p1_fri_fold_pair(qr->fri_leaf[r][0], qr->fri_leaf[r][1], 2*r + 1, 2*grp + 0, z_fri[2*r + 1]);
            p1_fe_t m1 = p1_fri_fold_pair(qr->fri_leaf[r][2], qr->fri_leaf[r][3], 2*r + 1, 2*grp + 1, z_fri[2*r + 1]);
            cur_v = p1_fri_fold_pair(m0, m1, 2*r + 2, grp, z_fri[2*r + 2]);
            cur_i = grp;
        }
        if (!p1_eq(cur_v, pf->F_final[cur_i])) { *err_code = 30; return 0; }
    }
    double tv3 = now_sec();
    if (vp) { vp->v_zc = (tv1 - tv0)*1e3; vp->v_rs = (tv2 - tv1)*1e3; vp->v_fri = (tv3 - tv2)*1e3; vp->total = (tv3 - tv0)*1e3; }
    *err_code = 0;
    return 1;
}

/* ==================== PERSISTENT 2x8 DUAL-CCD HARNESS (ZERO SPIN-THREAD LEAKS!) ==================== */
typedef struct {
    int               rung;     /* 0=B3, 1=Exp6, 2=2Ch-Direct, 3=2Ch-Proj */
    int               pow_bits;
    int               n_iters;
    int               done;
    pthread_barrier_t bar_start;
    pthread_barrier_t bar_go;
    pthread_barrier_t bar_end;
    double            wall_ms[2], s3a_ms[2], s4_ms[2];
} e11_dual_ctrl_t;

static void e11_run_rung_once(
    int rung, ccd_pool_t *pool, p1_mem_t *m,
    gf128_t *Wal, gf128_t *Wah, gf128_t *Wbl, gf128_t *Wbh,
    int pow_bits, p1_proof_t *b3pf, q6_proof_t *q6pf, e11_proof_t *e11pf,
    double *out_s3a, double *out_s4
) {
    if (rung == 0) {
        p1_timings_t tm; p1_prove(pool, m, 156, pow_bits, NULL, NULL, b3pf, &tm);
        *out_s3a = tm.s3a_ms; *out_s4 = tm.s4_ms;
    } else if (rung == 1) {
        q6_timings_t tm; q6_prove(pool, m, Wal, Wah, Wbl, Wbh, 156, pow_bits, q6pf, &tm, NULL, NULL);
        *out_s3a = tm.s3a_ms; *out_s4 = tm.s4_ms;
    } else {
        e11_prof_t pr; e11_prove(pool, m, rung == 3, 156, pow_bits, 0, NULL, NULL, e11pf, &pr);
        *out_s3a = pr.s3a; *out_s4 = pr.s4;
    }
}

static void *e11_ccd1_loop(void *varg) {
    e11_dual_ctrl_t *c = (e11_dual_ctrl_t *)varg;
    set_single_core_affinity(8);
    ccd_pool_t pool1; pool_init_pinned(&pool1, 8, 8);
    p1_mem_t *m1 = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(m1);
    gf128_t *Wal = (gf128_t *)p1_alloc64((size_t)(2u*N_HASHES)*sizeof(gf128_t));
    gf128_t *Wah = (gf128_t *)p1_alloc64((size_t)(2u*N_HASHES)*sizeof(gf128_t));
    gf128_t *Wbl = (gf128_t *)p1_alloc64((size_t)(2u*N_HASHES)*sizeof(gf128_t));
    gf128_t *Wbh = (gf128_t *)p1_alloc64((size_t)(2u*N_HASHES)*sizeof(gf128_t));
    p1_proof_t  *b3pf  = (p1_proof_t  *)calloc(1, sizeof(p1_proof_t));
    q6_proof_t  *q6pf  = (q6_proof_t  *)calloc(1, sizeof(q6_proof_t));
    e11_proof_t *e11pf = (e11_proof_t *)calloc(1, sizeof(e11_proof_t));
    for (uint32_t h = 0; h < N_HASHES; h++)
        for (int b = 0; b < 64; b++) m1->inputs[(size_t)h * 64u + b] = (uint8_t)((h*131u + b*17u + 97u + 0x5Au) & 0xFFu);

    for (;;) {
        pthread_barrier_wait(&c->bar_start);
        if (c->done) break;
        double s3 = 0, s4 = 0, d3, d4;
        e11_run_rung_once(c->rung, &pool1, m1, Wal, Wah, Wbl, Wbh, c->pow_bits, b3pf, q6pf, e11pf, &d3, &d4);
        pthread_barrier_wait(&c->bar_go);
        double t0 = now_sec();
        for (int it = 0; it < c->n_iters; it++) {
            m1->inputs[0] = (uint8_t)(it ^ 53);
            e11_run_rung_once(c->rung, &pool1, m1, Wal, Wah, Wbl, Wbh, c->pow_bits, b3pf, q6pf, e11pf, &d3, &d4);
            s3 += d3; s4 += d4;
        }
        c->wall_ms[1] = (now_sec() - t0) * 1e3 / c->n_iters;
        c->s3a_ms[1]  = s3 / c->n_iters;
        c->s4_ms[1]   = s4 / c->n_iters;
        pthread_barrier_wait(&c->bar_end);
    }
    return NULL;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init fail\n"); return 1; }
    q6_init_quad_tables();
    if (!e11_init_tables()) { fprintf(stderr, "FATAL: GFNI affine self-test failed!\n"); return 1; }
    printf("================================================================================================================\n");
    printf("EXP 11 (PRIORITIES 2 & 5): 4-RUNG QUADRATIC & PROJECTED-RESIDUAL LADDER + STAGE 4 / PREFIX PROFILER\n");
    printf("  Synthetic Application-Independent Workload | Cat1-256F | N=8,192 | 156q | GFNI VGF2P8AFFINEQB Check: PASS\n");
    printf("================================================================================================================\n\n");

    set_single_core_affinity(0);
    ccd_pool_t pool; pool_init_pinned(&pool, 0, 8);
    p1_mem_t *m = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(m);
    gf128_t *Wal = (gf128_t *)p1_alloc64((size_t)(2u*N_HASHES)*sizeof(gf128_t));
    gf128_t *Wah = (gf128_t *)p1_alloc64((size_t)(2u*N_HASHES)*sizeof(gf128_t));
    gf128_t *Wbl = (gf128_t *)p1_alloc64((size_t)(2u*N_HASHES)*sizeof(gf128_t));
    gf128_t *Wbh = (gf128_t *)p1_alloc64((size_t)(2u*N_HASHES)*sizeof(gf128_t));
    for (uint32_t h = 0; h < N_HASHES; h++)
        for (int b = 0; b < 64; b++) m->inputs[(size_t)h * 64u + b] = (uint8_t)((h*131u + b*17u + 0x5Au) & 0xFFu);

    p1_proof_t  *b3pf = (p1_proof_t  *)calloc(1, sizeof(p1_proof_t));
    q6_proof_t  *q6pf = (q6_proof_t  *)calloc(1, sizeof(q6_proof_t));
    e11_proof_t *pf   = (e11_proof_t *)calloc(1, sizeof(e11_proof_t));

    /* ---- RUNG 0 (B3 CUBIC) & RUNG 1 (EXP 6 QUARTIC) MATCHED 1x8 BASELINES ---- */
    {
        const int NR = 9;
        int err = 0;
        double tot[9], s1[9], s2[9], s3a[9], s4[9], s5[9], vm[9];
        p1_prove(&pool, m, 156, 0, NULL, NULL, b3pf, NULL);
        if (!p1_verify(b3pf, &err)) { fprintf(stderr, "FATAL: B3 verify FAIL %d\n", err); return 1; }
        for (int it = 0; it < NR; it++) {
            p1_timings_t tm; p1_prove(&pool, m, 156, 0, NULL, NULL, b3pf, &tm);
            tot[it]=tm.total_ms; s1[it]=tm.s1_ms; s2[it]=tm.s2_ms; s3a[it]=tm.s3a_ms; s4[it]=tm.s4_ms; s5[it]=tm.s5_ms;
            double tv0 = now_sec(); p1_verify(b3pf, &err); vm[it] = (now_sec() - tv0) * 1e3;
        }
        qsort(tot,NR,8,cmp_dbl); qsort(s1,NR,8,cmp_dbl); qsort(s2,NR,8,cmp_dbl);
        qsort(s3a,NR,8,cmp_dbl); qsort(s4,NR,8,cmp_dbl); qsort(s5,NR,8,cmp_dbl); qsort(vm,NR,8,cmp_dbl);
        size_t wb = p1_proof_wire_bytes(b3pf);
        printf("----------------------------------------------------------------------------------------------------------------\n");
        printf("[Rung 0: B3 Cubic Baseline (640B terminal, 3-scalar ZC)]\n");
        printf("  Honest Verify: PASS (err=0)\n");
        printf("  1x8 CCD0 (pow=0): Total p50=%.2f ms (p95=%.2f ms) | Useful Proven Perms/s = %.1fK/s\n",
               tot[4], tot[8], (double)N_HASHES / (tot[4] * 1e-3) / 1e3);
        printf("    Main Stages: S1=%.2f | S2=%.2f | S3A=%.2f | S4=%.2f | S5=%.2f ms\n", s1[4], s2[4], s3a[4], s4[4], s5[4]);
        printf("  1-Core Verify p50=%.3f ms | Wire = %zu B (%.2f KiB)\n", vm[4], wb, wb / 1024.0);

        q6_prove(&pool, m, Wal, Wah, Wbl, Wbh, 156, 0, q6pf, NULL, NULL, NULL);
        if (!q6_verify(q6pf, &err, NULL)) { fprintf(stderr, "FATAL: Exp6 verify FAIL %d\n", err); return 1; }
        for (int it = 0; it < NR; it++) {
            q6_timings_t tm; q6_prove(&pool, m, Wal, Wah, Wbl, Wbh, 156, 0, q6pf, &tm, NULL, NULL);
            tot[it]=tm.total_ms; s1[it]=tm.s1_ms; s2[it]=tm.s2_ms; s3a[it]=tm.s3a_ms; s4[it]=tm.s4_ms; s5[it]=tm.s5_ms;
            q6_vtimings_t vt; q6_verify(q6pf, &err, &vt); vm[it] = vt.v_tot_ms;
        }
        qsort(tot,NR,8,cmp_dbl); qsort(s1,NR,8,cmp_dbl); qsort(s2,NR,8,cmp_dbl);
        qsort(s3a,NR,8,cmp_dbl); qsort(s4,NR,8,cmp_dbl); qsort(s5,NR,8,cmp_dbl); qsort(vm,NR,8,cmp_dbl);
        wb = q6_proof_wire_bytes(q6pf);
        printf("----------------------------------------------------------------------------------------------------------------\n");
        printf("[Rung 1: Exp 6 Quartic-Tag Quadratic (GF(2^32)\\GF(2^16), 640B terminal, 2-scalar ZC)]\n");
        printf("  Honest Verify: PASS (err=0)\n");
        printf("  1x8 CCD0 (pow=0): Total p50=%.2f ms (p95=%.2f ms) | Useful Proven Perms/s = %.1fK/s\n",
               tot[4], tot[8], (double)N_HASHES / (tot[4] * 1e-3) / 1e3);
        printf("    Main Stages: S1=%.2f | S2=%.2f | S3A=%.2f | S4=%.2f | S5=%.2f ms\n", s1[4], s2[4], s3a[4], s4[4], s5[4]);
        printf("  1-Core Verify p50=%.3f ms | Wire = %zu B (%.2f KiB, -608 B vs B3)\n", vm[4], wb, wb / 1024.0);
    }

    /* ---- RUNGS 2 & 3: HONEST VERIFY + ZERO-PIVOT + 5/5 ADVERSARIAL TAMPER + 1x8 PROFILED BENCHMARK ---- */
    for (int is_proj = 0; is_proj <= 1; is_proj++) {
        const char *label = is_proj ? "Rung 3: 2-Ch Raw-x Projected-Residual (Choice III, 320B)"
                                    : "Rung 2: 2-Ch Raw-x Direct (W_cell+W_hash, 320B)";
        int err = 0; e11_vprof_t vp;
        e11_prove(&pool, m, is_proj, 156, 0, 0, NULL, NULL, pf, NULL);
        int ok_hon = e11_verify(pf, 0, &err, &vp);
        if (!ok_hon) { fprintf(stderr, "FATAL: %s honest verify FAIL err=%d\n", label, err); return 1; }

        int ok_zp = 1;
        if (is_proj) {
            e11_prove(&pool, m, is_proj, 156, 0, 1, NULL, NULL, pf, NULL);
            ok_zp = e11_verify(pf, 1, &err, NULL);
            if (!ok_zp) { fprintf(stderr, "FATAL: %s zero-pivot verify FAIL err=%d\n", label, err); return 1; }
        }

        int rej = 0;
        e11_prove(&pool, m, is_proj, 156, 0, 0, q6_mut_sbox, NULL, pf, NULL);
        if (!e11_verify(pf, 0, &err, NULL)) rej++;
        e11_prove(&pool, m, is_proj, 156, 0, 0, q6_mut_ff, NULL, pf, NULL);
        if (!e11_verify(pf, 0, &err, NULL)) rej++;
        e11_prove(&pool, m, is_proj, 156, 0, 0, NULL, NULL, pf, NULL);
        pf->U_claim[3].lo.w[0] ^= 1u;      if (!e11_verify(pf, 0, &err, NULL)) rej++; pf->U_claim[3].lo.w[0] ^= 1u;
        pf->s_partial[11].lo.w[0] ^= 1u;   if (!e11_verify(pf, 0, &err, NULL)) rej++; pf->s_partial[11].lo.w[0] ^= 1u;
        pf->zc_qinf[4].lo.w[0] ^= 1u;      if (!e11_verify(pf, 0, &err, NULL)) rej++; pf->zc_qinf[4].lo.w[0] ^= 1u;

        const int NR = 9;
        double tot[9], s1[9], s2[9], s3a[9], s4[9], s5[9], vm[9];
        double r0[9], r1[9], r2[9], r3[9], r4[9], r5[9], r6[9], r13[9], wp[9];
        double s4t[9], s4o[9], s4f[9], s4w[9], vz[9], vr[9], vf[9];
        for (int it = 0; it < NR; it++) {
            e11_prof_t pr;
            e11_prove(&pool, m, is_proj, 156, 0, 0, NULL, NULL, pf, &pr);
            tot[it]=pr.total; s1[it]=pr.s1; s2[it]=pr.s2; s3a[it]=pr.s3a; s4[it]=pr.s4; s5[it]=pr.s5;
            r0[it]=pr.r0; r1[it]=pr.r1; r2[it]=pr.r2; r3[it]=pr.r3; r4[it]=pr.r4; r5[it]=pr.r5;
            r6[it]=pr.r6_12; r13[it]=pr.r13_18; wp[it]=pr.w_prep;
            s4t[it]=pr.s4_tbl; s4o[it]=pr.s4_o1; s4f[it]=pr.s4_frob; s4w[it]=pr.s4_wsc;
            e11_verify(pf, 0, &err, &vp);
            vm[it]=vp.total; vz[it]=vp.v_zc; vr[it]=vp.v_rs; vf[it]=vp.v_fri;
        }
        qsort(tot,NR,8,cmp_dbl); qsort(s1,NR,8,cmp_dbl); qsort(s2,NR,8,cmp_dbl); qsort(s3a,NR,8,cmp_dbl);
        qsort(s4,NR,8,cmp_dbl);  qsort(s5,NR,8,cmp_dbl); qsort(vm,NR,8,cmp_dbl);
        qsort(r0,NR,8,cmp_dbl); qsort(r1,NR,8,cmp_dbl); qsort(r2,NR,8,cmp_dbl); qsort(r3,NR,8,cmp_dbl);
        qsort(r4,NR,8,cmp_dbl); qsort(r5,NR,8,cmp_dbl); qsort(r6,NR,8,cmp_dbl); qsort(r13,NR,8,cmp_dbl); qsort(wp,NR,8,cmp_dbl);
        qsort(s4t,NR,8,cmp_dbl); qsort(s4o,NR,8,cmp_dbl); qsort(s4f,NR,8,cmp_dbl); qsort(s4w,NR,8,cmp_dbl);
        qsort(vz,NR,8,cmp_dbl); qsort(vr,NR,8,cmp_dbl); qsort(vf,NR,8,cmp_dbl);
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        size_t wb = e11_proof_wire_bytes(pf);
        printf("----------------------------------------------------------------------------------------------------------------\n");
        printf("[%s]\n", label);
        printf("  Honest Verify: PASS (err=0) | Zero-Pivot: %s | Adversarial Tamper Rejects: %d/5\n", is_proj ? (ok_zp ? "PASS" : "FAIL") : "N/A", rej);
        printf("  1x8 CCD0 (pow=0): Total p50=%.2f ms (p95=%.2f ms) | Useful Proven Perms/s = %.1fK/s | RSS=%.1f MB\n",
               tot[4], tot[8], (double)N_HASHES / (tot[4] * 1e-3) / 1e3, ru.ru_maxrss / 1024.0);
        printf("    Main Stages: S1=%.2f | S2=%.2f | S3A=%.2f | S4=%.2f | S5=%.2f ms\n", s1[4], s2[4], s3a[4], s4[4], s5[4]);
        printf("    S3A Prefix/Suffix Profile: Wprep=%.2f | R0=%.2f R1=%.2f R2=%.2f | R3=%.2f R4=%.2f R5=%.2f | R6-12=%.2f R13-18=%.2f ms\n",
               wp[4], r0[4], r1[4], r2[4], r3[4], r4[4], r5[4], r6[4], r13[4]);
        printf("    Stage 4 Profile:           S4_tbl=%.2f | S4_O1=%.2f | S4_Frob(O2)=%.2f | S4_WSC(17R)=%.2f ms\n",
               s4t[4], s4o[4], s4f[4], s4w[4]);
        printf("  1-Core Verify p50=%.3f ms (p95=%.3f ms) [V_ZC=%.3f | V_RS+Frob=%.3f | V_FRI=%.3f ms]\n",
               vm[4], vm[8], vz[4], vr[4], vf[4]);
        printf("  Wire = %zu B (%.2f KiB, -928 B vs B3! | Est Lossless = %zu B) | Low-Lane Rank = 1 (0 extra s_partial)\n",
               wb, wb / 1024.0, wb - (349240u - 257588u));
        if (rej != 5) return 1;
    }

    /* ---- REAL 2x8 DUAL-CCD BENCHMARKS (PERSISTENT pool0 + pool1, ZERO SPIN-THREAD CONTENTION!) ---- */
    printf("\n================================================================================================================\n");
    printf("REAL 2x8 DUAL-CCD 4-RUNG LADDER (2x 8,192 = 16,384 perms/batch, 16 Physical Cores, Cat1-256F, 156q)\n");
    printf("================================================================================================================\n");
    e11_dual_ctrl_t ctrl; memset(&ctrl, 0, sizeof(ctrl));
    pthread_barrier_init(&ctrl.bar_start, NULL, 2);
    pthread_barrier_init(&ctrl.bar_go,    NULL, 2);
    pthread_barrier_init(&ctrl.bar_end,   NULL, 2);
    pthread_t ccd1_th;
    pthread_create(&ccd1_th, NULL, e11_ccd1_loop, &ctrl);

    const char *rnames[4] = { "Rung0 B3-Cubic", "Rung1 Exp6-Quad", "Rung2 2Ch-Direct", "Rung3 2Ch-Proj" };
    for (int rung = 0; rung < 4; rung++) {
        for (int pi = 0; pi < 2; pi++) {
            int pw = (pi == 0) ? 0 : 20, nit = (pw == 0) ? 20 : 24;
            ctrl.rung = rung; ctrl.pow_bits = pw; ctrl.n_iters = nit; ctrl.done = 0;
            pthread_barrier_wait(&ctrl.bar_start);
            double s3 = 0, s4 = 0, d3, d4;
            e11_run_rung_once(rung, &pool, m, Wal, Wah, Wbl, Wbh, pw, b3pf, q6pf, pf, &d3, &d4);
            pthread_barrier_wait(&ctrl.bar_go);
            double t0 = now_sec();
            for (int it = 0; it < nit; it++) {
                m->inputs[0] = (uint8_t)it;
                e11_run_rung_once(rung, &pool, m, Wal, Wah, Wbl, Wbh, pw, b3pf, q6pf, pf, &d3, &d4);
                s3 += d3; s4 += d4;
            }
            ctrl.wall_ms[0] = (now_sec() - t0) * 1e3 / nit;
            ctrl.s3a_ms[0]  = s3 / nit;
            ctrl.s4_ms[0]   = s4 / nit;
            pthread_barrier_wait(&ctrl.bar_end);

            double wmax = (ctrl.wall_ms[0] > ctrl.wall_ms[1]) ? ctrl.wall_ms[0] : ctrl.wall_ms[1];
            double s3avg = 0.5 * (ctrl.s3a_ms[0] + ctrl.s3a_ms[1]);
            double s4avg = 0.5 * (ctrl.s4_ms[0] + ctrl.s4_ms[1]);
            double agg = (2.0 * (double)N_HASHES) / (wmax * 1e-3) / 1e3;
            struct rusage ru; getrusage(RUSAGE_SELF, &ru);
            printf("  2x8 [%-16s | pow=%2d] | S3A=%.2f | S4=%.2f | Wall/pf=%.2f ms | Amort=%.2f ms/chk | Agg=%.1fK perms/s | RSS=%.1f MB\n",
                   rnames[rung], pw, s3avg, s4avg, wmax, wmax * 0.5, agg, ru.ru_maxrss / 1024.0);
        }
    }
    ctrl.done = 1; pthread_barrier_wait(&ctrl.bar_start); pthread_join(ccd1_th, NULL);
    fflush(stdout); _Exit(0);
    return 0;
}
