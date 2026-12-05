/* ============================================================================
 * EXP 7 (PRIORITY 2): INTEGRATED GEOMETRIC WIRING — COMMON LOW-MASK LAYOUT
 *   VS DIFFERENT LOW-MASK LAYOUT + PRODUCTION WOTS+C HISTOGRAM AUDIT
 *   (Phase 1 B3 Cat1-256F, N=8,192 = 512 chains x 16 steps, 156q)
 *
 *   Compile-time mode selector (-DGEO_LAYOUT=0|1|2):
 *     0 = Independent Phase 1 B3 Control (0 B wiring overhead, 1 s_partial)
 *     1 = Different-Mask Layout: h = (c << 4) | t (time in low 4 packed bits)
 *         -> Rank 2 across 128 low lanes -> +1 extra s_partial_B (+4,096 B)
 *     2 = Common-Mask Step-Major Layout (Mithril_Opening_Payload §11):
 *         h = (c_hi << 11) | (t << 7) | c_lo (7 chain-ID bits in low 128 lanes!)
 *         -> Reuses B3's independent random z_zc[6..12] as u_c[0..6] (WITHOUT
 *            altering z_zc!), draws fresh independent z_geo, u_c[7..8], w_cell, w_bit,
 *            and folds rho_geo * W_geo directly into B3's SINGLE s_partial[128]!
 *         -> Rank 1 across 128 low lanes -> ZERO extra s_partial (0 B proof overhead!)
 *
 *   Also audits the exact production WOTS+C profile (QG-16B-W4-3ary) from
 *   binius_gpu/qg_grostl_primitives.h vs conventional base-16 WOTS+.
 * ============================================================================ */
#ifndef GEO_LAYOUT
#define GEO_LAYOUT 2
#endif
#define P1_LOG_HASHES 13
#define P1_CAT1_256
#define P1_AVX512_S5  1
#define P1_GF8_R1     1
#define P1_GF8_R2     1

#define main p1_orig_main
#include "../engine/grostl_p1_engine.c"
#undef main

#define G7_D      4
#define G7_T      16u
#define G7_C      (N_HASHES >> G7_D) /* 512 chains */
#define G7_LOG_C  (LOG_HASHES - G7_D) /* 9 */

typedef struct {
    uint8_t S_pub[G7_C][64];
    uint8_t D_pub[G7_C][64];
    uint8_t pub_digest[32];
} g7_pub_stmt_t;

static void g7_hash_pub_stmt(g7_pub_stmt_t *pub) {
    qrom_fs_t fs; qrom_fs_init(&fs, "P1-GEO-LAYOUT-PUB-V1");
    qrom_fs_absorb(&fs, pub->S_pub, sizeof(pub->S_pub));
    qrom_fs_absorb(&fs, pub->D_pub, sizeof(pub->D_pub));
    memcpy(pub->pub_digest, fs.st, 32);
}

static inline void g7_grostl_mmo_1x(const uint8_t in[64], uint8_t out[64]) {
    __m512i v = _mm512_loadu_si512(in), o0, o1, o2, o3;
    qg_grostl_p512_mmo_4x(v, v, v, v, &o0, &o1, &o2, &o3);
    _mm512_storeu_si512(out, o0);
}

/* Map (chain_id c in [0..511], step t in [0..15]) -> hash slot h in [0..8191] */
static inline uint32_t g7_hash_index(uint32_t c, uint32_t t) {
#if GEO_LAYOUT == 2
    /* Step-major: low 7 packed bits = c_lo (c & 127), upper 6 bits = (c_hi << 4) | t */
    return ((c >> 7) << 11) | (t << 7) | (c & 127u);
#else
    /* Chain-major: low 4 packed bits = t, upper 9 bits = c */
    return (c << 4) | t;
#endif
}

static void g7_generate_chains(uint8_t *inputs, g7_pub_stmt_t *pub, uint64_t seed) {
    uint64_t rng = seed;
    for (uint32_t c = 0; c < G7_C; c++) {
        uint8_t cur[64];
        for (int b = 0; b < 64; b++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            cur[b] = (uint8_t)(rng >> 56);
        }
        memcpy(pub->S_pub[c], cur, 64);
        for (uint32_t t = 0; t < G7_T; t++) {
            uint32_t h = g7_hash_index(c, t);
            memcpy(inputs + (size_t)h * 64u, cur, 64);
            uint8_t out[64]; g7_grostl_mmo_1x(cur, out); memcpy(cur, out, 64);
        }
        memcpy(pub->D_pub[c], cur, 64);
    }
    g7_hash_pub_stmt(pub);
}

static p1_fe_t g7_eval_pub_table(
    const uint8_t P[G7_C][64],
    const p1_fe_t eq_u[G7_C], const p1_fe_t eq_cell[64], const p1_fe_t eq_bit[8]
) {
    p1_fe_t total = p1_zero();
    for (int cell = 0; cell < 64; cell++) {
        p1_fe_t bit_acc[8];
        for (int b = 0; b < 8; b++) bit_acc[b] = p1_zero();
        for (uint32_t c = 0; c < G7_C; c++) {
            uint8_t bv = P[c][cell];
            p1_fe_t eu = eq_u[c];
            while (bv) {
                int b = __builtin_ctz((unsigned)bv);
                bit_acc[b] = p1_add(bit_acc[b], eu);
                bv &= (uint8_t)(bv - 1u);
            }
        }
        p1_fe_t cs = p1_zero();
        for (int b = 0; b < 8; b++) cs = p1_add(cs, p1_mul(eq_bit[b], bit_acc[b]));
        total = p1_add(total, p1_mul(eq_cell[cell], cs));
    }
    return total;
}

/* Sparse O1 worker scanning ONLY st=0 (polys[0]) and st=11 (polys[2]) = 2/12 of trace! */
typedef struct {
    const uint8_t *poly0, *poly2;
    const gf128_t *w0, *w11; /* [512] */
    const gf128_t *eq_hi;    /* [P1_N_HH] */
    gf128_t        partial_s[MAX_WORKERS][128];
} g7_o1_sp_ctx_t;

static void g7_o1_sp_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    g7_o1_sp_ctx_t *ctx = (g7_o1_sp_ctx_t *)vctx;
    uint32_t hh_per = P1_N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = (tid == nt - 1) ? P1_N_HH : hh0 + hh_per;
    __m128i *bkt = scr->bkt_32k;
    gf128_t *ps = ctx->partial_s[tid];
    memset(ps, 0, 128 * sizeof(gf128_t));
    gf128_t tmp_s[64] __attribute__((aligned(64)));

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i veh = gf128_bcast_x4(ctx->eq_hi[hh]);
        uint32_t v_base = hh << 11;
        for (int half = 0; half < 2; half++) {
            memset(bkt, 0, 8 * LUT_STRIDE * 16);
            const uint64_t *p0 = (const uint64_t *)ctx->poly0 + (size_t)v_base * 2u + (size_t)half;
            const __m128i  *w0 = (const __m128i *)ctx->w0;
            for (uint32_t u = 0; u < 512; u++) {
                uint64_t w = p0[(size_t)u * 2u]; __m128i ek = w0[u];
                bkt[0*LUT_STRIDE + (uint8_t)(w)]       = _mm_xor_si128(bkt[0*LUT_STRIDE + (uint8_t)(w)],       ek);
                bkt[1*LUT_STRIDE + (uint8_t)(w >> 8)]  = _mm_xor_si128(bkt[1*LUT_STRIDE + (uint8_t)(w >> 8)],  ek);
                bkt[2*LUT_STRIDE + (uint8_t)(w >> 16)] = _mm_xor_si128(bkt[2*LUT_STRIDE + (uint8_t)(w >> 16)], ek);
                bkt[3*LUT_STRIDE + (uint8_t)(w >> 24)] = _mm_xor_si128(bkt[3*LUT_STRIDE + (uint8_t)(w >> 24)], ek);
                bkt[4*LUT_STRIDE + (uint8_t)(w >> 32)] = _mm_xor_si128(bkt[4*LUT_STRIDE + (uint8_t)(w >> 32)], ek);
                bkt[5*LUT_STRIDE + (uint8_t)(w >> 40)] = _mm_xor_si128(bkt[5*LUT_STRIDE + (uint8_t)(w >> 40)], ek);
                bkt[6*LUT_STRIDE + (uint8_t)(w >> 48)] = _mm_xor_si128(bkt[6*LUT_STRIDE + (uint8_t)(w >> 48)], ek);
                bkt[7*LUT_STRIDE + (uint8_t)(w >> 56)] = _mm_xor_si128(bkt[7*LUT_STRIDE + (uint8_t)(w >> 56)], ek);
            }
            const uint64_t *p2 = (const uint64_t *)ctx->poly2 + (size_t)(v_base + 1536u) * 2u + (size_t)half;
            const __m128i  *w2 = (const __m128i *)ctx->w11;
            for (uint32_t u = 0; u < 512; u++) {
                uint64_t w = p2[(size_t)u * 2u]; __m128i ek = w2[u];
                bkt[0*LUT_STRIDE + (uint8_t)(w)]       = _mm_xor_si128(bkt[0*LUT_STRIDE + (uint8_t)(w)],       ek);
                bkt[1*LUT_STRIDE + (uint8_t)(w >> 8)]  = _mm_xor_si128(bkt[1*LUT_STRIDE + (uint8_t)(w >> 8)],  ek);
                bkt[2*LUT_STRIDE + (uint8_t)(w >> 16)] = _mm_xor_si128(bkt[2*LUT_STRIDE + (uint8_t)(w >> 16)], ek);
                bkt[3*LUT_STRIDE + (uint8_t)(w >> 24)] = _mm_xor_si128(bkt[3*LUT_STRIDE + (uint8_t)(w >> 24)], ek);
                bkt[4*LUT_STRIDE + (uint8_t)(w >> 32)] = _mm_xor_si128(bkt[4*LUT_STRIDE + (uint8_t)(w >> 32)], ek);
                bkt[5*LUT_STRIDE + (uint8_t)(w >> 40)] = _mm_xor_si128(bkt[5*LUT_STRIDE + (uint8_t)(w >> 40)], ek);
                bkt[6*LUT_STRIDE + (uint8_t)(w >> 48)] = _mm_xor_si128(bkt[6*LUT_STRIDE + (uint8_t)(w >> 48)], ek);
                bkt[7*LUT_STRIDE + (uint8_t)(w >> 56)] = _mm_xor_si128(bkt[7*LUT_STRIDE + (uint8_t)(w >> 56)], ek);
            }
            for (int b = 0; b < 8; b++) collapse_256_bkt_bits(bkt + b * LUT_STRIDE, &tmp_s[b * 8]);
            gf128_t *dst = ps + half * 64;
            for (int j = 0; j < 64; j += 4)
                _mm512_storeu_si512(&dst[j], _mm512_xor_si512(_mm512_loadu_si512(&dst[j]), gf128_mul_x4(veh, _mm512_load_si512(&tmp_s[j]))));
        }
    }
}

static void g7_run_sparse_o1(
    ccd_pool_t *pool, const uint8_t *poly0, const uint8_t *poly2,
    const p1_fe_t *w0, const p1_fe_t *w11, const p1_fe_t *eq_hi, p1_fe_t s_out[128]
) {
    int nt = pool->n_threads;
    gf128_t w0l[512], w0h[512], w0x[512], w11l[512], w11h[512], w11x[512];
    gf128_t ehl[P1_N_HH], ehh[P1_N_HH], ehx[P1_N_HH];
    for (int i = 0; i < 512; i++) {
        w0l[i]=w0[i].lo; w0h[i]=w0[i].hi; w0x[i]=gf128_add(w0l[i], w0h[i]);
        w11l[i]=w11[i].lo; w11h[i]=w11[i].hi; w11x[i]=gf128_add(w11l[i], w11h[i]);
    }
    for (uint32_t i = 0; i < P1_N_HH; i++) { ehl[i]=eq_hi[i].lo; ehh[i]=eq_hi[i].hi; ehx[i]=gf128_add(ehl[i], ehh[i]); }
    g7_o1_sp_ctx_t ctx; ctx.poly0 = poly0; ctx.poly2 = poly2;
    gf128_t p0[128], p1[128], px[128];
    memset(p0, 0, sizeof(p0)); memset(p1, 0, sizeof(p1)); memset(px, 0, sizeof(px));
    ctx.w0=w0l; ctx.w11=w11l; ctx.eq_hi=ehl; pool_run(pool, g7_o1_sp_worker, &ctx);
    for (int t=0; t<nt; t++) for (int u=0; u<128; u++) p0[u]=gf128_add(p0[u], ctx.partial_s[t][u]);
    ctx.w0=w0h; ctx.w11=w11h; ctx.eq_hi=ehh; pool_run(pool, g7_o1_sp_worker, &ctx);
    for (int t=0; t<nt; t++) for (int u=0; u<128; u++) p1[u]=gf128_add(p1[u], ctx.partial_s[t][u]);
    ctx.w0=w0x; ctx.w11=w11x; ctx.eq_hi=ehx; pool_run(pool, g7_o1_sp_worker, &ctx);
    for (int t=0; t<nt; t++) for (int u=0; u<128; u++) px[u]=gf128_add(px[u], ctx.partial_s[t][u]);
    for (int u = 0; u < 128; u++) {
        s_out[u].lo = gf128_add(p0[u], gf128_mul(p1[u], g_gf256_tau));
        s_out[u].hi = gf128_add(px[u], p0[u]);
    }
}

/* Fused O2 worker adding 1 extra rank-1 term on (st=0, st=11) with zero extra polys scan! */
typedef struct {
    const uint8_t       *polys[N_POLYS];
    const gf128_t       *Wp_l, *Wp_h;
    const p1_fe_t       *eq_hi;
    int                  has_extra;
    const p1_fe_t       *ex_w0, *ex_w11, *ex_eq_hi;
    const p1_frob_lut_t *fb;
    gf128_t             *Tl[N_POLYS], *El[N_POLYS], *Eh[N_POLYS];
    p1_fe_t              p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} g7_o2_ctx_t;

static void g7_o2_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    g7_o2_ctx_t *ctx = (g7_o2_ctx_t *)vctx;
    uint32_t hh_per = P1_N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = (tid == nt - 1) ? P1_N_HH : hh0 + hh_per;
    const p1_frob_lut_t *fb = ctx->fb;
    const __m512i i_even = _mm512_setr_epi64(0,1, 4,5, 8,9, 12,13);
    const __m512i i_odd  = _mm512_setr_epi64(2,3, 6,7, 10,11, 14,15);
    p1_unred_acc_t a0, a1, a2;
    p1_acc_zero(&a0); p1_acc_zero(&a1); p1_acc_zero(&a2);

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i ehl = gf128_bcast_x4(ctx->eq_hi[hh].lo), ehh = gf128_bcast_x4(ctx->eq_hi[hh].hi);
        __m512i xehl = ctx->has_extra ? gf128_bcast_x4(ctx->ex_eq_hi[hh].lo) : _mm512_setzero_si512();
        __m512i xehh = ctx->has_extra ? gf128_bcast_x4(ctx->ex_eq_hi[hh].hi) : _mm512_setzero_si512();
        uint32_t v_base = hh << 11;
        for (int p = 0; p < N_POLYS; p++) {
            const uint8_t *src = ctx->polys[p] + (size_t)v_base * 16u;
            const gf128_t *wpl = ctx->Wp_l + (size_t)p * 2048u;
            const gf128_t *wph = ctx->Wp_h + (size_t)p * 2048u;
            gf128_t *tl = ctx->Tl[p] + v_base, *el = ctx->El[p] + v_base, *eh = ctx->Eh[p] + v_base;
            for (uint32_t u = 0; u < 2048; u += 16) {
                __m512i ml[4], mh[4], fl[4], fh[4];
                for (int q = 0; q < 4; q++) {
                    __m512i wl = _mm512_loadu_si512(&wpl[u + 4*q]), wh = _mm512_loadu_si512(&wph[u + 4*q]);
                    gf256_mul_soa_x4(wl, wh, ehl, ehh, &ml[q], &mh[q]);
                    if (ctx->has_extra) {
                        if (p == 0 && (u + 4u*(uint32_t)q) < 512u) {
                            gf128_t xl_a[4], xh_a[4];
                            for (int j=0; j<4; j++) { xl_a[j]=ctx->ex_w0[u+4*q+j].lo; xh_a[j]=ctx->ex_w0[u+4*q+j].hi; }
                            __m512i al, ah;
                            gf256_mul_soa_x4(_mm512_loadu_si512(xl_a), _mm512_loadu_si512(xh_a), xehl, xehh, &al, &ah);
                            ml[q] = _mm512_xor_si512(ml[q], al); mh[q] = _mm512_xor_si512(mh[q], ah);
                        } else if (p == 2 && (u + 4u*(uint32_t)q) >= 1536u) {
                            uint32_t idx = (u + 4u*(uint32_t)q) - 1536u;
                            gf128_t xl_a[4], xh_a[4];
                            for (int j=0; j<4; j++) { xl_a[j]=ctx->ex_w11[idx+j].lo; xh_a[j]=ctx->ex_w11[idx+j].hi; }
                            __m512i al, ah;
                            gf256_mul_soa_x4(_mm512_loadu_si512(xl_a), _mm512_loadu_si512(xh_a), xehl, xehh, &al, &ah);
                            ml[q] = _mm512_xor_si512(ml[q], al); mh[q] = _mm512_xor_si512(mh[q], ah);
                        }
                    }
                }
                p1_apply_frob256_16x_soa(ml, mh, fb, fl, fh);
                __m512i tv[4];
                for (int q = 0; q < 4; q++) {
                    __m128i p0 = phi_16bytes(src + (size_t)(u + 4*q + 0) * 16u);
                    __m128i p1 = phi_16bytes(src + (size_t)(u + 4*q + 1) * 16u);
                    __m128i p2 = phi_16bytes(src + (size_t)(u + 4*q + 2) * 16u);
                    __m128i p3 = phi_16bytes(src + (size_t)(u + 4*q + 3) * 16u);
                    __m512i t = _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512(p0), p1, 1), p2, 2), p3, 3);
                    tv[q] = t;
                    _mm512_storeu_si512(&tl[u + 4*q], t);
                    _mm512_storeu_si512(&el[u + 4*q], fl[q]);
                    _mm512_storeu_si512(&eh[u + 4*q], fh[q]);
                }
                for (int pair = 0; pair < 2; pair++) {
                    __m512i t0=_mm512_permutex2var_epi64(tv[2*pair],i_even,tv[2*pair+1]);
                    __m512i t1=_mm512_permutex2var_epi64(tv[2*pair],i_odd, tv[2*pair+1]);
                    __m512i e0l=_mm512_permutex2var_epi64(fl[2*pair],i_even,fl[2*pair+1]);
                    __m512i e1l=_mm512_permutex2var_epi64(fl[2*pair],i_odd, fl[2*pair+1]);
                    __m512i e0h=_mm512_permutex2var_epi64(fh[2*pair],i_even,fh[2*pair+1]);
                    __m512i e1h=_mm512_permutex2var_epi64(fh[2*pair],i_odd, fh[2*pair+1]);
                    gf128_madd_unred_x4(t0, e0l, &a0.p0_lo, &a0.p0_hi);
                    gf128_madd_unred_x4(t0, _mm512_xor_si512(e0l, e0h), &a0.pm_lo, &a0.pm_hi);
                    gf128_madd_unred_x4(t1, e1l, &a1.p0_lo, &a1.p0_hi);
                    gf128_madd_unred_x4(t1, _mm512_xor_si512(e1l, e1h), &a1.pm_lo, &a1.pm_hi);
                    __m512i dt=_mm512_xor_si512(t0,t1), del=_mm512_xor_si512(e0l,e1l), deh=_mm512_xor_si512(e0h,e1h);
                    gf128_madd_unred_x4(dt, del, &a2.p0_lo, &a2.p0_hi);
                    gf128_madd_unred_x4(dt, _mm512_xor_si512(del, deh), &a2.pm_lo, &a2.pm_hi);
                }
            }
        }
    }
    ctx->p_s0[tid] = p1_acc_finish(&a0);
    ctx->p_s1[tid] = p1_acc_finish(&a1);
    ctx->p_s2[tid] = p1_acc_finish(&a2);
}

typedef struct {
    p1_proof_t base;
    uint8_t    pub_digest[32];
#if GEO_LAYOUT == 1
    p1_fe_t    s_partial_B[128]; /* +4,096 B ONLY in different-mask layout! */
#endif
} g7_proof_t;

typedef struct {
    double s1_ms, s2_ms, s3a_ms, wire_ms, s4_o1_ms, s4_o2_ms, s5_ms, total_ms;
} g7_timings_t;

typedef struct {
    double v_zc_ms, v_pub_ms, v_rs_ms, v_fri_ms, v_tot_ms;
} g7_vtimings_t;

static size_t g7_proof_wire_bytes(const g7_proof_t *gpf) {
    size_t b = p1_proof_wire_bytes(&gpf->base) + 32u;
#if GEO_LAYOUT == 1
    b += sizeof(gpf->s_partial_B); /* +4,096 B */
#endif
    return b;
}

static void g7_prove(
    ccd_pool_t *pool, p1_mem_t *m, const g7_pub_stmt_t *pub,
    int n_queries, int pow_bits, g7_proof_t *gpf, g7_timings_t *tm
) {
    p1_proof_t *pf = &gpf->base;
    memcpy(gpf->pub_digest, pub->pub_digest, 32);
    int nt = pool->n_threads;
    pf->n_queries = n_queries; pf->pow_bits = pow_bits;

    /* STAGE 1 & 2 */
    double t0 = now_sec();
    p1_wit_ctx_t wctx = { m->inputs, m->X_bytes, m->Y_bytes, { m->polys[0], m->polys[1], m->polys[2] } };
    pool_run(pool, p1_stage1_worker, &wctx);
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

    /* STAGE 3A: Exact Unmodified B3 Cubic Zerocheck */
    qrom_fs_t fs; qrom_fs_init(&fs, "P1-GEO-LAYOUT-B3-V1");
    qrom_fs_absorb(&fs, gpf->pub_digest, 32);
    qrom_fs_absorb(&fs, pf->commit_root, 32);
    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = p1_fs_squeeze(&fs, 10u + (uint32_t)k);
    p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = p1_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam_A[r] = gp; gp = p1_mul(gp, gamma); gam_B[r] = gp; gp = p1_mul(gp, gamma); }

    for (int d = 0; d <= LOG_HASHES; d++) {
        uint32_t cnt = N_HASHES >> d;
        p1_build_eq_lsb(r_zc + LOG_CELLS + d, LOG_HASHES - d, m->eq_hash_lvl[d]);
        for (uint32_t i = 0; i < cnt; i++) { m->eq_h_lo[d][i] = m->eq_hash_lvl[d][i].lo; m->eq_h_hi[d][i] = m->eq_hash_lvl[d][i].hi; }
    }
    p1_build_eq_psi_4way(m->eq_h_lo[0], N_HASHES, m->eq_psi_lo);
    p1_build_eq_psi_4way(m->eq_h_hi[0], N_HASHES, m->eq_psi_hi);
    { /* R0 */
        p1_fe_t eq_c[32]; p1_build_eq_lsb(r_zc + 1, 5, eq_c);
        p1_zc_r0_ctx_t rc = { m->inputs, m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, eq_c, gam_A, gam_B };
        pool_run(pool, p1_zc_r0_worker, &rc);
        p1_fe_t q0=p1_zero(), q2=p1_zero(), q3=p1_zero();
        for (int t=0; t<nt; t++) { q0=p1_add(q0,rc.p_q0[t]); q2=p1_add(q2,rc.p_q2[t]); q3=p1_add(q3,rc.p_q3[t]); }
        pf->zc_q0[0]=q0; pf->zc_q2[0]=q2; pf->zc_q3[0]=q3;
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[0]=p1_fs_squeeze(&fs,100);
    }
    { /* R1 */
        p1_fe_t eq_c[16]; p1_build_eq_lsb(r_zc + 2, 4, eq_c);
        p1_zc_r1_gf8_ctx_t rc = { m->inputs, m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, eq_c, gam_A, gam_B, z_zc[0] };
        pool_run(pool, p1_zc_r1_gf8_worker, &rc);
        p1_fe_t q0=p1_zero(), q2=p1_zero(), q3=p1_zero();
        for (int t=0; t<nt; t++) { q0=p1_add(q0,rc.p_q0[t]); q2=p1_add(q2,rc.p_q2[t]); q3=p1_add(q3,rc.p_q3[t]); }
        pf->zc_q0[1]=q0; pf->zc_q2[1]=q2; pf->zc_q3[1]=q3;
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[1]=p1_fs_squeeze(&fs,101);
    }
    { /* R2 */
        p1_fe_t eq_c[8]; p1_build_eq_lsb(r_zc + 3, 3, eq_c);
        p1_zc_r2_gf8_ctx_t rc = { m->inputs, m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, eq_c, gam_A, gam_B };
        p1_build_eq_lsb(z_zc, 2, rc.eq_fold);
        pool_run(pool, p1_zc_r2_gf8_worker, &rc);
        p1_fe_t q0=p1_zero(), q2=p1_zero(), q3=p1_zero();
        for (int t=0; t<nt; t++) { q0=p1_add(q0,rc.p_q0[t]); q2=p1_add(q2,rc.p_q2[t]); q3=p1_add(q3,rc.p_q3[t]); }
        pf->zc_q0[2]=q0; pf->zc_q2[2]=q2; pf->zc_q3[2]=q3;
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[2]=p1_fs_squeeze(&fs,102);
    }
    for (int rk = 3; rk <= 5; rk++) {
        p1_fe_t eq_fold[32], eq_rem[16]; gf128_t ef_l[32], ef_h[32];
        p1_build_eq_lsb(z_zc, rk, eq_fold);
        for (int k = 0; k < (1 << rk); k++) { ef_l[k] = eq_fold[k].lo; ef_h[k] = eq_fold[k].hi; }
        if (rk < 5) p1_build_eq_lsb(r_zc + rk + 1, 5 - rk, eq_rem); else eq_rem[0] = p1_one();
        p1_zc_stream_ctx_t sc __attribute__((aligned(64))) = {
            .inputs=m->inputs, .X_bytes=m->X_bytes, .Y_bytes=m->Y_bytes,
            .eq_h_lo=m->eq_h_lo[0], .eq_h_hi=m->eq_h_hi[0], .eq_rem=eq_rem, .gam_A=gam_A, .gam_B=gam_B, .rk=rk,
            .X_lo_out=(rk==5)?m->X_al:NULL, .X_hi_out=(rk==5)?m->X_ah:NULL,
            .Y_lo_out=(rk==5)?m->Y_al:NULL, .Y_hi_out=(rk==5)?m->Y_ah:NULL
        };
        build_vpshufb_eq_lut(ef_l, 1 << rk, sc.lut_lo_l, sc.lut_hi_l);
        build_vpshufb_eq_lut(ef_h, 1 << rk, sc.lut_lo_h, sc.lut_hi_h);
        pool_run(pool, p1_zc_stream_worker, &sc);
        p1_fe_t q0=p1_zero(), q2=p1_zero(), q3=p1_zero();
        for (int t=0; t<nt; t++) { q0=p1_add(q0,sc.p_q0[t]); q2=p1_add(q2,sc.p_q2[t]); q3=p1_add(q3,sc.p_q3[t]); }
        pf->zc_q0[rk]=q0; pf->zc_q2[rk]=q2; pf->zc_q3[rk]=q3;
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[rk]=p1_fs_squeeze(&fs,100u+(uint32_t)rk);
    }
    gf128_t *Xcl=m->X_al, *Xch=m->X_ah, *Ycl=m->Y_al, *Ych=m->Y_ah;
    gf128_t *Xnl=m->X_bl, *Xnh=m->X_bh, *Ynl=m->Y_bl, *Ynh=m->Y_bh;
    uint32_t cur_h = N_HASHES << 1;
    for (int rk = 6; rk < LOG_ZC; rk++) {
        cur_h >>= 1;
        int d = rk - LOG_CELLS + 1;
        p1_zc_mat_ctx_t mc = { Xcl, Xch, Ycl, Ych, Xnl, Xnh, Ynl, Ynh, m->eq_h_lo[d], m->eq_h_hi[d], gam_A, gam_B, z_zc[rk - 1], cur_h };
        p1_fe_t q0=p1_zero(), q2=p1_zero(), q3=p1_zero();
        if (cur_h >= (uint32_t)(nt * 8)) {
            pool_run(pool, p1_zc_mat_worker, &mc);
            for (int t=0; t<nt; t++) { q0=p1_add(q0,mc.p_q0[t]); q2=p1_add(q2,mc.p_q2[t]); q3=p1_add(q3,mc.p_q3[t]); }
        } else { p1_zc_mat_worker(0, 1, &mc, NULL); q0=mc.p_q0[0]; q2=mc.p_q2[0]; q3=mc.p_q3[0]; }
        pf->zc_q0[rk]=q0; pf->zc_q2[rk]=q2; pf->zc_q3[rk]=q3;
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[rk]=p1_fs_squeeze(&fs,100u+(uint32_t)rk);
        gf128_t *t;
        t=Xcl; Xcl=Xnl; Xnl=t; t=Ycl; Ycl=Ynl; Ynl=t;
        t=Xch; Xch=Xnh; Xnh=t; t=Ych; Ych=Ynh; Ynh=t;
    }
    for (int r = 0; r < N_ROUNDS; r++) {
        p1_fe_t x0={Xcl[2*r],Xch[2*r]}, x1={Xcl[2*r+1],Xch[2*r+1]};
        p1_fe_t y0={Ycl[2*r],Ych[2*r]}, y1={Ycl[2*r+1],Ych[2*r+1]};
        pf->X_claim[r] = p1_add(x0, p1_mul(z_zc[LOG_ZC - 1], p1_add(x0, x1)));
        pf->Y_claim[r] = p1_add(y0, p1_mul(z_zc[LOG_ZC - 1], p1_add(y0, y1)));
    }
    qrom_fs_absorb(&fs, pf->X_claim, sizeof(pf->X_claim));
    qrom_fs_absorb(&fs, pf->Y_claim, sizeof(pf->Y_claim));
    double t3a = now_sec();

    /* STAGE 3B: GEOMETRIC WEIGHT GENERATION (0 SUMCHECK ROUNDS!) */
    p1_fe_t ex_w0[512], ex_w11[512], ex_eq_hi[P1_N_HH];
    int has_extra_rs = 0;
#if GEO_LAYOUT == 1
    p1_fe_t z_geo = p1_fs_squeeze(&fs, 700);
    p1_fe_t u_c[G7_LOG_C], w_cell[6], w_bit[3];
    for (int i = 0; i < G7_LOG_C; i++) u_c[i]    = p1_fs_squeeze(&fs, 710u + (uint32_t)i);
    for (int i = 0; i < 6; i++)        w_cell[i] = p1_fs_squeeze(&fs, 730u + (uint32_t)i);
    for (int i = 0; i < 3; i++)        w_bit[i]  = p1_fs_squeeze(&fs, 740u + (uint32_t)i);
    p1_fe_t eq_wc[64], eq_wb[8];
    p1_build_eq_lsb(w_cell, 6, eq_wc); p1_build_eq_lsb(w_bit, 3, eq_wb);
    p1_build_eq_lsb(u_c + 3, P1_LOG_HH, ex_eq_hi);
    p1_fe_t c_M = p1_add(p1_one(), z_geo), c_O = z_geo;
    p1_fe_t w_geo_0[512], w_geo_11[512];
    for (int cell = 0; cell < 64; cell++) {
        p1_fe_t wcM = p1_mul(c_M, eq_wc[cell]), wcO = p1_mul(c_O, eq_wc[cell]);
        for (int b = 0; b < 8; b++) { w_geo_0[cell*8+b]=p1_mul(wcM,eq_wb[b]); w_geo_11[cell*8+b]=p1_mul(wcO,eq_wb[b]); }
    }
#elif GEO_LAYOUT == 2
    /* COMMON-MASK STEP-MAJOR LAYOUT:
     * Reuse B3's independent random z_zc[6..12] as u_c[0..6] (NEVER altering z_zc!);
     * draw fresh independent z_geo, u_hi[0..1], w_cell[0..5], w_bit[0..2], and rho_geo! */
    p1_fe_t z_geo = p1_fs_squeeze(&fs, 700);
    p1_fe_t u_hi[2], w_cell[6], w_bit[3];
    for (int i = 0; i < 2; i++) u_hi[i]   = p1_fs_squeeze(&fs, 710u + (uint32_t)i);
    for (int i = 0; i < 6; i++) w_cell[i] = p1_fs_squeeze(&fs, 730u + (uint32_t)i);
    for (int i = 0; i < 3; i++) w_bit[i]  = p1_fs_squeeze(&fs, 740u + (uint32_t)i);
    p1_fe_t rho_geo = p1_fs_squeeze(&fs, 750);
    p1_fe_t z0 = z_geo, z1 = p1_sq(z0), z2 = p1_sq(z1), z3 = p1_sq(z2);
    p1_fe_t pt_hi_B[6] = { z0, z1, z2, z3, u_hi[0], u_hi[1] };
    p1_build_eq_lsb(pt_hi_B, P1_LOG_HH, ex_eq_hi);
    p1_fe_t eq_wc[64], eq_wb[8];
    p1_build_eq_lsb(w_cell, 6, eq_wc); p1_build_eq_lsb(w_bit, 3, eq_wb);
    p1_fe_t c_M = p1_mul(rho_geo, p1_add(p1_one(), z_geo)), c_O = p1_mul(rho_geo, z_geo);
    for (int cell = 0; cell < 64; cell++) {
        p1_fe_t wcM = p1_mul(c_M, eq_wc[cell]), wcO = p1_mul(c_O, eq_wc[cell]);
        for (int b = 0; b < 8; b++) { ex_w0[cell*8+b]=p1_mul(wcM,eq_wb[b]); ex_w11[cell*8+b]=p1_mul(wcO,eq_wb[b]); }
    }
    has_extra_rs = 1;
#endif
    double t3b = now_sec();

    /* STAGE 4: RING-SWITCH O1 (1 s_partial in Mode 0 & Mode 2; 2 s_partial in Mode 1!) */
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix[64];
    p1_compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    p1_build_eq_lsb(z_zc, LOG_CELLS, eq_c);
    p1_compute_grostl_wmix(eq_c, W_mix);
    p1_fe_t W_state[12][512];
    for (int st = 0; st < 12; st++)
        for (int c = 0; c < 64; c++) {
            p1_fe_t ca = p1_mul(a_st[st], eq_c[c]), cd = p1_mul(d_st[st], W_mix[c]);
            for (int b = 0; b < 8; b++)
                W_state[st][8*c+b] = p1_add(p1_mul_base(ca, IOTA16_BASIS[b]), p1_mul_base(cd, g_omega_tilde[b]));
        }
    p1_fe_t eq_hi[P1_N_HH]; p1_build_eq_lsb(z_zc + LOG_CELLS + 7, P1_LOG_HH, eq_hi);

    gf128_t W_sx[12 * 512], ehl[P1_N_HH], ehh[P1_N_HH], ehx[P1_N_HH];
    for (int i = 0; i < 12 * 512; i++) { m->Wp_l[i]=W_state[i/512][i%512].lo; m->Wp_h[i]=W_state[i/512][i%512].hi; W_sx[i]=gf128_add(m->Wp_l[i], m->Wp_h[i]); }
    for (uint32_t i = 0; i < P1_N_HH; i++) { ehl[i]=eq_hi[i].lo; ehh[i]=eq_hi[i].hi; ehx[i]=gf128_add(ehl[i], ehh[i]); }
    p1_o1_ctx_t o1c; for (int p = 0; p < N_POLYS; p++) o1c.polys[p] = m->polys[p];
    gf128_t sp0[128], sp1[128], spx[128];
    memset(sp0, 0, sizeof(sp0)); memset(sp1, 0, sizeof(sp1)); memset(spx, 0, sizeof(spx));
    o1c.W_state=m->Wp_l; o1c.eq_hi=ehl; pool_run(pool, p1_o1_worker, &o1c);
    for (int t=0; t<nt; t++) for (int u=0; u<128; u++) sp0[u]=gf128_add(sp0[u], o1c.partial_s[t][u]);
    o1c.W_state=m->Wp_h; o1c.eq_hi=ehh; pool_run(pool, p1_o1_worker, &o1c);
    for (int t=0; t<nt; t++) for (int u=0; u<128; u++) sp1[u]=gf128_add(sp1[u], o1c.partial_s[t][u]);
    o1c.W_state=W_sx;    o1c.eq_hi=ehx; pool_run(pool, p1_o1_worker, &o1c);
    for (int t=0; t<nt; t++) for (int u=0; u<128; u++) spx[u]=gf128_add(spx[u], o1c.partial_s[t][u]);
    for (int u = 0; u < 128; u++) {
        pf->s_partial[u].lo = gf128_add(sp0[u], gf128_mul(sp1[u], g_gf256_tau));
        pf->s_partial[u].hi = gf128_add(spx[u], sp0[u]);
    }

#if GEO_LAYOUT == 1
    qrom_fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));
    g7_run_sparse_o1(pool, m->polys[0], m->polys[2], w_geo_0, w_geo_11, ex_eq_hi, gpf->s_partial_B);
    qrom_fs_absorb(&fs, gpf->s_partial_B, sizeof(gpf->s_partial_B));
    p1_fe_t rho_geo = p1_fs_squeeze(&fs, 810);
    for (int i = 0; i < 512; i++) { ex_w0[i]=p1_mul(rho_geo, w_geo_0[i]); ex_w11[i]=p1_mul(rho_geo, w_geo_11[i]); }
    has_extra_rs = 1;
#elif GEO_LAYOUT == 2
    /* COMMON-MASK: Add sparse 2/12-state contribution directly into pf->s_partial[128] -> ZERO extra partial! */
    p1_fe_t s_geo_add[128];
    g7_run_sparse_o1(pool, m->polys[0], m->polys[2], ex_w0, ex_w11, ex_eq_hi, s_geo_add);
    for (int u = 0; u < 128; u++) pf->s_partial[u] = p1_add(pf->s_partial[u], s_geo_add[u]);
    qrom_fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));
#else
    qrom_fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));
#endif
    double t4_o1 = now_sec();

    /* O2 + WSC + FRI (identical 1-pass fused O2!) */
    p1_fe_t alpha = p1_fs_squeeze(&fs, 210);
    p1_build_frob_lut(alpha, m->fb);
    g7_o2_ctx_t o2 = {
        { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, eq_hi,
        has_extra_rs, ex_w0, ex_w11, ex_eq_hi, m->fb,
        { m->Tl_a[0], m->Tl_a[1], m->Tl_a[2] }, { m->El_a[0], m->El_a[1], m->El_a[2] }, { m->Eh_a[0], m->Eh_a[1], m->Eh_a[2] }
    };
    pool_run(pool, g7_o2_worker, &o2);
    p1_fe_t s0=p1_zero(), s1=p1_zero(), s2=p1_zero();
    for (int t=0; t<nt; t++) { s0=p1_add(s0,o2.p_s0[t]); s1=p1_add(s1,o2.p_s1[t]); s2=p1_add(s2,o2.p_s2[t]); }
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
            for (int t=0; t<nt; t++) { s0=p1_add(s0,sc.p_s0[t]); s1=p1_add(s1,sc.p_s1[t]); s2=p1_add(s2,sc.p_s2[t]); }
        } else { p1_sc_worker(0,1,&sc,NULL); s0=sc.p_s0[0]; s1=sc.p_s1[0]; s2=sc.p_s2[0]; }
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

    /* STAGE 5: Coupled FRI + PoW + 156 Queries */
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
        s0 = p1_add(s0, p1_mul(tv[0], ev[0])); s1 = p1_add(s1, p1_mul(tv[1], ev[1]));
        s2 = p1_add(s2, p1_mul(p1_add(tv[0], tv[1]), p1_add(ev[0], ev[1])));
    }
    free(eq_col);
    pf->fsc_s0[0]=s0; pf->fsc_s1[0]=s1; pf->fsc_s2[0]=s2;
    p1_f0_ntt_ctx_t fc = { m->Tfl_a, m->Tfh_a, m->F_buf[0] };
    pool_run(pool, p1_f0_ntt_worker, &fc);
    gf128_t *Tfcl=m->Tfl_a,*Tfch=m->Tfh_a,*Tfnl=m->Tfl_b,*Tfnh=m->Tfh_b;
    gf128_t *Efcl=m->Efl_a,*Efch=m->Efh_a,*Efnl=m->Efl_b,*Efnh=m->Efh_b;
    uint32_t fcur = N_K; int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        p1_fe_t msg[3]={pf->fsc_s0[i],pf->fsc_s1[i],pf->fsc_s2[i]}; qrom_fs_absorb(&fs,msg,sizeof(msg));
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
            qrom_fs_absorb(&fs, pf->fri_roots[fri_r], 32); fri_r++;
        }
        if (i + 1 < LOG_K) {
            fcur >>= 1;
            p1_sc_ctx_t sc = { .T_lo_in={Tfcl},.T_hi_in={Tfch},.E_lo_in={Efcl},.E_hi_in={Efch},
                               .T_lo_out={Tfnl},.T_hi_out={Tfnh},.E_lo_out={Efnl},.E_hi_out={Efnh},
                               .n_polys=1,.t_is_base=0,.n_out=fcur,.ch=zi };
            s0=s1=s2=p1_zero();
            if (fcur >= (uint32_t)(nt * 8)) {
                pool_run(pool, p1_sc_worker, &sc);
                for (int t=0; t<nt; t++) { s0=p1_add(s0,sc.p_s0[t]); s1=p1_add(s1,sc.p_s1[t]); s2=p1_add(s2,sc.p_s2[t]); }
            } else { p1_sc_worker(0,1,&sc,NULL); s0=sc.p_s0[0]; s1=sc.p_s1[0]; s2=sc.p_s2[0]; }
            pf->fsc_s0[i+1]=s0; pf->fsc_s1[i+1]=s1; pf->fsc_s2[i+1]=s2;
            gf128_t *t; t=Tfcl;Tfcl=Tfnl;Tfnl=t; t=Efcl;Efcl=Efnl;Efnl=t; t=Tfch;Tfch=Tfnh;Tfnh=t; t=Efch;Efch=Efnh;Efnh=t;
        }
    }
    memcpy(pf->F_final, m->F_buf[9], sizeof(pf->F_final));
    qrom_fs_absorb(&fs, pf->F_final, sizeof(pf->F_final));
    if (pow_bits > 0) {
        p1_pow_ctx_t pc; memcpy(pc.fs_rate, fs.st, 32); pc.pow_bits = pow_bits;
        atomic_store(&pc.found, 0); pc.winner_nonce = 0; pool_run(pool, p1_pow_worker, &pc);
        pf->pow_nonce = pc.winner_nonce; qrom_fs_absorb(&fs, &pf->pow_nonce, sizeof(uint64_t));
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
    qe.pf = pf; pool_run(pool, p1_qeval_worker, &qe);
    double t5 = now_sec();
    if (tm) {
        tm->s1_ms=(t1-t0)*1e3; tm->s2_ms=(t2-t1)*1e3; tm->s3a_ms=(t3a-t2)*1e3; tm->wire_ms=(t3b-t3a)*1e3;
        tm->s4_o1_ms=(t4_o1-t3b)*1e3; tm->s4_o2_ms=(t4-t4_o1)*1e3; tm->s5_ms=(t5-t4)*1e3; tm->total_ms=(t5-t0)*1e3;
    }
}

/* ==================== COMPLETE 1-CORE END-TO-END VERIFIER ==================== */
static int g7_verify(const g7_proof_t *gpf, const g7_pub_stmt_t *pub, int *err_code, g7_vtimings_t *vt) {
    double tv0 = now_sec();
    const p1_proof_t *pf = &gpf->base;
    if (memcmp(gpf->pub_digest, pub->pub_digest, 32) != 0) { *err_code = 100; return 0; }
    qrom_fs_t fs; qrom_fs_init(&fs, "P1-GEO-LAYOUT-B3-V1");
    qrom_fs_absorb(&fs, gpf->pub_digest, 32);
    qrom_fs_absorb(&fs, pf->commit_root, 32);

    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = p1_fs_squeeze(&fs, 10u + (uint32_t)k);
    p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = p1_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam_A[r] = gp; gp = p1_mul(gp, gamma); gam_B[r] = gp; gp = p1_mul(gp, gamma); }
    p1_fe_t claim = p1_zero();
    for (int rk = 0; rk < LOG_ZC; rk++) {
        p1_fe_t q0 = pf->zc_q0[rk], q2 = pf->zc_q2[rk], q3 = pf->zc_q3[rk];
        p1_fe_t q1 = p1_mul(p1_add(claim, p1_mul(p1_add(p1_one(), r_zc[rk]), q0)), p1_inv(r_zc[rk]));
        if (rk == 0 && (!p1_eq(q0, p1_zero()) || !p1_eq(q1, p1_zero()))) { *err_code = 1; return 0; }
        p1_fe_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[rk] = p1_fs_squeeze(&fs, 100u + (uint32_t)rk);
        claim = (rk <= 2) ? p1_lagrange3(q0, q1, q2, q3, z_zc[rk], g_w2, g_w3, g_inv6)
                          : p1_lagrange3(q0, q1, q2, q3, z_zc[rk], g_w2_ext, g_w3_ext, g_inv6_ext);
    }
    p1_fe_t zc_rhs = p1_zero();
    for (int r = 0; r < N_ROUNDS; r++) {
        p1_fe_t x = pf->X_claim[r], y = pf->Y_claim[r], x2 = p1_sq(x), y2 = p1_sq(y);
        zc_rhs = p1_add(zc_rhs, p1_mul(gam_A[r], p1_add(p1_mul(x2, y), x)));
        zc_rhs = p1_add(zc_rhs, p1_mul(gam_B[r], p1_add(p1_mul(y2, x), y)));
    }
    if (!p1_eq(claim, zc_rhs)) { *err_code = 2; return 0; }
    qrom_fs_absorb(&fs, pf->X_claim, sizeof(pf->X_claim));
    qrom_fs_absorb(&fs, pf->Y_claim, sizeof(pf->Y_claim));
    double tv1 = now_sec();

#if GEO_LAYOUT == 1
    p1_fe_t z_geo = p1_fs_squeeze(&fs, 700);
    p1_fe_t u_c[G7_LOG_C], w_cell[6], w_bit[3];
    for (int i = 0; i < G7_LOG_C; i++) u_c[i]    = p1_fs_squeeze(&fs, 710u + (uint32_t)i);
    for (int i = 0; i < 6; i++)        w_cell[i] = p1_fs_squeeze(&fs, 730u + (uint32_t)i);
    for (int i = 0; i < 3; i++)        w_bit[i]  = p1_fs_squeeze(&fs, 740u + (uint32_t)i);
    p1_fe_t z0=z_geo, z1=p1_sq(z0), z2=p1_sq(z1), z3=p1_sq(z2), z4=p1_sq(z3);
    p1_fe_t eq_u[G7_C], eq_wc[64], eq_wb[8];
    p1_build_eq_lsb(u_c, G7_LOG_C, eq_u); p1_build_eq_lsb(w_cell, 6, eq_wc); p1_build_eq_lsb(w_bit, 3, eq_wb);
    p1_fe_t S_val = g7_eval_pub_table(pub->S_pub, eq_u, eq_wc, eq_wb);
    p1_fe_t D_val = g7_eval_pub_table(pub->D_pub, eq_u, eq_wc, eq_wb);
    p1_fe_t y_geo = p1_add(p1_mul(p1_add(p1_one(), z4), S_val), p1_mul(z4, D_val));
#elif GEO_LAYOUT == 2
    p1_fe_t z_geo = p1_fs_squeeze(&fs, 700);
    p1_fe_t u_hi[2], w_cell[6], w_bit[3];
    for (int i = 0; i < 2; i++) u_hi[i]   = p1_fs_squeeze(&fs, 710u + (uint32_t)i);
    for (int i = 0; i < 6; i++) w_cell[i] = p1_fs_squeeze(&fs, 730u + (uint32_t)i);
    for (int i = 0; i < 3; i++) w_bit[i]  = p1_fs_squeeze(&fs, 740u + (uint32_t)i);
    p1_fe_t rho_geo = p1_fs_squeeze(&fs, 750);
    p1_fe_t z0=z_geo, z1=p1_sq(z0), z2=p1_sq(z1), z3=p1_sq(z2), z4=p1_sq(z3);
    p1_fe_t u_all[G7_LOG_C];
    for (int i = 0; i < 7; i++) u_all[i] = z_zc[LOG_CELLS + i]; /* COMMON LOW MASK! */
    u_all[7] = u_hi[0]; u_all[8] = u_hi[1];
    p1_fe_t eq_u[G7_C], eq_wc[64], eq_wb[8];
    p1_build_eq_lsb(u_all, G7_LOG_C, eq_u); p1_build_eq_lsb(w_cell, 6, eq_wc); p1_build_eq_lsb(w_bit, 3, eq_wb);
    p1_fe_t S_val = g7_eval_pub_table(pub->S_pub, eq_u, eq_wc, eq_wb);
    p1_fe_t D_val = g7_eval_pub_table(pub->D_pub, eq_u, eq_wc, eq_wb);
    p1_fe_t y_geo = p1_add(p1_mul(p1_add(p1_one(), z4), S_val), p1_mul(z4, D_val));
#endif
    double tv2 = now_sec();

    /* Stage 4 Ring-Switch Verification */
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix[64];
    p1_compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    p1_build_eq_lsb(z_zc, LOG_CELLS, eq_c);
    p1_compute_grostl_wmix(eq_c, W_mix);
    p1_fe_t y_exp = p1_zero();
    for (int r = 0; r < N_ROUNDS; r++) {
        p1_fe_t rcp = p1_zero();
        for (int col = 0; col < 8; col++) rcp = p1_add(rcp, p1_mul_base(eq_c[8*col], iota8_gf128((uint8_t)((col<<4)^r))));
        p1_fe_t term = p1_add(pf->X_claim[r], rcp);
        if (r > 0) term = p1_add(term, p1_from_base(iota8_gf128(0xA5)));
        y_exp = p1_add(y_exp, p1_mul(eta_pow[r], term));
        y_exp = p1_add(y_exp, p1_mul(eta_pow[10 + r], pf->Y_claim[r]));
    }
    y_exp = p1_add(y_exp, p1_mul(eta_pow[20], p1_from_base(iota8_gf128(0xA5))));
#if GEO_LAYOUT == 2
    y_exp = p1_add(y_exp, p1_mul(rho_geo, y_geo)); /* COMBINED SINGLE DOT PRODUCT! */
#endif
    p1_fe_t eq_lo[128]; p1_build_eq_lsb(z_zc + LOG_CELLS, 7, eq_lo);
    p1_fe_t y_got = p1_zero();
    for (int u = 0; u < 128; u++) y_got = p1_add(y_got, p1_mul(eq_lo[u], pf->s_partial[u]));
    if (!p1_eq(y_got, y_exp)) { *err_code = 3; return 0; }
    qrom_fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));

    p1_fe_t s_comb[128]; memcpy(s_comb, pf->s_partial, sizeof(s_comb));
#if GEO_LAYOUT == 1
    p1_fe_t pt_lo_B[7] = { z0, z1, z2, z3, u_c[0], u_c[1], u_c[2] };
    p1_fe_t eq_lo_B[128]; p1_build_eq_lsb(pt_lo_B, 7, eq_lo_B);
    p1_fe_t y_got_B = p1_zero();
    for (int u = 0; u < 128; u++) y_got_B = p1_add(y_got_B, p1_mul(eq_lo_B[u], gpf->s_partial_B[u]));
    if (!p1_eq(y_got_B, y_geo)) { *err_code = 102; return 0; }
    qrom_fs_absorb(&fs, gpf->s_partial_B, sizeof(gpf->s_partial_B));
    p1_fe_t rho_geo = p1_fs_squeeze(&fs, 810);
    for (int u = 0; u < 128; u++) s_comb[u] = p1_add(s_comb[u], p1_mul(rho_geo, gpf->s_partial_B[u]));
#endif

    p1_fe_t alpha = p1_fs_squeeze(&fs, 210);
    p1_fe_t c_frob[256], cf = p1_one();
    for (int k = 0; k < 256; k++) { c_frob[k] = cf; cf = p1_mul(cf, alpha); }
    p1_fe_t wsc_claim = p1_zero();
    for (int u = 0; u < 128; u++) {
        p1_fe_t su = s_comb[u], phi_su = p1_zero();
        for (int k = 0; k < 256; k++) { phi_su = p1_add(phi_su, p1_mul(c_frob[k], su)); su = p1_sq(su); }
        wsc_claim = p1_add(wsc_claim, p1_mul_base(phi_su, g_beta[u]));
    }
    p1_fe_t z_open[LOG_OUTER];
    for (int r = 0; r < LOG_OUTER; r++) {
        if (!p1_eq(p1_add(pf->wsc_s0[r], pf->wsc_s1[r]), wsc_claim)) { *err_code = 4; return 0; }
        p1_fe_t msg[3] = { pf->wsc_s0[r], pf->wsc_s1[r], pf->wsc_s2[r] }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_open[r] = p1_fs_squeeze(&fs, 300u + (uint32_t)r);
        p1_fe_t z = z_open[r];
        wsc_claim = p1_add(pf->wsc_s0[r], p1_add(p1_mul(z, p1_add(wsc_claim, pf->wsc_s2[r])), p1_mul(p1_sq(z), pf->wsc_s2[r])));
    }

    p1_fe_t eq_b[8], eq_oc[64], eq_s[4];
    p1_build_eq_lsb(z_open, 3, eq_b); p1_build_eq_lsb(z_open + 3, 6, eq_oc); p1_build_eq_lsb(z_open + 9, 2, eq_s);
    p1_fe_t a_c[12], d_c[12], b1_c[8], b2_c[8], wm_c[64], zc_c[6], zh_c[P1_LOG_HH];
    memcpy(a_c, a_st, sizeof(a_c)); memcpy(d_c, d_st, sizeof(d_c));
    for (int b = 0; b < 8; b++) { b1_c[b] = p1_from_base(IOTA16_BASIS[b]); b2_c[b] = p1_from_base(g_omega_tilde[b]); }
    memcpy(wm_c, W_mix, sizeof(wm_c));
    for (int j = 0; j < 6; j++) zc_c[j] = z_zc[j];
    for (int j = 0; j < P1_LOG_HH; j++) zh_c[j] = z_zc[LOG_CELLS + 7 + j];
#if GEO_LAYOUT > 0
    p1_fe_t rg_c = rho_geo, zg_c = z_geo, wc_c[6], wb_c[3], ex_hh_c[P1_LOG_HH];
    for (int j = 0; j < 6; j++) wc_c[j] = w_cell[j];
    for (int j = 0; j < 3; j++) wb_c[j] = w_bit[j];
  #if GEO_LAYOUT == 1
    for (int j = 0; j < P1_LOG_HH; j++) ex_hh_c[j] = u_c[3 + j];
  #else
    ex_hh_c[0]=z0; ex_hh_c[1]=z1; ex_hh_c[2]=z2; ex_hh_c[3]=z3; ex_hh_c[4]=u_hi[0]; ex_hh_c[5]=u_hi[1];
  #endif
#endif

    p1_fe_t E_eval[N_POLYS] = { p1_zero(), p1_zero(), p1_zero() };
    for (int k = 0; k < 256; k++) {
        p1_fe_t eq_hh = p1_one();
        for (int j = 0; j < P1_LOG_HH; j++) eq_hh = p1_mul(eq_hh, p1_add(p1_one(), p1_add(zh_c[j], z_open[11 + j])));
        p1_fe_t C1 = p1_one();
        for (int j = 0; j < 6; j++) C1 = p1_mul(C1, p1_add(p1_one(), p1_add(zc_c[j], z_open[3 + j])));
        p1_fe_t C2 = p1_zero();
        for (int c = 0; c < 64; c++) C2 = p1_add(C2, p1_mul(eq_oc[c], wm_c[c]));
        p1_fe_t B1 = p1_zero(), B2 = p1_zero();
        for (int b = 0; b < 8; b++) { B1 = p1_add(B1, p1_mul(eq_b[b], b1_c[b])); B2 = p1_add(B2, p1_mul(eq_b[b], b2_c[b])); }
        p1_fe_t ck = p1_mul(c_frob[k], eq_hh);
        p1_fe_t BC1 = p1_mul(ck, p1_mul(B1, C1)), BC2 = p1_mul(ck, p1_mul(B2, C2));
        for (int m = 0; m < N_POLYS; m++) {
            p1_fe_t Am = p1_zero(), Dm = p1_zero();
            for (int s = 0; s < 4; s++) { Am = p1_add(Am, p1_mul(eq_s[s], a_c[4*m+s])); Dm = p1_add(Dm, p1_mul(eq_s[s], d_c[4*m+s])); }
            E_eval[m] = p1_add(E_eval[m], p1_add(p1_mul(Am, BC1), p1_mul(Dm, BC2)));
        }
#if GEO_LAYOUT > 0
        p1_fe_t eq_bw = p1_one(), eq_cw = p1_one(), eq_hw = p1_one();
        for (int j = 0; j < 3; j++) eq_bw = p1_mul(eq_bw, p1_add(p1_one(), p1_add(wb_c[j], z_open[j])));
        for (int j = 0; j < 6; j++) eq_cw = p1_mul(eq_cw, p1_add(p1_one(), p1_add(wc_c[j], z_open[3 + j])));
        for (int j = 0; j < P1_LOG_HH; j++) eq_hw = p1_mul(eq_hw, p1_add(p1_one(), p1_add(ex_hh_c[j], z_open[11 + j])));
        p1_fe_t bg = p1_mul(p1_mul(c_frob[k], rg_c), p1_mul(p1_mul(eq_bw, eq_cw), eq_hw));
        E_eval[0] = p1_add(E_eval[0], p1_mul(bg, p1_mul(eq_s[0], p1_add(p1_one(), zg_c))));
        E_eval[2] = p1_add(E_eval[2], p1_mul(bg, p1_mul(eq_s[3], zg_c)));
        rg_c = p1_sq(rg_c); zg_c = p1_sq(zg_c);
        for (int j = 0; j < 6; j++) wc_c[j] = p1_sq(wc_c[j]);
        for (int j = 0; j < 3; j++) wb_c[j] = p1_sq(wb_c[j]);
        for (int j = 0; j < P1_LOG_HH; j++) ex_hh_c[j] = p1_sq(ex_hh_c[j]);
#endif
        for (int i = 0; i < 12; i++) { a_c[i]=p1_sq(a_c[i]); d_c[i]=p1_sq(d_c[i]); }
        for (int i = 0; i < 8; i++)  { b1_c[i]=p1_sq(b1_c[i]); b2_c[i]=p1_sq(b2_c[i]); }
        for (int i = 0; i < 64; i++) wm_c[i] = p1_sq(wm_c[i]);
        for (int j = 0; j < 6; j++) zc_c[j] = p1_sq(zc_c[j]);
        for (int j = 0; j < P1_LOG_HH; j++) zh_c[j] = p1_sq(zh_c[j]);
    }
    p1_fe_t wsc_rhs = p1_zero();
    for (int m = 0; m < N_POLYS; m++) wsc_rhs = p1_add(wsc_rhs, p1_mul(pf->t_claim[m], E_eval[m]));
    if (!p1_eq(wsc_claim, wsc_rhs)) { *err_code = 5; return 0; }
    qrom_fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    double tv3 = now_sec();

    /* Stage 5 FRI + PoW + 156 Queries */
    p1_fe_t lam = p1_fs_squeeze(&fs, 400), lam2 = p1_sq(lam);
    p1_fe_t fsc_claim = p1_add(pf->t_claim[0], p1_add(p1_mul(lam, pf->t_claim[1]), p1_mul(lam2, pf->t_claim[2])));
    p1_fe_t z_fri[LOG_K]; int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        if (!p1_eq(p1_add(pf->fsc_s0[i], pf->fsc_s1[i]), fsc_claim)) { *err_code = 6; return 0; }
        p1_fe_t msg[3]={pf->fsc_s0[i],pf->fsc_s1[i],pf->fsc_s2[i]}; qrom_fs_absorb(&fs,msg,sizeof(msg));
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
    for (int i = 9; i < LOG_K; i++) { fn >>= 1; for (uint32_t m = 0; m < fn; m++) f_cur[m] = p1_fri_fold_pair(f_cur[2*m], f_cur[2*m+1], i, m, z_fri[i]); }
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
            for (int m = 0; m < N_POLYS; m++)
                for (int sub = 0; sub < cpm; sub++) {
                    const uint8_t *lo = qr->leaf0[m*cpm+sub][par], *hi = lo + 64;
                    for (int row = 0; row < 8; row++) {
                        uint8_t bytes[16];
                        for (int b = 0; b < 8; b++) { bytes[2*b]=lo[row*8+b]; bytes[2*b+1]=hi[row*8+b]; }
                        gf128_t e; _mm_storeu_si128((__m128i *)e.w, phi_16bytes(bytes));
                        pv[m] = p1_add(pv[m], p1_mul_base(eq_row[sub*8+row], e));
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
            p1_fe_t a0 = p1_fri_fold_pair(qr->fri_leaf[r][0], qr->fri_leaf[r][1], 2*r+1, 2*grp+0, z_fri[2*r+1]);
            p1_fe_t a1 = p1_fri_fold_pair(qr->fri_leaf[r][2], qr->fri_leaf[r][3], 2*r+1, 2*grp+1, z_fri[2*r+1]);
            cur_val = p1_fri_fold_pair(a0, a1, 2*r+2, grp, z_fri[2*r+2]);
            cur_idx = grp;
        }
        if (!p1_eq(cur_val, pf->F_final[cur_idx])) { *err_code = 14; return 0; }
    }
    double tv4 = now_sec();
    if (vt) { vt->v_zc_ms=(tv1-tv0)*1e3; vt->v_pub_ms=(tv2-tv1)*1e3; vt->v_rs_ms=(tv3-tv2)*1e3; vt->v_fri_ms=(tv4-tv3)*1e3; vt->v_tot_ms=(tv4-tv0)*1e3; }
    *err_code = 0; return 1;
}

/* Audit exact production WOTS+C profile (QG-16B-W4-3ary) over 1,640 live votes */
static void g7_audit_wotsc_profile(void) {
    const qg_profile_t *P = &QG_PROF_16B_W4_3ARY;
    uint32_t hist_steps[4] = {0, 0, 0, 0}; /* steps = (W-1) - d = 3 - d in {0,1,2,3} */
    uint64_t tot_steps = 0, tot_chains = 0;
    uint8_t msg[32];
    for (uint32_t v = 0; v < 1640; v++) {
        memset(msg, 0, 32); msg[0] = (uint8_t)(v & 0xFF); msg[1] = (uint8_t)(v >> 8);
        uint32_t nonce = 0; uint8_t digits[QG_MAX_L];
        while (1) {
            uint8_t blk[64]; memset(blk, 0, 64);
            blk[0] = QG_TAG_DIGITS; memcpy(blk + 1, msg, 32); qg_put_u32_le(blk + 33, nonce);
            uint8_t dig[64]; qg_p512_mmo_full(blk, dig);
            int sum = 0;
            for (int i = 0; i < P->L; i++) {
                uint8_t d = (dig[i >> 2] >> (2 * (i & 3))) & 3u;
                digits[i] = d; sum += d;
            }
            if (sum == P->S) break;
            nonce++;
        }
        for (int i = 0; i < P->L; i++) {
            uint32_t st = (uint32_t)(P->W - 1 - digits[i]); /* 0..3 steps! */
            hist_steps[st]++; tot_steps += st; tot_chains++;
        }
    }
    printf("====================================================================================================\n");
    printf("PRODUCTION WOTS+C WORKLOAD AUDIT (QG-16B-W4-3ary, 1,640 votes, L=%d, W=%d, target_sum=%d)\n",
           P->L, P->W, P->S);
    printf("  Exact chain steps/vote = %d*3 - %d = %d (measured avg=%.4f across %llu chains)\n",
           P->L, P->S, 3*P->L - P->S, (double)tot_steps / 1640.0, (unsigned long long)tot_chains);
    printf("  Step-length histogram (1,640 votes = %llu chains): len=0: %u (%.1f%%) | len=1: %u (%.1f%%) | len=2: %u (%.1f%%) | len=3: %u (%.1f%%)\n",
           (unsigned long long)tot_chains,
           hist_steps[0], 100.0*hist_steps[0]/tot_chains,
           hist_steps[1], 100.0*hist_steps[1]/tot_chains,
           hist_steps[2], 100.0*hist_steps[2]/tot_chains,
           hist_steps[3], 100.0*hist_steps[3]/tot_chains);
    printf("  Per-vote 120-hash breakdown: 71 WOTS+C chain steps (max len=3, NOT base-16!) + 1 digit-hash + 24 OTPK-leaf + 13 ternary-OTPK + 11 stake-tree = 120 hashes/vote\n");
    printf("  Total active steps across 1,640 votes: %llu chain steps (len1=%u, len2=%u, len3=%u; 0-step=%u direct equalities)\n",
           (unsigned long long)tot_steps, hist_steps[1], hist_steps[2], hist_steps[3], hist_steps[0]);
    printf("====================================================================================================\n\n");
}

typedef struct {
    int id, base_core, nt, pow_bits, iters;
    pthread_barrier_t *bar;
    double wall_ms;
} g7_mp_arg_t;

static void *g7_mp_worker(void *varg) {
    g7_mp_arg_t *a = (g7_mp_arg_t *)varg;
    set_single_core_affinity(a->base_core);
    ccd_pool_t pool; pool_init_pinned(&pool, a->base_core, a->nt);
    p1_mem_t *mem = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(mem);
    g7_pub_stmt_t *pub = (g7_pub_stmt_t *)calloc(1, sizeof(g7_pub_stmt_t));
    g7_proof_t *pf = (g7_proof_t *)calloc(1, sizeof(g7_proof_t));
    g7_generate_chains(mem->inputs, pub, 0xA5A55A5A12345678ULL + (uint64_t)a->id * 0x9E3779B97F4A7C15ULL);
    g7_timings_t tm; int verr = 0;
    g7_prove(&pool, mem, pub, P1_DEFAULT_Q, a->pow_bits, pf, &tm);
    if (!g7_verify(pf, pub, &verr, NULL)) { fprintf(stderr, "2x8 verify fail %d\n", verr); _Exit(2); }
    pthread_barrier_wait(a->bar);
    double t0 = now_sec();
    for (int it = 0; it < a->iters; it++) {
        if (a->pow_bits > 0 && it > 0) pub->pub_digest[0] ^= (uint8_t)it;
        g7_prove(&pool, mem, pub, P1_DEFAULT_Q, a->pow_bits, pf, &tm);
    }
    pthread_barrier_wait(a->bar);
    a->wall_ms = (now_sec() - t0) * 1e3;
    return NULL;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int pow_bits  = (argc >= 2) ? atoi(argv[1]) : 0;
    int n_threads = (argc >= 3) ? atoi(argv[2]) : 8;
    int n_provers = (argc >= 4) ? atoi(argv[3]) : 1;
    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init failed\n"); return 1; }

    const char *mname = (GEO_LAYOUT == 0) ? "Layout 0: Independent B3 Control (1 s_partial)"
                      : (GEO_LAYOUT == 1) ? "Layout 1: Different-Mask Geo (h=(c<<4)|t, +1 s_partial_B = +4096 B)"
                                          : "Layout 2: Common-Mask Step-Major Geo (h=(chi<<11)|(t<<7)|clo, 0 extra s_partial!)";
#if GEO_LAYOUT == 2
    if (n_provers == 1 && pow_bits == 0) g7_audit_wotsc_profile();
#endif
    if (n_provers == 2) {
        const int MP_IT = 12;
        pthread_barrier_t bar; pthread_barrier_init(&bar, NULL, 2);
        g7_mp_arg_t args[2] = { {0,0,n_threads,pow_bits,MP_IT,&bar,0.0}, {1,8,n_threads,pow_bits,MP_IT,&bar,0.0} };
        pthread_t th[2];
        for (int p=0; p<2; p++) pthread_create(&th[p], NULL, g7_mp_worker, &args[p]);
        for (int p=0; p<2; p++) pthread_join(th[p], NULL);
        double mw = (args[0].wall_ms > args[1].wall_ms) ? args[0].wall_ms : args[1].wall_ms;
        double agg = (2.0 * (double)MP_IT * (double)N_HASHES) / (mw * 1e-3);
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        printf("EXP 7 [2x%d Dual-CCD] | %s | pow=%d | Wall/pf=%.2f ms | Amort=%.2f ms/chk | Agg=%.1fK perms/s | RSS=%.1f MB\n",
               n_threads, mname, pow_bits, mw / MP_IT, mw / (2.0 * MP_IT), agg / 1e3, ru.ru_maxrss / 1024.0);
        fflush(stdout); _Exit(0);
    }

    set_single_core_affinity(0);
    ccd_pool_t pool; pool_init_pinned(&pool, 0, n_threads);
    p1_mem_t *mem = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(mem);
    g7_pub_stmt_t *pub = (g7_pub_stmt_t *)calloc(1, sizeof(g7_pub_stmt_t));
    g7_generate_chains(mem->inputs, pub, 0xA5A55A5A12345678ULL);
    g7_proof_t *pf = (g7_proof_t *)calloc(1, sizeof(g7_proof_t));
    g7_timings_t tm; g7_vtimings_t vt; int verr = 0;
    g7_prove(&pool, mem, pub, P1_DEFAULT_Q, pow_bits, pf, &tm);
    int hon = g7_verify(pf, pub, &verr, &vt);
    printf("====================================================================================================\n");
    printf("EXP 7 | %s | N=8,192 | %dT | Q=%d | pow=%d\n", mname, n_threads, P1_DEFAULT_Q, pow_bits);
    printf("  Honest End-to-End Verify: %s (err=%d)\n", hon ? "PASS" : "FAIL", verr);
    if (!hon) return 1;

#if GEO_LAYOUT > 0
    int rej = 0;
    g7_proof_t *bpf = (g7_proof_t *)calloc(1, sizeof(g7_proof_t));
    g7_pub_stmt_t *bpub = (g7_pub_stmt_t *)calloc(1, sizeof(g7_pub_stmt_t));
    /* T1: broken interior link (chain 5, step 7) */
    uint32_t h57 = g7_hash_index(5u, 7u);
    mem->inputs[(size_t)h57 * 64u] ^= 0x01u;
    g7_prove(&pool, mem, pub, P1_DEFAULT_Q, 0, bpf, NULL);
    if (!g7_verify(bpf, pub, &verr, NULL)) rej++;
    mem->inputs[(size_t)h57 * 64u] ^= 0x01u;
    /* T2: corrupted public endpoint */
    memcpy(bpub, pub, sizeof(*bpub)); bpub->D_pub[3][12] ^= 0x80u; g7_hash_pub_stmt(bpub);
    g7_prove(&pool, mem, bpub, P1_DEFAULT_Q, 0, bpf, NULL);
    if (!g7_verify(bpf, bpub, &verr, NULL)) rej++;
    /* T3: swapped chain IDs (0 <-> 1) */
    memcpy(bpub, pub, sizeof(*bpub));
    uint8_t tmp64[64];
    memcpy(tmp64, bpub->S_pub[0], 64); memcpy(bpub->S_pub[0], bpub->S_pub[1], 64); memcpy(bpub->S_pub[1], tmp64, 64);
    memcpy(tmp64, bpub->D_pub[0], 64); memcpy(bpub->D_pub[0], bpub->D_pub[1], 64); memcpy(bpub->D_pub[1], tmp64, 64);
    g7_hash_pub_stmt(bpub);
    g7_prove(&pool, mem, bpub, P1_DEFAULT_Q, 0, bpf, NULL);
    if (!g7_verify(bpf, bpub, &verr, NULL)) rej++;
    /* T4: omitted chain (replace chain 9 with valid unrelated chain) */
    uint8_t sav9[16][64], dum[64] = {0xEE};
    for (uint32_t t = 0; t < 16; t++) {
        uint32_t h9 = g7_hash_index(9u, t);
        memcpy(sav9[t], mem->inputs + (size_t)h9 * 64u, 64);
        memcpy(mem->inputs + (size_t)h9 * 64u, dum, 64);
        uint8_t o[64]; g7_grostl_mmo_1x(dum, o); memcpy(dum, o, 64);
    }
    g7_prove(&pool, mem, pub, P1_DEFAULT_Q, 0, bpf, NULL);
    if (!g7_verify(bpf, pub, &verr, NULL)) rej++;
    for (uint32_t t = 0; t < 16; t++) memcpy(mem->inputs + (size_t)g7_hash_index(9u, t) * 64u, sav9[t], 64);
    /* T5: forged partial */
    memcpy(bpf, pf, sizeof(*bpf));
  #if GEO_LAYOUT == 1
    bpf->s_partial_B[0].lo.w[0] ^= 1u;
  #else
    bpf->base.s_partial[0].lo.w[0] ^= 1u;
  #endif
    if (!g7_verify(bpf, pub, &verr, NULL)) rej++;
    printf("  Adversarial Tamper Rejections: %d/5 (broken-link, bad-endpoint, swapped-IDs, omitted-chain, forged-partial)\n", rej);
    free(bpf); free(bpub);
    if (rej != 5) return 1;
#endif

    const int IT = 9;
    double s1[9],s2[9],s3a[9],wr[9],o1[9],o2[9],s5[9],tot[9],vzc[9],vpb[9],vrs[9],vfr[9],vm[9];
    uint8_t d0 = pub->pub_digest[0];
    for (int it = 0; it < IT; it++) {
        if (pow_bits > 0) pub->pub_digest[0] = (uint8_t)(d0 ^ (uint8_t)(it * 37));
        g7_prove(&pool, mem, pub, P1_DEFAULT_Q, pow_bits, pf, &tm);
        if (!g7_verify(pf, pub, &verr, &vt)) { fprintf(stderr, "verify fail it=%d err=%d\n", it, verr); return 1; }
        s1[it]=tm.s1_ms; s2[it]=tm.s2_ms; s3a[it]=tm.s3a_ms; wr[it]=tm.wire_ms;
        o1[it]=tm.s4_o1_ms; o2[it]=tm.s4_o2_ms; s5[it]=tm.s5_ms; tot[it]=tm.total_ms;
        vzc[it]=vt.v_zc_ms; vpb[it]=vt.v_pub_ms; vrs[it]=vt.v_rs_ms; vfr[it]=vt.v_fri_ms; vm[it]=vt.v_tot_ms;
    }
    qsort(s1,IT,8,cmp_dbl); qsort(s2,IT,8,cmp_dbl); qsort(s3a,IT,8,cmp_dbl); qsort(wr,IT,8,cmp_dbl);
    qsort(o1,IT,8,cmp_dbl); qsort(o2,IT,8,cmp_dbl); qsort(s5,IT,8,cmp_dbl); qsort(tot,IT,8,cmp_dbl);
    qsort(vzc,IT,8,cmp_dbl); qsort(vpb,IT,8,cmp_dbl); qsort(vrs,IT,8,cmp_dbl); qsort(vfr,IT,8,cmp_dbl); qsort(vm,IT,8,cmp_dbl);
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    size_t wb = g7_proof_wire_bytes(pf);
    printf("----------------------------------------------------------------------------------------------------\n");
    printf("  PROVER (%dT, 1x8K): Total p50=%6.2f ms (p95=%6.2f ms) | Per-worker=%.1fK perms/s\n",
           n_threads, tot[4], tot[8], 8192.0 / (tot[4] * 1e-3) / 1e3);
    printf("    Stages: S1=%.2f | S2=%.2f | S3A=%.2f | S3B(Wire)=%.2f | S4_O1=%.2f | S4_O2+WSC=%.2f | S5=%.2f ms\n",
           s1[4], s2[4], s3a[4], wr[4], o1[4], o2[4], s5[4]);
    printf("  1-Core Verify p50 = %.3f ms (p95 = %.3f ms) [V_ZC=%.3f | V_Pub=%.3f | V_RS+Frob=%.3f | V_FRI=%.3f ms]\n",
           vm[4], vm[8], vzc[4], vpb[4], vrs[4], vfr[4]);
    printf("  Wire = %zu B (%.2f KiB) | Low-Lane Rank = %d | Peak RSS = %.1f MB\n",
           wb, wb / 1024.0, (GEO_LAYOUT == 1) ? 2 : 1, ru.ru_maxrss / 1024.0);
    printf("====================================================================================================\n\n");
    fflush(stdout); _Exit(0);
    return 0;
}
