/* ============================================================================
 * EXP 4: COMPLETE CONNECTED-COMPUTATION BASELINE ON PHASE 1 B3 CUBIC PROVER
 *   Integrates fixed 16-step Grøstl-P512 MMO chains (512 chains x 16 steps = 8,192
 *   permutations, Cat1-256F GF(2^256), 156q) directly through our ACTUAL
 *   Ring-Switch + FRI + Merkle verifier (zero PCS redesign, cubic B3 unchanged!).
 *
 *   Compile-time mode selector (-DCONN_MODE=0|1|2):
 *     0 = Independent Phase 1 B3 Control (identical chained witness, wiring OFF)
 *     1 = Geometric Endpoint Fingerprint (0 SC rounds, +1 s_partial_B[128] = +4 KiB)
 *     2 = Structured Shift Sumcheck Control (13-round successor SC, +3 s_partial = +12 KiB)
 *
 *   Measures marginal cost of:
 *     - Geometric/Shift evaluation + weight generation
 *     - Ring-Switch O1/O2 integration (additional field ops & trace scans)
 *     - Complete proving time, 1-core verification time, serialized bytes, peak RSS
 *   Verifies 5/5 adversarial tamper rejections by the FULL end-to-end verifier:
 *     (1) Broken interior chain link (while all 8,192 hashes stay individually valid!)
 *     (2) Corrupted public endpoint (S or D)
 *     (3) Swapped chain identities (swap chain 0 and chain 1 in public statement)
 *     (4) Omitted chain (replace chain 5 with valid unrelated hashes)
 *     (5) Independently substituted / forged port data (tamper s_partial_B / commit)
 * ============================================================================ */
#ifndef CONN_MODE
#define CONN_MODE 1
#endif
#define P1_LOG_HASHES 13
#define P1_CAT1_256
#define P1_AVX512_S5  1
#define P1_GF8_R1     1
#define P1_GF8_R2     1

#define main p1_orig_main
#include "../engine/grostl_p1_engine.c"
#undef main

#define C4_D      4
#define C4_T      16u
#define C4_C      (N_HASHES >> C4_D) /* 512 chains */
#define C4_LOG_C  (LOG_HASHES - C4_D) /* 9 */

/* Public statement for 512 x 16-step chains: S_pub[512][64] and D_pub[512][64] */
typedef struct {
    uint8_t S_pub[C4_C][64];
    uint8_t D_pub[C4_C][64];
    uint8_t pub_digest[32];
} c4_pub_stmt_t;

/* Compute canonical SHA-3/Grøstl-P512 digest of public (S_pub, D_pub) statement */
static void c4_hash_pub_stmt(c4_pub_stmt_t *pub) {
    qrom_fs_t fs; qrom_fs_init(&fs, "P1-CONN-16STEP-PUB-V1");
    qrom_fs_absorb(&fs, pub->S_pub, sizeof(pub->S_pub));
    qrom_fs_absorb(&fs, pub->D_pub, sizeof(pub->D_pub));
    memcpy(pub->pub_digest, fs.st, 32);
}

static inline void c4_grostl_mmo_1x(const uint8_t in[64], uint8_t out[64]) {
    __m512i v = _mm512_loadu_si512(in), o0, o1, o2, o3;
    qg_grostl_p512_mmo_4x(v, v, v, v, &o0, &o1, &o2, &o3);
    _mm512_storeu_si512(out, o0);
}

/* Generate 512 genuine 16-step Grøstl-P512 MMO chains into `inputs[8192 * 64]` and `pub` */
static void c4_generate_chains(uint8_t *inputs, c4_pub_stmt_t *pub, uint64_t seed) {
    uint64_t rng = seed;
    for (uint32_t c = 0; c < C4_C; c++) {
        uint8_t cur[64];
        for (int b = 0; b < 64; b++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            cur[b] = (uint8_t)(rng >> 56);
        }
        memcpy(pub->S_pub[c], cur, 64);
        for (uint32_t t = 0; t < C4_T; t++) {
            uint32_t h = (c << C4_D) | t;
            memcpy(inputs + (size_t)h * 64u, cur, 64);
            uint8_t out[64];
            c4_grostl_mmo_1x(cur, out);
            memcpy(cur, out, 64);
        }
        memcpy(pub->D_pub[c], cur, 64);
    }
    c4_hash_pub_stmt(pub);
}

/* Evaluate public table `P[512][64]` (bytes -> 8 bits each) at MLE point (u_c[9], w_cell[6], w_bit[3])!
 * Contraction order: sum_{cell, b} eq_cell[cell] * eq_bit[b] * (sum_{c: bit_b(P[c][cell])=1} eq_u[c])
 * -> 0 multiplications in the inner (512 x 64) loop, only 512 GF(2^256) muls total! */
static p1_fe_t c4_eval_pub_table(
    const uint8_t P[C4_C][64],
    const p1_fe_t eq_u[C4_C], const p1_fe_t eq_cell[64], const p1_fe_t eq_bit[8]
) {
    p1_fe_t total = p1_zero();
    for (int cell = 0; cell < 64; cell++) {
        p1_fe_t bit_acc[8];
        for (int b = 0; b < 8; b++) bit_acc[b] = p1_zero();
        for (uint32_t c = 0; c < C4_C; c++) {
            uint8_t byte_v = P[c][cell];
            p1_fe_t eu = eq_u[c];
            while (byte_v) {
                int b = __builtin_ctz((unsigned)byte_v);
                bit_acc[b] = p1_add(bit_acc[b], eu);
                byte_v &= (uint8_t)(byte_v - 1u);
            }
        }
        p1_fe_t cell_sum = p1_zero();
        for (int b = 0; b < 8; b++) cell_sum = p1_add(cell_sum, p1_mul(eq_bit[b], bit_acc[b]));
        total = p1_add(total, p1_mul(eq_cell[cell], cell_sum));
    }
    return total;
}

/* Multilinear successor kernel succ(x, y) = 1 iff y = x + 1 (no overflow) on d=4 bits */
static inline p1_fe_t c4_eval_succ4(const p1_fe_t x[4], const p1_fe_t y[4]) {
    p1_fe_t one = p1_one(), a = p1_zero(), p = one;
    for (int i = 0; i < 4; i++) {
        p1_fe_t ox = p1_add(one, x[i]), oy = p1_add(one, y[i]);
        p1_fe_t na = p1_add(p1_mul(a, p1_add(ox, y[i])), p1_mul(p, p1_mul(ox, y[i])));
        p1_fe_t np = p1_mul(p, p1_mul(x[i], oy));
        a = na; p = np;
    }
    return a;
}

/* Fast sparse O1 worker for a SINGLE state `st_target` (or pair `st=0` and `st=11` for Geo!)
 * Scans ONLY 1/12 or 2/12 of `polys[0..2]` using exact Karatsuba 3-pass GF(2^256) bucketing! */
typedef struct {
    const uint8_t *poly0, *poly2;
    const gf128_t *w_st0;  /* [512] or NULL */
    const gf128_t *w_st11; /* [512] or NULL */
    const gf128_t *eq_hi;  /* [P1_N_HH] */
    gf128_t        partial_s[MAX_WORKERS][128];
} c4_o1_sparse_ctx_t;

static void c4_o1_sparse_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    c4_o1_sparse_ctx_t *ctx = (c4_o1_sparse_ctx_t *)vctx;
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
            if (ctx->w_st0) {
                /* st = 0 -> poly0, s = 0 -> u in [0..511] */
                const uint64_t *pm64 = (const uint64_t *)ctx->poly0 + (size_t)v_base * 2u + (size_t)half;
                const __m128i  *wm   = (const __m128i *)ctx->w_st0;
                for (uint32_t u = 0; u < 512; u++) {
                    uint64_t w = pm64[(size_t)u * 2u];
                    __m128i ek = wm[u];
                    bkt[0*LUT_STRIDE + (uint8_t)(w)]       = _mm_xor_si128(bkt[0*LUT_STRIDE + (uint8_t)(w)],       ek);
                    bkt[1*LUT_STRIDE + (uint8_t)(w >> 8)]  = _mm_xor_si128(bkt[1*LUT_STRIDE + (uint8_t)(w >> 8)],  ek);
                    bkt[2*LUT_STRIDE + (uint8_t)(w >> 16)] = _mm_xor_si128(bkt[2*LUT_STRIDE + (uint8_t)(w >> 16)], ek);
                    bkt[3*LUT_STRIDE + (uint8_t)(w >> 24)] = _mm_xor_si128(bkt[3*LUT_STRIDE + (uint8_t)(w >> 24)], ek);
                    bkt[4*LUT_STRIDE + (uint8_t)(w >> 32)] = _mm_xor_si128(bkt[4*LUT_STRIDE + (uint8_t)(w >> 32)], ek);
                    bkt[5*LUT_STRIDE + (uint8_t)(w >> 40)] = _mm_xor_si128(bkt[5*LUT_STRIDE + (uint8_t)(w >> 40)], ek);
                    bkt[6*LUT_STRIDE + (uint8_t)(w >> 48)] = _mm_xor_si128(bkt[6*LUT_STRIDE + (uint8_t)(w >> 48)], ek);
                    bkt[7*LUT_STRIDE + (uint8_t)(w >> 56)] = _mm_xor_si128(bkt[7*LUT_STRIDE + (uint8_t)(w >> 56)], ek);
                }
            }
            if (ctx->w_st11) {
                /* st = 11 -> poly2, s = 3 -> u in [1536..2047] */
                const uint64_t *pm64 = (const uint64_t *)ctx->poly2 + (size_t)(v_base + 1536u) * 2u + (size_t)half;
                const __m128i  *wm   = (const __m128i *)ctx->w_st11;
                for (uint32_t u = 0; u < 512; u++) {
                    uint64_t w = pm64[(size_t)u * 2u];
                    __m128i ek = wm[u];
                    bkt[0*LUT_STRIDE + (uint8_t)(w)]       = _mm_xor_si128(bkt[0*LUT_STRIDE + (uint8_t)(w)],       ek);
                    bkt[1*LUT_STRIDE + (uint8_t)(w >> 8)]  = _mm_xor_si128(bkt[1*LUT_STRIDE + (uint8_t)(w >> 8)],  ek);
                    bkt[2*LUT_STRIDE + (uint8_t)(w >> 16)] = _mm_xor_si128(bkt[2*LUT_STRIDE + (uint8_t)(w >> 16)], ek);
                    bkt[3*LUT_STRIDE + (uint8_t)(w >> 24)] = _mm_xor_si128(bkt[3*LUT_STRIDE + (uint8_t)(w >> 24)], ek);
                    bkt[4*LUT_STRIDE + (uint8_t)(w >> 32)] = _mm_xor_si128(bkt[4*LUT_STRIDE + (uint8_t)(w >> 32)], ek);
                    bkt[5*LUT_STRIDE + (uint8_t)(w >> 40)] = _mm_xor_si128(bkt[5*LUT_STRIDE + (uint8_t)(w >> 40)], ek);
                    bkt[6*LUT_STRIDE + (uint8_t)(w >> 48)] = _mm_xor_si128(bkt[6*LUT_STRIDE + (uint8_t)(w >> 48)], ek);
                    bkt[7*LUT_STRIDE + (uint8_t)(w >> 56)] = _mm_xor_si128(bkt[7*LUT_STRIDE + (uint8_t)(w >> 56)], ek);
                }
            }
            for (int b = 0; b < 8; b++) collapse_256_bkt_bits(bkt + b * LUT_STRIDE, &tmp_s[b * 8]);
            gf128_t *dst = ps + half * 64;
            for (int j = 0; j < 64; j += 4)
                _mm512_storeu_si512(&dst[j], _mm512_xor_si512(_mm512_loadu_si512(&dst[j]), gf128_mul_x4(veh, _mm512_load_si512(&tmp_s[j]))));
        }
    }
}

static void c4_run_sparse_o1(
    ccd_pool_t *pool, const uint8_t *poly0, const uint8_t *poly2,
    const p1_fe_t *w0, const p1_fe_t *w11, const p1_fe_t eq_hi[P1_N_HH],
    p1_fe_t s_out[128]
) {
    int nt = pool->n_threads;
    gf128_t w0_t[512], w11_t[512], eh_t[P1_N_HH], sa_k[3][128];
    memset(sa_k, 0, sizeof(sa_k));
    for (int pass = 0; pass < 3; pass++) {
        if (w0)  for (int i = 0; i < 512; i++) w0_t[i]  = (pass==0) ? w0[i].lo  : (pass==1) ? w0[i].hi  : gf128_add(w0[i].lo,  w0[i].hi);
        if (w11) for (int i = 0; i < 512; i++) w11_t[i] = (pass==0) ? w11[i].lo : (pass==1) ? w11[i].hi : gf128_add(w11[i].lo, w11[i].hi);
        for (uint32_t h = 0; h < P1_N_HH; h++) eh_t[h]  = (pass==0) ? eq_hi[h].lo : (pass==1) ? eq_hi[h].hi : gf128_add(eq_hi[h].lo, eq_hi[h].hi);
        c4_o1_sparse_ctx_t ctx = { poly0, poly2, w0 ? w0_t : NULL, w11 ? w11_t : NULL, eh_t };
        pool_run(pool, c4_o1_sparse_worker, &ctx);
        for (int t = 0; t < nt; t++)
            for (int u = 0; u < 128; u++) sa_k[pass][u] = gf128_add(sa_k[pass][u], ctx.partial_s[t][u]);
    }
    for (int u = 0; u < 128; u++)
        s_out[u] = (gf256_t){ gf128_add(sa_k[0][u], gf128_mul(g_gf256_tau, sa_k[1][u])), gf128_add(sa_k[2][u], sa_k[0][u]) };
}

/* Extended O2 worker: identical to p1_o2_worker, plus adds up to 3 extra rank-1 terms
 * on st=0 (`m=0, s=0`) and/or st=11 (`m=2, s=3`) BEFORE Frobenius Phi_alpha! ZERO extra polys scan! */
typedef struct {
    const uint8_t       *polys[N_POLYS];
    const gf128_t       *Wp_l, *Wp_h;      /* [12*512] existing Claim A */
    const p1_fe_t       *eq_hi_A;          /* [P1_N_HH] */
    int                  n_extra;          /* 0 (indep), 1 (Geo), 3 (Shift) */
    const p1_fe_t       *ex_w0[3];         /* [512] for st=0 (or NULL) */
    const p1_fe_t       *ex_w11[3];        /* [512] for st=11 (or NULL) */
    const p1_fe_t       *ex_eq_hi[3];      /* [P1_N_HH] */
    const p1_frob_lut_t *fb;
    gf128_t             *T_lo[N_POLYS], *E_lo[N_POLYS], *E_hi[N_POLYS];
    p1_fe_t              p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} c4_o2_ctx_t;

static void c4_o2_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    c4_o2_ctx_t *ctx = (c4_o2_ctx_t *)vctx;
    uint32_t hh_per = P1_N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = (tid == nt - 1) ? P1_N_HH : hh0 + hh_per;
    __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
    __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
    __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();
    __m512i b0_lo = _mm512_setzero_si512(), b0_hi = _mm512_setzero_si512();
    __m512i b1_lo = _mm512_setzero_si512(), b1_hi = _mm512_setzero_si512();
    __m512i b2_lo = _mm512_setzero_si512(), b2_hi = _mm512_setzero_si512();

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i ehl = gf128_bcast_x4(ctx->eq_hi_A[hh].lo), ehh = gf128_bcast_x4(ctx->eq_hi_A[hh].hi);
        uint32_t v_base = hh << 11;
        for (int m = 0; m < N_POLYS; m++) {
            const __m512i *pm512 = (const __m512i *)ctx->polys[m];
            gf128_t *tl = ctx->T_lo[m], *el = ctx->E_lo[m], *eh = ctx->E_hi[m];
            const gf128_t *wpl = ctx->Wp_l + (size_t)m * 2048u;
            const gf128_t *wph = ctx->Wp_h + (size_t)m * 2048u;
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
                    gf256_mul_soa_x4(ehl, ehh, _mm512_load_si512(&wpl[u + 4*k]), _mm512_load_si512(&wph[u + 4*k]), &wa_l[k], &wa_h[k]);

                /* Inject extra Ring-Switch wiring claims ONLY on st=0 (m=0, u<512) and st=11 (m=2, u>=1536)! */
                if (ctx->n_extra > 0 && ((m == 0 && u < 512) || (m == 2 && u >= 1536))) {
                    uint32_t loc = (m == 0) ? u : (u - 1536u);
                    gf128_t add_l[16], add_h[16];
                    for (int k = 0; k < 4; k++) {
                        _mm512_storeu_si512(&add_l[4*k], wa_l[k]);
                        _mm512_storeu_si512(&add_h[4*k], wa_h[k]);
                    }
                    for (int ex = 0; ex < ctx->n_extra; ex++) {
                        const p1_fe_t *ew = (m == 0) ? ctx->ex_w0[ex] : ctx->ex_w11[ex];
                        if (!ew) continue;
                        p1_fe_t eh_ex = ctx->ex_eq_hi[ex][hh];
                        for (int j = 0; j < 16; j++) {
                            p1_fe_t prod = p1_mul(eh_ex, ew[loc + (uint32_t)j]);
                            add_l[j] = gf128_add(add_l[j], prod.lo);
                            add_h[j] = gf128_add(add_h[j], prod.hi);
                        }
                    }
                    for (int k = 0; k < 4; k++) {
                        wa_l[k] = _mm512_loadu_si512(&add_l[4*k]);
                        wa_h[k] = _mm512_loadu_si512(&add_h[4*k]);
                    }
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

/* ==================== EXTENDED CONNECTED PROOF STRUCT ==================== */
typedef struct {
    p1_proof_t base; /* exact Phase 1 proof */
    uint8_t    pub_digest[32];
#if CONN_MODE == 1
    p1_fe_t    s_partial_B[128]; /* +4,096 B for Geometric Endpoint Fingerprint */
#elif CONN_MODE == 2
    p1_fe_t    sh_s0[LOG_HASHES], sh_s2[LOG_HASHES]; /* 13-round shift SC: +832 B */
    p1_fe_t    sh_M_claim, sh_O_term;                /* +64 B */
    p1_fe_t    s_partial_M[128];                     /* +4,096 B */
    p1_fe_t    s_partial_Osc[128];                   /* +4,096 B */
    p1_fe_t    s_partial_Ofin[128];                  /* +4,096 B */
#endif
} c4_proof_t;

typedef struct {
    double s1_ms, s2_ms, s3a_ms, wire_ms, s4_o1_ms, s4_o2_wsc_ms, s5_ms, total_ms;
} c4_timings_t;

static size_t c4_proof_wire_bytes(const c4_proof_t *pf) {
    size_t b = p1_proof_wire_bytes(&pf->base) + 32u; /* +32B pub_digest */
#if CONN_MODE == 1
    b += sizeof(pf->s_partial_B);
#elif CONN_MODE == 2
    b += sizeof(pf->sh_s0) + sizeof(pf->sh_s2) + sizeof(pf->sh_M_claim) + sizeof(pf->sh_O_term)
       + sizeof(pf->s_partial_M) + sizeof(pf->s_partial_Osc) + sizeof(pf->s_partial_Ofin);
#endif
    return b;
}

/* ==================== COMPLETE CONNECTED PROVER ==================== */
static void c4_prove(
    ccd_pool_t *pool, p1_mem_t *m, const c4_pub_stmt_t *pub,
    int n_queries, int pow_bits, c4_proof_t *cpf, c4_timings_t *tm
) {
    int nt = pool->n_threads;
    p1_proof_t *pf = &cpf->base;
    pf->n_queries = n_queries; pf->pow_bits = pow_bits;
    memcpy(cpf->pub_digest, pub->pub_digest, 32);

    double t0 = now_sec();
    /* STAGE 1: Witness Generation */
    p1_wit_ctx_t wctx = { m->inputs, m->X_bytes, m->Y_bytes, { m->polys[0], m->polys[1], m->polys[2] } };
    pool_run(pool, p1_stage1_worker, &wctx);
    double t1 = now_sec();

    /* STAGE 2: Split + GF(2^16) GFNI NTT + BLAKE3 Merkle */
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

    /* STAGE 3A: Exact Unmodified B3 Cubic S-Box Zerocheck (GF8 R0-R2 + AVX-512 R3-R18) */
    qrom_fs_t fs; qrom_fs_init(&fs, "P1-CONN-B3-V1");
    qrom_fs_absorb(&fs, cpf->pub_digest, 32);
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
    { /* R1 GF8 */
        p1_fe_t eq_c[16]; p1_build_eq_lsb(r_zc + 2, 4, eq_c);
        p1_zc_r1_gf8_ctx_t rc = { m->inputs, m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, eq_c, gam_A, gam_B, z_zc[0] };
        pool_run(pool, p1_zc_r1_gf8_worker, &rc);
        p1_fe_t q0=p1_zero(), q2=p1_zero(), q3=p1_zero();
        for (int t=0; t<nt; t++) { q0=p1_add(q0,rc.p_q0[t]); q2=p1_add(q2,rc.p_q2[t]); q3=p1_add(q3,rc.p_q3[t]); }
        pf->zc_q0[1]=q0; pf->zc_q2[1]=q2; pf->zc_q3[1]=q3;
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[1]=p1_fs_squeeze(&fs,101);
    }
    { /* R2 GF8 */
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
            .inputs = m->inputs, .X_bytes = m->X_bytes, .Y_bytes = m->Y_bytes,
            .eq_h_lo = m->eq_h_lo[0], .eq_h_hi = m->eq_h_hi[0], .eq_rem = eq_rem,
            .gam_A = gam_A, .gam_B = gam_B, .rk = rk,
            .X_lo_out = (rk == 5) ? m->X_al : NULL, .X_hi_out = (rk == 5) ? m->X_ah : NULL,
            .Y_lo_out = (rk == 5) ? m->Y_al : NULL, .Y_hi_out = (rk == 5) ? m->Y_ah : NULL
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

    /* ==================== STAGE 3B: CONNECTED-CHAIN WIRING (MODE 0 / 1 / 2) ==================== */
    p1_fe_t ex_w0_buf[3][512], ex_w11_buf[3][512], ex_eq_hi_buf[3][P1_N_HH];
    const p1_fe_t *ex_w0_ptr[3] = {NULL, NULL, NULL}, *ex_w11_ptr[3] = {NULL, NULL, NULL}, *ex_eq_ptr[3] = {NULL, NULL, NULL};
    int n_extra_rs = 0;

#if CONN_MODE == 1
    /* GEOMETRIC ENDPOINT FINGERPRINT: 0 sumcheck rounds! Just weight setup for (st=0, st=11)! */
    p1_fe_t z_geo = p1_fs_squeeze(&fs, 700);
    p1_fe_t u_c[C4_LOG_C], w_cell[6], w_bit[3];
    for (int i = 0; i < C4_LOG_C; i++) u_c[i]    = p1_fs_squeeze(&fs, 710u + (uint32_t)i);
    for (int i = 0; i < 6; i++)        w_cell[i] = p1_fs_squeeze(&fs, 730u + (uint32_t)i);
    for (int i = 0; i < 3; i++)        w_bit[i]  = p1_fs_squeeze(&fs, 740u + (uint32_t)i);

    p1_fe_t eq_wc[64], eq_wb[8], eq_uhi[P1_N_HH];
    p1_build_eq_lsb(w_cell, 6, eq_wc);
    p1_build_eq_lsb(w_bit,  3, eq_wb);
    p1_build_eq_lsb(u_c + 3, P1_LOG_HH, eq_uhi);
    p1_fe_t c_M = p1_add(p1_one(), z_geo), c_O = z_geo;
    p1_fe_t w_geo_0[512], w_geo_11[512];
    for (int cell = 0; cell < 64; cell++) {
        p1_fe_t wcM = p1_mul(c_M, eq_wc[cell]), wcO = p1_mul(c_O, eq_wc[cell]);
        for (int b = 0; b < 8; b++) {
            w_geo_0[cell * 8 + b]  = p1_mul(wcM, eq_wb[b]);
            w_geo_11[cell * 8 + b] = p1_mul(wcO, eq_wb[b]);
        }
    }
#elif CONN_MODE == 2
    /* STRUCTURED SHIFT SUMCHECK CONTROL: 13-round Flock-style successor sumcheck on contracted O_wb[8192]! */
    p1_fe_t r_t[4], u_c[C4_LOG_C], w_cell[6], w_bit[3];
    for (int i = 0; i < 4; i++)        r_t[i]    = p1_fs_squeeze(&fs, 700u + (uint32_t)i);
    for (int i = 0; i < C4_LOG_C; i++) u_c[i]    = p1_fs_squeeze(&fs, 710u + (uint32_t)i);
    for (int i = 0; i < 6; i++)        w_cell[i] = p1_fs_squeeze(&fs, 730u + (uint32_t)i);
    for (int i = 0; i < 3; i++)        w_bit[i]  = p1_fs_squeeze(&fs, 740u + (uint32_t)i);

    p1_fe_t eq_wc[64], eq_wb[8], eq_uhi[P1_N_HH], eq_u_all[C4_C];
    p1_build_eq_lsb(w_cell, 6, eq_wc);
    p1_build_eq_lsb(w_bit,  3, eq_wb);
    p1_build_eq_lsb(u_c + 3, P1_LOG_HH, eq_uhi);
    p1_build_eq_lsb(u_c, C4_LOG_C, eq_u_all);
    p1_fe_t w_port[512];
    for (int cell = 0; cell < 64; cell++)
        for (int b = 0; b < 8; b++) w_port[cell * 8 + b] = p1_mul(eq_wc[cell], eq_wb[b]);

    /* Extract bit-plane contracted O_wb[8192] directly from committed polys[2] (st=11) for exact sumcheck! */
    p1_fe_t *O_wb = (p1_fe_t *)p1_alloc64(N_HASHES * sizeof(p1_fe_t));
    p1_fe_t *W_sh = (p1_fe_t *)p1_alloc64(N_HASHES * sizeof(p1_fe_t));
    p1_fe_t succ_t[16];
    for (int t = 0; t < 16; t++) {
        p1_fe_t tb[4]; for (int b=0; b<4; b++) tb[b] = ((t>>b)&1) ? p1_one() : p1_zero();
        succ_t[t] = c4_eval_succ4(tb, r_t);
    }
    for (uint32_t c = 0; c < C4_C; c++)
        for (uint32_t t = 0; t < 16; t++) W_sh[(c << 4) | t] = p1_mul(eq_u_all[c], succ_t[t]);
    /* Contract polys[2] st=11 (512 outer rows per hh) -> O_wb[hh*128 + h_lo] */
    for (uint32_t hh = 0; hh < P1_N_HH; hh++) {
        uint32_t v_base = (hh << 11) + 1536u;
        const uint64_t *p64 = (const uint64_t *)m->polys[2] + (size_t)v_base * 2u;
        p1_fe_t *dst = O_wb + (hh << 7);
        for (uint32_t u = 0; u < 512; u++) {
            uint64_t lo = p64[2*u], hi = p64[2*u + 1];
            p1_fe_t wu = w_port[u];
            while (lo) { int b = __builtin_ctzll(lo); dst[b]      = p1_add(dst[b],      wu); lo &= lo - 1ULL; }
            while (hi) { int b = __builtin_ctzll(hi); dst[64 + b] = p1_add(dst[64 + b], wu); hi &= hi - 1ULL; }
        }
    }
    /* Compute M_wb~(r_t, u) via sparse O1 on st=0 (we need s_partial_M anyway for Ring-Switch!) */
    c4_run_sparse_o1(pool, m->polys[0], m->polys[2], w_port, NULL, eq_uhi, cpf->s_partial_M);
    p1_fe_t pt_rt_ulo[7], eq_lo_M[128];
    for (int i = 0; i < 4; i++) pt_rt_ulo[i] = r_t[i];
    for (int i = 0; i < 3; i++) pt_rt_ulo[4 + i] = u_c[i];
    p1_build_eq_lsb(pt_rt_ulo, 7, eq_lo_M);
    p1_fe_t M_cl = p1_zero();
    for (int u = 0; u < 128; u++) M_cl = p1_add(M_cl, p1_mul(eq_lo_M[u], cpf->s_partial_M[u]));
    cpf->sh_M_claim = M_cl;
    qrom_fs_absorb(&fs, &cpf->sh_M_claim, sizeof(cpf->sh_M_claim));

    /* Run 13-round degree-2 sumcheck: sum_h W_sh[h] * O_wb[h] */
    p1_fe_t z_sh[LOG_HASHES];
    uint32_t slen = N_HASHES;
    for (int r = 0; r < LOG_HASHES; r++) {
        uint32_t half = slen >> 1;
        p1_fe_t s0 = p1_zero(), s2 = p1_zero();
        for (uint32_t i = 0; i < half; i++) {
            p1_fe_t wa = W_sh[2*i], dw = p1_add(wa, W_sh[2*i+1]);
            p1_fe_t oa = O_wb[2*i], do_ = p1_add(oa, O_wb[2*i+1]);
            s0 = p1_add(s0, p1_mul(wa, oa));
            s2 = p1_add(s2, p1_mul(dw, do_));
        }
        cpf->sh_s0[r] = s0; cpf->sh_s2[r] = s2;
        p1_fe_t msg[2] = { s0, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_sh[r] = p1_fs_squeeze(&fs, 760u + (uint32_t)r);
        p1_fe_t zr = z_sh[r];
        for (uint32_t i = 0; i < half; i++) {
            W_sh[i] = p1_add(W_sh[2*i], p1_mul(zr, p1_add(W_sh[2*i], W_sh[2*i+1])));
            O_wb[i] = p1_add(O_wb[2*i], p1_mul(zr, p1_add(O_wb[2*i], O_wb[2*i+1])));
        }
        slen = half;
    }
    cpf->sh_O_term = O_wb[0];
    qrom_fs_absorb(&fs, &cpf->sh_O_term, sizeof(cpf->sh_O_term));
    free(O_wb); free(W_sh);
    p1_fe_t eq_z_sh_hi[P1_N_HH];
    p1_build_eq_lsb(z_sh + 7, P1_LOG_HH, eq_z_sh_hi);
#endif
    double t3b = now_sec();

    /* ==================== STAGE 4: RING-SWITCHING (O1 + O2 + 3-POLY WSC) ==================== */
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix[64], eq_hi[P1_N_HH];
    p1_compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    p1_build_eq_lsb(z_zc, LOG_CELLS, eq_c);
    p1_compute_grostl_wmix(eq_c, W_mix);
    p1_build_eq_lsb(z_zc + LOG_CELLS + 7, P1_LOG_HH, eq_hi);

    for (int st = 0; st < 12; st++) {
        for (int c = 0; c < 64; c++) {
            p1_fe_t wc1 = p1_mul(a_st[st], eq_c[c]), wc2 = p1_mul(d_st[st], W_mix[c]);
            for (int b = 0; b < 8; b++) {
                int idx = (st * 64 + c) * 8 + b;
                p1_fe_t v = p1_add(p1_mul_base(wc1, IOTA16_BASIS[b]), p1_mul_base(wc2, g_omega_tilde[b]));
                m->Wp_l[idx] = v.lo; m->Wp_h[idx] = v.hi;
            }
        }
    }
    /* Claim A O1 (existing) */
    gf128_t sa_k[3][128]; memset(sa_k, 0, sizeof(sa_k));
    for (int pass = 0; pass < 3; pass++) {
        for (int i = 0; i < 12 * 512; i++)
            m->W_tmp[i] = (pass == 0) ? m->Wp_l[i] : (pass == 1) ? m->Wp_h[i] : gf128_add(m->Wp_l[i], m->Wp_h[i]);
        gf128_t eh128[P1_N_HH];
        for (uint32_t h = 0; h < P1_N_HH; h++)
            eh128[h] = (pass == 0) ? eq_hi[h].lo : (pass == 1) ? eq_hi[h].hi : gf128_add(eq_hi[h].lo, eq_hi[h].hi);
        p1_o1_ctx_t o1 = { { m->polys[0], m->polys[1], m->polys[2] }, m->W_tmp, eh128 };
        pool_run(pool, p1_o1_worker, &o1);
        for (int t = 0; t < nt; t++) for (int u = 0; u < 128; u++) sa_k[pass][u] = gf128_add(sa_k[pass][u], o1.partial_s[t][u]);
    }
    for (int u = 0; u < 128; u++)
        pf->s_partial[u] = (gf256_t){ gf128_add(sa_k[0][u], gf128_mul(g_gf256_tau, sa_k[1][u])), gf128_add(sa_k[2][u], sa_k[0][u]) };
    qrom_fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));

    /* Extra Ring-Switch O1 for Connected Wiring (Mode 1 = 1 sparse pass; Mode 2 = 2 remaining sparse passes!) */
#if CONN_MODE == 1
    c4_run_sparse_o1(pool, m->polys[0], m->polys[2], w_geo_0, w_geo_11, eq_uhi, cpf->s_partial_B);
    qrom_fs_absorb(&fs, cpf->s_partial_B, sizeof(cpf->s_partial_B));
    p1_fe_t rho_geo = p1_fs_squeeze(&fs, 810);
    for (int i = 0; i < 512; i++) {
        ex_w0_buf[0][i]  = p1_mul(rho_geo, w_geo_0[i]);
        ex_w11_buf[0][i] = p1_mul(rho_geo, w_geo_11[i]);
    }
    memcpy(ex_eq_hi_buf[0], eq_uhi, sizeof(eq_uhi));
    ex_w0_ptr[0] = ex_w0_buf[0]; ex_w11_ptr[0] = ex_w11_buf[0]; ex_eq_ptr[0] = ex_eq_hi_buf[0];
    n_extra_rs = 1;
#elif CONN_MODE == 2
    c4_run_sparse_o1(pool, m->polys[0], m->polys[2], NULL, w_port, eq_z_sh_hi, cpf->s_partial_Osc);
    c4_run_sparse_o1(pool, m->polys[0], m->polys[2], NULL, w_port, eq_uhi,     cpf->s_partial_Ofin);
    qrom_fs_absorb(&fs, cpf->s_partial_M,    sizeof(cpf->s_partial_M));
    qrom_fs_absorb(&fs, cpf->s_partial_Osc,  sizeof(cpf->s_partial_Osc));
    qrom_fs_absorb(&fs, cpf->s_partial_Ofin, sizeof(cpf->s_partial_Ofin));
    p1_fe_t rho1 = p1_fs_squeeze(&fs, 810), rho2 = p1_fs_squeeze(&fs, 811), rho3 = p1_fs_squeeze(&fs, 812);
    for (int i = 0; i < 512; i++) {
        ex_w0_buf[0][i]  = p1_mul(rho1, w_port[i]);
        ex_w11_buf[1][i] = p1_mul(rho2, w_port[i]);
        ex_w11_buf[2][i] = p1_mul(rho3, w_port[i]);
    }
    memcpy(ex_eq_hi_buf[0], eq_uhi,     sizeof(eq_uhi));
    memcpy(ex_eq_hi_buf[1], eq_z_sh_hi, sizeof(eq_z_sh_hi));
    memcpy(ex_eq_hi_buf[2], eq_uhi,     sizeof(eq_uhi));
    ex_w0_ptr[0]  = ex_w0_buf[0];  ex_eq_ptr[0] = ex_eq_hi_buf[0];
    ex_w11_ptr[1] = ex_w11_buf[1]; ex_eq_ptr[1] = ex_eq_hi_buf[1];
    ex_w11_ptr[2] = ex_w11_buf[2]; ex_eq_ptr[2] = ex_eq_hi_buf[2];
    n_extra_rs = 3;
#endif
    double t4_o1 = now_sec();

    p1_fe_t alpha = p1_fs_squeeze(&fs, 210);
    p1_build_frob_lut(alpha, m->fb);

    c4_o2_ctx_t o2 = {
        { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, eq_hi,
        n_extra_rs,
        { ex_w0_ptr[0], ex_w0_ptr[1], ex_w0_ptr[2] },
        { ex_w11_ptr[0], ex_w11_ptr[1], ex_w11_ptr[2] },
        { ex_eq_ptr[0], ex_eq_ptr[1], ex_eq_ptr[2] },
        m->fb,
        { m->Tl_a[0], m->Tl_a[1], m->Tl_a[2] }, { m->El_a[0], m->El_a[1], m->El_a[2] }, { m->Eh_a[0], m->Eh_a[1], m->Eh_a[2] }
    };
    pool_run(pool, c4_o2_worker, &o2);
    p1_fe_t s0=p1_zero(), s1=p1_zero(), s2=p1_zero();
    for (int t = 0; t < nt; t++) { s0=p1_add(s0,o2.p_s0[t]); s1=p1_add(s1,o2.p_s1[t]); s2=p1_add(s2,o2.p_s2[t]); }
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

    /* STAGE 5: Exact Unmodified Coupled FRI + PoW + Queries */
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
    tm->s1_ms        = (t1 - t0) * 1e3;
    tm->s2_ms        = (t2 - t1) * 1e3;
    tm->s3a_ms       = (t3a - t2) * 1e3;
    tm->wire_ms      = (t3b - t3a) * 1e3;
    tm->s4_o1_ms     = (t4_o1 - t3b) * 1e3;
    tm->s4_o2_wsc_ms = (t4 - t4_o1) * 1e3;
    tm->s5_ms        = (t5 - t4) * 1e3;
    tm->total_ms     = (t5 - t0) * 1e3;
}

typedef struct {
    double v_zc_ms, v_wire_ms, v_rs_ms, v_fri_ms, v_tot_ms;
} c4_vtimings_t;

/* ==================== COMPLETE 1-CORE END-TO-END VERIFIER ==================== */
static int c4_verify(const c4_proof_t *cpf, const c4_pub_stmt_t *pub, int *err_code, c4_vtimings_t *vt) {
    double tv0 = now_sec();
    const p1_proof_t *pf = &cpf->base;
    if (memcmp(cpf->pub_digest, pub->pub_digest, 32) != 0) { *err_code = 100; return 0; }

    qrom_fs_t fs; qrom_fs_init(&fs, "P1-CONN-B3-V1");
    qrom_fs_absorb(&fs, cpf->pub_digest, 32);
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
        p1_fe_t msg[3] = { q0, q2, q3 };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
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

    /* Replay Stage 3B Connected Wiring Challenges & Checks */
#if CONN_MODE == 1
    p1_fe_t z_geo = p1_fs_squeeze(&fs, 700);
    p1_fe_t u_c[C4_LOG_C], w_cell[6], w_bit[3];
    for (int i = 0; i < C4_LOG_C; i++) u_c[i]    = p1_fs_squeeze(&fs, 710u + (uint32_t)i);
    for (int i = 0; i < 6; i++)        w_cell[i] = p1_fs_squeeze(&fs, 730u + (uint32_t)i);
    for (int i = 0; i < 3; i++)        w_bit[i]  = p1_fs_squeeze(&fs, 740u + (uint32_t)i);
    p1_fe_t z0 = z_geo, z1 = p1_sq(z0), z2 = p1_sq(z1), z3 = p1_sq(z2), z4 = p1_sq(z3);
    p1_fe_t eq_u[C4_C], eq_wc[64], eq_wb[8];
    p1_build_eq_lsb(u_c, C4_LOG_C, eq_u);
    p1_build_eq_lsb(w_cell, 6, eq_wc);
    p1_build_eq_lsb(w_bit,  3, eq_wb);
    p1_fe_t S_val = c4_eval_pub_table(pub->S_pub, eq_u, eq_wc, eq_wb);
    p1_fe_t D_val = c4_eval_pub_table(pub->D_pub, eq_u, eq_wc, eq_wb);
    p1_fe_t y_geo = p1_add(p1_mul(p1_add(p1_one(), z4), S_val), p1_mul(z4, D_val));
#elif CONN_MODE == 2
    p1_fe_t r_t[4], u_c[C4_LOG_C], w_cell[6], w_bit[3];
    for (int i = 0; i < 4; i++)        r_t[i]    = p1_fs_squeeze(&fs, 700u + (uint32_t)i);
    for (int i = 0; i < C4_LOG_C; i++) u_c[i]    = p1_fs_squeeze(&fs, 710u + (uint32_t)i);
    for (int i = 0; i < 6; i++)        w_cell[i] = p1_fs_squeeze(&fs, 730u + (uint32_t)i);
    for (int i = 0; i < 3; i++)        w_bit[i]  = p1_fs_squeeze(&fs, 740u + (uint32_t)i);
    p1_fe_t eq_u[C4_C], eq_wc[64], eq_wb[8];
    p1_build_eq_lsb(u_c, C4_LOG_C, eq_u);
    p1_build_eq_lsb(w_cell, 6, eq_wc);
    p1_build_eq_lsb(w_bit,  3, eq_wb);
    p1_fe_t S_val = c4_eval_pub_table(pub->S_pub, eq_u, eq_wc, eq_wb);
    p1_fe_t D_val = c4_eval_pub_table(pub->D_pub, eq_u, eq_wc, eq_wb);
    qrom_fs_absorb(&fs, &cpf->sh_M_claim, sizeof(cpf->sh_M_claim));
    p1_fe_t chi0_r = p1_one();
    for (int i = 0; i < 4; i++) chi0_r = p1_mul(chi0_r, p1_add(p1_one(), r_t[i]));
    p1_fe_t sh_cur = p1_add(cpf->sh_M_claim, p1_mul(chi0_r, S_val));
    p1_fe_t z_sh[LOG_HASHES];
    for (int r = 0; r < LOG_HASHES; r++) {
        p1_fe_t s0 = cpf->sh_s0[r], s1 = p1_add(sh_cur, s0), s2 = cpf->sh_s2[r];
        p1_fe_t msg[2] = { s0, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_sh[r] = p1_fs_squeeze(&fs, 760u + (uint32_t)r);
        p1_fe_t zr = z_sh[r], A = p1_add(p1_sq(zr), zr);
        sh_cur = p1_add(p1_add(p1_mul(p1_add(p1_one(), zr), s0), p1_mul(zr, s1)), p1_mul(A, s2));
    }
    p1_fe_t W_ver = c4_eval_succ4(z_sh, r_t);
    for (int i = 0; i < C4_LOG_C; i++) W_ver = p1_mul(W_ver, p1_add(p1_add(p1_one(), u_c[i]), z_sh[4 + i]));
    if (!p1_eq(sh_cur, p1_mul(W_ver, cpf->sh_O_term))) { *err_code = 101; return 0; }
    qrom_fs_absorb(&fs, &cpf->sh_O_term, sizeof(cpf->sh_O_term));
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
        for (int col = 0; col < 8; col++)
            rcp = p1_add(rcp, p1_mul_base(eq_c[8 * col], iota8_gf128((uint8_t)((col << 4) ^ r))));
        p1_fe_t term = p1_add(pf->X_claim[r], rcp);
        if (r > 0) term = p1_add(term, p1_from_base(iota8_gf128(0xA5))); /* MixBytes(0x63) = 0xA5 */
        y_exp = p1_add(y_exp, p1_mul(eta_pow[r], term));
        y_exp = p1_add(y_exp, p1_mul(eta_pow[10 + r], pf->Y_claim[r]));
    }
    y_exp = p1_add(y_exp, p1_mul(eta_pow[20], p1_from_base(iota8_gf128(0xA5))));
    p1_fe_t eq_lo_A[128]; p1_build_eq_lsb(z_zc + LOG_CELLS, 7, eq_lo_A);
    p1_fe_t y_got = p1_zero();
    for (int u = 0; u < 128; u++) y_got = p1_add(y_got, p1_mul(eq_lo_A[u], pf->s_partial[u]));
    if (!p1_eq(y_got, y_exp)) { *err_code = 3; return 0; }
    qrom_fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));

    /* Check Extra Connected Wiring Inner Dot Products & Combine s_partial! */
    p1_fe_t s_comb[128]; memcpy(s_comb, pf->s_partial, sizeof(s_comb));
#if CONN_MODE == 1
    p1_fe_t pt_lo_B[7] = { z0, z1, z2, z3, u_c[0], u_c[1], u_c[2] };
    p1_fe_t eq_lo_B[128]; p1_build_eq_lsb(pt_lo_B, 7, eq_lo_B);
    p1_fe_t y_got_B = p1_zero();
    for (int u = 0; u < 128; u++) y_got_B = p1_add(y_got_B, p1_mul(eq_lo_B[u], cpf->s_partial_B[u]));
    if (!p1_eq(y_got_B, y_geo)) { *err_code = 102; return 0; }
    qrom_fs_absorb(&fs, cpf->s_partial_B, sizeof(cpf->s_partial_B));
    p1_fe_t rho_geo = p1_fs_squeeze(&fs, 810);
    for (int u = 0; u < 128; u++) s_comb[u] = p1_add(s_comb[u], p1_mul(rho_geo, cpf->s_partial_B[u]));
#elif CONN_MODE == 2
    p1_fe_t pt_M[7]   = { r_t[0], r_t[1], r_t[2], r_t[3], u_c[0], u_c[1], u_c[2] };
    p1_fe_t pt_Fin[7] = { p1_one(), p1_one(), p1_one(), p1_one(), u_c[0], u_c[1], u_c[2] };
    p1_fe_t eq_M[128], eq_Osc[128], eq_Fin[128];
    p1_build_eq_lsb(pt_M,   7, eq_M);
    p1_build_eq_lsb(z_sh,   7, eq_Osc);
    p1_build_eq_lsb(pt_Fin, 7, eq_Fin);
    p1_fe_t gM = p1_zero(), gOsc = p1_zero(), gFin = p1_zero();
    for (int u = 0; u < 128; u++) {
        gM   = p1_add(gM,   p1_mul(eq_M[u],   cpf->s_partial_M[u]));
        gOsc = p1_add(gOsc, p1_mul(eq_Osc[u], cpf->s_partial_Osc[u]));
        gFin = p1_add(gFin, p1_mul(eq_Fin[u], cpf->s_partial_Ofin[u]));
    }
    if (!p1_eq(gM,   cpf->sh_M_claim)) { *err_code = 103; return 0; }
    if (!p1_eq(gOsc, cpf->sh_O_term))  { *err_code = 104; return 0; }
    if (!p1_eq(gFin, D_val))           { *err_code = 105; return 0; }
    qrom_fs_absorb(&fs, cpf->s_partial_M,    sizeof(cpf->s_partial_M));
    qrom_fs_absorb(&fs, cpf->s_partial_Osc,  sizeof(cpf->s_partial_Osc));
    qrom_fs_absorb(&fs, cpf->s_partial_Ofin, sizeof(cpf->s_partial_Ofin));
    p1_fe_t rho1 = p1_fs_squeeze(&fs, 810), rho2 = p1_fs_squeeze(&fs, 811), rho3 = p1_fs_squeeze(&fs, 812);
    for (int u = 0; u < 128; u++) {
        s_comb[u] = p1_add(s_comb[u], p1_mul(rho1, cpf->s_partial_M[u]));
        s_comb[u] = p1_add(s_comb[u], p1_mul(rho2, cpf->s_partial_Osc[u]));
        s_comb[u] = p1_add(s_comb[u], p1_mul(rho3, cpf->s_partial_Ofin[u]));
    }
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
        p1_fe_t msg[3] = { pf->wsc_s0[r], pf->wsc_s1[r], pf->wsc_s2[r] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_open[r] = p1_fs_squeeze(&fs, 300u + (uint32_t)r);
        p1_fe_t z = z_open[r];
        wsc_claim = p1_add(pf->wsc_s0[r], p1_add(p1_mul(z, p1_add(wsc_claim, pf->wsc_s2[r])), p1_mul(p1_sq(z), pf->wsc_s2[r])));
    }

    /* Succinct Frobenius Verifier evaluation of E_tilde_m(z_open) including Connected Wiring terms! */
    p1_fe_t eq_b[8], eq_oc[64], eq_s[4];
    p1_build_eq_lsb(z_open, 3, eq_b); p1_build_eq_lsb(z_open + 3, 6, eq_oc); p1_build_eq_lsb(z_open + 9, 2, eq_s);
    p1_fe_t a_cur[12], d_cur[12], b1_cur[8], b2_cur[8], wmix_cur[64], zc_cur[6], zh_cur[P1_LOG_HH];
    memcpy(a_cur, a_st, sizeof(a_cur)); memcpy(d_cur, d_st, sizeof(d_cur));
    for (int b = 0; b < 8; b++) { b1_cur[b] = p1_from_base(IOTA16_BASIS[b]); b2_cur[b] = p1_from_base(g_omega_tilde[b]); }
    memcpy(wmix_cur, W_mix, sizeof(wmix_cur));
    for (int j = 0; j < 6; j++) zc_cur[j] = z_zc[j];
    for (int j = 0; j < P1_LOG_HH; j++) zh_cur[j] = z_zc[LOG_CELLS + 7 + j];

#if CONN_MODE == 1
    p1_fe_t rg_cur = rho_geo, zg_cur = z_geo, wc_cur[6], wb_cur[3], uhi_cur[P1_LOG_HH];
    for (int j = 0; j < 6; j++) wc_cur[j] = w_cell[j];
    for (int j = 0; j < 3; j++) wb_cur[j] = w_bit[j];
    for (int j = 0; j < P1_LOG_HH; j++) uhi_cur[j] = u_c[3 + j];
#elif CONN_MODE == 2
    p1_fe_t r1_cur = rho1, r2_cur = rho2, r3_cur = rho3, wc_cur[6], wb_cur[3], uhi_cur[P1_LOG_HH], zsh_cur[P1_LOG_HH];
    for (int j = 0; j < 6; j++) wc_cur[j] = w_cell[j];
    for (int j = 0; j < 3; j++) wb_cur[j] = w_bit[j];
    for (int j = 0; j < P1_LOG_HH; j++) { uhi_cur[j] = u_c[3 + j]; zsh_cur[j] = z_sh[7 + j]; }
#endif

    p1_fe_t E_eval[N_POLYS] = { p1_zero(), p1_zero(), p1_zero() };
    for (int k = 0; k < 256; k++) {
        p1_fe_t eq_hh = p1_one();
        for (int j = 0; j < P1_LOG_HH; j++) eq_hh = p1_mul(eq_hh, p1_add(p1_one(), p1_add(zh_cur[j], z_open[11 + j])));
        p1_fe_t C1 = p1_one();
        for (int j = 0; j < 6; j++) C1 = p1_mul(C1, p1_add(p1_one(), p1_add(zc_cur[j], z_open[3 + j])));
        p1_fe_t C2 = p1_zero();
        for (int c = 0; c < 64; c++) C2 = p1_add(C2, p1_mul(eq_oc[c], wmix_cur[c]));
        p1_fe_t B1 = p1_zero(), B2 = p1_zero();
        for (int b = 0; b < 8; b++) { B1 = p1_add(B1, p1_mul(eq_b[b], b1_cur[b])); B2 = p1_add(B2, p1_mul(eq_b[b], b2_cur[b])); }
        p1_fe_t coef_k = p1_mul(c_frob[k], eq_hh);
        p1_fe_t BC1 = p1_mul(coef_k, p1_mul(B1, C1)), BC2 = p1_mul(coef_k, p1_mul(B2, C2));
        for (int m = 0; m < N_POLYS; m++) {
            p1_fe_t Am = p1_zero(), Dm = p1_zero();
            for (int s = 0; s < 4; s++) { Am = p1_add(Am, p1_mul(eq_s[s], a_cur[4*m+s])); Dm = p1_add(Dm, p1_mul(eq_s[s], d_cur[4*m+s])); }
            E_eval[m] = p1_add(E_eval[m], p1_add(p1_mul(Am, BC1), p1_mul(Dm, BC2)));
        }
#if CONN_MODE == 1
        p1_fe_t eq_b_w = p1_one(), eq_c_w = p1_one(), eq_u_w = p1_one();
        for (int j = 0; j < 3; j++) eq_b_w = p1_mul(eq_b_w, p1_add(p1_one(), p1_add(wb_cur[j], z_open[j])));
        for (int j = 0; j < 6; j++) eq_c_w = p1_mul(eq_c_w, p1_add(p1_one(), p1_add(wc_cur[j], z_open[3 + j])));
        for (int j = 0; j < P1_LOG_HH; j++) eq_u_w = p1_mul(eq_u_w, p1_add(p1_one(), p1_add(uhi_cur[j], z_open[11 + j])));
        p1_fe_t base_g = p1_mul(p1_mul(c_frob[k], rg_cur), p1_mul(p1_mul(eq_b_w, eq_c_w), eq_u_w));
        E_eval[0] = p1_add(E_eval[0], p1_mul(base_g, p1_mul(eq_s[0], p1_add(p1_one(), zg_cur))));
        E_eval[2] = p1_add(E_eval[2], p1_mul(base_g, p1_mul(eq_s[3], zg_cur)));
        rg_cur = p1_sq(rg_cur); zg_cur = p1_sq(zg_cur);
        for (int j = 0; j < 6; j++) wc_cur[j] = p1_sq(wc_cur[j]);
        for (int j = 0; j < 3; j++) wb_cur[j] = p1_sq(wb_cur[j]);
        for (int j = 0; j < P1_LOG_HH; j++) uhi_cur[j] = p1_sq(uhi_cur[j]);
#elif CONN_MODE == 2
        p1_fe_t eq_b_w = p1_one(), eq_c_w = p1_one(), eq_u_w = p1_one(), eq_zsh_w = p1_one();
        for (int j = 0; j < 3; j++) eq_b_w = p1_mul(eq_b_w, p1_add(p1_one(), p1_add(wb_cur[j], z_open[j])));
        for (int j = 0; j < 6; j++) eq_c_w = p1_mul(eq_c_w, p1_add(p1_one(), p1_add(wc_cur[j], z_open[3 + j])));
        for (int j = 0; j < P1_LOG_HH; j++) {
            eq_u_w   = p1_mul(eq_u_w,   p1_add(p1_one(), p1_add(uhi_cur[j], z_open[11 + j])));
            eq_zsh_w = p1_mul(eq_zsh_w, p1_add(p1_one(), p1_add(zsh_cur[j], z_open[11 + j])));
        }
        p1_fe_t bc_w = p1_mul(c_frob[k], p1_mul(eq_b_w, eq_c_w));
        E_eval[0] = p1_add(E_eval[0], p1_mul(bc_w, p1_mul(eq_s[0], p1_mul(r1_cur, eq_u_w))));
        E_eval[2] = p1_add(E_eval[2], p1_mul(bc_w, p1_mul(eq_s[3], p1_add(p1_mul(r2_cur, eq_zsh_w), p1_mul(r3_cur, eq_u_w)))));
        r1_cur = p1_sq(r1_cur); r2_cur = p1_sq(r2_cur); r3_cur = p1_sq(r3_cur);
        for (int j = 0; j < 6; j++) wc_cur[j] = p1_sq(wc_cur[j]);
        for (int j = 0; j < 3; j++) wb_cur[j] = p1_sq(wb_cur[j]);
        for (int j = 0; j < P1_LOG_HH; j++) { uhi_cur[j] = p1_sq(uhi_cur[j]); zsh_cur[j] = p1_sq(zsh_cur[j]); }
#endif
        for (int i = 0; i < 12; i++) { a_cur[i] = p1_sq(a_cur[i]); d_cur[i] = p1_sq(d_cur[i]); }
        for (int i = 0; i < 8; i++)  { b1_cur[i] = p1_sq(b1_cur[i]); b2_cur[i] = p1_sq(b2_cur[i]); }
        for (int i = 0; i < 64; i++) wmix_cur[i] = p1_sq(wmix_cur[i]);
        for (int j = 0; j < 6; j++) zc_cur[j] = p1_sq(zc_cur[j]);
        for (int j = 0; j < P1_LOG_HH; j++) zh_cur[j] = p1_sq(zh_cur[j]);
    }
    p1_fe_t wsc_rhs = p1_zero();
    for (int m = 0; m < N_POLYS; m++) wsc_rhs = p1_add(wsc_rhs, p1_mul(pf->t_claim[m], E_eval[m]));
    if (!p1_eq(wsc_claim, wsc_rhs)) { *err_code = 5; return 0; }
    qrom_fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    double tv3 = now_sec();

    /* Stage 5 FRI + PoW + 156 Merkle Query Openings (100% identical to Phase 1!) */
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
    double tv4 = now_sec();
    if (vt) {
        vt->v_zc_ms   = (tv1 - tv0) * 1e3;
        vt->v_wire_ms = (tv2 - tv1) * 1e3;
        vt->v_rs_ms   = (tv3 - tv2) * 1e3;
        vt->v_fri_ms  = (tv4 - tv3) * 1e3;
        vt->v_tot_ms  = (tv4 - tv0) * 1e3;
    }
    *err_code = 0;
    return 1;
}

typedef struct {
    int id, base_core, nt, pow_bits, iters;
    pthread_barrier_t *bar;
    double wall_ms;
    c4_timings_t last_tm;
} c4_mp_arg_t;

static void *c4_mp_worker(void *varg) {
    c4_mp_arg_t *a = (c4_mp_arg_t *)varg;
    set_single_core_affinity(a->base_core);
    ccd_pool_t pool; pool_init_pinned(&pool, a->base_core, a->nt);
    p1_mem_t *mem = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t));
    p1_mem_init(mem);
    c4_pub_stmt_t *pub = (c4_pub_stmt_t *)calloc(1, sizeof(c4_pub_stmt_t));
    c4_proof_t *pf = (c4_proof_t *)calloc(1, sizeof(c4_proof_t));
    c4_generate_chains(mem->inputs, pub, 0xA5A55A5A12345678ULL + (uint64_t)a->id * 0x9E3779B97F4A7C15ULL);
    c4_timings_t tm;
    /* 1 warm-up */
    c4_prove(&pool, mem, pub, P1_DEFAULT_Q, a->pow_bits, pf, &tm);
    int verr = 0;
    if (!c4_verify(pf, pub, &verr, NULL)) { fprintf(stderr, "2x8 worker %d verify failed err=%d\n", a->id, verr); _Exit(2); }
    pthread_barrier_wait(a->bar);
    double t0 = now_sec();
    for (int it = 0; it < a->iters; it++) {
        if (a->pow_bits > 0 && it > 0) {
            /* Distinct seed per iteration so geometric PoW variance averages across puzzles */
            pub->pub_digest[0] ^= (uint8_t)it;
        }
        c4_prove(&pool, mem, pub, P1_DEFAULT_Q, a->pow_bits, pf, &tm);
    }
    pthread_barrier_wait(a->bar);
    a->wall_ms = (now_sec() - t0) * 1e3;
    a->last_tm = tm;
    return NULL;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int pow_bits  = (argc >= 2) ? atoi(argv[1]) : 0;
    int n_threads = (argc >= 3) ? atoi(argv[2]) : 8;
    int n_provers = (argc >= 4) ? atoi(argv[3]) : 1; /* 1 = 1x8 CCD0, 2 = 2x8 CCD0+CCD1 */
    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init failed\n"); return 1; }

    const char *mname = (CONN_MODE == 0) ? "Mode 0: Independent Phase1 B3 Control"
                      : (CONN_MODE == 1) ? "Mode 1: Phase1 B3 + Geometric Fingerprint"
                                         : "Mode 2: Phase1 B3 + Structured Shift SC";

    if (n_provers == 2) {
        const int MP_IT = 12;
        pthread_barrier_t bar; pthread_barrier_init(&bar, NULL, 2);
        c4_mp_arg_t args[2] = {
            { 0, 0, n_threads, pow_bits, MP_IT, &bar, 0.0, {0} },
            { 1, 8, n_threads, pow_bits, MP_IT, &bar, 0.0, {0} }
        };
        pthread_t th[2];
        for (int p = 0; p < 2; p++) pthread_create(&th[p], NULL, c4_mp_worker, &args[p]);
        for (int p = 0; p < 2; p++) pthread_join(th[p], NULL);
        double max_wall = (args[0].wall_ms > args[1].wall_ms) ? args[0].wall_ms : args[1].wall_ms;
        double tot_perms = 2.0 * (double)MP_IT * (double)N_HASHES;
        double agg_tput = tot_perms / (max_wall * 1e-3);
        double ms_per_proof = max_wall / (double)MP_IT;
        double ms_amort = max_wall / (2.0 * (double)MP_IT);
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        printf("EXP 4 [2x%d Dual-CCD] | %s | pow=%d | Wall/pf=%.2f ms | Amort=%.2f ms/chk | Agg=%.1fK perms/s (Per-worker=%.1fK/s) | RSS=%.1f MB\n",
               n_threads, mname, pow_bits, ms_per_proof, ms_amort, agg_tput / 1e3, agg_tput / 2e3, ru.ru_maxrss / 1024.0);
        fflush(stdout); _Exit(0);
    }

    set_single_core_affinity(0);
    ccd_pool_t pool; pool_init_pinned(&pool, 0, n_threads);
    p1_mem_t *mem = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t));
    p1_mem_init(mem);
    c4_pub_stmt_t *pub = (c4_pub_stmt_t *)calloc(1, sizeof(c4_pub_stmt_t));
    c4_generate_chains(mem->inputs, pub, 0xA5A55A5A12345678ULL);

    c4_proof_t *pf = (c4_proof_t *)calloc(1, sizeof(c4_proof_t));
    c4_timings_t tm;
    c4_vtimings_t vt;
    c4_prove(&pool, mem, pub, P1_DEFAULT_Q, pow_bits, pf, &tm);
    int verr = 0;
    int honest_ok = c4_verify(pf, pub, &verr, &vt);

    printf("====================================================================================================\n");
    printf("EXP 4 | %s | N=8,192 (512x16 chains) | %dT (CCD0) | Q=%d | pow=%d\n",
           mname, n_threads, P1_DEFAULT_Q, pow_bits);
    printf("  Honest End-to-End Verify (ZC+Wire+RS+WSC+FRI+Merkle): %s (err=%d)\n", honest_ok ? "PASS" : "FAIL", verr);
    if (!honest_ok) return 1;

#if CONN_MODE > 0
    /* 5/5 ADVERSARIAL TAMPER TESTS AGAINST FULL END-TO-END VERIFIER! */
    int tamp_rej = 0;
    c4_proof_t *bpf = (c4_proof_t *)calloc(1, sizeof(c4_proof_t));
    c4_pub_stmt_t *bpub = (c4_pub_stmt_t *)calloc(1, sizeof(c4_pub_stmt_t));
    /* T1: Broken interior chain link (chain 5, step 7 input ^= 1 -> ALL 8,192 Grøstl hashes STILL VALID!) */
    mem->inputs[(size_t)((5u << 4) | 7u) * 64u] ^= 0x01u;
    c4_prove(&pool, mem, pub, P1_DEFAULT_Q, 0, bpf, &tm);
    if (!c4_verify(bpf, pub, &verr, NULL)) tamp_rej++;
    mem->inputs[(size_t)((5u << 4) | 7u) * 64u] ^= 0x01u;
    /* T2: Corrupted public endpoint (flip 1 bit of D_pub[3] and rehash stmt) */
    memcpy(bpub, pub, sizeof(*bpub)); bpub->D_pub[3][12] ^= 0x80u; c4_hash_pub_stmt(bpub);
    c4_prove(&pool, mem, bpub, P1_DEFAULT_Q, 0, bpf, &tm);
    if (!c4_verify(bpf, bpub, &verr, NULL)) tamp_rej++;
    /* T3: Swapped chain identities (swap chain 0 and chain 1 in public statement) */
    memcpy(bpub, pub, sizeof(*bpub));
    uint8_t tmp64[64];
    memcpy(tmp64, bpub->S_pub[0], 64); memcpy(bpub->S_pub[0], bpub->S_pub[1], 64); memcpy(bpub->S_pub[1], tmp64, 64);
    memcpy(tmp64, bpub->D_pub[0], 64); memcpy(bpub->D_pub[0], bpub->D_pub[1], 64); memcpy(bpub->D_pub[1], tmp64, 64);
    c4_hash_pub_stmt(bpub);
    c4_prove(&pool, mem, bpub, P1_DEFAULT_Q, 0, bpf, &tm);
    if (!c4_verify(bpf, bpub, &verr, NULL)) tamp_rej++;
    /* T4: Omitted chain (replace chain 9 with valid dummy chain not matching pub[9]) */
    uint8_t saved_c9[16 * 64]; memcpy(saved_c9, mem->inputs + (size_t)(9u << 4) * 64u, sizeof(saved_c9));
    uint8_t dum[64] = {0xEE};
    for (uint32_t t = 0; t < 16; t++) {
        memcpy(mem->inputs + (size_t)((9u << 4) | t) * 64u, dum, 64);
        uint8_t o[64]; c4_grostl_mmo_1x(dum, o); memcpy(dum, o, 64);
    }
    c4_prove(&pool, mem, pub, P1_DEFAULT_Q, 0, bpf, &tm);
    if (!c4_verify(bpf, pub, &verr, NULL)) tamp_rej++;
    memcpy(mem->inputs + (size_t)(9u << 4) * 64u, saved_c9, sizeof(saved_c9));
    /* T5: Independently substituted / forged port data (tamper s_partial_B / s_partial_M while keeping ZC valid!) */
    memcpy(bpf, pf, sizeof(*bpf));
  #if CONN_MODE == 1
    bpf->s_partial_B[0].lo.w[0] ^= 1u;
  #else
    bpf->s_partial_M[0].lo.w[0] ^= 1u;
  #endif
    if (!c4_verify(bpf, pub, &verr, NULL)) tamp_rej++;
    printf("  Adversarial Tamper Rejections: %d/5 (broken-link, bad-endpoint, swapped-IDs, omitted-chain, forged-port)\n", tamp_rej);
    free(bpf); free(bpub);
    if (tamp_rej != 5) return 1;
#endif

    /* Benchmark 9 warm runs (p50 & p95); distinct pub_digest seed per iter when pow_bits>0 */
    const int IT = 9;
    double s1[9], s2[9], s3a[9], wr[9], o1[9], o2w[9], s5[9], tot[9];
    double vzc[9], vwr[9], vrs[9], vfr[9], vm[9];
    uint8_t orig_dig0 = pub->pub_digest[0];
    for (int it = 0; it < IT; it++) {
        if (pow_bits > 0) pub->pub_digest[0] = (uint8_t)(orig_dig0 ^ (uint8_t)(it * 37));
        c4_prove(&pool, mem, pub, P1_DEFAULT_Q, pow_bits, pf, &tm);
        s1[it]=tm.s1_ms; s2[it]=tm.s2_ms; s3a[it]=tm.s3a_ms; wr[it]=tm.wire_ms;
        o1[it]=tm.s4_o1_ms; o2w[it]=tm.s4_o2_wsc_ms; s5[it]=tm.s5_ms; tot[it]=tm.total_ms;
        if (!c4_verify(pf, pub, &verr, &vt)) { fprintf(stderr, "verify failed it=%d err=%d\n", it, verr); return 1; }
        vzc[it]=vt.v_zc_ms; vwr[it]=vt.v_wire_ms; vrs[it]=vt.v_rs_ms; vfr[it]=vt.v_fri_ms; vm[it]=vt.v_tot_ms;
    }
    qsort(s1,IT,8,cmp_dbl); qsort(s2,IT,8,cmp_dbl); qsort(s3a,IT,8,cmp_dbl); qsort(wr,IT,8,cmp_dbl);
    qsort(o1,IT,8,cmp_dbl); qsort(o2w,IT,8,cmp_dbl); qsort(s5,IT,8,cmp_dbl); qsort(tot,IT,8,cmp_dbl);
    qsort(vzc,IT,8,cmp_dbl); qsort(vwr,IT,8,cmp_dbl); qsort(vrs,IT,8,cmp_dbl); qsort(vfr,IT,8,cmp_dbl); qsort(vm,IT,8,cmp_dbl);
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    size_t wire_b = c4_proof_wire_bytes(pf);
    printf("----------------------------------------------------------------------------------------------------\n");
    printf("  PROVER (%dT, 1x8K proof): Total p50=%6.2f ms (p95=%6.2f ms) | Per-worker=%.1fK perms/s\n",
           n_threads, tot[4], tot[8], 8192.0 / (tot[4] * 1e-3) / 1e3);
    printf("    Stages: S1=%.2f | S2=%.2f | S3A(ZC)=%.2f | S3B(Wire)=%.2f | S4_O1=%.2f | S4_O2+WSC=%.2f | S5(FRI)=%.2f ms\n",
           s1[4], s2[4], s3a[4], wr[4], o1[4], o2w[4], s5[4]);
    printf("  1-Core Verify p50 = %.3f ms (p95 = %.3f ms) [V_ZC=%.3f | V_Wire+Pub=%.3f | V_RS+Frob=%.3f | V_FRI=%.3f ms]\n",
           vm[4], vm[8], vzc[4], vwr[4], vrs[4], vfr[4]);
    printf("  Wire = %zu B (%.2f KiB) | Peak RSS = %.1f MB\n",
           wire_b, wire_b / 1024.0, ru.ru_maxrss / 1024.0);
    printf("====================================================================================================\n\n");
    fflush(stdout); _Exit(0);
    return 0;
}
