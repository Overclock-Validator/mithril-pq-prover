/* ============================================================================
 * EXP 13 (PRIORITY 4): APPLICATION-INDEPENDENT ULTRAFOLD-BAILEY 2-CCD END-TO-END
 *        GLOBAL 16,384-PERMUTATION STARK (INDEPENDENT PERMS + CONNECTED CHAINS)
 *
 *   Benchmarks complete, end-to-end verified 16,384-permutation global proofs
 *   (Cat1-256F, GF(2^256), Rate 1/4, N_K=16,384, N_RS=65,536, 156q, BLAKE3):
 *     1. Monolithic 1x16 Global 16K Reference (standard Stage 2 commit)
 *     2. Cooperative UltraFold-Bailey 2x8 Global 16K (CCD0=shard0, CCD1=shard1):
 *          - Stage 1: CCD-local L3 witness generation (8,192 perms/CCD)
 *          - Stage 2: Bailey Top-13 NTT (local) -> 1 bulk cross-CCD exchange (24 MiB)
 *                     -> Bailey Bottom-1 butterfly + 16x BLAKE3 Merkle (local)
 *          - Asserts BIT-EXACT tree0[1] root match vs Monolithic 1x16!
 *          - Stage 3A: 20-round B3 cubic zerocheck (with 16T cooperation)
 *          - Stage 4:  Ring-Switch + WSC (with 16T-parallel Frobenius LUT!)
 *          - Stage 5:  FRI-4 + 156 queries (O(1) local Bailey leaf0 opening!)
 *     3. Workload B (Application-Independent Connected Hash Chains):
 *          - 1,024 x 16-step sequential Grøstl-P512 chains (15,360 verified links)
 *          - Common-Mask Step-Major layout: Low-Lane Rank = 1, ZERO extra s_partial,
 *            ZERO extra proof bytes, verified with 6/6 tamper rejections including
 *            a locally-valid broken chain link!
 *
 *   Zero consensus logic; `binius_gpu/` untouched. Strictly unprivileged offline run.
 * ============================================================================ */
#define _GNU_SOURCE
#define P1_LOG_HASHES 14
#define P1_CAT1_256   1
#define P1_GF8_R1     1
#define P1_GF8_R2     1
#define P1_AVX512_S5  1

#define main p1_orig_main
#include "../engine/grostl_p1_engine.c"
#undef main

/* ==================== 16T-PARALLEL FROBENIUS LUT BUILDER (PRIORITY 5 WIN!) ==================== */
typedef struct {
    const p1_fe_t *c_frob;
    p1_frob_lut_t *fb;
} e13_mlut_ctx_t;

static void e13_mlut_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e13_mlut_ctx_t *ctx = (e13_mlut_ctx_t *)vctx;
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

static void e13_build_frob_lut_par(ccd_pool_t *pool, p1_fe_t alpha, p1_frob_lut_t *fb) {
    p1_fe_t cf[256], cur = p1_one();
    for (int k = 0; k < 256; k++) { cf[k] = cur; cur = p1_mul(cur, alpha); }
    e13_mlut_ctx_t c = { cf, fb };
    pool_run(pool, e13_mlut_worker, &c);
}

/* ==================== ULTRAFOLD-BAILEY 2-CCD ARENA & WORKERS ==================== */
#define UF_HALF_K      8192u
#define UF_HALF_LEAVES 16384u

typedef struct {
    /* Shard coeffs M_w[c][0..8191] (6 MiB per shard = 12 MiB total) */
    __m512i *M_lo[2][P1_N_CHUNKS], *M_hi[2][P1_N_CHUNKS];
    /* Post-top-13 evaluations H_w[c][0..32767] (16 cosets x 2048 pts = 24 MiB/shard) */
    __m512i *H_lo[2][P1_N_CHUNKS], *H_hi[2][P1_N_CHUNKS];
    /* Received half after single bulk cross-CCD exchange (8 cosets x 2048 pts = 12 MiB/shard) */
    __m512i *H_rx_lo[2][P1_N_CHUNKS], *H_rx_hi[2][P1_N_CHUNKS];
} e13_bailey_t;

static void e13_bailey_init(e13_bailey_t *b) {
    for (int w = 0; w < 2; w++) {
        for (int c = 0; c < P1_N_CHUNKS; c++) {
            b->M_lo[w][c]    = (__m512i *)p1_alloc64((size_t)UF_HALF_K * sizeof(__m512i));
            b->M_hi[w][c]    = (__m512i *)p1_alloc64((size_t)UF_HALF_K * sizeof(__m512i));
            b->H_lo[w][c]    = (__m512i *)p1_alloc64((size_t)(N_RS >> 1) * sizeof(__m512i));
            b->H_hi[w][c]    = (__m512i *)p1_alloc64((size_t)(N_RS >> 1) * sizeof(__m512i));
            b->H_rx_lo[w][c] = (__m512i *)p1_alloc64((size_t)UF_HALF_LEAVES * sizeof(__m512i));
            b->H_rx_hi[w][c] = (__m512i *)p1_alloc64((size_t)UF_HALF_LEAVES * sizeof(__m512i));
        }
    }
}

/* Phase 2a-1: Each CCD splits ONLY its local shard M_w[u] = P[2u + w] (u=0..8191) */
typedef struct {
    const uint8_t *polys[N_POLYS];
    e13_bailey_t  *b;
} e13_bsplit_ctx_t;

static void e13_bailey_split_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    (void)nt;
    e13_bsplit_ctx_t *ctx = (e13_bsplit_ctx_t *)vctx;
    int w = tid >> 3, lt = tid & 7;
    uint32_t u0 = (uint32_t)lt * (UF_HALF_K >> 3), u1 = u0 + (UF_HALF_K >> 3);
    const __m512i idx_lo = _mm512_setr_epi64(0x0E0C0A0806040200ULL, 0x1E1C1A1816141210ULL, 0x2E2C2A2826242220ULL, 0x3E3C3A3836343230ULL,
                                             0x4E4C4A4846444240ULL, 0x5E5C5A5856545250ULL, 0x6E6C6A6866646260ULL, 0x7E7C7A7876747270ULL);
    const __m512i idx_hi = _mm512_setr_epi64(0x0F0D0B0907050301ULL, 0x1F1D1B1917151311ULL, 0x2F2D2B2927252321ULL, 0x3F3D3B3937353331ULL,
                                             0x4F4D4B4947454341ULL, 0x5F5D5B5957555351ULL, 0x6F6D6B6967656361ULL, 0x7F7D7B7977757371ULL);
    const int cpm = P1_N_CHUNKS / N_POLYS;
    for (int m = 0; m < N_POLYS; m++) {
        const uint8_t *src = ctx->polys[m];
        for (int sub = 0; sub < cpm; sub++) {
            __m512i *dlo = ctx->b->M_lo[w][m * cpm + sub];
            __m512i *dhi = ctx->b->M_hi[w][m * cpm + sub];
            for (uint32_t u = u0; u < u1; u++) {
                uint32_t j = (u << 1) | (uint32_t)w;
                size_t off = (((size_t)j << LOG_INTERLEAVE) + (size_t)sub * 8u) * 16u;
                __m512i a = _mm512_loadu_si512(src + off);
                __m512i b = _mm512_loadu_si512(src + off + 64);
                dlo[u] = _mm512_permutex2var_epi8(a, idx_lo, b);
                dhi[u] = _mm512_permutex2var_epi8(a, idx_hi, b);
            }
        }
    }
}

/* Phase 2a-2: Local Bailey Top-13 NTT (levels 13..1) on shard w's 8,192 coeffs across all 16 cosets */
static void e13_eval_bailey_top_coset(
    const __m512i *mw_lo, const __m512i *mw_hi, uint32_t cid,
    __m512i *hlo, __m512i *hhi
) {
    const uint32_t x_base = cid << 12;
    const uint16_t c13 = g_what_flat[13][x_base >> 14] ^ (uint16_t)((cid >> 1) & 1u);
    const uint16_t c12 = g_what_flat[12][x_base >> 13] ^ (uint16_t)(cid & 1u);
    const uint16_t c12_13 = gf16_mul_s(c12, c13);
    const gfni_tw_t t1 = make_gfni_tw(c12), t2 = make_gfni_tw(c13), t3 = make_gfni_tw(c12_13);
    __m512i v10 = _mm512_set1_epi8((char)t1.w0), v1c = _mm512_set1_epi8((char)t1.w1c), v11 = _mm512_set1_epi8((char)t1.w1), v1s = _mm512_set1_epi8((char)t1.wsum);
    __m512i v20 = _mm512_set1_epi8((char)t2.w0), v2c = _mm512_set1_epi8((char)t2.w1c), v21 = _mm512_set1_epi8((char)t2.w1), v2s = _mm512_set1_epi8((char)t2.wsum);
    __m512i v30 = _mm512_set1_epi8((char)t3.w0), v3c = _mm512_set1_epi8((char)t3.w1c), v31 = _mm512_set1_epi8((char)t3.w1), v3s = _mm512_set1_epi8((char)t3.wsum);
    for (uint32_t u = 0; u < 2048; u++) {
        __m512i al = mw_lo[u], ah = mw_hi[u];
        if (c12)    gfni_madd_64x(&al, &ah, mw_lo[u + 2048], mw_hi[u + 2048], v10, v1c, v11, v1s);
        if (c13)    gfni_madd_64x(&al, &ah, mw_lo[u + 4096], mw_hi[u + 4096], v20, v2c, v21, v2s);
        if (c12_13) gfni_madd_64x(&al, &ah, mw_lo[u + 6144], mw_hi[u + 6144], v30, v3c, v31, v3s);
        hlo[u] = al; hhi[u] = ah;
    }
    for (int i = 11; i >= 1; i--) {
        uint32_t half = 1u << (i - 1), stride = half << 1;
        for (uint32_t blk = 0; blk < 2048; blk += stride) {
            gfni_tw_t tw = g_gfni_tw[i][(x_base | (blk << 1)) >> (i + 1)];
            __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
            __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
            for (uint32_t u = 0; u < half; u++)
                gfni_bfly_64x(&hlo[blk + u], &hhi[blk + u], &hlo[blk + u + half], &hhi[blk + u + half], vw0, vwc, vw1, vws);
        }
    }
}

static void e13_bailey_top_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr; (void)nt;
    e13_bailey_t *b = (e13_bailey_t *)vctx;
    int w = tid >> 3, lt = tid & 7;
    /* Each of the 8 threads on CCD w computes 2 cosets (all 6 chunks) locally! */
    for (uint32_t cid = (uint32_t)(2 * lt); cid < (uint32_t)(2 * lt + 2); cid++) {
        for (int c = 0; c < P1_N_CHUNKS; c++) {
            e13_eval_bailey_top_coset(b->M_lo[w][c], b->M_hi[w][c], cid,
                                      b->H_lo[w][c] + (cid << 11), b->H_hi[w][c] + (cid << 11));
        }
    }
}

/* Phase 2b: Single bulk cross-CCD exchange (24 MiB total = 12 MiB CCD1->CCD0 + 12 MiB CCD0->CCD1) */
static void e13_bailey_exch_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr; (void)nt;
    e13_bailey_t *b = (e13_bailey_t *)vctx;
    int w = tid >> 3, lt = tid & 7;
    int peer = w ^ 1;
    uint32_t cid = (uint32_t)(w * 8 + lt);
    uint32_t loc_off = (uint32_t)lt << 11;
    uint32_t src_off = cid << 11;
    for (int c = 0; c < P1_N_CHUNKS; c++) {
        memcpy(b->H_rx_lo[w][c] + loc_off, b->H_lo[peer][c] + src_off, 2048u * sizeof(__m512i));
        memcpy(b->H_rx_hi[w][c] + loc_off, b->H_hi[peer][c] + src_off, 2048u * sizeof(__m512i));
    }
}

/* Phase 2c: 100% CCD-local bottom butterfly i=0 + 16-way AVX-512 BLAKE3 Merkle subtrees! */
typedef struct {
    e13_bailey_t *b;
    uint8_t     (*tree0)[32];
} e13_bbot_ctx_t;

static void e13_bailey_bot_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt;
    e13_bbot_ctx_t *ctx = (e13_bbot_ctx_t *)vctx;
    e13_bailey_t *b = ctx->b;
    int w = tid >> 3, lt = tid & 7;
    uint32_t cid = (uint32_t)(w * 8 + lt);
    uint32_t leaf_base = cid << 11;
    uint32_t loc_off   = (uint32_t)lt << 11;
    __m512i *cv_soa = scr->cv_soa;

    const __m512i iv0 = _mm512_set1_epi32((int)B3_IV0), iv1 = _mm512_set1_epi32((int)B3_IV1);
    const __m512i iv2 = _mm512_set1_epi32((int)B3_IV2), iv3 = _mm512_set1_epi32((int)B3_IV3);
    const __m512i iv4 = _mm512_set1_epi32((int)B3_IV4), iv5 = _mm512_set1_epi32((int)B3_IV5);
    const __m512i iv6 = _mm512_set1_epi32((int)B3_IV6), iv7 = _mm512_set1_epi32((int)B3_IV7);
    for (int g = 0; g < Q_COSET_LEAVES / 16; g++) {
        cv_soa[8*g+0]=iv0; cv_soa[8*g+1]=iv1; cv_soa[8*g+2]=iv2; cv_soa[8*g+3]=iv3;
        cv_soa[8*g+4]=iv4; cv_soa[8*g+5]=iv5; cv_soa[8*g+6]=iv6; cv_soa[8*g+7]=iv7;
    }

    for (int c = 0; c < P1_N_CHUNKS; c++) {
        const __m512i *e0l = (w == 0) ? (b->H_lo[0][c] + leaf_base) : (b->H_rx_lo[1][c] + loc_off);
        const __m512i *e0h = (w == 0) ? (b->H_hi[0][c] + leaf_base) : (b->H_rx_hi[1][c] + loc_off);
        const __m512i *e1l = (w == 0) ? (b->H_rx_lo[0][c] + loc_off) : (b->H_lo[1][c] + leaf_base);
        const __m512i *e1h = (w == 0) ? (b->H_rx_hi[0][c] + loc_off) : (b->H_hi[1][c] + leaf_base);

        for (uint32_t g = 0; g < 128; g++) {
            __m512i *cv = cv_soa + 8 * g;
            __m512i r0l[16], r0h[16], r1l[16], r1h[16], m[16];
            uint32_t u_base = g << 4;
            for (int k = 0; k < 16; k++) {
                uint32_t u = u_base + (uint32_t)k;
                gfni_tw_t tw = g_gfni_tw[0][leaf_base + u];
                __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                __m512i a0l = e0l[u], a0h = e0h[u], a1l = e1l[u], a1h = e1h[u];
                gfni_bfly_64x(&a0l, &a0h, &a1l, &a1h, vw0, vwc, vw1, vws);
                r0l[k] = a0l; r0h[k] = a0h; r1l[k] = a1l; r1h[k] = a1h;
            }
            transpose_16x16_u32(r0l, m);
            b3_compress_16x_full_out32(cv, m, 64, (c == 0) ? B3_CHUNK_START : 0, cv);
            transpose_16x16_u32(r0h, m);
            b3_compress_16x_full_out32(cv, m, 64, 0, cv);
            transpose_16x16_u32(r1l, m);
            b3_compress_16x_full_out32(cv, m, 64, 0, cv);
            transpose_16x16_u32(r1h, m);
            b3_compress_16x_full_out32(cv, m, 64, (c == P1_N_CHUNKS - 1) ? (B3_CHUNK_END | B3_ROOT) : 0, cv);
        }
    }
    uint8_t (*leaf_dst)[32] = ctx->tree0 + N_LEAVES0 + leaf_base;
    for (int g = 0; g < Q_COSET_LEAVES / 16; g++)
        store_cv16_aos(cv_soa + 8 * g, leaf_dst + 16 * g);

    /* Build local 2048-leaf subtree for coset `cid` */
    uint32_t lvl_off = N_LEAVES0 >> 1, base_i = leaf_base >> 1, cnt = Q_COSET_LEAVES >> 1;
    while (cnt >= 1) {
        if (cnt >= 16)
            for (uint32_t i = 0; i < cnt; i += 16)
                b3_hash_parents_16x(ctx->tree0 + 2u * (lvl_off + base_i + i), ctx->tree0 + lvl_off + base_i + i);
        else
            for (uint32_t i = 0; i < cnt; i++)
                p1_parent_scalar(ctx->tree0[2u * (lvl_off + base_i + i)], ctx->tree0[2u * (lvl_off + base_i + i) + 1u], ctx->tree0[lvl_off + base_i + i]);
        lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
    }
}

/* UltraFold-Bailey O(1) Stage 5 leaf0 query opening (ONLY 1 bottom butterfly per query! ZERO full-coset replay!) */
typedef struct {
    const e13_bailey_t *b;
    p1_proof_t         *pf;
} e13_bqeval_ctx_t;

static void e13_bailey_qeval_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e13_bqeval_ctx_t *ctx = (e13_bqeval_ctx_t *)vctx;
    int nq = ctx->pf->n_queries;
    for (int qi = tid; qi < nq; qi += nt) {
        p1_query_t *qr = &ctx->pf->queries[qi];
        uint32_t idx0 = qr->leaf_idx0;
        int w = (idx0 >= UF_HALF_LEAVES) ? 1 : 0;
        uint32_t loc = idx0 - (uint32_t)w * UF_HALF_LEAVES;
        gfni_tw_t tw = g_gfni_tw[0][idx0];
        __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
        __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
        for (int c = 0; c < P1_N_CHUNKS; c++) {
            __m512i u0l = (w == 0) ? ctx->b->H_lo[0][c][idx0] : ctx->b->H_rx_lo[1][c][loc];
            __m512i u0h = (w == 0) ? ctx->b->H_hi[0][c][idx0] : ctx->b->H_rx_hi[1][c][loc];
            __m512i u1l = (w == 0) ? ctx->b->H_rx_lo[0][c][loc] : ctx->b->H_lo[1][c][idx0];
            __m512i u1h = (w == 0) ? ctx->b->H_rx_hi[0][c][loc] : ctx->b->H_hi[1][c][idx0];
            gfni_bfly_64x(&u0l, &u0h, &u1l, &u1h, vw0, vwc, vw1, vws);
            _mm512_storeu_si512(qr->leaf0[c][0],      u0l);
            _mm512_storeu_si512(qr->leaf0[c][0] + 64, u0h);
            _mm512_storeu_si512(qr->leaf0[c][1],      u1l);
            _mm512_storeu_si512(qr->leaf0[c][1] + 64, u1h);
        }
    }
}

/* ==================== WORKLOAD B: CONNECTED 16-STEP HASH CHAINS (COMMON-MASK RANK-1!) ==================== */
/* Layout for 16,384 perms = 1,024 chains x 16 steps:
 *   h = (step << 10) | (grp << 7) | lane   [step in 0..15, grp in 0..7, lane in 0..127]
 *   => h_hi = (step << 3) | grp (0..127), h_lo = lane (0..127)
 *   Link constraint: for all step=0..14, grp=0..7, lane=0..127:
 *     M(step+1, grp, lane) == O(step, grp, lane)
 *   Common-Mask Stage 4 absorption (ZERO extra s_partial, ZERO extra bytes!):
 *     sum_{hh=0..127} eq_link_M[hh] * M(z_c, l, hh) + eq_link_O[hh] * O(z_c, l, hh)
 *     where eq_link_M[(s<<3)|g] = (s>=1) ? kappa * eq_grp[g] * tau^{s-1} : 0
 *           eq_link_O[(s<<3)|g] = (s<=14)? kappa * eq_grp[g] * tau^{s}   : 0
 *   Because M and O share the EXACT SAME (z_c, IOTA16_BASIS[b], eq_lo[l]), Low-Lane Rank stays 1! */

typedef struct {
    const uint8_t *polys[N_POLYS];
    const gf128_t *W_base;     /* [N_POLYS * 2048] */
    const gf128_t *W_link_MO;  /* [512] = eq_c[c] * IOTA16_BASIS[b] (same for M and O!) */
    const gf128_t *eq_hi;      /* [P1_N_HH] */
    const gf128_t *eq_link_M;  /* [P1_N_HH] */
    const gf128_t *eq_link_O;  /* [P1_N_HH] */
    gf128_t        partial_s[MAX_WORKERS][128];
} e13_chain_o1_ctx_t;

static void e13_chain_o1_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    e13_chain_o1_ctx_t *ctx = (e13_chain_o1_ctx_t *)vctx;
    uint32_t hh_per = P1_N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = (tid == nt - 1) ? P1_N_HH : hh0 + hh_per;
    __m128i *bkt = scr->bkt_32k;
    gf128_t *ps = ctx->partial_s[tid];
    memset(ps, 0, 128 * sizeof(gf128_t));
    gf128_t tmp_s[64] __attribute__((aligned(64)));

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i veh = gf128_bcast_x4(ctx->eq_hi[hh]);
        __m512i vlm = gf128_bcast_x4(ctx->eq_link_M[hh]);
        __m512i vlo = gf128_bcast_x4(ctx->eq_link_O[hh]);
        uint32_t v_base = hh << 11;
        for (int half = 0; half < 2; half++) {
            /* Base term (all 3 polys) */
            memset(bkt, 0, 8 * LUT_STRIDE * 16);
            for (int m = 0; m < N_POLYS; m++) {
                const uint64_t *pm64 = (const uint64_t *)ctx->polys[m] + (size_t)v_base * 2u + (size_t)half;
                const __m128i  *wm   = (const __m128i *)(ctx->W_base + (size_t)m * 2048u);
                for (uint32_t u = 0; u < 2048; u++) {
                    uint64_t w = pm64[(size_t)u * 2u]; __m128i ek = wm[u];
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

            /* Chain link M term (poly 0, st 0 => u=0..511) */
            if (!gf128_eq(ctx->eq_link_M[hh], gf128_zero())) {
                memset(bkt, 0, 8 * LUT_STRIDE * 16);
                const uint64_t *pm64 = (const uint64_t *)ctx->polys[0] + (size_t)v_base * 2u + (size_t)half;
                const __m128i  *wm   = (const __m128i *)ctx->W_link_MO;
                for (uint32_t u = 0; u < 512; u++) {
                    uint64_t w = pm64[(size_t)u * 2u]; __m128i ek = wm[u];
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
                for (int j = 0; j < 64; j += 4)
                    _mm512_storeu_si512(&dst[j], _mm512_xor_si512(_mm512_loadu_si512(&dst[j]), gf128_mul_x4(vlm, _mm512_load_si512(&tmp_s[j]))));
            }
            /* Chain link O term (poly 2, st 3 => u=1536..2047) */
            if (!gf128_eq(ctx->eq_link_O[hh], gf128_zero())) {
                memset(bkt, 0, 8 * LUT_STRIDE * 16);
                const uint64_t *pm64 = (const uint64_t *)ctx->polys[2] + (size_t)(v_base + 1536u) * 2u + (size_t)half;
                const __m128i  *wm   = (const __m128i *)ctx->W_link_MO;
                for (uint32_t u = 0; u < 512; u++) {
                    uint64_t w = pm64[(size_t)u * 2u]; __m128i ek = wm[u];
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
                for (int j = 0; j < 64; j += 4)
                    _mm512_storeu_si512(&dst[j], _mm512_xor_si512(_mm512_loadu_si512(&dst[j]), gf128_mul_x4(vlo, _mm512_load_si512(&tmp_s[j]))));
            }
        }
    }
}

typedef struct {
    const uint8_t       *polys[N_POLYS];
    const gf128_t       *Wp_l, *Wp_h;
    const gf128_t       *Wl_l, *Wl_h; /* [512] */
    const p1_fe_t       *eq_hi, *eq_link_M, *eq_link_O;
    const p1_frob_lut_t *fb;
    gf128_t             *T_lo[N_POLYS], *E_lo[N_POLYS], *E_hi[N_POLYS];
    p1_fe_t              p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} e13_chain_o2_ctx_t;

static void e13_chain_o2_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e13_chain_o2_ctx_t *ctx = (e13_chain_o2_ctx_t *)vctx;
    uint32_t hh_per = P1_N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = (tid == nt - 1) ? P1_N_HH : hh0 + hh_per;
    __m512i a0_lo=_mm512_setzero_si512(), a0_hi=_mm512_setzero_si512(), b0_lo=_mm512_setzero_si512(), b0_hi=_mm512_setzero_si512();
    __m512i a1_lo=_mm512_setzero_si512(), a1_hi=_mm512_setzero_si512(), b1_lo=_mm512_setzero_si512(), b1_hi=_mm512_setzero_si512();
    __m512i a2_lo=_mm512_setzero_si512(), a2_hi=_mm512_setzero_si512(), b2_lo=_mm512_setzero_si512(), b2_hi=_mm512_setzero_si512();

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i ehl  = gf128_bcast_x4(ctx->eq_hi[hh].lo),     ehh  = gf128_bcast_x4(ctx->eq_hi[hh].hi);
        __m512i elml = gf128_bcast_x4(ctx->eq_link_M[hh].lo), elmh = gf128_bcast_x4(ctx->eq_link_M[hh].hi);
        __m512i elol = gf128_bcast_x4(ctx->eq_link_O[hh].lo), eloh = gf128_bcast_x4(ctx->eq_link_O[hh].hi);
        uint32_t v_base = hh << 11;
        for (int m = 0; m < N_POLYS; m++) {
            const __m512i *pm512 = (const __m512i *)ctx->polys[m];
            gf128_t *tl = ctx->T_lo[m], *el = ctx->E_lo[m], *eh = ctx->E_hi[m];
            const gf128_t *wpl = ctx->Wp_l + (size_t)m * 2048u, *wph = ctx->Wp_h + (size_t)m * 2048u;
            for (uint32_t u = 0; u < 2048; u += 16) {
                uint32_t blk = v_base + u;
                __m512i pin[4] = {
                    _mm512_load_si512(&pm512[(blk >> 2) + 0]), _mm512_load_si512(&pm512[(blk >> 2) + 1]),
                    _mm512_load_si512(&pm512[(blk >> 2) + 2]), _mm512_load_si512(&pm512[(blk >> 2) + 3])
                };
                __m512i t_out[4];
                apply_vpshufb_16x_zmm4(pin, g_beta_vpshufb_lo, g_beta_vpshufb_hi, t_out);
                for (int k = 0; k < 4; k++) _mm512_store_si512(&tl[blk + 4*k], t_out[k]);

                __m512i wal[4], wah[4], eol[4], eoh[4];
                for (int k = 0; k < 4; k++) {
                    gf256_mul_soa_x4(ehl, ehh, _mm512_load_si512(&wpl[u + 4*k]), _mm512_load_si512(&wph[u + 4*k]), &wal[k], &wah[k]);
                    if (m == 0 && u < 512u) {
                        __m512i xl, xh;
                        gf256_mul_soa_x4(elml, elmh, _mm512_load_si512(&ctx->Wl_l[u + 4*k]), _mm512_load_si512(&ctx->Wl_h[u + 4*k]), &xl, &xh);
                        wal[k] = _mm512_xor_si512(wal[k], xl); wah[k] = _mm512_xor_si512(wah[k], xh);
                    } else if (m == 2 && u >= 1536u) {
                        __m512i xl, xh;
                        gf256_mul_soa_x4(elol, eloh, _mm512_load_si512(&ctx->Wl_l[(u - 1536u) + 4*k]), _mm512_load_si512(&ctx->Wl_h[(u - 1536u) + 4*k]), &xl, &xh);
                        wal[k] = _mm512_xor_si512(wal[k], xl); wah[k] = _mm512_xor_si512(wah[k], xh);
                    }
                }
                p1_apply_frob256_16x_soa(wal, wah, ctx->fb, eol, eoh);
                for (int k = 0; k < 4; k++) { _mm512_store_si512(&el[blk + 4*k], eol[k]); _mm512_store_si512(&eh[blk + 4*k], eoh[k]); }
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

/* ==================== COMPLETE 16K PROVER (MONOLITHIC 1x16 vs ULTRAFOLD-BAILEY 2x8, IND OR CHAINS) ==================== */
typedef struct {
    double s1, s2_top, s2_exch, s2_bot, s2, s3a, s4, s5, total;
} e13_prof_t;

static void e13_prove(
    ccd_pool_t *pool, p1_mem_t *m, e13_bailey_t *bailey,
    int use_bailey, int is_chain, int n_queries, int pow_bits,
    p1_mut_fn mut_fn, void *mut_ctx,
    p1_proof_t *pf, e13_prof_t *pr
) {
    double t0 = now_sec();
    int nt = pool->n_threads;
    memset(pf, 0, sizeof(*pf));
    if (pr) memset(pr, 0, sizeof(*pr));
    pf->n_queries = n_queries; pf->pow_bits = pow_bits;

    /* Stage 1: Witness generation (CCD0: h_hi=0..63, CCD1: h_hi=64..127 -> 100% L3-local per CCD!) */
    p1_wit_ctx_t wctx = { m->inputs, m->X_bytes, m->Y_bytes, { m->polys[0], m->polys[1], m->polys[2] } };
    pool_run(pool, p1_stage1_worker, &wctx);
    if (mut_fn) mut_fn(m, mut_ctx);
    double t1 = now_sec();

    /* Stage 2: Monolithic 1x16 OR Cooperative UltraFold-Bailey 2x8 */
    double ts2_top = t1, ts2_ex = t1;
    if (!use_bailey) {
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
    } else {
        e13_bsplit_ctx_t bs = { { m->polys[0], m->polys[1], m->polys[2] }, bailey };
        pool_run(pool, e13_bailey_split_worker, &bs);
        pool_run(pool, e13_bailey_top_worker, bailey);
        ts2_top = now_sec();
        pool_run(pool, e13_bailey_exch_worker, bailey);
        ts2_ex = now_sec();
        e13_bbot_ctx_t bc = { bailey, m->tree0 };
        pool_run(pool, e13_bailey_bot_worker, &bc);
        for (uint32_t lv = (uint32_t)(P1_N_COSETS >> 1); lv >= 1; lv >>= 1)
            for (uint32_t i = 0; i < lv; i++)
                p1_parent_scalar(m->tree0[2*(lv+i)], m->tree0[2*(lv+i)+1], m->tree0[lv+i]);
    }
    memcpy(pf->commit_root, m->tree0[1], 32);
    double t2 = now_sec();

    /* Stage 3A: 20-Round B3 Cubic Zerocheck (identical to grostl_p1_engine.c so p1_verify accepts!) */
    qrom_fs_t fs;
    qrom_fs_init(&fs, is_chain ? "MITHRIL-UF16K-CHAIN-V1" : "P1-GROSTL-ENGINE-V1");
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
        p1_zc_r2_gf8_ctx_t r2 = { m->inputs, m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, ec2, gam_A, gam_B, {{{0}}} };
        p1_build_eq_lsb(z_zc, 2, r2.eq_fold);
        pool_run(pool, p1_zc_r2_gf8_worker, &r2);
        p1_fe_t q0=p1_zero(), q2=p1_zero(), q3=p1_zero();
        for (int t=0;t<nt;t++) { q0=p1_add(q0,r2.p_q0[t]); q2=p1_add(q2,r2.p_q2[t]); q3=p1_add(q3,r2.p_q3[t]); }
        pf->zc_q0[2]=q0; pf->zc_q2[2]=q2; pf->zc_q3[2]=q3;
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[2]=p1_fs_squeeze(&fs,102);
    }
    p1_zc_stream_ctx_t *sc_zc = (p1_zc_stream_ctx_t *)p1_alloc64(sizeof(p1_zc_stream_ctx_t));
    for (int rk = 3; rk <= 5; rk++) {
        int K = 1 << rk;
        p1_fe_t ef[32], er[16]; gf128_t efl[32], efh[32];
        p1_build_eq_lsb(z_zc, rk, ef);
        for (int i=0;i<K;i++) { efl[i]=ef[i].lo; efh[i]=ef[i].hi; }
        if (rk < 5) p1_build_eq_lsb(r_zc + rk + 1, 5 - rk, er); else er[0] = p1_one();
        sc_zc->inputs=m->inputs; sc_zc->X_bytes=m->X_bytes; sc_zc->Y_bytes=m->Y_bytes;
        sc_zc->eq_h_lo=m->eq_h_lo[0]; sc_zc->eq_h_hi=m->eq_h_hi[0]; sc_zc->eq_rem=er; sc_zc->gam_A=gam_A; sc_zc->gam_B=gam_B; sc_zc->rk=rk;
        sc_zc->X_lo_out=(rk==5)?m->X_al:NULL; sc_zc->X_hi_out=(rk==5)?m->X_ah:NULL;
        sc_zc->Y_lo_out=(rk==5)?m->Y_al:NULL; sc_zc->Y_hi_out=(rk==5)?m->Y_ah:NULL;
        build_vpshufb_eq_lut(efl, K, sc_zc->lut_lo_l, sc_zc->lut_hi_l);
        build_vpshufb_eq_lut(efh, K, sc_zc->lut_lo_h, sc_zc->lut_hi_h);
        pool_run(pool, p1_zc_stream_worker, sc_zc);
        p1_fe_t q0=p1_zero(), q2=p1_zero(), q3=p1_zero();
        for (int t=0;t<nt;t++) { q0=p1_add(q0,sc_zc->p_q0[t]); q2=p1_add(q2,sc_zc->p_q2[t]); q3=p1_add(q3,sc_zc->p_q3[t]); }
        pf->zc_q0[rk]=q0; pf->zc_q2[rk]=q2; pf->zc_q3[rk]=q3;
        p1_fe_t msg[3]={q0,q2,q3}; qrom_fs_absorb(&fs,msg,sizeof(msg)); z_zc[rk]=p1_fs_squeeze(&fs,100u+(uint32_t)rk);
    }
    free(sc_zc);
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
    for (int r=0;r<N_ROUNDS;r++) {
        p1_fe_t x0={Xcl[2*r],Xch[2*r]}, x1={Xcl[2*r+1],Xch[2*r+1]};
        p1_fe_t y0={Ycl[2*r],Ych[2*r]}, y1={Ycl[2*r+1],Ych[2*r+1]};
        pf->X_claim[r] = p1_add(x0, p1_mul(z_zc[LOG_ZC-1], p1_add(x0, x1)));
        pf->Y_claim[r] = p1_add(y0, p1_mul(z_zc[LOG_ZC-1], p1_add(y0, y1)));
    }
    qrom_fs_absorb(&fs, pf->X_claim, sizeof(pf->X_claim));
    qrom_fs_absorb(&fs, pf->Y_claim, sizeof(pf->Y_claim));
    double t3 = now_sec();

    /* Stage 4: Ring-Switch (Rank-1!) + 16T-Parallel Frobenius LUT + WSC */
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix[64], eq_hi[P1_N_HH];
    p1_compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    p1_build_eq_lsb(z_zc, LOG_CELLS, eq_c);
    p1_compute_grostl_wmix(eq_c, W_mix);
    p1_build_eq_lsb(z_zc + LOG_CELLS + 7, P1_LOG_HH, eq_hi);

    gf128_t *W_sx = (gf128_t *)p1_alloc64((size_t)(N_POLYS * 2048u) * sizeof(gf128_t));
    for (int pm = 0; pm < N_POLYS; pm++) {
        for (int s = 0; s < 4; s++) {
            p1_fe_t ast = a_st[4*pm+s], dst = d_st[4*pm+s];
            for (int c = 0; c < 64; c++) {
                p1_fe_t ac = p1_mul(ast, eq_c[c]), dc = p1_mul(dst, W_mix[c]);
                for (int b = 0; b < 8; b++) {
                    p1_fe_t wv = p1_add(p1_mul_base(ac, IOTA16_BASIS[b]), p1_mul_base(dc, g_omega_tilde[b]));
                    int idx = (pm << 11) | (s << 9) | (c << 3) | b;
                    m->Wp_l[idx] = wv.lo; m->Wp_h[idx] = wv.hi; W_sx[idx] = gf128_add(wv.lo, wv.hi);
                }
            }
        }
    }

    p1_fe_t eq_link_M[P1_N_HH], eq_link_O[P1_N_HH];
    gf128_t Wl_l[512] __attribute__((aligned(64))), Wl_h[512] __attribute__((aligned(64))), Wl_x[512] __attribute__((aligned(64)));
    if (is_chain) {
        p1_fe_t kappa_l = p1_fs_squeeze(&fs, 205);
        p1_fe_t tau_l   = p1_fs_squeeze(&fs, 206);
        p1_fe_t eq_grp[8]; p1_build_eq_lsb(z_zc + LOG_CELLS + 7, 3, eq_grp);
        p1_fe_t tp[15], cur = p1_one();
        for (int s = 0; s < 15; s++) { tp[s] = cur; cur = p1_mul(cur, tau_l); }
        for (int s = 0; s < 16; s++) {
            for (int g = 0; g < 8; g++) {
                int hh = (s << 3) | g;
                p1_fe_t kg = p1_mul(kappa_l, eq_grp[g]);
                eq_link_M[hh] = (s >= 1)  ? p1_mul(kg, tp[s - 1]) : p1_zero();
                eq_link_O[hh] = (s <= 14) ? p1_mul(kg, tp[s])     : p1_zero();
            }
        }
        for (int c = 0; c < 64; c++)
            for (int b = 0; b < 8; b++) {
                p1_fe_t wv = p1_mul_base(eq_c[c], IOTA16_BASIS[b]);
                int idx = (c << 3) | b;
                Wl_l[idx] = wv.lo; Wl_h[idx] = wv.hi; Wl_x[idx] = gf128_add(wv.lo, wv.hi);
            }
    }

    gf128_t eh_l[P1_N_HH], eh_h[P1_N_HH], eh_x[P1_N_HH];
    gf128_t lm_l[P1_N_HH], lm_h[P1_N_HH], lm_x[P1_N_HH], lo_l[P1_N_HH], lo_h[P1_N_HH], lo_x[P1_N_HH];
    for (uint32_t i = 0; i < P1_N_HH; i++) {
        eh_l[i] = eq_hi[i].lo; eh_h[i] = eq_hi[i].hi; eh_x[i] = gf128_add(eh_l[i], eh_h[i]);
        if (is_chain) {
            lm_l[i] = eq_link_M[i].lo; lm_h[i] = eq_link_M[i].hi; lm_x[i] = gf128_add(lm_l[i], lm_h[i]);
            lo_l[i] = eq_link_O[i].lo; lo_h[i] = eq_link_O[i].hi; lo_x[i] = gf128_add(lo_l[i], lo_h[i]);
        }
    }
    gf128_t sp0[128], sp1[128], spx[128];
    memset(sp0, 0, sizeof(sp0)); memset(sp1, 0, sizeof(sp1)); memset(spx, 0, sizeof(spx));
    if (!is_chain) {
        p1_o1_ctx_t o1; for (int p=0;p<N_POLYS;p++) o1.polys[p]=m->polys[p];
        o1.W_state=m->Wp_l; o1.eq_hi=eh_l; pool_run(pool,p1_o1_worker,&o1); for(int t=0;t<nt;t++) for(int u=0;u<128;u++) sp0[u]=gf128_add(sp0[u],o1.partial_s[t][u]);
        o1.W_state=m->Wp_h; o1.eq_hi=eh_h; pool_run(pool,p1_o1_worker,&o1); for(int t=0;t<nt;t++) for(int u=0;u<128;u++) sp1[u]=gf128_add(sp1[u],o1.partial_s[t][u]);
        o1.W_state=W_sx;    o1.eq_hi=eh_x; pool_run(pool,p1_o1_worker,&o1); for(int t=0;t<nt;t++) for(int u=0;u<128;u++) spx[u]=gf128_add(spx[u],o1.partial_s[t][u]);
    } else {
        e13_chain_o1_ctx_t o1; for (int p=0;p<N_POLYS;p++) o1.polys[p]=m->polys[p];
        o1.W_base=m->Wp_l; o1.W_link_MO=Wl_l; o1.eq_hi=eh_l; o1.eq_link_M=lm_l; o1.eq_link_O=lo_l; pool_run(pool,e13_chain_o1_worker,&o1);
        for(int t=0;t<nt;t++) for(int u=0;u<128;u++) sp0[u]=gf128_add(sp0[u],o1.partial_s[t][u]);
        o1.W_base=m->Wp_h; o1.W_link_MO=Wl_h; o1.eq_hi=eh_h; o1.eq_link_M=lm_h; o1.eq_link_O=lo_h; pool_run(pool,e13_chain_o1_worker,&o1);
        for(int t=0;t<nt;t++) for(int u=0;u<128;u++) sp1[u]=gf128_add(sp1[u],o1.partial_s[t][u]);
        o1.W_base=W_sx;    o1.W_link_MO=Wl_x; o1.eq_hi=eh_x; o1.eq_link_M=lm_x; o1.eq_link_O=lo_x; pool_run(pool,e13_chain_o1_worker,&o1);
        for(int t=0;t<nt;t++) for(int u=0;u<128;u++) spx[u]=gf128_add(spx[u],o1.partial_s[t][u]);
    }
    free(W_sx);
    for (int u = 0; u < 128; u++)
        pf->s_partial[u] = (p1_fe_t){ gf128_add(sp0[u], gf128_mul(sp1[u], g_gf256_tau)), gf128_add(spx[u], sp0[u]) };
    qrom_fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));

    /* 16T-Parallel Frobenius LUT + O2 + WSC */
    p1_fe_t alpha = p1_fs_squeeze(&fs, 210);
    e13_build_frob_lut_par(pool, alpha, m->fb);
    p1_fe_t s0 = p1_zero(), s1 = p1_zero(), s2 = p1_zero();
    if (!is_chain) {
        p1_o2_ctx_t o2 = {
            { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, eq_hi, m->fb,
            { m->Tl_a[0], m->Tl_a[1], m->Tl_a[2] }, { m->El_a[0], m->El_a[1], m->El_a[2] }, { m->Eh_a[0], m->Eh_a[1], m->Eh_a[2] }
        };
        pool_run(pool, p1_o2_worker, &o2);
        for (int t=0;t<nt;t++) { s0=p1_add(s0,o2.p_s0[t]); s1=p1_add(s1,o2.p_s1[t]); s2=p1_add(s2,o2.p_s2[t]); }
    } else {
        e13_chain_o2_ctx_t o2 = {
            { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, Wl_l, Wl_h, eq_hi, eq_link_M, eq_link_O, m->fb,
            { m->Tl_a[0], m->Tl_a[1], m->Tl_a[2] }, { m->El_a[0], m->El_a[1], m->El_a[2] }, { m->Eh_a[0], m->Eh_a[1], m->Eh_a[2] }
        };
        pool_run(pool, e13_chain_o2_worker, &o2);
        for (int t=0;t<nt;t++) { s0=p1_add(s0,o2.p_s0[t]); s1=p1_add(s1,o2.p_s1[t]); s2=p1_add(s2,o2.p_s2[t]); }
    }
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
    for (int p=0;p<N_POLYS;p++) { p1_fe_t t0v={Tcl[p][0],Tch[p][0]}, t1v={Tcl[p][1],Tch[p][1]}; pf->t_claim[p]=p1_add(t0v,p1_mul(z_open[LOG_OUTER-1],p1_add(t0v,t1v))); }
    qrom_fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    double t4 = now_sec();

    /* Stage 5: FRI-4 + Queries (O(1) local Bailey leaf0 opening when use_bailey=1!) */
    p1_fe_t lam_f = p1_fs_squeeze(&fs, 400), lam2_f = p1_sq(lam_f);
    p1_fe_t *eq_col = (p1_fe_t *)p1_alloc64((size_t)N_K * sizeof(p1_fe_t));
    p1_build_eq_lsb(z_open + LOG_INTERLEAVE, LOG_K, eq_col);
    s0=s1=s2=p1_zero();
    for (uint32_t j=0;j<N_K;j+=2) {
        p1_fe_t tv[2], ev[2];
        for (uint32_t s=0;s<2;s++) {
            uint32_t i = j + s;
            p1_fe_t p0v={m->T_row_l[0][i],m->T_row_h[0][i]}, p1v={m->T_row_l[1][i],m->T_row_h[1][i]}, p2v={m->T_row_l[2][i],m->T_row_h[2][i]};
            tv[s]=p1_add(p0v,p1_add(p1_mul(lam_f,p1v),p1_mul(lam2_f,p2v))); ev[s]=eq_col[i];
            m->Tfl_a[i]=tv[s].lo; m->Tfh_a[i]=tv[s].hi; m->Efl_a[i]=ev[s].lo; m->Efh_a[i]=ev[s].hi;
        }
        s0=p1_add(s0,p1_mul(tv[0],ev[0])); s1=p1_add(s1,p1_mul(tv[1],ev[1])); s2=p1_add(s2,p1_mul(p1_add(tv[0],tv[1]),p1_add(ev[0],ev[1])));
    }
    free(eq_col);
    pf->fsc_s0[0]=s0; pf->fsc_s1[0]=s1; pf->fsc_s2[0]=s2;
    p1_f0_ntt_ctx_t fc = { m->Tfl_a, m->Tfh_a, m->F_buf[0] };
    pool_run(pool, p1_f0_ntt_worker, &fc);
    gf128_t *Tfcl=m->Tfl_a,*Tfch=m->Tfh_a,*Tfnl=m->Tfl_b,*Tfnh=m->Tfh_b,*Efcl=m->Efl_a,*Efch=m->Efh_a,*Efnl=m->Efl_b,*Efnh=m->Efh_b;
    uint32_t fcur = N_K; int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        p1_fe_t msg[3]={pf->fsc_s0[i],pf->fsc_s1[i],pf->fsc_s2[i]}; qrom_fs_absorb(&fs,msg,sizeof(msg));
        p1_fe_t zi = p1_fs_squeeze(&fs, 500u + (uint32_t)i);
        uint32_t fnout = N_RS >> (i + 1);
        p1_fri_fold_ctx_t ffc = { m->F_buf[i], m->F_buf[i+1], fnout, i, zi };
        if (fnout >= (uint32_t)(nt*16)) pool_run(pool, p1_fri_fold_worker, &ffc); else p1_fri_fold_worker(0,1,&ffc,NULL);
        if ((i % 2 == 0) && fri_r < FRI_COMMIT_ROUNDS) {
            uint32_t nl = fnout >> 2;
            p1_fri_mc_ctx_t mc = { m->F_buf[i+1], m->fri_trees[fri_r], nl };
            pool_run(pool, p1_fri_mc_worker, &mc);
            for (uint32_t lv=(uint32_t)(nt>>1);lv>=1;lv>>=1)
                for (uint32_t k=0;k<lv;k++) p1_parent_scalar(m->fri_trees[fri_r][2*(lv+k)],m->fri_trees[fri_r][2*(lv+k)+1],m->fri_trees[fri_r][lv+k]);
            memcpy(pf->fri_roots[fri_r], m->fri_trees[fri_r][1], 32);
            qrom_fs_absorb(&fs, pf->fri_roots[fri_r], 32);
            fri_r++;
        }
        if (i + 1 < LOG_K) {
            fcur >>= 1;
            p1_sc_ctx_t fsc = { .n_polys=1, .t_is_base=0, .n_out=fcur, .ch=zi };
            fsc.T_lo_in[0]=Tfcl; fsc.T_hi_in[0]=Tfch; fsc.E_lo_in[0]=Efcl; fsc.E_hi_in[0]=Efch;
            fsc.T_lo_out[0]=Tfnl; fsc.T_hi_out[0]=Tfnh; fsc.E_lo_out[0]=Efnl; fsc.E_hi_out[0]=Efnh;
            s0=s1=s2=p1_zero();
            if (fcur >= (uint32_t)(nt*8)) { pool_run(pool,p1_sc_worker,&fsc); for(int t=0;t<nt;t++){s0=p1_add(s0,fsc.p_s0[t]);s1=p1_add(s1,fsc.p_s1[t]);s2=p1_add(s2,fsc.p_s2[t]);} }
            else { p1_sc_worker(0,1,&fsc,NULL); s0=fsc.p_s0[0]; s1=fsc.p_s1[0]; s2=fsc.p_s2[0]; }
            pf->fsc_s0[i+1]=s0; pf->fsc_s1[i+1]=s1; pf->fsc_s2[i+1]=s2;
            gf128_t *t; t=Tfcl;Tfcl=Tfnl;Tfnl=t; t=Tfch;Tfch=Tfnh;Tfnh=t; t=Efcl;Efcl=Efnl;Efnl=t; t=Efch;Efch=Efnh;Efnh=t;
        }
    }
    memcpy(pf->F_final, m->F_buf[9], (N_RS >> 9) * sizeof(p1_fe_t));
    qrom_fs_absorb(&fs, pf->F_final, (N_RS >> 9) * sizeof(p1_fe_t));
    if (pow_bits > 0) {
        p1_pow_ctx_t pc; memcpy(pc.fs_rate, fs.st, 32); pc.pow_bits = pow_bits;
        atomic_store(&pc.found, 0); pc.winner_nonce = 0;
        pool_run(pool, p1_pow_worker, &pc);
        pf->pow_nonce = pc.winner_nonce;
        qrom_fs_absorb(&fs, &pf->pow_nonce, sizeof(uint64_t));
    } else pf->pow_nonce = 0;

    for (int qi = 0; qi < n_queries; qi++) {
        uint32_t idx0 = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)qi) & (N_LEAVES0 - 1u);
        p1_query_t *qr = &pf->queries[qi];
        qr->leaf_idx0 = idx0;
        uint32_t c0 = idx0;
        for (int d = 0; d < LOG_RS - 1; d++) {
            uint32_t loff = N_LEAVES0 >> d;
            memcpy(qr->path0[d], m->tree0[loff + (c0 ^ 1u)], 32);
            c0 >>= 1;
        }
        uint32_t fi = idx0;
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = fi >> 2;
            for (int k = 0; k < 4; k++) qr->fri_leaf[r][k] = m->F_buf[2*r + 1][4u*grp + (uint32_t)k];
            uint32_t c2 = grp;
            for (int d = 0; d < P1_FRI_DEPTH[r]; d++) {
                uint32_t loff = P1_FRI_N_LEAVES[r] >> d;
                memcpy(qr->fri_path[r][d], m->fri_trees[r][loff + (c2 ^ 1u)], 32);
                c2 >>= 1;
            }
            fi = grp;
        }
    }
    if (!use_bailey) {
        p1_qeval_ctx_t qe; for (int c=0;c<P1_N_CHUNKS;c++){qe.polys_lo[c]=m->polys_lo[c];qe.polys_hi[c]=m->polys_hi[c];} qe.pf=pf;
        pool_run(pool, p1_qeval_worker, &qe);
    } else {
        e13_bqeval_ctx_t bqe = { bailey, pf };
        pool_run(pool, e13_bailey_qeval_worker, &bqe);
    }
    double t5 = now_sec();
    if (pr) {
        pr->s1 = (t1 - t0) * 1e3;
        pr->s2_top  = (ts2_top - t1) * 1e3;
        pr->s2_exch = (ts2_ex  - ts2_top) * 1e3;
        pr->s2_bot  = (t2      - ts2_ex) * 1e3;
        pr->s2 = (t2 - t1) * 1e3; pr->s3a = (t3 - t2) * 1e3;
        pr->s4 = (t4 - t3) * 1e3; pr->s5 = (t5 - t4) * 1e3; pr->total = (t5 - t0) * 1e3;
    }
}

/* ==================== 1-CORE CHAIN VERIFIER (SUPPORTS WORKLOAD B; WORKLOAD A USES UNMODIFIED p1_verify!) ==================== */
static int e13_verify_chain(const p1_proof_t *pf, int *err_code) {
    qrom_fs_t fs; qrom_fs_init(&fs, "MITHRIL-UF16K-CHAIN-V1");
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

    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix[64];
    p1_compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    p1_build_eq_lsb(z_zc, LOG_CELLS, eq_c);
    p1_compute_grostl_wmix(eq_c, W_mix);
    p1_fe_t kappa_l = p1_fs_squeeze(&fs, 205);
    p1_fe_t tau_l   = p1_fs_squeeze(&fs, 206);
    p1_fe_t eq_grp[8]; p1_build_eq_lsb(z_zc + LOG_CELLS + 7, 3, eq_grp);
    p1_fe_t eq_link_M[P1_N_HH], eq_link_O[P1_N_HH], tp[15], cur = p1_one();
    for (int s=0;s<15;s++) { tp[s]=cur; cur=p1_mul(cur,tau_l); }
    for (int s=0;s<16;s++) for (int g=0;g<8;g++) {
        p1_fe_t kg = p1_mul(kappa_l, eq_grp[g]);
        eq_link_M[(s<<3)|g] = (s>=1)  ? p1_mul(kg, tp[s-1]) : p1_zero();
        eq_link_O[(s<<3)|g] = (s<=14) ? p1_mul(kg, tp[s])   : p1_zero();
    }

    p1_fe_t y_exp = p1_zero();
    for (int r=0;r<N_ROUNDS;r++) {
        p1_fe_t rcp = p1_zero();
        for (int col=0;col<8;col++) rcp = p1_add(rcp, p1_mul_base(eq_c[8*col], iota8_gf128((uint8_t)((col<<4)^r))));
        p1_fe_t term = p1_add(pf->X_claim[r], rcp);
        if (r > 0) term = p1_add(term, p1_from_base(iota8_gf128(0xA5)));
        y_exp = p1_add(y_exp, p1_add(p1_mul(eta_pow[r], term), p1_mul(eta_pow[10+r], pf->Y_claim[r])));
    }
    y_exp = p1_add(y_exp, p1_mul(eta_pow[20], p1_from_base(iota8_gf128(0xA5))));
    /* Note: exact chain-link sum M(t+1) + O(t) == 0 contributes ZERO to y_exp! */
    p1_fe_t eq_lo[128], y_got = p1_zero();
    p1_build_eq_lsb(z_zc + LOG_CELLS, 7, eq_lo);
    for (int u=0;u<128;u++) y_got = p1_add(y_got, p1_mul(eq_lo[u], pf->s_partial[u]));
    if (!p1_eq(y_got, y_exp)) { *err_code=3; return 0; }
    qrom_fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));

    p1_fe_t alpha = p1_fs_squeeze(&fs, 210), c_frob[256], cf = p1_one();
    for (int k=0;k<256;k++) { c_frob[k]=cf; cf=p1_mul(cf,alpha); }
    p1_fe_t wsc_claim = p1_zero();
    for (int u=0;u<128;u++) {
        p1_fe_t su=pf->s_partial[u], ph=p1_zero();
        for (int k=0;k<256;k++) { ph=p1_add(ph,p1_mul(c_frob[k],su)); su=p1_sq(su); }
        wsc_claim = p1_add(wsc_claim, p1_mul_base(ph, g_beta[u]));
    }
    p1_fe_t z_open[LOG_OUTER];
    for (int r=0;r<LOG_OUTER;r++) {
        if (!p1_eq(p1_add(pf->wsc_s0[r], pf->wsc_s1[r]), wsc_claim)) { *err_code=4; return 0; }
        p1_fe_t msg[3]={pf->wsc_s0[r],pf->wsc_s1[r],pf->wsc_s2[r]}; qrom_fs_absorb(&fs,msg,sizeof(msg));
        z_open[r] = p1_fs_squeeze(&fs, 300u+(uint32_t)r);
        p1_fe_t z = z_open[r];
        wsc_claim = p1_add(pf->wsc_s0[r], p1_add(p1_mul(z, p1_add(wsc_claim, pf->wsc_s2[r])), p1_mul(p1_sq(z), pf->wsc_s2[r])));
    }

    p1_fe_t eq_b[8], eq_oc[64], eq_s[4], eq_oh[P1_N_HH];
    p1_build_eq_lsb(z_open, 3, eq_b); p1_build_eq_lsb(z_open+3, 6, eq_oc);
    p1_build_eq_lsb(z_open+9, 2, eq_s); p1_build_eq_lsb(z_open+11, P1_LOG_HH, eq_oh);
    p1_fe_t ac[12], dc[12], wm[64], zc_cur[6], zh_cur[P1_LOG_HH], lm_cur[P1_N_HH], lo_cur[P1_N_HH];
    p1_fe_t b1[8], b2[8];
    memcpy(ac,a_st,sizeof(ac)); memcpy(dc,d_st,sizeof(dc)); memcpy(wm,W_mix,sizeof(wm));
    for(int j=0;j<6;j++) zc_cur[j]=z_zc[j];
    for(int j=0;j<P1_LOG_HH;j++) zh_cur[j]=z_zc[LOG_CELLS+7+j];
    memcpy(lm_cur,eq_link_M,sizeof(lm_cur)); memcpy(lo_cur,eq_link_O,sizeof(lo_cur));
    for(int b=0;b<8;b++){ b1[b]=p1_from_base(IOTA16_BASIS[b]); b2[b]=p1_from_base(g_omega_tilde[b]); }
    p1_fe_t E_eval[N_POLYS] = { p1_zero(), p1_zero(), p1_zero() };
    for (int k = 0; k < 256; k++) {
        p1_fe_t eh = p1_one(), c1 = p1_one(), cm = p1_zero(), B1 = p1_zero(), B2 = p1_zero();
        for (int j=0;j<P1_LOG_HH;j++) eh = p1_mul(eh, p1_add(p1_one(), p1_add(zh_cur[j], z_open[11+j])));
        for (int j=0;j<6;j++) c1 = p1_mul(c1, p1_add(p1_one(), p1_add(zc_cur[j], z_open[3+j])));
        for (int c=0;c<64;c++) cm = p1_add(cm, p1_mul(eq_oc[c], wm[c]));
        for (int b=0;b<8;b++) { B1 = p1_add(B1, p1_mul(eq_b[b], b1[b])); B2 = p1_add(B2, p1_mul(eq_b[b], b2[b])); }
        p1_fe_t elm = p1_zero(), elo = p1_zero();
        for (uint32_t hh=0;hh<P1_N_HH;hh++) {
            elm = p1_add(elm, p1_mul(eq_oh[hh], lm_cur[hh]));
            elo = p1_add(elo, p1_mul(eq_oh[hh], lo_cur[hh]));
        }
        p1_fe_t bc1 = p1_mul(B1, c1), bm = p1_mul(B2, cm);
        p1_fe_t ceh = p1_mul(c_frob[k], eh);
        for (int m=0;m<N_POLYS;m++) {
            p1_fe_t sa=p1_zero(), sd=p1_zero();
            for (int st=0;st<4;st++) { sa=p1_add(sa,p1_mul(eq_s[st],ac[4*m+st])); sd=p1_add(sd,p1_mul(eq_s[st],dc[4*m+st])); }
            p1_fe_t term = p1_mul(ceh, p1_add(p1_mul(sa, bc1), p1_mul(sd, bm)));
            if (m == 0) term = p1_add(term, p1_mul(c_frob[k], p1_mul(elm, p1_mul(eq_s[0], bc1))));
            if (m == 2) term = p1_add(term, p1_mul(c_frob[k], p1_mul(elo, p1_mul(eq_s[3], bc1))));
            E_eval[m] = p1_add(E_eval[m], term);
        }
        for(int s=0;s<12;s++){ac[s]=p1_sq(ac[s]);dc[s]=p1_sq(dc[s]);}
        for(int c=0;c<64;c++) wm[c]=p1_sq(wm[c]);
        for(int b=0;b<8;b++){b1[b]=p1_sq(b1[b]);b2[b]=p1_sq(b2[b]);}
        for(int j=0;j<6;j++) zc_cur[j]=p1_sq(zc_cur[j]);
        for(int j=0;j<P1_LOG_HH;j++) zh_cur[j]=p1_sq(zh_cur[j]);
        for(uint32_t hh=0;hh<P1_N_HH;hh++){lm_cur[hh]=p1_sq(lm_cur[hh]);lo_cur[hh]=p1_sq(lo_cur[hh]);}
    }
    p1_fe_t wsc_rhs = p1_zero();
    for (int m=0;m<N_POLYS;m++) wsc_rhs = p1_add(wsc_rhs, p1_mul(pf->t_claim[m], E_eval[m]));
    if (!p1_eq(wsc_claim, wsc_rhs)) { *err_code=5; return 0; }
    qrom_fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));

    /* Stage 5: FRI-4 + Queries (identical to p1_verify) */
    p1_fe_t lam_f = p1_fs_squeeze(&fs, 400), lam2_f = p1_sq(lam_f);
    p1_fe_t fsc_claim = p1_add(pf->t_claim[0], p1_add(p1_mul(lam_f, pf->t_claim[1]), p1_mul(lam2_f, pf->t_claim[2])));
    p1_fe_t z_fri[LOG_K]; int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        if (!p1_eq(p1_add(pf->fsc_s0[i], pf->fsc_s1[i]), fsc_claim)) { *err_code=6; return 0; }
        p1_fe_t msg[3]={pf->fsc_s0[i],pf->fsc_s1[i],pf->fsc_s2[i]}; qrom_fs_absorb(&fs,msg,sizeof(msg));
        z_fri[i] = p1_fs_squeeze(&fs, 500u+(uint32_t)i);
        p1_fe_t z = z_fri[i];
        fsc_claim = p1_add(pf->fsc_s0[i], p1_add(p1_mul(z, p1_add(fsc_claim, pf->fsc_s2[i])), p1_mul(p1_sq(z), pf->fsc_s2[i])));
        if ((i % 2 == 0) && fri_r < FRI_COMMIT_ROUNDS) { qrom_fs_absorb(&fs, pf->fri_roots[fri_r], 32); fri_r++; }
    }
    qrom_fs_absorb(&fs, pf->F_final, (N_RS >> 9) * sizeof(p1_fe_t));
    if (pf->pow_bits > 0) {
        uint8_t blk[64] __attribute__((aligned(64))); memset(blk, 0, 64);
        memcpy(blk, fs.st, 32); memcpy(blk + 32, &pf->pow_nonce, 8); blk[40] = 0x80;
        uint8_t dig[32]; qrom_hash_64_to_dig(blk, dig);
        uint64_t h0; memcpy(&h0, dig, 8);
        uint64_t mask = (pf->pow_bits >= 64) ? ~0ULL : ((1ULL << pf->pow_bits) - 1ULL);
        if ((h0 & mask) != 0) { *err_code = 7; return 0; }
        qrom_fs_absorb(&fs, &pf->pow_nonce, sizeof(uint64_t));
    }
    p1_fe_t eq_row[1u << LOG_INTERLEAVE]; p1_build_eq_lsb(z_open, LOG_INTERLEAVE, eq_row);
    p1_fe_t lw[3] = { p1_one(), lam_f, lam2_f };
    for (int qi = 0; qi < pf->n_queries; qi++) {
        uint32_t idx0 = qrom_fs_squeeze_u32(&fs, 1000u+(uint32_t)qi) & (N_LEAVES0 - 1u);
        const p1_query_t *qr = &pf->queries[qi];
        if (qr->leaf_idx0 != idx0) { *err_code=8; return 0; }
        uint8_t lh0[32]; p1_hash_leaf0_scalar(qr->leaf0, lh0);
        if (!p1_verify_merkle(lh0, idx0, qr->path0, LOG_RS - 1, pf->commit_root)) { *err_code=9; return 0; }
        p1_fe_t f0 = p1_zero(), f1 = p1_zero();
        const int cpm = P1_N_CHUNKS / N_POLYS;
        for (int m=0;m<N_POLYS;m++) {
            p1_fe_t pm0=p1_zero(), pm1=p1_zero();
            for (int sub=0;sub<cpm;sub++) {
                int c = m * cpm + sub;
                for (int r=0;r<8;r++) {
                    uint8_t b0[16], b1[16];
                    for (int k=0;k<8;k++) {
                        b0[2*k]=qr->leaf0[c][0][8*r+k]; b0[2*k+1]=qr->leaf0[c][0][64+8*r+k];
                        b1[2*k]=qr->leaf0[c][1][8*r+k]; b1[2*k+1]=qr->leaf0[c][1][64+8*r+k];
                    }
                    gf128_t e0, e1;
                    _mm_storeu_si128((__m128i *)e0.w, phi_16bytes(b0));
                    _mm_storeu_si128((__m128i *)e1.w, phi_16bytes(b1));
                    pm0 = p1_add(pm0, p1_mul_base(eq_row[sub*8+r], e0));
                    pm1 = p1_add(pm1, p1_mul_base(eq_row[sub*8+r], e1));
                }
            }
            f0 = p1_add(f0, p1_mul(lw[m], pm0)); f1 = p1_add(f1, p1_mul(lw[m], pm1));
        }
        p1_fe_t cur_v = p1_fri_fold_pair(f0, f1, 0, idx0, z_fri[0]);
        uint32_t cur_i = idx0;
        for (int r=0;r<FRI_COMMIT_ROUNDS;r++) {
            uint32_t grp=cur_i>>2, pos=cur_i&3u;
            uint8_t flh[32]; p1_hash_fri_leaf_scalar(qr->fri_leaf[r], flh);
            if (!p1_verify_merkle(flh, grp, qr->fri_path[r], P1_FRI_DEPTH[r], pf->fri_roots[r])) { *err_code=10+r; return 0; }
            if (!p1_eq(qr->fri_leaf[r][pos], cur_v)) { *err_code=20+r; return 0; }
            p1_fe_t m0 = p1_fri_fold_pair(qr->fri_leaf[r][0], qr->fri_leaf[r][1], 2*r+1, 2*grp+0, z_fri[2*r+1]);
            p1_fe_t m1 = p1_fri_fold_pair(qr->fri_leaf[r][2], qr->fri_leaf[r][3], 2*r+1, 2*grp+1, z_fri[2*r+1]);
            cur_v = p1_fri_fold_pair(m0, m1, 2*r+2, grp, z_fri[2*r+2]);
            cur_i = grp;
        }
        if (!p1_eq(cur_v, pf->F_final[cur_i])) { *err_code=30; return 0; }
    }
    *err_code = 0; return 1;
}

/* Exact lossless wire size calculator on the actual 16K proof (inherited FRI + dedup Merkle + recoverable SC + terminal coeffs) */
static size_t e13_exact_lossless_bytes(const p1_proof_t *pf) {
    size_t hdr = 32 + 20*3*32 + 20*32 + 128*32 + LOG_OUTER*2*32 + 3*32 + LOG_K*2*32 + 4*32 + ((N_RS >> 9) / 4) * 32 + 8;
    size_t leaf0_b = (size_t)pf->n_queries * (size_t)P1_N_CHUNKS * 256u;
    size_t fri_l_b = (size_t)pf->n_queries * FRI_COMMIT_ROUNDS * 3u * 32u;
    uint8_t *seen = (uint8_t *)calloc(2u * N_LEAVES0, 1);
    size_t uniq_nodes = 0;
    for (int qi = 0; qi < pf->n_queries; qi++) {
        uint32_t c = pf->queries[qi].leaf_idx0;
        for (int d = 0; d < LOG_RS - 1; d++) { seen[(N_LEAVES0 >> d) + c] = 1; c >>= 1; }
    }
    for (int qi = 0; qi < pf->n_queries; qi++) {
        uint32_t c = pf->queries[qi].leaf_idx0;
        for (int d = 0; d < LOG_RS - 1; d++) {
            uint32_t sib = (N_LEAVES0 >> d) + (c ^ 1u);
            if (!seen[sib]) { seen[sib] = 2; uniq_nodes++; }
            c >>= 1;
        }
    }
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
        uint32_t nl = P1_FRI_N_LEAVES[r];
        memset(seen, 0, 2u * nl);
        for (int qi = 0; qi < pf->n_queries; qi++) {
            uint32_t c = pf->queries[qi].leaf_idx0 >> (2 * r + 2);
            for (int d = 0; d < P1_FRI_DEPTH[r]; d++) { seen[(nl >> d) + c] = 1; c >>= 1; }
        }
        for (int qi = 0; qi < pf->n_queries; qi++) {
            uint32_t c = pf->queries[qi].leaf_idx0 >> (2 * r + 2);
            for (int d = 0; d < P1_FRI_DEPTH[r]; d++) {
                uint32_t sib = (nl >> d) + (c ^ 1u);
                if (!seen[sib]) { seen[sib] = 2; uniq_nodes++; }
                c >>= 1;
            }
        }
    }
    free(seen);
    return hdr + leaf0_b + fri_l_b + uniq_nodes * 32u;
}

/* Generate 1,024 x 16-step connected Grøstl-P512 hash chains into inputs[] in Step-Major Common-Mask layout */
static void e13_fill_connected_chains(uint8_t *inputs) {
    for (uint32_t k = 0; k < 1024u; k++)
        for (int b = 0; b < 64; b++)
            inputs[(size_t)k * 64u + b] = (uint8_t)((k * 131u + (uint32_t)b * 17u + 0xA3u) & 0xFFu);
    for (uint32_t step = 0; step < 15u; step++) {
        for (uint32_t k = 0; k < 1024u; k += 4u) {
            const uint8_t *s0 = inputs + (size_t)((step << 10) | (k + 0u)) * 64u;
            const uint8_t *s1 = inputs + (size_t)((step << 10) | (k + 1u)) * 64u;
            const uint8_t *s2 = inputs + (size_t)((step << 10) | (k + 2u)) * 64u;
            const uint8_t *s3 = inputs + (size_t)((step << 10) | (k + 3u)) * 64u;
            __m512i v0 = _mm512_loadu_si512(s0), v1 = _mm512_loadu_si512(s1);
            __m512i v2 = _mm512_loadu_si512(s2), v3 = _mm512_loadu_si512(s3);
            __m512i o0, o1, o2, o3;
            qg_grostl_p512_mmo_4x(v0, v1, v2, v3, &o0, &o1, &o2, &o3);
            _mm512_storeu_si512(inputs + (size_t)(((step + 1u) << 10) | (k + 0u)) * 64u, o0);
            _mm512_storeu_si512(inputs + (size_t)(((step + 1u) << 10) | (k + 1u)) * 64u, o1);
            _mm512_storeu_si512(inputs + (size_t)(((step + 1u) << 10) | (k + 2u)) * 64u, o2);
            _mm512_storeu_si512(inputs + (size_t)(((step + 1u) << 10) | (k + 3u)) * 64u, o3);
        }
    }
}

static void e13_mut_sbox(p1_mem_t *m, void *ctx) { (void)ctx; m->Y_bytes[3u*64u*X_STRIDE + 17u] ^= 1u; }
static void e13_mut_ff(p1_mem_t *m, void *ctx)   { (void)ctx; m->polys[2][1536u*16u + 5u] ^= 1u; }
static void e13_mut_chain_break(p1_mem_t *m, void *ctx) {
    /* Break link (step=4 -> step=5, chain k=77) cleanly BEFORE Stage 1 runs!
     * Here we mutate inputs[] AND re-run local witness for that 1 hash? Even simpler: flip 1 bit of inputs
     * BEFORE Stage 1 in caller so every single local Grøstl permutation is 100% VALID, ONLY the chain link fails! */
    (void)m; (void)ctx;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init fail\n"); return 1; }

    printf("================================================================================================================\n");
    printf("EXP 13 (PRIORITY 4): APPLICATION-INDEPENDENT ULTRAFOLD-BAILEY 2-CCD GLOBAL 16K STARK\n");
    printf("  Cat1-256F (GF(2^256), 156q, Rate 1/4, N_K=16,384, N_RS=65,536, 16 Cosets, BLAKE3 Merkle, 16 Cores CCD0+CCD1)\n");
    printf("================================================================================================================\n\n");

    set_single_core_affinity(0);
    ccd_pool_t pool16; pool_init_pinned(&pool16, 0, 16);
    p1_mem_t *m = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(m);
    e13_bailey_t *bailey = (e13_bailey_t *)p1_alloc64(sizeof(e13_bailey_t)); e13_bailey_init(bailey);
    p1_proof_t *pf_mono   = (p1_proof_t *)calloc(1, sizeof(p1_proof_t));
    p1_proof_t *pf_bailey = (p1_proof_t *)calloc(1, sizeof(p1_proof_t));

    /* ---- WORKLOAD A: 16,384 INDEPENDENT GRØSTL-P512 PERMUTATIONS ---- */
    for (uint32_t h = 0; h < N_HASHES; h++)
        for (int b = 0; b < 64; b++) m->inputs[(size_t)h * 64u + b] = (uint8_t)((h*131u + b*17u + 0x5Au) & 0xFFu);

    int err = 0;
    e13_prove(&pool16, m, bailey, 0, 0, 156, 0, NULL, NULL, pf_mono, NULL);
    e13_prove(&pool16, m, bailey, 1, 0, 156, 0, NULL, NULL, pf_bailey, NULL);
    int root_eq = (memcmp(pf_mono->commit_root, pf_bailey->commit_root, 32) == 0);
    int fri0_eq = (memcmp(pf_mono->fri_roots[0], pf_bailey->fri_roots[0], 32) == 0);
    int leaf_eq = (memcmp(pf_mono->queries[0].leaf0, pf_bailey->queries[0].leaf0, sizeof(pf_mono->queries[0].leaf0)) == 0);
    int ok_mono = p1_verify(pf_mono, &err);
    int ok_bail = p1_verify(pf_bailey, &err);
    printf("[BIT-EXACT EQUIVALENCE CHECK (Monolithic 1x16 vs UltraFold-Bailey 2x8)]\n");
    printf("  tree0[1] Root Match: %s | FRI0 Root Match: %s | Query0 leaf0 Match: %s\n",
           root_eq ? "BIT-EXACT PASS" : "FAIL", fri0_eq ? "BIT-EXACT PASS" : "FAIL", leaf_eq ? "BIT-EXACT PASS" : "FAIL");
    printf("  Unmodified 1-Core p1_verify: Monolithic=%s | UltraFold-Bailey=%s\n",
           ok_mono ? "PASS (err=0)" : "FAIL", ok_bail ? "PASS (err=0)" : "FAIL");
    if (!root_eq || !fri0_eq || !leaf_eq || !ok_mono || !ok_bail) { fprintf(stderr, "FATAL equivalence/verify err=%d\n", err); return 1; }

    /* 5/5 Adversarial Tamper Rejections on UltraFold-Bailey 2x8 */
    int rej = 0;
    e13_prove(&pool16, m, bailey, 1, 0, 156, 0, e13_mut_sbox, NULL, pf_bailey, NULL); if (!p1_verify(pf_bailey, &err)) rej++;
    e13_prove(&pool16, m, bailey, 1, 0, 156, 0, e13_mut_ff,   NULL, pf_bailey, NULL); if (!p1_verify(pf_bailey, &err)) rej++;
    e13_prove(&pool16, m, bailey, 1, 0, 156, 0, NULL,         NULL, pf_bailey, NULL);
    pf_bailey->X_claim[3].lo.w[0] ^= 1u;      if (!p1_verify(pf_bailey, &err)) rej++; pf_bailey->X_claim[3].lo.w[0] ^= 1u;
    pf_bailey->s_partial[11].lo.w[0] ^= 1u;   if (!p1_verify(pf_bailey, &err)) rej++; pf_bailey->s_partial[11].lo.w[0] ^= 1u;
    pf_bailey->queries[0].leaf0[0][0][7] ^= 1u; if (!p1_verify(pf_bailey, &err)) rej++; pf_bailey->queries[0].leaf0[0][0][7] ^= 1u;
    printf("  UltraFold-Bailey Adversarial Tamper Rejects: %d/5\n\n", rej);
    if (rej != 5) return 1;

    /* Timed Benchmarks: Workload A (Monolithic vs UltraFold-Bailey, pow=0 and pow=20) */
    const int NR = 9;
    int cfgs[4][2] = { {0, 0}, {1, 0}, {0, 20}, {1, 20} };
    const char *cnames[4] = {
        "Workload A (16K Indep) | Monolithic 1x16       | pow= 0",
        "Workload A (16K Indep) | UltraFold-Bailey 2x8  | pow= 0",
        "Workload A (16K Indep) | Monolithic 1x16       | pow=20",
        "Workload A (16K Indep) | UltraFold-Bailey 2x8  | pow=20"
    };
    for (int ci = 0; ci < 4; ci++) {
        int ub = cfgs[ci][0], pw = cfgs[ci][1];
        double tot[9], s1[9], s2[9], s2t[9], s2x[9], s2b[9], s3[9], s4[9], s5[9], vm[9];
        for (int it = 0; it < NR; it++) {
            m->inputs[0] = (uint8_t)(it ^ 0x5A);
            e13_prof_t pr;
            e13_prove(&pool16, m, bailey, ub, 0, 156, pw, NULL, NULL, pf_bailey, &pr);
            tot[it]=pr.total; s1[it]=pr.s1; s2[it]=pr.s2; s2t[it]=pr.s2_top; s2x[it]=pr.s2_exch; s2b[it]=pr.s2_bot;
            s3[it]=pr.s3a; s4[it]=pr.s4; s5[it]=pr.s5;
            double tv0 = now_sec(); int ok = p1_verify(pf_bailey, &err); vm[it] = (now_sec() - tv0) * 1e3;
            if (!ok) { fprintf(stderr, "FAIL verify ci=%d err=%d\n", ci, err); return 1; }
        }
        qsort(tot,NR,8,cmp_dbl); qsort(s1,NR,8,cmp_dbl); qsort(s2,NR,8,cmp_dbl);
        qsort(s2t,NR,8,cmp_dbl); qsort(s2x,NR,8,cmp_dbl); qsort(s2b,NR,8,cmp_dbl);
        qsort(s3,NR,8,cmp_dbl); qsort(s4,NR,8,cmp_dbl); qsort(s5,NR,8,cmp_dbl); qsort(vm,NR,8,cmp_dbl);
        size_t leg = p1_proof_wire_bytes(pf_bailey), lsl = e13_exact_lossless_bytes(pf_bailey);
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        printf("----------------------------------------------------------------------------------------------------------------\n");
        printf("[%s]\n", cnames[ci]);
        printf("  Total p50=%.2f ms (p95=%.2f ms) | Useful Proven Perms/s = %.1fK/s | 1-Core Verify=%.3f ms | RSS=%.1f MB\n",
               tot[4], tot[8], (double)N_HASHES / (tot[4] * 1e-3) / 1e3, vm[4], ru.ru_maxrss / 1024.0);
        printf("  Stages: S1=%.2f | S2=%.2f [top=%.2f exch=%.2f bot=%.2f] | S3A=%.2f | S4=%.2f | S5=%.2f ms\n",
               s1[4], s2[4], ub ? s2t[4] : 0.0, ub ? s2x[4] : 0.0, ub ? s2b[4] : 0.0, s3[4], s4[4], s5[4]);
        printf("  Proof Size: Legacy = %zu B (%.2f KiB) | Exact Lossless = %zu B (%.2f KiB)\n",
               leg, leg / 1024.0, lsl, lsl / 1024.0);
    }

    /* ---- WORKLOAD B: 1,024 x 16-STEP CONNECTED HASH CHAINS (15,360 VERIFIED LINKS, 0 B WIRING OVERHEAD!) ---- */
    e13_fill_connected_chains(m->inputs);
    e13_prove(&pool16, m, bailey, 1, 1, 156, 0, NULL, NULL, pf_bailey, NULL);
    int ok_ch = e13_verify_chain(pf_bailey, &err);
    if (!ok_ch) { fprintf(stderr, "FATAL: Connected chains honest verify FAIL err=%d\n", err); return 1; }

    /* 6/6 Adversarial Tamper Rejections on Connected Chains (including #6: locally valid broken link!) */
    int crej = 0;
    e13_prove(&pool16, m, bailey, 1, 1, 156, 0, e13_mut_sbox, NULL, pf_bailey, NULL); if (!e13_verify_chain(pf_bailey, &err)) crej++;
    e13_prove(&pool16, m, bailey, 1, 1, 156, 0, e13_mut_ff,   NULL, pf_bailey, NULL); if (!e13_verify_chain(pf_bailey, &err)) crej++;
    e13_prove(&pool16, m, bailey, 1, 1, 156, 0, NULL,         NULL, pf_bailey, NULL);
    pf_bailey->X_claim[3].lo.w[0] ^= 1u;      if (!e13_verify_chain(pf_bailey, &err)) crej++; pf_bailey->X_claim[3].lo.w[0] ^= 1u;
    pf_bailey->s_partial[11].lo.w[0] ^= 1u;   if (!e13_verify_chain(pf_bailey, &err)) crej++; pf_bailey->s_partial[11].lo.w[0] ^= 1u;
    pf_bailey->queries[0].leaf0[0][0][7] ^= 1u; if (!e13_verify_chain(pf_bailey, &err)) crej++; pf_bailey->queries[0].leaf0[0][0][7] ^= 1u;
    /* #6: Break 1 bit of M(step=5, chain=77) BEFORE Stage 1 -> ALL 16,384 Grøstl perms are locally VALID, ONLY link breaks! */
    size_t brk_off = (size_t)((5u << 10) | 77u) * 64u + 13u;
    m->inputs[brk_off] ^= 1u;
    e13_prove(&pool16, m, bailey, 1, 1, 156, 0, NULL, NULL, pf_bailey, NULL);
    if (!e13_verify_chain(pf_bailey, &err)) crej++;
    m->inputs[brk_off] ^= 1u; /* restore honest chain */
    if (crej != 6) { fprintf(stderr, "FATAL: Chain tamper rejects %d/6\n", crej); return 1; }

    for (int pi = 0; pi < 2; pi++) {
        int pw = (pi == 0) ? 0 : 20;
        double tot[9], s1[9], s2[9], s2t[9], s2x[9], s2b[9], s3[9], s4[9], s5[9], vm[9];
        for (int it = 0; it < NR; it++) {
            e13_prof_t pr;
            e13_prove(&pool16, m, bailey, 1, 1, 156, pw, NULL, NULL, pf_bailey, &pr);
            tot[it]=pr.total; s1[it]=pr.s1; s2[it]=pr.s2; s2t[it]=pr.s2_top; s2x[it]=pr.s2_exch; s2b[it]=pr.s2_bot;
            s3[it]=pr.s3a; s4[it]=pr.s4; s5[it]=pr.s5;
            double tv0 = now_sec(); int ok = e13_verify_chain(pf_bailey, &err); vm[it] = (now_sec() - tv0) * 1e3;
            if (!ok) { fprintf(stderr, "FAIL chain verify pw=%d err=%d\n", pw, err); return 1; }
        }
        qsort(tot,NR,8,cmp_dbl); qsort(s1,NR,8,cmp_dbl); qsort(s2,NR,8,cmp_dbl);
        qsort(s2t,NR,8,cmp_dbl); qsort(s2x,NR,8,cmp_dbl); qsort(s2b,NR,8,cmp_dbl);
        qsort(s3,NR,8,cmp_dbl); qsort(s4,NR,8,cmp_dbl); qsort(s5,NR,8,cmp_dbl); qsort(vm,NR,8,cmp_dbl);
        size_t leg = p1_proof_wire_bytes(pf_bailey), lsl = e13_exact_lossless_bytes(pf_bailey);
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        printf("----------------------------------------------------------------------------------------------------------------\n");
        printf("[Workload B (1,024x16 Connected Chains, 15,360 Links) | UltraFold-Bailey 2x8 | pow=%2d]\n", pw);
        printf("  Honest Verify: PASS (err=0) | Adversarial Tamper Rejects: 6/6 (incl. locally-valid broken link!)\n");
        printf("  Total p50=%.2f ms (p95=%.2f ms) | Useful Proven Perms/s = %.1fK/s | 1-Core Verify=%.3f ms | RSS=%.1f MB\n",
               tot[4], tot[8], (double)N_HASHES / (tot[4] * 1e-3) / 1e3, vm[4], ru.ru_maxrss / 1024.0);
        printf("  Stages: S1=%.2f | S2=%.2f [top=%.2f exch=%.2f bot=%.2f] | S3A=%.2f | S4=%.2f | S5=%.2f ms\n",
               s1[4], s2[4], s2t[4], s2x[4], s2b[4], s3[4], s4[4], s5[4]);
        printf("  Proof Size: Legacy = %zu B (%.2f KiB, +0 B wiring!) | Exact Lossless = %zu B (%.2f KiB) | Rank = 1\n",
               leg, leg / 1024.0, lsl, lsl / 1024.0);
    }
    fflush(stdout); _Exit(0);
    return 0;
}
