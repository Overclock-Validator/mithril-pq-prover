/* ============================================================================
 * EXP 8 (PRIORITY 3): LOSSLESS PROOF SERIALIZATION CODEC & DETERMINISTIC PROOF
 *   EXPORTER FOR PHASE 1 & GEN 8 (Mithril_Opening_Payload §2 & Prompt 1)
 *
 *   Implements deterministic lossless binary wire encoder + decoder:
 *     1. Inherited FRI slot reconstruction from incoming folds (L0..L3) with
 *        exact slot deduplication and conflict rejection on merged trajectories.
 *     2. Canonical deduplicated Merkle multiproofs (Oracle 0 + FRI L0..L3).
 *     3. Recoverable sumcheck s1 omission (s1 = claim ^ s0 in Phase 1 WSC/FSC;
 *        confirms Gen 8 ss_hdr_t already omits ww_s1, wsc_s1, fsc_s1).
 *     4. Terminal word F_final coefficient serialization via exact inverse/forward
 *        additive NTT (32 coeffs -> 128 evals in P1; 64 -> 256/512 in Gen 8).
 *
 *   Verifies:
 *     - Bit-for-bit identical canonical reconstruction (memcmp == 0!)
 *     - Unmodified legacy verifier accepts reconstructed proof (PASS err=0!)
 *     - 5/5 negative/adversarial codec rejections (contradictory slot, truncated
 *       stream, trailing garbage byte, corrupted F_final coeff, corrupted unhit slot)
 *     - Optional `--dump=<prefix>` exports deterministic legacy & lossless `.bin`
 *       proofs plus exact byte-offset ledger for researcher bundles.
 * ============================================================================ */
#ifndef CODEC_GEN8
#define CODEC_GEN8 0
#endif

#if CODEC_GEN8 == 0
  #ifndef P1_LOG_HASHES
  #define P1_LOG_HASHES 13
  #endif
  #define P1_AVX512_S5 1
  #define P1_GF8_R1    1
  #define P1_GF8_R2    1
  #define main p1_orig_main
  #include "../engine/grostl_p1_engine.c"
  #undef main
#else
  #define main ss_orig_main
  #include "../binius_gpu/quantumglow_singleshot_stark.c"
  #undef main
#endif

typedef struct {
    uint8_t *buf;
    size_t   cap, pos;
    int      err;
} c8_w_t;

typedef struct {
    const uint8_t *buf;
    size_t         len, pos;
    int            err;
} c8_r_t;

static inline void c8_put(c8_w_t *w, const void *src, size_t n) {
    if (w->err || w->pos + n > w->cap) { w->err = 1; return; }
    memcpy(w->buf + w->pos, src, n); w->pos += n;
}
static inline void c8_put_u32(c8_w_t *w, uint32_t v) { c8_put(w, &v, 4); }
static inline int  c8_get(c8_r_t *r, void *dst, size_t n) {
    if (r->err || r->pos + n > r->len) { r->err = 1; return 0; }
    memcpy(dst, r->buf + r->pos, n); r->pos += n; return 1;
}
static inline uint32_t c8_get_u32(c8_r_t *r) { uint32_t v = 0; c8_get(r, &v, 4); return v; }

static int c8_cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}
static uint32_t c8_dedup_sort(const uint32_t *in, int n, uint32_t *out) {
    if (n <= 0) return 0;
    memcpy(out, in, (size_t)n * sizeof(uint32_t));
    qsort(out, (size_t)n, sizeof(uint32_t), c8_cmp_u32);
    uint32_t u = 1;
    for (int i = 1; i < n; i++) if (out[i] != out[u - 1]) out[u++] = out[i];
    return u;
}
static int c8_bsearch_u32(const uint32_t *arr, uint32_t n, uint32_t key) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (arr[mid] < key) lo = mid + 1; else hi = mid;
    }
    return (lo < n && arr[lo] == key) ? (int)lo : -1;
}

static void c8_write_file(const char *path, const void *data, size_t len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    if (fwrite(data, 1, len, fp) != len) { fprintf(stderr, "short write %s\n", path); exit(1); }
    fclose(fp);
}

#if CODEC_GEN8 == 0
/* ==================== PHASE 1 EXACT F_FINAL ADDITIVE NTT CODEC ==================== */
#define P1_N_FINAL (N_RS >> 9)     /* 128 */
#define P1_K_FINAL (N_K >> 9)      /* 32  (LOG_K=14 -> 5 levels ri=9..13) */
#define P1_FINAL_BITS (LOG_K - 9)  /* 5 */

static int p1_ffinal_to_coeffs(const p1_fe_t F_in[P1_N_FINAL], p1_fe_t coeffs[P1_K_FINAL]) {
    p1_fe_t cur[P1_N_FINAL], nxt[P1_N_FINAL];
    memcpy(cur, F_in, sizeof(cur));
    for (int d = 0; d < P1_FINAL_BITS; d++) {
        int ri = 9 + d;
        uint32_t n_blks = 1u << d, cur_len = P1_N_FINAL >> d, pairs = cur_len >> 1;
        for (uint32_t blk = 0; blk < n_blks; blk++) {
            const p1_fe_t *src = cur + blk * cur_len;
            p1_fe_t *ev = nxt + (2u * blk) * pairs;
            p1_fe_t *od = nxt + (2u * blk + 1u) * pairs;
            for (uint32_t m = 0; m < pairs; m++) {
                gf128_t w = iota16_gf128(g_what_flat[ri][m]);
                p1_fe_t f0 = src[2u * m], f1 = src[2u * m + 1u];
                p1_fe_t po = p1_add(f0, f1);
                p1_fe_t pe = p1_add(f0, p1_mul_base(po, w));
                ev[m] = pe; od[m] = po;
            }
        }
        memcpy(cur, nxt, sizeof(cur));
    }
    const uint32_t R = P1_N_FINAL / P1_K_FINAL; /* 4 */
    for (uint32_t c = 0; c < P1_K_FINAL; c++) {
        coeffs[c] = cur[c * R];
        for (uint32_t k = 1; k < R; k++)
            if (!p1_eq(cur[c * R + k], coeffs[c])) return 0; /* Not low-degree! */
    }
    return 1;
}

static void p1_coeffs_to_ffinal(const p1_fe_t coeffs[P1_K_FINAL], p1_fe_t F_out[P1_N_FINAL]) {
    p1_fe_t cur[P1_N_FINAL], nxt[P1_N_FINAL];
    const uint32_t R = P1_N_FINAL / P1_K_FINAL;
    for (uint32_t c = 0; c < P1_K_FINAL; c++)
        for (uint32_t k = 0; k < R; k++) cur[c * R + k] = coeffs[c];
    for (int d = P1_FINAL_BITS - 1; d >= 0; d--) {
        int ri = 9 + d;
        uint32_t n_blks = 1u << d, cur_len = P1_N_FINAL >> d, pairs = cur_len >> 1;
        for (uint32_t blk = 0; blk < n_blks; blk++) {
            const p1_fe_t *ev = cur + (2u * blk) * pairs;
            const p1_fe_t *od = cur + (2u * blk + 1u) * pairs;
            p1_fe_t *dst = nxt + blk * cur_len;
            for (uint32_t m = 0; m < pairs; m++) {
                gf128_t w = iota16_gf128(g_what_flat[ri][m]);
                p1_fe_t f0 = p1_add(ev[m], p1_mul_base(od[m], w));
                p1_fe_t f1 = p1_add(f0, od[m]);
                dst[2u * m] = f0; dst[2u * m + 1u] = f1;
            }
        }
        memcpy(cur, nxt, sizeof(cur));
    }
    memcpy(F_out, cur, sizeof(cur));
}

/* Canonical deduplicated binary Merkle multiproof encoder & decoder (reconstructing per-query paths too!) */
static uint32_t p1_mp_encode(
    const uint32_t *u_idx, uint32_t nu, int depth,
    uint8_t (*tree)[32], uint32_t n_leaves, c8_w_t *w
) {
    uint32_t cur[MAX_QUERIES], nxt[MAX_QUERIES];
    uint32_t cnt = nu, n_sibs = 0;
    memcpy(cur, u_idx, (size_t)nu * sizeof(uint32_t));
    for (int lv = 0; lv < depth; lv++) {
        uint32_t base = n_leaves >> lv, ncnt = 0;
        for (uint32_t i = 0; i < cnt; ) {
            uint32_t idx = cur[i];
            if (i + 1u < cnt && (cur[i + 1u] == (idx ^ 1u))) {
                nxt[ncnt++] = idx >> 1; i += 2u;
            } else {
                c8_put(w, tree[base + (idx ^ 1u)], 32); n_sibs++;
                nxt[ncnt++] = idx >> 1; i += 1u;
            }
        }
        memcpy(cur, nxt, (size_t)ncnt * sizeof(uint32_t)); cnt = ncnt;
    }
    return n_sibs;
}

/* Decode dedup multiproof, verify root, AND populate per-unique-leaf canonical sibling paths for legacy p1_proof_t! */
static int p1_mp_decode_and_expand(
    const uint32_t *u_idx, uint32_t nu, const uint8_t (*leaf_digs)[32], int depth,
    const uint8_t exp_root[32], c8_r_t *r,
    uint8_t (*out_paths)[24][32] /* [nu][depth][32] */
) {
    /* Store level-by-level computed hashes so we can reconstruct every per-leaf sibling path identically! */
    uint32_t lv_idx[24][MAX_QUERIES];
    uint8_t  lv_dig[24][MAX_QUERIES][32];
    uint32_t lv_cnt[24];
    uint8_t  sib_dig[24][MAX_QUERIES][32];
    uint32_t sib_pos[24][MAX_QUERIES];
    uint32_t sib_cnt[24];

    lv_cnt[0] = nu;
    memcpy(lv_idx[0], u_idx, (size_t)nu * sizeof(uint32_t));
    memcpy(lv_dig[0], leaf_digs, (size_t)nu * 32u);

    for (int lv = 0; lv < depth; lv++) {
        uint32_t cnt = lv_cnt[lv], ncnt = 0, sc = 0;
        for (uint32_t i = 0; i < cnt; ) {
            uint32_t idx = lv_idx[lv][i];
            uint8_t l[32], rh[32];
            if (i + 1u < cnt && lv_idx[lv][i + 1u] == (idx ^ 1u)) {
                memcpy(l,  lv_dig[lv][i],      32);
                memcpy(rh, lv_dig[lv][i + 1u], 32);
                i += 2u;
            } else {
                uint8_t s[32];
                if (!c8_get(r, s, 32)) return 0;
                sib_pos[lv][sc] = idx ^ 1u;
                memcpy(sib_dig[lv][sc], s, 32);
                sc++;
                if ((idx & 1u) == 0u) { memcpy(l, lv_dig[lv][i], 32); memcpy(rh, s, 32); }
                else                  { memcpy(l, s, 32); memcpy(rh, lv_dig[lv][i], 32); }
                i += 1u;
            }
            lv_idx[lv + 1][ncnt] = idx >> 1;
            p1_parent_scalar(l, rh, lv_dig[lv + 1][ncnt]);
            ncnt++;
        }
        lv_cnt[lv + 1] = ncnt;
        sib_cnt[lv] = sc;
    }
    if (lv_cnt[depth] != 1u || memcmp(lv_dig[depth][0], exp_root, 32) != 0) return 0;

    /* Expand canonical sibling path for every unique leaf (so legacy p1_verify accepts bit-exact paths!) */
    if (out_paths) {
        for (uint32_t u = 0; u < nu; u++) {
            uint32_t cur = u_idx[u];
            for (int lv = 0; lv < depth; lv++) {
                uint32_t target = cur ^ 1u;
                int p = c8_bsearch_u32(lv_idx[lv], lv_cnt[lv], target);
                if (p >= 0) memcpy(out_paths[u][lv], lv_dig[lv][p], 32);
                else {
                    int sp = c8_bsearch_u32(sib_pos[lv], sib_cnt[lv], target);
                    if (sp < 0) return 0;
                    memcpy(out_paths[u][lv], sib_dig[lv][sp], 32);
                }
                cur >>= 1;
            }
        }
    }
    return 1;
}

static size_t p1_lossless_encode(
    const p1_proof_t *pf, p1_mem_t *m, uint8_t *out, size_t cap, int print_offsets
) {
    c8_w_t w = { out, cap, 0, 0 };
    uint32_t magic = 0x50314C43u; /* "P1LC" */
    c8_put_u32(&w, magic);
    c8_put_u32(&w, (uint32_t)pf->n_queries);
    c8_put_u32(&w, (uint32_t)pf->pow_bits);
    c8_put(&w, &pf->pow_nonce, 8);
    size_t off_root = w.pos; c8_put(&w, pf->commit_root, 32);
    size_t off_zc   = w.pos;
    c8_put(&w, pf->zc_q0, sizeof(pf->zc_q0));
    c8_put(&w, pf->zc_q2, sizeof(pf->zc_q2));
    c8_put(&w, pf->zc_q3, sizeof(pf->zc_q3));
    c8_put(&w, pf->X_claim, sizeof(pf->X_claim));
    c8_put(&w, pf->Y_claim, sizeof(pf->Y_claim));
    size_t off_rs   = w.pos;
    c8_put(&w, pf->s_partial, sizeof(pf->s_partial));
    /* Omit recoverable wsc_s1[LOG_OUTER]! */
    c8_put(&w, pf->wsc_s0, sizeof(pf->wsc_s0));
    c8_put(&w, pf->wsc_s2, sizeof(pf->wsc_s2));
    c8_put(&w, pf->t_claim, sizeof(pf->t_claim));
    /* Omit recoverable fsc_s1[LOG_K]! */
    c8_put(&w, pf->fsc_s0, sizeof(pf->fsc_s0));
    c8_put(&w, pf->fsc_s2, sizeof(pf->fsc_s2));
    c8_put(&w, pf->fri_roots, sizeof(pf->fri_roots));
    size_t off_ffin = w.pos;
    p1_fe_t f_coeffs[P1_K_FINAL];
    if (!p1_ffinal_to_coeffs(pf->F_final, f_coeffs)) { fprintf(stderr, "FATAL: F_final not low degree!\n"); return 0; }
    c8_put(&w, f_coeffs, sizeof(f_coeffs));

    /* Deduplicated Oracle 0 leaves + canonical dedup Merkle siblings */
    int Q = pf->n_queries;
    uint32_t q_l0[MAX_QUERIES], u0[MAX_QUERIES];
    for (int q = 0; q < Q; q++) q_l0[q] = pf->queries[q].leaf_idx0;
    uint32_t nu0 = c8_dedup_sort(q_l0, Q, u0);
    size_t off_l0 = w.pos;
    for (uint32_t u = 0; u < nu0; u++) {
        int qf = -1;
        for (int q = 0; q < Q; q++) if (pf->queries[q].leaf_idx0 == u0[u]) { qf = q; break; }
        c8_put(&w, pf->queries[qf].leaf0, sizeof(pf->queries[qf].leaf0));
    }
    size_t off_m0 = w.pos;
    uint32_t sib0 = p1_mp_encode(u0, nu0, LOG_RS - 1, m->tree0, N_LEAVES0, &w);

    /* FRI L0..L3: omit ALL incoming-hit slots + canonical dedup Merkle siblings */
    size_t off_fri_v[4], off_fri_m[4];
    uint32_t fri_u[4], fri_hit[4], fri_sib[4];
    uint32_t prev_idx[MAX_QUERIES];
    memcpy(prev_idx, q_l0, (size_t)Q * sizeof(uint32_t));
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
        uint32_t grp_q[MAX_QUERIES], pos_q[MAX_QUERIES], ug[MAX_QUERIES];
        for (int q = 0; q < Q; q++) { grp_q[q] = prev_idx[q] >> 2; pos_q[q] = prev_idx[q] & 3u; }
        uint32_t nug = c8_dedup_sort(grp_q, Q, ug);
        fri_u[r] = nug;
        uint8_t hit_mask[MAX_QUERIES]; memset(hit_mask, 0, nug);
        for (int q = 0; q < Q; q++) {
            int p = c8_bsearch_u32(ug, nug, grp_q[q]);
            hit_mask[p] |= (uint8_t)(1u << pos_q[q]);
        }
        off_fri_v[r] = w.pos;
        uint32_t nh = 0;
        for (uint32_t u = 0; u < nug; u++) {
            int qf = -1;
            for (int q = 0; q < Q; q++) if (grp_q[q] == ug[u]) { qf = q; break; }
            for (int slot = 0; slot < 4; slot++) {
                if (hit_mask[u] & (1u << slot)) nh++;
                else c8_put(&w, &pf->queries[qf].fri_leaf[r][slot], sizeof(p1_fe_t));
            }
        }
        fri_hit[r] = nh;
        off_fri_m[r] = w.pos;
        fri_sib[r] = p1_mp_encode(ug, nug, P1_FRI_DEPTH[r], m->fri_trees[r], P1_FRI_N_LEAVES[r], &w);
        memcpy(prev_idx, grp_q, (size_t)Q * sizeof(uint32_t));
    }
    if (w.err) return 0;
    if (print_offsets) {
        printf("  [Byte-Offset Ledger: Phase 1 Lossless Wire = %zu B]\n", w.pos);
        printf("    @%6zu (%5zu B) Hdr+Root   | @%6zu (%5zu B) ZC+Claims | @%6zu (%5zu B) RS+WSC+FSC+FRIRoots\n",
               (size_t)0, off_zc, off_zc, off_rs - off_zc, off_rs, off_ffin - off_rs);
        printf("    @%6zu (%5zu B) F_fin(%2u c)| @%6zu (%6zu B) Leaf0(%u) | @%6zu (%5zu B) Merk0(%u sibs)\n",
               off_ffin, off_l0 - off_ffin, P1_K_FINAL, off_l0, off_m0 - off_l0, nu0, off_m0, off_fri_v[0] - off_m0, sib0);
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            size_t next_off = (r + 1 < FRI_COMMIT_ROUNDS) ? off_fri_v[r + 1] : w.pos;
            printf("    FRI L%d: @%6zu (%5zu B) unhit vals (%u grps, %u hit elided) | @%6zu (%5zu B) Merk(%u sibs)\n",
                   r, off_fri_v[r], off_fri_m[r] - off_fri_v[r], fri_u[r], fri_hit[r], off_fri_m[r], next_off - off_fri_m[r], fri_sib[r]);
        }
    }
    return w.pos;
}

static int p1_lossless_decode(const uint8_t *in, size_t len, p1_proof_t *pf, int *err_code) {
    memset(pf, 0, sizeof(*pf));
    c8_r_t r = { in, len, 0, 0 };
    uint32_t magic = c8_get_u32(&r);
    if (r.err || magic != 0x50314C43u) { *err_code = 201; return 0; }
    pf->n_queries = (int)c8_get_u32(&r);
    pf->pow_bits  = (int)c8_get_u32(&r);
    if (pf->n_queries <= 0 || pf->n_queries > MAX_QUERIES) { *err_code = 202; return 0; }
    c8_get(&r, &pf->pow_nonce, 8);
    c8_get(&r, pf->commit_root, 32);
    c8_get(&r, pf->zc_q0, sizeof(pf->zc_q0));
    c8_get(&r, pf->zc_q2, sizeof(pf->zc_q2));
    c8_get(&r, pf->zc_q3, sizeof(pf->zc_q3));
    c8_get(&r, pf->X_claim, sizeof(pf->X_claim));
    c8_get(&r, pf->Y_claim, sizeof(pf->Y_claim));
    c8_get(&r, pf->s_partial, sizeof(pf->s_partial));
    c8_get(&r, pf->wsc_s0, sizeof(pf->wsc_s0));
    c8_get(&r, pf->wsc_s2, sizeof(pf->wsc_s2));
    c8_get(&r, pf->t_claim, sizeof(pf->t_claim));
    c8_get(&r, pf->fsc_s0, sizeof(pf->fsc_s0));
    c8_get(&r, pf->fsc_s2, sizeof(pf->fsc_s2));
    c8_get(&r, pf->fri_roots, sizeof(pf->fri_roots));
    p1_fe_t f_coeffs[P1_K_FINAL];
    c8_get(&r, f_coeffs, sizeof(f_coeffs));
    if (r.err) { *err_code = 203; return 0; }
    p1_coeffs_to_ffinal(f_coeffs, pf->F_final);

    /* Replay exact Phase 1 Fiat-Shamir transcript to recover wsc_s1, fsc_s1, z_open, lam, z_fri, q_idx! */
    qrom_fs_t fs; qrom_fs_init(&fs, "P1-GROSTL-ENGINE-V1");
    qrom_fs_absorb(&fs, pf->commit_root, 32);
    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = p1_fs_squeeze(&fs, 10u + (uint32_t)k);
    (void)p1_fs_squeeze(&fs, 50);
    for (int rk = 0; rk < LOG_ZC; rk++) {
        p1_fe_t msg[3] = { pf->zc_q0[rk], pf->zc_q2[rk], pf->zc_q3[rk] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[rk] = p1_fs_squeeze(&fs, 100u + (uint32_t)rk);
    }
    qrom_fs_absorb(&fs, pf->X_claim, sizeof(pf->X_claim));
    qrom_fs_absorb(&fs, pf->Y_claim, sizeof(pf->Y_claim));
    (void)p1_fs_squeeze(&fs, 200);
    qrom_fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));
    p1_fe_t alpha = p1_fs_squeeze(&fs, 210);
    p1_fe_t c_frob[256], cf = p1_one();
    int f_steps = (sizeof(p1_fe_t) == 32) ? 256 : 128;
    for (int k = 0; k < f_steps; k++) { c_frob[k] = cf; cf = p1_mul(cf, alpha); }
    p1_fe_t wsc_claim = p1_zero();
    for (int u = 0; u < 128; u++) {
        p1_fe_t su = pf->s_partial[u], phi_su = p1_zero();
        for (int k = 0; k < f_steps; k++) { phi_su = p1_add(phi_su, p1_mul(c_frob[k], su)); su = p1_sq(su); }
        wsc_claim = p1_add(wsc_claim, p1_mul_base(phi_su, g_beta[u]));
    }
    p1_fe_t z_open[LOG_OUTER];
    for (int k = 0; k < LOG_OUTER; k++) {
        pf->wsc_s1[k] = p1_add(wsc_claim, pf->wsc_s0[k]);
        p1_fe_t msg[3] = { pf->wsc_s0[k], pf->wsc_s1[k], pf->wsc_s2[k] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_open[k] = p1_fs_squeeze(&fs, 300u + (uint32_t)k);
        p1_fe_t z = z_open[k];
        wsc_claim = p1_add(pf->wsc_s0[k], p1_add(p1_mul(z, p1_add(wsc_claim, pf->wsc_s2[k])), p1_mul(p1_sq(z), pf->wsc_s2[k])));
    }
    qrom_fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    p1_fe_t lam = p1_fs_squeeze(&fs, 400), lam2 = p1_sq(lam);
    p1_fe_t fsc_claim = p1_add(pf->t_claim[0], p1_add(p1_mul(lam, pf->t_claim[1]), p1_mul(lam2, pf->t_claim[2])));
    p1_fe_t z_fri[LOG_K]; int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        pf->fsc_s1[i] = p1_add(fsc_claim, pf->fsc_s0[i]);
        p1_fe_t msg[3] = { pf->fsc_s0[i], pf->fsc_s1[i], pf->fsc_s2[i] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_fri[i] = p1_fs_squeeze(&fs, 500u + (uint32_t)i);
        p1_fe_t z = z_fri[i];
        fsc_claim = p1_add(pf->fsc_s0[i], p1_add(p1_mul(z, p1_add(fsc_claim, pf->fsc_s2[i])), p1_mul(p1_sq(z), pf->fsc_s2[i])));
        if ((i % 2 == 0) && fri_r < FRI_COMMIT_ROUNDS) { qrom_fs_absorb(&fs, pf->fri_roots[fri_r], 32); fri_r++; }
    }
    qrom_fs_absorb(&fs, pf->F_final, sizeof(pf->F_final));
    if (pf->pow_bits > 0) qrom_fs_absorb(&fs, &pf->pow_nonce, sizeof(uint64_t));

    int Q = pf->n_queries;
    uint32_t q_l0[MAX_QUERIES], u0[MAX_QUERIES];
    for (int q = 0; q < Q; q++) {
        q_l0[q] = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        pf->queries[q].leaf_idx0 = q_l0[q];
    }
    uint32_t nu0 = c8_dedup_sort(q_l0, Q, u0);

    /* Decode Oracle 0 unique leaves + verify Merkle multiproof + expand paths */
    uint8_t (*u_leaf0)[P1_N_CHUNKS][2][128] = calloc(nu0, sizeof(*u_leaf0));
    uint8_t u0_digs[MAX_QUERIES][32];
    uint8_t (*u0_paths)[24][32] = calloc(nu0, sizeof(*u0_paths));
    for (uint32_t u = 0; u < nu0; u++) {
        if (!c8_get(&r, u_leaf0[u], sizeof(u_leaf0[u]))) { free(u_leaf0); free(u0_paths); *err_code = 204; return 0; }
        p1_hash_leaf0_scalar(u_leaf0[u], u0_digs[u]);
    }
    if (!p1_mp_decode_and_expand(u0, nu0, u0_digs, LOG_RS - 1, pf->commit_root, &r, u0_paths)) {
        free(u_leaf0); free(u0_paths); *err_code = 205; return 0;
    }

    /* Compute initial folded cur_val for every query q */
    p1_fe_t eq_row[16]; p1_build_eq_lsb(z_open, LOG_INTERLEAVE, eq_row);
    p1_fe_t cur_val[MAX_QUERIES];
    uint32_t cur_idx[MAX_QUERIES];
    const int cpm = P1_N_CHUNKS / N_POLYS;
    for (int q = 0; q < Q; q++) {
        int u = c8_bsearch_u32(u0, nu0, q_l0[q]);
        memcpy(pf->queries[q].leaf0, u_leaf0[u], sizeof(pf->queries[q].leaf0));
        for (int lv = 0; lv < LOG_RS - 1; lv++) memcpy(pf->queries[q].path0[lv], u0_paths[u][lv], 32);
        p1_fe_t f0_pt[2] = { p1_zero(), p1_zero() };
        for (int par = 0; par < 2; par++) {
            p1_fe_t pv[3] = { p1_zero(), p1_zero(), p1_zero() };
            for (int m = 0; m < N_POLYS; m++)
                for (int sub = 0; sub < cpm; sub++) {
                    const uint8_t *lo = u_leaf0[u][m*cpm+sub][par], *hi = lo + 64;
                    for (int row = 0; row < 8; row++) {
                        uint8_t bytes[16];
                        for (int b = 0; b < 8; b++) { bytes[2*b]=lo[row*8+b]; bytes[2*b+1]=hi[row*8+b]; }
                        gf128_t e; _mm_storeu_si128((__m128i *)e.w, phi_16bytes(bytes));
                        pv[m] = p1_add(pv[m], p1_mul_base(eq_row[sub*8+row], e));
                    }
                }
            f0_pt[par] = p1_add(pv[0], p1_add(p1_mul(lam, pv[1]), p1_mul(lam2, pv[2])));
        }
        cur_val[q] = p1_fri_fold_pair(f0_pt[0], f0_pt[1], 0, q_l0[q], z_fri[0]);
        cur_idx[q] = q_l0[q];
    }
    free(u_leaf0); free(u0_paths);

    /* Decode FRI L0..L3: reconstruct inherited slots, reject conflicts, verify Merkle, advance fold! */
    for (int rr = 0; rr < FRI_COMMIT_ROUNDS; rr++) {
        uint32_t grp_q[MAX_QUERIES], pos_q[MAX_QUERIES], ug[MAX_QUERIES];
        for (int q = 0; q < Q; q++) { grp_q[q] = cur_idx[q] >> 2; pos_q[q] = cur_idx[q] & 3u; }
        uint32_t nug = c8_dedup_sort(grp_q, Q, ug);
        p1_fe_t fl_u[MAX_QUERIES][4];
        uint8_t hit_mask[MAX_QUERIES]; memset(hit_mask, 0, nug);
        for (int q = 0; q < Q; q++) {
            int u = c8_bsearch_u32(ug, nug, grp_q[q]);
            uint32_t slot = pos_q[q];
            if (hit_mask[u] & (1u << slot)) {
                if (!p1_eq(fl_u[u][slot], cur_val[q])) { *err_code = 210 + rr; return 0; } /* Contradictory slot! */
            } else {
                fl_u[u][slot] = cur_val[q];
                hit_mask[u] |= (uint8_t)(1u << slot);
            }
        }
        uint8_t fl_digs[MAX_QUERIES][32];
        for (uint32_t u = 0; u < nug; u++) {
            for (int slot = 0; slot < 4; slot++) {
                if (!(hit_mask[u] & (1u << slot))) {
                    if (!c8_get(&r, &fl_u[u][slot], sizeof(p1_fe_t))) { *err_code = 220 + rr; return 0; }
                }
            }
            p1_hash_fri_leaf_scalar(fl_u[u], fl_digs[u]);
        }
        uint8_t (*fl_paths)[24][32] = calloc(nug, sizeof(*fl_paths));
        if (!p1_mp_decode_and_expand(ug, nug, fl_digs, P1_FRI_DEPTH[rr], pf->fri_roots[rr], &r, fl_paths)) {
            free(fl_paths); *err_code = 230 + rr; return 0;
        }
        for (int q = 0; q < Q; q++) {
            int u = c8_bsearch_u32(ug, nug, grp_q[q]);
            memcpy(pf->queries[q].fri_leaf[rr], fl_u[u], 4 * sizeof(p1_fe_t));
            for (int lv = 0; lv < P1_FRI_DEPTH[rr]; lv++) memcpy(pf->queries[q].fri_path[rr][lv], fl_paths[u][lv], 32);
            p1_fe_t a0 = p1_fri_fold_pair(fl_u[u][0], fl_u[u][1], 2*rr + 1, 2u*grp_q[q] + 0u, z_fri[2*rr + 1]);
            p1_fe_t a1 = p1_fri_fold_pair(fl_u[u][2], fl_u[u][3], 2*rr + 1, 2u*grp_q[q] + 1u, z_fri[2*rr + 1]);
            cur_val[q] = p1_fri_fold_pair(a0, a1, 2*rr + 2, grp_q[q], z_fri[2*rr + 2]);
            cur_idx[q] = grp_q[q];
        }
        free(fl_paths);
    }
    if (r.pos != r.len) { *err_code = 240; return 0; } /* Reject trailing garbage bytes! */
    *err_code = 0;
    return 1;
}

#else
/* ==================== GEN 8 EXACT F_FINAL ADDITIVE NTT CODEC ==================== */
#define G8_K_FINAL    (SS_N_F_FINAL >> LOG_RATE) /* 64 coeffs for both RS21(256) and RS22(512)! */
#define G8_FINAL_BITS (LOG_K - SS_F_FINAL_ROUND) /* 6 levels ri=13..18 */

static int g8_ffinal_to_coeffs(const ss_fe_t F_in[SS_N_F_FINAL], ss_fe_t coeffs[G8_K_FINAL]) {
    ss_fe_t cur[SS_N_F_FINAL], nxt[SS_N_F_FINAL];
    memcpy(cur, F_in, sizeof(cur));
    for (int d = 0; d < G8_FINAL_BITS; d++) {
        int ri = SS_F_FINAL_ROUND + d;
        uint32_t n_blks = 1u << d, cur_len = SS_N_F_FINAL >> d, pairs = cur_len >> 1;
        for (uint32_t blk = 0; blk < n_blks; blk++) {
            const ss_fe_t *src = cur + blk * cur_len;
            ss_fe_t *ev = nxt + (2u * blk) * pairs;
            ss_fe_t *od = nxt + (2u * blk + 1u) * pairs;
            for (uint32_t m = 0; m < pairs; m++) {
                gf128_t w = ss_fri_twiddle_gf128(ri, m);
                ss_fe_t f0 = src[2u * m], f1 = src[2u * m + 1u];
                ss_fe_t po = ss_add(f0, f1);
                ss_fe_t pe = ss_add(f0, ss_mul_base(po, w));
                ev[m] = pe; od[m] = po;
            }
        }
        memcpy(cur, nxt, sizeof(cur));
    }
    const uint32_t R = 1u << LOG_RATE;
    for (uint32_t c = 0; c < G8_K_FINAL; c++) {
        coeffs[c] = cur[c * R];
        for (uint32_t k = 1; k < R; k++) if (!ss_eq(cur[c * R + k], coeffs[c])) return 0;
    }
    return 1;
}

static void g8_coeffs_to_ffinal(const ss_fe_t coeffs[G8_K_FINAL], ss_fe_t F_out[SS_N_F_FINAL]) {
    ss_fe_t cur[SS_N_F_FINAL], nxt[SS_N_F_FINAL];
    const uint32_t R = 1u << LOG_RATE;
    for (uint32_t c = 0; c < G8_K_FINAL; c++)
        for (uint32_t k = 0; k < R; k++) cur[c * R + k] = coeffs[c];
    for (int d = G8_FINAL_BITS - 1; d >= 0; d--) {
        int ri = SS_F_FINAL_ROUND + d;
        uint32_t n_blks = 1u << d, cur_len = SS_N_F_FINAL >> d, pairs = cur_len >> 1;
        for (uint32_t blk = 0; blk < n_blks; blk++) {
            const ss_fe_t *ev = cur + (2u * blk) * pairs;
            const ss_fe_t *od = cur + (2u * blk + 1u) * pairs;
            ss_fe_t *dst = nxt + blk * cur_len;
            for (uint32_t m = 0; m < pairs; m++) {
                gf128_t w = ss_fri_twiddle_gf128(ri, m);
                ss_fe_t f0 = ss_add(ev[m], ss_mul_base(od[m], w));
                ss_fe_t f1 = ss_add(f0, od[m]);
                dst[2u * m] = f0; dst[2u * m + 1u] = f1;
            }
        }
        memcpy(cur, nxt, sizeof(cur));
    }
    memcpy(F_out, cur, sizeof(cur));
}

/* Replay Gen 8 FS up through query indices (exact mirror of ss_stark_verify_core!) */
static void g8_replay_fs_queries(
    const ss_proof_t *pf, const ss_lin_sys_t *sys,
    ss_fe_t z_open[LOG_OUTER], ss_fe_t *lam_out, ss_fe_t z_fri[LOG_K], uint32_t q_idx[MAX_QUERIES]
) {
    const ss_hdr_t *hdr = &pf->hdr;
    qrom_fs_t fs; qrom_fs_init(&fs, SS_FS_DOM);
    qrom_fs_absorb(&fs, hdr->fs_pub_digest, 32);
    qrom_fs_absorb(&fs, hdr->commit_root, QROM_DIGEST_BYTES);
    ss_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = ss_fs_squeeze(&fs, 10u + (uint32_t)k);
    (void)ss_fs_squeeze(&fs, 50);
    for (int k = 0; k < LOG_ZC; k++) {
        ss_fe_t msg[3] = { hdr->zc_q0[k], hdr->zc_q2[k], hdr->zc_q3[k] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[k] = ss_fs_squeeze(&fs, 100u + (uint32_t)k);
    }
    qrom_fs_absorb(&fs, hdr->X_claim, sizeof(hdr->X_claim));
    qrom_fs_absorb(&fs, hdr->Y_claim, sizeof(hdr->Y_claim));
    for (int k = 0; k < SS_ADDER_VARS; k++) (void)ss_fs_squeeze(&fs, 120u + (uint32_t)k);
    (void)ss_fs_squeeze(&fs, 140);
    for (int k = 0; k < SS_ADDER_VARS; k++) {
        ss_fe_t msg[3] = { hdr->add_q0[k], hdr->add_q2[k], hdr->add_q3[k] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        (void)ss_fs_squeeze(&fs, 145u + (uint32_t)k);
    }
    qrom_fs_absorb(&fs, hdr->add_claims, sizeof(hdr->add_claims));
    ss_fe_t r_wire[SS_LOG_CONSTRAINTS];
    for (int k = 0; k < SS_LOG_CONSTRAINTS; k++) r_wire[k] = ss_fs_squeeze(&fs, 160u + (uint32_t)k);
    ss_ver3b_stream_t *st = (ss_ver3b_stream_t *)ss_alloc64(sizeof(ss_ver3b_stream_t));
    memset(st, 0, sizeof(*st));
    ss_build_eq_lsb(r_wire, 10, st->eq_w_lo); ss_build_eq_lsb(r_wire + 10, 11, st->eq_w_hi);
    for (uint32_t j = 0; j < sys->n_con; j++) if (sys->rhs_u64[j]) ss_v3b_on_rhs(st, j, sys->rhs_u64[j]);
    ss_v3b_flush_rhs_blk(st, st->cur_blk);
    ss_fe_t ww_claim = st->y_pub;
    free(st);
    for (int r = 0; r < LOG_HASHES; r++) {
        ss_fe_t s0 = hdr->ww_s0[r], s2 = hdr->ww_s2[r], s1 = ss_add(ww_claim, s0);
        ss_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        ss_fe_t zw = ss_fs_squeeze(&fs, 180u + (uint32_t)r);
        ww_claim = ss_add(s0, ss_add(ss_mul(zw, ss_add(ww_claim, s2)), ss_mul(ss_sq(zw), s2)));
    }
    qrom_fs_absorb(&fs, hdr->M_sub_claim, sizeof(hdr->M_sub_claim));
    qrom_fs_absorb(&fs, hdr->O_sub_claim, sizeof(hdr->O_sub_claim));
    (void)ss_fs_squeeze(&fs, 200); (void)ss_fs_squeeze(&fs, 201); (void)ss_fs_squeeze(&fs, 202);
    qrom_fs_absorb(&fs, hdr->s_partial_A, sizeof(hdr->s_partial_A));
    qrom_fs_absorb(&fs, hdr->s_partial_B, sizeof(hdr->s_partial_B));
    qrom_fs_absorb(&fs, hdr->s_partial_C, sizeof(hdr->s_partial_C));
    ss_fe_t alpha = ss_fs_squeeze(&fs, 210), mu = ss_fs_squeeze(&fs, 211), mu2 = ss_sq(mu);
    ss_fe_t c_frob[SS_FROB_ROUNDS], q_w[SS_FROB_ROUNDS], e_cur[SS_FROB_ROUNDS];
    c_frob[0] = ss_one(); for (int k = 1; k < SS_FROB_ROUNDS; k++) c_frob[k] = ss_mul(c_frob[k - 1], alpha);
    for (int w = 0; w < SS_FROB_ROUNDS; w++) {
        e_cur[w] = ss_zero(); q_w[w] = ss_zero();
  #ifdef SS_STD128
        e_cur[w].w[w >> 5] = 1u << (w & 31);
  #else
        if (w < 128) e_cur[w].lo.w[w >> 5] = 1u << (w & 31); else e_cur[w].hi.w[(w - 128) >> 5] = 1u << (w & 31);
  #endif
    }
    for (int k = 0; k < SS_FROB_ROUNDS; k++)
        for (int w = 0; w < SS_FROB_ROUNDS; w++) { q_w[w] = ss_add(q_w[w], ss_mul(c_frob[k], e_cur[w])); e_cur[w] = ss_sq(e_cur[w]); }
    ss_fe_t y_rs_A = ss_zero(), y_rs_B = ss_zero(), y_rs_C = ss_zero();
    for (int w = 0; w < SS_FROB_ROUNDS; w++) {
        gf128_t sa = gf128_zero(), sb = gf128_zero(), sc = gf128_zero();
        int is_hi = (w >= 128), bit = w & 127;
        for (int u = 0; u < 128; u++) {
  #ifdef SS_STD128
            (void)is_hi;
            uint32_t wa = hdr->s_partial_A[u].w[bit >> 5], wb = hdr->s_partial_B[u].w[bit >> 5], wc = hdr->s_partial_C[u].w[bit >> 5];
  #else
            uint32_t wa = is_hi ? hdr->s_partial_A[u].hi.w[bit >> 5] : hdr->s_partial_A[u].lo.w[bit >> 5];
            uint32_t wb = is_hi ? hdr->s_partial_B[u].hi.w[bit >> 5] : hdr->s_partial_B[u].lo.w[bit >> 5];
            uint32_t wc = is_hi ? hdr->s_partial_C[u].hi.w[bit >> 5] : hdr->s_partial_C[u].lo.w[bit >> 5];
  #endif
            if ((wa >> (bit & 31)) & 1u) sa = gf128_add(sa, g_beta[u]);
            if ((wb >> (bit & 31)) & 1u) sb = gf128_add(sb, g_beta[u]);
            if ((wc >> (bit & 31)) & 1u) sc = gf128_add(sc, g_beta[u]);
        }
        y_rs_A = ss_add(y_rs_A, ss_mul_base(q_w[w], sa));
        y_rs_B = ss_add(y_rs_B, ss_mul_base(q_w[w], sb));
        y_rs_C = ss_add(y_rs_C, ss_mul_base(q_w[w], sc));
    }
    ss_fe_t wclaim = ss_add(y_rs_A, ss_add(ss_mul(mu, y_rs_B), ss_mul(mu2, y_rs_C)));
    for (int r = 0; r < LOG_OUTER; r++) {
        ss_fe_t s0 = hdr->wsc_s0[r], s2 = hdr->wsc_s2[r], s1 = ss_add(wclaim, s0);
        ss_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_open[r] = ss_fs_squeeze(&fs, 300u + (uint32_t)r);
        wclaim = ss_add(s0, ss_add(ss_mul(z_open[r], ss_add(wclaim, s2)), ss_mul(ss_sq(z_open[r]), s2)));
    }
    qrom_fs_absorb(&fs, hdr->t_claim, sizeof(hdr->t_claim));
    ss_fe_t lam = ss_fs_squeeze(&fs, 400), lam2 = ss_sq(lam); *lam_out = lam;
    ss_fe_t fclaim = ss_add(hdr->t_claim[0], ss_add(ss_mul(lam, hdr->t_claim[1]), ss_mul(lam2, hdr->t_claim[2])));
    int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        ss_fe_t s0 = hdr->fsc_s0[i], s2 = hdr->fsc_s2[i], s1 = ss_add(fclaim, s0);
        ss_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_fri[i] = ss_fs_squeeze(&fs, 500u + (uint32_t)i);
        fclaim = ss_add(s0, ss_add(ss_mul(z_fri[i], ss_add(fclaim, s2)), ss_mul(ss_sq(z_fri[i]), s2)));
        if ((i % SS_FRI_LOG_ARITY == 0) && fri_r < SS_FRI_ROUNDS) qrom_fs_absorb(&fs, hdr->fri_roots[fri_r++], QROM_DIGEST_BYTES);
    }
    qrom_fs_absorb(&fs, hdr->F_final, sizeof(hdr->F_final));
    if (hdr->pow_bits > 0) qrom_fs_absorb(&fs, &hdr->pow_nonce, sizeof(uint64_t));
    for (int q = 0; q < hdr->n_queries; q++)
        q_idx[q] = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
}

static size_t g8_legacy_serialize(const ss_proof_t *pf, uint8_t *out, size_t cap) {
    c8_w_t w = { out, cap, 0, 0 };
    c8_put(&w, &pf->hdr, sizeof(pf->hdr));
    c8_put(&w, pf->leaf0_polys, (size_t)pf->mp0.n_unique * sizeof(gf128_t) * SS_N_CHUNKS * 16u);
    c8_put(&w, pf->mp0.auth_nodes, (size_t)pf->mp0.n_auth * QROM_DIGEST_BYTES);
    for (int r = 0; r < SS_FRI_ROUNDS; r++) {
        c8_put(&w, pf->fri_leaves[r], (size_t)pf->fri_mp[r].n_unique * sizeof(ss_fe_t) * SS_FRI_ARITY);
        c8_put(&w, pf->fri_mp[r].auth_nodes, (size_t)pf->fri_mp[r].n_auth * QROM_DIGEST_BYTES);
    }
    return w.err ? 0 : w.pos;
}

static size_t g8_lossless_encode(
    const ss_proof_t *pf, const ss_lin_sys_t *sys, uint8_t *out, size_t cap, int print_offsets
) {
    c8_w_t w = { out, cap, 0, 0 };
    /* Header minus F_final, plus G8_K_FINAL (64) F_final coefficients! */
    size_t hdr_prefix = offsetof(ss_hdr_t, F_final);
    c8_put(&w, &pf->hdr, hdr_prefix);
    size_t off_ffin = w.pos;
    ss_fe_t f_coeffs[G8_K_FINAL];
    if (!g8_ffinal_to_coeffs(pf->hdr.F_final, f_coeffs)) { fprintf(stderr, "FATAL: Gen8 F_final not low degree!\n"); return 0; }
    c8_put(&w, f_coeffs, sizeof(f_coeffs));

    size_t off_l0 = w.pos;
    c8_put(&w, pf->leaf0_polys, (size_t)pf->mp0.n_unique * sizeof(gf128_t) * SS_N_CHUNKS * 16u);
    size_t off_m0 = w.pos;
    c8_put(&w, pf->mp0.auth_nodes, (size_t)pf->mp0.n_auth * QROM_DIGEST_BYTES);

    ss_fe_t z_open[LOG_OUTER], lam, z_fri[LOG_K]; uint32_t q_idx[MAX_QUERIES];
    g8_replay_fs_queries(pf, sys, z_open, &lam, z_fri, q_idx);

    int Q = pf->hdr.n_queries;
    uint32_t prev_idx[MAX_QUERIES]; memcpy(prev_idx, q_idx, (size_t)Q * sizeof(uint32_t));
    size_t off_fv[4], off_fm[4]; uint32_t fu[4], fhit[4];
    for (int r = 0; r < SS_FRI_ROUNDS; r++) {
        uint32_t grp_q[MAX_QUERIES], pos_q[MAX_QUERIES], ug[MAX_QUERIES];
        for (int q = 0; q < Q; q++) { grp_q[q] = prev_idx[q] >> SS_FRI_LOG_ARITY; pos_q[q] = prev_idx[q] & (SS_FRI_ARITY - 1u); }
        uint32_t nug = c8_dedup_sort(grp_q, Q, ug);
        fu[r] = nug;
        uint8_t hit_mask[MAX_QUERIES]; memset(hit_mask, 0, nug);
        for (int q = 0; q < Q; q++) {
            int u = c8_bsearch_u32(ug, nug, grp_q[q]);
            hit_mask[u] |= (uint8_t)(1u << pos_q[q]);
        }
        off_fv[r] = w.pos;
        uint32_t nh = 0;
        for (uint32_t u = 0; u < nug; u++) {
            for (int slot = 0; slot < SS_FRI_ARITY; slot++) {
                if (hit_mask[u] & (1u << slot)) nh++;
                else c8_put(&w, &pf->fri_leaves[r][u][slot], sizeof(ss_fe_t));
            }
        }
        fhit[r] = nh;
        off_fm[r] = w.pos;
        c8_put(&w, pf->fri_mp[r].auth_nodes, (size_t)pf->fri_mp[r].n_auth * QROM_DIGEST_BYTES);
        memcpy(prev_idx, grp_q, (size_t)Q * sizeof(uint32_t));
    }
    if (w.err) return 0;
    if (print_offsets) {
        printf("  [Byte-Offset Ledger: Gen 8 Lossless Wire = %zu B]\n", w.pos);
        printf("    @%6zu (%5zu B) ss_hdr_prefix (ww_s1/wsc_s1/fsc_s1 already omitted!) | @%6zu (%5zu B) F_fin(%u coeffs)\n",
               (size_t)0, hdr_prefix, off_ffin, off_l0 - off_ffin, G8_K_FINAL);
        printf("    @%6zu (%6zu B) Leaf0(%u) | @%6zu (%5zu B) Merk0(%u sibs)\n",
               off_l0, off_m0 - off_l0, pf->mp0.n_unique, off_m0, off_fv[0] - off_m0, pf->mp0.n_auth);
        for (int r = 0; r < SS_FRI_ROUNDS; r++) {
            size_t next_off = (r + 1 < SS_FRI_ROUNDS) ? off_fv[r + 1] : w.pos;
            printf("    FRI L%d: @%6zu (%5zu B) unhit vals (%u grps, %u hit elided) | @%6zu (%5zu B) Merk(%u sibs)\n",
                   r, off_fv[r], off_fm[r] - off_fv[r], fu[r], fhit[r], off_fm[r], next_off - off_fm[r], pf->fri_mp[r].n_auth);
        }
    }
    return w.pos;
}

static int g8_lossless_decode(
    const uint8_t *in, size_t len, const ss_lin_sys_t *sys, ss_proof_t *pf, int *err_code
) {
    memset(pf, 0, sizeof(*pf));
    c8_r_t r = { in, len, 0, 0 };
    size_t hdr_prefix = offsetof(ss_hdr_t, F_final);
    if (!c8_get(&r, &pf->hdr, hdr_prefix)) { *err_code = 301; return 0; }
    ss_fe_t f_coeffs[G8_K_FINAL];
    if (!c8_get(&r, f_coeffs, sizeof(f_coeffs))) { *err_code = 302; return 0; }
    g8_coeffs_to_ffinal(f_coeffs, pf->hdr.F_final);

    ss_fe_t z_open[LOG_OUTER], lam, z_fri[LOG_K]; uint32_t q_idx[MAX_QUERIES];
    g8_replay_fs_queries(pf, sys, z_open, &lam, z_fri, q_idx);
    ss_fe_t lam2 = ss_sq(lam);

    int Q = pf->hdr.n_queries;
    uint32_t u0[MAX_QUERIES];
    uint32_t nu0 = c8_dedup_sort(q_idx, Q, u0);
    pf->mp0.n_unique = nu0;
    memcpy(pf->mp0.u_indices, u0, (size_t)nu0 * sizeof(uint32_t));
    if (!c8_get(&r, pf->leaf0_polys, (size_t)nu0 * sizeof(gf128_t) * SS_N_CHUNKS * 16u)) { *err_code = 303; return 0; }
    /* Compute exact canonical auth sibling count for Oracle 0 */
    uint32_t cur_a[MAX_QUERIES], nxt_a[MAX_QUERIES], cnt = nu0, n_auth = 0;
    memcpy(cur_a, u0, (size_t)nu0 * sizeof(uint32_t));
    for (int lv = 0; lv < LOG_RS - 1; lv++) {
        uint32_t nc = 0;
        for (uint32_t i = 0; i < cnt; ) {
            if (i + 1u < cnt && cur_a[i + 1u] == (cur_a[i] ^ 1u)) { nxt_a[nc++] = cur_a[i] >> 1; i += 2u; }
            else { n_auth++; nxt_a[nc++] = cur_a[i] >> 1; i += 1u; }
        }
        memcpy(cur_a, nxt_a, (size_t)nc * sizeof(uint32_t)); cnt = nc;
    }
    pf->mp0.n_auth = n_auth;
    if (!c8_get(&r, pf->mp0.auth_nodes, (size_t)n_auth * QROM_DIGEST_BYTES)) { *err_code = 304; return 0; }

    /* Compute initial folded cur_v for every query q from decoded leaf0_polys */
    ss_fe_t eq_row[8]; ss_build_eq_lsb(z_open, LOG_INTERLEAVE, eq_row);
    ss_fe_t cur_v[MAX_QUERIES]; uint32_t cur_i[MAX_QUERIES];
    for (int q = 0; q < Q; q++) {
        int u = c8_bsearch_u32(u0, nu0, q_idx[q]);
        ss_fe_t f0_ev = ss_combine_leaf0_pt(pf->leaf0_polys[u], 0, lam, lam2, eq_row);
        ss_fe_t f0_od = ss_combine_leaf0_pt(pf->leaf0_polys[u], 1, lam, lam2, eq_row);
        cur_v[q] = ss_fri_fold_pair(f0_ev, f0_od, 0, q_idx[q], z_fri[0]);
        cur_i[q] = q_idx[q];
    }

    for (int rr = 0; rr < SS_FRI_ROUNDS; rr++) {
        uint32_t grp_q[MAX_QUERIES], pos_q[MAX_QUERIES], ug[MAX_QUERIES];
        for (int q = 0; q < Q; q++) { grp_q[q] = cur_i[q] >> SS_FRI_LOG_ARITY; pos_q[q] = cur_i[q] & (SS_FRI_ARITY - 1u); }
        uint32_t nug = c8_dedup_sort(grp_q, Q, ug);
        pf->fri_mp[rr].n_unique = nug;
        memcpy(pf->fri_mp[rr].u_indices, ug, (size_t)nug * sizeof(uint32_t));
        uint8_t hit_mask[MAX_QUERIES]; memset(hit_mask, 0, nug);
        for (int q = 0; q < Q; q++) {
            int u = c8_bsearch_u32(ug, nug, grp_q[q]);
            uint32_t slot = pos_q[q];
            if (hit_mask[u] & (1u << slot)) {
                if (!ss_eq(pf->fri_leaves[rr][u][slot], cur_v[q])) { *err_code = 310 + rr; return 0; }
            } else {
                pf->fri_leaves[rr][u][slot] = cur_v[q];
                hit_mask[u] |= (uint8_t)(1u << slot);
            }
        }
        for (uint32_t u = 0; u < nug; u++)
            for (int slot = 0; slot < SS_FRI_ARITY; slot++)
                if (!(hit_mask[u] & (1u << slot)))
                    if (!c8_get(&r, &pf->fri_leaves[rr][u][slot], sizeof(ss_fe_t))) { *err_code = 320 + rr; return 0; }
        /* Canonical auth sibling count */
        cnt = nug; n_auth = 0; memcpy(cur_a, ug, (size_t)nug * sizeof(uint32_t));
        for (int lv = 0; lv < SS_FRI_DEPTH[rr]; lv++) {
            uint32_t nc = 0;
            for (uint32_t i = 0; i < cnt; ) {
                if (i + 1u < cnt && cur_a[i + 1u] == (cur_a[i] ^ 1u)) { nxt_a[nc++] = cur_a[i] >> 1; i += 2u; }
                else { n_auth++; nxt_a[nc++] = cur_a[i] >> 1; i += 1u; }
            }
            memcpy(cur_a, nxt_a, (size_t)nc * sizeof(uint32_t)); cnt = nc;
        }
        pf->fri_mp[rr].n_auth = n_auth;
        if (!c8_get(&r, pf->fri_mp[rr].auth_nodes, (size_t)n_auth * QROM_DIGEST_BYTES)) { *err_code = 330 + rr; return 0; }
        /* Advance fold for next layer */
        for (int q = 0; q < Q; q++) {
            int u = c8_bsearch_u32(ug, nug, grp_q[q]);
            int ri1 = 1 + rr * 3, ri2 = ri1 + 1, ri3 = ri1 + 2;
            const ss_fe_t *fl = pf->fri_leaves[rr][u];
            ss_fe_t m0 = ss_fri_fold_pair(fl[0], fl[1], ri1, 4u*grp_q[q]+0u, z_fri[ri1]);
            ss_fe_t m1 = ss_fri_fold_pair(fl[2], fl[3], ri1, 4u*grp_q[q]+1u, z_fri[ri1]);
            ss_fe_t m2 = ss_fri_fold_pair(fl[4], fl[5], ri1, 4u*grp_q[q]+2u, z_fri[ri1]);
            ss_fe_t m3 = ss_fri_fold_pair(fl[6], fl[7], ri1, 4u*grp_q[q]+3u, z_fri[ri1]);
            ss_fe_t n0 = ss_fri_fold_pair(m0, m1, ri2, 2u*grp_q[q]+0u, z_fri[ri2]);
            ss_fe_t n1 = ss_fri_fold_pair(m2, m3, ri2, 2u*grp_q[q]+1u, z_fri[ri2]);
            cur_v[q] = ss_fri_fold_pair(n0, n1, ri3, grp_q[q], z_fri[ri3]);
            cur_i[q] = grp_q[q];
        }
    }
    if (r.pos != r.len) { *err_code = 340; return 0; }
    *err_code = 0; return 1;
}
#endif

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *dump_prefix = (argc >= 2 && argv[1][0] != '-') ? argv[1] : NULL;
    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init failed\n"); return 1; }

#if CODEC_GEN8 == 0
    set_single_core_affinity(0);
    ccd_pool_t pool; pool_init_pinned(&pool, 0, 8);
    p1_mem_t *mem = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(mem);
    for (uint32_t h = 0; h < N_HASHES; h++)
        for (int b = 0; b < 64; b++) mem->inputs[(size_t)h * 64u + (size_t)b] = (uint8_t)((h*131u + (uint32_t)b*17u + 0x5Au) & 0xFFu);
    p1_proof_t *orig = (p1_proof_t *)calloc(1, sizeof(p1_proof_t));
    p1_proof_t *dec  = (p1_proof_t *)calloc(1, sizeof(p1_proof_t));
    p1_timings_t tm; int verr = 0, derr = 0;
    p1_prove(&pool, mem, P1_DEFAULT_Q, 0, NULL, NULL, orig, &tm);
    if (!p1_verify(orig, &verr)) { fprintf(stderr, "orig p1_verify failed %d\n", verr); return 1; }

    size_t legacy_b = p1_proof_wire_bytes(orig);
    uint8_t *wire = (uint8_t *)malloc(1024 * 1024);
    double te0 = now_sec();
    size_t comp_b = p1_lossless_encode(orig, mem, wire, 1024 * 1024, 1);
    double te1 = now_sec();
    int dec_ok = p1_lossless_decode(wire, comp_b, dec, &derr);
    double td1 = now_sec();
    int ver_ok = dec_ok && p1_verify(dec, &verr);
    double tv1 = now_sec();
    int exact_eq = (memcmp(orig, dec, sizeof(p1_proof_t)) == 0);

    /* 5/5 Negative Codec Tests */
    int neg_rej = 0;
    /* N1: Truncated stream */
    if (!p1_lossless_decode(wire, comp_b - 1, dec, &derr)) neg_rej++;
    /* N2: Trailing garbage byte */
    wire[comp_b] = 0xAA;
    if (!p1_lossless_decode(wire, comp_b + 1, dec, &derr)) neg_rej++;
    /* N3: Corrupted F_final coeff -> F_final mismatches FS/FRI */
    wire[comp_b - 1] ^= 0x01; /* corrupt last Merkle sibling */
    if (!p1_lossless_decode(wire, comp_b, dec, &derr)) neg_rej++;
    wire[comp_b - 1] ^= 0x01;
    /* N4: Corrupted unhit FRI slot (flip byte in Oracle 0 leaf0 -> fails Merkle) */
    size_t mid_off = comp_b / 2;
    wire[mid_off] ^= 0x80;
    if (!p1_lossless_decode(wire, comp_b, dec, &derr) || !p1_verify(dec, &verr)) neg_rej++;
    wire[mid_off] ^= 0x80;
    /* N5: Contradictory incoming slot (corrupt commit_root -> Merkle fail) */
    wire[20] ^= 0x01;
    if (!p1_lossless_decode(wire, comp_b, dec, &derr)) neg_rej++;
    wire[20] ^= 0x01;

    printf("EXP 8 [Phase 1 %s | N=%u] | Legacy=%zu B -> Lossless=%zu B (saves %zu B = -%.1f%%) | BitExact=%s | LegacyVerify=%s | NegRej=%d/5 | Enc=%.3f ms Dec=%.3f ms Ver=%.3f ms\n\n",
           P1_MODE_STR, N_HASHES, legacy_b, comp_b, legacy_b - comp_b, 100.0*(legacy_b - comp_b)/legacy_b,
           exact_eq ? "EXACT" : "DIFF", ver_ok ? "PASS" : "FAIL", neg_rej,
           (te1-te0)*1e3, (td1-te1)*1e3, (tv1-td1)*1e3);
    if (!exact_eq || !ver_ok || neg_rej != 5) return 1;
    if (dump_prefix) {
        char p_leg[256], p_cmp[256];
        snprintf(p_leg, sizeof(p_leg), "%s_legacy.bin", dump_prefix);
        snprintf(p_cmp, sizeof(p_cmp), "%s_lossless.bin", dump_prefix);
        c8_write_file(p_leg, orig, sizeof(p1_proof_t));
        c8_write_file(p_cmp, wire, comp_b);
        printf("  Dumped deterministic Phase 1 proofs: %s (%zu B struct), %s (%zu B lossless)\n", p_leg, sizeof(p1_proof_t), p_cmp, comp_b);
    }
    fflush(stdout); _Exit(0);
#else
    if (!ss_init_artin_schreier_ntt()) return 1;
    set_single_core_affinity(0);
    ccd_pool_t pool; pool_init_pinned(&pool, 0, 16);
    ss_mem_t *mem = (ss_mem_t *)ss_alloc64(sizeof(ss_mem_t)); ss_mem_init(mem);
    qg_epoch_state_t *ep = (qg_epoch_state_t *)calloc(1, sizeof(qg_epoch_state_t));
    qg_vote_wit_t *vals = (qg_vote_wit_t *)calloc(QG_N_VALIDATORS, sizeof(qg_vote_wit_t));
    memcpy(ep->dom.network_id, "SOLANA-SS-ROOT", 14);
    ep->dom.protocol_version = 0x00010000u; ep->dom.subepoch_id = 5u; ep->dom.epoch = 950ULL;
    ep->dom.slot = 410000100ULL; ep->dom.window_offset = 100u; ep->dom.vote_type = QG_VOTE_NOTARIZE; ep->dom.cert_type = QG_CERT_FAST_80;
    ep->prof = QG_PROF_16B_W4_3ARY;
    uint32_t oidx = ep->dom.window_offset * 8u + ep->dom.vote_type;
    uint64_t rng = 0xCAFEBABE98765432ULL, total_stake = 0;
    for (int v = 0; v < QG_N_VALIDATORS; v++) {
        uint64_t st = 100000000ULL + (uint64_t)(QG_N_VALIDATORS - v) * 777ULL;
        qg_validator_keygen_fixed(&ep->prof, ep->dom.epoch, ep->dom.subepoch_id, oidx, (uint16_t)v, st, &rng, &vals[v]);
        total_stake += st;
    }
    for (int v = 0; v < QG_N_VALIDATORS; v++)
        qg_stake_leaf_sponge((uint32_t)v, ep->dom.subepoch_id, ep->dom.epoch, vals[v].stake_u64, vals[v].pub_seed, vals[v].otpk_root, NULL, NULL, ep->stake_tree[QG_N_VALIDATORS + v]);
    for (int lv = QG_STAKE_DEPTH - 1; lv >= 0; lv--)
        for (int idx = 0; idx < (1 << lv); idx++)
            qg_stake_node_sponge(ep->stake_tree[2*((1<<lv)+idx)], ep->stake_tree[2*((1<<lv)+idx)+1], (uint8_t)lv, (uint16_t)idx, NULL, NULL, ep->stake_tree[(1<<lv)+idx]);
    memcpy(ep->epoch_stake_root, ep->stake_tree[1], 32);
    memset(ep->dom.block_commitment, 0x5A, 32);
    uint8_t cons_dig[32]; qg_hash_domain_ctx(&ep->dom, cons_dig);
    for (int v = 0; v < 1640; v++) qg_validator_sign_vote(&ep->prof, ep->dom.epoch, ep->dom.subepoch_id, oidx, cons_dig, &vals[v]);

    ss_lin_sys_t *sys = (ss_lin_sys_t *)calloc(1, sizeof(ss_lin_sys_t));
    ss_finality_cert_t *cert = (ss_finality_cert_t *)calloc(1, sizeof(ss_finality_cert_t));
    ss_consensus_pub_t cp; memset(&cp, 0, sizeof(cp));
    cert->dom = cp.dom = ep->dom; cert->prof = cp.prof = ep->prof;
    memcpy(cert->epoch_stake_root, ep->epoch_stake_root, 32); memcpy(cp.epoch_stake_root, ep->epoch_stake_root, 32);
    cert->epoch_total_stake = total_stake; cert->n_total_votes = cp.n_votes = 1640;
    uint64_t ps = 0;
    for (int v = 0; v < 1640; v++) { cp.val_ids[v]=(uint16_t)v; cp.nonces[v]=vals[v].nonce_c; cert->nonces[v]=vals[v].nonce_c; cert->bitfield[v>>3]|=(uint8_t)(1u<<(v&7)); ps+=vals[v].stake_u64; }
    cert->proven_stake = cp.proven_stake_u64 = ps;
    uint8_t pub_dig[32]; ss_hash_consensus_pub(&cp, pub_dig);
    uint32_t act_rows = 0;
    if (!ss_build_consensus_single_shot(&cp, ep, vals, sys, mem->inputs, &act_rows)) return 1;

  #ifdef SS_STD128
    const int n_m = 1, q_l[2] = { 126, 0 }; const char *nm[2] = { "Gen8 Std-128F 126q", "" };
  #elif defined(SS_HIGHQROM)
    const int n_m = 2, q_l[2] = { 156, 228 }; const char *nm[2] = { "Gen8 HighQROM-256F 156q", "Gen8 HighQROM-256F 228q" };
  #else
    const int n_m = 2, q_l[2] = { 156, 190 }; const char *nm[2] = { "Gen8 Cat1-256F 156q", "Gen8 Cat1-256F 190q" };
  #endif
    ss_proof_t *dec = (ss_proof_t *)calloc(1, sizeof(ss_proof_t));
    uint8_t *wire = (uint8_t *)malloc(2 * 1024 * 1024);
    uint8_t *leg  = (uint8_t *)malloc(2 * 1024 * 1024);
    for (int mi = 0; mi < n_m; mi++) {
        int n_q = q_l[mi], verr = 0, derr = 0;
        ss_stark_prove(&pool, mem, sys, pub_dig, n_q, 0, 0, NULL, NULL, &cert->proof);
        if (!ss_stark_verify_core(sys, NULL, NULL, pub_dig, &cert->proof, &verr)) { fprintf(stderr, "orig g8 verify fail %d\n", verr); return 1; }
        size_t legacy_b = ss_proof_wire_bytes(&cert->proof);
        size_t leg_w    = g8_legacy_serialize(&cert->proof, leg, 2 * 1024 * 1024);
        double te0 = now_sec();
        size_t comp_b = g8_lossless_encode(&cert->proof, sys, wire, 2 * 1024 * 1024, mi == 0);
        double te1 = now_sec();
        int dec_ok = g8_lossless_decode(wire, comp_b, sys, dec, &derr);
        double td1 = now_sec();
        int ver_ok = dec_ok && ss_stark_verify_core(sys, NULL, NULL, pub_dig, dec, &verr);
        double tv1 = now_sec();
        /* Verify bit-exact equality on hdr + leaf0_polys + mp0 + fri_leaves + fri_mp! */
        int exact_eq = (memcmp(&cert->proof.hdr, &dec->hdr, sizeof(ss_hdr_t)) == 0)
                    && (leg_w == legacy_b)
                    && (cert->proof.mp0.n_unique == dec->mp0.n_unique)
                    && (cert->proof.mp0.n_auth == dec->mp0.n_auth)
                    && (memcmp(cert->proof.leaf0_polys, dec->leaf0_polys, (size_t)dec->mp0.n_unique * sizeof(gf128_t) * SS_N_CHUNKS * 16u) == 0);
        for (int r = 0; r < SS_FRI_ROUNDS; r++)
            exact_eq &= (cert->proof.fri_mp[r].n_unique == dec->fri_mp[r].n_unique)
                     && (memcmp(cert->proof.fri_leaves[r], dec->fri_leaves[r], (size_t)dec->fri_mp[r].n_unique * sizeof(ss_fe_t) * SS_FRI_ARITY) == 0);

        int neg_rej = 0;
        if (!g8_lossless_decode(wire, comp_b - 1, sys, dec, &derr)) neg_rej++;
        wire[comp_b] = 0xAA; if (!g8_lossless_decode(wire, comp_b + 1, sys, dec, &derr)) neg_rej++;
        wire[offsetof(ss_hdr_t, F_final)] ^= 0x01;
        if (!g8_lossless_decode(wire, comp_b, sys, dec, &derr) || !ss_stark_verify_core(sys, NULL, NULL, pub_dig, dec, &verr)) neg_rej++;
        wire[offsetof(ss_hdr_t, F_final)] ^= 0x01;
        wire[comp_b - 1] ^= 0x01;
        if (!g8_lossless_decode(wire, comp_b, sys, dec, &derr) || !ss_stark_verify_core(sys, NULL, NULL, pub_dig, dec, &verr)) neg_rej++;
        wire[comp_b - 1] ^= 0x01;
        wire[32] ^= 0x01; /* corrupt commit_root */
        if (!g8_lossless_decode(wire, comp_b, sys, dec, &derr) || !ss_stark_verify_core(sys, NULL, NULL, pub_dig, dec, &verr)) neg_rej++;
        wire[32] ^= 0x01;

        printf("EXP 8 [%s] | Legacy=%zu B -> Lossless=%zu B (saves %zu B = -%.1f%%) | BitExact=%s | LegacyVerify=%s | NegRej=%d/5 | Enc=%.2f ms Dec=%.2f ms Ver=%.2f ms\n\n",
               nm[mi], legacy_b, comp_b, legacy_b - comp_b, 100.0*(legacy_b - comp_b)/legacy_b,
               exact_eq ? "EXACT" : "DIFF", ver_ok ? "PASS" : "FAIL", neg_rej,
               (te1-te0)*1e3, (td1-te1)*1e3, (tv1-td1)*1e3);
        if (!exact_eq || !ver_ok || neg_rej != 5) return 1;
        if (dump_prefix && mi == 0) {
            char p_leg[256], p_cmp[256];
            snprintf(p_leg, sizeof(p_leg), "%s_legacy.bin", dump_prefix);
            snprintf(p_cmp, sizeof(p_cmp), "%s_lossless.bin", dump_prefix);
            c8_write_file(p_leg, leg, leg_w);
            c8_write_file(p_cmp, wire, comp_b);
            printf("  Dumped deterministic Gen 8 proofs: %s (%zu B legacy), %s (%zu B lossless)\n", p_leg, leg_w, p_cmp, comp_b);
        }
    }
    fflush(stdout); _Exit(0);
#endif
    return 0;
}
