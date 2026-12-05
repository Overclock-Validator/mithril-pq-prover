/* ============================================================================
 * EXP 0A: EXACT SERIALIZED BYTE BREAKDOWN OF PHASE 1 PROOFS
 *   Measures EVERY serialized component of live verified Phase 1 proofs:
 *     - Current 64-cap format (`p1_proof_wire_bytes`)
 *     - Canonical deduplicated multiproof format (zero dup leaves/siblings,
 *       zero redundant s1, zero FS-derived leaf_idx0)
 * ============================================================================ */
#define main p1_orig_main
#include "../engine/grostl_p1_engine.c"
#undef main

static int cmp_u32_e0(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

static void count_dedup_mproof(const uint32_t *raw_idx, int n_q, int depth, uint32_t *out_unique, uint32_t *out_auth) {
    uint32_t tmp[MAX_QUERIES], cur[MAX_QUERIES], nxt[MAX_QUERIES];
    for (int i = 0; i < n_q; i++) tmp[i] = raw_idx[i];
    qsort(tmp, (size_t)n_q, sizeof(uint32_t), cmp_u32_e0);
    uint32_t nu = 0;
    for (int i = 0; i < n_q; i++)
        if (i == 0 || tmp[i] != tmp[i - 1]) cur[nu++] = tmp[i];
    *out_unique = nu;
    uint32_t n_cur = nu, n_auth = 0;
    for (int d = 0; d < depth; d++) {
        uint32_t n_nxt = 0, i = 0;
        while (i < n_cur) {
            uint32_t p = cur[i] >> 1;
            if (i + 1 < n_cur && (cur[i + 1] >> 1) == p) {
                i += 2;
            } else {
                n_auth++;
                i += 1;
            }
            nxt[n_nxt++] = p;
        }
        memcpy(cur, nxt, (size_t)n_nxt * sizeof(uint32_t));
        n_cur = n_nxt;
    }
    *out_auth = n_auth;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init failed\n"); return 1; }

    ccd_pool_t pool; pool_init_pinned(&pool, 0, 8);
    p1_mem_t *mem = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t));
    p1_mem_init(mem);
    for (uint32_t h = 0; h < N_HASHES; h++)
        for (int b = 0; b < 64; b++)
            mem->inputs[(size_t)h * 64u + (size_t)b] = (uint8_t)((h * 131u + (uint32_t)b * 17u + 0x5Au) & 0xFFu);

    p1_proof_t *pf = (p1_proof_t *)calloc(1, sizeof(p1_proof_t));
    p1_timings_t tm;
    int n_q = P1_DEFAULT_Q;
    int pow_b = 0; /* PoW nonce is always 8 B regardless of pow_bits */

    p1_prove(&pool, mem, n_q, pow_b, NULL, NULL, pf, &tm);
    int verr = 0;
    if (!p1_verify(pf, &verr)) { fprintf(stderr, "p1_verify FAILED err=%d\n", verr); return 1; }

    /* ---- 1. EXACT CURRENT 64-CAP WIRE BREAKDOWN ---- */
    size_t b_root0     = 32;
    size_t b_fri_roots = sizeof(pf->fri_roots);
    size_t b_f_final   = sizeof(pf->F_final);
    size_t b_pow       = 8;
    size_t b_framing   = 0; /* current p1_proof_wire_bytes omits framing; n_queries/pow_bits would be +8 B */
    size_t b_q_idx     = (size_t)n_q * 4u;

    size_t b_zc   = sizeof(pf->zc_q0) * 3u + sizeof(pf->X_claim) * 2u;
    size_t b_rs   = sizeof(pf->s_partial);
    size_t b_wsc  = sizeof(pf->wsc_s0) * 3u + sizeof(pf->t_claim);
    size_t b_fsc  = sizeof(pf->fsc_s0) * 3u;
    size_t b_sc_total = b_zc + b_rs + b_wsc + b_fsc;

    size_t b_leaf0_vals = (size_t)n_q * (P1_N_CHUNKS * 256u);
    size_t b_path0_cap  = 64u * 32u;
    size_t b_path0_raw  = (size_t)n_q * (size_t)(LOG_RS - 1 - 6) * 32u;
    size_t b_path0_tot  = b_path0_cap + b_path0_raw;

    size_t b_fri_vals_layer[FRI_COMMIT_ROUNDS], b_fri_paths_layer[FRI_COMMIT_ROUNDS];
    size_t b_fri_vals_tot = 0, b_fri_paths_tot = 0;
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
        int d = P1_FRI_DEPTH[r] - 6; if (d < 0) d = 0;
        b_fri_vals_layer[r]  = (size_t)n_q * 4u * sizeof(p1_fe_t);
        b_fri_paths_layer[r] = 64u * 32u + (size_t)n_q * (size_t)d * 32u;
        b_fri_vals_tot  += b_fri_vals_layer[r];
        b_fri_paths_tot += b_fri_paths_layer[r];
    }

    size_t sum_cap = b_root0 + b_fri_roots + b_f_final + b_pow + b_q_idx
                   + b_sc_total + b_leaf0_vals + b_path0_tot + b_fri_vals_tot + b_fri_paths_tot;
    size_t ref_cap = p1_proof_wire_bytes(pf);

    /* ---- 2. EXACT DEDUPLICATED MULTIPROOF BREAKDOWN (on real FS query indices!) ---- */
    uint32_t q_idx0[MAX_QUERIES], q_idx_fri[FRI_COMMIT_ROUNDS][MAX_QUERIES];
    for (int q = 0; q < n_q; q++) {
        uint32_t l0 = pf->queries[q].leaf_idx0;
        q_idx0[q] = l0;
        uint32_t cur = l0;
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = cur >> 2;
            q_idx_fri[r][q] = grp;
            cur = grp;
        }
    }
    uint32_t u0 = 0, a0 = 0;
    count_dedup_mproof(q_idx0, n_q, LOG_RS - 1, &u0, &a0);
    uint32_t uf[FRI_COMMIT_ROUNDS], af[FRI_COMMIT_ROUNDS];
    size_t d_fri_vals = 0, d_fri_paths = 0;
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
        count_dedup_mproof(q_idx_fri[r], n_q, P1_FRI_DEPTH[r], &uf[r], &af[r]);
        d_fri_vals  += (size_t)uf[r] * 4u * sizeof(p1_fe_t);
        d_fri_paths += (size_t)af[r] * 32u;
    }
    size_t d_leaf0_vals = (size_t)u0 * (P1_N_CHUNKS * 256u);
    size_t d_path0      = (size_t)a0 * 32u;
    /* Drop redundant wsc_s1, fsc_s1 and FS-derived q_idx; add 8B framing (n_queries, pow_bits) */
    size_t d_wsc = sizeof(pf->wsc_s0) * 2u + sizeof(pf->t_claim);
    size_t d_fsc = sizeof(pf->fsc_s0) * 2u;
    size_t d_sc_total = b_zc + b_rs + d_wsc + d_fsc;
    size_t d_total = b_root0 + b_fri_roots + b_f_final + b_pow + 8u
                   + d_sc_total + d_leaf0_vals + d_path0 + d_fri_vals + d_fri_paths;

    printf("==================================================================================\n");
    printf("PHASE 1 EXACT BYTE BREAKDOWN | %s | N_H=%u | LOG_RS=%d | CHUNKS=%d | Q=%d\n",
           P1_MODE_STR, N_HASHES, LOG_RS, P1_N_CHUNKS, n_q);
    printf("  Verify=PASS | Reconcile(sum==p1_proof_wire_bytes): %zu == %zu (%s)\n",
           sum_cap, ref_cap, (sum_cap == ref_cap) ? "EXACT" : "MISMATCH");
    printf("----------------------------------------------------------------------------------\n");
    printf("  [A] CURRENT 64-CAP WIRE FORMAT (Total = %zu B = %.2f KiB)\n", sum_cap, sum_cap / 1024.0);
    printf("      1. Initial oracle values (leaf0)     : %7zu B (%5.1f%%)  [%d q x %u B]\n",
           b_leaf0_vals, 100.0 * b_leaf0_vals / sum_cap, n_q, P1_N_CHUNKS * 256u);
    printf("      2. Initial Merkle paths (+2KB cap)   : %7zu B (%5.1f%%)  [cap=%zu + %d x %d x 32]\n",
           b_path0_tot, 100.0 * b_path0_tot / sum_cap, b_path0_cap, n_q, LOG_RS - 1 - 6);
    printf("      3. FRI oracle values (4 layers)      : %7zu B (%5.1f%%)  [%d q x 4 x 4 x %zu B]\n",
           b_fri_vals_tot, 100.0 * b_fri_vals_tot / sum_cap, n_q, sizeof(p1_fe_t));
    printf("      4. FRI Merkle paths (+8KB caps)      : %7zu B (%5.1f%%)  [depths=%d,%d,%d,%d]\n",
           b_fri_paths_tot, 100.0 * b_fri_paths_tot / sum_cap,
           P1_FRI_DEPTH[0], P1_FRI_DEPTH[1], P1_FRI_DEPTH[2], P1_FRI_DEPTH[3]);
    printf("      5. Sumcheck + Ring-Switching         : %7zu B (%5.1f%%)  [ZC=%zu RS=%zu WSC=%zu FSC=%zu]\n",
           b_sc_total, 100.0 * b_sc_total / sum_cap, b_zc, b_rs, b_wsc, b_fsc);
    printf("      6. Roots + F_final + PoW + q_idx     : %7zu B (%5.1f%%)  [roots=%zu F_fin=%zu pow=%zu idx=%zu]\n",
           b_root0 + b_fri_roots + b_f_final + b_pow + b_q_idx,
           100.0 * (b_root0 + b_fri_roots + b_f_final + b_pow + b_q_idx) / sum_cap,
           b_root0 + b_fri_roots, b_f_final, b_pow, b_q_idx);
    printf("      >> SUMMARY SPLIT: Opened Values = %zu B (%.1f%%) | Merkle Paths = %zu B (%.1f%%) | SC+RS+Hdr = %zu B (%.1f%%)\n",
           b_leaf0_vals + b_fri_vals_tot, 100.0 * (b_leaf0_vals + b_fri_vals_tot) / sum_cap,
           b_path0_tot + b_fri_paths_tot, 100.0 * (b_path0_tot + b_fri_paths_tot) / sum_cap,
           b_sc_total + b_root0 + b_fri_roots + b_f_final + b_pow + b_q_idx,
           100.0 * (b_sc_total + b_root0 + b_fri_roots + b_f_final + b_pow + b_q_idx) / sum_cap);
    printf("----------------------------------------------------------------------------------\n");
    printf("  [B] CANONICAL DEDUP MULTIPROOF (Total = %zu B = %.2f KiB, saves %zu B = %.1f%%)\n",
           d_total, d_total / 1024.0, sum_cap - d_total, 100.0 * (sum_cap - d_total) / sum_cap);
    printf("      1. Initial oracle values (leaf0)     : %7zu B (%5.1f%%)  [u0=%u/%d x %u B]\n",
           d_leaf0_vals, 100.0 * d_leaf0_vals / d_total, u0, n_q, P1_N_CHUNKS * 256u);
    printf("      2. Initial Merkle multiproof         : %7zu B (%5.1f%%)  [a0=%u x 32 B]\n",
           d_path0, 100.0 * d_path0 / d_total, a0);
    printf("      3. FRI oracle values (dedup 4 lyrs)  : %7zu B (%5.1f%%)\n",
           d_fri_vals, 100.0 * d_fri_vals / d_total);
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
        printf("         - FRI L%d (depth=%2d, leaves=%5u): u=%3u (%6zu B), auth=%4u (%6zu B)\n",
               r, P1_FRI_DEPTH[r], P1_FRI_N_LEAVES[r],
               uf[r], (size_t)uf[r] * 4u * sizeof(p1_fe_t), af[r], (size_t)af[r] * 32u);
    }
    printf("      4. FRI Merkle multiproof (4 lyrs)    : %7zu B (%5.1f%%)  [sum_auth=%u x 32 B]\n",
           d_fri_paths, 100.0 * d_fri_paths / d_total, af[0]+af[1]+af[2]+af[3]);
    printf("      5. Sumcheck + Ring-Switching (no s1) : %7zu B (%5.1f%%)  [ZC=%zu RS=%zu WSC=%zu FSC=%zu]\n",
           d_sc_total, 100.0 * d_sc_total / d_total, b_zc, b_rs, d_wsc, d_fsc);
    printf("      6. Roots + F_final + PoW + 8B frame  : %7zu B (%5.1f%%)  [roots=%zu F_fin=%zu pow=8 hdr=8]\n",
           b_root0 + b_fri_roots + b_f_final + b_pow + 8u,
           100.0 * (b_root0 + b_fri_roots + b_f_final + b_pow + 8u) / d_total,
           b_root0 + b_fri_roots, b_f_final);
    printf("      >> SUMMARY SPLIT: Opened Values = %zu B (%.1f%%) | Merkle Paths = %zu B (%.1f%%) | SC+RS+Hdr = %zu B (%.1f%%)\n",
           d_leaf0_vals + d_fri_vals, 100.0 * (d_leaf0_vals + d_fri_vals) / d_total,
           d_path0 + d_fri_paths, 100.0 * (d_path0 + d_fri_paths) / d_total,
           d_sc_total + b_root0 + b_fri_roots + b_f_final + b_pow + 8u,
           100.0 * (d_sc_total + b_root0 + b_fri_roots + b_f_final + b_pow + 8u) / d_total);
    printf("==================================================================================\n\n");

    free(pf); p1_mem_free(mem); free(mem);
    return 0;
}
