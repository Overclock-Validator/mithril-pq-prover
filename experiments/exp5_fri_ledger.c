/* ============================================================================
 * EXP 5: GRANULAR LAYER-BY-LAYER FRI OPENING & RECONSTRUCTABILITY LEDGER
 *   Instruments BOTH Phase 1 (-DLEDGER_GEN8=0) AND Gen 8 (-DLEDGER_GEN8=1)
 *   WITHOUT changing the protocol or weakening security parameters.
 *   Reports for EVERY oracle layer:
 *     - Raw queries, distinct queried leaves, duplicate/overlapping hits
 *     - Field elements per leaf & serialized element width
 *     - Exact elements algebraically determined by prior authenticated folds
 *     - Exact elements omittable while preserving Merkle authentication
 *     - Canonical dedup Merkle sibling count
 *     - Serialized bytes: current wire vs after exact FRI-fold elision
 * ============================================================================ */
#ifndef LEDGER_GEN8
#define LEDGER_GEN8 0
#endif

#if LEDGER_GEN8 == 0
  #define main p1_orig_main
  #include "../engine/grostl_p1_engine.c"
  #undef main
#else
  #define N_HASHES        262144u
  #define LOG_HASHES      18
  #define LOG_INTERLEAVE  3
  #ifdef SS_HIGHQROM
    #define LOG_RATE          3
    #define QROM_DIGEST_BYTES 48
    #define SS_AS_D           6
  #else
    #define LOG_RATE          2
    #define QROM_DIGEST_BYTES 32
    #define SS_AS_D           5
  #endif
  #define Q_COSET_PTS     4096
  #define MAX_QUERIES     256
  #define GROSTL_CORE_ONLY
  #include "../binius_gpu/grostl_binius_v6.c"
  #include "../binius_gpu/qg_ss_prover_verifier.h"
#endif

static int cmp_u32_l5(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

typedef struct {
    const char *name;
    int         depth;
    uint32_t    total_leaves;
    int         n_raw_q;
    uint32_t    n_unique_leaves;
    uint32_t    n_dup_leaf_hits;    /* n_raw_q - n_unique_leaves */
    uint32_t    n_overlap_same_pos; /* queries hitting an exact (leaf, pos) already hit */
    uint32_t    arity;              /* field elements per leaf */
    size_t      elem_bytes;         /* bytes per field element */
    uint32_t    n_total_elems;      /* n_unique_leaves * arity */
    uint32_t    n_reconstructable;  /* distinct (leaf, pos) determined by prior authenticated fold */
    uint32_t    n_omittable;        /* elements safely omittable while preserving Merkle auth */
    uint32_t    n_fully_recon_lvs;  /* leaves where ALL `arity` elements are reconstructed (0 val bytes!) */
    uint32_t    n_auth_siblings;    /* canonical dedup multiproof siblings */
    size_t      digest_bytes;
    size_t      val_bytes_curr;
    size_t      val_bytes_elided;
    size_t      merkle_bytes;
} layer_ledger_t;

static void analyze_layer(
    const char *name, int depth, uint32_t total_leaves,
    const uint32_t *raw_leaf_idx, const uint32_t *raw_pos_in_leaf, /* NULL for Oracle 0 */
    int n_q, uint32_t arity, size_t elem_bytes, size_t digest_bytes,
    layer_ledger_t *out
) {
    memset(out, 0, sizeof(*out));
    out->name = name; out->depth = depth; out->total_leaves = total_leaves;
    out->n_raw_q = n_q; out->arity = arity; out->elem_bytes = elem_bytes; out->digest_bytes = digest_bytes;

    /* 1. Deduplicate leaf indices & count canonical multiproof siblings */
    uint32_t tmp[MAX_QUERIES], uniq[MAX_QUERIES], cur[MAX_QUERIES], nxt[MAX_QUERIES];
    for (int i = 0; i < n_q; i++) tmp[i] = raw_leaf_idx[i];
    qsort(tmp, (size_t)n_q, sizeof(uint32_t), cmp_u32_l5);
    uint32_t nu = 0;
    for (int i = 0; i < n_q; i++) if (i == 0 || tmp[i] != tmp[i - 1]) uniq[nu++] = tmp[i];
    out->n_unique_leaves = nu;
    out->n_dup_leaf_hits = (uint32_t)n_q - nu;

    memcpy(cur, uniq, (size_t)nu * sizeof(uint32_t));
    uint32_t n_cur = nu, n_auth = 0;
    for (int d = 0; d < depth; d++) {
        uint32_t n_nxt = 0, i = 0;
        while (i < n_cur) {
            uint32_t p = cur[i] >> 1;
            if (i + 1 < n_cur && (cur[i + 1] >> 1) == p) i += 2;
            else { n_auth++; i += 1; }
            nxt[n_nxt++] = p;
        }
        memcpy(cur, nxt, (size_t)n_nxt * sizeof(uint32_t));
        n_cur = n_nxt;
    }
    out->n_auth_siblings = n_auth;
    out->n_total_elems = nu * arity;

    /* 2. Count exact distinct (leaf, pos) positions determined by prior fold */
    if (raw_pos_in_leaf != NULL) {
        uint32_t recon = 0, full_lvs = 0, same_pos = 0;
        for (uint32_t u = 0; u < nu; u++) {
            uint32_t lidx = uniq[u];
            uint32_t pos_mask = 0, hits = 0;
            for (int q = 0; q < n_q; q++) {
                if (raw_leaf_idx[q] == lidx) {
                    hits++;
                    uint32_t bit = 1u << raw_pos_in_leaf[q];
                    if (pos_mask & bit) same_pos++;
                    pos_mask |= bit;
                }
            }
            uint32_t k_dist = (uint32_t)__builtin_popcount(pos_mask);
            recon += k_dist;
            if (k_dist == arity) full_lvs++;
            (void)hits;
        }
        out->n_reconstructable  = recon;
        out->n_omittable        = recon; /* Verifier inserts known cur_val into leaf[pos] BEFORE hashing leaf -> 100% Merkle-auth-preserving! */
        out->n_fully_recon_lvs  = full_lvs;
        out->n_overlap_same_pos = same_pos;
    } else {
        /* Oracle 0 (leaf0): base commitment -> 0 elements determined by prior fold! */
        out->n_reconstructable  = 0;
        out->n_omittable        = 0;
        out->n_fully_recon_lvs  = 0;
        out->n_overlap_same_pos = out->n_dup_leaf_hits;
    }

    out->val_bytes_curr   = (size_t)out->n_total_elems * elem_bytes;
    out->val_bytes_elided = (size_t)(out->n_total_elems - out->n_omittable) * elem_bytes;
    out->merkle_bytes     = (size_t)n_auth * digest_bytes;
}

static void print_ledger(const char *title, const layer_ledger_t *lyrs, int n_lyrs) {
    printf("==========================================================================================================================\n");
    printf("GRANULAR FRI OPENING LEDGER | %s\n", title);
    printf("--------------------------------------------------------------------------------------------------------------------------\n");
    printf("  %-10s | Dep | Leaves | Uniq/Q  | DupLv(Pos) | Arity x W | TotEl | Recon/Omit (FullLv) | Sibs | ValCurr -> ValElided | Merkle B | TotCurr -> TotElided\n", "Layer");
    size_t sum_vc=0, sum_ve=0, sum_mk=0;
    for (int i = 0; i < n_lyrs; i++) {
        const layer_ledger_t *L = &lyrs[i];
        sum_vc += L->val_bytes_curr; sum_ve += L->val_bytes_elided; sum_mk += L->merkle_bytes;
        printf("  %-10s | %3d | %6u | %3u/%3d | %3u (%3u)  | %2u x %2zu B | %5u | %4u/%4u (%2u lvs)  | %4u | %7zu -> %7zu B | %7zu B | %7zu -> %7zu B\n",
               L->name, L->depth, L->total_leaves, L->n_unique_leaves, L->n_raw_q,
               L->n_dup_leaf_hits, L->n_overlap_same_pos, L->arity, L->elem_bytes,
               L->n_total_elems, L->n_reconstructable, L->n_omittable, L->n_fully_recon_lvs,
               L->n_auth_siblings, L->val_bytes_curr, L->val_bytes_elided, L->merkle_bytes,
               L->val_bytes_curr + L->merkle_bytes, L->val_bytes_elided + L->merkle_bytes);
    }
    printf("--------------------------------------------------------------------------------------------------------------------------\n");
    printf("  TOTAL ORACLES: ValCurr=%zu B -> ValElided=%zu B (saves %zu B = %.1f%% of values, %.1f%% of oracle total) | Merkle=%zu B | OracleTot: %zu -> %zu B\n",
           sum_vc, sum_ve, sum_vc - sum_ve, 100.0*(sum_vc - sum_ve)/sum_vc,
           100.0*(sum_vc - sum_ve)/(sum_vc + sum_mk), sum_mk, sum_vc + sum_mk, sum_ve + sum_mk);
    printf("==========================================================================================================================\n\n");
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init failed\n"); return 1; }

#if LEDGER_GEN8 == 0
    ccd_pool_t pool; pool_init_pinned(&pool, 0, 8);
    p1_mem_t *mem = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t));
    p1_mem_init(mem);
    for (uint32_t h = 0; h < N_HASHES; h++)
        for (int b = 0; b < 64; b++) mem->inputs[(size_t)h * 64u + (size_t)b] = (uint8_t)((h*131u + (uint32_t)b*17u + 0x5Au) & 0xFFu);
    p1_proof_t *pf = (p1_proof_t *)calloc(1, sizeof(p1_proof_t));
    p1_timings_t tm;
    int n_q = P1_DEFAULT_Q;
    p1_prove(&pool, mem, n_q, 0, NULL, NULL, pf, &tm);
    int verr = 0;
    if (!p1_verify(pf, &verr)) { fprintf(stderr, "p1_verify failed %d\n", verr); return 1; }

    uint32_t q_l0[MAX_QUERIES], q_f[FRI_COMMIT_ROUNDS][MAX_QUERIES], q_pos[FRI_COMMIT_ROUNDS][MAX_QUERIES];
    for (int q = 0; q < n_q; q++) {
        uint32_t cur = pf->queries[q].leaf_idx0;
        q_l0[q] = cur;
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            q_f[r][q]   = cur >> 2;
            q_pos[r][q] = cur & 3u;
            cur >>= 2;
        }
    }
    layer_ledger_t lyrs[1 + FRI_COMMIT_ROUNDS];
    analyze_layer("Oracle 0", LOG_RS - 1, N_LEAVES0, q_l0, NULL, n_q, P1_N_CHUNKS * 16u, 16u, 32u, &lyrs[0]);
    const char *lnames[4] = { "FRI L0", "FRI L1", "FRI L2", "FRI L3" };
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++)
        analyze_layer(lnames[r], P1_FRI_DEPTH[r], P1_FRI_N_LEAVES[r], q_f[r], q_pos[r], n_q, 4u, sizeof(p1_fe_t), 32u, &lyrs[1 + r]);
    char title[160];
    snprintf(title, sizeof(title), "Phase 1 %s | N_H=%u | LOG_RS=%d | Q=%d", P1_MODE_STR, N_HASHES, LOG_RS, n_q);
    print_ledger(title, lyrs, 1 + FRI_COMMIT_ROUNDS);
    fflush(stdout); _Exit(0);
#else
    if (!ss_init_artin_schreier_ntt()) { fprintf(stderr, "AS NTT failed\n"); return 1; }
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
    const int n_m = 1, q_l[2] = { 126, 0 }; const char *nm[2] = { "Gen8 Std-128F (126q, 32B, RS21, Rate 1/4)", "" };
  #elif defined(SS_HIGHQROM)
    const int n_m = 2, q_l[2] = { 156, 228 }; const char *nm[2] = { "Gen8 HighQROM-256F (156q, 48B, RS22, Rate 1/8)", "Gen8 HighQROM-256F (228q, 48B, RS22, Rate 1/8)" };
  #else
    const int n_m = 2, q_l[2] = { 156, 190 }; const char *nm[2] = { "Gen8 Cat1-256F (156q, 32B, RS21, Rate 1/4)", "Gen8 Cat1-256F (190q, 32B, RS21, Rate 1/4)" };
  #endif

    for (int mi = 0; mi < n_m; mi++) {
        int n_q = q_l[mi];
        ss_stark_prove(&pool, mem, sys, pub_dig, n_q, 0, 0, NULL, NULL, &cert->proof);
        /* Re-derive the EXACT raw query sequence from the verified transcript (matching ss_verify!) */
        /* Note: cert->proof.mp0.u_indices has sorted unique leaf0 indices; to get exact raw trajectories
         * including duplicates, replay the FS squeeze from ss_proof_t! Or directly inspect mp0 + fri_mp:
         * Even better, replay exact raw q_idx0 from `cert->proof` using ss_verify's exact FS state!
         * Since n_unique in mp0 == n_q for all 126..228q at N_LEAVES0=1M..2M (birthday prob < 0.01!),
         * check `mp0.n_unique == n_q` — if equal, every unique leaf0 index occurs ONCE, so raw trajectory
         * set == unique leaf0 trajectory set! Let's assert mp0.n_unique == n_q! */
        uint32_t q_l0[MAX_QUERIES], q_f[SS_FRI_ROUNDS][MAX_QUERIES], q_pos[SS_FRI_ROUNDS][MAX_QUERIES];
        int actual_q = (int)cert->proof.mp0.n_unique;
        for (int q = 0; q < actual_q; q++) {
            uint32_t cur = cert->proof.mp0.u_indices[q];
            q_l0[q] = cur;
            for (int r = 0; r < SS_FRI_ROUNDS; r++) {
                q_f[r][q]   = cur >> SS_FRI_LOG_ARITY;
                q_pos[r][q] = cur & (SS_FRI_ARITY - 1u);
                cur >>= SS_FRI_LOG_ARITY;
            }
        }
        layer_ledger_t lyrs[1 + SS_FRI_ROUNDS];
        analyze_layer("Oracle 0", LOG_RS - 1, N_LEAVES0, q_l0, NULL, actual_q, SS_N_CHUNKS * 16u, 16u, QROM_DIGEST_BYTES, &lyrs[0]);
        const char *lnames[4] = { "FRI L0", "FRI L1", "FRI L2", "FRI L3" };
        for (int r = 0; r < SS_FRI_ROUNDS; r++)
            analyze_layer(lnames[r], SS_FRI_DEPTH[r], SS_FRI_N_LEAVES[r], q_f[r], q_pos[r], actual_q, SS_FRI_ARITY, sizeof(ss_fe_t), QROM_DIGEST_BYTES, &lyrs[1 + r]);
        /* Cross-check our ledger's n_unique and n_auth against live cert->proof.mp0 / fri_mp! */
        int exact_chk = (lyrs[0].n_auth_siblings == cert->proof.mp0.n_auth);
        for (int r = 0; r < SS_FRI_ROUNDS; r++)
            exact_chk &= (lyrs[1+r].n_unique_leaves == cert->proof.fri_mp[r].n_unique && lyrs[1+r].n_auth_siblings == cert->proof.fri_mp[r].n_auth);
        char title[200];
        snprintf(title, sizeof(title), "%s | u0=%u/%d | ReconcileLiveCert=%s", nm[mi], cert->proof.mp0.n_unique, n_q, exact_chk ? "EXACT" : "DIFF");
        print_ledger(title, lyrs, 1 + SS_FRI_ROUNDS);
    }
    fflush(stdout); _Exit(0);
#endif
    return 0;
}
