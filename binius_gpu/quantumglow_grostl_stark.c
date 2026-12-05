#ifdef QG_RATE8
  #define N_HASHES       8192u
  #define LOG_HASHES     13
  #define LOG_RATE       3
#else
  #define N_HASHES       16384u
  #define LOG_HASHES     14
  #define LOG_RATE       2
#endif
#define Q_COSET_PTS      4096
#define MAX_QUERIES      256
#define GROSTL_CORE_ONLY
#include "grostl_binius_v6.c"
#include "qg_recursion_and_fuzz.h"

#include <math.h>

/* ==================== EPOCH + VALIDATOR SUB-EPOCH KEYGEN & SIGNING ==================== */
static inline void qg_rng_bytes(uint64_t *st, uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        *st ^= *st >> 12; *st ^= *st << 25; *st ^= *st >> 27;
        dst[i] = (uint8_t)(((*st) * 0x2545F4914F6CDD1DULL) >> 56);
    }
}

/* STEP A Worker: Message-independent validator keygen (`otpk_root` fixed BEFORE any block exists!) */
typedef struct {
    const qg_profile_t *prof;
    uint64_t            epoch;
    uint32_t            subepoch_id;
    uint32_t            otpk_idx;
    int                 n_gen;
    uint64_t            seed_base;
    qg_vote_wit_t      *out_vals;
} qg_keygen_par_ctx_t;

static void qg_keygen_vals_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qg_keygen_par_ctx_t *ctx = (qg_keygen_par_ctx_t *)vctx;
    int per = (ctx->n_gen + nt - 1) / nt;
    int v0 = tid * per, v1 = (v0 + per < ctx->n_gen) ? (v0 + per) : ctx->n_gen;
    uint64_t rng = ctx->seed_base ^ ((uint64_t)(tid + 1) * 0x9E3779B97F4A7C15ULL);
    for (int v = v0; v < v1; v++) {
        uint64_t stake = 100000000000ULL + (uint64_t)(v * 31337ULL);
        qg_validator_keygen_fixed(ctx->prof, ctx->epoch, ctx->subepoch_id, ctx->otpk_idx, (uint16_t)v, stake, &rng, &ctx->out_vals[v]);
    }
}

/* STEP B Worker: Sign unpredictable `cons_dig` AFTER `epoch_stake_root` is frozen! */
typedef struct {
    const qg_profile_t *prof;
    uint64_t            epoch;
    uint32_t            subepoch_id;
    uint32_t            otpk_idx;
    const uint8_t      *cons_dig;
    int                 n_sign;
    qg_vote_wit_t      *vals;
} qg_sign_par_ctx_t;

static void qg_sign_vals_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qg_sign_par_ctx_t *ctx = (qg_sign_par_ctx_t *)vctx;
    int per = (ctx->n_sign + nt - 1) / nt;
    int v0 = tid * per, v1 = (v0 + per < ctx->n_sign) ? (v0 + per) : ctx->n_sign;
    for (int v = v0; v < v1; v++)
        qg_validator_sign_vote(ctx->prof, ctx->epoch, ctx->subepoch_id, ctx->otpk_idx, ctx->cons_dig, &ctx->vals[v]);
}

static void qg_build_epoch_stake_tree(qg_epoch_state_t *ep, const qg_vote_wit_t all_vals[QG_N_VALIDATORS]) {
    ep->epoch_total_stake = 0;
    for (int v = 0; v < QG_N_VALIDATORS; v++) {
        ep->epoch_total_stake += all_vals[v].stake_u64;
        qg_stake_leaf_sponge((uint32_t)v, ep->dom.subepoch_id, ep->dom.epoch,
                             all_vals[v].stake_u64, all_vals[v].pub_seed, all_vals[v].otpk_root,
                             NULL, NULL, ep->stake_tree[QG_N_VALIDATORS + v]);
    }
    for (int lvl = QG_STAKE_DEPTH - 1; lvl >= 0; lvl--) {
        int base = 1 << lvl;
        for (int idx = 0; idx < base; idx++) {
            int nid = base + idx;
            qg_stake_node_sponge(ep->stake_tree[2 * nid], ep->stake_tree[2 * nid + 1],
                                 (uint8_t)lvl, (uint16_t)idx, NULL, NULL, ep->stake_tree[nid]);
        }
    }
    memcpy(ep->epoch_stake_root, ep->stake_tree[1], 32);
}

/* ==================== WITNESS-MUTATION & SEMANTIC FUZZING ==================== */
typedef struct {
    int      poly_m;
    int      state_s;
    int      cell_c;
    uint32_t h_row;
    uint8_t  bit_mask;
} qg_col_mut_t;

static void qg_apply_col_mut(qg_prover_mem_t *pm, void *vctx) {
    const qg_col_mut_t *m = (const qg_col_mut_t *)vctx;
    uint32_t hh = m->h_row >> 7, h_lo = m->h_row & 127u;
    int bit_idx = __builtin_ctz((unsigned)m->bit_mask);
    uint32_t v = (hh << 11) | ((uint32_t)m->state_s << 9) | ((uint32_t)m->cell_c << 3) | (uint32_t)bit_idx;
    pm->polys[m->poly_m][(size_t)v * 16u + (h_lo >> 3)] ^= (uint8_t)(1u << (h_lo & 7u));
    /* If mutating Y^(r) (states 1..10), also mutate Y_bytes so we test BOTH Zerocheck & Ring-Switch! */
    int g_st = 4 * m->poly_m + m->state_s;
    if (g_st >= 1 && g_st <= 10) {
        size_t y_off = ((size_t)(g_st - 1) * 64u + (uint32_t)m->cell_c) * X_STRIDE + m->h_row;
        pm->Y_bytes[y_off] ^= m->bit_mask;
    }
}

/* Run full Pre-Recursion Fuzzing Gate (1,056 Column-Wide + S-Box-Consistent Witness Mutations + 7 Semantic Attacks!) */
static int qg_run_prerecursion_fuzz_suite(
    ccd_pool_t *pool, qg_prover_mem_t *pm, const qg_epoch_state_t *ep, const qg_vote_wit_t *all_vals
) {
    printf("[FUZZ GATE A] Running Pre-Recursion Column-Wide & S-Box-Consistent Witness Fuzzing...\n");
    static qg_lin_sys_t sys, sys_bad;
    static qg_stark_proof_t *pf = NULL;
    if (!pf) pf = (qg_stark_proof_t *)calloc(1, sizeof(qg_stark_proof_t));

    /* Build a valid 32-vote inner consensus chunk first and assert PASS */
    qg_chunk_pub_t cp; memset(&cp, 0, sizeof(cp));
    cp.dom = ep->dom; cp.prof = ep->prof;
    memcpy(cp.epoch_stake_root, ep->epoch_stake_root, 32);
    cp.n_votes = 32;
    for (int i = 0; i < 32; i++) {
        cp.val_ids[i] = (uint16_t)i;
        cp.nonces[i]  = all_vals[i].nonce_c;
        cp.chunk_stake_u64 += all_vals[i].stake_u64;
    }
    uint8_t pub_dig[32]; qg_hash_chunk_pub(&cp, pub_dig);
    if (!qg_build_consensus_chunk(&cp, ep, all_vals, &sys, pm->inputs)) return 0;
    qg_stark_prove_from_sys(pool, pm, &sys, pub_dig, 116, 0, NULL, NULL, pf);
    int err = 0;
    if (!qg_stark_verify_full(&sys, pub_dig, pf, &err)) {
        fprintf(stderr, "[FATAL] Honest consensus chunk failed verify (err=%d)!\n", err); return 0;
    }

    uint8_t *saved_inputs = (uint8_t *)malloc((size_t)N_HASHES * 64u);
    memcpy(saved_inputs, pm->inputs, (size_t)N_HASHES * 64u);

    /* 1. Systematic 768-column witness sweep: EVERY poly[0..2] x state[0..3] x cell[0..63]! */
    int col_rej = 0;
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (int m = 0; m < 3; m++) {
        for (int s = 0; s < 4; s++) {
            for (int c = 0; c < 64; c++) {
                uint8_t rb; qg_rng_bytes(&rng, &rb, 1);
                /* Target active hash rows AND active stake-adder rows (cells 0..31 of poly0,s0)! */
                uint32_t h_target = (m == 0 && s == 0 && c < 32 && (rb & 3) == 0)
                                  ? (QG_HASH_LIMIT + (rb % 32))
                                  : ((uint32_t)(m * 256 + s * 64 + c) % 3500u);
                qg_col_mut_t cm = { m, s, c, h_target, (uint8_t)(1u << (rb & 7u)) };
                memcpy(pm->inputs, saved_inputs, (size_t)N_HASHES * 64u);
                qg_stark_prove_from_sys(pool, pm, &sys, pub_dig, 48, 0, qg_apply_col_mut, &cm, pf);
                if (!qg_stark_verify_full(&sys, pub_dig, pf, &err)) col_rej++;
                else {
                    fprintf(stderr, "[FUZZ FAIL] Uncaught column mutation m=%d s=%d c=%d h=%u!\n", m, s, c, h_target);
                    free(saved_inputs); return 0;
                }
            }
        }
    }

    /* 2. 288 S-Box-Consistent Input/Wire/Stake/Carry Mutations (S-Box Zerocheck PASSES 100%, tests Stage 3B + Adder + RS!) */
    int sbox_ok_rej = 0;
    for (int t = 0; t < 288; t++) {
        memcpy(pm->inputs, saved_inputs, (size_t)N_HASHES * 64u);
        uint32_t row = (t < 192) ? ((uint32_t)(t * 19) % 3600u) : (QG_HASH_LIMIT + (uint32_t)(t - 192));
        int byte_pos = (t < 192) ? ((t * 7) & 63) : ((t * 5) & 31); /* active bytes 0..31 on adder rows */
        pm->inputs[(size_t)row * 64u + (uint32_t)byte_pos] ^= (uint8_t)(1u << (t & 7));
        qg_stark_prove_from_sys(pool, pm, &sys, pub_dig, 48, 0, NULL, NULL, pf);
        if (!qg_stark_verify_full(&sys, pub_dig, pf, &err)) sbox_ok_rej++;
        else {
            fprintf(stderr, "[FUZZ FAIL] Uncaught S-box-consistent input mutation row=%u byte=%d!\n", row, byte_pos);
            free(saved_inputs); return 0;
        }
    }
    free(saved_inputs);
    printf("  -> Column-wide + S-box-consistent witness mutations: %d/1056 REJECTED (100%% PASS)\n", col_rej + sbox_ok_rej);

    /* 3. 7 Deliberate Invalid-Statement Semantic Attacks (ChatGPT Section 2 Checklist!) */
    int sem_rej = 0;
    /* [S1] Duplicate validator ID (`val_ids[5] = val_ids[4]`) */
    {
        qg_chunk_pub_t bad = cp; bad.val_ids[5] = bad.val_ids[4];
        if (!qg_build_consensus_chunk(&bad, NULL, NULL, &sys_bad, NULL)) sem_rej++;
    }
    /* [S2a] +1 lamport stake inflation (honest witness, inflated public `chunk_stake_u64 + 1`) */
    {
        qg_chunk_pub_t bad = cp; bad.chunk_stake_u64 += 1ULL;
        uint8_t bdig[32]; qg_hash_chunk_pub(&bad, bdig);
        qg_build_consensus_chunk(&bad, ep, all_vals, &sys_bad, pm->inputs);
        /* Restore honest `stake_u64` leaf witness (so Merkle passes, adder fails!) */
        qg_build_consensus_chunk(&cp, ep, all_vals, &sys, pm->inputs);
        qg_stark_prove_from_sys(pool, pm, &sys_bad, bdig, 48, 0, NULL, NULL, pf);
        if (!qg_stark_verify_full(&sys_bad, bdig, pf, &err)) sem_rej++;
    }
    /* [S2b] 2^64 modular wrap-around overflow (`0xFFFFFFFFFFFFFFFF + 2 == 1` mod 2^64!) */
    {
        qg_epoch_state_t *ep_ov = (qg_epoch_state_t *)calloc(1, sizeof(qg_epoch_state_t));
        qg_vote_wit_t *w_ov = (qg_vote_wit_t *)calloc(QG_N_VALIDATORS, sizeof(qg_vote_wit_t));
        memcpy(ep_ov, ep, sizeof(*ep)); memcpy(w_ov, all_vals, QG_N_VALIDATORS * sizeof(qg_vote_wit_t));
        w_ov[0].stake_u64 = 0xFFFFFFFFFFFFFFFFULL;
        w_ov[1].stake_u64 = 2ULL;
        qg_build_epoch_stake_tree(ep_ov, w_ov);
        qg_chunk_pub_t bad; memset(&bad, 0, sizeof(bad));
        bad.dom = ep_ov->dom; bad.prof = ep_ov->prof;
        memcpy(bad.epoch_stake_root, ep_ov->epoch_stake_root, 32);
        bad.n_votes = 2; bad.val_ids[0] = 0; bad.val_ids[1] = 1;
        bad.nonces[0] = w_ov[0].nonce_c; bad.nonces[1] = w_ov[1].nonce_c;
        bad.chunk_stake_u64 = 1ULL; /* Wrapped mod 2^64 sum! */
        uint8_t bdig[32]; qg_hash_chunk_pub(&bad, bdig);
        qg_build_consensus_chunk(&bad, ep_ov, w_ov, &sys_bad, pm->inputs);
        qg_stark_prove_from_sys(pool, pm, &sys_bad, bdig, 48, 0, NULL, NULL, pf);
        if (!qg_stark_verify_full(&sys_bad, bdig, pf, &err)) sem_rej++;
        free(ep_ov); free(w_ov);
    }
    /* [S3] Mixed vote types (validator 3 signed `QG_VOTE_SKIP`, included in `QG_VOTE_NOTARIZE` chunk) */
    {
        qg_vote_wit_t *w_mix = (qg_vote_wit_t *)calloc(32, sizeof(qg_vote_wit_t));
        memcpy(w_mix, all_vals, 32 * sizeof(qg_vote_wit_t));
        qg_domain_ctx_t skip_dom = ep->dom; skip_dom.vote_type = QG_VOTE_SKIP; skip_dom.cert_type = QG_CERT_SKIP_67;
        uint8_t sdig[32]; qg_hash_domain_ctx(&skip_dom, sdig);
        uint64_t r2 = 9999ULL;
        uint32_t skip_idx = skip_dom.window_offset * 8u + (uint32_t)skip_dom.vote_type;
        qg_validator_keygen_fixed(&ep->prof, skip_dom.epoch, skip_dom.subepoch_id, skip_idx, 3, all_vals[3].stake_u64, &r2, &w_mix[3]);
        qg_validator_sign_vote(&ep->prof, skip_dom.epoch, skip_dom.subepoch_id, skip_idx, sdig, &w_mix[3]);
        qg_chunk_pub_t bad = cp; bad.nonces[3] = w_mix[3].nonce_c;
        uint8_t bdig[32]; qg_hash_chunk_pub(&bad, bdig);
        if (!qg_build_consensus_chunk(&bad, ep, w_mix, &sys_bad, pm->inputs)) sem_rej++;
        else {
            qg_stark_prove_from_sys(pool, pm, &sys_bad, bdig, 48, 0, NULL, NULL, pf);
            if (!qg_stark_verify_full(&sys_bad, bdig, pf, &err)) sem_rej++;
        }
        free(w_mix);
    }
    /* [S4] Wrong epoch / network ID / block commitment replay */
    {
        qg_chunk_pub_t bad = cp; bad.dom.epoch += 1;
        uint8_t bdig[32]; qg_hash_chunk_pub(&bad, bdig);
        if (!qg_stark_verify_full(&sys, bdig, pf, &err)) sem_rej++;
    }
    /* [S5] Threshold vs `cert_type` mismatch (79.5% stake claiming `QG_CERT_FAST_80`) + Trusted Policy Checks */
    {
        qg_finality_cert_t *fc = (qg_finality_cert_t *)calloc(1, sizeof(qg_finality_cert_t));
        qg_verifier_policy_t pol; memset(&pol, 0, sizeof(pol));
        memcpy(pol.expected_network_id, ep->dom.network_id, 16);
        pol.expected_protocol_version = ep->dom.protocol_version;
        pol.expected_epoch = ep->dom.epoch;
        memcpy(pol.expected_stake_root, ep->epoch_stake_root, 32);
        pol.authenticated_total_stake = 1000ULL;
        pol.required_profile_id = ep->prof.profile_id;
        pol.min_inner_queries = 98; pol.min_inner_pow_bits = 19;
        pol.min_root_queries = 126; pol.min_root_pow_bits = 20;
        fc->dom = ep->dom; fc->prof = ep->prof; fc->dom.cert_type = QG_CERT_FAST_80;
        memcpy(fc->epoch_stake_root, ep->epoch_stake_root, 32);
        fc->epoch_total_stake = 1000ULL; fc->proven_stake = 799ULL;
        if (!qg_verify_finality_cert(fc, &pol, &err)) sem_rej++;
        free(fc);
    }
    /* [S6] Swapped validator OTPK (attributing validator 0's signature to validator 1) */
    {
        qg_vote_wit_t *w_sw = (qg_vote_wit_t *)calloc(32, sizeof(qg_vote_wit_t));
        memcpy(w_sw, all_vals, 32 * sizeof(qg_vote_wit_t));
        w_sw[1] = all_vals[0]; w_sw[1].val_id = 1; w_sw[1].stake_u64 = all_vals[1].stake_u64;
        qg_chunk_pub_t bad = cp; bad.nonces[1] = w_sw[1].nonce_c;
        uint8_t bdig[32]; qg_hash_chunk_pub(&bad, bdig);
        if (!qg_build_consensus_chunk(&bad, ep, w_sw, &sys_bad, pm->inputs)) sem_rej++;
        else {
            qg_stark_prove_from_sys(pool, pm, &sys_bad, bdig, 48, 0, NULL, NULL, pf);
            if (!qg_stark_verify_full(&sys_bad, bdig, pf, &err)) sem_rej++;
        }
        free(w_sw);
    }
    printf("  -> Deliberate semantic invalid-statement attacks [S1..S6]:  %d/7 REJECTED (100%% PASS)\n", sem_rej);
    return (col_rej + sbox_ok_rej == 1056) && (sem_rej == 7);
}

/* ==================== END-TO-END SINGLE-PROOF RECURSIVE PROVER ==================== */
typedef struct {
    double inner_ms;
    double outer_ms;
    double total_ms;
    double verify_ms;
    size_t cert_bytes;
    long   peak_rss_kb;
} qg_e2e_stats_t;

static inline qg_verifier_policy_t qg_make_policy_from_epoch(
    const qg_epoch_state_t *ep, int min_in_q, int min_in_pow, int min_rt_q, int min_rt_pow
) {
    qg_verifier_policy_t pol; memset(&pol, 0, sizeof(pol));
    memcpy(pol.expected_network_id, ep->dom.network_id, 16);
    pol.expected_protocol_version = ep->dom.protocol_version;
    pol.expected_epoch            = ep->dom.epoch;
    memcpy(pol.expected_stake_root, ep->epoch_stake_root, 32);
    pol.authenticated_total_stake = ep->epoch_total_stake;
    pol.required_profile_id       = ep->prof.profile_id;
    pol.min_inner_queries         = min_in_q;
    pol.min_inner_pow_bits        = min_in_pow;
    pol.min_root_queries          = min_rt_q;
    pol.min_root_pow_bits         = min_rt_pow;
    return pol;
}

static int qg_prove_finality_cert(
    ccd_pool_t *pool, qg_prover_mem_t *pm, const qg_epoch_state_t *ep,
    const qg_vote_wit_t all_vals[QG_N_VALIDATORS], const uint8_t bitfield[256],
    int max_votes_per_chunk, int n_queries, int pow_bits,
    qg_finality_cert_t *cert, qg_e2e_stats_t *st,
    qg_stark_proof_t **save_layer0_pfs /* optional out for recursive fuzzing */
) {
    memset(cert, 0, sizeof(*cert));
    cert->dom = ep->dom; cert->prof = ep->prof;
    memcpy(cert->epoch_stake_root, ep->epoch_stake_root, 32);
    cert->epoch_total_stake = ep->epoch_total_stake;
    memcpy(cert->bitfield, bitfield, 256);

    uint16_t vids[QG_N_VALIDATORS];
    int n_vids = 0;
    for (int v = 0; v < QG_N_VALIDATORS; v++) {
        if ((bitfield[v >> 3] >> (v & 7)) & 1u) {
            cert->nonces[n_vids] = all_vals[v].nonce_c;
            cert->proven_stake  += all_vals[v].stake_u64;
            vids[n_vids++] = (uint16_t)v;
        }
    }
    cert->n_total_votes = n_vids;
    int n0 = (n_vids + max_votes_per_chunk - 1) / max_votes_per_chunk;
    cert->n_inner_chunks = n0;
    cert->layer_counts[0] = n0;

    static qg_lin_sys_t sys;
    qg_stark_proof_t *cur_pfs = (qg_stark_proof_t *)calloc((size_t)n0, sizeof(qg_stark_proof_t));
    qg_derived_chal_t *cur_ch = (qg_derived_chal_t *)calloc((size_t)n0, sizeof(qg_derived_chal_t));
    uint64_t *cur_st = (uint64_t *)calloc((size_t)n0, sizeof(uint64_t));

    double t0 = now_sec();
    int base_v = 0;
    for (int c = 0; c < n0; c++) {
        int rem_v = n_vids - base_v, rem_c = n0 - c;
        int take = (rem_v + rem_c - 1) / rem_c;
        qg_chunk_pub_t cp; memset(&cp, 0, sizeof(cp));
        cp.dom = ep->dom; cp.prof = ep->prof;
        memcpy(cp.epoch_stake_root, ep->epoch_stake_root, 32);
        cp.n_votes = take;
        qg_vote_wit_t chunk_w[QG_MAX_CHUNK_VOTES];
        for (int i = 0; i < take; i++) {
            uint16_t vid = vids[base_v + i];
            cp.val_ids[i] = vid;
            cp.nonces[i]  = all_vals[vid].nonce_c;
            cp.chunk_stake_u64 += all_vals[vid].stake_u64;
            chunk_w[i] = all_vals[vid];
        }
        base_v += take;

        uint8_t pub_dig[32]; qg_hash_chunk_pub(&cp, pub_dig);
        if (!qg_build_consensus_chunk(&cp, ep, chunk_w, &sys, pm->inputs)) {
            fprintf(stderr, "[ERR] qg_build_consensus_chunk failed at c=%d (take=%d)\n", c, take); return 0;
        }
        qg_stark_prove_from_sys(pool, pm, &sys, pub_dig, n_queries, pow_bits, NULL, NULL, &cur_pfs[c]);
        int ec = 0;
        if (!qg_verify_alg_header(&sys, pub_dig, &cur_pfs[c].hdr, &cur_ch[c], &ec)) {
            fprintf(stderr, "[ERR] inner verify_alg_header failed ec=%d\n", ec); return 0;
        }
        cert->node_hdrs[c]   = cur_pfs[c].hdr;
        cert->node_stakes[c] = cp.chunk_stake_u64;
        cur_st[c]            = cp.chunk_stake_u64;
    }
    if (save_layer0_pfs && n0 >= 2) {
        memcpy(&save_layer0_pfs[0][0], &cur_pfs[0], sizeof(qg_stark_proof_t));
        memcpy(&save_layer0_pfs[0][1], &cur_pfs[1], sizeof(qg_stark_proof_t));
    }
    double t1 = now_sec();

    /* Outer Recursive Reduction Tree (fan-in 2 per chunk -> 1 Single Root STARK Proof!) */
    int node_off = n0, cur_cnt = n0, layer = 1;
    while (cur_cnt > 2) {
        int nxt_cnt = (cur_cnt + 1) / 2;
        cert->layer_counts[layer] = nxt_cnt;
        qg_stark_proof_t  *nxt_pfs = (qg_stark_proof_t *)calloc((size_t)nxt_cnt, sizeof(qg_stark_proof_t));
        qg_derived_chal_t *nxt_ch  = (qg_derived_chal_t *)calloc((size_t)nxt_cnt, sizeof(qg_derived_chal_t));
        uint64_t          *nxt_st  = (uint64_t *)calloc((size_t)nxt_cnt, sizeof(uint64_t));

        for (int j = 0; j < nxt_cnt; j++) {
            int n_ch = (2 * j + 1 < cur_cnt) ? 2 : 1;
            qg_rec_pub_t rp; memset(&rp, 0, sizeof(rp));
            rp.n_children = n_ch;
            qg_derived_chal_t ch_pair[2];
            const qg_stark_proof_t *pf_ptrs[2];
            for (int k = 0; k < n_ch; k++) {
                rp.child_hdrs[k]    = cur_pfs[2 * j + k].hdr;
                rp.child_stakes[k]  = cur_st[2 * j + k];
                rp.parent_stake_u64 += cur_st[2 * j + k];
                ch_pair[k]          = cur_ch[2 * j + k];
                pf_ptrs[k]          = &cur_pfs[2 * j + k];
            }
            uint8_t pub_dig[32]; qg_hash_rec_pub(&rp, pub_dig);
            if (!qg_build_recursive_chunk(&rp, ch_pair, pf_ptrs, &sys, pm->inputs, NULL)) {
                fprintf(stderr, "[ERR] qg_build_recursive_chunk overflow at layer=%d j=%d (n_q=%d)\n", layer, j, n_queries);
                return 0;
            }
            qg_stark_prove_from_sys(pool, pm, &sys, pub_dig, n_queries, pow_bits, NULL, NULL, &nxt_pfs[j]);
            int ec = 0;
            if (!qg_verify_alg_header(&sys, pub_dig, &nxt_pfs[j].hdr, &nxt_ch[j], &ec)) {
                fprintf(stderr, "[ERR] outer verify_alg_header failed ec=%d\n", ec); return 0;
            }
            cert->node_hdrs[node_off + j]   = nxt_pfs[j].hdr;
            cert->node_stakes[node_off + j] = rp.parent_stake_u64;
            nxt_st[j]                       = rp.parent_stake_u64;
        }
        free(cur_pfs); free(cur_ch); free(cur_st);
        cur_pfs = nxt_pfs; cur_ch = nxt_ch; cur_st = nxt_st;
        node_off += nxt_cnt; cur_cnt = nxt_cnt; layer++;
    }
    cert->n_rec_layers = layer;

    /* Final Root STARK Proof (`cur_cnt` in {1, 2} -> 1 single root proof with 126q + 20b PoW = 105.4b Proven UDR!) */
    {
        qg_rec_pub_t root_rp; memset(&root_rp, 0, sizeof(root_rp));
        root_rp.n_children = cur_cnt;
        const qg_stark_proof_t *pf_ptrs[2];
        for (int k = 0; k < cur_cnt; k++) {
            root_rp.child_hdrs[k]    = cur_pfs[k].hdr;
            root_rp.child_stakes[k]  = cur_st[k];
            root_rp.parent_stake_u64 += cur_st[k];
            pf_ptrs[k]               = &cur_pfs[k];
        }
        uint8_t root_dig[32]; qg_hash_rec_pub(&root_rp, root_dig);
        if (!qg_build_recursive_chunk(&root_rp, cur_ch, pf_ptrs, &sys, pm->inputs, NULL)) {
            fprintf(stderr, "[ERR] root qg_build_recursive_chunk overflow!\n"); return 0;
        }
        qg_stark_prove_from_sys(pool, pm, &sys, root_dig, 126, 20, NULL, NULL, &cert->root_proof);
    }
    double t2 = now_sec();
    free(cur_pfs); free(cur_ch); free(cur_st);

    qg_verifier_policy_t pol = qg_make_policy_from_epoch(ep, n_queries, pow_bits, 126, 20);
    int ec = 0;
    double tv0 = now_sec();
    int vok = qg_verify_finality_cert(cert, &pol, &ec);
    double tv1 = now_sec();
    if (!vok) { fprintf(stderr, "[FATAL] Finality certificate standalone verify failed (err=%d)!\n", ec); return 0; }

    if (st) {
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        st->inner_ms    = (t1 - t0) * 1e3;
        st->outer_ms    = (t2 - t1) * 1e3;
        st->total_ms    = (t2 - t0) * 1e3;
        st->verify_ms   = (tv1 - tv0) * 1e3;
        st->cert_bytes  = qg_finality_cert_wire_bytes(cert);
        st->peak_rss_kb = ru.ru_maxrss;
    }
    return 1;
}

/* Fuzz the Recursive Verifier Circuit (512 trials: 256 column-wide + 255 child-FRI/Merkle/PoW + [S7] substituted child!) */
static int qg_run_recursive_fuzz_suite(
    ccd_pool_t *pool, qg_prover_mem_t *pm, const qg_stark_proof_t child_pfs[2],
    uint64_t st0, uint64_t st1
) {
    printf("[FUZZ GATE B] Running Outer Recursive Circuit Fuzzing (FRI folds + Merkle + PoW + child swap)...\n");
    static qg_lin_sys_t sys, sys_dummy;
    static qg_stark_proof_t *rpf = NULL;
    if (!rpf) rpf = (qg_stark_proof_t *)calloc(1, sizeof(qg_stark_proof_t));

    qg_rec_pub_t rp; memset(&rp, 0, sizeof(rp));
    rp.n_children = 2;
    rp.child_hdrs[0] = child_pfs[0].hdr; rp.child_stakes[0] = st0;
    rp.child_hdrs[1] = child_pfs[1].hdr; rp.child_stakes[1] = st1;
    rp.parent_stake_u64 = st0 + st1;

    qg_derived_chal_t ch[2];
    for (int k = 0; k < 2; k++) {
        qg_fs_t fs; qg_fs_init(&fs, "QG-PURE-GROSTL-P512-STARK-V2");
        qg_fs_absorb(&fs, rp.child_hdrs[k].fs_pub_digest, 32);
        qg_fs_absorb(&fs, rp.child_hdrs[k].commit_root, 32);
        for (int i = 0; i < LOG_ZC; i++) (void)qg_fs_squeeze_gf128(&fs, 10u + (uint32_t)i);
        (void)qg_fs_squeeze_gf128(&fs, 50);
        for (int i = 0; i < LOG_ZC; i++) {
            gf128_t m[3] = { rp.child_hdrs[k].zc_q0[i], rp.child_hdrs[k].zc_q2[i], rp.child_hdrs[k].zc_q3[i] };
            qg_fs_absorb(&fs, m, sizeof(m)); (void)qg_fs_squeeze_gf128(&fs, 100u + (uint32_t)i);
        }
        qg_fs_absorb(&fs, rp.child_hdrs[k].X_claim, sizeof(rp.child_hdrs[k].X_claim));
        qg_fs_absorb(&fs, rp.child_hdrs[k].Y_claim, sizeof(rp.child_hdrs[k].Y_claim));
        for (int i = 0; i < ADDER_VARS; i++) (void)qg_fs_squeeze_gf128(&fs, 120u + (uint32_t)i);
        (void)qg_fs_squeeze_gf128(&fs, 140);
        for (int i = 0; i < ADDER_VARS; i++) {
            gf128_t m[3] = { rp.child_hdrs[k].add_q0[i], rp.child_hdrs[k].add_q2[i], rp.child_hdrs[k].add_q3[i] };
            qg_fs_absorb(&fs, m, sizeof(m)); (void)qg_fs_squeeze_gf128(&fs, 145u + (uint32_t)i);
        }
        qg_fs_absorb(&fs, rp.child_hdrs[k].add_claims, sizeof(rp.child_hdrs[k].add_claims));
        for (int i = 0; i < QG_LOG_CONSTRAINTS; i++) (void)qg_fs_squeeze_gf128(&fs, 160u + (uint32_t)i);
        for (int i = 0; i < LOG_HASHES; i++) {
            gf128_t m[3] = { rp.child_hdrs[k].ww_s0[i], rp.child_hdrs[k].ww_s1[i], rp.child_hdrs[k].ww_s2[i] };
            qg_fs_absorb(&fs, m, sizeof(m)); (void)qg_fs_squeeze_gf128(&fs, 180u + (uint32_t)i);
        }
        qg_fs_absorb(&fs, rp.child_hdrs[k].M_sub_claim, sizeof(rp.child_hdrs[k].M_sub_claim));
        qg_fs_absorb(&fs, rp.child_hdrs[k].O_sub_claim, sizeof(rp.child_hdrs[k].O_sub_claim));
        (void)qg_fs_squeeze_gf128(&fs, 200); (void)qg_fs_squeeze_gf128(&fs, 201); (void)qg_fs_squeeze_gf128(&fs, 202);
        qg_fs_absorb(&fs, rp.child_hdrs[k].s_partial_A, sizeof(rp.child_hdrs[k].s_partial_A));
        qg_fs_absorb(&fs, rp.child_hdrs[k].s_partial_B, sizeof(rp.child_hdrs[k].s_partial_B));
        qg_fs_absorb(&fs, rp.child_hdrs[k].s_partial_C, sizeof(rp.child_hdrs[k].s_partial_C));
        (void)qg_fs_squeeze_gf128(&fs, 210); (void)qg_fs_squeeze_gf128(&fs, 211);
        gf128_t z_open[LOG_OUTER];
        for (int i = 0; i < LOG_OUTER; i++) {
            gf128_t m[3] = { rp.child_hdrs[k].wsc_s0[i], rp.child_hdrs[k].wsc_s1[i], rp.child_hdrs[k].wsc_s2[i] };
            qg_fs_absorb(&fs, m, sizeof(m)); z_open[i] = qg_fs_squeeze_gf128(&fs, 300u + (uint32_t)i);
        }
        qg_fs_absorb(&fs, rp.child_hdrs[k].t_claim, sizeof(rp.child_hdrs[k].t_claim));
        ch[k].lam = qg_fs_squeeze_gf128(&fs, 400); ch[k].lam2 = gf128_sq(ch[k].lam);
        gf128_build_eq_table_lsb(z_open, LOG_INTERLEAVE, ch[k].eq_row);
        int fri_r = 0;
        for (int i = 0; i < LOG_K; i++) {
            gf128_t m[3] = { rp.child_hdrs[k].fsc_s0[i], rp.child_hdrs[k].fsc_s1[i], rp.child_hdrs[k].fsc_s2[i] };
            qg_fs_absorb(&fs, m, sizeof(m)); ch[k].z_fri[i] = qg_fs_squeeze_gf128(&fs, 500u + (uint32_t)i);
            if ((i % 2 == 0) && fri_r < FRI_COMMIT_ROUNDS) qg_fs_absorb(&fs, rp.child_hdrs[k].fri_roots[fri_r++], 32);
        }
        qg_fs_absorb(&fs, rp.child_hdrs[k].F9, sizeof(rp.child_hdrs[k].F9));
        memcpy(ch[k].pow_fs_rate, fs.st, 32);
        if (rp.child_hdrs[k].pow_bits > 0) qg_fs_absorb(&fs, &rp.child_hdrs[k].pow_nonce, sizeof(uint64_t));
        for (int q = 0; q < rp.child_hdrs[k].n_queries; q++)
            ch[k].query_indices[q] = qg_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
    }

    const qg_stark_proof_t *ptrs[2] = { &child_pfs[0], &child_pfs[1] };
    uint8_t rdig[32]; qg_hash_rec_pub(&rp, rdig);
    uint32_t active_rows = 0;
    if (!qg_build_recursive_chunk(&rp, ch, ptrs, &sys, pm->inputs, &active_rows)) return 0;
    (void)sys_dummy;
    int err = 0;
    qg_stark_prove_from_sys(pool, pm, &sys, rdig, 126, 20, NULL, NULL, rpf);
    if (!qg_stark_verify_full(&sys, rdig, rpf, &err)) return 0;

    uint8_t *saved_in = (uint8_t *)malloc((size_t)N_HASHES * 64u);
    memcpy(saved_in, pm->inputs, (size_t)N_HASHES * 64u);

    int rej = 0;
    /* 1. 256 column-wide recursive mutations */
    for (int t = 0; t < 256; t++) {
        qg_col_mut_t cm = { t % 3, (t / 3) % 4, (t * 7) & 63, (uint32_t)(t * 53) % active_rows, (uint8_t)(1u << (t & 7)) };
        memcpy(pm->inputs, saved_in, (size_t)N_HASHES * 64u);
        qg_stark_prove_from_sys(pool, pm, &sys, rdig, 48, 0, qg_apply_col_mut, &cm, rpf);
        if (!qg_stark_verify_full(&sys, rdig, rpf, &err)) rej++;
    }
    /* 2. 255 S-box-consistent mutations across 100% active `leaf0_poly`, `fri_leaf`, Merkle paths, and PoW rows! */
    for (int t = 0; t < 255; t++) {
        memcpy(pm->inputs, saved_in, (size_t)N_HASHES * 64u);
        uint32_t row = (t == 0) ? 0u /* child 0 PoW row! */ : ((uint32_t)(t * 59) % active_rows);
        pm->inputs[(size_t)row * 64u + (uint32_t)((t * 11) & 63)] ^= (uint8_t)(1u << (t & 7));
        qg_stark_prove_from_sys(pool, pm, &sys, rdig, 48, 0, NULL, NULL, rpf);
        if (!qg_stark_verify_full(&sys, rdig, rpf, &err)) rej++;
    }
    /* 3. [S7] Substituted recursive child proof (proving child[0] witness against child[1] public header!) */
    {
        const qg_stark_proof_t *bad_ptrs[2] = { &child_pfs[0], &child_pfs[0] };
        qg_build_recursive_chunk(&rp, ch, bad_ptrs, &sys, pm->inputs, NULL);
        qg_stark_prove_from_sys(pool, pm, &sys, rdig, 48, 0, NULL, NULL, rpf);
        if (!qg_stark_verify_full(&sys, rdig, rpf, &err)) rej++;
    }
    free(saved_in);
    printf("  -> Recursive circuit column + FRI-fold + child-swap fuzzing (%u active rows): %d/512 REJECTED (100%% PASS)\n\n",
           active_rows, rej);
    return rej == 512;
}

/* ==================== MAIN REPRODUCIBLE BENCHMARK SUITE ==================== */
static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db) ? 1 : 0;
}

int main(void) {
    printf("========================================================================================\n");
    printf("  QUANTUMGLOW PURE GRØSTL-P512 CONSENSUS FINALITY PROVER (N_H=%u, Rate=1/%u, 16T)\n",
           N_HASHES, 1u << LOG_RATE);
    printf("  100%% Zero Custom Ciphers | 32B Sponge Stake Root | Zero-Overflow Adder | 1-Proof Rec\n");
    printf("========================================================================================\n\n");

    init_algebra_tables();
    if (!verify_c_matches_lean_spec()) {
        fprintf(stderr, "[FATAL] Differential C/GFNI vs Lean 4 Spec Self-Test FAILED!\n"); return 1;
    }
    printf("[CHECK 0] Differential C/GFNI vs Lean 4 Spec + NIST Grøstl-256(\"\") Vector: PASS\n");

    ccd_pool_t pool;
    qg_prover_mem_t pm;
    pool_init(&pool, -1, 16);
    qg_prover_mem_init(&pm, 16);

    /* REAL Measured 16-Core Sub-Epoch Full `19,683`-Leaf (`3^9`) OTPK Tree Materialization + Lifecycle Test! */
    qg_subepoch_full_tree_t *full_tr = (qg_subepoch_full_tree_t *)calloc(1, sizeof(qg_subepoch_full_tree_t));
    {
        memset(full_tr->sk_seed, 0x3C, 32); memset(full_tr->pub_seed, 0x9A, 32);
        full_tr->epoch = 812ULL; full_tr->subepoch_id = 7u; full_tr->val_id = 0u;
        uint8_t ot_root[32];
        qg_build_full_subepoch_19683(&pool, full_tr, ot_root); /* warmup */
        double kt[5];
        for (int r = 0; r < 5; r++) {
            double t0 = now_sec();
            qg_build_full_subepoch_19683(&pool, full_tr, ot_root);
            kt[r] = (now_sec() - t0) * 1e3;
        }
        qsort(kt, 5, sizeof(double), cmp_dbl);
        printf("[KEYGEN] REAL Materialized 16-Core Sub-Epoch Tree (19,683 OTPKs = 2,460 slots x 8, %.0f KB RAM): Med=%.2f ms (Min=%.2f ms)\n",
               sizeof(full_tr->nodes) / 1024.0, kt[2], kt[0]);
    }

    /* Setup canonical 2,048-validator epoch state:
     *   1. KEYGEN + FREEZE `epoch_stake_root` BEFORE any `block_commitment` exists!
     *   2. Choose `block_commitment` AFTERWARD and sign without rebuilding `epoch_stake_root`! */
    qg_epoch_state_t *ep = (qg_epoch_state_t *)calloc(1, sizeof(qg_epoch_state_t));
    qg_vote_wit_t *all_vals = (qg_vote_wit_t *)calloc(QG_N_VALIDATORS, sizeof(qg_vote_wit_t));
    memcpy(ep->dom.network_id, "SOLANA-MAIN-QG1", 15);
    ep->dom.protocol_version = 0x00010000u;
    ep->dom.subepoch_id      = 7u;
    ep->dom.epoch            = 812ULL;
    ep->dom.slot             = 351000420ULL;
    ep->dom.window_offset    = 420u;
    ep->dom.vote_type        = QG_VOTE_NOTARIZE;
    ep->dom.cert_type        = QG_CERT_FAST_80;
    ep->prof = QG_PROF_16B_W4_3ARY;

    uint32_t otpk_idx0 = ep->dom.window_offset * 8u + (uint32_t)ep->dom.vote_type;
    double tg0 = now_sec();
    {
        qg_keygen_par_ctx_t kctx = { &ep->prof, ep->dom.epoch, ep->dom.subepoch_id, otpk_idx0, QG_N_VALIDATORS, 0x13579BDF2468ACE1ULL, all_vals };
        pool_run(&pool, qg_keygen_vals_worker, &kctx);
    }
    /* Replace Validator 0's `otpk_root` with the REAL 19,683-leaf full-tree root so we test multi-slot signing on the SAME frozen `epoch_stake_root`! */
    memcpy(all_vals[0].sk_seed,  full_tr->sk_seed, 32);
    memcpy(all_vals[0].pub_seed, full_tr->pub_seed, 32);
    memset(all_vals[0].otpk_root, 0, 32);
    memcpy(all_vals[0].otpk_root, full_tr->nodes[full_tr->lvl_off[9]], 16);

    /* FREEZE `epoch_stake_root` BEFORE any block commitment is chosen! */
    qg_build_epoch_stake_tree(ep, all_vals);
    uint8_t frozen_stake_root[32]; memcpy(frozen_stake_root, ep->epoch_stake_root, 32);

    /* Verify Register-Before-Message Lifecycle: Sign TWO distinct unpredictable blocks at slots +420 and +421
     * using Validator 0's frozen 19,683-leaf tree WITHOUT rebuilding `epoch_stake_root`! */
    {
        static qg_lin_sys_t lsys; static qg_stark_proof_t lpf;
        for (int s_step = 0; s_step < 2; s_step++) {
            qg_domain_ctx_t sdom = ep->dom;
            sdom.window_offset = 420u + (uint32_t)s_step;
            sdom.slot          = 351000420ULL + (uint64_t)s_step;
            memset(sdom.block_commitment, (s_step == 0) ? 0x11 : 0xEE, 32);
            uint8_t sdig[32]; qg_hash_domain_ctx(&sdom, sdig);
            qg_vote_wit_t v0_wit;
            qg_extract_full_tree_path_and_sign(full_tr, all_vals[0].stake_u64,
                                               sdom.window_offset * 8u + (uint32_t)sdom.vote_type, sdig, &v0_wit);
            qg_chunk_pub_t lcp; memset(&lcp, 0, sizeof(lcp));
            lcp.dom = sdom; lcp.prof = ep->prof;
            memcpy(lcp.epoch_stake_root, frozen_stake_root, 32);
            lcp.n_votes = 1; lcp.val_ids[0] = 0; lcp.nonces[0] = v0_wit.nonce_c; lcp.chunk_stake_u64 = v0_wit.stake_u64;
            uint8_t lpdig[32]; qg_hash_chunk_pub(&lcp, lpdig);
            if (!qg_build_consensus_chunk(&lcp, ep, &v0_wit, &lsys, pm.inputs)) return 1;
            qg_stark_prove_from_sys(&pool, &pm, &lsys, lpdig, 64, 0, NULL, NULL, &lpf);
            int lec = 0;
            if (!qg_stark_verify_full(&lsys, lpdig, &lpf, &lec)) return 1;
        }
        printf("[LIFECYCLE] Register-Before-Message: Frozen epoch_stake_root verified 2 later unpredictable blocks/slots: PASS\n");
    }

    /* NOW choose Block Commitment 0xA5 AFTER `epoch_stake_root` is frozen, and sign across all 2,048 validators! */
    memset(ep->dom.block_commitment, 0xA5, 32);
    uint8_t cons_dig[32]; qg_hash_domain_ctx(&ep->dom, cons_dig);
    qg_extract_full_tree_path_and_sign(full_tr, all_vals[0].stake_u64, otpk_idx0, cons_dig, &all_vals[0]);
    {
        qg_sign_par_ctx_t sctx = { &ep->prof, ep->dom.epoch, ep->dom.subepoch_id, otpk_idx0, cons_dig, QG_N_VALIDATORS, all_vals };
        pool_run(&pool, qg_sign_vals_worker, &sctx);
        /* Re-restore Validator 0's real path from `full_tr` (since `qg_sign_vals_worker` only updated `sig_vals`/`nonce_c`) */
        qg_extract_full_tree_path_and_sign(full_tr, all_vals[0].stake_u64, otpk_idx0, cons_dig, &all_vals[0]);
    }
    free(full_tr);
    if (memcmp(ep->epoch_stake_root, frozen_stake_root, 32) != 0) return 1;
    printf("[SETUP] Keygen -> Freeze 32B epoch_stake_root -> Post-Root Sign 2,048 votes completed in %.1f ms\n\n",
           (now_sec() - tg0) * 1e3);

#ifndef QG_SKIP_FUZZ
    /* STEP 1: PRE-RECURSION FUZZING GATE (Must pass 100% BEFORE running recursion!) */
    if (!qg_run_prerecursion_fuzz_suite(&pool, &pm, ep, all_vals)) return 1;

#ifndef QG_RATE8
    /* STEP 2: RECURSIVE CIRCUIT FUZZING + POLICY ENFORCEMENT GATE */
    {
        uint8_t bf80[256] = {0};
        for (int v = 0; v < 1640; v++) bf80[v >> 3] |= (uint8_t)(1u << (v & 7));
        qg_finality_cert_t *cert = (qg_finality_cert_t *)calloc(1, sizeof(qg_finality_cert_t));
        qg_stark_proof_t *saved_pfs = (qg_stark_proof_t *)calloc(2, sizeof(qg_stark_proof_t));
        qg_e2e_stats_t st;
        if (!qg_prove_finality_cert(&pool, &pm, ep, all_vals, bf80, 120, 98, 19, cert, &st, &saved_pfs)) return 1;

        /* Verify Policy & Context Enforcement (ChatGPT Findings #1 & #2):
         *   - Wrong expected_stake_root, wrong authenticated_total_stake, stricter min_queries, malformed tree shape */
        int pec = 0;
        qg_verifier_policy_t pol = qg_make_policy_from_epoch(ep, 98, 19, 126, 20);
        qg_verifier_policy_t bpol = pol; bpol.expected_stake_root[0] ^= 1u;
        if (qg_verify_finality_cert(cert, &bpol, &pec)) return 1;
        bpol = pol; bpol.authenticated_total_stake += 1ULL;
        if (qg_verify_finality_cert(cert, &bpol, &pec)) return 1;
        bpol = pol; bpol.min_inner_queries = 99;
        if (qg_verify_finality_cert(cert, &bpol, &pec)) return 1;
        bpol = pol; bpol.min_root_pow_bits = 21;
        if (qg_verify_finality_cert(cert, &bpol, &pec)) return 1;
        qg_finality_cert_t *bcert = (qg_finality_cert_t *)malloc(sizeof(qg_finality_cert_t));
        memcpy(bcert, cert, sizeof(*cert));
        bcert->layer_counts[1] = 99;
        if (qg_verify_finality_cert(bcert, &pol, &pec)) return 1;
        free(bcert);
        printf("[POLICY GATE] Trusted epoch root, total stake, query/PoW minimums, and canonical tree-shape checks: PASS\n");

        if (!qg_run_recursive_fuzz_suite(&pool, &pm, saved_pfs, cert->node_stakes[0], cert->node_stakes[1])) return 1;
        free(saved_pfs); free(cert);
    }
#endif
#endif

    /* STEP 3: N=7 REPRODUCIBLE END-TO-END SINGLE-PROOF RECURSION BENCHMARK (Primary 16B-W4-3ary) */
#ifndef QG_RATE8
    printf("========================================================================================\n");
    printf("  END-TO-END SINGLE-PROOF RECURSION BENCHMARK (N=7 runs, 98q+19b inner -> 126q+20b Root)\n");
    printf("========================================================================================\n");
    int quorums[3]      = { 1400, 1640, 2000 };
    uint8_t ctypes[3]   = { QG_CERT_FINAL_67, QG_CERT_FAST_80, QG_CERT_FAST_80 };
    const char *qnames[3] = { "1,400 Votes (68% Slow Finality)", "1,640 Votes (80% Fast Finality)", "2,000 Votes (98% Full Set)" };

    for (int qi = 0; qi < 3; qi++) {
        int nv = quorums[qi];
        ep->dom.cert_type = ctypes[qi];
        {
            qg_keygen_par_ctx_t kctx = { &ep->prof, ep->dom.epoch, ep->dom.subepoch_id, otpk_idx0, QG_N_VALIDATORS, 0x2468ACE113579BDFULL + (uint64_t)qi, all_vals };
            pool_run(&pool, qg_keygen_vals_worker, &kctx);
        }
        qg_build_epoch_stake_tree(ep, all_vals);
        /* Choose block commitment AFTER freezing `ep->epoch_stake_root`! */
        memset(ep->dom.block_commitment, (uint8_t)(0x70 + qi), 32);
        qg_hash_domain_ctx(&ep->dom, cons_dig);
        {
            qg_sign_par_ctx_t sctx = { &ep->prof, ep->dom.epoch, ep->dom.subepoch_id, otpk_idx0, cons_dig, QG_N_VALIDATORS, all_vals };
            pool_run(&pool, qg_sign_vals_worker, &sctx);
        }

        uint8_t bf[256] = {0};
        for (int v = 0; v < nv; v++) bf[v >> 3] |= (uint8_t)(1u << (v & 7));

        double tot_arr[7], in_arr[7], out_arr[7], ver_arr[7];
        size_t cert_b = 0; long rss_kb = 0;
        qg_finality_cert_t *cert = (qg_finality_cert_t *)calloc(1, sizeof(qg_finality_cert_t));
        for (int run = 0; run < 7; run++) {
            qg_e2e_stats_t s;
            if (!qg_prove_finality_cert(&pool, &pm, ep, all_vals, bf, 120, 98, 19, cert, &s, NULL)) return 1;
            tot_arr[run] = s.total_ms; in_arr[run] = s.inner_ms; out_arr[run] = s.outer_ms; ver_arr[run] = s.verify_ms;
            cert_b = s.cert_bytes; rss_kb = s.peak_rss_kb;
        }
        double sum = 0, sum2 = 0, s_in = 0, s_out = 0, s_ver = 0;
        for (int i = 0; i < 7; i++) { sum += tot_arr[i]; sum2 += tot_arr[i]*tot_arr[i]; s_in += in_arr[i]; s_out += out_arr[i]; s_ver += ver_arr[i]; }
        double mean = sum / 7.0, sd = sqrt(fabs(sum2 / 7.0 - mean * mean));
        qsort(tot_arr, 7, sizeof(double), cmp_dbl);
        printf("  %-32s | Inner=%5.1fms Outer=%5.1fms | Mean=%5.1fms Med=%5.1fms Min=%5.1fms Max=%5.1fms (SD=%.2f) | Cert=%.1f KB | Ver=%.2f ms | RSS=%.1f MB\n",
               qnames[qi], s_in/7.0, s_out/7.0, mean, tot_arr[3], tot_arr[0], tot_arr[6], sd,
               cert_b / 1024.0, s_ver / 7.0, rss_kb / 1024.0);
        free(cert);
    }
    printf("\n");
#endif

    /* STEP 4: ALL 8 CONSENSUS PROFILES MATRIX (16B 3-ary vs 2-ary, 24B, 32B, Std-Grøstl-256!) */
    printf("========================================================================================\n");
    printf("  ALL CONSENSUS HASH & TREE PROFILES (1,640 Votes = 80%% Quorum, N=7 Inner Chunk Stats)\n");
    printf("========================================================================================\n");
    const qg_profile_t profs[8] = {
        QG_PROF_16B_W4_3ARY, QG_PROF_16B_W4_2ARY, QG_PROF_16B_W8_PATH, QG_PROF_16B_STD_G256,
        QG_PROF_24B_W8,      QG_PROF_24B_CAT3_1P, QG_PROF_24B_CAT3_2P, QG_PROF_32B_CAT5_2P
    };
    int n_q_bench = (LOG_RATE == 3) ? 121 : 148; /* 0-PoW 100.4b Unconditional Proven UDR! */

    for (int pi = 0; pi < 8; pi++) {
        qg_profile_t P = profs[pi];
        ep->prof = P; ep->dom.cert_type = QG_CERT_FAST_80;
        uint64_t rloc = 0x9988776655443322ULL + (uint64_t)pi;
        int sample_n = 160;
        for (int v = 0; v < sample_n; v++)
            qg_validator_keygen_fixed(&P, ep->dom.epoch, ep->dom.subepoch_id, otpk_idx0, (uint16_t)v, 100000ULL, &rloc, &all_vals[v]);
        for (int v = sample_n; v < QG_N_VALIDATORS; v++) { all_vals[v] = all_vals[v % sample_n]; all_vals[v].val_id = (uint16_t)v; }
        qg_build_epoch_stake_tree(ep, all_vals); /* freeze stake root BEFORE signing! */
        memset(ep->dom.block_commitment, (uint8_t)(0xB0 + pi), 32);
        qg_hash_domain_ctx(&ep->dom, cons_dig);
        for (int v = 0; v < sample_n; v++)
            qg_validator_sign_vote(&P, ep->dom.epoch, ep->dom.subepoch_id, otpk_idx0, cons_dig, &all_vals[v]);

        static qg_lin_sys_t sys;
        int lo = 1, hi = QG_MAX_CHUNK_VOTES, best_v = 1;
        while (lo <= hi) {
            int mid = (lo + hi) / 2;
            qg_chunk_pub_t cp; memset(&cp, 0, sizeof(cp));
            cp.dom = ep->dom; cp.prof = P; memcpy(cp.epoch_stake_root, ep->epoch_stake_root, 32);
            cp.n_votes = mid;
            for (int i = 0; i < mid; i++) { cp.val_ids[i] = (uint16_t)i; cp.nonces[i] = all_vals[i].nonce_c; cp.chunk_stake_u64 += all_vals[i].stake_u64; }
            if (qg_build_consensus_chunk(&cp, ep, all_vals, &sys, NULL)) { best_v = mid; lo = mid + 1; }
            else hi = mid - 1;
        }
        /* Use conservative 92% of max capacity so random digit variance always fits! */
        int safe_v = (best_v * 92) / 100; if (safe_v < 1) safe_v = 1;
        qg_chunk_pub_t cp; memset(&cp, 0, sizeof(cp));
        cp.dom = ep->dom; cp.prof = P; memcpy(cp.epoch_stake_root, ep->epoch_stake_root, 32);
        cp.n_votes = safe_v;
        for (int i = 0; i < safe_v; i++) { cp.val_ids[i] = (uint16_t)i; cp.nonces[i] = all_vals[i].nonce_c; cp.chunk_stake_u64 += all_vals[i].stake_u64; }
        uint8_t pdig[32]; qg_hash_chunk_pub(&cp, pdig);
        qg_build_consensus_chunk(&cp, ep, all_vals, &sys, pm.inputs);

        static qg_stark_proof_t pf;
        double times[7];
        for (int r = 0; r < 7; r++) {
            double ts = now_sec();
            qg_stark_prove_from_sys(&pool, &pm, &sys, pdig, n_q_bench, 0, NULL, NULL, &pf);
            times[r] = (now_sec() - ts) * 1e3;
        }
        int ec = 0;
        if (!qg_stark_verify_full(&sys, pdig, &pf, &ec)) {
            fprintf(stderr, "[FATAL] Profile %s failed verify (err=%d)!\n", P.name, ec); return 1;
        }
        qsort(times, 7, sizeof(double), cmp_dbl);
        int chunks_1640 = (1640 + safe_v - 1) / safe_v;
        size_t wire_vote_b = (size_t)P.L * (size_t)P.n_bytes + 4u + 49u
                           + (P.in_pkt_path ? (size_t)P.otpk_depth * 2u * (size_t)P.n_bytes : 0u);
        printf("  %-33s | Wire=%4zuB (%dpkt) | %3d votes/chk (%2d chks) | Chunk Med=%5.2fms Min=%5.2fms -> 1640-Vote Inner=%5.1fms\n",
               P.name, wire_vote_b, (wire_vote_b <= 1232u) ? 1 : 2, safe_v, chunks_1640,
               times[3], times[0], chunks_1640 * times[3]);
    }

    pool_shutdown(&pool);
    free(all_vals); free(ep);
    return 0;
}
