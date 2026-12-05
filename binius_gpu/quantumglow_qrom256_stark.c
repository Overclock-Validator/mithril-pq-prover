#ifdef QROM_48B_RATE8
  #define N_HASHES          8192u
  #define LOG_HASHES        13
  #define LOG_RATE          3
  #define QROM_DIGEST_BYTES 48
#else
  #define LOG_INTERLEAVE    3
  #define QROM_RS17         1
  #define N_HASHES          16384u
  #define LOG_HASHES        14
  #define LOG_RATE          2
  #define QROM_DIGEST_BYTES 32
#endif
#define Q_COSET_PTS         4096
#define MAX_QUERIES         256
#define GROSTL_CORE_ONLY
#include "grostl_binius_v6.c"
#include "qg_qrom256_recursion.h"

#include <math.h>
#include <sys/resource.h>

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("========================================================================================\n");
    printf("  QUANTUMGLOW GF(2^256) NON-INTERACTIVE QROM-SOUND PROVER (N_H=%u, Rate=1/%u, %dB Merkle)\n",
           N_HASHES, 1u << LOG_RATE, QROM_DIGEST_BYTES);
#ifdef QROM_RS17
    printf("  AVX-512 SoA + Artin-Schreier RS17 | Single-Proof Recursion + 100ms WAN Pipelining!\n");
#else
    printf("  AVX-512 SoA | True 384-Bit-Capacity 48B Grøstl-P512 Sponge | CMS19 & UDR QROM!\n");
#endif
    printf("========================================================================================\n\n");

    init_algebra_tables();
    if (!init_gf256_tower() || !verify_c_matches_lean_spec()) {
        fprintf(stderr, "[FATAL] GF(2^256) / Artin-Schreier RS17 / Lean Spec self-test FAILED!\n");
        return 1;
    }
    printf("[CHECK 0] Irreducible GF(2^256) + %s + Lean Spec: PASS\n",
#ifdef QROM_RS17
           "Artin-Schreier RS17 (131,072-pt GFNI Subspace)"
#else
           "384b-Capacity 48B Sponge"
#endif
    );

    ccd_pool_t pool; qg_prover_mem_t pm; qrom256_mem_t qm;
    pool_init(&pool, -1, 16);
    qg_prover_mem_init(&pm, 16);
    qrom256_mem_init(&qm, &pm);

    /* =========================================================================
     * STEP A (KEYGEN — BEFORE ANY BLOCK COMMITMENT EXISTS!):
     * Freeze `epoch_stake_root` across all 2,048 validators (Validator 0 uses a
     * REAL materialized 19,683-leaf `3^9` sub-epoch OTPK tree!).
     * ========================================================================= */
    qg_epoch_state_t *ep = (qg_epoch_state_t *)calloc(1, sizeof(qg_epoch_state_t));
    qg_vote_wit_t *vals = (qg_vote_wit_t *)calloc(QG_N_VALIDATORS, sizeof(qg_vote_wit_t));
    qg_subepoch_full_tree_t *v0_tree = (qg_subepoch_full_tree_t *)calloc(1, sizeof(qg_subepoch_full_tree_t));

    memcpy(ep->dom.network_id, "SOLANA-QROM256", 14);
    ep->dom.protocol_version = 0x00010000u;
    ep->dom.subepoch_id      = 3u;
    ep->dom.epoch            = 900ULL;
    ep->dom.slot             = 400000100ULL;
    ep->dom.window_offset    = 100u;
    ep->dom.vote_type        = QG_VOTE_NOTARIZE;
    ep->dom.cert_type        = QG_CERT_FAST_80;
    ep->prof                 = QG_PROF_16B_W4_3ARY;

    uint32_t oidx = ep->dom.window_offset * 8u + ep->dom.vote_type;
    uint64_t rng = 0xCAFEBABE98765432ULL;
    uint64_t total_epoch_stake = 0;

    /* Materialize full 19,683-leaf OTPK tree for Validator 0 BEFORE any block commitment exists */
    memset(v0_tree->sk_seed,  0x42, 32);
    memset(v0_tree->pub_seed, 0x77, 32);
    v0_tree->epoch = ep->dom.epoch; v0_tree->subepoch_id = ep->dom.subepoch_id; v0_tree->val_id = 0;
    uint8_t v0_root32[32];
    double t_kg0 = now_sec();
    qg_build_full_subepoch_19683(&pool, v0_tree, v0_root32);
    double kg_ms = (now_sec() - t_kg0) * 1e3;

    vals[0].val_id = 0; vals[0].stake_u64 = 100000000ULL + (uint64_t)QG_N_VALIDATORS * 777ULL; vals[0].signed_otpk_idx = oidx;
    memcpy(vals[0].sk_seed, v0_tree->sk_seed, 32);
    memcpy(vals[0].pub_seed, v0_tree->pub_seed, 32);
    memcpy(vals[0].otpk_root, v0_root32, 32);
    total_epoch_stake += vals[0].stake_u64;

    for (int v = 1; v < QG_N_VALIDATORS; v++) {
        uint64_t st = 100000000ULL + (uint64_t)(QG_N_VALIDATORS - v) * 777ULL;
        qg_validator_keygen_fixed(&ep->prof, ep->dom.epoch, ep->dom.subepoch_id, oidx, (uint16_t)v, st, &rng, &vals[v]);
        total_epoch_stake += st;
    }

    for (int v = 0; v < QG_N_VALIDATORS; v++)
        qg_stake_leaf_sponge((uint32_t)v, ep->dom.subepoch_id, ep->dom.epoch, vals[v].stake_u64,
                             vals[v].pub_seed, vals[v].otpk_root, NULL, NULL, ep->stake_tree[QG_N_VALIDATORS + v]);
    for (int lv = QG_STAKE_DEPTH - 1; lv >= 0; lv--)
        for (int idx = 0; idx < (1 << lv); idx++) {
            int nid = (1 << lv) + idx;
            qg_stake_node_sponge(ep->stake_tree[2 * nid], ep->stake_tree[2 * nid + 1],
                                 (uint8_t)lv, (uint16_t)idx, NULL, NULL, ep->stake_tree[nid]);
        }
    memcpy(ep->epoch_stake_root, ep->stake_tree[1], 32);
    uint8_t frozen_stake_root[32];
    memcpy(frozen_stake_root, ep->epoch_stake_root, 32);

    /* =========================================================================
     * STEP B (SIGNING — AFTER `epoch_stake_root` IS FROZEN!):
     * First prove Validator 0 signing an unpredictable Block B on Slot +1 (`window_offset = 101`),
     * then sign the primary Slot (`window_offset = 100`) Block A across all 1,640 validators!
     * ========================================================================= */
    static qg_lin_sys_t sys;
    static qrom256_proof_t pf, bad_pf;
    {
        qg_domain_ctx_t dom_b = ep->dom;
        dom_b.slot += 1ULL; dom_b.window_offset += 1u;
        memset(dom_b.block_commitment, 0xBC, 32);
        uint8_t dig_b[32]; qg_hash_domain_ctx(&dom_b, dig_b);
        qg_vote_wit_t v0_b;
        qg_extract_full_tree_path_and_sign(v0_tree, vals[0].stake_u64, dom_b.window_offset * 8u + dom_b.vote_type, dig_b, &v0_b);
        qg_chunk_pub_t cpb; memset(&cpb, 0, sizeof(cpb));
        cpb.dom = dom_b; cpb.prof = ep->prof; memcpy(cpb.epoch_stake_root, frozen_stake_root, 32);
        cpb.n_votes = 1; cpb.val_ids[0] = 0; cpb.nonces[0] = v0_b.nonce_c; cpb.chunk_stake_u64 = v0_b.stake_u64;
        uint8_t pd_b[32]; qrom_fs_t spb; qrom_fs_init(&spb, "QG-QROM256-LIFECYCLE");
        uint8_t enc_b[78]; qg_encode_domain_ctx_le(&dom_b, enc_b); qrom_fs_absorb(&spb, enc_b, 78); memcpy(pd_b, spb.st, 32);
        if (!qg_build_consensus_chunk(&cpb, ep, &v0_b, &sys, pm.inputs)) return 1;
        qrom256_stark_prove(&pool, &qm, &sys, pd_b, 64, 0, NULL, NULL, &pf);
        int ec_b = 0;
        if (!qrom256_stark_verify_full(&sys, pd_b, &pf, &ec_b)) { fprintf(stderr, "[FATAL] Lifecycle Slot+1 failed err=%d!\n", ec_b); return 1; }
    }

    /* Now choose primary Slot's unpredictable `block_commitment` and sign across all 1,640 validators! */
    memset(ep->dom.block_commitment, 0x5A, 32);
    uint8_t cons_dig[32]; qg_hash_domain_ctx(&ep->dom, cons_dig);
    qg_extract_full_tree_path_and_sign(v0_tree, vals[0].stake_u64, oidx, cons_dig, &vals[0]);
    int n_sign = 1640;
    for (int v = 1; v < n_sign; v++)
        qg_validator_sign_vote(&ep->prof, ep->dom.epoch, ep->dom.subepoch_id, oidx, cons_dig, &vals[v]);
    if (memcmp(ep->epoch_stake_root, frozen_stake_root, 32) != 0) return 1;
    printf("[LIFECYCLE] Real 19,683-OTPK (3^9) Tree Keygen = %.2f ms (16T) | Multi-slot signing under FROZEN epoch_stake_root: PASS\n\n", kg_ms);

    int max_v = (LOG_RATE == 3) ? 60 : 123;
    qg_chunk_pub_t cp; memset(&cp, 0, sizeof(cp));
    cp.dom = ep->dom; cp.prof = ep->prof; memcpy(cp.epoch_stake_root, ep->epoch_stake_root, 32); cp.n_votes = max_v;
    uint64_t cbmap0[32] = {0};
    for (int i = 0; i < max_v; i++) {
        cp.val_ids[i] = (uint16_t)i; cp.nonces[i] = vals[i].nonce_c; cp.chunk_stake_u64 += vals[i].stake_u64;
        cbmap0[i >> 6] |= 1ULL << (i & 63);
    }
    uint8_t pdig[32];
#ifdef QROM_RS17
    qrom256_hash_chunk_pub(&cp, cbmap0, pdig);
#else
    {
        uint8_t enc[78]; qg_encode_domain_ctx_le(&cp.dom, enc);
        qrom_fs_t sp; qrom_fs_init(&sp, "QG-QROM256-HIGH-V3");
        qrom_fs_absorb(&sp, enc, 78); qrom_fs_absorb(&sp, cp.epoch_stake_root, 32);
        memcpy(pdig, sp.st, 32);
    }
#endif
    if (!qg_build_consensus_chunk(&cp, ep, vals, &sys, pm.inputs)) { fprintf(stderr, "build failed!\n"); return 1; }

    int q_modes[2] = { 156, (LOG_RATE == 3) ? 228 : 188 };
    const char *mnames[2] = {
        (LOG_RATE == 3) ? "HighQROM-256F (156q+20b, 99.3b Proven Johnson QROM)" : "Cat1-256F (156q+20b, 71.0b Proven Johnson QROM)",
        (LOG_RATE == 3) ? "HighQROM-256F (228q+20b, 99.95b Uncond. UDR QROM)"   : "Cat1-256F (188q+20b, 70.0b Uncond. UDR QROM)"
    };
    uint8_t *saved_in = (uint8_t *)malloc((size_t)N_HASHES * 64u);
    memcpy(saved_in, pm.inputs, (size_t)N_HASHES * 64u);

    printf("--- [1] Inner Consensus Chunk Benchmarks (N = 7 runs on 16-core Ryzen 9 9950X) ---\n");
    for (int mi = 0; mi < 2; mi++) {
        double pr_t[7], vr_t[7];
        int ec = 0;
        for (int r = 0; r < 7; r++) {
            memcpy(pm.inputs, saved_in, (size_t)N_HASHES * 64u);
            double t0 = now_sec();
            qrom256_stark_prove(&pool, &qm, &sys, pdig, q_modes[mi], 20, NULL, NULL, &pf);
            double t1 = now_sec();
            if (!qrom256_stark_verify_full(&sys, pdig, &pf, &ec)) { fprintf(stderr, "[FATAL] QROM256 verify failed err=%d!\n", ec); return 1; }
            double t2 = now_sec();
            pr_t[r] = (t1 - t0) * 1e3; vr_t[r] = (t2 - t1) * 1e3;
        }
        qsort(pr_t, 7, sizeof(double), cmp_d); qsort(vr_t, 7, sizeof(double), cmp_d);
        int chks_1640 = (1640 + max_v - 1) / max_v;
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        printf("  %-52s | %3dv/chk (%2d chks) | Chunk Med=%5.2fms Min=%5.2fms -> 14chks=%5.1fms | Proof=%5.1f KB | Ver=%5.2fms | RSS=%.1f MB\n",
               mnames[mi], max_v, chks_1640, pr_t[3], pr_t[0], chks_1640 * pr_t[3],
               qrom256_proof_wire_bytes(&pf) / 1024.0, vr_t[3], ru.ru_maxrss / 1024.0);
    }

    /* Adversarial Tamper & Witness Mutation Suite on GF(2^256) Verifier */
    int trej = 0;
    bad_pf = pf; bad_pf.hdr.X_claim[3].hi.w[0] ^= 1u;              if (!qrom256_stark_verify_full(&sys, pdig, &bad_pf, &trej)) trej = 1; else return 1;
    bad_pf = pf; bad_pf.hdr.M_sub_claim[1].hi.w[2] ^= 8u;          if (!qrom256_stark_verify_full(&sys, pdig, &bad_pf, &trej)) trej = 2; else return 1;
    bad_pf = pf; bad_pf.hdr.s_partial_A[9].hi.w[1] ^= 4u;          if (!qrom256_stark_verify_full(&sys, pdig, &bad_pf, &trej)) trej = 3; else return 1;
    bad_pf = pf; bad_pf.queries[5].fri_leaf[1][2].hi.w[0] ^= 1u;   if (!qrom256_stark_verify_full(&sys, pdig, &bad_pf, &trej)) trej = 4; else return 1;
    bad_pf = pf; bad_pf.hdr.pow_nonce ^= 1ULL;                     if (!qrom256_stark_verify_full(&sys, pdig, &bad_pf, &trej)) trej = 5; else return 1;
    memcpy(pm.inputs, saved_in, (size_t)N_HASHES * 64u);
    pm.inputs[17 * 64 + 3] ^= 0x10u;
    qrom256_stark_prove(&pool, &qm, &sys, pdig, 64, 0, NULL, NULL, &bad_pf);
    int dummy_ec = 0;
    if (qrom256_stark_verify_full(&sys, pdig, &bad_pf, &dummy_ec)) { fprintf(stderr, "Mutated witness accepted!\n"); return 1; }
    printf("[TAMPER SUITE] 6/6 GF(2^256) extension-field + witness-wire attacks REJECTED: PASS\n\n");

#ifdef QROM_RS17
    /* =========================================================================
     * [2] GF(2^256) RECURSIVE FUZZING + IN-CIRCUIT DUPLICATE-VALIDATOR OVERLAP GATE
     * ========================================================================= */
    int rec_rej = 0;
    if (!qrom256_run_recursive_fuzz_suite(&pool, &qm, ep, vals, 128, &rec_rej)) return 1;
    printf("[RECURSIVE FUZZ GATE] %d/%d GF(2^256) recursive mutations + in-circuit duplicate-validator overlap attacks REJECTED: PASS\n",
           rec_rej, rec_rej);

    /* =========================================================================
     * [3] SINGLE-PROOF 1,640-VOTE OUTER RECURSION + STREAMING 100ms WAN PIPELINING
     * ========================================================================= */
    uint16_t *wan_order = (uint16_t *)malloc((size_t)n_sign * sizeof(uint16_t));
    for (int i = 0; i < n_sign; i++) wan_order[i] = (uint16_t)i;
    /* Deterministic Fisher-Yates shuffle simulating realistic out-of-order global WAN packet arrivals! */
    uint64_t shuf_rng = 0xDEADBEEF12345678ULL;
    for (int i = n_sign - 1; i > 0; i--) {
        shuf_rng ^= shuf_rng >> 12; shuf_rng ^= shuf_rng << 25; shuf_rng ^= shuf_rng >> 27;
        uint32_t j = (uint32_t)((shuf_rng * 0x2545F4914F6CDD1DULL) % (uint64_t)(i + 1));
        uint16_t tmp = wan_order[i]; wan_order[i] = wan_order[j]; wan_order[j] = tmp;
    }

    qg_verifier_policy_t pol; memset(&pol, 0, sizeof(pol));
    memcpy(pol.expected_network_id, ep->dom.network_id, 16);
    pol.expected_protocol_version = ep->dom.protocol_version;
    pol.expected_epoch            = ep->dom.epoch;
    memcpy(pol.expected_stake_root, frozen_stake_root, 32);
    pol.authenticated_total_stake = total_epoch_stake;
    pol.required_profile_id       = QG_PROF_ID_16B_W4_3ARY;
    pol.min_inner_queries         = 150; /* 150q + 20b PoW = 68.51b single / 66.14b Proven CMS19 QROM across all 27 tree proofs! */
    pol.min_inner_pow_bits        = 20;
    pol.min_root_queries          = 156; /* 156q + 20b PoW = 71.00b Proven CMS19 QROM on single root proof! */
    pol.min_root_pow_bits         = 20;

    qrom256_finality_cert_t *cert = (qrom256_finality_cert_t *)calloc(1, sizeof(qrom256_finality_cert_t));
    qrom256_finality_cert_t *bad_cert = (qrom256_finality_cert_t *)calloc(1, sizeof(qrom256_finality_cert_t));

    printf("\n--- [2] End-to-End 1,640-Vote (80.2%% Stake) Single-Proof Cat1-256F Recursion & WAN Pipelining (N = 7) ---\n");
    double batch_ms[7], spine_ms[7], fast_wan_tot[7], fast_wan_tail[7], slow_wan_tot[7], slow_wan_tail[7], ver_ms[7];
    uint32_t max_rec_rows = 0;

    for (int r = 0; r < 7; r++) {
        int cerr = 0;
        if (!qrom256_prove_finality_cert(&pool, &qm, ep, vals, total_epoch_stake, n_sign, wan_order,
                                         150, 20, 156, 20, 0.0, &batch_ms[r], NULL, &spine_ms[r], &max_rec_rows, cert)) {
            fprintf(stderr, "[FATAL] Batch Cat1-256F recursion failed!\n"); return 1;
        }
        double tv0 = now_sec();
        if (!qrom256_verify_finality_cert(cert, &pol, &cerr)) {
            fprintf(stderr, "[FATAL] Standalone Cat1-256F cert verify failed err=%d!\n", cerr); return 1;
        }
        ver_ms[r] = (now_sec() - tv0) * 1e3;
    }

    /* Policy & Adversarial Certificate Tamper Gate (ChatGPT Findings #1, #2, #7) */
    {
        int pe = 0;
        qg_verifier_policy_t strict_pol = pol; strict_pol.min_inner_queries = 160;
        if (qrom256_verify_finality_cert(cert, &strict_pol, &pe)) return 1;
        strict_pol = pol; strict_pol.expected_stake_root[0] ^= 1u;
        if (qrom256_verify_finality_cert(cert, &strict_pol, &pe)) return 1;
        strict_pol = pol; strict_pol.authenticated_total_stake = total_epoch_stake * 2u; /* <80% quorum */
        if (qrom256_verify_finality_cert(cert, &strict_pol, &pe)) return 1;
        strict_pol = pol; strict_pol.required_profile_id = QG_PROF_ID_16B_W8_PATH;
        if (qrom256_verify_finality_cert(cert, &strict_pol, &pe)) return 1;

        *bad_cert = *cert; bad_cert->node_hdrs[3].tree0_cap[17][0] ^= 1u; /* Tamper Merkle cap vs commit_root */
        if (qrom256_verify_finality_cert(bad_cert, &pol, &pe)) return 1;
        *bad_cert = *cert; bad_cert->layer_counts[1] = 99;                /* Malformed tree shape */
        if (qrom256_verify_finality_cert(bad_cert, &pol, &pe)) return 1;
        *bad_cert = *cert; bad_cert->val_chunk_id[0] = 1;                 /* Move validator across chunks */
        if (qrom256_verify_finality_cert(bad_cert, &pol, &pe)) return 1;
        printf("  [POLICY GATE] 7/7 untrusted-policy, cap-tamper, tree-shape & chunk-reassignment attacks REJECTED: PASS\n");
    }

    for (int r = 0; r < 7; r++) {
        int cerr = 0;
        if (!qrom256_prove_finality_cert(&pool, &qm, ep, vals, total_epoch_stake, n_sign, wan_order,
                                         150, 20, 156, 20, 100.0, &fast_wan_tot[r], &fast_wan_tail[r], NULL, &max_rec_rows, cert)) {
            fprintf(stderr, "[FATAL] 100ms Pipelined Cat1-256F recursion failed!\n"); return 1;
        }
        if (!qrom256_verify_finality_cert(cert, &pol, &cerr)) return 1;

        if (!qrom256_prove_finality_cert(&pool, &qm, ep, vals, total_epoch_stake, n_sign, wan_order,
                                         150, 20, 156, 20, 820.0, &slow_wan_tot[r], &slow_wan_tail[r], NULL, &max_rec_rows, cert)) {
            fprintf(stderr, "[FATAL] 820ms Pipelined Cat1-256F recursion failed!\n"); return 1;
        }
        if (!qrom256_verify_finality_cert(cert, &pol, &cerr)) return 1;
    }

    qsort(batch_ms,      7, sizeof(double), cmp_d);
    qsort(spine_ms,      7, sizeof(double), cmp_d);
    qsort(fast_wan_tot,  7, sizeof(double), cmp_d);
    qsort(fast_wan_tail, 7, sizeof(double), cmp_d);
    qsort(slow_wan_tot,  7, sizeof(double), cmp_d);
    qsort(slow_wan_tail, 7, sizeof(double), cmp_d);
    qsort(ver_ms,        7, sizeof(double), cmp_d);

    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    printf("  [BATCH 1640v -> 1 PROOF]   Med=%6.1f ms (Min=%6.1f ms) | 27 QROM STARKs (14 inner + 13 rec, max %u/16128 rows)\n",
           batch_ms[3], batch_ms[0], max_rec_rows);
    printf("  [100ms FAST-WAN (1x16C)]   Slot-0 Wall Med=%6.1f ms | Post-Quorum Tail Med=%5.1f ms (1x16C compute-saturated)\n",
           fast_wan_tot[3], fast_wan_tail[3]);
    printf("  [820ms SLOW-WAN (1x16C)]   Slot-0 Wall Med=%6.1f ms | Post-Quorum Tail Med=%5.1f ms (Min=%5.1f ms)!!\n",
           slow_wan_tot[3], slow_wan_tail[3], slow_wan_tail[0]);
    printf("  [5-STEP SPINE CRIT-PATH]   Post-Quorum Tail Med=%5.1f ms (Min=%5.1f ms) (`Chunk13 -> L1 -> L2 -> L3 -> Root`)\n",
           spine_ms[3], spine_ms[0]);
    printf("  [FINALITY CERTIFICATE]     1-Core Verify Med=%5.2f ms (Min=%5.2f ms) | Cert=%6.1f KB (Root=%5.1f KB) | RSS=%.1f MB\n",
           ver_ms[3], ver_ms[0], qrom256_finality_cert_wire_bytes(cert) / 1024.0,
           qrom256_proof_wire_bytes(&cert->root_proof) / 1024.0, ru.ru_maxrss / 1024.0);

    free(cert); free(bad_cert); free(wan_order);
#endif

    pool_shutdown(&pool); free(saved_in); free(v0_tree); free(vals); free(ep);
    return 0;
}
