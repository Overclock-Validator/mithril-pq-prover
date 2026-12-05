/* ============================================================================
 * QUANTUMGLOW SINGLE-SHOT ROOT-ONLY FINALITY CERTIFICATE DRIVER
 *   Compiles into ALL THREE single-proof root-only binaries (`0` intermediate headers!):
 *     1. `gcc -O3 -march=znver5 -DSS_STD128   -pthread binius_gpu/quantumglow_singleshot_stark.c -lm -o binius_gpu/quantumglow_ss_std128`
 *     2. `gcc -O3 -march=znver5               -pthread binius_gpu/quantumglow_singleshot_stark.c -lm -o binius_gpu/quantumglow_ss_cat1`
 *     3. `gcc -O3 -march=znver5 -DSS_HIGHQROM -pthread binius_gpu/quantumglow_singleshot_stark.c -lm -o binius_gpu/quantumglow_ss_highqrom`
 * ============================================================================ */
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
#include "grostl_binius_v6.c"
#include "qg_ss_prover_verifier.h"

#include <math.h>
#include <sys/resource.h>

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

typedef struct { int poly_idx; uint32_t bit_idx; } ss_trace_mut_t;
static void ss_apply_trace_mut(ss_mem_t *m, void *vctx) {
    const ss_trace_mut_t *mu = (const ss_trace_mut_t *)vctx;
    m->polys[mu->poly_idx][mu->bit_idx >> 3] ^= (uint8_t)(1u << (mu->bit_idx & 7u));
}

static void ss_populate_cert_pub(
    const qg_epoch_state_t *ep, const qg_vote_wit_t *vals, uint64_t total_epoch_stake,
    int n_votes, ss_finality_cert_t *cert, ss_consensus_pub_t *cp
) {
    memset(cert, 0, sizeof(*cert));
    memset(cp,   0, sizeof(*cp));
    cert->dom = cp->dom = ep->dom;
    cert->prof = cp->prof = ep->prof;
    memcpy(cert->epoch_stake_root, ep->epoch_stake_root, 32);
    memcpy(cp->epoch_stake_root,   ep->epoch_stake_root, 32);
    cert->epoch_total_stake = total_epoch_stake;
    cert->n_total_votes = cp->n_votes = n_votes;
    uint64_t p_stake = 0;
    for (int v = 0; v < n_votes; v++) {
        cp->val_ids[v] = (uint16_t)v;
        cp->nonces[v]  = vals[v].nonce_c;
        cert->nonces[v] = vals[v].nonce_c;
        cert->bitfield[v >> 3] |= (uint8_t)(1u << (v & 7));
        p_stake += vals[v].stake_u64;
    }
    cert->proven_stake = cp->proven_stake_u64 = p_stake;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("========================================================================================\n");
#ifdef SS_STD128
    printf("  QUANTUMGLOW SINGLE-SHOT ROOT-ONLY STD-128F (N_H=%u, RS%d, Rate=1/%u, 32B Merkle)\n", N_HASHES, LOG_RS, 1u << LOG_RATE);
    printf("  ZERO Intermediate Headers! 104.7b Unconditional UDR Classical | 1,400-2,000 Votes!\n");
#elif defined(SS_HIGHQROM)
    printf("  QUANTUMGLOW SINGLE-SHOT ROOT-ONLY HIGHQROM-256F (N_H=%u, RS%d, Rate=1/%u, 48B 384b-Cap)\n", N_HASHES, LOG_RS, 1u << LOG_RATE);
    printf("  ZERO Intermediate Headers! 100.8b Proven UDR CMS19 QROM + 128b BHT | 1 Single Proof!\n");
#else
    printf("  QUANTUMGLOW SINGLE-SHOT ROOT-ONLY CAT1-256F (N_H=%u, RS%d, Rate=1/%u, 32B Merkle)\n", N_HASHES, LOG_RS, 1u << LOG_RATE);
    printf("  ZERO Intermediate Headers! 70.9b Johnson / 70.6b UDR CMS19 QROM | 1,400-2,000 Votes!\n");
#endif
    printf("========================================================================================\n\n");

    init_algebra_tables();
    if (!init_gf256_tower() || !ss_init_artin_schreier_ntt() || !verify_c_matches_lean_spec()) {
        fprintf(stderr, "[FATAL] GF(2^256) / Artin-Schreier RS%d / Lean Spec self-test FAILED!\n", LOG_RS);
        return 1;
    }
    printf("[CHECK 0] Irreducible GF(2^256) + Artin-Schreier RS%d (%u-pt GFNI Subspace) + Lean Spec: PASS\n", LOG_RS, N_RS);

    set_single_core_affinity(0);
    ccd_pool_t pool; pool_init_pinned(&pool, 0, 16);
    ss_mem_t *mem = (ss_mem_t *)ss_alloc64(sizeof(ss_mem_t));
    ss_mem_init(mem);

    /* =========================================================================
     * STEP A (KEYGEN — BEFORE ANY BLOCK COMMITMENT EXISTS!):
     * Materialize real 19,683-leaf (3^9) sub-epoch OTPK tree + freeze `epoch_stake_root`!
     * ========================================================================= */
    qg_epoch_state_t *ep = (qg_epoch_state_t *)calloc(1, sizeof(qg_epoch_state_t));
    qg_vote_wit_t *vals = (qg_vote_wit_t *)calloc(QG_N_VALIDATORS, sizeof(qg_vote_wit_t));
    qg_subepoch_full_tree_t *v0_tree = (qg_subepoch_full_tree_t *)calloc(1, sizeof(qg_subepoch_full_tree_t));

    memcpy(ep->dom.network_id, "SOLANA-SS-ROOT", 14);
    ep->dom.protocol_version = 0x00010000u;
    ep->dom.subepoch_id      = 5u;
    ep->dom.epoch            = 950ULL;
    ep->dom.slot             = 410000100ULL;
    ep->dom.window_offset    = 100u;
    ep->dom.vote_type        = QG_VOTE_NOTARIZE;
    ep->dom.cert_type        = QG_CERT_FAST_80;
    ep->prof                 = QG_PROF_16B_W4_3ARY;

    uint32_t oidx = ep->dom.window_offset * 8u + ep->dom.vote_type;
    uint64_t rng = 0xCAFEBABE98765432ULL, total_epoch_stake = 0;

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
    uint8_t frozen_stake_root[32]; memcpy(frozen_stake_root, ep->epoch_stake_root, 32);

    /* Sign unpredictable Block A on Slot `window_offset=100` across all 2,000 validators AFTER stake root is frozen! */
    memset(ep->dom.block_commitment, 0x5A, 32);
    uint8_t cons_dig[32]; qg_hash_domain_ctx(&ep->dom, cons_dig);
    qg_extract_full_tree_path_and_sign(v0_tree, vals[0].stake_u64, oidx, cons_dig, &vals[0]);
    for (int v = 1; v < 2000; v++)
        qg_validator_sign_vote(&ep->prof, ep->dom.epoch, ep->dom.subepoch_id, oidx, cons_dig, &vals[v]);
    if (memcmp(ep->epoch_stake_root, frozen_stake_root, 32) != 0) return 1;
    printf("[LIFECYCLE] Real 19,683-OTPK (3^9) Tree Keygen = %.2f ms (16T) | 2,000-vote signing under FROZEN epoch_stake_root: PASS\n\n", kg_ms);

    ss_lin_sys_t *sys = (ss_lin_sys_t *)calloc(1, sizeof(ss_lin_sys_t));
    ss_finality_cert_t *cert = (ss_finality_cert_t *)calloc(1, sizeof(ss_finality_cert_t));
    ss_finality_cert_t *bad_cert = (ss_finality_cert_t *)calloc(1, sizeof(ss_finality_cert_t));
    ss_consensus_pub_t cp;

    /* =========================================================================
     * [1] BENCHMARK SUITE: 1,400 (68%), 1,640 (80.2%), AND 2,000 (97.8%) VOTES IN ONE SINGLE PROOF!
     * ========================================================================= */
#ifdef SS_STD128
    const int n_modes = 1;
    const int q_list[2]   = { 126, 0 };
    const int pow_list[2] = { 20,  0 };
    const char *m_lbl[2]  = { "Std-128F (126q+20b, 104.7b UDR Classical)", "" };
    const int quorums[3]  = { 1400, 1640, 2000 };
    const int n_quorums   = 3;
#elif defined(SS_HIGHQROM)
    const int n_modes = 2;
    const int q_list[2]   = { 156, 228 };
    const int pow_list[2] = { 20,  20  };
    const char *m_lbl[2]  = { "HighQROM-256F (156q+20b, 93.1b Johnson QROM)", "HighQROM-256F (228q+20b, 100.8b UDR QROM)" };
    const int quorums[3]  = { 1640, 0, 0 };
    const int n_quorums   = 1;
#else
    const int n_modes = 2;
    const int q_list[2]   = { 156, 190 };
    const int pow_list[2] = { 20,  20  };
    const char *m_lbl[2]  = { "Cat1-256F (156q+20b, 70.9b Proven Johnson QROM)", "Cat1-256F (190q+20b, 70.6b Uncond. UDR QROM)" };
    const int quorums[3]  = { 1400, 1640, 2000 };
    const int n_quorums   = 3;
#endif

    printf("--- [1] True Root-Only Single-Proof Finality Benchmarks (N = 7 runs, ZERO Intermediate Headers!) ---\n");
    uint8_t cur_signed_cert_type = ep->dom.cert_type;
    uint32_t saved_act_rows = 0;
    for (int mi = 0; mi < n_modes; mi++) {
        int q_lim = (mi == 0) ? n_quorums : 1; /* Run 1400/1640/2000 on primary mode, 1640 on UDR mode */
        for (int qi = 0; qi < q_lim; qi++) {
            int nv = (mi == 0) ? quorums[qi] : 1640;
            uint8_t want_ct = (nv >= 1640) ? QG_CERT_FAST_80 : QG_CERT_FINAL_67;
            if (want_ct != cur_signed_cert_type) {
                ep->dom.cert_type = want_ct;
                qg_hash_domain_ctx(&ep->dom, cons_dig);
                qg_extract_full_tree_path_and_sign(v0_tree, vals[0].stake_u64, oidx, cons_dig, &vals[0]);
                for (int v = 1; v < 2000; v++)
                    qg_validator_sign_vote(&ep->prof, ep->dom.epoch, ep->dom.subepoch_id, oidx, cons_dig, &vals[v]);
                cur_signed_cert_type = want_ct;
            }
            ss_populate_cert_pub(ep, vals, total_epoch_stake, nv, cert, &cp);
            uint8_t pub_dig[32]; ss_hash_consensus_pub(&cp, pub_dig);
            uint32_t act_rows = 0;
            if (!ss_build_consensus_single_shot(&cp, ep, vals, sys, mem->inputs, &act_rows)) {
                fprintf(stderr, "[FATAL] ss_build_consensus_single_shot(nv=%d) failed!\n", nv); return 1;
            }
            if (nv == 1640 && mi == 0) saved_act_rows = act_rows;

            qg_verifier_policy_t pol; memset(&pol, 0, sizeof(pol));
            memcpy(pol.expected_network_id, ep->dom.network_id, 16);
            pol.expected_protocol_version = ep->dom.protocol_version;
            pol.expected_epoch            = ep->dom.epoch;
            memcpy(pol.expected_stake_root, frozen_stake_root, 32);
            pol.authenticated_total_stake = total_epoch_stake;
            pol.required_profile_id       = QG_PROF_ID_16B_W4_3ARY;
            pol.min_root_queries          = q_list[mi];
            pol.min_root_pow_bits         = pow_list[mi];

            double pr_t[7], pr_s25[7], vr_t[7];
            int cerr = 0;
            for (int r = 0; r < 7; r++) {
                double t0 = now_sec();
                ss_stark_prove(&pool, mem, sys, pub_dig, q_list[mi], pow_list[mi], 0, NULL, NULL, &cert->proof);
                double t1 = now_sec();
                if (!ss_verify_finality_cert(cert, &pol, &cerr)) {
                    fprintf(stderr, "[FATAL] ss_verify_finality_cert(nv=%d, mi=%d) FAILED err=%d!\n", nv, mi, cerr); return 1;
                }
                double t2 = now_sec();
                pr_t[r] = (t1 - t0) * 1e3;
                vr_t[r] = (t2 - t1) * 1e3;

                /* Also measure post-Stage1 (WAN-overlapped Stage 2..5) latency! */
                double tw0 = now_sec();
                ss_stark_prove(&pool, mem, sys, pub_dig, q_list[mi], pow_list[mi], 1, NULL, NULL, &cert->proof);
                double tw1 = now_sec();
                pr_s25[r] = (tw1 - tw0) * 1e3;
            }
            qsort(pr_t,   7, sizeof(double), cmp_d);
            qsort(pr_s25, 7, sizeof(double), cmp_d);
            qsort(vr_t,   7, sizeof(double), cmp_d);
            struct rusage ru; getrusage(RUSAGE_SELF, &ru);
            double pct = 100.0 * (double)cert->proven_stake / (double)total_epoch_stake;
            printf("  %-48s | %4dv (%5.1f%%) | Rows=%6u/%u | Cold=%6.1fms (Min=%5.1f) | WAN-S2..5=%5.1fms | Cert=%5.1f KB | 1C-Ver=%5.2fms | RSS=%.0f MB\n",
                   m_lbl[mi], nv, pct, act_rows, SS_HASH_LIMIT, pr_t[3], pr_t[0], pr_s25[3],
                   ss_finality_cert_wire_bytes(cert) / 1024.0, vr_t[3], ru.ru_maxrss / 1024.0);
        }
    }

    /* =========================================================================
     * [2] POLICY GATE + MULTI-PROOF TAMPER + ADVERSARIAL WITNESS/COLUMN FUZZER!
     * ========================================================================= */
    ep->dom.cert_type = QG_CERT_FAST_80;
    ss_populate_cert_pub(ep, vals, total_epoch_stake, 1640, cert, &cp);
    uint8_t pub_dig[32]; ss_hash_consensus_pub(&cp, pub_dig);
    if (!ss_build_consensus_single_shot(&cp, ep, vals, sys, mem->inputs, &saved_act_rows)) return 1;
    ss_stark_prove(&pool, mem, sys, pub_dig, q_list[0], pow_list[0], 0, NULL, NULL, &cert->proof);

    qg_verifier_policy_t pol; memset(&pol, 0, sizeof(pol));
    memcpy(pol.expected_network_id, ep->dom.network_id, 16);
    pol.expected_protocol_version = ep->dom.protocol_version;
    pol.expected_epoch            = ep->dom.epoch;
    memcpy(pol.expected_stake_root, frozen_stake_root, 32);
    pol.authenticated_total_stake = total_epoch_stake;
    pol.required_profile_id       = QG_PROF_ID_16B_W4_3ARY;
    pol.min_root_queries          = q_list[0];
    pol.min_root_pow_bits         = pow_list[0];

    int err = 0, pol_rej = 0;
    if (!ss_verify_finality_cert(cert, &pol, &err)) { fprintf(stderr, "[FATAL] Honest cert rejected err=%d!\n", err); return 1; }
    /* 1. Wrong expected_stake_root */
    { qg_verifier_policy_t bp = pol; bp.expected_stake_root[0] ^= 1u; if (ss_verify_finality_cert(cert, &bp, &err)) return 1; pol_rej++; }
    /* 2. Policy query-count downgrade rejected */
    { *bad_cert = *cert; bad_cert->proof.hdr.n_queries = q_list[0] - 1; if (ss_verify_finality_cert(bad_cert, &pol, &err)) return 1; pol_rej++; }
    /* 3. Policy PoW-bits downgrade rejected */
    { *bad_cert = *cert; bad_cert->proof.hdr.pow_bits = pow_list[0] - 1; if (ss_verify_finality_cert(bad_cert, &pol, &err)) return 1; pol_rej++; }
    /* 4. Unauthenticated total-stake inflation */
    { *bad_cert = *cert; bad_cert->epoch_total_stake += 1ULL; if (ss_verify_finality_cert(bad_cert, &pol, &err)) return 1; pol_rej++; }
    /* 5. Trailing garbage auth_node in canonical dedup multi-proof */
    { *bad_cert = *cert; bad_cert->proof.mp0.n_auth++; if (ss_verify_finality_cert(bad_cert, &pol, &err)) return 1; pol_rej++; }
    /* 6. Auth-node bit-flip in `fri_mp[1]` */
    { *bad_cert = *cert; bad_cert->proof.fri_mp[1].auth_nodes[0][3] ^= 0x80u; if (ss_verify_finality_cert(bad_cert, &pol, &err)) return 1; pol_rej++; }
    /* 7. Leaf0 polynomial bit-flip */
    { *bad_cert = *cert; bad_cert->proof.leaf0_polys[0][1][0][2].w[0] ^= 1u; if (ss_verify_finality_cert(bad_cert, &pol, &err)) return 1; pol_rej++; }
    /* 8. FRI leaf element flip */
    { *bad_cert = *cert; ((uint8_t *)&bad_cert->proof.fri_leaves[0][0][3])[0] ^= 1u; if (ss_verify_finality_cert(bad_cert, &pol, &err)) return 1; pol_rej++; }
    /* 9. PoW nonce flip */
    { *bad_cert = *cert; bad_cert->proof.hdr.pow_nonce ^= 1ULL; if (ss_verify_finality_cert(bad_cert, &pol, &err)) return 1; pol_rej++; }
    /* 10. Bitfield tamper */
    { *bad_cert = *cert; bad_cert->bitfield[10] ^= 1u; if (ss_verify_finality_cert(bad_cert, &pol, &err)) return 1; pol_rej++; }
    printf("\n[POLICY & MULTI-PROOF GATE] %d/%d policy, trailing-auth, leaf, FRI, PoW & bitfield attacks REJECTED: PASS\n", pol_rej, pol_rej);

    /* Adversarial S-box-consistent wire + stake-adder carry + trace column mutation suite (12 trials @ Q=64, 0 PoW) */
    uint8_t *base_in = (uint8_t *)malloc((size_t)N_HASHES * 64u);
    memcpy(base_in, mem->inputs, (size_t)N_HASHES * 64u);
    uint64_t frng = 0x9E3779B97F4A7C15ULL;
    int fuzz_rej = 0, n_fuzz = 12;
    for (int t = 0; t < n_fuzz; t++) {
        frng ^= frng >> 12; frng ^= frng << 25; frng ^= frng >> 27;
        uint64_t rv = frng * 0x2545F4914F6CDD1DULL;
        memcpy(mem->inputs, base_in, (size_t)N_HASHES * 64u);
        int kind = t % 3;
        if (kind == 0) {
            uint32_t row = (uint32_t)(rv % saved_act_rows);
            mem->inputs[(size_t)row * 64u + ((rv >> 16) & 63u)] ^= (uint8_t)(1u << ((rv >> 24) & 7u));
            ss_stark_prove(&pool, mem, sys, pub_dig, 64, 0, 0, NULL, NULL, &bad_cert->proof);
        } else if (kind == 1) {
            uint32_t slot = (uint32_t)(rv % 1640u);
            mem->inputs[(size_t)(SS_HASH_LIMIT + slot) * 64u + ((rv >> 16) % 32u)] ^= (uint8_t)(1u << ((rv >> 24) & 7u));
            ss_stark_prove(&pool, mem, sys, pub_dig, 64, 0, 0, NULL, NULL, &bad_cert->proof);
        } else {
            ss_trace_mut_t tm = { (int)(rv % 3u), (uint32_t)((rv >> 8) % (N_BYTES_POLY * 8u)) };
            ss_stark_prove(&pool, mem, sys, pub_dig, 64, 0, 0, ss_apply_trace_mut, &tm, &bad_cert->proof);
        }
        int ferr = 0;
        if (ss_stark_verify_full(sys, pub_dig, &bad_cert->proof, &ferr)) {
            fprintf(stderr, "[FATAL] Adversarial single-shot mutation trial %d (kind=%d) ACCEPTED!\n", t, kind); return 1;
        }
        fuzz_rej++;
    }
    printf("[ADVERSARIAL FUZZ GATE] %d/%d S-box-consistent wire, stake-adder & trace column mutations REJECTED: PASS\n", fuzz_rej, n_fuzz);

    free(base_in); free(sys); free(cert); free(bad_cert); free(ep); free(vals); free(v0_tree); free(mem);
    pool_shutdown(&pool);
    return 0;
}
