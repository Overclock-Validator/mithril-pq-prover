/* ============================================================================
 * EXP 0B: EXACT SERIALIZED BYTE BREAKDOWN OF GEN 8 SINGLE-SHOT PROOFS
 *   Read-only includes `binius_gpu/grostl_binius_v6.c` and
 *   `binius_gpu/qg_ss_prover_verifier.h` (zero modifications to `binius_gpu/`).
 *   Prints exact single-byte-reconciled breakdown for:
 *     - Std-128F (126q, 32B digest, RS21, Rate 1/4)
 *     - Cat1-256F (156q & 190q, 32B digest, RS21, Rate 1/4)
 *     - HighQROM-256F (156q & 228q, 48B 384b-cap digest, RS22, Rate 1/8)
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
#include "../binius_gpu/grostl_binius_v6.c"
#include "../binius_gpu/qg_ss_prover_verifier.h"

static void dump_ss_breakdown(const char *label, const ss_finality_cert_t *cert) {
    const ss_proof_t *pf = &cert->proof;
    const ss_hdr_t *h = &pf->hdr;

    /* 1. Public consensus certificate header (external to STARK proof) */
    size_t pub_b = 78u + 12u + 32u + 16u + 256u + 4u + (size_t)cert->n_total_votes * 4u;

    /* 2. STARK Header breakdown (exact field-by-field + struct padding check) */
    size_t b_fs_frame  = sizeof(h->fs_pub_digest) + sizeof(h->n_queries) + sizeof(h->pow_bits);
    size_t b_pow       = sizeof(h->pow_nonce);
    size_t b_roots     = sizeof(h->commit_root) + sizeof(h->fri_roots);
    size_t b_f_final   = sizeof(h->F_final);

    size_t b_zc        = sizeof(h->zc_q0) + sizeof(h->zc_q2) + sizeof(h->zc_q3)
                       + sizeof(h->X_claim) + sizeof(h->Y_claim);
    size_t b_adder     = sizeof(h->add_q0) + sizeof(h->add_q2) + sizeof(h->add_q3) + sizeof(h->add_claims);
    size_t b_wiring    = sizeof(h->ww_s0) + sizeof(h->ww_s2) + sizeof(h->M_sub_claim) + sizeof(h->O_sub_claim);
    size_t b_rs        = sizeof(h->s_partial_A) + sizeof(h->s_partial_B) + sizeof(h->s_partial_C);
    size_t b_wsc       = sizeof(h->wsc_s0) + sizeof(h->wsc_s2) + sizeof(h->t_claim);
    size_t b_fsc       = sizeof(h->fsc_s0) + sizeof(h->fsc_s2);
    size_t b_sc_all    = b_zc + b_adder + b_wiring + b_rs + b_wsc + b_fsc;

    size_t hdr_fields_sum = b_fs_frame + b_pow + b_roots + b_f_final + b_sc_all;
    size_t hdr_pad        = sizeof(ss_hdr_t) - hdr_fields_sum;

    /* 3. Initial oracle & FRI openings (exact deduplicated multiproofs!) */
    size_t b_leaf0_vals = (size_t)pf->mp0.n_unique * (sizeof(gf128_t) * SS_N_CHUNKS * 16u);
    size_t b_path0      = (size_t)pf->mp0.n_auth * QROM_DIGEST_BYTES;

    size_t b_fri_vals = 0, b_fri_paths = 0;
    for (int r = 0; r < SS_FRI_ROUNDS; r++) {
        b_fri_vals  += (size_t)pf->fri_mp[r].n_unique * (sizeof(ss_fe_t) * SS_FRI_ARITY);
        b_fri_paths += (size_t)pf->fri_mp[r].n_auth * QROM_DIGEST_BYTES;
    }

    size_t stark_sum = sizeof(ss_hdr_t) + b_leaf0_vals + b_path0 + b_fri_vals + b_fri_paths;
    size_t stark_ref = ss_proof_wire_bytes(pf);
    size_t cert_sum  = pub_b + stark_sum;
    size_t cert_ref  = ss_finality_cert_wire_bytes(cert);

    printf("==================================================================================\n");
    printf("GEN 8 EXACT BYTE BREAKDOWN | %s | Q=%d | Dig=%dB | Rate=1/%u | Votes=%d\n",
           label, h->n_queries, QROM_DIGEST_BYTES, 1u << LOG_RATE, cert->n_total_votes);
    printf("  Reconcile STARK: %zu == %zu (%s) | Cert: %zu == %zu (%s) | hdr_pad=%zu B\n",
           stark_sum, stark_ref, (stark_sum == stark_ref) ? "EXACT" : "DIFF",
           cert_sum, cert_ref, (cert_sum == cert_ref) ? "EXACT" : "DIFF", hdr_pad);
    printf("----------------------------------------------------------------------------------\n");
    printf("  STARK PROOF ONLY (Total = %zu B = %.2f KiB):\n", stark_sum, stark_sum / 1024.0);
    printf("    1. Initial oracle values (leaf0)   : %7zu B (%5.1f%%)  [u0=%3u/%d x %zu B]\n",
           b_leaf0_vals, 100.0 * b_leaf0_vals / stark_sum,
           pf->mp0.n_unique, h->n_queries, sizeof(gf128_t) * SS_N_CHUNKS * 16u);
    printf("    2. Initial Merkle multiproof       : %7zu B (%5.1f%%)  [a0=%4u x %d B, depth=%d]\n",
           b_path0, 100.0 * b_path0 / stark_sum, pf->mp0.n_auth, QROM_DIGEST_BYTES, LOG_RS - 1);
    printf("    3. FRI oracle values (4 layers)    : %7zu B (%5.1f%%)  [arity=%u x %zu B]\n",
           b_fri_vals, 100.0 * b_fri_vals / stark_sum, SS_FRI_ARITY, sizeof(ss_fe_t));
    for (int r = 0; r < SS_FRI_ROUNDS; r++) {
        printf("       - FRI L%d (depth=%2d, leaves=%6u): u=%3u (%6zu B), auth=%4u (%6zu B)\n",
               r, SS_FRI_DEPTH[r], SS_FRI_N_LEAVES[r],
               pf->fri_mp[r].n_unique, (size_t)pf->fri_mp[r].n_unique * sizeof(ss_fe_t) * SS_FRI_ARITY,
               pf->fri_mp[r].n_auth, (size_t)pf->fri_mp[r].n_auth * QROM_DIGEST_BYTES);
    }
    printf("    4. FRI Merkle multiproof (4 lyrs)  : %7zu B (%5.1f%%)\n",
           b_fri_paths, 100.0 * b_fri_paths / stark_sum);
    printf("    5. Sumchecks + Ring-Switching      : %7zu B (%5.1f%%)\n",
           b_sc_all, 100.0 * b_sc_all / stark_sum);
    printf("       - S-box Zerocheck               : %7zu B\n", b_zc);
    printf("       - Stake Adder Sumcheck          : %7zu B\n", b_adder);
    printf("       - Wiring Sumcheck               : %7zu B\n", b_wiring);
    printf("       - Ring-Switching (s_partial*3)  : %7zu B\n", b_rs);
    printf("       - Outer + FRI-Coupled SC        : %7zu B  [WSC=%zu, FSC=%zu]\n", b_wsc + b_fsc, b_wsc, b_fsc);
    printf("    6. Roots + F_final + PoW + Framing : %7zu B (%5.1f%%)  [roots=%zu F_fin=%zu pow=%zu frm=%zu pad=%zu]\n",
           b_roots + b_f_final + b_pow + b_fs_frame + hdr_pad,
           100.0 * (b_roots + b_f_final + b_pow + b_fs_frame + hdr_pad) / stark_sum,
           b_roots, b_f_final, b_pow, b_fs_frame, hdr_pad);
    printf("    >> STARK SPLIT: Opened Values = %zu B (%.1f%%) | Merkle Paths = %zu B (%.1f%%) | SC+RS+Hdr = %zu B (%.1f%%)\n",
           b_leaf0_vals + b_fri_vals, 100.0 * (b_leaf0_vals + b_fri_vals) / stark_sum,
           b_path0 + b_fri_paths, 100.0 * (b_path0 + b_fri_paths) / stark_sum,
           sizeof(ss_hdr_t), 100.0 * sizeof(ss_hdr_t) / stark_sum);
    printf("  + PUBLIC CONSENSUS HEADER            : %7zu B (nonces=%d*4=%d B, bitfield=256 B, meta=142 B)\n",
           pub_b, cert->n_total_votes, cert->n_total_votes * 4);
    printf("  = FULL FINALITY CERT WIRE TOTAL      : %7zu B (%.2f KiB)\n", cert_sum, cert_sum / 1024.0);
    printf("==================================================================================\n\n");
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    init_algebra_tables();
    if (!init_gf256_tower() || !ss_init_artin_schreier_ntt()) { fprintf(stderr, "init failed\n"); return 1; }

    ccd_pool_t pool; pool_init_pinned(&pool, 0, 16);
    ss_mem_t *mem = (ss_mem_t *)ss_alloc64(sizeof(ss_mem_t));
    ss_mem_init(mem);

    qg_epoch_state_t *ep = (qg_epoch_state_t *)calloc(1, sizeof(qg_epoch_state_t));
    qg_vote_wit_t *vals = (qg_vote_wit_t *)calloc(QG_N_VALIDATORS, sizeof(qg_vote_wit_t));
    memcpy(ep->dom.network_id, "SOLANA-SS-ROOT", 14);
    ep->dom.protocol_version = 0x00010000u;
    ep->dom.subepoch_id = 5u; ep->dom.epoch = 950ULL; ep->dom.slot = 410000100ULL;
    ep->dom.window_offset = 100u; ep->dom.vote_type = QG_VOTE_NOTARIZE; ep->dom.cert_type = QG_CERT_FAST_80;
    ep->prof = QG_PROF_16B_W4_3ARY;
    uint32_t oidx = ep->dom.window_offset * 8u + ep->dom.vote_type;
    uint64_t rng = 0xCAFEBABE98765432ULL, total_stake = 0;
    for (int v = 0; v < QG_N_VALIDATORS; v++) {
        uint64_t st = 100000000ULL + (uint64_t)(QG_N_VALIDATORS - v) * 777ULL;
        qg_validator_keygen_fixed(&ep->prof, ep->dom.epoch, ep->dom.subepoch_id, oidx, (uint16_t)v, st, &rng, &vals[v]);
        total_stake += st;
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
    memset(ep->dom.block_commitment, 0x5A, 32);
    uint8_t cons_dig[32]; qg_hash_domain_ctx(&ep->dom, cons_dig);
    for (int v = 0; v < 1640; v++)
        qg_validator_sign_vote(&ep->prof, ep->dom.epoch, ep->dom.subepoch_id, oidx, cons_dig, &vals[v]);

    ss_lin_sys_t *sys = (ss_lin_sys_t *)calloc(1, sizeof(ss_lin_sys_t));
    ss_finality_cert_t *cert = (ss_finality_cert_t *)calloc(1, sizeof(ss_finality_cert_t));
    ss_consensus_pub_t cp;
    memset(cert, 0, sizeof(*cert)); memset(&cp, 0, sizeof(cp));
    cert->dom = cp.dom = ep->dom; cert->prof = cp.prof = ep->prof;
    memcpy(cert->epoch_stake_root, ep->epoch_stake_root, 32);
    memcpy(cp.epoch_stake_root, ep->epoch_stake_root, 32);
    cert->epoch_total_stake = total_stake;
    cert->n_total_votes = cp.n_votes = 1640;
    uint64_t p_stake = 0;
    for (int v = 0; v < 1640; v++) {
        cp.val_ids[v] = (uint16_t)v; cp.nonces[v] = vals[v].nonce_c; cert->nonces[v] = vals[v].nonce_c;
        cert->bitfield[v >> 3] |= (uint8_t)(1u << (v & 7)); p_stake += vals[v].stake_u64;
    }
    cert->proven_stake = cp.proven_stake_u64 = p_stake;

    uint8_t pub_dig[32]; ss_hash_consensus_pub(&cp, pub_dig);
    uint32_t act_rows = 0;
    if (!ss_build_consensus_single_shot(&cp, ep, vals, sys, mem->inputs, &act_rows)) return 1;

    qg_verifier_policy_t pol; memset(&pol, 0, sizeof(pol));
    memcpy(pol.expected_network_id, ep->dom.network_id, 16);
    pol.expected_protocol_version = ep->dom.protocol_version;
    pol.expected_epoch = ep->dom.epoch;
    memcpy(pol.expected_stake_root, ep->epoch_stake_root, 32);
    pol.authenticated_total_stake = total_stake;
    pol.required_profile_id = QG_PROF_ID_16B_W4_3ARY;

#ifdef SS_STD128
    const int n_modes = 1; const int q_list[2] = { 126, 0 };
    const char *lbl[2] = { "Gen8 Std-128F (126q+20b, 104.7b UDR)", "" };
#elif defined(SS_HIGHQROM)
    const int n_modes = 2; const int q_list[2] = { 156, 228 };
    const char *lbl[2] = { "Gen8 HighQROM-256F (156q+20b, 93.1b Johnson)", "Gen8 HighQROM-256F (228q+20b, 100.8b UDR)" };
#else
    const int n_modes = 2; const int q_list[2] = { 156, 190 };
    const char *lbl[2] = { "Gen8 Cat1-256F (156q+20b, 70.9b Johnson)", "Gen8 Cat1-256F (190q+20b, 70.6b UDR)" };
#endif

    for (int mi = 0; mi < n_modes; mi++) {
        pol.min_root_queries = q_list[mi]; pol.min_root_pow_bits = 0;
        ss_stark_prove(&pool, mem, sys, pub_dig, q_list[mi], 0, 0, NULL, NULL, &cert->proof);
        int cerr = 0;
        if (!ss_verify_finality_cert(cert, &pol, &cerr)) {
            fprintf(stderr, "Verify FAILED mi=%d err=%d\n", mi, cerr); return 1;
        }
        dump_ss_breakdown(lbl[mi], cert);
    }

    free(cert); free(sys); free(vals); free(ep); free(mem);
    return 0;
}
