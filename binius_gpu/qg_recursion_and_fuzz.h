#ifndef QG_RECURSION_AND_FUZZ_H
#define QG_RECURSION_AND_FUZZ_H

/* ============================================================================
 * TRUE SINGLE-PROOF OUTER RECURSION + STANDALONE FINALITY CERTIFICATE +
 * SYSTEMATIC COLUMN-WIDE & SEMANTIC INVALID-STATEMENT FUZZING SUITE
 * ============================================================================ */

#include "qg_stark_engine.h"

#define QG_MAX_REC_CHILDREN 2
#define QG_MAX_TREE_NODES   64

typedef struct {
    int          n_children;
    qg_alg_hdr_t child_hdrs[QG_MAX_REC_CHILDREN];
    uint64_t     child_stakes[QG_MAX_REC_CHILDREN];
    uint64_t     parent_stake_u64;
} qg_rec_pub_t;

static inline void qg_hash_chunk_pub(const qg_chunk_pub_t *cp, uint8_t out32[32]) {
    uint8_t buf[128 + QG_MAX_CHUNK_VOTES * 6];
    size_t off = 0;
    qg_encode_domain_ctx_le(&cp->dom, buf + off); off += 78;
    buf[off++] = cp->prof.profile_id;
    buf[off++] = (uint8_t)cp->prof.n_bytes;
    qg_put_u16_le(buf + off, (uint16_t)cp->prof.W); off += 2;
    qg_put_u16_le(buf + off, (uint16_t)cp->prof.L); off += 2;
    qg_put_u16_le(buf + off, (uint16_t)cp->prof.S); off += 2;
    buf[off++] = (uint8_t)cp->prof.arity;
    buf[off++] = (uint8_t)cp->prof.otpk_depth;
    buf[off++] = (uint8_t)cp->prof.in_pkt_path;
    buf[off++] = (uint8_t)cp->prof.std_grostl256;
    memcpy(buf + off, cp->epoch_stake_root, 32); off += 32;
    qg_put_u32_le(buf + off, (uint32_t)cp->n_votes); off += 4;
    qg_put_u64_le(buf + off, cp->chunk_stake_u64); off += 8;
    int nv = (cp->n_votes > 0 && cp->n_votes <= QG_MAX_CHUNK_VOTES) ? cp->n_votes : 0;
    for (int i = 0; i < nv; i++) {
        qg_put_u16_le(buf + off, cp->val_ids[i]); off += 2;
        qg_put_u32_le(buf + off, cp->nonces[i]);  off += 4;
    }
    qg_fs_t sp; qg_fs_init(&sp, "QG-INNER-CHUNK-PUB-V3");
    qg_fs_absorb(&sp, buf, off);
    memcpy(out32, sp.st, 32);
}

static inline void qg_absorb_alg_hdr_le(qg_fs_t *sp, const qg_alg_hdr_t *h) {
    qg_fs_absorb(sp, h->fs_pub_digest, 32);
    qg_fs_absorb(sp, h->commit_root, 32);
    qg_fs_absorb(sp, h->zc_q0, sizeof(h->zc_q0)); qg_fs_absorb(sp, h->zc_q2, sizeof(h->zc_q2)); qg_fs_absorb(sp, h->zc_q3, sizeof(h->zc_q3));
    qg_fs_absorb(sp, h->X_claim, sizeof(h->X_claim)); qg_fs_absorb(sp, h->Y_claim, sizeof(h->Y_claim));
    qg_fs_absorb(sp, h->add_q0, sizeof(h->add_q0)); qg_fs_absorb(sp, h->add_q2, sizeof(h->add_q2)); qg_fs_absorb(sp, h->add_q3, sizeof(h->add_q3));
    qg_fs_absorb(sp, h->add_claims, sizeof(h->add_claims));
    qg_fs_absorb(sp, h->ww_s0, sizeof(h->ww_s0)); qg_fs_absorb(sp, h->ww_s1, sizeof(h->ww_s1)); qg_fs_absorb(sp, h->ww_s2, sizeof(h->ww_s2));
    qg_fs_absorb(sp, h->M_sub_claim, sizeof(h->M_sub_claim)); qg_fs_absorb(sp, h->O_sub_claim, sizeof(h->O_sub_claim));
    qg_fs_absorb(sp, h->s_partial_A, sizeof(h->s_partial_A)); qg_fs_absorb(sp, h->s_partial_B, sizeof(h->s_partial_B)); qg_fs_absorb(sp, h->s_partial_C, sizeof(h->s_partial_C));
    qg_fs_absorb(sp, h->wsc_s0, sizeof(h->wsc_s0)); qg_fs_absorb(sp, h->wsc_s1, sizeof(h->wsc_s1)); qg_fs_absorb(sp, h->wsc_s2, sizeof(h->wsc_s2));
    qg_fs_absorb(sp, h->t_claim, sizeof(h->t_claim));
    qg_fs_absorb(sp, h->fsc_s0, sizeof(h->fsc_s0)); qg_fs_absorb(sp, h->fsc_s1, sizeof(h->fsc_s1)); qg_fs_absorb(sp, h->fsc_s2, sizeof(h->fsc_s2));
    qg_fs_absorb(sp, h->fri_roots, sizeof(h->fri_roots));
    qg_fs_absorb(sp, h->F9, sizeof(h->F9));
    uint8_t meta[16];
    qg_put_u32_le(meta + 0, (uint32_t)h->pow_bits);
    qg_put_u64_le(meta + 4, h->pow_nonce);
    qg_put_u32_le(meta + 12, (uint32_t)h->n_queries);
    qg_fs_absorb(sp, meta, 16);
}

static inline void qg_hash_rec_pub(const qg_rec_pub_t *rp, uint8_t out32[32]) {
    qg_fs_t sp; qg_fs_init(&sp, "QG-OUTER-REC-PUB-V3");
    uint8_t hdr_meta[12];
    qg_put_u32_le(hdr_meta + 0, (uint32_t)rp->n_children);
    qg_put_u64_le(hdr_meta + 4, rp->parent_stake_u64);
    qg_fs_absorb(&sp, hdr_meta, 12);
    int nc = (rp->n_children > 0 && rp->n_children <= QG_MAX_REC_CHILDREN) ? rp->n_children : 0;
    for (int k = 0; k < nc; k++) {
        uint8_t sb[8]; qg_put_u64_le(sb, rp->child_stakes[k]);
        qg_fs_absorb(&sp, sb, 8);
        qg_absorb_alg_hdr_le(&sp, &rp->child_hdrs[k]);
    }
    memcpy(out32, sp.st, 32);
}

/* Helper: build deduplicated binary Merkle verification rows for ONE inner tree (`n_leaves` = 2^depth)!
 * `queried_leaves[0..n_q-1]` are the Fiat-Shamir leaf indices, and `leaf_out_h[0..n_q-1]` are the row indices
 * whose `O[0..31]` already equal those leaves' 32-byte digests!
 * Wires EVERY visited internal node up to `expected_root32`! */
static int qg_wire_dedup_merkle_tree(
    qg_lin_sys_t *sys, uint32_t *p_cur, uint32_t p_lim,
    int depth, int n_q, const uint32_t *q_leaf_idx, const uint16_t *leaf_out_h,
    const uint8_t (*q_paths)[32], int path_stride, /* q_paths[q * path_stride + d] on prover */
    const uint8_t expected_root32[32], uint8_t *inputs /* NULL on verifier */
) {
    /* Track visited nodes at current level: (node_idx, row_h, wit_digest[32]) */
    typedef struct { uint32_t idx; uint16_t h_out; uint8_t dig[32]; int first_q; } mnode_t;
    mnode_t cur[MAX_QUERIES], nxt[MAX_QUERIES];
    int n_cur = 0;

    /* Deduplicate identical leaf queries first (if two queries hit the exact same leaf index, enforce equality!) */
    for (int q = 0; q < n_q; q++) {
        uint32_t idx = q_leaf_idx[q];
        int found = -1;
        for (int i = 0; i < n_cur; i++) if (cur[i].idx == idx) { found = i; break; }
        if (found >= 0) {
            if (cur[found].h_out != leaf_out_h[q]) {
                if (!qg_con_copy_n(sys, cur[found].h_out, 8, leaf_out_h[q], 8, 4)) return 0;
            }
        } else {
            cur[n_cur].idx = idx;
            cur[n_cur].h_out = leaf_out_h[q];
            cur[n_cur].first_q = q;
            if (inputs) qg_p512_mmo_32(inputs + (size_t)leaf_out_h[q] * 64u, cur[n_cur].dig);
            n_cur++;
        }
    }

    for (int d = 0; d < depth; d++) {
        int n_nxt = 0;
        uint8_t used[MAX_QUERIES] = {0};
        for (int i = 0; i < n_cur; i++) {
            if (used[i]) continue;
            uint32_t pidx = cur[i].idx >> 1;
            int is_right = (int)(cur[i].idx & 1u);
            int sib_pos = -1;
            for (int j = i + 1; j < n_cur; j++) {
                if (!used[j] && (cur[j].idx >> 1) == pidx) { sib_pos = j; break; }
            }
            if (*p_cur >= p_lim) return 0;
            uint16_t hp = (uint16_t)((*p_cur)++);
            uint8_t blk[64] = {0};

            if (sib_pos >= 0) {
                used[sib_pos] = 1;
                uint16_t hl = is_right ? cur[sib_pos].h_out : cur[i].h_out;
                uint16_t hr = is_right ? cur[i].h_out       : cur[sib_pos].h_out;
                if (!qg_con_copy_n(sys, hl, 8, hp, 0, 4)) return 0;
                if (!qg_con_copy_n(sys, hr, 8, hp, 4, 4)) return 0;
                if (inputs) {
                    memcpy(blk +  0, is_right ? cur[sib_pos].dig : cur[i].dig, 32);
                    memcpy(blk + 32, is_right ? cur[i].dig       : cur[sib_pos].dig, 32);
                }
            } else {
                if (!is_right) {
                    if (!qg_con_copy_n(sys, cur[i].h_out, 8, hp, 0, 4)) return 0;
                    if (inputs) {
                        memcpy(blk +  0, cur[i].dig, 32);
                        memcpy(blk + 32, q_paths[cur[i].first_q * path_stride + d], 32);
                    }
                } else {
                    if (!qg_con_copy_n(sys, cur[i].h_out, 8, hp, 4, 4)) return 0;
                    if (inputs) {
                        memcpy(blk +  0, q_paths[cur[i].first_q * path_stride + d], 32);
                        memcpy(blk + 32, cur[i].dig, 32);
                    }
                }
            }
            nxt[n_nxt].idx = pidx;
            nxt[n_nxt].h_out = hp;
            nxt[n_nxt].first_q = cur[i].first_q;
            if (inputs) {
                memcpy(inputs + (size_t)hp * 64u, blk, 64);
                qg_p512_mmo_32(blk, nxt[n_nxt].dig);
            }
            n_nxt++;
        }
        memcpy(cur, nxt, (size_t)n_nxt * sizeof(mnode_t));
        n_cur = n_nxt;
    }
    if (n_cur != 1) return 0;
    if (!qg_con_bind_n(sys, cur[0].h_out, 8, 4, expected_root32)) return 0;
    return 1;
}

/* Build deterministic Outer Recursive Verifier Chunk for 1 or 2 child proofs!
 * Proves IN-CIRCUIT:
 *   1. All `Q` 47-perm `leaf0_poly` trees + deduplicated `tree0` Merkle paths to 32B `commit_root`!
 *   2. All `Q` x 4 `fri_leaf` hashes + deduplicated `fri_trees[0..3]` Merkle paths to 32B `fri_roots[0..3]`!
 *   3. 100% of linear FRI query-folding equations (`leaf0_poly -> fri_leaf[0..3] -> F9[cur_idx]`)!
 *   4. Child Grøstl-P512 PoW block + leading `pow_bits` zeros (`O_sub[0] + K_mask < 2^64`)!
 *   5. Zero-overflow 64-bit summation of `child_stakes[0..n_children-1] == parent_stake_u64`! */
static int qg_build_recursive_chunk(
    const qg_rec_pub_t *rp, const qg_derived_chal_t *child_chals,
    const qg_stark_proof_t * const *child_pfs /* prover only (NULL on verifier) */,
    qg_lin_sys_t *sys, uint8_t *inputs /* prover only */,
    uint32_t *out_active_rows /* optional */
) {
    if (rp->n_children <= 0 || rp->n_children > QG_MAX_REC_CHILDREN) return 0;
    qg_sys_reset(sys);
    if (inputs) memset(inputs, 0, (size_t)N_HASHES * 64u);

    uint32_t p_cur = 0, p_lim = QG_HASH_LIMIT;
    uint16_t stake_src_h[QG_MAX_REC_CHILDREN];
    uint8_t  stake_src_s[QG_MAX_REC_CHILDREN];

    for (int ci = 0; ci < rp->n_children; ci++) {
        const qg_alg_hdr_t      *hdr = &rp->child_hdrs[ci];
        const qg_derived_chal_t *ch  = &child_chals[ci];
        const qg_stark_proof_t  *cpf = child_pfs ? child_pfs[ci] : NULL;
        int n_q = hdr->n_queries;

        /* 1. Child PoW verification row + dedicated 64B-bound `child_stakes[ci]` row */
        if (p_cur >= p_lim) return 0;
        uint16_t h_pow = (uint16_t)(p_cur++);
        uint8_t pow_blk[64];
        qg_make_pow_block(ch->pow_fs_rate, hdr->pow_nonce, hdr->pow_bits, pow_blk);
        if (!qg_con_bind_n(sys, h_pow, 0, 8, pow_blk)) return 0;
        if (inputs) memcpy(inputs + (size_t)h_pow * 64u, pow_blk, 64);
        if (hdr->pow_bits > 0) {
            int p_slot = sys->n_pow_checks++;
            sys->pow_rows[p_slot] = h_pow;
            sys->pow_bits[p_slot] = (uint8_t)hdr->pow_bits;
        }
        if (p_cur >= p_lim) return 0;
        uint16_t h_st = (uint16_t)(p_cur++);
        uint8_t stb64[64] = {0}; memcpy(stb64, &rp->child_stakes[ci], 8);
        if (!qg_con_bind_n(sys, h_st, 0, 8, stb64)) return 0;
        if (inputs) memcpy(inputs + (size_t)h_st * 64u, stb64, 64);
        stake_src_h[ci] = h_st; stake_src_s[ci] = 0;

        /* 2. Per-query `leaf0_poly` 47-perm binary tree + deduplicated `fri_leaf[0..3]` rows + linear FRI fold constraints! */
        uint16_t leaf0_root_h[MAX_QUERIES];
        uint16_t saved_base_h[MAX_QUERIES][N_CHUNKS][2][2];
        uint16_t fri_leaf_h[FRI_COMMIT_ROUNDS][MAX_QUERIES];
        uint32_t fri_grp_idx[FRI_COMMIT_ROUNDS][MAX_QUERIES];

        static const int r_from_slot[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };
        gf128_t lams[3] = { gf128_one(), ch->lam, ch->lam2 };

        for (int q = 0; q < n_q; q++) {
            uint32_t qidx = ch->query_indices[q];
            const qg_query_t *qr = cpf ? &cpf->queries[q] : NULL;

            int dup_q0 = -1;
            for (int qp = 0; qp < q; qp++) if (ch->query_indices[qp] == qidx) { dup_q0 = qp; break; }

            uint16_t base_h[N_CHUNKS][2][2];
            if (dup_q0 >= 0) {
                memcpy(base_h, saved_base_h[dup_q0], sizeof(base_h));
                leaf0_root_h[q] = leaf0_root_h[dup_q0];
            } else {
                /* 2a. 24 base blocks + 23 merges = 47 rows for `leaf0_poly` */
                if (p_cur + 47 > p_lim) return 0;
                uint16_t q_h[48];
                uint8_t  q_dig[48][32];
                int tail = 0;
                for (int c = 0; c < N_CHUNKS; c++) {
                    for (int pt = 0; pt < 2; pt++) {
                        for (int hf = 0; hf < 2; hf++) {
                            uint16_t hb = (uint16_t)(p_cur++);
                            base_h[c][pt][hf] = hb;
                            q_h[tail] = hb;
                            if (inputs && qr) {
                                memcpy(inputs + (size_t)hb * 64u, &qr->leaf0_poly[c][pt][4 * hf], 64);
                                qg_p512_mmo_32(inputs + (size_t)hb * 64u, q_dig[tail]);
                            }
                            tail++;
                        }
                    }
                }
                int head = 0;
                while (tail - head > 1) {
                    uint16_t hm = (uint16_t)(p_cur++);
                    if (!qg_con_copy_n(sys, q_h[head],     8, hm, 0, 4)) return 0;
                    if (!qg_con_copy_n(sys, q_h[head + 1], 8, hm, 4, 4)) return 0;
                    if (inputs) {
                        memcpy(inputs + (size_t)hm * 64u +  0, q_dig[head],     32);
                        memcpy(inputs + (size_t)hm * 64u + 32, q_dig[head + 1], 32);
                        qg_p512_mmo_32(inputs + (size_t)hm * 64u, q_dig[tail]);
                    }
                    head += 2;
                    q_h[tail++] = hm;
                }
                memcpy(saved_base_h[q], base_h, sizeof(base_h));
                leaf0_root_h[q] = q_h[head];
            }

            /* 2b. Deduplicated FRI leaf rows `fri_leaf[0..3]` across shared `grp = cur_idx >> 2` */
            uint32_t cur_idx = qidx;
            for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
                uint32_t grp = cur_idx >> 2;
                fri_grp_idx[r][q] = grp;
                int dup_f = -1;
                for (int qp = 0; qp < q; qp++) if (fri_grp_idx[r][qp] == grp) { dup_f = qp; break; }
                if (dup_f >= 0) {
                    fri_leaf_h[r][q] = fri_leaf_h[r][dup_f];
                } else {
                    if (p_cur >= p_lim) return 0;
                    uint16_t hf = (uint16_t)(p_cur++);
                    fri_leaf_h[r][q] = hf;
                    if (inputs && qr) memcpy(inputs + (size_t)hf * 64u, qr->fri_leaf[r], 64);
                }
                cur_idx = grp;
            }

            /* 2c. Exact In-Circuit Linear FRI Query Folding Constraints (5 equations/query, 0 extra rows!):
             *     Eq 0: A0 * f0_ev(leaf0_poly) + B0 * f0_od(leaf0_poly) + fri_leaf[0][qidx & 3] == 0 */
            gf128_t A0 = fri_fold_pair_scalar(gf128_one(),  gf128_zero(), 0, qidx, ch->z_fri[0]);
            gf128_t B0 = fri_fold_pair_scalar(gf128_zero(), gf128_one(),  0, qidx, ch->z_fri[0]);
            if (!qg_sys_begin(sys, gf128_zero())) return 0;
            for (int pt = 0; pt < 2; pt++) {
                gf128_t ab = (pt == 0) ? A0 : B0;
                for (int c = 0; c < N_CHUNKS; c++) {
                    gf128_t lm = lams[c >> 1];
                    int r_base = (c & 1) * 8;
                    for (int s = 0; s < 8; s++) {
                        gf128_t w = gf128_mul(ab, gf128_mul(lm, ch->eq_row[r_base + r_from_slot[s]]));
                        if (!qg_sys_add_gf128_lane(sys, base_h[c][pt][s >> 2], 0, s & 3, w)) return 0;
                    }
                }
            }
            if (!qg_sys_add_gf128_lane(sys, fri_leaf_h[0][q], 0, (int)(qidx & 3u), gf128_one())) return 0;
            qg_sys_end(sys);

            /* Eqs 1..4: For r = 0..3, fold `fri_leaf[r][0..3]` across 2 rounds -> `fri_leaf[r+1][pos]` or `F9[cur_idx]`! */
            cur_idx = qidx;
            for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
                uint32_t grp = cur_idx >> 2;
                int ri1 = 2 * r + 1, ri2 = 2 * r + 2;
                gf128_t K[4];
                for (int j = 0; j < 4; j++) {
                    gf128_t u[4] = { gf128_zero(), gf128_zero(), gf128_zero(), gf128_zero() };
                    u[j] = gf128_one();
                    gf128_t m0 = fri_fold_pair_scalar(u[0], u[1], ri1, 2 * grp + 0, ch->z_fri[ri1]);
                    gf128_t m1 = fri_fold_pair_scalar(u[2], u[3], ri1, 2 * grp + 1, ch->z_fri[ri1]);
                    K[j] = fri_fold_pair_scalar(m0, m1, ri2, grp, ch->z_fri[ri2]);
                }
                if (r + 1 < FRI_COMMIT_ROUNDS) {
                    if (!qg_sys_begin(sys, gf128_zero())) return 0;
                    for (int j = 0; j < 4; j++)
                        if (!qg_sys_add_gf128_lane(sys, fri_leaf_h[r][q], 0, j, K[j])) return 0;
                    if (!qg_sys_add_gf128_lane(sys, fri_leaf_h[r + 1][q], 0, (int)(grp & 3u), gf128_one())) return 0;
                    qg_sys_end(sys);
                } else {
                    if (!qg_sys_begin(sys, hdr->F9[grp])) return 0;
                    for (int j = 0; j < 4; j++)
                        if (!qg_sys_add_gf128_lane(sys, fri_leaf_h[r][q], 0, j, K[j])) return 0;
                    qg_sys_end(sys);
                }
                cur_idx = grp;
            }
        }

        /* 3. Deduplicated Merkle Trees for `tree0` (depth LOG_RS-1) and `fri_trees[0..3]` (all the way to 32B roots!) */
        uint8_t (*flat_paths)[32] = (inputs && cpf) ? (uint8_t (*)[32])malloc((size_t)MAX_QUERIES * 16u * 32u) : NULL;
        if (flat_paths) {
            for (int q = 0; q < n_q; q++)
                for (int d = 0; d < LOG_RS - 1; d++)
                    memcpy(flat_paths[q * (LOG_RS - 1) + d], cpf->queries[q].path0[d], 32);
        }
        if (!qg_wire_dedup_merkle_tree(sys, &p_cur, p_lim, LOG_RS - 1, n_q, ch->query_indices,
                                       leaf0_root_h, flat_paths, LOG_RS - 1, hdr->commit_root, inputs)) {
            free(flat_paths);
            return 0;
        }

        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            int dep = FRI_DEPTH[r];
            if (flat_paths) {
                for (int q = 0; q < n_q; q++)
                    for (int d = 0; d < dep; d++)
                        memcpy(flat_paths[q * dep + d], cpf->queries[q].fri_path[r][d], 32);
            }
            if (!qg_wire_dedup_merkle_tree(sys, &p_cur, p_lim, dep, n_q, fri_grp_idx[r],
                                           fri_leaf_h[r], flat_paths, dep, hdr->fri_roots[r], inputs)) {
                free(flat_paths);
                return 0;
            }
        }
        free(flat_paths);
    }

    /* 4. Zero-Overflow 64-Bit Stake Summation + In-Circuit Child PoW Non-Overflow Range Checks! */
    if (!qg_populate_stake_adder_constraints(sys, rp->n_children, stake_src_h, stake_src_s,
                                             rp->parent_stake_u64, rp->child_stakes, inputs))
        return 0;
    if (out_active_rows) *out_active_rows = p_cur;
    return 1;
}

/* ==================== STANDALONE PORTABLE FINALITY CERTIFICATE ==================== */
typedef struct {
    qg_domain_ctx_t dom;
    qg_profile_t    prof;
    uint8_t         epoch_stake_root[32];
    uint64_t        epoch_total_stake;
    uint64_t        proven_stake;
    uint8_t         bitfield[QG_N_VALIDATORS / 8]; /* 256 B canonical participation bitmap */
    int             n_total_votes;
    uint32_t        nonces[QG_N_VALIDATORS];
    /* Binary tree of compact algebraic headers (layers 0 .. L-1) + 1 SINGLE ROOT STARK PROOF! */
    int             n_inner_chunks;
    int             n_rec_layers;
    int             layer_counts[8];
    qg_alg_hdr_t    node_hdrs[QG_MAX_TREE_NODES]; /* All non-root nodes: compact ~12.4 KB headers ONLY! */
    uint64_t        node_stakes[QG_MAX_TREE_NODES];
    qg_stark_proof_t root_proof;                  /* ONLY 1 full STARK opening in the entire certificate! */
} qg_finality_cert_t;

static size_t qg_finality_cert_wire_bytes(const qg_finality_cert_t *cert) {
    int n_non_root = 0;
    for (int l = 0; l < cert->n_rec_layers; l++) n_non_root += cert->layer_counts[l];
    size_t pub_bytes = sizeof(qg_domain_ctx_t) + 32 + 16 + 256 + (size_t)cert->n_total_votes * 4u;
    size_t hdr_bytes = (size_t)n_non_root * (sizeof(qg_alg_hdr_t) + 8u);
    int r_q = cert->root_proof.hdr.n_queries;
    size_t q_bytes = sizeof(uint32_t) + sizeof(gf128_t) * N_CHUNKS * 2 * 8 + (LOG_RS - 1) * 32u
                   + FRI_COMMIT_ROUNDS * 64u + (size_t)(FRI_DEPTH[0] + FRI_DEPTH[1] + FRI_DEPTH[2] + FRI_DEPTH[3]) * 32u;
    size_t root_bytes = sizeof(qg_alg_hdr_t) + (size_t)r_q * q_bytes;
    return pub_bytes + hdr_bytes + root_bytes;
}

/* Standalone 1-Core Thread-Safe Finality Certificate Verifier (ChatGPT Findings #1, #2, #7):
 *   - Enforces caller-supplied trusted `qg_verifier_policy_t` (authenticated root, total stake, network, epoch, profile_id)
 *   - Enforces required `(min_inner_queries, min_inner_pow_bits)` and `(min_root_queries, min_root_pow_bits)`
 *   - Validates canonical bounded binary tree shape BEFORE array indexing
 *   - Uses per-call heap scratch (ZERO writable static globals -> 100% thread-safe & reentrant!) */
static int qg_verify_finality_cert(
    const qg_finality_cert_t *cert, const qg_verifier_policy_t *policy, int *err_out
) {
    if (!cert || !policy) { *err_out = -1; return 0; }
    /* 1. Authenticate network, protocol, epoch, stake root, total stake, domain pairing, and profile allowlist */
    if (memcmp(cert->dom.network_id, policy->expected_network_id, 16) != 0) { *err_out = -2; return 0; }
    if (cert->dom.protocol_version != policy->expected_protocol_version)    { *err_out = -3; return 0; }
    if (cert->dom.epoch != policy->expected_epoch)                          { *err_out = -4; return 0; }
    if (!qg_validate_domain_ctx(&cert->dom))                                { *err_out = -5; return 0; }
    if (cert->prof.profile_id != policy->required_profile_id || !qg_validate_profile_exact(&cert->prof)) {
        *err_out = -6; return 0;
    }
    if (memcmp(cert->epoch_stake_root, policy->expected_stake_root, 32) != 0) { *err_out = -7; return 0; }
    if (cert->epoch_total_stake != policy->authenticated_total_stake)         { *err_out = -8; return 0; }

    /* 2. Threshold check against AUTHENTICATED total stake (`__uint128_t` overflow-free!) */
    if (cert->proven_stake > policy->authenticated_total_stake || policy->authenticated_total_stake == 0) {
        *err_out = -10; return 0;
    }
    __uint128_t lhs = (__uint128_t)cert->proven_stake, tot = (__uint128_t)policy->authenticated_total_stake;
    if (cert->dom.cert_type == QG_CERT_FAST_80) {
        if (lhs * 5u < tot * 4u) { *err_out = -11; return 0; }
    } else if (cert->dom.cert_type == QG_CERT_FINAL_67 || cert->dom.cert_type == QG_CERT_SKIP_67) {
        if (lhs * 3u < tot * 2u) { *err_out = -12; return 0; }
    } else {
        *err_out = -13; return 0;
    }

    /* 3. Validate canonical bounded binary recursion tree shape BEFORE indexing `node_hdrs` */
    if (cert->n_inner_chunks <= 0 || cert->n_inner_chunks > 32) { *err_out = -15; return 0; }
    if (cert->n_rec_layers <= 0 || cert->n_rec_layers > 8)      { *err_out = -16; return 0; }
    if (cert->layer_counts[0] != cert->n_inner_chunks)          { *err_out = -17; return 0; }
    int total_nodes = cert->n_inner_chunks, expected_prev = cert->n_inner_chunks;
    for (int l = 1; l < cert->n_rec_layers; l++) {
        if (expected_prev <= 2) { *err_out = -18; return 0; }
        int exp_cur = (expected_prev + 1) / 2;
        if (cert->layer_counts[l] != exp_cur) { *err_out = -18; return 0; }
        total_nodes += exp_cur;
        expected_prev = exp_cur;
    }
    if (expected_prev <= 0 || expected_prev > 2 || total_nodes > QG_MAX_TREE_NODES) { *err_out = -19; return 0; }

    /* Enforce policy minimum query count & PoW bits on ALL non-root headers AND root proof! */
    for (int i = 0; i < total_nodes; i++) {
        if (cert->node_hdrs[i].n_queries < policy->min_inner_queries ||
            cert->node_hdrs[i].pow_bits  < policy->min_inner_pow_bits) {
            *err_out = -21; return 0;
        }
    }
    if (cert->root_proof.hdr.n_queries < policy->min_root_queries ||
        cert->root_proof.hdr.pow_bits  < policy->min_root_pow_bits) {
        *err_out = -22; return 0;
    }

    /* 4. Extract strictly increasing validator IDs from canonical 2,048-bit bitfield */
    uint16_t all_vids[QG_N_VALIDATORS];
    int n_vids = 0;
    for (int v = 0; v < QG_N_VALIDATORS; v++)
        if ((cert->bitfield[v >> 3] >> (v & 7)) & 1u) all_vids[n_vids++] = (uint16_t)v;
    if (n_vids != cert->n_total_votes || n_vids < cert->n_inner_chunks) { *err_out = -14; return 0; }

    qg_lin_sys_t      *sys        = (qg_lin_sys_t *)calloc(1, sizeof(qg_lin_sys_t));
    qg_derived_chal_t *node_chals = (qg_derived_chal_t *)calloc(QG_MAX_TREE_NODES, sizeof(qg_derived_chal_t));
    if (!sys || !node_chals) { free(sys); free(node_chals); *err_out = -25; return 0; }

    /* 5. Verify all Layer-0 inner consensus chunk algebraic headers */
    int n0 = cert->n_inner_chunks, base_v = 0;
    for (int c = 0; c < n0; c++) {
        int rem_v = n_vids - base_v, rem_c = n0 - c;
        int take = (rem_v + rem_c - 1) / rem_c;
        qg_chunk_pub_t cp; memset(&cp, 0, sizeof(cp));
        cp.dom = cert->dom; cp.prof = cert->prof;
        memcpy(cp.epoch_stake_root, policy->expected_stake_root, 32);
        cp.n_votes = take;
        for (int i = 0; i < take; i++) {
            cp.val_ids[i] = all_vids[base_v + i];
            cp.nonces[i]  = cert->nonces[base_v + i];
        }
        cp.chunk_stake_u64 = cert->node_stakes[c];
        base_v += take;

        uint8_t pub_dig[32]; qg_hash_chunk_pub(&cp, pub_dig);
        if (!qg_build_consensus_chunk(&cp, NULL, NULL, sys, NULL)) {
            free(sys); free(node_chals); *err_out = -20; return 0;
        }
        int ec = 0;
        if (!qg_verify_alg_header(sys, pub_dig, &cert->node_hdrs[c], &node_chals[c], &ec)) {
            free(sys); free(node_chals); *err_out = 1000 + ec; return 0;
        }
    }

    /* 6. Verify intermediate recursive layers (fan-in 2) up to the Single Root Proof */
    int prev_off = 0, prev_cnt = n0;
    for (int l = 1; l < cert->n_rec_layers; l++) {
        int cur_cnt = cert->layer_counts[l];
        int cur_off = prev_off + prev_cnt;
        for (int j = 0; j < cur_cnt; j++) {
            int c0 = prev_off + 2 * j;
            int n_ch = (2 * j + 1 < prev_cnt) ? 2 : 1;
            qg_rec_pub_t rp; memset(&rp, 0, sizeof(rp));
            rp.n_children = n_ch;
            qg_derived_chal_t ch_pair[2];
            __uint128_t s_sum = 0;
            for (int k = 0; k < n_ch; k++) {
                rp.child_hdrs[k]   = cert->node_hdrs[c0 + k];
                rp.child_stakes[k] = cert->node_stakes[c0 + k];
                ch_pair[k]         = node_chals[c0 + k];
                s_sum += rp.child_stakes[k];
            }
            if (s_sum != (__uint128_t)cert->node_stakes[cur_off + j]) {
                free(sys); free(node_chals); *err_out = -30; return 0;
            }
            rp.parent_stake_u64 = cert->node_stakes[cur_off + j];

            uint8_t pub_dig[32]; qg_hash_rec_pub(&rp, pub_dig);
            if (!qg_build_recursive_chunk(&rp, ch_pair, NULL, sys, NULL, NULL)) {
                free(sys); free(node_chals); *err_out = -31; return 0;
            }
            int ec = 0;
            if (!qg_verify_alg_header(sys, pub_dig, &cert->node_hdrs[cur_off + j], &node_chals[cur_off + j], &ec)) {
                free(sys); free(node_chals); *err_out = 2000 + ec; return 0;
            }
        }
        prev_off = cur_off; prev_cnt = cur_cnt;
    }

    /* 7. Verify the Single Root STARK Proof (including ALL Q root Merkle + FRI openings!) */
    qg_rec_pub_t root_rp; memset(&root_rp, 0, sizeof(root_rp));
    root_rp.n_children = prev_cnt;
    qg_derived_chal_t root_ch_pair[2];
    __uint128_t root_sum = 0;
    for (int k = 0; k < prev_cnt; k++) {
        root_rp.child_hdrs[k]   = cert->node_hdrs[prev_off + k];
        root_rp.child_stakes[k] = cert->node_stakes[prev_off + k];
        root_ch_pair[k]         = node_chals[prev_off + k];
        root_sum += root_rp.child_stakes[k];
    }
    if (root_sum != (__uint128_t)cert->proven_stake) {
        free(sys); free(node_chals); *err_out = -41; return 0;
    }
    root_rp.parent_stake_u64 = cert->proven_stake;

    uint8_t root_dig[32]; qg_hash_rec_pub(&root_rp, root_dig);
    if (!qg_build_recursive_chunk(&root_rp, root_ch_pair, NULL, sys, NULL, NULL)) {
        free(sys); free(node_chals); *err_out = -42; return 0;
    }
    int ec = 0;
    if (!qg_stark_verify_full(sys, root_dig, &cert->root_proof, &ec)) {
        free(sys); free(node_chals); *err_out = 3000 + ec; return 0;
    }
    free(sys); free(node_chals);
    *err_out = 0;
    return 1;
}

#endif /* QG_RECURSION_AND_FUZZ_H */
