#ifndef MITHRIL_SIG_BATCH_H
#define MITHRIL_SIG_BATCH_H

/* Benchmark fixtures for Pruned-W4 batch verification and RS32 witness export.
 * Key generation uses deterministic seeds and synthetic authentication siblings.
 * The packed layout is one 64-byte permutation input per row.
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <pthread.h>

#include "wots_pruned_w4.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical transaction signature envelope (Solana Trent-style decoupled model):
 *   tx_id   = H(message_body) (32 B, decoupled from signature)
 *   pk      = (pk_seed[16], pk_root[16]) (32 B total hash-based pubkey)
 *   sig     = 1,552 B pruned W4 frontier + depth-9 ternary auth path */
typedef struct {
    uint8_t  tx_id[32];
    uint8_t  pk_seed[16];
    uint8_t  pk_root[16];
    uint32_t leaf_idx;
    uint8_t  salt[16];
    uint8_t  sig[PW4_SIG_BYTES];
} mithril_tx_sig_t;

/* Signer state for one transaction (OTS leaf + auth siblings) */
typedef struct {
    pw4_ots_leaf_t leaf;
    uint8_t        pk_seed[16];
    uint8_t        pk_root[16];
    uint8_t        auth_sibs[PW4_AUTH_DEPTH][2][16];
} mithril_signer_t;

static inline uint64_t msig_splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Build deterministic depth-9 ternary OTS-tree auth path and pk_root for a leaf */
static void msig_build_auth_path(
    const uint8_t pk_seed[16], uint32_t leaf_idx, const uint8_t ots_root[16],
    uint8_t auth_sibs[PW4_AUTH_DEPTH][2][16], uint8_t pk_root_out[16], uint64_t rng_seed
) {
    uint64_t rng = rng_seed ^ ((uint64_t)leaf_idx * 0x9e3779b97f4a7c15ULL);
    uint8_t cur[16];
    memcpy(cur, ots_root, 16);
    uint32_t idx = leaf_idx;
    for (uint32_t lvl = 0; lvl < PW4_AUTH_DEPTH; lvl++) {
        for (int s = 0; s < 2; s++) {
            uint64_t a = msig_splitmix64(&rng), b = msig_splitmix64(&rng);
            memcpy(auth_sibs[lvl][s] + 0, &a, 8);
            memcpy(auth_sibs[lvl][s] + 8, &b, 8);
        }
        uint32_t pos = idx % 3u, parent_idx = idx / 3u;
        const uint8_t *s0 = auth_sibs[lvl][0], *s1 = auth_sibs[lvl][1];
        const uint8_t *c0 = (pos == 0u) ? cur : s0;
        const uint8_t *c1 = (pos == 1u) ? cur : (pos == 0u ? s0 : s1);
        const uint8_t *c2 = (pos == 2u) ? cur : s1;
        uint8_t nxt[16];
        pw4_hash_ternary_node(0x03u, pk_seed, 0u, lvl + 1u, parent_idx, c0, c1, c2, nxt, NULL, NULL);
        memcpy(cur, nxt, 16);
        idx = parent_idx;
    }
    memcpy(pk_root_out, cur, 16);
}

/* Parallel worker context for batch KeyGen + Sign */
typedef struct {
    const pw4_dp_t   *dp;
    mithril_tx_sig_t *txs;
    uint32_t          n_sigs;
    uint32_t          tid, nt;
    uint64_t          seed;
    int               ok;
} msig_gen_worker_ctx_t;

static void *msig_gen_sign_worker(void *arg) {
    msig_gen_worker_ctx_t *c = (msig_gen_worker_ctx_t *)arg;
    uint32_t i0 = (uint64_t)c->n_sigs * c->tid / c->nt;
    uint32_t i1 = (uint64_t)c->n_sigs * (c->tid + 1u) / c->nt;

    /* Reuse one scratch leaf for the fixtures assigned to this worker. */
    mithril_signer_t *signer = (mithril_signer_t *)malloc(sizeof(mithril_signer_t));
    if (!signer) { c->ok = 0; return NULL; }

    c->ok = 1;
    for (uint32_t i = i0; i < i1; i++) {
        uint64_t rng = c->seed ^ ((uint64_t)(i + 1u) * 0xD1B54A32D192ED03ULL);
        uint8_t sk_seed[16];
        for (int w = 0; w < 2; w++) {
            uint64_t v1 = msig_splitmix64(&rng), v2 = msig_splitmix64(&rng);
            memcpy(sk_seed + w * 8, &v1, 8);
            memcpy(signer->pk_seed + w * 8, &v2, 8);
        }
        uint32_t leaf_idx = (uint32_t)(msig_splitmix64(&rng) % 19683u);
        uint32_t kg_p = pw4_ots_keygen(sk_seed, signer->pk_seed, leaf_idx, &signer->leaf);
        if (kg_p != PW4_KEYGEN_PERMS) { c->ok = 0; break; }

        msig_build_auth_path(signer->pk_seed, leaf_idx, signer->leaf.ots_root,
                             signer->auth_sibs, signer->pk_root, rng);

        mithril_tx_sig_t *tx = &c->txs[i];
        memcpy(tx->pk_seed, signer->pk_seed, 16);
        memcpy(tx->pk_root, signer->pk_root, 16);
        tx->leaf_idx = leaf_idx;
        for (int w = 0; w < 2; w++) {
            uint64_t sv = msig_splitmix64(&rng);
            memcpy(tx->salt + w * 8, &sv, 8);
        }
        for (int w = 0; w < 4; w++) {
            uint64_t mv = msig_splitmix64(&rng);
            memcpy(tx->tx_id + w * 8, &mv, 8);
        }
        if (!pw4_sign(c->dp, &signer->leaf, signer->pk_root, signer->auth_sibs,
                      tx->salt, tx->tx_id, tx->sig)) {
            c->ok = 0; break;
        }
    }
    free(signer);
    return NULL;
}

/* A failed thread creation runs its slice on the caller. Only live threads
 * are joined, and caller-owned contexts remain valid through all joins. */
static void msig_run_workers(int nt, void *contexts, size_t stride, void *(*worker)(void *)) {
    pthread_t threads[64];
    int started = 0;
    for (int t = 1; t < nt; t++) {
        void *ctx = (char *)contexts + (size_t)t * stride;
        if (pthread_create(&threads[started], NULL, worker, ctx) == 0)
            started++;
        else
            worker(ctx);
    }
    worker(contexts);
    for (int i = 0; i < started; i++) {
        if (pthread_join(threads[i], NULL) != 0) abort();
    }
}

/* Generate B real independent signed transactions in parallel */
static int mithril_batch_keygen_and_sign_mt(
    const pw4_dp_t *dp, mithril_tx_sig_t *txs, uint32_t n_sigs, int nt, uint64_t seed
) {
    if (nt < 1) nt = 1;
    if (nt > 64) nt = 64;
    msig_gen_worker_ctx_t ctx[64];
    for (int t = 0; t < nt; t++) {
        ctx[t] = (msig_gen_worker_ctx_t){ dp, txs, n_sigs, (uint32_t)t, (uint32_t)nt, seed, 0 };
    }
    msig_run_workers(nt, ctx, sizeof(ctx[0]), msig_gen_sign_worker);
    int all_ok = ctx[0].ok;
    for (int t = 1; t < nt; t++) {
        all_ok &= ctx[t].ok;
    }
    return all_ok;
}

/* Parallel worker context for independent Verification + RS32 Witness Extraction */
typedef struct {
    const pw4_dp_t         *dp;
    const mithril_tx_sig_t *txs;
    uint8_t                *rs32_inputs; /* [n_hashes * 64] */
    uint32_t                n_sigs;
    uint32_t                tid, nt;
    int                     first_bad_idx; /* -1 if all valid */
} msig_vpack_ctx_t;

static void *msig_vpack_worker(void *arg) {
    msig_vpack_ctx_t *c = (msig_vpack_ctx_t *)arg;
    uint32_t i0 = (uint64_t)c->n_sigs * c->tid / c->nt;
    uint32_t i1 = (uint64_t)c->n_sigs * (c->tid + 1u) / c->nt;

    c->first_bad_idx = -1;
    for (uint32_t i = i0; i < i1; i++) {
        const mithril_tx_sig_t *tx = &c->txs[i];
        uint8_t (*blk87)[64] = (uint8_t (*)[64])(c->rs32_inputs + (size_t)i * PW4_VERIFY_PERMS * 64u);
        uint32_t perms = 0;
        int ok = pw4_verify_and_extract_witness(
            c->dp, tx->pk_seed, tx->pk_root, tx->leaf_idx, tx->salt, tx->tx_id,
            tx->sig, blk87, &perms
        );
        if (!ok || perms != PW4_VERIFY_PERMS) {
            c->first_bad_idx = (int)i;
            return NULL;
        }
    }
    return NULL;
}

/* Independently verify all B signatures in parallel and pack exact B*87 Grøstl-P512
 * witness blocks into rs32_inputs[0 .. n_hashes*64 - 1] (zero-padding unused tail).
 * Returns 1 if all signatures valid, 0 otherwise (writing first failing index if non-NULL). */
static int mithril_batch_verify_and_pack_mt(
    const pw4_dp_t *dp,
    const mithril_tx_sig_t *txs,
    uint32_t n_sigs,
    uint32_t n_hashes,
    uint8_t *rs32_inputs,
    int nt,
    int *first_bad_out
) {
    if (first_bad_out) *first_bad_out = -1;
    if (n_sigs > n_hashes / PW4_VERIFY_PERMS || (uint64_t)n_hashes * 64u > SIZE_MAX) return 0;
    if (nt < 1) nt = 1;
    if (nt > 64) nt = 64;

    msig_vpack_ctx_t ctx[64];
    for (int t = 0; t < nt; t++) {
        ctx[t] = (msig_vpack_ctx_t){ dp, txs, rs32_inputs, n_sigs, (uint32_t)t, (uint32_t)nt, -1 };
    }
    msig_run_workers(nt, ctx, sizeof(ctx[0]), msig_vpack_worker);
    int bad = ctx[0].first_bad_idx;
    for (int t = 1; t < nt; t++) {
        if (bad < 0 && ctx[t].first_bad_idx >= 0) bad = ctx[t].first_bad_idx;
    }
    if (first_bad_out) *first_bad_out = bad;
    if (bad >= 0) return 0;

    /* Cleanly zero-pad remaining tail slots (n_hashes - n_sigs * 87 < 87) */
    size_t used_bytes = (size_t)n_sigs * PW4_VERIFY_PERMS * 64u;
    size_t tot_bytes  = (size_t)n_hashes * 64u;
    if (tot_bytes > used_bytes) memset(rs32_inputs + used_bytes, 0, tot_bytes - used_bytes);
    return 1;
}

/* Serial host audit. Re-verify each signature, compare every canonical
 * witness byte and check the zero padding after the last signature. */
static inline int mithril_audit_packed_witness(
    const pw4_dp_t *dp, const mithril_tx_sig_t *txs, uint32_t n_sigs,
    const uint8_t *inputs, uint32_t n_hashes
) {
    if (n_sigs > n_hashes / PW4_VERIFY_PERMS || (uint64_t)n_hashes * 64u > SIZE_MAX) return 0;
    uint8_t expected[PW4_VERIFY_PERMS][64];
    for (uint32_t i = 0; i < n_sigs; i++) {
        const mithril_tx_sig_t *tx = &txs[i];
        uint32_t perms = 0;
        if (!pw4_verify_and_extract_witness(dp, tx->pk_seed, tx->pk_root, tx->leaf_idx,
                tx->salt, tx->tx_id, tx->sig, expected, &perms) || perms != PW4_VERIFY_PERMS)
            return 0;
        if (memcmp(inputs + (size_t)i * sizeof(expected), expected, sizeof(expected)) != 0)
            return 0;
    }
    for (size_t i = (size_t)n_sigs * sizeof(expected); i < (size_t)n_hashes * 64u; i++) {
        if (inputs[i] != 0) return 0;
    }
    return 1;
}

typedef struct {
    const pw4_dp_t *dp;
    const mithril_tx_sig_t *txs;
    const uint8_t *inputs;
    uint32_t n_sigs, n_hashes;
    int ok;
} msig_audit_slice_t;

static void *msig_audit_worker(void *arg) {
    msig_audit_slice_t *s = (msig_audit_slice_t *)arg;
    s->ok = mithril_audit_packed_witness(s->dp, s->txs, s->n_sigs, s->inputs, s->n_hashes);
    return NULL;
}

static inline int mithril_audit_packed_witness_mt(
    const pw4_dp_t *dp, const mithril_tx_sig_t *txs, uint32_t n_sigs,
    const uint8_t *inputs, uint32_t n_hashes, int nt
) {
    if (nt <= 1 || n_sigs <= 1)
        return mithril_audit_packed_witness(dp, txs, n_sigs, inputs, n_hashes);
    if (n_sigs > n_hashes / PW4_VERIFY_PERMS || (uint64_t)n_hashes * 64u > SIZE_MAX)
        return 0;
    if (nt > 64) nt = 64;
    if ((uint32_t)nt > n_sigs) nt = (int)n_sigs;

    msig_audit_slice_t slices[64];
    for (int t = 0; t < nt; t++) {
        uint32_t first = (uint64_t)n_sigs * t / nt;
        uint32_t end = (uint64_t)n_sigs * (t + 1) / nt;
        uint32_t first_row = first * PW4_VERIFY_PERMS;
        /* The final slice owns all padding, including an underfilled batch. */
        uint32_t end_row = (t + 1 == nt) ? n_hashes : end * PW4_VERIFY_PERMS;
        slices[t] = (msig_audit_slice_t){dp, txs + first, inputs + (size_t)first_row * 64u,
                                         end - first, end_row - first_row, 0};
    }
    msig_run_workers(nt, slices, sizeof(slices[0]), msig_audit_worker);
    for (int t = 0; t < nt; t++) {
        if (!slices[t].ok) return 0;
    }
    return 1;
}

/* Export exact N_HASHES x 64 B RS32 witness input file for CPU/GPU prover ingestion */
static inline int mithril_export_witness_file(const char *path, const uint8_t *rs32_inputs, uint32_t n_hashes) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return 0;
    size_t nbytes = (size_t)n_hashes * 64u;
    size_t written = fwrite(rs32_inputs, 1, nbytes, fp);
    int closed = fclose(fp);
    return written == nbytes && closed == 0;
}

#ifdef __cplusplus
}
#endif

#endif /* MITHRIL_SIG_BATCH_H */
