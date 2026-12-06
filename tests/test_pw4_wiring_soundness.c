/* Host checks for the Pruned-W4 permutation graph and batch witness adapter. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <assert.h>

#include <errno.h>
#include <pthread.h>

/* Exercise a mixture of live threads and synchronous fallback slices. */
static int inject_failure;
static unsigned launches;
static int test_pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                               void *(*worker)(void *), void *arg) {
    if (inject_failure && (launches++ % 2u == 0)) return EAGAIN;
    return pthread_create(thread, attr, worker, arg);
}
#define pthread_create test_pthread_create
#include "../mithril_sig_batch.h"
#undef pthread_create

typedef struct {
    uint16_t src_perm;   /* 0..86 */
    uint16_t dst_perm;   /* 0..86 */
    uint8_t  dst_off;    /* byte offset inside dst_perm's 64B input block */
    uint8_t  kind;       /* 1=chain->chain, 2=chain->node, 3=node->node, 4=auth */
} pw4_wire_edge_t;

typedef struct {
    pw4_wire_edge_t edges[128];
    uint32_t        n_edges;
} pw4_wire_graph_t;

/* Deterministic post-order traversal matching pw4_verify_frontier_rec() exactly,
 * recording the exact (src_perm, dst_perm, dst_off) edge for every internal wire.
 * Returns the local permutation index that produced this subtree's root, or -1 if pruned. */
static int build_frontier_wiring_rec(
    const uint8_t res[PW4_L_CHAINS], uint32_t h, uint32_t node_idx,
    uint32_t *perm_cursor, pw4_wire_graph_t *g
) {
    uint32_t sub_len = 1u; for (uint32_t i = 0; i < h; i++) sub_len *= 3u;
    uint32_t start = node_idx * sub_len;
    uint32_t rsum = 0u;
    for (uint32_t i = 0; i < sub_len; i++) rsum += res[start + i];
    if (rsum == 0u) return -1; /* pruned subtree: value supplied from frontier, no perm */

    if (h == 0u) {
        uint32_t r = res[node_idx]; /* 1, 2, or 3 chain steps */
        int prev_perm = -1;
        for (uint32_t step_i = 0; step_i < r; step_i++) {
            uint32_t p = (*perm_cursor)++;
            if (prev_perm >= 0) {
                /* In pw4_hash_chain_step: cur[16] is placed at bytes [0..15] of the 64B block */
                g->edges[g->n_edges++] = (pw4_wire_edge_t){ (uint16_t)prev_perm, (uint16_t)p, 0u, 1u };
            }
            prev_perm = (int)p;
        }
        return prev_perm;
    }

    int child_perm[3];
    for (uint32_t c = 0; c < 3u; c++)
        child_perm[c] = build_frontier_wiring_rec(res, h - 1u, node_idx * 3u + c, perm_cursor, g);

    uint32_t my_perm = (*perm_cursor)++;
    for (uint32_t c = 0; c < 3u; c++) {
        if (child_perm[c] >= 0) {
            uint8_t kind = (h == 1u) ? 2u : 3u;
            /* In pw4_hash_ternary_node: child c is at byte offset c * 16 */
            g->edges[g->n_edges++] = (pw4_wire_edge_t){ (uint16_t)child_perm[c], (uint16_t)my_perm, (uint8_t)(c * 16u), kind };
        }
    }
    return (int)my_perm;
}

static void build_full_pw4_wiring(
    const pw4_dp_t *dp, const pw4_u192_t rank, uint32_t leaf_idx, pw4_wire_graph_t *g
) {
    g->n_edges = 0;
    uint8_t res[PW4_L_CHAINS];
    pw4_unrank_rec(dp, PW4_TREE_DEPTH, PW4_K_STEPS, PW4_U_INTERNAL, rank, res);

    uint32_t perm_cursor = 1u; /* perm 0 is message hash */
    int ots_root_perm = build_frontier_wiring_rec(res, PW4_TREE_DEPTH, 0u, &perm_cursor, g);
    assert(ots_root_perm == 77 && perm_cursor == 78u);

    uint32_t idx = leaf_idx;
    int prev = ots_root_perm;
    for (uint32_t lvl = 0; lvl < PW4_AUTH_DEPTH; lvl++) {
        uint32_t pos = idx % 3u;
        uint32_t p = perm_cursor++;
        g->edges[g->n_edges++] = (pw4_wire_edge_t){ (uint16_t)prev, (uint16_t)p, (uint8_t)(pos * 16u), 4u };
        prev = (int)p;
        idx /= 3u;
    }
    assert(perm_cursor == PW4_VERIFY_PERMS); /* 87 */
    assert(g->n_edges == 85u); /* Exact 38 + 38 + 9 = 85 internal 128-bit wiring edges! */
}

/* Check all 85 internal wiring edges + 2 public boundaries on 87 x 64B blocks */
static int check_all_pw4_constraints(
    const pw4_wire_graph_t *g,
    const uint8_t blk[PW4_VERIFY_PERMS][64],
    const uint8_t tx_id[32],
    const uint8_t pk_root[16]
) {
    uint8_t outs[PW4_VERIFY_PERMS][64];
    for (uint32_t p = 0; p < PW4_VERIFY_PERMS; p++)
        pw4_grostl_p512_mmo(blk[p], outs[p]);

    /* Public boundary 1: perm 0 embeds tx_id[32] at bytes [0..31] */
    if (memcmp(blk[0] + 0, tx_id, 32) != 0) return 0;

    /* All 85 internal 128-bit wiring edges */
    for (uint32_t e = 0; e < g->n_edges; e++) {
        uint16_t s = g->edges[e].src_perm;
        uint16_t d = g->edges[e].dst_perm;
        uint8_t  off = g->edges[e].dst_off;
        if (memcmp(outs[s], blk[d] + off, 16u) != 0) return 0;
    }

    /* Public boundary 2: perm 86 outputs exact pk_root[16] */
    if (memcmp(outs[86], pk_root, 16u) != 0) return 0;
    return 1;
}

int main(void) {
    pw4_dp_t *dp = (pw4_dp_t *)malloc(sizeof(pw4_dp_t));
    assert(dp != NULL);
    pw4_dp_init(dp);

    const uint32_t N_SIGS = 100;
    mithril_tx_sig_t *txs = (mithril_tx_sig_t *)calloc(N_SIGS, sizeof(mithril_tx_sig_t));
    uint8_t *witness = (uint8_t *)calloc((size_t)N_SIGS * PW4_VERIFY_PERMS, 64u);
    assert(txs && witness);

    assert(mithril_batch_keygen_and_sign_mt(dp, txs, N_SIGS, 2, 0xCAFE2026ULL) == 1);
    int bad = -1;
    assert(mithril_batch_verify_and_pack_mt(dp, txs, N_SIGS, N_SIGS * PW4_VERIFY_PERMS, witness, 2, &bad) == 1);

    /* 1. Verify all 85 internal edges + 2 public boundaries across 100 real signatures */
    uint32_t total_edges_checked = 0;
    pw4_wire_graph_t g0;
    for (uint32_t i = 0; i < N_SIGS; i++) {
        const uint8_t (*blk)[64] = (const uint8_t (*)[64])(witness + (size_t)i * PW4_VERIFY_PERMS * 64u);
        uint8_t out0[64];
        pw4_grostl_p512_mmo(blk[0], out0);
        pw4_u192_t rank = {{0, 0, 0}};
        memcpy(&rank.w[0], out0 + 0, 8);
        memcpy(&rank.w[1], out0 + 8, 8);

        pw4_wire_graph_t g;
        build_full_pw4_wiring(dp, rank, txs[i].leaf_idx, &g);
        assert(check_all_pw4_constraints(&g, blk, txs[i].tx_id, txs[i].pk_root) == 1);
        total_edges_checked += g.n_edges;
        if (i == 0) g0 = g;
    }
    printf("[PASS] 1. Honest wiring check: %u/%u internal 128-bit edges + %u public boundaries satisfied!\n",
           total_edges_checked, N_SIGS * 85u, N_SIGS * 2u);

    /* 2. Exhaustive 87-vector tamper test on signature 0:
     *    Flip 1 bit in EVERY SINGLE ONE of the 85 wired destination slots + tx_id + pk_root! */
    uint8_t blk_copy[PW4_VERIFY_PERMS][64];
    memcpy(blk_copy, witness, sizeof(blk_copy));
    uint32_t detected = 0;
    for (uint32_t e = 0; e < g0.n_edges; e++) {
        uint16_t d = g0.edges[e].dst_perm;
        uint8_t off = g0.edges[e].dst_off;
        blk_copy[d][off + 5] ^= 0x04u;
        if (check_all_pw4_constraints(&g0, blk_copy, txs[0].tx_id, txs[0].pk_root) == 0) detected++;
        blk_copy[d][off + 5] ^= 0x04u;
    }
    /* Public boundary 1: tx_id tamper */
    uint8_t bad_tx[32]; memcpy(bad_tx, txs[0].tx_id, 32); bad_tx[15] ^= 0x01u;
    if (check_all_pw4_constraints(&g0, blk_copy, bad_tx, txs[0].pk_root) == 0) detected++;
    /* Public boundary 2: pk_root tamper */
    uint8_t bad_pk[16]; memcpy(bad_pk, txs[0].pk_root, 16); bad_pk[9] ^= 0x80u;
    if (check_all_pw4_constraints(&g0, blk_copy, txs[0].tx_id, bad_pk) == 0) detected++;

    assert(detected == 87u);
    printf("[PASS] 2. Exhaustive single-edge & boundary tamper suite: %u/87 attacks rejected!\n", detected);

    /* Corrupt one byte in each canonical row, including the message block. */
    assert(mithril_audit_packed_witness(dp, txs, 1, witness, PW4_VERIFY_PERMS));
    for (unsigned row = 0; row < PW4_VERIFY_PERMS; row++) {
        witness[row * 64u + 32u] ^= 1;
        assert(!mithril_audit_packed_witness(dp, txs, 1, witness, PW4_VERIFY_PERMS));
        witness[row * 64u + 32u] ^= 1;
    }

    const unsigned rows = N_SIGS * PW4_VERIFY_PERMS + 1;
    uint8_t *packed = malloc((size_t)rows * 64u);
    mithril_tx_sig_t *copy = calloc(N_SIGS, sizeof(*copy));
    assert(packed && copy);
    memset(packed, 0xFF, (size_t)rows * 64u);
    inject_failure = 1;
    assert(mithril_batch_keygen_and_sign_mt(dp, copy, N_SIGS, 4, 0xCAFE2026ULL));
    assert(memcmp(copy, txs, N_SIGS * sizeof(*copy)) == 0);
    assert(mithril_batch_verify_and_pack_mt(dp, copy, N_SIGS, rows, packed, 4, &bad));
    assert(memcmp(packed, witness, (size_t)(rows - 1) * 64u) == 0);
    assert(mithril_audit_packed_witness(dp, copy, N_SIGS, packed, rows));
    packed[(size_t)rows * 64u - 1] = 1;
    assert(!mithril_audit_packed_witness(dp, copy, N_SIGS, packed, rows));

    launches = 0;
    copy[N_SIGS / 4].sig[0] ^= 1; /* first synchronous fallback slice */
    assert(!mithril_batch_verify_and_pack_mt(dp, copy, N_SIGS, rows, packed, 4, &bad));
    assert(bad == (int)(N_SIGS / 4));
    assert(!mithril_batch_verify_and_pack_mt(dp, copy, N_SIGS, rows - 2, packed, 4, &bad));
    assert(bad == -1);
    copy[N_SIGS / 4].sig[0] ^= 1;
    /* An unsuccessful pack can leave a partial trace. Rebuild a clean control. */
    assert(mithril_batch_verify_and_pack_mt(dp, copy, N_SIGS, rows, packed, 4, &bad));
    packed[(size_t)rows * 64u - 1] = 1;
    assert(!mithril_audit_packed_witness_mt(dp, copy, N_SIGS, packed, rows, 8));
    packed[(size_t)rows * 64u - 1] = 0;
    assert(mithril_audit_packed_witness_mt(dp, copy, N_SIGS, packed, rows, 8));
    assert(!mithril_audit_packed_witness_mt(dp, copy, N_SIGS, packed, rows - 2, 8));
    /* Exercise unequal slices, real threads and synchronous fallback.
     * Put a bad signature at each slice start and a bad byte at each end. */
    for (unsigned t = 0; t < 8; t++) {
        unsigned first = N_SIGS * t / 8;
        unsigned end = N_SIGS * (t + 1) / 8;
        size_t last_byte = (size_t)end * PW4_VERIFY_PERMS * 64u - 1;
        copy[first].sig[0] ^= 1;
        assert(!mithril_audit_packed_witness_mt(dp, copy, N_SIGS, packed, rows, 8));
        copy[first].sig[0] ^= 1;
        packed[last_byte] ^= 1;
        assert(!mithril_audit_packed_witness_mt(dp, copy, N_SIGS, packed, rows, 8));
        packed[last_byte] ^= 1;
    }
    /* More workers than signers, no padding, and a padding-only batch. */
    assert(mithril_audit_packed_witness_mt(dp, copy, 2, packed, 2 * PW4_VERIFY_PERMS, 128));
    uint8_t padding[64] = {0};
    assert(mithril_audit_packed_witness_mt(dp, NULL, 0, padding, 1, 8));
    padding[63] = 1;
    assert(!mithril_audit_packed_witness_mt(dp, NULL, 0, padding, 1, 8));
    free(copy);
    free(packed);
    puts("[PASS] Canonical witness, padding, and worker-start failure checks.");

    free(dp); free(txs); free(witness);
    printf("\nPruned-W4 host wiring checks passed.\n");
    return 0;
}
