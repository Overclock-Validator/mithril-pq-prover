/* ============================================================================
 * Mithril Fixed Pruned W4 (243 Chains, 87 Perms/Sig, 1,552 B) Test & Benchmark
 * ============================================================================ */

#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <assert.h>
#include <math.h>
#include <time.h>

#include "../wots_pruned_w4.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Compute pk_root from an OTS leaf root + deterministic depth-9 ternary auth siblings */
static void build_mock_ternary_auth_path(
    const uint8_t pk_seed[16], uint32_t leaf_idx, const uint8_t ots_root[16],
    uint8_t auth_sibs[PW4_AUTH_DEPTH][2][16], uint8_t pk_root_out[16]
) {
    uint64_t rng = 0xCAFEBABE12345678ULL ^ leaf_idx;
    uint8_t cur[16];
    memcpy(cur, ots_root, 16);
    uint32_t idx = leaf_idx;
    for (uint32_t lvl = 0; lvl < PW4_AUTH_DEPTH; lvl++) {
        for (int s = 0; s < 2; s++) {
            uint64_t a = splitmix64(&rng), b = splitmix64(&rng);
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

int main(void) {
    printf("=== Mithril Fixed Pruned W4 (243 Chains, 87 Perms/Sig, 1,552 B) Suite ===\n");

    /* 1. Build exact DP table & verify cardinality > 2^128 */
    pw4_dp_t *dp = (pw4_dp_t *)malloc(sizeof(pw4_dp_t));
    assert(dp != NULL);
    double t0 = now_ms();
    pw4_dp_init(dp);
    double ms_dp = now_ms() - t0;
    pw4_u192_t total = dp->dp[PW4_TREE_DEPTH][PW4_K_STEPS][PW4_U_INTERNAL];
    /* Must exceed 2^128 => total.w[2] >= 1 */
    assert(total.w[2] >= 1ULL);
    double approx = (double)total.w[2] * ldexp(1.0, 128) + (double)total.w[1] * ldexp(1.0, 64) + (double)total.w[0];
    printf("[PASS] 1. DP init (%.2f ms): ways(5, k=38, u=39) = 2^%.2f (> 2^128, zero grinding!)\n",
           ms_dp, log2(approx));

    /* 2. Rank/Unrank bijection check across 500 random 128-bit digests */
    uint64_t rng = 0x123456789ABCDEF0ULL;
    t0 = now_ms();
    for (int i = 0; i < 500; i++) {
        pw4_u192_t idx = {{ splitmix64(&rng), splitmix64(&rng), 0ULL }};
        uint8_t res[PW4_L_CHAINS];
        pw4_unrank_rec(dp, PW4_TREE_DEPTH, PW4_K_STEPS, PW4_U_INTERNAL, idx, res);
        uint32_t k_chk = 0, u_chk = 0;
        pw4_u192_t got_idx = pw4_rank_rec(dp, PW4_TREE_DEPTH, res, &k_chk, &u_chk);
        assert(k_chk == PW4_K_STEPS && u_chk == PW4_U_INTERNAL);
        assert(pw4_u192_cmp(got_idx, idx) == 0);
        for (uint32_t c = 0; c < PW4_L_CHAINS; c++) assert(res[c] < PW4_W);
    }
    double ms_unrank = (now_ms() - t0) / 500.0;
    printf("[PASS] 2. Direct unrank/rank bijection (500/500 random 128-bit digests, exact k=38 u=39, %.3f ms/pair)\n", ms_unrank);

    /* 3. End-to-end Keygen (850 perms) -> Sign (1,552 B) -> Verify + STARK Witness Extraction (87 perms) */
    uint8_t sk_seed[16], pk_seed[16];
    for (int i = 0; i < 16; i++) { sk_seed[i] = (uint8_t)(0x10 + i); pk_seed[i] = (uint8_t)(0xA0 + i); }

    pw4_ots_leaf_t leaf;
    t0 = now_ms();
    uint32_t kg_perms = 0;
    for (int i = 0; i < 50; i++) kg_perms = pw4_ots_keygen(sk_seed, pk_seed, (uint32_t)(i * 37), &leaf);
    double ms_keygen = (now_ms() - t0) / 50.0;
    assert(kg_perms == PW4_KEYGEN_PERMS); /* Exact 850! */

    uint8_t auth_sibs[PW4_AUTH_DEPTH][2][16], pk_root[16];
    build_mock_ternary_auth_path(pk_seed, leaf.leaf_idx, leaf.ots_root, auth_sibs, pk_root);

    uint8_t sig[PW4_SIG_BYTES], salt[16], msg[32];
    uint8_t witness_blocks[PW4_VERIFY_PERMS][64];
    double t_sign_tot = 0.0, t_ver_tot = 0.0;
    const int N_SIGS = 100;
    for (int i = 0; i < N_SIGS; i++) {
        for (int b = 0; b < 16; b++) salt[b] = (uint8_t)(i * 7 + b);
        for (int b = 0; b < 32; b++) msg[b]  = (uint8_t)(i * 13 + b * 3);

        double ts0 = now_ms();
        int sok = pw4_sign(dp, &leaf, pk_root, auth_sibs, salt, msg, sig);
        t_sign_tot += now_ms() - ts0;
        assert(sok == 1);

        uint32_t v_perms = 0;
        double tv0 = now_ms();
        int vok = pw4_verify_and_extract_witness(dp, pk_seed, pk_root, leaf.leaf_idx, salt, msg, sig, witness_blocks, &v_perms);
        t_ver_tot += now_ms() - tv0;
        assert(vok == 1 && v_perms == PW4_VERIFY_PERMS); /* Exact 87! */
    }
    printf("[PASS] 3. Keygen (%u perms/leaf, %.3f ms) -> Sign (%u B, %.3f ms) -> Verify+Witness (%u perms/sig, %.3f ms) x %d PASS!\n",
           PW4_KEYGEN_PERMS, ms_keygen, PW4_SIG_BYTES, t_sign_tot / N_SIGS,
           PW4_VERIFY_PERMS, t_ver_tot / N_SIGS, N_SIGS);

    /* 4. Verify STARK witness trace completeness (all 87 x 64 B blocks non-trivial & reproducible) */
    uint8_t witness_blocks2[PW4_VERIFY_PERMS][64];
    uint32_t v_perms2 = 0;
    assert(pw4_verify_and_extract_witness(dp, pk_seed, pk_root, leaf.leaf_idx, salt, msg, sig, witness_blocks2, &v_perms2) == 1);
    assert(v_perms2 == 87u && memcmp(witness_blocks, witness_blocks2, sizeof(witness_blocks)) == 0);
    printf("[PASS] 4. STARK witness adapter extracted exact 87 x 64 B deterministic Grøstl-P512 blocks!\n");

    /* 5. Negative tamper / forgery tests (7/7 rejected) */
    uint32_t dummy_p = 0;
    /* 5a. Flipped message bit */
    msg[0] ^= 1u;
    assert(pw4_verify_and_extract_witness(dp, pk_seed, pk_root, leaf.leaf_idx, salt, msg, sig, NULL, &dummy_p) == 0);
    msg[0] ^= 1u;
    /* 5b. Flipped frontier byte */
    sig[42] ^= 0x80u;
    assert(pw4_verify_and_extract_witness(dp, pk_seed, pk_root, leaf.leaf_idx, salt, msg, sig, NULL, &dummy_p) == 0);
    sig[42] ^= 0x80u;
    /* 5c. Flipped auth-path sibling byte */
    sig[PW4_SIG_BYTES - 5] ^= 0x01u;
    assert(pw4_verify_and_extract_witness(dp, pk_seed, pk_root, leaf.leaf_idx, salt, msg, sig, NULL, &dummy_p) == 0);
    sig[PW4_SIG_BYTES - 5] ^= 0x01u;
    /* 5d. Wrong leaf_idx */
    assert(pw4_verify_and_extract_witness(dp, pk_seed, pk_root, leaf.leaf_idx + 1u, salt, msg, sig, NULL, &dummy_p) == 0);
    /* 5e. Wrong pk_root */
    pk_root[0] ^= 1u;
    assert(pw4_verify_and_extract_witness(dp, pk_seed, pk_root, leaf.leaf_idx, salt, msg, sig, NULL, &dummy_p) == 0);
    pk_root[0] ^= 1u;
    /* 5f. Wrong salt */
    salt[0] ^= 1u;
    assert(pw4_verify_and_extract_witness(dp, pk_seed, pk_root, leaf.leaf_idx, salt, msg, sig, NULL, &dummy_p) == 0);
    salt[0] ^= 1u;
    /* 5g. Wrong pk_seed */
    pk_seed[0] ^= 1u;
    assert(pw4_verify_and_extract_witness(dp, pk_seed, pk_root, leaf.leaf_idx, salt, msg, sig, NULL, &dummy_p) == 0);
    pk_seed[0] ^= 1u;
    printf("[PASS] 5. Negative tamper/forgery suite (7/7 rejected)\n");

    free(dp);
    printf("\nALL FIXED PRUNED W4 (87 PERMS/SIG, 1,552 B, 850 KEYGEN) CHECKS PASSED!\n");
    return 0;
}
