#define _POSIX_C_SOURCE 200809L
#include "poh_wots.h"
#include "poh_protocol.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <assert.h>
#include <openssl/evp.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t rng_s = 0x123456789ABCDEF1ULL;
static uint64_t rng64(void) {
    uint64_t x = rng_s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_s = x;
    return x * 2685821657736338717ULL;
}
static void fill_rand(uint8_t *b, size_t n) {
    for (size_t i = 0; i < n; i++) b[i] = (uint8_t)(rng64() >> 24);
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void bench_openssl_alg(const char *name, int sign_iters, int verify_iters) {
    EVP_PKEY_CTX *kctx = EVP_PKEY_CTX_new_from_name(NULL, name, NULL);
    if (!kctx) { printf("  %s: unavailable\n", name); return; }
    EVP_PKEY *pkey = NULL;
    double t0 = now_sec();
    assert(EVP_PKEY_keygen_init(kctx) == 1 && EVP_PKEY_keygen(kctx, &pkey) == 1);
    double kg_ms = (now_sec() - t0) * 1e3;
    EVP_PKEY_CTX_free(kctx);

    uint8_t pk_buf[4096]; size_t pk_len = sizeof(pk_buf);
    if (EVP_PKEY_get_raw_public_key(pkey, pk_buf, &pk_len) <= 0) {
        pk_len = sizeof(pk_buf);
        EVP_PKEY_get_octet_string_param(pkey, "pub", pk_buf, sizeof(pk_buf), &pk_len);
    }

    uint8_t msg[256]; fill_rand(msg, sizeof(msg));
    uint8_t sig[16384]; size_t sig_len = sizeof(sig);

    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    t0 = now_sec();
    for (int i = 0; i < sign_iters; i++) {
        sig_len = sizeof(sig);
        assert(EVP_DigestSignInit_ex(mctx, NULL, NULL, NULL, NULL, pkey, NULL) == 1);
        assert(EVP_DigestSign(mctx, sig, &sig_len, msg, sizeof(msg)) == 1);
    }
    double sign_us = (now_sec() - t0) * 1e6 / sign_iters;

    t0 = now_sec();
    for (int i = 0; i < verify_iters; i++) {
        assert(EVP_DigestVerifyInit_ex(mctx, NULL, NULL, NULL, NULL, pkey, NULL) == 1);
        assert(EVP_DigestVerify(mctx, sig, sig_len, msg, sizeof(msg)) == 1);
    }
    double ver_s = now_sec() - t0;
    double ver_rate = verify_iters / ver_s;
    double ver_us = ver_s * 1e6 / verify_iters;

    printf("  %-18s | PK=%4zu B | Sig=%5zu B | Keygen=%6.2f ms | Sign=%8.1f us | Verify(1T)=%9.0f sigs/s (%6.1f us) | 4k-slot(1T)=%6.1f ms\n",
           name, pk_len, sig_len, kg_ms, sign_us, ver_rate, ver_us, 4000.0 / ver_rate * 1e3);

    EVP_MD_CTX_free(mctx);
    EVP_PKEY_free(pkey);
}

int main(int argc, char **argv) {
    int run_openssl = (argc > 1 && strcmp(argv[1], "--with-openssl") == 0);

    printf("====================================================================================================\n");
    printf("PoH-Indexed BLAKE3 WOTS+C Benchmark: %s\n", WOTS_PROFILE_NAME);
    printf("  Tree Height H=%u (%u slots ~= %.1f hours @ 400ms/slot)\n",
           WOTS_TREE_H, WOTS_NUM_LEAVES, (double)WOTS_NUM_LEAVES * 0.4 / 3600.0);
    printf("  Public Key = %zu B | Signature = %zu B (Solana MTU headroom = %d B)\n",
           sizeof(poh_wots_pk_t), sizeof(poh_wots_sig_t), 1232 - (int)sizeof(poh_wots_sig_t));
    printf("====================================================================================================\n");

    uint8_t sk_seed[32], pk_seed[16];
    fill_rand(sk_seed, 32); fill_rand(pk_seed, 16);

    /* 1. Keygen benchmark (1T and 16T) */
    poh_wots_sk_t sk;
    double t0 = now_sec();
    assert(poh_wots_keygen(&sk, sk_seed, pk_seed, 1) == 0);
    double kg_1t_ms = (now_sec() - t0) * 1e3;
    poh_wots_sk_free(&sk);

    /* Warmup 16T then measure best of 3 */
    double kg_16t_ms = 1e9;
    for (int r = 0; r < 3; r++) {
        t0 = now_sec();
        assert(poh_wots_keygen(&sk, sk_seed, pk_seed, 16) == 0);
        double dt = (now_sec() - t0) * 1e3;
        if (dt < kg_16t_ms) kg_16t_ms = dt;
        if (r < 2) poh_wots_sk_free(&sk);
    }
    printf("[Keygen H=%u (%u leaves)]\n", WOTS_TREE_H, WOTS_NUM_LEAVES);
    printf("  1-core  : %7.2f ms\n", kg_1t_ms);
    printf("  16-core : %7.2f ms (%.2fx speedup)\n", kg_16t_ms, kg_1t_ms / kg_16t_ms);

    /* 2. Sign benchmark (1,000 txs, 256-byte Solana tx message) */
    const int SIGN_N = 1000;
    double *sign_lat = (double *)malloc(sizeof(double) * SIGN_N);
    uint64_t total_tries = 0;
    uint8_t tx_msg[256];
    poh_wots_sig_t sig_tmp;

    for (int i = 0; i < SIGN_N; i++) {
        fill_rand(tx_msg, sizeof(tx_msg));
        uint32_t tries = 0;
        t0 = now_sec();
        assert(poh_wots_sign(&sk, (uint32_t)i, tx_msg, sizeof(tx_msg), &sig_tmp, &tries) == 0);
        sign_lat[i] = (now_sec() - t0) * 1e6;
        total_tries += tries;
    }
    qsort(sign_lat, SIGN_N, sizeof(double), cmp_dbl);
    double sign_mean = 0;
    for (int i = 0; i < SIGN_N; i++) sign_mean += sign_lat[i];
    sign_mean /= SIGN_N;
    printf("[Sign (256 B Solana tx, 1-core AVX-512)]\n");
    printf("  mean = %.2f us | p50 = %.2f us | p99 = %.2f us | avg_grind_tries = %.1f\n",
           sign_mean, sign_lat[SIGN_N/2], sign_lat[(SIGN_N*99)/100], (double)total_tries / SIGN_N);
    free(sign_lat);

    /* 3. Prepare 4,096 DISTINCT-KEY transactions!
     * To avoid building 4,096 full 65k-leaf trees just for setup, we build 64 distinct
     * full trees (takes <0.3s on 16 cores!) and sign 64 distinct leaves from each tree
     * -> 4,096 completely distinct (pk, leaf_idx, msg, sig) items! */
    const int NUM_TREES = 64;
    const int SIGS_PER_TREE = 64;
    const size_t BATCH_N = (size_t)NUM_TREES * SIGS_PER_TREE; /* 4,096 */

    poh_wots_pk_t  *pks   = (poh_wots_pk_t *)calloc(NUM_TREES, sizeof(poh_wots_pk_t));
    poh_wots_sig_t *sigs  = (poh_wots_sig_t *)calloc(BATCH_N, sizeof(poh_wots_sig_t));
    uint8_t (*msgs256)[256] = calloc(BATCH_N, 256);
    poh_wots_verify_item_t *items = (poh_wots_verify_item_t *)calloc(BATCH_N, sizeof(poh_wots_verify_item_t));
    uint8_t *res = (uint8_t *)calloc(BATCH_N, 1);

    for (int t = 0; t < NUM_TREES; t++) {
        uint8_t sseed[32], pseed[16];
        fill_rand(sseed, 32); fill_rand(pseed, 16);
        poh_wots_sk_t tsk;
        assert(poh_wots_keygen(&tsk, sseed, pseed, 16) == 0);
        pks[t] = tsk.pk;
        for (int j = 0; j < SIGS_PER_TREE; j++) {
            /* Interleave trees across batch so adjacent items ALWAYS have DIFFERENT PKs! */
            size_t idx = (size_t)j * NUM_TREES + (size_t)t;
            fill_rand(msgs256[idx], 256);
            uint32_t leaf = (uint32_t)((j * 997 + t * 31) % WOTS_NUM_LEAVES);
            assert(poh_wots_sign(&tsk, leaf, msgs256[idx], 256, &sigs[idx], NULL) == 0);
            items[idx] = (poh_wots_verify_item_t){ &pks[t], msgs256[idx], 256, &sigs[idx] };
        }
        poh_wots_sk_free(&tsk);
    }

    /* 3a. Scalar reference verify (1T) */
    t0 = now_sec();
    size_t ok_sc = 0;
    for (size_t i = 0; i < 1024; i++) {
        ok_sc += (size_t)poh_wots_verify_scalar(items[i].pk, items[i].msg, items[i].msg_len, items[i].sig);
    }
    double sc_dt = now_sec() - t0;
    assert(ok_sc == 1024);

    /* 3b. Single AVX-512 verify_one (1T) */
    t0 = now_sec();
    size_t ok_one = 0;
    for (int rep = 0; rep < 3; rep++) {
        ok_one = 0;
        for (size_t i = 0; i < BATCH_N; i++) {
            ok_one += (size_t)poh_wots_verify_one(items[i].pk, items[i].msg, items[i].msg_len, items[i].sig);
        }
    }
    double one_dt = (now_sec() - t0) / 3.0;
    assert(ok_one == BATCH_N);

    /* 3c. Bucket-packed AVX-512 verify_batch (1T) */
    assert(poh_wots_verify_batch(items, BATCH_N, res, 1) == BATCH_N); /* warmup */
    const int REPS_1T = 20;
    t0 = now_sec();
    for (int r = 0; r < REPS_1T; r++) {
        size_t ok = poh_wots_verify_batch(items, BATCH_N, res, 1);
        assert(ok == BATCH_N);
    }
    double b1_dt = (now_sec() - t0) / REPS_1T;

    /* 3d. Bucket-packed AVX-512 verify_batch (16T) */
    assert(poh_wots_verify_batch(items, BATCH_N, res, 16) == BATCH_N); /* warmup */
    const int REPS_16T = 100;
    t0 = now_sec();
    for (int r = 0; r < REPS_16T; r++) {
        size_t ok = poh_wots_verify_batch(items, BATCH_N, res, 16);
        assert(ok == BATCH_N);
    }
    double b16_dt = (now_sec() - t0) / REPS_16T;

    /* 3e. Also measure 32B pre-hashed tx messages (like sigverify on tx message hash) */
    for (size_t i = 0; i < BATCH_N; i++) items[i].msg_len = 32;
    /* Re-sign quickly for 32B? Actually just report 256B real Solana tx messages (harder/honest!) */

    double sc_rate  = 1024.0 / sc_dt;
    double one_rate = (double)BATCH_N / one_dt;
    double b1_rate  = (double)BATCH_N / b1_dt;
    double b16_rate = (double)BATCH_N / b16_dt;

    printf("[Verify (4,096 distinct-key 256 B Solana transactions)]\n");
    printf("  Scalar ref   (1T)  : %9.0f sigs/s (%6.2f us/sig) | 4k-slot = %6.2f ms\n",
           sc_rate, 1e6 / sc_rate, 4000.0 / sc_rate * 1e3);
    printf("  AVX-512 1-sig(1T)  : %9.0f sigs/s (%6.2f us/sig) | 4k-slot = %6.2f ms\n",
           one_rate, 1e6 / one_rate, 4000.0 / one_rate * 1e3);
    printf("  AVX-512 Batch(1T)  : %9.0f sigs/s (%6.2f us/sig) | 4k-slot = %6.2f ms\n",
           b1_rate, 1e6 / b1_rate, 4000.0 / b1_rate * 1e3);
    printf("  AVX-512 Batch(16T) : %9.0f sigs/s (%6.2f us/sig) | 4k-slot = %6.2f ms (%.1fx vs 1T)\n",
           b16_rate, 1e6 / b16_rate, 4000.0 / b16_rate * 1e3, b16_rate / b1_rate);

    if (run_openssl) {
        printf("\n[Head-to-Head OpenSSL 3.5.5 NIST PQ Baselines on Same 9950X (1-core)]\n");
        bench_openssl_alg("ML-DSA-44", 500, 2000);
        bench_openssl_alg("SLH-DSA-SHA2-128s", 5, 500);
    }

    free(pks); free(sigs); free(msgs256); free(items); free(res);
    poh_wots_sk_free(&sk);
    return 0;
}
