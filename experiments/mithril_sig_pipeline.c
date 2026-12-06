/* Generate deterministic Pruned-W4 fixtures, verify signatures, and export
 * padded RS32 permutation inputs. The host audit regenerates every row.
 * Build from the repository root:
 *   gcc -O3 -Wall -Wextra -Werror -I. experiments/mithril_sig_pipeline.c -o pipeline -pthread -lm
 * Run all four sizes with ./pipeline --nt=8, or select one with --n=16384.
 * Optionally pass --export-dir=DIR with an existing output directory.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#include "mithril_sig_batch.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int run_scale(const pw4_dp_t *dp, uint32_t n_hashes, int nt, const char *export_dir) {
    uint32_t n_sigs = n_hashes / PW4_VERIFY_PERMS;
    double util_pct = 100.0 * (double)(n_sigs * PW4_VERIFY_PERMS) / (double)n_hashes;

    mithril_tx_sig_t *txs = (mithril_tx_sig_t *)calloc(n_sigs, sizeof(mithril_tx_sig_t));
    uint8_t *rs32_inputs = NULL;
    if (posix_memalign((void **)&rs32_inputs, 64, (size_t)n_hashes * 64u) != 0 || !txs) {
        fprintf(stderr, "OOM for N=%u\n", n_hashes);
        free(txs); free(rs32_inputs);
        return 0;
    }

    /* 1. Parallel KeyGen + Sign B real pruned-W4 transactions */
    double t0 = now_ms();
    int gen_ok = mithril_batch_keygen_and_sign_mt(dp, txs, n_sigs, nt, 0x20261205ULL ^ n_hashes);
    double ms_gen = now_ms() - t0;
    if (!gen_ok) {
        fprintf(stderr, "FATAL: batch keygen/sign failed for N=%u\n", n_hashes);
        free(txs); free(rs32_inputs);
        return 0;
    }

    /* 2. Parallel Independent Verify + 87-perm/sig RS32 Witness Extraction */
    double t1 = now_ms();
    int bad_idx = -1;
    int vpack_ok = mithril_batch_verify_and_pack_mt(dp, txs, n_sigs, n_hashes, rs32_inputs, nt, &bad_idx);
    double ms_vpack = now_ms() - t1;
    if (!vpack_ok) {
        fprintf(stderr, "FATAL: verify+pack failed at tx=%d for N=%u\n", bad_idx, n_hashes);
        free(txs); free(rs32_inputs);
        return 0;
    }

    /* Negative Tamper Rejection Suite (4 distinct attack vectors on real batch) */
    int tamper_pass = 0;
    uint32_t victim = n_sigs / 2u;
    int tb = -1;

    /* 4a. Flip 1 bit in tx_id (message digest) */
    txs[victim].tx_id[7] ^= 0x01u;
    if (!mithril_batch_verify_and_pack_mt(dp, txs, n_sigs, n_hashes, rs32_inputs, nt, &tb) && tb == (int)victim) tamper_pass++;
    txs[victim].tx_id[7] ^= 0x01u;

    /* 4b. Flip 1 bit in WOTS pruned frontier */
    txs[victim].sig[128] ^= 0x40u;
    if (!mithril_batch_verify_and_pack_mt(dp, txs, n_sigs, n_hashes, rs32_inputs, nt, &tb) && tb == (int)victim) tamper_pass++;
    txs[victim].sig[128] ^= 0x40u;

    /* 4c. Flip 1 bit in depth-9 ternary auth-path sibling */
    txs[victim].sig[PW4_SIG_BYTES - 12] ^= 0x08u;
    if (!mithril_batch_verify_and_pack_mt(dp, txs, n_sigs, n_hashes, rs32_inputs, nt, &tb) && tb == (int)victim) tamper_pass++;
    txs[victim].sig[PW4_SIG_BYTES - 12] ^= 0x08u;

    /* 4d. Flip 1 bit in pk_root (wrong account pubkey) */
    txs[victim].pk_root[3] ^= 0x02u;
    if (!mithril_batch_verify_and_pack_mt(dp, txs, n_sigs, n_hashes, rs32_inputs, nt, &tb) && tb == (int)victim) tamper_pass++;
    txs[victim].pk_root[3] ^= 0x02u;

    /* Restore clean witness buffer before optional export */
    if (!mithril_batch_verify_and_pack_mt(dp, txs, n_sigs, n_hashes, rs32_inputs, nt, &bad_idx)) {
        fprintf(stderr, "FATAL: restore verify+pack failed\n");
        free(txs); free(rs32_inputs);
        return 0;
    }

    if (tamper_pass != 4) {
        fprintf(stderr, "FATAL: tamper suite %d/4\n", tamper_pass);
        free(txs); free(rs32_inputs);
        return 0;
    }

    /* Audit the restored buffer using the same worker count as packing. */
    double t2 = now_ms();
    int audit_ok = mithril_audit_packed_witness_mt(dp, txs, n_sigs, rs32_inputs, n_hashes, nt);
    double ms_audit = now_ms() - t2;
    if (!audit_ok) {
        fprintf(stderr, "FATAL: witness audit failed for N=%u\n", n_hashes);
        free(txs); free(rs32_inputs);
        return 0;
    }

    /* Optional binary witness export for CPU/GPU RS32 prover ingestion */
    char out_path[512] = "";
    if (export_dir && export_dir[0]) {
        int length = snprintf(out_path, sizeof(out_path), "%s/wots_rs32_%u_%usigs.bin", export_dir, n_hashes, n_sigs);
        if (length < 0 || (size_t)length >= sizeof(out_path) || !mithril_export_witness_file(out_path, rs32_inputs, n_hashes)) {
            fprintf(stderr, "FATAL: failed to write %s\n", out_path);
            free(txs); free(rs32_inputs);
            return 0;
        }
    }

    printf("[RS32 N=%6u | %4u real WOTS+ sigs | %6u/%u perms (%.2f%%) | %dT]\n",
           n_hashes, n_sigs, n_sigs * PW4_VERIFY_PERMS, n_hashes, util_pct, nt);
    printf("  KeyGen+Sign: %7.1f ms (%5.2f ms/sig) | Verify+Pack: %6.1f ms (%5.3f ms/sig) | Audit: %5.1f ms | Tamper: %d/4 PASS\n",
           ms_gen, ms_gen / (double)n_sigs, ms_vpack, ms_vpack / (double)n_sigs, ms_audit, tamper_pass);
    printf("  Signature bytes: %zu | Padded witness bytes: %zu\n",
           (size_t)n_sigs * PW4_SIG_BYTES, (size_t)n_hashes * 64u);
    if (out_path[0]) printf("  Exported witness -> %s (%zu B)\n", out_path, (size_t)n_hashes * 64u);

    free(txs);
    free(rs32_inputs);
    return 1;
}

int main(int argc, char **argv) {
    int nt = 2;
    uint32_t single_n = 0;
    const char *export_dir = NULL;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--export-dir=", 13) == 0 && argv[i][13]) {
            export_dir = argv[i] + 13;
        } else if (strcmp(argv[i], "--scale=all") == 0) {
            single_n = 0;
        } else if (strncmp(argv[i], "--nt=", 5) == 0 || strncmp(argv[i], "--n=", 4) == 0) {
            int threads = argv[i][3] == 't';
            const char *arg = argv[i] + (threads ? 5 : 4);
            char *end;
            unsigned long value = strtoul(arg, &end, 10);
            if (arg[0] < '0' || arg[0] > '9' || *end) goto usage;
            if (threads) {
                if (value < 1 || value > 64) goto usage;
                nt = (int)value;
            } else {
                if (value < PW4_VERIFY_PERMS || value > UINT32_MAX || value > SIZE_MAX / 64u) goto usage;
                single_n = (uint32_t)value;
            }
        } else goto usage;
    }

    pw4_dp_t *dp = (pw4_dp_t *)malloc(sizeof(pw4_dp_t));
    if (!dp) return 1;
    double t0 = now_ms();
    pw4_dp_init(dp);
    printf("=== Pruned-W4 host witness pipeline (DP init: %.2f ms) ===\n", now_ms() - t0);

    int ok = 1;
    if (single_n > 0) {
        ok &= run_scale(dp, single_n, nt, export_dir);
    } else {
        uint32_t scales[4] = { 8192u, 16384u, 65536u, 262144u };
        for (int s = 0; s < 4; s++) ok &= run_scale(dp, scales[s], nt, export_dir);
    }

    free(dp);
    if (!ok) return 1;
    puts("Signature verification and witness audit passed.");
    return 0;
usage:
    fprintf(stderr, "Usage: pipeline [--nt=1..64] [--n=ROWS|--scale=all] [--export-dir=DIR]\n");
    return 2;
}
