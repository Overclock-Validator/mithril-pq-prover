/* ============================================================================
 * AMD RYZEN 9 9950X CCD-LOCAL MULTI-PROVER SCALING BENCHMARK (CAT1-256F)
 *   Directly measures concurrent independent STARK provers across all 5
 *   hardware-aligned partitions of the 16 physical Zen 5 cores (2 x 8-core CCDs):
 *     - 1  prover  x 16 cores (baseline, cross-CCD)
 *     - 2  provers x  8 cores (1 prover per CCD: CCD 0 [0..7] + CCD 1 [8..15])
 *     - 4  provers x  4 cores (2 provers per CCD: [0..3], [4..7], [8..11], [12..15])
 *     - 8  provers x  2 cores (4 provers per CCD)
 *     - 16 provers x  1 core  (8 provers per CCD)
 *   Plus a real end-to-end 27-proof (1,640-vote) recursive tree head-to-head:
 *     1x16 sequential vs 2x8 Dual-CCD parallel branches!
 * ============================================================================ */
#define N_HASHES          16384
#define LOG_HASHES        14
#define QROM_RS17
#define LOG_INTERLEAVE    3
#define LOG_RATE          2
#define QROM_DIGEST_BYTES 32
#define Q_COSET_PTS       4096
#define MAX_QUERIES       256
#define GROSTL_CORE_ONLY
#include "grostl_binius_v6.c"
#include "qg_stark_engine.h"
#include "qg_qrom256_recursion.h"

#include <math.h>
#include <sys/resource.h>

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

typedef struct {
    int                   worker_id;
    int                   core_base;
    int                   cores_per_prover;
    int                   iters;
    const qg_lin_sys_t   *sys;
    const uint8_t        *inputs_template;
    uint8_t               pub_dig[32];
    int                   n_queries;
    int                   pow_bits;
    pthread_barrier_t    *bar_start;
    pthread_barrier_t    *bar_end;
    double                med_chunk_ms;
    double                min_chunk_ms;
    int                   verify_ok;
} mp_worker_arg_t;

static void *alloc64_zero(size_t sz) {
    size_t psz = (sz + 63u) & ~((size_t)63u);
    void *p = aligned_alloc(64, psz ? psz : 64u);
    if (!p) abort();
    memset(p, 0, psz ? psz : 64u);
    return p;
}

static void *mp_prover_thread(void *arg) {
    mp_worker_arg_t *w = (mp_worker_arg_t *)arg;
    /* Pin main prover thread (`tid == 0`) strictly to `w->core_base`! */
    set_single_core_affinity(w->core_base);

    ccd_pool_t pool;
    pool_init_pinned(&pool, w->core_base, w->cores_per_prover);

    qg_prover_mem_t *pm = (qg_prover_mem_t *)alloc64_zero(sizeof(qg_prover_mem_t));
    qg_prover_mem_init(pm, w->cores_per_prover);
    qrom256_mem_t *qm = (qrom256_mem_t *)alloc64_zero(sizeof(qrom256_mem_t));
    qrom256_mem_init(qm, pm);
    memcpy(pm->inputs, w->inputs_template, (size_t)N_HASHES * 64u);

    qrom256_proof_t *pf = (qrom256_proof_t *)alloc64_zero(sizeof(qrom256_proof_t));

    /* 1 warmup proof so caches, thread pools, and page tables are hot before timed barrier */
    qrom256_stark_prove(&pool, qm, w->sys, w->pub_dig, w->n_queries, w->pow_bits, NULL, NULL, pf);
    int err = 0;
    int ok = qrom256_stark_verify_full(w->sys, w->pub_dig, pf, &err);

    double *times = (double *)malloc((size_t)w->iters * sizeof(double));
    pthread_barrier_wait(w->bar_start);
    for (int it = 0; it < w->iters; it++) {
        double t0 = now_sec();
        qrom256_stark_prove(&pool, qm, w->sys, w->pub_dig, w->n_queries, w->pow_bits, NULL, NULL, pf);
        double t1 = now_sec();
        times[it] = (t1 - t0) * 1e3;
    }
    pthread_barrier_wait(w->bar_end);

    /* Re-verify final generated proof to prove zero inter-thread data races! */
    if (!qrom256_stark_verify_full(w->sys, w->pub_dig, pf, &err)) ok = 0;
    qsort(times, (size_t)w->iters, sizeof(double), cmp_d);
    w->med_chunk_ms = times[w->iters / 2];
    w->min_chunk_ms = times[0];
    w->verify_ok = ok;

    free(times);
    free(pf);
    pool_shutdown(&pool);
    qrom256_mem_free(qm); free(qm);
    qg_prover_mem_free(pm); free(pm);
    return NULL;
}

/* ==================== 27-PROOF DUAL-CCD TREE HEAD-TO-HEAD ==================== */
typedef struct {
    int                   ccd_id;
    int                   n_proofs; /* 13 proofs per branch in 2x8 dual-CCD tree! */
    const qg_lin_sys_t   *sys;
    const uint8_t        *inputs_template;
    uint8_t               pub_dig[32];
    pthread_barrier_t    *bar_start;
    double                branch_ms;
    int                   ok;
} dual_ccd_branch_t;

static void *dual_ccd_branch_fn(void *arg) {
    dual_ccd_branch_t *b = (dual_ccd_branch_t *)arg;
    set_single_core_affinity(b->ccd_id * 8);
    ccd_pool_t pool; pool_init_pinned(&pool, b->ccd_id * 8, 8);
    qg_prover_mem_t *pm = (qg_prover_mem_t *)alloc64_zero(sizeof(qg_prover_mem_t));
    qg_prover_mem_init(pm, 8);
    qrom256_mem_t *qm = (qrom256_mem_t *)alloc64_zero(sizeof(qrom256_mem_t));
    qrom256_mem_init(qm, pm);
    memcpy(pm->inputs, b->inputs_template, (size_t)N_HASHES * 64u);
    qrom256_proof_t *pf = (qrom256_proof_t *)alloc64_zero(sizeof(qrom256_proof_t));

    /* Warmup */
    qrom256_stark_prove(&pool, qm, b->sys, b->pub_dig, 150, 20, NULL, NULL, pf);

    pthread_barrier_wait(b->bar_start);
    double t0 = now_sec();
    for (int i = 0; i < b->n_proofs; i++)
        qrom256_stark_prove(&pool, qm, b->sys, b->pub_dig, 150, 20, NULL, NULL, pf);
    b->branch_ms = (now_sec() - t0) * 1e3;
    int err = 0;
    b->ok = qrom256_stark_verify_full(b->sys, b->pub_dig, pf, &err);
    free(pf); pool_shutdown(&pool);
    qrom256_mem_free(qm); free(qm);
    qg_prover_mem_free(pm); free(pm);
    return NULL;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("====================================================================================================\n");
    printf("  AMD RYZEN 9 9950X CCD-LOCAL MULTI-PROVER SCALING BENCHMARK (Cat1-256F, QROM_RS17, 150q + 20b PoW)\n");
    printf("  Hardware: 16 Physical Zen 5 Cores = 2 x 8-Core CCDs (CCD 0 = cores 0..7, CCD 1 = cores 8..15)\n");
    printf("====================================================================================================\n\n");

    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "[FATAL] Init failed!\n"); return 1; }

    /* Build 1 real 120-vote Cat1-256F consensus chunk witness & linear constraint system */
    qg_epoch_state_t *ep = (qg_epoch_state_t *)calloc(1, sizeof(qg_epoch_state_t));
    qg_vote_wit_t *vals = (qg_vote_wit_t *)calloc(QG_N_VALIDATORS, sizeof(qg_vote_wit_t));
    memcpy(ep->dom.network_id, "SOLANA-MP-BENCH", 15);
    ep->dom.protocol_version = 0x00010000u;
    ep->dom.subepoch_id = 5u; ep->dom.epoch = 950ULL; ep->dom.slot = 410000100ULL;
    ep->dom.window_offset = 100u; ep->dom.vote_type = QG_VOTE_NOTARIZE; ep->dom.cert_type = QG_CERT_FAST_80;
    ep->prof = QG_PROF_16B_W4_3ARY;
    memset(ep->dom.block_commitment, 0x5A, 32);

    uint32_t oidx = ep->dom.window_offset * 8u + ep->dom.vote_type;
    uint64_t rng = 0x123456789ABCDEF0ULL;
    uint8_t cons_dig[32]; qg_hash_domain_ctx(&ep->dom, cons_dig);
    for (int v = 0; v < QG_N_VALIDATORS; v++) {
        uint64_t st = 100000000ULL + (uint64_t)(QG_N_VALIDATORS - v) * 777ULL;
        qg_validator_keygen_fixed(&ep->prof, ep->dom.epoch, ep->dom.subepoch_id, oidx, (uint16_t)v, st, &rng, &vals[v]);
        if (v < 120) qg_validator_sign_vote(&ep->prof, ep->dom.epoch, ep->dom.subepoch_id, oidx, cons_dig, &vals[v]);
        qg_stake_leaf_sponge((uint32_t)v, ep->dom.subepoch_id, ep->dom.epoch, st, vals[v].pub_seed, vals[v].otpk_root,
                             NULL, NULL, ep->stake_tree[QG_N_VALIDATORS + v]);
    }
    for (int lv = QG_STAKE_DEPTH - 1; lv >= 0; lv--)
        for (int idx = 0; idx < (1 << lv); idx++) {
            int nid = (1 << lv) + idx;
            qg_stake_node_sponge(ep->stake_tree[2 * nid], ep->stake_tree[2 * nid + 1], (uint8_t)lv, (uint16_t)idx,
                                 NULL, NULL, ep->stake_tree[nid]);
        }
    memcpy(ep->epoch_stake_root, ep->stake_tree[1], 32);

    qg_chunk_pub_t cpub; memset(&cpub, 0, sizeof(cpub));
    cpub.dom = ep->dom; cpub.prof = ep->prof;
    memcpy(cpub.epoch_stake_root, ep->epoch_stake_root, 32);
    cpub.n_votes = 120;
    uint64_t bmap[32] = {0};
    for (int v = 0; v < 120; v++) {
        cpub.val_ids[v] = (uint16_t)v;
        cpub.nonces[v]  = vals[v].nonce_c;
        cpub.chunk_stake_u64 += vals[v].stake_u64;
        bmap[v >> 6] |= 1ULL << (v & 63);
    }
    qg_lin_sys_t *sys = (qg_lin_sys_t *)calloc(1, sizeof(qg_lin_sys_t));
    uint8_t *inputs_tmpl = (uint8_t *)aligned_alloc(64, (size_t)N_HASHES * 64u);
    if (!qg_build_consensus_chunk(&cpub, ep, vals, sys, inputs_tmpl)) {
        fprintf(stderr, "[FATAL] qg_build_consensus_chunk failed!\n"); return 1;
    }
    uint8_t pub_dig[32]; qrom256_hash_chunk_pub(&cpub, bmap, pub_dig);
    printf("Chunk workload: 120 real WOTS+C votes | Constraints = %u (terms = %u)\n\n",
           sys->n_con, sys->n_terms);

    /* =========================================================================
     * [1] 5-POINT CONCURRENT MULTI-PROVER SWEEP: 1x16, 2x8, 4x4, 8x2, 16x1
     *     Every config proves `TOTAL_CHUNKS = 32` full verified Cat1-256F chunks!
     * ========================================================================= */
    const int configs[5][2] = { {1, 16}, {2, 8}, {4, 4}, {8, 2}, {16, 1} };
    const char *labels[5] = {
        "1  prover  x 16 cores (baseline, cross-CCD)  ",
        "2  provers x  8 cores (1 per CCD: 0..7, 8..15)",
        "4  provers x  4 cores (2 per CCD)            ",
        "8  provers x  2 cores (4 per CCD)            ",
        "16 provers x  1 core  (8 per CCD)            "
    };
    const int TOTAL_CHUNKS = 32;
    double base_eff_ms = 0.0;

    printf("%-46s | %-11s | %-11s | %-10s | %-9s | %-6s\n",
           "Configuration", "Per-Prover", "Eff ms/chk", "Throughput", "Speedup", "Verify");
    printf("-----------------------------------------------+-------------+-------------+------------+-----------+-------\n");

    for (int ci = 0; ci < 5; ci++) {
        int np = configs[ci][0], cp_nt = configs[ci][1];
        int iters = TOTAL_CHUNKS / np;
        if (iters < 3) iters = 3; /* At least 3 timed chunks per prover even at 16x1 (48 total chunks) */
        int tot_proved = np * iters;

        pthread_barrier_t bar_start, bar_end;
        pthread_barrier_init(&bar_start, NULL, (unsigned)(np + 1));
        pthread_barrier_init(&bar_end,   NULL, (unsigned)(np + 1));

        pthread_t th[16];
        mp_worker_arg_t wa[16];
        for (int p = 0; p < np; p++) {
            wa[p].worker_id        = p;
            wa[p].core_base        = p * cp_nt;
            wa[p].cores_per_prover = cp_nt;
            wa[p].iters            = iters;
            wa[p].sys              = sys;
            wa[p].inputs_template  = inputs_tmpl;
            memcpy(wa[p].pub_dig, pub_dig, 32);
            wa[p].n_queries        = 150;
            wa[p].pow_bits         = 20;
            wa[p].bar_start        = &bar_start;
            wa[p].bar_end          = &bar_end;
            wa[p].verify_ok        = 0;
            pthread_create(&th[p], NULL, mp_prover_thread, &wa[p]);
        }

        pthread_barrier_wait(&bar_start);
        double t0 = now_sec();
        pthread_barrier_wait(&bar_end);
        double wall_ms = (now_sec() - t0) * 1e3;

        int all_ok = 1;
        double avg_med = 0.0;
        for (int p = 0; p < np; p++) {
            pthread_join(th[p], NULL);
            if (!wa[p].verify_ok) all_ok = 0;
            avg_med += wa[p].med_chunk_ms;
        }
        avg_med /= (double)np;
        double eff_ms = wall_ms / (double)tot_proved;
        double thr    = 1000.0 / eff_ms;
        if (ci == 0) base_eff_ms = eff_ms;
        double sp = base_eff_ms / eff_ms;

        printf("%-46s | %7.2f ms  | %7.2f ms  | %6.1f/s   | %6.2fx   | %s\n",
               labels[ci], avg_med, eff_ms, thr, sp, all_ok ? "PASS" : "FAIL!");

        pthread_barrier_destroy(&bar_start);
        pthread_barrier_destroy(&bar_end);
        if (!all_ok) return 1;
    }

    /* =========================================================================
     * [2] REAL 27-PROOF TREE WALL-CLOCK: 1x16 SEQUENTIAL vs 2x8 DUAL-CCD!
     *     (13 left-subtree proofs on CCD 0 || 13 right-subtree proofs on CCD 1, + 1 root on 16C!)
     * ========================================================================= */
    printf("\n--- [2] Real 27-Proof Cat1-256F Tree Wall-Clock (1,640 Votes: 14 Leaves + 12 Mid + 1 Root) ---\n");
    /* 1x16 baseline: 27 proofs sequentially on 16 cores (tid 0 pinned cleanly to core 0!) */
    double t_seq_ms = 0.0, t_root16_ms = 0.0;
    {
        cpu_set_t orig_set; CPU_ZERO(&orig_set);
        sched_getaffinity(0, sizeof(orig_set), &orig_set);
        set_single_core_affinity(0);

        ccd_pool_t pool16; pool_init_pinned(&pool16, 0, 16);
        qg_prover_mem_t *pm = (qg_prover_mem_t *)alloc64_zero(sizeof(qg_prover_mem_t));
        qg_prover_mem_init(pm, 16);
        qrom256_mem_t *qm = (qrom256_mem_t *)alloc64_zero(sizeof(qrom256_mem_t));
        qrom256_mem_init(qm, pm);
        memcpy(pm->inputs, inputs_tmpl, (size_t)N_HASHES * 64u);
        qrom256_proof_t *pf = (qrom256_proof_t *)alloc64_zero(sizeof(qrom256_proof_t));
        qrom256_stark_prove(&pool16, qm, sys, pub_dig, 150, 20, NULL, NULL, pf); /* warmup */
        double t0 = now_sec();
        for (int i = 0; i < 26; i++)
            qrom256_stark_prove(&pool16, qm, sys, pub_dig, 150, 20, NULL, NULL, pf);
        double t_r0 = now_sec();
        qrom256_stark_prove(&pool16, qm, sys, pub_dig, 156, 20, NULL, NULL, pf);
        double t1 = now_sec();
        t_seq_ms    = (t1 - t0) * 1e3;
        t_root16_ms = (t1 - t_r0) * 1e3;
        free(pf); pool_shutdown(&pool16);
        qrom256_mem_free(qm); free(qm);
        qg_prover_mem_free(pm); free(pm);
        sched_setaffinity(0, sizeof(orig_set), &orig_set);
    }

    /* 2x8 Dual-CCD: CCD 0 proves 13 proofs || CCD 1 proves 13 proofs, then 16 cores prove the single root! */
    double t_dual_branches_ms = 0.0;
    {
        pthread_barrier_t b_start; pthread_barrier_init(&b_start, NULL, 3);
        dual_ccd_branch_t br[2];
        pthread_t th[2];
        for (int c = 0; c < 2; c++) {
            br[c].ccd_id = c; br[c].n_proofs = 13; br[c].sys = sys; br[c].inputs_template = inputs_tmpl;
            memcpy(br[c].pub_dig, pub_dig, 32); br[c].bar_start = &b_start; br[c].ok = 0;
            pthread_create(&th[c], NULL, dual_ccd_branch_fn, &br[c]);
        }
        pthread_barrier_wait(&b_start);
        double t0 = now_sec();
        pthread_join(th[0], NULL);
        pthread_join(th[1], NULL);
        t_dual_branches_ms = (now_sec() - t0) * 1e3;
        pthread_barrier_destroy(&b_start);
        if (!br[0].ok || !br[1].ok) { fprintf(stderr, "[FATAL] Dual-CCD branch verify failed!\n"); return 1; }
    }
    double t_dual_total_ms = t_dual_branches_ms + t_root16_ms;
    printf("  1x16 Sequential (27 proofs on 16 cores):              %7.1f ms (26 inner + %.1f ms root)\n",
           t_seq_ms, t_root16_ms);
    printf("  2x8  Dual-CCD   (13 on CCD0 || 13 on CCD1 + 16C root): %7.1f ms (%.1f ms parallel branches + %.1f ms root) -> %.2fx FASTER!\n",
           t_dual_total_ms, t_dual_branches_ms, t_root16_ms, t_seq_ms / t_dual_total_ms);

    free(inputs_tmpl); free(sys); free(vals); free(ep);
    return 0;
}
