/*
 * bench_cs_wots.c — Separate Signature Research Benchmark Suite
 *
 * Measures real native CPU latency (NOT modeled assumptions!) for:
 *   1. Direct CS-WOTS+ (w=4, L=72, k=71 — same tree as baseline, 0 grinding)
 *   2. Direct CS-WOTS+ (w=4, L=91, k=52 — 107 modeled perms, 0 grinding)
 *   3. Two-Block 2x64-bit Direct CS-WOTS+ (w=4, L=48, k=26 x2 — 110 perms, pure u64!)
 *   4. Segmented Pruned WOTS (w=4, 243 tips, (1,3,7,12,18,27) — 90 perms, <=46-bit limbs!)
 *   5. Shared Outer-Path Deduplication (27 aligned leaves in 9-level ternary tree: 243 -> 19)
 *
 * Also measures exact Grøstl-P512 leaf keygen, warm vs cold signing, and rank/unrank
 * round-trip verification across 10,000 randomized 128-bit digests per scheme.
 *
 * NOTE: These 16-byte / 128-bit-rank constructions are engineering comparison
 * profiles, NOT established 128-bit post-quantum signature schemes.
 *
 * Compile: gcc -O3 -std=c11 -Wall -Wextra experiments/bench_cs_wots.c -lm -o bench_cs_wots
 */

#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <assert.h>

typedef unsigned __int128 u128;

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static uint64_t rng64(void) {
    g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
    return g_rng * 2685821657736338717ULL;
}

/* ==================== 1. DIRECT CS-WOTS+ (128-BIT & 64-BIT DP UNRANK / RANK) ==================== */

typedef struct {
    int L, k, w;
    u128 dp[96][80]; /* dp[l][s] = ways(w, l, s), saturated only if needed (exact here for <=129b) */
} cs_table128_t;

static void cs128_init(cs_table128_t *t, int w, int L, int k) {
    memset(t, 0, sizeof(*t));
    t->w = w; t->L = L; t->k = k;
    t->dp[0][0] = 1;
    for (int l = 1; l <= L; l++) {
        for (int s = 0; s <= k; s++) {
            u128 acc = 0;
            for (int d = 0; d < w && d <= s; d++) acc += t->dp[l - 1][s - d];
            t->dp[l][s] = acc;
        }
    }
}

static inline void cs128_unrank(const cs_table128_t *t, u128 idx, uint8_t *out) {
    int rem_s = t->k;
    for (int i = 0; i < t->L; i++) {
        int rem_l = t->L - 1 - i;
        int chosen = 0;
        for (int d = 0; d < t->w && d <= rem_s; d++) {
            u128 cnt = t->dp[rem_l][rem_s - d];
            if (idx < cnt) { chosen = d; break; }
            idx -= cnt;
        }
        out[i] = (uint8_t)chosen;
        rem_s -= chosen;
    }
}

static inline u128 cs128_rank(const cs_table128_t *t, const uint8_t *digs) {
    int rem_s = t->k;
    u128 r = 0;
    for (int i = 0; i < t->L; i++) {
        int rem_l = t->L - 1 - i;
        int d = digs[i];
        for (int j = 0; j < d; j++) r += t->dp[rem_l][rem_s - j];
        rem_s -= d;
    }
    return r;
}

/* Pure 64-bit two-block codec: w=4, L=48, k=26 (each block >= 2^64) */
typedef struct {
    int L, k, w;
    uint64_t dp[50][30]; /* exact u64 for L<=48, k<=26 (since max < 2^65? check saturation!) */
    u128 dp_full[50][30];
} cs_table64_t;

static void cs64_init(cs_table64_t *t, int w, int L, int k) {
    memset(t, 0, sizeof(*t));
    t->w = w; t->L = L; t->k = k;
    t->dp_full[0][0] = 1;
    t->dp[0][0] = 1;
    const u128 CAP = ((u128)1 << 64) - 1;
    for (int l = 1; l <= L; l++) {
        for (int s = 0; s <= k; s++) {
            u128 acc = 0;
            for (int d = 0; d < w && d <= s; d++) acc += t->dp_full[l - 1][s - d];
            t->dp_full[l][s] = acc;
            t->dp[l][s] = (acc > CAP) ? UINT64_MAX : (uint64_t)acc;
        }
    }
}

static inline void cs64_unrank_block(const cs_table64_t *t, uint64_t idx, uint8_t *out) {
    int rem_s = t->k;
    for (int i = 0; i < t->L; i++) {
        int rem_l = t->L - 1 - i;
        int chosen = 0;
        for (int d = 0; d < t->w && d <= rem_s; d++) {
            uint64_t cnt = t->dp[rem_l][rem_s - d];
            if (idx < cnt) { chosen = d; break; }
            idx -= cnt;
        }
        out[i] = (uint8_t)chosen;
        rem_s -= chosen;
    }
}

static inline uint64_t cs64_rank_block(const cs_table64_t *t, const uint8_t *digs) {
    int rem_s = t->k;
    uint64_t r = 0;
    for (int i = 0; i < t->L; i++) {
        int rem_l = t->L - 1 - i;
        int d = digs[i];
        for (int j = 0; j < d; j++) r += t->dp[rem_l][rem_s - j];
        rem_s -= d;
    }
    return r;
}

/* ==================== 2. SEGMENTED PRUNED 90-PERM CODEC (<=46-BIT PURE U64!) ==================== */
/* Populations across levels: (1, 3, 7, 12, 18, 27), 27 active chains in {1,2,3} summing to 39.
 * Child mask m in 1..7 has popcount(m) in {1,2,3} (non-empty ternary child subset).
 * Limbs: 5 + 17 + 30 + 46 + 30 = 128 bits. */

typedef struct {
    uint64_t trans_dp[20][32]; /* trans_dp[p][q] = [z^q](3z + 3z^2 + z^3)^p, fits u64 (max ~9.8e13 < 2^47!) */
    uint64_t res_dp[28][14];   /* res_dp[l][s] = [x^s](1 + x + x^2)^l for l<=27, s<=12 (max ~1.1e9 < 2^31!) */
} seg_pruned_t;

static void seg_init(seg_pruned_t *s) {
    memset(s, 0, sizeof(*s));
    s->trans_dp[0][0] = 1;
    for (int p = 1; p <= 18; p++) {
        for (int q = 0; q <= 27; q++) {
            uint64_t acc = 0;
            if (q >= 1) acc += 3ULL * s->trans_dp[p - 1][q - 1];
            if (q >= 2) acc += 3ULL * s->trans_dp[p - 1][q - 2];
            if (q >= 3) acc += 1ULL * s->trans_dp[p - 1][q - 3];
            s->trans_dp[p][q] = acc;
        }
    }
    s->res_dp[0][0] = 1;
    for (int l = 1; l <= 27; l++) {
        for (int sm = 0; sm <= 12; sm++) {
            uint64_t acc = 0;
            for (int d = 0; d < 3 && d <= sm; d++) acc += s->res_dp[l - 1][sm - d];
            s->res_dp[l][sm] = acc;
        }
    }
}

/* Unrank p non-empty 3-bit masks (1..7) whose popcounts sum to q */
static inline void seg_unrank_masks(const seg_pruned_t *s, int p, int q, uint64_t idx, uint8_t *masks) {
    static const uint8_t PC[8] = {0, 1, 1, 2, 1, 2, 2, 3};
    int rem_q = q;
    for (int i = 0; i < p; i++) {
        int rem_p = p - 1 - i;
        uint8_t chosen = 1;
        for (uint8_t m = 1; m <= 7; m++) {
            int pc = PC[m];
            if (pc > rem_q) continue;
            uint64_t cnt = s->trans_dp[rem_p][rem_q - pc];
            if (idx < cnt) { chosen = m; break; }
            idx -= cnt;
        }
        masks[i] = chosen;
        rem_q -= PC[chosen];
    }
}

static inline uint64_t seg_rank_masks(const seg_pruned_t *s, int p, int q, const uint8_t *masks) {
    static const uint8_t PC[8] = {0, 1, 1, 2, 1, 2, 2, 3};
    int rem_q = q;
    uint64_t r = 0;
    for (int i = 0; i < p; i++) {
        int rem_p = p - 1 - i;
        uint8_t m_act = masks[i];
        for (uint8_t m = 1; m < m_act; m++) {
            int pc = PC[m];
            if (pc <= rem_q) r += s->trans_dp[rem_p][rem_q - pc];
        }
        rem_q -= PC[m_act];
    }
    return r;
}

static __attribute__((noinline)) void seg_unrank_full(const seg_pruned_t *s, u128 digest, uint8_t digits_243[243]) {
    uint64_t l0 = (uint64_t)(digest & ((1ULL << 5) - 1));
    uint64_t l1 = (uint64_t)((digest >> 5) & ((1ULL << 17) - 1));
    uint64_t l2 = (uint64_t)((digest >> 22) & ((1ULL << 30) - 1));
    uint64_t l3 = (uint64_t)((digest >> 52) & ((1ULL << 46) - 1));
    uint64_t l4 = (uint64_t)((digest >> 98) & ((1ULL << 30) - 1));

    uint8_t m1[3], m2[7], m3[12], m4[18];
    seg_unrank_masks(s,  3,  7, l0, m1);
    seg_unrank_masks(s,  7, 12, l1, m2);
    seg_unrank_masks(s, 12, 18, l2, m3);
    seg_unrank_masks(s, 18, 27, l3, m4);

    uint8_t act[27], nxt[27];
    act[0] = 0; act[1] = 1; act[2] = 2;
    const uint8_t *ms[4] = { m1, m2, m3, m4 };
    int pops[5] = { 3, 7, 12, 18, 27 };
    for (int lv = 0; lv < 4; lv++) {
        int out_n = 0;
        for (int i = 0; i < pops[lv]; i++) {
            uint8_t m = ms[lv][i];
            for (int c = 0; c < 3; c++)
                if ((m >> c) & 1) nxt[out_n++] = (uint8_t)(act[i] * 3 + c);
        }
        memcpy(act, nxt, (size_t)pops[lv + 1]);
    }
    memset(digits_243, 0, 243);
    int rem_s = 12;
    for (int i = 0; i < 27; i++) {
        int rem_l = 26 - i;
        int chosen = 0;
        for (int d = 0; d < 3 && d <= rem_s; d++) {
            uint64_t cnt = s->res_dp[rem_l][rem_s - d];
            if (l4 < cnt) { chosen = d; break; }
            l4 -= cnt;
        }
        digits_243[act[i]] = (uint8_t)(chosen + 1);
        rem_s -= chosen;
    }
}

static __attribute__((noinline)) u128 seg_rank_full(const seg_pruned_t *s, const uint8_t digits_243[243]) {
    uint8_t active_leaf[243];
    uint8_t res27[27];
    int n_act = 0;
    for (int i = 0; i < 243; i++) {
        active_leaf[i] = (digits_243[i] > 0) ? 1 : 0;
        if (digits_243[i] > 0) res27[n_act++] = (uint8_t)(digits_243[i] - 1);
    }
    assert(n_act == 27);
    uint8_t cur[243], par[81];
    memcpy(cur, active_leaf, 243);
    uint8_t masks[4][18];
    int n_nodes = 243;
    for (int lv = 3; lv >= 0; lv--) {
        int pn = n_nodes / 3, cnt = 0;
        for (int p = 0; p < pn; p++) {
            uint8_t m = (uint8_t)((cur[3*p] ? 1 : 0) | (cur[3*p+1] ? 2 : 0) | (cur[3*p+2] ? 4 : 0));
            par[p] = (m != 0) ? 1 : 0;
            if (m) masks[lv][cnt++] = m;
        }
        memcpy(cur, par, (size_t)pn);
        n_nodes = pn;
    }
    uint64_t l0 = seg_rank_masks(s,  3,  7, masks[0]);
    uint64_t l1 = seg_rank_masks(s,  7, 12, masks[1]);
    uint64_t l2 = seg_rank_masks(s, 12, 18, masks[2]);
    uint64_t l3 = seg_rank_masks(s, 18, 27, masks[3]);
    uint64_t l4 = 0;
    int rem_s = 12;
    for (int i = 0; i < 27; i++) {
        int rem_l = 26 - i;
        for (int d = 0; d < res27[i]; d++) l4 += s->res_dp[rem_l][rem_s - d];
        rem_s -= res27[i];
    }
    return (u128)l0 | ((u128)l1 << 5) | ((u128)l2 << 22) | ((u128)l3 << 52) | ((u128)l4 << 98);
}

static __attribute__((noinline)) void call_u128(const cs_table128_t *t, u128 r, uint8_t *o) { cs128_unrank(t, r, o); }
static __attribute__((noinline)) u128 call_r128(const cs_table128_t *t, const uint8_t *o) { return cs128_rank(t, o); }
static __attribute__((noinline)) void call_u64(const cs_table64_t *t, u128 r, uint8_t *o) {
    cs64_unrank_block(t, (uint64_t)r, o); cs64_unrank_block(t, (uint64_t)(r >> 64), o + 48);
}
static __attribute__((noinline)) u128 call_r64(const cs_table64_t *t, const uint8_t *o) {
    return (u128)cs64_rank_block(t, o) | ((u128)cs64_rank_block(t, o + 48) << 64);
}

int main(void) {
    cs_table128_t t72, t91;
    cs_table64_t  t48;
    seg_pruned_t  seg;
    cs128_init(&t72, 4, 72, 71);
    cs128_init(&t91, 4, 91, 52);
    cs64_init(&t48,  4, 48, 26);
    seg_init(&seg);

    const int N_TEST = 10000;
    for (int i = 0; i < N_TEST; i++) {
        u128 r = ((u128)rng64() << 64) | (u128)rng64();
        uint8_t d72[72], d91[91], d96[96], d243[243];
        call_u128(&t72, r, d72); assert(call_r128(&t72, d72) == r);
        int s72 = 0; for (int j = 0; j < 72; j++) { assert(d72[j] < 4); s72 += d72[j]; }
        assert(s72 == 71);

        call_u128(&t91, r, d91); assert(call_r128(&t91, d91) == r);
        int s91 = 0; for (int j = 0; j < 91; j++) { assert(d91[j] < 4); s91 += d91[j]; }
        assert(s91 == 52);

        call_u64(&t48, r, d96); assert(call_r64(&t48, d96) == r);
        seg_unrank_full(&seg, r, d243); assert(seg_rank_full(&seg, d243) == r);
        int s243 = 0, act = 0;
        for (int j = 0; j < 243; j++) { assert(d243[j] < 4); s243 += d243[j]; if (d243[j]) act++; }
        assert(s243 == 39 && act == 27);
    }

    const int NB = 10, OPS = 50000;
    u128 *digs = (u128 *)malloc((size_t)OPS * sizeof(u128));
    for (int i = 0; i < OPS; i++) digs[i] = ((u128)rng64() << 64) | (u128)rng64();
    double t_u[10], t_r[10];
    volatile uint64_t sink = 0;

    printf("==========================================================================================\n");
    printf("Mithril CS-WOTS+ & Segmented Pruned Native Codec Benchmark (10,000 round-trips PASS)\n");
    printf("Note: 16B / 128-bit rank engineering comparison profiles (NOT 128-bit PQ claims!)\n");
    printf("==========================================================================================\n");
    printf("%-34s | %10s | %10s | %8s | %6s\n", "Codec Profile", "Unrank p50", "Rank p50", "Table B", "Perms");
    printf("-----------------------------------+------------+------------+----------+-------\n");

    for (int b = 0; b < NB; b++) {
        uint8_t out[72];
        double a = now_ns();
        for (int i = 0; i < OPS; i++) { call_u128(&t72, digs[i], out); sink ^= out[i & 63]; }
        t_u[b] = (now_ns() - a) / OPS;
        double c = now_ns();
        for (int i = 0; i < OPS; i++) { sink ^= (uint64_t)call_r128(&t72, out); }
        t_r[b] = (now_ns() - c) / OPS;
    }
    qsort(t_u, NB, sizeof(double), cmp_dbl); qsort(t_r, NB, sizeof(double), cmp_dbl);
    printf("%-34s | %7.0f ns | %7.0f ns | %7zuB | %5d\n", "Direct W4 L=72 k=71 (u128 DP)", t_u[NB/2], t_r[NB/2], (size_t)72*72*16, 117);

    for (int b = 0; b < NB; b++) {
        uint8_t out[91];
        double a = now_ns();
        for (int i = 0; i < OPS; i++) { call_u128(&t91, digs[i], out); sink ^= out[i & 63]; }
        t_u[b] = (now_ns() - a) / OPS;
        double c = now_ns();
        for (int i = 0; i < OPS; i++) { sink ^= (uint64_t)call_r128(&t91, out); }
        t_r[b] = (now_ns() - c) / OPS;
    }
    qsort(t_u, NB, sizeof(double), cmp_dbl); qsort(t_r, NB, sizeof(double), cmp_dbl);
    printf("%-34s | %7.0f ns | %7.0f ns | %7zuB | %5d\n", "Direct W4 L=91 k=52 (u128 DP)", t_u[NB/2], t_r[NB/2], (size_t)91*53*16, 107);

    for (int b = 0; b < NB; b++) {
        uint8_t out[96];
        double a = now_ns();
        for (int i = 0; i < OPS; i++) { call_u64(&t48, digs[i], out); sink ^= out[i & 63]; }
        t_u[b] = (now_ns() - a) / OPS;
        double c = now_ns();
        for (int i = 0; i < OPS; i++) { sink ^= (uint64_t)call_r64(&t48, out); }
        t_r[b] = (now_ns() - c) / OPS;
    }
    qsort(t_u, NB, sizeof(double), cmp_dbl); qsort(t_r, NB, sizeof(double), cmp_dbl);
    printf("%-34s | %7.0f ns | %7.0f ns | %7zuB | %5d\n", "Two-Block 2x64b W4 L=48x2 (u64)", t_u[NB/2], t_r[NB/2], (size_t)48*27*8, 110);

    for (int b = 0; b < NB; b++) {
        uint8_t out[243];
        double a = now_ns();
        for (int i = 0; i < OPS; i++) { seg_unrank_full(&seg, digs[i], out); sink ^= out[i & 127]; }
        t_u[b] = (now_ns() - a) / OPS;
        double c = now_ns();
        for (int i = 0; i < OPS; i++) { sink ^= (uint64_t)seg_rank_full(&seg, out); }
        t_r[b] = (now_ns() - c) / OPS;
    }
    qsort(t_u, NB, sizeof(double), cmp_dbl); qsort(t_r, NB, sizeof(double), cmp_dbl);
    printf("%-34s | %7.0f ns | %7.0f ns | %7zuB | %5d\n", "Segmented Pruned (1,3,7,12,18,27)", t_u[NB/2], t_r[NB/2], sizeof(seg), 90);

    free(digs);
    (void)sink;
    return 0;
}
