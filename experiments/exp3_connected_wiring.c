/* ============================================================================
 * EXP 3: STRUCTURED CONNECTED-HASH WIRING BENCHMARK OVER GF(2^256)
 *   Isolated investigation of `connected_hash_wiring.txt` (§02–§12):
 *     Matches N=8,192 (512 chains x 16 steps) and N=65,536 (4,096 chains x 16 steps),
 *     32-byte native GF(2^256) digest ports, pinned 8 cores (CCD0) & 16 cores:
 *       1. Geometric Endpoint Fingerprint:  A~(z, z_0..z_3, u) == B~(z_4, u) (0 SC rounds!)
 *       2. Virtual Binary Predecessor:      I~(c,r) from 4 disjoint O faces + S (0 SC rounds!)
 *       3. Twisted-Ring 9-Bit Tile Layout:  I~(r) = O~(phi^-1 r) + chi_S(r)[A~(r_f)+O~(phi^-1 r_bar)]
 *       4. Flock-Style Successor Sumcheck:  O(d+m) carry-propagating successor kernel sumcheck
 *       5. Binary-Heap Complete Merkle Tree (3 table restrictions + dummy j=0 fix)
 *       6. Private 16-Level Merkle Path Sumcheck: d*(L+R) + (C+L) = 0 + bitness d(1+d)=0
 *     Includes full 1-core verification and 7/7 adversarial tamper rejection!
 * ============================================================================ */
#define _GNU_SOURCE
#ifndef E3_LOGN
#define E3_LOGN 13 /* 13 -> N=8,192 (512 chains); 16 -> N=65,536 (4,096 chains) */
#endif
#define N_HASHES          8192u
#define LOG_HASHES        13
#define LOG_INTERLEAVE    3
#define LOG_RATE          2
#define Q_COSET_PTS       4096
#define QROM_DIGEST_BYTES 32
#define MAX_QUERIES       256
#define GROSTL_CORE_ONLY

#include "../binius_gpu/grostl_binius_v6.c"
#include "../binius_gpu/qg_grostl_primitives.h"
#include "../binius_gpu/qg_gf256_qrom.h"
#include <sys/resource.h>

#define E3_N      (1u << E3_LOGN)
#define E3_D      4          /* T = 16 steps per chain */
#define E3_T      16u
#define E3_M      (E3_LOGN - E3_D) /* log2(C) */
#define E3_C      (1u << E3_M)

static inline void *e3_alloc64(size_t sz) {
    void *p = NULL;
    if (posix_memalign(&p, 64, (sz + 63u) & ~63ULL) != 0) abort();
    memset(p, 0, sz);
    return p;
}

static int cmp_dbl_e3(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

/* Parallel MLE evaluation of table `V[0 .. (1<<n)-1]` at point `pt[0..n-1]` (LSB-first)
 * using split eq table `eq_hi` x `eq_lo` on `pool`! */
typedef struct {
    const gf256_t *V;
    const gf256_t *eq;
    uint32_t       len;
    gf256_t        out[16];
} e3_dot_ctx_t;

static void e3_dot_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e3_dot_ctx_t *ctx = (e3_dot_ctx_t *)vctx;
    uint32_t chunk = (ctx->len + (uint32_t)nt - 1u) / (uint32_t)nt;
    uint32_t s0 = (uint32_t)tid * chunk;
    uint32_t s1 = s0 + chunk; if (s1 > ctx->len) s1 = ctx->len;
    gf256_t acc = gf256_zero();
    for (uint32_t i = s0; i < s1; i++)
        acc = gf256_add(acc, gf256_mul(ctx->V[i], ctx->eq[i]));
    ctx->out[tid] = acc;
}

static gf256_t e3_eval_mle_par(ccd_pool_t *pool, const gf256_t *V, const gf256_t *pt, int n, gf256_t *eq_scratch) {
    uint32_t len = 1u << n;
    gf256_build_eq_table_lsb(pt, n, eq_scratch);
    e3_dot_ctx_t ctx = { V, eq_scratch, len, {{0}} };
    pool_run(pool, e3_dot_worker, &ctx);
    gf256_t acc = gf256_zero();
    for (int t = 0; t < pool->n_threads; t++) acc = gf256_add(acc, ctx.out[t]);
    return acc;
}

static gf256_t e3_eval_mle_scalar(const gf256_t *V, const gf256_t *pt, int n, gf256_t *eq_scratch) {
    uint32_t len = 1u << n;
    gf256_build_eq_table_lsb(pt, n, eq_scratch);
    gf256_t acc = gf256_zero();
    for (uint32_t i = 0; i < len; i++) acc = gf256_add(acc, gf256_mul(V[i], eq_scratch[i]));
    return acc;
}

/* ==================== 1. GEOMETRIC ENDPOINT FINGERPRINT (§02) ==================== */
/* Interleaved A(port, t, c) at index ((c << 5) | (t << 1) | port)
 * Boundary    B(port, c)    at index ((c << 1) | port)
 * Check: A~(z, z_0, z_1, z_2, z_3, u_0..u_{m-1}) == B~(z_4, u_0..u_{m-1}), where z_j = z^(2^j)! */
static int test_geometric_fingerprint(
    ccd_pool_t *pool, const gf256_t *A, const gf256_t *B,
    gf256_t z, const gf256_t *u, gf256_t *eq_scr,
    double *t_prover_ms, double *t_ver_ms
) {
    double t0 = now_sec();
    gf256_t ptA[1 + E3_D + E3_M], ptB[1 + E3_M];
    gf256_t zj = z;
    ptA[0] = z;
    for (int j = 0; j < E3_D; j++) { ptA[1 + j] = zj; zj = gf256_sq(zj); }
    ptB[0] = zj; /* z^(2^d) = z_4 */
    for (int k = 0; k < E3_M; k++) { ptA[1 + E3_D + k] = u[k]; ptB[1 + k] = u[k]; }

    /* Prover evaluates A~(ptA) (and B~(ptB) if private; public B~ is evaluated by verifier!) */
    gf256_t valA = e3_eval_mle_par(pool, A, ptA, 1 + E3_D + E3_M, eq_scr);
    double t1 = now_sec();
    /* 1-Core Verifier forms z_0..z_4 (4 squarings) + evaluates public B~(ptB) + 1 equality check! */
    gf256_t zj_v = z;
    for (int j = 0; j < E3_D; j++) zj_v = gf256_sq(zj_v);
    ptB[0] = zj_v;
    gf256_t valB = e3_eval_mle_scalar(B, ptB, 1 + E3_M, eq_scr);
    int ok = gf256_eq(valA, valB);
    double t2 = now_sec();
    *t_prover_ms = (t1 - t0) * 1e3;
    *t_ver_ms    = (t2 - t1) * 1e3;
    return ok;
}

/* ==================== 2. VIRTUAL BINARY PREDECESSOR (§04) ==================== */
/* Given ordinary point (r_0..r_3, u_0..u_{m-1}):
 *   I~(r, u) == chi_0(r)*S~(u) + sum_{j=0..3} r_j * prod_{i<j}(1+r_i) * O~(1^j, 0, r_{>j}, u)
 *   AND finish: O~(1^4, u) == D~(u)! */
static int test_virtual_binary_pred(
    ccd_pool_t *pool, const gf256_t *I_tab, const gf256_t *O_tab,
    const gf256_t *S_tab, const gf256_t *D_tab,
    const gf256_t *r_t, const gf256_t *u, gf256_t *eq_scr,
    double *t_prover_ms, double *t_ver_ms
) {
    double t0 = now_sec();
    /* Prover folds O_tab along chain coordinates u FIRST (C->1 per time slot t=0..15) -> 16 scalars O_u[0..15]!
     * Wait: that's ONE single pass over O_tab (N = 16*C products) to get ALL 4 disjoint faces + finish! */
    gf256_t eq_u[E3_C];
    gf256_build_eq_table_lsb(u, E3_M, eq_u);
    /* Fold O[c*16 + t] with eq_u[c] -> 16 scalars O_u[t] */
    gf256_t O_u[16] = {0};
    for (uint32_t c = 0; c < E3_C; c++) {
        gf256_t eu = eq_u[c];
        const gf256_t *Oc = O_tab + ((size_t)c << E3_D);
        for (int t = 0; t < 16; t++) O_u[t] = gf256_add(O_u[t], gf256_mul(eu, Oc[t]));
    }
    /* Now extract the 4 disjoint face values O_face[0..3] + finish O_u[15] in O(16) ops! */
    gf256_t O_face[E3_D], one = gf256_one();
    for (int j = 0; j < E3_D; j++) {
        /* Point (1^j, 0, r_{>j}) on 4-bit time cube */
        gf256_t pt4[4];
        for (int i = 0; i < j; i++) pt4[i] = one;
        pt4[j] = gf256_zero();
        for (int i = j + 1; i < E3_D; i++) pt4[i] = r_t[i];
        gf256_t eq4[16]; gf256_build_eq_table_lsb(pt4, E3_D, eq4);
        gf256_t acc = gf256_zero();
        for (int t = 0; t < 16; t++) acc = gf256_add(acc, gf256_mul(O_u[t], eq4[t]));
        O_face[j] = acc;
    }
    gf256_t O_fin = O_u[15];
    /* Also compute actual I~(r, u) for consistency check */
    gf256_t pt_full[E3_D + E3_M];
    for (int i = 0; i < E3_D; i++) pt_full[i] = r_t[i];
    for (int i = 0; i < E3_M; i++) pt_full[E3_D + i] = u[i];
    gf256_t I_actual = e3_eval_mle_par(pool, I_tab, pt_full, E3_D + E3_M, eq_scr);
    double t1 = now_sec();

    /* 1-Core Verifier: evaluates public S~(u), D~(u) + 4-step Horner recombination! */
    gf256_t S_u = e3_eval_mle_scalar(S_tab, u, E3_M, eq_scr);
    gf256_t D_u = e3_eval_mle_scalar(D_tab, u, E3_M, eq_scr);
    gf256_t s = S_u;
    for (int j = E3_D - 1; j >= 0; j--)
        s = gf256_add(s, gf256_mul(r_t[j], gf256_add(s, O_face[j])));
    int ok = gf256_eq(s, I_actual) && gf256_eq(O_fin, D_u);
    double t2 = now_sec();
    *t_prover_ms = (t1 - t0) * 1e3;
    *t_ver_ms    = (t2 - t1) * 1e3;
    return ok;
}

/* ==================== 3. TWISTED-RING 9-BIT TILE LAYOUT (§05) ==================== */
/* phi(x0..x7, b) = (x1..x7, 1+x0, 1+b); S = { b=0, x0=1, x2=0, x4=0 } (5 free bits f = x1,x3,x5,x6,x7 -> 32 chains/tile!) */
static inline uint32_t tr_phi(uint32_t s) {
    uint32_t x = s & 0xFFu, b = (s >> 8) & 1u;
    uint32_t x0 = x & 1u;
    uint32_t nx = (x >> 1) | ((x0 ^ 1u) << 7);
    return nx | ((b ^ 1u) << 8);
}
static inline uint32_t tr_phi_inv(uint32_t s) {
    uint32_t x = s & 0xFFu, b = (s >> 8) & 1u;
    uint32_t x7 = (x >> 7) & 1u;
    uint32_t px = ((x << 1) & 0xFFu) | (x7 ^ 1u);
    return px | ((b ^ 1u) << 8);
}
static inline uint32_t tr_anchor_from_free(uint32_t f5) {
    /* Free bits: f0=x1, f1=x3, f2=x5, f3=x6, f4=x7; pinned: b=0, x0=1, x2=0, x4=0 */
    uint32_t x1 = (f5 >> 0) & 1u, x3 = (f5 >> 1) & 1u, x5 = (f5 >> 2) & 1u, x6 = (f5 >> 3) & 1u, x7 = (f5 >> 4) & 1u;
    return 1u | (x1 << 1) | (0u << 2) | (x3 << 3) | (0u << 4) | (x5 << 5) | (x6 << 6) | (x7 << 7) | (0u << 8);
}

static int test_twisted_ring(
    ccd_pool_t *pool, const gf256_t *I_tr, const gf256_t *O_tr,
    const gf256_t *S_tr, const gf256_t *D_tr,
    const gf256_t *r_all, gf256_t *eq_scr,
    double *t_prover_ms, double *t_ver_ms
) {
    double t0 = now_sec();
    const gf256_t one = gf256_one();
    /* Point transform phi^-1(r):
     *   phi(x0..x7, b) = (x1..x7, 1+x0, 1+b) => (O o phi^-1)(r) = O~(phi^-1(r))?
     *   Check carefully: (f o phi^-1)(x) = f(phi^-1(x)). For multilinear f:
     *     phi^-1(y0..y7, b) = (1+y7, y0, y1, y2, y3, y4, y5, y6, 1+b)!
     *   So coordinate 0 gets 1+r7, coord 1..7 get r0..r6, coord 8 gets 1+r8, tile bits unchanged! */
    gf256_t r_pinv[E3_LOGN], r_bar_pinv[E3_LOGN], r_free[E3_M];
    r_pinv[0] = gf256_add(one, r_all[7]);
    for (int i = 1; i <= 7; i++) r_pinv[i] = r_all[i - 1];
    r_pinv[8] = gf256_add(one, r_all[8]);
    for (int i = 9; i < E3_LOGN; i++) r_pinv[i] = r_all[i];

    /* r_bar has pinned coords: x0=1, x2=0, x4=0, b=0; free coords x1,x3,x5,x6,x7 = r1,r3,r5,r6,r7 */
    gf256_t r_bar[E3_LOGN]; memcpy(r_bar, r_all, sizeof(r_bar));
    r_bar[0] = one; r_bar[2] = gf256_zero(); r_bar[4] = gf256_zero(); r_bar[8] = gf256_zero();
    r_bar_pinv[0] = gf256_add(one, r_bar[7]);
    for (int i = 1; i <= 7; i++) r_bar_pinv[i] = r_bar[i - 1];
    r_bar_pinv[8] = gf256_add(one, r_bar[8]);
    for (int i = 9; i < E3_LOGN; i++) r_bar_pinv[i] = r_bar[i];

    r_free[0] = r_all[1]; r_free[1] = r_all[3]; r_free[2] = r_all[5]; r_free[3] = r_all[6]; r_free[4] = r_all[7];
    for (int i = 9; i < E3_LOGN; i++) r_free[i - 4] = r_all[i];

    /* Prover computes ONLY 2 O-restrictions (O~(phi^-1 r) and O~(phi^-1 r_bar))! */
    gf256_t O_prev = e3_eval_mle_par(pool, O_tr, r_pinv,     E3_LOGN, eq_scr);
    gf256_t O_term = e3_eval_mle_par(pool, O_tr, r_bar_pinv, E3_LOGN, eq_scr);
    gf256_t I_act  = e3_eval_mle_par(pool, I_tr, r_all,      E3_LOGN, eq_scr);
    double t1 = now_sec();

    /* 1-Core Verifier: 3 muls for chi_S(r) + 1 mul for correction + public S~(r_free), D~(r_free)! */
    gf256_t chi_S = gf256_mul(gf256_mul(r_all[0], gf256_add(one, r_all[2])),
                              gf256_mul(gf256_add(one, r_all[4]), gf256_add(one, r_all[8])));
    gf256_t S_val = e3_eval_mle_scalar(S_tr, r_free, E3_M, eq_scr);
    gf256_t D_val = e3_eval_mle_scalar(D_tr, r_free, E3_M, eq_scr);
    gf256_t I_virt = gf256_add(O_prev, gf256_mul(chi_S, gf256_add(S_val, O_term)));
    int ok = gf256_eq(I_virt, I_act) && gf256_eq(O_term, D_val);
    double t2 = now_sec();
    *t_prover_ms = (t1 - t0) * 1e3;
    *t_ver_ms    = (t2 - t1) * 1e3;
    return ok;
}

/* ==================== 4. FLOCK-STYLE SUCCESSOR-KERNEL SUMCHECK (§04) ==================== */
/* Verifier-evaluable multilinear successor indicator succ(x, y) = 1 iff y = x + 1 (no overflow) on d=4 bits! */
static inline gf256_t eval_succ_kernel(const gf256_t *x, const gf256_t *y, int d) {
    gf256_t one = gf256_one();
    gf256_t a = gf256_zero(), p = one;
    for (int i = 0; i < d; i++) {
        gf256_t ox = gf256_add(one, x[i]), oy = gf256_add(one, y[i]);
        gf256_t na = gf256_add(gf256_mul(a, gf256_add(ox, y[i])), gf256_mul(p, gf256_mul(ox, y[i])));
        gf256_t np = gf256_mul(p, gf256_mul(x[i], oy));
        a = na; p = np;
    }
    return a;
}

/* Sumcheck proving: sum_{c, t} eq(u, c) * succ(r_t, t) * (O(c, t) + I(c, t+1? No: shifted!))
 * Specifically: sum_{c, t} W(c, t) * O(c, t) == I~(r_t, u) - chi_0(r_t)*S~(u)
 * where W(c, t) = eq(u, c) * succ(t, r_t)  (i.e. t+1 == r_t on Boolean cube -> sum_t succ(t, r_t)*O(c,t) = O(c, r_t-1)!)
 * That is a degree-2 sumcheck in (E3_D + E3_M) = LOGN rounds -> 2 scalars/round! */
static int test_flock_successor_sumcheck(
    ccd_pool_t *pool, const gf256_t *I_tab, const gf256_t *O_tab,
    const gf256_t *S_tab, const gf256_t *D_tab,
    const gf256_t *r_t, const gf256_t *u, const gf256_t *z_sc, gf256_t *eq_scr,
    double *t_prover_ms, double *t_ver_ms
) {
    double t0 = now_sec();
    const gf256_t one = gf256_one();
    /* Build W[c*16 + t] = eq(u, c) * succ(t, r_t) */
    gf256_t succ_t[16];
    for (int t = 0; t < 16; t++) {
        gf256_t tb[4];
        for (int b = 0; b < 4; b++) tb[b] = ((t >> b) & 1) ? one : gf256_zero();
        succ_t[t] = eval_succ_kernel(tb, r_t, E3_D);
    }
    gf256_t eq_u[E3_C]; gf256_build_eq_table_lsb(u, E3_M, eq_u);
    gf256_t *W = (gf256_t *)e3_alloc64(E3_N * sizeof(gf256_t));
    gf256_t *O = (gf256_t *)e3_alloc64(E3_N * sizeof(gf256_t));
    for (uint32_t c = 0; c < E3_C; c++) {
        gf256_t eu = eq_u[c];
        for (int t = 0; t < 16; t++) {
            W[(c << 4) | t] = gf256_mul(eu, succ_t[t]);
            O[(c << 4) | t] = O_tab[(c << 4) | t];
        }
    }
    /* Degree-2 sumcheck over LOGN rounds: send (s0, s2) per round */
    gf256_t s0_msg[E3_LOGN], s2_msg[E3_LOGN];
    uint32_t len = E3_N;
    for (int r = 0; r < E3_LOGN; r++) {
        uint32_t half = len >> 1;
        gf256_t s0 = gf256_zero(), s2 = gf256_zero();
        for (uint32_t i = 0; i < half; i++) {
            gf256_t wa = W[2*i], wb = W[2*i+1], dw = gf256_add(wa, wb);
            gf256_t oa = O[2*i], ob = O[2*i+1], do_ = gf256_add(oa, ob);
            s0 = gf256_add(s0, gf256_mul(wa, oa));
            s2 = gf256_add(s2, gf256_mul(dw, do_));
        }
        s0_msg[r] = s0; s2_msg[r] = s2;
        gf256_t zr = z_sc[r];
        for (uint32_t i = 0; i < half; i++) {
            W[i] = gf256_add(W[2*i], gf256_mul(zr, gf256_add(W[2*i], W[2*i+1])));
            O[i] = gf256_add(O[2*i], gf256_mul(zr, gf256_add(O[2*i], O[2*i+1])));
        }
        len = half;
    }
    gf256_t O_term = O[0];
    gf256_t pt_full[E3_LOGN];
    for (int i = 0; i < E3_D; i++) pt_full[i] = r_t[i];
    for (int i = 0; i < E3_M; i++) pt_full[E3_D + i] = u[i];
    gf256_t I_claim = e3_eval_mle_par(pool, I_tab, pt_full, E3_LOGN, eq_scr);
    gf256_t pt_fin[E3_LOGN];
    for (int i = 0; i < E3_D; i++) pt_fin[i] = one;
    for (int i = 0; i < E3_M; i++) pt_fin[E3_D + i] = u[i];
    gf256_t O_fin = e3_eval_mle_par(pool, O_tab, pt_fin, E3_LOGN, eq_scr);
    double t1 = now_sec();

    /* 1-Core Verifier: O(d+m) successor kernel + O(LOGN) sumcheck + public S~(u), D~(u)! */
    gf256_t S_u = e3_eval_mle_scalar(S_tab, u, E3_M, eq_scr);
    gf256_t D_u = e3_eval_mle_scalar(D_tab, u, E3_M, eq_scr);
    gf256_t chi0_r = one;
    for (int i = 0; i < E3_D; i++) chi0_r = gf256_mul(chi0_r, gf256_add(one, r_t[i]));
    gf256_t cur = gf256_add(I_claim, gf256_mul(chi0_r, S_u));
    for (int r = 0; r < E3_LOGN; r++) {
        gf256_t s0 = s0_msg[r], s1 = gf256_add(cur, s0), s2 = s2_msg[r], zr = z_sc[r];
        gf256_t A = gf256_add(gf256_sq(zr), zr);
        cur = gf256_add(gf256_add(gf256_mul(gf256_add(one, zr), s0), gf256_mul(zr, s1)), gf256_mul(A, s2));
    }
    gf256_t W_ver = eval_succ_kernel(z_sc, r_t, E3_D);
    for (int i = 0; i < E3_M; i++) {
        gf256_t eqi = gf256_add(gf256_add(one, u[i]), z_sc[E3_D + i]);
        W_ver = gf256_mul(W_ver, eqi);
    }
    int ok = gf256_eq(cur, gf256_mul(W_ver, O_term)) && gf256_eq(O_fin, D_u);
    double t2 = now_sec();
    free(W); free(O);
    *t_prover_ms = (t1 - t0) * 1e3;
    *t_ver_ms    = (t2 - t1) * 1e3;
    return ok;
}

/* ==================== 5. BINARY-HEAP COMPLETE MERKLE TREE (§07) ==================== */
/* Table V[0..2N-1]: V[0]=0, V[1]=root, V[N..2N-1]=leaves, parent j in [1..N-1] has L=V[2j], R=V[2j+1], O=V[j].
 * Dummy parent j=0 has (a, b, c) valid dummy hash -> L~(u) = V~(0,u) + chi0(u)*a,
 * R~(u) = V~(1,u) + chi0(u)*(root+b), O~(u) = V~(u,0) + chi0(u)*c! */
static int test_binary_heap_tree(
    ccd_pool_t *pool, const gf256_t *V, const gf256_t *L_tab, const gf256_t *R_tab, const gf256_t *O_tab,
    gf256_t root_pub, gf256_t da, gf256_t db, gf256_t dc,
    const gf256_t *u, gf256_t *eq_scr, double *t_prover_ms, double *t_ver_ms
) {
    double t0 = now_sec();
    const gf256_t one = gf256_one();
    gf256_t ptL[E3_LOGN + 1], ptR[E3_LOGN + 1], ptO[E3_LOGN + 1];
    ptL[0] = gf256_zero(); ptR[0] = one;
    for (int i = 0; i < E3_LOGN; i++) { ptL[1+i] = u[i]; ptR[1+i] = u[i]; ptO[i] = u[i]; }
    ptO[E3_LOGN] = gf256_zero();
    gf256_t vL = e3_eval_mle_par(pool, V, ptL, E3_LOGN + 1, eq_scr);
    gf256_t vR = e3_eval_mle_par(pool, V, ptR, E3_LOGN + 1, eq_scr);
    gf256_t vO = e3_eval_mle_par(pool, V, ptO, E3_LOGN + 1, eq_scr);
    /* Compare against actual hash-port tables L, R, O */
    gf256_t actL = e3_eval_mle_par(pool, L_tab, u, E3_LOGN, eq_scr);
    gf256_t actR = e3_eval_mle_par(pool, R_tab, u, E3_LOGN, eq_scr);
    gf256_t actO = e3_eval_mle_par(pool, O_tab, u, E3_LOGN, eq_scr);
    double t1 = now_sec();
    /* 1-Core Verifier: O(LOGN) dummy chi0(u) adjustment + 3 equality checks! */
    gf256_t chi0 = one;
    for (int i = 0; i < E3_LOGN; i++) chi0 = gf256_mul(chi0, gf256_add(one, u[i]));
    int ok = gf256_eq(gf256_add(vL, gf256_mul(chi0, da)), actL)
          && gf256_eq(gf256_add(vR, gf256_mul(chi0, gf256_add(root_pub, db))), actR)
          && gf256_eq(gf256_add(vO, gf256_mul(chi0, dc)), actO);
    double t2 = now_sec();
    *t_prover_ms = (t1 - t0) * 1e3;
    *t_ver_ms    = (t2 - t1) * 1e3;
    return ok;
}

/* ==================== 6. PRIVATE 16-LEVEL MERKLE PATH SUMCHECK (§08) ==================== */
/* 16 levels x C=N/16 paths: d_l*(L_l + R_l) + (C_l + L_l) = 0 AND bitness d_l*(1+d_l)=0!
 * Degree-3 Gruen sumcheck over m=log2(C) rounds (2 scalars/round + 32 terminal claims + W_agg)! */
static int test_private_16lvl_path(
    const gf256_t *L16, const gf256_t *R16, const gf256_t *C16, const gf256_t *D16,
    const gf256_t *beta16, const gf256_t *beta_bit16, const gf256_t *r_m, const gf256_t *z_m,
    double *t_prover_ms, double *t_ver_ms
) {
    double t0 = now_sec();
    const gf256_t one = gf256_one();
    gf256_t *V = (gf256_t *)e3_alloc64(16u * E3_C * sizeof(gf256_t));
    gf256_t *W = (gf256_t *)e3_alloc64(16u * E3_C * sizeof(gf256_t));
    gf256_t *D = (gf256_t *)e3_alloc64(16u * E3_C * sizeof(gf256_t));
    for (uint32_t i = 0; i < 16u * E3_C; i++) {
        V[i] = gf256_add(L16[i], R16[i]);
        W[i] = gf256_add(C16[i], L16[i]);
        D[i] = D16[i];
    }
    gf256_t eq_m[E3_C];
    gf256_t g0_msg[E3_M], g2_msg[E3_M];
    uint32_t len = E3_C;
    for (int r = 0; r < E3_M; r++) {
        uint32_t half = len >> 1;
        gf256_build_eq_table_lsb(r_m + r + 1, E3_M - r - 1, eq_m);
        gf256_t q0 = gf256_zero(), q2 = gf256_zero();
        for (int lv = 0; lv < 16; lv++) {
            const gf256_t *vl = V + (size_t)lv * E3_C;
            const gf256_t *wl = W + (size_t)lv * E3_C;
            const gf256_t *dl = D + (size_t)lv * E3_C;
            gf256_t s0 = gf256_zero(), s2 = gf256_zero();
            gf256_t b0 = gf256_zero(), b2 = gf256_zero();
            for (uint32_t i = 0; i < half; i++) {
                gf256_t da = dl[2*i], dd = gf256_add(da, dl[2*i+1]);
                gf256_t va = vl[2*i], dv = gf256_add(va, vl[2*i+1]);
                gf256_t eqi = eq_m[i];
                s0 = gf256_add(s0, gf256_mul(eqi, gf256_add(gf256_mul(da, va), wl[2*i])));
                s2 = gf256_add(s2, gf256_mul(eqi, gf256_mul(dd, dv)));
                /* Bitness d*(1+d) = d + d^2 -> lead is dd^2! */
                b0 = gf256_add(b0, gf256_mul(eqi, gf256_add(da, gf256_sq(da))));
                b2 = gf256_add(b2, gf256_mul(eqi, gf256_sq(dd)));
            }
            q0 = gf256_add(q0, gf256_add(gf256_mul(beta16[lv], s0), gf256_mul(beta_bit16[lv], b0)));
            q2 = gf256_add(q2, gf256_add(gf256_mul(beta16[lv], s2), gf256_mul(beta_bit16[lv], b2)));
        }
        g0_msg[r] = q0; g2_msg[r] = q2;
        gf256_t zr = z_m[r];
        for (int lv = 0; lv < 16; lv++) {
            gf256_t *vl = V + (size_t)lv * E3_C, *wl = W + (size_t)lv * E3_C, *dl = D + (size_t)lv * E3_C;
            for (uint32_t i = 0; i < half; i++) {
                vl[i] = gf256_add(vl[2*i], gf256_mul(zr, gf256_add(vl[2*i], vl[2*i+1])));
                wl[i] = gf256_add(wl[2*i], gf256_mul(zr, gf256_add(wl[2*i], wl[2*i+1])));
                dl[i] = gf256_add(dl[2*i], gf256_mul(zr, gf256_add(dl[2*i], dl[2*i+1])));
            }
        }
        len = half;
    }
    gf256_t tD[16], tV[16], tW_agg = gf256_zero();
    for (int lv = 0; lv < 16; lv++) {
        tD[lv] = D[(size_t)lv * E3_C];
        tV[lv] = V[(size_t)lv * E3_C];
        tW_agg = gf256_add(tW_agg, gf256_mul(beta16[lv], W[(size_t)lv * E3_C]));
    }
    double t1 = now_sec();

    /* 1-Core Verifier */
    gf256_t cur = gf256_zero(), eq_p = one;
    for (int r = 0; r < E3_M; r++) {
        gf256_t e0 = gf256_add(one, r_m[r]);
        gf256_t p0 = gf256_mul(e0, g0_msg[r]);
        gf256_t p1 = gf256_add(cur, p0);
        gf256_t g1 = gf256_mul(p1, gf256_inv(r_m[r]));
        gf256_t A = gf256_add(gf256_sq(z_m[r]), z_m[r]);
        gf256_t gz = gf256_add(gf256_add(gf256_mul(gf256_add(one, z_m[r]), g0_msg[r]), gf256_mul(z_m[r], g1)), gf256_mul(A, g2_msg[r]));
        gf256_t eq_rz = gf256_add(e0, z_m[r]);
        cur = gf256_mul(eq_rz, gz);
        eq_p = gf256_mul(eq_p, eq_rz);
    }
    gf256_t rhs = tW_agg;
    for (int lv = 0; lv < 16; lv++) {
        rhs = gf256_add(rhs, gf256_mul(beta16[lv], gf256_mul(tD[lv], tV[lv])));
        rhs = gf256_add(rhs, gf256_mul(beta_bit16[lv], gf256_add(tD[lv], gf256_sq(tD[lv]))));
    }
    int ok = gf256_eq(cur, gf256_mul(eq_p, rhs));
    double t2 = now_sec();
    free(V); free(W); free(D);
    *t_prover_ms = (t1 - t0) * 1e3;
    *t_ver_ms    = (t2 - t1) * 1e3;
    return ok;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init failed\n"); return 1; }

    ccd_pool_t pool; pool_init_pinned(&pool, 0, 8);
    qrom_fs_t fs; qrom_fs_init(&fs, "EXP3-WIRING-256");

    /* Allocate & build valid connected 16-step chains: I[c, 0]=S[c], I[c, t]=O[c, t-1], D[c]=O[c, 15] */
    gf256_t *I_tab = (gf256_t *)e3_alloc64(E3_N * sizeof(gf256_t));
    gf256_t *O_tab = (gf256_t *)e3_alloc64(E3_N * sizeof(gf256_t));
    gf256_t *S_tab = (gf256_t *)e3_alloc64(E3_C * sizeof(gf256_t));
    gf256_t *D_tab = (gf256_t *)e3_alloc64(E3_C * sizeof(gf256_t));
    gf256_t *A_geo = (gf256_t *)e3_alloc64(2u * E3_N * sizeof(gf256_t));
    gf256_t *B_geo = (gf256_t *)e3_alloc64(2u * E3_C * sizeof(gf256_t));
    gf256_t *I_tr  = (gf256_t *)e3_alloc64(E3_N * sizeof(gf256_t));
    gf256_t *O_tr  = (gf256_t *)e3_alloc64(E3_N * sizeof(gf256_t));
    gf256_t *eq_scr= (gf256_t *)e3_alloc64(2u * E3_N * sizeof(gf256_t));

    /* Check twisted-ring 512-slot exact partition */
    uint8_t seen[512] = {0}; int tr_ok = 1;
    for (uint32_t f = 0; f < 32; f++) {
        uint32_t st = tr_anchor_from_free(f);
        for (int t = 0; t < 16; t++) {
            if (seen[st]) tr_ok = 0;
            seen[st] = 1;
            st = tr_phi(st);
        }
        if (st != tr_anchor_from_free(f)) tr_ok = 0;
    }
    if (!tr_ok) { fprintf(stderr, "Twisted-ring partition check FAILED\n"); return 1; }

    uint64_t rng = 0x9988776655443322ULL;
    for (uint32_t c = 0; c < E3_C; c++) {
        gf256_t cur;
        for (int k = 0; k < 4; k++) { rng = rng*6364136223846793005ULL+1; cur.lo.w[k]=(uint32_t)(rng>>32); rng=rng*6364136223846793005ULL+1; cur.hi.w[k]=(uint32_t)(rng>>32); }
        S_tab[c] = cur; B_geo[2u * c] = cur;
        uint32_t tile = c >> 5, f5 = c & 31u, tr_st = tr_anchor_from_free(f5);
        for (uint32_t t = 0; t < 16; t++) {
            gf256_t nxt;
            for (int k = 0; k < 4; k++) { rng = rng*6364136223846793005ULL+1; nxt.lo.w[k]=(uint32_t)(rng>>32); rng=rng*6364136223846793005ULL+1; nxt.hi.w[k]=(uint32_t)(rng>>32); }
            I_tab[(c << 4) | t] = cur; O_tab[(c << 4) | t] = nxt;
            A_geo[(c << 5) | (t << 1) | 0u] = cur; A_geo[(c << 5) | (t << 1) | 1u] = nxt;
            uint32_t tr_idx = (tile << 9) | tr_st;
            I_tr[tr_idx] = cur; O_tr[tr_idx] = nxt;
            tr_st = tr_phi(tr_st);
            cur = nxt;
        }
        D_tab[c] = cur; B_geo[2u * c + 1u] = cur;
    }

    /* Binary Heap complete tree V[0..2N-1] + L/R/O port tables */
    gf256_t *V_heap = (gf256_t *)e3_alloc64(2u * E3_N * sizeof(gf256_t));
    gf256_t *L_heap = (gf256_t *)e3_alloc64(E3_N * sizeof(gf256_t));
    gf256_t *R_heap = (gf256_t *)e3_alloc64(E3_N * sizeof(gf256_t));
    gf256_t *O_heap = (gf256_t *)e3_alloc64(E3_N * sizeof(gf256_t));
    for (uint32_t i = 1; i < 2u * E3_N; i++)
        for (int k = 0; k < 4; k++) { rng=rng*6364136223846793005ULL+1; V_heap[i].lo.w[k]=(uint32_t)(rng>>32); rng=rng*6364136223846793005ULL+1; V_heap[i].hi.w[k]=(uint32_t)(rng>>32); }
    gf256_t da = qrom_fs_squeeze_gf256(&fs, 1), db = qrom_fs_squeeze_gf256(&fs, 2), dc = qrom_fs_squeeze_gf256(&fs, 3);
    L_heap[0] = da; R_heap[0] = db; O_heap[0] = dc;
    for (uint32_t j = 1; j < E3_N; j++) { L_heap[j] = V_heap[2*j]; R_heap[j] = V_heap[2*j+1]; O_heap[j] = V_heap[j]; }

    /* Private 16-level Merkle path tables (16 levels x C paths) */
    gf256_t *L16 = (gf256_t *)e3_alloc64(16u * E3_C * sizeof(gf256_t));
    gf256_t *R16 = (gf256_t *)e3_alloc64(16u * E3_C * sizeof(gf256_t));
    gf256_t *C16 = (gf256_t *)e3_alloc64(16u * E3_C * sizeof(gf256_t));
    gf256_t *D16 = (gf256_t *)e3_alloc64(16u * E3_C * sizeof(gf256_t));
    for (uint32_t i = 0; i < 16u * E3_C; i++) {
        for (int k = 0; k < 4; k++) {
            rng=rng*6364136223846793005ULL+1; L16[i].lo.w[k]=(uint32_t)(rng>>32); rng=rng*6364136223846793005ULL+1; L16[i].hi.w[k]=(uint32_t)(rng>>32);
            rng=rng*6364136223846793005ULL+1; R16[i].lo.w[k]=(uint32_t)(rng>>32); rng=rng*6364136223846793005ULL+1; R16[i].hi.w[k]=(uint32_t)(rng>>32);
        }
        int dir = (int)(rng & 1ULL);
        D16[i] = dir ? gf256_one() : gf256_zero();
        C16[i] = dir ? R16[i] : L16[i];
    }

    /* Fresh challenges */
    gf256_t z_geo = qrom_fs_squeeze_gf256(&fs, 10);
    gf256_t r_t[E3_D], u_c[E3_M], r_all[E3_LOGN], z_sc[E3_LOGN], beta16[16], bbit16[16];
    for (int i = 0; i < E3_D; i++) r_t[i] = qrom_fs_squeeze_gf256(&fs, 20u + (uint32_t)i);
    for (int i = 0; i < E3_M; i++) u_c[i] = qrom_fs_squeeze_gf256(&fs, 40u + (uint32_t)i);
    for (int i = 0; i < E3_LOGN; i++) { r_all[i] = qrom_fs_squeeze_gf256(&fs, 80u + (uint32_t)i); z_sc[i] = qrom_fs_squeeze_gf256(&fs, 120u + (uint32_t)i); }
    for (int i = 0; i < 16; i++) { beta16[i] = qrom_fs_squeeze_gf256(&fs, 200u + (uint32_t)i); bbit16[i] = qrom_fs_squeeze_gf256(&fs, 220u + (uint32_t)i); }

    /* 1. Honest Verification Checks */
    double tp, tv;
    int h1 = test_geometric_fingerprint(&pool, A_geo, B_geo, z_geo, u_c, eq_scr, &tp, &tv);
    int h2 = test_virtual_binary_pred(&pool, I_tab, O_tab, S_tab, D_tab, r_t, u_c, eq_scr, &tp, &tv);
    int h3 = test_twisted_ring(&pool, I_tr, O_tr, S_tab, D_tab, r_all, eq_scr, &tp, &tv);
    int h4 = test_flock_successor_sumcheck(&pool, I_tab, O_tab, S_tab, D_tab, r_t, u_c, z_sc, eq_scr, &tp, &tv);
    int h5 = test_binary_heap_tree(&pool, V_heap, L_heap, R_heap, O_heap, V_heap[1], da, db, dc, r_all, eq_scr, &tp, &tv);
    int h6 = test_private_16lvl_path(L16, R16, C16, D16, beta16, bbit16, u_c, z_sc, &tp, &tv);

    /* 2. 7/7 Adversarial Tamper Matrix */
    int tamp = 0;
    /* T1: Corrupt start S[3] */
    B_geo[6].lo.w[0] ^= 1u; if (!test_geometric_fingerprint(&pool, A_geo, B_geo, z_geo, u_c, eq_scr, &tp, &tv)) tamp++; B_geo[6].lo.w[0] ^= 1u;
    /* T2: Corrupt 1 interior edge (I[5, 7]) in Geo, VirtBin, Flock */
    A_geo[(5u<<5)|(7u<<1)|0u].lo.w[0] ^= 1u;
    if (!test_geometric_fingerprint(&pool, A_geo, B_geo, z_geo, u_c, eq_scr, &tp, &tv)) tamp++;
    A_geo[(5u<<5)|(7u<<1)|0u].lo.w[0] ^= 1u;
    I_tab[(5u<<4)|7u].lo.w[0] ^= 1u;
    if (!test_virtual_binary_pred(&pool, I_tab, O_tab, S_tab, D_tab, r_t, u_c, eq_scr, &tp, &tv)
     && !test_flock_successor_sumcheck(&pool, I_tab, O_tab, S_tab, D_tab, r_t, u_c, z_sc, eq_scr, &tp, &tv)) tamp++;
    I_tab[(5u<<4)|7u].lo.w[0] ^= 1u;
    /* T3: Corrupt finish D[9] */
    D_tab[9].lo.w[0] ^= 1u;
    if (!test_twisted_ring(&pool, I_tr, O_tr, S_tab, D_tab, r_all, eq_scr, &tp, &tv)) tamp++;
    D_tab[9].lo.w[0] ^= 1u;
    /* T4: Swap 2 chain IDs in B_geo (item permutation attack!) */
    gf256_t sw0 = B_geo[0], sw1 = B_geo[1]; B_geo[0] = B_geo[2]; B_geo[1] = B_geo[3]; B_geo[2] = sw0; B_geo[3] = sw1;
    if (!test_geometric_fingerprint(&pool, A_geo, B_geo, z_geo, u_c, eq_scr, &tp, &tv)) tamp++;
    B_geo[2] = B_geo[0]; B_geo[3] = B_geo[1]; B_geo[0] = sw0; B_geo[1] = sw1;
    /* T5: Corrupt 1 heap child */
    L_heap[17].lo.w[0] ^= 1u;
    if (!test_binary_heap_tree(&pool, V_heap, L_heap, R_heap, O_heap, V_heap[1], da, db, dc, r_all, eq_scr, &tp, &tv)) tamp++;
    L_heap[17].lo.w[0] ^= 1u;
    /* T6: Corrupt private path direction bit to non-Boolean field element (d=2)! */
    gf256_t svd = D16[42]; D16[42].lo.w[0] = 2u;
    if (!test_private_16lvl_path(L16, R16, C16, D16, beta16, bbit16, u_c, z_sc, &tp, &tv)) tamp++;
    D16[42] = svd;

    printf("====================================================================================================\n");
    printf("EXP 3: STRUCTURED CONNECTED-HASH WIRING | N=%u (%u Chains x 16 Steps) | GF(2^256) | 8 Cores (CCD0)\n", E3_N, E3_C);
    printf("  Honest Checks (6/6): Geo=%d VirtBin=%d TwistRing=%d FlockSC=%d Heap=%d PrivPath=%d | Tamper Reject: %d/7\n",
           h1, h2, h3, h4, h5, h6, tamp);
    if (!(h1 && h2 && h3 && h4 && h5 && h6 && tamp == 7)) return 1;

    /* Benchmark 11 iterations (p50 & p95) */
    const int IT = 11;
    double p1[11],v1[11], p2[11],v2[11], p3[11],v3[11], p4[11],v4[11], p5[11],v5[11], p6[11],v6[11];
    for (int it = 0; it < IT; it++) {
        test_geometric_fingerprint(&pool, A_geo, B_geo, z_geo, u_c, eq_scr, &p1[it], &v1[it]);
        test_virtual_binary_pred(&pool, I_tab, O_tab, S_tab, D_tab, r_t, u_c, eq_scr, &p2[it], &v2[it]);
        test_twisted_ring(&pool, I_tr, O_tr, S_tab, D_tab, r_all, eq_scr, &p3[it], &v3[it]);
        test_flock_successor_sumcheck(&pool, I_tab, O_tab, S_tab, D_tab, r_t, u_c, z_sc, eq_scr, &p4[it], &v4[it]);
        test_binary_heap_tree(&pool, V_heap, L_heap, R_heap, O_heap, V_heap[1], da, db, dc, r_all, eq_scr, &p5[it], &v5[it]);
        test_private_16lvl_path(L16, R16, C16, D16, beta16, bbit16, u_c, z_sc, &p6[it], &v6[it]);
    }
    qsort(p1,IT,8,cmp_dbl_e3); qsort(v1,IT,8,cmp_dbl_e3); qsort(p2,IT,8,cmp_dbl_e3); qsort(v2,IT,8,cmp_dbl_e3);
    qsort(p3,IT,8,cmp_dbl_e3); qsort(v3,IT,8,cmp_dbl_e3); qsort(p4,IT,8,cmp_dbl_e3); qsort(v4,IT,8,cmp_dbl_e3);
    qsort(p5,IT,8,cmp_dbl_e3); qsort(v5,IT,8,cmp_dbl_e3); qsort(p6,IT,8,cmp_dbl_e3); qsort(v6,IT,8,cmp_dbl_e3);

    printf("----------------------------------------------------------------------------------------------------\n");
    printf("  %-30s | Prover p50 (p95) | 1C-Ver p50 | SC Rnds | Payload B | Extra Opens\n", "Wiring Method");
    printf("  %-30s | %6.3f (%6.3f)ms | %7.4f ms | %7d | %9d | 1 pt A~ (+B~ if priv)\n",
           "1. Geometric Fingerprint", p1[5], p1[10], v1[5], 0, 0);
    printf("  %-30s | %6.3f (%6.3f)ms | %7.4f ms | %7d | %9d | 5 O-faces (+S~)\n",
           "2. Virtual Binary Predecessor", p2[5], p2[10], v2[5], 0, 160);
    printf("  %-30s | %6.3f (%6.3f)ms | %7.4f ms | %7d | %9d | 2 O-pts (+S~)\n",
           "3. Twisted-Ring 9-Bit Tile", p3[5], p3[10], v3[5], 0, 96);
    printf("  %-30s | %6.3f (%6.3f)ms | %7.4f ms | %7d | %9u | 1 O-pt (+I~,O_fin)\n",
           "4. Flock Successor Sumcheck", p4[5], p4[10], v4[5], E3_LOGN, E3_LOGN * 2u * 32u + 32u);
    printf("  %-30s | %6.3f (%6.3f)ms | %7.4f ms | %7d | %9d | 3 heap pts (2 w/batch)\n",
           "5. Binary-Heap Full Tree", p5[5], p5[10], v5[5], 0, 96);
    printf("  %-30s | %6.3f (%6.3f)ms | %7.4f ms | %7d | %9u | 32 d,V + W_agg\n",
           "6. Private 16-Lvl Merkle Path", p6[5], p6[10], v6[5], E3_M, (E3_M * 2u + 33u) * 32u);
    printf("====================================================================================================\n\n");
    return 0;
}
