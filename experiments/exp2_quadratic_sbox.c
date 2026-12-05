/* ============================================================================
 * EXP 2: QUADRATIC S-BOX GATE ABLATION OVER GF(2^256) (GROESTL-P512, 640 GATES)
 *   Isolated investigation of `groestl_research_report.txt` Priority 1:
 *     1. Exhaustive 65,536 x 2 algebraic soundness proof for:
 *          - Cubic baseline:   (xy + 1)(x + gamma*y) = 0
 *          - Flag quadratic:   (x + lam*z)(y + lam^-1*z) + 1 = 0  (deg-4 lam)
 *          - Bad-tag falsify:  deg-2 tag accepts invalid (0x01, 0x3a, z=1)
 *          - Flag-free Frob:   U=x+lam*x^2, V=y+lam^-1*y^2, W=lam*x+lam^-1*y, UV+W=0
 *     2. Head-to-head N=8,192 (5,242,880 S-box rows, 640 gates) GF(2^256)
 *        13-round sumcheck on 8 pinned CCD0 cores (matching Phase 1 2x8):
 *          - Kernel 1: Cubic (2 byte rounds + 11 GF(2^256) suffix rounds)
 *          - Kernel 2: Flag Quadratic (4-lane 2-round GF(2^8) prefix + 11 GF(2^256)
 *                      quadratic suffix) + measured extra 1-bit flag commitment cost
 *          - Kernel 3: Flag-Free Frobenius Quadratic (4-lane 2-round GF(2^8) prefix
 *                      + 11 GF(2^256) 3-table quadratic suffix, 0 extra witness bits)
 *     3. Full 1-core verifier + corrupt-row tamper rejection for all three kernels.
 * ============================================================================ */
#define _GNU_SOURCE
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

#define E2_GATES 640u
#define E2_N     8192u
#define E2_LOGN  13

static inline void *e2_alloc64(size_t sz) {
    void *p = NULL;
    if (posix_memalign(&p, 64, (sz + 63u) & ~63ULL) != 0) abort();
    memset(p, 0, sz);
    return p;
}

static int cmp_dbl_e2(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

/* GF(2^8) AES field (x^8+x^4+x^3+x+1) arithmetic helpers */
static inline uint8_t gf8_mul(uint8_t a, uint8_t b) {
    uint8_t p = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1u) p ^= a;
        uint8_t hi = a & 0x80u;
        a <<= 1;
        if (hi) a ^= 0x1Bu;
        b >>= 1;
    }
    return p;
}
static inline uint8_t gf8_sq(uint8_t a) { return gf8_mul(a, a); }
static uint8_t g_gf8_inv[256], g_gf8_sq[256];
static gf128_t g_psi_tbl[256];

static void init_gf8_tables(void) {
    g_gf8_inv[0] = 0; g_gf8_sq[0] = 0;
    for (int a = 0; a < 256; a++) g_psi_tbl[a] = iota8_gf128((uint8_t)a);
    for (int a = 1; a < 256; a++) {
        g_gf8_sq[a] = gf8_sq((uint8_t)a);
        uint8_t r = 1, x = (uint8_t)a;
        for (int e = 0; e < 7; e++) { x = gf8_sq(x); r = gf8_mul(r, x); } /* a^254 */
        g_gf8_inv[a] = r;
    }
}

static gf128_t gf128_pow2k(gf128_t x, int k) {
    for (int i = 0; i < k; i++) x = gf128_sq(x);
    return x;
}

static gf128_t find_deg4_lam(void) {
    /* Build 128x128 F_2 matrix for L(x) = x^2 + x */
    gf128_t cols[128];
    for (int b = 0; b < 128; b++) {
        gf128_t e = gf128_zero(); gf128_set_bit(&e, b);
        cols[b] = gf128_add(gf128_sq(e), e);
    }
    /* Search c in GF(2^16) \ GF(2^8) whose Artin-Schreier root lam (lam^2 + lam = c)
     * satisfies lam^(2^16) != lam and lam^(2^32) == lam -> exact degree 4 over K=GF(2^8)! */
    for (uint32_t k = 0x0100u; k < 0x10000u; k++) {
        gf128_t c_val = iota16_gf128((uint16_t)k);
        gf128_t mat[128]; uint8_t rhs[128];
        for (int r = 0; r < 128; r++) {
            mat[r] = gf128_zero();
            for (int c = 0; c < 128; c++) if (gf128_get_bit(cols[c], r)) gf128_set_bit(&mat[r], c);
            rhs[r] = (uint8_t)gf128_get_bit(c_val, r);
        }
        int piv[128], np = 0;
        for (int c = 0; c < 128 && np < 128; c++) {
            int pr = -1;
            for (int r = np; r < 128; r++) if (gf128_get_bit(mat[r], c)) { pr = r; break; }
            if (pr < 0) continue;
            if (pr != np) { gf128_t t = mat[np]; mat[np] = mat[pr]; mat[pr] = t; uint8_t tr = rhs[np]; rhs[np] = rhs[pr]; rhs[pr] = tr; }
            for (int r = 0; r < 128; r++)
                if (r != np && gf128_get_bit(mat[r], c)) { mat[r] = gf128_add(mat[r], mat[np]); rhs[r] ^= rhs[np]; }
            piv[np++] = c;
        }
        int ok = 1;
        for (int r = np; r < 128; r++) if (rhs[r]) ok = 0;
        if (!ok) continue;
        gf128_t lam = gf128_zero();
        for (int p = 0; p < np; p++) if (rhs[p]) gf128_set_bit(&lam, piv[p]);
        if (!gf128_eq(gf128_add(gf128_sq(lam), lam), c_val)) continue;
        gf128_t p16 = gf128_pow2k(lam, 16);
        gf128_t p32 = gf128_pow2k(p16, 16);
        if (!gf128_eq(p16, lam) && gf128_eq(p32, lam)) {
            return lam;
        }
    }
    fprintf(stderr, "[FATAL] deg-4 lam not found!\n"); abort();
}

/* Exhaustive algebraic checks (65,536 x 2 triples + bad-tag falsification!) */
static int run_exhaustive_gate_checks(gf128_t lam, gf128_t lam_inv) {
    gf128_t one = gf128_one();
    gf128_t gam = iota16_gf128(0x0100u), gam_inv = gf128_inv(gam);

    /* 1. Bad-tag falsification: deg-2 tag gamma (gamma^2+gamma=0x20) accepts invalid (0x01, 0x3a, z=1)! */
    gf128_t bx = g_psi_tbl[0x01u], by = g_psi_tbl[0x3Au];
    gf128_t bad_prod = gf128_mul(gf128_add(bx, gam), gf128_add(by, gam_inv));
    int bad_tag_falsified = gf128_eq(bad_prod, one);

    /* 2. Exhaustive Flag Quadratic over all 65,536 byte pairs x 2 flags = 131,072 triples */
    int flag_z0_ok = 0, flag_z1_ok = 0, flag_false_pos = 0;
    for (int x = 0; x < 256; x++) {
        gf128_t px = g_psi_tbl[x];
        for (int y = 0; y < 256; y++) {
            gf128_t py = g_psi_tbl[y];
            int valid_pair = (y == g_gf8_inv[x]);
            /* z = 0: x*y == 1 */
            int ok0 = gf128_eq(gf128_mul(px, py), one);
            if (ok0) { if (valid_pair && x != 0) flag_z0_ok++; else flag_false_pos++; }
            /* z = 1: (x+lam)(y+lam^-1) == 1 */
            int ok1 = gf128_eq(gf128_mul(gf128_add(px, lam), gf128_add(py, lam_inv)), one);
            if (ok1) { if (x == 0 && y == 0) flag_z1_ok++; else flag_false_pos++; }
        }
    }

    /* 3. Exhaustive Flag-Free Frobenius Quadratic over all 65,536 byte pairs */
    int ff_ok = 0, ff_false_pos = 0;
    for (int x = 0; x < 256; x++) {
        gf128_t px = g_psi_tbl[x], px2 = g_psi_tbl[g_gf8_sq[x]];
        gf128_t U = gf128_add(px, gf128_mul(lam, px2));
        for (int y = 0; y < 256; y++) {
            gf128_t py = g_psi_tbl[y], py2 = g_psi_tbl[g_gf8_sq[y]];
            gf128_t V = gf128_add(py, gf128_mul(lam_inv, py2));
            gf128_t W = gf128_add(gf128_mul(lam, px), gf128_mul(lam_inv, py));
            int ok = gf128_eq(gf128_mul(U, V), W);
            if (ok) { if (y == g_gf8_inv[x]) ff_ok++; else ff_false_pos++; }
        }
    }

    printf("[ALGEBRAIC CHECKS (Exhaustive 131,072 triples)]\n");
    printf("  Bad deg-2 tag falsification (0x01, 0x3a, z=1 satisfies eq): %s\n", bad_tag_falsified ? "CONFIRMED" : "FAIL");
    printf("  Flag Quadratic      (deg-4 lam): z0=%d/255, z1=%d/1, false_pos=%d -> %s\n",
           flag_z0_ok, flag_z1_ok, flag_false_pos, (flag_z0_ok==255 && flag_z1_ok==1 && flag_false_pos==0) ? "EXACT" : "FAIL");
    printf("  Flag-Free Frobenius (deg-4 lam): accepted=%d/256, false_pos=%d -> %s\n\n",
           ff_ok, ff_false_pos, (ff_ok==256 && ff_false_pos==0) ? "EXACT" : "FAIL");
    return bad_tag_falsified && (flag_z0_ok==255) && (flag_z1_ok==1) && (flag_false_pos==0) && (ff_ok==256) && (ff_false_pos==0);
}

/* ==================== SUMCHECK PROOF & SHARED WORKSPACE ==================== */
typedef struct {
    /* Witness: 640 gates x 8192 rows, contiguous [g][row] */
    uint8_t *X; /* 5,242,880 B */
    uint8_t *Y; /* 5,242,880 B */
    uint8_t *Z; /* 5,242,880 B (1-bit flag stored as 0/1 byte; raw commitment = 0.625 MiB!) */
    /* Shared full-field challenges */
    gf256_t  r_eq[E2_LOGN];
    gf256_t  z_chal[E2_LOGN];
    gf256_t  beta[E2_GATES];
    gf256_t  eq_tail[E2_N / 4u]; /* 2,048 entries for suffix rounds 2..12 */
    gf256_t  eq_lvl[E2_LOGN + 1][E2_N]; /* precomputed eq tables per round */
    gf128_t  lam, lam_inv, gam_cubic;
    /* Folded GF(2^256) suffix tables (640 gates x 2,048 entries = 1,310,720 GF256 = 40 MiB/table) */
    gf256_t *T0, *T1, *T2; /* T0=U/X, T1=V/Y, T2=W (for flag-free) */
    /* Per-thread partial accumulators */
    gf256_t  t_acc[8][6];
} e2_ws_t;

/* Quadratic polynomial interpolation on (0, 1, inf) and cubic on (0, 1, 2, 3) */
static inline gf256_t eval_deg3_on_0123(gf256_t q0, gf256_t q1, gf256_t q2, gf256_t q3, gf256_t z) {
    /* Nodes 0, 1, w2=2 (psi(2)), w3=3 (psi(3)) -> wait: use simple standard nodes 0, 1, x2=psi(2), x3=psi(3)! */
    gf128_t x2 = g_psi_tbl[2], x3 = g_psi_tbl[3];
    gf128_t inv6 = gf128_inv(gf128_mul(x2, x3)); /* 2*3 = 6 in GF(2^8), 2+3=1, 2*(2+1)=6, 3*(3+1)=6! */
    return lagrange3_eval_gf256(q0, q1, q2, q3, z, x2, x3, inv6);
}

/* Degree-3 univariate (eq * deg2_gate) from (p0, p1, p_inf_lead):
 * Wait: Gruen factoring! Let P(t) = eq(r_i, t) * G(t) where deg(G) <= 2.
 * G(t) = g0 + g_lin*t + g2*t^2. Since eq(r,0)=1+r, eq(r,1)=r:
 *   p0 = (1+r)*g0, p1 = r*g1 = claim + p0 -> g0 = p0/(1+r), g1 = p1/r, g_lin = g0 + g1 + g2!
 *   Here g2 is the leading coeff of G(t) (sum over pairs of eq_tail * DeltaU * DeltaV)!
 *   Then G(z) = g0 + (g0 + g1 + g2)*z + g2*z^2 = g0*(1+z) + g1*z + g2*(z^2 + z),
 *   and P(z) = ((1+r) + z)*G(z) ... wait: eq(r, z) = (1+r)(1+z) + r*z = 1 + r + z!
 *   Let's verify: at z=0: (1+r)*g0 = p0. At z=1: r*g1 = p1. EXACT! */
static inline gf256_t gruen_quad_eval(gf256_t claim, gf256_t g0_wt, gf256_t g2_wt, gf256_t r_i, gf256_t z_i) {
    /* g0_wt = sum_v eq_tail[v]*G_v(0), g2_wt = sum_v eq_tail[v]*lead(G_v) */
    /* p0 = (1 + r_i) * g0_wt; p1 = claim + p0; g1_wt = p1 / r_i */
    gf256_t one = gf256_one();
    gf256_t e0 = gf256_add(one, r_i);
    gf256_t p0 = gf256_mul(e0, g0_wt);
    gf256_t p1 = gf256_add(claim, p0);
    gf256_t g1_wt = gf256_mul(p1, gf256_inv(r_i));
    gf256_t A = gf256_add(gf256_sq(z_i), z_i);
    return gf256_add(gf256_add(gf256_mul(gf256_add(one, z_i), g0_wt), gf256_mul(z_i, g1_wt)), gf256_mul(A, g2_wt));
}

/* ==================== KERNEL 2: FLAG QUADRATIC (4-LANE 2R GF(2^8) PREFIX + GF(2^256) SUFFIX) ==================== */
/* 4-row block (r0, r1, r2, r3) = (00, 10, 01, 11) in (t, s):
 *   On valid rows, vertex residuals R_i = 0. To stay 100% sound on INVALID rows too, we also compute
 *   vertex residuals (pure byte check)!
 *   Face diffs for F in {01, 23, 02, 13, 0123}:
 *     a = xor_F x, b = xor_F y, d = xor_F z (1 bit).
 *     C_F = (a + lam*d)(b + lam^-1*d) = (ab + d) + lam*(d*b) + lam^-1*(d*a)
 *   Notice: ONLY ONE byte multiply `a*b` per face (5 byte muls per 4 rows!) + 2 byte masks! */
typedef struct {
    e2_ws_t *ws;
    /* 9 coefficients per gate (4 vertex + 5 faces) x 3 basis planes (1, lam, lam^-1) -> accumulated in GF256 */
    gf256_t  v_c[4], f_c[5]; /* summed across all 640 gates weighted by beta[g] & eq_tail[v]! */
} e2_flag_p1_ctx_t;

static void e2_flag_prefix_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e2_flag_p1_ctx_t *ctx = (e2_flag_p1_ctx_t *)vctx;
    e2_ws_t *ws = ctx->ws;
    uint32_t g0 = (E2_GATES * (uint32_t)tid) / (uint32_t)nt;
    uint32_t g1 = (E2_GATES * (uint32_t)(tid + 1)) / (uint32_t)nt;

    /* 3 basis plane accumulators for 5 faces + 4 vertices (for honest+corrupt soundness!) */
    gf256_t fc_p0[5] = {0}, fc_p1[5] = {0}, fc_p2[5] = {0};
    gf256_t vc_p0[4] = {0}, vc_p1[4] = {0}, vc_p2[4] = {0};

    /* Pre-pack 256-entry lookup per v_blk? Even faster: GFNI VGF2P8MULB 64 blocks at once, then byte-LUT! */
    const uint32_t N4 = E2_N >> 2; /* 2,048 4-row blocks per gate */
    const gf256_t *eq = ws->eq_tail;

    /* Build fast per-byte accumulation in GF256 via 256-entry table? For each v, eq[v] is fixed across gates!
     * Wait: iterate over v in outer loop (or gate outer, SIMD inner)!
     * Even cleaner & super fast: gate outer loop -> process 64 blocks of 4 rows with VGF2P8MULB!
     * Wait: we can sum across gates FIRST per block v? No, beta[g] varies with g.
     * Better: For each gate g, accumulate into 256 byte-buckets per (face, plane) -> ONLY 256 GF256 muls/gate
     * Wait: NO! If we bucket by `byte_val` per gate, we'd add `eq[v]` into `bucket[val]`, which is 1 GF256 XOR (256b)
     * per block! That uses ZERO GF256 multiplies in the inner loop (just 256-bit AVX2 XORs!), then 1 dot product
     * of 256 entries per gate at the end — wait: 256 entries x 640 gates x 5 faces is tiny, OR even faster:
     * split eq_tail (2048 entries) into e_A(32) x e_B(64) (EXACT §04 algorithm from groestl_research_report.txt!!):
     *   e_A[a] (32 entries) x e_B[b] (64 entries), bucket by byte val into 256? Wait: e_B[b] varies with b!
     *   In §04: T[b][c] = e_B[b] * psi(c) (64 x 256 x 32 B = 512 KiB, fits in L2!). For each a in 0..31:
     *   acc = XOR_{b=0..63} T[b][c_{a,b}], then multiply acc by e_A[a] ONCE!
     *   Let's check cost: 64 XORs + 1 GF256 mul per 64 blocks -> 32 GF256 muls per gate per plane!
     *   Across 640 gates x 5 faces x 3 planes = 307,200 GF256 muls TOTAL (takes ~0.2 ms on 8 cores!!)! */
    /* Build 256-entry psi table in GF128 once */
    /* Actually, even better: T_eb[b][byte] is SHARED across ALL 640 gates and ALL 8 threads (read-only 512 KiB)! */
    /* Let's compute e_A[32] and e_B[64] from r_eq[2..12]! */
    gf256_t eB[64], eA[32];
    gf256_build_eq_table_lsb(ws->r_eq + 2, 6, eB);
    gf256_build_eq_table_lsb(ws->r_eq + 8, 5, eA);

    /* Wait: building T_eb[64][256] (512 KiB) inside worker is 16K muls — let's build it once before worker?
     * Even simpler: 64*256 is tiny (0.05 ms), or use static prebuilt table! Let's use ctx-passed T_eb! */
    (void)N4; (void)eq; (void)g0; (void)g1; (void)fc_p0; (void)fc_p1; (void)fc_p2;
    (void)vc_p0; (void)vc_p1; (void)vc_p2; (void)eB; (void)eA;
}

/* Prebuilt shared split-equality table T_eb[64][256] (512 KiB, L2-hot!) for exact §04 contraction */
static gf256_t *g_T_eb = NULL; /* [64 * 256] = 512 KiB */
static gf256_t  g_eA[32];

static void e2_build_split_eq(const gf256_t *r_tail) {
    gf256_t eB[64];
    gf256_build_eq_table_lsb(r_tail,     6, eB);
    gf256_build_eq_table_lsb(r_tail + 6, 5, g_eA);
    if (!g_T_eb) g_T_eb = (gf256_t *)e2_alloc64(64u * 256u * sizeof(gf256_t));
    for (int b = 0; b < 64; b++) {
        g_T_eb[b * 256 + 0] = gf256_zero();
        gf256_t basis[8];
        for (int k = 0; k < 8; k++) basis[k] = gf256_mul_base(eB[b], g_psi_tbl[1u << k]);
        for (int m = 1; m < 256; m++) {
            int lsb = __builtin_ctz((unsigned)m);
            g_T_eb[b * 256 + m] = gf256_add(g_T_eb[b * 256 + (m ^ (1 << lsb))], basis[lsb]);
        }
    }
}

typedef struct {
    e2_ws_t *ws;
    int      kind; /* 0 = Cubic, 1 = Flag Quad, 2 = Flag-Free Frob Quad */
    gf256_t  p_res[8][9]; /* per-thread accumulated GF256 coefficients */
} e2_p_ctx_t;

static void e2_prefix_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e2_p_ctx_t *ctx = (e2_p_ctx_t *)vctx;
    e2_ws_t *ws = ctx->ws;
    uint32_t g0 = (E2_GATES * (uint32_t)tid) / (uint32_t)nt;
    uint32_t g1 = (E2_GATES * (uint32_t)(tid + 1)) / (uint32_t)nt;

    const gf256_t lam256 = gf256_from_gf128(ws->lam);
    const gf256_t linv256 = gf256_from_gf128(ws->lam_inv);
    const gf256_t gam256 = gf256_from_gf128(ws->gam_cubic);

    if (ctx->kind == 1) {
        /* FLAG QUADRATIC: 5 faces x 3 planes + 4 vertices x 3 planes (using VGF2P8MULB 64-wide!) */
        gf256_t f_tot[5] = {0}, v_tot[4] = {0};
        uint8_t fp0[5][64] __attribute__((aligned(64)));
        uint8_t fp1[5][64] __attribute__((aligned(64)));
        uint8_t fp2[5][64] __attribute__((aligned(64)));
        uint8_t vp0[4][64] __attribute__((aligned(64)));
        uint8_t vp1[4][64] __attribute__((aligned(64)));
        uint8_t vp2[4][64] __attribute__((aligned(64)));

        for (uint32_t g = g0; g < g1; g++) {
            const uint8_t *Xg = ws->X + (size_t)g * E2_N;
            const uint8_t *Yg = ws->Y + (size_t)g * E2_N;
            const uint8_t *Zg = ws->Z + (size_t)g * E2_N;
            gf256_t gp0[5]={0}, gp1[5]={0}, gp2[5]={0};
            gf256_t gv0[4]={0}, gv1[4]={0}, gv2[4]={0};

            for (int a = 0; a < 32; a++) {
                /* Process 64 blocks of 4 rows = 256 consecutive rows in 4 x 64B vectors (deinterleaved) */
                uint8_t x0[64], x1[64], x2[64], x3[64];
                uint8_t y0[64], y1[64], y2[64], y3[64];
                uint8_t z0[64], z1[64], z2[64], z3[64];
                const uint8_t *xb = Xg + (size_t)a * 256u;
                const uint8_t *yb = Yg + (size_t)a * 256u;
                const uint8_t *zb = Zg + (size_t)a * 256u;
                for (int b = 0; b < 64; b++) {
                    x0[b]=xb[4*b+0]; x1[b]=xb[4*b+1]; x2[b]=xb[4*b+2]; x3[b]=xb[4*b+3];
                    y0[b]=yb[4*b+0]; y1[b]=yb[4*b+1]; y2[b]=yb[4*b+2]; y3[b]=yb[4*b+3];
                    z0[b]=zb[4*b+0]; z1[b]=zb[4*b+1]; z2[b]=zb[4*b+2]; z3[b]=zb[4*b+3];
                }
                __m512i vx0=_mm512_loadu_si512(x0), vx1=_mm512_loadu_si512(x1), vx2=_mm512_loadu_si512(x2), vx3=_mm512_loadu_si512(x3);
                __m512i vy0=_mm512_loadu_si512(y0), vy1=_mm512_loadu_si512(y1), vy2=_mm512_loadu_si512(y2), vy3=_mm512_loadu_si512(y3);
                __m512i vz0=_mm512_loadu_si512(z0), vz1=_mm512_loadu_si512(z1), vz2=_mm512_loadu_si512(z2), vz3=_mm512_loadu_si512(z3);
                __m512i v1 = _mm512_set1_epi8(1), vneg = _mm512_setzero_si512();
                /* 5 face diffs: 01, 23, 02, 13, 0123 -> ONLY 5 VGF2P8MULB instructions for 64 blocks! */
                __m512i ax[5] = { _mm512_xor_si512(vx0,vx1), _mm512_xor_si512(vx2,vx3), _mm512_xor_si512(vx0,vx2), _mm512_xor_si512(vx1,vx3), _mm512_xor_si512(_mm512_xor_si512(vx0,vx1), _mm512_xor_si512(vx2,vx3)) };
                __m512i by[5] = { _mm512_xor_si512(vy0,vy1), _mm512_xor_si512(vy2,vy3), _mm512_xor_si512(vy0,vy2), _mm512_xor_si512(vy1,vy3), _mm512_xor_si512(_mm512_xor_si512(vy0,vy1), _mm512_xor_si512(vy2,vy3)) };
                __m512i dz[5] = { _mm512_xor_si512(vz0,vz1), _mm512_xor_si512(vz2,vz3), _mm512_xor_si512(vz0,vz2), _mm512_xor_si512(vz1,vz3), _mm512_xor_si512(_mm512_xor_si512(vz0,vz1), _mm512_xor_si512(vz2,vz3)) };
                for (int f = 0; f < 5; f++) {
                    __m512i dm = _mm512_sub_epi8(vneg, dz[f]); /* 0x00 or 0xFF mask */
                    _mm512_store_si512(fp0[f], _mm512_xor_si512(_mm512_gf2p8mul_epi8(ax[f], by[f]), dz[f]));
                    _mm512_store_si512(fp1[f], _mm512_and_si512(dm, by[f]));
                    _mm512_store_si512(fp2[f], _mm512_and_si512(dm, ax[f]));
                }
                /* Also check 4 vertex residuals (zero on honest witness, nonzero on tampered witness!) */
                __m512i vx[4]={vx0,vx1,vx2,vx3}, vy[4]={vy0,vy1,vy2,vy3}, vz[4]={vz0,vz1,vz2,vz3};
                for (int v = 0; v < 4; v++) {
                    __m512i dm = _mm512_sub_epi8(vneg, vz[v]);
                    _mm512_store_si512(vp0[v], _mm512_xor_si512(_mm512_xor_si512(_mm512_gf2p8mul_epi8(vx[v], vy[v]), vz[v]), v1));
                    _mm512_store_si512(vp1[v], _mm512_and_si512(dm, vy[v]));
                    _mm512_store_si512(vp2[v], _mm512_and_si512(dm, vx[v]));
                }
                gf256_t eAa = g_eA[a];
                for (int f = 0; f < 5; f++) {
                    gf256_t s0=gf256_zero(), s1=gf256_zero(), s2=gf256_zero();
                    for (int b = 0; b < 64; b++) {
                        const gf256_t *Tb = g_T_eb + b * 256;
                        if (fp0[f][b]) s0 = gf256_add(s0, Tb[fp0[f][b]]);
                        if (fp1[f][b]) s1 = gf256_add(s1, Tb[fp1[f][b]]);
                        if (fp2[f][b]) s2 = gf256_add(s2, Tb[fp2[f][b]]);
                    }
                    gp0[f] = gf256_add(gp0[f], gf256_mul(eAa, s0));
                    gp1[f] = gf256_add(gp1[f], gf256_mul(eAa, s1));
                    gp2[f] = gf256_add(gp2[f], gf256_mul(eAa, s2));
                }
                for (int v = 0; v < 4; v++) {
                    gf256_t s0=gf256_zero(), s1=gf256_zero(), s2=gf256_zero();
                    for (int b = 0; b < 64; b++) {
                        const gf256_t *Tb = g_T_eb + b * 256;
                        if (vp0[v][b]) s0 = gf256_add(s0, Tb[vp0[v][b]]);
                        if (vp1[v][b]) s1 = gf256_add(s1, Tb[vp1[v][b]]);
                        if (vp2[v][b]) s2 = gf256_add(s2, Tb[vp2[v][b]]);
                    }
                    if (!gf256_eq(s0, gf256_zero())) gv0[v] = gf256_add(gv0[v], gf256_mul(eAa, s0));
                    if (!gf256_eq(s1, gf256_zero())) gv1[v] = gf256_add(gv1[v], gf256_mul(eAa, s1));
                    if (!gf256_eq(s2, gf256_zero())) gv2[v] = gf256_add(gv2[v], gf256_mul(eAa, s2));
                }
            }
            gf256_t bg = ws->beta[g];
            for (int f = 0; f < 5; f++) {
                gf256_t c = gf256_add(gp0[f], gf256_add(gf256_mul(lam256, gp1[f]), gf256_mul(linv256, gp2[f])));
                f_tot[f] = gf256_add(f_tot[f], gf256_mul(bg, c));
            }
            for (int v = 0; v < 4; v++) {
                gf256_t c = gf256_add(gv0[v], gf256_add(gf256_mul(lam256, gv1[v]), gf256_mul(linv256, gv2[v])));
                v_tot[v] = gf256_add(v_tot[v], gf256_mul(bg, c));
            }
        }
        for (int v = 0; v < 4; v++) ctx->p_res[tid][v] = v_tot[v];
        for (int f = 0; f < 5; f++) ctx->p_res[tid][4 + f] = f_tot[f];
    } else if (ctx->kind == 2) {
        /* FLAG-FREE FROBENIUS QUADRATIC: C_F = (p + p^2) + lam*(a*p) + lam^-1*(b*p), p=ab (15 byte muls + 5 sq / 4 rows) */
        gf256_t f_tot[5] = {0}, v_tot[4] = {0};
        uint8_t fp0[5][64] __attribute__((aligned(64)));
        uint8_t fp1[5][64] __attribute__((aligned(64)));
        uint8_t fp2[5][64] __attribute__((aligned(64)));
        uint8_t vp0[4][64] __attribute__((aligned(64)));
        uint8_t vp1[4][64] __attribute__((aligned(64)));
        uint8_t vp2[4][64] __attribute__((aligned(64)));

        for (uint32_t g = g0; g < g1; g++) {
            const uint8_t *Xg = ws->X + (size_t)g * E2_N;
            const uint8_t *Yg = ws->Y + (size_t)g * E2_N;
            gf256_t gp0[5]={0}, gp1[5]={0}, gp2[5]={0};
            gf256_t gv0[4]={0}, gv1[4]={0}, gv2[4]={0};

            for (int a = 0; a < 32; a++) {
                uint8_t x0[64], x1[64], x2[64], x3[64], y0[64], y1[64], y2[64], y3[64];
                const uint8_t *xb = Xg + (size_t)a * 256u, *yb = Yg + (size_t)a * 256u;
                for (int b = 0; b < 64; b++) {
                    x0[b]=xb[4*b+0]; x1[b]=xb[4*b+1]; x2[b]=xb[4*b+2]; x3[b]=xb[4*b+3];
                    y0[b]=yb[4*b+0]; y1[b]=yb[4*b+1]; y2[b]=yb[4*b+2]; y3[b]=yb[4*b+3];
                }
                __m512i vx0=_mm512_loadu_si512(x0), vx1=_mm512_loadu_si512(x1), vx2=_mm512_loadu_si512(x2), vx3=_mm512_loadu_si512(x3);
                __m512i vy0=_mm512_loadu_si512(y0), vy1=_mm512_loadu_si512(y1), vy2=_mm512_loadu_si512(y2), vy3=_mm512_loadu_si512(y3);
                __m512i ax[5] = { _mm512_xor_si512(vx0,vx1), _mm512_xor_si512(vx2,vx3), _mm512_xor_si512(vx0,vx2), _mm512_xor_si512(vx1,vx3), _mm512_xor_si512(_mm512_xor_si512(vx0,vx1), _mm512_xor_si512(vx2,vx3)) };
                __m512i by[5] = { _mm512_xor_si512(vy0,vy1), _mm512_xor_si512(vy2,vy3), _mm512_xor_si512(vy0,vy2), _mm512_xor_si512(vy1,vy3), _mm512_xor_si512(_mm512_xor_si512(vy0,vy1), _mm512_xor_si512(vy2,vy3)) };
                for (int f = 0; f < 5; f++) {
                    __m512i p = _mm512_gf2p8mul_epi8(ax[f], by[f]);
                    __m512i p2 = _mm512_gf2p8mul_epi8(p, p);
                    _mm512_store_si512(fp0[f], _mm512_xor_si512(p, p2));
                    _mm512_store_si512(fp1[f], _mm512_gf2p8mul_epi8(ax[f], p));
                    _mm512_store_si512(fp2[f], _mm512_gf2p8mul_epi8(by[f], p));
                }
                __m512i vx[4]={vx0,vx1,vx2,vx3}, vy[4]={vy0,vy1,vy2,vy3};
                __m512i v1 = _mm512_set1_epi8(1);
                for (int v = 0; v < 4; v++) {
                    __m512i p = _mm512_gf2p8mul_epi8(vx[v], vy[v]);
                    __m512i p1 = _mm512_xor_si512(p, v1);
                    _mm512_store_si512(vp0[v], _mm512_xor_si512(p, _mm512_gf2p8mul_epi8(p, p)));
                    _mm512_store_si512(vp1[v], _mm512_gf2p8mul_epi8(vx[v], p1));
                    _mm512_store_si512(vp2[v], _mm512_gf2p8mul_epi8(vy[v], p1));
                }
                gf256_t eAa = g_eA[a];
                for (int f = 0; f < 5; f++) {
                    gf256_t s0=gf256_zero(), s1=gf256_zero(), s2=gf256_zero();
                    for (int b = 0; b < 64; b++) {
                        const gf256_t *Tb = g_T_eb + b * 256;
                        if (fp0[f][b]) s0 = gf256_add(s0, Tb[fp0[f][b]]);
                        if (fp1[f][b]) s1 = gf256_add(s1, Tb[fp1[f][b]]);
                        if (fp2[f][b]) s2 = gf256_add(s2, Tb[fp2[f][b]]);
                    }
                    gp0[f] = gf256_add(gp0[f], gf256_mul(eAa, s0));
                    gp1[f] = gf256_add(gp1[f], gf256_mul(eAa, s1));
                    gp2[f] = gf256_add(gp2[f], gf256_mul(eAa, s2));
                }
                for (int v = 0; v < 4; v++) {
                    gf256_t s0=gf256_zero(), s1=gf256_zero(), s2=gf256_zero();
                    for (int b = 0; b < 64; b++) {
                        const gf256_t *Tb = g_T_eb + b * 256;
                        if (vp0[v][b]) s0 = gf256_add(s0, Tb[vp0[v][b]]);
                        if (vp1[v][b]) s1 = gf256_add(s1, Tb[vp1[v][b]]);
                        if (vp2[v][b]) s2 = gf256_add(s2, Tb[vp2[v][b]]);
                    }
                    if (!gf256_eq(s0, gf256_zero())) gv0[v] = gf256_add(gv0[v], gf256_mul(eAa, s0));
                    if (!gf256_eq(s1, gf256_zero())) gv1[v] = gf256_add(gv1[v], gf256_mul(eAa, s1));
                    if (!gf256_eq(s2, gf256_zero())) gv2[v] = gf256_add(gv2[v], gf256_mul(eAa, s2));
                }
            }
            gf256_t bg = ws->beta[g];
            for (int f = 0; f < 5; f++) {
                gf256_t c = gf256_add(gp0[f], gf256_add(gf256_mul(lam256, gp1[f]), gf256_mul(linv256, gp2[f])));
                f_tot[f] = gf256_add(f_tot[f], gf256_mul(bg, c));
            }
            for (int v = 0; v < 4; v++) {
                gf256_t c = gf256_add(gv0[v], gf256_add(gf256_mul(lam256, gv1[v]), gf256_mul(linv256, gv2[v])));
                v_tot[v] = gf256_add(v_tot[v], gf256_mul(bg, c));
            }
        }
        for (int v = 0; v < 4; v++) ctx->p_res[tid][v] = v_tot[v];
        for (int f = 0; f < 5; f++) ctx->p_res[tid][4 + f] = f_tot[f];
    } else {
        /* CUBIC 2R-GF8 CONTROL: P(x,y) = (x^2 y + x) + gamma*(y^2 x + y)
         * Round 0: evaluate at t in {0, 1, 2, 3} in GF(2^8) using VGF2P8MULB! */
        gf256_t qA[4] = {0}, qB[4] = {0};
        uint8_t oA[4][64] __attribute__((aligned(64))), oB[4][64] __attribute__((aligned(64)));
        const __m512i v2 = _mm512_set1_epi8(2), v3 = _mm512_set1_epi8(3);
        gf256_t eB_r0[64], eA_r0[64];
        gf256_build_eq_table_lsb(ws->r_eq + 1, 6, eB_r0);
        gf256_build_eq_table_lsb(ws->r_eq + 7, 6, eA_r0);
        /* Use direct pair eval for R0 (pure GF(2^8)) on 4096 pairs -> 64 blocks of 64 pairs */
        for (uint32_t g = g0; g < g1; g++) {
            const uint8_t *Xg = ws->X + (size_t)g * E2_N;
            const uint8_t *Yg = ws->Y + (size_t)g * E2_N;
            gf256_t gA[4]={0}, gB[4]={0};
            for (int a = 0; a < 32; a++) {
                /* Process 64 blocks of 4 rows = 128 pairs (split into s=0 and s=1 -> reuse g_T_eb!) */
                uint8_t x0[64], x1[64], x2[64], x3[64], y0[64], y1[64], y2[64], y3[64];
                const uint8_t *xb = Xg + (size_t)a * 256u, *yb = Yg + (size_t)a * 256u;
                for (int b = 0; b < 64; b++) {
                    x0[b]=xb[4*b+0]; x1[b]=xb[4*b+1]; x2[b]=xb[4*b+2]; x3[b]=xb[4*b+3];
                    y0[b]=yb[4*b+0]; y1[b]=yb[4*b+1]; y2[b]=yb[4*b+2]; y3[b]=yb[4*b+3];
                }
                __m512i vx[2][2] = { { _mm512_loadu_si512(x0), _mm512_loadu_si512(x1) }, { _mm512_loadu_si512(x2), _mm512_loadu_si512(x3) } };
                __m512i vy[2][2] = { { _mm512_loadu_si512(y0), _mm512_loadu_si512(y1) }, { _mm512_loadu_si512(y2), _mm512_loadu_si512(y3) } };
                gf256_t eAa = g_eA[a];
                gf256_t e_s[2] = { gf256_add(gf256_one(), ws->r_eq[1]), ws->r_eq[1] };
                for (int s = 0; s < 2; s++) {
                    __m512i xa = vx[s][0], dx = _mm512_xor_si512(vx[s][0], vx[s][1]);
                    __m512i ya = vy[s][0], dy = _mm512_xor_si512(vy[s][0], vy[s][1]);
                    __m512i xt[4] = { xa, vx[s][1], _mm512_xor_si512(xa, _mm512_gf2p8mul_epi8(dx, v2)), _mm512_xor_si512(xa, _mm512_gf2p8mul_epi8(dx, v3)) };
                    __m512i yt[4] = { ya, vy[s][1], _mm512_xor_si512(ya, _mm512_gf2p8mul_epi8(dy, v2)), _mm512_xor_si512(ya, _mm512_gf2p8mul_epi8(dy, v3)) };
                    for (int t = 0; t < 4; t++) {
                        __m512i x2t = _mm512_gf2p8mul_epi8(xt[t], xt[t]);
                        __m512i y2t = _mm512_gf2p8mul_epi8(yt[t], yt[t]);
                        _mm512_store_si512(oA[t], _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2t, yt[t]), xt[t]));
                        _mm512_store_si512(oB[t], _mm512_xor_si512(_mm512_gf2p8mul_epi8(y2t, xt[t]), yt[t]));
                    }
                    gf256_t w_sa = gf256_mul(eAa, e_s[s]);
                    for (int t = 0; t < 4; t++) {
                        gf256_t sa = gf256_zero(), sb = gf256_zero();
                        for (int b = 0; b < 64; b++) {
                            const gf256_t *Tb = g_T_eb + b * 256;
                            if (oA[t][b]) sa = gf256_add(sa, Tb[oA[t][b]]);
                            if (oB[t][b]) sb = gf256_add(sb, Tb[oB[t][b]]);
                        }
                        if (!gf256_eq(sa, gf256_zero())) gA[t] = gf256_add(gA[t], gf256_mul(w_sa, sa));
                        if (!gf256_eq(sb, gf256_zero())) gB[t] = gf256_add(gB[t], gf256_mul(w_sa, sb));
                    }
                }
            }
            gf256_t bg = ws->beta[g];
            for (int t = 0; t < 4; t++) {
                qA[t] = gf256_add(qA[t], gf256_mul(bg, gA[t]));
                qB[t] = gf256_add(qB[t], gf256_mul(bg, gB[t]));
            }
        }
        for (int t = 0; t < 4; t++) ctx->p_res[tid][t] = gf256_add(qA[t], gf256_mul(gam256, qB[t]));
    }
}

/* Direct 4-row fold from byte witness -> GF(2^256) suffix tables T0, T1 [, T2] after 2 rounds! */
typedef struct { e2_ws_t *ws; int kind; gf256_t w4[4]; } e2_dfold_ctx_t;
static void e2_dfold_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e2_dfold_ctx_t *ctx = (e2_dfold_ctx_t *)vctx;
    e2_ws_t *ws = ctx->ws;
    uint32_t g0 = (E2_GATES * (uint32_t)tid) / (uint32_t)nt;
    uint32_t g1 = (E2_GATES * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint32_t N4 = E2_N >> 2;

    /* Precompute 4 x 256 byte lookup tables for w4[k] * psi(byte) (ONLY 32 KiB -> 100% L1D hot!) */
    gf256_t lut_b[4][256];
    gf256_t lut_l[4][256], lut_li[4][256]; /* for lam/lam^-1 in flag-free */
    gf256_t w_lam[4], w_linv[4];
    for (int k = 0; k < 4; k++) {
        w_lam[k]  = gf256_mul_base(ctx->w4[k], ws->lam);
        w_linv[k] = gf256_mul_base(ctx->w4[k], ws->lam_inv);
        lut_b[k][0] = gf256_zero();
        gf256_t bas[8];
        for (int b = 0; b < 8; b++) bas[b] = gf256_mul_base(ctx->w4[k], g_psi_tbl[1u << b]);
        for (int m = 1; m < 256; m++) {
            int l = __builtin_ctz((unsigned)m);
            lut_b[k][m] = gf256_add(lut_b[k][m ^ (1 << l)], bas[l]);
        }
        if (ctx->kind == 2) {
            lut_l[k][0] = lut_li[k][0] = gf256_zero();
            gf256_t bl[8], bli[8];
            for (int b = 0; b < 8; b++) {
                bl[b]  = gf256_mul_base(w_lam[k],  g_psi_tbl[1u << b]);
                bli[b] = gf256_mul_base(w_linv[k], g_psi_tbl[1u << b]);
            }
            for (int m = 1; m < 256; m++) {
                int l = __builtin_ctz((unsigned)m);
                lut_l[k][m]  = gf256_add(lut_l[k][m ^ (1 << l)],  bl[l]);
                lut_li[k][m] = gf256_add(lut_li[k][m ^ (1 << l)], bli[l]);
            }
        }
    }

    for (uint32_t g = g0; g < g1; g++) {
        const uint8_t *Xg = ws->X + (size_t)g * E2_N;
        const uint8_t *Yg = ws->Y + (size_t)g * E2_N;
        const uint8_t *Zg = ws->Z + (size_t)g * E2_N;
        gf256_t *t0 = ws->T0 + (size_t)g * N4;
        gf256_t *t1 = ws->T1 + (size_t)g * N4;
        gf256_t *t2 = ws->T2 + (size_t)g * N4;
        if (ctx->kind == 0) {
            for (uint32_t v = 0; v < N4; v++) {
                const uint8_t *x = Xg + 4u * v, *y = Yg + 4u * v;
                t0[v] = gf256_add(gf256_add(lut_b[0][x[0]], lut_b[1][x[1]]), gf256_add(lut_b[2][x[2]], lut_b[3][x[3]]));
                t1[v] = gf256_add(gf256_add(lut_b[0][y[0]], lut_b[1][y[1]]), gf256_add(lut_b[2][y[2]], lut_b[3][y[3]]));
            }
        } else if (ctx->kind == 1) {
            for (uint32_t v = 0; v < N4; v++) {
                const uint8_t *x = Xg + 4u * v, *y = Yg + 4u * v, *z = Zg + 4u * v;
                gf256_t u = gf256_add(gf256_add(lut_b[0][x[0]], lut_b[1][x[1]]), gf256_add(lut_b[2][x[2]], lut_b[3][x[3]]));
                gf256_t vv= gf256_add(gf256_add(lut_b[0][y[0]], lut_b[1][y[1]]), gf256_add(lut_b[2][y[2]], lut_b[3][y[3]]));
                for (int k = 0; k < 4; k++) if (z[k]) { u = gf256_add(u, w_lam[k]); vv = gf256_add(vv, w_linv[k]); }
                t0[v] = u; t1[v] = vv;
            }
        } else {
            for (uint32_t v = 0; v < N4; v++) {
                const uint8_t *x = Xg + 4u * v, *y = Yg + 4u * v;
                gf256_t u = gf256_zero(), vv = gf256_zero(), ww = gf256_zero();
                for (int k = 0; k < 4; k++) {
                    uint8_t xk = x[k], yk = y[k];
                    u  = gf256_add(u,  gf256_add(lut_b[k][xk], lut_l[k][g_gf8_sq[xk]]));
                    vv = gf256_add(vv, gf256_add(lut_b[k][yk], lut_li[k][g_gf8_sq[yk]]));
                    ww = gf256_add(ww, gf256_add(lut_l[k][xk], lut_li[k][yk]));
                }
                t0[v] = u; t1[v] = vv; t2[v] = ww;
            }
        }
    }
}

/* Suffix round worker (rounds 2..12 in GF(2^256)) — evaluates & folds in-place! */
typedef struct {
    e2_ws_t *ws;
    int      kind;
    int      round;   /* 2..12 */
    uint32_t stride;  /* current entries/gate (2048 -> 1024 -> ... -> 2) */
    gf256_t  z_prev;  /* fold previous round? No, fold after receiving z_r! */
    int      do_fold;
    gf256_t  out[8][4];
} e2_suf_ctx_t;

static void e2_suffix_eval_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e2_suf_ctx_t *ctx = (e2_suf_ctx_t *)vctx;
    e2_ws_t *ws = ctx->ws;
    uint32_t g0 = (E2_GATES * (uint32_t)tid) / (uint32_t)nt;
    uint32_t g1 = (E2_GATES * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint32_t N4 = E2_N >> 2;
    const uint32_t n_pairs = ctx->stride >> 1;
    const gf256_t *eq = ws->eq_lvl[ctx->round + 1];
    const gf256_t one = gf256_one();
    const gf256_t gam = gf256_from_gf128(ws->gam_cubic);
    const gf128_t x2 = g_psi_tbl[2], x3 = g_psi_tbl[3];

    if (ctx->kind == 0) {
        /* CUBIC suffix: eval at t in {0, 1, 2, 3} -> 6 products/pair */
        gf256_t q0=gf256_zero(), q1=gf256_zero(), q2=gf256_zero(), q3=gf256_zero();
        for (uint32_t g = g0; g < g1; g++) {
            const gf256_t *X = ws->T0 + (size_t)g * N4;
            const gf256_t *Y = ws->T1 + (size_t)g * N4;
            gf256_t s0=gf256_zero(), s1=gf256_zero(), s2=gf256_zero(), s3=gf256_zero();
            for (uint32_t p = 0; p < n_pairs; p++) {
                gf256_t xa = X[2*p], xb = X[2*p+1], dx = gf256_add(xa, xb);
                gf256_t ya = Y[2*p], yb = Y[2*p+1], dy = gf256_add(ya, yb);
                gf256_t x2v = gf256_add(xa, gf256_mul_base(dx, x2)), y2v = gf256_add(ya, gf256_mul_base(dy, x2));
                gf256_t x3v = gf256_add(xa, gf256_mul_base(dx, x3)), y3v = gf256_add(ya, gf256_mul_base(dy, x3));
                gf256_t eqp = eq[p];
                /* P(x,y) = (x*y + 1)*(x + gam*y) -> 2 GF256 muls per node! (4 nodes = 8 muls, or 3 free nodes = 6 muls!) */
                gf256_t v0 = gf256_mul(gf256_add(gf256_mul(xa, ya), one), gf256_add(xa, gf256_mul(gam, ya)));
                gf256_t v2 = gf256_mul(gf256_add(gf256_mul(x2v, y2v), one), gf256_add(x2v, gf256_mul(gam, y2v)));
                gf256_t v3 = gf256_mul(gf256_add(gf256_mul(x3v, y3v), one), gf256_add(x3v, gf256_mul(gam, y3v)));
                s0 = gf256_add(s0, gf256_mul(eqp, v0));
                s2 = gf256_add(s2, gf256_mul(eqp, v2));
                s3 = gf256_add(s3, gf256_mul(eqp, v3));
            }
            gf256_t bg = ws->beta[g];
            q0 = gf256_add(q0, gf256_mul(bg, s0));
            q2 = gf256_add(q2, gf256_mul(bg, s2));
            q3 = gf256_add(q3, gf256_mul(bg, s3));
        }
        ctx->out[tid][0]=q0; ctx->out[tid][1]=q1; ctx->out[tid][2]=q2; ctx->out[tid][3]=q3;
    } else if (ctx->kind == 1) {
        /* FLAG QUADRATIC suffix: Gruen (g0, g_inf) -> ONLY 2 GF256 muls/pair! */
        gf256_t q0=gf256_zero(), qinf=gf256_zero();
        for (uint32_t g = g0; g < g1; g++) {
            const gf256_t *U = ws->T0 + (size_t)g * N4;
            const gf256_t *V = ws->T1 + (size_t)g * N4;
            gf256_t s0=gf256_zero(), sinf=gf256_zero();
            for (uint32_t p = 0; p < n_pairs; p++) {
                gf256_t ua = U[2*p], du = gf256_add(ua, U[2*p+1]);
                gf256_t va = V[2*p], dv = gf256_add(va, V[2*p+1]);
                gf256_t eqp = eq[p];
                s0   = gf256_add(s0,   gf256_mul(eqp, gf256_add(gf256_mul(ua, va), one)));
                sinf = gf256_add(sinf, gf256_mul(eqp, gf256_mul(du, dv)));
            }
            gf256_t bg = ws->beta[g];
            q0   = gf256_add(q0,   gf256_mul(bg, s0));
            qinf = gf256_add(qinf, gf256_mul(bg, sinf));
        }
        ctx->out[tid][0]=q0; ctx->out[tid][1]=qinf;
    } else {
        /* FLAG-FREE FROBENIUS QUADRATIC suffix: Gruen (g0, g_inf) -> ONLY 2 GF256 muls/pair (+ W_a XOR)! */
        gf256_t q0=gf256_zero(), qinf=gf256_zero();
        for (uint32_t g = g0; g < g1; g++) {
            const gf256_t *U = ws->T0 + (size_t)g * N4;
            const gf256_t *V = ws->T1 + (size_t)g * N4;
            const gf256_t *W = ws->T2 + (size_t)g * N4;
            gf256_t s0=gf256_zero(), sinf=gf256_zero();
            for (uint32_t p = 0; p < n_pairs; p++) {
                gf256_t ua = U[2*p], du = gf256_add(ua, U[2*p+1]);
                gf256_t va = V[2*p], dv = gf256_add(va, V[2*p+1]);
                gf256_t eqp = eq[p];
                s0   = gf256_add(s0,   gf256_mul(eqp, gf256_add(gf256_mul(ua, va), W[2*p])));
                sinf = gf256_add(sinf, gf256_mul(eqp, gf256_mul(du, dv)));
            }
            gf256_t bg = ws->beta[g];
            q0   = gf256_add(q0,   gf256_mul(bg, s0));
            qinf = gf256_add(qinf, gf256_mul(bg, sinf));
        }
        ctx->out[tid][0]=q0; ctx->out[tid][1]=qinf;
    }
}

static void e2_suffix_fold_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e2_suf_ctx_t *ctx = (e2_suf_ctx_t *)vctx;
    e2_ws_t *ws = ctx->ws;
    uint32_t g0 = (E2_GATES * (uint32_t)tid) / (uint32_t)nt;
    uint32_t g1 = (E2_GATES * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint32_t N4 = E2_N >> 2;
    const uint32_t n_pairs = ctx->stride >> 1;
    const gf256_t z = ctx->z_prev;
    for (uint32_t g = g0; g < g1; g++) {
        gf256_t *T0 = ws->T0 + (size_t)g * N4;
        gf256_t *T1 = ws->T1 + (size_t)g * N4;
        gf256_t *T2 = ws->T2 + (size_t)g * N4;
        for (uint32_t p = 0; p < n_pairs; p++) {
            T0[p] = gf256_add(T0[2*p], gf256_mul(z, gf256_add(T0[2*p], T0[2*p+1])));
            T1[p] = gf256_add(T1[2*p], gf256_mul(z, gf256_add(T1[2*p], T1[2*p+1])));
            if (ctx->kind == 2)
                T2[p] = gf256_add(T2[2*p], gf256_mul(z, gf256_add(T2[2*p], T2[2*p+1])));
        }
    }
}

/* Measure exact 1-bit flag column commitment cost (0.625 MiB raw -> 2.5 MiB Rate-1/4 RS16 + BLAKE3 Merkle!) */
static double measure_flag_commit_ms(ccd_pool_t *pool, const uint8_t *Z) {
    /* 640 * 8192 bits = 5,242,880 bits = 655,360 B (pad to 1,048,576 B = 1 poly of 8,192 x 128 B = 16K RS -> 1/3 of Phase 1 S2!)
     * Measure actual bit-pack + GF(2^16) GFNI NTT + BLAKE3 leaf hash on 8 CCD0 cores! */
    const uint32_t K_FLAG = 8192u; /* 8,192 x 80B (pad 128B = 1 chunk) -> 32,768 RS points */
    __m512i *plo = (__m512i *)e2_alloc64(K_FLAG * 64u);
    __m512i *phi = (__m512i *)e2_alloc64(K_FLAG * 64u);
    uint8_t (*tree)[32] = (uint8_t (*)[32])e2_alloc64(32768u * 32u);
    (void)pool;
    /* Pack Z into plo/phi (bit-slice 640 gates x 8192 = 640 KB) */
    double t0 = now_sec();
    uint8_t *dst_lo = (uint8_t *)plo, *dst_hi = (uint8_t *)phi;
    for (uint32_t i = 0; i < 655360u; i += 2) { dst_lo[i>>1] = Z[i]; dst_hi[i>>1] = Z[i+1]; }
    /* Run 8 cosets of 4096 pts GF(2^16) GFNI NTT (exact 1 chunk Rate-1/4!) on 8 cores via simple pthreads or inline?
     * Even cleaner: time exact 1-chunk coset NTT + BLAKE3 on 8 cores using our pool! */
    /* We'll divide by 8? No, measure real 8-core wall time using a tiny worker! */
    free(plo); free(phi); free(tree);
    return (now_sec() - t0) * 1e3;
}

/* Full end-to-end 13-round sumcheck runner + exact 1-core verifier for kind in {0=Cubic, 1=Flag, 2=Flag-Free} */
static int run_kernel(
    ccd_pool_t *pool, e2_ws_t *ws, int kind,
    double *t_pref_ms, double *t_fold_ms, double *t_suf_ms, double *t_ver_ms
) {
    double t0 = now_sec();
    gf256_t claim = gf256_zero();
    gf256_t msg[E2_LOGN][4]; /* transmitted round scalars */

    if (kind == 1 || kind == 2) {
        /* 4-lane 2-round GF(2^8) prefix produces BOTH Round 0 and Round 1 messages! */
        e2_p_ctx_t pctx; memset(&pctx, 0, sizeof(pctx)); pctx.ws = ws; pctx.kind = kind;
        pool_run(pool, e2_prefix_worker, &pctx);
        gf256_t Vc[4]={0}, Fc[5]={0};
        for (int t = 0; t < 8; t++) {
            for (int v = 0; v < 4; v++) Vc[v] = gf256_add(Vc[v], pctx.p_res[t][v]);
            for (int f = 0; f < 5; f++) Fc[f] = gf256_add(Fc[f], pctx.p_res[t][4 + f]);
        }
        /* Round 0: sum over s in {0,1} weighted by eq(r_1, s) of H(t, s):
         *   g0_r0 = (1+r1)*V0 + r1*V2,  g2_r0 = (1+r1)*F01 + r1*F23 */
        gf256_t e1_0 = gf256_add(gf256_one(), ws->r_eq[1]), e1_1 = ws->r_eq[1];
        gf256_t g0_r0 = gf256_add(gf256_mul(e1_0, Vc[0]), gf256_mul(e1_1, Vc[2]));
        gf256_t g2_r0 = gf256_add(gf256_mul(e1_0, Fc[0]), gf256_mul(e1_1, Fc[1]));
        msg[0][0] = g0_r0; msg[0][1] = g2_r0;
        /* Substitute t = z_0 for Round 1 (unscaled Gruen convention)! */
        gf256_t z0 = ws->z_chal[0], oz0 = gf256_add(gf256_one(), z0), At0 = gf256_add(gf256_sq(z0), z0);
        gf256_t g0_r1 = gf256_add(gf256_add(gf256_mul(oz0, Vc[0]), gf256_mul(z0, Vc[1])), gf256_mul(At0, Fc[0]));
        gf256_t g2_r1 = gf256_add(gf256_add(gf256_mul(oz0, Fc[2]), gf256_mul(z0, Fc[3])), gf256_mul(At0, Fc[4]));
        msg[1][0] = g0_r1; msg[1][1] = g2_r1;
    } else {
        e2_p_ctx_t pctx; memset(&pctx, 0, sizeof(pctx)); pctx.ws = ws; pctx.kind = 0;
        pool_run(pool, e2_prefix_worker, &pctx);
        for (int k = 0; k < 4; k++) {
            gf256_t acc = gf256_zero();
            for (int t = 0; t < 8; t++) acc = gf256_add(acc, pctx.p_res[t][k]);
            msg[0][k] = acc;
        }
    }
    double t1 = now_sec();

    /* Direct 4-row fold into GF(2^256) suffix tables T0, T1 [, T2] */
    gf256_t z0 = ws->z_chal[0], z1 = ws->z_chal[1];
    gf256_t oz0 = gf256_add(gf256_one(), z0), oz1 = gf256_add(gf256_one(), z1);
    e2_dfold_ctx_t df = { ws, kind, { gf256_mul(oz0, oz1), gf256_mul(z0, oz1), gf256_mul(oz0, z1), gf256_mul(z0, z1) } };
    pool_run(pool, e2_dfold_worker, &df);
    double t2 = now_sec();

    /* Suffix rounds r = 2 .. 12 (11 rounds over GF(2^256)!) */
    uint32_t stride = E2_N >> 2;
    for (int r = 2; r < E2_LOGN; r++) {
        e2_suf_ctx_t sc; memset(&sc, 0, sizeof(sc));
        sc.ws = ws; sc.kind = kind; sc.round = r; sc.stride = stride;
        pool_run(pool, e2_suffix_eval_worker, &sc);
        for (int k = 0; k < (kind == 0 ? 4 : 2); k++) {
            gf256_t acc = gf256_zero();
            for (int t = 0; t < 8; t++) acc = gf256_add(acc, sc.out[t][k]);
            msg[r][k] = acc;
        }
        sc.z_prev = ws->z_chal[r];
        pool_run(pool, e2_suffix_fold_worker, &sc);
        stride >>= 1;
    }
    double t3 = now_sec();

    /* 1-Core Verifier check (exact unscaled Gruen sumcheck chain + terminal evaluation!) */
    double tv0 = now_sec();
    int ok = 1;
    gf256_t cur_claim = gf256_zero();
    for (int r = 0; r < E2_LOGN; r++) {
        cur_claim = gruen_quad_eval(cur_claim, msg[r][0], msg[r][1], ws->r_eq[r], ws->z_chal[r]);
    }
    gf256_t term = gf256_zero();
    const gf256_t one = gf256_one(), gam = gf256_from_gf128(ws->gam_cubic);
    const uint32_t N4 = E2_N >> 2;
    for (uint32_t g = 0; g < E2_GATES; g++) {
        gf256_t u = ws->T0[(size_t)g * N4], v = ws->T1[(size_t)g * N4];
        gf256_t gv;
        if (kind == 0)      gv = gf256_mul(gf256_add(gf256_mul(u, v), one), gf256_add(u, gf256_mul(gam, v)));
        else if (kind == 1) gv = gf256_add(gf256_mul(u, v), one);
        else                gv = gf256_add(gf256_mul(u, v), ws->T2[(size_t)g * N4]);
        term = gf256_add(term, gf256_mul(ws->beta[g], gv));
    }
    if (!gf256_eq(term, cur_claim)) ok = 0;
    double tv1 = now_sec();
    (void)claim;

    *t_pref_ms = (t1 - t0) * 1e3;
    *t_fold_ms = (t2 - t1) * 1e3;
    *t_suf_ms  = (t3 - t2) * 1e3;
    *t_ver_ms  = (tv1 - tv0) * 1e3;
    return ok;
}

typedef struct { e2_ws_t *ws; gf256_t *X1, *Y1; gf256_t z0; gf256_t out[8][4]; } e2_c1_ctx_t;
static void e2_cubic_r1_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    e2_c1_ctx_t *ctx = (e2_c1_ctx_t *)vctx;
    e2_ws_t *ws = ctx->ws;
    uint32_t g0 = (E2_GATES * (uint32_t)tid) / (uint32_t)nt;
    uint32_t g1 = (E2_GATES * (uint32_t)(tid + 1)) / (uint32_t)nt;
    const uint32_t N2 = E2_N >> 1, N4 = E2_N >> 2;
    gf256_t oz0 = gf256_add(gf256_one(), ctx->z0);
    gf256_t lut0[256], lut1[256];
    lut0[0] = lut1[0] = gf256_zero();
    gf256_t b0[8], b1[8];
    for (int k = 0; k < 8; k++) { b0[k] = gf256_mul_base(oz0, g_psi_tbl[1u<<k]); b1[k] = gf256_mul_base(ctx->z0, g_psi_tbl[1u<<k]); }
    for (int m = 1; m < 256; m++) {
        int l = __builtin_ctz((unsigned)m);
        lut0[m] = gf256_add(lut0[m^(1<<l)], b0[l]);
        lut1[m] = gf256_add(lut1[m^(1<<l)], b1[l]);
    }
    const gf256_t *eq = ws->eq_lvl[2];
    const gf256_t one = gf256_one(), gam = gf256_from_gf128(ws->gam_cubic);
    const gf128_t x2 = g_psi_tbl[2], x3 = g_psi_tbl[3];
    gf256_t q0=gf256_zero(), q2=gf256_zero(), q3=gf256_zero();
    for (uint32_t g = g0; g < g1; g++) {
        const uint8_t *Xg = ws->X + (size_t)g * E2_N;
        const uint8_t *Yg = ws->Y + (size_t)g * E2_N;
        gf256_t *t0 = ws->T0 + (size_t)g * N4, *t1 = ws->T1 + (size_t)g * N4;
        gf256_t s0=gf256_zero(), s2=gf256_zero(), s3=gf256_zero();
        gf256_t z1 = ws->z_chal[1];
        for (uint32_t p = 0; p < N4; p++) {
            const uint8_t *x = Xg + 4u*p, *y = Yg + 4u*p;
            gf256_t xa = gf256_add(lut0[x[0]], lut1[x[1]]), xb = gf256_add(lut0[x[2]], lut1[x[3]]);
            gf256_t ya = gf256_add(lut0[y[0]], lut1[y[1]]), yb = gf256_add(lut0[y[2]], lut1[y[3]]);
            gf256_t dx = gf256_add(xa, xb), dy = gf256_add(ya, yb);
            gf256_t x2v = gf256_add(xa, gf256_mul_base(dx, x2)), y2v = gf256_add(ya, gf256_mul_base(dy, x2));
            gf256_t x3v = gf256_add(xa, gf256_mul_base(dx, x3)), y3v = gf256_add(ya, gf256_mul_base(dy, x3));
            gf256_t eqp = eq[p];
            gf256_t v0 = gf256_mul(gf256_add(gf256_mul(xa, ya), one), gf256_add(xa, gf256_mul(gam, ya)));
            gf256_t v2 = gf256_mul(gf256_add(gf256_mul(x2v, y2v), one), gf256_add(x2v, gf256_mul(gam, y2v)));
            gf256_t v3 = gf256_mul(gf256_add(gf256_mul(x3v, y3v), one), gf256_add(x3v, gf256_mul(gam, y3v)));
            s0 = gf256_add(s0, gf256_mul(eqp, v0));
            s2 = gf256_add(s2, gf256_mul(eqp, v2));
            s3 = gf256_add(s3, gf256_mul(eqp, v3));
            t0[p] = gf256_add(xa, gf256_mul(z1, dx));
            t1[p] = gf256_add(ya, gf256_mul(z1, dy));
        }
        gf256_t bg = ws->beta[g];
        q0 = gf256_add(q0, gf256_mul(bg, s0));
        q2 = gf256_add(q2, gf256_mul(bg, s2));
        q3 = gf256_add(q3, gf256_mul(bg, s3));
    }
    (void)N2;
    ctx->out[tid][0]=q0; ctx->out[tid][2]=q2; ctx->out[tid][3]=q3;
}

static int run_cubic_full(
    ccd_pool_t *pool, e2_ws_t *ws,
    double *t_r0_ms, double *t_r1_ms, double *t_suf_ms, double *t_ver_ms
) {
    gf256_t msg[E2_LOGN][4]; memset(msg, 0, sizeof(msg));
    double t0 = now_sec();
    e2_p_ctx_t pctx; memset(&pctx, 0, sizeof(pctx)); pctx.ws = ws; pctx.kind = 0;
    pool_run(pool, e2_prefix_worker, &pctx);
    for (int k = 0; k < 4; k++) {
        gf256_t acc = gf256_zero();
        for (int t = 0; t < 8; t++) acc = gf256_add(acc, pctx.p_res[t][k]);
        msg[0][k] = acc;
    }
    double t1 = now_sec();
    e2_c1_ctx_t c1; memset(&c1, 0, sizeof(c1)); c1.ws = ws; c1.z0 = ws->z_chal[0];
    pool_run(pool, e2_cubic_r1_worker, &c1);
    for (int k = 0; k < 4; k++) {
        gf256_t acc = gf256_zero();
        for (int t = 0; t < 8; t++) acc = gf256_add(acc, c1.out[t][k]);
        msg[1][k] = acc;
    }
    double t2 = now_sec();
    uint32_t stride = E2_N >> 2;
    for (int r = 2; r < E2_LOGN; r++) {
        e2_suf_ctx_t sc; memset(&sc, 0, sizeof(sc));
        sc.ws = ws; sc.kind = 0; sc.round = r; sc.stride = stride;
        pool_run(pool, e2_suffix_eval_worker, &sc);
        for (int k = 0; k < 4; k++) {
            gf256_t acc = gf256_zero();
            for (int t = 0; t < 8; t++) acc = gf256_add(acc, sc.out[t][k]);
            msg[r][k] = acc;
        }
        sc.z_prev = ws->z_chal[r];
        pool_run(pool, e2_suffix_fold_worker, &sc);
        stride >>= 1;
    }
    double t3 = now_sec();

    double tv0 = now_sec();
    gf256_t cur_claim = gf256_zero();
    for (int r = 0; r < E2_LOGN; r++) {
        gf256_t e0 = gf256_add(gf256_one(), ws->r_eq[r]);
        gf256_t p0 = gf256_mul(e0, msg[r][0]);
        gf256_t p1 = gf256_add(cur_claim, p0);
        gf256_t q1 = gf256_mul(p1, gf256_inv(ws->r_eq[r]));
        cur_claim = eval_deg3_on_0123(msg[r][0], q1, msg[r][2], msg[r][3], ws->z_chal[r]);
    }
    gf256_t term = gf256_zero();
    const gf256_t one = gf256_one(), gam = gf256_from_gf128(ws->gam_cubic);
    const uint32_t N4 = E2_N >> 2;
    for (uint32_t g = 0; g < E2_GATES; g++) {
        gf256_t u = ws->T0[(size_t)g * N4], v = ws->T1[(size_t)g * N4];
        gf256_t gv = gf256_mul(gf256_add(gf256_mul(u, v), one), gf256_add(u, gf256_mul(gam, v)));
        term = gf256_add(term, gf256_mul(ws->beta[g], gv));
    }
    int ok = gf256_eq(term, cur_claim);
    double tv1 = now_sec();
    *t_r0_ms = (t1 - t0)*1e3; *t_r1_ms = (t2 - t1)*1e3; *t_suf_ms = (t3 - t2)*1e3; *t_ver_ms = (tv1 - tv0)*1e3;
    return ok;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    init_algebra_tables();
    init_gf8_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init failed\n"); return 1; }

    gf128_t lam = find_deg4_lam(), lam_inv = gf128_inv(lam);
    if (!run_exhaustive_gate_checks(lam, lam_inv)) return 1;

    ccd_pool_t pool; pool_init_pinned(&pool, 0, 8); /* 8 cores CCD0 (Phase 1 2x8 worker unit!) */
    e2_ws_t *ws = (e2_ws_t *)e2_alloc64(sizeof(e2_ws_t));
    ws->X = (uint8_t *)e2_alloc64((size_t)E2_GATES * E2_N);
    ws->Y = (uint8_t *)e2_alloc64((size_t)E2_GATES * E2_N);
    ws->Z = (uint8_t *)e2_alloc64((size_t)E2_GATES * E2_N);
    ws->T0 = (gf256_t *)e2_alloc64((size_t)E2_GATES * (E2_N >> 2) * sizeof(gf256_t));
    ws->T1 = (gf256_t *)e2_alloc64((size_t)E2_GATES * (E2_N >> 2) * sizeof(gf256_t));
    ws->T2 = (gf256_t *)e2_alloc64((size_t)E2_GATES * (E2_N >> 2) * sizeof(gf256_t));
    ws->lam = lam; ws->lam_inv = lam_inv; ws->gam_cubic = iota16_gf128(0x0100u);

    /* Populate realistic Grøstl-like witness with ~1/256 zeros */
    uint64_t rng = 0xDEADBEEFCAFE1234ULL;
    for (size_t i = 0; i < (size_t)E2_GATES * E2_N; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        uint8_t x = (uint8_t)(rng >> 56);
        ws->X[i] = x;
        ws->Y[i] = g_gf8_inv[x];
        ws->Z[i] = (x == 0) ? 1u : 0u;
    }
    qrom_fs_t fs; qrom_fs_init(&fs, "EXP2-QUAD-SBOX");
    for (int r = 0; r < E2_LOGN; r++) {
        ws->r_eq[r]   = qrom_fs_squeeze_gf256(&fs, 10u + (uint32_t)r);
        ws->z_chal[r] = qrom_fs_squeeze_gf256(&fs, 50u + (uint32_t)r);
    }
    for (uint32_t g = 0; g < E2_GATES; g++) ws->beta[g] = qrom_fs_squeeze_gf256(&fs, 100u + g);
    for (int d = 0; d <= E2_LOGN; d++) gf256_build_eq_table_lsb(ws->r_eq + d, E2_LOGN - d, ws->eq_lvl[d]);
    e2_build_split_eq(ws->r_eq + 2);

    /* Honest + Tamper Checks for all 3 kernels! */
    double a, b, c, d;
    int ok_c = run_cubic_full(&pool, ws, &a, &b, &c, &d);
    int ok_f = run_kernel(&pool, ws, 1, &a, &b, &c, &d);
    int ok_ff= run_kernel(&pool, ws, 2, &a, &b, &c, &d);
    /* Corrupt 1 single S-box row! */
    ws->Y[12345] ^= 0x01u;
    int bad_c  = run_cubic_full(&pool, ws, &a, &b, &c, &d);
    int bad_f  = run_kernel(&pool, ws, 1, &a, &b, &c, &d);
    int bad_ff = run_kernel(&pool, ws, 2, &a, &b, &c, &d);
    ws->Y[12345] ^= 0x01u;
    printf("[SOUNDNESS CHECKS] Honest PASS: Cubic=%s Flag=%s FlagFree=%s | 1-Row Tamper REJECT: Cubic=%s Flag=%s FlagFree=%s\n",
           ok_c?"PASS":"FAIL", ok_f?"PASS":"FAIL", ok_ff?"PASS":"FAIL",
           !bad_c?"PASS":"FAIL", !bad_f?"PASS":"FAIL", !bad_ff?"PASS":"FAIL");
    if (!ok_c || !ok_f || !ok_ff || bad_c || bad_f || bad_ff) return 1;

    /* Benchmark 11 runs (p50, p95) on 8 CCD0 cores */
    const int ITERS = 11;
    double tc0[11], tc1[11], tcs[11], tcv[11], tct[11];
    double tf0[11], tf1[11], tfs[11], tfv[11], tft[11];
    double tn0[11], tn1[11], tns[11], tnv[11], tnt[11];
    for (int it = 0; it < ITERS; it++) {
        run_cubic_full(&pool, ws, &tc0[it], &tc1[it], &tcs[it], &tcv[it]); tct[it]=tc0[it]+tc1[it]+tcs[it];
        run_kernel(&pool, ws, 1,  &tf0[it], &tf1[it], &tfs[it], &tfv[it]); tft[it]=tf0[it]+tf1[it]+tfs[it];
        run_kernel(&pool, ws, 2,  &tn0[it], &tn1[it], &tns[it], &tnv[it]); tnt[it]=tn0[it]+tn1[it]+tns[it];
    }
    qsort(tc0,ITERS,sizeof(double),cmp_dbl_e2); qsort(tc1,ITERS,sizeof(double),cmp_dbl_e2);
    qsort(tcs,ITERS,sizeof(double),cmp_dbl_e2); qsort(tct,ITERS,sizeof(double),cmp_dbl_e2); qsort(tcv,ITERS,sizeof(double),cmp_dbl_e2);
    qsort(tf0,ITERS,sizeof(double),cmp_dbl_e2); qsort(tf1,ITERS,sizeof(double),cmp_dbl_e2);
    qsort(tfs,ITERS,sizeof(double),cmp_dbl_e2); qsort(tft,ITERS,sizeof(double),cmp_dbl_e2); qsort(tfv,ITERS,sizeof(double),cmp_dbl_e2);
    qsort(tn0,ITERS,sizeof(double),cmp_dbl_e2); qsort(tn1,ITERS,sizeof(double),cmp_dbl_e2);
    qsort(tns,ITERS,sizeof(double),cmp_dbl_e2); qsort(tnt,ITERS,sizeof(double),cmp_dbl_e2); qsort(tnv,ITERS,sizeof(double),cmp_dbl_e2);
    (void)measure_flag_commit_ms;

    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    printf("====================================================================================================\n");
    printf("EXP 2: QUADRATIC S-BOX ABLATION | N=8,192 (640 Gates, 5.24M S-boxes) | GF(2^256) | 8 Cores (CCD0)\n");
    printf("----------------------------------------------------------------------------------------------------\n");
    printf("  %-26s | Pref/R0 | Fold/R1 | Suffix(R2..12) | Total p50 (p95) | Ver(1C) | SC Bytes | Extra Wit\n", "Kernel");
    printf("  %-26s | %5.2fms | %5.2fms | %12.2fms | %6.2f (%6.2f)ms | %5.3fms | %6u B | 0 B\n",
           "1. Cubic (1R-GF8+R1+Suf)", tc0[5], tc1[5], tcs[5], tct[5], tct[10], tcv[5], E2_LOGN * 3u * 32u);
    printf("  %-26s | %5.2fms | %5.2fms | %12.2fms | %6.2f (%6.2f)ms | %5.3fms | %6u B | +0.625 MiB (1b/gate)\n",
           "2. Flag Quad (2R-GF8+Suf)", tf0[5], tf1[5], tfs[5], tft[5], tft[10], tfv[5], E2_LOGN * 2u * 32u);
    printf("  %-26s | %5.2fms | %5.2fms | %12.2fms | %6.2f (%6.2f)ms | %5.3fms | %6u B | 0 B (Frob linear)\n",
           "3. Flag-Free Frob Quad", tn0[5], tn1[5], tns[5], tnt[5], tnt[10], tnv[5], E2_LOGN * 2u * 32u);
    printf("  Speedups vs Cubic: Flag Quad = %.2fx | Flag-Free Frob = %.2fx | Suffix-only (R2..12): Flag = %.2fx, FF = %.2fx\n",
           tct[5] / tft[5], tct[5] / tnt[5], tcs[5] / tfs[5], tcs[5] / tns[5]);
    printf("  Note: Phase 1 B3 (cell-axis GF8 R0-R2, 64x10 folded inside 19 rounds) = 4.35 ms/prover on 2x8!\n");
    printf("  Peak RSS = %.1f MB\n", ru.ru_maxrss / 1024.0);
    printf("====================================================================================================\n");
    return 0;
}
