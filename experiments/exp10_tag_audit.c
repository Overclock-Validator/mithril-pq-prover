/* ============================================================================
 * EXP 10 (PRIORITY 1): FORENSIC SECURITY AUDIT OF EXP 6 QUARTIC TAG &
 *   TWO-CHANNEL RAW-X QUADRATIC TAG (groestl_fused_correction §1)
 *
 *   Audits:
 *     1. Exact compiled Exp 6 tag g_lam in GF(2^128) (hex, embedding, Frobenius
 *        orbit lam^{2^8}, lam^{2^16}, lam^{2^24}, lam^{2^32}, exact degree over
 *        GF(2^8) and GF(2), minimal polynomial over GF(2^8)).
 *     2. Exact exhaustive 65,536 byte-pair check of Exp 6's U*V + W = 0:
 *        reports exact accepted count, valid inverses, (0,0), false positives,
 *        and false negatives.
 *     3. Explicit reproduction of the AES-field counterexample
 *        lam = 0x0c in GF(16) \ GF(4) subset GF(256), x = 0x01, y = 0xec,
 *        plus full 65,536-pair false-positive count for lam = 0x0c (deg 1 over
 *        GF(2^8)) and lam = IOTA16_BASIS[8] (deg 2 over GF(2^8)).
 *     4. Exhaustive 65,536-pair + basis-image verification of the NEW
 *        two-channel raw-x quadratic:
 *          U = x,  V = y^2 + theta * s(y),  W = y + theta * s(x)
 *        with theta = IOTA16_BASIS[8] in GF(2^16) \ GF(2^8), s(y) = y^128.
 * ============================================================================ */
#define EXP6_NO_MAIN
#include "exp6_cellaxis_quad.c"

static void print_gf128_be(const char *label, gf128_t x) {
    printf("  %-26s = 0x%08x%08x%08x%08x (w[3..0] MSB-first)\n",
           label, x.w[3], x.w[2], x.w[1], x.w[0]);
}

static uint8_t aes_gf8_mul(uint8_t a, uint8_t b) {
    uint8_t r = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1u) r ^= a;
        uint8_t hi = a & 0x80u;
        a <<= 1;
        if (hi) a ^= 0x1Bu;
        b >>= 1;
    }
    return r;
}

static uint8_t aes_gf8_sq(uint8_t a) { return aes_gf8_mul(a, a); }

static uint8_t aes_gf8_sqrt(uint8_t a) {
    /* s(a) = a^(2^7) = a^128 in GF(2^8) */
    uint8_t r = a;
    for (int i = 0; i < 7; i++) r = aes_gf8_sq(r);
    return r;
}

static uint8_t aes_gf8_inv(uint8_t a) {
    if (a == 0) return 0;
    uint8_t r = a;
    /* a^254 via square-and-multiply */
    uint8_t p = aes_gf8_sq(a); /* a^2 */
    r = p;
    for (int i = 2; i <= 7; i++) { p = aes_gf8_sq(p); r = aes_gf8_mul(r, p); }
    return r;
}

static void audit_quartic_relation(const char *name, gf128_t lam, int print_first_fp) {
    gf128_t lami = gf128_inv(lam);
    /* Determine exact degree over GF(2^8) via Frobenius orbit lam^{2^(8k)} */
    int deg_over_gf256 = 0;
    gf128_t cur = lam;
    for (int k = 1; k <= 16; k++) {
        cur = q6_gf128_pow2k(cur, 8);
        if (gf128_eq(cur, lam)) { deg_over_gf256 = k; break; }
    }
    int deg_over_gf2 = 0;
    cur = lam;
    for (int k = 1; k <= 128; k++) {
        cur = gf128_sq(cur);
        if (gf128_eq(cur, lam)) { deg_over_gf2 = k; break; }
    }
    int acc = 0, valid_acc = 0, fp = 0, fn = 0, zero_ok = 0;
    int shown = 0;
    for (int xi = 0; xi < 256; xi++) {
        gf128_t x = iota8_gf128((uint8_t)xi);
        gf128_t x2 = gf128_sq(x);
        gf128_t U = gf128_add(x, gf128_mul(lam, x2));
        gf128_t Wx = gf128_mul(lam, x);
        uint8_t exp_y = aes_gf8_inv((uint8_t)xi);
        for (int yi = 0; yi < 256; yi++) {
            gf128_t y = iota8_gf128((uint8_t)yi);
            gf128_t y2 = gf128_sq(y);
            gf128_t V = gf128_add(y, gf128_mul(lami, y2));
            gf128_t Wy = gf128_mul(lami, y);
            gf128_t res = gf128_add(gf128_mul(U, V), gf128_add(Wx, Wy));
            int is_zero = gf128_eq(res, gf128_zero());
            if (is_zero) acc++;
            if (yi == exp_y) {
                if (is_zero) { valid_acc++; if (xi == 0) zero_ok = 1; }
                else fn++;
            } else {
                if (is_zero) {
                    fp++;
                    if (print_first_fp && shown < 5) {
                        printf("    FALSE POSITIVE #%d: x=0x%02x, y=0x%02x (true inv(x)=0x%02x, x*y=0x%02x)\n",
                               fp, xi, yi, exp_y, aes_gf8_mul((uint8_t)xi, (uint8_t)yi));
                        shown++;
                    }
                }
            }
        }
    }
    printf("  [%s]\n", name);
    print_gf128_be("lam", lam);
    print_gf128_be("lam^{-1}", lami);
    printf("  deg over GF(2^8) = %d | deg over GF(2) = %d\n", deg_over_gf256, deg_over_gf2);
    printf("  Exhaustive 65,536 pairs: accepted=%d (valid=%d, (0,0)=%d), FALSE_POSITIVES=%d, FALSE_NEGATIVES=%d\n\n",
           acc, valid_acc, zero_ok, fp, fn);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    init_algebra_tables();
    if (!init_gf256_tower()) { fprintf(stderr, "GF256 init fail\n"); return 1; }
    q6_init_quad_tables();

    printf("====================================================================================================\n");
    printf("EXP 10 (PRIORITY 1): FORENSIC AUDIT OF EXP 6 QUARTIC TAG & TWO-CHANNEL RAW-X QUADRATIC TAG\n");
    printf("====================================================================================================\n\n");

    printf("1. COMPILED EXP 6 TAG (from q6_init_quad_tables() in experiments/exp6_cellaxis_quad.c:47-62):\n");
    gf128_t t8  = q6_gf128_pow2k(g_lam, 8);
    gf128_t t16 = q6_gf128_pow2k(g_lam, 16);
    gf128_t t24 = q6_gf128_pow2k(g_lam, 24);
    gf128_t t32 = q6_gf128_pow2k(g_lam, 32);
    print_gf128_be("g_lam (GF(2^32)\\GF(2^16))", g_lam);
    print_gf128_be("g_lam^(2^8)",  t8);
    print_gf128_be("g_lam^(2^16)", t16);
    print_gf128_be("g_lam^(2^24)", t24);
    print_gf128_be("g_lam^(2^32)", t32);
    printf("  Frobenius checks: lam^(2^8)!=lam:%d | lam^(2^16)!=lam:%d | lam^(2^24)!=lam:%d | lam^(2^32)==lam:%d\n",
           !gf128_eq(t8, g_lam), !gf128_eq(t16, g_lam), !gf128_eq(t24, g_lam), gf128_eq(t32, g_lam));
    printf("  q6_exhaustive_byte_check() return value: %d\n\n", q6_exhaustive_byte_check());

    printf("2. FULL 65,536-PAIR QUARTIC RELATION AUDIT (Compiled Exp 6 vs Counterexamples):\n");
    audit_quartic_relation("A. ACTUAL COMPILED EXP 6 TAG: g_lam in GF(2^32)\\GF(2^16)", g_lam, 1);

    /* Reproduce AES counterexample: lam = 0x0c in GF(16)\GF(4) subset GF(2^8), x = 0x01, y = 0xec */
    gf128_t lam_0c = iota8_gf128(0x0Cu);
    audit_quartic_relation("B. AES COUNTEREXAMPLE: lam = iota8(0x0c) in GF(16)\\GF(4) subset GF(2^8)", lam_0c, 1);
    {
        uint8_t x = 0x01u, y = 0xECu, lam = 0x0Cu, lami = aes_gf8_inv(lam);
        uint8_t U = x ^ aes_gf8_mul(lam, aes_gf8_sq(x));
        uint8_t V = y ^ aes_gf8_mul(lami, aes_gf8_sq(y));
        uint8_t W = aes_gf8_mul(lam, x) ^ aes_gf8_mul(lami, y);
        uint8_t R = aes_gf8_mul(U, V) ^ W;
        printf("  Direct AES-field spot check (lam=0x0c, lam^-1=0x%02x, x=0x01, y=0xec):\n", lami);
        printf("    U=0x%02x, V=0x%02x, W=0x%02x, U*V+W = 0x%02x (INVALID pair x*y=0x%02x != 1, ACCEPTED=%d!)\n\n",
               U, V, W, R, aes_gf8_mul(x, y), R == 0);
    }

    /* Degree-2 tag over GF(2^8): theta = IOTA16_BASIS[8] in GF(2^16)\GF(2^8) */
    gf128_t theta = IOTA16_BASIS[8];
    audit_quartic_relation("C. QUADRATIC TAG IN QUARTIC GATE: lam = IOTA16_BASIS[8] in GF(2^16)\\GF(2^8)", theta, 1);

    printf("3. NEW TWO-CHANNEL RAW-X QUADRATIC GATE AUDIT (groestl_fused_correction §1):\n");
    printf("   U = x,  V = y^2 + theta * s(y),  W = y + theta * s(x),  theta = IOTA16_BASIS[8]\n");
    print_gf128_be("theta = IOTA16_BASIS[8]", theta);
    gf128_t th_sq_plus_th = gf128_add(gf128_sq(theta), theta);
    gf128_t iota_20 = iota8_gf128(0x20u);
    printf("  theta^2 + theta == iota8(0x20): %d | theta^(2^8)!=theta: %d | theta^(2^16)==theta: %d (exact deg=2 over GF(2^8))\n",
           gf128_eq(th_sq_plus_th, iota_20),
           !gf128_eq(q6_gf128_pow2k(theta, 8), theta),
           gf128_eq(q6_gf128_pow2k(theta, 16), theta));

    printf("  s(2^b) = (2^b)^128 basis images (LSB-first): ");
    for (int b = 0; b < 8; b++) printf("%02x ", aes_gf8_sqrt((uint8_t)(1u << b)));
    printf("\n  (2^b)^2 basis images (LSB-first):            ");
    for (int b = 0; b < 8; b++) printf("%02x ", aes_gf8_sq((uint8_t)(1u << b)));
    printf("\n");

    /* Exhaustive 65,536-pair check of R = U*V + W for two-channel raw-x quadratic */
    int acc2 = 0, val2 = 0, fp2 = 0, fn2 = 0, z2 = 0;
    for (int xi = 0; xi < 256; xi++) {
        gf128_t x = iota8_gf128((uint8_t)xi);
        gf128_t sx = iota8_gf128(aes_gf8_sqrt((uint8_t)xi));
        uint8_t exp_y = aes_gf8_inv((uint8_t)xi);
        for (int yi = 0; yi < 256; yi++) {
            gf128_t y  = iota8_gf128((uint8_t)yi);
            gf128_t y2 = iota8_gf128(aes_gf8_sq((uint8_t)yi));
            gf128_t sy = iota8_gf128(aes_gf8_sqrt((uint8_t)yi));
            gf128_t V  = gf128_add(y2, gf128_mul(theta, sy));
            gf128_t W  = gf128_add(y,  gf128_mul(theta, sx));
            gf128_t R  = gf128_add(gf128_mul(x, V), W);
            int is_zero = gf128_eq(R, gf128_zero());
            if (is_zero) acc2++;
            if (yi == exp_y) { if (is_zero) { val2++; if (xi == 0) z2 = 1; } else fn2++; }
            else             { if (is_zero) fp2++; }
        }
    }
    printf("  Two-Channel Raw-x Exhaustive 65,536 pairs: accepted=%d (valid=%d, (0,0)=%d), FALSE_POSITIVES=%d, FALSE_NEGATIVES=%d\n",
           acc2, val2, z2, fp2, fn2);

    /* Also check that iota8(s(b)) == iota8(b)^{128} in GF(2^128) for all 256 bytes */
    int sqrt_hom_ok = 1;
    for (int b = 0; b < 256; b++) {
        gf128_t lhs = iota8_gf128(aes_gf8_sqrt((uint8_t)b));
        gf128_t rhs = q6_gf128_pow2k(iota8_gf128((uint8_t)b), 7);
        if (!gf128_eq(lhs, rhs)) sqrt_hom_ok = 0;
    }
    printf("  Homomorphism check iota8(s(b)) == iota8(b)^(2^7) for all 256 bytes: %s\n",
           sqrt_hom_ok ? "PASS" : "FAIL");
    printf("====================================================================================================\n");
    return (fp2 == 0 && fn2 == 0 && val2 == 256 && sqrt_hom_ok) ? 0 : 1;
}
