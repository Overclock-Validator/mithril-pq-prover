#ifndef BINIUS_GF128_H
#define BINIUS_GF128_H

#include <stdint.h>
#include <string.h>
#include <wmmintrin.h>

/* GF(2^128) = GF(2)[x] / (x^128 + x^7 + x^2 + x + 1)
 * Represented as 4 x uint32_t little-endian words: w[0] = bits 0..31 .. w[3] = bits 96..127.
 * Matches GPU GLSL uvec4 layout identically! */
typedef struct {
    uint32_t w[4];
} gf128_t;

static inline gf128_t gf128_zero(void) {
    gf128_t r = {{0, 0, 0, 0}};
    return r;
}

static inline gf128_t gf128_one(void) {
    gf128_t r = {{1, 0, 0, 0}};
    return r;
}

static inline int gf128_eq(gf128_t a, gf128_t b) {
    return ((a.w[0] ^ b.w[0]) | (a.w[1] ^ b.w[1]) | (a.w[2] ^ b.w[2]) | (a.w[3] ^ b.w[3])) == 0;
}

static inline gf128_t gf128_add(gf128_t a, gf128_t b) {
    gf128_t r;
    r.w[0] = a.w[0] ^ b.w[0];
    r.w[1] = a.w[1] ^ b.w[1];
    r.w[2] = a.w[2] ^ b.w[2];
    r.w[3] = a.w[3] ^ b.w[3];
    return r;
}

/* Hardware PCLMULQDQ GF(2^128) multiplication mod (x^128 + x^7 + x^2 + x + 1) */
static inline gf128_t gf128_mul(gf128_t a, gf128_t b) {
    __m128i va = _mm_loadu_si128((const __m128i *)a.w);
    __m128i vb = _mm_loadu_si128((const __m128i *)b.w);

    __m128i lo  = _mm_clmulepi64_si128(va, vb, 0x00);
    __m128i hi  = _mm_clmulepi64_si128(va, vb, 0x11);
    __m128i m1  = _mm_clmulepi64_si128(va, vb, 0x01);
    __m128i m2  = _mm_clmulepi64_si128(va, vb, 0x10);
    __m128i mid = _mm_xor_si128(m1, m2);

    lo = _mm_xor_si128(lo, _mm_slli_si128(mid, 8));
    hi = _mm_xor_si128(hi, _mm_srli_si128(mid, 8));

    /* Reduce 256-bit (hi : lo) mod (x^128 + x^7 + x^2 + x + 1)
     * poly = 0x87 = 1 + x + x^2 + x^7 */
    __m128i poly = _mm_set_epi64x(0, 0x87);
    __m128i t0 = _mm_clmulepi64_si128(hi, poly, 0x00); /* hi_lo * 0x87 -> bits 0..70 */
    __m128i t1 = _mm_clmulepi64_si128(hi, poly, 0x01); /* hi_hi * 0x87 -> bits 64..134 */

    lo = _mm_xor_si128(lo, t0);
    lo = _mm_xor_si128(lo, _mm_slli_si128(t1, 8));
    /* Top 7 bits of t1 (bits 64..70 of t1 = bits 128..134 of product) */
    __m128i top = _mm_srli_si128(t1, 8);
    __m128i t2 = _mm_clmulepi64_si128(top, poly, 0x00);
    lo = _mm_xor_si128(lo, t2);

    gf128_t r;
    _mm_storeu_si128((__m128i *)r.w, lo);
    return r;
}

/* Pure bitwise reference GF(2^128) mul (matches GLSL algorithm bit-for-bit) */
static inline gf128_t gf128_mul_ref(gf128_t a, gf128_t b) {
    uint64_t a0 = (uint64_t)a.w[0] | ((uint64_t)a.w[1] << 32);
    uint64_t a1 = (uint64_t)a.w[2] | ((uint64_t)a.w[3] << 32);
    uint64_t b0 = (uint64_t)b.w[0] | ((uint64_t)b.w[1] << 32);
    uint64_t b1 = (uint64_t)b.w[2] | ((uint64_t)b.w[3] << 32);
    uint64_t r0 = 0, r1 = 0;

    for (int i = 0; i < 128; i++) {
        uint64_t bit = (i < 64) ? ((b0 >> i) & 1ULL) : ((b1 >> (i - 64)) & 1ULL);
        uint64_t mask = -bit;
        r0 ^= a0 & mask;
        r1 ^= a1 & mask;
        uint64_t carry = a1 >> 63;
        a1 = (a1 << 1) | (a0 >> 63);
        a0 = (a0 << 1) ^ (carry ? 0x87ULL : 0ULL);
    }
    gf128_t r = {{ (uint32_t)r0, (uint32_t)(r0 >> 32), (uint32_t)r1, (uint32_t)(r1 >> 32) }};
    return r;
}

/* Compute LSB-first eq(r[0..n-1], x) table of size 2^n (bit i of x matches r[i]) */
static inline void gf128_build_eq_table_lsb(const gf128_t *r, int n, gf128_t *out) {
    out[0] = gf128_one();
    for (int i = 0; i < n; i++) {
        int step = 1 << i;
        gf128_t ri = r[i];
        gf128_t one_plus_ri = gf128_add(gf128_one(), ri);
        for (int j = 0; j < step; j++) {
            gf128_t v = out[j];
            out[j + step] = gf128_mul(v, ri);
            out[j]        = gf128_mul(v, one_plus_ri);
        }
    }
}

/* GF(2^128) multiplicative inverse via a^(2^128 - 2) (Fermat's Little Theorem) */
static inline gf128_t gf128_inv(gf128_t a) {
    /* 2^128 - 2 = sum_{i=1}^{127} 2^i: compute via addition chain (127 sq + 11 mul) */
    gf128_t a2 = gf128_mul(a, a);
    gf128_t r = a2; /* a^2 */
    gf128_t cur = a2;
    /* Simple clean 126-step square-and-multiply (runs once per round on host = <1 us!) */
    for (int i = 2; i < 128; i++) {
        cur = gf128_mul(cur, cur);
        r = gf128_mul(r, cur);
    }
    return r;
}

#endif /* BINIUS_GF128_H */
