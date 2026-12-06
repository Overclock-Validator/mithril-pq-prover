#ifndef MITHRIL_FROBENIUS_H
#define MITHRIL_FROBENIUS_H

static inline p1_fe_t m_sigma_pow(p1_fe_t x, int power) {
    unsigned steps = (unsigned)power & 255u;
    /* Z and Z+1 are conjugates over GF(2^128). The 128th Frobenius
     * therefore sends lo + hi*Z to (lo + hi) + hi*Z. */
    if (steps >= 128u) {
        x.lo = gf128_add(x.lo, x.hi);
        steps -= 128u;
    }
    for (unsigned i = 0; i < steps; i++) x = p1_sq(x);
    return x;
}

/* The step between consecutive Frobenius powers is just a field square. */
static inline void m_square_128(gf128_t lo[128], gf128_t hi[128]) {
    for (int j = 0; j < 128; j += 4) {
        __m512i l2, h2;
        gf256_sq_soa_x4(_mm512_load_si512(&lo[j]), _mm512_load_si512(&hi[j]), &l2, &h2);
        _mm512_store_si512(&lo[j], l2);
        _mm512_store_si512(&hi[j], h2);
    }
}

#endif
