#ifndef QG_GF256_QROM_H
#define QG_GF256_QROM_H

/* ============================================================================
 * QUADRATIC EXTENSION FIELD GF(2^256) = GF(2^128)[Z] / (Z^2 + Z + tau)
 * + ARTIN-SCHREIER LOG_RS=17 (131,072-PT) ADDITIVE NTT TWIDDLES (QROM_RS17)
 * + 32B (256b-Cap) & TRUE 384-BIT-CAPACITY 48B GRØSTL-P512 MERKLE & SPONGE
 * ============================================================================ */

typedef struct { gf128_t lo, hi; } gf256_t;

static gf128_t g_gf256_tau;
static __m512i g_gf256_tau_x4;

#ifdef QROM_RS17
  #define QROM_N_CHUNKS 3
  static uint16_t  g_as17_gamma16;
  static gf128_t   g_as17_v;
  static __m512i   g_as17_v_x4;
  static uint16_t  g_what17_flat[17][65536];
  static gfni_tw_t g_gfni17_tw[17][65536];
#else
  #define QROM_N_CHUNKS N_CHUNKS
#endif

static inline gf256_t gf256_zero(void) { return (gf256_t){ gf128_zero(), gf128_zero() }; }
static inline gf256_t gf256_one(void)  { return (gf256_t){ gf128_one(),  gf128_zero() }; }
static inline gf256_t gf256_from_gf128(gf128_t x) { return (gf256_t){ x, gf128_zero() }; }
static inline int gf256_eq(gf256_t a, gf256_t b) { return gf128_eq(a.lo, b.lo) && gf128_eq(a.hi, b.hi); }
static inline gf256_t gf256_add(gf256_t a, gf256_t b) { return (gf256_t){ gf128_add(a.lo, b.lo), gf128_add(a.hi, b.hi) }; }

static inline gf256_t gf256_mul(gf256_t a, gf256_t b) {
    gf128_t p0 = gf128_mul(a.lo, b.lo);
    gf128_t p1 = gf128_mul(a.hi, b.hi);
    gf128_t pm = gf128_mul(gf128_add(a.lo, a.hi), gf128_add(b.lo, b.hi));
    return (gf256_t){ gf128_add(p0, gf128_mul(g_gf256_tau, p1)), gf128_add(pm, p0) };
}

static inline gf256_t gf256_mul_base(gf256_t a, gf128_t b) {
    return (gf256_t){ gf128_mul(a.lo, b), gf128_mul(a.hi, b) };
}

static inline gf256_t gf256_sq(gf256_t a) {
    gf128_t l2 = gf128_sq(a.lo), h2 = gf128_sq(a.hi);
    return (gf256_t){ gf128_add(l2, gf128_mul(g_gf256_tau, h2)), h2 };
}

static inline gf256_t gf256_inv(gf256_t a) {
    gf128_t conj_lo = gf128_add(a.lo, a.hi);
    gf128_t norm = gf128_add(gf128_mul(a.lo, conj_lo), gf128_mul(g_gf256_tau, gf128_sq(a.hi)));
    gf128_t n_inv = gf128_inv(norm);
    return (gf256_t){ gf128_mul(conj_lo, n_inv), gf128_mul(a.hi, n_inv) };
}

/* 4-way AVX-512 VPCLMULQDQ SoA GF(2^256) multiply & square! */
static inline __attribute__((always_inline)) void gf256_mul_soa_x4(
    __m512i alo, __m512i ahi, __m512i blo, __m512i bhi, __m512i *clo, __m512i *chi
) {
    __m512i p0 = gf128_mul_x4(alo, blo);
    __m512i p1 = gf128_mul_x4(ahi, bhi);
    __m512i pm = gf128_mul_x4(_mm512_xor_si512(alo, ahi), _mm512_xor_si512(blo, bhi));
    *clo = _mm512_xor_si512(p0, gf128_mul_x4(g_gf256_tau_x4, p1));
    *chi = _mm512_xor_si512(pm, p0);
}

static inline __attribute__((always_inline)) void gf256_sq_soa_x4(
    __m512i alo, __m512i ahi, __m512i *clo, __m512i *chi
) {
    __m512i l2 = gf128_sq_pshufb_2cl_x4(alo);
    __m512i h2 = gf128_sq_pshufb_2cl_x4(ahi);
    *clo = _mm512_xor_si512(l2, gf128_mul_x4(g_gf256_tau_x4, h2));
    *chi = h2;
}

#ifdef QROM_RS17
/* Build Artin-Schreier 17-dimensional subspace V_17 = GF(2^16) (+) F_2 * v <= GF(2^32) <= GF(2^128)
 * where v^2 + v = iota16(gamma16) with Tr_{GF(2^16)/F_2}(gamma16) = 1:
 *   - At level i = 0: W_0(v) = v (twiddle_0 XORs `g_as17_v` when bit 16 == 1)
 *   - At levels i = 1..16: W_1(v) = v(v+1) = gamma16 in GF(2^16) -> ALL twiddles in GF(2^16)! */
static int init_as17_ntt_tables(void) {
    /* 1. Pick smallest gamma16 in GF(2^16) for which x^2 + x == gamma16 has NO root in GF(2^16) */
    uint8_t img[65536]; memset(img, 0, sizeof(img));
    for (uint32_t x = 0; x < 65536u; x++) {
        uint16_t y = gf16_mul_s((uint16_t)x, (uint16_t)x) ^ (uint16_t)x;
        img[y] = 1;
    }
    int found_g = 0;
    for (uint32_t g = 1; g < 65536u; g++) {
        if (!img[g]) { g_as17_gamma16 = (uint16_t)g; found_g = 1; break; }
    }
    if (!found_g) return 0;

    /* 2. Solve linear system L(v) = v^2 + v == iota16(gamma16) in GF(2^128) over F_2 */
    gf128_t target = iota16_gf128(g_as17_gamma16);
    gf128_t cols[128];
    for (int b = 0; b < 128; b++) {
        gf128_t e = gf128_zero(); gf128_set_bit(&e, b);
        cols[b] = gf128_add(gf128_sq(e), e);
    }
    /* Augmented 128 x 129 matrix: row `r` has bit `c` = bit `r` of `cols[c]`, rhs = bit `r` of `target` */
    gf128_t mat[128]; uint8_t rhs[128];
    for (int r = 0; r < 128; r++) {
        mat[r] = gf128_zero();
        for (int c = 0; c < 128; c++) if (gf128_get_bit(cols[c], r)) gf128_set_bit(&mat[r], c);
        rhs[r] = (uint8_t)gf128_get_bit(target, r);
    }
    int piv_col[128], n_piv = 0;
    for (int c = 0; c < 128 && n_piv < 128; c++) {
        int pr = -1;
        for (int r = n_piv; r < 128; r++) if (gf128_get_bit(mat[r], c)) { pr = r; break; }
        if (pr < 0) continue;
        if (pr != n_piv) {
            gf128_t tm = mat[n_piv]; mat[n_piv] = mat[pr]; mat[pr] = tm;
            uint8_t tr = rhs[n_piv]; rhs[n_piv] = rhs[pr]; rhs[pr] = tr;
        }
        for (int r = 0; r < 128; r++) {
            if (r != n_piv && gf128_get_bit(mat[r], c)) {
                mat[r] = gf128_add(mat[r], mat[n_piv]);
                rhs[r] ^= rhs[n_piv];
            }
        }
        piv_col[n_piv++] = c;
    }
    for (int r = n_piv; r < 128; r++) if (rhs[r]) return 0;
    g_as17_v = gf128_zero();
    for (int p = 0; p < n_piv; p++) if (rhs[p]) gf128_set_bit(&g_as17_v, piv_col[p]);
    if (!gf128_eq(gf128_add(gf128_sq(g_as17_v), g_as17_v), target)) return 0;
    g_as17_v_x4 = gf128_bcast_x4(g_as17_v);

    /* 3. Build subspace recurrence W17[1..16][1..16] strictly inside GF(2^16)! */
    uint16_t W[17][17]; memset(W, 0, sizeof(W));
    uint16_t wb[17][17]; memset(wb, 0, sizeof(wb));
    for (int m = 0; m < 16; m++) wb[0][m] = (uint16_t)(1u << m);
    wb[0][16] = 0; /* m=16 at level 0 is `g_as17_v`, handled explicitly! */

    for (int m = 1; m < 16; m++) W[1][m] = gf16_mul_s((uint16_t)(1u << m), (uint16_t)((1u << m) ^ 1u));
    W[1][16] = g_as17_gamma16; /* v * (v + 1) == gamma16 in GF(2^16)! */

    for (int i = 1; i <= 16; i++) {
        if (W[i][i] == 0) return 0;
        uint16_t inv_w = gf16_inv_s(W[i][i]);
        for (int m = i; m <= 16; m++) wb[i][m] = gf16_mul_s(W[i][m], inv_w);
        if (i < 16) {
            uint16_t wi = W[i][i];
            for (int m = i + 1; m <= 16; m++) W[i + 1][m] = gf16_mul_s(W[i][m], W[i][m] ^ wi);
        }
    }
    for (int i = 0; i <= 16; i++) {
        uint32_t cnt = 1u << (16 - i);
        for (uint32_t hi = 0; hi < cnt; hi++) {
            uint16_t w = 0;
            uint32_t x = hi << (i + 1);
            int m_lim = (i == 0) ? 15 : 16;
            for (int m = i + 1; m <= m_lim; m++) if ((x >> m) & 1u) w ^= wb[i][m];
            g_what17_flat[i][hi] = w;
            g_gfni17_tw[i][hi]   = make_gfni_tw(w);
        }
    }
    return 1;
}
#endif

static int init_gf256_tower(void) {
    int found = 0;
    for (int k = 0; k < 128; k++) {
        gf128_t cand = gf128_zero(); cand.w[k >> 5] = 1u << (k & 31);
        gf128_t tr = gf128_zero(), cur = cand;
        for (int j = 0; j < 128; j++) { tr = gf128_add(tr, cur); cur = gf128_sq(cur); }
        if (gf128_eq(tr, gf128_one())) { g_gf256_tau = cand; found = 1; break; }
    }
    if (!found) return 0;
    g_gf256_tau_x4 = gf128_bcast_x4(g_gf256_tau);

    gf256_t Z = { gf128_zero(), gf128_one() };
    if (!gf256_eq(gf256_add(gf256_sq(Z), Z), gf256_from_gf128(g_gf256_tau))) return 0;
    gf256_t a = { {{0x12345678u, 0x9abcdef0u, 0x13579bdfu, 0x2468ace0u}},
                  {{0xfedcba98u, 0x76543210u, 0xdeadbeefu, 0xcafebabeu}} };
    gf256_t b = { {{0x89abcdefu, 0x01234567u, 0x5555aaaau, 0x3333ccccu}},
                  {{0x0f1e2d3cu, 0x4b5a6978u, 0x99996666u, 0x1111eeeeu}} };
    if (!gf256_eq(gf256_mul(gf256_mul(a, b), gf256_inv(b)), a)) return 0;
    if (!gf256_eq(gf256_sq(gf256_add(a, b)), gf256_add(gf256_sq(a), gf256_sq(b)))) return 0;
#ifdef QROM_RS17
    if (!init_as17_ntt_tables()) return 0;
#endif
    return 1;
}

/* 4-way AVX-512 Vectorized GF(2^256) Multilinear Equality Table Builder */
static void gf256_build_eq_table_lsb(const gf256_t *r, int n_vars, gf256_t *out) {
    out[0] = gf256_one();
    for (int k = 0; k < n_vars; k++) {
        uint32_t step = 1u << k;
        gf256_t rk = r[k], r0 = gf256_add(gf256_one(), rk);
        if (step >= 4) {
            __m512i vr1l = gf128_bcast_x4(rk.lo), vr1h = gf128_bcast_x4(rk.hi);
            __m512i vr0l = gf128_bcast_x4(r0.lo), vr0h = gf128_bcast_x4(r0.hi);
            for (uint32_t i = 0; i < step; i += 4) {
                __m512i a0 = _mm512_loadu_si512(&out[i + 0]), a1 = _mm512_loadu_si512(&out[i + 2]);
                __m512i vl, vh, o0l, o0h, o1l, o1h;
                deinterleave_x4(a0, a1, &vl, &vh);
                gf256_mul_soa_x4(vl, vh, vr0l, vr0h, &o0l, &o0h);
                gf256_mul_soa_x4(vl, vh, vr1l, vr1h, &o1l, &o1h);
                __m512i idx_lo = _mm512_setr_epi64(0,1, 8,9,   2,3, 10,11);
                __m512i idx_hi = _mm512_setr_epi64(4,5, 12,13, 6,7, 14,15);
                _mm512_storeu_si512(&out[i + 0],        _mm512_permutex2var_epi64(o0l, idx_lo, o0h));
                _mm512_storeu_si512(&out[i + 2],        _mm512_permutex2var_epi64(o0l, idx_hi, o0h));
                _mm512_storeu_si512(&out[i + step + 0], _mm512_permutex2var_epi64(o1l, idx_lo, o1h));
                _mm512_storeu_si512(&out[i + step + 2], _mm512_permutex2var_epi64(o1l, idx_hi, o1h));
            }
        } else {
            for (uint32_t i = 0; i < step; i++) {
                gf256_t v = out[i];
                out[i]        = gf256_mul(v, r0);
                out[i + step] = gf256_mul(v, rk);
            }
        }
    }
}

static gf256_t lagrange3_eval_gf256(
    gf256_t q0, gf256_t q1, gf256_t q2, gf256_t q3,
    gf256_t z, gf128_t w2_b, gf128_t w3_b, gf128_t inv6_b
) {
    gf256_t w2 = gf256_from_gf128(w2_b), w3 = gf256_from_gf128(w3_b);
    gf256_t z1 = gf256_add(z, gf256_one()), zw2 = gf256_add(z, w2), zw3 = gf256_add(z, w3);
    gf256_t p01 = gf256_mul(z, z1), p23 = gf256_mul(zw2, zw3);
    gf256_t num = gf256_add(
        gf256_add(gf256_mul(q0, gf256_mul(z1, p23)), gf256_mul(q1, gf256_mul(z, p23))),
        gf256_add(gf256_mul(q2, gf256_mul(p01, zw3)), gf256_mul(q3, gf256_mul(p01, zw2))));
    return gf256_mul_base(num, inv6_b);
}

static inline gf128_t qrom_fri_twiddle_gf128(int round_i, uint32_t pair_idx) {
#ifdef QROM_RS17
    gf128_t w = iota16_gf128(g_what17_flat[round_i][pair_idx]);
    if (round_i == 0 && (pair_idx & 32768u)) w = gf128_add(w, g_as17_v);
    return w;
#else
    return iota16_gf128(g_what_flat[round_i][pair_idx]);
#endif
}

static inline gf256_t fri_fold_pair_gf256(gf256_t f0, gf256_t f1, int round_i, uint32_t pair_idx, gf256_t z) {
    gf128_t w = qrom_fri_twiddle_gf128(round_i, pair_idx);
    gf256_t p_odd  = gf256_add(f0, f1);
    gf256_t p_even = gf256_add(f0, gf256_mul_base(p_odd, w));
    return gf256_add(p_even, gf256_mul(z, gf256_add(p_even, p_odd)));
}

/* ==================== 32B (256b) OR TRUE 384b-CAPACITY 48B MERKLE & SPONGE ==================== */
#ifndef QROM_DIGEST_BYTES
#define QROM_DIGEST_BYTES 32
#endif

static inline void qrom_hash_64_to_dig(const uint8_t in[64], uint8_t out[QROM_DIGEST_BYTES]) {
#if QROM_DIGEST_BYTES == 32
    qg_p512_mmo_32(in, out);
#else
    /* True 384-bit-capacity sponge leaf hash (rate = 16 B, untouched capacity = 48 B = 384 bits!):
     *   4 absorb blocks (64 B) + 2 extra squeeze perms (48 B output) = 6 perms, ZERO <384b bottleneck! */
    uint8_t st[64] = {0}; st[56] = 0x40u;
    for (int blk = 0; blk < 4; blk++) {
        for (int b = 0; b < 16; b++) st[b] ^= in[16 * blk + b];
        st[57] ^= (uint8_t)(0x10u + blk);
        _mm512_storeu_si512(st, grostl_perm_gfni(_mm512_loadu_si512(st), 0));
    }
    memcpy(out + 0, st, 16);
    st[57] ^= 0x21u; _mm512_storeu_si512(st, grostl_perm_gfni(_mm512_loadu_si512(st), 0)); memcpy(out + 16, st, 16);
    st[57] ^= 0x22u; _mm512_storeu_si512(st, grostl_perm_gfni(_mm512_loadu_si512(st), 0)); memcpy(out + 32, st, 16);
#endif
}

/* For 32B: 1-perm F_512(L[32] || R[32]) (256-bit digest, 128b classical / 85.3b BHT quantum collision).
 * For 48B (Fixes ChatGPT Finding #3 — True 384-Bit Untouched Sponge Capacity!):
 *   Rate = 16 B (128 bits), Capacity = 48 B (384 bits untouched by message XORs!):
 *   Absorbs L[48] || R[48] in 6 rate blocks of 16 B, then squeezes 48 B in 3 rate blocks (8 perms total),
 *   achieving genuine 192-bit classical birthday & 128-bit quantum BHT sponge indifferentiability! */
static inline void qrom_parent_dig(const uint8_t l[QROM_DIGEST_BYTES], const uint8_t r[QROM_DIGEST_BYTES], uint8_t out[QROM_DIGEST_BYTES]) {
#if QROM_DIGEST_BYTES == 32
    qg_parent_32(l, r, out);
#else
    uint8_t in96[96], st[64] = {0};
    memcpy(in96 + 0, l, 48); memcpy(in96 + 48, r, 48);
    st[56] = 0x48u;
    for (int blk = 0; blk < 6; blk++) {
        for (int b = 0; b < 16; b++) st[b] ^= in96[16 * blk + b];
        st[57] ^= (uint8_t)(0x30u + blk);
        _mm512_storeu_si512(st, grostl_perm_gfni(_mm512_loadu_si512(st), 0));
    }
    memcpy(out + 0, st, 16);
    st[57] ^= 0x41u; _mm512_storeu_si512(st, grostl_perm_gfni(_mm512_loadu_si512(st), 0)); memcpy(out + 16, st, 16);
    st[57] ^= 0x42u; _mm512_storeu_si512(st, grostl_perm_gfni(_mm512_loadu_si512(st), 0)); memcpy(out + 32, st, 16);
#endif
}

/* 4-way GFNI parent hash for BOTH 32B (1 perm x 4) and 384b-capacity 48B (8 perms x 4)! */
static inline void qrom_parents_4x(const uint8_t (*in_pairs)[QROM_DIGEST_BYTES], uint8_t (*out)[QROM_DIGEST_BYTES]) {
#if QROM_DIGEST_BYTES == 32
    qg_parents_4x(in_pairs, out);
#else
    const __m512i aes_mat = _mm512_set1_epi64((long long)GFNI_AES_MAT);
    const __m512i sh_mask = _mm512_load_si512(GROSTL_SHIFT_P_MASK);
    const __m512i base_rc = _mm512_setr_epi64(0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70);
    uint8_t st[4][64] __attribute__((aligned(64))) = {{0}};
    for (int k = 0; k < 4; k++) st[k][56] = 0x48u;
    __m512i s0 = _mm512_load_si512(st[0]), s1 = _mm512_load_si512(st[1]);
    __m512i s2 = _mm512_load_si512(st[2]), s3 = _mm512_load_si512(st[3]);

    #define PERM4_STEP() do { \
        for (int _r = 0; _r < 10; _r++) { \
            __m512i _rc = _mm512_xor_si512(base_rc, _mm512_set1_epi64((long long)_r)); \
            s0 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s0, _rc), aes_mat, 0x63))); \
            s1 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s1, _rc), aes_mat, 0x63))); \
            s2 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s2, _rc), aes_mat, 0x63))); \
            s3 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s3, _rc), aes_mat, 0x63))); \
        } \
    } while (0)

    for (int blk = 0; blk < 6; blk++) {
        uint8_t x[4][64] __attribute__((aligned(64))) = {{0}};
        for (int k = 0; k < 4; k++) {
            const uint8_t *src = (blk < 3) ? (in_pairs[2 * k + 0] + 16 * blk) : (in_pairs[2 * k + 1] + 16 * (blk - 3));
            memcpy(x[k], src, 16);
            x[k][57] = (uint8_t)(0x30u + blk);
        }
        s0 = _mm512_xor_si512(s0, _mm512_load_si512(x[0]));
        s1 = _mm512_xor_si512(s1, _mm512_load_si512(x[1]));
        s2 = _mm512_xor_si512(s2, _mm512_load_si512(x[2]));
        s3 = _mm512_xor_si512(s3, _mm512_load_si512(x[3]));
        PERM4_STEP();
    }
    for (int sq = 0; sq < 3; sq++) {
        if (sq > 0) {
            uint8_t tg[64] __attribute__((aligned(64))) = {0}; tg[57] = (uint8_t)(0x40u + sq);
            __m512i vt = _mm512_load_si512(tg);
            s0 = _mm512_xor_si512(s0, vt); s1 = _mm512_xor_si512(s1, vt);
            s2 = _mm512_xor_si512(s2, vt); s3 = _mm512_xor_si512(s3, vt);
            PERM4_STEP();
        }
        _mm512_store_si512(st[0], s0); _mm512_store_si512(st[1], s1);
        _mm512_store_si512(st[2], s2); _mm512_store_si512(st[3], s3);
        for (int k = 0; k < 4; k++) memcpy(out[k] + 16 * sq, st[k], 16);
    }
    #undef PERM4_STEP
#endif
}

/* 384-bit-capacity Fiat-Shamir Sponge (rate = 16 B, capacity = 48 B -> 192b Grover, 128b BHT!) */
typedef struct { uint8_t st[64]; } qrom_fs_t;

static inline void qrom_fs_init(qrom_fs_t *fs, const char *dom) {
    uint8_t blk[64] = {0};
    size_t n = strlen(dom); if (n > 48) n = 48;
    memcpy(blk, dom, n); blk[56] = 0x51u; blk[57] = (uint8_t)QROM_DIGEST_BYTES;
    _mm512_storeu_si512(fs->st, grostl_perm_gfni(_mm512_loadu_si512(blk), 0));
}

static inline void qrom_fs_absorb(qrom_fs_t *fs, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    size_t off = 0;
    while (off < len) {
        size_t take = (len - off > 16u) ? 16u : (len - off);
        for (size_t i = 0; i < take; i++) fs->st[i] ^= p[off + i];
        if (take < 16u) fs->st[take] ^= 0x80u;
        fs->st[56] ^= 0x52u;
        _mm512_storeu_si512(fs->st, grostl_perm_gfni(_mm512_loadu_si512(fs->st), 0));
        off += take;
    }
    if (len % 16u == 0) {
        fs->st[0] ^= 0x80u; fs->st[56] ^= 0x52u;
        _mm512_storeu_si512(fs->st, grostl_perm_gfni(_mm512_loadu_si512(fs->st), 0));
    }
}

static inline gf256_t qrom_fs_squeeze_gf256(qrom_fs_t *fs, uint32_t tag) {
    gf256_t r;
    for (int half = 0; half < 2; half++) {
        uint8_t blk[64]; memcpy(blk, fs->st, 64);
        uint32_t tv = (tag << 1) | (uint32_t)half;
        uint32_t cur; memcpy(&cur, blk + 52, 4); cur ^= tv; memcpy(blk + 52, &cur, 4);
        blk[56] ^= 0x53u;
        __m512i m = _mm512_loadu_si512(blk), p = grostl_perm_gfni(m, 0);
        _mm512_storeu_si512(fs->st, p);
        uint8_t out[64]; _mm512_storeu_si512(out, _mm512_xor_si512(p, m));
        if (half == 0) memcpy(r.lo.w, out, 16);
        else           memcpy(r.hi.w, out, 16);
    }
    return r;
}

static inline uint32_t qrom_fs_squeeze_u32(qrom_fs_t *fs, uint32_t tag) {
    gf256_t r = qrom_fs_squeeze_gf256(fs, tag);
    return r.lo.w[0];
}

#endif /* QG_GF256_QROM_H */
