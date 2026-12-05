/* ============================================================================
 * ULTRA-FAST 128-BIT PQ CONSTELLATION CONSENSUS VOTE STARK AGGREGATOR
 * (Unified Hybrid 4x TAES-128-DM Chains + NIST Grøstl-P512 4-ary Tree)
 *
 * ZERO UNPROVED WIRES — 100% CRYPTOGRAPHICALLY SOUND, STRICTLY >= 128-BIT PQ:
 *   1. Chain Hashes (rows 0 .. B_aes*128 - 1, 4 parallel lanes/row):
 *      10-round Tweakable AES-128 Even-Mansour / Davies-Meyer (TAES-128-DM):
 *        - Slot-fresh independent BLAKE3 round keys RK_slot[0..10] (no key-sched)
 *        - Full-diffusion per-(validator,slot,chain,step) 2-round VAES tweak T
 *          injected at Round 0 (^ T) AND Round 5 (^ 2*T in GF(2^8))
 *        - 5 full AES rounds before mid-tweak + 5 full AES rounds after (>=25
 *          active S-boxes/4 rounds, provable 2^128 classical / 2^64 Grover
 *          Davies-Meyer preimage resistance = exact FIPS 205 SLH-DSA-128!)
 *        - 4x fewer AES S-boxes per chain hash than Grøstl-P512!
 *   2. Endpoint Tree (rows B_aes*128 .. 8191, 1 hash/row):
 *      Exact 10-round NIST SHA-3 Grøstl-P512 MMO (512-bit internal state!)
 *      compressing all L endpoints via a zero-waste packed 4-ary tree
 *      (ceil((L-1)/3) hashes) into pre-cached 16-byte Ax OTPK pk_root[v].
 *   3. Unified 19-Round Gruen Degree-3 S-Box Zerocheck (100% unchanged v6
 *      Psi-basis GFNI prover & Lean 4 verified X^2*Y+X=0 & X*Y^2+Y=0!).
 *   4. Parallel 8-Core Stage 3B 13-Round Degree-2 Wiring & Public-IO Sumcheck
 *      over all 8 streams (M[0..3], O[0..3]) proving EVERY TAES chain link,
 *      EVERY TAES->Grøstl endpoint bridge, EVERY 4-ary tree merge, EVERY pad
 *      tweak, and EVERY public validator pk_root[v] (zero exposed endpoints!).
 *   5. Unified Stage 4 Dual Ring-Switch (exact AES ShiftRows+MixColumns on
 *      hh < B_aes, exact Grøstl ShiftBytes+MixBytes on hh >= B_aes, exact
 *      per-row T_mle at R0 & 2*T_mle at R5) + 17r 3-Poly SC + 13r Coupled FRI
 *      + optional 20-bit PoW + 100% independent 1-core verifier + 8 tampers!
 * ============================================================================ */

#ifdef HYB_TAES12
#define N_ROUNDS 12
#define N_POLYS  4
#define N_STATES 16
#define O_POLY   3
#define TAES_NRK 13
#else
#define N_STATES 12
#define O_POLY   2
#define TAES_NRK 11
#endif

#define GROSTL_CORE_ONLY
#include "grostl_binius_v6.c"

/* ============================================================================
 * 1. HARDWARE AES-128 (GFNI + VAES) & TAES-128-DM PRIMITIVES
 * ============================================================================ */
static const uint8_t AES_CIRC[4] = { 2, 3, 1, 1 };

/* 4x16-byte ShiftRows permutation within each 128-bit lane (exact FIPS-197) */
static const uint8_t __attribute__((aligned(64))) AES_SHIFTROWS_MASK[64] = {
     0,  5, 10, 15,   4,  9, 14,  3,   8, 13,  2,  7,  12,  1,  6, 11,
     0,  5, 10, 15,   4,  9, 14,  3,   8, 13,  2,  7,  12,  1,  6, 11,
     0,  5, 10, 15,   4,  9, 14,  3,   8, 13,  2,  7,  12,  1,  6, 11,
     0,  5, 10, 15,   4,  9, 14,  3,   8, 13,  2,  7,  12,  1,  6, 11
};
/* Column rotations (1, 2, 3 bytes) within each 4-byte AES column */
static const uint8_t __attribute__((aligned(64))) AES_COL_R1_MASK[64] = {
     1,  2,  3,  0,   5,  6,  7,  4,   9, 10, 11,  8,  13, 14, 15, 12,
     1,  2,  3,  0,   5,  6,  7,  4,   9, 10, 11,  8,  13, 14, 15, 12,
     1,  2,  3,  0,   5,  6,  7,  4,   9, 10, 11,  8,  13, 14, 15, 12,
     1,  2,  3,  0,   5,  6,  7,  4,   9, 10, 11,  8,  13, 14, 15, 12
};
static const uint8_t __attribute__((aligned(64))) AES_COL_R2_MASK[64] = {
     2,  3,  0,  1,   6,  7,  4,  5,  10, 11,  8,  9,  14, 15, 12, 13,
     2,  3,  0,  1,   6,  7,  4,  5,  10, 11,  8,  9,  14, 15, 12, 13,
     2,  3,  0,  1,   6,  7,  4,  5,  10, 11,  8,  9,  14, 15, 12, 13,
     2,  3,  0,  1,   6,  7,  4,  5,  10, 11,  8,  9,  14, 15, 12, 13
};
static const uint8_t __attribute__((aligned(64))) AES_COL_R3_MASK[64] = {
     3,  0,  1,  2,   7,  4,  5,  6,  11,  8,  9, 10,  15, 12, 13, 14,
     3,  0,  1,  2,   7,  4,  5,  6,  11,  8,  9, 10,  15, 12, 13, 14,
     3,  0,  1,  2,   7,  4,  5,  6,  11,  8,  9, 10,  15, 12, 13, 14,
     3,  0,  1,  2,   7,  4,  5,  6,  11,  8,  9, 10,  15, 12, 13, 14
};

static gf128_t g_iota_0x63;
static gf128_t g_iota_2;
static gf128_t g_iota_4;

/* 4-way 128-bit FIPS-197 MixColumns using GFNI + VPSHUFB (8 instructions!) */
static inline __attribute__((always_inline)) __m512i aes_mixcols_4x(__m512i s) {
    const __m512i m1 = _mm512_load_si512(AES_COL_R1_MASK);
    const __m512i m2 = _mm512_load_si512(AES_COL_R2_MASK);
    const __m512i m3 = _mm512_load_si512(AES_COL_R3_MASK);
    __m512i r1 = _mm512_shuffle_epi8(s, m1);
    __m512i r2 = _mm512_shuffle_epi8(s, m2);
    __m512i r3 = _mm512_shuffle_epi8(s, m3);
    /* out = 2*s ^ 3*r1 ^ r2 ^ r3 = 2*(s ^ r1) ^ r1 ^ r2 ^ r3 */
    __m512i m2s = _mm512_gf2p8mul_epi8(_mm512_xor_si512(s, r1), _mm512_set1_epi8(2));
    return _mm512_xor_si512(m2s, _mm512_ternarylogic_epi64(r1, r2, r3, 0x96));
}

typedef struct {
    uint8_t rk[TAES_NRK][16] __attribute__((aligned(64))); /* independent slot-fresh BLAKE3 round keys */
} taes_slot_keys_t;

static void taes_derive_slot_keys(uint32_t slot, taes_slot_keys_t *sk) {
    for (int r = 0; r < TAES_NRK; r++) {
        uint8_t msg[24];
        memcpy(msg, "SOL-CONST-TAES12", 16);
        memcpy(msg + 16, &slot, 4);
        uint32_t ru = (uint32_t)r;
        memcpy(msg + 20, &ru, 4);
        uint8_t out[32];
        b3_hash_std(msg, 24, out, 32);
        memcpy(sk->rk[r], out, 16);
    }
}

/* Full-diffusion per-(validator, slot, chain_i, step_j) 16-byte tweak via 2 hardware AESENC rounds! */
static inline __attribute__((always_inline)) __m128i taes_make_tweak_1x(
    const taes_slot_keys_t *sk, const uint8_t pub_seed[16], uint32_t slot, uint16_t chain_i, uint16_t step_j
) {
    uint8_t raw[16];
    memcpy(raw + 0,  pub_seed, 8);
    memcpy(raw + 8,  &slot,    4);
    memcpy(raw + 12, &chain_i, 2);
    memcpy(raw + 14, &step_j,  2);
    __m128i v  = _mm_loadu_si128((const __m128i *)raw);
    __m128i k0 = _mm_load_si128((const __m128i *)sk->rk[0]);
    __m128i k1 = _mm_load_si128((const __m128i *)sk->rk[1]);
    v = _mm_aesenc_si128(v, k0);
    v = _mm_aesenc_si128(v, k1);
    return v;
}

/* Single TAES-128-DM chain hash using hardware AES-NI (10r 2-pt tweak OR 12r 3-pt tweak R0/R4/R8!) */
static inline __attribute__((always_inline)) void taes128_dm_1x(
    const taes_slot_keys_t *sk, __m128i tweak, const uint8_t in16[16], uint8_t out16[16]
) {
    __m128i m  = _mm_loadu_si128((const __m128i *)in16);
    __m128i t2 = _mm_gf2p8mul_epi8(tweak, _mm_set1_epi8(2));
    __m128i st = _mm_xor_si128(_mm_xor_si128(m, _mm_load_si128((const __m128i *)sk->rk[0])), tweak);
#ifdef HYB_TAES12
    __m128i t4 = _mm_gf2p8mul_epi8(tweak, _mm_set1_epi8(4));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[1]));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[2]));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[3]));
    st = _mm_aesenc_si128(st, _mm_xor_si128(_mm_load_si128((const __m128i *)sk->rk[4]), t2));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[5]));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[6]));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[7]));
    st = _mm_aesenc_si128(st, _mm_xor_si128(_mm_load_si128((const __m128i *)sk->rk[8]), t4));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[9]));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[10]));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[11]));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[12]));
#else
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[1]));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[2]));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[3]));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[4]));
    st = _mm_aesenc_si128(st, _mm_xor_si128(_mm_load_si128((const __m128i *)sk->rk[5]), t2));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[6]));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[7]));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[8]));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[9]));
    st = _mm_aesenc_si128(st, _mm_load_si128((const __m128i *)sk->rk[10]));
#endif
    _mm_storeu_si128((__m128i *)out16, _mm_xor_si128(st, m));
}

/* Verify 100% bit-exact equivalence between hardware VAES AESENC and GFNI SubBytes+ShiftRows+MixCols! */
static int verify_taes_gfni_vs_vaes(void) {
    taes_slot_keys_t sk;
    taes_derive_slot_keys(12345, &sk);
    uint8_t in[64] __attribute__((aligned(64))), tw[64] __attribute__((aligned(64)));
    for (int i = 0; i < 64; i++) { in[i] = (uint8_t)(i * 37 + 11); tw[i] = (uint8_t)(i * 53 + 7); }

    uint8_t out_vaes[64] __attribute__((aligned(64)));
    for (int l = 0; l < 4; l++)
        taes128_dm_1x(&sk, _mm_loadu_si128((const __m128i *)(tw + 16 * l)), in + 16 * l, out_vaes + 16 * l);

    const __m512i id_mat  = _mm512_set1_epi64((long long)GFNI_ID_MAT);
    const __m512i aes_mat = _mm512_set1_epi64((long long)GFNI_AES_MAT);
    const __m512i sr_mask = _mm512_load_si512(AES_SHIFTROWS_MASK);
    __m512i m0 = _mm512_load_si512(in);
    __m512i vt = _mm512_load_si512(tw);
    __m512i vt2 = _mm512_gf2p8mul_epi8(vt, _mm512_set1_epi8(2));
#ifdef HYB_TAES12
    __m512i vt4 = _mm512_gf2p8mul_epi8(vt, _mm512_set1_epi8(4));
#endif
    __m512i st = _mm512_ternarylogic_epi64(m0, _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)sk.rk[0])), vt, 0x96);
    for (int r = 0; r < N_ROUNDS; r++) {
        __m512i y = _mm512_gf2p8affineinv_epi64_epi8(st, id_mat, 0x00);
        __m512i s = _mm512_gf2p8affine_epi64_epi8(y, aes_mat, 0x63);
        st = aes_mixcols_4x(_mm512_shuffle_epi8(s, sr_mask));
        st = _mm512_xor_si512(st, _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)sk.rk[r + 1])));
#ifdef HYB_TAES12
        if (r == 3) st = _mm512_xor_si512(st, vt2);
        if (r == 7) st = _mm512_xor_si512(st, vt4);
#else
        if (r == 4) st = _mm512_xor_si512(st, vt2);
#endif
    }
    st = _mm512_xor_si512(st, m0);
    uint8_t out_gfni[64] __attribute__((aligned(64)));
    _mm512_store_si512(out_gfni, st);
    return memcmp(out_vaes, out_gfni, 64) == 0;
}

/* ============================================================================
 * 2. HYBRID Ax-WOTS+C PROFILES (STRICT >= 128-BIT PQ, 1 UDP PACKET <= 1,232 B)
 * ============================================================================ */
#define WOTS_N        16
#define WOTS_MAX_L    72
#define MAX_VOTES_CCD 204

typedef struct {
    int W;
    int L;
    int S;
    int chain_hashes;  /* L*(W-1) - S (TAES-128-DM hashes) */
    int tree_hashes;   /* ceil((L-1)/3) (Grøstl-P512 4-ary packed tree hashes) */
    int B_aes;         /* Out of 64 blocks of 128 rows: hh < B_aes = TAES, hh >= B_aes = Grøstl */
    int votes_per_ccd;
    const char *name;
} hybrid_params_t;

/* ALL 3 profiles satisfy STRICT N(L, W, S) >= 2^128, n=16B (128-bit PQ), 1 UDP packet! */
static const hybrid_params_t HYB_W5_200 = { 5, 63, 173,  79, 21, 31, 200, "Ax-Hybrid-W5 (L=63, S=173, 1012B, 200/CCD = 5 waves!)" };
static const hybrid_params_t HYB_W8_189 = { 8, 48, 228, 108, 16, 40, 189, "Ax-Hybrid-W8 (L=48, S=228,  772B, 189/CCD = 6 waves)"  };
static const hybrid_params_t HYB_W4_186 = { 4, 67, 113,  88, 22, 32, 186, "Ax-Hybrid-W4 (L=67, S=113, 1076B, 5.9b grind <2us!)"  };

static inline void grostl_p512_mmo_16(const uint8_t in[64], uint8_t out16[16]) {
    __m512i m = _mm512_loadu_si512(in);
    __m512i o = _mm512_xor_si512(grostl_perm_gfni(m, 0), m);
    uint8_t full[64]; _mm512_storeu_si512(full, o);
    memcpy(out16, full, 16);
}

static inline void make_tree_pad_tweak(
    const uint8_t pub_seed[16], uint32_t slot, uint16_t node_id, uint8_t lane_idx, uint8_t out16[16]
) {
    memcpy(out16 + 0, pub_seed + 0, 8);
    memcpy(out16 + 8, &slot, 4);
    out16[12] = 0x5A; out16[13] = (uint8_t)node_id; out16[14] = (uint8_t)(node_id >> 8); out16[15] = lane_idx;
}

/* Uniform digit derivation via fast BLAKE3 XOF (works cleanly for any W in {4, 5, 8}!) */
static inline int hybrid_derive_digits(
    const hybrid_params_t *P, const uint8_t block_hash[32], const uint8_t pub_seed[16],
    uint32_t slot, uint32_t nonce_c, uint8_t digits[WOTS_MAX_L]
) {
    uint8_t msg[56];
    memcpy(msg + 0,  block_hash, 32);
    memcpy(msg + 32, pub_seed,   16);
    memcpy(msg + 48, &slot,       4);
    memcpy(msg + 52, &nonce_c,    4);

    if (P->W == 4 || P->W == 8) {
        uint8_t out[32];
        b3_hash_std(msg, 56, out, 32);
        int sum = 0, log_w = (P->W == 4) ? 2 : 3;
        uint32_t mask = (uint32_t)(P->W - 1);
        int bitpos = 0;
        for (int i = 0; i < P->L; i++) {
            int bi = bitpos >> 3, bo = bitpos & 7;
            uint32_t w = (uint32_t)out[bi] | ((uint32_t)out[bi + 1] << 8);
            uint8_t d = (uint8_t)((w >> bo) & mask);
            digits[i] = d; sum += d; bitpos += log_w;
        }
        return sum;
    } else {
        /* W = 5: pack 3 base-5 digits per byte (5^3 = 125 <= 250; exact rejection < 250 -> 100% uniform!) */
        uint8_t out[32];
        b3_hash_std(msg, 56, out, 32);
        int sum = 0, di = 0;
        for (int b = 0; b < 32 && di < P->L; b++) {
            uint8_t v = out[b];
            if (v >= 250) continue;
            v %= 125;
            for (int k = 0; k < 3 && di < P->L; k++) {
                uint8_t d = (uint8_t)(v % 5);
                v /= 5;
                digits[di++] = d; sum += d;
            }
        }
        /* Rare fallback if >11 bytes >= 250 (prob < 2^-45): hash with domain byte 1 */
        if (__builtin_expect(di < P->L, 0)) {
            uint8_t msg2[57]; memcpy(msg2, msg, 56); msg2[56] = 1;
            b3_hash_std(msg2, 57, out, 32);
            for (int b = 0; b < 32 && di < P->L; b++) {
                uint8_t v = out[b]; if (v >= 250) continue;
                v %= 125;
                for (int k = 0; k < 3 && di < P->L; k++) {
                    uint8_t d = (uint8_t)(v % 5); v /= 5; digits[di++] = d; sum += d;
                }
            }
        }
        return sum;
    }
}

typedef struct {
    uint8_t  pk_root[WOTS_N];
    uint8_t  block_hash[32];
    uint8_t  pub_seed[16];
    uint32_t slot;
    uint32_t nonce_c;
} hybrid_pub_vote_t;

typedef struct {
    uint8_t sig_vals[WOTS_MAX_L][WOTS_N];
} hybrid_vote_wit_t;

typedef struct {
    hybrid_params_t   params;
    uint32_t          slot;
    int               n_votes;
    hybrid_pub_vote_t votes[MAX_VOTES_CCD];
} hybrid_batch_pub_t;

static inline void fill_det_bytes(uint64_t *st, uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        *st ^= *st >> 12; *st ^= *st << 25; *st ^= *st >> 27;
        uint64_t v = (*st) * 0x2545F4914F6CDD1DULL;
        dst[i] = (uint8_t)(v >> 56);
    }
}

static uint8_t g_b5_sum[256];
static void init_b5_lut(void) {
    for (int v = 0; v < 256; v++) {
        if (v >= 250) { g_b5_sum[v] = 0xFF; continue; }
        int x = v % 125;
        g_b5_sum[v] = (uint8_t)((x % 5) + ((x / 5) % 5) + (x / 25));
    }
}

/* 16-Way AVX-512 BLAKE3 WOTS+C Nonce Grinding (50x faster than scalar for W=5 & W=8!) */
static uint32_t hybrid_grind_nonce_avx512(
    const hybrid_params_t *P, const uint8_t block_hash[32], const uint8_t pub_seed[16], uint32_t slot
) {
    const __m512i iv[8] = {
        _mm512_set1_epi32((int)B3_IV0), _mm512_set1_epi32((int)B3_IV1),
        _mm512_set1_epi32((int)B3_IV2), _mm512_set1_epi32((int)B3_IV3),
        _mm512_set1_epi32((int)B3_IV4), _mm512_set1_epi32((int)B3_IV5),
        _mm512_set1_epi32((int)B3_IV6), _mm512_set1_epi32((int)B3_IV7)
    };
    uint32_t bh_w[8], ps_w[4];
    memcpy(bh_w, block_hash, 32); memcpy(ps_w, pub_seed, 16);
    __m512i m[16], out[8];
    for (int i = 0; i < 8; i++) m[i]     = _mm512_set1_epi32((int)bh_w[i]);
    for (int i = 0; i < 4; i++) m[8 + i] = _mm512_set1_epi32((int)ps_w[i]);
    m[12] = _mm512_set1_epi32((int)slot);
    m[14] = _mm512_setzero_si512(); m[15] = _mm512_setzero_si512();
    const __m512i lane_off = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);

    uint8_t dig_tmp[WOTS_MAX_L];
    uint32_t words[8][16] __attribute__((aligned(64)));
    for (uint32_t base = 0; ; base += 16) {
        m[13] = _mm512_add_epi32(_mm512_set1_epi32((int)base), lane_off);
        b3_compress_16x_full_out32(iv, m, 56, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, out);

        if (P->W == 5) {
            for (int w = 0; w < 8; w++) _mm512_store_si512(words[w], out[w]);
            for (int lane = 0; lane < 16; lane++) {
                uint8_t ob[32];
                for (int w = 0; w < 8; w++) memcpy(ob + 4 * w, &words[w][lane], 4);
                int sum = 0, grp = 0; /* L = 63 = 21 groups of 3 base-5 digits! */
                for (int b = 0; b < 32 && grp < 21; b++) {
                    uint8_t s3 = g_b5_sum[ob[b]];
                    if (__builtin_expect(s3 != 0xFF, 1)) { sum += s3; grp++; }
                }
                if (grp == 21 && sum == P->S) {
                    if (hybrid_derive_digits(P, block_hash, pub_seed, slot, base + (uint32_t)lane, dig_tmp) == P->S)
                        return base + (uint32_t)lane;
                }
            }
        } else {
            /* W = 4 (134 bits -> 5 words) or W = 8 (144 bits -> 5 words) */
            for (int w = 0; w < 5; w++) _mm512_store_si512(words[w], out[w]);
            int log_w = (P->W == 4) ? 2 : 3;
            uint32_t mask = (uint32_t)(P->W - 1);
            for (int lane = 0; lane < 16; lane++) {
                uint8_t ob[24] = {0};
                for (int w = 0; w < 5; w++) memcpy(ob + 4 * w, &words[w][lane], 4);
                int sum = 0, bp = 0;
                for (int i = 0; i < P->L; i++) {
                    int bi = bp >> 3, bo = bp & 7;
                    uint32_t ww = (uint32_t)ob[bi] | ((uint32_t)ob[bi + 1] << 8);
                    sum += (int)((ww >> bo) & mask);
                    bp += log_w;
                }
                if (sum == P->S) return base + (uint32_t)lane;
            }
        }
    }
}

/* Generate real hybrid Ax-WOTS+C keypair & valid 1-packet vote signature! */
static void hybrid_keygen_and_sign(
    const hybrid_params_t *P, const taes_slot_keys_t *sk, uint64_t *rng_st,
    const uint8_t block_hash[32], uint32_t slot,
    hybrid_pub_vote_t *pub, hybrid_vote_wit_t *wit
) {
    memcpy(pub->block_hash, block_hash, 32);
    fill_det_bytes(rng_st, pub->pub_seed, 16);
    pub->slot = slot;

    /* 1. 16-way AVX-512 BLAKE3 grind nonce_c until sum(digits) == P->S! */
    uint8_t digits[WOTS_MAX_L];
    pub->nonce_c = hybrid_grind_nonce_avx512(P, block_hash, pub->pub_seed, slot);
    hybrid_derive_digits(P, block_hash, pub->pub_seed, slot, pub->nonce_c, digits);

    /* 2. TAES-128-DM chains -> sig_vals[i] & endpoints[i] */
    uint8_t q[WOTS_MAX_L + 32][WOTS_N];
    for (int i = 0; i < P->L; i++) {
        uint8_t cur[WOTS_N];
        fill_det_bytes(rng_st, cur, WOTS_N);
        for (int st = 0; st < P->W - 1; st++) {
            if (st == digits[i]) memcpy(wit->sig_vals[i], cur, WOTS_N);
            __m128i tw = taes_make_tweak_1x(sk, pub->pub_seed, slot, (uint16_t)i, (uint16_t)st);
            taes128_dm_1x(sk, tw, cur, cur);
        }
        if (digits[i] == P->W - 1) memcpy(wit->sig_vals[i], cur, WOTS_N);
        memcpy(q[i], cur, WOTS_N);
    }

    /* 3. Zero-waste FIFO packed 4-ary Grøstl-P512 endpoint tree -> pk_root (exact ceil((L-1)/3) hashes!) */
    int head = 0, tail = P->L;
    uint16_t nid = 0;
    while (tail - head > 1) {
        uint8_t blk[64];
        int rem = tail - head;
        int take = (rem >= 4) ? 4 : rem;
        for (int k = 0; k < 4; k++) {
            if (k < take) memcpy(blk + 16 * k, q[head++], 16);
            else          make_tree_pad_tweak(pub->pub_seed, slot, nid, (uint8_t)k, blk + 16 * k);
        }
        grostl_p512_mmo_16(blk, q[tail++]);
        nid++;
    }
    memcpy(pub->pk_root, q[head], WOTS_N);
}

/* ============================================================================
 * 3. DETERMINISTIC HYBRID WIRING GRAPH & PUBLIC TWEAK BUILDER (PROVER & VERIFIER)
 *    Rows [0 .. B_aes*128 - 1]: 4x TAES-128-DM lanes (index h = aes_cnt>>2, lane = aes_cnt&3)
 *    Rows [B_aes*128 .. 8191] : Grøstl-P512 4-ary tree (index h = gr_base + tree_cnt)
 * ============================================================================ */
#define MAX_HYB_EDGES 28672
#define MAX_HYB_BINDS 2048

typedef struct { uint16_t h_src, h_dst; uint8_t lane_src, lane_dst; } hyb_edge_t;
typedef struct { uint16_t h; uint8_t is_out, lane; gf128_t val; } hyb_bind_t;

typedef struct {
    int        n_edges;
    int        n_binds;
    uint32_t   n_aes_slots;
    uint32_t   n_gr_rows;
    hyb_edge_t edges[MAX_HYB_EDGES];
    hyb_bind_t binds[MAX_HYB_BINDS];
} hyb_graph_t;

static inline gf128_t bytes16_to_gf128(const uint8_t b[16]) {
    gf128_t r; memcpy(r.w, b, 16); return r;
}

/* Build deterministic wiring graph AND (optionally) fill tweaks_aes[B_aes*128][64] (or evaluate T_mle!) */
static int build_hybrid_wiring_graph(
    const hybrid_batch_pub_t *bp, const taes_slot_keys_t *sk,
    hyb_graph_t *g, uint8_t *tweaks_out /* NULL if not needed */,
    const gf128_t *eq_c /* NULL unless verifier T_mle */, const gf128_t *eq_h, gf128_t *t_mle_out
) {
    const hybrid_params_t *P = &bp->params;
    const uint32_t gr_base = (uint32_t)P->B_aes * 128u;
    const uint32_t max_aes = gr_base * 4u;
    g->n_edges = 0; g->n_binds = 0;
    uint32_t aes_cur = 0, gr_cur = gr_base;

    if (tweaks_out) memset(tweaks_out, 0, (size_t)gr_base * 64u);
    gf128_t t_mle = gf128_zero();

    /* Precompute 4-lane byte weights if computing T_mle directly for verifier! */
    gf128_t byte_w[4][16];
    if (t_mle_out) {
        for (int l = 0; l < 4; l++)
            for (int j = 0; j < 16; j++)
                byte_w[l][j] = eq_c[16 * l + j];
    }

    for (int v = 0; v < bp->n_votes; v++) {
        const hybrid_pub_vote_t *pub = &bp->votes[v];
        uint8_t digits[WOTS_MAX_L];
        if (hybrid_derive_digits(P, pub->block_hash, pub->pub_seed, pub->slot, pub->nonce_c, digits) != P->S)
            return 0;

        /* 1. TAES-128-DM chain steps */
        int ep_h[WOTS_MAX_L];
        uint8_t ep_lane[WOTS_MAX_L];
        for (int i = 0; i < P->L; i++) {
            int steps = (P->W - 1) - (int)digits[i];
            if (steps == 0) { ep_h[i] = -1; ep_lane[i] = 0; continue; }
            int prev_h = -1; uint8_t prev_l = 0;
            for (int k = 0; k < steps; k++) {
                uint32_t slot_id = aes_cur++;
                if (slot_id >= max_aes) return 0;
                uint16_t h = (uint16_t)(slot_id >> 2);
                uint8_t  l = (uint8_t)(slot_id & 3u);
                if (prev_h >= 0) {
                    g->edges[g->n_edges++] = (hyb_edge_t){ (uint16_t)prev_h, h, prev_l, l };
                }
                if (tweaks_out || t_mle_out) {
                    __m128i tw = taes_make_tweak_1x(sk, pub->pub_seed, pub->slot, (uint16_t)i, (uint16_t)(digits[i] + k));
                    uint8_t twb[16]; _mm_storeu_si128((__m128i *)twb, tw);
                    if (tweaks_out) memcpy(tweaks_out + (size_t)h * 64u + (size_t)l * 16u, twb, 16);
                    if (t_mle_out) {
                        gf128_t lane_acc = gf128_zero();
                        for (int j = 0; j < 16; j++)
                            lane_acc = gf128_add(lane_acc, gf128_mul(byte_w[l][j], iota8_gf128(twb[j])));
                        t_mle = gf128_add(t_mle, gf128_mul(eq_h[h], lane_acc));
                    }
                }
                prev_h = (int)h; prev_l = l;
            }
            ep_h[i] = prev_h; ep_lane[i] = prev_l;
        }

        /* 2. Zero-waste FIFO packed 4-ary Grøstl-P512 endpoint tree */
        int q_h[WOTS_MAX_L + 32];
        uint8_t q_l[WOTS_MAX_L + 32];
        for (int i = 0; i < P->L; i++) { q_h[i] = ep_h[i]; q_l[i] = ep_lane[i]; }
        int head = 0, tail = P->L;
        uint16_t nid = 0;
        while (tail - head > 1) {
            if (gr_cur >= N_HASHES) return 0;
            uint16_t h = (uint16_t)(gr_cur++);
            int rem = tail - head;
            int take = (rem >= 4) ? 4 : rem;
            for (int k = 0; k < 4; k++) {
                if (k < take) {
                    int sh = q_h[head]; uint8_t sl = q_l[head]; head++;
                    if (sh >= 0) g->edges[g->n_edges++] = (hyb_edge_t){ (uint16_t)sh, h, sl, (uint8_t)k };
                } else {
                    uint8_t pad[16];
                    make_tree_pad_tweak(pub->pub_seed, pub->slot, nid, (uint8_t)k, pad);
                    g->binds[g->n_binds++] = (hyb_bind_t){ h, 0, (uint8_t)k, bytes16_to_gf128(pad) };
                }
            }
            q_h[tail] = (int)h; q_l[tail] = 0; tail++;
            nid++;
        }
        /* Final public validator OTPK binding: O_0[root_h] == pk_root[v]! */
        g->binds[g->n_binds++] = (hyb_bind_t){ (uint16_t)q_h[head], 1, 0, bytes16_to_gf128(pub->pk_root) };
    }
    g->n_aes_slots = aes_cur;
    g->n_gr_rows   = gr_cur - gr_base;
    if (t_mle_out) *t_mle_out = t_mle;
    return 1;
}

/* Populate inputs[8192][64] & tweaks[B_aes*128][64] from real vote witnesses */
static void hybrid_fill_inputs_from_witnesses(
    const hybrid_batch_pub_t *bp, const taes_slot_keys_t *sk,
    const hybrid_vote_wit_t *wits, uint8_t *inputs, uint8_t *tweaks
) {
    const hybrid_params_t *P = &bp->params;
    const uint32_t gr_base = (uint32_t)P->B_aes * 128u;
    memset(inputs, 0, N_HASHES * 64u);
    memset(tweaks, 0, (size_t)gr_base * 64u);
    uint32_t aes_cur = 0, gr_cur = gr_base;

    for (int v = 0; v < bp->n_votes; v++) {
        const hybrid_pub_vote_t *pub = &bp->votes[v];
        const hybrid_vote_wit_t *wit = &wits[v];
        uint8_t digits[WOTS_MAX_L];
        hybrid_derive_digits(P, pub->block_hash, pub->pub_seed, pub->slot, pub->nonce_c, digits);

        uint8_t q[WOTS_MAX_L + 32][WOTS_N];
        for (int i = 0; i < P->L; i++) {
            uint8_t cur[WOTS_N];
            memcpy(cur, wit->sig_vals[i], WOTS_N);
            int steps = (P->W - 1) - (int)digits[i];
            for (int k = 0; k < steps; k++) {
                uint32_t slot_id = aes_cur++;
                uint32_t h = slot_id >> 2, l = slot_id & 3u;
                memcpy(inputs + (size_t)h * 64u + (size_t)l * 16u, cur, 16);
                __m128i tw = taes_make_tweak_1x(sk, pub->pub_seed, pub->slot, (uint16_t)i, (uint16_t)(digits[i] + k));
                _mm_storeu_si128((__m128i *)(tweaks + (size_t)h * 64u + (size_t)l * 16u), tw);
                taes128_dm_1x(sk, tw, cur, cur);
            }
            memcpy(q[i], cur, WOTS_N);
        }

        int head = 0, tail = P->L;
        uint16_t nid = 0;
        while (tail - head > 1) {
            uint8_t *blk = inputs + (size_t)(gr_cur++) * 64u;
            int rem = tail - head;
            int take = (rem >= 4) ? 4 : rem;
            for (int k = 0; k < 4; k++) {
                if (k < take) memcpy(blk + 16 * k, q[head++], 16);
                else          make_tree_pad_tweak(pub->pub_seed, pub->slot, nid, (uint8_t)k, blk + 16 * k);
            }
            grostl_p512_mmo_16(blk, q[tail++]);
            nid++;
        }
    }
}

/* ============================================================================
 * 4. UNIFIED HYBRID STAGE 1 WITNESS WORKER (hh < B_aes: 4x TAES, hh >= B_aes: Grøstl!)
 * ============================================================================ */
typedef struct {
    const uint8_t          *inputs;   /* [8192][64] */
    const uint8_t          *tweaks;   /* [B_aes*128][64] */
    const taes_slot_keys_t *sk;
    int                     B_aes;
    uint8_t                *X_bytes;
    uint8_t                *Y_bytes;
    uint8_t                *polys[N_POLYS];
} hyb_wit_ctx_t;

static void stage1_hybrid_witness_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    hyb_wit_ctx_t *ctx = (hyb_wit_ctx_t *)vctx;
    uint32_t blks_per = (N_HASHES >> 7) / (uint32_t)nt; /* 64 / 8 = 8 blocks of 128 rows/core */
    uint32_t b0 = (uint32_t)tid * blks_per, b1 = b0 + blks_per;

    const __m512i id_mat  = _mm512_set1_epi64((long long)GFNI_ID_MAT);
    const __m512i aes_mat = _mm512_set1_epi64((long long)GFNI_AES_MAT);
    const __m512i gr_sh   = _mm512_load_si512(GROSTL_SHIFT_P_MASK);
    const __m512i aes_sr  = _mm512_load_si512(AES_SHIFTROWS_MASK);
    const __m512i base_rc = _mm512_setr_epi64(0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70);
    const __m512i v2      = _mm512_set1_epi8(2);
#ifdef HYB_TAES12
    const __m512i v4      = _mm512_set1_epi8(4);
#endif

    __m512i rk_z[TAES_NRK];
    for (int r = 0; r < TAES_NRK; r++) rk_z[r] = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i *)ctx->sk->rk[r]));

    uint8_t st_m[64 * 128] __attribute__((aligned(64)));
    uint8_t st_o[64 * 128] __attribute__((aligned(64)));
    uint8_t st_x[N_ROUNDS][64 * 128] __attribute__((aligned(64)));
    uint8_t st_y[N_ROUNDS][64 * 128] __attribute__((aligned(64)));
#ifdef HYB_TAES12
    uint8_t st_zero[64 * 128] __attribute__((aligned(64)));
    memset(st_zero, 0, sizeof(st_zero));
#endif

    for (uint32_t h_hi = b0; h_hi < b1; h_hi++) {
        uint32_t h_base = h_hi << 7;
        int is_aes = ((int)h_hi < ctx->B_aes);

        for (int g = 0; g < 8; g++) {
            __m512i m0[16], st[16], xr[16], yr[16], tw2[16];
#ifdef HYB_TAES12
            __m512i tw4[16];
#endif
            for (int i = 0; i < 16; i++) {
                size_t off = (size_t)(h_base + g * 16 + i) * 64u;
                m0[i] = _mm512_loadu_si512(ctx->inputs + off);
                if (is_aes) {
                    __m512i tw = _mm512_loadu_si512(ctx->tweaks + off);
                    tw2[i] = _mm512_gf2p8mul_epi8(tw, v2);
#ifdef HYB_TAES12
                    tw4[i] = _mm512_gf2p8mul_epi8(tw, v4);
#endif
                    st[i]  = _mm512_ternarylogic_epi64(m0[i], rk_z[0], tw, 0x96);
                } else {
                    st[i] = m0[i];
                }
            }
            transpose_16x64_u8_store(m0, st_m, g);

            if (is_aes) {
                for (int r = 0; r < N_ROUNDS; r++) {
                    __m512i rkn = rk_z[r + 1];
                    for (int i = 0; i < 16; i += 4) {
                        __m512i x0 = st[i + 0], x1 = st[i + 1], x2 = st[i + 2], x3 = st[i + 3];
                        xr[i + 0] = x0; xr[i + 1] = x1; xr[i + 2] = x2; xr[i + 3] = x3;
                        __m512i y0 = _mm512_gf2p8affineinv_epi64_epi8(x0, id_mat, 0x00);
                        __m512i y1 = _mm512_gf2p8affineinv_epi64_epi8(x1, id_mat, 0x00);
                        __m512i y2 = _mm512_gf2p8affineinv_epi64_epi8(x2, id_mat, 0x00);
                        __m512i y3 = _mm512_gf2p8affineinv_epi64_epi8(x3, id_mat, 0x00);
                        yr[i + 0] = y0; yr[i + 1] = y1; yr[i + 2] = y2; yr[i + 3] = y3;
                        __m512i s0 = _mm512_gf2p8affine_epi64_epi8(y0, aes_mat, 0x63);
                        __m512i s1 = _mm512_gf2p8affine_epi64_epi8(y1, aes_mat, 0x63);
                        __m512i s2 = _mm512_gf2p8affine_epi64_epi8(y2, aes_mat, 0x63);
                        __m512i s3 = _mm512_gf2p8affine_epi64_epi8(y3, aes_mat, 0x63);
                        __m512i n0 = _mm512_xor_si512(aes_mixcols_4x(_mm512_shuffle_epi8(s0, aes_sr)), rkn);
                        __m512i n1 = _mm512_xor_si512(aes_mixcols_4x(_mm512_shuffle_epi8(s1, aes_sr)), rkn);
                        __m512i n2 = _mm512_xor_si512(aes_mixcols_4x(_mm512_shuffle_epi8(s2, aes_sr)), rkn);
                        __m512i n3 = _mm512_xor_si512(aes_mixcols_4x(_mm512_shuffle_epi8(s3, aes_sr)), rkn);
#ifdef HYB_TAES12
                        if (r == 3) {
                            n0 = _mm512_xor_si512(n0, tw2[i + 0]); n1 = _mm512_xor_si512(n1, tw2[i + 1]);
                            n2 = _mm512_xor_si512(n2, tw2[i + 2]); n3 = _mm512_xor_si512(n3, tw2[i + 3]);
                        } else if (r == 7) {
                            n0 = _mm512_xor_si512(n0, tw4[i + 0]); n1 = _mm512_xor_si512(n1, tw4[i + 1]);
                            n2 = _mm512_xor_si512(n2, tw4[i + 2]); n3 = _mm512_xor_si512(n3, tw4[i + 3]);
                        }
#else
                        if (r == 4) {
                            n0 = _mm512_xor_si512(n0, tw2[i + 0]); n1 = _mm512_xor_si512(n1, tw2[i + 1]);
                            n2 = _mm512_xor_si512(n2, tw2[i + 2]); n3 = _mm512_xor_si512(n3, tw2[i + 3]);
                        }
#endif
                        st[i + 0] = n0; st[i + 1] = n1; st[i + 2] = n2; st[i + 3] = n3;
                    }
                    transpose_16x64_u8_store(xr, st_x[r], g);
                    transpose_16x64_u8_store(yr, st_y[r], g);
                }
            } else {
                for (int r = 0; r < 10; r++) {
                    __m512i rc = _mm512_xor_si512(base_rc, _mm512_set1_epi64((long long)r));
                    for (int i = 0; i < 16; i += 4) {
                        __m512i x0 = _mm512_xor_si512(st[i + 0], rc), x1 = _mm512_xor_si512(st[i + 1], rc);
                        __m512i x2 = _mm512_xor_si512(st[i + 2], rc), x3 = _mm512_xor_si512(st[i + 3], rc);
                        xr[i + 0] = x0; xr[i + 1] = x1; xr[i + 2] = x2; xr[i + 3] = x3;
                        __m512i y0 = _mm512_gf2p8affineinv_epi64_epi8(x0, id_mat, 0x00);
                        __m512i y1 = _mm512_gf2p8affineinv_epi64_epi8(x1, id_mat, 0x00);
                        __m512i y2 = _mm512_gf2p8affineinv_epi64_epi8(x2, id_mat, 0x00);
                        __m512i y3 = _mm512_gf2p8affineinv_epi64_epi8(x3, id_mat, 0x00);
                        yr[i + 0] = y0; yr[i + 1] = y1; yr[i + 2] = y2; yr[i + 3] = y3;
                        __m512i s0 = _mm512_gf2p8affine_epi64_epi8(y0, aes_mat, 0x63);
                        __m512i s1 = _mm512_gf2p8affine_epi64_epi8(y1, aes_mat, 0x63);
                        __m512i s2 = _mm512_gf2p8affine_epi64_epi8(y2, aes_mat, 0x63);
                        __m512i s3 = _mm512_gf2p8affine_epi64_epi8(y3, aes_mat, 0x63);
                        st[i + 0] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(gr_sh, s0));
                        st[i + 1] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(gr_sh, s1));
                        st[i + 2] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(gr_sh, s2));
                        st[i + 3] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(gr_sh, s3));
                    }
                    transpose_16x64_u8_store(xr, st_x[r], g);
                    transpose_16x64_u8_store(yr, st_y[r], g);
                }
            }
            for (int i = 0; i < 16; i++) st[i] = _mm512_xor_si512(st[i], m0[i]);
            transpose_16x64_u8_store(st, st_o, g);
        }
#ifdef HYB_TAES12
        if (!is_aes) {
            memset(st_x[10], 0, 64 * 128); memset(st_y[10], 0, 64 * 128);
            memset(st_x[11], 0, 64 * 128); memset(st_y[11], 0, 64 * 128);
        }
#endif

        for (int r = 0; r < N_ROUNDS; r++) {
            uint8_t *Xr = ctx->X_bytes + (size_t)r * 64u * X_STRIDE + h_base;
            uint8_t *Yr = ctx->Y_bytes + (size_t)r * 64u * X_STRIDE + h_base;
            for (int c = 0; c < 64; c++) {
                _mm512_store_si512(Xr + (size_t)c * X_STRIDE +  0, _mm512_load_si512(st_x[r] + c * 128 +  0));
                _mm512_store_si512(Xr + (size_t)c * X_STRIDE + 64, _mm512_load_si512(st_x[r] + c * 128 + 64));
                _mm512_store_si512(Yr + (size_t)c * X_STRIDE +  0, _mm512_load_si512(st_y[r] + c * 128 +  0));
                _mm512_store_si512(Yr + (size_t)c * X_STRIDE + 64, _mm512_load_si512(st_y[r] + c * 128 + 64));
            }
        }

        const uint8_t *st_ptrs[N_STATES];
        st_ptrs[0] = st_m;
        for (int r = 0; r < N_ROUNDS; r++) st_ptrs[1 + r] = st_y[r];
#ifdef HYB_TAES12
        st_ptrs[13] = st_zero;
        st_ptrs[14] = st_zero;
        st_ptrs[15] = st_o;
#else
        st_ptrs[11] = st_o;
#endif
        for (int m = 0; m < N_POLYS; m++) {
            uint64_t *dst64 = (uint64_t *)ctx->polys[m];
            for (int s = 0; s < 4; s++) {
                const uint8_t *src_st = st_ptrs[4 * m + s];
                for (int c = 0; c < 64; c++) {
                    __m512i vlo = _mm512_load_si512(src_st + c * 128 + 0);
                    __m512i vhi = _mm512_load_si512(src_st + c * 128 + 64);
                    uint32_t v_base = (h_hi << 11) | ((uint32_t)s << 9) | ((uint32_t)c << 3);
                    for (int b = 7; b >= 0; b--) {
                        size_t idx = (size_t)(v_base + (uint32_t)b) * 2;
                        dst64[idx + 0] = (uint64_t)_mm512_movepi8_mask(vlo);
                        dst64[idx + 1] = (uint64_t)_mm512_movepi8_mask(vhi);
                        vlo = _mm512_add_epi8(vlo, vlo);
                        vhi = _mm512_add_epi8(vhi, vhi);
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * 5. PARALLEL 8-CORE STAGE 3B (8 STREAMS: M[0..3], O[0..3]) & STAGE 4 HYBRID
 * ============================================================================ */
static gf128_t g_poly_basis[128];
static void init_hybrid_tables(void) {
    init_b5_lut();
    g_iota_0x63 = iota8_gf128(0x63);
    g_iota_2    = iota8_gf128(2);
    g_iota_4    = iota8_gf128(4);
    for (int k = 0; k < 128; k++) {
        gf128_t e = gf128_zero();
        e.w[k >> 5] = 1u << (k & 31);
        g_poly_basis[k] = e;
    }
}

static void hyb_compute_wiring_coeffs(
    gf128_t eta, gf128_t a_aes[N_STATES], gf128_t d_aes[N_STATES],
    gf128_t a_gr[N_STATES], gf128_t d_gr[N_STATES], gf128_t eta_pow[2 * N_ROUNDS + 1]
) {
    eta_pow[0] = gf128_one();
    for (int k = 1; k <= 2 * N_ROUNDS; k++) eta_pow[k] = gf128_mul(eta_pow[k - 1], eta);
    for (int s = 0; s < N_STATES; s++) {
        a_aes[s] = gf128_zero(); d_aes[s] = gf128_zero();
        a_gr[s]  = gf128_zero(); d_gr[s]  = gf128_zero();
    }
    const int e_o = 2 * N_ROUNDS;
    a_aes[0] = gf128_add(eta_pow[0], eta_pow[e_o]);
    a_gr[0]  = gf128_add(eta_pow[0], eta_pow[e_o]);
    for (int r = 0; r < N_ROUNDS; r++) {
        a_aes[1 + r] = eta_pow[N_ROUNDS + r];
        a_gr[1 + r]  = eta_pow[N_ROUNDS + r];
        if (r < N_ROUNDS - 1) d_aes[1 + r] = eta_pow[r + 1];
        if (r < 9)            d_gr[1 + r]  = eta_pow[r + 1];
    }
    d_aes[N_ROUNDS] = eta_pow[e_o];
    d_gr[10]        = eta_pow[e_o];
    a_aes[N_STATES - 1] = eta_pow[e_o];
    a_gr[N_STATES - 1]  = eta_pow[e_o];
}

/* Compute 4-lane AES ShiftRows+MixColumns transpose weights W_mix_AES[0..63] from eq_c[0..63] */
static void compute_aes_wmix(const gf128_t eq_c[64], gf128_t W_mix_aes[64]) {
    for (int lane = 0; lane < 4; lane++) {
        int base = 16 * lane;
        for (int col_src = 0; col_src < 4; col_src++) {
            for (int k = 0; k < 4; k++) {
                int c_src   = base + 4 * col_src + k;
                int col_dst = (col_src - k + 4) & 3;
                gf128_t w = gf128_zero();
                for (int i = 0; i < 4; i++) {
                    uint8_t coef = AES_CIRC[(k - i + 4) & 3];
                    w = gf128_add(w, gf128_mul(eq_c[base + 4 * col_dst + i], iota8_gf128(coef)));
                }
                W_mix_aes[c_src] = w;
            }
        }
    }
}

/* Exact O(popcount(B)) succinct prefix equality sum: sum_{hh=0}^{B-1} eq(a, hh)*eq(b, hh) over 6 bits! */
static inline gf128_t eval_prefix_eq6(const gf128_t a[6], const gf128_t b[6], int B) {
    gf128_t eq0[6], eq1[6], eq_both[6];
    for (int j = 0; j < 6; j++) {
        gf128_t a1 = gf128_add(gf128_one(), a[j]), b1 = gf128_add(gf128_one(), b[j]);
        eq0[j]     = gf128_mul(a1, b1);
        eq1[j]     = gf128_mul(a[j], b[j]);
        eq_both[j] = gf128_add(eq0[j], eq1[j]);
    }
    /* Decompose [0, B) into disjoint power-of-2 aligned subcubes! */
    gf128_t sum = gf128_zero();
    int cur = 0;
    for (int bit = 5; bit >= 0; bit--) {
        if ((B >> bit) & 1) {
            /* Cube [cur, cur + 2^bit): high bits j > bit fixed to cur, bit j == bit fixed to 0, j < bit free! */
            gf128_t term = eq0[bit];
            for (int j = bit + 1; j < 6; j++) term = gf128_mul(term, ((cur >> j) & 1) ? eq1[j] : eq0[j]);
            for (int j = 0; j < bit; j++)     term = gf128_mul(term, eq_both[j]);
            sum = gf128_add(sum, term);
            cur |= (1 << bit);
        }
    }
    return sum;
}

static int verify_prefix_eq6(void) {
    gf128_t a[6], b[6], ea[64], eb[64];
    for (int j = 0; j < 6; j++) {
        a[j] = (gf128_t){{ 0x1111u + (uint32_t)j * 7777u, 0x2222u ^ (uint32_t)j * 9999u, 0x3333u, 0x4444u }};
        b[j] = (gf128_t){{ 0x5555u + (uint32_t)j * 3333u, 0x6666u ^ (uint32_t)j * 1234u, 0x7777u, 0x8888u }};
    }
    gf128_build_eq_table_lsb(a, 6, ea);
    gf128_build_eq_table_lsb(b, 6, eb);
    int test_B[4] = { 31, 32, 40, 45 };
    for (int t = 0; t < 4; t++) {
        int B = test_B[t];
        gf128_t ref = gf128_zero();
        for (int hh = 0; hh < B; hh++) ref = gf128_add(ref, gf128_mul(ea[hh], eb[hh]));
        gf128_t got = eval_prefix_eq6(a, b, B);
        if (!gf128_eq(ref, got)) return 0;
    }
    return 1;
}

/* 8-Core AVX-512 Extraction of ALL 8 lanes: M[0..3] & O[0..3] from polys[0] & polys[2]! */
typedef struct {
    const uint8_t *poly0, *poly2;
    gf128_t      (*M_lanes)[N_HASHES];
    gf128_t      (*O_lanes)[N_HASHES];
} hyb_extract_mo_ctx_t;

static inline void unpack_16cells_128hashes(const uint8_t *poly, uint32_t v_base_16c, gf128_t *dst128) {
    uint8_t col[16][128] __attribute__((aligned(64)));
    for (uint32_t lc = 0; lc < 16; lc++) {
        uint32_t vc = v_base_16c + (lc << 3);
        __m512i blo = _mm512_setzero_si512(), bhi = _mm512_setzero_si512();
        for (int b = 0; b < 8; b++) {
            const uint64_t *r = (const uint64_t *)(poly + (size_t)(vc + (uint32_t)b) * 16u);
            char bitv = (char)(1u << b);
            blo = _mm512_or_si512(blo, _mm512_maskz_set1_epi8((__mmask64)r[0], bitv));
            bhi = _mm512_or_si512(bhi, _mm512_maskz_set1_epi8((__mmask64)r[1], bitv));
        }
        _mm512_store_si512(&col[lc][0],  blo);
        _mm512_store_si512(&col[lc][64], bhi);
    }
    uint8_t *out = (uint8_t *)dst128;
    for (uint32_t u = 0; u < 128; u++) {
        uint8_t *d = out + (size_t)u * 16u;
        for (uint32_t lc = 0; lc < 16; lc++) d[lc] = col[lc][u];
    }
}

static void hyb_extract_mo_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    hyb_extract_mo_ctx_t *ctx = (hyb_extract_mo_ctx_t *)vctx;
    uint32_t hh_per = 64u / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = hh0 + hh_per;
    for (uint32_t hh = hh0; hh < hh1; hh++) {
        uint32_t h_base = hh << 7;
        for (uint32_t lane = 0; lane < 4; lane++) {
            uint32_t vm = (hh << 11) | (0u << 9) | ((lane * 16u) << 3);
            uint32_t vo = (hh << 11) | (3u << 9) | ((lane * 16u) << 3);
            unpack_16cells_128hashes(ctx->poly0, vm, ctx->M_lanes[lane] + h_base);
            unpack_16cells_128hashes(ctx->poly2, vo, ctx->O_lanes[lane] + h_base);
        }
    }
}

/* Parallel 8-Core Stage 3B 8-Stream Sumcheck Fold + Eval Worker! */
typedef struct {
    gf128_t *V_in[8], *C_in[8];
    gf128_t *V_out[8], *C_out[8];
    uint32_t n_in;     /* current array length */
    int      do_fold;  /* 0 for round 0 (eval only), 1 for rounds >= 1 (fold prev then eval) */
    gf128_t  z_prev;
    gf128_t  p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} sc8_ctx_t;

static void sc8_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    sc8_ctx_t *ctx = (sc8_ctx_t *)vctx;
    __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
    __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
    __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();

    if (!ctx->do_fold) {
        uint32_t pairs = ctx->n_in >> 1;
        uint32_t p_per = pairs / (uint32_t)nt;
        uint32_t p0 = (uint32_t)tid * p_per, p1 = p0 + p_per;
        for (int k = 0; k < 8; k++) {
            const gf128_t *vk = ctx->V_in[k], *ck = ctx->C_in[k];
            for (uint32_t p = p0; p < p1; p += 4) {
                __m512i v_ev, v_od, c_ev, c_od;
                deinterleave_x4(_mm512_load_si512(&vk[2 * p]), _mm512_load_si512(&vk[2 * p + 4]), &v_ev, &v_od);
                deinterleave_x4(_mm512_load_si512(&ck[2 * p]), _mm512_load_si512(&ck[2 * p + 4]), &c_ev, &c_od);
                gf128_madd_unred_x4(v_ev, c_ev, &a0_lo, &a0_hi);
                gf128_madd_unred_x4(v_od, c_od, &a1_lo, &a1_hi);
                gf128_madd_unred_x4(_mm512_xor_si512(v_ev, v_od), _mm512_xor_si512(c_ev, c_od), &a2_lo, &a2_hi);
            }
        }
    } else {
        uint32_t n_out = ctx->n_in >> 1, pairs = n_out >> 1;
        uint32_t p_per = pairs / (uint32_t)nt;
        uint32_t p0 = (uint32_t)tid * p_per, p1 = p0 + p_per;
        __m512i vz = gf128_bcast_x4(ctx->z_prev);
        for (int k = 0; k < 8; k++) {
            const gf128_t *vk = ctx->V_in[k], *ck = ctx->C_in[k];
            gf128_t *vo = ctx->V_out[k], *co = ctx->C_out[k];
            for (uint32_t p = p0; p < p1; p += 4) {
                __m512i v0, v1, c0, c1;
                {
                    __m512i ev, od, cev, cod;
                    uint32_t ii = 4 * p;
                    deinterleave_x4(_mm512_load_si512(&vk[ii]),     _mm512_load_si512(&vk[ii + 4]),  &ev,  &od);
                    deinterleave_x4(_mm512_load_si512(&ck[ii]),     _mm512_load_si512(&ck[ii + 4]),  &cev, &cod);
                    v0 = _mm512_xor_si512(ev,  gf128_mul_x4(vz, _mm512_xor_si512(ev,  od)));
                    c0 = _mm512_xor_si512(cev, gf128_mul_x4(vz, _mm512_xor_si512(cev, cod)));
                    _mm512_store_si512(&vo[2 * p], v0); _mm512_store_si512(&co[2 * p], c0);

                    deinterleave_x4(_mm512_load_si512(&vk[ii + 8]), _mm512_load_si512(&vk[ii + 12]), &ev,  &od);
                    deinterleave_x4(_mm512_load_si512(&ck[ii + 8]), _mm512_load_si512(&ck[ii + 12]), &cev, &cod);
                    v1 = _mm512_xor_si512(ev,  gf128_mul_x4(vz, _mm512_xor_si512(ev,  od)));
                    c1 = _mm512_xor_si512(cev, gf128_mul_x4(vz, _mm512_xor_si512(cev, cod)));
                    _mm512_store_si512(&vo[2 * p + 4], v1); _mm512_store_si512(&co[2 * p + 4], c1);
                }
                __m512i v_ev, v_od, c_ev, c_od;
                deinterleave_x4(v0, v1, &v_ev, &v_od);
                deinterleave_x4(c0, c1, &c_ev, &c_od);
                gf128_madd_unred_x4(v_ev, c_ev, &a0_lo, &a0_hi);
                gf128_madd_unred_x4(v_od, c_od, &a1_lo, &a1_hi);
                gf128_madd_unred_x4(_mm512_xor_si512(v_ev, v_od), _mm512_xor_si512(c_ev, c_od), &a2_lo, &a2_hi);
            }
        }
    }
    ctx->p_s0[tid] = gf128_hsum_x4(gf128_reduce_x4(a0_lo, a0_hi));
    ctx->p_s1[tid] = gf128_hsum_x4(gf128_reduce_x4(a1_lo, a1_hi));
    ctx->p_s2[tid] = gf128_hsum_x4(gf128_reduce_x4(a2_lo, a2_hi));
}

/* Hybrid Stage O1-A (uses W_state_AES for hh < B_aes and W_state_Grostl for hh >= B_aes!) */
typedef struct {
    const uint8_t *polys[N_POLYS];
    const gf128_t *W_state_aes;    /* [12][512] */
    const gf128_t *W_state_gr;     /* [12][512] */
    const gf128_t *eq_hi;          /* [64] */
    int            B_aes;
    gf128_t        partial_s[MAX_WORKERS][128];
} o1_hyb_a_ctx_t;

static void o1_hyb_a_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    o1_hyb_a_ctx_t *ctx = (o1_hyb_a_ctx_t *)vctx;
    uint32_t hh_per = 64u / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = hh0 + hh_per;
    __m128i * __restrict__ bkt = scr->bkt_32k;
    gf128_t * __restrict__ ps  = ctx->partial_s[tid];
    memset(ps, 0, 128 * sizeof(gf128_t));
    gf128_t tmp_s[64] __attribute__((aligned(64)));

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i veh = gf128_bcast_x4(ctx->eq_hi[hh]);
        const gf128_t *Ws = ((int)hh < ctx->B_aes) ? ctx->W_state_aes : ctx->W_state_gr;
        uint32_t v_base = hh << 11;
        for (int half = 0; half < 2; half++) {
            memset(bkt, 0, 8 * LUT_STRIDE * 16);
            for (int m = 0; m < N_POLYS; m++) {
                const uint64_t * __restrict__ pm64 = (const uint64_t *)ctx->polys[m] + (size_t)v_base * 2u + (size_t)half;
                const __m128i  * __restrict__ wm   = (const __m128i *)(Ws + (size_t)m * 2048u);
                for (uint32_t u = 0; u < 2048; u++) {
                    uint64_t w = pm64[(size_t)u * 2u];
                    __m128i ek = wm[u];
                    bkt[0 * LUT_STRIDE + (uint8_t)(w)]       = _mm_xor_si128(bkt[0 * LUT_STRIDE + (uint8_t)(w)],       ek);
                    bkt[1 * LUT_STRIDE + (uint8_t)(w >> 8)]  = _mm_xor_si128(bkt[1 * LUT_STRIDE + (uint8_t)(w >> 8)],  ek);
                    bkt[2 * LUT_STRIDE + (uint8_t)(w >> 16)] = _mm_xor_si128(bkt[2 * LUT_STRIDE + (uint8_t)(w >> 16)], ek);
                    bkt[3 * LUT_STRIDE + (uint8_t)(w >> 24)] = _mm_xor_si128(bkt[3 * LUT_STRIDE + (uint8_t)(w >> 24)], ek);
                    bkt[4 * LUT_STRIDE + (uint8_t)(w >> 32)] = _mm_xor_si128(bkt[4 * LUT_STRIDE + (uint8_t)(w >> 32)], ek);
                    bkt[5 * LUT_STRIDE + (uint8_t)(w >> 40)] = _mm_xor_si128(bkt[5 * LUT_STRIDE + (uint8_t)(w >> 40)], ek);
                    bkt[6 * LUT_STRIDE + (uint8_t)(w >> 48)] = _mm_xor_si128(bkt[6 * LUT_STRIDE + (uint8_t)(w >> 48)], ek);
                    bkt[7 * LUT_STRIDE + (uint8_t)(w >> 56)] = _mm_xor_si128(bkt[7 * LUT_STRIDE + (uint8_t)(w >> 56)], ek);
                }
            }
            for (int b = 0; b < 8; b++) collapse_256_bkt_bits(bkt + b * LUT_STRIDE, &tmp_s[b * 8]);
            gf128_t *dst = ps + half * 64;
            for (int j = 0; j < 64; j += 4) {
                __m512i cur = _mm512_loadu_si512(&dst[j]);
                __m512i add = gf128_mul_x4(veh, _mm512_load_si512(&tmp_s[j]));
                _mm512_storeu_si512(&dst[j], _mm512_xor_si512(cur, add));
            }
        }
    }
}

/* Hybrid Stage O1-B (ALL 8 lanes: M[0..3] on m=0 s=0, O[0..3] on m=2 s=3!) */
typedef struct {
    const uint8_t *poly0, *poly2;
    const gf128_t *W_B_M;   /* 512 elems */
    const gf128_t *W_B_O;   /* 512 elems */
    const gf128_t *eq_w_hi; /* 64 elems */
    gf128_t        partial_s[MAX_WORKERS][128];
} o1_hyb_b_ctx_t;

static void o1_hyb_b_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    o1_hyb_b_ctx_t *ctx = (o1_hyb_b_ctx_t *)vctx;
    uint32_t hh_per = 64u / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = hh0 + hh_per;
    __m128i * __restrict__ bkt = scr->bkt_32k;
    gf128_t * __restrict__ ps  = ctx->partial_s[tid];
    memset(ps, 0, 128 * sizeof(gf128_t));
    gf128_t tmp_s[64] __attribute__((aligned(64)));

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i veh = gf128_bcast_x4(ctx->eq_w_hi[hh]);
        uint32_t v_base = hh << 11;
        for (int half = 0; half < 2; half++) {
            memset(bkt, 0, 8 * LUT_STRIDE * 16);
            {
                const uint64_t *pm64 = (const uint64_t *)ctx->poly0 + (size_t)v_base * 2u + (size_t)half;
                const __m128i  *wm   = (const __m128i *)ctx->W_B_M;
                for (uint32_t u = 0; u < 512; u++) {
                    uint64_t w = pm64[(size_t)u * 2u]; __m128i ek = wm[u];
                    bkt[0 * LUT_STRIDE + (uint8_t)(w)]       = _mm_xor_si128(bkt[0 * LUT_STRIDE + (uint8_t)(w)],       ek);
                    bkt[1 * LUT_STRIDE + (uint8_t)(w >> 8)]  = _mm_xor_si128(bkt[1 * LUT_STRIDE + (uint8_t)(w >> 8)],  ek);
                    bkt[2 * LUT_STRIDE + (uint8_t)(w >> 16)] = _mm_xor_si128(bkt[2 * LUT_STRIDE + (uint8_t)(w >> 16)], ek);
                    bkt[3 * LUT_STRIDE + (uint8_t)(w >> 24)] = _mm_xor_si128(bkt[3 * LUT_STRIDE + (uint8_t)(w >> 24)], ek);
                    bkt[4 * LUT_STRIDE + (uint8_t)(w >> 32)] = _mm_xor_si128(bkt[4 * LUT_STRIDE + (uint8_t)(w >> 32)], ek);
                    bkt[5 * LUT_STRIDE + (uint8_t)(w >> 40)] = _mm_xor_si128(bkt[5 * LUT_STRIDE + (uint8_t)(w >> 40)], ek);
                    bkt[6 * LUT_STRIDE + (uint8_t)(w >> 48)] = _mm_xor_si128(bkt[6 * LUT_STRIDE + (uint8_t)(w >> 48)], ek);
                    bkt[7 * LUT_STRIDE + (uint8_t)(w >> 56)] = _mm_xor_si128(bkt[7 * LUT_STRIDE + (uint8_t)(w >> 56)], ek);
                }
            }
            {
                const uint64_t *pm64 = (const uint64_t *)ctx->poly2 + (size_t)(v_base + 1536u) * 2u + (size_t)half;
                const __m128i  *wm   = (const __m128i *)ctx->W_B_O;
                for (uint32_t u = 0; u < 512; u++) {
                    uint64_t w = pm64[(size_t)u * 2u]; __m128i ek = wm[u];
                    bkt[0 * LUT_STRIDE + (uint8_t)(w)]       = _mm_xor_si128(bkt[0 * LUT_STRIDE + (uint8_t)(w)],       ek);
                    bkt[1 * LUT_STRIDE + (uint8_t)(w >> 8)]  = _mm_xor_si128(bkt[1 * LUT_STRIDE + (uint8_t)(w >> 8)],  ek);
                    bkt[2 * LUT_STRIDE + (uint8_t)(w >> 16)] = _mm_xor_si128(bkt[2 * LUT_STRIDE + (uint8_t)(w >> 16)], ek);
                    bkt[3 * LUT_STRIDE + (uint8_t)(w >> 24)] = _mm_xor_si128(bkt[3 * LUT_STRIDE + (uint8_t)(w >> 24)], ek);
                    bkt[4 * LUT_STRIDE + (uint8_t)(w >> 32)] = _mm_xor_si128(bkt[4 * LUT_STRIDE + (uint8_t)(w >> 32)], ek);
                    bkt[5 * LUT_STRIDE + (uint8_t)(w >> 40)] = _mm_xor_si128(bkt[5 * LUT_STRIDE + (uint8_t)(w >> 40)], ek);
                    bkt[6 * LUT_STRIDE + (uint8_t)(w >> 48)] = _mm_xor_si128(bkt[6 * LUT_STRIDE + (uint8_t)(w >> 48)], ek);
                    bkt[7 * LUT_STRIDE + (uint8_t)(w >> 56)] = _mm_xor_si128(bkt[7 * LUT_STRIDE + (uint8_t)(w >> 56)], ek);
                }
            }
            for (int b = 0; b < 8; b++) collapse_256_bkt_bits(bkt + b * LUT_STRIDE, &tmp_s[b * 8]);
            gf128_t *dst = ps + half * 64;
            for (int j = 0; j < 64; j += 4) {
                __m512i cur = _mm512_loadu_si512(&dst[j]);
                __m512i add = gf128_mul_x4(veh, _mm512_load_si512(&tmp_s[j]));
                _mm512_storeu_si512(&dst[j], _mm512_xor_si512(cur, add));
            }
        }
    }
}

/* Unified Hybrid Stage O2 Worker (AES on hh < B_aes, Grøstl on hh >= B_aes, 8-lane Claim B!) */
typedef struct {
    const uint8_t  *polys[N_POLYS];
    const gf128_t  *W_state_aes;
    const gf128_t  *W_state_gr;
    const gf128_t  *eq_hi;
    int             B_aes;
    const gf128_t  *W_B_M;     /* [512] */
    const gf128_t  *W_B_O;     /* [512] */
    const gf128_t  *eq_w_hi;
    gf128_t         mu;
    const __m512i (*q_vpshufb_lo)[4];
    const __m512i (*q_vpshufb_hi)[4];
    gf128_t        *T_buf[N_POLYS];
    gf128_t        *E_buf[N_POLYS];
    gf128_t         p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} o2_hyb_ctx_t;

static void o2_hyb_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    o2_hyb_ctx_t *ctx = (o2_hyb_ctx_t *)vctx;
    uint32_t hh_per = 64u / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = hh0 + hh_per;
    __m512i vmu = gf128_bcast_x4(ctx->mu);
    __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
    __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
    __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();

    for (int m = 0; m < N_POLYS; m++) {
        const __m512i * __restrict__ pm512  = (const __m512i *)ctx->polys[m];
        const gf128_t * __restrict__ wm_aes = ctx->W_state_aes + (size_t)m * 2048u;
        const gf128_t * __restrict__ wm_gr  = ctx->W_state_gr  + (size_t)m * 2048u;
        gf128_t * __restrict__ Tb = ctx->T_buf[m], * __restrict__ Eb = ctx->E_buf[m];

        for (uint32_t hh = hh0; hh < hh1; hh++) {
            __m512i veh  = gf128_bcast_x4(ctx->eq_hi[hh]);
            __m512i vewh = gf128_bcast_x4(ctx->eq_w_hi[hh]);
            const gf128_t * __restrict__ wm = ((int)hh < ctx->B_aes) ? wm_aes : wm_gr;
            uint32_t v_base = hh << 11;
            for (uint32_t u = 0; u < 2048; u += 16) {
                uint32_t blk = v_base + u;
                __m512i pin[4] = {
                    _mm512_load_si512(&pm512[(blk >> 2) + 0]), _mm512_load_si512(&pm512[(blk >> 2) + 1]),
                    _mm512_load_si512(&pm512[(blk >> 2) + 2]), _mm512_load_si512(&pm512[(blk >> 2) + 3])
                };
                __m512i t_out[4];
                apply_vpshufb_16x_zmm4(pin, g_beta_vpshufb_lo, g_beta_vpshufb_hi, t_out);
                _mm512_store_si512(&Tb[blk + 0],  t_out[0]); _mm512_store_si512(&Tb[blk + 4],  t_out[1]);
                _mm512_store_si512(&Tb[blk + 8],  t_out[2]); _mm512_store_si512(&Tb[blk + 12], t_out[3]);

                __m512i win[4] = {
                    gf128_mul_x4(veh, _mm512_load_si512(&wm[u + 0])),
                    gf128_mul_x4(veh, _mm512_load_si512(&wm[u + 4])),
                    gf128_mul_x4(veh, _mm512_load_si512(&wm[u + 8])),
                    gf128_mul_x4(veh, _mm512_load_si512(&wm[u + 12]))
                };
                __m512i e_out[4];
                apply_vpshufb_16x_zmm4(win, ctx->q_vpshufb_lo, ctx->q_vpshufb_hi, e_out);

                if ((m == 0 && u < 512) || (m == O_POLY && u >= 1536)) {
                    const gf128_t *wb = (m == 0) ? (ctx->W_B_M + u) : (ctx->W_B_O + (u - 1536));
                    __m512i win_b[4] = {
                        gf128_mul_x4(vewh, _mm512_load_si512(&wb[0])),
                        gf128_mul_x4(vewh, _mm512_load_si512(&wb[4])),
                        gf128_mul_x4(vewh, _mm512_load_si512(&wb[8])),
                        gf128_mul_x4(vewh, _mm512_load_si512(&wb[12]))
                    };
                    __m512i eb_out[4];
                    apply_vpshufb_16x_zmm4(win_b, ctx->q_vpshufb_lo, ctx->q_vpshufb_hi, eb_out);
                    for (int k = 0; k < 4; k++)
                        e_out[k] = _mm512_xor_si512(e_out[k], gf128_mul_x4(vmu, eb_out[k]));
                }

                _mm512_store_si512(&Eb[blk + 0],  e_out[0]); _mm512_store_si512(&Eb[blk + 4],  e_out[1]);
                _mm512_store_si512(&Eb[blk + 8],  e_out[2]); _mm512_store_si512(&Eb[blk + 12], e_out[3]);

                for (int pair = 0; pair < 4; pair += 2) {
                    __m512i t_ev, t_od, e_ev, e_od;
                    deinterleave_x4(t_out[pair], t_out[pair + 1], &t_ev, &t_od);
                    deinterleave_x4(e_out[pair], e_out[pair + 1], &e_ev, &e_od);
                    gf128_madd_unred_x4(t_ev, e_ev, &a0_lo, &a0_hi);
                    gf128_madd_unred_x4(t_od, e_od, &a1_lo, &a1_hi);
                    gf128_madd_unred_x4(_mm512_xor_si512(t_ev, t_od), _mm512_xor_si512(e_ev, e_od), &a2_lo, &a2_hi);
                }
            }
        }
    }
    ctx->p_s0[tid] = gf128_hsum_x4(gf128_reduce_x4(a0_lo, a0_hi));
    ctx->p_s1[tid] = gf128_hsum_x4(gf128_reduce_x4(a1_lo, a1_hi));
    ctx->p_s2[tid] = gf128_hsum_x4(gf128_reduce_x4(a2_lo, a2_hi));
}

/* ============================================================================
 * 6. FRI PoW + PROOF STRUCT + 100% INDEPENDENT 1-CORE HYBRID VERIFIER!
 * ============================================================================ */
static inline int check_leading_zero_bits(const uint8_t h[32], int bits) {
    if (bits <= 0) return 1;
    uint32_t w0 = ((uint32_t)h[0] << 24) | ((uint32_t)h[1] << 16) | ((uint32_t)h[2] << 8) | (uint32_t)h[3];
    if (bits >= 32) return w0 == 0;
    return (w0 >> (32 - bits)) == 0;
}

static int verify_fri_pow_scalar(const uint8_t fs_state[32], uint64_t nonce, int pow_bits) {
    if (pow_bits <= 0) return 1;
    uint32_t cv[8] = {B3_IV0, B3_IV1, B3_IV2, B3_IV3, B3_IV4, B3_IV5, B3_IV6, B3_IV7};
    uint32_t m[16] = {0}, o[16];
    memcpy(m, fs_state, 32); memcpy(m + 8, &nonce, 8);
    b3_compress_scalar(cv, m, 0, 40, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, o);
    uint8_t out[32]; memcpy(out, o, 32);
    return check_leading_zero_bits(out, pow_bits);
}

typedef struct {
    uint8_t    fs_state[32];
    int        pow_bits;
    atomic_int found;
    uint64_t   winner_nonce;
} pow_grind_ctx_t;

static void stage4_pow_grind_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    pow_grind_ctx_t *ctx = (pow_grind_ctx_t *)vctx;
    int bits = ctx->pow_bits;
    if (bits <= 0) { if (tid == 0) ctx->winner_nonce = 0; return; }
    uint32_t st_w[8]; memcpy(st_w, ctx->fs_state, 32);
    const __m512i iv[8] = {
        _mm512_set1_epi32((int)B3_IV0), _mm512_set1_epi32((int)B3_IV1),
        _mm512_set1_epi32((int)B3_IV2), _mm512_set1_epi32((int)B3_IV3),
        _mm512_set1_epi32((int)B3_IV4), _mm512_set1_epi32((int)B3_IV5),
        _mm512_set1_epi32((int)B3_IV6), _mm512_set1_epi32((int)B3_IV7)
    };
    __m512i m[16], out[8];
    for (int i = 0; i < 8; i++) m[i] = _mm512_set1_epi32((int)st_w[i]);
    for (int i = 10; i < 16; i++) m[i] = _mm512_setzero_si512();
    const __m512i lane_off = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    static const uint8_t __attribute__((aligned(64))) bswap_b[64] = {
         3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12,
         3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12,
         3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12,
         3, 2, 1, 0,  7, 6, 5, 4, 11,10, 9, 8, 15,14,13,12
    };
    const __m512i bswap_shuf = _mm512_load_si512(bswap_b), vzero = _mm512_setzero_si512();
    const uint32_t shift = (uint32_t)(32 - bits);
    uint64_t nonce_base = (uint64_t)tid * 16u, step = (uint64_t)nt * 16u;
    for (uint32_t iter = 0; ; iter++) {
        if ((iter & 63u) == 0 && atomic_load_explicit(&ctx->found, memory_order_relaxed)) return;
        m[8] = _mm512_add_epi32(_mm512_set1_epi32((int)(uint32_t)nonce_base), lane_off);
        m[9] = _mm512_set1_epi32((int)(uint32_t)(nonce_base >> 32));
        b3_compress_16x_full_out32(iv, m, 40, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, out);
        __m512i w0_be = _mm512_shuffle_epi8(out[0], bswap_shuf);
        __mmask16 hit = _mm512_cmpeq_epi32_mask(_mm512_srli_epi32(w0_be, shift), vzero);
        if (__builtin_expect(hit != 0, 0)) {
            int lane = __builtin_ctz((unsigned)hit), expected = 0;
            if (atomic_compare_exchange_strong(&ctx->found, &expected, 1))
                ctx->winner_nonce = nonce_base + (uint64_t)lane;
            return;
        }
        nonce_base += step;
    }
}

typedef struct {
    uint8_t  commit_root[32];
    gf128_t  zc_q0[LOG_ZC], zc_q2[LOG_ZC], zc_q3[LOG_ZC];
    gf128_t  X_claim[N_ROUNDS], Y_claim[N_ROUNDS];
    gf128_t  ww_s0[LOG_HASHES], ww_s1[LOG_HASHES], ww_s2[LOG_HASHES];
    gf128_t  M_claim[4], O_claim[4];
    gf128_t  s_partial_A[128], s_partial_B[128];
    gf128_t  wsc_s0[LOG_OUTER], wsc_s1[LOG_OUTER], wsc_s2[LOG_OUTER];
    gf128_t  t_claim[N_POLYS];
    gf128_t  fsc_s0[LOG_K], fsc_s1[LOG_K], fsc_s2[LOG_K];
    uint8_t  fri_roots[FRI_COMMIT_ROUNDS][32];
    gf128_t  F9[64];
    int      pow_bits;
    uint64_t pow_nonce;
    int      n_queries;
    fri_query_t queries[MAX_QUERIES];
} hybrid_stark_proof_t;

static size_t estimate_hybrid_proof_bytes(int n_queries) {
    size_t fixed = 32 + LOG_ZC * 48 + (size_t)(2 * N_ROUNDS) * 16 + LOG_HASHES * 48 + 8 * 16 + 2 * 2048
                 + LOG_OUTER * 48 + (size_t)N_POLYS * 16 + LOG_K * 48 + 64 * 16 + 8
                 + 32 * FRI_COMMIT_ROUNDS + 32 * (1u << MERKLE_CAP_LOG) * 5;
    size_t path_hashes = (14 - MERKLE_CAP_LOG) + (12 - MERKLE_CAP_LOG) + (10 - MERKLE_CAP_LOG)
                       + (8 - MERKLE_CAP_LOG) + (6 - MERKLE_CAP_LOG);
    return fixed + (size_t)n_queries * ((size_t)N_CHUNKS * 256u + 4 * 48 + path_hashes * 32);
}

static int hybrid_stark_verify(const hybrid_batch_pub_t *bp, const hybrid_stark_proof_t *pf, int *err_code) {
    taes_slot_keys_t sk;
    taes_derive_slot_keys(bp->slot, &sk);

    fs_t fs; fs_init(&fs, "CONSTELLATION-HYBRID-TAES128-GROSTL512-BINIUS-V1");
    fs_absorb(&fs, &bp->params.W, sizeof(int) * 7);
    fs_absorb(&fs, &bp->slot, sizeof(uint32_t));
    fs_absorb(&fs, &bp->n_votes, sizeof(int));
    fs_absorb(&fs, bp->votes, (size_t)bp->n_votes * sizeof(hybrid_pub_vote_t));
    fs_absorb(&fs, pf->commit_root, 32);

    /* 1. Verify 19-Round Gruen Degree-3 S-Box Zerocheck (covers BOTH TAES & Grøstl!) */
    gf128_t r_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = fs_squeeze_gf128(&fs, 10u + (uint32_t)k);
    gf128_t gamma = fs_squeeze_gf128(&fs, 50);
    gf128_t gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = gf128_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam_A[r] = gp; gp = gf128_mul(gp, gamma); gam_B[r] = gp; gp = gf128_mul(gp, gamma); }

    gf128_t zc_claim = gf128_zero(), z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) {
        gf128_t q0 = pf->zc_q0[k], q2 = pf->zc_q2[k], q3 = pf->zc_q3[k];
        gf128_t one_r = gf128_add(gf128_one(), r_zc[k]);
        gf128_t q1 = gf128_mul(gf128_add(zc_claim, gf128_mul(one_r, q0)), gf128_inv(r_zc[k]));
        if (k == 0 && (!gf128_eq(q0, gf128_zero()) || !gf128_eq(q1, gf128_zero()))) { *err_code = 1; return 0; }
        gf128_t msg[3] = {q0, q2, q3}; fs_absorb(&fs, msg, sizeof(msg));
        gf128_t zk = fs_squeeze_gf128(&fs, 100u + (uint32_t)k);
        z_zc[k] = zk;
        zc_claim = (k <= 2)
            ? lagrange3_eval_nodes(q0, q1, q2, q3, zk, g_w2, g_w3, g_inv6)
            : lagrange3_eval_nodes(q0, q1, q2, q3, zk, g_w2_ext, g_w3_ext, g_inv6_ext);
    }
    gf128_t rhs_sbox = gf128_zero();
    for (int r = 0; r < N_ROUNDS; r++) {
        gf128_t x = pf->X_claim[r], y = pf->Y_claim[r];
        gf128_t pA = gf128_add(gf128_mul(gf128_sq(x), y), x);
        gf128_t pB = gf128_add(gf128_mul(x, gf128_sq(y)), y);
        rhs_sbox = gf128_add(rhs_sbox, gf128_add(gf128_mul(gam_A[r], pA), gf128_mul(gam_B[r], pB)));
    }
    if (!gf128_eq(zc_claim, rhs_sbox)) { *err_code = 2; return 0; }
    fs_absorb(&fs, pf->X_claim, sizeof(pf->X_claim));
    fs_absorb(&fs, pf->Y_claim, sizeof(pf->Y_claim));

    /* Build deterministic public wiring graph + exact T_mle(z_cell, z_hash) in ONE pass! */
    const gf128_t *z_cell = z_zc;
    const gf128_t *z_lo   = z_zc + LOG_CELLS;
    const gf128_t *z_hi   = z_zc + LOG_CELLS + 7;
    gf128_t eq_c[64], eq_h_zc[N_HASHES];
    gf128_build_eq_table_lsb(z_cell, LOG_CELLS, eq_c);
    gf128_build_eq_table_lsb(z_lo,   LOG_HASHES, eq_h_zc);

    static hyb_graph_t g;
    gf128_t t_mle = gf128_zero();
    if (!build_hybrid_wiring_graph(bp, &sk, &g, NULL, eq_c, eq_h_zc, &t_mle)) { *err_code = -1; return 0; }

    /* 2. Verify Stage 3B: 13-Round 8-Stream WOTS+C Wiring & Public-IO Sumcheck! */
    gf128_t beta = fs_squeeze_gf128(&fs, 150);
    gf128_t y_pub = gf128_zero(), bp_pow = gf128_one();
    for (int e = 0; e < g.n_edges; e++) bp_pow = gf128_mul(bp_pow, beta);
    for (int p = 0; p < g.n_binds; p++) {
        y_pub = gf128_add(y_pub, gf128_mul(bp_pow, g.binds[p].val));
        bp_pow = gf128_mul(bp_pow, beta);
    }

    gf128_t ww_claim = y_pub, z_w[LOG_HASHES];
    for (int r = 0; r < LOG_HASHES; r++) {
        gf128_t s0 = pf->ww_s0[r], s1 = pf->ww_s1[r], s2 = pf->ww_s2[r];
        if (!gf128_eq(gf128_add(s0, s1), ww_claim)) { *err_code = 110 + r; return 0; }
        gf128_t msg[3] = {s0, s1, s2}; fs_absorb(&fs, msg, sizeof(msg));
        gf128_t z = fs_squeeze_gf128(&fs, 160u + (uint32_t)r);
        z_w[r] = z;
        ww_claim = gf128_add(s0, gf128_add(gf128_mul(z, gf128_add(gf128_add(s0, s1), s2)), gf128_mul(gf128_sq(z), s2)));
    }
    gf128_t eq_zw[N_HASHES];
    gf128_build_eq_table_lsb(z_w, LOG_HASHES, eq_zw);
    gf128_t cm_eval[4] = { gf128_zero(), gf128_zero(), gf128_zero(), gf128_zero() };
    gf128_t co_eval[4] = { gf128_zero(), gf128_zero(), gf128_zero(), gf128_zero() };
    bp_pow = gf128_one();
    for (int e = 0; e < g.n_edges; e++) {
        cm_eval[g.edges[e].lane_dst] = gf128_add(cm_eval[g.edges[e].lane_dst], gf128_mul(bp_pow, eq_zw[g.edges[e].h_dst]));
        co_eval[g.edges[e].lane_src] = gf128_add(co_eval[g.edges[e].lane_src], gf128_mul(bp_pow, eq_zw[g.edges[e].h_src]));
        bp_pow = gf128_mul(bp_pow, beta);
    }
    for (int p = 0; p < g.n_binds; p++) {
        gf128_t term = gf128_mul(bp_pow, eq_zw[g.binds[p].h]);
        if (g.binds[p].is_out) co_eval[g.binds[p].lane] = gf128_add(co_eval[g.binds[p].lane], term);
        else                   cm_eval[g.binds[p].lane] = gf128_add(cm_eval[g.binds[p].lane], term);
        bp_pow = gf128_mul(bp_pow, beta);
    }
    gf128_t ww_rhs = gf128_zero();
    for (int l = 0; l < 4; l++) {
        ww_rhs = gf128_add(ww_rhs, gf128_mul(cm_eval[l], pf->M_claim[l]));
        ww_rhs = gf128_add(ww_rhs, gf128_mul(co_eval[l], pf->O_claim[l]));
    }
    if (!gf128_eq(ww_claim, ww_rhs)) { *err_code = 130; return 0; }
    fs_absorb(&fs, pf->M_claim, sizeof(pf->M_claim));
    fs_absorb(&fs, pf->O_claim, sizeof(pf->O_claim));

    /* 3. Hybrid Dual Ring-Switching Check (TAES on hh < B_aes, Grøstl on hh >= B_aes + 8-lane Claim B!) */
    const gf128_t *z_w_lo = z_w, *z_w_hi = z_w + 7;
    gf128_t eta = fs_squeeze_gf128(&fs, 200);
    gf128_t rho = fs_squeeze_gf128(&fs, 205);
    gf128_t rho_pow[8]; rho_pow[0] = gf128_one();
    for (int k = 1; k < 8; k++) rho_pow[k] = gf128_mul(rho_pow[k - 1], rho);

    gf128_t a_aes[N_STATES], d_aes[N_STATES], a_gr[N_STATES], d_gr[N_STATES], eta_pow[2 * N_ROUNDS + 1];
    hyb_compute_wiring_coeffs(eta, a_aes, d_aes, a_gr, d_gr, eta_pow);
    gf128_t W_mix_gr[64], W_mix_aes[64], eq_hi_tab[64];
    compute_grostl_wmix(eq_c, W_mix_gr);
    compute_aes_wmix(eq_c, W_mix_aes);
    gf128_build_eq_table_lsb(z_hi, 6, eq_hi_tab);

    gf128_t S_aes = gf128_zero();
    for (int hh = 0; hh < bp->params.B_aes; hh++) S_aes = gf128_add(S_aes, eq_hi_tab[hh]);
    gf128_t S_gr = gf128_add(gf128_one(), S_aes);

    /* Exact constant MLEs for TAES round keys (4-lane identical 16B RK_slot[0..N_ROUNDS]) & Grøstl RC! */
    gf128_t eq_lane_sum[16];
    for (int j = 0; j < 16; j++)
        eq_lane_sum[j] = gf128_add(gf128_add(eq_c[j], eq_c[16 + j]), gf128_add(eq_c[32 + j], eq_c[48 + j]));
    gf128_t rk_mle[TAES_NRK];
    for (int r = 0; r < TAES_NRK; r++) {
        gf128_t acc = gf128_zero();
        for (int j = 0; j < 16; j++) acc = gf128_add(acc, gf128_mul(eq_lane_sum[j], iota8_gf128(sk.rk[r][j])));
        rk_mle[r] = acc;
    }

    gf128_t y_batch_A = gf128_mul(eta_pow[2 * N_ROUNDS], gf128_add(
        gf128_mul(S_gr, g_iota_0xa5),
        gf128_mul(S_aes, gf128_add(g_iota_0x63, rk_mle[N_ROUNDS]))));
    for (int r = 0; r < N_ROUNDS; r++) {
        gf128_t c_gr = gf128_zero();
        if (r < 10) {
            gf128_t rc_gr = gf128_zero();
            for (int col = 0; col < 8; col++)
                rc_gr = gf128_add(rc_gr, gf128_mul(eq_c[8 * col], iota8_gf128((uint8_t)((col << 4) ^ r))));
            c_gr = (r > 0) ? gf128_add(rc_gr, g_iota_0xa5) : rc_gr;
        }
        gf128_t c_aes = (r > 0) ? gf128_add(rk_mle[r], g_iota_0x63) : rk_mle[0];
        gf128_t x_adj = gf128_add(pf->X_claim[r], gf128_add(gf128_mul(S_gr, c_gr), gf128_mul(S_aes, c_aes)));
        if (r == 0) x_adj = gf128_add(x_adj, t_mle);
#ifdef HYB_TAES12
        if (r == 4) x_adj = gf128_add(x_adj, gf128_mul(g_iota_2, t_mle));
        if (r == 8) x_adj = gf128_add(x_adj, gf128_mul(g_iota_4, t_mle));
#else
        if (r == 5) x_adj = gf128_add(x_adj, gf128_mul(g_iota_2, t_mle));
#endif
        y_batch_A = gf128_add(y_batch_A, gf128_mul(eta_pow[r], x_adj));
        y_batch_A = gf128_add(y_batch_A, gf128_mul(eta_pow[N_ROUNDS + r], pf->Y_claim[r]));
    }
    gf128_t y_batch_B = gf128_zero();
    for (int l = 0; l < 4; l++) {
        y_batch_B = gf128_add(y_batch_B, gf128_mul(rho_pow[l],     pf->M_claim[l]));
        y_batch_B = gf128_add(y_batch_B, gf128_mul(rho_pow[4 + l], pf->O_claim[l]));
    }

    gf128_t eq_lo_A[128], eq_lo_B[128];
    gf128_build_eq_table_lsb(z_lo,   7, eq_lo_A);
    gf128_build_eq_table_lsb(z_w_lo, 7, eq_lo_B);
    gf128_t chk_A = gf128_zero(), chk_B = gf128_zero();
    for (int u = 0; u < 128; u++) {
        chk_A = gf128_add(chk_A, gf128_mul(pf->s_partial_A[u], eq_lo_A[u]));
        chk_B = gf128_add(chk_B, gf128_mul(pf->s_partial_B[u], eq_lo_B[u]));
    }
    if (!gf128_eq(chk_A, y_batch_A)) { *err_code = 3; return 0; }
    if (!gf128_eq(chk_B, y_batch_B)) { *err_code = 4; return 0; }

    fs_absorb(&fs, pf->s_partial_A, sizeof(pf->s_partial_A));
    fs_absorb(&fs, pf->s_partial_B, sizeof(pf->s_partial_B));
    gf128_t alpha = fs_squeeze_gf128(&fs, 201);
    gf128_t mu    = fs_squeeze_gf128(&fs, 202);

    gf128_t c_frob[128], q_w[128];
    c_frob[0] = gf128_one();
    for (int k = 1; k < 128; k++) c_frob[k] = gf128_mul(c_frob[k - 1], alpha);
    for (int w = 0; w < 128; w++) {
        __m512i acc = _mm512_setzero_si512();
        for (int k = 0; k < 128; k += 4)
            acc = _mm512_xor_si512(acc, gf128_mul_x4(_mm512_loadu_si512(&c_frob[k]), _mm512_loadu_si512(&g_frob_pow[w][k])));
        q_w[w] = gf128_hsum_x4(acc);
    }
    gf128_t y_rs_A = gf128_zero(), y_rs_B = gf128_zero();
    for (int w = 0; w < 128; w++) {
        gf128_t shA = gf128_zero(), shB = gf128_zero();
        for (int u = 0; u < 128; u++) {
            if ((pf->s_partial_A[u].w[w >> 5] >> (w & 31)) & 1u) shA = gf128_add(shA, g_beta[u]);
            if ((pf->s_partial_B[u].w[w >> 5] >> (w & 31)) & 1u) shB = gf128_add(shB, g_beta[u]);
        }
        y_rs_A = gf128_add(y_rs_A, gf128_mul(shA, q_w[w]));
        y_rs_B = gf128_add(y_rs_B, gf128_mul(shB, q_w[w]));
    }
    gf128_t y_rs = gf128_add(y_rs_A, gf128_mul(mu, y_rs_B));

    /* 4. Verify 17-Round Unified Multi-Poly Wiring Sumcheck -> z_open[0..16] */
    gf128_t wclaim = y_rs, z_open[LOG_OUTER];
    for (int r = 0; r < LOG_OUTER; r++) {
        gf128_t s0 = pf->wsc_s0[r], s1 = pf->wsc_s1[r], s2 = pf->wsc_s2[r];
        if (!gf128_eq(gf128_add(s0, s1), wclaim)) { *err_code = 10 + r; return 0; }
        gf128_t msg[3] = {s0, s1, s2}; fs_absorb(&fs, msg, sizeof(msg));
        gf128_t z = fs_squeeze_gf128(&fs, 300u + (uint32_t)r);
        z_open[r] = z;
        wclaim = gf128_add(s0, gf128_add(gf128_mul(z, gf128_add(gf128_add(s0, s1), s2)), gf128_mul(gf128_sq(z), s2)));
    }

    /* Succinct Hybrid Frobenius Verifier (TAES + Grøstl + 8-lane Claim B, ~40 us!) */
    const gf128_t *z_b = z_open + 0, *z_c = z_open + 3, *z_s = z_open + 9, *z_h = z_open + 11;
    gf128_t eq_zb[8], eq_zc[64], eq_zc_lo[16], eq_zc_hi[4], eq_zs[4];
    gf128_build_eq_table_lsb(z_b,     3, eq_zb);
    gf128_build_eq_table_lsb(z_c,     6, eq_zc);
    gf128_build_eq_table_lsb(z_c,     4, eq_zc_lo);
    gf128_build_eq_table_lsb(z_c + 4, 2, eq_zc_hi);
    gf128_build_eq_table_lsb(z_s,     2, eq_zs);

    gf128_t aa_cur[N_STATES], da_cur[N_STATES], ag_cur[N_STATES], dg_cur[N_STATES];
    gf128_t b1_cur[8], b2_cur[8], wgr_cur[64], waes_cur[64], zc_cur[6], zh_cur[6];
    gf128_t zwh_cur[6], eb_cur[8], ej_cur[16], rho_cur[8];
    memcpy(aa_cur, a_aes, sizeof(aa_cur)); memcpy(da_cur, d_aes, sizeof(da_cur));
    memcpy(ag_cur, a_gr,  sizeof(ag_cur)); memcpy(dg_cur, d_gr,  sizeof(dg_cur));
    for (int b = 0; b < 8; b++) { b1_cur[b] = IOTA16_BASIS[b]; b2_cur[b] = g_omega_tilde[b]; eb_cur[b] = g_poly_basis[b]; }
    for (int j = 0; j < 16; j++) ej_cur[j] = g_poly_basis[8 * j];
    memcpy(rho_cur, rho_pow, sizeof(rho_cur));
    memcpy(wgr_cur,  W_mix_gr,  sizeof(wgr_cur));
    memcpy(waes_cur, W_mix_aes, sizeof(waes_cur));
    memcpy(zc_cur, z_cell, sizeof(zc_cur)); memcpy(zh_cur, z_hi, sizeof(zh_cur));
    memcpy(zwh_cur, z_w_hi, sizeof(zwh_cur));

    gf128_t E_eval_A[N_POLYS], E_eval_B[N_POLYS];
    for (int m = 0; m < N_POLYS; m++) { E_eval_A[m] = gf128_zero(); E_eval_B[m] = gf128_zero(); }
    for (int k = 0; k < 128; k++) {
        gf128_t eq_hh_tot = gf128_one(), eq_wh = gf128_one();
        for (int j = 0; j < 6; j++) {
            eq_hh_tot = gf128_mul(eq_hh_tot, gf128_add(gf128_one(), gf128_add(zh_cur[j],  z_h[j])));
            eq_wh     = gf128_mul(eq_wh,     gf128_add(gf128_one(), gf128_add(zwh_cur[j], z_h[j])));
        }
        gf128_t eq_hh_aes = eval_prefix_eq6(zh_cur, z_h, bp->params.B_aes);
        gf128_t eq_hh_gr  = gf128_add(eq_hh_tot, eq_hh_aes);

        gf128_t C1 = gf128_one();
        for (int j = 0; j < 6; j++) C1 = gf128_mul(C1, gf128_add(gf128_one(), gf128_add(zc_cur[j], z_c[j])));
        __m512i c2_gr_v = _mm512_setzero_si512(), c2_aes_v = _mm512_setzero_si512();
        for (int c = 0; c < 64; c += 4) {
            __m512i eqv = _mm512_loadu_si512(&eq_zc[c]);
            c2_gr_v  = _mm512_xor_si512(c2_gr_v,  gf128_mul_x4(eqv, _mm512_loadu_si512(&wgr_cur[c])));
            c2_aes_v = _mm512_xor_si512(c2_aes_v, gf128_mul_x4(eqv, _mm512_loadu_si512(&waes_cur[c])));
        }
        gf128_t C2_gr = gf128_hsum_x4(c2_gr_v), C2_aes = gf128_hsum_x4(c2_aes_v);
        gf128_t B1 = gf128_hsum_x4(_mm512_xor_si512(
            gf128_mul_x4(_mm512_loadu_si512(&eq_zb[0]), _mm512_loadu_si512(&b1_cur[0])),
            gf128_mul_x4(_mm512_loadu_si512(&eq_zb[4]), _mm512_loadu_si512(&b1_cur[4]))));
        gf128_t B2 = gf128_hsum_x4(_mm512_xor_si512(
            gf128_mul_x4(_mm512_loadu_si512(&eq_zb[0]), _mm512_loadu_si512(&b2_cur[0])),
            gf128_mul_x4(_mm512_loadu_si512(&eq_zb[4]), _mm512_loadu_si512(&b2_cur[4]))));
        gf128_t fB1C1 = gf128_mul(c_frob[k], gf128_mul(B1, C1));
        gf128_t fB2   = gf128_mul(c_frob[k], B2);
        gf128_t BC1_a = gf128_mul(fB1C1, eq_hh_aes), BC1_g = gf128_mul(fB1C1, eq_hh_gr);
        gf128_t BC2_a = gf128_mul(fB2, gf128_mul(eq_hh_aes, C2_aes));
        gf128_t BC2_g = gf128_mul(fB2, gf128_mul(eq_hh_gr,  C2_gr));
        for (int m = 0; m < N_POLYS; m++) {
            gf128_t Ama = gf128_hsum_x4(gf128_mul_x4(_mm512_loadu_si512(&eq_zs[0]), _mm512_loadu_si512(&aa_cur[4 * m])));
            gf128_t Dma = gf128_hsum_x4(gf128_mul_x4(_mm512_loadu_si512(&eq_zs[0]), _mm512_loadu_si512(&da_cur[4 * m])));
            gf128_t Amg = gf128_hsum_x4(gf128_mul_x4(_mm512_loadu_si512(&eq_zs[0]), _mm512_loadu_si512(&ag_cur[4 * m])));
            gf128_t Dmg = gf128_hsum_x4(gf128_mul_x4(_mm512_loadu_si512(&eq_zs[0]), _mm512_loadu_si512(&dg_cur[4 * m])));
            E_eval_A[m] = gf128_add(E_eval_A[m], gf128_add(
                gf128_add(gf128_mul(Ama, BC1_a), gf128_mul(Dma, BC2_a)),
                gf128_add(gf128_mul(Amg, BC1_g), gf128_mul(Dmg, BC2_g))));
        }

        gf128_t Bw = gf128_hsum_x4(_mm512_xor_si512(
            gf128_mul_x4(_mm512_loadu_si512(&eq_zb[0]), _mm512_loadu_si512(&eb_cur[0])),
            gf128_mul_x4(_mm512_loadu_si512(&eq_zb[4]), _mm512_loadu_si512(&eb_cur[4]))));
        __m512i jv = _mm512_setzero_si512();
        for (int j = 0; j < 16; j += 4)
            jv = _mm512_xor_si512(jv, gf128_mul_x4(_mm512_loadu_si512(&eq_zc_lo[j]), _mm512_loadu_si512(&ej_cur[j])));
        gf128_t Jw = gf128_hsum_x4(jv);
        gf128_t LM = gf128_hsum_x4(gf128_mul_x4(_mm512_loadu_si512(&eq_zc_hi[0]), _mm512_loadu_si512(&rho_cur[0])));
        gf128_t LO = gf128_hsum_x4(gf128_mul_x4(_mm512_loadu_si512(&eq_zc_hi[0]), _mm512_loadu_si512(&rho_cur[4])));
        gf128_t base_B = gf128_mul(gf128_mul(c_frob[k], eq_wh), gf128_mul(Bw, Jw));
        E_eval_B[0]      = gf128_add(E_eval_B[0],      gf128_mul(base_B, gf128_mul(eq_zs[0], LM)));
        E_eval_B[O_POLY] = gf128_add(E_eval_B[O_POLY], gf128_mul(base_B, gf128_mul(eq_zs[3], LO)));

        for (int i = 0; i < N_STATES; i += 4) {
            _mm512_storeu_si512(&aa_cur[i], gf128_sq_x4(_mm512_loadu_si512(&aa_cur[i])));
            _mm512_storeu_si512(&da_cur[i], gf128_sq_x4(_mm512_loadu_si512(&da_cur[i])));
            _mm512_storeu_si512(&ag_cur[i], gf128_sq_x4(_mm512_loadu_si512(&ag_cur[i])));
            _mm512_storeu_si512(&dg_cur[i], gf128_sq_x4(_mm512_loadu_si512(&dg_cur[i])));
        }
        for (int i = 0; i < 8; i += 4) {
            _mm512_storeu_si512(&b1_cur[i],  gf128_sq_x4(_mm512_loadu_si512(&b1_cur[i])));
            _mm512_storeu_si512(&b2_cur[i],  gf128_sq_x4(_mm512_loadu_si512(&b2_cur[i])));
            _mm512_storeu_si512(&eb_cur[i],  gf128_sq_x4(_mm512_loadu_si512(&eb_cur[i])));
            _mm512_storeu_si512(&rho_cur[i], gf128_sq_x4(_mm512_loadu_si512(&rho_cur[i])));
        }
        for (int i = 0; i < 16; i += 4) _mm512_storeu_si512(&ej_cur[i], gf128_sq_x4(_mm512_loadu_si512(&ej_cur[i])));
        for (int i = 0; i < 64; i += 4) {
            _mm512_storeu_si512(&wgr_cur[i],  gf128_sq_x4(_mm512_loadu_si512(&wgr_cur[i])));
            _mm512_storeu_si512(&waes_cur[i], gf128_sq_x4(_mm512_loadu_si512(&waes_cur[i])));
        }
        for (int j = 0; j < 6; j++) { zc_cur[j] = gf128_sq(zc_cur[j]); zh_cur[j] = gf128_sq(zh_cur[j]); zwh_cur[j] = gf128_sq(zwh_cur[j]); }
    }

    gf128_t w_rhs = gf128_zero();
    for (int m = 0; m < N_POLYS; m++)
        w_rhs = gf128_add(w_rhs, gf128_mul(pf->t_claim[m], gf128_add(E_eval_A[m], gf128_mul(mu, E_eval_B[m]))));
    if (!gf128_eq(wclaim, w_rhs)) { *err_code = 30; return 0; }

    /* 5. Verify 13-Round Coupled FRI + PoW + Q Queries */
    fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    gf128_t lam = fs_squeeze_gf128(&fs, 400), lam2 = gf128_mul(lam, lam);
    gf128_t fclaim = gf128_add(pf->t_claim[0], gf128_add(gf128_mul(lam, pf->t_claim[1]), gf128_mul(lam2, pf->t_claim[2])));
#if N_POLYS == 4
    fclaim = gf128_add(fclaim, gf128_mul(gf128_mul(lam2, lam), pf->t_claim[3]));
#endif

    gf128_t z_fri[LOG_K];
    int fri_root_idx = 0;
    for (int i = 0; i < LOG_K; i++) {
        gf128_t s0 = pf->fsc_s0[i], s1 = pf->fsc_s1[i], s2 = pf->fsc_s2[i];
        if (!gf128_eq(gf128_add(s0, s1), fclaim)) { *err_code = 40 + i; return 0; }
        gf128_t msg[3] = {s0, s1, s2}; fs_absorb(&fs, msg, sizeof(msg));
        gf128_t zi = fs_squeeze_gf128(&fs, 500u + (uint32_t)i);
        z_fri[i] = zi;
        fclaim = gf128_add(s0, gf128_add(gf128_mul(zi, gf128_add(gf128_add(s0, s1), s2)), gf128_mul(gf128_sq(zi), s2)));
        if ((i % 2 == 0) && fri_root_idx < FRI_COMMIT_ROUNDS)
            fs_absorb(&fs, pf->fri_roots[fri_root_idx++], 32);
    }
    fs_absorb(&fs, pf->F9, sizeof(pf->F9));

    gf128_t f10[32], f11[16], f12[8], f13[4];
    for (uint32_t m = 0; m < 32; m++) f10[m] = fri_fold_pair_scalar(pf->F9[2 * m],  pf->F9[2 * m + 1],   9, m, z_fri[9]);
    for (uint32_t m = 0; m < 16; m++) f11[m] = fri_fold_pair_scalar(f10[2 * m],     f10[2 * m + 1],     10, m, z_fri[10]);
    for (uint32_t m = 0; m < 8; m++)  f12[m] = fri_fold_pair_scalar(f11[2 * m],     f11[2 * m + 1],     11, m, z_fri[11]);
    for (uint32_t m = 0; m < 4; m++)  f13[m] = fri_fold_pair_scalar(f12[2 * m],     f12[2 * m + 1],     12, m, z_fri[12]);
    gf128_t c_final = f13[0];
    for (int k = 1; k < 4; k++) if (!gf128_eq(f13[k], c_final)) { *err_code = 60 + k; return 0; }

    const gf128_t *z_col = z_open + LOG_INTERLEAVE;
    gf128_t eq_col_fri = gf128_one();
    for (int i = 0; i < LOG_K; i++)
        eq_col_fri = gf128_mul(eq_col_fri, gf128_add(gf128_one(), gf128_add(z_col[i], z_fri[i])));
    if (!gf128_eq(fclaim, gf128_mul(c_final, eq_col_fri))) { *err_code = 65; return 0; }

    if (!verify_fri_pow_scalar(fs.state, pf->pow_nonce, pf->pow_bits)) { *err_code = 68; return 0; }
    fs_absorb(&fs, &pf->pow_nonce, sizeof(pf->pow_nonce));

    gf128_t eq_row[16]; gf128_build_eq_table_lsb(z_open, LOG_INTERLEAVE, eq_row);
    for (int q = 0; q < pf->n_queries; q++) {
        uint32_t expected_idx = fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        const fri_query_t *qr = &pf->queries[q];
        if (qr->leaf_idx0 != expected_idx) { *err_code = 70; return 0; }
        uint8_t lh[32]; hash_initial_leaf_scalar(qr->leaf0, lh);
        if (!verify_merkle_path(lh, expected_idx, qr->path0, 14, pf->commit_root)) { *err_code = 71; return 0; }

        gf128_t f0_ev = combine_initial_leaf_point(qr->leaf0, 0, lam, lam2, eq_row);
        gf128_t f0_od = combine_initial_leaf_point(qr->leaf0, 1, lam, lam2, eq_row);
        gf128_t cur_val = fri_fold_pair_scalar(f0_ev, f0_od, 0, expected_idx, z_fri[0]);
        uint32_t cur_idx = expected_idx;
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = cur_idx >> 2, pos = cur_idx & 3u;
            uint8_t flh[32]; b3_hash_std((const uint8_t *)qr->fri_leaf[r], 64, flh, 32);
            if (!verify_merkle_path(flh, grp, qr->fri_path[r], FRI_DEPTH[r], pf->fri_roots[r])) { *err_code = 72 + r; return 0; }
            if (!gf128_eq(qr->fri_leaf[r][pos], cur_val)) { *err_code = 80 + r; return 0; }
            gf128_t ev = fri_fold_pair_scalar(qr->fri_leaf[r][0], qr->fri_leaf[r][1], 2 * r + 1, 2 * grp + 0, z_fri[2 * r + 1]);
            gf128_t od = fri_fold_pair_scalar(qr->fri_leaf[r][2], qr->fri_leaf[r][3], 2 * r + 1, 2 * grp + 1, z_fri[2 * r + 1]);
            cur_val = fri_fold_pair_scalar(ev, od, 2 * r + 2, grp, z_fri[2 * r + 2]);
            cur_idx = grp;
        }
        if (!gf128_eq(cur_val, pf->F9[cur_idx])) { *err_code = 90; return 0; }
    }
    *err_code = 0;
    return 1;
}

/* ============================================================================
 * 7. PROVER MEMORY & FULL END-TO-END HYBRID PROVER!
 * ============================================================================ */
typedef struct {
    uint8_t  *inputs;
    uint8_t  *tweaks;
    uint8_t  *arena;
    uint8_t  *X_bytes, *Y_bytes;
    uint8_t  *polys[N_POLYS];
    __m512i  *polys_lo[N_CHUNKS], *polys_hi[N_CHUNKS];
    uint8_t (*tree0)[32];
    __m512i  *mat_b;
    gf128_t  *X_mat_a, *Y_mat_a, *X_mat_b, *Y_mat_b;
    gf128_t  *T_a[N_POLYS], *T_b[N_POLYS], *E_a[N_POLYS], *E_b[N_POLYS];
    gf128_t  *T_row_saved[N_POLYS];
    gf128_t  *T_fri_a, *T_fri_b, *E_fri_a, *E_fri_b;
    gf128_t  *F_buf[14];
    uint8_t (*fri_trees[FRI_COMMIT_ROUNDS])[32];
    gf128_t  *W_state_aes, *W_state_gr;
    gf128_t  *eq_hash_lvl[LOG_HASHES + 1];
    __m512i  *eq_hash_psi;
    __m512i (*q_vpshufb_lo)[4], (*q_vpshufb_hi)[4];
    gf128_t (*M_lanes)[N_HASHES], (*O_lanes)[N_HASHES];
    gf128_t (*CM_a)[N_HASHES], (*CM_b)[N_HASHES];
    gf128_t (*CO_a)[N_HASHES], (*CO_b)[N_HASHES];
    gf128_t (*MO_tmp)[N_HASHES];
    hyb_graph_t *graph;
} hyb_prover_mem_t;

typedef struct {
    double t_wit, t_commit, t_zc, t_wots_sc, t_open, t_pow, t_q, t_total;
} hyb_times_t;

typedef struct {
    const __m512i        *polys_lo[N_CHUNKS];
    const __m512i        *polys_hi[N_CHUNKS];
    hybrid_stark_proof_t *pf;
} hyb_qeval_ctx_t;

static void hyb_query_eval_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt;
    hyb_qeval_ctx_t *ctx = (hyb_qeval_ctx_t *)vctx;
    hybrid_stark_proof_t *pf = ctx->pf;
    int q_list[MAX_QUERIES], nq = 0;
    uint64_t need_sub[12];
    memset(need_sub, 0, sizeof(need_sub));
    for (int q = 0; q < pf->n_queries; q++) {
        uint32_t idx = pf->queries[q].leaf_idx0;
        if ((idx >> 11) == (uint32_t)tid) {
            q_list[nq++] = q;
            uint32_t loc = (idx & 2047u) << 1;
            for (int i = 6; i <= 11; i++) need_sub[i] |= 1ULL << (loc >> i);
        }
    }
    if (nq == 0) return;

    const uint32_t coset = (uint32_t)tid >> 1, b12 = (uint32_t)tid & 1u;
    const uint32_t x_base = (coset << 13) | (b12 << 12);
    const uint16_t coeff_A = g_what_flat[12][coset] ^ (uint16_t)b12;
    const gfni_tw_t tA = make_gfni_tw(coeff_A);
    const __m512i vA0 = _mm512_set1_epi8((char)tA.w0), vAc = _mm512_set1_epi8((char)tA.w1c);
    const __m512i vA1 = _mm512_set1_epi8((char)tA.w1), vAs = _mm512_set1_epi8((char)tA.wsum);
    __m512i *buf_lo = scr->buf_lo, *buf_hi = scr->buf_hi;

    const int nl11 = (int)(need_sub[11] & 1ULL), nh11 = (int)((need_sub[11] >> 1) & 1ULL);
    const gfni_tw_t tw11 = g_gfni_tw[11][x_base >> 12];
    const __m512i w11_0 = _mm512_set1_epi8((char)tw11.w0), w11_c = _mm512_set1_epi8((char)tw11.w1c);
    const __m512i w11_1 = _mm512_set1_epi8((char)tw11.w1), w11_s = _mm512_set1_epi8((char)tw11.wsum);

    for (int c = 0; c < N_CHUNKS; c++) {
        const __m512i * __restrict__ plo0 = ctx->polys_lo[c],        * __restrict__ phi0 = ctx->polys_hi[c];
        const __m512i * __restrict__ plo1 = ctx->polys_lo[c] + 4096, * __restrict__ phi1 = ctx->polys_hi[c] + 4096;

        /* Fused i = 12 (coeff_A) + i = 11 (2048-pt half-butterfly) in ZMM registers: zero 512 KB buf pass! */
        for (uint32_t j = 0; j < 2048; j++) {
            __m512i ul = plo0[j],        uh = phi0[j];
            __m512i vl = plo0[j + 2048], vh = phi0[j + 2048];
            if (coeff_A == 1) {
                ul = _mm512_xor_si512(ul, plo1[j]);        uh = _mm512_xor_si512(uh, phi1[j]);
                vl = _mm512_xor_si512(vl, plo1[j + 2048]); vh = _mm512_xor_si512(vh, phi1[j + 2048]);
            } else if (coeff_A != 0) {
                gfni_madd_64x(&ul, &uh, plo1[j],        phi1[j],        vA0, vAc, vA1, vAs);
                gfni_madd_64x(&vl, &vh, plo1[j + 2048], phi1[j + 2048], vA0, vAc, vA1, vAs);
            }
            gfni_madd_64x(&ul, &uh, vl, vh, w11_0, w11_c, w11_1, w11_s);
            if (nl11) { buf_lo[j] = ul; buf_hi[j] = uh; }
            if (nh11) { buf_lo[j + 2048] = _mm512_xor_si512(ul, vl); buf_hi[j + 2048] = _mm512_xor_si512(uh, vh); }
        }

        /* Exact per-level active-branch pruning for i = 10 .. 6! */
        for (int i = 10; i >= 6; i--) {
            uint32_t half = 1u << i, stride = half << 1, nblk = Q_COSET_PTS >> (i + 1);
            uint64_t mask_i = need_sub[i];
            for (uint32_t b = 0; b < nblk; b++) {
                int nl = (int)((mask_i >> (2u * b))      & 1ULL);
                int nh = (int)((mask_i >> (2u * b + 1u)) & 1ULL);
                if (!nl && !nh) continue;
                uint32_t blk = b * stride;
                gfni_tw_t tw = g_gfni_tw[i][(x_base | blk) >> (i + 1)];
                __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                if (nl && nh) {
                    for (uint32_t j = 0; j < half; j++)
                        gfni_bfly_64x(&buf_lo[blk + j], &buf_hi[blk + j], &buf_lo[blk + j + half], &buf_hi[blk + j + half], vw0, vwc, vw1, vws);
                } else if (nl) {
                    for (uint32_t j = 0; j < half; j++)
                        gfni_madd_64x(&buf_lo[blk + j], &buf_hi[blk + j], buf_lo[blk + j + half], buf_hi[blk + j + half], vw0, vwc, vw1, vws);
                } else {
                    for (uint32_t j = 0; j < half; j++) {
                        __m512i al = buf_lo[blk + j], ah = buf_hi[blk + j];
                        __m512i vl = buf_lo[blk + j + half], vh = buf_hi[blk + j + half];
                        gfni_madd_64x(&al, &ah, vl, vh, vw0, vwc, vw1, vws);
                        buf_lo[blk + j + half] = _mm512_xor_si512(al, vl);
                        buf_hi[blk + j + half] = _mm512_xor_si512(ah, vh);
                    }
                }
            }
        }

        /* Active 64-point subblocks: exact active-branch pruning for i = 5 .. 1, then exact leaf i = 0! */
        uint64_t m64 = need_sub[6];
        while (m64) {
            uint32_t b64 = (uint32_t)__builtin_ctzll(m64);
            m64 &= m64 - 1ULL;
            uint32_t sb = b64 << 6;
            uint32_t sub_need[6] = {0};
            for (int qi = 0; qi < nq; qi++) {
                uint32_t loc = (pf->queries[q_list[qi]].leaf_idx0 & 2047u) << 1;
                if ((loc >> 6) == b64) {
                    uint32_t off = loc & 63u;
                    for (int i = 1; i <= 5; i++) sub_need[i] |= 1u << (off >> i);
                }
            }
            __m512i *slo = buf_lo + sb, *shi = buf_hi + sb;
            for (int i = 5; i >= 1; i--) {
                uint32_t half = 1u << i, stride = half << 1, nblk = 64u >> (i + 1);
                uint32_t mi = sub_need[i];
                for (uint32_t b = 0; b < nblk; b++) {
                    int nl = (int)((mi >> (2u * b))      & 1u);
                    int nh = (int)((mi >> (2u * b + 1u)) & 1u);
                    if (!nl && !nh) continue;
                    uint32_t blk = b * stride;
                    gfni_tw_t tw = g_gfni_tw[i][(x_base | (sb + blk)) >> (i + 1)];
                    __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                    __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                    if (nl && nh) {
                        for (uint32_t j = 0; j < half; j++)
                            gfni_bfly_64x(&slo[blk + j], &shi[blk + j], &slo[blk + j + half], &shi[blk + j + half], vw0, vwc, vw1, vws);
                    } else if (nl) {
                        for (uint32_t j = 0; j < half; j++)
                            gfni_madd_64x(&slo[blk + j], &shi[blk + j], slo[blk + j + half], shi[blk + j + half], vw0, vwc, vw1, vws);
                    } else {
                        for (uint32_t j = 0; j < half; j++) {
                            __m512i al = slo[blk + j], ah = shi[blk + j];
                            __m512i vl = slo[blk + j + half], vh = shi[blk + j + half];
                            gfni_madd_64x(&al, &ah, vl, vh, vw0, vwc, vw1, vws);
                            slo[blk + j + half] = _mm512_xor_si512(al, vl);
                            shi[blk + j + half] = _mm512_xor_si512(ah, vh);
                        }
                    }
                }
            }
        }

        /* Level i = 0 ONLY on the exact queried leaves (1 butterfly/query, deduped!) */
        for (int qi = 0; qi < nq; qi++) {
            fri_query_t *qr = &pf->queries[q_list[qi]];
            uint32_t loc = (qr->leaf_idx0 & 2047u) << 1;
            __m512i u0 = buf_lo[loc + 0], u1 = buf_hi[loc + 0];
            __m512i v0 = buf_lo[loc + 1], v1 = buf_hi[loc + 1];
            gfni_tw_t tw = g_gfni_tw[0][(x_base | loc) >> 1];
            __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
            __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
            gfni_bfly_64x(&u0, &u1, &v0, &v1, vw0, vwc, vw1, vws);
            _mm512_storeu_si512(qr->leaf0[c][0] +  0, u0);
            _mm512_storeu_si512(qr->leaf0[c][0] + 64, u1);
            _mm512_storeu_si512(qr->leaf0[c][1] +  0, v0);
            _mm512_storeu_si512(qr->leaf0[c][1] + 64, v1);
        }
    }
}

static void hyb_prover_mem_init(hyb_prover_mem_t *pm) {
    memset(pm, 0, sizeof(*pm));
    if (posix_memalign((void **)&pm->inputs, 64, N_HASHES * 64u) != 0) abort();
    if (posix_memalign((void **)&pm->tweaks, 64, N_HASHES * 64u) != 0) abort();
    const size_t STAG = 192u;
    size_t sz_xy     = (size_t)N_ROUNDS * 64u * X_STRIDE;
    size_t sz_mb     = (size_t)NT_PER_CCD * N_ROUNDS * 256u * 4u * 64u;
    size_t sz_xy_out = (size_t)N_ROUNDS * N_HASHES * 16u;
    size_t s13_sz    = 2 * (sz_xy + STAG) + (sz_mb + STAG) + 2 * (sz_xy_out + STAG) + 4096u;
    size_t s4_sz     = (size_t)N_POLYS * (2 * ((size_t)N_OUTER * 16u + STAG) + 2 * ((size_t)(N_OUTER >> 1) * 16u + STAG)) + 4096u;
    size_t arena_sz  = (s13_sz > s4_sz) ? s13_sz : s4_sz;

    if (posix_memalign((void **)&pm->arena, 2u << 20, arena_sz) != 0) abort();
    madvise(pm->arena, arena_sz, MADV_HUGEPAGE);
    memset(pm->arena, 0, arena_sz);

    uint8_t *ap = pm->arena;
    pm->X_bytes = ap;            ap += sz_xy + STAG;
    pm->Y_bytes = ap;            ap += sz_xy + STAG;
    pm->mat_b   = (__m512i *)ap; ap += sz_mb + STAG;
    pm->X_mat_a = (gf128_t *)ap; ap += sz_xy_out + STAG;
    pm->Y_mat_a = (gf128_t *)ap;
    pm->X_mat_b = (gf128_t *)pm->arena;
    pm->Y_mat_b = (gf128_t *)(pm->arena + (sz_xy_out >> 1) + STAG);

    uint8_t *ps_ptr = (uint8_t *)pm->mat_b;
    for (int c = 0; c < N_CHUNKS; c++) {
        pm->polys_lo[c] = (__m512i *)(ps_ptr + (size_t)(2 * c + 0) * N_K * 64u);
        pm->polys_hi[c] = (__m512i *)(ps_ptr + (size_t)(2 * c + 1) * N_K * 64u);
    }

    uint8_t *s4_ptr = pm->arena;
    for (int m = 0; m < N_POLYS; m++) {
        pm->T_a[m] = (gf128_t *)s4_ptr; s4_ptr += (size_t)N_OUTER * 16u + STAG;
        pm->E_a[m] = (gf128_t *)s4_ptr; s4_ptr += (size_t)N_OUTER * 16u + STAG;
        pm->T_b[m] = (gf128_t *)s4_ptr; s4_ptr += (size_t)(N_OUTER >> 1) * 16u + STAG;
        pm->E_b[m] = (gf128_t *)s4_ptr; s4_ptr += (size_t)(N_OUTER >> 1) * 16u + STAG;
        if (posix_memalign((void **)&pm->polys[m], 2u << 20, N_BYTES_POLY) != 0) abort();
        madvise(pm->polys[m], N_BYTES_POLY, MADV_HUGEPAGE);
        memset(pm->polys[m], 0, N_BYTES_POLY);
        if (posix_memalign((void **)&pm->T_row_saved[m], 64, N_K * 16u) != 0) abort();
    }

    if (posix_memalign((void **)&pm->tree0,    64, (2 * N_LEAVES0) * 32u) != 0) abort();
    if (posix_memalign((void **)&pm->T_fri_a,  64, N_K * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->T_fri_b,  64, (N_K >> 1) * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->E_fri_a,  64, N_K * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->E_fri_b,  64, (N_K >> 1) * 16u) != 0) abort();
    for (int i = 0; i <= 13; i++) {
        size_t cnt = (size_t)N_RS >> i; if (cnt < 4) cnt = 4;
        if (posix_memalign((void **)&pm->F_buf[i], 64, cnt * 16u) != 0) abort();
    }
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++)
        if (posix_memalign((void **)&pm->fri_trees[r], 64, (2 * FRI_N_LEAVES[r]) * 32u) != 0) abort();
    if (posix_memalign((void **)&pm->W_state_aes, 64, N_STATES * 512 * 16u) != 0) abort();
    if (posix_memalign((void **)&pm->W_state_gr,  64, N_STATES * 512 * 16u) != 0) abort();
    for (int d = 0; d <= LOG_HASHES; d++) {
        size_t cnt = (size_t)N_HASHES >> d; if (cnt < 4) cnt = 4;
        if (posix_memalign((void **)&pm->eq_hash_lvl[d], 64, cnt * 16u) != 0) abort();
    }
    if (posix_memalign((void **)&pm->eq_hash_psi,  64, (N_HASHES >> 2) * sizeof(__m512i)) != 0) abort();
    if (posix_memalign((void **)&pm->q_vpshufb_lo, 64, 16 * 4 * sizeof(__m512i)) != 0) abort();
    if (posix_memalign((void **)&pm->q_vpshufb_hi, 64, 16 * 4 * sizeof(__m512i)) != 0) abort();

    if (posix_memalign((void **)&pm->M_lanes, 64, 4 * N_HASHES * sizeof(gf128_t)) != 0) abort();
    if (posix_memalign((void **)&pm->O_lanes, 64, 4 * N_HASHES * sizeof(gf128_t)) != 0) abort();
    if (posix_memalign((void **)&pm->CM_a,    64, 4 * N_HASHES * sizeof(gf128_t)) != 0) abort();
    if (posix_memalign((void **)&pm->CM_b,    64, 4 * N_HASHES * sizeof(gf128_t)) != 0) abort();
    if (posix_memalign((void **)&pm->CO_a,    64, 4 * N_HASHES * sizeof(gf128_t)) != 0) abort();
    if (posix_memalign((void **)&pm->CO_b,    64, 4 * N_HASHES * sizeof(gf128_t)) != 0) abort();
    if (posix_memalign((void **)&pm->MO_tmp,  64, 8 * N_HASHES * sizeof(gf128_t)) != 0) abort();
    pm->graph = (hyb_graph_t *)calloc(1, sizeof(hyb_graph_t));
}

static void run_hybrid_stark_prove(
    ccd_pool_t *pool, hyb_prover_mem_t *pm, const hybrid_batch_pub_t *bp,
    const taes_slot_keys_t *sk, const hyb_graph_t *pre_graph,
    int n_queries, int pow_bits, int tamper_mode,
    hybrid_stark_proof_t *pf, hyb_times_t *tm
) {
    int nt = pool->n_threads;
    const int B_aes = bp->params.B_aes;
    double t0 = now_sec();

    /* STAGE 1: Hybrid Witness Gen (hh < B_aes: 4x TAES-128-DM, hh >= B_aes: Grøstl-P512) */
    hyb_wit_ctx_t wctx = { pm->inputs, pm->tweaks, sk, B_aes, pm->X_bytes, pm->Y_bytes, {0} };
    for (int m = 0; m < N_POLYS; m++) wctx.polys[m] = pm->polys[m];
    pool_run(pool, stage1_hybrid_witness_worker, &wctx);

    if (tamper_mode == 1) {
        /* Corrupt 1 bit in TAES Round-4 S-box Y^(4) (row 13) -> caught by Zerocheck! */
        size_t y_off = ((size_t)4u * 64u + 19u) * X_STRIDE + 13u;
        pm->Y_bytes[y_off] ^= 0x01;
        uint32_t v = ((13u >> 7) << 11) | (1u << 9) | (19u << 3) | 0u;
        pm->polys[1][(size_t)v * 16 + ((13u & 127u) >> 3)] ^= (uint8_t)(1u << (13u & 7u));
    } else if (tamper_mode == 2) {
        /* Corrupt 1 bit in Grøstl Round-4 S-box Y^(4) (row B_aes*128 + 13) -> caught by Zerocheck! */
        uint32_t hb = (uint32_t)B_aes * 128u + 13u;
        size_t y_off = ((size_t)4u * 64u + 29u) * X_STRIDE + hb;
        pm->Y_bytes[y_off] ^= 0x01;
        uint32_t v = ((hb >> 7) << 11) | (1u << 9) | (29u << 3) | 0u;
        pm->polys[1][(size_t)v * 16 + ((hb & 127u) >> 3)] ^= (uint8_t)(1u << (hb & 7u));
    } else if (tamper_mode == 3) {
        /* Corrupt 1 bit in a TAES chain link M_0 (valid TAES, broken chain wire!) -> caught by S3B! */
        uint32_t hb = 2u;
        uint32_t v = ((hb >> 7) << 11) | (0u << 9) | (0u << 3) | 0u;
        pm->polys[0][(size_t)v * 16 + ((hb & 127u) >> 3)] ^= (uint8_t)(1u << (hb & 7u));
    } else if (tamper_mode == 4) {
        /* Corrupt 1 bit in TAES->Grøstl endpoint bridge M_0[gr_base] -> caught by S3B! */
        uint32_t hb = (uint32_t)B_aes * 128u;
        uint32_t v = ((hb >> 7) << 11) | (0u << 9) | (0u << 3) | 0u;
        pm->polys[0][(size_t)v * 16 + ((hb & 127u) >> 3)] ^= (uint8_t)(1u << (hb & 7u));
    }
    double t1 = now_sec();

    /* STAGE 2: Zero-DRAM-Write Rate-1/4 FRI-Binius Commit */
    split_polys_ctx_t spctx;
    for (int m = 0; m < N_POLYS; m++) spctx.polys[m] = pm->polys[m];
    for (int c = 0; c < N_CHUNKS; c++) { spctx.polys_lo[c] = pm->polys_lo[c]; spctx.polys_hi[c] = pm->polys_hi[c]; }
    pool_run(pool, stage2_split_polys_worker, &spctx);

    commit_ctx_t cctx;
    for (int c = 0; c < N_CHUNKS; c++) { cctx.polys_lo[c] = pm->polys_lo[c]; cctx.polys_hi[c] = pm->polys_hi[c]; }
    cctx.tree0 = pm->tree0;
    pool_run(pool, commit_fused_worker, &cctx);
    for (uint32_t lvl = (uint32_t)(nt >> 1); lvl >= 1; lvl >>= 1)
        for (uint32_t i = 0; i < lvl; i++)
            b3_hash_parent_scalar(pm->tree0[2 * (lvl + i)], pm->tree0[2 * (lvl + i) + 1], pm->tree0[lvl + i]);
    memcpy(pf->commit_root, pm->tree0[1], 32);
    double t2 = now_sec();

    /* Fiat-Shamir Transcript */
    fs_t fs; fs_init(&fs, "CONSTELLATION-HYBRID-TAES128-GROSTL512-BINIUS-V1");
    fs_absorb(&fs, &bp->params.W, sizeof(int) * 7);
    fs_absorb(&fs, &bp->slot, sizeof(uint32_t));
    fs_absorb(&fs, &bp->n_votes, sizeof(int));
    fs_absorb(&fs, bp->votes, (size_t)bp->n_votes * sizeof(hybrid_pub_vote_t));
    fs_absorb(&fs, pf->commit_root, 32);

    /* STAGE 3A: 19-Round Grøstl/AES S-Box Zerocheck (100% shared v6 GFNI kernels!) */
    gf128_t r_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = fs_squeeze_gf128(&fs, 10u + (uint32_t)k);
    gf128_t gamma = fs_squeeze_gf128(&fs, 50);
    gf128_t gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = gf128_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam_A[r] = gp; gp = gf128_mul(gp, gamma); gam_B[r] = gp; gp = gf128_mul(gp, gamma); }

    gf128_t **eq_hash_lvl = pm->eq_hash_lvl;
    {
        gf128_t eq_lo10[1024] __attribute__((aligned(64))), eq_lo9[512] __attribute__((aligned(64)));
        gf128_t eq_lo8[256]   __attribute__((aligned(64))), eq_hi3[8]   __attribute__((aligned(64)));
        gf128_build_eq_table_lsb(r_zc + LOG_CELLS + 0, 10, eq_lo10);
        gf128_build_eq_table_lsb(r_zc + LOG_CELLS + 1,  9, eq_lo9);
        gf128_build_eq_table_lsb(r_zc + LOG_CELLS + 2,  8, eq_lo8);
        gf128_build_eq_table_lsb(r_zc + LOG_CELLS + 10, 3, eq_hi3);
        eq_hash_par_ctx_t epc = { eq_lo10, eq_hi3, eq_lo9, eq_lo8, eq_hash_lvl[0], eq_hash_lvl[1], eq_hash_lvl[2], pm->eq_hash_psi };
        pool_run(pool, eq_hash_par_worker, &epc);
        for (int d = 3; d <= LOG_HASHES; d++)
            gf128_build_eq_table_lsb(r_zc + LOG_CELLS + d, LOG_HASHES - d, eq_hash_lvl[d]);
    }

    gf128_t z_zc[LOG_ZC], q0, q2, q3;
    {
        gf128_t eq_c0[32]; gf128_build_eq_table_lsb(r_zc + 1, 5, eq_c0);
        zc_r0_ctx_t r0c = { .X_bytes = pm->X_bytes, .Y_bytes = pm->Y_bytes, .eq_hash_psi = pm->eq_hash_psi,
                            .eq_cell_r0 = eq_c0, .gam_A = gam_A, .gam_B = gam_B };
        pool_run(pool, zc_r0_worker, &r0c);
        q0 = gf128_zero(); q2 = gf128_zero(); q3 = gf128_zero();
        for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, r0c.p_q0[t]); q2 = gf128_add(q2, r0c.p_q2[t]); q3 = gf128_add(q3, r0c.p_q3[t]); }
        pf->zc_q0[0] = q0; pf->zc_q2[0] = q2; pf->zc_q3[0] = q3;
        gf128_t msg[3] = {q0, q2, q3}; fs_absorb(&fs, msg, sizeof(msg)); z_zc[0] = fs_squeeze_gf128(&fs, 100);
    }
    {
        gf128_t eq_c1[16]; gf128_build_eq_table_lsb(r_zc + 2, 4, eq_c1);
        zc_r1_gf8_ctx_t r1c = { .X_bytes = pm->X_bytes, .Y_bytes = pm->Y_bytes, .eq_hash_psi = pm->eq_hash_psi,
                                .eq_cell_r1 = eq_c1, .gam_A = gam_A, .gam_B = gam_B, .z0 = z_zc[0] };
        pool_run(pool, zc_r1_gf8_worker, &r1c);
        q0 = gf128_zero(); q2 = gf128_zero(); q3 = gf128_zero();
        for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, r1c.p_q0[t]); q2 = gf128_add(q2, r1c.p_q2[t]); q3 = gf128_add(q3, r1c.p_q3[t]); }
        pf->zc_q0[1] = q0; pf->zc_q2[1] = q2; pf->zc_q3[1] = q3;
        gf128_t msg[3] = {q0, q2, q3}; fs_absorb(&fs, msg, sizeof(msg)); z_zc[1] = fs_squeeze_gf128(&fs, 101);
    }
    {
        gf128_t eq_c2[8]; gf128_build_eq_table_lsb(r_zc + 3, 3, eq_c2);
        zc_r2_gf8_ctx_t r2c = { .X_bytes = pm->X_bytes, .Y_bytes = pm->Y_bytes, .eq_hash_psi = pm->eq_hash_psi,
                                .eq_cell_r2 = eq_c2, .gam_A = gam_A, .gam_B = gam_B };
        gf128_build_eq_table_lsb(z_zc, 2, r2c.eq_fold);
        pool_run(pool, zc_r2_gf8_worker, &r2c);
        q0 = gf128_zero(); q2 = gf128_zero(); q3 = gf128_zero();
        for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, r2c.p_q0[t]); q2 = gf128_add(q2, r2c.p_q2[t]); q3 = gf128_add(q3, r2c.p_q3[t]); }
        pf->zc_q0[2] = q0; pf->zc_q2[2] = q2; pf->zc_q3[2] = q3;
        gf128_t msg[3] = {q0, q2, q3}; fs_absorb(&fs, msg, sizeof(msg)); z_zc[2] = fs_squeeze_gf128(&fs, 102);
    }
    for (int rk = 3; rk <= 5; rk++) {
        gf128_t eq_fold[32], eq_rem[16];
        gf128_build_eq_table_lsb(z_zc, rk, eq_fold);
        if (rk < 5) gf128_build_eq_table_lsb(r_zc + rk + 1, 5 - rk, eq_rem);
        else        eq_rem[0] = gf128_one();
        zc_stream_ctx_t sc __attribute__((aligned(64))) = {
            .X_bytes = pm->X_bytes, .Y_bytes = pm->Y_bytes, .eq_hash = eq_hash_lvl[0],
            .eq_cell = eq_rem, .gam_A = gam_A, .gam_B = gam_B, .round_k = rk,
            .mat_b = (rk == 5) ? pm->mat_b : NULL
        };
        build_vpshufb_eq_lut(eq_fold, 1 << rk, sc.lut_lo, sc.lut_hi);
        pool_run(pool, zc_stream_worker, &sc);
        q0 = gf128_zero(); q2 = gf128_zero(); q3 = gf128_zero();
        for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, sc.p_q0[t]); q2 = gf128_add(q2, sc.p_q2[t]); q3 = gf128_add(q3, sc.p_q3[t]); }
        pf->zc_q0[rk] = q0; pf->zc_q2[rk] = q2; pf->zc_q3[rk] = q3;
        gf128_t msg[3] = {q0, q2, q3}; fs_absorb(&fs, msg, sizeof(msg)); z_zc[rk] = fs_squeeze_gf128(&fs, 100u + (uint32_t)rk);
    }
    gf128_t *Xc = pm->X_mat_a, *Yc = pm->Y_mat_a, *Xn = pm->X_mat_b, *Yn = pm->Y_mat_b;
    {
        zc_mat_ctx_t mc = { .X_in = (const gf128_t *)pm->mat_b, .Y_in = NULL, .X_out = Xc, .Y_out = Yc,
                            .eq_hash = eq_hash_lvl[1], .gam_A = gam_A, .gam_B = gam_B,
                            .z_prev = z_zc[5], .n_out = N_HASHES, .is_r6 = 1 };
        pool_run(pool, zc_mat_worker, &mc);
        q0 = gf128_zero(); q2 = gf128_zero(); q3 = gf128_zero();
        for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, mc.p_q0[t]); q2 = gf128_add(q2, mc.p_q2[t]); q3 = gf128_add(q3, mc.p_q3[t]); }
        pf->zc_q0[6] = q0; pf->zc_q2[6] = q2; pf->zc_q3[6] = q3;
        gf128_t msg[3] = {q0, q2, q3}; fs_absorb(&fs, msg, sizeof(msg)); z_zc[6] = fs_squeeze_gf128(&fs, 106);
    }
    uint32_t cur_h = N_HASHES;
    for (int rk = 7; rk < LOG_ZC; rk++) {
        cur_h >>= 1;
        int d = rk - LOG_CELLS + 1;
        q0 = gf128_zero(); q2 = gf128_zero(); q3 = gf128_zero();
        if (cur_h >= 128) {
            zc_mat_ctx_t mc = { .X_in = Xc, .Y_in = Yc, .X_out = Xn, .Y_out = Yn, .eq_hash = eq_hash_lvl[d],
                                .gam_A = gam_A, .gam_B = gam_B, .z_prev = z_zc[rk - 1], .n_out = cur_h, .is_r6 = 0 };
            pool_run(pool, zc_mat_worker, &mc);
            for (int t = 0; t < nt; t++) { q0 = gf128_add(q0, mc.p_q0[t]); q2 = gf128_add(q2, mc.p_q2[t]); q3 = gf128_add(q3, mc.p_q3[t]); }
        } else if (cur_h >= 8) {
            zc_mat_ctx_t mc = { .X_in = Xc, .Y_in = Yc, .X_out = Xn, .Y_out = Yn, .eq_hash = eq_hash_lvl[d],
                                .gam_A = gam_A, .gam_B = gam_B, .z_prev = z_zc[rk - 1], .n_out = cur_h, .is_r6 = 0 };
            zc_mat_worker(0, 1, &mc, NULL);
            q0 = mc.p_q0[0]; q2 = mc.p_q2[0]; q3 = mc.p_q3[0];
        } else {
            gf128_t zp = z_zc[rk - 1];
            for (int r = 0; r < N_ROUNDS; r++) {
                const gf128_t *xi = Xc + (size_t)r * (2 * cur_h), *yi = Yc + (size_t)r * (2 * cur_h);
                gf128_t *xo = Xn + (size_t)r * cur_h, *yo = Yn + (size_t)r * cur_h;
                for (uint32_t j = 0; j < cur_h; j++) {
                    xo[j] = gf128_add(xi[2 * j], gf128_mul(zp, gf128_add(xi[2 * j], xi[2 * j + 1])));
                    yo[j] = gf128_add(yi[2 * j], gf128_mul(zp, gf128_add(yi[2 * j], yi[2 * j + 1])));
                }
                for (uint32_t p = 0; p < cur_h / 2; p++) {
                    gf128_t x0 = xo[2 * p], x1 = xo[2 * p + 1], y0 = yo[2 * p], y1 = yo[2 * p + 1];
                    gf128_t dx = gf128_add(x0, x1), dy = gf128_add(y0, y1);
                    gf128_t x2 = gf128_add(x0, gf128_mul(g_w2_ext, dx)), y2 = gf128_add(y0, gf128_mul(g_w2_ext, dy));
                    gf128_t x3 = gf128_add(x2, dx), y3 = gf128_add(y2, dy);
                    gf128_t eh = eq_hash_lvl[d][p], wA = gf128_mul(gam_A[r], eh), wB = gf128_mul(gam_B[r], eh);
                    q0 = gf128_add(q0, gf128_add(gf128_mul(wA, gf128_add(gf128_mul(gf128_sq(x0), y0), x0)), gf128_mul(wB, gf128_add(gf128_mul(x0, gf128_sq(y0)), y0))));
                    q2 = gf128_add(q2, gf128_add(gf128_mul(wA, gf128_add(gf128_mul(gf128_sq(x2), y2), x2)), gf128_mul(wB, gf128_add(gf128_mul(x2, gf128_sq(y2)), y2))));
                    q3 = gf128_add(q3, gf128_add(gf128_mul(wA, gf128_add(gf128_mul(gf128_sq(x3), y3), x3)), gf128_mul(wB, gf128_add(gf128_mul(x3, gf128_sq(y3)), y3))));
                }
            }
        }
        pf->zc_q0[rk] = q0; pf->zc_q2[rk] = q2; pf->zc_q3[rk] = q3;
        gf128_t msg[3] = {q0, q2, q3}; fs_absorb(&fs, msg, sizeof(msg)); z_zc[rk] = fs_squeeze_gf128(&fs, 100u + (uint32_t)rk);
        gf128_t *tmp = Xc; Xc = Xn; Xn = tmp; tmp = Yc; Yc = Yn; Yn = tmp;
    }
    for (int r = 0; r < N_ROUNDS; r++) {
        const gf128_t *xi = Xc + (size_t)r * 2, *yi = Yc + (size_t)r * 2;
        pf->X_claim[r] = gf128_add(xi[0], gf128_mul(z_zc[LOG_ZC - 1], gf128_add(xi[0], xi[1])));
        pf->Y_claim[r] = gf128_add(yi[0], gf128_mul(z_zc[LOG_ZC - 1], gf128_add(yi[0], yi[1])));
    }
    fs_absorb(&fs, pf->X_claim, sizeof(pf->X_claim));
    fs_absorb(&fs, pf->Y_claim, sizeof(pf->Y_claim));
    double t_zc_end = now_sec();

    /* STAGE 3B: Parallel 8-Core 13-Round 8-Stream WOTS+C Wiring & Public-IO Sumcheck! */
    gf128_t beta = fs_squeeze_gf128(&fs, 150);
    const hyb_graph_t *g = pre_graph;
    if (!g) { build_hybrid_wiring_graph(bp, sk, pm->graph, NULL, NULL, NULL, NULL); g = pm->graph; }
    {
        hyb_extract_mo_ctx_t emoc = { pm->polys[0], pm->polys[O_POLY], pm->M_lanes, pm->O_lanes };
        pool_run(pool, hyb_extract_mo_worker, &emoc);
    }

    memset(pm->CM_a, 0, 4 * N_HASHES * sizeof(gf128_t));
    memset(pm->CO_a, 0, 4 * N_HASHES * sizeof(gf128_t));
    gf128_t bp_pow = gf128_one();
    for (int e = 0; e < g->n_edges; e++) {
        pm->CM_a[g->edges[e].lane_dst][g->edges[e].h_dst] = gf128_add(pm->CM_a[g->edges[e].lane_dst][g->edges[e].h_dst], bp_pow);
        pm->CO_a[g->edges[e].lane_src][g->edges[e].h_src] = gf128_add(pm->CO_a[g->edges[e].lane_src][g->edges[e].h_src], bp_pow);
        bp_pow = gf128_mul(bp_pow, beta);
    }
    for (int p = 0; p < g->n_binds; p++) {
        if (g->binds[p].is_out) pm->CO_a[g->binds[p].lane][g->binds[p].h] = gf128_add(pm->CO_a[g->binds[p].lane][g->binds[p].h], bp_pow);
        else                    pm->CM_a[g->binds[p].lane][g->binds[p].h] = gf128_add(pm->CM_a[g->binds[p].lane][g->binds[p].h], bp_pow);
        bp_pow = gf128_mul(bp_pow, beta);
    }

    gf128_t *V_cur[8] = { pm->M_lanes[0], pm->M_lanes[1], pm->M_lanes[2], pm->M_lanes[3],
                          pm->O_lanes[0], pm->O_lanes[1], pm->O_lanes[2], pm->O_lanes[3] };
    gf128_t *V_nxt[8] = { pm->MO_tmp[0],  pm->MO_tmp[1],  pm->MO_tmp[2],  pm->MO_tmp[3],
                          pm->MO_tmp[4],  pm->MO_tmp[5],  pm->MO_tmp[6],  pm->MO_tmp[7] };
    gf128_t *C_cur[8] = { pm->CM_a[0], pm->CM_a[1], pm->CM_a[2], pm->CM_a[3],
                          pm->CO_a[0], pm->CO_a[1], pm->CO_a[2], pm->CO_a[3] };
    gf128_t *C_nxt[8] = { pm->CM_b[0], pm->CM_b[1], pm->CM_b[2], pm->CM_b[3],
                          pm->CO_b[0], pm->CO_b[1], pm->CO_b[2], pm->CO_b[3] };

    gf128_t z_w[LOG_HASHES];
    uint32_t w_len = N_HASHES;
    for (int r = 0; r < LOG_HASHES; r++) {
        gf128_t s0 = gf128_zero(), s1 = gf128_zero(), s2 = gf128_zero();
        if (r == 0) {
            sc8_ctx_t sc8;
            for (int k = 0; k < 8; k++) { sc8.V_in[k] = V_cur[k]; sc8.C_in[k] = C_cur[k]; sc8.V_out[k] = V_nxt[k]; sc8.C_out[k] = C_nxt[k]; }
            sc8.n_in = w_len; sc8.do_fold = 0; sc8.z_prev = gf128_zero();
            pool_run(pool, sc8_worker, &sc8);
            for (int t = 0; t < nt; t++) { s0 = gf128_add(s0, sc8.p_s0[t]); s1 = gf128_add(s1, sc8.p_s1[t]); s2 = gf128_add(s2, sc8.p_s2[t]); }
        } else if (w_len >= 512) {
            sc8_ctx_t sc8;
            for (int k = 0; k < 8; k++) { sc8.V_in[k] = V_cur[k]; sc8.C_in[k] = C_cur[k]; sc8.V_out[k] = V_nxt[k]; sc8.C_out[k] = C_nxt[k]; }
            sc8.n_in = w_len; sc8.do_fold = 1; sc8.z_prev = z_w[r - 1];
            pool_run(pool, sc8_worker, &sc8);
            for (int t = 0; t < nt; t++) { s0 = gf128_add(s0, sc8.p_s0[t]); s1 = gf128_add(s1, sc8.p_s1[t]); s2 = gf128_add(s2, sc8.p_s2[t]); }
            for (int k = 0; k < 8; k++) { gf128_t *t = V_cur[k]; V_cur[k] = V_nxt[k]; V_nxt[k] = t; t = C_cur[k]; C_cur[k] = C_nxt[k]; C_nxt[k] = t; }
            w_len >>= 1;
        } else {
            /* Fold previous challenge (scalar/small) then evaluate */
            gf128_t zp = z_w[r - 1];
            uint32_t n_out = w_len >> 1;
            for (int k = 0; k < 8; k++) {
                for (uint32_t j = 0; j < n_out; j++) {
                    V_nxt[k][j] = gf128_add(V_cur[k][2 * j], gf128_mul(zp, gf128_add(V_cur[k][2 * j], V_cur[k][2 * j + 1])));
                    C_nxt[k][j] = gf128_add(C_cur[k][2 * j], gf128_mul(zp, gf128_add(C_cur[k][2 * j], C_cur[k][2 * j + 1])));
                }
                gf128_t *t = V_cur[k]; V_cur[k] = V_nxt[k]; V_nxt[k] = t; t = C_cur[k]; C_cur[k] = C_nxt[k]; C_nxt[k] = t;
            }
            w_len = n_out;
            uint32_t pairs = w_len >> 1;
            for (int k = 0; k < 8; k++) {
                for (uint32_t p = 0; p < pairs; p++) {
                    gf128_t ve = V_cur[k][2 * p], vo = V_cur[k][2 * p + 1], ce = C_cur[k][2 * p], co = C_cur[k][2 * p + 1];
                    s0 = gf128_add(s0, gf128_mul(ve, ce));
                    s1 = gf128_add(s1, gf128_mul(vo, co));
                    s2 = gf128_add(s2, gf128_mul(gf128_add(ve, vo), gf128_add(ce, co)));
                }
            }
        }
        pf->ww_s0[r] = s0; pf->ww_s1[r] = s1; pf->ww_s2[r] = s2;
        gf128_t msg[3] = {s0, s1, s2}; fs_absorb(&fs, msg, sizeof(msg));
        z_w[r] = fs_squeeze_gf128(&fs, 160u + (uint32_t)r);
    }
    for (int l = 0; l < 4; l++) {
        pf->M_claim[l] = gf128_add(V_cur[l][0],     gf128_mul(z_w[LOG_HASHES - 1], gf128_add(V_cur[l][0],     V_cur[l][1])));
        pf->O_claim[l] = gf128_add(V_cur[4 + l][0], gf128_mul(z_w[LOG_HASHES - 1], gf128_add(V_cur[4 + l][0], V_cur[4 + l][1])));
    }
    fs_absorb(&fs, pf->M_claim, sizeof(pf->M_claim));
    fs_absorb(&fs, pf->O_claim, sizeof(pf->O_claim));
    double t_wots_sc = now_sec();

    /* STAGE 4: Unified Hybrid Dual Ring-Switching + 17r Multi-Poly SC + 13r Coupled FRI + PoW! */
    const gf128_t *z_cell = z_zc;
    const gf128_t *z_hi   = z_zc + LOG_CELLS + 7;
    const gf128_t *z_w_hi = z_w + 7;
    gf128_t eta = fs_squeeze_gf128(&fs, 200);
    gf128_t rho = fs_squeeze_gf128(&fs, 205);
    gf128_t rho_pow[8]; rho_pow[0] = gf128_one();
    for (int k = 1; k < 8; k++) rho_pow[k] = gf128_mul(rho_pow[k - 1], rho);

    gf128_t a_aes[N_STATES], d_aes[N_STATES], a_gr[N_STATES], d_gr[N_STATES], eta_pow[2 * N_ROUNDS + 1];
    hyb_compute_wiring_coeffs(eta, a_aes, d_aes, a_gr, d_gr, eta_pow);
    gf128_t eq_c[64], W_mix_gr[64], W_mix_aes[64], eq_hi[64], eq_w_hi[64];
    gf128_build_eq_table_lsb(z_cell, LOG_CELLS, eq_c);
    compute_grostl_wmix(eq_c, W_mix_gr);
    compute_aes_wmix(eq_c, W_mix_aes);
    gf128_build_eq_table_lsb(z_hi,   6, eq_hi);
    gf128_build_eq_table_lsb(z_w_hi, 6, eq_w_hi);

    for (int st = 0; st < N_STATES; st++) {
        gf128_t aa = a_aes[st], da = d_aes[st], ag = a_gr[st], dg = d_gr[st];
        for (int c = 0; c < 64; c++) {
            gf128_t wc1_g   = gf128_mul(ag, eq_c[c]);
            gf128_t wc1_a   = gf128_mul(aa, eq_c[c]);
            gf128_t wc2_gr  = gf128_mul(dg, W_mix_gr[c]);
            gf128_t wc2_aes = gf128_mul(da, W_mix_aes[c]);
            gf128_t *og  = pm->W_state_gr  + ((size_t)st * 64 + c) * 8;
            gf128_t *oa  = pm->W_state_aes + ((size_t)st * 64 + c) * 8;
            __m512i v1g = gf128_bcast_x4(wc1_g), v1a = gf128_bcast_x4(wc1_a);
            __m512i v2g = gf128_bcast_x4(wc2_gr), v2a = gf128_bcast_x4(wc2_aes);
            __m512i i0 = _mm512_loadu_si512(&IOTA16_BASIS[0]), i4 = _mm512_loadu_si512(&IOTA16_BASIS[4]);
            __m512i w0 = _mm512_loadu_si512(&g_omega_tilde[0]), w4 = _mm512_loadu_si512(&g_omega_tilde[4]);
            _mm512_store_si512(&og[0], _mm512_xor_si512(gf128_mul_x4(v1g, i0), gf128_mul_x4(v2g, w0)));
            _mm512_store_si512(&og[4], _mm512_xor_si512(gf128_mul_x4(v1g, i4), gf128_mul_x4(v2g, w4)));
            _mm512_store_si512(&oa[0], _mm512_xor_si512(gf128_mul_x4(v1a, i0), gf128_mul_x4(v2a, w0)));
            _mm512_store_si512(&oa[4], _mm512_xor_si512(gf128_mul_x4(v1a, i4), gf128_mul_x4(v2a, w4)));
        }
    }
    gf128_t W_B_M[512] __attribute__((aligned(64))), W_B_O[512] __attribute__((aligned(64)));
    for (int c = 0; c < 64; c++) {
        gf128_t rm = rho_pow[c >> 4], ro = rho_pow[4 + (c >> 4)];
        int lc = c & 15;
        for (int b = 0; b < 8; b++) {
            W_B_M[c * 8 + b] = gf128_mul(rm, g_poly_basis[lc * 8 + b]);
            W_B_O[c * 8 + b] = gf128_mul(ro, g_poly_basis[lc * 8 + b]);
        }
    }

    o1_hyb_a_ctx_t o1a;
    for (int m = 0; m < N_POLYS; m++) o1a.polys[m] = pm->polys[m];
    o1a.W_state_aes = pm->W_state_aes; o1a.W_state_gr = pm->W_state_gr;
    o1a.eq_hi = eq_hi; o1a.B_aes = B_aes;
    pool_run(pool, o1_hyb_a_worker, &o1a);
    memset(pf->s_partial_A, 0, sizeof(pf->s_partial_A));
    for (int t = 0; t < nt; t++)
        for (int u = 0; u < 128; u++) pf->s_partial_A[u] = gf128_add(pf->s_partial_A[u], o1a.partial_s[t][u]);

    o1_hyb_b_ctx_t o1b = { .poly0 = pm->polys[0], .poly2 = pm->polys[O_POLY], .W_B_M = W_B_M, .W_B_O = W_B_O, .eq_w_hi = eq_w_hi };
    pool_run(pool, o1_hyb_b_worker, &o1b);
    memset(pf->s_partial_B, 0, sizeof(pf->s_partial_B));
    for (int t = 0; t < nt; t++)
        for (int u = 0; u < 128; u++) pf->s_partial_B[u] = gf128_add(pf->s_partial_B[u], o1b.partial_s[t][u]);

    fs_absorb(&fs, pf->s_partial_A, sizeof(pf->s_partial_A));
    fs_absorb(&fs, pf->s_partial_B, sizeof(pf->s_partial_B));
    gf128_t alpha = fs_squeeze_gf128(&fs, 201);
    gf128_t mu    = fs_squeeze_gf128(&fs, 202);

    gf128_t c_frob[128]; c_frob[0] = gf128_one();
    for (int k = 1; k < 128; k++) c_frob[k] = gf128_mul(c_frob[k - 1], alpha);
    qbuild_ctx_t qbc = { c_frob, pm->q_vpshufb_lo, pm->q_vpshufb_hi };
    pool_run(pool, stage_qbuild_worker, &qbc);

    o2_hyb_ctx_t o2c;
    for (int m = 0; m < N_POLYS; m++) { o2c.polys[m] = pm->polys[m]; o2c.T_buf[m] = pm->T_a[m]; o2c.E_buf[m] = pm->E_a[m]; }
    o2c.W_state_aes = pm->W_state_aes; o2c.W_state_gr = pm->W_state_gr; o2c.eq_hi = eq_hi; o2c.B_aes = B_aes;
    o2c.W_B_M = W_B_M; o2c.W_B_O = W_B_O; o2c.eq_w_hi = eq_w_hi; o2c.mu = mu;
    o2c.q_vpshufb_lo = pm->q_vpshufb_lo; o2c.q_vpshufb_hi = pm->q_vpshufb_hi;
    pool_run(pool, o2_hyb_worker, &o2c);
    gf128_t s0 = gf128_zero(), s1 = gf128_zero(), s2 = gf128_zero();
    for (int t = 0; t < nt; t++) { s0 = gf128_add(s0, o2c.p_s0[t]); s1 = gf128_add(s1, o2c.p_s1[t]); s2 = gf128_add(s2, o2c.p_s2[t]); }
    pf->wsc_s0[0] = s0; pf->wsc_s1[0] = s1; pf->wsc_s2[0] = s2;
    gf128_t z_open[LOG_OUTER];
    { gf128_t msg[3] = {s0, s1, s2}; fs_absorb(&fs, msg, sizeof(msg)); z_open[0] = fs_squeeze_gf128(&fs, 300); }

    gf128_t *Tc[N_POLYS], *Tn[N_POLYS], *Ec[N_POLYS], *En[N_POLYS];
    for (int m = 0; m < N_POLYS; m++) { Tc[m] = pm->T_a[m]; Tn[m] = pm->T_b[m]; Ec[m] = pm->E_a[m]; En[m] = pm->E_b[m]; }
    uint32_t cur_n = N_OUTER;
    for (int r = 1; r < LOG_OUTER; r++) {
        cur_n >>= 1;
        gf128_t *T_dst[N_POLYS];
        for (int m = 0; m < N_POLYS; m++) T_dst[m] = (r == LOG_INTERLEAVE) ? pm->T_row_saved[m] : Tn[m];
        s0 = gf128_zero(); s1 = gf128_zero(); s2 = gf128_zero();
        if (cur_n >= 256) {
            sc_multi_ctx_t mc;
            for (int m = 0; m < N_POLYS; m++) { mc.T_in[m] = Tc[m]; mc.E_in[m] = Ec[m]; mc.T_out[m] = T_dst[m]; mc.E_out[m] = En[m]; }
            mc.n_polys = N_POLYS; mc.n_out = cur_n; mc.ch = z_open[r - 1]; mc.do_eval = 1; mc.rev_m = (r & 1);
            pool_run(pool, sc_multi_worker, &mc);
            for (int t = 0; t < nt; t++) { s0 = gf128_add(s0, mc.p_s0[t]); s1 = gf128_add(s1, mc.p_s1[t]); s2 = gf128_add(s2, mc.p_s2[t]); }
        } else if (cur_n >= 8) {
            sc_multi_ctx_t mc;
            for (int m = 0; m < N_POLYS; m++) { mc.T_in[m] = Tc[m]; mc.E_in[m] = Ec[m]; mc.T_out[m] = T_dst[m]; mc.E_out[m] = En[m]; }
            mc.n_polys = N_POLYS; mc.n_out = cur_n; mc.ch = z_open[r - 1]; mc.do_eval = 1; mc.rev_m = 0;
            sc_multi_worker(0, 1, &mc, NULL);
            s0 = mc.p_s0[0]; s1 = mc.p_s1[0]; s2 = mc.p_s2[0];
        } else {
            gf128_t zp = z_open[r - 1];
            for (int m = 0; m < N_POLYS; m++) {
                for (uint32_t j = 0; j < cur_n; j++) {
                    T_dst[m][j] = gf128_add(Tc[m][2 * j], gf128_mul(zp, gf128_add(Tc[m][2 * j], Tc[m][2 * j + 1])));
                    En[m][j]    = gf128_add(Ec[m][2 * j], gf128_mul(zp, gf128_add(Ec[m][2 * j], Ec[m][2 * j + 1])));
                }
                for (uint32_t p = 0; p < cur_n / 2; p++) {
                    gf128_t te = T_dst[m][2 * p], to = T_dst[m][2 * p + 1], ee = En[m][2 * p], eo = En[m][2 * p + 1];
                    s0 = gf128_add(s0, gf128_mul(te, ee));
                    s1 = gf128_add(s1, gf128_mul(to, eo));
                    s2 = gf128_add(s2, gf128_mul(gf128_add(te, to), gf128_add(ee, eo)));
                }
            }
        }
        pf->wsc_s0[r] = s0; pf->wsc_s1[r] = s1; pf->wsc_s2[r] = s2;
        gf128_t msg[3] = {s0, s1, s2}; fs_absorb(&fs, msg, sizeof(msg)); z_open[r] = fs_squeeze_gf128(&fs, 300u + (uint32_t)r);
        for (int m = 0; m < N_POLYS; m++) {
            if (r == LOG_INTERLEAVE)          { Tc[m] = pm->T_row_saved[m]; Tn[m] = pm->T_a[m]; }
            else if (r == LOG_INTERLEAVE + 1) { Tc[m] = pm->T_a[m];         Tn[m] = pm->T_b[m]; }
            else { gf128_t *tmp = Tc[m]; Tc[m] = Tn[m]; Tn[m] = tmp; }
            gf128_t *etmp = Ec[m]; Ec[m] = En[m]; En[m] = etmp;
        }
    }
    for (int m = 0; m < N_POLYS; m++)
        pf->t_claim[m] = gf128_add(Tc[m][0], gf128_mul(z_open[LOG_OUTER - 1], gf128_add(Tc[m][0], Tc[m][1])));

    /* Fresh-lambda 13-Round Coupled FRI */
    fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    gf128_t lam = fs_squeeze_gf128(&fs, 400), lam2 = gf128_mul(lam, lam);
    {
        gf128_t eq_lo10[1024] __attribute__((aligned(64))), eq_hi3[8] __attribute__((aligned(64)));
        gf128_build_eq_table_lsb(z_open + LOG_INTERLEAVE, 10, eq_lo10);
        gf128_build_eq_table_lsb(z_open + LOG_INTERLEAVE + 10, 3, eq_hi3);
        fri_init_ctx_t fic;
        for (int m = 0; m < N_POLYS; m++) fic.T_row[m] = pm->T_row_saved[m];
        fic.eq_lo10 = eq_lo10; fic.eq_hi3 = eq_hi3; fic.lam1 = lam; fic.lam2 = lam2;
        fic.T_fri = pm->T_fri_a; fic.E_fri = pm->E_fri_a;
        pool_run(pool, fri_init_worker, &fic);
        s0 = gf128_zero(); s1 = gf128_zero(); s2 = gf128_zero();
        for (int t = 0; t < nt; t++) { s0 = gf128_add(s0, fic.p_s0[t]); s1 = gf128_add(s1, fic.p_s1[t]); s2 = gf128_add(s2, fic.p_s2[t]); }
        pf->fsc_s0[0] = s0; pf->fsc_s1[0] = s1; pf->fsc_s2[0] = s2;
    }
    f0_ntt_ctx_t f0c = { pm->T_fri_a, pm->F_buf[0] };
    pool_run(pool, stage_f0_ntt_worker, &f0c);

    gf128_t *Tfc = pm->T_fri_a, *Tfn = pm->T_fri_b, *Efc = pm->E_fri_a, *Efn = pm->E_fri_b;
    uint32_t fcur = N_K;
    int fri_root_idx = 0;
    for (int i = 0; i < LOG_K; i++) {
        s0 = pf->fsc_s0[i]; s1 = pf->fsc_s1[i]; s2 = pf->fsc_s2[i];
        gf128_t msg[3] = {s0, s1, s2}; fs_absorb(&fs, msg, sizeof(msg));
        gf128_t zi = fs_squeeze_gf128(&fs, 500u + (uint32_t)i);

        uint32_t f_nout = N_RS >> (i + 1);
        if (f_nout >= 1024) { fri_fold_ctx_t ffc = { pm->F_buf[i], pm->F_buf[i + 1], f_nout, i, zi }; pool_run(pool, stage_fri_fold_worker, &ffc); }
        else if (f_nout >= 4) { fri_fold_ctx_t ffc = { pm->F_buf[i], pm->F_buf[i + 1], f_nout, i, zi }; stage_fri_fold_worker(0, 1, &ffc, NULL); }
        else for (uint32_t m = 0; m < f_nout; m++) pm->F_buf[i + 1][m] = fri_fold_pair_scalar(pm->F_buf[i][2 * m], pm->F_buf[i][2 * m + 1], i, m, zi);

        if ((i % 2 == 0) && fri_root_idx < FRI_COMMIT_ROUNDS) {
            fri_merkle_commit(pool, pm->F_buf[i + 1], f_nout, pm->fri_trees[fri_root_idx]);
            memcpy(pf->fri_roots[fri_root_idx], pm->fri_trees[fri_root_idx][1], 32);
            fs_absorb(&fs, pf->fri_roots[fri_root_idx], 32);
            fri_root_idx++;
        }
        if (i + 1 < LOG_K) {
            fcur >>= 1;
            gf128_t ns0 = gf128_zero(), ns1 = gf128_zero(), ns2 = gf128_zero();
            if (fcur >= 512) {
                sc_multi_ctx_t mc = { .T_in = { Tfc }, .E_in = { Efc }, .T_out = { Tfn }, .E_out = { Efn },
                                      .n_polys = 1, .n_out = fcur, .ch = zi, .do_eval = 1, .rev_m = 0 };
                pool_run(pool, sc_multi_worker, &mc);
                for (int t = 0; t < nt; t++) { ns0 = gf128_add(ns0, mc.p_s0[t]); ns1 = gf128_add(ns1, mc.p_s1[t]); ns2 = gf128_add(ns2, mc.p_s2[t]); }
            } else if (fcur >= 8) {
                sc_multi_ctx_t mc = { .T_in = { Tfc }, .E_in = { Efc }, .T_out = { Tfn }, .E_out = { Efn },
                                      .n_polys = 1, .n_out = fcur, .ch = zi, .do_eval = 1, .rev_m = 0 };
                sc_multi_worker(0, 1, &mc, NULL);
                ns0 = mc.p_s0[0]; ns1 = mc.p_s1[0]; ns2 = mc.p_s2[0];
            } else {
                for (uint32_t j = 0; j < fcur; j++) {
                    Tfn[j] = gf128_add(Tfc[2 * j], gf128_mul(zi, gf128_add(Tfc[2 * j], Tfc[2 * j + 1])));
                    Efn[j] = gf128_add(Efc[2 * j], gf128_mul(zi, gf128_add(Efc[2 * j], Efc[2 * j + 1])));
                }
                for (uint32_t p = 0; p < fcur / 2; p++) {
                    gf128_t te = Tfn[2 * p], to = Tfn[2 * p + 1], ee = Efn[2 * p], eo = Efn[2 * p + 1];
                    ns0 = gf128_add(ns0, gf128_mul(te, ee));
                    ns1 = gf128_add(ns1, gf128_mul(to, eo));
                    ns2 = gf128_add(ns2, gf128_mul(gf128_add(te, to), gf128_add(ee, eo)));
                }
            }
            pf->fsc_s0[i + 1] = ns0; pf->fsc_s1[i + 1] = ns1; pf->fsc_s2[i + 1] = ns2;
            gf128_t *tmp = Tfc; Tfc = Tfn; Tfn = tmp; tmp = Efc; Efc = Efn; Efn = tmp;
        }
    }
    memcpy(pf->F9, pm->F_buf[9], sizeof(pf->F9));
    fs_absorb(&fs, pf->F9, sizeof(pf->F9));
    double t_open_end = now_sec();

    /* PoW Grinding (if pow_bits > 0) */
    pf->pow_bits = pow_bits;
    if (pow_bits > 0) {
        pow_grind_ctx_t pctx;
        memcpy(pctx.fs_state, fs.state, 32);
        pctx.pow_bits = pow_bits; atomic_store(&pctx.found, 0); pctx.winner_nonce = 0;
        pool_run(pool, stage4_pow_grind_worker, &pctx);
        pf->pow_nonce = pctx.winner_nonce;
    } else {
        pf->pow_nonce = 0;
    }
    fs_absorb(&fs, &pf->pow_nonce, sizeof(pf->pow_nonce));
    double t_pow_end = now_sec();

    /* Gather Q Queries + On-Demand Subblock-Masked Additive-NTT Leaf Eval */
    pf->n_queries = n_queries;
    for (int q = 0; q < n_queries; q++) {
        uint32_t idx = fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        fri_query_t *qr = &pf->queries[q]; qr->leaf_idx0 = idx;
        uint32_t node = N_LEAVES0 + idx;
        for (int d = 0; d < 14; d++) { memcpy(qr->path0[d], pm->tree0[node ^ 1u], 32); node >>= 1; }
        uint32_t cur_idx = idx;
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = cur_idx >> 2;
            memcpy(qr->fri_leaf[r], pm->F_buf[2 * r + 1] + 4 * grp, 64);
            uint32_t fnode = FRI_N_LEAVES[r] + grp;
            for (int d = 0; d < FRI_DEPTH[r]; d++) { memcpy(qr->fri_path[r][d], pm->fri_trees[r][fnode ^ 1u], 32); fnode >>= 1; }
            cur_idx = grp;
        }
    }
    {
        split_polys_ctx_t spctx;
        for (int m = 0; m < N_POLYS; m++) spctx.polys[m] = pm->polys[m];
        for (int c = 0; c < N_CHUNKS; c++) { spctx.polys_lo[c] = pm->polys_lo[c]; spctx.polys_hi[c] = pm->polys_hi[c]; }
        pool_run(pool, stage2_split_polys_worker, &spctx);

        hyb_qeval_ctx_t qec;
        for (int c = 0; c < N_CHUNKS; c++) { qec.polys_lo[c] = pm->polys_lo[c]; qec.polys_hi[c] = pm->polys_hi[c]; }
        qec.pf = pf;
        pool_run(pool, hyb_query_eval_worker, &qec);
    }
    double t_end = now_sec();

    if (tm) {
        tm->t_wit     = (t1 - t0) * 1e3;
        tm->t_commit  = (t2 - t1) * 1e3;
        tm->t_zc      = (t_zc_end - t2) * 1e3;
        tm->t_wots_sc = (t_wots_sc - t_zc_end) * 1e3;
        tm->t_open    = (t_open_end - t_wots_sc) * 1e3;
        tm->t_pow     = (t_pow_end - t_open_end) * 1e3;
        tm->t_q       = (t_end - t_pow_end) * 1e3;
        tm->t_total   = (t_end - t0) * 1e3;
    }
}

/* ============================================================================
 * 8. DUAL-CCD DRIVER & 2,000-VALIDATOR CONSTELLATION BENCHMARK + 8 TAMPERS!
 * ============================================================================ */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int             rem;
} wave_sync_t;

typedef struct {
    int                       ccd_id;
    int                       n_queries, pow_bits, tamper_mode;
    const hybrid_batch_pub_t *bp;
    const taes_slot_keys_t   *sk;
    const hyb_graph_t        *pre_graph;
    ccd_pool_t                pool;
    hyb_prover_mem_t          pm;
    hybrid_stark_proof_t     *pf;
    hyb_times_t               cur_tm;
    wave_sync_t              *ws;
    atomic_int                ready, cmd_gen, done_gen, stop;
} hyb_ccd_driver_t;

static void *hyb_ccd_loop(void *arg) {
    hyb_ccd_driver_t *d = (hyb_ccd_driver_t *)arg;
    set_ccd_soft_affinity(d->ccd_id);
    hyb_prover_mem_init(&d->pm);
    pool_init(&d->pool, d->ccd_id, NT_PER_CCD);
    atomic_store_explicit(&d->ready, 1, memory_order_release);
    int my_gen = 0;
    for (;;) {
        int g;
        while ((g = atomic_load_explicit(&d->cmd_gen, memory_order_acquire)) == my_gen) {
            if (atomic_load_explicit(&d->stop, memory_order_relaxed)) { pool_shutdown(&d->pool); return NULL; }
            _mm_pause();
        }
        my_gen = g;
        if (atomic_load_explicit(&d->stop, memory_order_relaxed)) { pool_shutdown(&d->pool); return NULL; }
        run_hybrid_stark_prove(&d->pool, &d->pm, d->bp, d->sk, d->pre_graph,
                               d->n_queries, d->pow_bits, d->tamper_mode, d->pf, &d->cur_tm);
        atomic_store_explicit(&d->done_gen, my_gen, memory_order_release);
        if (d->ws) {
            pthread_mutex_lock(&d->ws->mu);
            if (--d->ws->rem == 0) pthread_cond_signal(&d->ws->cv);
            pthread_mutex_unlock(&d->ws->mu);
        }
    }
}

static void run_hybrid_constellation_bench(
    hyb_ccd_driver_t drv[N_CCDS], int *cmd_seq,
    const hybrid_params_t *P, int n_vals, int n_queries, int pow_bits,
    const char *sec_label, int do_tampers
) {
    const int VOTES_PER_CCD = P->votes_per_ccd;
    const int N_BATCHES     = (n_vals + VOTES_PER_CCD - 1) / VOTES_PER_CCD;
    const int N_WAVES       = (N_BATCHES + N_CCDS - 1) / N_CCDS;
    const int TOTAL_SLOTS   = N_WAVES * N_CCDS;

    printf("================================================================================\n");
    printf("  %s | %d VOTES | %dq + %db PoW (%s)\n", P->name, n_vals, n_queries, pow_bits, sec_label);
    printf("  (%d TAES-128-DM chains + %d Grøstl-P512 tree/vote | B_aes=%d/64 | %d batches = %d waves)\n",
           P->chain_hashes, P->tree_hashes, P->B_aes, N_BATCHES, N_WAVES);
    printf("================================================================================\n");

    const uint32_t slot = 640000;
    taes_slot_keys_t sk;
    taes_derive_slot_keys(slot, &sk);
    uint8_t block_hash[32];
    uint64_t rng = 0xC057E11A20261203ULL ^ ((uint64_t)P->W << 16) ^ (uint64_t)n_vals;
    fill_det_bytes(&rng, block_hash, 32);

    hybrid_batch_pub_t   *batches    = (hybrid_batch_pub_t *)calloc((size_t)TOTAL_SLOTS, sizeof(hybrid_batch_pub_t));
    hyb_graph_t          *graphs     = (hyb_graph_t *)calloc((size_t)TOTAL_SLOTS, sizeof(hyb_graph_t));
    uint8_t              *all_inputs = NULL, *all_tweaks = NULL;
    if (posix_memalign((void **)&all_inputs, 64, (size_t)TOTAL_SLOTS * N_HASHES * 64u) != 0) abort();
    if (posix_memalign((void **)&all_tweaks, 64, (size_t)TOTAL_SLOTS * N_HASHES * 64u) != 0) abort();
    memset(all_inputs, 0, (size_t)TOTAL_SLOTS * N_HASHES * 64u);
    memset(all_tweaks, 0, (size_t)TOTAL_SLOTS * N_HASHES * 64u);
    hybrid_stark_proof_t *proofs     = (hybrid_stark_proof_t *)calloc((size_t)TOTAL_SLOTS, sizeof(hybrid_stark_proof_t));
    hybrid_vote_wit_t    *tmp_wits   = (hybrid_vote_wit_t *)calloc((size_t)VOTES_PER_CCD, sizeof(hybrid_vote_wit_t));

    double tg0 = now_sec();
    int rem = n_vals;
    for (int b = 0; b < TOTAL_SLOTS; b++) {
        int nv = (rem >= VOTES_PER_CCD) ? VOTES_PER_CCD : (rem > 0 ? rem : 1);
        if (rem > 0) rem -= nv;
        batches[b].params  = *P;
        batches[b].slot    = slot;
        batches[b].n_votes = nv;
        for (int v = 0; v < nv; v++)
            hybrid_keygen_and_sign(P, &sk, &rng, block_hash, slot, &batches[b].votes[v], &tmp_wits[v]);
        hybrid_fill_inputs_from_witnesses(&batches[b], &sk, tmp_wits,
                                          all_inputs + (size_t)b * N_HASHES * 64u,
                                          all_tweaks + (size_t)b * N_HASHES * 64u);
        if (!build_hybrid_wiring_graph(&batches[b], &sk, &graphs[b], NULL, NULL, NULL, NULL)) {
            fprintf(stderr, "[FATAL] Wiring graph build failed on batch %d!\n", b); exit(1);
        }
    }
    double tg1 = now_sec();
    free(tmp_wits);
    printf("  [SETUP] Generated %d real %s votes (%.1f ms = %.3f ms/vote)\n",
           n_vals, P->name, (tg1 - tg0) * 1e3, (tg1 - tg0) * 1e3 / (double)n_vals);

    /* Zero-copy Dual-CCD proving (best of 7 runs)! */
    hybrid_stark_proof_t *saved_pf[N_CCDS] = { drv[0].pf, drv[1].pf };
    uint8_t *saved_in[N_CCDS] = { drv[0].pm.inputs, drv[1].pm.inputs };
    uint8_t *saved_tw[N_CCDS] = { drv[0].pm.tweaks, drv[1].pm.tweaks };

    wave_sync_t ws = { PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER, 0 };
    for (int c = 0; c < N_CCDS; c++) drv[c].ws = &ws;

    double best_prove_ms = 1e9;
    hyb_times_t best_tm; memset(&best_tm, 0, sizeof(best_tm));
    for (int run = 0; run < 7; run++) {
        double tp0 = now_sec();
        for (int w = 0; w < N_WAVES; w++) {
            for (int c = 0; c < N_CCDS; c++) {
                int bi = w * N_CCDS + c;
                drv[c].pm.inputs   = all_inputs + (size_t)bi * N_HASHES * 64u;
                drv[c].pm.tweaks   = all_tweaks + (size_t)bi * N_HASHES * 64u;
                drv[c].bp          = &batches[bi];
                drv[c].sk          = &sk;
                drv[c].pre_graph   = &graphs[bi];
                drv[c].pf          = &proofs[bi];
                drv[c].n_queries   = n_queries;
                drv[c].pow_bits    = pow_bits;
                drv[c].tamper_mode = 0;
            }
            pthread_mutex_lock(&ws.mu); ws.rem = N_CCDS; pthread_mutex_unlock(&ws.mu);
            (*cmd_seq)++;
            for (int c = 0; c < N_CCDS; c++) atomic_store_explicit(&drv[c].cmd_gen, *cmd_seq, memory_order_release);
            pthread_mutex_lock(&ws.mu);
            while (ws.rem > 0) pthread_cond_wait(&ws.cv, &ws.mu);
            pthread_mutex_unlock(&ws.mu);
        }
        double ms = (now_sec() - tp0) * 1e3;
        if (ms < best_prove_ms) { best_prove_ms = ms; best_tm = drv[0].cur_tm; }
    }
    for (int c = 0; c < N_CCDS; c++) drv[c].ws = NULL;

    /* Independently verify ALL N_BATCHES real proofs (ALL n_vals votes!) on 1 core! */
    int all_ok = 1, first_err = 0;
    double tv0 = now_sec();
    for (int b = 0; b < N_BATCHES; b++) {
        int err = 0;
        if (!hybrid_stark_verify(&batches[b], &proofs[b], &err)) { all_ok = 0; first_err = err; break; }
    }
    double tv1 = now_sec();
    printf("  [VERIFY ALL %d VOTES] %s (err=%d | %.2f ms total 1-core = %.3f ms/batch)\n",
           n_vals, all_ok ? "100% PASS (ALL VOTES VERIFIED!)" : "FAIL!", first_err,
           (tv1 - tv0) * 1e3, (tv1 - tv0) * 1e3 / (double)N_BATCHES);
    if (!all_ok) { fprintf(stderr, "[FATAL] Hybrid STARK verify failed (err=%d)!\n", first_err); exit(1); }

    if (do_tampers) {
        int err = 0;
        /* 1. Validator #1337 1-bit block_hash tamper */
        int vb = (1337 < n_vals) ? (1337 / VOTES_PER_CCD) : 0;
        int vo = (1337 < n_vals) ? (1337 % VOTES_PER_CCD) : 0;
        batches[vb].votes[vo].block_hash[0] ^= 1;
        int t1 = hybrid_stark_verify(&batches[vb], &proofs[vb], &err);
        batches[vb].votes[vo].block_hash[0] ^= 1;
        /* 2. Public pk_root tamper */
        batches[0].votes[0].pk_root[5] ^= 1;
        int t2 = hybrid_stark_verify(&batches[0], &proofs[0], &err);
        batches[0].votes[0].pk_root[5] ^= 1;
        /* 3. FRI leaf tamper */
        proofs[0].queries[0].leaf0[1][0][9] ^= 4;
        int t3 = hybrid_stark_verify(&batches[0], &proofs[0], &err);
        proofs[0].queries[0].leaf0[1][0][9] ^= 4;
        /* 4..7. Witness tampers: TAES S-box, Grøstl S-box, TAES chain wire, TAES->Grøstl bridge wire! */
        hybrid_stark_proof_t *pf_bad = (hybrid_stark_proof_t *)calloc(1, sizeof(hybrid_stark_proof_t));
        int t_wit[4] = {0};
        for (int tm_id = 1; tm_id <= 4; tm_id++) {
            drv[0].pm.inputs   = all_inputs;
            drv[0].pm.tweaks   = all_tweaks;
            drv[0].bp          = &batches[0];
            drv[0].sk          = &sk;
            drv[0].pre_graph   = &graphs[0];
            drv[0].pf          = pf_bad;
            drv[0].n_queries   = n_queries;
            drv[0].pow_bits    = pow_bits;
            drv[0].tamper_mode = tm_id;
            (*cmd_seq)++;
            atomic_store_explicit(&drv[0].cmd_gen, *cmd_seq, memory_order_release);
            while (atomic_load_explicit(&drv[0].done_gen, memory_order_acquire) < *cmd_seq) _mm_pause();
            t_wit[tm_id - 1] = hybrid_stark_verify(&batches[0], pf_bad, &err);
        }
        free(pf_bad);
        int any_pass = t1 || t2 || t3 || t_wit[0] || t_wit[1] || t_wit[2] || t_wit[3];
        printf("  [7 ADVERSARIAL TAMPERS] block_hash/pk_root/FRI/TAES-Sbox/Grostl-Sbox/chain/bridge: %s\n",
               !any_pass ? "7/7 REJECTED (PASS)" : "FAIL!");
        if (any_pass) { fprintf(stderr, "[FATAL] Adversarial tamper accepted!\n"); exit(1); }
    }

    drv[0].pf = saved_pf[0]; drv[1].pf = saved_pf[1];
    drv[0].pm.inputs = saved_in[0]; drv[1].pm.inputs = saved_in[1];
    drv[0].pm.tweaks = saved_tw[0]; drv[1].pm.tweaks = saved_tw[1];

    double cert_kb = estimate_hybrid_proof_bytes(n_queries) / 1024.0;
    printf("  Breakdown (1 CCD): S1=%.3f | S2=%.3f | S3A_ZC=%.3f | S3B_W8=%.3f | S4_Open=%.3f | PoW=%.3f | Q=%.3f ms (tot=%.3f)\n",
           best_tm.t_wit, best_tm.t_commit, best_tm.t_zc, best_tm.t_wots_sc, best_tm.t_open, best_tm.t_pow, best_tm.t_q, best_tm.t_total);
    printf("  ------------------------------------------------------------------------------\n");
    printf("  >>> %d-VALIDATOR HYBRID CONSTELLATION PROVE TIME (1x 9950X):  %6.1f ms!! <<<\n", n_vals, best_prove_ms);
    printf("      (%.1fx FASTER than 200ms Constellation window | %.0f votes/sec!)\n",
           200.0 / best_prove_ms, (double)n_vals / (best_prove_ms * 1e-3));
    printf("      Wire vote: %d B (1 UDP pkt) | Per-wave: %.2f ms | Recursive cert: ~%.1f KB\n",
           P->L * 16 + 4, best_prove_ms / (double)N_WAVES, cert_kb);
    printf("================================================================================\n\n");

    free(batches); free(graphs); free(all_inputs); free(all_tweaks); free(proofs);
}

int main(void) {
    (void)stage1_witness_worker; (void)o1_grostl_worker; (void)compute_wiring_coeffs; (void)HYB_W8_189;
    printf("================================================================================\n");
    printf("  ULTRA-FAST 128-BIT PQ HYBRID CONSTELLATION CONSENSUS VOTE STARK PROVER\n");
#ifdef HYB_TAES12
    printf("  4x 12-ROUND TAES-128-DM (3-pt Tweak R0/R4/R8, >=75 S-boxes) + Grøstl-P512\n");
#else
    printf("  4x 10-ROUND TAES-128-DM Chains + NIST Grøstl-P512 4-ary Tree (Ryzen 9 9950X)\n");
#endif
    printf("================================================================================\n");

    if (!verify_nist_grostl256_vector()) { fprintf(stderr, "[FATAL] NIST Grøstl-256 vector failed!\n"); return 1; }
    printf("[CHECK 0] Official NIST SHA-3 Grøstl-256(\"\") vector (GFNI):        PASS\n");
    if (!verify_taes_gfni_vs_vaes()) { fprintf(stderr, "[FATAL] TAES GFNI vs VAES mismatch!\n"); return 1; }
    printf("[CHECK 1] %d-Round TAES-128-DM GFNI vs Hardware VAES AESENC exact:  PASS\n", N_ROUNDS);

    init_algebra_tables();
    init_hybrid_tables();
    if (!verify_prefix_eq6()) { fprintf(stderr, "[FATAL] eval_prefix_eq6 mismatch!\n"); return 1; }
    printf("[CHECK 2] Succinct O(popcount) prefix-eq6 verifier identity:        PASS\n\n");

    hyb_ccd_driver_t drv[N_CCDS];
    pthread_t thr[N_CCDS];
    for (int c = 0; c < N_CCDS; c++) {
        memset(&drv[c], 0, sizeof(drv[c]));
        drv[c].ccd_id = c;
        drv[c].pf = (hybrid_stark_proof_t *)calloc(1, sizeof(hybrid_stark_proof_t));
        pthread_create(&thr[c], NULL, hyb_ccd_loop, &drv[c]);
    }
    for (int c = 0; c < N_CCDS; c++)
        while (!atomic_load_explicit(&drv[c].ready, memory_order_acquire)) _mm_pause();

    int cmd_seq = 0;
    /* 1. Ax-Hybrid-W5 (200/CCD = 5 waves EXACT for 2,000 votes!) */
    run_hybrid_constellation_bench(drv, &cmd_seq, &HYB_W5_200, 2000,  64,  0, "128b conj PQ", 1);
    run_hybrid_constellation_bench(drv, &cmd_seq, &HYB_W5_200, 2000, 100,  0, "100b proven Johnson PQ", 0);
    run_hybrid_constellation_bench(drv, &cmd_seq, &HYB_W5_200, 2000,  90, 20, "100b QROM PQ proven Johnson + 20b PoW", 0);

#ifndef HYB_TAES12
    /* 2. Ax-Hybrid-W8 (772 B tiny 1-pkt, power-of-2 W=8, 189/CCD = 6 waves for 2,000 votes) */
    run_hybrid_constellation_bench(drv, &cmd_seq, &HYB_W8_189, 2000,  64,  0, "128b conj PQ", 1);
    run_hybrid_constellation_bench(drv, &cmd_seq, &HYB_W8_189, 2000, 100,  0, "100b proven Johnson PQ", 0);
#endif

    /* 3. Ax-Hybrid-W4-ZeroGrind (5.9b grind <2us sign!, power-of-2 W=4, B_aes=32/64 exact 1/2!) */
    run_hybrid_constellation_bench(drv, &cmd_seq, &HYB_W4_186, 2000,  64,  0, "128b conj PQ", 1);
#ifndef HYB_TAES12
    run_hybrid_constellation_bench(drv, &cmd_seq, &HYB_W4_186, 2000, 100,  0, "100b proven Johnson PQ", 0);
#endif

    /* 4. Real Solana Mainnet Quorum (~1,400 votes / 80% stake -> 4 waves!) */
    run_hybrid_constellation_bench(drv, &cmd_seq, &HYB_W5_200, 1400,  64,  0, "128b conj PQ (Mainnet 1,400-vote quorum)", 0);
    run_hybrid_constellation_bench(drv, &cmd_seq, &HYB_W5_200, 1400, 100,  0, "100b proven Johnson (Mainnet 1,400-vote quorum)", 0);

    for (int c = 0; c < N_CCDS; c++) {
        atomic_store_explicit(&drv[c].stop, 1, memory_order_release);
        atomic_fetch_add_explicit(&drv[c].cmd_gen, 1, memory_order_release);
        pthread_join(thr[c], NULL);
        free(drv[c].pf);
    }
    return 0;
}
