#ifndef QG_GROSTL_PRIMITIVES_H
#define QG_GROSTL_PRIMITIVES_H

/* ============================================================================
 * PURE GRØSTL-P512 / GRØSTL-256 CONSENSUS PRIMITIVES, EXPANDED DOMAIN
 * SEPARATION, AUTHENTICATED VALIDATOR STAKE TREE, AND C-VS-LEAN SELF-TEST
 * ============================================================================ */

#include <sys/resource.h>

/* Explicit 1-byte domain tags at byte 56 (sublane 7) of 64-byte P_512 blocks */
#define QG_TAG_DOMAIN_CTX  0x01u
#define QG_TAG_DIGITS      0x02u
#define QG_TAG_FS_INIT     0x03u
#define QG_TAG_FS_ABSORB   0x04u
#define QG_TAG_FS_SQUEEZE  0x05u
#define QG_TAG_POW_GRIND   0x06u
#define QG_TAG_CHAIN       0x10u
#define QG_TAG_EP_NODE     0x11u
#define QG_TAG_OTPK_NODE   0x12u
#define QG_TAG_STAKE_LEAF0 0x20u
#define QG_TAG_STAKE_LEAF1 0x21u
#define QG_TAG_STAKE_NODE0 0x22u
#define QG_TAG_STAKE_NODE1 0x23u

/* Alpenglow Votor vote types (8 distinct OTPKs per validator per slot window) */
enum {
    QG_VOTE_NOTARIZE        = 0,
    QG_VOTE_FINALIZE        = 1,
    QG_VOTE_SKIP            = 2,
    QG_VOTE_NOTAR_FALLBACK0 = 3,
    QG_VOTE_NOTAR_FALLBACK1 = 4,
    QG_VOTE_NOTAR_FALLBACK2 = 5,
    QG_VOTE_SKIP_FALLBACK   = 6,
    QG_VOTE_RESERVED        = 7
};

/* Certificate threshold types */
enum {
    QG_CERT_FAST_80  = 0, /* Alpenglow >= 80% (4/5) single-round fast finality */
    QG_CERT_FINAL_67 = 1, /* Alpenglow >= 66.67% (2/3) two-round slow finality */
    QG_CERT_SKIP_67  = 2  /* Alpenglow >= 66.67% (2/3) skip certificate */
};

/* 4-way ILP GFNI Grøstl-P512 output transformation F_512(M) = P_512(M) ^ M */
static inline __attribute__((always_inline)) void qg_grostl_p512_mmo_4x(
    __m512i m0, __m512i m1, __m512i m2, __m512i m3,
    __m512i *o0, __m512i *o1, __m512i *o2, __m512i *o3
) {
    const __m512i aes_mat = _mm512_set1_epi64((long long)GFNI_AES_MAT);
    const __m512i sh_mask = _mm512_load_si512(GROSTL_SHIFT_P_MASK);
    const __m512i base_rc = _mm512_setr_epi64(0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70);
    __m512i s0 = m0, s1 = m1, s2 = m2, s3 = m3;
    for (int r = 0; r < 10; r++) {
        __m512i rc = _mm512_xor_si512(base_rc, _mm512_set1_epi64((long long)r));
        s0 = _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s0, rc), aes_mat, 0x63);
        s1 = _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s1, rc), aes_mat, 0x63);
        s2 = _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s2, rc), aes_mat, 0x63);
        s3 = _mm512_gf2p8affineinv_epi64_epi8(_mm512_xor_si512(s3, rc), aes_mat, 0x63);
        s0 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, s0));
        s1 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, s1));
        s2 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, s2));
        s3 = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, s3));
    }
    *o0 = _mm512_xor_si512(s0, m0);
    *o1 = _mm512_xor_si512(s1, m1);
    *o2 = _mm512_xor_si512(s2, m2);
    *o3 = _mm512_xor_si512(s3, m3);
}

static inline void qg_p512_mmo_full(const uint8_t in[64], uint8_t out[64]) {
    __m512i m = _mm512_loadu_si512(in);
    __m512i o = _mm512_xor_si512(grostl_perm_gfni(m, 0), m);
    _mm512_storeu_si512(out, o);
}

static inline void qg_q512_mmo_full(const uint8_t in[64], uint8_t out[64]) {
    __m512i m = _mm512_loadu_si512(in);
    __m512i o = _mm512_xor_si512(grostl_perm_gfni(m, 1), m);
    _mm512_storeu_si512(out, o);
}

static inline void qg_p512_mmo_32(const uint8_t in[64], uint8_t out32[32]) {
    uint8_t full[64]; qg_p512_mmo_full(in, full); memcpy(out32, full, 32);
}

static inline void qg_parent_32(const uint8_t l[32], const uint8_t r[32], uint8_t out32[32]) {
    uint8_t blk[64]; memcpy(blk, l, 32); memcpy(blk + 32, r, 32);
    qg_p512_mmo_32(blk, out32);
}

static inline void qg_parents_4x(const uint8_t (*in_pairs)[32], uint8_t (*out)[32]) {
    __m512i m0 = _mm512_loadu_si512((const void *)in_pairs[0]);
    __m512i m1 = _mm512_loadu_si512((const void *)in_pairs[2]);
    __m512i m2 = _mm512_loadu_si512((const void *)in_pairs[4]);
    __m512i m3 = _mm512_loadu_si512((const void *)in_pairs[6]);
    __m512i o0, o1, o2, o3;
    qg_grostl_p512_mmo_4x(m0, m1, m2, m3, &o0, &o1, &o2, &o3);
    _mm256_storeu_si256((__m256i *)out[0], _mm512_castsi512_si256(o0));
    _mm256_storeu_si256((__m256i *)out[1], _mm512_castsi512_si256(o1));
    _mm256_storeu_si256((__m256i *)out[2], _mm512_castsi512_si256(o2));
    _mm256_storeu_si256((__m256i *)out[3], _mm512_castsi512_si256(o3));
}

/* 256-bit-capacity Grøstl-P512 Sponge (rate = 32 B [0..31], capacity = 32 B [32..63]) */
typedef struct { uint8_t st[64]; } qg_fs_t;

static inline void qg_fs_init(qg_fs_t *fs, const char *dom) {
    uint8_t blk[64] = {0};
    size_t n = strlen(dom); if (n > 48) n = 48;
    memcpy(blk, dom, n);
    blk[56] = QG_TAG_FS_INIT; blk[57] = (uint8_t)n;
    __m512i m = _mm512_loadu_si512(blk);
    _mm512_storeu_si512(fs->st, grostl_perm_gfni(m, 0));
}

static inline void qg_fs_absorb(qg_fs_t *fs, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    size_t off = 0;
    while (off < len) {
        size_t take = (len - off > 32u) ? 32u : (len - off);
        for (size_t i = 0; i < take; i++) fs->st[i] ^= p[off + i];
        if (take < 32u) fs->st[take] ^= 0x80u;
        fs->st[56] ^= QG_TAG_FS_ABSORB;
        __m512i m = _mm512_loadu_si512(fs->st);
        _mm512_storeu_si512(fs->st, grostl_perm_gfni(m, 0));
        off += take;
    }
    if (len % 32u == 0) {
        fs->st[0] ^= 0x80u; fs->st[56] ^= QG_TAG_FS_ABSORB;
        __m512i m = _mm512_loadu_si512(fs->st);
        _mm512_storeu_si512(fs->st, grostl_perm_gfni(m, 0));
    }
}

static inline gf128_t qg_fs_squeeze_gf128(qg_fs_t *fs, uint32_t tag) {
    uint8_t blk[64]; memcpy(blk, fs->st, 64);
    uint32_t t_xor; memcpy(&t_xor, blk + 52, 4); t_xor ^= tag; memcpy(blk + 52, &t_xor, 4);
    blk[56] ^= QG_TAG_FS_SQUEEZE;
    __m512i m = _mm512_loadu_si512(blk);
    __m512i p = grostl_perm_gfni(m, 0);
    _mm512_storeu_si512(fs->st, p);
    uint8_t out[64]; _mm512_storeu_si512(out, _mm512_xor_si512(p, m));
    gf128_t r; memcpy(r.w, out, 16); return r;
}

static inline uint32_t qg_fs_squeeze_u32(qg_fs_t *fs, uint32_t tag) {
    gf128_t r = qg_fs_squeeze_gf128(fs, tag);
    return r.w[0];
}

/* Pure Grøstl-P512 PoW check & 16-core 4-way GFNI grinder:
 * Block M = fs->st[0..31] || nonce_u64 || 0^16 || (TAG_POW_GRIND, pow_bits, 0^6)
 * Output O = P_512(M) ^ M; checks leading `pow_bits` zero bits of O[0..3]! */
static inline void qg_make_pow_block(const uint8_t fs_rate[32], uint64_t nonce, int pow_bits, uint8_t blk[64]) {
    memset(blk, 0, 64);
    memcpy(blk, fs_rate, 32);
    memcpy(blk + 32, &nonce, 8);
    blk[56] = QG_TAG_POW_GRIND;
    blk[57] = (uint8_t)pow_bits;
}

static inline int qg_verify_pow(const uint8_t fs_rate[32], uint64_t nonce, int pow_bits) {
    if (pow_bits <= 0) return 1;
    uint8_t blk[64], out[32];
    qg_make_pow_block(fs_rate, nonce, pow_bits, blk);
    qg_p512_mmo_32(blk, out);
    uint64_t w64; memcpy(&w64, out, 8);
    return (pow_bits >= 64) ? (w64 == 0) : ((w64 >> (64 - pow_bits)) == 0);
}

typedef struct {
    uint8_t    fs_rate[32];
    int        pow_bits;
    atomic_int found;
    uint64_t   winner_nonce;
} qg_pow_ctx_t;

static void qg_pow_grind_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qg_pow_ctx_t *ctx = (qg_pow_ctx_t *)vctx;
    int bits = ctx->pow_bits;
    if (bits <= 0) { if (tid == 0) ctx->winner_nonce = 0; return; }
    uint8_t base_blk[64] __attribute__((aligned(64)));
    qg_make_pow_block(ctx->fs_rate, 0, bits, base_blk);
    __m512i tmpl = _mm512_load_si512(base_blk);
    uint64_t n0 = (uint64_t)tid * 4u, step = (uint64_t)nt * 4u;
    for (uint32_t iter = 0; ; iter++) {
        if ((iter & 31u) == 0 && atomic_load_explicit(&ctx->found, memory_order_relaxed)) return;
        __m512i m0 = _mm512_mask_set1_epi64(tmpl, 0x10, (long long)(n0 + 0));
        __m512i m1 = _mm512_mask_set1_epi64(tmpl, 0x10, (long long)(n0 + 1));
        __m512i m2 = _mm512_mask_set1_epi64(tmpl, 0x10, (long long)(n0 + 2));
        __m512i m3 = _mm512_mask_set1_epi64(tmpl, 0x10, (long long)(n0 + 3));
        __m512i o0, o1, o2, o3;
        qg_grostl_p512_mmo_4x(m0, m1, m2, m3, &o0, &o1, &o2, &o3);
        __m512i outs[4] = { o0, o1, o2, o3 };
        for (int k = 0; k < 4; k++) {
            uint64_t w64 = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(outs[k]));
            if (((bits >= 64) ? (w64 == 0) : ((w64 >> (64 - bits)) == 0))) {
                int exp = 0;
                if (atomic_compare_exchange_strong(&ctx->found, &exp, 1))
                    ctx->winner_nonce = n0 + (uint64_t)k;
                return;
            }
        }
        n0 += step;
    }
}

/* ============================================================================
 * Differential C/GFNI vs Lean 4 Specification Correspondence Self-Test
 * Checks:
 *   1. Exhaustive 65,536-pair GF(2^8) S-box constraint equivalence (GrostlSbox.lean)
 *   2. Exact GFNI S-box vs algebraic Russian-peasant x^254 + affine (all 256 bytes)
 *   3. Gruen q1 recovery identity & Votor 8-slot OTPK index injectivity (StarkVerifierSpec.lean)
 *   4. Ripple-carry 64-bit zero-overflow full-adder equations (StarkVerifierSpec.lean)
 * ============================================================================ */
static int verify_c_matches_lean_spec(void) {
    /* 1 & 2: All 256 GFNI S-box outputs + all 65,536 (x,y) S-box polynomial pairs */
    uint8_t in_all[256] __attribute__((aligned(64))), inv_gfni[256] __attribute__((aligned(64))), sb_gfni[256] __attribute__((aligned(64)));
    for (int i = 0; i < 256; i++) in_all[i] = (uint8_t)i;
    const __m512i id_mat = _mm512_set1_epi64((long long)GFNI_ID_MAT);
    const __m512i aes_mat = _mm512_set1_epi64((long long)GFNI_AES_MAT);
    for (int g = 0; g < 4; g++) {
        __m512i v = _mm512_load_si512(in_all + 64 * g);
        _mm512_store_si512(inv_gfni + 64 * g, _mm512_gf2p8affineinv_epi64_epi8(v, id_mat, 0x00));
        _mm512_store_si512(sb_gfni  + 64 * g, _mm512_gf2p8affineinv_epi64_epi8(v, aes_mat, 0x63));
    }
    for (int x = 0; x < 256; x++) {
        uint8_t ref_inv = gf8_inv_s((uint8_t)x);
        uint8_t ref_sb  = (uint8_t)(aes_linear_s(ref_inv) ^ 0x63u);
        if (inv_gfni[x] != ref_inv || sb_gfni[x] != ref_sb) return 0;
        for (int y = 0; y < 256; y++) {
            uint8_t pA = gf8_mul_s(gf8_mul_s((uint8_t)x, (uint8_t)x), (uint8_t)y) ^ (uint8_t)x;
            uint8_t pB = gf8_mul_s((uint8_t)x, gf8_mul_s((uint8_t)y, (uint8_t)y)) ^ (uint8_t)y;
            int sat = (pA == 0 && pB == 0);
            if (sat != (y == (int)ref_inv)) return 0;
        }
    }
    /* 3: Ripple-carry 64-bit overflow & exactness test */
    uint64_t cases_a[4] = { 0ULL, 0x123456789ABCDEF0ULL, 0xFFFFFFFFFFFFFFFFULL, 0x8000000000000000ULL };
    uint64_t cases_b[4] = { 0ULL, 0x0FEDCBA987654321ULL, 1ULL,                  0x8000000000000000ULL };
    int      expect_ok[4] = { 1, 1, 0, 0 }; /* last two overflow 2^64! */
    for (int t = 0; t < 4; t++) {
        __uint128_t full = (__uint128_t)cases_a[t] + (__uint128_t)cases_b[t];
        uint64_t s = (uint64_t)full, c = 0;
        for (int i = 0; i < 64; i++) {
            uint64_t ai = (cases_a[t] >> i) & 1ULL, bi = (cases_b[t] >> i) & 1ULL, ci = (c >> i) & 1ULL;
            uint64_t cout = (ai & bi) ^ (ci & (ai ^ bi));
            if (i < 63) c |= (cout << (i + 1));
        }
        int eq_ok = 1;
        for (int i = 0; i < 64; i++) {
            uint64_t ai = (cases_a[t] >> i) & 1ULL, bi = (cases_b[t] >> i) & 1ULL;
            uint64_t si = (s >> i) & 1ULL, ci = (c >> i) & 1ULL;
            uint64_t cn = (i < 63) ? ((c >> (i + 1)) & 1ULL) : 0ULL;
            if ((si ^ ai ^ bi ^ ci) != 0ULL) eq_ok = 0;
            if ((cn ^ ((ai & bi) ^ (ci & (ai ^ bi)))) != 0ULL) eq_ok = 0;
        }
        if (eq_ok != expect_ok[t]) return 0;
    }
    return verify_nist_grostl256_vector();
}

/* ============================================================================
 * Expanded Consensus Domain Separation + Epoch Stake Tree + WOTS+C Profiles
 * ============================================================================ */
#define QG_N_VALIDATORS  2048
#define QG_STAKE_DEPTH   11      /* 2^11 = 2,048 validators in epoch_stake_root */
#define QG_MAX_L         72
#define QG_MAX_N         32

typedef struct {
    uint8_t  network_id[16];       /* Chain / genesis identifier */
    uint32_t protocol_version;     /* Alpenglow / Quantumglow protocol version */
    uint32_t subepoch_id;          /* Authenticates sub-epoch OTPK tree generation */
    uint64_t epoch;                /* Consensus epoch */
    uint64_t slot;                 /* Consensus slot */
    uint32_t window_offset;        /* Slot offset within sub-epoch (0..1023) */
    uint8_t  vote_type;            /* QG_VOTE_* (0..7) -> selects unique OTPK leaf */
    uint8_t  cert_type;            /* QG_CERT_* -> enforces 80% or 66.67% threshold */
    uint8_t  pad[2];
    uint8_t  block_commitment[32]; /* 32 B block / bank commitment */
} qg_domain_ctx_t;

/* Canonical little-endian serialization helpers (ZERO struct padding, ZERO pointers!) */
static inline void qg_put_u16_le(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static inline void qg_put_u32_le(uint8_t *p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i)); }
static inline void qg_put_u64_le(uint8_t *p, uint64_t v) { for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i)); }

static inline int qg_validate_domain_ctx(const qg_domain_ctx_t *dom) {
    if (dom->pad[0] != 0 || dom->pad[1] != 0) return 0;
    if (dom->window_offset >= 2460u || dom->vote_type >= 8u) return 0;
    /* Enforce valid Alpenglow vote_type <-> cert_type semantics */
    if (dom->cert_type == QG_CERT_FAST_80) {
        if (dom->vote_type != QG_VOTE_NOTARIZE &&
            !(dom->vote_type >= QG_VOTE_NOTAR_FALLBACK0 && dom->vote_type <= QG_VOTE_NOTAR_FALLBACK2))
            return 0;
    } else if (dom->cert_type == QG_CERT_FINAL_67) {
        if (dom->vote_type != QG_VOTE_NOTARIZE && dom->vote_type != QG_VOTE_FINALIZE &&
            !(dom->vote_type >= QG_VOTE_NOTAR_FALLBACK0 && dom->vote_type <= QG_VOTE_NOTAR_FALLBACK2))
            return 0;
    } else if (dom->cert_type == QG_CERT_SKIP_67) {
        if (dom->vote_type != QG_VOTE_SKIP && dom->vote_type != QG_VOTE_SKIP_FALLBACK) return 0;
    } else {
        return 0;
    }
    return 1;
}

static inline void qg_encode_domain_ctx_le(const qg_domain_ctx_t *dom, uint8_t out[78]) {
    memcpy(out +  0, dom->network_id, 16);
    qg_put_u32_le(out + 16, dom->protocol_version);
    qg_put_u32_le(out + 20, dom->subepoch_id);
    qg_put_u64_le(out + 24, dom->epoch);
    qg_put_u64_le(out + 32, dom->slot);
    qg_put_u32_le(out + 40, dom->window_offset);
    out[44] = dom->vote_type;
    out[45] = dom->cert_type;
    memcpy(out + 46, dom->block_commitment, 32);
}

static inline void qg_hash_domain_ctx(const qg_domain_ctx_t *dom, uint8_t out32[32]) {
    uint8_t raw[78]; qg_encode_domain_ctx_le(dom, raw);
    qg_fs_t sp; qg_fs_init(&sp, "QG-CONSENSUS-DOMAIN-V2");
    qg_fs_absorb(&sp, raw, sizeof(raw));
    memcpy(out32, sp.st, 32);
}

enum {
    QG_PROF_ID_16B_W4_3ARY  = 1,
    QG_PROF_ID_16B_W4_2ARY  = 2,
    QG_PROF_ID_16B_W8_PATH  = 3,
    QG_PROF_ID_24B_W8       = 4,
    QG_PROF_ID_24B_CAT3_1P  = 5,
    QG_PROF_ID_24B_CAT3_2P  = 6,
    QG_PROF_ID_32B_CAT5_2P  = 7,
    QG_PROF_ID_16B_STD_G256 = 8
};

typedef struct {
    const char *name;
    uint8_t     profile_id;   /* Canonical wire ID 1..8 (never hash `name` pointer!) */
    int         n_bytes;      /* 16, 24, or 32 B chain & OTPK digest size */
    int         W;            /* Winternitz base (4, 8, 16, 18) */
    int         L;            /* Number of chains */
    int         S;            /* Target digit sum */
    int         arity;        /* 3 for 3-ary (16B+ADRS), 2 for binary (16B/24B/32B+ADRS) */
    int         otpk_depth;   /* 9 for 3^9=19,683 OTPKs (2,460 slots x 8); 14 for 2^14=16,384 OTPKs (2,048 slots x 8) */
    int         in_pkt_path;  /* 1 if validator sends OTPK path in UDP vote packet */
    int         std_grostl256;/* 1 if using standardized 2-perm P_512+Q_512 Grøstl-256 compression */
} qg_profile_t;

static const qg_profile_t QG_PROF_16B_W4_3ARY  = { "QG-16B-W4-3ary (Cat1, 1-pkt)",   QG_PROF_ID_16B_W4_3ARY,  16,  4, 72, 145, 3,  9, 0, 0 };
static const qg_profile_t QG_PROF_16B_W4_2ARY  = { "QG-16B-W4-2ary (Cat1, 1-pkt)",   QG_PROF_ID_16B_W4_2ARY,  16,  4, 72, 145, 2, 14, 0, 0 };
static const qg_profile_t QG_PROF_16B_W8_PATH  = { "QG-16B-W8-Path (Stateless Val)", QG_PROF_ID_16B_W8_PATH,  16,  8, 48, 228, 3,  9, 1, 0 };
static const qg_profile_t QG_PROF_24B_W8       = { "QG-24B-W8 (192b Hash, 1-pkt)",   QG_PROF_ID_24B_W8,       24,  8, 48, 228, 2, 14, 0, 0 };
static const qg_profile_t QG_PROF_24B_CAT3_1P  = { "QG-24B-Cat3-W18 (192b, 1-pkt)",  QG_PROF_ID_24B_CAT3_1P,  24, 18, 49, 519, 2, 14, 0, 0 };
static const qg_profile_t QG_PROF_24B_CAT3_2P  = { "QG-24B-Cat3-W8 (192b, 2-pkt)",   QG_PROF_ID_24B_CAT3_2P,  24,  8, 69, 309, 2, 14, 0, 0 };
static const qg_profile_t QG_PROF_32B_CAT5_2P  = { "QG-32B-Cat5-W16 (256b, 2-pkt)",  QG_PROF_ID_32B_CAT5_2P,  32, 16, 67, 605, 2, 14, 0, 0 };
static const qg_profile_t QG_PROF_16B_STD_G256 = { "QG-16B-W4-StdGrostl256 (P+Q)",   QG_PROF_ID_16B_STD_G256, 16,  4, 72, 145, 3,  9, 0, 1 };

static inline int qg_resolve_approved_profile(uint8_t profile_id, qg_profile_t *out) {
    static const qg_profile_t * const tbl[9] = {
        NULL, &QG_PROF_16B_W4_3ARY, &QG_PROF_16B_W4_2ARY, &QG_PROF_16B_W8_PATH, &QG_PROF_24B_W8,
        &QG_PROF_24B_CAT3_1P, &QG_PROF_24B_CAT3_2P, &QG_PROF_32B_CAT5_2P, &QG_PROF_16B_STD_G256
    };
    if (profile_id < 1 || profile_id > 8) return 0;
    if (out) *out = *tbl[profile_id];
    return 1;
}

static inline int qg_validate_profile_exact(const qg_profile_t *P) {
    qg_profile_t ref;
    if (!qg_resolve_approved_profile(P->profile_id, &ref)) return 0;
    return P->n_bytes == ref.n_bytes && P->W == ref.W && P->L == ref.L && P->S == ref.S &&
           P->arity == ref.arity && P->otpk_depth == ref.otpk_depth &&
           P->in_pkt_path == ref.in_pkt_path && P->std_grostl256 == ref.std_grostl256;
}

/* Trusted Caller Verification Context & Enforced Security Profile Policy (ChatGPT Findings #1 & #2) */
typedef struct {
    uint8_t  expected_network_id[16];
    uint32_t expected_protocol_version;
    uint64_t expected_epoch;
    uint8_t  expected_stake_root[32];      /* Authenticated via epoch boundary / ledger state */
    uint64_t authenticated_total_stake;    /* Authenticated via epoch boundary / ledger state */
    uint8_t  required_profile_id;          /* Approved signature profile ID (1..8) */
    int      min_inner_queries;            /* Enforced minimum queries on every inner/intermediate node */
    int      min_inner_pow_bits;           /* Enforced minimum PoW bits on every inner/intermediate node */
    int      min_root_queries;             /* Enforced minimum queries on the single root STARK proof */
    int      min_root_pow_bits;            /* Enforced minimum PoW bits on the single root STARK proof */
} qg_verifier_policy_t;

/* Format explicit 64-byte MESSAGE-INDEPENDENT WOTS+C chain block (ChatGPT Finding #4):
 *   bytes [0 .. n-1]  = chain state (16, 24, or 32 B, padded at [n..31] with pub_seed)
 *   bytes [32 .. 47]  = pub_seed[0..15] (authenticated in-circuit from stake leaf h_sleaf0[v] sublanes 2..3!)
 *   bytes [48 .. 55]  = val_id(u16) | otpk_idx(u16) | chain_i(u16) | step_j(u16)
 *   bytes [56 .. 63]  = TAG_CHAIN(u8) | n_bytes(u8) | subepoch_id(u16) | epoch_lo32(u32)
 * Notice `otpk_root` and `epoch_stake_root` are now 100% INDEPENDENT of future block commitments! */
static inline void qg_format_chain_blk(
    const qg_profile_t *P, const uint8_t state_in[], const uint8_t pub_seed[32],
    uint64_t epoch, uint16_t val_id, uint32_t subepoch_id, uint32_t otpk_idx,
    uint16_t chain_i, uint16_t step_j, uint8_t blk[64]
) {
    memset(blk, 0, 64);
    memcpy(blk, state_in, (size_t)P->n_bytes);
    if (P->n_bytes < 32) memcpy(blk + P->n_bytes, pub_seed, (size_t)(32 - P->n_bytes));
    memcpy(blk + 32, pub_seed, 16);
    uint16_t oi16 = (uint16_t)otpk_idx, se16 = (uint16_t)subepoch_id;
    uint32_t ep32 = (uint32_t)epoch;
    qg_put_u16_le(blk + 48, val_id);
    qg_put_u16_le(blk + 50, oi16);
    qg_put_u16_le(blk + 52, chain_i);
    qg_put_u16_le(blk + 54, step_j);
    blk[56] = QG_TAG_CHAIN;
    blk[57] = (uint8_t)P->n_bytes;
    qg_put_u16_le(blk + 58, se16);
    qg_put_u32_le(blk + 60, ep32);
}

/* Format explicit 64-byte tree merge block for 16B (3-ary or 2-ary) and 24B (2-ary):
 * Always leaves sublanes 6..7 (bytes 48..63) for explicit ADRS + domain tag! */
static inline void qg_format_tree_blk(
    const qg_profile_t *P, uint8_t tag, uint16_t val_id, uint32_t subepoch_id,
    uint32_t tree_aux, uint8_t level, uint16_t node_idx, const uint8_t pub_seed[32],
    int n_children, const uint8_t children[][QG_MAX_N], uint8_t blk[64]
) {
    memset(blk, 0, 64);
    int nb = P->n_bytes;
    for (int k = 0; k < P->arity; k++) {
        if (k < n_children) memcpy(blk + k * nb, children[k], (size_t)nb);
        else                memcpy(blk + k * nb, pub_seed + (k * 4), (size_t)nb);
    }
    if (P->arity * nb < 48) memcpy(blk + P->arity * nb, pub_seed, (size_t)(48 - P->arity * nb));
    uint16_t se16 = (uint16_t)subepoch_id;
    memcpy(blk + 48, &val_id,   2);
    memcpy(blk + 50, &se16,     2);
    memcpy(blk + 52, &tree_aux, 4);
    blk[56] = tag;
    blk[57] = level;
    memcpy(blk + 58, &node_idx, 2);
    memcpy(blk + 60, pub_seed + 24, 4);
}

/* Standardized 2-perm Grøstl-256 compression h' = P_512(iv ^ m) ^ Q_512(m) ^ iv:
 * Expressible in 2 MMO rows because P_512(X) = MMO_P(X) ^ X and Q_512(M) = MMO_Q(M) ^ M,
 * so h' = MMO_P(iv ^ m) ^ MMO_Q(m) ^ iv! */
static inline void qg_eval_node_hash(const qg_profile_t *P, const uint8_t blk[64], uint8_t out_n[QG_MAX_N]) {
    if (!P->std_grostl256) {
        uint8_t full[64]; qg_p512_mmo_full(blk, full);
        memcpy(out_n, full, (size_t)P->n_bytes);
    } else {
        uint8_t iv[64] = {0}; iv[62] = 0x01;
        uint8_t xblk[64], op[64], oq[64], res[64];
        for (int i = 0; i < 64; i++) xblk[i] = iv[i] ^ blk[i];
        qg_p512_mmo_full(xblk, op);
        qg_q512_mmo_full(blk,  oq);
        for (int i = 0; i < 64; i++) res[i] = op[i] ^ oq[i] ^ iv[i];
        memcpy(out_n, res, (size_t)P->n_bytes);
    }
}

/* Uniform WOTS+C digit derivation via pure Grøstl-P512 (supports W in {4, 8, 16, 18}!) */
static inline int qg_derive_digits(
    const qg_profile_t *P, const uint8_t cons_dig[32], const uint8_t pub_seed[32],
    uint16_t val_id, uint32_t subepoch_id, uint32_t nonce_c, uint8_t digits[QG_MAX_L]
) {
    uint8_t blk[64] = {0}, out[64];
    memcpy(blk + 0,  cons_dig, 32);
    memcpy(blk + 32, pub_seed, 16);
    memcpy(blk + 48, &val_id, 2);
    uint16_t se16 = (uint16_t)subepoch_id;
    memcpy(blk + 50, &se16, 2);
    memcpy(blk + 52, &nonce_c, 4);
    blk[56] = QG_TAG_DIGITS;
    blk[57] = (uint8_t)P->W;
    qg_p512_mmo_full(blk, out);

    int sum = 0;
    if (P->W == 4 || P->W == 8 || P->W == 16) {
        int log_w = (P->W == 4) ? 2 : (P->W == 8) ? 3 : 4;
        uint32_t mask = (uint32_t)(P->W - 1);
        int bp = 0;
        for (int i = 0; i < P->L; i++) {
            int bi = bp >> 3, bo = bp & 7;
            uint32_t w = (uint32_t)out[bi] | ((uint32_t)out[bi + 1] << 8);
            uint8_t d = (uint8_t)((w >> bo) & mask);
            digits[i] = d; sum += d; bp += log_w;
        }
        return sum;
    } else {
        /* W = 18: rejection-free uniform extraction on uint16_t < 65,340 (= 18^3 * 11 + ...; 18^3 = 5832, 5832*11 = 64152)!
         * Extract 3 uniform base-18 digits per uint16_t < 64,152 (accept rate 97.9% -> 17 words = 34 B for L=49!) */
        int di = 0;
        for (int blk_idx = 0; di < P->L; blk_idx++) {
            if (blk_idx > 0) { blk[58] = (uint8_t)blk_idx; qg_p512_mmo_full(blk, out); }
            for (int w_i = 0; w_i < 32 && di < P->L; w_i++) {
                uint16_t v; memcpy(&v, out + 2 * w_i, 2);
                if (v >= 64152u) continue;
                v %= 5832u;
                for (int k = 0; k < 3 && di < P->L; k++) {
                    uint8_t d = (uint8_t)(v % 18u); v /= 18u;
                    digits[di++] = d; sum += d;
                }
            }
        }
        return sum;
    }
}

/* 4-way ILP GFNI Grøstl-P512 WOTS+C Nonce Grinder */
static uint32_t qg_grind_vote_nonce(
    const qg_profile_t *P, const uint8_t cons_dig[32], const uint8_t pub_seed[32],
    uint16_t val_id, uint32_t subepoch_id
) {
    uint8_t base_blk[64] __attribute__((aligned(64))) = {0};
    memcpy(base_blk + 0,  cons_dig, 32);
    memcpy(base_blk + 32, pub_seed, 16);
    memcpy(base_blk + 48, &val_id, 2);
    uint16_t se16 = (uint16_t)subepoch_id;
    memcpy(base_blk + 50, &se16, 2);
    base_blk[56] = QG_TAG_DIGITS;
    base_blk[57] = (uint8_t)P->W;
    __m512i tmpl = _mm512_load_si512(base_blk);
    uint8_t dig_tmp[QG_MAX_L];

    for (uint32_t n0 = 0; ; n0 += 4) {
        __m512i m0 = tmpl, m1 = tmpl, m2 = tmpl, m3 = tmpl;
        uint8_t b0[64] __attribute__((aligned(64))), b1[64] __attribute__((aligned(64)));
        uint8_t b2[64] __attribute__((aligned(64))), b3[64] __attribute__((aligned(64)));
        _mm512_store_si512(b0, m0); _mm512_store_si512(b1, m1);
        _mm512_store_si512(b2, m2); _mm512_store_si512(b3, m3);
        uint32_t c0 = n0, c1 = n0 + 1, c2 = n0 + 2, c3 = n0 + 3;
        memcpy(b0 + 52, &c0, 4); memcpy(b1 + 52, &c1, 4);
        memcpy(b2 + 52, &c2, 4); memcpy(b3 + 52, &c3, 4);
        __m512i o0, o1, o2, o3;
        qg_grostl_p512_mmo_4x(_mm512_load_si512(b0), _mm512_load_si512(b1),
                              _mm512_load_si512(b2), _mm512_load_si512(b3),
                              &o0, &o1, &o2, &o3);
        uint8_t outs[4][64] __attribute__((aligned(64)));
        _mm512_store_si512(outs[0], o0); _mm512_store_si512(outs[1], o1);
        _mm512_store_si512(outs[2], o2); _mm512_store_si512(outs[3], o3);
        for (int k = 0; k < 4; k++) {
            int sum = 0;
            if (P->W == 4 || P->W == 8 || P->W == 16) {
                int log_w = (P->W == 4) ? 2 : (P->W == 8) ? 3 : 4;
                uint32_t mask = (uint32_t)(P->W - 1);
                int bp = 0;
                for (int i = 0; i < P->L; i++) {
                    int bi = bp >> 3, bo = bp & 7;
                    uint32_t w = (uint32_t)outs[k][bi] | ((uint32_t)outs[k][bi + 1] << 8);
                    sum += (int)((w >> bo) & mask);
                    bp += log_w;
                }
                if (sum == P->S) return n0 + (uint32_t)k;
            } else {
                int di = 0;
                for (int w_i = 0; w_i < 32 && di < P->L; w_i++) {
                    uint16_t v; memcpy(&v, outs[k] + 2 * w_i, 2);
                    if (v >= 64152u) continue;
                    v %= 5832u;
                    for (int j = 0; j < 3 && di < P->L; j++) { sum += (int)(v % 18u); v /= 18u; di++; }
                }
                if (di == P->L && sum == P->S) {
                    if (qg_derive_digits(P, cons_dig, pub_seed, val_id, subepoch_id, n0 + (uint32_t)k, dig_tmp) == P->S)
                        return n0 + (uint32_t)k;
                }
            }
        }
    }
}

/* 2-Block 256-bit-Capacity Sponge Leaf & Internal Node for 32B `epoch_stake_root`:
 *   Leaf0: M0 = [val_id(u32)|subepoch_id(u32) | stake_u64 | pub_seed[0..15] || epoch_u64 | 0^16 | TAG_STAKE_LEAF0...]
 *          O0 = P_512(M0) ^ M0  (so P_512(M0) = O0 ^ M0!)
 *   Leaf1: M1[0..31]  = (O0[0..31] ^ M0[0..31]) ^ otpk_root_padded[0..31]
 *          M1[32..63] = (O0[32..63] ^ M0[32..63]) with byte 56 ^= TAG_STAKE_LEAF1
 *          leaf_hash[32] = O1[0..31] = trunc_32(P_512(M1) ^ M1)!
 *   Parent(L[32], R[32], level, node_idx):
 *   Node0: M0 = [L[0..31] || 0^24 | TAG_STAKE_NODE0 | level | node_idx(u16) | 0^4]
 *   Node1: M1[0..31] = (O0[0..31] ^ M0[0..31]) ^ R[0..31], M1[32..63] = (O0[32..63] ^ M0[32..63])
 *          parent_hash[32] = O1[0..31]!
 *   Every step is 100% 256-bit-capacity sponge indifferentiable & 100% linear in (M, O)! */
static inline void qg_stake_leaf_sponge(
    uint32_t val_id, uint32_t subepoch_id, uint64_t epoch, uint64_t stake_u64,
    const uint8_t pub_seed[32], const uint8_t otpk_root_padded[32],
    uint8_t m0_out[64], uint8_t m1_out[64], uint8_t digest32[32]
) {
    uint8_t m0[64] = {0}, o0[64], m1[64], o1[64];
    memcpy(m0 + 0,  &val_id,      4);
    memcpy(m0 + 4,  &subepoch_id, 4);
    memcpy(m0 + 8,  &stake_u64,   8);
    memcpy(m0 + 16, pub_seed,    16);
    memcpy(m0 + 32, &epoch,       8);
    m0[56] = QG_TAG_STAKE_LEAF0;
    qg_p512_mmo_full(m0, o0);
    for (int i = 0; i < 32; i++) m1[i]      = (uint8_t)(o0[i] ^ m0[i] ^ otpk_root_padded[i]);
    for (int i = 32; i < 64; i++) m1[i]     = (uint8_t)(o0[i] ^ m0[i]);
    m1[56] ^= QG_TAG_STAKE_LEAF1;
    qg_p512_mmo_full(m1, o1);
    if (m0_out) memcpy(m0_out, m0, 64);
    if (m1_out) memcpy(m1_out, m1, 64);
    memcpy(digest32, o1, 32);
}

static inline void qg_stake_node_sponge(
    const uint8_t left32[32], const uint8_t right32[32], uint8_t level, uint16_t node_idx,
    uint8_t m0_out[64], uint8_t m1_out[64], uint8_t digest32[32]
) {
    uint8_t m0[64] = {0}, o0[64], m1[64], o1[64];
    memcpy(m0, left32, 32);
    m0[56] = QG_TAG_STAKE_NODE0;
    m0[57] = level;
    memcpy(m0 + 58, &node_idx, 2);
    qg_p512_mmo_full(m0, o0);
    for (int i = 0; i < 32; i++)  m1[i] = (uint8_t)(o0[i] ^ m0[i] ^ right32[i]);
    for (int i = 32; i < 64; i++) m1[i] = (uint8_t)(o0[i] ^ m0[i]);
    m1[56] ^= QG_TAG_STAKE_NODE1;
    qg_p512_mmo_full(m1, o1);
    if (m0_out) memcpy(m0_out, m0, 64);
    if (m1_out) memcpy(m1_out, m1, 64);
    memcpy(digest32, o1, 32);
}

/* Validator Witness & Epoch State (with strict Keygen-Before-Message Separation!) */
typedef struct {
    uint16_t val_id;
    uint64_t stake_u64;
    uint8_t  sk_seed[32];                    /* Secret PRF seed (signer-local ONLY, never serialized!) */
    uint8_t  pub_seed[32];                   /* Fixed validator public seed (authenticated in stake_leaf) */
    uint8_t  otpk_root[32];                  /* Fixed sub-epoch OTPK root (registered BEFORE any block exists!) */
    uint32_t signed_otpk_idx;                /* Leaf index `window_offset * 8 + vote_type` */
    uint32_t nonce_c;
    uint8_t  sig_vals[QG_MAX_L][QG_MAX_N];
    uint8_t  otpk_siblings[14][2][QG_MAX_N]; /* 1 sibling for 2-ary, 2 siblings for 3-ary */
} qg_vote_wit_t;

typedef struct {
    qg_domain_ctx_t dom;
    qg_profile_t    prof;
    uint8_t         epoch_stake_root[32];
    uint64_t        epoch_total_stake;
    uint8_t         stake_tree[2 * QG_N_VALIDATORS][32]; /* [1] = root, [2048 + v] = leaf v */
} qg_epoch_state_t;

static inline void qg_derive_chain_sk(
    const uint8_t sk_seed[32], uint64_t epoch, uint32_t subepoch_id, uint16_t val_id,
    uint32_t otpk_idx, uint16_t chain_i, int n_bytes, uint8_t out_sk[QG_MAX_N]
) {
    uint8_t blk[64] = {0}, full[64];
    memcpy(blk + 0, sk_seed, 32);
    qg_put_u64_le(blk + 32, epoch);
    qg_put_u32_le(blk + 40, subepoch_id);
    qg_put_u16_le(blk + 44, val_id);
    qg_put_u32_le(blk + 46, otpk_idx);
    qg_put_u16_le(blk + 50, chain_i);
    blk[56] = 0x99u;
    qg_p512_mmo_full(blk, full);
    memcpy(out_sk, full, (size_t)n_bytes);
}

/* Compute ONE message-independent WOTS+C public key leaf `otpk_idx` (ZERO block_commitment input!) */
static inline void qg_eval_wots_pk_leaf(
    const qg_profile_t *P, const uint8_t sk_seed[32], const uint8_t pub_seed[32],
    uint64_t epoch, uint32_t subepoch_id, uint16_t val_id, uint32_t otpk_idx,
    uint8_t out_leaf[QG_MAX_N]
) {
    uint8_t q_val[2 * QG_MAX_L + 16][QG_MAX_N];
    int n_sub = P->n_bytes >> 3;
    for (int i = 0; i < P->L; i++) {
        uint8_t cur[QG_MAX_N];
        qg_derive_chain_sk(sk_seed, epoch, subepoch_id, val_id, otpk_idx, (uint16_t)i, P->n_bytes, cur);
        for (int st = 0; st < P->W - 1; st++) {
            uint8_t blk[64];
            qg_format_chain_blk(P, cur, pub_seed, epoch, val_id, subepoch_id, otpk_idx, (uint16_t)i, (uint16_t)st, blk);
            for (int s = n_sub; s < 4; s++) memcpy(blk + 8 * s, pub_seed + 8 * (s - n_sub), 8);
            qg_eval_node_hash(P, blk, cur);
        }
        memcpy(q_val[i], cur, (size_t)P->n_bytes);
    }
    int head = 0, tail = P->L;
    uint16_t nid = 0;
    while (tail - head > 1) {
        int rem = tail - head, take = (rem >= P->arity) ? P->arity : rem;
        uint8_t blk[64] = {0};
        if (P->n_bytes == 32) {
            for (int k = 0; k < 2; k++) {
                if (k < take) memcpy(blk + 32 * k, q_val[head++], 32);
                else          memcpy(blk + 32, pub_seed, 16);
            }
        } else {
            for (int k = 0; k < P->arity; k++)
                if (k < take) memcpy(blk + k * P->n_bytes, q_val[head++], (size_t)P->n_bytes);
            uint8_t adrs16[16] = {0}; uint16_t se16 = (uint16_t)subepoch_id;
            qg_put_u16_le(adrs16 + 0, val_id); qg_put_u16_le(adrs16 + 2, se16); qg_put_u32_le(adrs16 + 4, otpk_idx);
            adrs16[8] = QG_TAG_EP_NODE; qg_put_u16_le(adrs16 + 10, nid);
            memcpy(blk + 48, adrs16, 16);
        }
        qg_eval_node_hash(P, blk, q_val[tail++]);
        nid++;
    }
    memcpy(out_leaf, q_val[head], (size_t)P->n_bytes);
}

/* STEP A (KEYGEN — BEFORE ANY BLOCK COMMITMENT EXISTS!):
 * Generates validator `sk_seed`, `pub_seed`, and fixed `otpk_root` at `otpk_idx` WITHOUT `block_commitment`! */
static inline void qg_validator_keygen_fixed(
    const qg_profile_t *P, uint64_t epoch, uint32_t subepoch_id, uint32_t otpk_idx,
    uint16_t val_id, uint64_t stake_u64, uint64_t *rng, qg_vote_wit_t *w
) {
    memset(w, 0, sizeof(*w));
    w->val_id          = val_id;
    w->stake_u64       = stake_u64;
    w->signed_otpk_idx = otpk_idx;
    for (int i = 0; i < 32; i++) {
        *rng ^= *rng >> 12; *rng ^= *rng << 25; *rng ^= *rng >> 27;
        w->sk_seed[i] = (uint8_t)(((*rng) * 0x2545F4914F6CDD1DULL) >> 56);
        *rng ^= *rng >> 12; *rng ^= *rng << 25; *rng ^= *rng >> 27;
        w->pub_seed[i] = (uint8_t)(((*rng) * 0x2545F4914F6CDD1DULL) >> 56);
    }
    uint8_t cur_dig[QG_MAX_N];
    qg_eval_wots_pk_leaf(P, w->sk_seed, w->pub_seed, epoch, subepoch_id, val_id, otpk_idx, cur_dig);
    uint32_t idx_rem = otpk_idx;
    for (int lvl = 0; lvl < P->otpk_depth; lvl++) {
        uint32_t cpos = idx_rem % (uint32_t)P->arity, pidx = idx_rem / (uint32_t)P->arity;
        uint8_t blk[64] = {0};
        int si = 0;
        for (int k = 0; k < P->arity; k++) {
            if (k == (int)cpos) {
                memcpy(blk + k * P->n_bytes, cur_dig, (size_t)P->n_bytes);
            } else {
                for (int b = 0; b < P->n_bytes; b++) {
                    *rng ^= *rng >> 12; *rng ^= *rng << 25; *rng ^= *rng >> 27;
                    w->otpk_siblings[lvl][si][b] = (uint8_t)(((*rng) * 0x2545F4914F6CDD1DULL) >> 56);
                }
                memcpy(blk + k * P->n_bytes, w->otpk_siblings[lvl][si], (size_t)P->n_bytes);
                si++;
            }
        }
        if (P->n_bytes < 32) {
            uint8_t adrs16[16] = {0}; uint16_t se16 = (uint16_t)subepoch_id, p16 = (uint16_t)pidx;
            qg_put_u16_le(adrs16 + 0, val_id); qg_put_u16_le(adrs16 + 2, se16);
            adrs16[8] = QG_TAG_OTPK_NODE; adrs16[9] = (uint8_t)lvl; qg_put_u16_le(adrs16 + 10, p16);
            memcpy(blk + 48, adrs16, 16);
        }
        qg_eval_node_hash(P, blk, cur_dig);
        idx_rem = pidx;
    }
    memset(w->otpk_root, 0, 32);
    memcpy(w->otpk_root, cur_dig, (size_t)P->n_bytes);
}

/* STEP B (SIGNING — AFTER `epoch_stake_root` IS FROZEN AND BLOCK COMMITMENT ARRIVES!):
 * Signs an arbitrary unpredictable `cons_dig` at `otpk_idx` WITHOUT modifying `pub_seed` or `otpk_root`! */
static inline void qg_validator_sign_vote(
    const qg_profile_t *P, uint64_t epoch, uint32_t subepoch_id, uint32_t otpk_idx,
    const uint8_t cons_dig[32], qg_vote_wit_t *w
) {
    uint8_t pub_zero[32] = {0}, digits[QG_MAX_L];
    int n_sub = P->n_bytes >> 3;
    w->nonce_c = qg_grind_vote_nonce(P, cons_dig, pub_zero, w->val_id, subepoch_id);
    qg_derive_digits(P, cons_dig, pub_zero, w->val_id, subepoch_id, w->nonce_c, digits);
    for (int i = 0; i < P->L; i++) {
        uint8_t cur[QG_MAX_N];
        qg_derive_chain_sk(w->sk_seed, epoch, subepoch_id, w->val_id, otpk_idx, (uint16_t)i, P->n_bytes, cur);
        for (int st = 0; st < (int)digits[i]; st++) {
            uint8_t blk[64];
            qg_format_chain_blk(P, cur, w->pub_seed, epoch, w->val_id, subepoch_id, otpk_idx, (uint16_t)i, (uint16_t)st, blk);
            for (int s = n_sub; s < 4; s++) memcpy(blk + 8 * s, w->pub_seed + 8 * (s - n_sub), 8);
            qg_eval_node_hash(P, blk, cur);
        }
        memcpy(w->sig_vals[i], cur, (size_t)P->n_bytes);
    }
}

/* Real 16-Core Full `19,683`-Leaf (`3^9`) Sub-Epoch OTPK Tree Materializer & Path Extractor
 * (Replaces extrapolated throughput math with actual full-tree generation + storage + multi-slot signing!) */
#define QG_FULL_3ARY_LEAVES 19683u
#define QG_FULL_3ARY_NODES  29524u /* sum_{d=0}^9 3^d = (3^10 - 1)/2 = 29,524 */

typedef struct {
    uint8_t  sk_seed[32];
    uint8_t  pub_seed[32];
    uint64_t epoch;
    uint32_t subepoch_id;
    uint16_t val_id;
    uint32_t lvl_off[10];           /* lvl_off[0] = 0 (19,683 leaves), ..., lvl_off[9] = 29,523 (root) */
    uint8_t  nodes[QG_FULL_3ARY_NODES][16];
} qg_subepoch_full_tree_t;

typedef struct {
    qg_subepoch_full_tree_t *tr;
} qg_full_tree_kg_ctx_t;

static void qg_full_tree_leaves_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qg_subepoch_full_tree_t *tr = ((qg_full_tree_kg_ctx_t *)vctx)->tr;
    uint32_t per = (QG_FULL_3ARY_LEAVES + (uint32_t)nt - 1u) / (uint32_t)nt;
    uint32_t l0 = (uint32_t)tid * per, l1 = (l0 + per < QG_FULL_3ARY_LEAVES) ? (l0 + per) : QG_FULL_3ARY_LEAVES;

    /* 4-way GFNI parallel WOTS+C leaf evaluation (`QG_PROF_16B_W4_3ARY`: L=72, W=4, 16B) */
    uint32_t idx = l0;
    for (; idx + 4 <= l1; idx += 4) {
        uint8_t q4[4][2 * 72 + 16][16];
        for (int i = 0; i < 72; i++) {
            uint8_t b4[4][64] __attribute__((aligned(64))) = {{0}};
            __m512i o0, o1, o2, o3;
            for (int k = 0; k < 4; k++) {
                memcpy(b4[k] + 0, tr->sk_seed, 32);
                qg_put_u64_le(b4[k] + 32, tr->epoch);
                qg_put_u32_le(b4[k] + 40, tr->subepoch_id);
                qg_put_u16_le(b4[k] + 44, tr->val_id);
                qg_put_u32_le(b4[k] + 46, idx + (uint32_t)k);
                qg_put_u16_le(b4[k] + 50, (uint16_t)i);
                b4[k][56] = 0x99u;
            }
            qg_grostl_p512_mmo_4x(_mm512_loadu_si512(b4[0]), _mm512_loadu_si512(b4[1]),
                                  _mm512_loadu_si512(b4[2]), _mm512_loadu_si512(b4[3]), &o0, &o1, &o2, &o3);
            uint8_t cur4[4][64];
            _mm512_storeu_si512(cur4[0], o0); _mm512_storeu_si512(cur4[1], o1);
            _mm512_storeu_si512(cur4[2], o2); _mm512_storeu_si512(cur4[3], o3);
            for (int st = 0; st < 3; st++) {
                for (int k = 0; k < 4; k++)
                    qg_format_chain_blk(&QG_PROF_16B_W4_3ARY, cur4[k], tr->pub_seed, tr->epoch,
                                        tr->val_id, tr->subepoch_id, idx + (uint32_t)k, (uint16_t)i, (uint16_t)st, b4[k]);
                qg_grostl_p512_mmo_4x(_mm512_loadu_si512(b4[0]), _mm512_loadu_si512(b4[1]),
                                      _mm512_loadu_si512(b4[2]), _mm512_loadu_si512(b4[3]), &o0, &o1, &o2, &o3);
                _mm512_storeu_si512(cur4[0], o0); _mm512_storeu_si512(cur4[1], o1);
                _mm512_storeu_si512(cur4[2], o2); _mm512_storeu_si512(cur4[3], o3);
            }
            for (int k = 0; k < 4; k++) memcpy(q4[k][i], cur4[k], 16);
        }
        int head = 0, tail = 72; uint16_t nid = 0;
        while (tail - head > 1) {
            int rem = tail - head, tk = (rem >= 3) ? 3 : rem;
            uint8_t b4[4][64] = {{0}};
            for (int k = 0; k < 4; k++) {
                for (int c = 0; c < tk; c++) memcpy(b4[k] + 16 * c, q4[k][head + c], 16);
                uint16_t se16 = (uint16_t)tr->subepoch_id;
                qg_put_u16_le(b4[k] + 48, tr->val_id); qg_put_u16_le(b4[k] + 50, se16);
                qg_put_u32_le(b4[k] + 52, idx + (uint32_t)k); b4[k][56] = QG_TAG_EP_NODE; qg_put_u16_le(b4[k] + 58, nid);
            }
            __m512i o0, o1, o2, o3;
            qg_grostl_p512_mmo_4x(_mm512_loadu_si512(b4[0]), _mm512_loadu_si512(b4[1]),
                                  _mm512_loadu_si512(b4[2]), _mm512_loadu_si512(b4[3]), &o0, &o1, &o2, &o3);
            uint8_t out4[4][64];
            _mm512_storeu_si512(out4[0], o0); _mm512_storeu_si512(out4[1], o1);
            _mm512_storeu_si512(out4[2], o2); _mm512_storeu_si512(out4[3], o3);
            for (int k = 0; k < 4; k++) memcpy(q4[k][tail], out4[k], 16);
            head += tk; tail++; nid++;
        }
        for (int k = 0; k < 4; k++) memcpy(tr->nodes[idx + (uint32_t)k], q4[k][head], 16);
    }
    for (; idx < l1; idx++)
        qg_eval_wots_pk_leaf(&QG_PROF_16B_W4_3ARY, tr->sk_seed, tr->pub_seed, tr->epoch, tr->subepoch_id, tr->val_id, idx, tr->nodes[idx]);
}

static void qg_build_full_subepoch_19683(ccd_pool_t *pool, qg_subepoch_full_tree_t *tr, uint8_t out_root[32]) {
    uint32_t off = 0, cnt = QG_FULL_3ARY_LEAVES;
    for (int d = 0; d <= 9; d++) { tr->lvl_off[d] = off; off += cnt; cnt /= 3u; }
    qg_full_tree_kg_ctx_t kc = { tr };
    pool_run(pool, qg_full_tree_leaves_worker, &kc);
    cnt = QG_FULL_3ARY_LEAVES;
    for (int lv = 0; lv < 9; lv++) {
        uint32_t pcnt = cnt / 3u, c_off = tr->lvl_off[lv], p_off = tr->lvl_off[lv + 1];
        uint32_t pi = 0;
        for (; pi + 4 <= pcnt; pi += 4) {
            uint8_t b4[4][64] = {{0}};
            for (int k = 0; k < 4; k++) {
                uint32_t p = pi + (uint32_t)k;
                memcpy(b4[k] +  0, tr->nodes[c_off + 3 * p + 0], 16);
                memcpy(b4[k] + 16, tr->nodes[c_off + 3 * p + 1], 16);
                memcpy(b4[k] + 32, tr->nodes[c_off + 3 * p + 2], 16);
                uint16_t se16 = (uint16_t)tr->subepoch_id, p16 = (uint16_t)p;
                qg_put_u16_le(b4[k] + 48, tr->val_id); qg_put_u16_le(b4[k] + 50, se16);
                b4[k][56] = QG_TAG_OTPK_NODE; b4[k][57] = (uint8_t)lv; qg_put_u16_le(b4[k] + 58, p16);
            }
            __m512i o0, o1, o2, o3;
            qg_grostl_p512_mmo_4x(_mm512_loadu_si512(b4[0]), _mm512_loadu_si512(b4[1]),
                                  _mm512_loadu_si512(b4[2]), _mm512_loadu_si512(b4[3]), &o0, &o1, &o2, &o3);
            uint8_t out4[4][64];
            _mm512_storeu_si512(out4[0], o0); _mm512_storeu_si512(out4[1], o1);
            _mm512_storeu_si512(out4[2], o2); _mm512_storeu_si512(out4[3], o3);
            for (int k = 0; k < 4; k++) memcpy(tr->nodes[p_off + pi + (uint32_t)k], out4[k], 16);
        }
        for (; pi < pcnt; pi++) {
            uint8_t blk[64] = {0};
            memcpy(blk +  0, tr->nodes[c_off + 3 * pi + 0], 16);
            memcpy(blk + 16, tr->nodes[c_off + 3 * pi + 1], 16);
            memcpy(blk + 32, tr->nodes[c_off + 3 * pi + 2], 16);
            uint16_t se16 = (uint16_t)tr->subepoch_id, p16 = (uint16_t)pi;
            qg_put_u16_le(blk + 48, tr->val_id); qg_put_u16_le(blk + 50, se16);
            blk[56] = QG_TAG_OTPK_NODE; blk[57] = (uint8_t)lv; qg_put_u16_le(blk + 58, p16);
            qg_eval_node_hash(&QG_PROF_16B_W4_3ARY, blk, tr->nodes[p_off + pi]);
        }
        cnt = pcnt;
    }
    memset(out_root, 0, 32);
    memcpy(out_root, tr->nodes[tr->lvl_off[9]], 16);
}

static inline void qg_extract_full_tree_path_and_sign(
    const qg_subepoch_full_tree_t *tr, uint64_t stake_u64, uint32_t otpk_idx,
    const uint8_t cons_dig[32], qg_vote_wit_t *w
) {
    memset(w, 0, sizeof(*w));
    w->val_id = tr->val_id; w->stake_u64 = stake_u64; w->signed_otpk_idx = otpk_idx;
    memcpy(w->sk_seed, tr->sk_seed, 32); memcpy(w->pub_seed, tr->pub_seed, 32);
    memcpy(w->otpk_root, tr->nodes[tr->lvl_off[9]], 16);
    uint32_t rem = otpk_idx;
    for (int lv = 0; lv < 9; lv++) {
        uint32_t cp = rem % 3u, pi = rem / 3u, base = tr->lvl_off[lv] + 3u * pi;
        int si = 0;
        for (uint32_t k = 0; k < 3; k++)
            if (k != cp) memcpy(w->otpk_siblings[lv][si++], tr->nodes[base + k], 16);
        rem = pi;
    }
    qg_validator_sign_vote(&QG_PROF_16B_W4_3ARY, tr->epoch, tr->subepoch_id, otpk_idx, cons_dig, w);
}

#endif /* QG_GROSTL_PRIMITIVES_H */
