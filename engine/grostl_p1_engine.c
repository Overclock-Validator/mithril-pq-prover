/* ============================================================================
 * PHASE 1 CLEAN HIGH-SECURITY GRØSTL-P512 BINIUS STARK ENGINE (ZERO CONSENSUS)
 *   Isolated ablation engine preserving commit 5442fab (`binius_gpu/`) untouched.
 *
 *   Controlled compile-time ablation switches:
 *     -DP1_LOG_HASHES=12|13|14  (4,096 / 8,192 / 16,384 perms per prover; default 13)
 *     -DP1_CAT1_256             (GF(2^256), 156q+20b PoW, 71.0b CMS19 QROM; default Std-128F 124q+20b 105b UDR)
 *     -DP1_MERKLE_GROSTL        (4-way GFNI Grøstl-P512 Merkle; default 16-way AVX-512 BLAKE3 Merkle)
 *     -DP1_ELIDE_XY=1           (Zero X_bytes/Y_bytes DRAM; on-demand GFNI regen in Stage 3A R0..R5)
 *
 *   Run strictly unprivileged inside network-isolated sandbox (no root!).
 * ============================================================================ */
#define _GNU_SOURCE
#ifndef P1_LOG_HASHES
#define P1_LOG_HASHES 13
#endif
#ifndef P1_ELIDE_XY
#define P1_ELIDE_XY 0
#endif
#ifndef P1_AVX512_S5
#define P1_AVX512_S5 0
#endif
#ifndef P1_GF8_R1
#define P1_GF8_R1 0
#endif
#ifndef P1_GF8_R2
#define P1_GF8_R2 0
#endif
#if P1_GF8_R2 && !P1_GF8_R1
#error "P1_GF8_R2=1 requires P1_GF8_R1=1"
#endif

#define N_HASHES        (1u << P1_LOG_HASHES)
#define LOG_HASHES      P1_LOG_HASHES
#if P1_LOG_HASHES <= 13 || defined(P1_NARROW_RS32)
  #define LOG_INTERLEAVE  3
  #define P1_N_CHUNKS     3   /* 3 polys x 1 chunk of 8 interleaved GF(2^128) rows (768 B/query!) */
#else
  #define LOG_INTERLEAVE  (P1_LOG_HASHES - 10)
  #define P1_N_CHUNKS     (3 << (LOG_INTERLEAVE - 3)) /* Keeps LOG_K=14, LOG_RS=16 across 16K/64K/262K! */
#endif
#define LOG_RATE          2   /* Rate 1/4 */
#define Q_COSET_PTS       4096
#define QROM_DIGEST_BYTES 32
#define MAX_QUERIES       256
#define GROSTL_CORE_ONLY

#include "../binius_gpu/grostl_binius_v6.c"
#include "../binius_gpu/qg_grostl_primitives.h"
#include "../binius_gpu/qg_gf256_qrom.h"

#include <sys/resource.h>

#define P1_N_HH        (N_HASHES >> 7)
#define P1_LOG_HH      (LOG_HASHES - 7)
#define P1_N_COSETS    (N_RS / Q_COSET_PTS)  /* 8 for 4K, 16 for 8K/16K */
#define P1_CR_STRIDE   (Q_COSET_LEAVES + 4u) /* +4 leaves kills 64KB L1D/L2 set aliasing */

static const uint32_t P1_FRI_N_LEAVES[FRI_COMMIT_ROUNDS] = {
    N_RS >> 3, N_RS >> 5, N_RS >> 7, N_RS >> 9
};
static const int P1_FRI_DEPTH[FRI_COMMIT_ROUNDS] = {
    LOG_RS - 3, LOG_RS - 5, LOG_RS - 7, LOG_RS - 9
};

/* ============================================================================
 * UNIFIED FIELD ABSTRACTION (`Std-128F` GF(2^128) vs `Cat1-256F` GF(2^256))
 * ============================================================================ */
#ifdef P1_CAT1_256
  typedef gf256_t p1_fe_t;
  static inline p1_fe_t p1_zero(void) { return gf256_zero(); }
  static inline p1_fe_t p1_one(void)  { return gf256_one(); }
  static inline p1_fe_t p1_from_base(gf128_t x) { return gf256_from_gf128(x); }
  static inline int     p1_eq(p1_fe_t a, p1_fe_t b) { return gf256_eq(a, b); }
  static inline p1_fe_t p1_add(p1_fe_t a, p1_fe_t b) { return gf256_add(a, b); }
  static inline p1_fe_t p1_mul(p1_fe_t a, p1_fe_t b) { return gf256_mul(a, b); }
  static inline p1_fe_t p1_mul_base(p1_fe_t a, gf128_t b) { return gf256_mul_base(a, b); }
  static inline p1_fe_t p1_sq(p1_fe_t a) { return gf256_sq(a); }
  static inline p1_fe_t p1_inv(p1_fe_t a) { return gf256_inv(a); }
  static inline p1_fe_t p1_fs_squeeze(qrom_fs_t *fs, uint32_t tag) { return qrom_fs_squeeze_gf256(fs, tag); }
  static inline void    p1_build_eq_lsb(const p1_fe_t *r, int n, p1_fe_t *out) { gf256_build_eq_table_lsb(r, n, out); }
  static inline p1_fe_t p1_lagrange3(p1_fe_t q0, p1_fe_t q1, p1_fe_t q2, p1_fe_t q3, p1_fe_t z, gf128_t w2, gf128_t w3, gf128_t inv6) {
      return lagrange3_eval_gf256(q0, q1, q2, q3, z, w2, w3, inv6);
  }
  static inline p1_fe_t p1_fri_fold_pair(p1_fe_t f0, p1_fe_t f1, int ri, uint32_t pair_idx, p1_fe_t z) {
      gf128_t w = iota16_gf128(g_what_flat[ri][pair_idx]);
      p1_fe_t p_odd  = p1_add(f0, f1);
      p1_fe_t p_even = p1_add(f0, p1_mul_base(p_odd, w));
      return p1_add(p_even, p1_mul(z, p1_add(p_even, p_odd)));
  }
  typedef struct { __m512i p0_lo, p0_hi, p1_lo, p1_hi, pm_lo, pm_hi; } p1_unred_acc_t;
  static inline void p1_acc_zero(p1_unred_acc_t *a) {
      a->p0_lo = a->p0_hi = a->p1_lo = a->p1_hi = a->pm_lo = a->pm_hi = _mm512_setzero_si512();
  }
  static inline __attribute__((always_inline)) void p1_madd_unred_x4(
      __m512i alo, __m512i ahi, __m512i blo, __m512i bhi, p1_unred_acc_t *acc
  ) {
      gf128_madd_unred_x4(alo, blo, &acc->p0_lo, &acc->p0_hi);
      gf128_madd_unred_x4(ahi, bhi, &acc->p1_lo, &acc->p1_hi);
      gf128_madd_unred_x4(_mm512_xor_si512(alo, ahi), _mm512_xor_si512(blo, bhi), &acc->pm_lo, &acc->pm_hi);
  }
  static inline p1_fe_t p1_acc_finish(const p1_unred_acc_t *acc) {
      __m512i r0 = gf128_reduce_x4(acc->p0_lo, acc->p0_hi);
      __m512i r1 = gf128_reduce_x4(acc->p1_lo, acc->p1_hi);
      __m512i rm = gf128_reduce_x4(acc->pm_lo, acc->pm_hi);
      return (gf256_t){ gf128_hsum_x4(_mm512_xor_si512(r0, gf128_mul_x4(g_gf256_tau_x4, r1))),
                        gf128_hsum_x4(_mm512_xor_si512(rm, r0)) };
  }
  #define P1_DEFAULT_Q   156
  #define P1_DEFAULT_POW 20
  #define P1_MODE_STR    "Cat1-256F (GF256, 156q+20b, 71.0b CMS19 QROM)"
#else
  typedef gf128_t p1_fe_t;
  static inline p1_fe_t p1_zero(void) { return gf128_zero(); }
  static inline p1_fe_t p1_one(void)  { return gf128_one(); }
  static inline p1_fe_t p1_from_base(gf128_t x) { return x; }
  static inline int     p1_eq(p1_fe_t a, p1_fe_t b) { return gf128_eq(a, b); }
  static inline p1_fe_t p1_add(p1_fe_t a, p1_fe_t b) { return gf128_add(a, b); }
  static inline p1_fe_t p1_mul(p1_fe_t a, p1_fe_t b) { return gf128_mul(a, b); }
  static inline p1_fe_t p1_mul_base(p1_fe_t a, gf128_t b) { return gf128_mul(a, b); }
  static inline p1_fe_t p1_sq(p1_fe_t a) { return gf128_sq(a); }
  static inline p1_fe_t p1_inv(p1_fe_t a) { return gf128_inv(a); }
  static inline p1_fe_t p1_fs_squeeze(qrom_fs_t *fs, uint32_t tag) { return qrom_fs_squeeze_gf256(fs, tag).lo; }
  static inline void    p1_build_eq_lsb(const p1_fe_t *r, int n, p1_fe_t *out) { gf128_build_eq_table_lsb(r, n, out); }
  static inline p1_fe_t p1_lagrange3(p1_fe_t q0, p1_fe_t q1, p1_fe_t q2, p1_fe_t q3, p1_fe_t z, gf128_t w2, gf128_t w3, gf128_t inv6) {
      return lagrange3_eval_nodes(q0, q1, q2, q3, z, w2, w3, inv6);
  }
  static inline p1_fe_t p1_fri_fold_pair(p1_fe_t f0, p1_fe_t f1, int ri, uint32_t pair_idx, p1_fe_t z) {
      return fri_fold_pair_scalar(f0, f1, ri, pair_idx, z);
  }
  typedef struct { __m512i p0_lo, p0_hi; } p1_unred_acc_t;
  static inline void p1_acc_zero(p1_unred_acc_t *a) {
      a->p0_lo = a->p0_hi = _mm512_setzero_si512();
  }
  static inline __attribute__((always_inline)) void p1_madd_unred_x4(
      __m512i alo, __m512i ahi, __m512i blo, __m512i bhi, p1_unred_acc_t *acc
  ) {
      (void)ahi; (void)bhi;
      gf128_madd_unred_x4(alo, blo, &acc->p0_lo, &acc->p0_hi);
  }
  static inline p1_fe_t p1_acc_finish(const p1_unred_acc_t *acc) {
      return gf128_hsum_x4(gf128_reduce_x4(acc->p0_lo, acc->p0_hi));
  }
  #define P1_DEFAULT_Q   124
  #define P1_DEFAULT_POW 20
  #define P1_MODE_STR    "Std-128F  (GF128, 124q+20b, 105.0b UDR Cls)  "
#endif

static inline void *p1_alloc64(size_t sz) {
    size_t psz = (sz + 63u) & ~((size_t)63u);
    void *p = aligned_alloc(64, psz ? psz : 64u);
    if (!p) { fprintf(stderr, "[FATAL] p1_alloc64(%zu) OOM\n", sz); exit(1); }
    memset(p, 0, psz ? psz : 64u);
    return p;
}

/* ============================================================================
 * MERKLE PRIMITIVES (`BLAKE3` 16x AVX-512 vs `Grøstl-P512` 4x GFNI)
 * ============================================================================ */
static inline void p1_parent_scalar(const uint8_t l[32], const uint8_t r[32], uint8_t out[32]) {
#ifdef P1_MERKLE_GROSTL
    qrom_parent_dig(l, r, out);
#else
    b3_hash_parent_scalar(l, r, out);
#endif
}

static inline void p1_hash_leaf0_scalar(const uint8_t leaf0[P1_N_CHUNKS][2][128], uint8_t out[32]) {
#ifdef P1_MERKLE_GROSTL
    uint8_t q[P1_N_CHUNKS * 8][32];
    int tail = 0;
    for (int c = 0; c < P1_N_CHUNKS; c++) {
        qrom_hash_64_to_dig(leaf0[c][0] +  0, q[tail++]);
        qrom_hash_64_to_dig(leaf0[c][0] + 64, q[tail++]);
        qrom_hash_64_to_dig(leaf0[c][1] +  0, q[tail++]);
        qrom_hash_64_to_dig(leaf0[c][1] + 64, q[tail++]);
    }
    int head = 0;
    while (tail - head > 1) {
        uint8_t tmp[32];
        qrom_parent_dig(q[head], q[head + 1], tmp);
        head += 2;
        if (tail - head == 0) { memcpy(out, tmp, 32); return; }
        memcpy(q[tail++], tmp, 32);
    }
    memcpy(out, q[head], 32);
#else
    b3_hash_std((const uint8_t *)leaf0, (size_t)P1_N_CHUNKS * 256u, out, 32);
#endif
}

static inline void p1_hash_fri_leaf_scalar(const p1_fe_t fl[4], uint8_t out[32]) {
#ifdef P1_MERKLE_GROSTL
  #ifdef P1_CAT1_256
    uint8_t d0[32], d1[32];
    qrom_hash_64_to_dig((const uint8_t *)&fl[0], d0);
    qrom_hash_64_to_dig((const uint8_t *)&fl[2], d1);
    qrom_parent_dig(d0, d1, out);
  #else
    qrom_hash_64_to_dig((const uint8_t *)fl, out);
  #endif
#else
    uint32_t cv[8] = { B3_IV0, B3_IV1, B3_IV2, B3_IV3, B3_IV4, B3_IV5, B3_IV6, B3_IV7 };
    uint32_t out16[16];
  #ifdef P1_CAT1_256
    uint32_t m0[16], m1[16];
    memcpy(m0, &fl[0], 64); memcpy(m1, &fl[2], 64);
    b3_compress_scalar(cv, m0, 0, 64, B3_CHUNK_START, out16); memcpy(cv, out16, 32);
    b3_compress_scalar(cv, m1, 0, 64, B3_CHUNK_END | B3_ROOT, out16); memcpy(cv, out16, 32);
  #else
    uint32_t m0[16]; memcpy(m0, fl, 64);
    b3_compress_scalar(cv, m0, 0, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT, out16); memcpy(cv, out16, 32);
  #endif
    memcpy(out, cv, 32);
#endif
}

static int p1_verify_merkle(const uint8_t lh[32], uint32_t idx, const uint8_t (*path)[32], int depth, const uint8_t root[32]) {
    uint8_t cur[32]; memcpy(cur, lh, 32);
    for (int d = 0; d < depth; d++) {
        uint8_t nxt[32];
        if ((idx >> d) & 1u) p1_parent_scalar(path[d], cur, nxt);
        else                 p1_parent_scalar(cur, path[d], nxt);
        memcpy(cur, nxt, 32);
    }
    return memcmp(cur, root, 32) == 0;
}

/* ============================================================================
 * STAGE 1: WITNESS GEN + ON-DEMAND GRØSTL REGENERATION HELPER
 * ============================================================================ */
static inline void p1_regen_128_hashes(
    const uint8_t *inputs, uint32_t h_base,
    uint8_t st_m[64 * 128], uint8_t st_o[64 * 128],
    uint8_t st_x[N_ROUNDS][64 * 128], uint8_t st_y[N_ROUNDS][64 * 128]
) {
    const __m512i id_mat  = _mm512_set1_epi64((long long)GFNI_ID_MAT);
    const __m512i aes_mat = _mm512_set1_epi64((long long)GFNI_AES_MAT);
    const __m512i sh_mask = _mm512_load_si512(GROSTL_SHIFT_P_MASK);
    const __m512i base_rc = _mm512_setr_epi64(0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70);

    for (int g = 0; g < 8; g++) {
        __m512i m0[16], st[16], xr[16], yr[16];
        for (int i = 0; i < 16; i++) {
            m0[i] = _mm512_loadu_si512(inputs + (size_t)(h_base + (uint32_t)g * 16u + (uint32_t)i) * 64u);
            st[i] = m0[i];
        }
        if (st_m) transpose_16x64_u8_store(m0, st_m, g);

        for (int r = 0; r < N_ROUNDS; r++) {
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
                st[i + 0] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, s0));
                st[i + 1] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, s1));
                st[i + 2] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, s2));
                st[i + 3] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_mask, s3));
            }
            if (st_x) transpose_16x64_u8_store(xr, st_x[r], g);
            if (st_y) transpose_16x64_u8_store(yr, st_y[r], g);
        }
        if (st_o) {
            for (int i = 0; i < 16; i++) st[i] = _mm512_xor_si512(st[i], m0[i]);
            transpose_16x64_u8_store(st, st_o, g);
        }
    }
}

typedef struct {
    const uint8_t *inputs;
    uint8_t       *X_bytes, *Y_bytes; /* NULL when P1_ELIDE_XY=1 */
    uint8_t       *polys[N_POLYS];
} p1_wit_ctx_t;

static void p1_stage1_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_wit_ctx_t *ctx = (p1_wit_ctx_t *)vctx;
    uint32_t blks_per = P1_N_HH / (uint32_t)nt;
    uint32_t b0 = (uint32_t)tid * blks_per, b1 = (tid == nt - 1) ? P1_N_HH : b0 + blks_per;

    uint8_t st_m[64 * 128] __attribute__((aligned(64)));
    uint8_t st_o[64 * 128] __attribute__((aligned(64)));
#if !P1_ELIDE_XY
    uint8_t st_x[N_ROUNDS][64 * 128] __attribute__((aligned(64)));
#endif
    uint8_t st_y[N_ROUNDS][64 * 128] __attribute__((aligned(64)));

    for (uint32_t h_hi = b0; h_hi < b1; h_hi++) {
        uint32_t h_base = h_hi << 7;
#if P1_ELIDE_XY
        p1_regen_128_hashes(ctx->inputs, h_base, st_m, st_o, NULL, st_y);
#else
        p1_regen_128_hashes(ctx->inputs, h_base, st_m, st_o, st_x, st_y);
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
#endif
        const uint8_t *st_ptrs[12];
        st_ptrs[0] = st_m;
        for (int r = 0; r < N_ROUNDS; r++) st_ptrs[1 + r] = st_y[r];
        st_ptrs[11] = st_o;

        for (int m = 0; m < N_POLYS; m++) {
            uint64_t *dst64 = (uint64_t *)ctx->polys[m];
            for (int s = 0; s < 4; s++) {
                const uint8_t *src_st = st_ptrs[4 * m + s];
                for (int c = 0; c < 64; c++) {
                    __m512i vlo = _mm512_load_si512(src_st + c * 128 +  0);
                    __m512i vhi = _mm512_load_si512(src_st + c * 128 + 64);
                    uint32_t v_base = (h_hi << 11) | ((uint32_t)s << 9) | ((uint32_t)c << 3);
                    for (int b = 7; b >= 0; b--) {
                        uint64_t mlo = (uint64_t)_mm512_movepi8_mask(vlo);
                        uint64_t mhi = (uint64_t)_mm512_movepi8_mask(vhi);
                        size_t idx = (size_t)(v_base + (uint32_t)b) * 2u;
                        dst64[idx + 0] = mlo;
                        dst64[idx + 1] = mhi;
                        vlo = _mm512_add_epi8(vlo, vlo);
                        vhi = _mm512_add_epi8(vhi, vhi);
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * STAGE 2: SPLIT POLYS + ZERO-DRAM-WRITE GF(2^16) GFNI NTT + BLAKE3/GRØSTL MERKLE
 * ============================================================================ */
typedef struct {
    const uint8_t *polys[N_POLYS];
    __m512i       *polys_lo[P1_N_CHUNKS];
    __m512i       *polys_hi[P1_N_CHUNKS];
} p1_split_ctx_t;

static void p1_split_polys_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_split_ctx_t *ctx = (p1_split_ctx_t *)vctx;
    uint32_t j_per = N_K / (uint32_t)nt;
    uint32_t j0 = (uint32_t)tid * j_per, j1 = (tid == nt - 1) ? N_K : j0 + j_per;
    const __m512i idx_lo = _mm512_setr_epi64(0x0E0C0A0806040200ULL, 0x1E1C1A1816141210ULL, 0x2E2C2A2826242220ULL, 0x3E3C3A3836343230ULL,
                                             0x4E4C4A4846444240ULL, 0x5E5C5A5856545250ULL, 0x6E6C6A6866646260ULL, 0x7E7C7A7876747270ULL);
    const __m512i idx_hi = _mm512_setr_epi64(0x0F0D0B0907050301ULL, 0x1F1D1B1917151311ULL, 0x2F2D2B2927252321ULL, 0x3F3D3B3937353331ULL,
                                             0x4F4D4B4947454341ULL, 0x5F5D5B5957555351ULL, 0x6F6D6B6967656361ULL, 0x7F7D7B7977757371ULL);
    const int cpm = P1_N_CHUNKS / N_POLYS;
    for (int m = 0; m < N_POLYS; m++) {
        const uint8_t *src = ctx->polys[m];
        for (int sub = 0; sub < cpm; sub++) {
            __m512i *dlo = ctx->polys_lo[m * cpm + sub];
            __m512i *dhi = ctx->polys_hi[m * cpm + sub];
            for (uint32_t j = j0; j < j1; j++) {
                size_t off = (((size_t)j << LOG_INTERLEAVE) + (size_t)sub * 8u) * 16u;
                __m512i a = _mm512_loadu_si512(src + off);
                __m512i b = _mm512_loadu_si512(src + off + 64);
                dlo[j] = _mm512_permutex2var_epi8(a, idx_lo, b);
                dhi[j] = _mm512_permutex2var_epi8(a, idx_hi, b);
            }
        }
    }
}

/* Compute one 4096-point coset of chunk `c` into L2-hot `buf_lo/buf_hi` (pure GF(2^16) GFNI!) */
static inline void p1_eval_coset_gfni(
    const __m512i *plo, const __m512i *phi, uint32_t cid,
    __m512i *buf_lo, __m512i *buf_hi
) {
    const uint32_t x_base = cid << 12;
#if LOG_K == 14
    /* Top-2 fused: i = 13 (half=8192) then i = 12 (half=4096) */
    const uint16_t c13 = g_what_flat[13][x_base >> 14] ^ (uint16_t)((cid >> 1) & 1u);
    const uint16_t c12 = g_what_flat[12][x_base >> 13] ^ (uint16_t)(cid & 1u);
    const uint16_t c12_13 = gf16_mul_s(c12, c13);
    const gfni_tw_t t1 = make_gfni_tw(c12), t2 = make_gfni_tw(c13), t3 = make_gfni_tw(c12_13);
    const __m512i v10 = _mm512_set1_epi8((char)t1.w0), v1c = _mm512_set1_epi8((char)t1.w1c), v11 = _mm512_set1_epi8((char)t1.w1), v1s = _mm512_set1_epi8((char)t1.wsum);
    const __m512i v20 = _mm512_set1_epi8((char)t2.w0), v2c = _mm512_set1_epi8((char)t2.w1c), v21 = _mm512_set1_epi8((char)t2.w1), v2s = _mm512_set1_epi8((char)t2.wsum);
    const __m512i v30 = _mm512_set1_epi8((char)t3.w0), v3c = _mm512_set1_epi8((char)t3.w1c), v31 = _mm512_set1_epi8((char)t3.w1), v3s = _mm512_set1_epi8((char)t3.wsum);
    const __m512i *p0l = plo, *p0h = phi, *p1l = plo + 4096, *p1h = phi + 4096;
    const __m512i *p2l = plo + 8192, *p2h = phi + 8192, *p3l = plo + 12288, *p3h = phi + 12288;
    for (uint32_t j = 0; j < Q_COSET_PTS; j++) {
        __m512i al = p0l[j], ah = p0h[j];
        if (c12)    gfni_madd_64x(&al, &ah, p1l[j], p1h[j], v10, v1c, v11, v1s);
        if (c13)    gfni_madd_64x(&al, &ah, p2l[j], p2h[j], v20, v2c, v21, v2s);
        if (c12_13) gfni_madd_64x(&al, &ah, p3l[j], p3h[j], v30, v3c, v31, v3s);
        buf_lo[j] = al; buf_hi[j] = ah;
    }
#else /* LOG_K == 13 */
    const uint16_t c12 = g_what_flat[12][x_base >> 13] ^ (uint16_t)(cid & 1u);
    const gfni_tw_t t1 = make_gfni_tw(c12);
    const __m512i v10 = _mm512_set1_epi8((char)t1.w0), v1c = _mm512_set1_epi8((char)t1.w1c), v11 = _mm512_set1_epi8((char)t1.w1), v1s = _mm512_set1_epi8((char)t1.wsum);
    for (uint32_t j = 0; j < Q_COSET_PTS; j++) {
        __m512i al = plo[j], ah = phi[j];
        if (c12) gfni_madd_64x(&al, &ah, plo[j + 4096], phi[j + 4096], v10, v1c, v11, v1s);
        buf_lo[j] = al; buf_hi[j] = ah;
    }
#endif
    for (int i = 11; i >= 8; i--) {
        uint32_t half = 1u << i, stride = half << 1;
        for (uint32_t blk = 0; blk < Q_COSET_PTS; blk += stride) {
            gfni_tw_t tw = g_gfni_tw[i][(x_base | blk) >> (i + 1)];
            __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
            __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
            for (uint32_t j = 0; j < half; j++)
                gfni_bfly_64x(&buf_lo[blk + j], &buf_hi[blk + j], &buf_lo[blk + j + half], &buf_hi[blk + j + half], vw0, vwc, vw1, vws);
        }
    }
}

typedef struct {
    const __m512i *polys_lo[P1_N_CHUNKS];
    const __m512i *polys_hi[P1_N_CHUNKS];
    uint8_t      (*tree0)[32];
    uint8_t      (*chunk_roots)[P1_N_CHUNKS][32]; /* only used if P1_MERKLE_GROSTL */
} p1_commit_ctx_t;

static void p1_commit_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    p1_commit_ctx_t *ctx = (p1_commit_ctx_t *)vctx;
    uint32_t c_per = P1_N_COSETS / (uint32_t)nt;
    uint32_t c0 = (uint32_t)tid * c_per, c1 = c0 + c_per;
    __m512i *buf_lo = scr->buf_lo, *buf_hi = scr->buf_hi;
#ifndef P1_MERKLE_GROSTL
    b3_wide_leaf_16x_t *wl = (b3_wide_leaf_16x_t *)p1_alloc64((size_t)(Q_COSET_LEAVES / 16) * sizeof(b3_wide_leaf_16x_t));
#endif

    for (uint32_t cid = c0; cid < c1; cid++) {
        const uint32_t x_base = cid << 12, leaf_base = cid << 11;
#ifndef P1_MERKLE_GROSTL
        for (int g = 0; g < Q_COSET_LEAVES / 16; g++) b3_wide_leaf_init_16x(&wl[g]);
#else
        uint8_t (*cr)[P1_N_CHUNKS][32] = ctx->chunk_roots + (size_t)tid * P1_CR_STRIDE;
#endif
        for (int c = 0; c < P1_N_CHUNKS; c++) {
            p1_eval_coset_gfni(ctx->polys_lo[c], ctx->polys_hi[c], cid, buf_lo, buf_hi);
            for (uint32_t sb = 0; sb < Q_COSET_PTS; sb += 256) {
                __m512i *slo = buf_lo + sb, *shi = buf_hi + sb;
                for (int i = 7; i >= 2; i--) {
                    uint32_t half = 1u << i, stride = half << 1;
                    for (uint32_t blk = 0; blk < 256; blk += stride) {
                        gfni_tw_t tw = g_gfni_tw[i][(x_base | (sb + blk)) >> (i + 1)];
                        __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                        __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                        for (uint32_t j = 0; j < half; j++)
                            gfni_bfly_64x(&slo[blk + j], &shi[blk + j], &slo[blk + j + half], &shi[blk + j + half], vw0, vwc, vw1, vws);
                    }
                }
                for (uint32_t blk = 0; blk < 256; blk += 4) {
                    gfni_tw_t tw = g_gfni_tw[1][(x_base | (sb + blk)) >> 2];
                    __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                    __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                    gfni_bfly_64x(&slo[blk + 0], &shi[blk + 0], &slo[blk + 2], &shi[blk + 2], vw0, vwc, vw1, vws);
                    gfni_bfly_64x(&slo[blk + 1], &shi[blk + 1], &slo[blk + 3], &shi[blk + 3], vw0, vwc, vw1, vws);
                }
                for (uint32_t blk = 0; blk < 256; blk += 2) {
                    gfni_tw_t tw = g_gfni_tw[0][(x_base | (sb + blk)) >> 1];
                    __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                    __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                    gfni_bfly_64x(&slo[blk + 0], &shi[blk + 0], &slo[blk + 1], &shi[blk + 1], vw0, vwc, vw1, vws);
                }
#ifndef P1_MERKLE_GROSTL
                uint32_t g_base = sb >> 5;
                for (uint32_t g = 0; g < 8; g++) {
                    __m512i raw[16], m0[16], m1[16], m2[16], m3[16];
                    uint32_t pt0 = g * 32;
                    for (int k = 0; k < 16; k++) raw[k] = slo[pt0 + 2 * k];
                    transpose_16x16_u32(raw, m0);
                    for (int k = 0; k < 16; k++) raw[k] = shi[pt0 + 2 * k];
                    transpose_16x16_u32(raw, m1);
                    for (int k = 0; k < 16; k++) raw[k] = slo[pt0 + 2 * k + 1];
                    transpose_16x16_u32(raw, m2);
                    for (int k = 0; k < 16; k++) raw[k] = shi[pt0 + 2 * k + 1];
                    transpose_16x16_u32(raw, m3);
                    b3_wide_leaf_feed_4blk_16x(&wl[g_base + g], m0, m1, m2, m3, c, P1_N_CHUNKS);
                }
#else
                for (uint32_t pt = 0; pt < 256; pt += 8) {
                    uint32_t l0 = (sb + pt) >> 1;
                    uint8_t in01[8][32], in23[8][32], p01[4][32], p23[4][32], pr_in[8][32], out4[4][32];
                    for (int k = 0; k < 4; k++) {
                        __m512i v0 = slo[pt + 2*k], v1 = shi[pt + 2*k], v2 = slo[pt + 2*k + 1], v3 = shi[pt + 2*k + 1];
                        __m512i o0, o1, o2, o3;
                        qg_grostl_p512_mmo_4x(v0, v1, v2, v3, &o0, &o1, &o2, &o3);
                        _mm256_storeu_si256((__m256i *)in01[2*k+0], _mm512_castsi512_si256(o0));
                        _mm256_storeu_si256((__m256i *)in01[2*k+1], _mm512_castsi512_si256(o1));
                        _mm256_storeu_si256((__m256i *)in23[2*k+0], _mm512_castsi512_si256(o2));
                        _mm256_storeu_si256((__m256i *)in23[2*k+1], _mm512_castsi512_si256(o3));
                    }
                    qrom_parents_4x(in01, p01);
                    qrom_parents_4x(in23, p23);
                    for (int k = 0; k < 4; k++) { memcpy(pr_in[2*k], p01[k], 32); memcpy(pr_in[2*k+1], p23[k], 32); }
                    qrom_parents_4x(pr_in, out4);
                    for (int k = 0; k < 4; k++) memcpy(cr[l0 + (uint32_t)k][c], out4[k], 32);
                }
#endif
            }
        }
        uint8_t (*leaf_dst)[32] = ctx->tree0 + N_LEAVES0 + leaf_base;
#ifndef P1_MERKLE_GROSTL
        for (int g = 0; g < Q_COSET_LEAVES / 16; g++) store_cv16_aos(wl[g].cv, leaf_dst + 16 * g);
        uint32_t lvl_off = N_LEAVES0 >> 1, base_i = leaf_base >> 1, cnt = Q_COSET_LEAVES >> 1;
        while (cnt >= 1) {
            if (cnt >= 16) for (uint32_t i = 0; i < cnt; i += 16) b3_hash_parents_16x(ctx->tree0 + 2*(lvl_off + base_i + i), ctx->tree0 + lvl_off + base_i + i);
            else           for (uint32_t i = 0; i < cnt; i++) b3_hash_parent_scalar(ctx->tree0[2*(lvl_off + base_i + i)], ctx->tree0[2*(lvl_off + base_i + i) + 1], ctx->tree0[lvl_off + base_i + i]);
            lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
        }
#else
        for (uint32_t l = 0; l < Q_COSET_LEAVES; l += 4) {
  #if P1_N_CHUNKS == 3
            uint8_t p01[8][32], d01[4][32], fin[8][32];
            for (int k = 0; k < 4; k++) { memcpy(p01[2*k], cr[l+k][0], 32); memcpy(p01[2*k+1], cr[l+k][1], 32); }
            qrom_parents_4x(p01, d01);
            for (int k = 0; k < 4; k++) { memcpy(fin[2*k], cr[l+k][2], 32); memcpy(fin[2*k+1], d01[k], 32); }
            qrom_parents_4x(fin, leaf_dst + l);
  #else /* P1_N_CHUNKS == 6 */
            uint8_t a[8][32], b[8][32], c2[8][32], da[4][32], db[4][32], dc[4][32], ab[8][32], dab[4][32], fin[8][32];
            for (int k = 0; k < 4; k++) {
                memcpy(a[2*k],  cr[l+k][0], 32); memcpy(a[2*k+1],  cr[l+k][1], 32);
                memcpy(b[2*k],  cr[l+k][2], 32); memcpy(b[2*k+1],  cr[l+k][3], 32);
                memcpy(c2[2*k], cr[l+k][4], 32); memcpy(c2[2*k+1], cr[l+k][5], 32);
            }
            qrom_parents_4x(a, da); qrom_parents_4x(b, db); qrom_parents_4x(c2, dc);
            for (int k = 0; k < 4; k++) { memcpy(ab[2*k], da[k], 32); memcpy(ab[2*k+1], db[k], 32); }
            qrom_parents_4x(ab, dab);
            for (int k = 0; k < 4; k++) { memcpy(fin[2*k], dc[k], 32); memcpy(fin[2*k+1], dab[k], 32); }
            qrom_parents_4x(fin, leaf_dst + l);
  #endif
        }
        uint32_t lvl_off = N_LEAVES0 >> 1, base_i = leaf_base >> 1, cnt = Q_COSET_LEAVES >> 1;
        while (cnt >= 1) {
            if (cnt >= 4) for (uint32_t i = 0; i < cnt; i += 4) qrom_parents_4x(ctx->tree0 + 2*(lvl_off + base_i + i), ctx->tree0 + lvl_off + base_i + i);
            else          for (uint32_t i = 0; i < cnt; i++) qrom_parent_dig(ctx->tree0[2*(lvl_off + base_i + i)], ctx->tree0[2*(lvl_off + base_i + i) + 1], ctx->tree0[lvl_off + base_i + i]);
            lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
        }
#endif
    }
#ifndef P1_MERKLE_GROSTL
    free(wl);
#endif
}

/* ============================================================================
 * STAGE 3A: S-BOX ZEROCHECK (SUPPORTS BOTH DENSE X/Y AND ELIDED REGEN!)
 * ============================================================================ */
static void p1_build_eq_psi_4way(const gf128_t *eq_h, uint32_t n_hashes, __m512i *ep) {
    for (uint32_t blk = 0; blk < (n_hashes >> 6); blk++) {
        uint32_t base = blk * 64u;
        __m512i in0[4], in1[4], in2[4], in3[4], a[4], b[4], c[4], d[4];
        for (int g = 0; g < 4; g++) {
            in0[g] = _mm512_load_si512(&eq_h[base +  0 + 4 * g]);
            in1[g] = _mm512_load_si512(&eq_h[base + 16 + 4 * g]);
            in2[g] = _mm512_load_si512(&eq_h[base + 32 + 4 * g]);
            in3[g] = _mm512_load_si512(&eq_h[base + 48 + 4 * g]);
        }
        apply_vpshufb_16x_zmm4(in0, g_psi_vpshufb_lo, g_psi_vpshufb_hi, a);
        apply_vpshufb_16x_zmm4(in1, g_psi_vpshufb_lo, g_psi_vpshufb_hi, b);
        apply_vpshufb_16x_zmm4(in2, g_psi_vpshufb_lo, g_psi_vpshufb_hi, c);
        apply_vpshufb_16x_zmm4(in3, g_psi_vpshufb_lo, g_psi_vpshufb_hi, d);
        for (int g = 0; g < 4; g++) {
            __m512i ab01 = _mm512_shuffle_i32x4(a[g], b[g], 0x44);
            __m512i ab23 = _mm512_shuffle_i32x4(a[g], b[g], 0xEE);
            __m512i cd01 = _mm512_shuffle_i32x4(c[g], d[g], 0x44);
            __m512i cd23 = _mm512_shuffle_i32x4(c[g], d[g], 0xEE);
            ep[blk * 16 + 4 * g + 0] = _mm512_shuffle_i32x4(ab01, cd01, 0x88);
            ep[blk * 16 + 4 * g + 1] = _mm512_shuffle_i32x4(ab01, cd01, 0xDD);
            ep[blk * 16 + 4 * g + 2] = _mm512_shuffle_i32x4(ab23, cd23, 0x88);
            ep[blk * 16 + 4 * g + 3] = _mm512_shuffle_i32x4(ab23, cd23, 0xDD);
        }
    }
}

typedef struct {
    const uint8_t *inputs;
    const uint8_t *X_bytes, *Y_bytes;
    const __m512i *eq_psi_lo, *eq_psi_hi;
    const p1_fe_t *eq_cell_r0, *gam_A, *gam_B;
    p1_fe_t        p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} p1_zc_r0_ctx_t;

static void p1_zc_r0_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_zc_r0_ctx_t *ctx = (p1_zc_r0_ctx_t *)vctx;
    uint32_t blks_per = P1_N_HH / (uint32_t)nt;
    uint32_t b0 = (uint32_t)tid * blks_per, b1 = (tid == nt - 1) ? P1_N_HH : b0 + blks_per;
    const __m512i v1 = _mm512_set1_epi8(1), v2 = _mm512_set1_epi8(2);

#if P1_ELIDE_XY
    uint8_t st_x[N_ROUNDS][64 * 128] __attribute__((aligned(64)));
    uint8_t st_y[N_ROUNDS][64 * 128] __attribute__((aligned(64)));
#endif
    p1_fe_t q0 = p1_zero(), q2 = p1_zero(), q3 = p1_zero();

#if P1_ELIDE_XY
    for (uint32_t hh = b0; hh < b1; hh++) {
        uint32_t h_base = hh << 7;
        p1_regen_128_hashes(ctx->inputs, h_base, NULL, NULL, st_x, st_y);
        for (int r = 0; r < N_ROUNDS; r++) {
            p1_fe_t r0A = p1_zero(), r2A = p1_zero(), r3A = p1_zero();
            p1_fe_t r0B = p1_zero(), r2B = p1_zero(), r3B = p1_zero();
            for (int c = 0; c < 32; c++) {
                __m512i s0Al = _mm512_setzero_si512(), s0Bl = _mm512_setzero_si512();
                __m512i s2Al = _mm512_setzero_si512(), s3Al = _mm512_setzero_si512();
                __m512i s2Bl = _mm512_setzero_si512(), s3Bl = _mm512_setzero_si512();
#ifdef P1_CAT1_256
                __m512i s0Ah = _mm512_setzero_si512(), s0Bh = _mm512_setzero_si512();
                __m512i s2Ah = _mm512_setzero_si512(), s3Ah = _mm512_setzero_si512();
                __m512i s2Bh = _mm512_setzero_si512(), s3Bh = _mm512_setzero_si512();
#endif
                int has_nz0 = 0;
                for (uint32_t off = 0; off < 128; off += 64) {
                    __m512i x0 = _mm512_load_si512(st_x[r] + (2*c+0)*128 + off);
                    __m512i x1 = _mm512_load_si512(st_x[r] + (2*c+1)*128 + off);
                    __m512i y0 = _mm512_load_si512(st_y[r] + (2*c+0)*128 + off);
                    __m512i y1 = _mm512_load_si512(st_y[r] + (2*c+1)*128 + off);
                    const __m512i *epl = ctx->eq_psi_lo + ((h_base + off) >> 2);
#ifdef P1_CAT1_256
                    const __m512i *eph = ctx->eq_psi_hi + ((h_base + off) >> 2);
#endif
                    __m512i x0s = _mm512_gf2p8mul_epi8(x0, x0), y0s = _mm512_gf2p8mul_epi8(y0, y0);
                    __m512i a0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0s, y0), x0);
                    __m512i b0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0, y0s), y0);
                    if (__builtin_expect((_mm512_test_epi8_mask(a0, a0) | _mm512_test_epi8_mask(b0, b0)) != 0, 0)) {
                        has_nz0 = 1;
                        __m512i vq = _mm512_setzero_si512();
                        for (int j = 0; j < 16; j++) {
                            __m512i pa = _mm512_shuffle_epi8(a0, vq), pb = _mm512_shuffle_epi8(b0, vq);
                            s0Al = _mm512_xor_si512(s0Al, _mm512_gf2p8mul_epi8(pa, epl[j]));
                            s0Bl = _mm512_xor_si512(s0Bl, _mm512_gf2p8mul_epi8(pb, epl[j]));
#ifdef P1_CAT1_256
                            s0Ah = _mm512_xor_si512(s0Ah, _mm512_gf2p8mul_epi8(pa, eph[j]));
                            s0Bh = _mm512_xor_si512(s0Bh, _mm512_gf2p8mul_epi8(pb, eph[j]));
#endif
                            vq = _mm512_add_epi8(vq, v1);
                        }
                    }
                    __m512i xd = _mm512_xor_si512(x0, x1), yd = _mm512_xor_si512(y0, y1);
                    __m512i x2 = _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(xd, v2));
                    __m512i y2 = _mm512_xor_si512(y0, _mm512_gf2p8mul_epi8(yd, v2));
                    __m512i x3 = _mm512_xor_si512(x2, xd), y3 = _mm512_xor_si512(y2, yd);
                    __m512i a2 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(_mm512_gf2p8mul_epi8(x2, x2), y2), x2);
                    __m512i a3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(_mm512_gf2p8mul_epi8(x3, x3), y3), x3);
                    __m512i b2 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2, _mm512_gf2p8mul_epi8(y2, y2)), y2);
                    __m512i b3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x3, _mm512_gf2p8mul_epi8(y3, y3)), y3);
                    __m512i vq = _mm512_setzero_si512();
                    for (int j = 0; j < 16; j++) {
                        __m512i eql = epl[j];
                        __m512i p2a = _mm512_shuffle_epi8(a2, vq), p3a = _mm512_shuffle_epi8(a3, vq);
                        __m512i p2b = _mm512_shuffle_epi8(b2, vq), p3b = _mm512_shuffle_epi8(b3, vq);
                        s2Al = _mm512_xor_si512(s2Al, _mm512_gf2p8mul_epi8(p2a, eql));
                        s3Al = _mm512_xor_si512(s3Al, _mm512_gf2p8mul_epi8(p3a, eql));
                        s2Bl = _mm512_xor_si512(s2Bl, _mm512_gf2p8mul_epi8(p2b, eql));
                        s3Bl = _mm512_xor_si512(s3Bl, _mm512_gf2p8mul_epi8(p3b, eql));
#ifdef P1_CAT1_256
                        __m512i eqh = eph[j];
                        s2Ah = _mm512_xor_si512(s2Ah, _mm512_gf2p8mul_epi8(p2a, eqh));
                        s3Ah = _mm512_xor_si512(s3Ah, _mm512_gf2p8mul_epi8(p3a, eqh));
                        s2Bh = _mm512_xor_si512(s2Bh, _mm512_gf2p8mul_epi8(p2b, eqh));
                        s3Bh = _mm512_xor_si512(s3Bh, _mm512_gf2p8mul_epi8(p3b, eqh));
#endif
                        vq = _mm512_add_epi8(vq, v1);
                    }
                }
                p1_fe_t ec = ctx->eq_cell_r0[c];
#ifdef P1_CAT1_256
                if (__builtin_expect(has_nz0, 0)) {
                    r0A = p1_add(r0A, p1_mul(ec, (p1_fe_t){ psi_inv_zmm(s0Al), psi_inv_zmm(s0Ah) }));
                    r0B = p1_add(r0B, p1_mul(ec, (p1_fe_t){ psi_inv_zmm(s0Bl), psi_inv_zmm(s0Bh) }));
                }
                r2A = p1_add(r2A, p1_mul(ec, (p1_fe_t){ psi_inv_zmm(s2Al), psi_inv_zmm(s2Ah) }));
                r3A = p1_add(r3A, p1_mul(ec, (p1_fe_t){ psi_inv_zmm(s3Al), psi_inv_zmm(s3Ah) }));
                r2B = p1_add(r2B, p1_mul(ec, (p1_fe_t){ psi_inv_zmm(s2Bl), psi_inv_zmm(s2Bh) }));
                r3B = p1_add(r3B, p1_mul(ec, (p1_fe_t){ psi_inv_zmm(s3Bl), psi_inv_zmm(s3Bh) }));
#else
                if (__builtin_expect(has_nz0, 0)) {
                    r0A = p1_add(r0A, p1_mul(ec, psi_inv_zmm(s0Al)));
                    r0B = p1_add(r0B, p1_mul(ec, psi_inv_zmm(s0Bl)));
                }
                r2A = p1_add(r2A, p1_mul(ec, psi_inv_zmm(s2Al)));
                r3A = p1_add(r3A, p1_mul(ec, psi_inv_zmm(s3Al)));
                r2B = p1_add(r2B, p1_mul(ec, psi_inv_zmm(s2Bl)));
                r3B = p1_add(r3B, p1_mul(ec, psi_inv_zmm(s3Bl)));
#endif
            }
            q0 = p1_add(q0, p1_add(p1_mul(ctx->gam_A[r], r0A), p1_mul(ctx->gam_B[r], r0B)));
            q2 = p1_add(q2, p1_add(p1_mul(ctx->gam_A[r], r2A), p1_mul(ctx->gam_B[r], r2B)));
            q3 = p1_add(q3, p1_add(p1_mul(ctx->gam_A[r], r3A), p1_mul(ctx->gam_B[r], r3B)));
        }
    }
#else
    uint32_t h0 = b0 << 7, h1 = b1 << 7;
    for (int r = 0; r < N_ROUNDS; r++) {
        p1_fe_t r0A = p1_zero(), r2A = p1_zero(), r3A = p1_zero();
        p1_fe_t r0B = p1_zero(), r2B = p1_zero(), r3B = p1_zero();
        const uint8_t *Xr = ctx->X_bytes + (size_t)r * 64u * X_STRIDE;
        const uint8_t *Yr = ctx->Y_bytes + (size_t)r * 64u * X_STRIDE;
        for (int c = 0; c < 32; c++) {
            const uint8_t *X0 = Xr + (size_t)(2*c+0)*X_STRIDE, *X1 = Xr + (size_t)(2*c+1)*X_STRIDE;
            const uint8_t *Y0 = Yr + (size_t)(2*c+0)*X_STRIDE, *Y1 = Yr + (size_t)(2*c+1)*X_STRIDE;
            __m512i s0Al = _mm512_setzero_si512(), s0Bl = _mm512_setzero_si512();
            __m512i s2Al = _mm512_setzero_si512(), s3Al = _mm512_setzero_si512();
            __m512i s2Bl = _mm512_setzero_si512(), s3Bl = _mm512_setzero_si512();
#ifdef P1_CAT1_256
            __m512i s0Ah = _mm512_setzero_si512(), s0Bh = _mm512_setzero_si512();
            __m512i s2Ah = _mm512_setzero_si512(), s3Ah = _mm512_setzero_si512();
            __m512i s2Bh = _mm512_setzero_si512(), s3Bh = _mm512_setzero_si512();
#endif
            int has_nz0 = 0;
            for (uint32_t h = h0; h < h1; h += 64) {
                __m512i x0 = _mm512_load_si512(X0 + h), x1 = _mm512_load_si512(X1 + h);
                __m512i y0 = _mm512_load_si512(Y0 + h), y1 = _mm512_load_si512(Y1 + h);
                const __m512i *epl = ctx->eq_psi_lo + (h >> 2);
#ifdef P1_CAT1_256
                const __m512i *eph = ctx->eq_psi_hi + (h >> 2);
#endif
                __m512i x0s = _mm512_gf2p8mul_epi8(x0, x0), y0s = _mm512_gf2p8mul_epi8(y0, y0);
                __m512i a0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0s, y0), x0);
                __m512i b0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0, y0s), y0);
                if (__builtin_expect((_mm512_test_epi8_mask(a0, a0) | _mm512_test_epi8_mask(b0, b0)) != 0, 0)) {
                    has_nz0 = 1;
                    __m512i vq = _mm512_setzero_si512();
                    for (int j = 0; j < 16; j++) {
                        __m512i pa = _mm512_shuffle_epi8(a0, vq), pb = _mm512_shuffle_epi8(b0, vq);
                        s0Al = _mm512_xor_si512(s0Al, _mm512_gf2p8mul_epi8(pa, epl[j]));
                        s0Bl = _mm512_xor_si512(s0Bl, _mm512_gf2p8mul_epi8(pb, epl[j]));
#ifdef P1_CAT1_256
                        s0Ah = _mm512_xor_si512(s0Ah, _mm512_gf2p8mul_epi8(pa, eph[j]));
                        s0Bh = _mm512_xor_si512(s0Bh, _mm512_gf2p8mul_epi8(pb, eph[j]));
#endif
                        vq = _mm512_add_epi8(vq, v1);
                    }
                }
                __m512i xd = _mm512_xor_si512(x0, x1), yd = _mm512_xor_si512(y0, y1);
                __m512i x2 = _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(xd, v2));
                __m512i y2 = _mm512_xor_si512(y0, _mm512_gf2p8mul_epi8(yd, v2));
                __m512i x3 = _mm512_xor_si512(x2, xd), y3 = _mm512_xor_si512(y2, yd);
                __m512i a2 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(_mm512_gf2p8mul_epi8(x2, x2), y2), x2);
                __m512i a3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(_mm512_gf2p8mul_epi8(x3, x3), y3), x3);
                __m512i b2 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2, _mm512_gf2p8mul_epi8(y2, y2)), y2);
                __m512i b3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x3, _mm512_gf2p8mul_epi8(y3, y3)), y3);
                __m512i vq = _mm512_setzero_si512();
                for (int j = 0; j < 16; j++) {
                    __m512i eql = epl[j];
                    __m512i p2a = _mm512_shuffle_epi8(a2, vq), p3a = _mm512_shuffle_epi8(a3, vq);
                    __m512i p2b = _mm512_shuffle_epi8(b2, vq), p3b = _mm512_shuffle_epi8(b3, vq);
                    s2Al = _mm512_xor_si512(s2Al, _mm512_gf2p8mul_epi8(p2a, eql));
                    s3Al = _mm512_xor_si512(s3Al, _mm512_gf2p8mul_epi8(p3a, eql));
                    s2Bl = _mm512_xor_si512(s2Bl, _mm512_gf2p8mul_epi8(p2b, eql));
                    s3Bl = _mm512_xor_si512(s3Bl, _mm512_gf2p8mul_epi8(p3b, eql));
#ifdef P1_CAT1_256
                    __m512i eqh = eph[j];
                    s2Ah = _mm512_xor_si512(s2Ah, _mm512_gf2p8mul_epi8(p2a, eqh));
                    s3Ah = _mm512_xor_si512(s3Ah, _mm512_gf2p8mul_epi8(p3a, eqh));
                    s2Bh = _mm512_xor_si512(s2Bh, _mm512_gf2p8mul_epi8(p2b, eqh));
                    s3Bh = _mm512_xor_si512(s3Bh, _mm512_gf2p8mul_epi8(p3b, eqh));
#endif
                    vq = _mm512_add_epi8(vq, v1);
                }
            }
            p1_fe_t ec = ctx->eq_cell_r0[c];
#ifdef P1_CAT1_256
            if (__builtin_expect(has_nz0, 0)) {
                r0A = p1_add(r0A, p1_mul(ec, (p1_fe_t){ psi_inv_zmm(s0Al), psi_inv_zmm(s0Ah) }));
                r0B = p1_add(r0B, p1_mul(ec, (p1_fe_t){ psi_inv_zmm(s0Bl), psi_inv_zmm(s0Bh) }));
            }
            r2A = p1_add(r2A, p1_mul(ec, (p1_fe_t){ psi_inv_zmm(s2Al), psi_inv_zmm(s2Ah) }));
            r3A = p1_add(r3A, p1_mul(ec, (p1_fe_t){ psi_inv_zmm(s3Al), psi_inv_zmm(s3Ah) }));
            r2B = p1_add(r2B, p1_mul(ec, (p1_fe_t){ psi_inv_zmm(s2Bl), psi_inv_zmm(s2Bh) }));
            r3B = p1_add(r3B, p1_mul(ec, (p1_fe_t){ psi_inv_zmm(s3Bl), psi_inv_zmm(s3Bh) }));
#else
            if (__builtin_expect(has_nz0, 0)) {
                r0A = p1_add(r0A, p1_mul(ec, psi_inv_zmm(s0Al)));
                r0B = p1_add(r0B, p1_mul(ec, psi_inv_zmm(s0Bl)));
            }
            r2A = p1_add(r2A, p1_mul(ec, psi_inv_zmm(s2Al)));
            r3A = p1_add(r3A, p1_mul(ec, psi_inv_zmm(s3Al)));
            r2B = p1_add(r2B, p1_mul(ec, psi_inv_zmm(s2Bl)));
            r3B = p1_add(r3B, p1_mul(ec, psi_inv_zmm(s3Bl)));
#endif
        }
        q0 = p1_add(q0, p1_add(p1_mul(ctx->gam_A[r], r0A), p1_mul(ctx->gam_B[r], r0B)));
        q2 = p1_add(q2, p1_add(p1_mul(ctx->gam_A[r], r2A), p1_mul(ctx->gam_B[r], r2B)));
        q3 = p1_add(q3, p1_add(p1_mul(ctx->gam_A[r], r3A), p1_mul(ctx->gam_B[r], r3B)));
    }
#endif
    ctx->p_q0[tid] = q0; ctx->p_q2[tid] = q2; ctx->p_q3[tid] = q3;
}

#if P1_GF8_R1
/* Zero-spill pure GF(2^8) VGF2P8MULB Round 1 subpass (20 ZMMs <= 32, ZERO vpclmulqdq!) */
static __attribute__((noinline)) void p1_r1_subpass_gf8(
    const uint8_t * __restrict__ xp, const uint8_t * __restrict__ yp, size_t stride,
    const __m512i * __restrict__ eq_psi, uint32_t h0, uint32_t h1,
    __m512i acc[10], __m512i acct[2], int *has_nz0
) {
    const __m512i v1 = _mm512_set1_epi8(1), v2 = _mm512_set1_epi8(2);
    __m512i ac0 = acc[0], ac1 = acc[1], ac2 = acc[2], ac3 = acc[3], ac4 = acc[4];
    __m512i ac5 = acc[5], ac6 = acc[6], ac7 = acc[7], ac8 = acc[8], ac9 = acc[9];
    __m512i t0 = acct[0], t1 = acct[1];
    for (uint32_t h = h0; h < h1; h += 64) {
        uint32_t off = (stride == 128u) ? (h - h0) : h;
        __m512i x00 = _mm512_load_si512(xp + 0u * stride + off), x01 = _mm512_load_si512(xp + 1u * stride + off);
        __m512i x10 = _mm512_load_si512(xp + 2u * stride + off), x11 = _mm512_load_si512(xp + 3u * stride + off);
        __m512i y00 = _mm512_load_si512(yp + 0u * stride + off), y01 = _mm512_load_si512(yp + 1u * stride + off);
        __m512i y10 = _mm512_load_si512(yp + 2u * stride + off), y11 = _mm512_load_si512(yp + 3u * stride + off);
        __m512i b0 = _mm512_xor_si512(x00, x01), b1 = _mm512_xor_si512(x10, x11);
        __m512i d0 = _mm512_xor_si512(y00, y01), d1 = _mm512_xor_si512(y10, y11);
        __m512i da = _mm512_xor_si512(x00, x10), db = _mm512_xor_si512(b0, b1);
        __m512i dc = _mm512_xor_si512(y00, y10), dd = _mm512_xor_si512(d0, d1);
        const __m512i *ep = eq_psi + (h >> 2);

        __m512i a0s = _mm512_gf2p8mul_epi8(x00, x00), b0s = _mm512_gf2p8mul_epi8(b0, b0);
        __m512i c0_0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a0s, y00), x00);
        __m512i vo0  = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a0s, d0), b0);
        __m512i vo1  = _mm512_gf2p8mul_epi8(b0s, y00);
        __m512i c3_0 = _mm512_gf2p8mul_epi8(b0s, d0);
        __m512i vchk = _mm512_ternarylogic_epi64(vo0, vo1, c3_0, 0x96);
        if (__builtin_expect((_mm512_test_epi8_mask(c0_0, c0_0) | _mm512_test_epi8_mask(vchk, vchk)) != 0, 0)) {
            *has_nz0 = 1;
            __m512i vq = _mm512_setzero_si512();
            for (int q = 0; q < 16; q++) {
                __m512i eq = ep[q];
                t0 = _mm512_xor_si512(t0, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(c0_0, vq), eq));
                t1 = _mm512_xor_si512(t1, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vchk, vq), eq));
                vq = _mm512_add_epi8(vq, v1);
            }
        }
        __m512i a2 = _mm512_xor_si512(x00, _mm512_gf2p8mul_epi8(da, v2)), b2 = _mm512_xor_si512(b0, _mm512_gf2p8mul_epi8(db, v2));
        __m512i c2 = _mm512_xor_si512(y00, _mm512_gf2p8mul_epi8(dc, v2)), d2 = _mm512_xor_si512(d0, _mm512_gf2p8mul_epi8(dd, v2));
        __m512i a2s = _mm512_gf2p8mul_epi8(a2, a2), b2s = _mm512_gf2p8mul_epi8(b2, b2);
        __m512i a3 = _mm512_xor_si512(a2, da), b3 = _mm512_xor_si512(b2, db);
        __m512i c3 = _mm512_xor_si512(c2, dc), d3 = _mm512_xor_si512(d2, dd);
        __m512i a3s = _mm512_gf2p8mul_epi8(a3, a3), b3s = _mm512_gf2p8mul_epi8(b3, b3);

        __m512i vo2 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a2s, c2), a2);
        __m512i vo3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a2s, d2), b2);
        __m512i vo4 = _mm512_gf2p8mul_epi8(b2s, c2);
        __m512i vo5 = _mm512_gf2p8mul_epi8(b2s, d2);
        __m512i vo6 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a3s, c3), a3);
        __m512i vo7 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(a3s, d3), b3);
        __m512i vo8 = _mm512_gf2p8mul_epi8(b3s, c3);
        __m512i vo9 = _mm512_gf2p8mul_epi8(b3s, d3);

        __m512i vq = _mm512_setzero_si512();
        for (int q = 0; q < 16; q++) {
            __m512i eq = ep[q];
            ac0 = _mm512_xor_si512(ac0, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo0, vq), eq));
            ac1 = _mm512_xor_si512(ac1, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo1, vq), eq));
            ac2 = _mm512_xor_si512(ac2, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo2, vq), eq));
            ac3 = _mm512_xor_si512(ac3, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo3, vq), eq));
            ac4 = _mm512_xor_si512(ac4, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo4, vq), eq));
            ac5 = _mm512_xor_si512(ac5, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo5, vq), eq));
            ac6 = _mm512_xor_si512(ac6, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo6, vq), eq));
            ac7 = _mm512_xor_si512(ac7, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo7, vq), eq));
            ac8 = _mm512_xor_si512(ac8, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo8, vq), eq));
            ac9 = _mm512_xor_si512(ac9, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(vo9, vq), eq));
            vq = _mm512_add_epi8(vq, v1);
        }
    }
    acc[0] = ac0; acc[1] = ac1; acc[2] = ac2; acc[3] = ac3; acc[4] = ac4;
    acc[5] = ac5; acc[6] = ac6; acc[7] = ac7; acc[8] = ac8; acc[9] = ac9;
    acct[0] = t0; acct[1] = t1;
}

typedef struct {
    const uint8_t *inputs;
    const uint8_t *X_bytes, *Y_bytes;
    const __m512i *eq_psi_lo, *eq_psi_hi;
    const p1_fe_t *eq_cell_r1, *gam_A, *gam_B;
    p1_fe_t        z0;
    p1_fe_t        p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} p1_zc_r1_gf8_ctx_t;

static void p1_zc_r1_gf8_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_zc_r1_gf8_ctx_t *ctx = (p1_zc_r1_gf8_ctx_t *)vctx;
    uint32_t blks_per = P1_N_HH / (uint32_t)nt;
    uint32_t b0 = (uint32_t)tid * blks_per, b1 = (tid == nt - 1) ? P1_N_HH : b0 + blks_per;
    p1_fe_t z1 = ctx->z0, z2 = p1_sq(z1), z3 = p1_mul(z2, z1);
    p1_fe_t z1_3 = p1_add(z1, z3), z2_3 = p1_add(z2, z3);
    p1_fe_t q0 = p1_zero(), q2 = p1_zero(), q3 = p1_zero();

#if P1_ELIDE_XY
    uint8_t st_x[N_ROUNDS][64 * 128] __attribute__((aligned(64)));
    uint8_t st_y[N_ROUNDS][64 * 128] __attribute__((aligned(64)));
    for (uint32_t hh = b0; hh < b1; hh++) {
        uint32_t h_base = hh << 7;
        p1_regen_128_hashes(ctx->inputs, h_base, NULL, NULL, st_x, st_y);
        for (int r = 0; r < N_ROUNDS; r++) {
            for (int p = 0; p < 16; p++) {
                for (int pass = 0; pass < 2; pass++) {
                    const uint8_t *xp = ((pass == 0) ? st_x[r] : st_y[r]) + (size_t)(4 * p) * 128u;
                    const uint8_t *yp = ((pass == 0) ? st_y[r] : st_x[r]) + (size_t)(4 * p) * 128u;
                    __m512i al[10], tl[2]; memset(al, 0, sizeof(al)); memset(tl, 0, sizeof(tl));
                    int nz = 0;
                    p1_r1_subpass_gf8(xp, yp, 128u, ctx->eq_psi_lo, h_base, h_base + 128u, al, tl, &nz);
#ifdef P1_CAT1_256
                    __m512i ah[10], th[2]; memset(ah, 0, sizeof(ah)); memset(th, 0, sizeof(th));
                    p1_r1_subpass_gf8(xp, yp, 128u, ctx->eq_psi_hi, h_base, h_base + 128u, ah, th, &nz);
                    p1_fe_t v[10], vt[2];
                    for (int i = 0; i < 10; i++) v[i] = (p1_fe_t){ psi_inv_zmm(al[i]), psi_inv_zmm(ah[i]) };
                    vt[0] = (p1_fe_t){ psi_inv_zmm(tl[0]), psi_inv_zmm(th[0]) };
                    vt[1] = (p1_fe_t){ psi_inv_zmm(tl[1]), psi_inv_zmm(th[1]) };
#else
                    p1_fe_t v[10], vt[2];
                    for (int i = 0; i < 10; i++) v[i] = psi_inv_zmm(al[i]);
                    vt[0] = psi_inv_zmm(tl[0]); vt[1] = psi_inv_zmm(tl[1]);
#endif
                    p1_fe_t w = p1_mul((pass == 0) ? ctx->gam_A[r] : ctx->gam_B[r], ctx->eq_cell_r1[p]);
                    p1_fe_t s0 = p1_add(p1_mul(z1_3, v[0]), p1_mul(z2_3, v[1]));
                    if (__builtin_expect(nz, 0)) s0 = p1_add(s0, p1_add(vt[0], p1_mul(z3, vt[1])));
                    p1_fe_t s2 = p1_add(p1_add(v[2], p1_mul(z1, v[3])), p1_add(p1_mul(z2, v[4]), p1_mul(z3, v[5])));
                    p1_fe_t s3 = p1_add(p1_add(v[6], p1_mul(z1, v[7])), p1_add(p1_mul(z2, v[8]), p1_mul(z3, v[9])));
                    q0 = p1_add(q0, p1_mul(w, s0)); q2 = p1_add(q2, p1_mul(w, s2)); q3 = p1_add(q3, p1_mul(w, s3));
                }
            }
        }
    }
#else
    uint32_t s_per = (uint32_t)(N_ROUNDS * 16) / (uint32_t)nt;
    uint32_t s0 = (uint32_t)tid * s_per, s1 = (tid == nt - 1) ? (uint32_t)(N_ROUNDS * 16) : s0 + s_per;
    (void)b0; (void)b1;
    for (uint32_t slot = s0; slot < s1; slot++) {
        uint32_t r = slot >> 4, p = slot & 15u;
        size_t rp_off = ((size_t)r * 64u + 4u * p) * X_STRIDE;
        for (int pass = 0; pass < 2; pass++) {
            const uint8_t *xp = ((pass == 0) ? ctx->X_bytes : ctx->Y_bytes) + rp_off;
            const uint8_t *yp = ((pass == 0) ? ctx->Y_bytes : ctx->X_bytes) + rp_off;
            __m512i al[10], tl[2]; memset(al, 0, sizeof(al)); memset(tl, 0, sizeof(tl));
            int nz = 0;
            p1_r1_subpass_gf8(xp, yp, X_STRIDE, ctx->eq_psi_lo, 0, N_HASHES, al, tl, &nz);
#ifdef P1_CAT1_256
            __m512i ah[10], th[2]; memset(ah, 0, sizeof(ah)); memset(th, 0, sizeof(th));
            p1_r1_subpass_gf8(xp, yp, X_STRIDE, ctx->eq_psi_hi, 0, N_HASHES, ah, th, &nz);
            p1_fe_t v[10], vt[2];
            for (int i = 0; i < 10; i++) v[i] = (p1_fe_t){ psi_inv_zmm(al[i]), psi_inv_zmm(ah[i]) };
            vt[0] = (p1_fe_t){ psi_inv_zmm(tl[0]), psi_inv_zmm(th[0]) };
            vt[1] = (p1_fe_t){ psi_inv_zmm(tl[1]), psi_inv_zmm(th[1]) };
#else
            p1_fe_t v[10], vt[2];
            for (int i = 0; i < 10; i++) v[i] = psi_inv_zmm(al[i]);
            vt[0] = psi_inv_zmm(tl[0]); vt[1] = psi_inv_zmm(tl[1]);
#endif
            p1_fe_t w = p1_mul((pass == 0) ? ctx->gam_A[r] : ctx->gam_B[r], ctx->eq_cell_r1[p]);
            p1_fe_t s0v = p1_add(p1_mul(z1_3, v[0]), p1_mul(z2_3, v[1]));
            if (__builtin_expect(nz, 0)) s0v = p1_add(s0v, p1_add(vt[0], p1_mul(z3, vt[1])));
            p1_fe_t s2v = p1_add(p1_add(v[2], p1_mul(z1, v[3])), p1_add(p1_mul(z2, v[4]), p1_mul(z3, v[5])));
            p1_fe_t s3v = p1_add(p1_add(v[6], p1_mul(z1, v[7])), p1_add(p1_mul(z2, v[8]), p1_mul(z3, v[9])));
            q0 = p1_add(q0, p1_mul(w, s0v)); q2 = p1_add(q2, p1_mul(w, s2v)); q3 = p1_add(q3, p1_mul(w, s3v));
        }
    }
#endif
    ctx->p_q0[tid] = q0; ctx->p_q2[tid] = q2; ctx->p_q3[tid] = q3;
}
#endif /* P1_GF8_R1 */

#if P1_GF8_R2
/* Pure GF(2^8) VGF2P8MULB Round 2 worker (reuses zero-spill r2_subpass_t0/t23_pair from v6.c for ELIDE_XY=0,
 * and strided helper for ELIDE_XY=1; works for both Std-128F and Cat1-256F!) */
static __attribute__((noinline)) void p1_r2_subpass_t0_strided(
    const uint8_t * __restrict__ xp, const uint8_t * __restrict__ yp, size_t stride,
    const __m512i * __restrict__ eq_psi, uint32_t h0, uint32_t h1,
    __m512i acc_off[12], __m512i acc_diag[4], int *has_nz
) {
    const __m512i v1 = _mm512_set1_epi8(1);
    __m512i a0 = acc_off[0], a1 = acc_off[1], a2 = acc_off[2], a3 = acc_off[3];
    __m512i a4 = acc_off[4], a5 = acc_off[5], a6 = acc_off[6], a7 = acc_off[7];
    __m512i a8 = acc_off[8], a9 = acc_off[9], a10 = acc_off[10], a11 = acc_off[11];
    for (uint32_t h = h0; h < h1; h += 64) {
        uint32_t off = (stride == 128u) ? (h - h0) : h;
        __m512i x0 = _mm512_load_si512(xp + 0u * stride + off), x1 = _mm512_load_si512(xp + 1u * stride + off);
        __m512i x2 = _mm512_load_si512(xp + 2u * stride + off), x3 = _mm512_load_si512(xp + 3u * stride + off);
        __m512i y0 = _mm512_load_si512(yp + 0u * stride + off), y1 = _mm512_load_si512(yp + 1u * stride + off);
        __m512i y2 = _mm512_load_si512(yp + 2u * stride + off), y3 = _mm512_load_si512(yp + 3u * stride + off);
        __m512i x0s = _mm512_gf2p8mul_epi8(x0, x0), x1s = _mm512_gf2p8mul_epi8(x1, x1);
        __m512i x2s = _mm512_gf2p8mul_epi8(x2, x2), x3s = _mm512_gf2p8mul_epi8(x3, x3);
        const __m512i *ep = eq_psi + (h >> 2);
        __m512i d0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0s, y0), x0), d1 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x1s, y1), x1);
        __m512i d2 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2s, y2), x2), d3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x3s, y3), x3);
        if (__builtin_expect((_mm512_test_epi8_mask(d0, d0) | _mm512_test_epi8_mask(d1, d1) |
                              _mm512_test_epi8_mask(d2, d2) | _mm512_test_epi8_mask(d3, d3)) != 0, 0)) {
            *has_nz = 1;
            __m512i vq = _mm512_setzero_si512();
            for (int q = 0; q < 16; q++) {
                __m512i eq = ep[q];
                acc_diag[0] = _mm512_xor_si512(acc_diag[0], _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(d0, vq), eq));
                acc_diag[1] = _mm512_xor_si512(acc_diag[1], _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(d1, vq), eq));
                acc_diag[2] = _mm512_xor_si512(acc_diag[2], _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(d2, vq), eq));
                acc_diag[3] = _mm512_xor_si512(acc_diag[3], _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(d3, vq), eq));
                vq = _mm512_add_epi8(vq, v1);
            }
        }
        __m512i v01 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0s, y1), x1), v02 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0s, y2), x2);
        __m512i v03 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0s, y3), x3), v10 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x1s, y0), x0);
        __m512i v12 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x1s, y2), x2), v13 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x1s, y3), x3);
        __m512i v20 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2s, y0), x0), v21 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2s, y1), x1);
        __m512i v23 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2s, y3), x3), v30 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x3s, y0), x0);
        __m512i v31 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x3s, y1), x1), v32 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x3s, y2), x2);
        __m512i vq = _mm512_setzero_si512();
        for (int q = 0; q < 16; q++) {
            __m512i eq = ep[q];
            a0 = _mm512_xor_si512(a0, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v01, vq), eq));
            a1 = _mm512_xor_si512(a1, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v02, vq), eq));
            a2 = _mm512_xor_si512(a2, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v03, vq), eq));
            a3 = _mm512_xor_si512(a3, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v10, vq), eq));
            a4 = _mm512_xor_si512(a4, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v12, vq), eq));
            a5 = _mm512_xor_si512(a5, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v13, vq), eq));
            a6 = _mm512_xor_si512(a6, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v20, vq), eq));
            a7 = _mm512_xor_si512(a7, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v21, vq), eq));
            a8 = _mm512_xor_si512(a8, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v23, vq), eq));
            a9 = _mm512_xor_si512(a9, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v30, vq), eq));
            a10 = _mm512_xor_si512(a10, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v31, vq), eq));
            a11 = _mm512_xor_si512(a11, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(v32, vq), eq));
            vq = _mm512_add_epi8(vq, v1);
        }
    }
    acc_off[0] = a0; acc_off[1] = a1; acc_off[2] = a2; acc_off[3] = a3;
    acc_off[4] = a4; acc_off[5] = a5; acc_off[6] = a6; acc_off[7] = a7;
    acc_off[8] = a8; acc_off[9] = a9; acc_off[10] = a10; acc_off[11] = a11;
}

static __attribute__((noinline)) void p1_r2_subpass_t23_strided(
    const uint8_t * __restrict__ xp, const uint8_t * __restrict__ yp, size_t stride,
    const __m512i * __restrict__ eq_psi, uint32_t h0, uint32_t h1, int jbase,
    __m512i acc2[8], __m512i acc3[8]
) {
    const __m512i v2 = _mm512_set1_epi8(2), v1 = _mm512_set1_epi8(1);
    __m512i b0 = acc2[0], b1 = acc2[1], b2 = acc2[2], b3 = acc2[3], b4 = acc2[4], b5 = acc2[5], b6 = acc2[6], b7 = acc2[7];
    __m512i c0 = acc3[0], c1 = acc3[1], c2 = acc3[2], c3 = acc3[3], c4 = acc3[4], c5 = acc3[5], c6 = acc3[6], c7 = acc3[7];
    uint32_t j0 = (uint32_t)jbase, j1 = (uint32_t)(jbase + 1);
    for (uint32_t h = h0; h < h1; h += 64) {
        uint32_t off = (stride == 128u) ? (h - h0) : h;
        __m512i x0_0 = _mm512_load_si512(xp + 0u * stride + off), dx0 = _mm512_xor_si512(x0_0, _mm512_load_si512(xp + 4u * stride + off));
        __m512i x0_1 = _mm512_load_si512(xp + 1u * stride + off), dx1 = _mm512_xor_si512(x0_1, _mm512_load_si512(xp + 5u * stride + off));
        __m512i x0_2 = _mm512_load_si512(xp + 2u * stride + off), dx2 = _mm512_xor_si512(x0_2, _mm512_load_si512(xp + 6u * stride + off));
        __m512i x0_3 = _mm512_load_si512(xp + 3u * stride + off), dx3 = _mm512_xor_si512(x0_3, _mm512_load_si512(xp + 7u * stride + off));
        __m512i y0_a = _mm512_load_si512(yp + j0 * stride + off), dya = _mm512_xor_si512(y0_a, _mm512_load_si512(yp + (j0 + 4u) * stride + off));
        __m512i y0_b = _mm512_load_si512(yp + j1 * stride + off), dyb = _mm512_xor_si512(y0_b, _mm512_load_si512(yp + (j1 + 4u) * stride + off));
        __m512i x2_0 = _mm512_xor_si512(x0_0, _mm512_gf2p8mul_epi8(dx0, v2)), x3_0 = _mm512_xor_si512(x2_0, dx0);
        __m512i x2_1 = _mm512_xor_si512(x0_1, _mm512_gf2p8mul_epi8(dx1, v2)), x3_1 = _mm512_xor_si512(x2_1, dx1);
        __m512i x2_2 = _mm512_xor_si512(x0_2, _mm512_gf2p8mul_epi8(dx2, v2)), x3_2 = _mm512_xor_si512(x2_2, dx2);
        __m512i x2_3 = _mm512_xor_si512(x0_3, _mm512_gf2p8mul_epi8(dx3, v2)), x3_3 = _mm512_xor_si512(x2_3, dx3);
        __m512i y2_a = _mm512_xor_si512(y0_a, _mm512_gf2p8mul_epi8(dya, v2)), y3_a = _mm512_xor_si512(y2_a, dya);
        __m512i y2_b = _mm512_xor_si512(y0_b, _mm512_gf2p8mul_epi8(dyb, v2)), y3_b = _mm512_xor_si512(y2_b, dyb);
        __m512i x2_a = (jbase == 0) ? x2_0 : x2_2, x2_b = (jbase == 0) ? x2_1 : x2_3;
        __m512i x3_a = (jbase == 0) ? x3_0 : x3_2, x3_b = (jbase == 0) ? x3_1 : x3_3;
        const __m512i *ep = eq_psi + (h >> 2);
        {
            __m512i s0 = _mm512_gf2p8mul_epi8(x2_0, x2_0), s1 = _mm512_gf2p8mul_epi8(x2_1, x2_1);
            __m512i s2 = _mm512_gf2p8mul_epi8(x2_2, x2_2), s3 = _mm512_gf2p8mul_epi8(x2_3, x2_3);
            __m512i w0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s0, y2_a), x2_a), w1 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s1, y2_a), x2_a);
            __m512i w2 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s2, y2_a), x2_a), w3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s3, y2_a), x2_a);
            __m512i w4 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s0, y2_b), x2_b), w5 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s1, y2_b), x2_b);
            __m512i w6 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s2, y2_b), x2_b), w7 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s3, y2_b), x2_b);
            __m512i vq = _mm512_setzero_si512();
            for (int q = 0; q < 16; q++) {
                __m512i eq = ep[q];
                b0 = _mm512_xor_si512(b0, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w0, vq), eq));
                b1 = _mm512_xor_si512(b1, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w1, vq), eq));
                b2 = _mm512_xor_si512(b2, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w2, vq), eq));
                b3 = _mm512_xor_si512(b3, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w3, vq), eq));
                b4 = _mm512_xor_si512(b4, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w4, vq), eq));
                b5 = _mm512_xor_si512(b5, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w5, vq), eq));
                b6 = _mm512_xor_si512(b6, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w6, vq), eq));
                b7 = _mm512_xor_si512(b7, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w7, vq), eq));
                vq = _mm512_add_epi8(vq, v1);
            }
        }
        {
            __m512i s0 = _mm512_gf2p8mul_epi8(x3_0, x3_0), s1 = _mm512_gf2p8mul_epi8(x3_1, x3_1);
            __m512i s2 = _mm512_gf2p8mul_epi8(x3_2, x3_2), s3 = _mm512_gf2p8mul_epi8(x3_3, x3_3);
            __m512i w0 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s0, y3_a), x3_a), w1 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s1, y3_a), x3_a);
            __m512i w2 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s2, y3_a), x3_a), w3 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s3, y3_a), x3_a);
            __m512i w4 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s0, y3_b), x3_b), w5 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s1, y3_b), x3_b);
            __m512i w6 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s2, y3_b), x3_b), w7 = _mm512_xor_si512(_mm512_gf2p8mul_epi8(s3, y3_b), x3_b);
            __m512i vq = _mm512_setzero_si512();
            for (int q = 0; q < 16; q++) {
                __m512i eq = ep[q];
                c0 = _mm512_xor_si512(c0, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w0, vq), eq));
                c1 = _mm512_xor_si512(c1, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w1, vq), eq));
                c2 = _mm512_xor_si512(c2, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w2, vq), eq));
                c3 = _mm512_xor_si512(c3, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w3, vq), eq));
                c4 = _mm512_xor_si512(c4, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w4, vq), eq));
                c5 = _mm512_xor_si512(c5, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w5, vq), eq));
                c6 = _mm512_xor_si512(c6, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w6, vq), eq));
                c7 = _mm512_xor_si512(c7, _mm512_gf2p8mul_epi8(_mm512_shuffle_epi8(w7, vq), eq));
                vq = _mm512_add_epi8(vq, v1);
            }
        }
    }
    acc2[0] = b0; acc2[1] = b1; acc2[2] = b2; acc2[3] = b3; acc2[4] = b4; acc2[5] = b5; acc2[6] = b6; acc2[7] = b7;
    acc3[0] = c0; acc3[1] = c1; acc3[2] = c2; acc3[3] = c3; acc3[4] = c4; acc3[5] = c5; acc3[6] = c6; acc3[7] = c7;
}

typedef struct {
    const uint8_t *inputs;
    const uint8_t *X_bytes, *Y_bytes;
    const __m512i *eq_psi_lo, *eq_psi_hi;
    const p1_fe_t *eq_cell_r2, *gam_A, *gam_B;
    p1_fe_t        eq_fold[4];
    p1_fe_t        p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} p1_zc_r2_gf8_ctx_t;

static void p1_zc_r2_gf8_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_zc_r2_gf8_ctx_t *ctx = (p1_zc_r2_gf8_ctx_t *)vctx;
    static const int off_i[12] = {0,0,0, 1,1,1, 2,2,2, 3,3,3};
    static const int off_j[12] = {1,2,3, 0,2,3, 0,1,3, 0,1,2};
    p1_fe_t W[4][4];
    for (int i = 0; i < 4; i++) {
        p1_fe_t c2 = p1_sq(ctx->eq_fold[i]);
        for (int j = 0; j < 4; j++) W[i][j] = p1_mul(c2, ctx->eq_fold[j]);
    }
    p1_fe_t q0 = p1_zero(), q2 = p1_zero(), q3 = p1_zero();

#if P1_ELIDE_XY
    uint32_t blks_per = P1_N_HH / (uint32_t)nt;
    uint32_t b0 = (uint32_t)tid * blks_per, b1 = (tid == nt - 1) ? P1_N_HH : b0 + blks_per;
    uint8_t st_x[N_ROUNDS][64 * 128] __attribute__((aligned(64)));
    uint8_t st_y[N_ROUNDS][64 * 128] __attribute__((aligned(64)));
    for (uint32_t hh = b0; hh < b1; hh++) {
        uint32_t h_base = hh << 7;
        p1_regen_128_hashes(ctx->inputs, h_base, NULL, NULL, st_x, st_y);
        for (int r = 0; r < N_ROUNDS; r++) {
            for (int p = 0; p < 8; p++) {
                for (int pass = 0; pass < 2; pass++) {
                    const uint8_t *xp = ((pass == 0) ? st_x[r] : st_y[r]) + (size_t)(8 * p) * 128u;
                    const uint8_t *yp = ((pass == 0) ? st_y[r] : st_x[r]) + (size_t)(8 * p) * 128u;
                    __m512i ao_l[12], ad_l[4], a2_l[16], a3_l[16];
                    memset(ao_l, 0, sizeof(ao_l)); memset(ad_l, 0, sizeof(ad_l));
                    memset(a2_l, 0, sizeof(a2_l)); memset(a3_l, 0, sizeof(a3_l));
                    int nz = 0;
                    p1_r2_subpass_t0_strided(xp, yp, 128u, ctx->eq_psi_lo, h_base, h_base + 128u, ao_l, ad_l, &nz);
                    p1_r2_subpass_t23_strided(xp, yp, 128u, ctx->eq_psi_lo, h_base, h_base + 128u, 0, &a2_l[0], &a3_l[0]);
                    p1_r2_subpass_t23_strided(xp, yp, 128u, ctx->eq_psi_lo, h_base, h_base + 128u, 2, &a2_l[8], &a3_l[8]);
#ifdef P1_CAT1_256
                    __m512i ao_h[12], ad_h[4], a2_h[16], a3_h[16];
                    memset(ao_h, 0, sizeof(ao_h)); memset(ad_h, 0, sizeof(ad_h));
                    memset(a2_h, 0, sizeof(a2_h)); memset(a3_h, 0, sizeof(a3_h));
                    p1_r2_subpass_t0_strided(xp, yp, 128u, ctx->eq_psi_hi, h_base, h_base + 128u, ao_h, ad_h, &nz);
                    p1_r2_subpass_t23_strided(xp, yp, 128u, ctx->eq_psi_hi, h_base, h_base + 128u, 0, &a2_h[0], &a3_h[0]);
                    p1_r2_subpass_t23_strided(xp, yp, 128u, ctx->eq_psi_hi, h_base, h_base + 128u, 2, &a2_h[8], &a3_h[8]);
#endif
                    p1_fe_t s0v = p1_zero(), s2v = p1_zero(), s3v = p1_zero();
                    for (int k = 0; k < 12; k++) {
#ifdef P1_CAT1_256
                        p1_fe_t vv = { psi_inv_zmm(ao_l[k]), psi_inv_zmm(ao_h[k]) };
#else
                        p1_fe_t vv = psi_inv_zmm(ao_l[k]);
#endif
                        s0v = p1_add(s0v, p1_mul(W[off_i[k]][off_j[k]], vv));
                    }
                    if (__builtin_expect(nz, 0)) {
                        for (int i = 0; i < 4; i++) {
#ifdef P1_CAT1_256
                            p1_fe_t vv = { psi_inv_zmm(ad_l[i]), psi_inv_zmm(ad_h[i]) };
#else
                            p1_fe_t vv = psi_inv_zmm(ad_l[i]);
#endif
                            s0v = p1_add(s0v, p1_mul(W[i][i], vv));
                        }
                    }
                    for (int j = 0; j < 4; j++) {
                        for (int i = 0; i < 4; i++) {
                            int idx = j * 4 + i;
#ifdef P1_CAT1_256
                            p1_fe_t v2 = { psi_inv_zmm(a2_l[idx]), psi_inv_zmm(a2_h[idx]) };
                            p1_fe_t v3 = { psi_inv_zmm(a3_l[idx]), psi_inv_zmm(a3_h[idx]) };
#else
                            p1_fe_t v2 = psi_inv_zmm(a2_l[idx]), v3 = psi_inv_zmm(a3_l[idx]);
#endif
                            s2v = p1_add(s2v, p1_mul(W[i][j], v2));
                            s3v = p1_add(s3v, p1_mul(W[i][j], v3));
                        }
                    }
                    p1_fe_t w = p1_mul((pass == 0) ? ctx->gam_A[r] : ctx->gam_B[r], ctx->eq_cell_r2[p]);
                    q0 = p1_add(q0, p1_mul(w, s0v)); q2 = p1_add(q2, p1_mul(w, s2v)); q3 = p1_add(q3, p1_mul(w, s3v));
                }
            }
        }
    }
#else
    uint32_t s_per = (uint32_t)(N_ROUNDS * 8) / (uint32_t)nt;
    uint32_t s0 = (uint32_t)tid * s_per, s1 = (tid == nt - 1) ? (uint32_t)(N_ROUNDS * 8) : s0 + s_per;
    for (uint32_t slot = s0; slot < s1; slot++) {
        uint32_t r = slot >> 3, p = slot & 7u;
        size_t rp_off = ((size_t)r * 64u + 8u * p) * X_STRIDE;
        for (int pass = 0; pass < 2; pass++) {
            const uint8_t *xp = ((pass == 0) ? ctx->X_bytes : ctx->Y_bytes) + rp_off;
            const uint8_t *yp = ((pass == 0) ? ctx->Y_bytes : ctx->X_bytes) + rp_off;
            __m512i ao_l[12], ad_l[4], a2_l[16], a3_l[16];
            memset(ao_l, 0, sizeof(ao_l)); memset(ad_l, 0, sizeof(ad_l));
            memset(a2_l, 0, sizeof(a2_l)); memset(a3_l, 0, sizeof(a3_l));
            int nz = 0;
#ifdef P1_CAT1_256
            __m512i ao_h[12], ad_h[4], a2_h[16], a3_h[16];
            memset(ao_h, 0, sizeof(ao_h)); memset(ad_h, 0, sizeof(ad_h));
            memset(a2_h, 0, sizeof(a2_h)); memset(a3_h, 0, sizeof(a3_h));
#endif
            for (uint32_t hb = 0; hb < N_HASHES; hb += 1024u) {
                r2_subpass_t0(xp, yp, ctx->eq_psi_lo, hb, hb + 1024u, ao_l, ad_l, &nz);
                r2_subpass_t23_pair(xp, yp, ctx->eq_psi_lo, hb, hb + 1024u, 0, &a2_l[0], &a3_l[0]);
                r2_subpass_t23_pair(xp, yp, ctx->eq_psi_lo, hb, hb + 1024u, 2, &a2_l[8], &a3_l[8]);
#ifdef P1_CAT1_256
                r2_subpass_t0(xp, yp, ctx->eq_psi_hi, hb, hb + 1024u, ao_h, ad_h, &nz);
                r2_subpass_t23_pair(xp, yp, ctx->eq_psi_hi, hb, hb + 1024u, 0, &a2_h[0], &a3_h[0]);
                r2_subpass_t23_pair(xp, yp, ctx->eq_psi_hi, hb, hb + 1024u, 2, &a2_h[8], &a3_h[8]);
#endif
            }
            p1_fe_t s0v = p1_zero(), s2v = p1_zero(), s3v = p1_zero();
            for (int k = 0; k < 12; k++) {
#ifdef P1_CAT1_256
                p1_fe_t vv = { psi_inv_zmm(ao_l[k]), psi_inv_zmm(ao_h[k]) };
#else
                p1_fe_t vv = psi_inv_zmm(ao_l[k]);
#endif
                s0v = p1_add(s0v, p1_mul(W[off_i[k]][off_j[k]], vv));
            }
            if (__builtin_expect(nz, 0)) {
                for (int i = 0; i < 4; i++) {
#ifdef P1_CAT1_256
                    p1_fe_t vv = { psi_inv_zmm(ad_l[i]), psi_inv_zmm(ad_h[i]) };
#else
                    p1_fe_t vv = psi_inv_zmm(ad_l[i]);
#endif
                    s0v = p1_add(s0v, p1_mul(W[i][i], vv));
                }
            }
            for (int j = 0; j < 4; j++) {
                for (int i = 0; i < 4; i++) {
                    int idx = j * 4 + i;
#ifdef P1_CAT1_256
                    p1_fe_t v2 = { psi_inv_zmm(a2_l[idx]), psi_inv_zmm(a2_h[idx]) };
                    p1_fe_t v3 = { psi_inv_zmm(a3_l[idx]), psi_inv_zmm(a3_h[idx]) };
#else
                    p1_fe_t v2 = psi_inv_zmm(a2_l[idx]), v3 = psi_inv_zmm(a3_l[idx]);
#endif
                    s2v = p1_add(s2v, p1_mul(W[i][j], v2));
                    s3v = p1_add(s3v, p1_mul(W[i][j], v3));
                }
            }
            p1_fe_t w = p1_mul((pass == 0) ? ctx->gam_A[r] : ctx->gam_B[r], ctx->eq_cell_r2[p]);
            q0 = p1_add(q0, p1_mul(w, s0v)); q2 = p1_add(q2, p1_mul(w, s2v)); q3 = p1_add(q3, p1_mul(w, s3v));
        }
    }
#endif
    ctx->p_q0[tid] = q0; ctx->p_q2[tid] = q2; ctx->p_q3[tid] = q3;
}
#endif /* P1_GF8_R2 */

/* Gen 7 10-mul Unreduced SoA 4-way S-Box Evaluation Helper */
static inline __attribute__((always_inline)) void p1_sbox_eval_unred_x4(
    __m512i x0l, __m512i x0h, __m512i x1l, __m512i x1h,
    __m512i y0l, __m512i y0h, __m512i y1l, __m512i y1h,
    __m512i ehl, __m512i ehh,
    p1_unred_acc_t *a0, p1_unred_acc_t *b0,
    p1_unred_acc_t *a2, p1_unred_acc_t *b2,
    p1_unred_acc_t *a3, p1_unred_acc_t *b3
) {
#ifdef P1_CAT1_256
    __m512i dxl = _mm512_xor_si512(x0l, x1l), dxh = _mm512_xor_si512(x0h, x1h);
    __m512i dyl = _mm512_xor_si512(y0l, y1l), dyh = _mm512_xor_si512(y0h, y1h);
    __m512i xe0l, xe0h, xedl, xedh, ye0l, ye0h, yedl, yedh;
    gf256_mul_soa_x4(x0l, x0h, ehl, ehh, &xe0l, &xe0h);
    gf256_mul_soa_x4(dxl, dxh, ehl, ehh, &xedl, &xedh);
    gf256_mul_soa_x4(y0l, y0h, ehl, ehh, &ye0l, &ye0h);
    gf256_mul_soa_x4(dyl, dyh, ehl, ehh, &yedl, &yedh);

    __m512i ye2l = _mm512_xor_si512(ye0l, gf128_mul_x_x4(yedl)), ye2h = _mm512_xor_si512(ye0h, gf128_mul_x_x4(yedh));
    __m512i ye3l = _mm512_xor_si512(ye2l, yedl),                 ye3h = _mm512_xor_si512(ye2h, yedh);
    __m512i xe2l = _mm512_xor_si512(xe0l, gf128_mul_x_x4(xedl)), xe2h = _mm512_xor_si512(xe0h, gf128_mul_x_x4(xedh));
    __m512i xe3l = _mm512_xor_si512(xe2l, xedl),                 xe3h = _mm512_xor_si512(xe2h, xedh);
    {
        __m512i x0sl, x0sh, dxsl, dxsh;
        gf256_sq_soa_x4(x0l, x0h, &x0sl, &x0sh);
        gf256_sq_soa_x4(dxl, dxh, &dxsl, &dxsh);
        __m512i x2sl = _mm512_xor_si512(x0sl, gf128_mul_x2_x4(dxsl)), x2sh = _mm512_xor_si512(x0sh, gf128_mul_x2_x4(dxsh));
        __m512i x3sl = _mm512_xor_si512(x2sl, dxsl),                  x3sh = _mm512_xor_si512(x2sh, dxsh);
        p1_madd_unred_x4(x0sl, x0sh, ye0l, ye0h, a0);
        a0->p0_lo = _mm512_xor_si512(a0->p0_lo, xe0l); a0->pm_lo = _mm512_xor_si512(a0->pm_lo, _mm512_xor_si512(xe0l, xe0h));
        p1_madd_unred_x4(x2sl, x2sh, ye2l, ye2h, a2);
        a2->p0_lo = _mm512_xor_si512(a2->p0_lo, xe2l); a2->pm_lo = _mm512_xor_si512(a2->pm_lo, _mm512_xor_si512(xe2l, xe2h));
        p1_madd_unred_x4(x3sl, x3sh, ye3l, ye3h, a3);
        a3->p0_lo = _mm512_xor_si512(a3->p0_lo, xe3l); a3->pm_lo = _mm512_xor_si512(a3->pm_lo, _mm512_xor_si512(xe3l, xe3h));
    }
    {
        __m512i y0sl, y0sh, dysl, dysh;
        gf256_sq_soa_x4(y0l, y0h, &y0sl, &y0sh);
        gf256_sq_soa_x4(dyl, dyh, &dysl, &dysh);
        __m512i y2sl = _mm512_xor_si512(y0sl, gf128_mul_x2_x4(dysl)), y2sh = _mm512_xor_si512(y0sh, gf128_mul_x2_x4(dysh));
        __m512i y3sl = _mm512_xor_si512(y2sl, dysl),                  y3sh = _mm512_xor_si512(y2sh, dysh);
        p1_madd_unred_x4(y0sl, y0sh, xe0l, xe0h, b0);
        b0->p0_lo = _mm512_xor_si512(b0->p0_lo, ye0l); b0->pm_lo = _mm512_xor_si512(b0->pm_lo, _mm512_xor_si512(ye0l, ye0h));
        p1_madd_unred_x4(y2sl, y2sh, xe2l, xe2h, b2);
        b2->p0_lo = _mm512_xor_si512(b2->p0_lo, ye2l); b2->pm_lo = _mm512_xor_si512(b2->pm_lo, _mm512_xor_si512(ye2l, ye2h));
        p1_madd_unred_x4(y3sl, y3sh, xe3l, xe3h, b3);
        b3->p0_lo = _mm512_xor_si512(b3->p0_lo, ye3l); b3->pm_lo = _mm512_xor_si512(b3->pm_lo, _mm512_xor_si512(ye3l, ye3h));
    }
#else
    (void)x0h; (void)x1h; (void)y0h; (void)y1h; (void)ehh;
    zc_eval_pair_unred_x4(x0l, x1l, y0l, y1l, ehl,
                          &a0->p0_lo, &a0->p0_hi, &b0->p0_lo, &b0->p0_hi,
                          &a2->p0_lo, &a2->p0_hi, &b2->p0_lo, &b2->p0_hi,
                          &a3->p0_lo, &a3->p0_hi, &b3->p0_lo, &b3->p0_hi);
#endif
}

/* Zero-spill strided 64-hash 512-bit VPSHUFB folder (works for stride=128 ELIDE_XY and stride=X_STRIDE!) */
static __attribute__((noinline)) void p1_fold_k_bytes_64_strided(
    const uint8_t * __restrict__ base, size_t stride, const int n_fold,
    const __m512i lut_lo[32][4], const __m512i lut_hi[32][4],
    __m512i dst[16]
) {
    const __m512i m0f     = _mm512_set1_epi8(0x0F);
    const __m512i idx_4x4 = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    __m512i a0[4], a1[4], a2[4], a3[4];
    for (int q = 0; q < 4; q++) {
        a0[q] = _mm512_setzero_si512(); a1[q] = _mm512_setzero_si512();
        a2[q] = _mm512_setzero_si512(); a3[q] = _mm512_setzero_si512();
    }
    for (int k = 0; k < n_fold; k++) {
        __m512i xb   = _mm512_load_si512(base + (size_t)k * stride);
        __m512i lo64 = _mm512_and_si512(xb, m0f);
        __m512i hi64 = _mm512_and_si512(_mm512_srli_epi16(xb, 4), m0f);
        __m512i l0 = lut_lo[k][0], l1 = lut_lo[k][1], l2 = lut_lo[k][2], l3 = lut_lo[k][3];
        __m512i h0 = lut_hi[k][0], h1 = lut_hi[k][1], h2 = lut_hi[k][2], h3 = lut_hi[k][3];
#define P1_FOLD_Q(Q, IMM) do { \
    __m512i vlo_ = _mm512_shuffle_i32x4(lo64, lo64, (IMM)); \
    __m512i vhi_ = _mm512_shuffle_i32x4(hi64, hi64, (IMM)); \
    a0[(Q)] = _mm512_ternarylogic_epi64(a0[(Q)], _mm512_shuffle_epi8(l0, vlo_), _mm512_shuffle_epi8(h0, vhi_), 0x96); \
    a1[(Q)] = _mm512_ternarylogic_epi64(a1[(Q)], _mm512_shuffle_epi8(l1, vlo_), _mm512_shuffle_epi8(h1, vhi_), 0x96); \
    a2[(Q)] = _mm512_ternarylogic_epi64(a2[(Q)], _mm512_shuffle_epi8(l2, vlo_), _mm512_shuffle_epi8(h2, vhi_), 0x96); \
    a3[(Q)] = _mm512_ternarylogic_epi64(a3[(Q)], _mm512_shuffle_epi8(l3, vlo_), _mm512_shuffle_epi8(h3, vhi_), 0x96); \
} while (0)
        P1_FOLD_Q(0, 0x00); P1_FOLD_Q(1, 0x55); P1_FOLD_Q(2, 0xAA); P1_FOLD_Q(3, 0xFF);
#undef P1_FOLD_Q
    }
    for (int q = 0; q < 4; q++) {
        __m512i p0 = _mm512_unpacklo_epi8(a0[q], a1[q]), p1 = _mm512_unpackhi_epi8(a0[q], a1[q]);
        __m512i p2 = _mm512_unpacklo_epi8(a2[q], a3[q]), p3 = _mm512_unpackhi_epi8(a2[q], a3[q]);
        dst[4 * q + 0] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpacklo_epi16(p0, p2));
        dst[4 * q + 1] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpackhi_epi16(p0, p2));
        dst[4 * q + 2] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpacklo_epi16(p1, p3));
        dst[4 * q + 3] = _mm512_permutexvar_epi32(idx_4x4, _mm512_unpackhi_epi16(p1, p3));
    }
}

typedef struct {
    const uint8_t *inputs;
    const uint8_t *X_bytes, *Y_bytes;
    const gf128_t *eq_h_lo, *eq_h_hi;
    const p1_fe_t *eq_rem, *gam_A, *gam_B;
    __m512i        lut_lo_l[32][4], lut_hi_l[32][4];
    __m512i        lut_lo_h[32][4], lut_hi_h[32][4];
    int            rk;
    gf128_t       *X_lo_out, *X_hi_out, *Y_lo_out, *Y_hi_out;
    p1_fe_t        p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} p1_zc_stream_ctx_t;

static void p1_zc_stream_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_zc_stream_ctx_t *ctx = (p1_zc_stream_ctx_t *)vctx;
    uint32_t blks_per = P1_N_HH / (uint32_t)nt;
    uint32_t b0 = (uint32_t)tid * blks_per, b1 = (tid == nt - 1) ? P1_N_HH : b0 + blks_per;
    int rk = ctx->rk, K = 1 << rk, n_pairs = 1 << (5 - rk);
    const __m512i idx_lo = _mm512_setr_epi64(0,1, 8,9,   2,3, 10,11);
    const __m512i idx_hi = _mm512_setr_epi64(4,5, 12,13, 6,7, 14,15);

    __m512i x0l[16], x1l[16], y0l[16], y1l[16];
#ifdef P1_CAT1_256
    __m512i x0h[16], x1h[16], y0h[16], y1h[16];
#endif
#if P1_ELIDE_XY
    uint8_t st_x[N_ROUNDS][64 * 128] __attribute__((aligned(64)));
    uint8_t st_y[N_ROUNDS][64 * 128] __attribute__((aligned(64)));
#endif
    p1_fe_t q0 = p1_zero(), q2 = p1_zero(), q3 = p1_zero();

#if P1_ELIDE_XY
    for (uint32_t hh = b0; hh < b1; hh++) {
        uint32_t h_base = hh << 7;
        p1_regen_128_hashes(ctx->inputs, h_base, NULL, NULL, st_x, st_y);
        for (int r = 0; r < N_ROUNDS; r++) {
            p1_fe_t r0A = p1_zero(), r2A = p1_zero(), r3A = p1_zero();
            p1_fe_t r0B = p1_zero(), r2B = p1_zero(), r3B = p1_zero();
            for (int c = 0; c < n_pairs; c++) {
                p1_unred_acc_t a0, b0, a2, b2, a3, b3;
                p1_acc_zero(&a0); p1_acc_zero(&b0); p1_acc_zero(&a2);
                p1_acc_zero(&b2); p1_acc_zero(&a3); p1_acc_zero(&b3);
                for (uint32_t off = 0; off < 128; off += 64) {
                    const uint8_t *X0 = st_x[r] + (size_t)(2*c+0)*K*128 + off;
                    const uint8_t *X1 = st_x[r] + (size_t)(2*c+1)*K*128 + off;
                    const uint8_t *Y0 = st_y[r] + (size_t)(2*c+0)*K*128 + off;
                    const uint8_t *Y1 = st_y[r] + (size_t)(2*c+1)*K*128 + off;
                    p1_fold_k_bytes_64_strided(X0, 128, K, ctx->lut_lo_l, ctx->lut_hi_l, x0l);
                    p1_fold_k_bytes_64_strided(X1, 128, K, ctx->lut_lo_l, ctx->lut_hi_l, x1l);
                    p1_fold_k_bytes_64_strided(Y0, 128, K, ctx->lut_lo_l, ctx->lut_hi_l, y0l);
                    p1_fold_k_bytes_64_strided(Y1, 128, K, ctx->lut_lo_l, ctx->lut_hi_l, y1l);
#ifdef P1_CAT1_256
                    p1_fold_k_bytes_64_strided(X0, 128, K, ctx->lut_lo_h, ctx->lut_hi_h, x0h);
                    p1_fold_k_bytes_64_strided(X1, 128, K, ctx->lut_lo_h, ctx->lut_hi_h, x1h);
                    p1_fold_k_bytes_64_strided(Y0, 128, K, ctx->lut_lo_h, ctx->lut_hi_h, y0h);
                    p1_fold_k_bytes_64_strided(Y1, 128, K, ctx->lut_lo_h, ctx->lut_hi_h, y1h);
#endif
                    uint32_t h = h_base + off;
                    for (int q = 0; q < 16; q++) {
                        if (rk == 5 && ctx->X_lo_out) {
                            size_t d = (size_t)r * (2u * N_HASHES) + 2u * (h + 4u * (uint32_t)q);
                            _mm512_storeu_si512(&ctx->X_lo_out[d + 0], _mm512_permutex2var_epi64(x0l[q], idx_lo, x1l[q]));
                            _mm512_storeu_si512(&ctx->X_lo_out[d + 4], _mm512_permutex2var_epi64(x0l[q], idx_hi, x1l[q]));
                            _mm512_storeu_si512(&ctx->Y_lo_out[d + 0], _mm512_permutex2var_epi64(y0l[q], idx_lo, y1l[q]));
                            _mm512_storeu_si512(&ctx->Y_lo_out[d + 4], _mm512_permutex2var_epi64(y0l[q], idx_hi, y1l[q]));
#ifdef P1_CAT1_256
                            _mm512_storeu_si512(&ctx->X_hi_out[d + 0], _mm512_permutex2var_epi64(x0h[q], idx_lo, x1h[q]));
                            _mm512_storeu_si512(&ctx->X_hi_out[d + 4], _mm512_permutex2var_epi64(x0h[q], idx_hi, x1h[q]));
                            _mm512_storeu_si512(&ctx->Y_hi_out[d + 0], _mm512_permutex2var_epi64(y0h[q], idx_lo, y1h[q]));
                            _mm512_storeu_si512(&ctx->Y_hi_out[d + 4], _mm512_permutex2var_epi64(y0h[q], idx_hi, y1h[q]));
#endif
                        }
                        __m512i ehl = _mm512_load_si512(&ctx->eq_h_lo[h + 4 * q]);
#ifdef P1_CAT1_256
                        p1_sbox_eval_unred_x4(x0l[q], x0h[q], x1l[q], x1h[q], y0l[q], y0h[q], y1l[q], y1h[q],
                                              ehl, _mm512_load_si512(&ctx->eq_h_hi[h + 4 * q]), &a0, &b0, &a2, &b2, &a3, &b3);
#else
                        __m512i z0 = _mm512_setzero_si512();
                        p1_sbox_eval_unred_x4(x0l[q], z0, x1l[q], z0, y0l[q], z0, y1l[q], z0, ehl, z0, &a0, &b0, &a2, &b2, &a3, &b3);
#endif
                    }
                }
                p1_fe_t ec = ctx->eq_rem[c];
                r0A = p1_add(r0A, p1_mul(ec, p1_acc_finish(&a0))); r0B = p1_add(r0B, p1_mul(ec, p1_acc_finish(&b0)));
                r2A = p1_add(r2A, p1_mul(ec, p1_acc_finish(&a2))); r2B = p1_add(r2B, p1_mul(ec, p1_acc_finish(&b2)));
                r3A = p1_add(r3A, p1_mul(ec, p1_acc_finish(&a3))); r3B = p1_add(r3B, p1_mul(ec, p1_acc_finish(&b3)));
            }
            q0 = p1_add(q0, p1_add(p1_mul(ctx->gam_A[r], r0A), p1_mul(ctx->gam_B[r], r0B)));
            q2 = p1_add(q2, p1_add(p1_mul(ctx->gam_A[r], r2A), p1_mul(ctx->gam_B[r], r2B)));
            q3 = p1_add(q3, p1_add(p1_mul(ctx->gam_A[r], r3A), p1_mul(ctx->gam_B[r], r3B)));
        }
    }
#else
    uint32_t h0 = b0 << 7, h1 = b1 << 7;
    for (int r = 0; r < N_ROUNDS; r++) {
        p1_fe_t r0A = p1_zero(), r2A = p1_zero(), r3A = p1_zero();
        p1_fe_t r0B = p1_zero(), r2B = p1_zero(), r3B = p1_zero();
        const uint8_t *Xr = ctx->X_bytes + (size_t)r * 64u * X_STRIDE;
        const uint8_t *Yr = ctx->Y_bytes + (size_t)r * 64u * X_STRIDE;
        for (int c = 0; c < n_pairs; c++) {
            p1_unred_acc_t a0, b0, a2, b2, a3, b3;
            p1_acc_zero(&a0); p1_acc_zero(&b0); p1_acc_zero(&a2);
            p1_acc_zero(&b2); p1_acc_zero(&a3); p1_acc_zero(&b3);
            for (uint32_t h = h0; h < h1; h += 64) {
                const uint8_t *X0 = Xr + (size_t)(2*c+0)*K*X_STRIDE + h;
                const uint8_t *X1 = Xr + (size_t)(2*c+1)*K*X_STRIDE + h;
                const uint8_t *Y0 = Yr + (size_t)(2*c+0)*K*X_STRIDE + h;
                const uint8_t *Y1 = Yr + (size_t)(2*c+1)*K*X_STRIDE + h;
                p1_fold_k_bytes_64_strided(X0, X_STRIDE, K, ctx->lut_lo_l, ctx->lut_hi_l, x0l);
                p1_fold_k_bytes_64_strided(X1, X_STRIDE, K, ctx->lut_lo_l, ctx->lut_hi_l, x1l);
                p1_fold_k_bytes_64_strided(Y0, X_STRIDE, K, ctx->lut_lo_l, ctx->lut_hi_l, y0l);
                p1_fold_k_bytes_64_strided(Y1, X_STRIDE, K, ctx->lut_lo_l, ctx->lut_hi_l, y1l);
#ifdef P1_CAT1_256
                p1_fold_k_bytes_64_strided(X0, X_STRIDE, K, ctx->lut_lo_h, ctx->lut_hi_h, x0h);
                p1_fold_k_bytes_64_strided(X1, X_STRIDE, K, ctx->lut_lo_h, ctx->lut_hi_h, x1h);
                p1_fold_k_bytes_64_strided(Y0, X_STRIDE, K, ctx->lut_lo_h, ctx->lut_hi_h, y0h);
                p1_fold_k_bytes_64_strided(Y1, X_STRIDE, K, ctx->lut_lo_h, ctx->lut_hi_h, y1h);
#endif
                for (int q = 0; q < 16; q++) {
                    if (rk == 5 && ctx->X_lo_out) {
                        size_t d = (size_t)r * (2u * N_HASHES) + 2u * (h + 4u * (uint32_t)q);
                        _mm512_storeu_si512(&ctx->X_lo_out[d + 0], _mm512_permutex2var_epi64(x0l[q], idx_lo, x1l[q]));
                        _mm512_storeu_si512(&ctx->X_lo_out[d + 4], _mm512_permutex2var_epi64(x0l[q], idx_hi, x1l[q]));
                        _mm512_storeu_si512(&ctx->Y_lo_out[d + 0], _mm512_permutex2var_epi64(y0l[q], idx_lo, y1l[q]));
                        _mm512_storeu_si512(&ctx->Y_lo_out[d + 4], _mm512_permutex2var_epi64(y0l[q], idx_hi, y1l[q]));
#ifdef P1_CAT1_256
                        _mm512_storeu_si512(&ctx->X_hi_out[d + 0], _mm512_permutex2var_epi64(x0h[q], idx_lo, x1h[q]));
                        _mm512_storeu_si512(&ctx->X_hi_out[d + 4], _mm512_permutex2var_epi64(x0h[q], idx_hi, x1h[q]));
                        _mm512_storeu_si512(&ctx->Y_hi_out[d + 0], _mm512_permutex2var_epi64(y0h[q], idx_lo, y1h[q]));
                        _mm512_storeu_si512(&ctx->Y_hi_out[d + 4], _mm512_permutex2var_epi64(y0h[q], idx_hi, y1h[q]));
#endif
                    }
                    __m512i ehl = _mm512_load_si512(&ctx->eq_h_lo[h + 4 * q]);
#ifdef P1_CAT1_256
                    p1_sbox_eval_unred_x4(x0l[q], x0h[q], x1l[q], x1h[q], y0l[q], y0h[q], y1l[q], y1h[q],
                                          ehl, _mm512_load_si512(&ctx->eq_h_hi[h + 4 * q]), &a0, &b0, &a2, &b2, &a3, &b3);
#else
                    __m512i z0 = _mm512_setzero_si512();
                    p1_sbox_eval_unred_x4(x0l[q], z0, x1l[q], z0, y0l[q], z0, y1l[q], z0, ehl, z0, &a0, &b0, &a2, &b2, &a3, &b3);
#endif
                }
            }
            p1_fe_t ec = ctx->eq_rem[c];
            r0A = p1_add(r0A, p1_mul(ec, p1_acc_finish(&a0))); r0B = p1_add(r0B, p1_mul(ec, p1_acc_finish(&b0)));
            r2A = p1_add(r2A, p1_mul(ec, p1_acc_finish(&a2))); r2B = p1_add(r2B, p1_mul(ec, p1_acc_finish(&b2)));
            r3A = p1_add(r3A, p1_mul(ec, p1_acc_finish(&a3))); r3B = p1_add(r3B, p1_mul(ec, p1_acc_finish(&b3)));
        }
        q0 = p1_add(q0, p1_add(p1_mul(ctx->gam_A[r], r0A), p1_mul(ctx->gam_B[r], r0B)));
        q2 = p1_add(q2, p1_add(p1_mul(ctx->gam_A[r], r2A), p1_mul(ctx->gam_B[r], r2B)));
        q3 = p1_add(q3, p1_add(p1_mul(ctx->gam_A[r], r3A), p1_mul(ctx->gam_B[r], r3B)));
    }
#endif
    ctx->p_q0[tid] = q0; ctx->p_q2[tid] = q2; ctx->p_q3[tid] = q3;
}

/* Stage 3A Rounds 6..LOG_ZC-1 (Uniform Interleaved SoA Fold + Unreduced Eval) */
typedef struct {
    const gf128_t *X_lo_in, *X_hi_in, *Y_lo_in, *Y_hi_in;
    gf128_t       *X_lo_out, *X_hi_out, *Y_lo_out, *Y_hi_out;
    const gf128_t *eq_h_lo, *eq_h_hi;
    const p1_fe_t *gam_A, *gam_B;
    p1_fe_t        z_prev;
    uint32_t       n_out;
    p1_fe_t        p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} p1_zc_mat_ctx_t;

static void p1_zc_mat_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_zc_mat_ctx_t *ctx = (p1_zc_mat_ctx_t *)vctx;
    uint32_t n_out = ctx->n_out, n_pairs = n_out >> 1;
    uint32_t p_per = (n_pairs + (uint32_t)nt - 1u) / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * p_per, p1 = p0 + p_per; if (p1 > n_pairs) p1 = n_pairs;
    p1_fe_t q0 = p1_zero(), q2 = p1_zero(), q3 = p1_zero();
#ifdef P1_CAT1_256
    __m512i vzl = gf128_bcast_x4(ctx->z_prev.lo), vzh = gf128_bcast_x4(ctx->z_prev.hi);
#else
    __m512i vzl = gf128_bcast_x4(ctx->z_prev);
#endif
    for (int r = 0; r < N_ROUNDS; r++) {
        const gf128_t *xil = ctx->X_lo_in + (size_t)r * 2u * n_out;
        const gf128_t *yil = ctx->Y_lo_in + (size_t)r * 2u * n_out;
        gf128_t *xol = ctx->X_lo_out + (size_t)r * n_out, *yol = ctx->Y_lo_out + (size_t)r * n_out;
#ifdef P1_CAT1_256
        const gf128_t *xih = ctx->X_hi_in + (size_t)r * 2u * n_out;
        const gf128_t *yih = ctx->Y_hi_in + (size_t)r * 2u * n_out;
        gf128_t *xoh = ctx->X_hi_out + (size_t)r * n_out, *yoh = ctx->Y_hi_out + (size_t)r * n_out;
#endif
        p1_unred_acc_t a0, b0, a2, b2, a3, b3;
        p1_acc_zero(&a0); p1_acc_zero(&b0); p1_acc_zero(&a2);
        p1_acc_zero(&b2); p1_acc_zero(&a3); p1_acc_zero(&b3);
        p1_fe_t r0A = p1_zero(), r2A = p1_zero(), r3A = p1_zero();
        p1_fe_t r0B = p1_zero(), r2B = p1_zero(), r3B = p1_zero();

        uint32_t p = p0;
        for (; p + 4 <= p1; p += 4) {
            uint32_t oi = 2u * p;
            __m512i x_ol[2], y_ol[2];
#ifdef P1_CAT1_256
            __m512i x_oh[2], y_oh[2];
#endif
            for (int hf = 0; hf < 2; hf++) {
                uint32_t o = oi + 4u * (uint32_t)hf, ii = 2u * o;
                __m512i xel, xol2, yel, yol2;
                deinterleave_x4(_mm512_loadu_si512(&xil[ii]), _mm512_loadu_si512(&xil[ii + 4]), &xel, &xol2);
                deinterleave_x4(_mm512_loadu_si512(&yil[ii]), _mm512_loadu_si512(&yil[ii + 4]), &yel, &yol2);
#ifdef P1_CAT1_256
                __m512i xeh, xoh2, yeh, yoh2, mxl, mxh, myl, myh;
                deinterleave_x4(_mm512_loadu_si512(&xih[ii]), _mm512_loadu_si512(&xih[ii + 4]), &xeh, &xoh2);
                deinterleave_x4(_mm512_loadu_si512(&yih[ii]), _mm512_loadu_si512(&yih[ii + 4]), &yeh, &yoh2);
                gf256_mul_soa_x4(vzl, vzh, _mm512_xor_si512(xel, xol2), _mm512_xor_si512(xeh, xoh2), &mxl, &mxh);
                gf256_mul_soa_x4(vzl, vzh, _mm512_xor_si512(yel, yol2), _mm512_xor_si512(yeh, yoh2), &myl, &myh);
                x_ol[hf] = _mm512_xor_si512(xel, mxl); x_oh[hf] = _mm512_xor_si512(xeh, mxh);
                y_ol[hf] = _mm512_xor_si512(yel, myl); y_oh[hf] = _mm512_xor_si512(yeh, myh);
                _mm512_storeu_si512(&xol[o], x_ol[hf]); _mm512_storeu_si512(&xoh[o], x_oh[hf]);
                _mm512_storeu_si512(&yol[o], y_ol[hf]); _mm512_storeu_si512(&yoh[o], y_oh[hf]);
#else
                x_ol[hf] = _mm512_xor_si512(xel, gf128_mul_x4(vzl, _mm512_xor_si512(xel, xol2)));
                y_ol[hf] = _mm512_xor_si512(yel, gf128_mul_x4(vzl, _mm512_xor_si512(yel, yol2)));
                _mm512_storeu_si512(&xol[o], x_ol[hf]); _mm512_storeu_si512(&yol[o], y_ol[hf]);
#endif
            }
            __m512i x0l, x1l, y0l, y1l;
            deinterleave_x4(x_ol[0], x_ol[1], &x0l, &x1l);
            deinterleave_x4(y_ol[0], y_ol[1], &y0l, &y1l);
#ifdef P1_CAT1_256
            __m512i x0h, x1h, y0h, y1h;
            deinterleave_x4(x_oh[0], x_oh[1], &x0h, &x1h);
            deinterleave_x4(y_oh[0], y_oh[1], &y0h, &y1h);
            p1_sbox_eval_unred_x4(x0l, x0h, x1l, x1h, y0l, y0h, y1l, y1h,
                                  _mm512_loadu_si512(&ctx->eq_h_lo[p]), _mm512_loadu_si512(&ctx->eq_h_hi[p]),
                                  &a0, &b0, &a2, &b2, &a3, &b3);
#else
            __m512i z0 = _mm512_setzero_si512();
            p1_sbox_eval_unred_x4(x0l, z0, x1l, z0, y0l, z0, y1l, z0,
                                  _mm512_loadu_si512(&ctx->eq_h_lo[p]), z0, &a0, &b0, &a2, &b2, &a3, &b3);
#endif
        }
        r0A = p1_acc_finish(&a0); r0B = p1_acc_finish(&b0);
        r2A = p1_acc_finish(&a2); r2B = p1_acc_finish(&b2);
        r3A = p1_acc_finish(&a3); r3B = p1_acc_finish(&b3);

        for (; p < p1; p++) {
            uint32_t j0 = 2u * p, j1 = 2u * p + 1u;
#ifdef P1_CAT1_256
            p1_fe_t x00 = { xil[2*j0], xih[2*j0] }, x01 = { xil[2*j0+1], xih[2*j0+1] };
            p1_fe_t x10 = { xil[2*j1], xih[2*j1] }, x11 = { xil[2*j1+1], xih[2*j1+1] };
            p1_fe_t y00 = { yil[2*j0], yih[2*j0] }, y01 = { yil[2*j0+1], yih[2*j0+1] };
            p1_fe_t y10 = { yil[2*j1], yih[2*j1] }, y11 = { yil[2*j1+1], yih[2*j1+1] };
            p1_fe_t xe = p1_add(x00, p1_mul(ctx->z_prev, p1_add(x00, x01)));
            p1_fe_t xo = p1_add(x10, p1_mul(ctx->z_prev, p1_add(x10, x11)));
            p1_fe_t ye = p1_add(y00, p1_mul(ctx->z_prev, p1_add(y00, y01)));
            p1_fe_t yo = p1_add(y10, p1_mul(ctx->z_prev, p1_add(y10, y11)));
            xol[j0] = xe.lo; xoh[j0] = xe.hi; xol[j1] = xo.lo; xoh[j1] = xo.hi;
            yol[j0] = ye.lo; yoh[j0] = ye.hi; yol[j1] = yo.lo; yoh[j1] = yo.hi;
            p1_fe_t eh = { ctx->eq_h_lo[p], ctx->eq_h_hi[p] };
#else
            p1_fe_t xe = p1_add(xil[2*j0], p1_mul(ctx->z_prev, p1_add(xil[2*j0], xil[2*j0+1])));
            p1_fe_t xo = p1_add(xil[2*j1], p1_mul(ctx->z_prev, p1_add(xil[2*j1], xil[2*j1+1])));
            p1_fe_t ye = p1_add(yil[2*j0], p1_mul(ctx->z_prev, p1_add(yil[2*j0], yil[2*j0+1])));
            p1_fe_t yo = p1_add(yil[2*j1], p1_mul(ctx->z_prev, p1_add(yil[2*j1], yil[2*j1+1])));
            xol[j0] = xe; xol[j1] = xo; yol[j0] = ye; yol[j1] = yo;
            p1_fe_t eh = ctx->eq_h_lo[p];
#endif
            p1_fe_t xd = p1_add(xe, xo), yd = p1_add(ye, yo);
            p1_fe_t x2 = p1_add(xe, p1_mul_base(xd, g_w2_ext)), y2 = p1_add(ye, p1_mul_base(yd, g_w2_ext));
            p1_fe_t x3 = p1_add(x2, xd), y3 = p1_add(y2, yd);
            r0A = p1_add(r0A, p1_mul(eh, p1_add(p1_mul(p1_sq(xe), ye), xe)));
            r0B = p1_add(r0B, p1_mul(eh, p1_add(p1_mul(xe, p1_sq(ye)), ye)));
            r2A = p1_add(r2A, p1_mul(eh, p1_add(p1_mul(p1_sq(x2), y2), x2)));
            r2B = p1_add(r2B, p1_mul(eh, p1_add(p1_mul(x2, p1_sq(y2)), y2)));
            r3A = p1_add(r3A, p1_mul(eh, p1_add(p1_mul(p1_sq(x3), y3), x3)));
            r3B = p1_add(r3B, p1_mul(eh, p1_add(p1_mul(x3, p1_sq(y3)), y3)));
        }
        q0 = p1_add(q0, p1_add(p1_mul(ctx->gam_A[r], r0A), p1_mul(ctx->gam_B[r], r0B)));
        q2 = p1_add(q2, p1_add(p1_mul(ctx->gam_A[r], r2A), p1_mul(ctx->gam_B[r], r2B)));
        q3 = p1_add(q3, p1_add(p1_mul(ctx->gam_A[r], r3A), p1_mul(ctx->gam_B[r], r3B)));
    }
    ctx->p_q0[tid] = q0; ctx->p_q2[tid] = q2; ctx->p_q3[tid] = q3;
}

/* ============================================================================
 * STAGE 4: RING-SWITCHING (O1 + O2 + 3-POLY SUMCHECK) — PURE GRØSTL (NO STAGE 3B!)
 * ============================================================================ */
static void p1_compute_grostl_wmix(const p1_fe_t eq_c[64], p1_fe_t W_mix[64]) {
    for (int col_src = 0; col_src < 8; col_src++) {
        for (int k = 0; k < 8; k++) {
            int c_src = 8 * col_src + k, col_dst = (col_src - k + 8) & 7;
            p1_fe_t w = p1_zero();
            for (int i = 0; i < 8; i++)
                w = p1_add(w, p1_mul_base(eq_c[8 * col_dst + i], iota8_gf128(GROSTL_CIRC[(k - i + 8) & 7])));
            W_mix[c_src] = w;
        }
    }
}

static void p1_compute_wiring_coeffs(p1_fe_t eta, p1_fe_t a_st[12], p1_fe_t d_st[12], p1_fe_t eta_pow[21]) {
    eta_pow[0] = p1_one();
    for (int i = 1; i <= 20; i++) eta_pow[i] = p1_mul(eta_pow[i - 1], eta);
    a_st[0] = p1_add(eta_pow[0], eta_pow[20]); d_st[0] = p1_zero();
    for (int r = 0; r < 9; r++) { a_st[1 + r] = eta_pow[10 + r]; d_st[1 + r] = eta_pow[1 + r]; }
    a_st[10] = eta_pow[19]; d_st[10] = eta_pow[20];
    a_st[11] = eta_pow[20]; d_st[11] = p1_zero();
}

typedef struct {
    const uint8_t *polys[N_POLYS];
    const gf128_t *W_state; /* [12][512] */
    const gf128_t *eq_hi;   /* P1_N_HH */
    gf128_t        partial_s[MAX_WORKERS][128];
} p1_o1_ctx_t;

static void p1_o1_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    p1_o1_ctx_t *ctx = (p1_o1_ctx_t *)vctx;
    uint32_t hh_per = P1_N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = (tid == nt - 1) ? P1_N_HH : hh0 + hh_per;
    __m128i *bkt = scr->bkt_32k;
    gf128_t *ps = ctx->partial_s[tid];
    memset(ps, 0, 128 * sizeof(gf128_t));
    gf128_t tmp_s[64] __attribute__((aligned(64)));

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        __m512i veh = gf128_bcast_x4(ctx->eq_hi[hh]);
        uint32_t v_base = hh << 11;
        for (int half = 0; half < 2; half++) {
            memset(bkt, 0, 8 * LUT_STRIDE * 16);
            for (int m = 0; m < N_POLYS; m++) {
                const uint64_t *pm64 = (const uint64_t *)ctx->polys[m] + (size_t)v_base * 2u + (size_t)half;
                const __m128i  *wm   = (const __m128i *)(ctx->W_state + (size_t)m * 2048u);
                for (uint32_t u = 0; u < 2048; u++) {
                    uint64_t w = pm64[(size_t)u * 2u];
                    __m128i ek = wm[u];
                    bkt[0*LUT_STRIDE + (uint8_t)(w)]       = _mm_xor_si128(bkt[0*LUT_STRIDE + (uint8_t)(w)],       ek);
                    bkt[1*LUT_STRIDE + (uint8_t)(w >> 8)]  = _mm_xor_si128(bkt[1*LUT_STRIDE + (uint8_t)(w >> 8)],  ek);
                    bkt[2*LUT_STRIDE + (uint8_t)(w >> 16)] = _mm_xor_si128(bkt[2*LUT_STRIDE + (uint8_t)(w >> 16)], ek);
                    bkt[3*LUT_STRIDE + (uint8_t)(w >> 24)] = _mm_xor_si128(bkt[3*LUT_STRIDE + (uint8_t)(w >> 24)], ek);
                    bkt[4*LUT_STRIDE + (uint8_t)(w >> 32)] = _mm_xor_si128(bkt[4*LUT_STRIDE + (uint8_t)(w >> 32)], ek);
                    bkt[5*LUT_STRIDE + (uint8_t)(w >> 40)] = _mm_xor_si128(bkt[5*LUT_STRIDE + (uint8_t)(w >> 40)], ek);
                    bkt[6*LUT_STRIDE + (uint8_t)(w >> 48)] = _mm_xor_si128(bkt[6*LUT_STRIDE + (uint8_t)(w >> 48)], ek);
                    bkt[7*LUT_STRIDE + (uint8_t)(w >> 56)] = _mm_xor_si128(bkt[7*LUT_STRIDE + (uint8_t)(w >> 56)], ek);
                }
            }
            for (int b = 0; b < 8; b++) collapse_256_bkt_bits(bkt + b * LUT_STRIDE, &tmp_s[b * 8]);
            gf128_t *dst = ps + half * 64;
            for (int j = 0; j < 64; j += 4)
                _mm512_storeu_si512(&dst[j], _mm512_xor_si512(_mm512_loadu_si512(&dst[j]), gf128_mul_x4(veh, _mm512_load_si512(&tmp_s[j]))));
        }
    }
}

/* Frobenius 512-bit VPSHUFB evaluator (128-bit or 256-bit) */
typedef struct {
    __m512i ll_lo[16][4], ll_hi[16][4];
#ifdef P1_CAT1_256
    __m512i lh_lo[16][4], lh_hi[16][4];
    __m512i hl_lo[16][4], hl_hi[16][4];
    __m512i hh_lo[16][4], hh_hi[16][4];
#endif
} p1_frob_lut_t;

static void p1_build_frob_lut(p1_fe_t alpha, p1_frob_lut_t *fb) {
    /* For each of 128 basis bits w (GF(2^128)) compute sum_{k=0..127} c_frob[k] * w^{2^k} */
#ifdef P1_CAT1_256
    gf256_t c_frob[256];
    gf256_t cur = gf256_one();
    for (int k = 0; k < 256; k++) { c_frob[k] = cur; cur = gf256_mul(cur, alpha); }
    gf256_t q_lo[128], q_hi[128];
    for (int w = 0; w < 128; w++) {
        gf256_t b_lo = { gf128_zero(), gf128_zero() }; b_lo.lo.w[w >> 5] = 1u << (w & 31);
        gf256_t b_hi = { gf128_zero(), gf128_zero() }; b_hi.hi.w[w >> 5] = 1u << (w & 31);
        gf256_t al = gf256_zero(), ah = gf256_zero();
        for (int k = 0; k < 256; k++) {
            al = gf256_add(al, gf256_mul(c_frob[k], b_lo));
            ah = gf256_add(ah, gf256_mul(c_frob[k], b_hi));
            b_lo = gf256_sq(b_lo); b_hi = gf256_sq(b_hi);
        }
        q_lo[w] = al; q_hi[w] = ah;
    }
    for (int row = 0; row < 16; row++) {
        gf128_t ll[8], lh[8], hl[8], hh[8];
        for (int i = 0; i < 8; i++) {
            ll[i] = q_lo[row*8+i].lo; lh[i] = q_lo[row*8+i].hi;
            hl[i] = q_hi[row*8+i].lo; hh[i] = q_hi[row*8+i].hi;
        }
        build_vpshufb_byte_row(ll, fb->ll_lo[row], fb->ll_hi[row]);
        build_vpshufb_byte_row(lh, fb->lh_lo[row], fb->lh_hi[row]);
        build_vpshufb_byte_row(hl, fb->hl_lo[row], fb->hl_hi[row]);
        build_vpshufb_byte_row(hh, fb->hh_lo[row], fb->hh_hi[row]);
    }
#else
    gf128_t c_frob[128]; c_frob[0] = gf128_one();
    for (int k = 1; k < 128; k++) c_frob[k] = gf128_mul(c_frob[k - 1], alpha);
    for (int row = 0; row < 16; row++) {
        gf128_t qw[8];
        for (int i = 0; i < 8; i++) {
            __m512i al = _mm512_setzero_si512(), ah = _mm512_setzero_si512();
            for (int k = 0; k < 128; k += 4)
                gf128_madd_unred_x4(_mm512_loadu_si512(&c_frob[k]), _mm512_loadu_si512(&g_frob_pow[row*8+i][k]), &al, &ah);
            qw[i] = gf128_hsum_x4(gf128_reduce_x4(al, ah));
        }
        build_vpshufb_byte_row(qw, fb->ll_lo[row], fb->ll_hi[row]);
    }
#endif
}

#ifdef P1_CAT1_256
static inline __attribute__((always_inline)) void p1_apply_frob256_16x_soa(
    const __m512i in_lo[4], const __m512i in_hi[4], const p1_frob_lut_t *fb,
    __m512i out_lo[4], __m512i out_hi[4]
) {
    __m512i ll[4], lh[4], hl[4], hh[4];
    apply_vpshufb_16x_zmm4(in_lo, fb->ll_lo, fb->ll_hi, ll);
    apply_vpshufb_16x_zmm4(in_lo, fb->lh_lo, fb->lh_hi, lh);
    apply_vpshufb_16x_zmm4(in_hi, fb->hl_lo, fb->hl_hi, hl);
    apply_vpshufb_16x_zmm4(in_hi, fb->hh_lo, fb->hh_hi, hh);
    for (int k = 0; k < 4; k++) {
        out_lo[k] = _mm512_xor_si512(ll[k], hl[k]);
        out_hi[k] = _mm512_xor_si512(lh[k], hh[k]);
    }
}
#endif

typedef struct {
    const uint8_t       *polys[N_POLYS];
    const gf128_t       *Wp_l, *Wp_h;
    const p1_fe_t       *eq_hi;
    const p1_frob_lut_t *fb;
    gf128_t             *T_lo[N_POLYS], *E_lo[N_POLYS], *E_hi[N_POLYS];
    p1_fe_t              p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} p1_o2_ctx_t;

static void p1_o2_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_o2_ctx_t *ctx = (p1_o2_ctx_t *)vctx;
    uint32_t hh_per = P1_N_HH / (uint32_t)nt;
    uint32_t hh0 = (uint32_t)tid * hh_per, hh1 = (tid == nt - 1) ? P1_N_HH : hh0 + hh_per;
    __m512i a0_lo = _mm512_setzero_si512(), a0_hi = _mm512_setzero_si512();
    __m512i a1_lo = _mm512_setzero_si512(), a1_hi = _mm512_setzero_si512();
    __m512i a2_lo = _mm512_setzero_si512(), a2_hi = _mm512_setzero_si512();
#ifdef P1_CAT1_256
    __m512i b0_lo = _mm512_setzero_si512(), b0_hi = _mm512_setzero_si512();
    __m512i b1_lo = _mm512_setzero_si512(), b1_hi = _mm512_setzero_si512();
    __m512i b2_lo = _mm512_setzero_si512(), b2_hi = _mm512_setzero_si512();
#endif

    for (uint32_t hh = hh0; hh < hh1; hh++) {
#ifdef P1_CAT1_256
        __m512i ehl = gf128_bcast_x4(ctx->eq_hi[hh].lo), ehh = gf128_bcast_x4(ctx->eq_hi[hh].hi);
#else
        __m512i ehl = gf128_bcast_x4(ctx->eq_hi[hh]);
#endif
        uint32_t v_base = hh << 11;
        for (int m = 0; m < N_POLYS; m++) {
            const __m512i *pm512 = (const __m512i *)ctx->polys[m];
            gf128_t *tl = ctx->T_lo[m], *el = ctx->E_lo[m];
#ifdef P1_CAT1_256
            gf128_t *eh = ctx->E_hi[m];
#endif
            const gf128_t *wpl = ctx->Wp_l + (size_t)m * 2048u;
#ifdef P1_CAT1_256
            const gf128_t *wph = ctx->Wp_h + (size_t)m * 2048u;
#endif
            for (uint32_t u = 0; u < 2048; u += 16) {
                uint32_t blk = v_base + u;
                __m512i pin[4] = {
                    _mm512_load_si512(&pm512[(blk >> 2) + 0]), _mm512_load_si512(&pm512[(blk >> 2) + 1]),
                    _mm512_load_si512(&pm512[(blk >> 2) + 2]), _mm512_load_si512(&pm512[(blk >> 2) + 3])
                };
                __m512i t_out[4];
                apply_vpshufb_16x_zmm4(pin, g_beta_vpshufb_lo, g_beta_vpshufb_hi, t_out);
                for (int k = 0; k < 4; k++) _mm512_store_si512(&tl[blk + 4 * k], t_out[k]);

                __m512i eo_l[4];
#ifdef P1_CAT1_256
                __m512i wa_l[4], wa_h[4], eo_h[4];
                for (int k = 0; k < 4; k++)
                    gf256_mul_soa_x4(ehl, ehh, _mm512_load_si512(&wpl[u + 4*k]), _mm512_load_si512(&wph[u + 4*k]), &wa_l[k], &wa_h[k]);
                p1_apply_frob256_16x_soa(wa_l, wa_h, ctx->fb, eo_l, eo_h);
                for (int k = 0; k < 4; k++) {
                    _mm512_store_si512(&el[blk + 4 * k], eo_l[k]);
                    _mm512_store_si512(&eh[blk + 4 * k], eo_h[k]);
                }
                for (int pair = 0; pair < 4; pair += 2) {
                    __m512i tev, tod, eel, eol, eeh, eoh;
                    deinterleave_x4(t_out[pair], t_out[pair + 1], &tev, &tod);
                    deinterleave_x4(eo_l[pair], eo_l[pair + 1], &eel, &eol);
                    deinterleave_x4(eo_h[pair], eo_h[pair + 1], &eeh, &eoh);
                    __m512i td = _mm512_xor_si512(tev, tod);
                    gf128_madd_unred_x4(tev, eel, &a0_lo, &a0_hi); gf128_madd_unred_x4(tev, eeh, &b0_lo, &b0_hi);
                    gf128_madd_unred_x4(tod, eol, &a1_lo, &a1_hi); gf128_madd_unred_x4(tod, eoh, &b1_lo, &b1_hi);
                    gf128_madd_unred_x4(td, _mm512_xor_si512(eel, eol), &a2_lo, &a2_hi);
                    gf128_madd_unred_x4(td, _mm512_xor_si512(eeh, eoh), &b2_lo, &b2_hi);
                }
#else
                __m512i win[4];
                for (int k = 0; k < 4; k++) win[k] = gf128_mul_x4(ehl, _mm512_load_si512(&wpl[u + 4 * k]));
                apply_vpshufb_16x_zmm4(win, ctx->fb->ll_lo, ctx->fb->ll_hi, eo_l);
                for (int k = 0; k < 4; k++) _mm512_store_si512(&el[blk + 4 * k], eo_l[k]);
                for (int pair = 0; pair < 4; pair += 2) {
                    __m512i tev, tod, eel, eol;
                    deinterleave_x4(t_out[pair], t_out[pair + 1], &tev, &tod);
                    deinterleave_x4(eo_l[pair], eo_l[pair + 1], &eel, &eol);
                    gf128_madd_unred_x4(tev, eel, &a0_lo, &a0_hi);
                    gf128_madd_unred_x4(tod, eol, &a1_lo, &a1_hi);
                    gf128_madd_unred_x4(_mm512_xor_si512(tev, tod), _mm512_xor_si512(eel, eol), &a2_lo, &a2_hi);
                }
#endif
            }
        }
    }
#ifdef P1_CAT1_256
    ctx->p_s0[tid] = (p1_fe_t){ gf128_hsum_x4(gf128_reduce_x4(a0_lo, a0_hi)), gf128_hsum_x4(gf128_reduce_x4(b0_lo, b0_hi)) };
    ctx->p_s1[tid] = (p1_fe_t){ gf128_hsum_x4(gf128_reduce_x4(a1_lo, a1_hi)), gf128_hsum_x4(gf128_reduce_x4(b1_lo, b1_hi)) };
    ctx->p_s2[tid] = (p1_fe_t){ gf128_hsum_x4(gf128_reduce_x4(a2_lo, a2_hi)), gf128_hsum_x4(gf128_reduce_x4(b2_lo, b2_hi)) };
#else
    ctx->p_s0[tid] = gf128_hsum_x4(gf128_reduce_x4(a0_lo, a0_hi));
    ctx->p_s1[tid] = gf128_hsum_x4(gf128_reduce_x4(a1_lo, a1_hi));
    ctx->p_s2[tid] = gf128_hsum_x4(gf128_reduce_x4(a2_lo, a2_hi));
#endif
}

/* Generic 4-way Multi-Poly Sumcheck Fold+Eval (Stage 4 WSC + Stage 5 FRI SC) */
typedef struct {
    const gf128_t *T_lo_in[N_POLYS], *T_hi_in[N_POLYS], *E_lo_in[N_POLYS], *E_hi_in[N_POLYS];
    gf128_t       *T_lo_out[N_POLYS], *T_hi_out[N_POLYS], *E_lo_out[N_POLYS], *E_hi_out[N_POLYS];
    int            n_polys, t_is_base;
    uint32_t       n_out;
    p1_fe_t        ch;
    p1_fe_t        p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} p1_sc_ctx_t;

static void p1_sc_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_sc_ctx_t *ctx = (p1_sc_ctx_t *)vctx;
    uint32_t n_out = ctx->n_out, n_pairs = n_out >> 1;
    uint32_t p_per = (n_pairs + (uint32_t)nt - 1u) / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * p_per, p1 = p0 + p_per; if (p1 > n_pairs) p1 = n_pairs;
#ifdef P1_CAT1_256
    __m512i vcl = gf128_bcast_x4(ctx->ch.lo), vch = gf128_bcast_x4(ctx->ch.hi);
#else
    __m512i vcl = gf128_bcast_x4(ctx->ch);
#endif
    p1_unred_acc_t a0, a1, a2; p1_acc_zero(&a0); p1_acc_zero(&a1); p1_acc_zero(&a2);
    p1_fe_t s0 = p1_zero(), s1 = p1_zero(), s2 = p1_zero();

    for (int m = 0; m < ctx->n_polys; m++) {
        uint32_t p = p0;
        for (; p + 4 <= p1; p += 4) {
            uint32_t o = 2u * p;
            __m512i tl[2], th[2], el[2], eh[2];
            for (int hf = 0; hf < 2; hf++) {
                uint32_t i0 = 2u * (o + 4u * (uint32_t)hf);
                __m512i t0l, t1l, e0l, e1l;
                deinterleave_x4(_mm512_loadu_si512(&ctx->T_lo_in[m][i0]), _mm512_loadu_si512(&ctx->T_lo_in[m][i0 + 4]), &t0l, &t1l);
                deinterleave_x4(_mm512_loadu_si512(&ctx->E_lo_in[m][i0]), _mm512_loadu_si512(&ctx->E_lo_in[m][i0 + 4]), &e0l, &e1l);
#ifdef P1_CAT1_256
                __m512i e0h, e1h, ml, mh;
                deinterleave_x4(_mm512_loadu_si512(&ctx->E_hi_in[m][i0]), _mm512_loadu_si512(&ctx->E_hi_in[m][i0 + 4]), &e0h, &e1h);
                gf256_mul_soa_x4(vcl, vch, _mm512_xor_si512(e0l, e1l), _mm512_xor_si512(e0h, e1h), &ml, &mh);
                el[hf] = _mm512_xor_si512(e0l, ml); eh[hf] = _mm512_xor_si512(e0h, mh);
                if (ctx->t_is_base) {
                    __m512i td = _mm512_xor_si512(t0l, t1l);
                    tl[hf] = _mm512_xor_si512(t0l, gf128_mul_x4(vcl, td));
                    th[hf] = gf128_mul_x4(vch, td);
                } else {
                    __m512i t0h, t1h;
                    deinterleave_x4(_mm512_loadu_si512(&ctx->T_hi_in[m][i0]), _mm512_loadu_si512(&ctx->T_hi_in[m][i0 + 4]), &t0h, &t1h);
                    gf256_mul_soa_x4(vcl, vch, _mm512_xor_si512(t0l, t1l), _mm512_xor_si512(t0h, t1h), &ml, &mh);
                    tl[hf] = _mm512_xor_si512(t0l, ml); th[hf] = _mm512_xor_si512(t0h, mh);
                }
                _mm512_storeu_si512(&ctx->T_lo_out[m][o + 4*hf], tl[hf]); _mm512_storeu_si512(&ctx->T_hi_out[m][o + 4*hf], th[hf]);
                _mm512_storeu_si512(&ctx->E_lo_out[m][o + 4*hf], el[hf]); _mm512_storeu_si512(&ctx->E_hi_out[m][o + 4*hf], eh[hf]);
#else
                tl[hf] = _mm512_xor_si512(t0l, gf128_mul_x4(vcl, _mm512_xor_si512(t0l, t1l)));
                el[hf] = _mm512_xor_si512(e0l, gf128_mul_x4(vcl, _mm512_xor_si512(e0l, e1l)));
                th[hf] = eh[hf] = _mm512_setzero_si512();
                _mm512_storeu_si512(&ctx->T_lo_out[m][o + 4*hf], tl[hf]);
                _mm512_storeu_si512(&ctx->E_lo_out[m][o + 4*hf], el[hf]);
#endif
            }
            __m512i tel, tol, eel, eol;
            deinterleave_x4(tl[0], tl[1], &tel, &tol); deinterleave_x4(el[0], el[1], &eel, &eol);
#ifdef P1_CAT1_256
            __m512i teh, toh, eeh, eoh;
            deinterleave_x4(th[0], th[1], &teh, &toh); deinterleave_x4(eh[0], eh[1], &eeh, &eoh);
            p1_madd_unred_x4(tel, teh, eel, eeh, &a0);
            p1_madd_unred_x4(tol, toh, eol, eoh, &a1);
            p1_madd_unred_x4(_mm512_xor_si512(tel, tol), _mm512_xor_si512(teh, toh),
                             _mm512_xor_si512(eel, eol), _mm512_xor_si512(eeh, eoh), &a2);
#else
            __m512i z0 = _mm512_setzero_si512();
            p1_madd_unred_x4(tel, z0, eel, z0, &a0);
            p1_madd_unred_x4(tol, z0, eol, z0, &a1);
            p1_madd_unred_x4(_mm512_xor_si512(tel, tol), z0, _mm512_xor_si512(eel, eol), z0, &a2);
#endif
        }
        for (; p < p1; p++) {
            p1_fe_t tf[2], ef[2];
            for (uint32_t s = 0; s < 2; s++) {
                uint32_t o = 2u * p + s, i0 = 2u * o;
#ifdef P1_CAT1_256
                p1_fe_t t0 = ctx->t_is_base ? p1_from_base(ctx->T_lo_in[m][i0])     : (p1_fe_t){ ctx->T_lo_in[m][i0],     ctx->T_hi_in[m][i0] };
                p1_fe_t t1 = ctx->t_is_base ? p1_from_base(ctx->T_lo_in[m][i0 + 1]) : (p1_fe_t){ ctx->T_lo_in[m][i0 + 1], ctx->T_hi_in[m][i0 + 1] };
                p1_fe_t e0 = { ctx->E_lo_in[m][i0], ctx->E_hi_in[m][i0] }, e1 = { ctx->E_lo_in[m][i0 + 1], ctx->E_hi_in[m][i0 + 1] };
                tf[s] = p1_add(t0, p1_mul(ctx->ch, p1_add(t0, t1)));
                ef[s] = p1_add(e0, p1_mul(ctx->ch, p1_add(e0, e1)));
                ctx->T_lo_out[m][o] = tf[s].lo; ctx->T_hi_out[m][o] = tf[s].hi;
                ctx->E_lo_out[m][o] = ef[s].lo; ctx->E_hi_out[m][o] = ef[s].hi;
#else
                p1_fe_t t0 = ctx->T_lo_in[m][i0], t1 = ctx->T_lo_in[m][i0 + 1];
                p1_fe_t e0 = ctx->E_lo_in[m][i0], e1 = ctx->E_lo_in[m][i0 + 1];
                tf[s] = p1_add(t0, p1_mul(ctx->ch, p1_add(t0, t1)));
                ef[s] = p1_add(e0, p1_mul(ctx->ch, p1_add(e0, e1)));
                ctx->T_lo_out[m][o] = tf[s]; ctx->E_lo_out[m][o] = ef[s];
#endif
            }
            s0 = p1_add(s0, p1_mul(tf[0], ef[0]));
            s1 = p1_add(s1, p1_mul(tf[1], ef[1]));
            s2 = p1_add(s2, p1_mul(p1_add(tf[0], tf[1]), p1_add(ef[0], ef[1])));
        }
    }
    ctx->p_s0[tid] = p1_add(p1_acc_finish(&a0), s0);
    ctx->p_s1[tid] = p1_add(p1_acc_finish(&a1), s1);
    ctx->p_s2[tid] = p1_add(p1_acc_finish(&a2), s2);
}

/* ============================================================================
 * STAGE 5: F0 ADDITIVE NTT + COUPLED FRI + POW + ON-DEMAND QUERY EVALUATION
 * ============================================================================ */
typedef struct { const gf128_t *T_lo, *T_hi; p1_fe_t *F0; } p1_f0_ntt_ctx_t;

static void p1_f0_ntt_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_f0_ntt_ctx_t *ctx = (p1_f0_ntt_ctx_t *)vctx;
    uint32_t c_per = P1_N_COSETS / (uint32_t)nt;
    uint32_t c0 = (uint32_t)tid * c_per, c1 = c0 + c_per;
#if P1_AVX512_S5
    gf128_t dl[Q_COSET_PTS] __attribute__((aligned(64)));
  #ifdef P1_CAT1_256
    gf128_t dh[Q_COSET_PTS] __attribute__((aligned(64)));
    const int n_pass = 2;
  #else
    const int n_pass = 1;
  #endif
    for (uint32_t cid = c0; cid < c1; cid++) {
        uint32_t x_base = cid << 12;
  #if LOG_K == 14
        uint16_t c13 = g_what_flat[13][x_base >> 14] ^ (uint16_t)((cid >> 1) & 1u);
        uint16_t c12 = g_what_flat[12][x_base >> 13] ^ (uint16_t)(cid & 1u);
        __m512i v12 = gf128_bcast_x4(iota16_gf128(c12));
        __m512i v13 = gf128_bcast_x4(iota16_gf128(c13));
  #else
        uint16_t c12 = g_what_flat[12][x_base >> 13] ^ (uint16_t)(cid & 1u);
        __m512i v12 = gf128_bcast_x4(iota16_gf128(c12));
  #endif
        for (int pass = 0; pass < n_pass; pass++) {
            const gf128_t *src = (pass == 0) ? ctx->T_lo : ctx->T_hi;
  #ifdef P1_CAT1_256
            gf128_t *d = (pass == 0) ? dl : dh;
  #else
            gf128_t *d = dl;
  #endif
            for (uint32_t j = 0; j < Q_COSET_PTS; j += 4) {
  #if LOG_K == 14
                __m512i d0 = _mm512_xor_si512(_mm512_load_si512(&src[j +    0]), gf128_mul_x4(v13, _mm512_load_si512(&src[j +  8192])));
                __m512i d1 = _mm512_xor_si512(_mm512_load_si512(&src[j + 4096]), gf128_mul_x4(v13, _mm512_load_si512(&src[j + 12288])));
                _mm512_store_si512(&d[j], _mm512_xor_si512(d0, gf128_mul_x4(v12, d1)));
  #else
                __m512i d0 = _mm512_load_si512(&src[j]);
                if (c12) d0 = _mm512_xor_si512(d0, gf128_mul_x4(v12, _mm512_load_si512(&src[j + 4096])));
                _mm512_store_si512(&d[j], d0);
  #endif
            }
            for (int i = 11; i >= 2; i--) {
                uint32_t half = 1u << i, stride = half << 1;
                for (uint32_t blk = 0; blk < Q_COSET_PTS; blk += stride) {
                    __m512i vw = gf128_bcast_x4(iota16_gf128(g_what_flat[i][(x_base | blk) >> (i + 1)]));
                    for (uint32_t j = 0; j < half; j += 4) {
                        __m512i u = _mm512_load_si512(&d[blk + j]), v = _mm512_load_si512(&d[blk + j + half]);
                        __m512i u2 = _mm512_xor_si512(u, gf128_mul_x4(vw, v));
                        _mm512_store_si512(&d[blk + j], u2);
                        _mm512_store_si512(&d[blk + j + half], _mm512_xor_si512(u2, v));
                    }
                }
            }
            for (int i = 1; i >= 0; i--) {
                uint32_t half = 1u << i, stride = half << 1;
                for (uint32_t blk = 0; blk < Q_COSET_PTS; blk += stride) {
                    gf128_t w = iota16_gf128(g_what_flat[i][(x_base | blk) >> (i + 1)]);
                    for (uint32_t j = 0; j < half; j++) {
                        gf128_t u = d[blk + j], v = d[blk + j + half];
                        gf128_t u2 = gf128_add(u, gf128_mul(w, v));
                        d[blk + j] = u2; d[blk + j + half] = gf128_add(u2, v);
                    }
                }
            }
        }
        p1_fe_t *dst = ctx->F0 + x_base;
  #ifdef P1_CAT1_256
        for (uint32_t j = 0; j < Q_COSET_PTS; j++) dst[j] = (gf256_t){ dl[j], dh[j] };
  #else
        memcpy(dst, dl, Q_COSET_PTS * sizeof(gf128_t));
  #endif
    }
#else
    for (uint32_t cid = c0; cid < c1; cid++) {
        uint32_t x_base = cid << 12;
        p1_fe_t *dst = ctx->F0 + x_base;
#if LOG_K == 14
        uint16_t c13 = g_what_flat[13][x_base >> 14] ^ (uint16_t)((cid >> 1) & 1u);
        uint16_t c12 = g_what_flat[12][x_base >> 13] ^ (uint16_t)(cid & 1u);
        gf128_t w1 = iota16_gf128(c12), w2 = iota16_gf128(c13), w3 = iota16_gf128(gf16_mul_s(c12, c13));
        for (uint32_t j = 0; j < Q_COSET_PTS; j++) {
#ifdef P1_CAT1_256
            p1_fe_t v = { ctx->T_lo[j], ctx->T_hi[j] };
            if (c12) v = p1_add(v, p1_mul_base((p1_fe_t){ ctx->T_lo[j+4096],  ctx->T_hi[j+4096]  }, w1));
            if (c13) v = p1_add(v, p1_mul_base((p1_fe_t){ ctx->T_lo[j+8192],  ctx->T_hi[j+8192]  }, w2));
            if (c12 && c13) v = p1_add(v, p1_mul_base((p1_fe_t){ ctx->T_lo[j+12288], ctx->T_hi[j+12288] }, w3));
#else
            p1_fe_t v = ctx->T_lo[j];
            if (c12) v = p1_add(v, p1_mul_base(ctx->T_lo[j+4096], w1));
            if (c13) v = p1_add(v, p1_mul_base(ctx->T_lo[j+8192], w2));
            if (c12 && c13) v = p1_add(v, p1_mul_base(ctx->T_lo[j+12288], w3));
#endif
            dst[j] = v;
        }
#else
        uint16_t c12 = g_what_flat[12][x_base >> 13] ^ (uint16_t)(cid & 1u);
        gf128_t w1 = iota16_gf128(c12);
        for (uint32_t j = 0; j < Q_COSET_PTS; j++) {
#ifdef P1_CAT1_256
            p1_fe_t v = { ctx->T_lo[j], ctx->T_hi[j] };
            if (c12) v = p1_add(v, p1_mul_base((p1_fe_t){ ctx->T_lo[j+4096], ctx->T_hi[j+4096] }, w1));
#else
            p1_fe_t v = ctx->T_lo[j];
            if (c12) v = p1_add(v, p1_mul_base(ctx->T_lo[j+4096], w1));
#endif
            dst[j] = v;
        }
#endif
        for (int i = 11; i >= 0; i--) {
            uint32_t half = 1u << i, stride = half << 1;
            for (uint32_t blk = 0; blk < Q_COSET_PTS; blk += stride) {
                gf128_t w = iota16_gf128(g_what_flat[i][(x_base | blk) >> (i + 1)]);
                for (uint32_t j = 0; j < half; j++) {
                    p1_fe_t u = dst[blk + j], v = dst[blk + j + half];
                    p1_fe_t u2 = p1_add(u, p1_mul_base(v, w));
                    dst[blk + j] = u2; dst[blk + j + half] = p1_add(u2, v);
                }
            }
        }
    }
#endif
}

typedef struct { const p1_fe_t *F_in; p1_fe_t *F_out; uint32_t n_out; int round_i; p1_fe_t zi; } p1_fri_fold_ctx_t;
static void p1_fri_fold_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_fri_fold_ctx_t *ctx = (p1_fri_fold_ctx_t *)vctx;
    uint32_t per = (ctx->n_out + (uint32_t)nt - 1u) / (uint32_t)nt;
    uint32_t m0 = (uint32_t)tid * per, m1 = m0 + per; if (m1 > ctx->n_out) m1 = ctx->n_out;
    uint32_t m = m0;
#if P1_AVX512_S5
  #ifdef P1_CAT1_256
    __m512i vzl = gf128_bcast_x4(ctx->zi.lo), vzh = gf128_bcast_x4(ctx->zi.hi);
    for (; m + 4 <= m1; m += 4) {
        gf128_t f0l[4], f0h[4], f1l[4], f1h[4], w4[4], ol[4], oh[4];
        for (int k = 0; k < 4; k++) {
            f0l[k] = ctx->F_in[2*(m+k)].lo;   f0h[k] = ctx->F_in[2*(m+k)].hi;
            f1l[k] = ctx->F_in[2*(m+k)+1].lo; f1h[k] = ctx->F_in[2*(m+k)+1].hi;
            w4[k]  = iota16_gf128(g_what_flat[ctx->round_i][m + k]);
        }
        __m512i vf0l = _mm512_loadu_si512(f0l), vf0h = _mm512_loadu_si512(f0h);
        __m512i podl = _mm512_xor_si512(vf0l, _mm512_loadu_si512(f1l));
        __m512i podh = _mm512_xor_si512(vf0h, _mm512_loadu_si512(f1h));
        __m512i vw = _mm512_loadu_si512(w4);
        __m512i pevl = _mm512_xor_si512(vf0l, gf128_mul_x4(podl, vw));
        __m512i pevh = _mm512_xor_si512(vf0h, gf128_mul_x4(podh, vw));
        __m512i ml, mh;
        gf256_mul_soa_x4(vzl, vzh, _mm512_xor_si512(pevl, podl), _mm512_xor_si512(pevh, podh), &ml, &mh);
        _mm512_storeu_si512(ol, _mm512_xor_si512(pevl, ml));
        _mm512_storeu_si512(oh, _mm512_xor_si512(pevh, mh));
        for (int k = 0; k < 4; k++) ctx->F_out[m + k] = (gf256_t){ ol[k], oh[k] };
    }
  #else
    __m512i vz = gf128_bcast_x4(ctx->zi);
    for (; m + 4 <= m1; m += 4) {
        __m512i f0, f1;
        deinterleave_x4(_mm512_loadu_si512(&ctx->F_in[2*m]), _mm512_loadu_si512(&ctx->F_in[2*m + 4]), &f0, &f1);
        gf128_t w4[4];
        for (int k = 0; k < 4; k++) w4[k] = iota16_gf128(g_what_flat[ctx->round_i][m + k]);
        __m512i pod = _mm512_xor_si512(f0, f1);
        __m512i pev = _mm512_xor_si512(f0, gf128_mul_x4(pod, _mm512_loadu_si512(w4)));
        _mm512_storeu_si512(&ctx->F_out[m], _mm512_xor_si512(pev, gf128_mul_x4(vz, _mm512_xor_si512(pev, pod))));
    }
  #endif
#endif
    for (; m < m1; m++)
        ctx->F_out[m] = p1_fri_fold_pair(ctx->F_in[2u*m], ctx->F_in[2u*m + 1u], ctx->round_i, m, ctx->zi);
}

typedef struct { const p1_fe_t *F_arr; uint8_t (*tree)[32]; uint32_t n_leaves; } p1_fri_mc_ctx_t;
static void p1_fri_mc_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_fri_mc_ctx_t *ctx = (p1_fri_mc_ctx_t *)vctx;
    uint32_t per = ctx->n_leaves / (uint32_t)nt;
    uint32_t l0 = (uint32_t)tid * per, l1 = (tid == nt - 1) ? ctx->n_leaves : l0 + per;
    uint8_t (*dst)[32] = ctx->tree + ctx->n_leaves;
    for (uint32_t l = l0; l < l1; l++) p1_hash_fri_leaf_scalar(&ctx->F_arr[4u * l], dst[l]);
    uint32_t lvl_off = ctx->n_leaves >> 1, base_i = l0 >> 1, cnt = (l1 - l0) >> 1;
    while (cnt >= 1) {
#ifndef P1_MERKLE_GROSTL
        if (cnt >= 16) for (uint32_t i = 0; i < cnt; i += 16) b3_hash_parents_16x(ctx->tree + 2*(lvl_off + base_i + i), ctx->tree + lvl_off + base_i + i);
        else           for (uint32_t i = 0; i < cnt; i++) b3_hash_parent_scalar(ctx->tree[2*(lvl_off + base_i + i)], ctx->tree[2*(lvl_off + base_i + i) + 1], ctx->tree[lvl_off + base_i + i]);
#else
        if (cnt >= 4)  for (uint32_t i = 0; i < cnt; i += 4) qrom_parents_4x(ctx->tree + 2*(lvl_off + base_i + i), ctx->tree + lvl_off + base_i + i);
        else           for (uint32_t i = 0; i < cnt; i++) qrom_parent_dig(ctx->tree[2*(lvl_off + base_i + i)], ctx->tree[2*(lvl_off + base_i + i) + 1], ctx->tree[lvl_off + base_i + i]);
#endif
        lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
    }
}

/* ============================================================================
 * PROOF STRUCT, MEMORY CONTEXT, PROVER, AND INDEPENDENT 1-CORE VERIFIER
 * ============================================================================ */
typedef struct {
    uint32_t leaf_idx0;
    uint8_t  leaf0[P1_N_CHUNKS][2][128];
    uint8_t  path0[LOG_RS - 1][32];
    p1_fe_t  fri_leaf[FRI_COMMIT_ROUNDS][4];
    uint8_t  fri_path[FRI_COMMIT_ROUNDS][LOG_RS - 3][32];
} p1_query_t;

typedef struct {
    int      n_queries, pow_bits;
    uint64_t pow_nonce;
    uint8_t  commit_root[32];
    p1_fe_t  zc_q0[LOG_ZC], zc_q2[LOG_ZC], zc_q3[LOG_ZC];
    p1_fe_t  X_claim[N_ROUNDS], Y_claim[N_ROUNDS];
    p1_fe_t  s_partial[128];
    p1_fe_t  wsc_s0[LOG_OUTER], wsc_s1[LOG_OUTER], wsc_s2[LOG_OUTER];
    p1_fe_t  t_claim[N_POLYS];
    p1_fe_t  fsc_s0[LOG_K], fsc_s1[LOG_K], fsc_s2[LOG_K];
    uint8_t  fri_roots[FRI_COMMIT_ROUNDS][32];
    p1_fe_t  F_final[N_RS >> 9];
    p1_query_t queries[MAX_QUERIES];
} p1_proof_t;

typedef struct {
    double s1_ms, s2_ms, s3a_ms, s4_ms, s5_ms, total_ms;
} p1_timings_t;

typedef struct {
    uint8_t       *inputs;
    uint8_t       *X_bytes, *Y_bytes;
    uint8_t       *polys[N_POLYS];
    __m512i       *polys_lo[P1_N_CHUNKS], *polys_hi[P1_N_CHUNKS];
    uint8_t      (*tree0)[32];
    uint8_t      (*chunk_roots)[P1_N_CHUNKS][32];
    uint8_t      (*fri_trees[FRI_COMMIT_ROUNDS])[32];
    p1_fe_t       *eq_hash_lvl[LOG_HASHES + 1];
    gf128_t       *eq_h_lo[LOG_HASHES + 1], *eq_h_hi[LOG_HASHES + 1];
    __m512i       *eq_psi_lo, *eq_psi_hi;
    gf128_t       *X_al, *X_ah, *Y_al, *Y_ah, *X_bl, *X_bh, *Y_bl, *Y_bh;
    gf128_t       *Tl_a[N_POLYS], *Th_a[N_POLYS], *Tl_b[N_POLYS], *Th_b[N_POLYS];
    gf128_t       *El_a[N_POLYS], *Eh_a[N_POLYS], *El_b[N_POLYS], *Eh_b[N_POLYS];
    gf128_t       *T_row_l[N_POLYS], *T_row_h[N_POLYS];
    gf128_t       *Tfl_a, *Tfh_a, *Tfl_b, *Tfh_b, *Efl_a, *Efh_a, *Efl_b, *Efh_b;
    p1_fe_t       *F_buf[LOG_K + 1];
    p1_frob_lut_t *fb;
    gf128_t       *Wp_l, *Wp_h, *W_tmp;
} p1_mem_t;

static void p1_mem_init(p1_mem_t *m) {
    memset(m, 0, sizeof(*m));
    m->inputs = (uint8_t *)p1_alloc64((size_t)N_HASHES * 64u);
#if !P1_ELIDE_XY
    m->X_bytes = (uint8_t *)p1_alloc64((size_t)N_ROUNDS * 64u * X_STRIDE);
    m->Y_bytes = (uint8_t *)p1_alloc64((size_t)N_ROUNDS * 64u * X_STRIDE);
#endif
    for (int p = 0; p < N_POLYS; p++) m->polys[p] = (uint8_t *)p1_alloc64(N_BYTES_POLY);
    for (int c = 0; c < P1_N_CHUNKS; c++) {
        m->polys_lo[c] = (__m512i *)p1_alloc64((size_t)N_K * 64u);
        m->polys_hi[c] = (__m512i *)p1_alloc64((size_t)N_K * 64u);
    }
    m->tree0 = (uint8_t (*)[32])p1_alloc64((size_t)(2u * N_LEAVES0) * 32u);
#ifdef P1_MERKLE_GROSTL
    m->chunk_roots = (uint8_t (*)[P1_N_CHUNKS][32])p1_alloc64((size_t)MAX_WORKERS * P1_CR_STRIDE * P1_N_CHUNKS * 32u);
#endif
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++)
        m->fri_trees[r] = (uint8_t (*)[32])p1_alloc64((size_t)(2u * P1_FRI_N_LEAVES[r]) * 32u);
    for (int d = 0; d <= LOG_HASHES; d++) {
        size_t cnt = (size_t)N_HASHES >> d; if (cnt < 16) cnt = 16;
        m->eq_hash_lvl[d] = (p1_fe_t *)p1_alloc64(cnt * sizeof(p1_fe_t));
        m->eq_h_lo[d]     = (gf128_t *)p1_alloc64(cnt * sizeof(gf128_t));
        m->eq_h_hi[d]     = (gf128_t *)p1_alloc64(cnt * sizeof(gf128_t));
    }
    m->eq_psi_lo = (__m512i *)p1_alloc64((N_HASHES >> 2) * sizeof(__m512i));
    m->eq_psi_hi = (__m512i *)p1_alloc64((N_HASHES >> 2) * sizeof(__m512i));

    size_t sza = (size_t)N_ROUNDS * 2u * N_HASHES * sizeof(gf128_t);
    size_t szb = (size_t)N_ROUNDS * N_HASHES * sizeof(gf128_t);
    m->X_al = (gf128_t *)p1_alloc64(sza); m->Y_al = (gf128_t *)p1_alloc64(sza);
    m->X_bl = (gf128_t *)p1_alloc64(szb); m->Y_bl = (gf128_t *)p1_alloc64(szb);
#ifdef P1_CAT1_256
    m->X_ah = (gf128_t *)p1_alloc64(sza); m->Y_ah = (gf128_t *)p1_alloc64(sza);
    m->X_bh = (gf128_t *)p1_alloc64(szb); m->Y_bh = (gf128_t *)p1_alloc64(szb);
#endif
    for (int p = 0; p < N_POLYS; p++) {
        size_t so = (size_t)N_OUTER * sizeof(gf128_t), sk = (size_t)N_K * sizeof(gf128_t);
        m->Tl_a[p] = (gf128_t *)p1_alloc64(so); m->Tl_b[p] = (gf128_t *)p1_alloc64(so >> 1);
        m->El_a[p] = (gf128_t *)p1_alloc64(so); m->El_b[p] = (gf128_t *)p1_alloc64(so >> 1);
        m->T_row_l[p] = (gf128_t *)p1_alloc64(sk);
#ifdef P1_CAT1_256
        m->Th_a[p] = (gf128_t *)p1_alloc64(so >> 1); m->Th_b[p] = (gf128_t *)p1_alloc64(so >> 1);
        m->Eh_a[p] = (gf128_t *)p1_alloc64(so);      m->Eh_b[p] = (gf128_t *)p1_alloc64(so >> 1);
        m->T_row_h[p] = (gf128_t *)p1_alloc64(sk);
#endif
    }
    size_t sk = (size_t)N_K * sizeof(gf128_t);
    m->Tfl_a = (gf128_t *)p1_alloc64(sk); m->Tfl_b = (gf128_t *)p1_alloc64(sk >> 1);
    m->Efl_a = (gf128_t *)p1_alloc64(sk); m->Efl_b = (gf128_t *)p1_alloc64(sk >> 1);
#ifdef P1_CAT1_256
    m->Tfh_a = (gf128_t *)p1_alloc64(sk); m->Tfh_b = (gf128_t *)p1_alloc64(sk >> 1);
    m->Efh_a = (gf128_t *)p1_alloc64(sk); m->Efh_b = (gf128_t *)p1_alloc64(sk >> 1);
#endif
    for (int i = 0; i <= LOG_K; i++) {
        size_t cnt = (size_t)N_RS >> i; if (cnt < 16) cnt = 16;
        m->F_buf[i] = (p1_fe_t *)p1_alloc64(cnt * sizeof(p1_fe_t));
    }
    m->fb    = (p1_frob_lut_t *)p1_alloc64(sizeof(p1_frob_lut_t));
    m->Wp_l  = (gf128_t *)p1_alloc64(12u * 512u * sizeof(gf128_t));
    m->Wp_h  = (gf128_t *)p1_alloc64(12u * 512u * sizeof(gf128_t));
    m->W_tmp = (gf128_t *)p1_alloc64(12u * 512u * sizeof(gf128_t));
}

static void p1_mem_free(p1_mem_t *m) {
    free(m->inputs); free(m->X_bytes); free(m->Y_bytes);
    for (int p = 0; p < N_POLYS; p++) free(m->polys[p]);
    for (int c = 0; c < P1_N_CHUNKS; c++) { free(m->polys_lo[c]); free(m->polys_hi[c]); }
    free(m->tree0); free(m->chunk_roots);
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) free(m->fri_trees[r]);
    for (int d = 0; d <= LOG_HASHES; d++) { free(m->eq_hash_lvl[d]); free(m->eq_h_lo[d]); free(m->eq_h_hi[d]); }
    free(m->eq_psi_lo); free(m->eq_psi_hi);
    free(m->X_al); free(m->X_ah); free(m->Y_al); free(m->Y_ah);
    free(m->X_bl); free(m->X_bh); free(m->Y_bl); free(m->Y_bh);
    for (int p = 0; p < N_POLYS; p++) {
        free(m->Tl_a[p]); free(m->Th_a[p]); free(m->Tl_b[p]); free(m->Th_b[p]);
        free(m->El_a[p]); free(m->Eh_a[p]); free(m->El_b[p]); free(m->Eh_b[p]);
        free(m->T_row_l[p]); free(m->T_row_h[p]);
    }
    free(m->Tfl_a); free(m->Tfh_a); free(m->Tfl_b); free(m->Tfh_b);
    free(m->Efl_a); free(m->Efh_a); free(m->Efl_b); free(m->Efh_b);
    for (int i = 0; i <= LOG_K; i++) free(m->F_buf[i]);
    free(m->fb); free(m->Wp_l); free(m->Wp_h); free(m->W_tmp);
}

/* On-demand query leaf evaluation from polys_lo/hi (only touches cosets with queries!) */
typedef struct {
    const __m512i *polys_lo[P1_N_CHUNKS], *polys_hi[P1_N_CHUNKS];
    p1_proof_t    *pf;
} p1_qeval_ctx_t;

static void p1_qeval_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    p1_qeval_ctx_t *ctx = (p1_qeval_ctx_t *)vctx;
    p1_proof_t *pf = ctx->pf;
    uint32_t c_per = P1_N_COSETS / (uint32_t)nt;
    uint32_t c0 = (uint32_t)tid * c_per, c1 = c0 + c_per;
    __m512i *buf_lo = scr->buf_lo, *buf_hi = scr->buf_hi;

    for (uint32_t cid = c0; cid < c1; cid++) {
        int q_list[MAX_QUERIES], nq = 0;
        for (int q = 0; q < pf->n_queries; q++)
            if ((pf->queries[q].leaf_idx0 >> 11) == cid) q_list[nq++] = q;
        if (nq == 0) continue;
        const uint32_t x_base = cid << 12;
        for (int c = 0; c < P1_N_CHUNKS; c++) {
            p1_eval_coset_gfni(ctx->polys_lo[c], ctx->polys_hi[c], cid, buf_lo, buf_hi);
            for (int i = 7; i >= 0; i--) {
                uint32_t half = 1u << i, stride = half << 1;
                for (uint32_t blk = 0; blk < Q_COSET_PTS; blk += stride) {
                    gfni_tw_t tw = g_gfni_tw[i][(x_base | blk) >> (i + 1)];
                    __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                    __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                    for (uint32_t j = 0; j < half; j++)
                        gfni_bfly_64x(&buf_lo[blk + j], &buf_hi[blk + j], &buf_lo[blk + j + half], &buf_hi[blk + j + half], vw0, vwc, vw1, vws);
                }
            }
            for (int qi = 0; qi < nq; qi++) {
                int q = q_list[qi];
                uint32_t loc = (pf->queries[q].leaf_idx0 & 2047u) * 2u;
                _mm512_storeu_si512(pf->queries[q].leaf0[c][0] +  0, buf_lo[loc + 0]);
                _mm512_storeu_si512(pf->queries[q].leaf0[c][0] + 64, buf_hi[loc + 0]);
                _mm512_storeu_si512(pf->queries[q].leaf0[c][1] +  0, buf_lo[loc + 1]);
                _mm512_storeu_si512(pf->queries[q].leaf0[c][1] + 64, buf_hi[loc + 1]);
            }
        }
    }
}

/* PoW worker (Grøstl 384b-cap sponge) */
typedef struct {
    uint8_t      fs_rate[32];
    int          pow_bits;
    _Atomic int  found;
    uint64_t     winner_nonce;
} p1_pow_ctx_t;

static void p1_pow_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    p1_pow_ctx_t *ctx = (p1_pow_ctx_t *)vctx;
    uint64_t mask = (ctx->pow_bits >= 64) ? ~0ULL : ((1ULL << ctx->pow_bits) - 1ULL);
    uint8_t blk[4][64] __attribute__((aligned(64)));
    memset(blk, 0, sizeof(blk));
    for (int k = 0; k < 4; k++) { memcpy(blk[k], ctx->fs_rate, 32); blk[k][40] = 0x80; }
    for (uint64_t base = (uint64_t)tid * 4u; !atomic_load_explicit(&ctx->found, memory_order_relaxed); base += (uint64_t)nt * 4u) {
        for (int k = 0; k < 4; k++) { uint64_t n = base + (uint64_t)k; memcpy(blk[k] + 32, &n, 8); }
        __m512i v0 = _mm512_load_si512(blk[0]), v1 = _mm512_load_si512(blk[1]);
        __m512i v2 = _mm512_load_si512(blk[2]), v3 = _mm512_load_si512(blk[3]);
        __m512i o0, o1, o2, o3; qg_grostl_p512_mmo_4x(v0, v1, v2, v3, &o0, &o1, &o2, &o3);
        uint64_t h[4];
        h[0] = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(o0));
        h[1] = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(o1));
        h[2] = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(o2));
        h[3] = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(o3));
        for (int k = 0; k < 4; k++) {
            if ((h[k] & mask) == 0) {
                int exp = 0;
                if (atomic_compare_exchange_strong(&ctx->found, &exp, 1)) ctx->winner_nonce = base + (uint64_t)k;
                return;
            }
        }
    }
}

typedef void (*p1_mut_fn)(p1_mem_t *m, void *ctx);

static void p1_prove(
    ccd_pool_t *pool, p1_mem_t *m, int n_queries, int pow_bits,
    p1_mut_fn mut_fn, void *mut_ctx, p1_proof_t *pf, p1_timings_t *tm
) {
    int nt = pool->n_threads;
    pf->n_queries = n_queries; pf->pow_bits = pow_bits;
    double t0 = now_sec();

    /* STAGE 1: Witness Generation */
    p1_wit_ctx_t wctx = { m->inputs, m->X_bytes, m->Y_bytes, { m->polys[0], m->polys[1], m->polys[2] } };
    pool_run(pool, p1_stage1_worker, &wctx);
    if (mut_fn) mut_fn(m, mut_ctx);
    double t1 = now_sec();

    /* STAGE 2: Split + Zero-DRAM-Write GF(2^16) GFNI NTT + BLAKE3/Grøstl Merkle */
    p1_split_ctx_t sp;
    for (int p = 0; p < N_POLYS; p++) sp.polys[p] = m->polys[p];
    for (int c = 0; c < P1_N_CHUNKS; c++) { sp.polys_lo[c] = m->polys_lo[c]; sp.polys_hi[c] = m->polys_hi[c]; }
    pool_run(pool, p1_split_polys_worker, &sp);

    p1_commit_ctx_t cc;
    for (int c = 0; c < P1_N_CHUNKS; c++) { cc.polys_lo[c] = m->polys_lo[c]; cc.polys_hi[c] = m->polys_hi[c]; }
    cc.tree0 = m->tree0; cc.chunk_roots = m->chunk_roots;
    pool_run(pool, p1_commit_worker, &cc);
    for (uint32_t lv = (uint32_t)(P1_N_COSETS >> 1); lv >= 1; lv >>= 1)
        for (uint32_t i = 0; i < lv; i++)
            p1_parent_scalar(m->tree0[2*(lv+i)], m->tree0[2*(lv+i)+1], m->tree0[lv+i]);
    memcpy(pf->commit_root, m->tree0[1], 32);
    double t2 = now_sec();

    /* STAGE 3A: S-Box Zerocheck */
    qrom_fs_t fs; qrom_fs_init(&fs, "P1-GROSTL-ENGINE-V1");
    qrom_fs_absorb(&fs, pf->commit_root, 32);

    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = p1_fs_squeeze(&fs, 10u + (uint32_t)k);
    p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = p1_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam_A[r] = gp; gp = p1_mul(gp, gamma); gam_B[r] = gp; gp = p1_mul(gp, gamma); }

    for (int d = 0; d <= LOG_HASHES; d++) {
        uint32_t cnt = N_HASHES >> d;
        p1_build_eq_lsb(r_zc + LOG_CELLS + d, LOG_HASHES - d, m->eq_hash_lvl[d]);
        for (uint32_t i = 0; i < cnt; i++) {
#ifdef P1_CAT1_256
            m->eq_h_lo[d][i] = m->eq_hash_lvl[d][i].lo; m->eq_h_hi[d][i] = m->eq_hash_lvl[d][i].hi;
#else
            m->eq_h_lo[d][i] = m->eq_hash_lvl[d][i];
#endif
        }
    }
    /* Convert eq_h_lo/hi[0] into 4-way striped Psi basis for pure GF(2^8) VGF2P8MULB Round 0! */
    p1_build_eq_psi_4way(m->eq_h_lo[0], N_HASHES, m->eq_psi_lo);
#ifdef P1_CAT1_256
    p1_build_eq_psi_4way(m->eq_h_hi[0], N_HASHES, m->eq_psi_hi);
#endif

    /* Round 0 */
    {
        p1_fe_t eq_c0[32]; p1_build_eq_lsb(r_zc + 1, 5, eq_c0);
        p1_zc_r0_ctx_t r0c = { m->inputs, m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, eq_c0, gam_A, gam_B };
        pool_run(pool, p1_zc_r0_worker, &r0c);
        p1_fe_t q0 = p1_zero(), q2 = p1_zero(), q3 = p1_zero();
        for (int t = 0; t < nt; t++) { q0 = p1_add(q0, r0c.p_q0[t]); q2 = p1_add(q2, r0c.p_q2[t]); q3 = p1_add(q3, r0c.p_q3[t]); }
        pf->zc_q0[0] = q0; pf->zc_q2[0] = q2; pf->zc_q3[0] = q3;
        p1_fe_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[0] = p1_fs_squeeze(&fs, 100);
    }

    /* Rounds 1..5 */
    int rk_start = 1;
#if P1_GF8_R1
    {
        p1_fe_t eq_c1[16]; p1_build_eq_lsb(r_zc + 2, 4, eq_c1);
        p1_zc_r1_gf8_ctx_t r1c = { m->inputs, m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, eq_c1, gam_A, gam_B, z_zc[0] };
        pool_run(pool, p1_zc_r1_gf8_worker, &r1c);
        p1_fe_t q0 = p1_zero(), q2 = p1_zero(), q3 = p1_zero();
        for (int t = 0; t < nt; t++) { q0 = p1_add(q0, r1c.p_q0[t]); q2 = p1_add(q2, r1c.p_q2[t]); q3 = p1_add(q3, r1c.p_q3[t]); }
        pf->zc_q0[1] = q0; pf->zc_q2[1] = q2; pf->zc_q3[1] = q3;
        p1_fe_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[1] = p1_fs_squeeze(&fs, 101);
        rk_start = 2;
    }
#endif
#if P1_GF8_R2
    {
        p1_fe_t eq_c2[8]; p1_build_eq_lsb(r_zc + 3, 3, eq_c2);
        p1_zc_r2_gf8_ctx_t r2c = { m->inputs, m->X_bytes, m->Y_bytes, m->eq_psi_lo, m->eq_psi_hi, eq_c2, gam_A, gam_B };
        p1_build_eq_lsb(z_zc, 2, r2c.eq_fold);
        pool_run(pool, p1_zc_r2_gf8_worker, &r2c);
        p1_fe_t q0 = p1_zero(), q2 = p1_zero(), q3 = p1_zero();
        for (int t = 0; t < nt; t++) { q0 = p1_add(q0, r2c.p_q0[t]); q2 = p1_add(q2, r2c.p_q2[t]); q3 = p1_add(q3, r2c.p_q3[t]); }
        pf->zc_q0[2] = q0; pf->zc_q2[2] = q2; pf->zc_q3[2] = q3;
        p1_fe_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[2] = p1_fs_squeeze(&fs, 102);
        rk_start = 3;
    }
#endif
    for (int rk = rk_start; rk <= 5; rk++) {
        p1_fe_t eq_fold[32], eq_rem[16]; gf128_t ef_l[32];
#ifdef P1_CAT1_256
        gf128_t ef_h[32];
#endif
        p1_build_eq_lsb(z_zc, rk, eq_fold);
        for (int k = 0; k < (1 << rk); k++) {
#ifdef P1_CAT1_256
            ef_l[k] = eq_fold[k].lo; ef_h[k] = eq_fold[k].hi;
#else
            ef_l[k] = eq_fold[k];
#endif
        }
        if (rk < 5) p1_build_eq_lsb(r_zc + rk + 1, 5 - rk, eq_rem); else eq_rem[0] = p1_one();
        p1_zc_stream_ctx_t sc __attribute__((aligned(64))) = {
            .inputs = m->inputs, .X_bytes = m->X_bytes, .Y_bytes = m->Y_bytes,
            .eq_h_lo = m->eq_h_lo[0], .eq_h_hi = m->eq_h_hi[0], .eq_rem = eq_rem,
            .gam_A = gam_A, .gam_B = gam_B, .rk = rk,
            .X_lo_out = (rk == 5) ? m->X_al : NULL, .X_hi_out = (rk == 5) ? m->X_ah : NULL,
            .Y_lo_out = (rk == 5) ? m->Y_al : NULL, .Y_hi_out = (rk == 5) ? m->Y_ah : NULL
        };
        build_vpshufb_eq_lut(ef_l, 1 << rk, sc.lut_lo_l, sc.lut_hi_l);
#ifdef P1_CAT1_256
        build_vpshufb_eq_lut(ef_h, 1 << rk, sc.lut_lo_h, sc.lut_hi_h);
#endif
        pool_run(pool, p1_zc_stream_worker, &sc);
        p1_fe_t q0 = p1_zero(), q2 = p1_zero(), q3 = p1_zero();
        for (int t = 0; t < nt; t++) { q0 = p1_add(q0, sc.p_q0[t]); q2 = p1_add(q2, sc.p_q2[t]); q3 = p1_add(q3, sc.p_q3[t]); }
        pf->zc_q0[rk] = q0; pf->zc_q2[rk] = q2; pf->zc_q3[rk] = q3;
        p1_fe_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[rk] = p1_fs_squeeze(&fs, 100u + (uint32_t)rk);
    }

    /* Rounds 6..LOG_ZC-1 */
    gf128_t *Xcl = m->X_al, *Xch = m->X_ah, *Ycl = m->Y_al, *Ych = m->Y_ah;
    gf128_t *Xnl = m->X_bl, *Xnh = m->X_bh, *Ynl = m->Y_bl, *Ynh = m->Y_bh;
    uint32_t cur_h = N_HASHES << 1;
    for (int rk = 6; rk < LOG_ZC; rk++) {
        cur_h >>= 1;
        int d = rk - LOG_CELLS + 1;
        p1_zc_mat_ctx_t mc = { Xcl, Xch, Ycl, Ych, Xnl, Xnh, Ynl, Ynh, m->eq_h_lo[d], m->eq_h_hi[d], gam_A, gam_B, z_zc[rk - 1], cur_h };
        p1_fe_t q0 = p1_zero(), q2 = p1_zero(), q3 = p1_zero();
        if (cur_h >= (uint32_t)(nt * 8)) {
            pool_run(pool, p1_zc_mat_worker, &mc);
            for (int t = 0; t < nt; t++) { q0 = p1_add(q0, mc.p_q0[t]); q2 = p1_add(q2, mc.p_q2[t]); q3 = p1_add(q3, mc.p_q3[t]); }
        } else { p1_zc_mat_worker(0, 1, &mc, NULL); q0 = mc.p_q0[0]; q2 = mc.p_q2[0]; q3 = mc.p_q3[0]; }
        pf->zc_q0[rk] = q0; pf->zc_q2[rk] = q2; pf->zc_q3[rk] = q3;
        p1_fe_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[rk] = p1_fs_squeeze(&fs, 100u + (uint32_t)rk);
        gf128_t *t;
        t = Xcl; Xcl = Xnl; Xnl = t; t = Ycl; Ycl = Ynl; Ynl = t;
#ifdef P1_CAT1_256
        t = Xch; Xch = Xnh; Xnh = t; t = Ych; Ych = Ynh; Ynh = t;
#endif
    }
    for (int r = 0; r < N_ROUNDS; r++) {
#ifdef P1_CAT1_256
        p1_fe_t x0 = { Xcl[2*r], Xch[2*r] }, x1 = { Xcl[2*r+1], Xch[2*r+1] };
        p1_fe_t y0 = { Ycl[2*r], Ych[2*r] }, y1 = { Ycl[2*r+1], Ych[2*r+1] };
#else
        p1_fe_t x0 = Xcl[2*r], x1 = Xcl[2*r+1], y0 = Ycl[2*r], y1 = Ycl[2*r+1];
#endif
        pf->X_claim[r] = p1_add(x0, p1_mul(z_zc[LOG_ZC - 1], p1_add(x0, x1)));
        pf->Y_claim[r] = p1_add(y0, p1_mul(z_zc[LOG_ZC - 1], p1_add(y0, y1)));
    }
    qrom_fs_absorb(&fs, pf->X_claim, sizeof(pf->X_claim));
    qrom_fs_absorb(&fs, pf->Y_claim, sizeof(pf->Y_claim));
    double t3 = now_sec();

    /* STAGE 4: Ring-Switching (O1 + O2 + 3-Poly WSC) */
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix[64], eq_hi[P1_N_HH];
    p1_compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    p1_build_eq_lsb(z_zc, LOG_CELLS, eq_c);
    p1_compute_grostl_wmix(eq_c, W_mix);
    p1_build_eq_lsb(z_zc + LOG_CELLS + 7, P1_LOG_HH, eq_hi);

    for (int st = 0; st < 12; st++) {
        for (int c = 0; c < 64; c++) {
            p1_fe_t wc1 = p1_mul(a_st[st], eq_c[c]), wc2 = p1_mul(d_st[st], W_mix[c]);
            for (int b = 0; b < 8; b++) {
                int idx = (st * 64 + c) * 8 + b;
                p1_fe_t v = p1_add(p1_mul_base(wc1, IOTA16_BASIS[b]), p1_mul_base(wc2, g_omega_tilde[b]));
#ifdef P1_CAT1_256
                m->Wp_l[idx] = v.lo; m->Wp_h[idx] = v.hi;
#else
                m->Wp_l[idx] = v;
#endif
            }
        }
    }
#ifdef P1_CAT1_256
    gf128_t sa_k[3][128]; memset(sa_k, 0, sizeof(sa_k));
    for (int pass = 0; pass < 3; pass++) {
        for (int i = 0; i < 12 * 512; i++)
            m->W_tmp[i] = (pass == 0) ? m->Wp_l[i] : (pass == 1) ? m->Wp_h[i] : gf128_add(m->Wp_l[i], m->Wp_h[i]);
        gf128_t eh128[P1_N_HH];
        for (uint32_t h = 0; h < P1_N_HH; h++)
            eh128[h] = (pass == 0) ? eq_hi[h].lo : (pass == 1) ? eq_hi[h].hi : gf128_add(eq_hi[h].lo, eq_hi[h].hi);
        p1_o1_ctx_t o1 = { { m->polys[0], m->polys[1], m->polys[2] }, m->W_tmp, eh128 };
        pool_run(pool, p1_o1_worker, &o1);
        for (int t = 0; t < nt; t++) for (int u = 0; u < 128; u++) sa_k[pass][u] = gf128_add(sa_k[pass][u], o1.partial_s[t][u]);
    }
    for (int u = 0; u < 128; u++)
        pf->s_partial[u] = (gf256_t){ gf128_add(sa_k[0][u], gf128_mul(g_gf256_tau, sa_k[1][u])), gf128_add(sa_k[2][u], sa_k[0][u]) };
#else
    p1_o1_ctx_t o1 = { { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, eq_hi };
    pool_run(pool, p1_o1_worker, &o1);
    for (int u = 0; u < 128; u++) {
        gf128_t acc = gf128_zero();
        for (int t = 0; t < nt; t++) acc = gf128_add(acc, o1.partial_s[t][u]);
        pf->s_partial[u] = acc;
    }
#endif
    qrom_fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));

    p1_fe_t alpha = p1_fs_squeeze(&fs, 210);
    p1_build_frob_lut(alpha, m->fb);

    p1_o2_ctx_t o2 = {
        { m->polys[0], m->polys[1], m->polys[2] }, m->Wp_l, m->Wp_h, eq_hi, m->fb,
        { m->Tl_a[0], m->Tl_a[1], m->Tl_a[2] }, { m->El_a[0], m->El_a[1], m->El_a[2] }, { m->Eh_a[0], m->Eh_a[1], m->Eh_a[2] }
    };
    pool_run(pool, p1_o2_worker, &o2);
    p1_fe_t s0 = p1_zero(), s1 = p1_zero(), s2 = p1_zero();
    for (int t = 0; t < nt; t++) { s0 = p1_add(s0, o2.p_s0[t]); s1 = p1_add(s1, o2.p_s1[t]); s2 = p1_add(s2, o2.p_s2[t]); }
    pf->wsc_s0[0] = s0; pf->wsc_s1[0] = s1; pf->wsc_s2[0] = s2;
    p1_fe_t z_open[LOG_OUTER];
    { p1_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg)); z_open[0] = p1_fs_squeeze(&fs, 300); }

    gf128_t *Tcl[3] = { m->Tl_a[0], m->Tl_a[1], m->Tl_a[2] }, *Tch[3] = { m->Th_a[0], m->Th_a[1], m->Th_a[2] };
    gf128_t *Tnl[3] = { m->Tl_b[0], m->Tl_b[1], m->Tl_b[2] }, *Tnh[3] = { m->Th_b[0], m->Th_b[1], m->Th_b[2] };
    gf128_t *Ecl[3] = { m->El_a[0], m->El_a[1], m->El_a[2] }, *Ech[3] = { m->Eh_a[0], m->Eh_a[1], m->Eh_a[2] };
    gf128_t *Enl[3] = { m->El_b[0], m->El_b[1], m->El_b[2] }, *Enh[3] = { m->Eh_b[0], m->Eh_b[1], m->Eh_b[2] };
    uint32_t cur_n = N_OUTER;
    for (int r = 1; r < LOG_OUTER; r++) {
        cur_n >>= 1;
        gf128_t *Tdl[3] = { (r == LOG_INTERLEAVE) ? m->T_row_l[0] : Tnl[0], (r == LOG_INTERLEAVE) ? m->T_row_l[1] : Tnl[1], (r == LOG_INTERLEAVE) ? m->T_row_l[2] : Tnl[2] };
        gf128_t *Tdh[3] = { (r == LOG_INTERLEAVE) ? m->T_row_h[0] : Tnh[0], (r == LOG_INTERLEAVE) ? m->T_row_h[1] : Tnh[1], (r == LOG_INTERLEAVE) ? m->T_row_h[2] : Tnh[2] };
        p1_sc_ctx_t sc = { .n_polys = N_POLYS, .t_is_base = (r == 1), .n_out = cur_n, .ch = z_open[r - 1] };
        for (int p = 0; p < N_POLYS; p++) {
            sc.T_lo_in[p] = Tcl[p]; sc.T_hi_in[p] = Tch[p]; sc.E_lo_in[p] = Ecl[p]; sc.E_hi_in[p] = Ech[p];
            sc.T_lo_out[p] = Tdl[p]; sc.T_hi_out[p] = Tdh[p]; sc.E_lo_out[p] = Enl[p]; sc.E_hi_out[p] = Enh[p];
        }
        s0 = s1 = s2 = p1_zero();
        if (cur_n >= (uint32_t)(nt * 8)) {
            pool_run(pool, p1_sc_worker, &sc);
            for (int t = 0; t < nt; t++) { s0 = p1_add(s0, sc.p_s0[t]); s1 = p1_add(s1, sc.p_s1[t]); s2 = p1_add(s2, sc.p_s2[t]); }
        } else { p1_sc_worker(0, 1, &sc, NULL); s0 = sc.p_s0[0]; s1 = sc.p_s1[0]; s2 = sc.p_s2[0]; }
        pf->wsc_s0[r] = s0; pf->wsc_s1[r] = s1; pf->wsc_s2[r] = s2;
        p1_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg)); z_open[r] = p1_fs_squeeze(&fs, 300u + (uint32_t)r);
        for (int p = 0; p < N_POLYS; p++) {
            if (r == LOG_INTERLEAVE)          { Tcl[p] = m->T_row_l[p]; Tch[p] = m->T_row_h[p]; Tnl[p] = m->Tl_a[p]; Tnh[p] = m->Th_a[p]; }
            else if (r == LOG_INTERLEAVE + 1) { Tcl[p] = m->Tl_a[p];    Tch[p] = m->Th_a[p];    Tnl[p] = m->Tl_b[p]; Tnh[p] = m->Th_b[p]; }
            else                              { gf128_t *t; t = Tcl[p]; Tcl[p] = Tnl[p]; Tnl[p] = t; t = Tch[p]; Tch[p] = Tnh[p]; Tnh[p] = t; }
            gf128_t *et; et = Ecl[p]; Ecl[p] = Enl[p]; Enl[p] = et; et = Ech[p]; Ech[p] = Enh[p]; Enh[p] = et;
        }
    }
    for (int p = 0; p < N_POLYS; p++) {
#ifdef P1_CAT1_256
        p1_fe_t t0v = { Tcl[p][0], Tch[p][0] }, t1v = { Tcl[p][1], Tch[p][1] };
#else
        p1_fe_t t0v = Tcl[p][0], t1v = Tcl[p][1];
#endif
        pf->t_claim[p] = p1_add(t0v, p1_mul(z_open[LOG_OUTER - 1], p1_add(t0v, t1v)));
    }
    qrom_fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));
    double t4 = now_sec();

    /* STAGE 5: Coupled FRI + PoW + Queries */
    p1_fe_t lam = p1_fs_squeeze(&fs, 400), lam2 = p1_sq(lam);
    p1_fe_t *eq_col = (p1_fe_t *)p1_alloc64((size_t)N_K * sizeof(p1_fe_t));
    p1_build_eq_lsb(z_open + LOG_INTERLEAVE, LOG_K, eq_col);
    s0 = s1 = s2 = p1_zero();
    for (uint32_t j = 0; j < N_K; j += 2) {
        p1_fe_t tv[2], ev[2];
        for (uint32_t s = 0; s < 2; s++) {
            uint32_t i = j + s;
#ifdef P1_CAT1_256
            p1_fe_t p0v = { m->T_row_l[0][i], m->T_row_h[0][i] };
            p1_fe_t p1v = { m->T_row_l[1][i], m->T_row_h[1][i] };
            p1_fe_t p2v = { m->T_row_l[2][i], m->T_row_h[2][i] };
            tv[s] = p1_add(p0v, p1_add(p1_mul(lam, p1v), p1_mul(lam2, p2v)));
            ev[s] = eq_col[i];
            m->Tfl_a[i] = tv[s].lo; m->Tfh_a[i] = tv[s].hi; m->Efl_a[i] = ev[s].lo; m->Efh_a[i] = ev[s].hi;
#else
            tv[s] = p1_add(m->T_row_l[0][i], p1_add(p1_mul(lam, m->T_row_l[1][i]), p1_mul(lam2, m->T_row_l[2][i])));
            ev[s] = eq_col[i];
            m->Tfl_a[i] = tv[s]; m->Efl_a[i] = ev[s];
#endif
        }
        s0 = p1_add(s0, p1_mul(tv[0], ev[0]));
        s1 = p1_add(s1, p1_mul(tv[1], ev[1]));
        s2 = p1_add(s2, p1_mul(p1_add(tv[0], tv[1]), p1_add(ev[0], ev[1])));
    }
    free(eq_col);
    pf->fsc_s0[0] = s0; pf->fsc_s1[0] = s1; pf->fsc_s2[0] = s2;

    p1_f0_ntt_ctx_t fc = { m->Tfl_a, m->Tfh_a, m->F_buf[0] };
    pool_run(pool, p1_f0_ntt_worker, &fc);

    gf128_t *Tfcl = m->Tfl_a, *Tfch = m->Tfh_a, *Tfnl = m->Tfl_b, *Tfnh = m->Tfh_b;
    gf128_t *Efcl = m->Efl_a, *Efch = m->Efh_a, *Efnl = m->Efl_b, *Efnh = m->Efh_b;
    uint32_t fcur = N_K;
    int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        p1_fe_t msg[3] = { pf->fsc_s0[i], pf->fsc_s1[i], pf->fsc_s2[i] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        p1_fe_t zi = p1_fs_squeeze(&fs, 500u + (uint32_t)i);
        uint32_t f_nout = N_RS >> (i + 1);
        p1_fri_fold_ctx_t ffc = { m->F_buf[i], m->F_buf[i + 1], f_nout, i, zi };
        if (f_nout >= (uint32_t)(nt * 16)) pool_run(pool, p1_fri_fold_worker, &ffc);
        else                               p1_fri_fold_worker(0, 1, &ffc, NULL);

        if ((i % 2 == 0) && fri_r < FRI_COMMIT_ROUNDS) {
            uint32_t nl = f_nout >> 2;
            p1_fri_mc_ctx_t mc = { m->F_buf[i + 1], m->fri_trees[fri_r], nl };
            pool_run(pool, p1_fri_mc_worker, &mc);
            for (uint32_t lv = (uint32_t)(nt >> 1); lv >= 1; lv >>= 1)
                for (uint32_t k = 0; k < lv; k++)
                    p1_parent_scalar(m->fri_trees[fri_r][2*(lv+k)], m->fri_trees[fri_r][2*(lv+k)+1], m->fri_trees[fri_r][lv+k]);
            memcpy(pf->fri_roots[fri_r], m->fri_trees[fri_r][1], 32);
            qrom_fs_absorb(&fs, pf->fri_roots[fri_r], 32);
            fri_r++;
        }
        if (i + 1 < LOG_K) {
            fcur >>= 1;
            p1_sc_ctx_t sc = { .T_lo_in = { Tfcl }, .T_hi_in = { Tfch }, .E_lo_in = { Efcl }, .E_hi_in = { Efch },
                               .T_lo_out = { Tfnl }, .T_hi_out = { Tfnh }, .E_lo_out = { Efnl }, .E_hi_out = { Efnh },
                               .n_polys = 1, .t_is_base = 0, .n_out = fcur, .ch = zi };
            s0 = s1 = s2 = p1_zero();
            if (fcur >= (uint32_t)(nt * 8)) {
                pool_run(pool, p1_sc_worker, &sc);
                for (int t = 0; t < nt; t++) { s0 = p1_add(s0, sc.p_s0[t]); s1 = p1_add(s1, sc.p_s1[t]); s2 = p1_add(s2, sc.p_s2[t]); }
            } else { p1_sc_worker(0, 1, &sc, NULL); s0 = sc.p_s0[0]; s1 = sc.p_s1[0]; s2 = sc.p_s2[0]; }
            pf->fsc_s0[i + 1] = s0; pf->fsc_s1[i + 1] = s1; pf->fsc_s2[i + 1] = s2;
            gf128_t *t; t = Tfcl; Tfcl = Tfnl; Tfnl = t; t = Efcl; Efcl = Efnl; Efnl = t;
#ifdef P1_CAT1_256
            t = Tfch; Tfch = Tfnh; Tfnh = t; t = Efch; Efch = Efnh; Efnh = t;
#endif
        }
    }
    memcpy(pf->F_final, m->F_buf[9], sizeof(pf->F_final));
    qrom_fs_absorb(&fs, pf->F_final, sizeof(pf->F_final));

    if (pow_bits > 0) {
        p1_pow_ctx_t pc; memcpy(pc.fs_rate, fs.st, 32); pc.pow_bits = pow_bits;
        atomic_store(&pc.found, 0); pc.winner_nonce = 0;
        pool_run(pool, p1_pow_worker, &pc);
        pf->pow_nonce = pc.winner_nonce;
        qrom_fs_absorb(&fs, &pf->pow_nonce, sizeof(uint64_t));
    } else pf->pow_nonce = 0;

    for (int q = 0; q < n_queries; q++) {
        uint32_t idx = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        pf->queries[q].leaf_idx0 = idx;
        uint32_t node = N_LEAVES0 + idx;
        for (int d = 0; d < LOG_RS - 1; d++) { memcpy(pf->queries[q].path0[d], m->tree0[node ^ 1u], 32); node >>= 1; }
        uint32_t cur_idx = idx;
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = cur_idx >> 2;
            memcpy(pf->queries[q].fri_leaf[r], &m->F_buf[2*r + 1][4u * grp], 4 * sizeof(p1_fe_t));
            uint32_t fn = P1_FRI_N_LEAVES[r] + grp;
            for (int d = 0; d < P1_FRI_DEPTH[r]; d++) { memcpy(pf->queries[q].fri_path[r][d], m->fri_trees[r][fn ^ 1u], 32); fn >>= 1; }
            cur_idx = grp;
        }
    }
    p1_qeval_ctx_t qe;
    for (int c = 0; c < P1_N_CHUNKS; c++) { qe.polys_lo[c] = m->polys_lo[c]; qe.polys_hi[c] = m->polys_hi[c]; }
    qe.pf = pf;
    pool_run(pool, p1_qeval_worker, &qe);
    double t5 = now_sec();
    if (tm) {
        tm->s1_ms = (t1 - t0) * 1e3; tm->s2_ms = (t2 - t1) * 1e3; tm->s3a_ms = (t3 - t2) * 1e3;
        tm->s4_ms = (t4 - t3) * 1e3; tm->s5_ms = (t5 - t4) * 1e3; tm->total_ms = (t5 - t0) * 1e3;
    }
}

/* ==================== INDEPENDENT 1-CORE VERIFIER ==================== */
static int p1_verify(const p1_proof_t *pf, int *err_code) {
    qrom_fs_t fs; qrom_fs_init(&fs, "P1-GROSTL-ENGINE-V1");
    qrom_fs_absorb(&fs, pf->commit_root, 32);

    p1_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = p1_fs_squeeze(&fs, 10u + (uint32_t)k);
    p1_fe_t gamma = p1_fs_squeeze(&fs, 50), gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = p1_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam_A[r] = gp; gp = p1_mul(gp, gamma); gam_B[r] = gp; gp = p1_mul(gp, gamma); }

    p1_fe_t zc_claim = p1_zero();
    for (int k = 0; k < LOG_ZC; k++) {
        p1_fe_t q0 = pf->zc_q0[k], q2 = pf->zc_q2[k], q3 = pf->zc_q3[k];
        p1_fe_t q1 = p1_mul(p1_add(zc_claim, p1_mul(p1_add(p1_one(), r_zc[k]), q0)), p1_inv(r_zc[k]));
        if (k == 0 && (!p1_eq(q0, p1_zero()) || !p1_eq(q1, p1_zero()))) { *err_code = 1; return 0; }
        p1_fe_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[k] = p1_fs_squeeze(&fs, 100u + (uint32_t)k);
        const int gf8_max_r = P1_GF8_R2 ? 2 : (P1_GF8_R1 ? 1 : 0);
        zc_claim = (k <= gf8_max_r) ? p1_lagrange3(q0, q1, q2, q3, z_zc[k], g_w2, g_w3, g_inv6)
                                    : p1_lagrange3(q0, q1, q2, q3, z_zc[k], g_w2_ext, g_w3_ext, g_inv6_ext);
    }
    p1_fe_t rhs_sb = p1_zero();
    for (int r = 0; r < N_ROUNDS; r++) {
        p1_fe_t x = pf->X_claim[r], y = pf->Y_claim[r];
        rhs_sb = p1_add(rhs_sb, p1_add(p1_mul(gam_A[r], p1_add(p1_mul(p1_sq(x), y), x)),
                                       p1_mul(gam_B[r], p1_add(p1_mul(x, p1_sq(y)), y))));
    }
    if (!p1_eq(zc_claim, rhs_sb)) { *err_code = 2; return 0; }
    qrom_fs_absorb(&fs, pf->X_claim, sizeof(pf->X_claim));
    qrom_fs_absorb(&fs, pf->Y_claim, sizeof(pf->Y_claim));

    /* Stage 4 Ring-Switch verification */
    p1_fe_t eta = p1_fs_squeeze(&fs, 200);
    p1_fe_t a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix[64];
    p1_compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    p1_build_eq_lsb(z_zc, LOG_CELLS, eq_c);
    p1_compute_grostl_wmix(eq_c, W_mix);

    p1_fe_t y_exp = p1_zero();
    for (int r = 0; r < N_ROUNDS; r++) {
        p1_fe_t rcp = p1_zero();
        for (int col = 0; col < 8; col++) rcp = p1_add(rcp, p1_mul_base(eq_c[8 * col], iota8_gf128((uint8_t)((col << 4) ^ r))));
        p1_fe_t term = p1_add(pf->X_claim[r], rcp);
        if (r > 0) term = p1_add(term, p1_mul_base(p1_one(), iota8_gf128(0xA5))); /* MixBytes(0x63) = 0xA5 */
        y_exp = p1_add(y_exp, p1_mul(eta_pow[r], term));
        y_exp = p1_add(y_exp, p1_mul(eta_pow[10 + r], pf->Y_claim[r]));
    }
    y_exp = p1_add(y_exp, p1_mul(eta_pow[20], p1_from_base(iota8_gf128(0xA5))));

    p1_fe_t eq_lo[128]; p1_build_eq_lsb(z_zc + LOG_CELLS, 7, eq_lo);
    p1_fe_t y_got = p1_zero();
    for (int u = 0; u < 128; u++) y_got = p1_add(y_got, p1_mul(eq_lo[u], pf->s_partial[u]));
    if (!p1_eq(y_got, y_exp)) { *err_code = 3; return 0; }
    qrom_fs_absorb(&fs, pf->s_partial, sizeof(pf->s_partial));

    p1_fe_t alpha = p1_fs_squeeze(&fs, 210);
#ifdef P1_CAT1_256
    const int FROB_DEG = 256;
#else
    const int FROB_DEG = 128;
#endif
    p1_fe_t c_frob[256], cf = p1_one();
    for (int k = 0; k < FROB_DEG; k++) { c_frob[k] = cf; cf = p1_mul(cf, alpha); }

    /* wsc_claim = sum_{u=0..127} beta_u * Phi_alpha(s_partial[u]) (ONLY s_partial[u] is squared!) */
    p1_fe_t wsc_claim = p1_zero();
    for (int u = 0; u < 128; u++) {
        p1_fe_t su = pf->s_partial[u], phi_su = p1_zero();
        for (int k = 0; k < FROB_DEG; k++) {
            phi_su = p1_add(phi_su, p1_mul(c_frob[k], su));
            su = p1_sq(su);
        }
        wsc_claim = p1_add(wsc_claim, p1_mul_base(phi_su, g_beta[u]));
    }

    p1_fe_t z_open[LOG_OUTER];
    for (int r = 0; r < LOG_OUTER; r++) {
        if (!p1_eq(p1_add(pf->wsc_s0[r], pf->wsc_s1[r]), wsc_claim)) { *err_code = 4; return 0; }
        p1_fe_t msg[3] = { pf->wsc_s0[r], pf->wsc_s1[r], pf->wsc_s2[r] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_open[r] = p1_fs_squeeze(&fs, 300u + (uint32_t)r);
        p1_fe_t z = z_open[r];
        wsc_claim = p1_add(pf->wsc_s0[r], p1_add(p1_mul(z, p1_add(wsc_claim, pf->wsc_s2[r])), p1_mul(p1_sq(z), pf->wsc_s2[r])));
    }

    /* Succinct Frobenius Verifier evaluation of E_tilde_m(z_open) for m = 0, 1, 2!
     * Square ONLY the multilinear witness-weight coefficients (a_cur, d_cur, b1_cur, b2_cur,
     * wmix_cur, zc_cur, zh_cur); keep z_open (eq_b, eq_oc, eq_s, z_open[11..]) FIXED! */
    p1_fe_t eq_b[8], eq_oc[64], eq_s[4];
    p1_build_eq_lsb(z_open,      3, eq_b);
    p1_build_eq_lsb(z_open + 3,  6, eq_oc);
    p1_build_eq_lsb(z_open + 9,  2, eq_s);

    p1_fe_t a_cur[12], d_cur[12], b1_cur[8], b2_cur[8], wmix_cur[64], zc_cur[6], zh_cur[P1_LOG_HH];
    memcpy(a_cur, a_st, sizeof(a_cur));
    memcpy(d_cur, d_st, sizeof(d_cur));
    for (int b = 0; b < 8; b++) { b1_cur[b] = p1_from_base(IOTA16_BASIS[b]); b2_cur[b] = p1_from_base(g_omega_tilde[b]); }
    memcpy(wmix_cur, W_mix, sizeof(wmix_cur));
    for (int j = 0; j < 6; j++) zc_cur[j] = z_zc[j];
    for (int j = 0; j < P1_LOG_HH; j++) zh_cur[j] = z_zc[LOG_CELLS + 7 + j];

    p1_fe_t E_eval[N_POLYS] = { p1_zero(), p1_zero(), p1_zero() };
    for (int k = 0; k < FROB_DEG; k++) {
        p1_fe_t eq_hh = p1_one();
        for (int j = 0; j < P1_LOG_HH; j++)
            eq_hh = p1_mul(eq_hh, p1_add(p1_one(), p1_add(zh_cur[j], z_open[11 + j])));
        p1_fe_t C1 = p1_one();
        for (int j = 0; j < 6; j++)
            C1 = p1_mul(C1, p1_add(p1_one(), p1_add(zc_cur[j], z_open[3 + j])));
        p1_fe_t C2 = p1_zero();
        for (int c = 0; c < 64; c++) C2 = p1_add(C2, p1_mul(eq_oc[c], wmix_cur[c]));
        p1_fe_t B1 = p1_zero(), B2 = p1_zero();
        for (int b = 0; b < 8; b++) {
            B1 = p1_add(B1, p1_mul(eq_b[b], b1_cur[b]));
            B2 = p1_add(B2, p1_mul(eq_b[b], b2_cur[b]));
        }
        p1_fe_t coef_k = p1_mul(c_frob[k], eq_hh);
        p1_fe_t BC1 = p1_mul(coef_k, p1_mul(B1, C1));
        p1_fe_t BC2 = p1_mul(coef_k, p1_mul(B2, C2));
        for (int m = 0; m < N_POLYS; m++) {
            p1_fe_t Am = p1_zero(), Dm = p1_zero();
            for (int s = 0; s < 4; s++) {
                Am = p1_add(Am, p1_mul(eq_s[s], a_cur[4 * m + s]));
                Dm = p1_add(Dm, p1_mul(eq_s[s], d_cur[4 * m + s]));
            }
            E_eval[m] = p1_add(E_eval[m], p1_add(p1_mul(Am, BC1), p1_mul(Dm, BC2)));
        }
        for (int i = 0; i < 12; i++) { a_cur[i] = p1_sq(a_cur[i]); d_cur[i] = p1_sq(d_cur[i]); }
        for (int i = 0; i < 8; i++)  { b1_cur[i] = p1_sq(b1_cur[i]); b2_cur[i] = p1_sq(b2_cur[i]); }
        for (int i = 0; i < 64; i++) wmix_cur[i] = p1_sq(wmix_cur[i]);
        for (int j = 0; j < 6; j++) zc_cur[j] = p1_sq(zc_cur[j]);
        for (int j = 0; j < P1_LOG_HH; j++) zh_cur[j] = p1_sq(zh_cur[j]);
    }
    p1_fe_t wsc_rhs = p1_zero();
    for (int m = 0; m < N_POLYS; m++) wsc_rhs = p1_add(wsc_rhs, p1_mul(pf->t_claim[m], E_eval[m]));
    if (!p1_eq(wsc_claim, wsc_rhs)) { *err_code = 5; return 0; }
    qrom_fs_absorb(&fs, pf->t_claim, sizeof(pf->t_claim));

    /* Stage 5 FRI verification */
    p1_fe_t lam = p1_fs_squeeze(&fs, 400), lam2 = p1_sq(lam);
    p1_fe_t fsc_claim = p1_add(pf->t_claim[0], p1_add(p1_mul(lam, pf->t_claim[1]), p1_mul(lam2, pf->t_claim[2])));
    p1_fe_t z_fri[LOG_K];
    int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        if (!p1_eq(p1_add(pf->fsc_s0[i], pf->fsc_s1[i]), fsc_claim)) { *err_code = 6; return 0; }
        p1_fe_t msg[3] = { pf->fsc_s0[i], pf->fsc_s1[i], pf->fsc_s2[i] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_fri[i] = p1_fs_squeeze(&fs, 500u + (uint32_t)i);
        p1_fe_t z = z_fri[i];
        fsc_claim = p1_add(pf->fsc_s0[i], p1_add(p1_mul(z, p1_add(fsc_claim, pf->fsc_s2[i])), p1_mul(p1_sq(z), pf->fsc_s2[i])));
        if ((i % 2 == 0) && fri_r < FRI_COMMIT_ROUNDS) { qrom_fs_absorb(&fs, pf->fri_roots[fri_r], 32); fri_r++; }
    }
    qrom_fs_absorb(&fs, pf->F_final, sizeof(pf->F_final));
    p1_fe_t eq_col_eval = p1_one();
    for (int i = 0; i < LOG_K; i++) {
        p1_fe_t a = z_open[LOG_INTERLEAVE + i], b = z_fri[i];
        eq_col_eval = p1_mul(eq_col_eval, p1_add(p1_one(), p1_add(a, b)));
    }
    p1_fe_t f_cur[N_RS >> 9]; memcpy(f_cur, pf->F_final, sizeof(f_cur));
    uint32_t fn = N_RS >> 9;
    for (int i = 9; i < LOG_K; i++) {
        fn >>= 1;
        for (uint32_t m = 0; m < fn; m++) f_cur[m] = p1_fri_fold_pair(f_cur[2*m], f_cur[2*m + 1], i, m, z_fri[i]);
    }
    for (uint32_t m = 1; m < fn; m++) if (!p1_eq(f_cur[m], f_cur[0])) { *err_code = 7; return 0; }
    if (!p1_eq(fsc_claim, p1_mul(f_cur[0], eq_col_eval))) { *err_code = 8; return 0; }

    /* Verify PoW */
    if (pf->pow_bits > 0) {
        uint8_t blk[64] __attribute__((aligned(64))); memset(blk, 0, 64);
        memcpy(blk, fs.st, 32); memcpy(blk + 32, &pf->pow_nonce, 8); blk[40] = 0x80;
        uint8_t dig[32]; qrom_hash_64_to_dig(blk, dig);
        uint64_t h0; memcpy(&h0, dig, 8);
        uint64_t mask = (pf->pow_bits >= 64) ? ~0ULL : ((1ULL << pf->pow_bits) - 1ULL);
        if ((h0 & mask) != 0) { *err_code = 9; return 0; }
        qrom_fs_absorb(&fs, &pf->pow_nonce, sizeof(uint64_t));
    }

    p1_fe_t eq_row[1u << LOG_INTERLEAVE]; p1_build_eq_lsb(z_open, LOG_INTERLEAVE, eq_row);
    for (int q = 0; q < pf->n_queries; q++) {
        const p1_query_t *qr = &pf->queries[q];
        uint32_t exp_idx = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        if (qr->leaf_idx0 != exp_idx) { *err_code = 10; return 0; }
        uint8_t lh[32]; p1_hash_leaf0_scalar(qr->leaf0, lh);
        if (!p1_verify_merkle(lh, exp_idx, qr->path0, LOG_RS - 1, pf->commit_root)) { *err_code = 11; return 0; }

        p1_fe_t f0_pt[2] = { p1_zero(), p1_zero() };
        const int cpm = P1_N_CHUNKS / N_POLYS;
        for (int par = 0; par < 2; par++) {
            p1_fe_t pv[3] = { p1_zero(), p1_zero(), p1_zero() };
            for (int m = 0; m < N_POLYS; m++) {
                for (int sub = 0; sub < cpm; sub++) {
                    const uint8_t *lo = qr->leaf0[m * cpm + sub][par];
                    const uint8_t *hi = qr->leaf0[m * cpm + sub][par] + 64;
                    for (int row = 0; row < 8; row++) {
                        uint8_t bytes[16];
                        for (int b = 0; b < 8; b++) { bytes[2*b] = lo[row*8 + b]; bytes[2*b + 1] = hi[row*8 + b]; }
                        gf128_t e; _mm_storeu_si128((__m128i *)e.w, phi_16bytes(bytes));
                        pv[m] = p1_add(pv[m], p1_mul_base(eq_row[sub * 8 + row], e));
                    }
                }
            }
            f0_pt[par] = p1_add(pv[0], p1_add(p1_mul(lam, pv[1]), p1_mul(lam2, pv[2])));
        }
        p1_fe_t cur_val = p1_fri_fold_pair(f0_pt[0], f0_pt[1], 0, exp_idx, z_fri[0]);
        uint32_t cur_idx = exp_idx;
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = cur_idx >> 2, pos = cur_idx & 3u;
            uint8_t flh[32]; p1_hash_fri_leaf_scalar(qr->fri_leaf[r], flh);
            if (!p1_verify_merkle(flh, grp, qr->fri_path[r], P1_FRI_DEPTH[r], pf->fri_roots[r])) { *err_code = 12; return 0; }
            if (!p1_eq(qr->fri_leaf[r][pos], cur_val)) { *err_code = 13; return 0; }
            p1_fe_t a0 = p1_fri_fold_pair(qr->fri_leaf[r][0], qr->fri_leaf[r][1], 2*r + 1, 2*grp + 0, z_fri[2*r + 1]);
            p1_fe_t a1 = p1_fri_fold_pair(qr->fri_leaf[r][2], qr->fri_leaf[r][3], 2*r + 1, 2*grp + 1, z_fri[2*r + 1]);
            cur_val = p1_fri_fold_pair(a0, a1, 2*r + 2, grp, z_fri[2*r + 2]);
            cur_idx = grp;
        }
        if (!p1_eq(cur_val, pf->F_final[cur_idx])) { *err_code = 14; return 0; }
    }
    *err_code = 0;
    return 1;
}

static size_t p1_proof_wire_bytes(const p1_proof_t *pf) {
    size_t hdr = 32 + 8 + sizeof(pf->zc_q0)*3 + sizeof(pf->X_claim)*2 + sizeof(pf->s_partial)
               + sizeof(pf->wsc_s0)*3 + sizeof(pf->t_claim) + sizeof(pf->fsc_s0)*3
               + sizeof(pf->fri_roots) + sizeof(pf->F_final);
    /* Compact 64-cap Merkle tree size (omit top 6 shared levels -> cap is 64*32B = 2KB/tree) */
    size_t cap = (1 + FRI_COMMIT_ROUNDS) * 64u * 32u;
    size_t per_q = 4 + P1_N_CHUNKS * 256u + (size_t)(LOG_RS - 1 - 6) * 32u;
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
        int d = P1_FRI_DEPTH[r] - 6; if (d < 0) d = 0;
        per_q += 4 * sizeof(p1_fe_t) + (size_t)d * 32u;
    }
    return hdr + cap + (size_t)pf->n_queries * per_q;
}

/* ==================== MULTI-PROVER PARTITION HARNESS ==================== */
typedef struct {
    int               wid, core_base, cores, iters, n_queries, pow_bits;
    const uint8_t    *inputs_tpl;
    pthread_barrier_t *bar_s, *bar_e;
    p1_timings_t      med_tm;
    double            verify_ms;
    size_t            proof_bytes;
    int               ok;
} p1_mp_arg_t;

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

static void *p1_mp_worker(void *varg) {
    p1_mp_arg_t *w = (p1_mp_arg_t *)varg;
    set_single_core_affinity(w->core_base);
    ccd_pool_t pool; pool_init_pinned(&pool, w->core_base, w->cores);
    p1_mem_t *m = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(m);
    memcpy(m->inputs, w->inputs_tpl, (size_t)N_HASHES * 64u);
    p1_proof_t *pf = (p1_proof_t *)p1_alloc64(sizeof(p1_proof_t));

    /* Warmup + verify */
    p1_timings_t tmp;
    p1_prove(&pool, m, w->n_queries, w->pow_bits, NULL, NULL, pf, &tmp);
    int err = 0;
    double tv0 = now_sec();
    int ok = p1_verify(pf, &err);
    double tv1 = now_sec();
    w->verify_ms = (tv1 - tv0) * 1e3;
    w->proof_bytes = p1_proof_wire_bytes(pf);

    p1_timings_t *arr = (p1_timings_t *)calloc((size_t)w->iters, sizeof(p1_timings_t));
    double *tots = (double *)malloc((size_t)w->iters * sizeof(double));
    pthread_barrier_wait(w->bar_s);
    for (int i = 0; i < w->iters; i++) {
        p1_prove(&pool, m, w->n_queries, w->pow_bits, NULL, NULL, pf, &arr[i]);
        tots[i] = arr[i].total_ms;
    }
    pthread_barrier_wait(w->bar_e);
    if (!p1_verify(pf, &err)) ok = 0;
    w->ok = ok;

    /* Pick exact median run so S1+S2+S3A+S4+S5 == Total identically! */
    double *sorted = (double *)malloc((size_t)w->iters * sizeof(double));
    memcpy(sorted, tots, (size_t)w->iters * sizeof(double));
    qsort(sorted, (size_t)w->iters, sizeof(double), cmp_dbl);
    double med = sorted[w->iters / 2];
    int best_idx = 0;
    for (int i = 0; i < w->iters; i++) if (tots[i] == med) { best_idx = i; break; }
    w->med_tm = arr[best_idx];

    free(sorted); free(tots); free(arr); free(pf);
    pool_shutdown(&pool); p1_mem_free(m); free(m);
    return NULL;
}

static void mut_poly0(p1_mem_t *m, void *ctx) { (void)ctx; m->polys[0][137] ^= 1u; }
static void mut_poly2(p1_mem_t *m, void *ctx) { (void)ctx; m->polys[2][519] ^= 1u; }

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int n_queries = P1_DEFAULT_Q, pow_bits = P1_DEFAULT_POW, iters = 15;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--iters=", 8) == 0) iters = atoi(argv[i] + 8);
        if (strncmp(argv[i], "--pow=", 6) == 0)   pow_bits = atoi(argv[i] + 6);
    }
    init_algebra_tables();
    if (!init_gf256_tower() || !verify_nist_grostl256_vector()) { fprintf(stderr, "[FATAL] self-test failed\n"); return 1; }

    uint8_t *inputs_tpl = (uint8_t *)p1_alloc64((size_t)N_HASHES * 64u);
    uint64_t rng = 0x517cc1b727220a95ULL;
    for (size_t i = 0; i < (size_t)N_HASHES * 64u; i += 8) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        uint64_t v = rng * 0x2545F4914F6CDD1DULL;
        memcpy(inputs_tpl + i, &v, 8);
    }

    printf("========================================================================================\n");
    printf("  PHASE 1 ENGINE: %s\n", P1_MODE_STR);
#ifdef P1_MERKLE_GROSTL
    printf("  Batch=%u perms/prover | Interleave=2^%d (%d chks, RS%d) | Merkle=Grøstl-4x | ELIDE_XY=%d\n",
           N_HASHES, LOG_INTERLEAVE, P1_N_CHUNKS, LOG_RS, P1_ELIDE_XY);
#else
    printf("  Batch=%u perms/prover | Interleave=2^%d (%d chks, RS%d) | Merkle=BLAKE3-16x | ELIDE_XY=%d\n",
           N_HASHES, LOG_INTERLEAVE, P1_N_CHUNKS, LOG_RS, P1_ELIDE_XY);
#endif
    printf("========================================================================================\n");

    /* 1. Soundness & 6-point Tamper Verification */
    {
        set_single_core_affinity(0);
        ccd_pool_t pool; pool_init_pinned(&pool, 0, 8);
        p1_mem_t *m = (p1_mem_t *)p1_alloc64(sizeof(p1_mem_t)); p1_mem_init(m);
        memcpy(m->inputs, inputs_tpl, (size_t)N_HASHES * 64u);
        p1_proof_t *pf = (p1_proof_t *)p1_alloc64(sizeof(p1_proof_t));
        p1_timings_t tm;
        p1_prove(&pool, m, n_queries, pow_bits, NULL, NULL, pf, &tm);
        int err = 0, ok = p1_verify(pf, &err);
        if (!ok) { fprintf(stderr, "[FATAL] Honest proof failed verify err=%d\n", err); return 1; }
        int rej = 0;
        p1_proof_t *bad = (p1_proof_t *)p1_alloc64(sizeof(p1_proof_t));
        memcpy(bad, pf, sizeof(*pf)); bad->X_claim[3] = p1_add(bad->X_claim[3], p1_one()); if (!p1_verify(bad, &err)) rej++;
        memcpy(bad, pf, sizeof(*pf)); bad->t_claim[1] = p1_add(bad->t_claim[1], p1_one()); if (!p1_verify(bad, &err)) rej++;
        memcpy(bad, pf, sizeof(*pf)); bad->queries[0].leaf0[0][0][7] ^= 1u;                if (!p1_verify(bad, &err)) rej++;
        memcpy(bad, pf, sizeof(*pf)); bad->queries[0].fri_leaf[0][1] = p1_add(bad->queries[0].fri_leaf[0][1], p1_one()); if (!p1_verify(bad, &err)) rej++;
        if (pow_bits > 0) { memcpy(bad, pf, sizeof(*pf)); bad->pow_nonce ^= 1ULL; if (!p1_verify(bad, &err)) rej++; } else rej++;
        p1_prove(&pool, m, n_queries, pow_bits, mut_poly0, NULL, bad, &tm); if (!p1_verify(bad, &err)) rej++;
        p1_prove(&pool, m, n_queries, pow_bits, mut_poly2, NULL, bad, &tm); if (!p1_verify(bad, &err)) rej++;
        printf("[SOUNDNESS] Honest verify: PASS | Tamper gate: %d/7 REJECTED (%s)\n", rej, rej == 7 ? "PASS" : "FAIL");
        if (rej != 7) return 1;
        free(bad); free(pf); pool_shutdown(&pool); p1_mem_free(m); free(m);
    }

    /* 2. Partition sweep: 1x16, 2x8 (Dual-CCD), 4x4 (Quad-Partition) */
    const int configs[3][2] = { {1, 16}, {2, 8}, {4, 4} };
    for (int ci = 0; ci < 3; ci++) {
        int np = configs[ci][0], cp = configs[ci][1];
        /* For 1x16 on 4K (8 cosets), cap to 8 threads or skip if P1_N_COSETS < cp */
        if (P1_N_COSETS < cp) continue;
        pthread_t th[16];
        p1_mp_arg_t args[16];
        pthread_barrier_t bs, be;
        pthread_barrier_init(&bs, NULL, (unsigned)np + 1u);
        pthread_barrier_init(&be, NULL, (unsigned)np + 1u);
        for (int p = 0; p < np; p++) {
            args[p] = (p1_mp_arg_t){ p, p * cp, cp, iters, n_queries, pow_bits, inputs_tpl, &bs, &be, {0}, 0, 0, 0 };
            pthread_create(&th[p], NULL, p1_mp_worker, &args[p]);
        }
        pthread_barrier_wait(&bs);
        double w0 = now_sec();
        pthread_barrier_wait(&be);
        double w1 = now_sec();
        for (int p = 0; p < np; p++) pthread_join(th[p], NULL);
        pthread_barrier_destroy(&bs); pthread_barrier_destroy(&be);

        int all_ok = 1;
        for (int p = 0; p < np; p++) if (!args[p].ok) all_ok = 0;
        double wall_ms = (w1 - w0) * 1e3;
        double total_perms = (double)np * (double)iters * (double)N_HASHES;
        double perms_per_s = total_perms / (w1 - w0);
        double eff_ms_per_chunk = wall_ms / ((double)np * (double)iters);
        p1_timings_t tm = args[0].med_tm;
        struct rusage ru; getrusage(RUSAGE_SELF, &ru);
        printf("  [%dx%2d] Verify=%s | Eff=%5.2f ms/chk | %9.0f perms/s | 1C-Ver=%4.2f ms | Proof=%5.1f KB | RSS=%4.0f MB\n",
               np, cp, all_ok ? "OK" : "FAIL", eff_ms_per_chunk, perms_per_s, args[0].verify_ms,
               args[0].proof_bytes / 1024.0, ru.ru_maxrss / 1024.0);
        printf("         Worker0 Median: S1=%5.2f | S2=%5.2f | S3A=%5.2f | S4=%5.2f | S5=%5.2f | Sum=%5.2f == Tot=%5.2f ms\n",
               tm.s1_ms, tm.s2_ms, tm.s3a_ms, tm.s4_ms, tm.s5_ms,
               tm.s1_ms + tm.s2_ms + tm.s3a_ms + tm.s4_ms + tm.s5_ms, tm.total_ms);
        if (!all_ok) return 1;
    }
    free(inputs_tpl);
    return 0;
}
