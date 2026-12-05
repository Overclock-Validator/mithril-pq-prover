#ifndef QG_SS_PROVER_VERIFIER_H
#define QG_SS_PROVER_VERIFIER_H

/* ============================================================================
 * UNIFIED SINGLE-SHOT ROOT-ONLY BINIUS STARK PROVER & 1-CORE VERIFIER
 *   - Supports ALL THREE Single-Proof Finality Modes (0 Intermediate Headers!):
 *       1. `-DSS_STD128`   : GF(2^128), RS21 (Rate 1/4), 32B Merkle, 104.7b UDR Classical
 *       2. Default (Cat1)  : GF(2^256), RS21 (Rate 1/4), 32B Merkle, 70.9b Johnson / 70.6b UDR QROM
 *       3. `-DSS_HIGHQROM` : GF(2^256), RS22 (Rate 1/8), 48B 384b-Cap Sponge, 100.8b UDR QROM
 *   - Full 16-Core AVX-512 / GFNI / VPCLMULQDQ Prover + 4-Way AVX-512 1-Core Verifier
 *   - Enforces Caller-Supplied `qg_verifier_policy_t` (ZERO writable static verifier globals!)
 * ============================================================================ */

#include "qg_ss_ntt_and_wire.h"

/* ==================== FIELD ABSTRACTION (`ss_fe_t`: gf128_t OR gf256_t) ==================== */
#ifdef SS_STD128
  typedef gf128_t ss_fe_t;
  #define SS_FROB_ROUNDS 128
  #define SS_FS_DOM      "QG-SINGLESHOT-STD128-V1"
  static inline ss_fe_t ss_zero(void) { return gf128_zero(); }
  static inline ss_fe_t ss_one(void)  { return gf128_one(); }
  static inline ss_fe_t ss_from_128(gf128_t x) { return x; }
  static inline int     ss_eq(ss_fe_t a, ss_fe_t b) { return gf128_eq(a, b); }
  static inline ss_fe_t ss_add(ss_fe_t a, ss_fe_t b) { return gf128_add(a, b); }
  static inline ss_fe_t ss_mul(ss_fe_t a, ss_fe_t b) { return gf128_mul(a, b); }
  static inline ss_fe_t ss_mul_base(ss_fe_t a, gf128_t b) { return gf128_mul(a, b); }
  static inline ss_fe_t ss_sq(ss_fe_t a) { return gf128_sq(a); }
  static inline ss_fe_t ss_inv(ss_fe_t a) { return gf128_inv(a); }
  static inline ss_fe_t ss_fs_squeeze(qrom_fs_t *fs, uint32_t tag) {
      gf256_t r = qrom_fs_squeeze_gf256(fs, tag);
      return r.lo;
  }
  static inline ss_fe_t ss_lagrange3(ss_fe_t q0, ss_fe_t q1, ss_fe_t q2, ss_fe_t q3,
                                     ss_fe_t z, gf128_t w2, gf128_t w3, gf128_t inv6) {
      gf128_t z1 = gf128_add(z, gf128_one()), zw2 = gf128_add(z, w2), zw3 = gf128_add(z, w3);
      gf128_t p01 = gf128_mul(z, z1), p23 = gf128_mul(zw2, zw3);
      gf128_t num = gf128_add(
          gf128_add(gf128_mul(q0, gf128_mul(z1, p23)), gf128_mul(q1, gf128_mul(z, p23))),
          gf128_add(gf128_mul(q2, gf128_mul(p01, zw3)), gf128_mul(q3, gf128_mul(p01, zw2))));
      return gf128_mul(num, inv6);
  }
  static inline void ss_build_eq_lsb_scaled(const ss_fe_t *r, int n_vars, ss_fe_t root_scale, ss_fe_t *out) {
      out[0] = root_scale;
      for (int k = 0; k < n_vars; k++) {
          uint32_t step = 1u << k;
          gf128_t rk = r[k];
          if (step >= 4) {
              __m512i v1 = gf128_bcast_x4(rk);
              for (uint32_t i = 0; i < step; i += 4) {
                  __m512i v = _mm512_loadu_si512(&out[i]);
                  __m512i p1 = gf128_mul_x4(v, v1);
                  _mm512_storeu_si512(&out[i],        _mm512_xor_si512(v, p1));
                  _mm512_storeu_si512(&out[i + step], p1);
              }
          } else {
              for (uint32_t i = 0; i < step; i++) {
                  gf128_t v = out[i], p1 = gf128_mul(v, rk);
                  out[i] = gf128_add(v, p1); out[i + step] = p1;
              }
          }
      }
  }
  static inline void ss_build_eq_lsb(const ss_fe_t *r, int n_vars, ss_fe_t *out) {
      ss_build_eq_lsb_scaled(r, n_vars, gf128_one(), out);
  }
#else
  typedef gf256_t ss_fe_t;
  #define SS_FROB_ROUNDS 256
  #define SS_FS_DOM      "QG-SINGLESHOT-QROM256-V1"
  static inline ss_fe_t ss_zero(void) { return gf256_zero(); }
  static inline ss_fe_t ss_one(void)  { return gf256_one(); }
  static inline ss_fe_t ss_from_128(gf128_t x) { return gf256_from_gf128(x); }
  static inline int     ss_eq(ss_fe_t a, ss_fe_t b) { return gf256_eq(a, b); }
  static inline ss_fe_t ss_add(ss_fe_t a, ss_fe_t b) { return gf256_add(a, b); }
  static inline ss_fe_t ss_mul(ss_fe_t a, ss_fe_t b) { return gf256_mul(a, b); }
  static inline ss_fe_t ss_mul_base(ss_fe_t a, gf128_t b) { return gf256_mul_base(a, b); }
  static inline ss_fe_t ss_sq(ss_fe_t a) { return gf256_sq(a); }
  static inline ss_fe_t ss_inv(ss_fe_t a) { return gf256_inv(a); }
  static inline ss_fe_t ss_fs_squeeze(qrom_fs_t *fs, uint32_t tag) { return qrom_fs_squeeze_gf256(fs, tag); }
  static inline ss_fe_t ss_lagrange3(ss_fe_t q0, ss_fe_t q1, ss_fe_t q2, ss_fe_t q3,
                                     ss_fe_t z, gf128_t w2, gf128_t w3, gf128_t inv6) {
      return lagrange3_eval_gf256(q0, q1, q2, q3, z, w2, w3, inv6);
  }
  static inline __attribute__((always_inline)) void gf256_load_soa_x4(const gf256_t *p, __m512i *lo, __m512i *hi) {
      __m512i a = _mm512_loadu_si512(p), b = _mm512_loadu_si512(p + 2);
      deinterleave_x4(a, b, lo, hi);
  }
  static inline __attribute__((always_inline)) void gf256_store_soa_x4(gf256_t *p, __m512i lo, __m512i hi) {
      __m512i z0 = _mm512_shuffle_i32x4(lo, hi, 0x44);
      __m512i z1 = _mm512_shuffle_i32x4(lo, hi, 0xEE);
      _mm512_storeu_si512(p,     _mm512_shuffle_i32x4(z0, z0, 0xD8));
      _mm512_storeu_si512(p + 2, _mm512_shuffle_i32x4(z1, z1, 0xD8));
  }
  static inline void ss_build_eq_lsb_scaled(const ss_fe_t *r, int n_vars, ss_fe_t root_scale, ss_fe_t *out) {
      out[0] = root_scale;
      for (int k = 0; k < n_vars; k++) {
          uint32_t step = 1u << k;
          gf256_t rk = r[k];
          if (step >= 4) {
              __m512i r1l = gf128_bcast_x4(rk.lo), r1h = gf128_bcast_x4(rk.hi);
              for (uint32_t i = 0; i < step; i += 4) {
                  __m512i vl, vh, p1l, p1h;
                  gf256_load_soa_x4(&out[i], &vl, &vh);
                  gf256_mul_soa_x4(vl, vh, r1l, r1h, &p1l, &p1h);
                  /* v * (1 ^ rk) = v ^ (v * rk) -> ONLY 1 gf256_mul_soa_x4 instead of 2!! */
                  gf256_store_soa_x4(&out[i],        _mm512_xor_si512(vl, p1l), _mm512_xor_si512(vh, p1h));
                  gf256_store_soa_x4(&out[i + step], p1l, p1h);
              }
          } else {
              for (uint32_t i = 0; i < step; i++) {
                  gf256_t v = out[i], p1 = gf256_mul(v, rk);
                  out[i] = gf256_add(v, p1); out[i + step] = p1;
              }
          }
      }
  }
  static inline void ss_build_eq_lsb(const ss_fe_t *r, int n_vars, ss_fe_t *out) {
      ss_build_eq_lsb_scaled(r, n_vars, gf256_one(), out);
  }
  static inline __attribute__((always_inline)) gf256_t gf256_hsum_soa(__m512i vlo, __m512i vhi) {
      return (gf256_t){ gf128_hsum_x4(vlo), gf128_hsum_x4(vhi) };
  }
  typedef struct { __m512i p0_lo, p0_hi, p1_lo, p1_hi, pm_lo, pm_hi; } gf256_unred_acc_t;
  static inline void gf256_acc_zero(gf256_unred_acc_t *a) {
      a->p0_lo = a->p0_hi = a->p1_lo = a->p1_hi = a->pm_lo = a->pm_hi = _mm512_setzero_si512();
  }
  static inline __attribute__((always_inline)) void gf256_madd_unred_soa_x4(
      __m512i alo, __m512i ahi, __m512i blo, __m512i bhi, gf256_unred_acc_t *acc
  ) {
      gf128_madd_unred_x4(alo, blo, &acc->p0_lo, &acc->p0_hi);
      gf128_madd_unred_x4(ahi, bhi, &acc->p1_lo, &acc->p1_hi);
      gf128_madd_unred_x4(_mm512_xor_si512(alo, ahi), _mm512_xor_si512(blo, bhi), &acc->pm_lo, &acc->pm_hi);
  }
  static inline gf256_t gf256_acc_finish(const gf256_unred_acc_t *acc) {
      __m512i r0 = gf128_reduce_x4(acc->p0_lo, acc->p0_hi);
      __m512i r1 = gf128_reduce_x4(acc->p1_lo, acc->p1_hi);
      __m512i rm = gf128_reduce_x4(acc->pm_lo, acc->pm_hi);
      return gf256_hsum_soa(_mm512_xor_si512(r0, gf128_mul_x4(g_gf256_tau_x4, r1)), _mm512_xor_si512(rm, r0));
  }
#endif

/* 16-Core Parallel AVX-512 `eq_lsb` builder (`v * (1^r) = v ^ v*r` -> 1 mul per output + 16x cores!) */
typedef struct {
    const ss_fe_t *r;
    const ss_fe_t *top_w;
    int            lo_vars;
    ss_fe_t       *out;
} ss_eq_par_ctx_t;

static void ss_eq_par_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt; (void)scr;
    ss_eq_par_ctx_t *ctx = (ss_eq_par_ctx_t *)vctx;
    uint32_t slice = 1u << ctx->lo_vars;
    ss_build_eq_lsb_scaled(ctx->r, ctx->lo_vars, ctx->top_w[tid], ctx->out + (size_t)tid * slice);
}

static inline void ss_build_eq_lsb_par(ccd_pool_t *pool, const ss_fe_t *r, int n_vars, ss_fe_t root_scale, ss_fe_t *out) {
    if (n_vars < 10 || pool->n_threads != 16) {
        ss_build_eq_lsb_scaled(r, n_vars, root_scale, out);
        return;
    }
    ss_fe_t top_w[16];
    ss_build_eq_lsb_scaled(r + (n_vars - 4), 4, root_scale, top_w);
    ss_eq_par_ctx_t ctx = { r, top_w, n_vars - 4, out };
    pool_run(pool, ss_eq_par_worker, &ctx);
}

static inline ss_fe_t ss_fri_fold_pair(ss_fe_t f0, ss_fe_t f1, int round_i, uint32_t pair_idx, ss_fe_t z) {
    gf128_t w = ss_fri_twiddle_gf128(round_i, pair_idx);
    ss_fe_t p_odd  = ss_add(f0, f1);
    ss_fe_t p_even = ss_add(f0, ss_mul_base(p_odd, w));
    return ss_add(p_even, ss_mul(z, ss_add(p_even, p_odd)));
}

static inline void ss_hash_fri8_leaf(const ss_fe_t fl[SS_FRI_ARITY], uint8_t out[QROM_DIGEST_BYTES]) {
#ifdef SS_STD128
    /* 8 x 16B = 128 B -> 2 64B leaves + 1 parent = 3 perms! */
    uint8_t d0[QROM_DIGEST_BYTES], d1[QROM_DIGEST_BYTES];
    qrom_hash_64_to_dig((const uint8_t *)&fl[0], d0);
    qrom_hash_64_to_dig((const uint8_t *)&fl[4], d1);
    qrom_parent_dig(d0, d1, out);
#else
    /* 8 x 32B = 256 B -> 4 64B leaves (4-way GFNI!) + 2 + 1 parents = 7 perms! */
    uint8_t blks[4][64], d4[4][QROM_DIGEST_BYTES], p2[2][QROM_DIGEST_BYTES];
    memcpy(blks[0], &fl[0], 64); memcpy(blks[1], &fl[2], 64);
    memcpy(blks[2], &fl[4], 64); memcpy(blks[3], &fl[6], 64);
    ss_hash_64_to_dig_4x(blks, d4);
    qrom_parent_dig(d4[0], d4[1], p2[0]);
    qrom_parent_dig(d4[2], d4[3], p2[1]);
    qrom_parent_dig(p2[0], p2[1], out);
#endif
}

/* ==================== COMPACT SINGLE-SHOT PROOF & ROOT-ONLY FINALITY CERT ==================== */
/* Note: Drops redundant `s1` in `ww`, `wsc`, `fsc` (`s1 = claim - s0`) -> ZERO redundancy! */
typedef struct {
    uint8_t  fs_pub_digest[32];
    uint8_t  commit_root[QROM_DIGEST_BYTES];
    int      n_queries;
    int      pow_bits;
    uint64_t pow_nonce;
    ss_fe_t  zc_q0[LOG_ZC], zc_q2[LOG_ZC], zc_q3[LOG_ZC];
    ss_fe_t  X_claim[N_ROUNDS], Y_claim[N_ROUNDS];
    ss_fe_t  add_q0[SS_ADDER_VARS], add_q2[SS_ADDER_VARS], add_q3[SS_ADDER_VARS];
    ss_fe_t  add_claims[5];
    ss_fe_t  ww_s0[LOG_HASHES], ww_s2[LOG_HASHES];
    ss_fe_t  M_sub_claim[8], O_sub_claim[8];
    ss_fe_t  s_partial_A[128], s_partial_B[128], s_partial_C[128];
    ss_fe_t  wsc_s0[LOG_OUTER], wsc_s2[LOG_OUTER];
    ss_fe_t  t_claim[N_POLYS];
    ss_fe_t  fsc_s0[LOG_K], fsc_s2[LOG_K];
    uint8_t  fri_roots[SS_FRI_ROUNDS][QROM_DIGEST_BYTES];
    ss_fe_t  F_final[SS_N_F_FINAL];
} ss_hdr_t;

typedef struct {
    ss_hdr_t    hdr;
    /* Deduplicated unique leaves + canonical multi-proofs (`0` duplicate leaves or auth nodes!) */
    ss_mproof_t mp0;
    gf128_t     leaf0_polys[MAX_QUERIES][SS_N_CHUNKS][2][8];
    ss_mproof_t fri_mp[SS_FRI_ROUNDS];
    ss_fe_t     fri_leaves[SS_FRI_ROUNDS][MAX_QUERIES][SS_FRI_ARITY];
} ss_proof_t;

typedef struct {
    qg_domain_ctx_t dom;
    qg_profile_t    prof;
    uint8_t         epoch_stake_root[32];
    uint64_t        epoch_total_stake;
    uint64_t        proven_stake;
    uint8_t         bitfield[QG_N_VALIDATORS / 8]; /* 256 B canonical participation bitmap */
    int             n_total_votes;
    uint32_t        nonces[QG_N_VALIDATORS];       /* Strictly ascending by validator ID */
    /* ZERO intermediate headers! ZERO Merkle caps! ONLY ONE SINGLE STARK PROOF! */
    ss_proof_t      proof;
} ss_finality_cert_t;

static size_t ss_proof_wire_bytes(const ss_proof_t *pf) {
    size_t b = sizeof(ss_hdr_t);
    b += (size_t)pf->mp0.n_unique * (sizeof(gf128_t) * SS_N_CHUNKS * 16u);
    b += (size_t)pf->mp0.n_auth * QROM_DIGEST_BYTES;
    for (int r = 0; r < SS_FRI_ROUNDS; r++) {
        b += (size_t)pf->fri_mp[r].n_unique * (sizeof(ss_fe_t) * SS_FRI_ARITY);
        b += (size_t)pf->fri_mp[r].n_auth * QROM_DIGEST_BYTES;
    }
    return b;
}

static size_t ss_finality_cert_wire_bytes(const ss_finality_cert_t *cert) {
    size_t pub_b = 78u + 12u + 32u + 16u + 256u + 4u + (size_t)cert->n_total_votes * 4u;
    return pub_b + ss_proof_wire_bytes(&cert->proof);
}

/* ==================== PROVER MEMORY ARENA (N_HASHES = 262,144) ==================== */
#define SS_Q_LEAVES_PER_TID (16384u)
#define SS_CR_STRIDE        (SS_Q_LEAVES_PER_TID + 4u) /* Kills 64KB L1D/L2 set aliasing! */

typedef struct {
    uint8_t   *inputs;
    uint8_t   *X_bytes;
    uint8_t   *Y_bytes;
    uint8_t   *polys[N_POLYS];
    __m512i   *polys_lo[SS_N_CHUNKS];
    __m512i   *polys_hi[SS_N_CHUNKS];
    __m512i   *work_lo, *work_hi;                      /* 64 MB L3-resident NTT scratch */
    uint8_t  (*tree0)[QROM_DIGEST_BYTES];
    uint8_t  (*q_chunk_roots)[SS_N_CHUNKS][QROM_DIGEST_BYTES];
    uint8_t  (*fri_trees[SS_FRI_ROUNDS])[QROM_DIGEST_BYTES];
    /* Stage 3A / Adder / 3B / 4 / 5 SoA buffers */
    ss_fe_t   *eq_hash_lvl[LOG_HASHES + 1];
    gf128_t   *eq_h_lo[LOG_HASHES + 1], *eq_h_hi[LOG_HASHES + 1];
    __m512i   *eq_psi_lo, *eq_psi_hi;
    gf128_t   *X_al, *X_ah, *Y_al, *Y_ah, *X_bl, *X_bh, *Y_bl, *Y_bh;
    /* Adder 131,072-bit SoA */
    gf128_t   *add_l[6], *add_h[6];
    ss_fe_t   *add_eq;
    gf128_t   *add_eql, *add_eqh;
    /* Stage 3B 16 streams + w_con[2^21] */
    ss_fe_t   *w_con;
    gf128_t   *sub_vl_a[16], *sub_vh_a[16], *sub_vl_b[16], *sub_vh_b[16];
    gf128_t   *sub_cl_a[16], *sub_ch_a[16], *sub_cl_b[16], *sub_ch_b[16];
    /* Stage 4 3-Poly + Frobenius */
    gf128_t   *Tl_a[N_POLYS], *Th_a[N_POLYS], *Tl_b[N_POLYS], *Th_b[N_POLYS];
    gf128_t   *El_a[N_POLYS], *Eh_a[N_POLYS], *El_b[N_POLYS], *Eh_b[N_POLYS];
    gf128_t   *T_row_l[N_POLYS], *T_row_h[N_POLYS];
    gf128_t   *W_state_p, *W_B_M, *W_B_O;
    /* Stage 5 FRI */
    gf128_t   *Tfl_a, *Tfh_a, *Tfl_b, *Tfh_b, *Efl_a, *Efh_a, *Efl_b, *Efh_b;
    gf128_t   *F_lo[LOG_K + 1], *F_hi[LOG_K + 1];
    /* Frobenius LUTs */
    __m512i    fb128_lo[16][4], fb128_hi[16][4];
    __m512i    fb256_ll_lo[16][4], fb256_ll_hi[16][4];
    __m512i    fb256_lh_lo[16][4], fb256_lh_hi[16][4];
    __m512i    fb256_hl_lo[16][4], fb256_hl_hi[16][4];
    __m512i    fb256_hh_lo[16][4], fb256_hh_hi[16][4];
} ss_mem_t;

static void *ss_alloc64(size_t sz) {
    size_t psz = (sz + 63u) & ~((size_t)63u);
    void *p = aligned_alloc(64, psz ? psz : 64u);
    if (!p) { fprintf(stderr, "[FATAL] ss_alloc64(%zu) OOM!\n", sz); exit(1); }
    return p;
}

static void ss_mem_init(ss_mem_t *m) {
    memset(m, 0, sizeof(*m));
    m->inputs  = (uint8_t *)ss_alloc64((size_t)N_HASHES * 64u);
    m->X_bytes = (uint8_t *)ss_alloc64((size_t)N_ROUNDS * 64u * X_STRIDE);
    m->Y_bytes = (uint8_t *)ss_alloc64((size_t)N_ROUNDS * 64u * X_STRIDE);
    for (int p = 0; p < N_POLYS; p++) m->polys[p] = (uint8_t *)ss_alloc64(N_BYTES_POLY);
    for (int c = 0; c < SS_N_CHUNKS; c++) {
        m->polys_lo[c] = (__m512i *)ss_alloc64((size_t)N_K * 64u);
        m->polys_hi[c] = (__m512i *)ss_alloc64((size_t)N_K * 64u);
    }
    m->work_lo = (__m512i *)ss_alloc64((size_t)N_K * 64u);
    m->work_hi = (__m512i *)ss_alloc64((size_t)N_K * 64u);
    m->tree0   = (uint8_t (*)[QROM_DIGEST_BYTES])ss_alloc64((size_t)(2u * N_LEAVES0) * QROM_DIGEST_BYTES);
    m->q_chunk_roots = (uint8_t (*)[SS_N_CHUNKS][QROM_DIGEST_BYTES])ss_alloc64((size_t)MAX_WORKERS * SS_CR_STRIDE * SS_N_CHUNKS * QROM_DIGEST_BYTES);
    for (int r = 0; r < SS_FRI_ROUNDS; r++)
        m->fri_trees[r] = (uint8_t (*)[QROM_DIGEST_BYTES])ss_alloc64((size_t)(2u * SS_FRI_N_LEAVES[r]) * QROM_DIGEST_BYTES);

    for (int d = 0; d <= LOG_HASHES; d++) {
        size_t cnt = (size_t)N_HASHES >> d; if (cnt < 16) cnt = 16;
        m->eq_hash_lvl[d] = (ss_fe_t *)ss_alloc64(cnt * sizeof(ss_fe_t));
        m->eq_h_lo[d]     = (gf128_t *)ss_alloc64(cnt * sizeof(gf128_t));
#ifndef SS_STD128
        m->eq_h_hi[d]     = (gf128_t *)ss_alloc64(cnt * sizeof(gf128_t));
#endif
    }
    m->eq_psi_lo = (__m512i *)ss_alloc64((N_HASHES >> 2) * sizeof(__m512i));
#ifndef SS_STD128
    m->eq_psi_hi = (__m512i *)ss_alloc64((N_HASHES >> 2) * sizeof(__m512i));
#endif

    size_t sz_xy_a = (size_t)N_ROUNDS * 2u * N_HASHES * sizeof(gf128_t);
    size_t sz_xy_b = (size_t)N_ROUNDS * N_HASHES * sizeof(gf128_t);
    m->X_al = (gf128_t *)ss_alloc64(sz_xy_a); m->Y_al = (gf128_t *)ss_alloc64(sz_xy_a);
    m->X_bl = (gf128_t *)ss_alloc64(sz_xy_b); m->Y_bl = (gf128_t *)ss_alloc64(sz_xy_b);
#ifndef SS_STD128
    m->X_ah = (gf128_t *)ss_alloc64(sz_xy_a); m->Y_ah = (gf128_t *)ss_alloc64(sz_xy_a);
    m->X_bh = (gf128_t *)ss_alloc64(sz_xy_b); m->Y_bh = (gf128_t *)ss_alloc64(sz_xy_b);
#endif

    size_t add_n = 1u << SS_ADDER_VARS;
    for (int k = 0; k < 6; k++) {
        m->add_l[k] = (gf128_t *)ss_alloc64(add_n * sizeof(gf128_t));
#ifndef SS_STD128
        m->add_h[k] = (gf128_t *)ss_alloc64(add_n * sizeof(gf128_t));
#endif
    }
    m->add_eq  = (ss_fe_t *)ss_alloc64((add_n >> 1) * sizeof(ss_fe_t));
    m->add_eql = (gf128_t *)ss_alloc64((add_n >> 1) * sizeof(gf128_t));
#ifndef SS_STD128
    m->add_eqh = (gf128_t *)ss_alloc64((add_n >> 1) * sizeof(gf128_t));
#endif

    m->w_con = (ss_fe_t *)ss_alloc64((size_t)SS_MAX_CONSTRAINTS * sizeof(ss_fe_t));
    for (int k = 0; k < 16; k++) {
        size_t sn = (size_t)N_HASHES * sizeof(gf128_t);
        m->sub_vl_a[k] = (gf128_t *)ss_alloc64(sn); m->sub_vl_b[k] = (gf128_t *)ss_alloc64(sn >> 1);
        m->sub_cl_a[k] = (gf128_t *)ss_alloc64(sn); m->sub_cl_b[k] = (gf128_t *)ss_alloc64(sn >> 1);
#ifndef SS_STD128
        m->sub_vh_a[k] = (gf128_t *)ss_alloc64(sn); m->sub_vh_b[k] = (gf128_t *)ss_alloc64(sn >> 1);
        m->sub_ch_a[k] = (gf128_t *)ss_alloc64(sn); m->sub_ch_b[k] = (gf128_t *)ss_alloc64(sn >> 1);
#endif
    }
    for (int p = 0; p < N_POLYS; p++) {
        size_t so = (size_t)N_OUTER * sizeof(gf128_t), sk = (size_t)N_K * sizeof(gf128_t);
        m->Tl_a[p] = (gf128_t *)ss_alloc64(so); m->Tl_b[p] = (gf128_t *)ss_alloc64(so >> 1);
        m->El_a[p] = (gf128_t *)ss_alloc64(so); m->El_b[p] = (gf128_t *)ss_alloc64(so >> 1);
        m->T_row_l[p] = (gf128_t *)ss_alloc64(sk);
#ifndef SS_STD128
        m->Th_a[p] = (gf128_t *)ss_alloc64(so >> 1); m->Th_b[p] = (gf128_t *)ss_alloc64(so >> 1);
        m->Eh_a[p] = (gf128_t *)ss_alloc64(so);      m->Eh_b[p] = (gf128_t *)ss_alloc64(so >> 1);
        m->T_row_h[p] = (gf128_t *)ss_alloc64(sk);
#endif
    }
    m->W_state_p = (gf128_t *)ss_alloc64(12u * 512u * sizeof(gf128_t));
    m->W_B_M     = (gf128_t *)ss_alloc64(512u * sizeof(gf128_t));
    m->W_B_O     = (gf128_t *)ss_alloc64(512u * sizeof(gf128_t));

    size_t sk = (size_t)N_K * sizeof(gf128_t);
    m->Tfl_a = (gf128_t *)ss_alloc64(sk); m->Tfl_b = (gf128_t *)ss_alloc64(sk >> 1);
    m->Efl_a = (gf128_t *)ss_alloc64(sk); m->Efl_b = (gf128_t *)ss_alloc64(sk >> 1);
#ifndef SS_STD128
    m->Tfh_a = (gf128_t *)ss_alloc64(sk); m->Tfh_b = (gf128_t *)ss_alloc64(sk >> 1);
    m->Efh_a = (gf128_t *)ss_alloc64(sk); m->Efh_b = (gf128_t *)ss_alloc64(sk >> 1);
#endif
    for (int i = 0; i <= LOG_K; i++) {
        size_t cnt = (size_t)N_RS >> i; if (cnt < 16) cnt = 16;
        m->F_lo[i] = (gf128_t *)ss_alloc64(cnt * sizeof(gf128_t));
#ifndef SS_STD128
        m->F_hi[i] = (gf128_t *)ss_alloc64(cnt * sizeof(gf128_t));
#endif
    }
}

/* ==================== STAGE 1: 16-CORE P_512 WITNESS (SUPPORTS WAN SLICE!) ==================== */
typedef struct {
    const uint8_t *inputs;
    uint32_t       hh_begin, hh_end;
    uint8_t       *X_bytes, *Y_bytes;
    uint8_t       *polys[N_POLYS];
} ss_wit_ctx_t;

static void ss_stage1_wit_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_wit_ctx_t *ctx = (ss_wit_ctx_t *)vctx;
    uint32_t tot = ctx->hh_end - ctx->hh_begin;
    uint32_t b0 = ctx->hh_begin + (tot * (uint32_t)tid) / (uint32_t)nt;
    uint32_t b1 = ctx->hh_begin + (tot * (uint32_t)(tid + 1)) / (uint32_t)nt;

    const __m512i id_mat  = _mm512_set1_epi64((long long)GFNI_ID_MAT);
    const __m512i aes_mat = _mm512_set1_epi64((long long)GFNI_AES_MAT);
    const __m512i sh_p    = _mm512_load_si512(GROSTL_SHIFT_P_MASK);
    const __m512i base_rc = _mm512_setr_epi64(0x00, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70);

    uint8_t st_m[64 * 128] __attribute__((aligned(64)));
    uint8_t st_o[64 * 128] __attribute__((aligned(64)));
    uint8_t st_x[N_ROUNDS][64 * 128] __attribute__((aligned(64)));
    uint8_t st_y[N_ROUNDS][64 * 128] __attribute__((aligned(64)));

    for (uint32_t h_hi = b0; h_hi < b1; h_hi++) {
        uint32_t h_base = h_hi << 7;
        for (int g = 0; g < 8; g++) {
            __m512i m0[16], st[16], xr[16], yr[16];
            for (int i = 0; i < 16; i++) {
                m0[i] = _mm512_loadu_si512(ctx->inputs + (size_t)(h_base + g * 16 + i) * 64u);
                st[i] = m0[i];
            }
            transpose_16x64_u8_store(m0, st_m, g);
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
                    st[i + 0] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_p, _mm512_gf2p8affine_epi64_epi8(y0, aes_mat, 0x63)));
                    st[i + 1] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_p, _mm512_gf2p8affine_epi64_epi8(y1, aes_mat, 0x63)));
                    st[i + 2] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_p, _mm512_gf2p8affine_epi64_epi8(y2, aes_mat, 0x63)));
                    st[i + 3] = grostl_mixbytes_avx512(_mm512_permutexvar_epi8(sh_p, _mm512_gf2p8affine_epi64_epi8(y3, aes_mat, 0x63)));
                }
                transpose_16x64_u8_store(xr, st_x[r], g);
                transpose_16x64_u8_store(yr, st_y[r], g);
            }
            __m512i out_blk[16];
            for (int i = 0; i < 16; i++) out_blk[i] = _mm512_xor_si512(st[i], m0[i]);
            transpose_16x64_u8_store(out_blk, st_o, g);
        }
        for (int r = 0; r < N_ROUNDS; r++) {
            for (int c = 0; c < 64; c++) {
                size_t dst = ((size_t)r * 64u + (size_t)c) * X_STRIDE + h_base;
                _mm512_storeu_si512(ctx->X_bytes + dst,      _mm512_loadu_si512(&st_x[r][c * 128]));
                _mm512_storeu_si512(ctx->X_bytes + dst + 64, _mm512_loadu_si512(&st_x[r][c * 128 + 64]));
                _mm512_storeu_si512(ctx->Y_bytes + dst,      _mm512_loadu_si512(&st_y[r][c * 128]));
                _mm512_storeu_si512(ctx->Y_bytes + dst + 64, _mm512_loadu_si512(&st_y[r][c * 128 + 64]));
            }
        }
        const uint8_t *srcs[12] = {
            st_m, st_y[0], st_y[1], st_y[2], st_y[3], st_y[4],
            st_y[5], st_y[6], st_y[7], st_y[8], st_y[9], st_o
        };
        for (int s = 0; s < 12; s++) {
            int p_idx = s >> 2, loc = s & 3;
            uint8_t *dst_p = ctx->polys[p_idx] + ((size_t)h_hi * 4u + (size_t)loc) * 8192u;
            for (int c = 0; c < 64; c++) {
                const uint8_t *cb = srcs[s] + c * 128;
                __m512i v0 = _mm512_loadu_si512(cb + 0), v1 = _mm512_loadu_si512(cb + 64);
                for (int b = 0; b < 8; b++) {
                    __mmask64 m0k = _mm512_test_epi8_mask(v0, _mm512_set1_epi8((char)(1u << b)));
                    __mmask64 m1k = _mm512_test_epi8_mask(v1, _mm512_set1_epi8((char)(1u << b)));
                    uint8_t *bp = dst_p + (size_t)(c * 8 + b) * 16u;
                    memcpy(bp + 0, &m0k, 8); memcpy(bp + 8, &m1k, 8);
                }
            }
        }
    }
}

/* ==================== STAGE 2: 2-STAGE L3-HOT GFNI + L1D VPCLMULQDQ RS21/RS22 NTT ==================== */
typedef struct {
    const uint8_t *polys[N_POLYS];
    __m512i       *polys_lo[SS_N_CHUNKS], *polys_hi[SS_N_CHUNKS];
} ss_split_ctx_t;

static void ss_split_polys_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_split_ctx_t *ctx = (ss_split_ctx_t *)vctx;
    uint32_t j_per = N_K / (uint32_t)nt, j0 = (uint32_t)tid * j_per, j1 = j0 + j_per;
    static const uint8_t __attribute__((aligned(64))) idx_even_b[64] = {
         0, 2, 4, 6, 8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48,50,52,54,56,58,60,62,
        64,66,68,70,72,74,76,78,80,82,84,86,88,90,92,94,96,98,100,102,104,106,108,110,112,114,116,118,120,122,124,126
    };
    static const uint8_t __attribute__((aligned(64))) idx_odd_b[64] = {
         1, 3, 5, 7, 9,11,13,15,17,19,21,23,25,27,29,31,33,35,37,39,41,43,45,47,49,51,53,55,57,59,61,63,
        65,67,69,71,73,75,77,79,81,83,85,87,89,91,93,95,97,99,101,103,105,107,109,111,113,115,117,119,121,123,125,127
    };
    const __m512i idx_even = _mm512_load_si512(idx_even_b), idx_odd = _mm512_load_si512(idx_odd_b);
    for (int m = 0; m < N_POLYS; m++) {
        const uint8_t *src = ctx->polys[m];
        __m512i *lo = ctx->polys_lo[m], *hi = ctx->polys_hi[m];
        for (uint32_t j = j0; j < j1; j++) {
            const uint8_t *p = src + (size_t)j * 128u;
            __m512i za = _mm512_loadu_si512(p + 0), zb = _mm512_loadu_si512(p + 64);
            lo[j] = _mm512_permutex2var_epi8(za, idx_even, zb);
            hi[j] = _mm512_permutex2var_epi8(za, idx_odd,  zb);
        }
    }
}

/* Evaluate micro-block of `M = 1 << SS_AS_D` (`32` or `64`) points from `(lo, hi)` through bottom `SS_AS_D` levels!
 * First converts `(mlo, mhi)` from bit-packed `g_beta` basis to polynomial-basis `gf128_t` via `g_beta_vpshufb`,
 * then applies the final `SS_AS_D` `VPCLMULQDQ` butterfly levels strictly inside L1D cache! */
static inline void ss_microblock_ntt(
    uint32_t mb_x, const __m512i *mlo, const __m512i *mhi, __m512i *out_a, __m512i *out_b
) {
    const uint32_t M = 1u << SS_AS_D;
    for (uint32_t j = 0; j < M; j += 2u) {
        __m512i raw4[4] = {
            _mm512_unpacklo_epi8(mlo[j + 0u], mhi[j + 0u]), _mm512_unpackhi_epi8(mlo[j + 0u], mhi[j + 0u]),
            _mm512_unpacklo_epi8(mlo[j + 1u], mhi[j + 1u]), _mm512_unpackhi_epi8(mlo[j + 1u], mhi[j + 1u])
        };
        __m512i poly4[4];
        apply_vpshufb_16x_zmm4(raw4, g_beta_vpshufb_lo, g_beta_vpshufb_hi, poly4);
        out_a[j + 0u] = poly4[0]; out_b[j + 0u] = poly4[1];
        out_a[j + 1u] = poly4[2]; out_b[j + 1u] = poly4[3];
    }
    uint32_t top_bits = mb_x >> SS_AS_D;
    for (int i = SS_AS_D - 1; i >= 0; i--) {
        gf128_t top_tw = gf128_zero();
        uint32_t tb = top_bits;
        while (tb) {
            int b = __builtin_ctz(tb);
            top_tw = gf128_add(top_tw, g_as_wb[i][SS_AS_D + b]);
            tb &= tb - 1u;
        }
        uint32_t half = 1u << i, stride = half << 1;
        for (uint32_t blk = 0; blk < M; blk += stride) {
            gf128_t tw = gf128_add(top_tw, g_as_tw_lo_blk[i][blk]);
            __m512i vtw = gf128_bcast_x4(tw);
            for (uint32_t j = 0; j < half; j++) {
                __m512i ea = out_a[blk + j], oa = out_a[blk + j + half];
                __m512i u0a = _mm512_xor_si512(ea, gf128_mul_x4(vtw, oa));
                out_a[blk + j] = u0a; out_a[blk + j + half] = _mm512_xor_si512(u0a, oa);
                __m512i eb = out_b[blk + j], ob = out_b[blk + j + half];
                __m512i u0b = _mm512_xor_si512(eb, gf128_mul_x4(vtw, ob));
                out_b[blk + j] = u0b; out_b[blk + j + half] = _mm512_xor_si512(u0b, ob);
            }
        }
    }
}

/* Fused 2-Level Radix-4 NTT Top Worker (`lv` and `lv-1` fused into 1 DRAM pass -> 2x less DRAM bandwidth!)
 * Touches 4 lo + 4 hi = 8 streams per tile, fitting 100% inside Zen 5's 12-way L1D with ZERO conflict misses! */
typedef struct {
    const __m512i *src_lo, *src_hi;
    __m512i       *work_lo, *work_hi;
    uint32_t       x_part_base;
    int            level_hi; /* Runs `level_hi` and `level_hi - 1` together! */
} ss_ntt_top4_ctx_t;

static void ss_ntt_top4_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_ntt_top4_ctx_t *ctx = (ss_ntt_top4_ctx_t *)vctx;
    int i_hi = ctx->level_hi, i_lo = i_hi - 1;
    uint32_t q_step = 1u << i_lo;       /* 1/4 of a radix-4 block */
    uint32_t h_step = 1u << i_hi;       /* 1/2 of a radix-4 block */
    uint32_t stride = 1u << (i_hi + 1); /* full radix-4 block */
    uint32_t total_quads = N_K >> 2;    /* 131,072 quads */
    uint32_t q_per = total_quads / (uint32_t)nt;
    uint32_t q0 = (uint32_t)tid * q_per, q1 = q0 + q_per;
    const __m512i *slo = ctx->src_lo ? ctx->src_lo : ctx->work_lo;
    const __m512i *shi = ctx->src_hi ? ctx->src_hi : ctx->work_hi;
    __m512i *dlo = ctx->work_lo, *dhi = ctx->work_hi;

    for (uint32_t q = q0; q < q1; ) {
        uint32_t blk_id = q >> i_lo, j0 = q & (q_step - 1u);
        uint32_t blk = blk_id * stride;
        uint32_t take = q_step - j0;
        if (q + take > q1) take = q1 - q;

        gfni_tw_t tw_h  = g_gfni_tw[i_hi - SS_AS_D][(ctx->x_part_base | blk) >> (i_hi + 1)];
        gfni_tw_t tw_l0 = g_gfni_tw[i_lo - SS_AS_D][(ctx->x_part_base | blk) >> (i_lo + 1)];
        gfni_tw_t tw_l1 = g_gfni_tw[i_lo - SS_AS_D][(ctx->x_part_base | (blk + h_step)) >> (i_lo + 1)];

        __m512i h_w0 = _mm512_set1_epi8((char)tw_h.w0),  h_wc = _mm512_set1_epi8((char)tw_h.w1c);
        __m512i h_w1 = _mm512_set1_epi8((char)tw_h.w1),  h_ws = _mm512_set1_epi8((char)tw_h.wsum);
        __m512i a_w0 = _mm512_set1_epi8((char)tw_l0.w0), a_wc = _mm512_set1_epi8((char)tw_l0.w1c);
        __m512i a_w1 = _mm512_set1_epi8((char)tw_l0.w1), a_ws = _mm512_set1_epi8((char)tw_l0.wsum);
        __m512i b_w0 = _mm512_set1_epi8((char)tw_l1.w0), b_wc = _mm512_set1_epi8((char)tw_l1.w1c);
        __m512i b_w1 = _mm512_set1_epi8((char)tw_l1.w1), b_ws = _mm512_set1_epi8((char)tw_l1.wsum);

        for (uint32_t k = 0; k < take; k++) {
            uint32_t idx0 = blk + j0 + k;
            uint32_t idx1 = idx0 + q_step, idx2 = idx0 + h_step, idx3 = idx2 + q_step;
            __m512i l0 = slo[idx0], h0 = shi[idx0], l1 = slo[idx1], h1 = shi[idx1];
            __m512i l2 = slo[idx2], h2 = shi[idx2], l3 = slo[idx3], h3 = shi[idx3];
            gfni_bfly_64x(&l0, &h0, &l2, &h2, h_w0, h_wc, h_w1, h_ws);
            gfni_bfly_64x(&l1, &h1, &l3, &h3, h_w0, h_wc, h_w1, h_ws);
            gfni_bfly_64x(&l0, &h0, &l1, &h1, a_w0, a_wc, a_w1, a_ws);
            gfni_bfly_64x(&l2, &h2, &l3, &h3, b_w0, b_wc, b_w1, b_ws);
            dlo[idx0] = l0; dhi[idx0] = h0; dlo[idx1] = l1; dhi[idx1] = h1;
            dlo[idx2] = l2; dhi[idx2] = h2; dlo[idx3] = l3; dhi[idx3] = h3;
        }
        q += take;
    }
}

typedef struct {
    __m512i *work_lo, *work_hi;
    uint32_t x_part_base;
    int      chunk_c;
    uint8_t (*q_chunk_roots)[SS_N_CHUNKS][QROM_DIGEST_BYTES];
} ss_ntt_bot_ctx_t;

static void ss_ntt_bot_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt; (void)scr;
    ss_ntt_bot_ctx_t *ctx = (ss_ntt_bot_ctx_t *)vctx;
    uint32_t slice_off = (uint32_t)tid * 32768u;
    uint32_t slice_x_base = ctx->x_part_base + slice_off;

    __m512i *wlo = ctx->work_lo + slice_off, *whi = ctx->work_hi + slice_off;
    /* Levels 14, 13, 12 inside 32,768-pt core slice */
    for (int i = 14; i >= 12; i--) {
        uint32_t half = 1u << i, stride = half << 1;
        for (uint32_t blk = 0; blk < 32768u; blk += stride) {
            gfni_tw_t tw = g_gfni_tw[i - SS_AS_D][(slice_x_base | blk) >> (i + 1)];
            __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
            __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
            for (uint32_t j = 0; j < half; j++)
                gfni_bfly_64x(&wlo[blk + j], &whi[blk + j], &wlo[blk + j + half], &whi[blk + j + half], vw0, vwc, vw1, vws);
        }
    }

    const uint32_t M = 1u << SS_AS_D;
    uint8_t (*cr_base)[SS_N_CHUNKS][QROM_DIGEST_BYTES] = ctx->q_chunk_roots + (size_t)tid * SS_CR_STRIDE;
    __m512i ma[64], mb[64];

    for (uint32_t sb = 0; sb < 32768u; sb += 4096u) {
        uint32_t sb_x = slice_x_base + sb;
        __m512i *slo = wlo + sb, *shi = whi + sb;
        /* Levels 11 .. SS_AS_D in private L2 (`4,096` pts = `512 KB`)! */
        for (int i = 11; i >= SS_AS_D; i--) {
            uint32_t half = 1u << i, stride = half << 1;
            for (uint32_t blk = 0; blk < 4096u; blk += stride) {
                gfni_tw_t tw = g_gfni_tw[i - SS_AS_D][(sb_x | blk) >> (i + 1)];
                __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                for (uint32_t j = 0; j < half; j++)
                    gfni_bfly_64x(&slo[blk + j], &shi[blk + j], &slo[blk + j + half], &shi[blk + j + half], vw0, vwc, vw1, vws);
            }
        }
        /* Micro-blocks of `M = 32` (`RS21`) or `64` (`RS22`) points in L1D + 100% 4-way GFNI leaf+parent hashing! */
        for (uint32_t mb_off = 0; mb_off < 4096u; mb_off += M) {
            uint32_t mb_x = sb_x + mb_off;
            ss_microblock_ntt(mb_x, slo + mb_off, shi + mb_off, ma, mb);
            uint32_t loc_leaf_base = (sb + mb_off) >> 1;
            uint8_t blks[4][64], d4[4][QROM_DIGEST_BYTES];
            uint8_t p_pairs[8][QROM_DIGEST_BYTES], p_out[8][QROM_DIGEST_BYTES], r_out[4][QROM_DIGEST_BYTES];
            for (uint32_t lf = 0; lf < (M >> 1); lf += 4u) {
                /* Hash 4 leaves at once -> 100% 4-way GFNI on leaves, level-1 parents, AND level-2 chunk roots! */
                for (uint32_t g = 0; g < 2u; g++) {
                    uint32_t l0 = lf + 2u * g;
                    _mm512_storeu_si512(blks[0], ma[2u * l0 + 0u]); _mm512_storeu_si512(blks[1], mb[2u * l0 + 0u]);
                    _mm512_storeu_si512(blks[2], ma[2u * l0 + 1u]); _mm512_storeu_si512(blks[3], mb[2u * l0 + 1u]);
                    ss_hash_64_to_dig_4x(blks, d4);
                    memcpy(p_pairs[0], d4[0], QROM_DIGEST_BYTES); memcpy(p_pairs[1], d4[1], QROM_DIGEST_BYTES);
                    memcpy(p_pairs[2], d4[2], QROM_DIGEST_BYTES); memcpy(p_pairs[3], d4[3], QROM_DIGEST_BYTES);

                    _mm512_storeu_si512(blks[0], ma[2u * (l0 + 1u) + 0u]); _mm512_storeu_si512(blks[1], mb[2u * (l0 + 1u) + 0u]);
                    _mm512_storeu_si512(blks[2], ma[2u * (l0 + 1u) + 1u]); _mm512_storeu_si512(blks[3], mb[2u * (l0 + 1u) + 1u]);
                    ss_hash_64_to_dig_4x(blks, d4);
                    memcpy(p_pairs[4], d4[0], QROM_DIGEST_BYTES); memcpy(p_pairs[5], d4[1], QROM_DIGEST_BYTES);
                    memcpy(p_pairs[6], d4[2], QROM_DIGEST_BYTES); memcpy(p_pairs[7], d4[3], QROM_DIGEST_BYTES);

                    qrom_parents_4x(p_pairs, &p_out[4u * g]);
                }
                qrom_parents_4x(p_out, r_out);
                for (uint32_t k = 0; k < 4u; k++)
                    memcpy(cr_base[loc_leaf_base + lf + k][ctx->chunk_c], r_out[k], QROM_DIGEST_BYTES);
            }
        }
    }
}

/* Direct 16-Core Block-Sharded L2-Tiled Sparse GFNI Query Evaluator (`~5 ms` vs `~40-60 ms`! 16x less DRAM!)
 * Splits `N_BLK` across all 16 cores so each core streams ONLY `1/16` of `polys_lo/hi` (`4 MB`/chunk) ONCE from DRAM
 * in `256 KB` L2-resident strips, accumulating into pre-faulted `work_lo/work_hi` (`ZERO` malloc/page-faults)! */
typedef struct {
    const __m512i  *plo, *phi;
    __m512i        *part_lo, *part_hi; /* [nt][n_unique][M] inside pre-faulted m->work_lo / m->work_hi! */
    uint32_t        n_unique;
    const uint32_t *u_indices;
    int             chunk_c;
    gf128_t       (*leaf0_out)[SS_N_CHUNKS][2][8];
} ss_qext_direct_ctx_t;

static void ss_qext_block_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_qext_direct_ctx_t *ctx = (ss_qext_direct_ctx_t *)vctx;
    const uint32_t M       = 1u << SS_AS_D;
    const int      LOG_BLK = LOG_K - SS_AS_D;
    const uint32_t nu      = ctx->n_unique;
    if (nu == 0u) return;

    int log_nt = 0; while ((1 << log_nt) < nt) log_nt++;
    const int      log_bp  = LOG_BLK - log_nt;
    const uint32_t b_per   = 1u << log_bp;
    const uint32_t b0      = (uint32_t)tid * b_per;
    const uint32_t QB_MAX  = (SS_AS_D == 5) ? 4u : 2u; /* `acc_lo + acc_hi` = 16 KB -> 100% L1D-resident! */
    const uint32_t BT      = 64u;                       /* `64 * M * 128B` = 256-512 KB -> 100% L2-resident! */

    gfni_tw_t *W_tw = (gfni_tw_t *)malloc((size_t)nu * b_per * sizeof(gfni_tw_t));
    uint16_t   W16[16384]; /* Safe for any nt in {1, 2, 4, 8, 16} */
    for (uint32_t q = 0; q < nu; q++) {
        uint32_t idx  = ctx->u_indices[q];
        uint32_t mb_x = (2u * idx) & ~(M - 1u);
        uint16_t alpha[16];
        for (int k = 0; k < LOG_BLK; k++) {
            int i = SS_AS_D + k;
            alpha[k] = g_what_flat[k][mb_x >> (i + 1)] ^ (uint16_t)((mb_x >> i) & 1u);
        }
        uint16_t w_top = 1u;
        for (int k = log_bp; k < LOG_BLK; k++)
            if (((uint32_t)tid >> (k - log_bp)) & 1u) w_top = gf16_mul_s(w_top, alpha[k]);
        W16[0] = w_top;
        for (int k = 0; k < log_bp; k++) {
            uint32_t step = 1u << k;
            uint16_t ak = alpha[k];
            for (uint32_t j = 0; j < step; j++) W16[j + step] = gf16_mul_s(W16[j], ak);
        }
        gfni_tw_t *dst_w = W_tw + (size_t)q * b_per;
        for (uint32_t j = 0; j < b_per; j++) dst_w[j] = make_gfni_tw(W16[j]);
    }

    __m512i *my_lo = ctx->part_lo + (size_t)tid * nu * M;
    __m512i *my_hi = ctx->part_hi + (size_t)tid * nu * M;
    memset(my_lo, 0, (size_t)nu * M * sizeof(__m512i));
    memset(my_hi, 0, (size_t)nu * M * sizeof(__m512i));

    __m512i acc_lo[4][64] __attribute__((aligned(64)));
    __m512i acc_hi[4][64] __attribute__((aligned(64)));

    const __m512i *plo = ctx->plo, *phi = ctx->phi;
    for (uint32_t jt = 0; jt < b_per; jt += BT) {
        uint32_t j_end = jt + BT; if (j_end > b_per) j_end = b_per;
        for (uint32_t qb = 0; qb < nu; qb += QB_MAX) {
            uint32_t cnt = nu - qb; if (cnt > QB_MAX) cnt = QB_MAX;
            for (uint32_t q = 0; q < cnt; q++) {
                memcpy(acc_lo[q], my_lo + (size_t)(qb + q) * M, (size_t)M * sizeof(__m512i));
                memcpy(acc_hi[q], my_hi + (size_t)(qb + q) * M, (size_t)M * sizeof(__m512i));
            }
            for (uint32_t j = jt; j < j_end; j++) {
                const __m512i *blo = plo + (size_t)(b0 + j) * M;
                const __m512i *bhi = phi + (size_t)(b0 + j) * M;
                for (uint32_t q = 0; q < cnt; q++) {
                    gfni_tw_t tw = W_tw[(size_t)(qb + q) * b_per + j];
                    __m512i vw0 = _mm512_set1_epi8((char)tw.w0), vwc = _mm512_set1_epi8((char)tw.w1c);
                    __m512i vw1 = _mm512_set1_epi8((char)tw.w1), vws = _mm512_set1_epi8((char)tw.wsum);
                    __m512i *alo = acc_lo[q], *ahi = acc_hi[q];
                    for (uint32_t r = 0; r < M; r++)
                        gfni_madd_64x(&alo[r], &ahi[r], blo[r], bhi[r], vw0, vwc, vw1, vws);
                }
            }
            for (uint32_t q = 0; q < cnt; q++) {
                memcpy(my_lo + (size_t)(qb + q) * M, acc_lo[q], (size_t)M * sizeof(__m512i));
                memcpy(my_hi + (size_t)(qb + q) * M, acc_hi[q], (size_t)M * sizeof(__m512i));
            }
        }
    }
    free(W_tw);
}

static void ss_qext_reduce_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_qext_direct_ctx_t *ctx = (ss_qext_direct_ctx_t *)vctx;
    const uint32_t M  = 1u << SS_AS_D;
    const uint32_t nu = ctx->n_unique;
    uint32_t q0 = (nu * (uint32_t)tid) / (uint32_t)nt;
    uint32_t q1 = (nu * (uint32_t)(tid + 1)) / (uint32_t)nt;
    __m512i sum_lo[64] __attribute__((aligned(64)));
    __m512i sum_hi[64] __attribute__((aligned(64)));
    __m512i ma[64], mb[64];

    for (uint32_t q = q0; q < q1; q++) {
        memcpy(sum_lo, ctx->part_lo + (size_t)q * M, (size_t)M * sizeof(__m512i));
        memcpy(sum_hi, ctx->part_hi + (size_t)q * M, (size_t)M * sizeof(__m512i));
        for (int t = 1; t < nt; t++) {
            const __m512i *pl = ctx->part_lo + ((size_t)t * nu + q) * M;
            const __m512i *ph = ctx->part_hi + ((size_t)t * nu + q) * M;
            for (uint32_t r = 0; r < M; r++) {
                sum_lo[r] = _mm512_xor_si512(sum_lo[r], pl[r]);
                sum_hi[r] = _mm512_xor_si512(sum_hi[r], ph[r]);
            }
        }
        uint32_t idx  = ctx->u_indices[q];
        uint32_t mb_x = (2u * idx) & ~(M - 1u);
        uint32_t loc  = idx - (mb_x >> 1);
        ss_microblock_ntt(mb_x, sum_lo, sum_hi, ma, mb);
        _mm512_storeu_si512(&ctx->leaf0_out[q][ctx->chunk_c][0][0], ma[2u * loc + 0u]);
        _mm512_storeu_si512(&ctx->leaf0_out[q][ctx->chunk_c][0][4], mb[2u * loc + 0u]);
        _mm512_storeu_si512(&ctx->leaf0_out[q][ctx->chunk_c][1][0], ma[2u * loc + 1u]);
        _mm512_storeu_si512(&ctx->leaf0_out[q][ctx->chunk_c][1][4], mb[2u * loc + 1u]);
    }
}

typedef struct {
    const uint8_t (*q_chunk_roots)[SS_N_CHUNKS][QROM_DIGEST_BYTES];
    uint8_t       (*tree0)[QROM_DIGEST_BYTES];
    uint32_t        leaf_part_base;
} ss_merge_tree0_ctx_t;

static void ss_merge_tree0_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt; (void)scr;
    ss_merge_tree0_ctx_t *ctx = (ss_merge_tree0_ctx_t *)vctx;
    const uint8_t (*cr)[SS_N_CHUNKS][QROM_DIGEST_BYTES] = ctx->q_chunk_roots + (size_t)tid * SS_CR_STRIDE;
    uint32_t leaf_base = ctx->leaf_part_base + (uint32_t)tid * SS_Q_LEAVES_PER_TID;
    uint8_t (*leaf_dst)[QROM_DIGEST_BYTES] = ctx->tree0 + N_LEAVES0 + leaf_base;

    for (uint32_t lf = 0; lf < SS_Q_LEAVES_PER_TID; lf += 4u) {
        uint8_t p01[8][QROM_DIGEST_BYTES], h01[4][QROM_DIGEST_BYTES], p2[8][QROM_DIGEST_BYTES];
        for (int k = 0; k < 4; k++) {
            memcpy(p01[2 * k + 0], cr[lf + (uint32_t)k][0], QROM_DIGEST_BYTES);
            memcpy(p01[2 * k + 1], cr[lf + (uint32_t)k][1], QROM_DIGEST_BYTES);
        }
        qrom_parents_4x(p01, h01);
        for (int k = 0; k < 4; k++) {
            memcpy(p2[2 * k + 0], h01[k],                  QROM_DIGEST_BYTES);
            memcpy(p2[2 * k + 1], cr[lf + (uint32_t)k][2], QROM_DIGEST_BYTES);
        }
        qrom_parents_4x(p2, &leaf_dst[lf]);
    }
    /* Build this core's 16,384-leaf subtree inside `tree0` */
    uint32_t lvl_off = N_LEAVES0 >> 1, base_i = leaf_base >> 1, cnt = SS_Q_LEAVES_PER_TID >> 1;
    while (cnt >= 1u) {
        if (cnt >= 4u) {
            for (uint32_t i = 0; i < cnt; i += 4u)
                qrom_parents_4x(&ctx->tree0[2u * (lvl_off + base_i + i)], &ctx->tree0[lvl_off + base_i + i]);
        } else {
            for (uint32_t i = 0; i < cnt; i++)
                qrom_parent_dig(ctx->tree0[2u * (lvl_off + base_i + i)], ctx->tree0[2u * (lvl_off + base_i + i) + 1u], ctx->tree0[lvl_off + base_i + i]);
        }
        lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
    }
}

/* ==================== STAGE 3A, ADDER, 3B, 4, 5 AVX-512 WORKERS ==================== */
typedef struct { const gf128_t *eq_h; __m512i *eq_psi; } ss_psi_eq_ctx_t;

static void ss_psi_eq_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_psi_eq_ctx_t *ctx = (ss_psi_eq_ctx_t *)vctx;
    uint32_t h_per = N_HASHES / (uint32_t)nt, h0 = (uint32_t)tid * h_per;
    for (uint32_t off = 0; off < h_per; off += 64u) {
        const gf128_t *s = ctx->eq_h + h0 + off;
        __m512i *ep = ctx->eq_psi + ((h0 + off) >> 2);
        __m512i in0[4], in1[4], in2[4], in3[4], a[4], b[4], c[4], d[4];
        for (int g = 0; g < 4; g++) {
            in0[g] = _mm512_loadu_si512(&s[ 0 + 4 * g]); in1[g] = _mm512_loadu_si512(&s[16 + 4 * g]);
            in2[g] = _mm512_loadu_si512(&s[32 + 4 * g]); in3[g] = _mm512_loadu_si512(&s[48 + 4 * g]);
        }
        apply_vpshufb_16x_zmm4(in0, g_psi_vpshufb_lo, g_psi_vpshufb_hi, a);
        apply_vpshufb_16x_zmm4(in1, g_psi_vpshufb_lo, g_psi_vpshufb_hi, b);
        apply_vpshufb_16x_zmm4(in2, g_psi_vpshufb_lo, g_psi_vpshufb_hi, c);
        apply_vpshufb_16x_zmm4(in3, g_psi_vpshufb_lo, g_psi_vpshufb_hi, d);
        for (int g = 0; g < 4; g++) {
            __m512i ab01 = _mm512_shuffle_i32x4(a[g], b[g], 0x44), ab23 = _mm512_shuffle_i32x4(a[g], b[g], 0xEE);
            __m512i cd01 = _mm512_shuffle_i32x4(c[g], d[g], 0x44), cd23 = _mm512_shuffle_i32x4(c[g], d[g], 0xEE);
            ep[4 * g + 0] = _mm512_shuffle_i32x4(ab01, cd01, 0x88);
            ep[4 * g + 1] = _mm512_shuffle_i32x4(ab01, cd01, 0xDD);
            ep[4 * g + 2] = _mm512_shuffle_i32x4(ab23, cd23, 0x88);
            ep[4 * g + 3] = _mm512_shuffle_i32x4(ab23, cd23, 0xDD);
        }
    }
}

/* Stage 3A Round 0 (Pure GF(2^8) VGF2P8MULB + Honest-Zero Fast Path — ZERO VPCLMULQDQ!) */
typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    const __m512i *eq_psi_lo, *eq_psi_hi;
    const ss_fe_t *eq_cell_r0, *gam_A, *gam_B;
    ss_fe_t        p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} ss_r0_ctx_t;

static void ss_zc_r0_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_r0_ctx_t *ctx = (ss_r0_ctx_t *)vctx;
    uint32_t s_per = (uint32_t)(N_ROUNDS * 32) / (uint32_t)nt, s0 = (uint32_t)tid * s_per, s1 = s0 + s_per;
    const __m512i v2 = _mm512_set1_epi8(2), v1 = _mm512_set1_epi8(1);
    ss_fe_t acc_q0 = ss_zero(), acc_q2 = ss_zero(), acc_q3 = ss_zero();

    for (uint32_t slot = s0; slot < s1; slot++) {
        uint32_t r = slot >> 5, p = slot & 31u;
        size_t rp_off = ((size_t)r * 64u + 2u * p) * X_STRIDE;
        const uint8_t *xev = ctx->X_bytes + rp_off, *xod = xev + X_STRIDE;
        const uint8_t *yev = ctx->Y_bytes + rp_off, *yod = yev + X_STRIDE;
        __m512i a0_l = _mm512_setzero_si512(), b0_l = _mm512_setzero_si512();
        __m512i a2_l = _mm512_setzero_si512(), b2_l = _mm512_setzero_si512();
        __m512i a3_l = _mm512_setzero_si512(), b3_l = _mm512_setzero_si512();
#ifndef SS_STD128
        __m512i a0_h = _mm512_setzero_si512(), b0_h = _mm512_setzero_si512();
        __m512i a2_h = _mm512_setzero_si512(), b2_h = _mm512_setzero_si512();
        __m512i a3_h = _mm512_setzero_si512(), b3_h = _mm512_setzero_si512();
#endif
        int has_nz0 = 0;
        for (uint32_t h = 0; h < N_HASHES; h += 64) {
            __m512i x0 = _mm512_loadu_si512(xev + h), x1 = _mm512_loadu_si512(xod + h);
            __m512i y0 = _mm512_loadu_si512(yev + h), y1 = _mm512_loadu_si512(yod + h);
            __m512i dx = _mm512_xor_si512(x0, x1),   dy = _mm512_xor_si512(y0, y1);
            const __m512i *ep_l = ctx->eq_psi_lo + (h >> 2);
#ifndef SS_STD128
            const __m512i *ep_h = ctx->eq_psi_hi + (h >> 2);
#endif
            __m512i v0a = _mm512_xor_si512(_mm512_gf2p8mul_epi8(_mm512_gf2p8mul_epi8(x0, x0), y0), x0);
            __m512i v0b = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x0, _mm512_gf2p8mul_epi8(y0, y0)), y0);
            if (__builtin_expect((_mm512_test_epi8_mask(v0a, v0a) | _mm512_test_epi8_mask(v0b, v0b)) != 0, 0)) {
                has_nz0 = 1;
                __m512i vq = _mm512_setzero_si512();
                for (int q = 0; q < 16; q++) {
                    __m512i s0a = _mm512_shuffle_epi8(v0a, vq), s0b = _mm512_shuffle_epi8(v0b, vq);
                    a0_l = _mm512_xor_si512(a0_l, _mm512_gf2p8mul_epi8(s0a, ep_l[q]));
                    b0_l = _mm512_xor_si512(b0_l, _mm512_gf2p8mul_epi8(s0b, ep_l[q]));
#ifndef SS_STD128
                    a0_h = _mm512_xor_si512(a0_h, _mm512_gf2p8mul_epi8(s0a, ep_h[q]));
                    b0_h = _mm512_xor_si512(b0_h, _mm512_gf2p8mul_epi8(s0b, ep_h[q]));
#endif
                    vq = _mm512_add_epi8(vq, v1);
                }
            }
            __m512i x2 = _mm512_xor_si512(x0, _mm512_gf2p8mul_epi8(dx, v2)), y2 = _mm512_xor_si512(y0, _mm512_gf2p8mul_epi8(dy, v2));
            __m512i x3 = _mm512_xor_si512(x2, dx), y3 = _mm512_xor_si512(y2, dy);
            __m512i v2a = _mm512_xor_si512(_mm512_gf2p8mul_epi8(_mm512_gf2p8mul_epi8(x2, x2), y2), x2);
            __m512i v2b = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x2, _mm512_gf2p8mul_epi8(y2, y2)), y2);
            __m512i v3a = _mm512_xor_si512(_mm512_gf2p8mul_epi8(_mm512_gf2p8mul_epi8(x3, x3), y3), x3);
            __m512i v3b = _mm512_xor_si512(_mm512_gf2p8mul_epi8(x3, _mm512_gf2p8mul_epi8(y3, y3)), y3);
            __m512i vq = _mm512_setzero_si512();
            for (int q = 0; q < 16; q++) {
                __m512i el = ep_l[q];
                __m512i s2a = _mm512_shuffle_epi8(v2a, vq), s2b = _mm512_shuffle_epi8(v2b, vq);
                __m512i s3a = _mm512_shuffle_epi8(v3a, vq), s3b = _mm512_shuffle_epi8(v3b, vq);
                a2_l = _mm512_xor_si512(a2_l, _mm512_gf2p8mul_epi8(s2a, el)); b2_l = _mm512_xor_si512(b2_l, _mm512_gf2p8mul_epi8(s2b, el));
                a3_l = _mm512_xor_si512(a3_l, _mm512_gf2p8mul_epi8(s3a, el)); b3_l = _mm512_xor_si512(b3_l, _mm512_gf2p8mul_epi8(s3b, el));
#ifndef SS_STD128
                __m512i eh = ep_h[q];
                a2_h = _mm512_xor_si512(a2_h, _mm512_gf2p8mul_epi8(s2a, eh)); b2_h = _mm512_xor_si512(b2_h, _mm512_gf2p8mul_epi8(s2b, eh));
                a3_h = _mm512_xor_si512(a3_h, _mm512_gf2p8mul_epi8(s3a, eh)); b3_h = _mm512_xor_si512(b3_h, _mm512_gf2p8mul_epi8(s3b, eh));
#endif
                vq = _mm512_add_epi8(vq, v1);
            }
        }
        ss_fe_t wA = ss_mul(ctx->gam_A[r], ctx->eq_cell_r0[p]), wB = ss_mul(ctx->gam_B[r], ctx->eq_cell_r0[p]);
#ifdef SS_STD128
        if (__builtin_expect(has_nz0, 0)) acc_q0 = ss_add(acc_q0, ss_add(ss_mul(wA, psi_inv_zmm(a0_l)), ss_mul(wB, psi_inv_zmm(b0_l))));
        acc_q2 = ss_add(acc_q2, ss_add(ss_mul(wA, psi_inv_zmm(a2_l)), ss_mul(wB, psi_inv_zmm(b2_l))));
        acc_q3 = ss_add(acc_q3, ss_add(ss_mul(wA, psi_inv_zmm(a3_l)), ss_mul(wB, psi_inv_zmm(b3_l))));
#else
        if (__builtin_expect(has_nz0, 0)) {
            gf256_t g0a = { psi_inv_zmm(a0_l), psi_inv_zmm(a0_h) }, g0b = { psi_inv_zmm(b0_l), psi_inv_zmm(b0_h) };
            acc_q0 = gf256_add(acc_q0, gf256_add(gf256_mul(wA, g0a), gf256_mul(wB, g0b)));
        }
        gf256_t g2a = { psi_inv_zmm(a2_l), psi_inv_zmm(a2_h) }, g2b = { psi_inv_zmm(b2_l), psi_inv_zmm(b2_h) };
        gf256_t g3a = { psi_inv_zmm(a3_l), psi_inv_zmm(a3_h) }, g3b = { psi_inv_zmm(b3_l), psi_inv_zmm(b3_h) };
        acc_q2 = gf256_add(acc_q2, gf256_add(gf256_mul(wA, g2a), gf256_mul(wB, g2b)));
        acc_q3 = gf256_add(acc_q3, gf256_add(gf256_mul(wA, g3a), gf256_mul(wB, g3b)));
#endif
    }
    ctx->p_q0[tid] = acc_q0; ctx->p_q2[tid] = acc_q2; ctx->p_q3[tid] = acc_q3;
}

/* Stage 3A Rounds 1..5 (SoA fold_k_bytes_64_vpshufb + Unreduced 4-Way VPCLMULQDQ!) */
typedef struct {
    const uint8_t *X_bytes, *Y_bytes;
    const gf128_t *eq_h_lo, *eq_h_hi;
    const ss_fe_t *eq_rem, *gam_A, *gam_B;
    __m512i        lut_lo_l[32][4], lut_hi_l[32][4], lut_lo_h[32][4], lut_hi_h[32][4];
    int            rk;
    gf128_t       *X_lo_out, *X_hi_out, *Y_lo_out, *Y_hi_out;
    ss_fe_t        p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} ss_zc_stream_ctx_t;

static void ss_zc_stream_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_zc_stream_ctx_t *ctx = (ss_zc_stream_ctx_t *)vctx;
    int rk = ctx->rk, n_fold = 1 << rk, n_pairs = 32 >> rk;
    uint32_t h_per = N_HASHES / (uint32_t)nt, h_base = (uint32_t)tid * h_per;
    ss_fe_t acc_q0 = ss_zero(), acc_q2 = ss_zero(), acc_q3 = ss_zero();
    __m512i x0_l[16], x1_l[16], y0_l[16], y1_l[16];
#ifndef SS_STD128
    __m512i x0_h[16], x1_h[16], y0_h[16], y1_h[16];
#endif

    for (int r = 0; r < N_ROUNDS; r++) {
        const uint8_t *Xr = ctx->X_bytes + (size_t)r * 64u * X_STRIDE + h_base;
        const uint8_t *Yr = ctx->Y_bytes + (size_t)r * 64u * X_STRIDE + h_base;
        ss_fe_t gA = ctx->gam_A[r], gB = ctx->gam_B[r];
        for (int p = 0; p < n_pairs; p++) {
            const uint8_t *xev = Xr + (size_t)(2 * p * n_fold) * X_STRIDE;
            const uint8_t *xod = Xr + (size_t)((2 * p + 1) * n_fold) * X_STRIDE;
            const uint8_t *yev = Yr + (size_t)(2 * p * n_fold) * X_STRIDE;
            const uint8_t *yod = Yr + (size_t)((2 * p + 1) * n_fold) * X_STRIDE;
#ifdef SS_STD128
            __m512i a0_l = _mm512_setzero_si512(), a0_h = _mm512_setzero_si512(), b0_l = _mm512_setzero_si512(), b0_h = _mm512_setzero_si512();
            __m512i a2_l = _mm512_setzero_si512(), a2_h = _mm512_setzero_si512(), b2_l = _mm512_setzero_si512(), b2_h = _mm512_setzero_si512();
            __m512i a3_l = _mm512_setzero_si512(), a3_h = _mm512_setzero_si512(), b3_l = _mm512_setzero_si512(), b3_h = _mm512_setzero_si512();
#else
            gf256_unred_acc_t a0, b0, a2, b2, a3, b3;
            gf256_acc_zero(&a0); gf256_acc_zero(&b0); gf256_acc_zero(&a2); gf256_acc_zero(&b2); gf256_acc_zero(&a3); gf256_acc_zero(&b3);
#endif
            for (uint32_t hl = 0; hl < h_per; hl += 64u) {
                fold_k_bytes_64_vpshufb(xev + hl, n_fold, ctx->lut_lo_l, ctx->lut_hi_l, x0_l);
                fold_k_bytes_64_vpshufb(xod + hl, n_fold, ctx->lut_lo_l, ctx->lut_hi_l, x1_l);
                fold_k_bytes_64_vpshufb(yev + hl, n_fold, ctx->lut_lo_l, ctx->lut_hi_l, y0_l);
                fold_k_bytes_64_vpshufb(yod + hl, n_fold, ctx->lut_lo_l, ctx->lut_hi_l, y1_l);
#ifndef SS_STD128
                fold_k_bytes_64_vpshufb(xev + hl, n_fold, ctx->lut_lo_h, ctx->lut_hi_h, x0_h);
                fold_k_bytes_64_vpshufb(xod + hl, n_fold, ctx->lut_lo_h, ctx->lut_hi_h, x1_h);
                fold_k_bytes_64_vpshufb(yev + hl, n_fold, ctx->lut_lo_h, ctx->lut_hi_h, y0_h);
                fold_k_bytes_64_vpshufb(yod + hl, n_fold, ctx->lut_lo_h, ctx->lut_hi_h, y1_h);
#endif
                const gf128_t *ehl = ctx->eq_h_lo + h_base + hl;
#ifndef SS_STD128
                const gf128_t *ehh = ctx->eq_h_hi + h_base + hl;
#endif
                for (int q = 0; q < 16; q++) {
                    if (rk == 5 && ctx->X_lo_out) {
                        size_t dst = (size_t)r * (2u * N_HASHES) + 2u * (h_base + hl + 4u * (uint32_t)q);
                        __m512i il = _mm512_setr_epi64(0,1, 8,9,   2,3, 10,11);
                        __m512i ih = _mm512_setr_epi64(4,5, 12,13, 6,7, 14,15);
                        _mm512_storeu_si512(&ctx->X_lo_out[dst + 0], _mm512_permutex2var_epi64(x0_l[q], il, x1_l[q]));
                        _mm512_storeu_si512(&ctx->X_lo_out[dst + 4], _mm512_permutex2var_epi64(x0_l[q], ih, x1_l[q]));
                        _mm512_storeu_si512(&ctx->Y_lo_out[dst + 0], _mm512_permutex2var_epi64(y0_l[q], il, y1_l[q]));
                        _mm512_storeu_si512(&ctx->Y_lo_out[dst + 4], _mm512_permutex2var_epi64(y0_l[q], ih, y1_l[q]));
#ifndef SS_STD128
                        _mm512_storeu_si512(&ctx->X_hi_out[dst + 0], _mm512_permutex2var_epi64(x0_h[q], il, x1_h[q]));
                        _mm512_storeu_si512(&ctx->X_hi_out[dst + 4], _mm512_permutex2var_epi64(x0_h[q], ih, x1_h[q]));
                        _mm512_storeu_si512(&ctx->Y_hi_out[dst + 0], _mm512_permutex2var_epi64(y0_h[q], il, y1_h[q]));
                        _mm512_storeu_si512(&ctx->Y_hi_out[dst + 4], _mm512_permutex2var_epi64(y0_h[q], ih, y1_h[q]));
#endif
                    }
#ifdef SS_STD128
                    __m512i eh = _mm512_loadu_si512(&ehl[4 * q]);
                    __m512i dx = _mm512_xor_si512(x0_l[q], x1_l[q]), dy = _mm512_xor_si512(y0_l[q], y1_l[q]);
                    __m512i xe0 = gf128_mul_x4(x0_l[q], eh), xed = gf128_mul_x4(dx, eh);
                    __m512i ye0 = gf128_mul_x4(y0_l[q], eh), yed = gf128_mul_x4(dy, eh);
                    __m512i xe2 = _mm512_xor_si512(xe0, gf128_mul_x_x4(xed)), xe3 = _mm512_xor_si512(xe2, xed);
                    __m512i ye2 = _mm512_xor_si512(ye0, gf128_mul_x_x4(yed)), ye3 = _mm512_xor_si512(ye2, yed);
                    __m512i x0s = gf128_sq_pshufb_2cl_x4(x0_l[q]), dxs = gf128_sq_pshufb_2cl_x4(dx);
                    __m512i x2s = _mm512_xor_si512(x0s, gf128_mul_x2_x4(dxs)), x3s = _mm512_xor_si512(x2s, dxs);
                    __m512i y0s = gf128_sq_pshufb_2cl_x4(y0_l[q]), dys = gf128_sq_pshufb_2cl_x4(dy);
                    __m512i y2s = _mm512_xor_si512(y0s, gf128_mul_x2_x4(dys)), y3s = _mm512_xor_si512(y2s, dys);
                    gf128_madd_unred_x4(x0s, ye0, &a0_l, &a0_h); a0_l = _mm512_xor_si512(a0_l, xe0);
                    gf128_madd_unred_x4(x2s, ye2, &a2_l, &a2_h); a2_l = _mm512_xor_si512(a2_l, xe2);
                    gf128_madd_unred_x4(x3s, ye3, &a3_l, &a3_h); a3_l = _mm512_xor_si512(a3_l, xe3);
                    gf128_madd_unred_x4(y0s, xe0, &b0_l, &b0_h); b0_l = _mm512_xor_si512(b0_l, ye0);
                    gf128_madd_unred_x4(y2s, xe2, &b2_l, &b2_h); b2_l = _mm512_xor_si512(b2_l, ye2);
                    gf128_madd_unred_x4(y3s, xe3, &b3_l, &b3_h); b3_l = _mm512_xor_si512(b3_l, ye3);
#else
                    __m512i eh_l = _mm512_loadu_si512(&ehl[4 * q]), eh_h = _mm512_loadu_si512(&ehh[4 * q]);
                    __m512i dx_l = _mm512_xor_si512(x0_l[q], x1_l[q]), dx_h = _mm512_xor_si512(x0_h[q], x1_h[q]);
                    __m512i dy_l = _mm512_xor_si512(y0_l[q], y1_l[q]), dy_h = _mm512_xor_si512(y0_h[q], y1_h[q]);
                    __m512i xe0_l, xe0_h, xed_l, xed_h, ye0_l, ye0_h, yed_l, yed_h;
                    gf256_mul_soa_x4(x0_l[q], x0_h[q], eh_l, eh_h, &xe0_l, &xe0_h);
                    gf256_mul_soa_x4(dx_l,    dx_h,    eh_l, eh_h, &xed_l, &xed_h);
                    gf256_mul_soa_x4(y0_l[q], y0_h[q], eh_l, eh_h, &ye0_l, &ye0_h);
                    gf256_mul_soa_x4(dy_l,    dy_h,    eh_l, eh_h, &yed_l, &yed_h);
                    __m512i xe2_l = _mm512_xor_si512(xe0_l, gf128_mul_x_x4(xed_l)), xe2_h = _mm512_xor_si512(xe0_h, gf128_mul_x_x4(xed_h));
                    __m512i xe3_l = _mm512_xor_si512(xe2_l, xed_l),                 xe3_h = _mm512_xor_si512(xe2_h, xed_h);
                    __m512i ye2_l = _mm512_xor_si512(ye0_l, gf128_mul_x_x4(yed_l)), ye2_h = _mm512_xor_si512(ye0_h, gf128_mul_x_x4(yed_h));
                    __m512i ye3_l = _mm512_xor_si512(ye2_l, yed_l),                 ye3_h = _mm512_xor_si512(ye2_h, yed_h);
                    __m512i x0s_l, x0s_h, dxs_l, dxs_h, y0s_l, y0s_h, dys_l, dys_h;
                    gf256_sq_soa_x4(x0_l[q], x0_h[q], &x0s_l, &x0s_h); gf256_sq_soa_x4(dx_l, dx_h, &dxs_l, &dxs_h);
                    gf256_sq_soa_x4(y0_l[q], y0_h[q], &y0s_l, &y0s_h); gf256_sq_soa_x4(dy_l, dy_h, &dys_l, &dys_h);
                    __m512i x2s_l = _mm512_xor_si512(x0s_l, gf128_mul_x2_x4(dxs_l)), x2s_h = _mm512_xor_si512(x0s_h, gf128_mul_x2_x4(dxs_h));
                    __m512i x3s_l = _mm512_xor_si512(x2s_l, dxs_l),                  x3s_h = _mm512_xor_si512(x2s_h, dxs_h);
                    __m512i y2s_l = _mm512_xor_si512(y0s_l, gf128_mul_x2_x4(dys_l)), y2s_h = _mm512_xor_si512(y0s_h, gf128_mul_x2_x4(dys_h));
                    __m512i y3s_l = _mm512_xor_si512(y2s_l, dys_l),                  y3s_h = _mm512_xor_si512(y2s_h, dys_h);
                    gf256_madd_unred_soa_x4(x0s_l, x0s_h, ye0_l, ye0_h, &a0); a0.p0_lo = _mm512_xor_si512(a0.p0_lo, xe0_l); a0.pm_lo = _mm512_xor_si512(a0.pm_lo, _mm512_xor_si512(xe0_l, xe0_h));
                    gf256_madd_unred_soa_x4(x2s_l, x2s_h, ye2_l, ye2_h, &a2); a2.p0_lo = _mm512_xor_si512(a2.p0_lo, xe2_l); a2.pm_lo = _mm512_xor_si512(a2.pm_lo, _mm512_xor_si512(xe2_l, xe2_h));
                    gf256_madd_unred_soa_x4(x3s_l, x3s_h, ye3_l, ye3_h, &a3); a3.p0_lo = _mm512_xor_si512(a3.p0_lo, xe3_l); a3.pm_lo = _mm512_xor_si512(a3.pm_lo, _mm512_xor_si512(xe3_l, xe3_h));
                    gf256_madd_unred_soa_x4(y0s_l, y0s_h, xe0_l, xe0_h, &b0); b0.p0_lo = _mm512_xor_si512(b0.p0_lo, ye0_l); b0.pm_lo = _mm512_xor_si512(b0.pm_lo, _mm512_xor_si512(ye0_l, ye0_h));
                    gf256_madd_unred_soa_x4(y2s_l, y2s_h, xe2_l, xe2_h, &b2); b2.p0_lo = _mm512_xor_si512(b2.p0_lo, ye2_l); b2.pm_lo = _mm512_xor_si512(b2.pm_lo, _mm512_xor_si512(ye2_l, ye2_h));
                    gf256_madd_unred_soa_x4(y3s_l, y3s_h, xe3_l, xe3_h, &b3); b3.p0_lo = _mm512_xor_si512(b3.p0_lo, ye3_l); b3.pm_lo = _mm512_xor_si512(b3.pm_lo, _mm512_xor_si512(ye3_l, ye3_h));
#endif
                }
            }
            ss_fe_t wA = (rk == 5) ? gA : ss_mul(gA, ctx->eq_rem[p]);
            ss_fe_t wB = (rk == 5) ? gB : ss_mul(gB, ctx->eq_rem[p]);
#ifdef SS_STD128
            acc_q0 = ss_add(acc_q0, ss_add(ss_mul(wA, gf128_hsum_x4(gf128_reduce_x4(a0_l, a0_h))), ss_mul(wB, gf128_hsum_x4(gf128_reduce_x4(b0_l, b0_h)))));
            acc_q2 = ss_add(acc_q2, ss_add(ss_mul(wA, gf128_hsum_x4(gf128_reduce_x4(a2_l, a2_h))), ss_mul(wB, gf128_hsum_x4(gf128_reduce_x4(b2_l, b2_h)))));
            acc_q3 = ss_add(acc_q3, ss_add(ss_mul(wA, gf128_hsum_x4(gf128_reduce_x4(a3_l, a3_h))), ss_mul(wB, gf128_hsum_x4(gf128_reduce_x4(b3_l, b3_h)))));
#else
            acc_q0 = gf256_add(acc_q0, gf256_add(gf256_mul(wA, gf256_acc_finish(&a0)), gf256_mul(wB, gf256_acc_finish(&b0))));
            acc_q2 = gf256_add(acc_q2, gf256_add(gf256_mul(wA, gf256_acc_finish(&a2)), gf256_mul(wB, gf256_acc_finish(&b2))));
            acc_q3 = gf256_add(acc_q3, gf256_add(gf256_mul(wA, gf256_acc_finish(&a3)), gf256_mul(wB, gf256_acc_finish(&b3))));
#endif
        }
    }
    ctx->p_q0[tid] = acc_q0; ctx->p_q2[tid] = acc_q2; ctx->p_q3[tid] = acc_q3;
}

/* Stage 3A Rounds 6..LOG_ZC-1 (4-way AVX-512 Fold + Eval) */
typedef struct {
    const gf128_t *X_lo_in, *X_hi_in, *Y_lo_in, *Y_hi_in;
    gf128_t       *X_lo_out, *X_hi_out, *Y_lo_out, *Y_hi_out;
    const gf128_t *eq_h_lo, *eq_h_hi;
    const ss_fe_t *gam_A, *gam_B;
    ss_fe_t        z_prev;
    uint32_t       n_out;
    ss_fe_t        p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} ss_zc_mat_ctx_t;

static void ss_zc_mat_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_zc_mat_ctx_t *ctx = (ss_zc_mat_ctx_t *)vctx;
    uint32_t pairs = ctx->n_out >> 1, p_per = pairs / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * p_per, p1 = (tid == nt - 1) ? pairs : (p0 + p_per);
    ss_fe_t t0 = ss_zero(), t2 = ss_zero(), t3 = ss_zero();
#ifdef SS_STD128
    __m512i vzl = gf128_bcast_x4(ctx->z_prev);
#else
    __m512i vzl = gf128_bcast_x4(ctx->z_prev.lo), vzh = gf128_bcast_x4(ctx->z_prev.hi);
#endif
    for (int r = 0; r < N_ROUNDS; r++) {
        const gf128_t *xli = ctx->X_lo_in + (size_t)r * 2u * ctx->n_out, *yli = ctx->Y_lo_in + (size_t)r * 2u * ctx->n_out;
        gf128_t       *xlo = ctx->X_lo_out + (size_t)r * ctx->n_out,     *ylo = ctx->Y_lo_out + (size_t)r * ctx->n_out;
#ifndef SS_STD128
        const gf128_t *xhi = ctx->X_hi_in + (size_t)r * 2u * ctx->n_out, *yhi = ctx->Y_hi_in + (size_t)r * 2u * ctx->n_out;
        gf128_t       *xho = ctx->X_hi_out + (size_t)r * ctx->n_out,     *yho = ctx->Y_hi_out + (size_t)r * ctx->n_out;
#endif
        __m512i al0 = _mm512_setzero_si512(), al2 = _mm512_setzero_si512(), al3 = _mm512_setzero_si512();
        __m512i bl0 = _mm512_setzero_si512(), bl2 = _mm512_setzero_si512(), bl3 = _mm512_setzero_si512();
#ifndef SS_STD128
        __m512i ah0 = _mm512_setzero_si512(), ah2 = _mm512_setzero_si512(), ah3 = _mm512_setzero_si512();
        __m512i bh0 = _mm512_setzero_si512(), bh2 = _mm512_setzero_si512(), bh3 = _mm512_setzero_si512();
#endif
        uint32_t p = p0;
        for (; p + 4u <= p1; p += 4u) {
            uint32_t i_out = 2u * p, i_in = 4u * p;
            __m512i xa0l, xb0l, xa1l, xb1l, ya0l, yb0l, ya1l, yb1l;
            deinterleave_x4(_mm512_loadu_si512(&xli[i_in +  0]), _mm512_loadu_si512(&xli[i_in +  4]), &xa0l, &xb0l);
            deinterleave_x4(_mm512_loadu_si512(&xli[i_in +  8]), _mm512_loadu_si512(&xli[i_in + 12]), &xa1l, &xb1l);
            deinterleave_x4(_mm512_loadu_si512(&yli[i_in +  0]), _mm512_loadu_si512(&yli[i_in +  4]), &ya0l, &yb0l);
            deinterleave_x4(_mm512_loadu_si512(&yli[i_in +  8]), _mm512_loadu_si512(&yli[i_in + 12]), &ya1l, &yb1l);
#ifdef SS_STD128
            __m512i xf0 = _mm512_xor_si512(xa0l, gf128_mul_x4(vzl, _mm512_xor_si512(xa0l, xb0l)));
            __m512i xf1 = _mm512_xor_si512(xa1l, gf128_mul_x4(vzl, _mm512_xor_si512(xa1l, xb1l)));
            __m512i yf0 = _mm512_xor_si512(ya0l, gf128_mul_x4(vzl, _mm512_xor_si512(ya0l, yb0l)));
            __m512i yf1 = _mm512_xor_si512(ya1l, gf128_mul_x4(vzl, _mm512_xor_si512(ya1l, yb1l)));
            _mm512_storeu_si512(&xlo[i_out + 0], xf0); _mm512_storeu_si512(&xlo[i_out + 4], xf1);
            _mm512_storeu_si512(&ylo[i_out + 0], yf0); _mm512_storeu_si512(&ylo[i_out + 4], yf1);
            __m512i x0, x1, y0, y1;
            deinterleave_x4(xf0, xf1, &x0, &x1); deinterleave_x4(yf0, yf1, &y0, &y1);
            __m512i dx = _mm512_xor_si512(x0, x1), dy = _mm512_xor_si512(y0, y1);
            __m512i x2 = _mm512_xor_si512(x0, gf128_mul_x_x4(dx)), y2 = _mm512_xor_si512(y0, gf128_mul_x_x4(dy));
            __m512i x3 = _mm512_xor_si512(x2, dx), y3 = _mm512_xor_si512(y2, dy);
            __m512i eq = _mm512_loadu_si512(&ctx->eq_h_lo[p]);
            __m512i xy0 = gf128_mul_x4(x0, y0), xy2 = gf128_mul_x4(x2, y2), xy3 = gf128_mul_x4(x3, y3);
            al0 = _mm512_xor_si512(al0, gf128_mul_x4(eq, _mm512_xor_si512(gf128_mul_x4(x0, xy0), x0)));
            bl0 = _mm512_xor_si512(bl0, gf128_mul_x4(eq, _mm512_xor_si512(gf128_mul_x4(y0, xy0), y0)));
            al2 = _mm512_xor_si512(al2, gf128_mul_x4(eq, _mm512_xor_si512(gf128_mul_x4(x2, xy2), x2)));
            bl2 = _mm512_xor_si512(bl2, gf128_mul_x4(eq, _mm512_xor_si512(gf128_mul_x4(y2, xy2), y2)));
            al3 = _mm512_xor_si512(al3, gf128_mul_x4(eq, _mm512_xor_si512(gf128_mul_x4(x3, xy3), x3)));
            bl3 = _mm512_xor_si512(bl3, gf128_mul_x4(eq, _mm512_xor_si512(gf128_mul_x4(y3, xy3), y3)));
#else
            __m512i xa0h, xb0h, xa1h, xb1h, ya0h, yb0h, ya1h, yb1h;
            deinterleave_x4(_mm512_loadu_si512(&xhi[i_in +  0]), _mm512_loadu_si512(&xhi[i_in +  4]), &xa0h, &xb0h);
            deinterleave_x4(_mm512_loadu_si512(&xhi[i_in +  8]), _mm512_loadu_si512(&xhi[i_in + 12]), &xa1h, &xb1h);
            deinterleave_x4(_mm512_loadu_si512(&yhi[i_in +  0]), _mm512_loadu_si512(&yhi[i_in +  4]), &ya0h, &yb0h);
            deinterleave_x4(_mm512_loadu_si512(&yhi[i_in +  8]), _mm512_loadu_si512(&yhi[i_in + 12]), &ya1h, &yb1h);
            __m512i pl, ph, xf0l, xf0h, xf1l, xf1h, yf0l, yf0h, yf1l, yf1h;
            gf256_mul_soa_x4(vzl, vzh, _mm512_xor_si512(xa0l, xb0l), _mm512_xor_si512(xa0h, xb0h), &pl, &ph);
            xf0l = _mm512_xor_si512(xa0l, pl); xf0h = _mm512_xor_si512(xa0h, ph);
            gf256_mul_soa_x4(vzl, vzh, _mm512_xor_si512(xa1l, xb1l), _mm512_xor_si512(xa1h, xb1h), &pl, &ph);
            xf1l = _mm512_xor_si512(xa1l, pl); xf1h = _mm512_xor_si512(xa1h, ph);
            gf256_mul_soa_x4(vzl, vzh, _mm512_xor_si512(ya0l, yb0l), _mm512_xor_si512(ya0h, yb0h), &pl, &ph);
            yf0l = _mm512_xor_si512(ya0l, pl); yf0h = _mm512_xor_si512(ya0h, ph);
            gf256_mul_soa_x4(vzl, vzh, _mm512_xor_si512(ya1l, yb1l), _mm512_xor_si512(ya1h, yb1h), &pl, &ph);
            yf1l = _mm512_xor_si512(ya1l, pl); yf1h = _mm512_xor_si512(ya1h, ph);
            _mm512_storeu_si512(&xlo[i_out + 0], xf0l); _mm512_storeu_si512(&xlo[i_out + 4], xf1l);
            _mm512_storeu_si512(&xho[i_out + 0], xf0h); _mm512_storeu_si512(&xho[i_out + 4], xf1h);
            _mm512_storeu_si512(&ylo[i_out + 0], yf0l); _mm512_storeu_si512(&ylo[i_out + 4], yf1l);
            _mm512_storeu_si512(&yho[i_out + 0], yf0h); _mm512_storeu_si512(&yho[i_out + 4], yf1h);

            __m512i x0l, x1l, x0h, x1h, y0l, y1l, y0h, y1h;
            deinterleave_x4(xf0l, xf1l, &x0l, &x1l); deinterleave_x4(xf0h, xf1h, &x0h, &x1h);
            deinterleave_x4(yf0l, yf1l, &y0l, &y1l); deinterleave_x4(yf0h, yf1h, &y0h, &y1h);
            __m512i dxl = _mm512_xor_si512(x0l, x1l), dxh = _mm512_xor_si512(x0h, x1h);
            __m512i dyl = _mm512_xor_si512(y0l, y1l), dyh = _mm512_xor_si512(y0h, y1h);
            __m512i x2l = _mm512_xor_si512(x0l, gf128_mul_x_x4(dxl)), x2h = _mm512_xor_si512(x0h, gf128_mul_x_x4(dxh));
            __m512i y2l = _mm512_xor_si512(y0l, gf128_mul_x_x4(dyl)), y2h = _mm512_xor_si512(y0h, gf128_mul_x_x4(dyh));
            __m512i x3l = _mm512_xor_si512(x2l, dxl), x3h = _mm512_xor_si512(x2h, dxh);
            __m512i y3l = _mm512_xor_si512(y2l, dyl), y3h = _mm512_xor_si512(y2h, dyh);
            __m512i eql = _mm512_loadu_si512(&ctx->eq_h_lo[p]), eqh = _mm512_loadu_si512(&ctx->eq_h_hi[p]);
            __m512i xl[3] = {x0l, x2l, x3l}, xh[3] = {x0h, x2h, x3h}, yl[3] = {y0l, y2l, y3l}, yh[3] = {y0h, y2h, y3h};
            __m512i *al[3] = {&al0, &al2, &al3}, *ah[3] = {&ah0, &ah2, &ah3}, *bl[3] = {&bl0, &bl2, &bl3}, *bh[3] = {&bh0, &bh2, &bh3};
            for (int t = 0; t < 3; t++) {
                __m512i xyl, xyh, x2yl, x2yh, xy2l, xy2h, eal, eah, ebl, ebh;
                gf256_mul_soa_x4(xl[t], xh[t], yl[t], yh[t], &xyl, &xyh);
                gf256_mul_soa_x4(xl[t], xh[t], xyl, xyh, &x2yl, &x2yh);
                gf256_mul_soa_x4(yl[t], yh[t], xyl, xyh, &xy2l, &xy2h);
                gf256_mul_soa_x4(eql, eqh, _mm512_xor_si512(x2yl, xl[t]), _mm512_xor_si512(x2yh, xh[t]), &eal, &eah);
                gf256_mul_soa_x4(eql, eqh, _mm512_xor_si512(xy2l, yl[t]), _mm512_xor_si512(xy2h, yh[t]), &ebl, &ebh);
                *al[t] = _mm512_xor_si512(*al[t], eal); *ah[t] = _mm512_xor_si512(*ah[t], eah);
                *bl[t] = _mm512_xor_si512(*bl[t], ebl); *bh[t] = _mm512_xor_si512(*bh[t], ebh);
            }
#endif
        }
#ifdef SS_STD128
        t0 = ss_add(t0, ss_add(ss_mul(ctx->gam_A[r], gf128_hsum_x4(al0)), ss_mul(ctx->gam_B[r], gf128_hsum_x4(bl0))));
        t2 = ss_add(t2, ss_add(ss_mul(ctx->gam_A[r], gf128_hsum_x4(al2)), ss_mul(ctx->gam_B[r], gf128_hsum_x4(bl2))));
        t3 = ss_add(t3, ss_add(ss_mul(ctx->gam_A[r], gf128_hsum_x4(al3)), ss_mul(ctx->gam_B[r], gf128_hsum_x4(bl3))));
#else
        t0 = gf256_add(t0, gf256_add(gf256_mul(ctx->gam_A[r], gf256_hsum_soa(al0, ah0)), gf256_mul(ctx->gam_B[r], gf256_hsum_soa(bl0, bh0))));
        t2 = gf256_add(t2, gf256_add(gf256_mul(ctx->gam_A[r], gf256_hsum_soa(al2, ah2)), gf256_mul(ctx->gam_B[r], gf256_hsum_soa(bl2, bh2))));
        t3 = gf256_add(t3, gf256_add(gf256_mul(ctx->gam_A[r], gf256_hsum_soa(al3, ah3)), gf256_mul(ctx->gam_B[r], gf256_hsum_soa(bl3, bh3))));
#endif
        for (; p < p1; p++) {
            uint32_t i_out = 2u * p, i_in = 4u * p;
            ss_fe_t xv[2], yv[2];
            for (int k = 0; k < 2; k++) {
#ifdef SS_STD128
                ss_fe_t xa = xli[i_in+2*k], xb = xli[i_in+2*k+1], ya = yli[i_in+2*k], yb = yli[i_in+2*k+1];
                xv[k] = ss_add(xa, ss_mul(ctx->z_prev, ss_add(xa, xb))); yv[k] = ss_add(ya, ss_mul(ctx->z_prev, ss_add(ya, yb)));
                xlo[i_out+k] = xv[k]; ylo[i_out+k] = yv[k];
#else
                ss_fe_t xa = {xli[i_in+2*k], xhi[i_in+2*k]}, xb = {xli[i_in+2*k+1], xhi[i_in+2*k+1]};
                ss_fe_t ya = {yli[i_in+2*k], yhi[i_in+2*k]}, yb = {yli[i_in+2*k+1], yhi[i_in+2*k+1]};
                xv[k] = gf256_add(xa, gf256_mul(ctx->z_prev, gf256_add(xa, xb)));
                yv[k] = gf256_add(ya, gf256_mul(ctx->z_prev, gf256_add(ya, yb)));
                xlo[i_out+k] = xv[k].lo; xho[i_out+k] = xv[k].hi; ylo[i_out+k] = yv[k].lo; yho[i_out+k] = yv[k].hi;
#endif
            }
            ss_fe_t dx = ss_add(xv[0], xv[1]), dy = ss_add(yv[0], yv[1]);
            ss_fe_t x2 = ss_add(xv[0], ss_mul_base(dx, g_w2_ext)), y2 = ss_add(yv[0], ss_mul_base(dy, g_w2_ext));
            ss_fe_t x3 = ss_add(xv[0], ss_mul_base(dx, g_w3_ext)), y3 = ss_add(yv[0], ss_mul_base(dy, g_w3_ext));
#ifdef SS_STD128
            ss_fe_t eq = ctx->eq_h_lo[p];
#else
            ss_fe_t eq = { ctx->eq_h_lo[p], ctx->eq_h_hi[p] };
#endif
            ss_fe_t xs[3] = {xv[0], x2, x3}, ys[3] = {yv[0], y2, y3}, *ts[3] = {&t0, &t2, &t3};
            for (int t = 0; t < 3; t++) {
                ss_fe_t xy = ss_mul(xs[t], ys[t]);
                ss_fe_t fA = ss_add(ss_mul(xs[t], xy), xs[t]), fB = ss_add(ss_mul(ys[t], xy), ys[t]);
                *ts[t] = ss_add(*ts[t], ss_mul(eq, ss_add(ss_mul(ctx->gam_A[r], fA), ss_mul(ctx->gam_B[r], fB))));
            }
        }
    }
    ctx->p_q0[tid] = t0; ctx->p_q2[tid] = t2; ctx->p_q3[tid] = t3;
}

/* ==================== PARALLEL 2,048-SLOT ZERO-OVERFLOW ADDER ZEROCHECK ==================== */
typedef struct {
    gf128_t       *vl[6], *vh[6];
    const gf128_t *eql, *eqh;
    ss_fe_t        gam, gam2, z_fold;
    uint32_t       half;
    int            do_fold;
    ss_fe_t        p_q0[MAX_WORKERS], p_q2[MAX_WORKERS], p_q3[MAX_WORKERS];
} ss_add_ctx_t;

static void ss_add_eval_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_add_ctx_t *ctx = (ss_add_ctx_t *)vctx;
    uint32_t p0 = ((ctx->half >> 2) * (uint32_t)tid / (uint32_t)nt) << 2;
    uint32_t p1 = (tid == nt - 1) ? ctx->half : (((ctx->half >> 2) * (uint32_t)(tid + 1) / (uint32_t)nt) << 2);
#ifdef SS_STD128
    __m512i vg = gf128_bcast_x4(ctx->gam), vg2 = gf128_bcast_x4(ctx->gam2);
    __m512i a0 = _mm512_setzero_si512(), a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    for (uint32_t p = p0; p < p1; p += 4) {
        __m512i f0[6], f1[6], df[6];
        for (int k = 0; k < 6; k++) {
            deinterleave_x4(_mm512_loadu_si512(&ctx->vl[k][2*p]), _mm512_loadu_si512(&ctx->vl[k][2*p+4]), &f0[k], &f1[k]);
            df[k] = _mm512_xor_si512(f0[k], f1[k]);
        }
        __m512i eq = _mm512_loadu_si512(&ctx->eql[p]);
        __m512i *as[3] = { &a0, &a2, &a3 };
        for (int t = 0; t < 3; t++) {
            __m512i v[6];
            for (int k = 0; k < 6; k++)
                v[k] = (t == 0) ? f0[k] : (t == 1) ? _mm512_xor_si512(f0[k], gf128_mul_x_x4(df[k])) : _mm512_xor_si512(_mm512_xor_si512(f0[k], gf128_mul_x_x4(df[k])), df[k]);
            __m512i e1 = _mm512_xor_si512(_mm512_xor_si512(v[1], v[4]), _mm512_xor_si512(v[0], v[2]));
            __m512i e2 = _mm512_xor_si512(v[3], _mm512_xor_si512(gf128_mul_x4(v[4], v[0]), gf128_mul_x4(v[2], _mm512_xor_si512(v[4], v[0]))));
            __m512i e3 = gf128_mul_x4(v[5], v[2]);
            __m512i tot = _mm512_ternarylogic_epi64(e1, gf128_mul_x4(vg, e2), gf128_mul_x4(vg2, e3), 0x96);
            *as[t] = _mm512_xor_si512(*as[t], gf128_mul_x4(eq, tot));
        }
    }
    ctx->p_q0[tid] = gf128_hsum_x4(a0); ctx->p_q2[tid] = gf128_hsum_x4(a2); ctx->p_q3[tid] = gf128_hsum_x4(a3);
#else
    __m512i vgl = gf128_bcast_x4(ctx->gam.lo), vgh = gf128_bcast_x4(ctx->gam.hi);
    __m512i vg2l = gf128_bcast_x4(ctx->gam2.lo), vg2h = gf128_bcast_x4(ctx->gam2.hi);
    gf256_unred_acc_t acc0, acc2, acc3;
    gf256_acc_zero(&acc0); gf256_acc_zero(&acc2); gf256_acc_zero(&acc3);
    for (uint32_t p = p0; p < p1; p += 4) {
        __m512i fl0[6], fl1[6], fh0[6], fh1[6], dfl[6], dfh[6];
        for (int k = 0; k < 6; k++) {
            deinterleave_x4(_mm512_loadu_si512(&ctx->vl[k][2*p]), _mm512_loadu_si512(&ctx->vl[k][2*p+4]), &fl0[k], &fl1[k]);
            deinterleave_x4(_mm512_loadu_si512(&ctx->vh[k][2*p]), _mm512_loadu_si512(&ctx->vh[k][2*p+4]), &fh0[k], &fh1[k]);
            dfl[k] = _mm512_xor_si512(fl0[k], fl1[k]); dfh[k] = _mm512_xor_si512(fh0[k], fh1[k]);
        }
        __m512i eql = _mm512_loadu_si512(&ctx->eql[p]), eqh = _mm512_loadu_si512(&ctx->eqh[p]);
        gf256_unred_acc_t *accs[3] = { &acc0, &acc2, &acc3 };
        for (int t = 0; t < 3; t++) {
            __m512i vl[6], vh[6];
            for (int k = 0; k < 6; k++) {
                vl[k] = (t == 0) ? fl0[k] : (t == 1) ? _mm512_xor_si512(fl0[k], gf128_mul_x_x4(dfl[k])) : _mm512_xor_si512(_mm512_xor_si512(fl0[k], gf128_mul_x_x4(dfl[k])), dfl[k]);
                vh[k] = (t == 0) ? fh0[k] : (t == 1) ? _mm512_xor_si512(fh0[k], gf128_mul_x_x4(dfh[k])) : _mm512_xor_si512(_mm512_xor_si512(fh0[k], gf128_mul_x_x4(dfh[k])), dfh[k]);
            }
            __m512i e1l = _mm512_xor_si512(_mm512_xor_si512(vl[1], vl[4]), _mm512_xor_si512(vl[0], vl[2]));
            __m512i e1h = _mm512_xor_si512(_mm512_xor_si512(vh[1], vh[4]), _mm512_xor_si512(vh[0], vh[2]));
            __m512i psl, psh, cpsl, cpsh, e3l, e3h, ge2l, ge2h, g2e3l, g2e3h;
            gf256_mul_soa_x4(vl[4], vh[4], vl[0], vh[0], &psl, &psh);
            gf256_mul_soa_x4(vl[2], vh[2], _mm512_xor_si512(vl[4], vl[0]), _mm512_xor_si512(vh[4], vh[0]), &cpsl, &cpsh);
            __m512i e2l = _mm512_xor_si512(vl[3], _mm512_xor_si512(psl, cpsl));
            __m512i e2h = _mm512_xor_si512(vh[3], _mm512_xor_si512(psh, cpsh));
            gf256_mul_soa_x4(vl[5], vh[5], vl[2], vh[2], &e3l, &e3h);
            gf256_mul_soa_x4(vgl, vgh, e2l, e2h, &ge2l, &ge2h);
            gf256_mul_soa_x4(vg2l, vg2h, e3l, e3h, &g2e3l, &g2e3h);
            gf256_madd_unred_soa_x4(eql, eqh, _mm512_ternarylogic_epi64(e1l, ge2l, g2e3l, 0x96),
                                              _mm512_ternarylogic_epi64(e1h, ge2h, g2e3h, 0x96), accs[t]);
        }
    }
    ctx->p_q0[tid] = gf256_acc_finish(&acc0); ctx->p_q2[tid] = gf256_acc_finish(&acc2); ctx->p_q3[tid] = gf256_acc_finish(&acc3);
#endif
}

static inline int ss_poly0_get_bit(const uint8_t *poly0, uint32_t h, int cell, int bit) {
    uint32_t hh = h >> 7, u = h & 127u;
    const uint8_t *bp = poly0 + ((size_t)hh * 4u) * 8192u + (size_t)(cell * 8 + bit) * 16u;
    return (bp[u >> 3] >> (u & 7u)) & 1;
}

static void ss_run_adder_zerocheck(
    ccd_pool_t *pool, ss_mem_t *m, qrom_fs_t *fs,
    ss_fe_t add_q0[SS_ADDER_VARS], ss_fe_t add_q2[SS_ADDER_VARS], ss_fe_t add_q3[SS_ADDER_VARS],
    ss_fe_t add_claims[5], ss_fe_t z_add_out[SS_ADDER_VARS]
) {
    ss_fe_t r_add[SS_ADDER_VARS];
    for (int k = 0; k < SS_ADDER_VARS; k++) r_add[k] = ss_fs_squeeze(fs, 120u + (uint32_t)k);
    ss_fe_t gam = ss_fs_squeeze(fs, 140), gam2 = ss_sq(gam);

    uint32_t add_n = 1u << SS_ADDER_VARS;
#ifndef SS_STD128
    for (int k = 0; k < 6; k++) memset(m->add_h[k], 0, add_n * sizeof(gf128_t));
#endif
    for (uint32_t v = 0; v < SS_STAKE_ROWS; v++) {
        uint32_t h = SS_HASH_LIMIT + v;
        int cbits[64];
        for (int i = 0; i < 64; i++) cbits[i] = ss_poly0_get_bit(m->polys[0], h, 16 + (i >> 3), i & 7);
        for (int i = 0; i < 64; i++) {
            uint32_t u = (v << 6) | (uint32_t)i;
            m->add_l[0][u] = ss_poly0_get_bit(m->polys[0], h,  0 + (i >> 3), i & 7) ? gf128_one() : gf128_zero();
            m->add_l[1][u] = ss_poly0_get_bit(m->polys[0], h,  8 + (i >> 3), i & 7) ? gf128_one() : gf128_zero();
            m->add_l[2][u] = cbits[i] ? gf128_one() : gf128_zero();
            m->add_l[3][u] = ((i < 63) ? cbits[i + 1] : 0) ? gf128_one() : gf128_zero();
            m->add_l[4][u] = ss_poly0_get_bit(m->polys[0], h, 24 + (i >> 3), i & 7) ? gf128_one() : gf128_zero();
            m->add_l[5][u] = (i == 0) ? gf128_one() : gf128_zero();
        }
    }

    int nt = pool->n_threads;
    uint32_t cur = add_n;
    for (int k = 0; k < SS_ADDER_VARS; k++) {
        uint32_t half = cur >> 1;
        ss_build_eq_lsb(r_add + k + 1, SS_ADDER_VARS - 1 - k, m->add_eq);
        for (uint32_t p = 0; p < half; p++) {
#ifdef SS_STD128
            m->add_eql[p] = m->add_eq[p];
#else
            m->add_eql[p] = m->add_eq[p].lo; m->add_eqh[p] = m->add_eq[p].hi;
#endif
        }
        ss_fe_t q0 = ss_zero(), q2 = ss_zero(), q3 = ss_zero();
        if (half >= (uint32_t)(nt * 4)) {
            ss_add_ctx_t ac;
            for (int j = 0; j < 6; j++) { ac.vl[j] = m->add_l[j]; ac.vh[j] = m->add_h[j]; }
            ac.eql = m->add_eql; ac.eqh = m->add_eqh; ac.gam = gam; ac.gam2 = gam2; ac.half = half;
            pool_run(pool, ss_add_eval_worker, &ac);
            for (int t = 0; t < nt; t++) { q0 = ss_add(q0, ac.p_q0[t]); q2 = ss_add(q2, ac.p_q2[t]); q3 = ss_add(q3, ac.p_q3[t]); }
        } else {
            gf128_t nw[3] = { gf128_zero(), g_w2_ext, g_w3_ext };
            ss_fe_t *qs[3] = { &q0, &q2, &q3 };
            for (uint32_t p = 0; p < half; p++) {
                ss_fe_t f0[6], df[6];
                for (int j = 0; j < 6; j++) {
#ifdef SS_STD128
                    f0[j] = m->add_l[j][2*p]; df[j] = ss_add(f0[j], m->add_l[j][2*p+1]);
#else
                    f0[j] = (gf256_t){m->add_l[j][2*p], m->add_h[j][2*p]};
                    df[j] = gf256_add(f0[j], (gf256_t){m->add_l[j][2*p+1], m->add_h[j][2*p+1]});
#endif
                }
                for (int t = 0; t < 3; t++) {
                    ss_fe_t v[6];
                    for (int j = 0; j < 6; j++) v[j] = ss_add(f0[j], ss_mul_base(df[j], nw[t]));
                    ss_fe_t e1 = ss_add(ss_add(v[1], v[4]), ss_add(v[0], v[2]));
                    ss_fe_t e2 = ss_add(v[3], ss_add(ss_mul(v[4], v[0]), ss_mul(v[2], ss_add(v[4], v[0]))));
                    ss_fe_t e3 = ss_mul(v[5], v[2]);
                    *qs[t] = ss_add(*qs[t], ss_mul(m->add_eq[p], ss_add(e1, ss_add(ss_mul(gam, e2), ss_mul(gam2, e3)))));
                }
            }
        }
        add_q0[k] = q0; add_q2[k] = q2; add_q3[k] = q3;
        ss_fe_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(fs, msg, sizeof(msg));
        ss_fe_t zk = ss_fs_squeeze(fs, 145u + (uint32_t)k);
        z_add_out[k] = zk;
        for (int j = 0; j < 6; j++) {
            uint32_t p = 0;
#ifdef SS_STD128
            __m512i vzl = gf128_bcast_x4(zk);
            for (; p + 4u <= half; p += 4u) {
                __m512i a, b;
                deinterleave_x4(_mm512_loadu_si512(&m->add_l[j][2*p]), _mm512_loadu_si512(&m->add_l[j][2*p+4]), &a, &b);
                _mm512_storeu_si512(&m->add_l[j][p], _mm512_xor_si512(a, gf128_mul_x4(vzl, _mm512_xor_si512(a, b))));
            }
            for (; p < half; p++) m->add_l[j][p] = ss_add(m->add_l[j][2*p], ss_mul(zk, ss_add(m->add_l[j][2*p], m->add_l[j][2*p+1])));
#else
            __m512i vzl = gf128_bcast_x4(zk.lo), vzh = gf128_bcast_x4(zk.hi);
            for (; p + 4u <= half; p += 4u) {
                __m512i al, bl, ah, bh, pl, ph;
                deinterleave_x4(_mm512_loadu_si512(&m->add_l[j][2*p]), _mm512_loadu_si512(&m->add_l[j][2*p+4]), &al, &bl);
                deinterleave_x4(_mm512_loadu_si512(&m->add_h[j][2*p]), _mm512_loadu_si512(&m->add_h[j][2*p+4]), &ah, &bh);
                gf256_mul_soa_x4(vzl, vzh, _mm512_xor_si512(al, bl), _mm512_xor_si512(ah, bh), &pl, &ph);
                _mm512_storeu_si512(&m->add_l[j][p], _mm512_xor_si512(al, pl));
                _mm512_storeu_si512(&m->add_h[j][p], _mm512_xor_si512(ah, ph));
            }
            for (; p < half; p++) {
                gf256_t a = {m->add_l[j][2*p], m->add_h[j][2*p]}, b = {m->add_l[j][2*p+1], m->add_h[j][2*p+1]};
                gf256_t v = gf256_add(a, gf256_mul(zk, gf256_add(a, b)));
                m->add_l[j][p] = v.lo; m->add_h[j][p] = v.hi;
            }
#endif
        }
        cur = half;
    }
    for (int j = 0; j < 5; j++) {
#ifdef SS_STD128
        add_claims[j] = m->add_l[j][0];
#else
        add_claims[j] = (gf256_t){ m->add_l[j][0], m->add_h[j][0] };
#endif
    }
}

/* ==================== PARALLEL STAGE 3B (1 STREAM PER CORE -> 16-WAY ZERO-LOCK!) ==================== */
typedef struct {
    const uint8_t      *poly0, *poly2;
    const ss_lin_sys_t *sys;
    const ss_fe_t      *w_con;
    gf128_t           **sub_vl, **sub_vh, **sub_cl, **sub_ch;
    ss_fe_t             p_s0[16], p_s1[16], p_s2[16];
} ss_3b_init_ctx_t;

static void ss_3b_init_r0_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt; (void)scr;
    ss_3b_init_ctx_t *ctx = (ss_3b_init_ctx_t *)vctx;
    int s = tid; /* 1 stream per core (`0..7` = M_sub, `8..15` = O_sub)! */
    const uint8_t *poly = (s < 8) ? ctx->poly0 : ctx->poly2;
    int sub = s & 7, loc_st = (s < 8) ? 0 : 3;
    gf128_t *vl = ctx->sub_vl[s], *cl = ctx->sub_cl[s];
#ifndef SS_STD128
    gf128_t *vh = ctx->sub_vh[s], *ch = ctx->sub_ch[s];
    memset(vh, 0, (size_t)N_HASHES * sizeof(gf128_t));
    memset(ch, 0, (size_t)N_HASHES * sizeof(gf128_t));
#endif
    memset(cl, 0, (size_t)N_HASHES * sizeof(gf128_t));

    /* 1. Extract 8-byte sublane `sub` across all 262,144 rows into `vl[0..262143]` */
    for (uint32_t hh = 0; hh < SS_N_HH; hh++) {
        const uint8_t *st_base = poly + ((size_t)hh * 4u + (size_t)loc_st) * 8192u;
        uint32_t h0 = hh << 7;
        uint64_t vals[128]; memset(vals, 0, sizeof(vals));
        for (int by = 0; by < 8; by++) {
            int cell = 8 * sub + by;
            for (int b = 0; b < 8; b++) {
                uint64_t m0, m1;
                const uint8_t *bp = st_base + (size_t)(cell * 8 + b) * 16u;
                memcpy(&m0, bp + 0, 8); memcpy(&m1, bp + 8, 8);
                uint64_t bitv = 1ULL << (8 * by + b);
                while (m0) { int u = __builtin_ctzll(m0); vals[u]      |= bitv; m0 &= m0 - 1ULL; }
                while (m1) { int u = __builtin_ctzll(m1); vals[64 + u] |= bitv; m1 &= m1 - 1ULL; }
            }
        }
        for (int u = 0; u < 128; u++) {
            uint64_t v = vals[u];
            vl[h0 + (uint32_t)u] = (gf128_t){{ (uint32_t)v, (uint32_t)(v >> 32), 0u, 0u }};
        }
    }

    /* 2. Accumulate stream-`s` constraint weights `cl[h] (+ ch[h])` with ZERO lock contention! */
    const ss_lin_sys_t *sys = ctx->sys;
    const ss_fe_t *w_con = ctx->w_con;
    for (uint32_t j = 0; j < sys->n_con; j++) {
        uint32_t t0 = sys->con_off[j], t1 = sys->con_off[j + 1];
        for (uint32_t t = t0; t < t1; t++) {
            if (sys->terms[t].stream == (uint8_t)s) {
                uint32_t h = sys->terms[t].h;
#ifdef SS_STD128
                cl[h] = gf128_add(cl[h], w_con[j]);
#else
                cl[h] = gf128_add(cl[h], w_con[j].lo);
                ch[h] = gf128_add(ch[h], w_con[j].hi);
#endif
            }
        }
    }

    /* 3. Immediately compute Stage 3B Round 0 for stream `s` while `vl` & `cl/ch` are L2/L3-hot! */
    __m512i s0l = _mm512_setzero_si512(), s1l = _mm512_setzero_si512(), s2l = _mm512_setzero_si512();
#ifndef SS_STD128
    __m512i s0h = _mm512_setzero_si512(), s1h = _mm512_setzero_si512(), s2h = _mm512_setzero_si512();
#endif
    for (uint32_t h = 0; h < N_HASHES; h += 8) {
        __m512i ve, vo, cel, col;
        deinterleave_x4(_mm512_loadu_si512(&vl[h]), _mm512_loadu_si512(&vl[h + 4]), &ve, &vo);
        deinterleave_x4(_mm512_loadu_si512(&cl[h]), _mm512_loadu_si512(&cl[h + 4]), &cel, &col);
        __m512i vd = _mm512_xor_si512(ve, vo);
        s0l = _mm512_xor_si512(s0l, gf128_mul_x4(ve, cel));
        s1l = _mm512_xor_si512(s1l, gf128_mul_x4(vo, col));
        s2l = _mm512_xor_si512(s2l, gf128_mul_x4(vd, _mm512_xor_si512(cel, col)));
#ifndef SS_STD128
        __m512i ceh, coh;
        deinterleave_x4(_mm512_loadu_si512(&ch[h]), _mm512_loadu_si512(&ch[h + 4]), &ceh, &coh);
        s0h = _mm512_xor_si512(s0h, gf128_mul_x4(ve, ceh));
        s1h = _mm512_xor_si512(s1h, gf128_mul_x4(vo, coh));
        s2h = _mm512_xor_si512(s2h, gf128_mul_x4(vd, _mm512_xor_si512(ceh, coh)));
#endif
    }
#ifdef SS_STD128
    ctx->p_s0[s] = gf128_hsum_x4(s0l); ctx->p_s1[s] = gf128_hsum_x4(s1l); ctx->p_s2[s] = gf128_hsum_x4(s2l);
#else
    ctx->p_s0[s] = gf256_hsum_soa(s0l, s0h); ctx->p_s1[s] = gf256_hsum_soa(s1l, s1h); ctx->p_s2[s] = gf256_hsum_soa(s2l, s2h);
#endif
}

/* Generic 4-way AVX-512 Multi-Poly Sumcheck Fold+Eval (Stage 3B, Stage 4 WSC, Stage 5 FRI SC) */
typedef struct {
    const gf128_t *T_lo_in[16], *T_hi_in[16], *E_lo_in[16], *E_hi_in[16];
    gf128_t       *T_lo_out[16], *T_hi_out[16], *E_lo_out[16], *E_hi_out[16];
    int            n_polys, t_is_base;
    uint32_t       n_out;
    ss_fe_t        ch;
    ss_fe_t        p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} ss_sc_ctx_t;

static void ss_sc_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_sc_ctx_t *ctx = (ss_sc_ctx_t *)vctx;
    uint32_t pairs = ctx->n_out >> 1, p_per = pairs / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * p_per, p1 = (tid == nt - 1) ? pairs : (p0 + p_per);
#ifdef SS_STD128
    __m512i vcl = gf128_bcast_x4(ctx->ch);
    __m512i a0_l = _mm512_setzero_si512(), a0_h = _mm512_setzero_si512();
    __m512i a1_l = _mm512_setzero_si512(), a1_h = _mm512_setzero_si512();
    __m512i a2_l = _mm512_setzero_si512(), a2_h = _mm512_setzero_si512();
#else
    __m512i vcl = gf128_bcast_x4(ctx->ch.lo), vch = gf128_bcast_x4(ctx->ch.hi);
    gf256_unred_acc_t a0, a1, a2;
    gf256_acc_zero(&a0); gf256_acc_zero(&a1); gf256_acc_zero(&a2);
#endif
    ss_fe_t ts0 = ss_zero(), ts1 = ss_zero(), ts2 = ss_zero();

    for (int m = 0; m < ctx->n_polys; m++) {
        const gf128_t *tli = ctx->T_lo_in[m], *eli = ctx->E_lo_in[m];
        gf128_t *tlo = ctx->T_lo_out[m], *elo = ctx->E_lo_out[m];
#ifndef SS_STD128
        const gf128_t *thi = ctx->T_hi_in[m], *ehi = ctx->E_hi_in[m];
        gf128_t *tho = ctx->T_hi_out[m], *eho = ctx->E_hi_out[m];
#endif
        uint32_t p = p0;
        for (; p + 4u <= p1; p += 4u) {
            uint32_t i_out = 2u * p, i_in = 4u * p;
            __m512i ta0l, tb0l, ta1l, tb1l, ea0l, eb0l, ea1l, eb1l;
            deinterleave_x4(_mm512_loadu_si512(&tli[i_in +  0]), _mm512_loadu_si512(&tli[i_in +  4]), &ta0l, &tb0l);
            deinterleave_x4(_mm512_loadu_si512(&tli[i_in +  8]), _mm512_loadu_si512(&tli[i_in + 12]), &ta1l, &tb1l);
            deinterleave_x4(_mm512_loadu_si512(&eli[i_in +  0]), _mm512_loadu_si512(&eli[i_in +  4]), &ea0l, &eb0l);
            deinterleave_x4(_mm512_loadu_si512(&eli[i_in +  8]), _mm512_loadu_si512(&eli[i_in + 12]), &ea1l, &eb1l);
#ifdef SS_STD128
            __m512i tf0 = _mm512_xor_si512(ta0l, gf128_mul_x4(vcl, _mm512_xor_si512(ta0l, tb0l)));
            __m512i tf1 = _mm512_xor_si512(ta1l, gf128_mul_x4(vcl, _mm512_xor_si512(ta1l, tb1l)));
            __m512i ef0 = _mm512_xor_si512(ea0l, gf128_mul_x4(vcl, _mm512_xor_si512(ea0l, eb0l)));
            __m512i ef1 = _mm512_xor_si512(ea1l, gf128_mul_x4(vcl, _mm512_xor_si512(ea1l, eb1l)));
            _mm512_storeu_si512(&tlo[i_out + 0], tf0); _mm512_storeu_si512(&tlo[i_out + 4], tf1);
            _mm512_storeu_si512(&elo[i_out + 0], ef0); _mm512_storeu_si512(&elo[i_out + 4], ef1);
            __m512i te, to, ee, eo;
            deinterleave_x4(tf0, tf1, &te, &to); deinterleave_x4(ef0, ef1, &ee, &eo);
            gf128_madd_unred_x4(te, ee, &a0_l, &a0_h);
            gf128_madd_unred_x4(to, eo, &a1_l, &a1_h);
            gf128_madd_unred_x4(_mm512_xor_si512(te, to), _mm512_xor_si512(ee, eo), &a2_l, &a2_h);
#else
            __m512i ea0h, eb0h, ea1h, eb1h, tf0l, tf0h, tf1l, tf1h, ef0l, ef0h, ef1l, ef1h, pl, ph;
            deinterleave_x4(_mm512_loadu_si512(&ehi[i_in +  0]), _mm512_loadu_si512(&ehi[i_in +  4]), &ea0h, &eb0h);
            deinterleave_x4(_mm512_loadu_si512(&ehi[i_in +  8]), _mm512_loadu_si512(&ehi[i_in + 12]), &ea1h, &eb1h);
            if (ctx->t_is_base) {
                __m512i d0 = _mm512_xor_si512(ta0l, tb0l), d1 = _mm512_xor_si512(ta1l, tb1l);
                tf0l = _mm512_xor_si512(ta0l, gf128_mul_x4(vcl, d0)); tf0h = gf128_mul_x4(vch, d0);
                tf1l = _mm512_xor_si512(ta1l, gf128_mul_x4(vcl, d1)); tf1h = gf128_mul_x4(vch, d1);
            } else {
                __m512i ta0h, tb0h, ta1h, tb1h;
                deinterleave_x4(_mm512_loadu_si512(&thi[i_in +  0]), _mm512_loadu_si512(&thi[i_in +  4]), &ta0h, &tb0h);
                deinterleave_x4(_mm512_loadu_si512(&thi[i_in +  8]), _mm512_loadu_si512(&thi[i_in + 12]), &ta1h, &tb1h);
                gf256_mul_soa_x4(vcl, vch, _mm512_xor_si512(ta0l, tb0l), _mm512_xor_si512(ta0h, tb0h), &pl, &ph);
                tf0l = _mm512_xor_si512(ta0l, pl); tf0h = _mm512_xor_si512(ta0h, ph);
                gf256_mul_soa_x4(vcl, vch, _mm512_xor_si512(ta1l, tb1l), _mm512_xor_si512(ta1h, tb1h), &pl, &ph);
                tf1l = _mm512_xor_si512(ta1l, pl); tf1h = _mm512_xor_si512(ta1h, ph);
            }
            gf256_mul_soa_x4(vcl, vch, _mm512_xor_si512(ea0l, eb0l), _mm512_xor_si512(ea0h, eb0h), &pl, &ph);
            ef0l = _mm512_xor_si512(ea0l, pl); ef0h = _mm512_xor_si512(ea0h, ph);
            gf256_mul_soa_x4(vcl, vch, _mm512_xor_si512(ea1l, eb1l), _mm512_xor_si512(ea1h, eb1h), &pl, &ph);
            ef1l = _mm512_xor_si512(ea1l, pl); ef1h = _mm512_xor_si512(ea1h, ph);
            _mm512_storeu_si512(&tlo[i_out + 0], tf0l); _mm512_storeu_si512(&tlo[i_out + 4], tf1l);
            _mm512_storeu_si512(&tho[i_out + 0], tf0h); _mm512_storeu_si512(&tho[i_out + 4], tf1h);
            _mm512_storeu_si512(&elo[i_out + 0], ef0l); _mm512_storeu_si512(&elo[i_out + 4], ef1l);
            _mm512_storeu_si512(&eho[i_out + 0], ef0h); _mm512_storeu_si512(&eho[i_out + 4], ef1h);
            __m512i tel, tol, teh, toh, eel, eol, eeh, eoh;
            deinterleave_x4(tf0l, tf1l, &tel, &tol); deinterleave_x4(tf0h, tf1h, &teh, &toh);
            deinterleave_x4(ef0l, ef1l, &eel, &eol); deinterleave_x4(ef0h, ef1h, &eeh, &eoh);
            gf256_madd_unred_soa_x4(tel, teh, eel, eeh, &a0);
            gf256_madd_unred_soa_x4(tol, toh, eol, eoh, &a1);
            gf256_madd_unred_soa_x4(_mm512_xor_si512(tel, tol), _mm512_xor_si512(teh, toh),
                                    _mm512_xor_si512(eel, eol), _mm512_xor_si512(eeh, eoh), &a2);
#endif
        }
        for (; p < p1; p++) {
            uint32_t i_out = 2u * p, i_in = 4u * p;
            ss_fe_t tv[2], ev[2];
            for (int k = 0; k < 2; k++) {
#ifdef SS_STD128
                tv[k] = ss_add(tli[i_in+2*k], ss_mul(ctx->ch, ss_add(tli[i_in+2*k], tli[i_in+2*k+1])));
                ev[k] = ss_add(eli[i_in+2*k], ss_mul(ctx->ch, ss_add(eli[i_in+2*k], eli[i_in+2*k+1])));
                tlo[i_out+k] = tv[k]; elo[i_out+k] = ev[k];
#else
                gf256_t ta = { tli[i_in+2*k], ctx->t_is_base ? gf128_zero() : thi[i_in+2*k] };
                gf256_t tb = { tli[i_in+2*k+1], ctx->t_is_base ? gf128_zero() : thi[i_in+2*k+1] };
                gf256_t ea = { eli[i_in+2*k], ehi[i_in+2*k] }, eb = { eli[i_in+2*k+1], ehi[i_in+2*k+1] };
                tv[k] = gf256_add(ta, gf256_mul(ctx->ch, gf256_add(ta, tb)));
                ev[k] = gf256_add(ea, gf256_mul(ctx->ch, gf256_add(ea, eb)));
                tlo[i_out+k] = tv[k].lo; tho[i_out+k] = tv[k].hi; elo[i_out+k] = ev[k].lo; eho[i_out+k] = ev[k].hi;
#endif
            }
            ts0 = ss_add(ts0, ss_mul(tv[0], ev[0]));
            ts1 = ss_add(ts1, ss_mul(tv[1], ev[1]));
            ts2 = ss_add(ts2, ss_mul(ss_add(tv[0], tv[1]), ss_add(ev[0], ev[1])));
        }
    }
#ifdef SS_STD128
    ctx->p_s0[tid] = ss_add(gf128_hsum_x4(gf128_reduce_x4(a0_l, a0_h)), ts0);
    ctx->p_s1[tid] = ss_add(gf128_hsum_x4(gf128_reduce_x4(a1_l, a1_h)), ts1);
    ctx->p_s2[tid] = ss_add(gf128_hsum_x4(gf128_reduce_x4(a2_l, a2_h)), ts2);
#else
    ctx->p_s0[tid] = gf256_add(gf256_acc_finish(&a0), ts0);
    ctx->p_s1[tid] = gf256_add(gf256_acc_finish(&a1), ts1);
    ctx->p_s2[tid] = gf256_add(gf256_acc_finish(&a2), ts2);
#endif
}

/* ==================== STAGE 4: RING-SWITCHING O1 + O2 (16-BLOCK ADDER SUPPORT!) ==================== */
static void ss_compute_grostl_wmix(const ss_fe_t eq_c[64], ss_fe_t W_mix[64]) {
    static const int p_sh[8] = {0,1,2,3,4,5,6,7};
    for (int col_src = 0; col_src < 8; col_src++) {
        for (int k = 0; k < 8; k++) {
            int c_src = 8 * col_src + k, col_dst = (col_src - p_sh[k] + 8) & 7;
            ss_fe_t w = ss_zero();
            for (int i = 0; i < 8; i++)
                w = ss_add(w, ss_mul_base(eq_c[8 * col_dst + i], iota8_gf128(GROSTL_CIRC[(k - i + 8) & 7])));
            W_mix[c_src] = w;
        }
    }
}

static void ss_compute_wiring_coeffs(ss_fe_t eta, ss_fe_t a_st[12], ss_fe_t d_st[12], ss_fe_t eta_pow[21]) {
    eta_pow[0] = ss_one();
    for (int i = 1; i <= 20; i++) eta_pow[i] = ss_mul(eta_pow[i - 1], eta);
    a_st[0] = ss_add(eta_pow[0], eta_pow[20]); d_st[0] = ss_zero();
    for (int r = 0; r < 9; r++) { a_st[1 + r] = eta_pow[10 + r]; d_st[1 + r] = eta_pow[1 + r]; }
    a_st[10] = eta_pow[19]; d_st[10] = eta_pow[20];
    a_st[11] = eta_pow[20]; d_st[11] = ss_zero();
}

typedef struct {
    const uint8_t *polys[N_POLYS];
    const gf128_t *W_state_p, *eq_hi, *W_B_M, *W_B_O, *eq_w_hi;
    gf128_t        p_sA[MAX_WORKERS][128], p_sB[MAX_WORKERS][128];
} ss_o1_ctx_t;

static void ss_o1_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_o1_ctx_t *ctx = (ss_o1_ctx_t *)vctx;
    uint32_t hh_per = SS_N_HH / (uint32_t)nt, hh0 = (uint32_t)tid * hh_per, hh1 = hh0 + hh_per;
    gf128_t accA[128], accB[128];
    memset(accA, 0, sizeof(accA)); memset(accB, 0, sizeof(accB));

    for (uint32_t hh = hh0; hh < hh1; hh++) {
        gf128_t eh = ctx->eq_hi[hh], ewh = ctx->eq_w_hi[hh];
        gf128_t locA[128], locB[128];
        memset(locA, 0, sizeof(locA)); memset(locB, 0, sizeof(locB));
        for (int s = 0; s < 12; s++) {
            const uint8_t *sp = ctx->polys[s >> 2] + ((size_t)hh * 4u + (size_t)(s & 3)) * 8192u;
            const gf128_t *ws = ctx->W_state_p + (size_t)s * 512u;
            for (int k = 0; k < 512; k++) {
                uint64_t m0, m1;
                memcpy(&m0, sp + k * 16 + 0, 8); memcpy(&m1, sp + k * 16 + 8, 8);
                gf128_t w = ws[k];
                uint64_t mm = m0;
                while (mm) { int u = __builtin_ctzll(mm); locA[u] = gf128_add(locA[u], w); mm &= mm - 1ULL; }
                mm = m1;
                while (mm) { int u = __builtin_ctzll(mm); locA[64 + u] = gf128_add(locA[64 + u], w); mm &= mm - 1ULL; }
                if (s == 0 || s == 11) {
                    gf128_t wb = (s == 0) ? ctx->W_B_M[k] : ctx->W_B_O[k];
                    mm = m0;
                    while (mm) { int u = __builtin_ctzll(mm); locB[u] = gf128_add(locB[u], wb); mm &= mm - 1ULL; }
                    mm = m1;
                    while (mm) { int u = __builtin_ctzll(mm); locB[64 + u] = gf128_add(locB[64 + u], wb); mm &= mm - 1ULL; }
                }
            }
        }
        __m512i veh = gf128_bcast_x4(eh), vewh = gf128_bcast_x4(ewh);
        for (int u = 0; u < 128; u += 4) {
            _mm512_storeu_si512(&accA[u], _mm512_xor_si512(_mm512_loadu_si512(&accA[u]), gf128_mul_x4(veh,  _mm512_loadu_si512(&locA[u]))));
            _mm512_storeu_si512(&accB[u], _mm512_xor_si512(_mm512_loadu_si512(&accB[u]), gf128_mul_x4(vewh, _mm512_loadu_si512(&locB[u]))));
        }
    }
    memcpy(ctx->p_sA[tid], accA, sizeof(accA));
    memcpy(ctx->p_sB[tid], accB, sizeof(accB));
}

typedef struct {
    const uint8_t *polys[N_POLYS];
    const gf128_t *Wp_l, *Wp_h, *WBM_l, *WBM_h, *WBO_l, *WBO_h, *WCM_l, *WCM_h;
    const ss_fe_t *eq_hi, *eq_w_hi, *eq_c_hh;
    ss_fe_t        mu, mu2;
    ss_mem_t      *mem;
    ss_fe_t        p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} ss_o2_ctx_t;

static void ss_o2_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_o2_ctx_t *ctx = (ss_o2_ctx_t *)vctx;
    ss_mem_t *mem = ctx->mem;
    uint32_t hh_per = SS_N_HH / (uint32_t)nt, hh0 = (uint32_t)tid * hh_per, hh1 = hh0 + hh_per;
#ifdef SS_STD128
    __m512i vmu_l = gf128_bcast_x4(ctx->mu), vmu2_l = gf128_bcast_x4(ctx->mu2);
    __m512i s0_l = _mm512_setzero_si512(), s0_h = _mm512_setzero_si512();
    __m512i s1_l = _mm512_setzero_si512(), s1_h = _mm512_setzero_si512();
    __m512i s2_l = _mm512_setzero_si512(), s2_h = _mm512_setzero_si512();
#else
    __m512i vmu_l  = gf128_bcast_x4(ctx->mu.lo),  vmu_h  = gf128_bcast_x4(ctx->mu.hi);
    __m512i vmu2_l = gf128_bcast_x4(ctx->mu2.lo), vmu2_h = gf128_bcast_x4(ctx->mu2.hi);
    __m512i s0l_l = _mm512_setzero_si512(), s0l_h = _mm512_setzero_si512(), s0h_l = _mm512_setzero_si512(), s0h_h = _mm512_setzero_si512();
    __m512i s1l_l = _mm512_setzero_si512(), s1l_h = _mm512_setzero_si512(), s1h_l = _mm512_setzero_si512(), s1h_h = _mm512_setzero_si512();
    __m512i s2l_l = _mm512_setzero_si512(), s2l_h = _mm512_setzero_si512(), s2h_l = _mm512_setzero_si512(), s2h_h = _mm512_setzero_si512();
#endif

    for (int m = 0; m < N_POLYS; m++) {
        const __m512i *pm512 = (const __m512i *)ctx->polys[m];
        const gf128_t *wpl = ctx->Wp_l + (size_t)m * 2048u;
        gf128_t *Tl = mem->Tl_a[m], *El = mem->El_a[m];
#ifndef SS_STD128
        const gf128_t *wph = ctx->Wp_h + (size_t)m * 2048u;
        gf128_t *Eh = mem->Eh_a[m];
#endif
        for (uint32_t hh = hh0; hh < hh1; hh++) {
            int is_c_blk = (m == 0 && hh >= (SS_N_HH - SS_ADDER_HH));
            ss_fe_t ech = is_c_blk ? ctx->eq_c_hh[hh - (SS_N_HH - SS_ADDER_HH)] : ss_zero();
            uint32_t v_base = hh << 11;
#ifdef SS_STD128
            __m512i veh = gf128_bcast_x4(ctx->eq_hi[hh]), vewh = gf128_bcast_x4(ctx->eq_w_hi[hh]), vech = gf128_bcast_x4(ech);
            for (uint32_t u = 0; u < 2048; u += 16) {
                uint32_t blk = v_base + u;
                __m512i pin[4] = {
                    _mm512_loadu_si512(&pm512[(blk >> 2) + 0]), _mm512_loadu_si512(&pm512[(blk >> 2) + 1]),
                    _mm512_loadu_si512(&pm512[(blk >> 2) + 2]), _mm512_loadu_si512(&pm512[(blk >> 2) + 3])
                };
                __m512i t_out[4], wa[4], eo[4];
                apply_vpshufb_16x_zmm4(pin, g_beta_vpshufb_lo, g_beta_vpshufb_hi, t_out);
                for (int k = 0; k < 4; k++) { _mm512_storeu_si512(&Tl[blk + 4*k], t_out[k]); wa[k] = gf128_mul_x4(veh, _mm512_loadu_si512(&wpl[u + 4*k])); }
                apply_vpshufb_16x_zmm4(wa, mem->fb128_lo, mem->fb128_hi, eo);
                if ((m == 0 && u < 512) || (m == 2 && u >= 1536)) {
                    const gf128_t *wbl = (m == 0) ? (ctx->WBM_l + u) : (ctx->WBO_l + (u - 1536));
                    __m512i wb[4], eb[4];
                    for (int k = 0; k < 4; k++) wb[k] = gf128_mul_x4(vewh, _mm512_loadu_si512(&wbl[4*k]));
                    apply_vpshufb_16x_zmm4(wb, mem->fb128_lo, mem->fb128_hi, eb);
                    for (int k = 0; k < 4; k++) eo[k] = _mm512_xor_si512(eo[k], gf128_mul_x4(vmu_l, eb[k]));
                }
                if (is_c_blk && u < 256) {
                    __m512i wc[4], ec[4];
                    for (int k = 0; k < 4; k++) wc[k] = gf128_mul_x4(vech, _mm512_loadu_si512(&ctx->WCM_l[u + 4*k]));
                    apply_vpshufb_16x_zmm4(wc, mem->fb128_lo, mem->fb128_hi, ec);
                    for (int k = 0; k < 4; k++) eo[k] = _mm512_xor_si512(eo[k], gf128_mul_x4(vmu2_l, ec[k]));
                }
                for (int k = 0; k < 4; k++) _mm512_storeu_si512(&El[blk + 4*k], eo[k]);
                for (int pair = 0; pair < 4; pair += 2) {
                    __m512i tev, tod, eev, eod;
                    deinterleave_x4(t_out[pair], t_out[pair + 1], &tev, &tod);
                    deinterleave_x4(eo[pair],    eo[pair + 1],    &eev, &eod);
                    gf128_madd_unred_x4(tev, eev, &s0_l, &s0_h);
                    gf128_madd_unred_x4(tod, eod, &s1_l, &s1_h);
                    gf128_madd_unred_x4(_mm512_xor_si512(tev, tod), _mm512_xor_si512(eev, eod), &s2_l, &s2_h);
                }
            }
#else
            __m512i veh_l  = gf128_bcast_x4(ctx->eq_hi[hh].lo),   veh_h  = gf128_bcast_x4(ctx->eq_hi[hh].hi);
            __m512i vewh_l = gf128_bcast_x4(ctx->eq_w_hi[hh].lo), vewh_h = gf128_bcast_x4(ctx->eq_w_hi[hh].hi);
            __m512i vech_l = gf128_bcast_x4(ech.lo),              vech_h = gf128_bcast_x4(ech.hi);
            for (uint32_t u = 0; u < 2048; u += 16) {
                uint32_t blk = v_base + u;
                __m512i pin[4] = {
                    _mm512_loadu_si512(&pm512[(blk >> 2) + 0]), _mm512_loadu_si512(&pm512[(blk >> 2) + 1]),
                    _mm512_loadu_si512(&pm512[(blk >> 2) + 2]), _mm512_loadu_si512(&pm512[(blk >> 2) + 3])
                };
                __m512i t_out[4], wa_l[4], wa_h[4], ll[4], lh[4], hl[4], hh_v[4], eo_l[4], eo_h[4];
                apply_vpshufb_16x_zmm4(pin, g_beta_vpshufb_lo, g_beta_vpshufb_hi, t_out);
                for (int k = 0; k < 4; k++) {
                    _mm512_storeu_si512(&Tl[blk + 4*k], t_out[k]);
                    gf256_mul_soa_x4(veh_l, veh_h, _mm512_loadu_si512(&wpl[u + 4*k]), _mm512_loadu_si512(&wph[u + 4*k]), &wa_l[k], &wa_h[k]);
                }
                apply_vpshufb_16x_zmm4(wa_l, mem->fb256_ll_lo, mem->fb256_ll_hi, ll);
                apply_vpshufb_16x_zmm4(wa_l, mem->fb256_lh_lo, mem->fb256_lh_hi, lh);
                apply_vpshufb_16x_zmm4(wa_h, mem->fb256_hl_lo, mem->fb256_hl_hi, hl);
                apply_vpshufb_16x_zmm4(wa_h, mem->fb256_hh_lo, mem->fb256_hh_hi, hh_v);
                for (int k = 0; k < 4; k++) { eo_l[k] = _mm512_xor_si512(ll[k], hl[k]); eo_h[k] = _mm512_xor_si512(lh[k], hh_v[k]); }

                if ((m == 0 && u < 512) || (m == 2 && u >= 1536)) {
                    const gf128_t *wbl = (m == 0) ? (ctx->WBM_l + u) : (ctx->WBO_l + (u - 1536));
                    const gf128_t *wbh = (m == 0) ? (ctx->WBM_h + u) : (ctx->WBO_h + (u - 1536));
                    __m512i wb_l[4], wb_h[4], eb_l[4], eb_h[4];
                    for (int k = 0; k < 4; k++)
                        gf256_mul_soa_x4(vewh_l, vewh_h, _mm512_loadu_si512(&wbl[4*k]), _mm512_loadu_si512(&wbh[4*k]), &wb_l[k], &wb_h[k]);
                    apply_vpshufb_16x_zmm4(wb_l, mem->fb256_ll_lo, mem->fb256_ll_hi, ll);
                    apply_vpshufb_16x_zmm4(wb_l, mem->fb256_lh_lo, mem->fb256_lh_hi, lh);
                    apply_vpshufb_16x_zmm4(wb_h, mem->fb256_hl_lo, mem->fb256_hl_hi, hl);
                    apply_vpshufb_16x_zmm4(wb_h, mem->fb256_hh_lo, mem->fb256_hh_hi, hh_v);
                    for (int k = 0; k < 4; k++) {
                        __m512i ml, mh;
                        eb_l[k] = _mm512_xor_si512(ll[k], hl[k]); eb_h[k] = _mm512_xor_si512(lh[k], hh_v[k]);
                        gf256_mul_soa_x4(vmu_l, vmu_h, eb_l[k], eb_h[k], &ml, &mh);
                        eo_l[k] = _mm512_xor_si512(eo_l[k], ml); eo_h[k] = _mm512_xor_si512(eo_h[k], mh);
                    }
                }
                if (is_c_blk && u < 256) {
                    __m512i wc_l[4], wc_h[4], ec_l[4], ec_h[4];
                    for (int k = 0; k < 4; k++)
                        gf256_mul_soa_x4(vech_l, vech_h, _mm512_loadu_si512(&ctx->WCM_l[u + 4*k]), _mm512_loadu_si512(&ctx->WCM_h[u + 4*k]), &wc_l[k], &wc_h[k]);
                    apply_vpshufb_16x_zmm4(wc_l, mem->fb256_ll_lo, mem->fb256_ll_hi, ll);
                    apply_vpshufb_16x_zmm4(wc_l, mem->fb256_lh_lo, mem->fb256_lh_hi, lh);
                    apply_vpshufb_16x_zmm4(wc_h, mem->fb256_hl_lo, mem->fb256_hl_hi, hl);
                    apply_vpshufb_16x_zmm4(wc_h, mem->fb256_hh_lo, mem->fb256_hh_hi, hh_v);
                    for (int k = 0; k < 4; k++) {
                        __m512i ml, mh;
                        ec_l[k] = _mm512_xor_si512(ll[k], hl[k]); ec_h[k] = _mm512_xor_si512(lh[k], hh_v[k]);
                        gf256_mul_soa_x4(vmu2_l, vmu2_h, ec_l[k], ec_h[k], &ml, &mh);
                        eo_l[k] = _mm512_xor_si512(eo_l[k], ml); eo_h[k] = _mm512_xor_si512(eo_h[k], mh);
                    }
                }
                for (int k = 0; k < 4; k++) {
                    _mm512_storeu_si512(&El[blk + 4*k], eo_l[k]);
                    _mm512_storeu_si512(&Eh[blk + 4*k], eo_h[k]);
                }
                for (int pair = 0; pair < 4; pair += 2) {
                    __m512i tev, tod, eel, eol, eeh, eoh;
                    deinterleave_x4(t_out[pair], t_out[pair + 1], &tev, &tod);
                    deinterleave_x4(eo_l[pair], eo_l[pair + 1], &eel, &eol);
                    deinterleave_x4(eo_h[pair], eo_h[pair + 1], &eeh, &eoh);
                    __m512i td = _mm512_xor_si512(tev, tod);
                    gf128_madd_unred_x4(tev, eel, &s0l_l, &s0l_h); gf128_madd_unred_x4(tev, eeh, &s0h_l, &s0h_h);
                    gf128_madd_unred_x4(tod, eol, &s1l_l, &s1l_h); gf128_madd_unred_x4(tod, eoh, &s1h_l, &s1h_h);
                    gf128_madd_unred_x4(td, _mm512_xor_si512(eel, eol), &s2l_l, &s2l_h);
                    gf128_madd_unred_x4(td, _mm512_xor_si512(eeh, eoh), &s2h_l, &s2h_h);
                }
            }
#endif
        }
    }
#ifdef SS_STD128
    ctx->p_s0[tid] = gf128_hsum_x4(gf128_reduce_x4(s0_l, s0_h));
    ctx->p_s1[tid] = gf128_hsum_x4(gf128_reduce_x4(s1_l, s1_h));
    ctx->p_s2[tid] = gf128_hsum_x4(gf128_reduce_x4(s2_l, s2_h));
#else
    ctx->p_s0[tid] = gf256_hsum_soa(gf128_reduce_x4(s0l_l, s0l_h), gf128_reduce_x4(s0h_l, s0h_h));
    ctx->p_s1[tid] = gf256_hsum_soa(gf128_reduce_x4(s1l_l, s1l_h), gf128_reduce_x4(s1h_l, s1h_h));
    ctx->p_s2[tid] = gf256_hsum_soa(gf128_reduce_x4(s2l_l, s2l_h), gf128_reduce_x4(s2h_l, s2h_h));
#endif
}

/* ==================== STAGE 5: F0 RS21/RS22 NTT + FOLD-BY-8 FRI WORKERS ==================== */
typedef struct {
    const gf128_t *T_row_l[N_POLYS], *T_row_h[N_POLYS];
    const gf128_t *eq_col_l, *eq_col_h;
    ss_fe_t        lam, lam2;
    gf128_t       *Tfl, *Tfh, *Efl, *Efh;
    ss_fe_t        p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} ss_fri_init_ctx_t;

static void ss_fri_init_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_fri_init_ctx_t *ctx = (ss_fri_init_ctx_t *)vctx;
    uint32_t j_per = N_K / (uint32_t)nt, j0 = (uint32_t)tid * j_per, j1 = j0 + j_per;
#ifdef SS_STD128
    __m512i vl1 = gf128_bcast_x4(ctx->lam), vl2 = gf128_bcast_x4(ctx->lam2);
    __m512i s0 = _mm512_setzero_si512(), s1 = _mm512_setzero_si512(), s2 = _mm512_setzero_si512();
    for (uint32_t j = j0; j < j1; j += 8) {
        __m512i t0 = _mm512_ternarylogic_epi64(_mm512_loadu_si512(&ctx->T_row_l[0][j]),
                        gf128_mul_x4(vl1, _mm512_loadu_si512(&ctx->T_row_l[1][j])),
                        gf128_mul_x4(vl2, _mm512_loadu_si512(&ctx->T_row_l[2][j])), 0x96);
        __m512i t1 = _mm512_ternarylogic_epi64(_mm512_loadu_si512(&ctx->T_row_l[0][j+4]),
                        gf128_mul_x4(vl1, _mm512_loadu_si512(&ctx->T_row_l[1][j+4])),
                        gf128_mul_x4(vl2, _mm512_loadu_si512(&ctx->T_row_l[2][j+4])), 0x96);
        __m512i e0 = _mm512_loadu_si512(&ctx->eq_col_l[j]), e1 = _mm512_loadu_si512(&ctx->eq_col_l[j+4]);
        _mm512_storeu_si512(&ctx->Tfl[j], t0); _mm512_storeu_si512(&ctx->Tfl[j+4], t1);
        _mm512_storeu_si512(&ctx->Efl[j], e0); _mm512_storeu_si512(&ctx->Efl[j+4], e1);
        __m512i te, to, ee, eo;
        deinterleave_x4(t0, t1, &te, &to); deinterleave_x4(e0, e1, &ee, &eo);
        s0 = _mm512_xor_si512(s0, gf128_mul_x4(te, ee));
        s1 = _mm512_xor_si512(s1, gf128_mul_x4(to, eo));
        s2 = _mm512_xor_si512(s2, gf128_mul_x4(_mm512_xor_si512(te, to), _mm512_xor_si512(ee, eo)));
    }
    ctx->p_s0[tid] = gf128_hsum_x4(s0); ctx->p_s1[tid] = gf128_hsum_x4(s1); ctx->p_s2[tid] = gf128_hsum_x4(s2);
#else
    __m512i vl1l = gf128_bcast_x4(ctx->lam.lo),  vl1h = gf128_bcast_x4(ctx->lam.hi);
    __m512i vl2l = gf128_bcast_x4(ctx->lam2.lo), vl2h = gf128_bcast_x4(ctx->lam2.hi);
    gf256_unred_acc_t a0, a1, a2; gf256_acc_zero(&a0); gf256_acc_zero(&a1); gf256_acc_zero(&a2);
    for (uint32_t j = j0; j < j1; j += 8) {
        __m512i tl[2], th[2], el[2], eh[2];
        for (int b = 0; b < 2; b++) {
            uint32_t jb = j + (uint32_t)(4 * b);
            __m512i p1l, p1h, p2l, p2h;
            gf256_mul_soa_x4(vl1l, vl1h, _mm512_loadu_si512(&ctx->T_row_l[1][jb]), _mm512_loadu_si512(&ctx->T_row_h[1][jb]), &p1l, &p1h);
            gf256_mul_soa_x4(vl2l, vl2h, _mm512_loadu_si512(&ctx->T_row_l[2][jb]), _mm512_loadu_si512(&ctx->T_row_h[2][jb]), &p2l, &p2h);
            tl[b] = _mm512_ternarylogic_epi64(_mm512_loadu_si512(&ctx->T_row_l[0][jb]), p1l, p2l, 0x96);
            th[b] = _mm512_ternarylogic_epi64(_mm512_loadu_si512(&ctx->T_row_h[0][jb]), p1h, p2h, 0x96);
            el[b] = _mm512_loadu_si512(&ctx->eq_col_l[jb]); eh[b] = _mm512_loadu_si512(&ctx->eq_col_h[jb]);
            _mm512_storeu_si512(&ctx->Tfl[jb], tl[b]); _mm512_storeu_si512(&ctx->Tfh[jb], th[b]);
            _mm512_storeu_si512(&ctx->Efl[jb], el[b]); _mm512_storeu_si512(&ctx->Efh[jb], eh[b]);
        }
        __m512i tel, tol, teh, toh, eel, eol, eeh, eoh;
        deinterleave_x4(tl[0], tl[1], &tel, &tol); deinterleave_x4(th[0], th[1], &teh, &toh);
        deinterleave_x4(el[0], el[1], &eel, &eol); deinterleave_x4(eh[0], eh[1], &eeh, &eoh);
        gf256_madd_unred_soa_x4(tel, teh, eel, eeh, &a0);
        gf256_madd_unred_soa_x4(tol, toh, eol, eoh, &a1);
        gf256_madd_unred_soa_x4(_mm512_xor_si512(tel, tol), _mm512_xor_si512(teh, toh),
                                _mm512_xor_si512(eel, eol), _mm512_xor_si512(eeh, eoh), &a2);
    }
    ctx->p_s0[tid] = gf256_acc_finish(&a0); ctx->p_s1[tid] = gf256_acc_finish(&a1); ctx->p_s2[tid] = gf256_acc_finish(&a2);
#endif
}

/* Compute F0[0..N_RS-1] directly via exact RS21/RS22 Additive NTT of Tfl/Tfh[0..N_K-1]!
 * Note: Remember `T_row` is indexed by `j in 0..N_K-1` where `T_row` holds polynomial coefficients
 * AFTER folding the `LOG_INTERLEAVE=3` row bits with `eq_row`, matching `combine_leaf0_pt` identically! */
typedef struct {
    const gf128_t *src_l, *src_h;
    gf128_t       *dst_l, *dst_h;
    uint32_t       x_part_base;
    int            level_i;
} ss_f0_ntt_ctx_t;

static void ss_f0_ntt_top_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_f0_ntt_ctx_t *ctx = (ss_f0_ntt_ctx_t *)vctx;
    int i = ctx->level_i;
    uint32_t half = 1u << i, stride = half << 1;
    uint32_t total_pairs = N_K >> 1, p_per = total_pairs / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * p_per, p1 = p0 + p_per;
    const gf128_t *sl = ctx->src_l ? ctx->src_l : ctx->dst_l;
    gf128_t *dl = ctx->dst_l;
#ifndef SS_STD128
    const gf128_t *sh = ctx->src_h ? ctx->src_h : ctx->dst_h;
    gf128_t *dh = ctx->dst_h;
#endif
    for (uint32_t p = p0; p < p1; ) {
        uint32_t blk_id = p >> i, j0 = p & (half - 1u), blk = blk_id * stride;
        uint32_t take = half - j0; if (p + take > p1) take = p1 - p;
        gf128_t tw = ss_fri_twiddle_gf128(i, (ctx->x_part_base | blk) >> (i + 1));
        __m512i vtw = gf128_bcast_x4(tw);
        for (uint32_t k = 0; k < take; k += 4) {
            uint32_t i0 = blk + j0 + k, i1 = i0 + half;
            __m512i el = _mm512_loadu_si512(&sl[i0]), ol = _mm512_loadu_si512(&sl[i1]);
            __m512i u0l = _mm512_xor_si512(el, gf128_mul_x4(vtw, ol));
            _mm512_storeu_si512(&dl[i0], u0l); _mm512_storeu_si512(&dl[i1], _mm512_xor_si512(u0l, ol));
#ifndef SS_STD128
            __m512i eh = _mm512_loadu_si512(&sh[i0]), oh = _mm512_loadu_si512(&sh[i1]);
            __m512i u0h = _mm512_xor_si512(eh, gf128_mul_x4(vtw, oh));
            _mm512_storeu_si512(&dh[i0], u0h); _mm512_storeu_si512(&dh[i1], _mm512_xor_si512(u0h, oh));
#endif
        }
        p += take;
    }
}

static void ss_f0_ntt_bot_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)nt; (void)scr;
    ss_f0_ntt_ctx_t *ctx = (ss_f0_ntt_ctx_t *)vctx;
    uint32_t slice_off = (uint32_t)tid * 32768u;
    uint32_t slice_x = ctx->x_part_base + slice_off;
    gf128_t *dl = ctx->dst_l + slice_off;
#ifndef SS_STD128
    gf128_t *dh = ctx->dst_h + slice_off;
#endif
    for (int i = 14; i >= 0; i--) {
        uint32_t half = 1u << i, stride = half << 1;
        for (uint32_t blk = 0; blk < 32768u; blk += stride) {
            gf128_t tw = ss_fri_twiddle_gf128(i, (slice_x | blk) >> (i + 1));
            if (half >= 4u) {
                __m512i vtw = gf128_bcast_x4(tw);
                for (uint32_t j = 0; j < half; j += 4) {
                    __m512i el = _mm512_loadu_si512(&dl[blk+j]), ol = _mm512_loadu_si512(&dl[blk+j+half]);
                    __m512i u0l = _mm512_xor_si512(el, gf128_mul_x4(vtw, ol));
                    _mm512_storeu_si512(&dl[blk+j], u0l); _mm512_storeu_si512(&dl[blk+j+half], _mm512_xor_si512(u0l, ol));
#ifndef SS_STD128
                    __m512i eh = _mm512_loadu_si512(&dh[blk+j]), oh = _mm512_loadu_si512(&dh[blk+j+half]);
                    __m512i u0h = _mm512_xor_si512(eh, gf128_mul_x4(vtw, oh));
                    _mm512_storeu_si512(&dh[blk+j], u0h); _mm512_storeu_si512(&dh[blk+j+half], _mm512_xor_si512(u0h, oh));
#endif
                }
            } else {
                for (uint32_t j = 0; j < half; j++) {
                    gf128_t el = dl[blk+j], ol = dl[blk+j+half];
                    gf128_t u0l = gf128_add(el, gf128_mul(tw, ol));
                    dl[blk+j] = u0l; dl[blk+j+half] = gf128_add(u0l, ol);
#ifndef SS_STD128
                    gf128_t eh = dh[blk+j], oh = dh[blk+j+half];
                    gf128_t u0h = gf128_add(eh, gf128_mul(tw, oh));
                    dh[blk+j] = u0h; dh[blk+j+half] = gf128_add(u0h, oh);
#endif
                }
            }
        }
    }
}

/* Parallel 4-Way AVX-512 FRI Fold Worker (`F[i] -> F[i+1]`) */
typedef struct {
    const gf128_t *in_l, *in_h;
    gf128_t       *out_l, *out_h;
    int            round_i;
    uint32_t       n_out;
    ss_fe_t        z;
} ss_fri_fold_ctx_t;

static void ss_fri_fold_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_fri_fold_ctx_t *ctx = (ss_fri_fold_ctx_t *)vctx;
    uint32_t p_per = ctx->n_out / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * p_per, p1 = (tid == nt - 1) ? ctx->n_out : (p0 + p_per);
    int ri = ctx->round_i;
#ifdef SS_STD128
    __m512i vzl = gf128_bcast_x4(ctx->z);
#else
    __m512i vzl = gf128_bcast_x4(ctx->z.lo), vzh = gf128_bcast_x4(ctx->z.hi);
#endif
    uint32_t p = p0;
    for (; p + 4u <= p1; p += 4u) {
        gf128_t w4[4];
        for (int k = 0; k < 4; k++) w4[k] = ss_fri_twiddle_gf128(ri, p + (uint32_t)k);
        __m512i vw = _mm512_loadu_si512(w4);
        __m512i f0l, f1l;
        deinterleave_x4(_mm512_loadu_si512(&ctx->in_l[2u*p]), _mm512_loadu_si512(&ctx->in_l[2u*p+4u]), &f0l, &f1l);
        __m512i odl = _mm512_xor_si512(f0l, f1l), evl = _mm512_xor_si512(f0l, gf128_mul_x4(odl, vw));
#ifdef SS_STD128
        _mm512_storeu_si512(&ctx->out_l[p], _mm512_xor_si512(evl, gf128_mul_x4(vzl, _mm512_xor_si512(evl, odl))));
#else
        __m512i f0h, f1h, pl, ph;
        deinterleave_x4(_mm512_loadu_si512(&ctx->in_h[2u*p]), _mm512_loadu_si512(&ctx->in_h[2u*p+4u]), &f0h, &f1h);
        __m512i odh = _mm512_xor_si512(f0h, f1h), evh = _mm512_xor_si512(f0h, gf128_mul_x4(odh, vw));
        gf256_mul_soa_x4(vzl, vzh, _mm512_xor_si512(evl, odl), _mm512_xor_si512(evh, odh), &pl, &ph);
        _mm512_storeu_si512(&ctx->out_l[p], _mm512_xor_si512(evl, pl));
        _mm512_storeu_si512(&ctx->out_h[p], _mm512_xor_si512(evh, ph));
#endif
    }
    for (; p < p1; p++) {
#ifdef SS_STD128
        ctx->out_l[p] = ss_fri_fold_pair(ctx->in_l[2u*p], ctx->in_l[2u*p+1u], ri, p, ctx->z);
#else
        gf256_t res = ss_fri_fold_pair((gf256_t){ctx->in_l[2u*p], ctx->in_h[2u*p]}, (gf256_t){ctx->in_l[2u*p+1u], ctx->in_h[2u*p+1u]}, ri, p, ctx->z);
        ctx->out_l[p] = res.lo; ctx->out_h[p] = res.hi;
#endif
    }
}

/* Parallel Fold-by-8 FRI Merkle Tree Builder */
typedef struct {
    const gf128_t *fl_l, *fl_h;
    uint8_t      (*tree)[QROM_DIGEST_BYTES];
    uint32_t       n_leaves;
} ss_fri_tree_ctx_t;

static void ss_fri_tree_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    ss_fri_tree_ctx_t *ctx = (ss_fri_tree_ctx_t *)vctx;
    uint32_t n_per = ctx->n_leaves / (uint32_t)nt;
    uint32_t l0 = (uint32_t)tid * n_per, l1 = l0 + n_per;
    uint8_t (*dst)[QROM_DIGEST_BYTES] = ctx->tree + ctx->n_leaves;
    for (uint32_t lf = l0; lf < l1; lf++) {
        ss_fe_t grp[SS_FRI_ARITY];
        for (uint32_t k = 0; k < SS_FRI_ARITY; k++) {
#ifdef SS_STD128
            grp[k] = ctx->fl_l[SS_FRI_ARITY * lf + k];
#else
            grp[k] = (gf256_t){ ctx->fl_l[SS_FRI_ARITY * lf + k], ctx->fl_h[SS_FRI_ARITY * lf + k] };
#endif
        }
        ss_hash_fri8_leaf(grp, dst[lf]);
    }
    uint32_t lvl_off = ctx->n_leaves >> 1, base_i = l0 >> 1, cnt = n_per >> 1;
    while (cnt >= 1u) {
        if (cnt >= 4u) {
            for (uint32_t i = 0; i < cnt; i += 4u)
                qrom_parents_4x(&ctx->tree[2u * (lvl_off + base_i + i)], &ctx->tree[lvl_off + base_i + i]);
        } else {
            for (uint32_t i = 0; i < cnt; i++)
                qrom_parent_dig(ctx->tree[2u * (lvl_off + base_i + i)], ctx->tree[2u * (lvl_off + base_i + i) + 1u], ctx->tree[lvl_off + base_i + i]);
        }
        lvl_off >>= 1; base_i >>= 1; cnt >>= 1;
    }
}

/* ==================== TOP-LEVEL SINGLE-SHOT PROVER ==================== */
typedef void (*ss_mut_fn)(ss_mem_t *m, void *ctx);

static void ss_stark_prove(
    ccd_pool_t *pool, ss_mem_t *m, const ss_lin_sys_t *sys,
    const uint8_t fs_pub_digest[32], int n_queries, int pow_bits,
    int stage1_already_done, ss_mut_fn mut_fn, void *mut_ctx, ss_proof_t *pf
) {
    int nt = pool->n_threads;
    memset(pf, 0, sizeof(*pf));
    memcpy(pf->hdr.fs_pub_digest, fs_pub_digest, 32);
    pf->hdr.n_queries = n_queries;
    pf->hdr.pow_bits  = pow_bits;

    /* 1. Stage 1 Witness (can be pre-overlapped with WAN arrivals!) */
    if (!stage1_already_done) {
        ss_wit_ctx_t wctx = { m->inputs, 0, SS_N_HH, m->X_bytes, m->Y_bytes, { m->polys[0], m->polys[1], m->polys[2] } };
        pool_run(pool, ss_stage1_wit_worker, &wctx);
    }
    if (mut_fn) mut_fn(m, mut_ctx);

    /* 2. Stage 2: Split polys + 2-Stage L3-Resident GFNI + L1D VPCLMULQDQ RS21/RS22 NTT + tree0! */
    ss_split_ctx_t spctx = { { m->polys[0], m->polys[1], m->polys[2] },
                             { m->polys_lo[0], m->polys_lo[1], m->polys_lo[2] },
                             { m->polys_hi[0], m->polys_hi[1], m->polys_hi[2] } };
    pool_run(pool, ss_split_polys_worker, &spctx);

    uint32_t n_parts = 1u << LOG_RATE;
    for (uint32_t qp = 0; qp < n_parts; qp++) {
        uint32_t x_base = qp << LOG_K, l_base = qp << (LOG_K - 1);
        for (int c = 0; c < SS_N_CHUNKS; c++) {
            /* 2-Pass Fused Radix-4 (`lv=18,17` then `lv=16,15`) -> 2x less DRAM traffic! */
            ss_ntt_top4_ctx_t tc0 = { m->polys_lo[c], m->polys_hi[c], m->work_lo, m->work_hi, x_base, LOG_K - 1 };
            pool_run(pool, ss_ntt_top4_worker, &tc0);
            ss_ntt_top4_ctx_t tc1 = { NULL, NULL, m->work_lo, m->work_hi, x_base, LOG_K - 3 };
            pool_run(pool, ss_ntt_top4_worker, &tc1);
            ss_ntt_bot_ctx_t bc = { m->work_lo, m->work_hi, x_base, c, m->q_chunk_roots };
            pool_run(pool, ss_ntt_bot_worker, &bc);
        }
        ss_merge_tree0_ctx_t mc = { m->q_chunk_roots, m->tree0, l_base };
        pool_run(pool, ss_merge_tree0_worker, &mc);
    }
    for (uint32_t lvl = (n_parts * (uint32_t)nt) >> 1; lvl >= 1u; lvl >>= 1)
        for (uint32_t i = 0; i < lvl; i++)
            qrom_parent_dig(m->tree0[2u * (lvl + i)], m->tree0[2u * (lvl + i) + 1u], m->tree0[lvl + i]);
    memcpy(pf->hdr.commit_root, m->tree0[1], QROM_DIGEST_BYTES);

    /* 3. Stage 3A: S-Box Zerocheck (24 rounds!) */
    qrom_fs_t fs; qrom_fs_init(&fs, SS_FS_DOM);
    qrom_fs_absorb(&fs, pf->hdr.fs_pub_digest, 32);
    qrom_fs_absorb(&fs, pf->hdr.commit_root, QROM_DIGEST_BYTES);

    ss_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = ss_fs_squeeze(&fs, 10u + (uint32_t)k);
    ss_fe_t gamma = ss_fs_squeeze(&fs, 50), gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = ss_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam_A[r] = gp; gp = ss_mul(gp, gamma); gam_B[r] = gp; gp = ss_mul(gp, gamma); }

    for (int d = 0; d <= LOG_HASHES; d++) {
        uint32_t cnt = N_HASHES >> d;
        ss_build_eq_lsb_par(pool, r_zc + LOG_CELLS + d, LOG_HASHES - d, ss_one(), m->eq_hash_lvl[d]);
        for (uint32_t i = 0; i < cnt; i++) {
#ifdef SS_STD128
            m->eq_h_lo[d][i] = m->eq_hash_lvl[d][i];
#else
            m->eq_h_lo[d][i] = m->eq_hash_lvl[d][i].lo; m->eq_h_hi[d][i] = m->eq_hash_lvl[d][i].hi;
#endif
        }
    }
    ss_psi_eq_ctx_t psi_l = { m->eq_h_lo[0], m->eq_psi_lo };
    pool_run(pool, ss_psi_eq_worker, &psi_l);
#ifndef SS_STD128
    ss_psi_eq_ctx_t psi_h = { m->eq_h_hi[0], m->eq_psi_hi };
    pool_run(pool, ss_psi_eq_worker, &psi_h);
#endif

    {
        ss_fe_t eq_c0[32]; ss_build_eq_lsb(r_zc + 1, 5, eq_c0);
        ss_r0_ctx_t r0c = { .X_bytes = m->X_bytes, .Y_bytes = m->Y_bytes, .eq_psi_lo = m->eq_psi_lo,
                            .eq_psi_hi = m->eq_psi_hi, .eq_cell_r0 = eq_c0, .gam_A = gam_A, .gam_B = gam_B };
        pool_run(pool, ss_zc_r0_worker, &r0c);
        ss_fe_t q0 = ss_zero(), q2 = ss_zero(), q3 = ss_zero();
        for (int t = 0; t < nt; t++) { q0 = ss_add(q0, r0c.p_q0[t]); q2 = ss_add(q2, r0c.p_q2[t]); q3 = ss_add(q3, r0c.p_q3[t]); }
        pf->hdr.zc_q0[0] = q0; pf->hdr.zc_q2[0] = q2; pf->hdr.zc_q3[0] = q3;
        ss_fe_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[0] = ss_fs_squeeze(&fs, 100);
    }
    for (int rk = 1; rk <= 5; rk++) {
        ss_fe_t eq_fold[32], eq_rem[16];
        gf128_t ef_l[32];
#ifndef SS_STD128
        gf128_t ef_h[32];
#endif
        ss_build_eq_lsb(z_zc, rk, eq_fold);
        for (int k = 0; k < (1 << rk); k++) {
#ifdef SS_STD128
            ef_l[k] = eq_fold[k];
#else
            ef_l[k] = eq_fold[k].lo; ef_h[k] = eq_fold[k].hi;
#endif
        }
        if (rk < 5) ss_build_eq_lsb(r_zc + rk + 1, 5 - rk, eq_rem); else eq_rem[0] = ss_one();
        ss_zc_stream_ctx_t sc __attribute__((aligned(64))) = {
            .X_bytes = m->X_bytes, .Y_bytes = m->Y_bytes, .eq_h_lo = m->eq_h_lo[0], .eq_h_hi = m->eq_h_hi[0],
            .eq_rem = eq_rem, .gam_A = gam_A, .gam_B = gam_B, .rk = rk,
            .X_lo_out = (rk == 5) ? m->X_al : NULL, .X_hi_out = (rk == 5) ? m->X_ah : NULL,
            .Y_lo_out = (rk == 5) ? m->Y_al : NULL, .Y_hi_out = (rk == 5) ? m->Y_ah : NULL
        };
        build_vpshufb_eq_lut(ef_l, 1 << rk, sc.lut_lo_l, sc.lut_hi_l);
#ifndef SS_STD128
        build_vpshufb_eq_lut(ef_h, 1 << rk, sc.lut_lo_h, sc.lut_hi_h);
#endif
        pool_run(pool, ss_zc_stream_worker, &sc);
        ss_fe_t q0 = ss_zero(), q2 = ss_zero(), q3 = ss_zero();
        for (int t = 0; t < nt; t++) { q0 = ss_add(q0, sc.p_q0[t]); q2 = ss_add(q2, sc.p_q2[t]); q3 = ss_add(q3, sc.p_q3[t]); }
        pf->hdr.zc_q0[rk] = q0; pf->hdr.zc_q2[rk] = q2; pf->hdr.zc_q3[rk] = q3;
        ss_fe_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[rk] = ss_fs_squeeze(&fs, 100u + (uint32_t)rk);
    }
    gf128_t *Xcl = m->X_al, *Xch = m->X_ah, *Ycl = m->Y_al, *Ych = m->Y_ah;
    gf128_t *Xnl = m->X_bl, *Xnh = m->X_bh, *Ynl = m->Y_bl, *Ynh = m->Y_bh;
    uint32_t cur_h = N_HASHES << 1;
    for (int rk = 6; rk < LOG_ZC; rk++) {
        cur_h >>= 1;
        int d = rk - LOG_CELLS + 1;
        ss_zc_mat_ctx_t mc = { .X_lo_in = Xcl, .X_hi_in = Xch, .Y_lo_in = Ycl, .Y_hi_in = Ych,
                               .X_lo_out = Xnl, .X_hi_out = Xnh, .Y_lo_out = Ynl, .Y_hi_out = Ynh,
                               .eq_h_lo = m->eq_h_lo[d], .eq_h_hi = m->eq_h_hi[d],
                               .gam_A = gam_A, .gam_B = gam_B, .z_prev = z_zc[rk - 1], .n_out = cur_h };
        ss_fe_t q0 = ss_zero(), q2 = ss_zero(), q3 = ss_zero();
        if (cur_h >= (uint32_t)(nt * 8)) {
            pool_run(pool, ss_zc_mat_worker, &mc);
            for (int t = 0; t < nt; t++) { q0 = ss_add(q0, mc.p_q0[t]); q2 = ss_add(q2, mc.p_q2[t]); q3 = ss_add(q3, mc.p_q3[t]); }
        } else {
            ss_zc_mat_worker(0, 1, &mc, NULL); q0 = mc.p_q0[0]; q2 = mc.p_q2[0]; q3 = mc.p_q3[0];
        }
        pf->hdr.zc_q0[rk] = q0; pf->hdr.zc_q2[rk] = q2; pf->hdr.zc_q3[rk] = q3;
        ss_fe_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[rk] = ss_fs_squeeze(&fs, 100u + (uint32_t)rk);
        gf128_t *tmp;
        tmp = Xcl; Xcl = Xnl; Xnl = tmp; tmp = Ycl; Ycl = Ynl; Ynl = tmp;
#ifndef SS_STD128
        tmp = Xch; Xch = Xnh; Xnh = tmp; tmp = Ych; Ych = Ynh; Ynh = tmp;
#endif
    }
    for (int r = 0; r < N_ROUNDS; r++) {
#ifdef SS_STD128
        ss_fe_t x0 = Xcl[2*r+0], x1 = Xcl[2*r+1], y0 = Ycl[2*r+0], y1 = Ycl[2*r+1];
#else
        ss_fe_t x0 = { Xcl[2*r+0], Xch[2*r+0] }, x1 = { Xcl[2*r+1], Xch[2*r+1] };
        ss_fe_t y0 = { Ycl[2*r+0], Ych[2*r+0] }, y1 = { Ycl[2*r+1], Ych[2*r+1] };
#endif
        pf->hdr.X_claim[r] = ss_add(x0, ss_mul(z_zc[LOG_ZC - 1], ss_add(x0, x1)));
        pf->hdr.Y_claim[r] = ss_add(y0, ss_mul(z_zc[LOG_ZC - 1], ss_add(y0, y1)));
    }
    qrom_fs_absorb(&fs, pf->hdr.X_claim, sizeof(pf->hdr.X_claim));
    qrom_fs_absorb(&fs, pf->hdr.Y_claim, sizeof(pf->hdr.Y_claim));

    /* 4. 2,048-Slot Zero-Overflow Stake Adder Zerocheck (17 rounds!) */
    ss_fe_t z_add[SS_ADDER_VARS];
    ss_run_adder_zerocheck(pool, m, &fs, pf->hdr.add_q0, pf->hdr.add_q2, pf->hdr.add_q3, pf->hdr.add_claims, z_add);
    qrom_fs_absorb(&fs, pf->hdr.add_claims, sizeof(pf->hdr.add_claims));

    /* 5. Parallel Stage 3B (16-Sublane Multilinear Constraint Sumcheck, 18 rounds!) */
    ss_fe_t r_wire[SS_LOG_CONSTRAINTS];
    for (int k = 0; k < SS_LOG_CONSTRAINTS; k++) r_wire[k] = ss_fs_squeeze(&fs, 160u + (uint32_t)k);
    int l_act = 1; while ((1u << l_act) < sys->n_con) l_act++;
    ss_fe_t top_sc = ss_one();
    for (int k = l_act; k < SS_LOG_CONSTRAINTS; k++) top_sc = ss_mul(top_sc, ss_add(ss_one(), r_wire[k]));
    ss_build_eq_lsb_par(pool, r_wire, l_act, top_sc, m->w_con);

    ss_fe_t z_w[LOG_HASHES];
    {
        ss_3b_init_ctx_t ic = { m->polys[0], m->polys[2], sys, m->w_con,
                                m->sub_vl_a, m->sub_vh_a, m->sub_cl_a, m->sub_ch_a };
        pool_run(pool, ss_3b_init_r0_worker, &ic);
        ss_fe_t s0 = ss_zero(), s1 = ss_zero(), s2 = ss_zero();
        for (int s = 0; s < 16; s++) { s0 = ss_add(s0, ic.p_s0[s]); s1 = ss_add(s1, ic.p_s1[s]); s2 = ss_add(s2, ic.p_s2[s]); }
        pf->hdr.ww_s0[0] = s0; pf->hdr.ww_s2[0] = s2;
        ss_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_w[0] = ss_fs_squeeze(&fs, 180);
    }
    gf128_t *Vcl[16], *Vch[16], *Vnl[16], *Vnh[16], *Ccl[16], *Cch[16], *Cnl[16], *Cnh[16];
    for (int k = 0; k < 16; k++) {
        Vcl[k] = m->sub_vl_a[k]; Vch[k] = m->sub_vh_a[k]; Vnl[k] = m->sub_vl_b[k]; Vnh[k] = m->sub_vh_b[k];
        Ccl[k] = m->sub_cl_a[k]; Cch[k] = m->sub_ch_a[k]; Cnl[k] = m->sub_cl_b[k]; Cnh[k] = m->sub_ch_b[k];
    }
    uint32_t cur_w = N_HASHES;
    for (int r = 1; r < LOG_HASHES; r++) {
        cur_w >>= 1;
        ss_sc_ctx_t sc = { .n_polys = 16, .t_is_base = (r == 1), .n_out = cur_w, .ch = z_w[r - 1] };
        for (int k = 0; k < 16; k++) {
            sc.T_lo_in[k] = Vcl[k]; sc.T_hi_in[k] = Vch[k]; sc.E_lo_in[k] = Ccl[k]; sc.E_hi_in[k] = Cch[k];
            sc.T_lo_out[k] = Vnl[k]; sc.T_hi_out[k] = Vnh[k]; sc.E_lo_out[k] = Cnl[k]; sc.E_hi_out[k] = Cnh[k];
        }
        ss_fe_t s0 = ss_zero(), s1 = ss_zero(), s2 = ss_zero();
        if (cur_w >= (uint32_t)(nt * 8)) {
            pool_run(pool, ss_sc_worker, &sc);
            for (int t = 0; t < nt; t++) { s0 = ss_add(s0, sc.p_s0[t]); s1 = ss_add(s1, sc.p_s1[t]); s2 = ss_add(s2, sc.p_s2[t]); }
        } else {
            ss_sc_worker(0, 1, &sc, NULL); s0 = sc.p_s0[0]; s1 = sc.p_s1[0]; s2 = sc.p_s2[0];
        }
        pf->hdr.ww_s0[r] = s0; pf->hdr.ww_s2[r] = s2;
        ss_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_w[r] = ss_fs_squeeze(&fs, 180u + (uint32_t)r);
        for (int k = 0; k < 16; k++) {
            gf128_t *t;
            t = Vcl[k]; Vcl[k] = Vnl[k]; Vnl[k] = t; t = Ccl[k]; Ccl[k] = Cnl[k]; Cnl[k] = t;
#ifndef SS_STD128
            t = Vch[k]; Vch[k] = Vnh[k]; Vnh[k] = t; t = Cch[k]; Cch[k] = Cnh[k]; Cnh[k] = t;
#endif
        }
    }
    for (int l = 0; l < 8; l++) {
#ifdef SS_STD128
        ss_fe_t m0 = Vcl[l][0], m1 = Vcl[l][1], o0 = Vcl[8+l][0], o1 = Vcl[8+l][1];
#else
        ss_fe_t m0 = { Vcl[l][0], Vch[l][0] }, m1 = { Vcl[l][1], Vch[l][1] };
        ss_fe_t o0 = { Vcl[8+l][0], Vch[8+l][0] }, o1 = { Vcl[8+l][1], Vch[8+l][1] };
#endif
        pf->hdr.M_sub_claim[l] = ss_add(m0, ss_mul(z_w[LOG_HASHES - 1], ss_add(m0, m1)));
        pf->hdr.O_sub_claim[l] = ss_add(o0, ss_mul(z_w[LOG_HASHES - 1], ss_add(o0, o1)));
    }
    qrom_fs_absorb(&fs, pf->hdr.M_sub_claim, sizeof(pf->hdr.M_sub_claim));
    qrom_fs_absorb(&fs, pf->hdr.O_sub_claim, sizeof(pf->hdr.O_sub_claim));

    /* 6. Stage 4 Ring-Switching (O1 + O2 + 22-Round 3-Poly Outer Sumcheck!) */
    ss_fe_t eta = ss_fs_squeeze(&fs, 200), rho = ss_fs_squeeze(&fs, 201), xi = ss_fs_squeeze(&fs, 202);
    ss_fe_t a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix[64];
    ss_fe_t *eq_hi   = (ss_fe_t *)ss_alloc64(SS_N_HH * sizeof(ss_fe_t));
    ss_fe_t *eq_w_hi = (ss_fe_t *)ss_alloc64(SS_N_HH * sizeof(ss_fe_t));
    ss_compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    ss_build_eq_lsb(z_zc, LOG_CELLS, eq_c);
    ss_compute_grostl_wmix(eq_c, W_mix);
    ss_build_eq_lsb(z_zc + LOG_CELLS + 7, SS_LOG_HH, eq_hi);
    ss_build_eq_lsb(z_w  + 7,             SS_LOG_HH, eq_w_hi);

    gf128_t *Wp_l  = (gf128_t *)ss_alloc64(12u * 512u * sizeof(gf128_t));
    gf128_t *Wp_h  = (gf128_t *)ss_alloc64(12u * 512u * sizeof(gf128_t));
    gf128_t *WBM_l = (gf128_t *)ss_alloc64(512u * sizeof(gf128_t));
    gf128_t *WBM_h = (gf128_t *)ss_alloc64(512u * sizeof(gf128_t));
    gf128_t *WBO_l = (gf128_t *)ss_alloc64(512u * sizeof(gf128_t));
    gf128_t *WBO_h = (gf128_t *)ss_alloc64(512u * sizeof(gf128_t));
    gf128_t *WCM_l = (gf128_t *)ss_alloc64(512u * sizeof(gf128_t));
    gf128_t *WCM_h = (gf128_t *)ss_alloc64(512u * sizeof(gf128_t));
    memset(WCM_l, 0, 512u * sizeof(gf128_t)); memset(WCM_h, 0, 512u * sizeof(gf128_t));

    for (int st = 0; st < 12; st++) {
        for (int c = 0; c < 64; c++) {
            ss_fe_t wc1 = ss_mul(a_st[st], eq_c[c]), wc2 = ss_mul(d_st[st], W_mix[c]);
            for (int b = 0; b < 8; b++) {
                int idx = (st * 64 + c) * 8 + b;
                ss_fe_t vp = ss_add(ss_mul_base(wc1, IOTA16_BASIS[b]), ss_mul_base(wc2, g_omega_tilde[b]));
#ifdef SS_STD128
                Wp_l[idx] = vp;
#else
                Wp_l[idx] = vp.lo; Wp_h[idx] = vp.hi;
#endif
            }
        }
    }
    ss_fe_t rho_pow[16]; rho_pow[0] = ss_one();
    for (int k = 1; k < 16; k++) rho_pow[k] = ss_mul(rho_pow[k - 1], rho);
    for (int sub = 0; sub < 8; sub++) {
        for (int by = 0; by < 8; by++) {
            int c = 8 * sub + by;
            for (int b = 0; b < 8; b++) {
                int bp = 8 * by + b, idx = c * 8 + b;
                gf128_t eb = gf128_zero(); eb.w[bp >> 5] = 1u << (bp & 31);
                ss_fe_t vm = ss_mul_base(rho_pow[sub], eb), vo = ss_mul_base(rho_pow[8 + sub], eb);
#ifdef SS_STD128
                WBM_l[idx] = vm; WBO_l[idx] = vo;
#else
                WBM_l[idx] = vm.lo; WBM_h[idx] = vm.hi; WBO_l[idx] = vo.lo; WBO_h[idx] = vo.hi;
#endif
            }
        }
    }
    ss_fe_t eq_zi[64], xi_pow[5], eq_c_hh[SS_ADDER_HH];
    xi_pow[0] = ss_one();
    for (int k = 1; k < 5; k++) xi_pow[k] = ss_mul(xi_pow[k - 1], xi);
    ss_build_eq_lsb(z_add, 6, eq_zi);
    ss_build_eq_lsb(z_add + 13, 4, eq_c_hh);
    for (int i = 0; i < 64; i++) {
        int c = i >> 3, b = i & 7;
        ss_fe_t v0 = ss_mul(xi_pow[0], eq_zi[i]), v1 = ss_mul(xi_pow[1], eq_zi[i]), v4 = ss_mul(xi_pow[4], eq_zi[i]);
        ss_fe_t wc = ss_mul(xi_pow[2], eq_zi[i]);
        if (i > 0) wc = ss_add(wc, ss_mul(xi_pow[3], eq_zi[i - 1]));
#ifdef SS_STD128
        WCM_l[(0+c)*8+b] = v0; WCM_l[(8+c)*8+b] = v1; WCM_l[(16+c)*8+b] = wc; WCM_l[(24+c)*8+b] = v4;
#else
        WCM_l[(0+c)*8+b]  = v0.lo; WCM_h[(0+c)*8+b]  = v0.hi;
        WCM_l[(8+c)*8+b]  = v1.lo; WCM_h[(8+c)*8+b]  = v1.hi;
        WCM_l[(16+c)*8+b] = wc.lo; WCM_h[(16+c)*8+b] = wc.hi;
        WCM_l[(24+c)*8+b] = v4.lo; WCM_h[(24+c)*8+b] = v4.hi;
#endif
    }

    /* Compute s_partial_A & s_partial_B (1 pass in Std128, 3 Karatsuba passes in QROM256!) */
    gf128_t *eh128  = (gf128_t *)ss_alloc64(SS_N_HH * sizeof(gf128_t));
    gf128_t *ewh128 = (gf128_t *)ss_alloc64(SS_N_HH * sizeof(gf128_t));
#ifdef SS_STD128
    {
        ss_o1_ctx_t o1 = { { m->polys[0], m->polys[1], m->polys[2] }, Wp_l, eq_hi, WBM_l, WBO_l, eq_w_hi };
        pool_run(pool, ss_o1_worker, &o1);
        for (int u = 0; u < 128; u++) {
            gf128_t sa = gf128_zero(), sb = gf128_zero();
            for (int t = 0; t < nt; t++) { sa = gf128_add(sa, o1.p_sA[t][u]); sb = gf128_add(sb, o1.p_sB[t][u]); }
            pf->hdr.s_partial_A[u] = sa; pf->hdr.s_partial_B[u] = sb;
        }
    }
#else
    {
        gf128_t sa_k[3][128], sb_k[3][128];
        memset(sa_k, 0, sizeof(sa_k)); memset(sb_k, 0, sizeof(sb_k));
        for (int pass = 0; pass < 3; pass++) {
            for (int i = 0; i < 12 * 512; i++)
                m->W_state_p[i] = (pass == 0) ? Wp_l[i] : (pass == 1) ? Wp_h[i] : gf128_add(Wp_l[i], Wp_h[i]);
            for (int i = 0; i < 512; i++) {
                m->W_B_M[i] = (pass == 0) ? WBM_l[i] : (pass == 1) ? WBM_h[i] : gf128_add(WBM_l[i], WBM_h[i]);
                m->W_B_O[i] = (pass == 0) ? WBO_l[i] : (pass == 1) ? WBO_h[i] : gf128_add(WBO_l[i], WBO_h[i]);
            }
            for (uint32_t h = 0; h < SS_N_HH; h++) {
                eh128[h]  = (pass == 0) ? eq_hi[h].lo   : (pass == 1) ? eq_hi[h].hi   : gf128_add(eq_hi[h].lo,   eq_hi[h].hi);
                ewh128[h] = (pass == 0) ? eq_w_hi[h].lo : (pass == 1) ? eq_w_hi[h].hi : gf128_add(eq_w_hi[h].lo, eq_w_hi[h].hi);
            }
            ss_o1_ctx_t o1 = { { m->polys[0], m->polys[1], m->polys[2] }, m->W_state_p, eh128, m->W_B_M, m->W_B_O, ewh128 };
            pool_run(pool, ss_o1_worker, &o1);
            for (int u = 0; u < 128; u++)
                for (int t = 0; t < nt; t++) {
                    sa_k[pass][u] = gf128_add(sa_k[pass][u], o1.p_sA[t][u]);
                    sb_k[pass][u] = gf128_add(sb_k[pass][u], o1.p_sB[t][u]);
                }
        }
        for (int u = 0; u < 128; u++) {
            pf->hdr.s_partial_A[u] = (gf256_t){ gf128_add(sa_k[0][u], gf128_mul(g_gf256_tau, sa_k[1][u])), gf128_add(sa_k[2][u], sa_k[0][u]) };
            pf->hdr.s_partial_B[u] = (gf256_t){ gf128_add(sb_k[0][u], gf128_mul(g_gf256_tau, sb_k[1][u])), gf128_add(sb_k[2][u], sb_k[0][u]) };
        }
    }
#endif
    free(eh128); free(ewh128);

    /* Compute s_partial_C across the 16 adder hh-blocks (`SS_N_HH - 16 .. SS_N_HH - 1`) */
    for (int u = 0; u < 128; u++) pf->hdr.s_partial_C[u] = ss_zero();
    for (uint32_t t = 0; t < SS_ADDER_HH; t++) {
        uint32_t hh = (SS_N_HH - SS_ADDER_HH) + t;
        const uint8_t *sp = m->polys[0] + ((size_t)hh * 4u) * 8192u;
        ss_fe_t w_hh = eq_c_hh[t];
        for (int k = 0; k < 256; k++) {
            uint64_t m0, m1; memcpy(&m0, sp + k * 16 + 0, 8); memcpy(&m1, sp + k * 16 + 8, 8);
#ifdef SS_STD128
            ss_fe_t wk = ss_mul(w_hh, WCM_l[k]);
#else
            ss_fe_t wk = gf256_mul(w_hh, (gf256_t){ WCM_l[k], WCM_h[k] });
#endif
            while (m0) { int u = __builtin_ctzll(m0); pf->hdr.s_partial_C[u]      = ss_add(pf->hdr.s_partial_C[u],      wk); m0 &= m0 - 1ULL; }
            while (m1) { int u = __builtin_ctzll(m1); pf->hdr.s_partial_C[64 + u] = ss_add(pf->hdr.s_partial_C[64 + u], wk); m1 &= m1 - 1ULL; }
        }
    }

    qrom_fs_absorb(&fs, pf->hdr.s_partial_A, sizeof(pf->hdr.s_partial_A));
    qrom_fs_absorb(&fs, pf->hdr.s_partial_B, sizeof(pf->hdr.s_partial_B));
    qrom_fs_absorb(&fs, pf->hdr.s_partial_C, sizeof(pf->hdr.s_partial_C));
    ss_fe_t alpha = ss_fs_squeeze(&fs, 210), mu = ss_fs_squeeze(&fs, 211), mu2 = ss_sq(mu);

    /* Build Frobenius VPSHUFB LUTs */
#ifdef SS_STD128
    {
        gf128_t c_frob[128], q_w[128], e_cur[128];
        c_frob[0] = gf128_one();
        for (int k = 1; k < 128; k++) c_frob[k] = gf128_mul(c_frob[k - 1], alpha);
        for (int w = 0; w < 128; w++) { e_cur[w] = gf128_zero(); e_cur[w].w[w >> 5] = 1u << (w & 31); q_w[w] = gf128_zero(); }
        for (int k = 0; k < 128; k++)
            for (int w = 0; w < 128; w++) { q_w[w] = gf128_add(q_w[w], gf128_mul(c_frob[k], e_cur[w])); e_cur[w] = gf128_sq(e_cur[w]); }
        for (int row = 0; row < 16; row++) build_vpshufb_byte_row(&q_w[8 * row], m->fb128_lo[row], m->fb128_hi[row]);
    }
#else
    {
        gf256_t c_frob[256], q_w[256], e_cur[256];
        c_frob[0] = gf256_one();
        for (int k = 1; k < 256; k++) c_frob[k] = gf256_mul(c_frob[k - 1], alpha);
        for (int w = 0; w < 256; w++) {
            e_cur[w] = gf256_zero();
            if (w < 128) e_cur[w].lo.w[w >> 5] = 1u << (w & 31); else e_cur[w].hi.w[(w - 128) >> 5] = 1u << ((w - 128) & 31);
            q_w[w] = gf256_zero();
        }
        for (int k = 0; k < 256; k++)
            for (int w = 0; w < 256; w++) { q_w[w] = gf256_add(q_w[w], gf256_mul(c_frob[k], e_cur[w])); e_cur[w] = gf256_sq(e_cur[w]); }
        for (int row = 0; row < 16; row++) {
            gf128_t b_ll[8], b_lh[8], b_hl[8], b_hh[8];
            for (int b = 0; b < 8; b++) {
                b_ll[b] = q_w[8*row+b].lo; b_lh[b] = q_w[8*row+b].hi;
                b_hl[b] = q_w[128+8*row+b].lo; b_hh[b] = q_w[128+8*row+b].hi;
            }
            build_vpshufb_byte_row(b_ll, m->fb256_ll_lo[row], m->fb256_ll_hi[row]);
            build_vpshufb_byte_row(b_lh, m->fb256_lh_lo[row], m->fb256_lh_hi[row]);
            build_vpshufb_byte_row(b_hl, m->fb256_hl_lo[row], m->fb256_hl_hi[row]);
            build_vpshufb_byte_row(b_hh, m->fb256_hh_lo[row], m->fb256_hh_hi[row]);
        }
    }
#endif

    ss_fe_t z_open[LOG_OUTER];
    {
        ss_o2_ctx_t o2 = { { m->polys[0], m->polys[1], m->polys[2] }, Wp_l, Wp_h, WBM_l, WBM_h, WBO_l, WBO_h, WCM_l, WCM_h,
                           eq_hi, eq_w_hi, eq_c_hh, mu, mu2, m };
        pool_run(pool, ss_o2_worker, &o2);
        ss_fe_t s0 = ss_zero(), s1 = ss_zero(), s2 = ss_zero();
        for (int t = 0; t < nt; t++) { s0 = ss_add(s0, o2.p_s0[t]); s1 = ss_add(s1, o2.p_s1[t]); s2 = ss_add(s2, o2.p_s2[t]); }
        pf->hdr.wsc_s0[0] = s0; pf->hdr.wsc_s2[0] = s2;
        ss_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_open[0] = ss_fs_squeeze(&fs, 300);
    }
    free(eq_hi); free(eq_w_hi); free(Wp_l); free(Wp_h); free(WBM_l); free(WBM_h); free(WBO_l); free(WBO_h); free(WCM_l); free(WCM_h);

    gf128_t *Tcl[N_POLYS], *Tch[N_POLYS], *Tnl[N_POLYS], *Tnh[N_POLYS];
    gf128_t *Ecl[N_POLYS], *Ech[N_POLYS], *Enl[N_POLYS], *Enh[N_POLYS];
    for (int p = 0; p < N_POLYS; p++) {
        Tcl[p] = m->Tl_a[p]; Tch[p] = m->Th_a[p]; Tnl[p] = m->Tl_b[p]; Tnh[p] = m->Th_b[p];
        Ecl[p] = m->El_a[p]; Ech[p] = m->Eh_a[p]; Enl[p] = m->El_b[p]; Enh[p] = m->Eh_b[p];
    }
    uint32_t cur_o = N_OUTER;
    for (int r = 1; r < LOG_OUTER; r++) {
        cur_o >>= 1;
        ss_sc_ctx_t sc = { .n_polys = N_POLYS, .t_is_base = (r == 1), .n_out = cur_o, .ch = z_open[r - 1] };
        for (int p = 0; p < N_POLYS; p++) {
            sc.T_lo_in[p]  = Tcl[p]; sc.T_hi_in[p]  = Tch[p]; sc.E_lo_in[p]  = Ecl[p]; sc.E_hi_in[p]  = Ech[p];
            sc.T_lo_out[p] = (r == LOG_INTERLEAVE) ? m->T_row_l[p] : Tnl[p];
            sc.T_hi_out[p] = (r == LOG_INTERLEAVE) ? m->T_row_h[p] : Tnh[p];
            sc.E_lo_out[p] = Enl[p]; sc.E_hi_out[p] = Enh[p];
        }
        ss_fe_t s0 = ss_zero(), s1 = ss_zero(), s2 = ss_zero();
        if (cur_o >= (uint32_t)(nt * 8)) {
            pool_run(pool, ss_sc_worker, &sc);
            for (int t = 0; t < nt; t++) { s0 = ss_add(s0, sc.p_s0[t]); s1 = ss_add(s1, sc.p_s1[t]); s2 = ss_add(s2, sc.p_s2[t]); }
        } else {
            ss_sc_worker(0, 1, &sc, NULL); s0 = sc.p_s0[0]; s1 = sc.p_s1[0]; s2 = sc.p_s2[0];
        }
        pf->hdr.wsc_s0[r] = s0; pf->hdr.wsc_s2[r] = s2;
        ss_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_open[r] = ss_fs_squeeze(&fs, 300u + (uint32_t)r);
        for (int p = 0; p < N_POLYS; p++) {
            if (r == LOG_INTERLEAVE) {
                Tcl[p] = m->T_row_l[p]; Tnl[p] = m->Tl_a[p];
#ifndef SS_STD128
                Tch[p] = m->T_row_h[p]; Tnh[p] = m->Th_a[p];
#endif
            } else if (r == LOG_INTERLEAVE + 1) {
                Tcl[p] = m->Tl_a[p]; Tnl[p] = m->Tl_b[p];
#ifndef SS_STD128
                Tch[p] = m->Th_a[p]; Tnh[p] = m->Th_b[p];
#endif
            } else {
                gf128_t *t = Tcl[p]; Tcl[p] = Tnl[p]; Tnl[p] = t;
#ifndef SS_STD128
                t = Tch[p]; Tch[p] = Tnh[p]; Tnh[p] = t;
#endif
            }
            gf128_t *et = Ecl[p]; Ecl[p] = Enl[p]; Enl[p] = et;
#ifndef SS_STD128
            et = Ech[p]; Ech[p] = Enh[p]; Enh[p] = et;
#endif
        }
    }
    for (int p = 0; p < N_POLYS; p++) {
#ifdef SS_STD128
        pf->hdr.t_claim[p] = ss_add(Tcl[p][0], ss_mul(z_open[LOG_OUTER - 1], ss_add(Tcl[p][0], Tcl[p][1])));
#else
        gf256_t t0 = { Tcl[p][0], Tch[p][0] }, t1 = { Tcl[p][1], Tch[p][1] };
        pf->hdr.t_claim[p] = gf256_add(t0, gf256_mul(z_open[LOG_OUTER - 1], gf256_add(t0, t1)));
#endif
    }
    qrom_fs_absorb(&fs, pf->hdr.t_claim, sizeof(pf->hdr.t_claim));

    /* 7. Stage 5: Coupled Fold-by-8 FRI (`19` rounds, `4` FRI trees at `i = 0, 3, 6, 9` -> `F13`) + PoW + Dedup Multi-Proofs! */
    ss_fe_t lam = ss_fs_squeeze(&fs, 400), lam2 = ss_sq(lam);
    ss_fe_t *eq_col = (ss_fe_t *)ss_alloc64((size_t)N_K * sizeof(ss_fe_t));
    gf128_t *eq_cl  = (gf128_t *)ss_alloc64((size_t)N_K * sizeof(gf128_t));
    gf128_t *eq_ch  = (gf128_t *)ss_alloc64((size_t)N_K * sizeof(gf128_t));
    ss_build_eq_lsb_par(pool, z_open + LOG_INTERLEAVE, LOG_K, ss_one(), eq_col);
    for (uint32_t j = 0; j < N_K; j++) {
#ifdef SS_STD128
        eq_cl[j] = eq_col[j];
#else
        eq_cl[j] = eq_col[j].lo; eq_ch[j] = eq_col[j].hi;
#endif
    }
    free(eq_col);

    ss_fe_t z_fri[LOG_K];
    {
        ss_fri_init_ctx_t fi = { { m->T_row_l[0], m->T_row_l[1], m->T_row_l[2] },
                                 { m->T_row_h[0], m->T_row_h[1], m->T_row_h[2] },
                                 eq_cl, eq_ch, lam, lam2, m->Tfl_a, m->Tfh_a, m->Efl_a, m->Efh_a };
        pool_run(pool, ss_fri_init_worker, &fi);
        ss_fe_t s0 = ss_zero(), s1 = ss_zero(), s2 = ss_zero();
        for (int t = 0; t < nt; t++) { s0 = ss_add(s0, fi.p_s0[t]); s1 = ss_add(s1, fi.p_s1[t]); s2 = ss_add(s2, fi.p_s2[t]); }
        pf->hdr.fsc_s0[0] = s0; pf->hdr.fsc_s2[0] = s2;
        ss_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_fri[0] = ss_fs_squeeze(&fs, 500);
    }
    free(eq_cl); free(eq_ch);

    /* Evaluate F0[0..N_RS-1] via exact RS21/RS22 Additive NTT of Tfl_a/Tfh_a[0..N_K-1] (`< 1 ms` on 16 cores!) */
    for (uint32_t qp = 0; qp < n_parts; qp++) {
        uint32_t x_base = qp << LOG_K;
        gf128_t *dl = m->F_lo[0] + x_base, *dh = m->F_hi[0] ? (m->F_hi[0] + x_base) : NULL;
        for (int lv = LOG_K - 1; lv >= 15; lv--) {
            ss_f0_ntt_ctx_t fc = { (lv == LOG_K - 1) ? m->Tfl_a : NULL, (lv == LOG_K - 1) ? m->Tfh_a : NULL, dl, dh, x_base, lv };
            pool_run(pool, ss_f0_ntt_top_worker, &fc);
        }
        ss_f0_ntt_ctx_t fc_b = { NULL, NULL, dl, dh, x_base, 0 };
        pool_run(pool, ss_f0_ntt_bot_worker, &fc_b);
    }

    /* Fold F0 -> F1 and commit FRI tree 0 (groups of 8!) */
    int fri_r = 0;
    {
        ss_fri_fold_ctx_t ff = { m->F_lo[0], m->F_hi[0], m->F_lo[1], m->F_hi[1], 0, N_RS >> 1, z_fri[0] };
        pool_run(pool, ss_fri_fold_worker, &ff);
        ss_fri_tree_ctx_t ft = { m->F_lo[1], m->F_hi[1], m->fri_trees[0], SS_FRI_N_LEAVES[0] };
        pool_run(pool, ss_fri_tree_worker, &ft);
        for (uint32_t lvl = (uint32_t)(nt >> 1); lvl >= 1u; lvl >>= 1)
            for (uint32_t i = 0; i < lvl; i++)
                qrom_parent_dig(m->fri_trees[0][2u*(lvl+i)], m->fri_trees[0][2u*(lvl+i)+1u], m->fri_trees[0][lvl+i]);
        memcpy(pf->hdr.fri_roots[0], m->fri_trees[0][1], QROM_DIGEST_BYTES);
        qrom_fs_absorb(&fs, pf->hdr.fri_roots[0], QROM_DIGEST_BYTES);
        fri_r = 1;
    }

    gf128_t *Fcl = m->Tfl_a, *Fch = m->Tfh_a, *Fnl = m->Tfl_b, *Fnh = m->Tfh_b;
    gf128_t *Gcl = m->Efl_a, *Gch = m->Efh_a, *Gnl = m->Efl_b, *Gnh = m->Efh_b;
    uint32_t cur_k = N_K;
    for (int i = 1; i < LOG_K; i++) {
        cur_k >>= 1;
        ss_sc_ctx_t sc = { .n_polys = 1, .t_is_base = 0, .n_out = cur_k, .ch = z_fri[i - 1] };
        sc.T_lo_in[0] = Fcl; sc.T_hi_in[0] = Fch; sc.E_lo_in[0] = Gcl; sc.E_hi_in[0] = Gch;
        sc.T_lo_out[0] = Fnl; sc.T_hi_out[0] = Fnh; sc.E_lo_out[0] = Gnl; sc.E_hi_out[0] = Gnh;
        ss_fe_t s0 = ss_zero(), s1 = ss_zero(), s2 = ss_zero();
        if (cur_k >= (uint32_t)(nt * 8)) {
            pool_run(pool, ss_sc_worker, &sc);
            for (int t = 0; t < nt; t++) { s0 = ss_add(s0, sc.p_s0[t]); s1 = ss_add(s1, sc.p_s1[t]); s2 = ss_add(s2, sc.p_s2[t]); }
        } else {
            ss_sc_worker(0, 1, &sc, NULL); s0 = sc.p_s0[0]; s1 = sc.p_s1[0]; s2 = sc.p_s2[0];
        }
        pf->hdr.fsc_s0[i] = s0; pf->hdr.fsc_s2[i] = s2;
        ss_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_fri[i] = ss_fs_squeeze(&fs, 500u + (uint32_t)i);
        gf128_t *t;
        t = Fcl; Fcl = Fnl; Fnl = t; t = Gcl; Gcl = Gnl; Gnl = t;
#ifndef SS_STD128
        t = Fch; Fch = Fnh; Fnh = t; t = Gch; Gch = Gnh; Gnh = t;
#endif
        if (i < SS_F_FINAL_ROUND) {
            uint32_t nxt_n = N_RS >> (i + 1);
            ss_fri_fold_ctx_t ff = { m->F_lo[i], m->F_hi[i], m->F_lo[i + 1], m->F_hi[i + 1], i, nxt_n, z_fri[i] };
            if (nxt_n >= (uint32_t)(nt * 8)) pool_run(pool, ss_fri_fold_worker, &ff);
            else                             ss_fri_fold_worker(0, 1, &ff, NULL);
            if ((i % SS_FRI_LOG_ARITY == 0) && fri_r < SS_FRI_ROUNDS) {
                uint32_t nl = SS_FRI_N_LEAVES[fri_r];
                ss_fri_tree_ctx_t ft = { m->F_lo[i + 1], m->F_hi[i + 1], m->fri_trees[fri_r], nl };
                if (nl >= (uint32_t)(nt * 2)) {
                    pool_run(pool, ss_fri_tree_worker, &ft);
                    for (uint32_t lvl = (uint32_t)(nt >> 1); lvl >= 1u; lvl >>= 1)
                        for (uint32_t k = 0; k < lvl; k++)
                            qrom_parent_dig(m->fri_trees[fri_r][2u*(lvl+k)], m->fri_trees[fri_r][2u*(lvl+k)+1u], m->fri_trees[fri_r][lvl+k]);
                } else {
                    ss_fri_tree_worker(0, 1, &ft, NULL);
                }
                memcpy(pf->hdr.fri_roots[fri_r], m->fri_trees[fri_r][1], QROM_DIGEST_BYTES);
                qrom_fs_absorb(&fs, pf->hdr.fri_roots[fri_r], QROM_DIGEST_BYTES);
                fri_r++;
            }
        }
    }
    for (uint32_t k = 0; k < SS_N_F_FINAL; k++) {
#ifdef SS_STD128
        pf->hdr.F_final[k] = m->F_lo[SS_F_FINAL_ROUND][k];
#else
        pf->hdr.F_final[k] = (gf256_t){ m->F_lo[SS_F_FINAL_ROUND][k], m->F_hi[SS_F_FINAL_ROUND][k] };
#endif
    }
    qrom_fs_absorb(&fs, pf->hdr.F_final, sizeof(pf->hdr.F_final));

    /* 8. Parallel PoW Grind */
    if (pow_bits > 0) {
        uint8_t pow_rate[32]; memcpy(pow_rate, fs.st, 32);
        qg_pow_ctx_t pc; memcpy(pc.fs_rate, pow_rate, 32); pc.pow_bits = pow_bits;
        atomic_store(&pc.found, 0); pc.winner_nonce = 0;
        pool_run(pool, qg_pow_grind_worker, &pc);
        pf->hdr.pow_nonce = pc.winner_nonce;
        qrom_fs_absorb(&fs, &pf->hdr.pow_nonce, sizeof(uint64_t));
    }

    /* 9. Squeeze `n_queries` & Build Canonical Deduplicated Merkle Multi-Proofs + Unique Leaves! */
    uint32_t q_idx[MAX_QUERIES], f_idx[SS_FRI_ROUNDS][MAX_QUERIES];
    for (int q = 0; q < n_queries; q++) {
        uint32_t idx = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        q_idx[q] = idx;
        uint32_t cur_i = idx;
        for (int r = 0; r < SS_FRI_ROUNDS; r++) { cur_i >>= SS_FRI_LOG_ARITY; f_idx[r][q] = cur_i; }
    }
    ss_mproof_build(m->tree0, LOG_RS - 1, q_idx, n_queries, &pf->mp0);

    /* Direct 16-core block-sharded L2-tiled sparse GFNI query evaluator (`~5-8 ms` vs `~40-60 ms`!) */
    for (int c = 0; c < SS_N_CHUNKS; c++) {
        ss_qext_direct_ctx_t qx = {
            m->polys_lo[c], m->polys_hi[c], m->work_lo, m->work_hi,
            pf->mp0.n_unique, pf->mp0.u_indices, c, pf->leaf0_polys
        };
        pool_run(pool, ss_qext_block_worker, &qx);
        pool_run(pool, ss_qext_reduce_worker, &qx);
    }

    for (int r = 0; r < SS_FRI_ROUNDS; r++) {
        ss_mproof_build(m->fri_trees[r], SS_FRI_DEPTH[r], f_idx[r], n_queries, &pf->fri_mp[r]);
        int f_lvl = 1 + r * SS_FRI_LOG_ARITY;
        for (uint32_t u = 0; u < pf->fri_mp[r].n_unique; u++) {
            uint32_t grp = pf->fri_mp[r].u_indices[u];
            for (uint32_t k = 0; k < SS_FRI_ARITY; k++) {
#ifdef SS_STD128
                pf->fri_leaves[r][u][k] = m->F_lo[f_lvl][SS_FRI_ARITY * grp + k];
#else
                pf->fri_leaves[r][u][k] = (gf256_t){ m->F_lo[f_lvl][SS_FRI_ARITY * grp + k], m->F_hi[f_lvl][SS_FRI_ARITY * grp + k] };
#endif
            }
        }
    }
}

/* ==================== FAST 1-CORE THREAD-SAFE STANDALONE VERIFIER ==================== */
static inline ss_fe_t ss_combine_leaf0_pt(
    const gf128_t leaf0_poly[SS_N_CHUNKS][2][8], int pt_par,
    ss_fe_t lam, ss_fe_t lam2, const ss_fe_t eq_row[8]
) {
    static const int r_from_slot[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };
    ss_fe_t lams[3] = { ss_one(), lam, lam2 }, acc = ss_zero();
    for (int c = 0; c < SS_N_CHUNKS; c++)
        for (int s = 0; s < 8; s++)
            acc = ss_add(acc, ss_mul_base(ss_mul(lams[c], eq_row[r_from_slot[s]]), leaf0_poly[c][pt_par][s]));
    return acc;
}

/* ==================== STREAMING ZERO-ALLOCATION FACTORED STAGE 3B VERIFIER ==================== */
/* Factors `w_con[j] = eq_w_hi[j >> 10] * eq_w_lo[j & 1023]` (`100%` L1D-resident, `0.01 ms`, ZERO 32-64MB w_con!)
 * Uses branchless scalar unreduced `PCLMULQDQ` accumulators + batched `on_bind_n` / `on_copy_n` (ZERO staging)! */
static inline __attribute__((always_inline)) void ss_gf128_madd_1x(
    __m128i a, __m128i b, __m128i bx, __m128i *al, __m128i *ah
) {
    __m128i p0  = _mm_clmulepi64_si128(a, b, 0x00);
    __m128i p2  = _mm_clmulepi64_si128(a, b, 0x11);
    __m128i ax  = _mm_xor_si128(a, _mm_bsrli_si128(a, 8));
    __m128i mid = _mm_xor_si128(_mm_clmulepi64_si128(ax, bx, 0x00), _mm_xor_si128(p0, p2));
    *al = _mm_xor_si128(*al, _mm_xor_si128(p0, _mm_bslli_si128(mid, 8)));
    *ah = _mm_xor_si128(*ah, _mm_xor_si128(p2, _mm_bsrli_si128(mid, 8)));
}

static inline __attribute__((always_inline)) void ss_gf128_madd_u64_1x(
    __m128i a, __m128i b64, __m128i *al, __m128i *ah
) {
    __m128i p0 = _mm_clmulepi64_si128(a, b64, 0x00);
    __m128i p1 = _mm_clmulepi64_si128(a, b64, 0x01);
    *al = _mm_xor_si128(*al, _mm_xor_si128(p0, _mm_bslli_si128(p1, 8)));
    *ah = _mm_xor_si128(*ah, _mm_bsrli_si128(p1, 8));
}

static inline gf128_t ss_gf128_reduce_1x(__m128i lo, __m128i hi) {
    const __m128i poly = _mm_set_epi64x(0, 0x87);
    __m128i t0  = _mm_clmulepi64_si128(hi, poly, 0x00);
    __m128i t1  = _mm_clmulepi64_si128(hi, poly, 0x01);
    __m128i z   = _mm_bsrli_si128(t1, 8);
    __m128i t2  = _mm_xor_si128(_mm_xor_si128(z, _mm_slli_epi64(z, 1)),
                                _mm_xor_si128(_mm_slli_epi64(z, 2), _mm_slli_epi64(z, 7)));
    __m128i res = _mm_xor_si128(_mm_xor_si128(lo, t0), _mm_xor_si128(t2, _mm_bslli_si128(t1, 8)));
    gf128_t out; _mm_storeu_si128((__m128i *)out.w, res);
    return out;
}

typedef struct {
    ss_fe_t         eq_w_lo[1024];
    ss_fe_t         eq_w_hi[2048];
    const ss_fe_t  *eq_zw;
    uint32_t        cur_blk;
    /* Pass 1 (`y_pub`): branchless scalar unreduced PCLMUL accumulator per 1,024-constraint block */
    ss_fe_t         y_pub;
    __m128i         rhs_ll, rhs_lh, rhs_hl, rhs_hh;
    /* Pass 2 (`c_sub[16]`): branchless scalar unreduced PCLMUL accumulators per 1,024-constraint block */
    ss_fe_t         c_sub[16];
#ifdef SS_STD128
    __m128i         acc_l[16], acc_h[16];
#else
    __m128i         p0_l[16], p0_h[16], p1_l[16], p1_h[16], pm_l[16], pm_h[16];
#endif
} ss_ver3b_stream_t;

static inline void ss_v3b_flush_rhs_blk(ss_ver3b_stream_t *st, uint32_t blk) {
    ss_fe_t blk_sum;
#ifdef SS_STD128
    blk_sum = ss_gf128_reduce_1x(st->rhs_ll, st->rhs_lh);
    st->rhs_ll = _mm_setzero_si128(); st->rhs_lh = _mm_setzero_si128();
#else
    blk_sum = (gf256_t){ ss_gf128_reduce_1x(st->rhs_ll, st->rhs_lh),
                         ss_gf128_reduce_1x(st->rhs_hl, st->rhs_hh) };
    st->rhs_ll = st->rhs_lh = st->rhs_hl = st->rhs_hh = _mm_setzero_si128();
#endif
    st->y_pub = ss_add(st->y_pub, ss_mul(st->eq_w_hi[blk], blk_sum));
}

static void ss_v3b_on_rhs(void *vctx, uint32_t con_idx, uint64_t rhs) {
    ss_ver3b_stream_t *st = (ss_ver3b_stream_t *)vctx;
    uint32_t blk = con_idx >> 10, loc = con_idx & 1023u;
    if (__builtin_expect(blk != st->cur_blk, 0)) {
        ss_v3b_flush_rhs_blk(st, st->cur_blk);
        st->cur_blk = blk;
    }
    __m128i vr = _mm_cvtsi64_si128((long long)rhs);
#ifdef SS_STD128
    ss_gf128_madd_u64_1x(_mm_loadu_si128((const __m128i *)st->eq_w_lo[loc].w), vr, &st->rhs_ll, &st->rhs_lh);
#else
    ss_gf128_madd_u64_1x(_mm_loadu_si128((const __m128i *)st->eq_w_lo[loc].lo.w), vr, &st->rhs_ll, &st->rhs_lh);
    ss_gf128_madd_u64_1x(_mm_loadu_si128((const __m128i *)st->eq_w_lo[loc].hi.w), vr, &st->rhs_hl, &st->rhs_hh);
#endif
}

static inline void ss_v3b_flush_terms_blk(ss_ver3b_stream_t *st, uint32_t blk) {
    ss_fe_t wh = st->eq_w_hi[blk];
    for (int s = 0; s < 16; s++) {
#ifdef SS_STD128
        gf128_t v = ss_gf128_reduce_1x(st->acc_l[s], st->acc_h[s]);
        st->c_sub[s] = gf128_add(st->c_sub[s], gf128_mul(wh, v));
        st->acc_l[s] = _mm_setzero_si128(); st->acc_h[s] = _mm_setzero_si128();
#else
        gf128_t r0 = ss_gf128_reduce_1x(st->p0_l[s], st->p0_h[s]);
        gf128_t r1 = ss_gf128_reduce_1x(st->p1_l[s], st->p1_h[s]);
        gf128_t rm = ss_gf128_reduce_1x(st->pm_l[s], st->pm_h[s]);
        gf256_t v  = { gf128_add(r0, gf128_mul(g_gf256_tau, r1)), gf128_add(rm, r0) };
        st->c_sub[s] = gf256_add(st->c_sub[s], gf256_mul(wh, v));
        st->p0_l[s] = st->p0_h[s] = st->p1_l[s] = st->p1_h[s] = st->pm_l[s] = st->pm_h[s] = _mm_setzero_si128();
#endif
    }
}

static inline __attribute__((always_inline)) void ss_v3b_acc_one(
    ss_ver3b_stream_t *st, uint32_t loc, int s,
#ifdef SS_STD128
    __m128i eb, __m128i ebx
#else
    __m128i ebl, __m128i eblx, __m128i ebh, __m128i ebhx, __m128i ebs, __m128i ebsx
#endif
) {
#ifdef SS_STD128
    __m128i wl = _mm_loadu_si128((const __m128i *)st->eq_w_lo[loc].w);
    ss_gf128_madd_1x(wl, eb, ebx, &st->acc_l[s], &st->acc_h[s]);
#else
    __m128i wll = _mm_loadu_si128((const __m128i *)st->eq_w_lo[loc].lo.w);
    __m128i wlh = _mm_loadu_si128((const __m128i *)st->eq_w_lo[loc].hi.w);
    __m128i wls = _mm_xor_si128(wll, wlh);
    ss_gf128_madd_1x(wll, ebl, eblx, &st->p0_l[s], &st->p0_h[s]);
    ss_gf128_madd_1x(wlh, ebh, ebhx, &st->p1_l[s], &st->p1_h[s]);
    ss_gf128_madd_1x(wls, ebs, ebsx, &st->pm_l[s], &st->pm_h[s]);
#endif
}

static inline __attribute__((always_inline)) void ss_gf128_madd_2x(
    __m256i a, __m256i b, __m256i bx, __m128i *al, __m128i *ah
) {
    __m256i p0  = _mm256_clmulepi64_epi128(a, b, 0x00);
    __m256i p2  = _mm256_clmulepi64_epi128(a, b, 0x11);
    __m256i ax  = _mm256_xor_si256(a, _mm256_bsrli_epi128(a, 8));
    __m256i mid = _mm256_xor_si256(_mm256_clmulepi64_epi128(ax, bx, 0x00), _mm256_xor_si256(p0, p2));
    __m256i lo  = _mm256_xor_si256(p0, _mm256_bslli_epi128(mid, 8));
    __m256i hi  = _mm256_xor_si256(p2, _mm256_bsrli_epi128(mid, 8));
    _mm256_storeu_si256((__m256i *)al, _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)al), lo));
    _mm256_storeu_si256((__m256i *)ah, _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)ah), hi));
}

static inline __attribute__((always_inline)) void ss_v3b_acc_two(
    ss_ver3b_stream_t *st, uint32_t loc, int s,
#ifdef SS_STD128
    __m256i eb2, __m256i ebx2
#else
    __m256i ebl2, __m256i eblx2, __m256i ebh2, __m256i ebhx2, __m256i ebs2, __m256i ebsx2
#endif
) {
#ifdef SS_STD128
    __m256i wl2 = _mm256_loadu_si256((const __m256i *)&st->eq_w_lo[loc]);
    ss_gf128_madd_2x(wl2, eb2, ebx2, &st->acc_l[s], &st->acc_h[s]);
#else
    __m256i wll2 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)st->eq_w_lo[loc + 1].lo.w),
                                    _mm_loadu_si128((const __m128i *)st->eq_w_lo[loc + 0].lo.w));
    __m256i wlh2 = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)st->eq_w_lo[loc + 1].hi.w),
                                    _mm_loadu_si128((const __m128i *)st->eq_w_lo[loc + 0].hi.w));
    __m256i wls2 = _mm256_xor_si256(wll2, wlh2);
    ss_gf128_madd_2x(wll2, ebl2, eblx2, &st->p0_l[s], &st->p0_h[s]);
    ss_gf128_madd_2x(wlh2, ebh2, ebhx2, &st->p1_l[s], &st->p1_h[s]);
    ss_gf128_madd_2x(wls2, ebs2, ebsx2, &st->pm_l[s], &st->pm_h[s]);
#endif
}

static void ss_v3b_on_bind_n(void *vctx, uint32_t con0, uint32_t h, uint8_t s0, int n_sub) {
    ss_ver3b_stream_t *st = (ss_ver3b_stream_t *)vctx;
#ifdef SS_STD128
    __m128i eb  = _mm_loadu_si128((const __m128i *)st->eq_zw[h].w);
    __m128i ebx = _mm_xor_si128(eb, _mm_bsrli_si128(eb, 8));
#else
    __m128i ebl  = _mm_loadu_si128((const __m128i *)st->eq_zw[h].lo.w);
    __m128i ebh  = _mm_loadu_si128((const __m128i *)st->eq_zw[h].hi.w);
    __m128i ebs  = _mm_xor_si128(ebl, ebh);
    __m128i eblx = _mm_xor_si128(ebl, _mm_bsrli_si128(ebl, 8));
    __m128i ebhx = _mm_xor_si128(ebh, _mm_bsrli_si128(ebh, 8));
    __m128i ebsx = _mm_xor_si128(eblx, ebhx);
#endif
    int k = 0;
    if (n_sub >= 2) {
#ifdef SS_STD128
        __m256i eb2 = _mm256_broadcastsi128_si256(eb), ebx2 = _mm256_broadcastsi128_si256(ebx);
#else
        __m256i ebl2 = _mm256_broadcastsi128_si256(ebl), eblx2 = _mm256_broadcastsi128_si256(eblx);
        __m256i ebh2 = _mm256_broadcastsi128_si256(ebh), ebhx2 = _mm256_broadcastsi128_si256(ebhx);
        __m256i ebs2 = _mm256_broadcastsi128_si256(ebs), ebsx2 = _mm256_broadcastsi128_si256(ebsx);
#endif
        while (k + 2 <= n_sub) {
            uint32_t ci = con0 + (uint32_t)k;
            uint32_t blk = ci >> 10, loc = ci & 1023u;
            if (__builtin_expect(loc == 1023u, 0)) break;
            if (__builtin_expect(blk != st->cur_blk, 0)) { ss_v3b_flush_terms_blk(st, st->cur_blk); st->cur_blk = blk; }
#ifdef SS_STD128
            ss_v3b_acc_two(st, loc, (int)s0 + k, eb2, ebx2);
#else
            ss_v3b_acc_two(st, loc, (int)s0 + k, ebl2, eblx2, ebh2, ebhx2, ebs2, ebsx2);
#endif
            k += 2;
        }
    }
    for (; k < n_sub; k++) {
        uint32_t ci = con0 + (uint32_t)k;
        uint32_t blk = ci >> 10, loc = ci & 1023u;
        if (__builtin_expect(blk != st->cur_blk, 0)) {
            ss_v3b_flush_terms_blk(st, st->cur_blk);
            st->cur_blk = blk;
        }
#ifdef SS_STD128
        ss_v3b_acc_one(st, loc, (int)s0 + k, eb, ebx);
#else
        ss_v3b_acc_one(st, loc, (int)s0 + k, ebl, eblx, ebh, ebhx, ebs, ebsx);
#endif
    }
}

static void ss_v3b_on_copy_n(void *vctx, uint32_t con0, uint32_t h1, uint8_t s1, uint32_t h2, uint8_t s2, int n_sub) {
    ss_ver3b_stream_t *st = (ss_ver3b_stream_t *)vctx;
#ifdef SS_STD128
    __m128i e1  = _mm_loadu_si128((const __m128i *)st->eq_zw[h1].w);
    __m128i e1x = _mm_xor_si128(e1, _mm_bsrli_si128(e1, 8));
    __m128i e2  = _mm_loadu_si128((const __m128i *)st->eq_zw[h2].w);
    __m128i e2x = _mm_xor_si128(e2, _mm_bsrli_si128(e2, 8));
#else
    __m128i e1l  = _mm_loadu_si128((const __m128i *)st->eq_zw[h1].lo.w);
    __m128i e1h  = _mm_loadu_si128((const __m128i *)st->eq_zw[h1].hi.w);
    __m128i e1s  = _mm_xor_si128(e1l, e1h);
    __m128i e1lx = _mm_xor_si128(e1l, _mm_bsrli_si128(e1l, 8));
    __m128i e1hx = _mm_xor_si128(e1h, _mm_bsrli_si128(e1h, 8));
    __m128i e1sx = _mm_xor_si128(e1lx, e1hx);
    __m128i e2l  = _mm_loadu_si128((const __m128i *)st->eq_zw[h2].lo.w);
    __m128i e2h  = _mm_loadu_si128((const __m128i *)st->eq_zw[h2].hi.w);
    __m128i e2s  = _mm_xor_si128(e2l, e2h);
    __m128i e2lx = _mm_xor_si128(e2l, _mm_bsrli_si128(e2l, 8));
    __m128i e2hx = _mm_xor_si128(e2h, _mm_bsrli_si128(e2h, 8));
    __m128i e2sx = _mm_xor_si128(e2lx, e2hx);
#endif
    int k = 0;
    if (n_sub >= 2) {
#ifdef SS_STD128
        __m256i e1_2 = _mm256_broadcastsi128_si256(e1), e1x_2 = _mm256_broadcastsi128_si256(e1x);
        __m256i e2_2 = _mm256_broadcastsi128_si256(e2), e2x_2 = _mm256_broadcastsi128_si256(e2x);
#else
        __m256i e1l2 = _mm256_broadcastsi128_si256(e1l), e1lx2 = _mm256_broadcastsi128_si256(e1lx);
        __m256i e1h2 = _mm256_broadcastsi128_si256(e1h), e1hx2 = _mm256_broadcastsi128_si256(e1hx);
        __m256i e1s2 = _mm256_broadcastsi128_si256(e1s), e1sx2 = _mm256_broadcastsi128_si256(e1sx);
        __m256i e2l2 = _mm256_broadcastsi128_si256(e2l), e2lx2 = _mm256_broadcastsi128_si256(e2lx);
        __m256i e2h2 = _mm256_broadcastsi128_si256(e2h), e2hx2 = _mm256_broadcastsi128_si256(e2hx);
        __m256i e2s2 = _mm256_broadcastsi128_si256(e2s), e2sx2 = _mm256_broadcastsi128_si256(e2sx);
#endif
        while (k + 2 <= n_sub) {
            uint32_t ci = con0 + (uint32_t)k;
            uint32_t blk = ci >> 10, loc = ci & 1023u;
            if (__builtin_expect(loc == 1023u, 0)) break;
            if (__builtin_expect(blk != st->cur_blk, 0)) { ss_v3b_flush_terms_blk(st, st->cur_blk); st->cur_blk = blk; }
#ifdef SS_STD128
            ss_v3b_acc_two(st, loc, (int)s1 + k, e1_2, e1x_2);
            ss_v3b_acc_two(st, loc, (int)s2 + k, e2_2, e2x_2);
#else
            ss_v3b_acc_two(st, loc, (int)s1 + k, e1l2, e1lx2, e1h2, e1hx2, e1s2, e1sx2);
            ss_v3b_acc_two(st, loc, (int)s2 + k, e2l2, e2lx2, e2h2, e2hx2, e2s2, e2sx2);
#endif
            k += 2;
        }
    }
    for (; k < n_sub; k++) {
        uint32_t ci = con0 + (uint32_t)k;
        uint32_t blk = ci >> 10, loc = ci & 1023u;
        if (__builtin_expect(blk != st->cur_blk, 0)) {
            ss_v3b_flush_terms_blk(st, st->cur_blk);
            st->cur_blk = blk;
        }
#ifdef SS_STD128
        ss_v3b_acc_one(st, loc, (int)s1 + k, e1, e1x);
        ss_v3b_acc_one(st, loc, (int)s2 + k, e2, e2x);
#else
        ss_v3b_acc_one(st, loc, (int)s1 + k, e1l, e1lx, e1h, e1hx, e1s, e1sx);
        ss_v3b_acc_one(st, loc, (int)s2 + k, e2l, e2lx, e2h, e2hx, e2s, e2sx);
#endif
    }
}

static void ss_v3b_on_terms(void *vctx, uint32_t con_idx, int n_t, const ss_term_t *ts) {
    ss_ver3b_stream_t *st = (ss_ver3b_stream_t *)vctx;
    uint32_t blk = con_idx >> 10, loc = con_idx & 1023u;
    if (__builtin_expect(blk != st->cur_blk, 0)) {
        ss_v3b_flush_terms_blk(st, st->cur_blk);
        st->cur_blk = blk;
    }
    for (int i = 0; i < n_t; i++) {
        uint32_t h = ts[i].h;
        int s = ts[i].stream;
#ifdef SS_STD128
        __m128i eb  = _mm_loadu_si128((const __m128i *)st->eq_zw[h].w);
        __m128i ebx = _mm_xor_si128(eb, _mm_bsrli_si128(eb, 8));
        ss_v3b_acc_one(st, loc, s, eb, ebx);
#else
        __m128i ebl  = _mm_loadu_si128((const __m128i *)st->eq_zw[h].lo.w);
        __m128i ebh  = _mm_loadu_si128((const __m128i *)st->eq_zw[h].hi.w);
        __m128i ebs  = _mm_xor_si128(ebl, ebh);
        __m128i eblx = _mm_xor_si128(ebl, _mm_bsrli_si128(ebl, 8));
        __m128i ebhx = _mm_xor_si128(ebh, _mm_bsrli_si128(ebh, 8));
        __m128i ebsx = _mm_xor_si128(eblx, ebhx);
        ss_v3b_acc_one(st, loc, s, ebl, eblx, ebh, ebhx, ebs, ebsx);
#endif
    }
}

static int ss_stark_verify_core(
    const ss_lin_sys_t *sys /* non-NULL for direct sys */,
    const ss_consensus_pub_t *cp /* non-NULL for zero-calloc streaming verifier! */,
    const uint8_t (*digits_cached)[QG_MAX_L],
    const uint8_t expected_pub_digest[32],
    const ss_proof_t *pf, int *err_code
) {
    const ss_hdr_t *hdr = &pf->hdr;
    if (memcmp(hdr->fs_pub_digest, expected_pub_digest, 32) != 0) { *err_code = 1; return 0; }
    if (hdr->n_queries <= 0 || hdr->n_queries > MAX_QUERIES)      { *err_code = 2; return 0; }
    if (hdr->pow_bits < 0 || hdr->pow_bits > 32)                  { *err_code = 2; return 0; }

    qrom_fs_t fs; qrom_fs_init(&fs, SS_FS_DOM);
    qrom_fs_absorb(&fs, hdr->fs_pub_digest, 32);
    qrom_fs_absorb(&fs, hdr->commit_root, QROM_DIGEST_BYTES);

    /* 1. S-Box Zerocheck (24 rounds) */
    ss_fe_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = ss_fs_squeeze(&fs, 10u + (uint32_t)k);
    ss_fe_t gamma = ss_fs_squeeze(&fs, 50), gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = ss_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam_A[r] = gp; gp = ss_mul(gp, gamma); gam_B[r] = gp; gp = ss_mul(gp, gamma); }

    ss_fe_t zc_claim = ss_zero();
    for (int k = 0; k < LOG_ZC; k++) {
        ss_fe_t q0 = hdr->zc_q0[k], q2 = hdr->zc_q2[k], q3 = hdr->zc_q3[k];
        ss_fe_t q1 = ss_mul(ss_add(zc_claim, ss_mul(ss_add(ss_one(), r_zc[k]), q0)), ss_inv(r_zc[k]));
        if (k == 0 && (!ss_eq(q0, ss_zero()) || !ss_eq(q1, ss_zero()))) { *err_code = 3; return 0; }
        ss_fe_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[k] = ss_fs_squeeze(&fs, 100u + (uint32_t)k);
        zc_claim = (k == 0) ? ss_lagrange3(q0, q1, q2, q3, z_zc[k], g_w2, g_w3, g_inv6)
                            : ss_lagrange3(q0, q1, q2, q3, z_zc[k], g_w2_ext, g_w3_ext, g_inv6_ext);
    }
    ss_fe_t rhs_sb = ss_zero();
    for (int r = 0; r < N_ROUNDS; r++) {
        ss_fe_t x = hdr->X_claim[r], y = hdr->Y_claim[r];
        rhs_sb = ss_add(rhs_sb, ss_add(ss_mul(gam_A[r], ss_add(ss_mul(ss_sq(x), y), x)),
                                       ss_mul(gam_B[r], ss_add(ss_mul(x, ss_sq(y)), y))));
    }
    if (!ss_eq(zc_claim, rhs_sb)) { *err_code = 4; return 0; }
    qrom_fs_absorb(&fs, hdr->X_claim, sizeof(hdr->X_claim));
    qrom_fs_absorb(&fs, hdr->Y_claim, sizeof(hdr->Y_claim));

    /* 2. 2,048-Slot Zero-Overflow Stake Adder Zerocheck (17 rounds) */
    ss_fe_t r_add[SS_ADDER_VARS], z_add[SS_ADDER_VARS], add_claim = ss_zero();
    for (int k = 0; k < SS_ADDER_VARS; k++) r_add[k] = ss_fs_squeeze(&fs, 120u + (uint32_t)k);
    ss_fe_t gam_add = ss_fs_squeeze(&fs, 140), gam_add2 = ss_sq(gam_add);
    for (int k = 0; k < SS_ADDER_VARS; k++) {
        ss_fe_t q0 = hdr->add_q0[k], q2 = hdr->add_q2[k], q3 = hdr->add_q3[k];
        ss_fe_t q1 = ss_mul(ss_add(add_claim, ss_mul(ss_add(ss_one(), r_add[k]), q0)), ss_inv(r_add[k]));
        if (k == 0 && (!ss_eq(q0, ss_zero()) || !ss_eq(q1, ss_zero()))) { *err_code = 5; return 0; }
        ss_fe_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_add[k] = ss_fs_squeeze(&fs, 145u + (uint32_t)k);
        add_claim = ss_lagrange3(q0, q1, q2, q3, z_add[k], g_w2_ext, g_w3_ext, g_inv6_ext);
    }
    ss_fe_t i0_ev = ss_one();
    for (int b = 0; b < 6; b++) i0_ev = ss_mul(i0_ev, ss_add(ss_one(), z_add[b]));
    {
        ss_fe_t sc = hdr->add_claims[0], ac = hdr->add_claims[1], cc = hdr->add_claims[2], nc = hdr->add_claims[3], pc = hdr->add_claims[4];
        ss_fe_t e1 = ss_add(ss_add(ac, pc), ss_add(sc, cc));
        ss_fe_t e2 = ss_add(nc, ss_add(ss_mul(pc, sc), ss_mul(cc, ss_add(pc, sc))));
        ss_fe_t exp_add = ss_add(e1, ss_add(ss_mul(gam_add, e2), ss_mul(gam_add2, ss_mul(i0_ev, cc))));
        if (!ss_eq(add_claim, exp_add)) { *err_code = 6; return 0; }
    }
    qrom_fs_absorb(&fs, hdr->add_claims, sizeof(hdr->add_claims));

    /* 3. Stage 3B 16-Sublane Factored Streaming Multilinear Wiring Verifier (ZERO 56MB/64MB allocs!) */
    ss_fe_t r_wire[SS_LOG_CONSTRAINTS];
    for (int k = 0; k < SS_LOG_CONSTRAINTS; k++) r_wire[k] = ss_fs_squeeze(&fs, 160u + (uint32_t)k);

    ss_ver3b_stream_t *st = (ss_ver3b_stream_t *)ss_alloc64(sizeof(ss_ver3b_stream_t));
    memset(st, 0, sizeof(*st));
    ss_build_eq_lsb(r_wire,      10, st->eq_w_lo);
    ss_build_eq_lsb(r_wire + 10, 11, st->eq_w_hi);

    /* Pass 1: compute `y_pub` via factored 1,024-block unreduced accumulation */
    if (sys) {
        for (uint32_t j = 0; j < sys->n_con; j++)
            if (sys->rhs_u64[j]) ss_v3b_on_rhs(st, j, sys->rhs_u64[j]);
    } else {
        ss_con_sink_t sink = { 0, 0, st, ss_v3b_on_rhs, NULL, NULL, NULL };
        if (!ss_build_consensus_single_shot_ex(cp, NULL, NULL, digits_cached, NULL, &sink, NULL, NULL)) {
            free(st); *err_code = 29; return 0;
        }
    }
    ss_v3b_flush_rhs_blk(st, st->cur_blk);
    ss_fe_t y_pub = st->y_pub;

    ss_fe_t ww_claim = y_pub, z_w[LOG_HASHES];
    for (int r = 0; r < LOG_HASHES; r++) {
        ss_fe_t s0 = hdr->ww_s0[r], s2 = hdr->ww_s2[r], s1 = ss_add(ww_claim, s0);
        ss_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_w[r] = ss_fs_squeeze(&fs, 180u + (uint32_t)r);
        ww_claim = ss_add(s0, ss_add(ss_mul(z_w[r], ss_add(ww_claim, s2)), ss_mul(ss_sq(z_w[r]), s2)));
    }
    ss_fe_t *eq_zw = (ss_fe_t *)ss_alloc64((size_t)N_HASHES * sizeof(ss_fe_t));
    ss_build_eq_lsb(z_w, LOG_HASHES, eq_zw);

    /* Pass 2: accumulate `c_sub[0..15]` via factored 1,024-block branchless scalar PCLMUL accumulation */
    st->eq_zw = eq_zw;
    st->cur_blk = 0;
    if (sys) {
        for (uint32_t j = 0; j < sys->n_con; j++) {
            uint32_t t0 = sys->con_off[j], t1 = sys->con_off[j + 1];
            ss_v3b_on_terms(st, j, (int)(t1 - t0), sys->terms + t0);
        }
    } else {
        ss_con_sink_t sink = { 0, 0, st, NULL, ss_v3b_on_terms, ss_v3b_on_bind_n, ss_v3b_on_copy_n };
        if (!ss_build_consensus_single_shot_ex(cp, NULL, NULL, digits_cached, NULL, &sink, NULL, NULL)) {
            free(eq_zw); free(st); *err_code = 29; return 0;
        }
    }
    ss_v3b_flush_terms_blk(st, st->cur_blk);
    ss_fe_t c_sub[16]; memcpy(c_sub, st->c_sub, sizeof(c_sub));
    free(eq_zw); free(st);

    ss_fe_t ww_rhs = ss_zero();
    for (int l = 0; l < 8; l++) {
        ww_rhs = ss_add(ww_rhs, ss_mul(c_sub[l],     hdr->M_sub_claim[l]));
        ww_rhs = ss_add(ww_rhs, ss_mul(c_sub[8 + l], hdr->O_sub_claim[l]));
    }
    if (!ss_eq(ww_claim, ww_rhs)) { *err_code = 30; return 0; }
    qrom_fs_absorb(&fs, hdr->M_sub_claim, sizeof(hdr->M_sub_claim));
    qrom_fs_absorb(&fs, hdr->O_sub_claim, sizeof(hdr->O_sub_claim));

    /* 4. Stage 4 Ring-Switching + Fully Factored O(LOG_HH) Algebraic Frobenius Verifier (`~0.3-1.2 ms`!) */
    ss_fe_t eta = ss_fs_squeeze(&fs, 200), rho = ss_fs_squeeze(&fs, 201), xi = ss_fs_squeeze(&fs, 202);
    ss_fe_t a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix[64];
    ss_compute_wiring_coeffs(eta, a_st, d_st, eta_pow);
    ss_build_eq_lsb(z_zc, LOG_CELLS, eq_c);
    ss_compute_grostl_wmix(eq_c, W_mix);

    ss_fe_t y_batch_A = ss_mul_base(eta_pow[20], g_iota_0xa5);
    for (int r = 0; r < N_ROUNDS; r++) {
        ss_fe_t rcp = ss_zero();
        for (int col = 0; col < 8; col++)
            rcp = ss_add(rcp, ss_mul_base(eq_c[8 * col], iota8_gf128((uint8_t)((col << 4) ^ r))));
        ss_fe_t x_adj = ss_add(hdr->X_claim[r], rcp);
        if (r > 0) x_adj = ss_add(x_adj, ss_from_128(g_iota_0xa5));
        y_batch_A = ss_add(y_batch_A, ss_add(ss_mul(eta_pow[r], x_adj), ss_mul(eta_pow[10 + r], hdr->Y_claim[r])));
    }
    ss_fe_t rho_pow[16], xi_pow[5], y_batch_B = ss_zero(), y_batch_C = ss_zero();
    rho_pow[0] = ss_one(); for (int k = 1; k < 16; k++) rho_pow[k] = ss_mul(rho_pow[k - 1], rho);
    xi_pow[0]  = ss_one(); for (int k = 1; k < 5; k++)  xi_pow[k]  = ss_mul(xi_pow[k - 1], xi);
    for (int l = 0; l < 8; l++)
        y_batch_B = ss_add(y_batch_B, ss_add(ss_mul(rho_pow[l], hdr->M_sub_claim[l]), ss_mul(rho_pow[8 + l], hdr->O_sub_claim[l])));
    for (int k = 0; k < 5; k++) y_batch_C = ss_add(y_batch_C, ss_mul(xi_pow[k], hdr->add_claims[k]));

    ss_fe_t eq_lo_A[128], eq_lo_B[128], eq_lo_C[128], chk_A = ss_zero(), chk_B = ss_zero(), chk_C = ss_zero();
    ss_build_eq_lsb(z_zc + LOG_CELLS, 7, eq_lo_A);
    ss_build_eq_lsb(z_w,              7, eq_lo_B);
    ss_build_eq_lsb(z_add + 6,        7, eq_lo_C);
    for (int u = 0; u < 128; u++) {
        chk_A = ss_add(chk_A, ss_mul(hdr->s_partial_A[u], eq_lo_A[u]));
        chk_B = ss_add(chk_B, ss_mul(hdr->s_partial_B[u], eq_lo_B[u]));
        chk_C = ss_add(chk_C, ss_mul(hdr->s_partial_C[u], eq_lo_C[u]));
    }
    if (!ss_eq(chk_A, y_batch_A) || !ss_eq(chk_B, y_batch_B) || !ss_eq(chk_C, y_batch_C)) { *err_code = 31; return 0; }

    qrom_fs_absorb(&fs, hdr->s_partial_A, sizeof(hdr->s_partial_A));
    qrom_fs_absorb(&fs, hdr->s_partial_B, sizeof(hdr->s_partial_B));
    qrom_fs_absorb(&fs, hdr->s_partial_C, sizeof(hdr->s_partial_C));
    ss_fe_t alpha = ss_fs_squeeze(&fs, 210), mu = ss_fs_squeeze(&fs, 211), mu2 = ss_sq(mu);

    ss_fe_t c_frob[SS_FROB_ROUNDS], q_w[SS_FROB_ROUNDS], e_cur[SS_FROB_ROUNDS];
    c_frob[0] = ss_one();
    for (int k = 1; k < SS_FROB_ROUNDS; k++) c_frob[k] = ss_mul(c_frob[k - 1], alpha);
    for (int w = 0; w < SS_FROB_ROUNDS; w++) {
        e_cur[w] = ss_zero(); q_w[w] = ss_zero();
#ifdef SS_STD128
        e_cur[w].w[w >> 5] = 1u << (w & 31);
#else
        if (w < 128) e_cur[w].lo.w[w >> 5] = 1u << (w & 31); else e_cur[w].hi.w[(w - 128) >> 5] = 1u << ((w - 128) & 31);
#endif
    }
    for (int k = 0; k < SS_FROB_ROUNDS; k++)
        for (int w = 0; w < SS_FROB_ROUNDS; w++) { q_w[w] = ss_add(q_w[w], ss_mul(c_frob[k], e_cur[w])); e_cur[w] = ss_sq(e_cur[w]); }

    ss_fe_t y_rs_A = ss_zero(), y_rs_B = ss_zero(), y_rs_C = ss_zero();
    for (int w = 0; w < SS_FROB_ROUNDS; w++) {
        gf128_t sa = gf128_zero(), sb = gf128_zero(), sc = gf128_zero();
        int is_hi = (w >= 128), bit = w & 127;
        for (int u = 0; u < 128; u++) {
#ifdef SS_STD128
            (void)is_hi;
            uint32_t wa = hdr->s_partial_A[u].w[bit >> 5], wb = hdr->s_partial_B[u].w[bit >> 5], wc = hdr->s_partial_C[u].w[bit >> 5];
#else
            uint32_t wa = is_hi ? hdr->s_partial_A[u].hi.w[bit >> 5] : hdr->s_partial_A[u].lo.w[bit >> 5];
            uint32_t wb = is_hi ? hdr->s_partial_B[u].hi.w[bit >> 5] : hdr->s_partial_B[u].lo.w[bit >> 5];
            uint32_t wc = is_hi ? hdr->s_partial_C[u].hi.w[bit >> 5] : hdr->s_partial_C[u].lo.w[bit >> 5];
#endif
            if ((wa >> (bit & 31)) & 1u) sa = gf128_add(sa, g_beta[u]);
            if ((wb >> (bit & 31)) & 1u) sb = gf128_add(sb, g_beta[u]);
            if ((wc >> (bit & 31)) & 1u) sc = gf128_add(sc, g_beta[u]);
        }
        y_rs_A = ss_add(y_rs_A, ss_mul_base(q_w[w], sa));
        y_rs_B = ss_add(y_rs_B, ss_mul_base(q_w[w], sb));
        y_rs_C = ss_add(y_rs_C, ss_mul_base(q_w[w], sc));
    }
    ss_fe_t wclaim = ss_add(y_rs_A, ss_add(ss_mul(mu, y_rs_B), ss_mul(mu2, y_rs_C)));
    ss_fe_t z_open[LOG_OUTER];
    for (int r = 0; r < LOG_OUTER; r++) {
        ss_fe_t s0 = hdr->wsc_s0[r], s2 = hdr->wsc_s2[r], s1 = ss_add(wclaim, s0);
        ss_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_open[r] = ss_fs_squeeze(&fs, 300u + (uint32_t)r);
        wclaim = ss_add(s0, ss_add(ss_mul(z_open[r], ss_add(wclaim, s2)), ss_mul(ss_sq(z_open[r]), s2)));
    }

    /* Fully Factored Algebraic Frobenius Evaluation of E0, E1, E2 (`eq_zc = eq_zc_hi x eq_zc_lo`, `eq_zi = hi3 x lo3`)! */
    ss_fe_t eq_zb[8], eq_zc[64], eq_zc_lo[8], eq_zc_hi[8], eq_zs[4];
    ss_build_eq_lsb(z_open + 0, 3, eq_zb);
    ss_build_eq_lsb(z_open + 3, 6, eq_zc);
    ss_build_eq_lsb(z_open + 3, 3, eq_zc_lo);
    ss_build_eq_lsb(z_open + 6, 3, eq_zc_hi);
    ss_build_eq_lsb(z_open + 9, 2, eq_zs);
    ss_fe_t zh_hi_prod = ss_one();
    for (int j = 4; j < SS_LOG_HH; j++) zh_hi_prod = ss_mul(zh_hi_prod, z_open[11 + j]);

    ss_fe_t a_cur[12], d_cur[12], wm_cur[64], zc_cur[6], zh_cur[SS_LOG_HH], zwh_cur[SS_LOG_HH];
    ss_fe_t rho_cur[16], xi_cur[5], z_add_lo_cur[3], z_add_hi_cur[3], z_add_hh_cur[4], eq_zilo_cur[8], eq_zihi_cur[8];
    gf128_t b1_cur[8], b2_cur[8], e_poly_cur[64];
    memcpy(a_cur, a_st, sizeof(a_cur)); memcpy(d_cur, d_st, sizeof(d_cur)); memcpy(wm_cur, W_mix, sizeof(wm_cur));
    memcpy(zc_cur, z_zc, 6 * sizeof(ss_fe_t));
    memcpy(zh_cur, z_zc + LOG_CELLS + 7, sizeof(zh_cur)); memcpy(zwh_cur, z_w + 7, sizeof(zwh_cur));
    memcpy(rho_cur, rho_pow, sizeof(rho_cur)); memcpy(xi_cur, xi_pow, sizeof(xi_cur));
    memcpy(z_add_lo_cur, z_add + 0, 3 * sizeof(ss_fe_t));
    memcpy(z_add_hi_cur, z_add + 3, 3 * sizeof(ss_fe_t));
    memcpy(z_add_hh_cur, z_add + 13, 4 * sizeof(ss_fe_t));
    ss_build_eq_lsb(z_add + 0, 3, eq_zilo_cur);
    ss_build_eq_lsb(z_add + 3, 3, eq_zihi_cur);
    for (int b = 0; b < 8; b++) { b1_cur[b] = IOTA16_BASIS[b]; b2_cur[b] = g_omega_tilde[b]; }
    for (int i = 0; i < 64; i++) { gf128_t e = gf128_zero(); e.w[i >> 5] = 1u << (i & 31); e_poly_cur[i] = e; }

    ss_fe_t E_eval_A[N_POLYS] = {0}, E_eval_B0 = ss_zero(), E_eval_B2 = ss_zero(), E_eval_C0 = ss_zero();
    for (int k = 0; k < SS_FROB_ROUNDS; k++) {
        ss_fe_t eq_hh = ss_one(), eq_wh = ss_one(), C1 = ss_one(), C2 = ss_zero(), B1 = ss_zero(), B2 = ss_zero();
        for (int j = 0; j < SS_LOG_HH; j++) {
            eq_hh = ss_mul(eq_hh, ss_add(ss_one(), ss_add(zh_cur[j],  z_open[11 + j])));
            eq_wh = ss_mul(eq_wh, ss_add(ss_one(), ss_add(zwh_cur[j], z_open[11 + j])));
        }
        for (int j = 0; j < 6; j++) C1 = ss_mul(C1, ss_add(ss_one(), ss_add(zc_cur[j], z_open[3 + j])));
        for (int c = 0; c < 64; c++) C2 = ss_add(C2, ss_mul(eq_zc[c], wm_cur[c]));
        for (int b = 0; b < 8; b++) { B1 = ss_add(B1, ss_mul_base(eq_zb[b], b1_cur[b])); B2 = ss_add(B2, ss_mul_base(eq_zb[b], b2_cur[b])); }
        ss_fe_t cf_hh = ss_mul(c_frob[k], eq_hh);
        ss_fe_t BC1 = ss_mul(cf_hh, ss_mul(B1, C1)), BC2 = ss_mul(cf_hh, ss_mul(B2, C2));
        for (int m = 0; m < N_POLYS; m++) {
            ss_fe_t Am = ss_zero(), Dm = ss_zero();
            for (int s = 0; s < 4; s++) { Am = ss_add(Am, ss_mul(eq_zs[s], a_cur[4*m+s])); Dm = ss_add(Dm, ss_mul(eq_zs[s], d_cur[4*m+s])); }
            E_eval_A[m] = ss_add(E_eval_A[m], ss_add(ss_mul(Am, BC1), ss_mul(Dm, BC2)));
        }

        /* Factored `sum_m`, `sum_o`: `(sum_sub rho * eq_zc_hi) * (sum_by eq_zc_lo * bsum[by])`! */
        ss_fe_t b_tot = ss_zero();
        for (int by = 0; by < 8; by++) {
            ss_fe_t bs = ss_zero();
            for (int b = 0; b < 8; b++) bs = ss_add(bs, ss_mul_base(eq_zb[b], e_poly_cur[8 * by + b]));
            b_tot = ss_add(b_tot, ss_mul(eq_zc_lo[by], bs));
        }
        ss_fe_t rm = ss_zero(), ro = ss_zero();
        for (int sub = 0; sub < 8; sub++) {
            rm = ss_add(rm, ss_mul(rho_cur[sub],     eq_zc_hi[sub]));
            ro = ss_add(ro, ss_mul(rho_cur[8 + sub], eq_zc_hi[sub]));
        }
        ss_fe_t cwh_bt = ss_mul(ss_mul(c_frob[k], eq_wh), b_tot);
        E_eval_B0 = ss_add(E_eval_B0, ss_mul(cwh_bt, ss_mul(eq_zs[0], rm)));
        E_eval_B2 = ss_add(E_eval_B2, ss_mul(cwh_bt, ss_mul(eq_zs[3], ro)));

        /* Fully factored Adder `eh_c` & `sum_c` (`7.4x` fewer GF(2^256) muls & squarings!) */
        ss_fe_t eh_c = zh_hi_prod;
        for (int j = 0; j < 4; j++) eh_c = ss_mul(eh_c, ss_add(ss_one(), ss_add(z_add_hh_cur[j], z_open[11 + j])));
        ss_fe_t B_lo = ss_one(), C_hi = ss_one();
        for (int j = 0; j < 3; j++) {
            B_lo = ss_mul(B_lo, ss_add(ss_one(), ss_add(z_add_lo_cur[j], z_open[0 + j])));
            C_hi = ss_mul(C_hi, ss_add(ss_one(), ss_add(z_add_hi_cur[j], z_open[3 + j])));
        }
        ss_fe_t BC_add = ss_mul(B_lo, C_hi);
        ss_fe_t B_sh = ss_zero(), C_sh = ss_zero();
        for (int b = 1; b < 8; b++) B_sh = ss_add(B_sh, ss_mul(eq_zb[b], eq_zilo_cur[b - 1]));
        for (int c = 1; c < 8; c++) C_sh = ss_add(C_sh, ss_mul(eq_zc_lo[c], eq_zihi_cur[c - 1]));
        ss_fe_t s3_in = ss_add(ss_mul(C_hi, B_sh), ss_mul(C_sh, ss_mul(eq_zb[0], eq_zilo_cur[7])));
        ss_fe_t lin_xi = ss_add(ss_add(ss_mul(xi_cur[0], eq_zc_hi[0]), ss_mul(xi_cur[1], eq_zc_hi[1])),
                                ss_add(ss_mul(xi_cur[2], eq_zc_hi[2]), ss_mul(xi_cur[4], eq_zc_hi[3])));
        ss_fe_t sum_c = ss_add(ss_mul(lin_xi, BC_add), ss_mul(ss_mul(xi_cur[3], eq_zc_hi[2]), s3_in));
        E_eval_C0 = ss_add(E_eval_C0, ss_mul(c_frob[k], ss_mul(eh_c, ss_mul(eq_zs[0], sum_c))));

        for (int i = 0; i < 12; i++) { a_cur[i] = ss_sq(a_cur[i]); d_cur[i] = ss_sq(d_cur[i]); }
        for (int i = 0; i < 8; i++)  { b1_cur[i] = gf128_sq(b1_cur[i]); b2_cur[i] = gf128_sq(b2_cur[i]);
                                       eq_zilo_cur[i] = ss_sq(eq_zilo_cur[i]); eq_zihi_cur[i] = ss_sq(eq_zihi_cur[i]); }
        for (int i = 0; i < 64; i++) { wm_cur[i] = ss_sq(wm_cur[i]); e_poly_cur[i] = gf128_sq(e_poly_cur[i]); }
        for (int i = 0; i < 6; i++)  zc_cur[i] = ss_sq(zc_cur[i]);
        for (int i = 0; i < SS_LOG_HH; i++) { zh_cur[i] = ss_sq(zh_cur[i]); zwh_cur[i] = ss_sq(zwh_cur[i]); }
        for (int i = 0; i < 16; i++) rho_cur[i] = ss_sq(rho_cur[i]);
        for (int i = 0; i < 5; i++)  xi_cur[i] = ss_sq(xi_cur[i]);
        for (int i = 0; i < 3; i++)  { z_add_lo_cur[i] = ss_sq(z_add_lo_cur[i]); z_add_hi_cur[i] = ss_sq(z_add_hi_cur[i]); }
        for (int i = 0; i < 4; i++)  z_add_hh_cur[i] = ss_sq(z_add_hh_cur[i]);
    }
    ss_fe_t E0 = ss_add(E_eval_A[0], ss_add(ss_mul(mu, E_eval_B0), ss_mul(mu2, E_eval_C0)));
    ss_fe_t E1 = E_eval_A[1], E2 = ss_add(E_eval_A[2], ss_mul(mu, E_eval_B2));
    ss_fe_t w_rhs = ss_add(ss_mul(hdr->t_claim[0], E0), ss_add(ss_mul(hdr->t_claim[1], E1), ss_mul(hdr->t_claim[2], E2)));
    if (!ss_eq(wclaim, w_rhs)) { *err_code = 60; return 0; }

    /* 5. Coupled Fold-by-8 FRI + PoW + Deduplicated Merkle Multi-Proof Verification! */
    qrom_fs_absorb(&fs, hdr->t_claim, sizeof(hdr->t_claim));
    ss_fe_t lam = ss_fs_squeeze(&fs, 400), lam2 = ss_sq(lam);
    ss_fe_t fclaim = ss_add(hdr->t_claim[0], ss_add(ss_mul(lam, hdr->t_claim[1]), ss_mul(lam2, hdr->t_claim[2])));
    ss_fe_t z_fri[LOG_K];
    int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        ss_fe_t s0 = hdr->fsc_s0[i], s2 = hdr->fsc_s2[i], s1 = ss_add(fclaim, s0);
        ss_fe_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_fri[i] = ss_fs_squeeze(&fs, 500u + (uint32_t)i);
        fclaim = ss_add(s0, ss_add(ss_mul(z_fri[i], ss_add(fclaim, s2)), ss_mul(ss_sq(z_fri[i]), s2)));
        if ((i % SS_FRI_LOG_ARITY == 0) && fri_r < SS_FRI_ROUNDS) qrom_fs_absorb(&fs, hdr->fri_roots[fri_r++], QROM_DIGEST_BYTES);
    }
    qrom_fs_absorb(&fs, hdr->F_final, sizeof(hdr->F_final));

    ss_fe_t f_cur[SS_N_F_FINAL]; memcpy(f_cur, hdr->F_final, sizeof(f_cur));
    uint32_t clen = SS_N_F_FINAL;
    for (int ri = SS_F_FINAL_ROUND; ri < LOG_K; ri++) {
        clen >>= 1;
        for (uint32_t m = 0; m < clen; m++) f_cur[m] = ss_fri_fold_pair(f_cur[2u*m], f_cur[2u*m+1u], ri, m, z_fri[ri]);
    }
    ss_fe_t c_final = f_cur[0];
    for (uint32_t k = 1; k < (1u << LOG_RATE); k++) if (!ss_eq(f_cur[k], c_final)) { *err_code = 85; return 0; }
    ss_fe_t eq_col = ss_one();
    for (int i = 0; i < LOG_K; i++) eq_col = ss_mul(eq_col, ss_add(ss_one(), ss_add(z_open[LOG_INTERLEAVE + i], z_fri[i])));
    if (!ss_eq(fclaim, ss_mul(c_final, eq_col))) { *err_code = 86; return 0; }

    if (hdr->pow_bits > 0) {
        uint8_t pow_rate[32]; memcpy(pow_rate, fs.st, 32);
        if (!qg_verify_pow(pow_rate, hdr->pow_nonce, hdr->pow_bits)) { *err_code = 87; return 0; }
        qrom_fs_absorb(&fs, &hdr->pow_nonce, sizeof(uint64_t));
    }

    uint32_t q_idx[MAX_QUERIES], f_idx[SS_FRI_ROUNDS][MAX_QUERIES];
    for (int q = 0; q < hdr->n_queries; q++) {
        uint32_t idx = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        q_idx[q] = idx;
        uint32_t cur_i = idx;
        for (int r = 0; r < SS_FRI_ROUNDS; r++) { cur_i >>= SS_FRI_LOG_ARITY; f_idx[r][q] = cur_i; }
    }

    /* Verify canonical deduplicated `tree0` multi-proof */
    uint32_t exp_u0[MAX_QUERIES];
    uint32_t exp_nu0 = ss_dedup_sort_indices(q_idx, hdr->n_queries, exp_u0);
    uint8_t leaf0_digs[MAX_QUERIES][QROM_DIGEST_BYTES];
    for (uint32_t u = 0; u < exp_nu0; u++) ss_hash_leaf0_poly(pf->leaf0_polys[u], leaf0_digs[u]);
    if (!ss_mproof_verify(exp_u0, exp_nu0, leaf0_digs, &pf->mp0, LOG_RS - 1, hdr->commit_root)) { *err_code = 91; return 0; }

    /* Verify canonical deduplicated `fri[0..3]` multi-proofs */
    uint32_t exp_uf[SS_FRI_ROUNDS][MAX_QUERIES], exp_nuf[SS_FRI_ROUNDS];
    for (int r = 0; r < SS_FRI_ROUNDS; r++) {
        exp_nuf[r] = ss_dedup_sort_indices(f_idx[r], hdr->n_queries, exp_uf[r]);
        uint8_t fl_digs[MAX_QUERIES][QROM_DIGEST_BYTES];
        for (uint32_t u = 0; u < exp_nuf[r]; u++) ss_hash_fri8_leaf(pf->fri_leaves[r][u], fl_digs[u]);
        if (!ss_mproof_verify(exp_uf[r], exp_nuf[r], fl_digs, &pf->fri_mp[r], SS_FRI_DEPTH[r], hdr->fri_roots[r])) {
            *err_code = 92 + r; return 0;
        }
    }

    /* Verify all `n_queries` Fold-by-8 FRI query consistency chains against authenticated unique leaves! */
    ss_fe_t eq_row[8]; ss_build_eq_lsb(z_open, LOG_INTERLEAVE, eq_row);
    for (int q = 0; q < hdr->n_queries; q++) {
        uint32_t idx = q_idx[q];
        int u0 = ss_bsearch_u32(exp_u0, exp_nu0, idx);
        if (u0 < 0) { *err_code = 90; return 0; }
        ss_fe_t f0_ev = ss_combine_leaf0_pt(pf->leaf0_polys[u0], 0, lam, lam2, eq_row);
        ss_fe_t f0_od = ss_combine_leaf0_pt(pf->leaf0_polys[u0], 1, lam, lam2, eq_row);
        ss_fe_t cur_v = ss_fri_fold_pair(f0_ev, f0_od, 0, idx, z_fri[0]);
        uint32_t cur_i = idx;
        for (int r = 0; r < SS_FRI_ROUNDS; r++) {
            uint32_t grp = cur_i >> SS_FRI_LOG_ARITY, pos = cur_i & (SS_FRI_ARITY - 1u);
            int uf = ss_bsearch_u32(exp_uf[r], exp_nuf[r], grp);
            if (uf < 0 || !ss_eq(pf->fri_leaves[r][uf][pos], cur_v)) { *err_code = 96 + r; return 0; }
            int ri1 = 1 + r * 3, ri2 = ri1 + 1, ri3 = ri1 + 2;
            const ss_fe_t *fl = pf->fri_leaves[r][uf];
            ss_fe_t m0 = ss_fri_fold_pair(fl[0], fl[1], ri1, 4u*grp+0u, z_fri[ri1]);
            ss_fe_t m1 = ss_fri_fold_pair(fl[2], fl[3], ri1, 4u*grp+1u, z_fri[ri1]);
            ss_fe_t m2 = ss_fri_fold_pair(fl[4], fl[5], ri1, 4u*grp+2u, z_fri[ri1]);
            ss_fe_t m3 = ss_fri_fold_pair(fl[6], fl[7], ri1, 4u*grp+3u, z_fri[ri1]);
            ss_fe_t n0 = ss_fri_fold_pair(m0, m1, ri2, 2u*grp+0u, z_fri[ri2]);
            ss_fe_t n1 = ss_fri_fold_pair(m2, m3, ri2, 2u*grp+1u, z_fri[ri2]);
            cur_v = ss_fri_fold_pair(n0, n1, ri3, grp, z_fri[ri3]);
            cur_i = grp;
        }
        if (!ss_eq(cur_v, hdr->F_final[cur_i])) { *err_code = 100; return 0; }
    }
    *err_code = 0;
    return 1;
}

static int ss_stark_verify_full(
    const ss_lin_sys_t *sys, const uint8_t expected_pub_digest[32],
    const ss_proof_t *pf, int *err_code
) {
    return ss_stark_verify_core(sys, NULL, NULL, expected_pub_digest, pf, err_code);
}

/* ==================== STANDALONE POLICY-ENFORCED FINALITY CERT VERIFIER ==================== */
/* ZERO 56MB `ss_lin_sys_t` allocation, ZERO 64MB `w_con` allocation -> < 8 MB RAM & ~4-10 ms 1-Core! */
static int ss_verify_finality_cert(
    const ss_finality_cert_t *cert, const qg_verifier_policy_t *policy, int *err_out
) {
    if (!cert || !policy) { *err_out = -1; return 0; }
    if (memcmp(cert->dom.network_id, policy->expected_network_id, 16) != 0) { *err_out = -2; return 0; }
    if (cert->dom.protocol_version != policy->expected_protocol_version)    { *err_out = -3; return 0; }
    if (cert->dom.epoch != policy->expected_epoch)                          { *err_out = -4; return 0; }
    if (!qg_validate_domain_ctx(&cert->dom))                                { *err_out = -5; return 0; }
    if (cert->prof.profile_id != policy->required_profile_id || !qg_validate_profile_exact(&cert->prof)) { *err_out = -6; return 0; }
    if (memcmp(cert->epoch_stake_root, policy->expected_stake_root, 32) != 0) { *err_out = -7; return 0; }
    if (cert->epoch_total_stake != policy->authenticated_total_stake)         { *err_out = -8; return 0; }
    if (cert->proof.hdr.n_queries < policy->min_root_queries || cert->proof.hdr.pow_bits < policy->min_root_pow_bits) {
        *err_out = -9; return 0;
    }
    if (cert->proven_stake > policy->authenticated_total_stake || policy->authenticated_total_stake == 0) {
        *err_out = -10; return 0;
    }
    __uint128_t lhs = (__uint128_t)cert->proven_stake, tot = (__uint128_t)policy->authenticated_total_stake;
    if (cert->dom.cert_type == QG_CERT_FAST_80) {
        if (lhs * 5u < tot * 4u) { *err_out = -11; return 0; }
    } else if (cert->dom.cert_type == QG_CERT_FINAL_67 || cert->dom.cert_type == QG_CERT_SKIP_67) {
        if (lhs * 3u < tot * 2u) { *err_out = -12; return 0; }
    } else { *err_out = -13; return 0; }

    ss_consensus_pub_t cp; memset(&cp, 0, sizeof(cp));
    cp.dom = cert->dom; cp.prof = cert->prof;
    memcpy(cp.epoch_stake_root, policy->expected_stake_root, 32);
    cp.proven_stake_u64 = cert->proven_stake;
    int nv = 0;
    for (int v = 0; v < QG_N_VALIDATORS; v++) {
        if ((cert->bitfield[v >> 3] >> (v & 7)) & 1u) {
            cp.val_ids[nv] = (uint16_t)v;
            cp.nonces[nv]  = cert->nonces[nv];
            nv++;
        }
    }
    if (nv != cert->n_total_votes || nv <= 0) { *err_out = -14; return 0; }
    cp.n_votes = nv;

    /* 4-way GFNI digit derivation ONCE (`0.04 ms`), reused across Pass 1 (y_pub) & Pass 2 (c_sub)! */
    uint8_t cons_dig[32]; qg_hash_domain_ctx(&cp.dom, cons_dig);
    uint8_t digits_cache[QG_N_VALIDATORS][QG_MAX_L];
    if (!ss_derive_digits_all_4x(&cp.prof, cons_dig, cp.dom.subepoch_id, cp.n_votes, cp.val_ids, cp.nonces, digits_cache)) {
        *err_out = -15; return 0;
    }
    uint8_t exp_pub[32]; ss_hash_consensus_pub(&cp, exp_pub);
    int sub_err = 0;
    int ok = ss_stark_verify_core(NULL, &cp, (const uint8_t (*)[QG_MAX_L])digits_cache, exp_pub, &cert->proof, &sub_err);
    if (!ok) { *err_out = -(1000 + sub_err); return 0; }
    *err_out = 0;
    return 1;
}

#endif /* QG_SS_PROVER_VERIFIER_H */
