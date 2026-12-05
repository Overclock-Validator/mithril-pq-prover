#ifndef QG_WIRING_AND_ADDER_H
#define QG_WIRING_AND_ADDER_H

/* ============================================================================
 * 16-SUBLANE MULTILINEAR CONSTRAINT GRAPH + CONSENSUS STAKE-ROOT BUILDER +
 * ZERO-OVERFLOW 64-BIT RIPPLE-CARRY STAKE ADDER + RECURSIVE FRI-FOLD BUILDER
 * ============================================================================ */

#include "qg_grostl_primitives.h"

#define QG_LOG_CONSTRAINTS 18
#define QG_MAX_CONSTRAINTS (1u << QG_LOG_CONSTRAINTS)
#define QG_MAX_TERMS       1048576
#define QG_MAX_CHUNK_VOTES 160
#define QG_STAKE_ROWS      256u
#define QG_HASH_LIMIT      (N_HASHES - QG_STAKE_ROWS)

/* Stream IDs s in 0..15:
 *   s = 0..7  -> M_sub[s][h]      (bytes 8*s .. 8*s + 7 of M[h], embedded in w[0..1] of gf128_t)
 *   s = 8..15 -> O_sub[s - 8][h]  (bytes 8*(s-8) .. 8*(s-8) + 7 of O[h], embedded in w[0..1]) */
typedef struct {
    uint16_t h;
    uint8_t  stream; /* 0..15 */
    uint8_t  is_one; /* 1 if coef == 1 (fast path avoids gf128_mul!) */
    gf128_t  coef;
} qg_term_t;

typedef struct {
    uint32_t  n_con;
    uint32_t  n_terms;
    uint32_t  con_off[QG_MAX_CONSTRAINTS + 1];
    gf128_t   rhs[QG_MAX_CONSTRAINTS];
    qg_term_t terms[QG_MAX_TERMS];
    /* Optional Q_512 row range: rows [q_start .. q_end - 1] use Grøstl-Q512 instead of P512!
     * Aligned on 128-row block boundary `B_q_start * 128 .. N_HASHES - 256`! */
    int       B_q_start; /* hh >= B_q_start && hh < (N_HH - 2) uses Q_512 when has_q512 == 1 */
    int       has_q512;
    /* Optional in-circuit PoW zero-bit constraint on up to 2 child PoW rows */
    int       n_pow_checks;
    uint16_t  pow_rows[2];
    uint8_t   pow_bits[2];
    /* Optional in-circuit 2,048-bit (32 x u64) zero-carry bitmap disjointness:
     * Enforces `(bmap_left[w] & bmap_right[w]) == 0` AND `bmap_left[w] | bmap_right[w] == bmap_parent[w]`
     * in spare adder slots 220..251 by binding `carry[w] == 0`! */
    int       has_bmap_merge;
    uint64_t  bmap_left[32];
    uint64_t  bmap_right[32];
    uint64_t  bmap_parent[32];
} qg_lin_sys_t;

static inline gf128_t qg_u64_to_gf128(uint64_t v) {
    return (gf128_t){{ (uint32_t)v, (uint32_t)(v >> 32), 0u, 0u }};
}

static inline gf128_t qg_bytes8_to_gf128(const uint8_t b[8]) {
    uint64_t v; memcpy(&v, b, 8);
    return qg_u64_to_gf128(v);
}

static inline gf128_t qg_mul_x64(gf128_t c) {
    const gf128_t x64 = {{ 0u, 0u, 1u, 0u }};
    return gf128_mul(c, x64);
}

static inline void qg_sys_reset(qg_lin_sys_t *sys) {
    sys->n_con = 0; sys->n_terms = 0; sys->con_off[0] = 0;
    sys->B_q_start = 0; sys->has_q512 = 0; sys->n_pow_checks = 0; sys->has_bmap_merge = 0;
}

static inline int qg_sys_begin(qg_lin_sys_t *sys, gf128_t rhs) {
    if (sys->n_con >= QG_MAX_CONSTRAINTS) return 0;
    sys->rhs[sys->n_con] = rhs;
    return 1;
}

static inline int qg_sys_add_one(qg_lin_sys_t *sys, uint16_t h, uint8_t stream) {
    if (sys->n_terms >= QG_MAX_TERMS) return 0;
    sys->terms[sys->n_terms++] = (qg_term_t){ h, stream, 1, gf128_one() };
    return 1;
}

static inline int qg_sys_add_coef(qg_lin_sys_t *sys, uint16_t h, uint8_t stream, gf128_t c) {
    if (sys->n_terms >= QG_MAX_TERMS) return 0;
    sys->terms[sys->n_terms++] = (qg_term_t){ h, stream, 0, c };
    return 1;
}

static inline void qg_sys_end(qg_lin_sys_t *sys) {
    sys->n_con++;
    sys->con_off[sys->n_con] = sys->n_terms;
}

/* Helpers for common 8-byte sublane constraints */
static inline int qg_con_bind_sub(qg_lin_sys_t *sys, uint16_t h, uint8_t stream, const uint8_t val8[8]) {
    if (!qg_sys_begin(sys, qg_bytes8_to_gf128(val8))) return 0;
    if (!qg_sys_add_one(sys, h, stream)) return 0;
    qg_sys_end(sys); return 1;
}

static inline int qg_con_eq2_sub(qg_lin_sys_t *sys, uint16_t h1, uint8_t s1, uint16_t h2, uint8_t s2) {
    if (!qg_sys_begin(sys, gf128_zero())) return 0;
    if (!qg_sys_add_one(sys, h1, s1) || !qg_sys_add_one(sys, h2, s2)) return 0;
    qg_sys_end(sys); return 1;
}

/* Bind or copy `n_sub` contiguous 8-byte sublanes (`n_sub` = 2 for 16B, 3 for 24B, 4 for 32B) */
static inline int qg_con_bind_n(qg_lin_sys_t *sys, uint16_t h, uint8_t s0, int n_sub, const uint8_t *bytes) {
    for (int k = 0; k < n_sub; k++)
        if (!qg_con_bind_sub(sys, h, (uint8_t)(s0 + k), bytes + 8 * k)) return 0;
    return 1;
}

static inline int qg_con_copy_n(qg_lin_sys_t *sys, uint16_t h_src, uint8_t s_src, uint16_t h_dst, uint8_t s_dst, int n_sub) {
    for (int k = 0; k < n_sub; k++)
        if (!qg_con_eq2_sub(sys, h_src, (uint8_t)(s_src + k), h_dst, (uint8_t)(s_dst + k))) return 0;
    return 1;
}

/* Add C * V_gf128 where V_gf128 occupies 16-byte lane `lane16` (0..3) of M (is_out=0) or O (is_out=1):
 * Uses exact identity C * (L + x^64 * H) = C * L + (C * x^64) * H! */
static inline int qg_sys_add_gf128_lane(qg_lin_sys_t *sys, uint16_t h, int is_out, int lane16, gf128_t coef) {
    uint8_t s_lo = (uint8_t)((is_out ? 8 : 0) + 2 * lane16);
    if (!qg_sys_add_coef(sys, h, s_lo, coef)) return 0;
    if (!qg_sys_add_coef(sys, h, (uint8_t)(s_lo + 1), qg_mul_x64(coef))) return 0;
    return 1;
}

/* ============================================================================
 * Public Chunk Statement for Inner Consensus Proof
 *   NOTE: Notice that NEITHER validator OTPKs NOR individual validator stakes
 *   appear in the public statement! Only `epoch_stake_root[32]`, `dom`,
 *   canonical `val_ids[]`, public `nonces[]`, and proven `chunk_stake_u64`!
 * ============================================================================ */
typedef struct {
    qg_domain_ctx_t dom;
    qg_profile_t    prof;
    uint8_t         epoch_stake_root[32];
    int             n_votes;
    uint16_t        val_ids[QG_MAX_CHUNK_VOTES]; /* Strictly increasing -> ZERO duplicate validators! */
    uint32_t        nonces[QG_MAX_CHUNK_VOTES];
    /* In-packet OTPK path mode (`prof.in_pkt_path == 1`) still authenticates OTPK root in stake tree! */
    uint64_t        chunk_stake_u64;
} qg_chunk_pub_t;

/* Populate Zero-Overflow 64-Bit Stake Ripple-Carry Witness Rows [N_HASHES - 256 .. N_HASHES - 1]:
 * Row `h = h_base + v` (`v = 0..255`), in M (`inputs[h]`):
 *   sublane 0 (bytes  0.. 7): stake[v]    (0 for v >= n_items)
 *   sublane 1 (bytes  8..15): acc[v]      = sum_{j=0}^v stake[j]
 *   sublane 2 (bytes 16..23): carry[v]    (bit i = carry into bit i of acc[v-1] + stake[v]; bit 0 == 0!)
 *   sublane 3 (bytes 24..31): acc_prev[v] = (v == 0) ? 0 : acc[v-1] */
static int qg_populate_stake_adder_constraints(
    qg_lin_sys_t *sys, int n_items, const uint16_t *stake_src_h, const uint8_t *stake_src_stream,
    uint64_t total_stake_u64, const uint64_t *wit_stakes, uint8_t *inputs /* NULL on verifier */
) {
    const uint16_t h_base = (uint16_t)QG_HASH_LIMIT;
    const uint8_t zero8[8] = {0};
    uint64_t running = 0;

    int stake_slots = sys->has_bmap_merge ? 220 : 252;
    if (n_items > stake_slots) return 0;

    for (int v = 0; v < stake_slots; v++) {
        uint16_t hv = (uint16_t)(h_base + v);
        if (v < n_items) {
            if (!qg_con_eq2_sub(sys, stake_src_h[v], stake_src_stream[v], hv, 0)) return 0;
        } else {
            if (!qg_con_bind_sub(sys, hv, 0, zero8)) return 0;
        }
        if (v == 0) {
            if (!qg_con_bind_sub(sys, hv, 3, zero8)) return 0;
        } else {
            if (!qg_con_eq2_sub(sys, (uint16_t)(hv - 1), 1, hv, 3)) return 0;
        }
        if (inputs) {
            uint64_t sv = (v < n_items) ? wit_stakes[v] : 0ULL;
            uint64_t prev = running;
            uint64_t sum = prev + sv, car = 0ULL;
            for (int i = 0; i < 64; i++) {
                uint64_t ai = (prev >> i) & 1ULL, bi = (sv >> i) & 1ULL, ci = (car >> i) & 1ULL;
                uint64_t co = (ai & bi) ^ (ci & (ai ^ bi));
                if (i < 63) car |= (co << (i + 1));
            }
            running = sum;
            uint8_t *dst = inputs + (size_t)hv * 64u;
            memset(dst, 0, 64);
            memcpy(dst +  0, &sv,   8); memcpy(dst +  8, &sum,  8);
            memcpy(dst + 16, &car,  8); memcpy(dst + 24, &prev, 8);
        }
    }
    uint8_t tot_b[8]; memcpy(tot_b, &total_stake_u64, 8);
    if (!qg_con_bind_sub(sys, (uint16_t)(h_base + stake_slots - 1), 1, tot_b)) return 0;

    /* Slots 220..251 (when `has_bmap_merge == 1`): In-circuit 2,048-bit zero-carry bitmap disjointness!
     * Binding `carry[w] == 0` forces `(b_left[w] & b_right[w]) == 0` AND `b_parent[w] == b_left[w] | b_right[w]`! */
    if (sys->has_bmap_merge) {
        for (int w = 0; w < 32; w++) {
            uint16_t hv = (uint16_t)(h_base + 220 + w);
            uint8_t bl[8], br[8], bp[8];
            memcpy(bl, &sys->bmap_left[w],   8);
            memcpy(br, &sys->bmap_right[w],  8);
            memcpy(bp, &sys->bmap_parent[w], 8);
            if (!qg_con_bind_sub(sys, hv, 0, br))    return 0; /* S = b_right[w] */
            if (!qg_con_bind_sub(sys, hv, 1, bp))    return 0; /* A = b_parent[w] */
            if (!qg_con_bind_sub(sys, hv, 2, zero8)) return 0; /* C = 0 -> ZERO OVERLAP! */
            if (!qg_con_bind_sub(sys, hv, 3, bl))    return 0; /* P = b_left[w] */
            if (inputs) {
                uint64_t a = sys->bmap_left[w], b = sys->bmap_right[w];
                uint64_t sum = a + b, car = 0ULL;
                for (int i = 0; i < 64; i++) {
                    uint64_t ai = (a >> i) & 1ULL, bi = (b >> i) & 1ULL, ci = (car >> i) & 1ULL;
                    uint64_t co = (ai & bi) ^ (ci & (ai ^ bi));
                    if (i < 63) car |= (co << (i + 1));
                }
                uint8_t *dst = inputs + (size_t)hv * 64u;
                memset(dst, 0, 64);
                memcpy(dst +  0, &b,   8); memcpy(dst +  8, &sum, 8);
                memcpy(dst + 16, &car, 8); memcpy(dst + 24, &a,   8);
            }
        }
    }

    /* Slots 252..255: In-circuit PoW non-overflow range proofs `O_sub[0][pow_row] + K_mask < 2^64`! */
    for (int p = 0; p < 4; p++) {
        uint16_t hv = (uint16_t)(h_base + 252 + p);
        if (p < sys->n_pow_checks && sys->pow_bits[p] > 0) {
            uint64_t kmask = (~0ULL) << (64 - sys->pow_bits[p]);
            uint8_t kb[8]; memcpy(kb, &kmask, 8);
            if (!qg_con_eq2_sub(sys, sys->pow_rows[p], 8, hv, 0)) return 0; /* O_sub[0] */
            if (!qg_con_bind_sub(sys, hv, 3, kb)) return 0;                 /* K_mask */
            if (inputs) {
                uint8_t pow_out[64];
                qg_p512_mmo_full(inputs + (size_t)sys->pow_rows[p] * 64u, pow_out);
                uint64_t sv; memcpy(&sv, pow_out, 8);
                uint64_t sum = kmask + sv, car = 0ULL;
                for (int i = 0; i < 64; i++) {
                    uint64_t ai = (kmask >> i) & 1ULL, bi = (sv >> i) & 1ULL, ci = (car >> i) & 1ULL;
                    uint64_t co = (ai & bi) ^ (ci & (ai ^ bi));
                    if (i < 63) car |= (co << (i + 1));
                }
                uint8_t *dst = inputs + (size_t)hv * 64u;
                memset(dst, 0, 64);
                memcpy(dst +  0, &sv,    8); memcpy(dst +  8, &sum,   8);
                memcpy(dst + 16, &car,   8); memcpy(dst + 24, &kmask, 8);
            }
        } else {
            if (!qg_con_bind_sub(sys, hv, 0, zero8)) return 0;
            if (!qg_con_bind_sub(sys, hv, 3, zero8)) return 0;
            if (inputs) memset(inputs + (size_t)hv * 64u, 0, 64);
        }
    }
    return 1;
}

/* Helper: allocate one node evaluation (1 P_512 row in default mode, or 1 P_512 + 1 Q_512 row in Std-Grøstl-256!)
 * Returns row of P_512 in `*hp_out` and (if std_grostl256) row of Q_512 in `*hq_out`. */
typedef struct {
    uint32_t p_cur;
    uint32_t p_limit;
    uint32_t q_cur;
    uint32_t q_limit;
} qg_row_alloc_t;

/* Build deterministic consensus chunk constraints (and fill witness `inputs[N_HASHES][64]` if `wits != NULL`)!
 * Enforces:
 *   1. Exact approved `qg_profile_t` allowlist + valid `(vote_type, cert_type)` pairing + strict `val_ids` ordering!
 *   2. Exact consensus_digest digit sum `== prof.S` for every validator
 *   3. Message-independent WOTS+C chain steps wired to authenticated `pub_seed[0..15]` + public ADRS
 *   4. Endpoint tree -> `wots_pk` -> sub-epoch OTPK tree at `otpk_idx = window_offset*8 + vote_type` -> `otpk_root`
 *   5. Deduplicated 2-block 256-bit-capacity sponge `epoch_stake_root` membership for all `n_votes` validators
 *   6. Zero-Overflow 64-bit Ripple-Carry Stake Accumulator summing authenticated `stake_u64[v]` == `chunk_stake_u64`! */
static int qg_build_consensus_chunk(
    const qg_chunk_pub_t *cp, const qg_epoch_state_t *ep_wit /* prover only */,
    const qg_vote_wit_t *wits /* prover only */,
    qg_lin_sys_t *sys, uint8_t *inputs /* prover only */
) {
    const qg_profile_t *P = &cp->prof;
    if (!qg_validate_profile_exact(P) || !qg_validate_domain_ctx(&cp->dom)) return 0;
    const int n_sub = P->n_bytes >> 3; /* 2 (16B), 3 (24B), or 4 (32B) */
    if (cp->n_votes <= 0 || cp->n_votes > QG_MAX_CHUNK_VOTES) return 0;

    uint32_t max_otpk = 1u;
    for (int d = 0; d < P->otpk_depth; d++) max_otpk *= (uint32_t)P->arity;
    uint32_t otpk_idx = cp->dom.window_offset * 8u + (uint32_t)cp->dom.vote_type;
    if (otpk_idx >= max_otpk) return 0;

    /* 1. Strict canonical increasing validator ID check (prevents duplicate validator counting!) */
    for (int v = 0; v < cp->n_votes; v++) {
        if (cp->val_ids[v] >= QG_N_VALIDATORS) return 0;
        if (v > 0 && cp->val_ids[v] <= cp->val_ids[v - 1]) return 0;
    }

    uint8_t cons_dig[32];
    qg_hash_domain_ctx(&cp->dom, cons_dig);

    qg_sys_reset(sys);
    if (inputs) memset(inputs, 0, (size_t)N_HASHES * 64u);

    uint32_t p_cur = 0, p_lim = QG_HASH_LIMIT, q_cur = 0, q_lim = 0;
    if (P->std_grostl256) {
        /* Reserve top blocks for Q_512 rows (128-row block aligned!) */
        int n_hh_tot = (int)(N_HASHES >> 7) - 2;
        int b_q = (n_hh_tot * 58) / 100; /* ~58% P_512 (chains+sponge+P), ~42% Q_512 */
        sys->has_q512  = 1;
        sys->B_q_start = b_q;
        p_lim = (uint32_t)(b_q * 128);
        q_cur = p_lim;
        q_lim = QG_HASH_LIMIT;
    }

    uint16_t stake_src_h[QG_MAX_CHUNK_VOTES];
    uint8_t  stake_src_s[QG_MAX_CHUNK_VOTES];
    uint64_t wit_stakes[QG_MAX_CHUNK_VOTES];

    /* Pre-allocate 2-block sponge leaves for each validator FIRST so `pub_seed` in `h_sleaf0[v]`
     * is the canonical authenticated anchor wired to every chain & tree of validator `v`! */
    uint16_t h_sleaf0[QG_MAX_CHUNK_VOTES], h_sleaf1[QG_MAX_CHUNK_VOTES];
    for (int v = 0; v < cp->n_votes; v++) {
        if (p_cur + 2 > p_lim) return 0;
        h_sleaf0[v] = (uint16_t)(p_cur++);
        h_sleaf1[v] = (uint16_t)(p_cur++);
        stake_src_h[v] = h_sleaf0[v];
        stake_src_s[v] = 1; /* sublane 1 (bytes 8..15) of M[h_sleaf0[v]] = authenticated stake_u64! */
        if (wits) wit_stakes[v] = wits[v].stake_u64;
    }

    const uint8_t zero8[8] = {0};
    uint8_t iv_g256[64] = {0}; iv_g256[62] = 0x01;

    /* Helper macro: wire output of a node (either 1-perm MMO `O[hp]` or 2-perm `O[hp] ^ O[hq] ^ iv`) into `M[hdst]` at `sdst`! */
    #define WIRE_NODE_TO_M(HP, HQ, HDST, SDST, NSUB) do { \
        if (!P->std_grostl256) { \
            if (!qg_con_copy_n(sys, (HP), 8, (HDST), (SDST), (NSUB))) return 0; \
        } else { \
            for (int _k = 0; _k < (NSUB); _k++) { \
                if (!qg_sys_begin(sys, qg_bytes8_to_gf128(iv_g256 + 8 * _k))) return 0; \
                if (!qg_sys_add_one(sys, (HP), (uint8_t)(8 + _k))) return 0; \
                if (!qg_sys_add_one(sys, (HQ), (uint8_t)(8 + _k))) return 0; \
                if (!qg_sys_add_one(sys, (HDST), (uint8_t)((SDST) + _k))) return 0; \
                qg_sys_end(sys); \
            } \
        } \
    } while (0)

    for (int v = 0; v < cp->n_votes; v++) {
        uint16_t vid = cp->val_ids[v];
        const qg_vote_wit_t *wv = wits ? &wits[v] : NULL;
        uint8_t pub_zero[32] = {0};
        uint8_t digits[QG_MAX_L];
        if (qg_derive_digits(P, cons_dig, pub_zero, vid, cp->dom.subepoch_id, cp->nonces[v], digits) != P->S)
            return 0;

        /* 2. Bind public fields of `h_sleaf0[v]`:
         *    sublane 0 = val_id(u32) | subepoch_id(u32)
         *    sublane 4 = epoch_u64
         *    sublane 7 = [QG_TAG_STAKE_LEAF0, 0..0] */
        uint8_t sl0_b0[8], sl0_b4[8], sl0_b7[8] = {0};
        uint32_t vid32 = (uint32_t)vid, se32 = cp->dom.subepoch_id;
        memcpy(sl0_b0 + 0, &vid32, 4); memcpy(sl0_b0 + 4, &se32, 4);
        memcpy(sl0_b4, &cp->dom.epoch, 8);
        sl0_b7[0] = QG_TAG_STAKE_LEAF0;
        if (!qg_con_bind_sub(sys, h_sleaf0[v], 0, sl0_b0)) return 0;
        if (!qg_con_bind_sub(sys, h_sleaf0[v], 4, sl0_b4)) return 0;
        if (!qg_con_bind_sub(sys, h_sleaf0[v], 5, zero8))  return 0;
        if (!qg_con_bind_sub(sys, h_sleaf0[v], 6, zero8))  return 0;
        if (!qg_con_bind_sub(sys, h_sleaf0[v], 7, sl0_b7)) return 0;
        /* `pub_seed[0..15]` sits in sublanes 2..3 of M[h_sleaf0[v]]! */

        /* 3. Message-Independent WOTS+C Chains (`blk[32..47] = pub_seed[0..15]`, wired to `h_sleaf0[v]`!) */
        int ep_hp[QG_MAX_L], ep_hq[QG_MAX_L];
        uint8_t q_val[2 * QG_MAX_L + 16][QG_MAX_N];
        int q_hp[2 * QG_MAX_L + 16], q_hq[2 * QG_MAX_L + 16];

        for (int i = 0; i < P->L; i++) {
            int steps = (P->W - 1) - (int)digits[i];
            uint8_t cur[QG_MAX_N] = {0};
            if (wv) memcpy(cur, wv->sig_vals[i], (size_t)P->n_bytes);
            int prev_hp = -1, prev_hq = -1;

            for (int k = 0; k < steps; k++) {
                if (p_cur >= p_lim) return 0;
                uint16_t hp = (uint16_t)(p_cur++);
                uint16_t hq = 0;
                if (P->std_grostl256) {
                    if (q_cur >= q_lim) return 0;
                    hq = (uint16_t)(q_cur++);
                }
                uint8_t blk[64];
                qg_format_chain_blk(P, cur, wv ? wv->pub_seed : pub_zero, cp->dom.epoch, vid,
                                    cp->dom.subepoch_id, otpk_idx, (uint16_t)i, (uint16_t)(digits[i] + k), blk);

                uint16_t h_msg = P->std_grostl256 ? hq : hp;
                if (prev_hp >= 0) {
                    WIRE_NODE_TO_M((uint16_t)prev_hp, (uint16_t)prev_hq, h_msg, 0, n_sub);
                }
                for (int s = n_sub; s < 4; s++)
                    if (!qg_con_eq2_sub(sys, h_sleaf0[v], (uint8_t)(2 + (s - n_sub)), h_msg, (uint8_t)s)) return 0;
                /* Wire authenticated `pub_seed[0..15]` (`h_sleaf0[v]` sublanes 2..3) into `h_msg` sublanes 4..5,
                 * and bind public fixed ADRS+TAG (`blk[48..63]`) into sublanes 6..7! */
                if (!qg_con_copy_n(sys, h_sleaf0[v], 2, h_msg, 4, 2)) return 0;
                if (!qg_con_bind_n(sys, h_msg, 6, 2, blk + 48)) return 0;

                if (P->std_grostl256) {
                    for (int s = 0; s < 8; s++) {
                        if (!qg_sys_begin(sys, qg_bytes8_to_gf128(iv_g256 + 8 * s))) return 0;
                        if (!qg_sys_add_one(sys, hp, (uint8_t)s) || !qg_sys_add_one(sys, hq, (uint8_t)s)) return 0;
                        qg_sys_end(sys);
                    }
                }
                if (inputs) {
                    for (int s = n_sub; s < 4; s++)
                        memcpy(blk + 8 * s, wv->pub_seed + 8 * (s - n_sub), 8);
                    memcpy(blk + 32, wv->pub_seed, 16);
                    if (!P->std_grostl256) {
                        memcpy(inputs + (size_t)hp * 64u, blk, 64);
                    } else {
                        for (int b = 0; b < 64; b++) inputs[(size_t)hp * 64u + b] = blk[b] ^ iv_g256[b];
                        memcpy(inputs + (size_t)hq * 64u, blk, 64);
                    }
                    qg_eval_node_hash(P, blk, cur);
                }
                prev_hp = (int)hp; prev_hq = (int)hq;
            }
            ep_hp[i] = prev_hp; ep_hq[i] = prev_hq;
            if (wv) memcpy(q_val[i], cur, (size_t)P->n_bytes);
        }

        /* 4. Endpoint Tree (`P->arity`-ary: 3-ary for 16B-3ary, 2-ary for 16B-2ary / 24B / 32B!)
         *    Note: for 32B (`n_sub == 4`), 2 children occupy sublanes 0..3 and 4..7 (`64 B` exact, fixed-depth tree)! */
        for (int i = 0; i < P->L; i++) { q_hp[i] = ep_hp[i]; q_hq[i] = ep_hq[i]; }
        int head = 0, tail = P->L;
        uint16_t nid = 0;
        while (tail - head > 1) {
            if (p_cur >= p_lim) return 0;
            uint16_t hp = (uint16_t)(p_cur++), hq = 0;
            if (P->std_grostl256) { if (q_cur >= q_lim) return 0; hq = (uint16_t)(q_cur++); }
            uint16_t h_msg = P->std_grostl256 ? hq : hp;
            int rem = tail - head;
            int take = (rem >= P->arity) ? P->arity : rem;
            uint8_t blk[64] = {0};

            if (n_sub == 4) {
                /* 32 B binary merge: child0 [0..31], child1 [32..63] (padded with pub_seed[0..31] if take==1) */
                for (int k = 0; k < 2; k++) {
                    if (k < take) {
                        int sh = q_hp[head], sq = q_hq[head];
                        if (wv) memcpy(blk + 32 * k, q_val[head], 32);
                        head++;
                        if (sh >= 0) WIRE_NODE_TO_M((uint16_t)sh, (uint16_t)sq, h_msg, (uint8_t)(4 * k), 4);
                    } else {
                        if (!qg_con_copy_n(sys, h_sleaf0[v], 2, h_msg, 4, 2)) return 0;
                        if (!qg_con_bind_n(sys, h_msg, 6, 2, pub_zero)) return 0;
                        if (wv) memcpy(blk + 32, wv->pub_seed, 16);
                    }
                }
            } else {
                /* 16 B (3-ary or 2-ary) or 24 B (2-ary): children in [0 .. arity*n_sub - 1], ADRS in [6..7]! */
                for (int k = 0; k < P->arity; k++) {
                    if (k < take) {
                        int sh = q_hp[head], sq = q_hq[head];
                        if (wv) memcpy(blk + k * P->n_bytes, q_val[head], (size_t)P->n_bytes);
                        head++;
                        if (sh >= 0) WIRE_NODE_TO_M((uint16_t)sh, (uint16_t)sq, h_msg, (uint8_t)(k * n_sub), n_sub);
                    } else {
                        if (!qg_con_bind_n(sys, h_msg, (uint8_t)(k * n_sub), n_sub, pub_zero)) return 0;
                    }
                }
                for (int s = P->arity * n_sub; s < 6; s++)
                    if (!qg_con_bind_sub(sys, h_msg, (uint8_t)s, zero8)) return 0;
                uint8_t adrs16[16] = {0};
                uint16_t se16 = (uint16_t)cp->dom.subepoch_id;
                memcpy(adrs16 + 0, &vid, 2); memcpy(adrs16 + 2, &se16, 2); memcpy(adrs16 + 4, &otpk_idx, 4);
                adrs16[8] = QG_TAG_EP_NODE; adrs16[9] = 0; memcpy(adrs16 + 10, &nid, 2);
                if (!qg_con_bind_n(sys, h_msg, 6, 2, adrs16)) return 0;
                memcpy(blk + 48, adrs16, 16);
            }
            if (P->std_grostl256) {
                for (int s = 0; s < 8; s++) {
                    if (!qg_sys_begin(sys, qg_bytes8_to_gf128(iv_g256 + 8 * s))) return 0;
                    if (!qg_sys_add_one(sys, hp, (uint8_t)s) || !qg_sys_add_one(sys, hq, (uint8_t)s)) return 0;
                    qg_sys_end(sys);
                }
            }
            if (inputs) {
                if (!P->std_grostl256) memcpy(inputs + (size_t)hp * 64u, blk, 64);
                else {
                    for (int b = 0; b < 64; b++) inputs[(size_t)hp * 64u + b] = blk[b] ^ iv_g256[b];
                    memcpy(inputs + (size_t)hq * 64u, blk, 64);
                }
                qg_eval_node_hash(P, blk, q_val[tail]);
            }
            q_hp[tail] = (int)hp; q_hq[tail] = (int)hq; tail++; nid++;
        }

        /* 5. Sub-Epoch OTPK Merkle Path (`P->otpk_depth` levels at `otpk_idx = window_offset * 8 + vote_type`!):
         *    Ensures every `(window_offset, vote_type)` uses a PHYSICALLY DISTINCT authenticated WOTS+C key! */
        uint16_t cur_hp = (uint16_t)q_hp[head], cur_hq = (uint16_t)q_hq[head];
        uint8_t  cur_dig[QG_MAX_N];
        if (wv) memcpy(cur_dig, q_val[head], (size_t)P->n_bytes);
        uint32_t idx_rem = otpk_idx;

        for (int lvl = 0; lvl < P->otpk_depth; lvl++) {
            if (p_cur >= p_lim) return 0;
            uint16_t hp = (uint16_t)(p_cur++), hq = 0;
            if (P->std_grostl256) { if (q_cur >= q_lim) return 0; hq = (uint16_t)(q_cur++); }
            uint16_t h_msg = P->std_grostl256 ? hq : hp;
            uint32_t child_pos = idx_rem % (uint32_t)P->arity;
            uint32_t parent_idx = idx_rem / (uint32_t)P->arity;
            uint8_t blk[64] = {0};

            WIRE_NODE_TO_M(cur_hp, cur_hq, h_msg, (uint8_t)(child_pos * n_sub), n_sub);
            if (wv) {
                int sib_i = 0;
                for (int k = 0; k < P->arity; k++) {
                    if (k == (int)child_pos) memcpy(blk + k * P->n_bytes, cur_dig, (size_t)P->n_bytes);
                    else                     memcpy(blk + k * P->n_bytes, wv->otpk_siblings[lvl][sib_i++], (size_t)P->n_bytes);
                }
            }
            if (n_sub < 4) {
                for (int s = P->arity * n_sub; s < 6; s++)
                    if (!qg_con_bind_sub(sys, h_msg, (uint8_t)s, zero8)) return 0;
                uint8_t adrs16[16] = {0};
                uint16_t se16 = (uint16_t)cp->dom.subepoch_id, pid16 = (uint16_t)parent_idx;
                memcpy(adrs16 + 0, &vid, 2); memcpy(adrs16 + 2, &se16, 2);
                adrs16[8] = QG_TAG_OTPK_NODE; adrs16[9] = (uint8_t)lvl; memcpy(adrs16 + 10, &pid16, 2);
                if (!qg_con_bind_n(sys, h_msg, 6, 2, adrs16)) return 0;
                memcpy(blk + 48, adrs16, 16);
            }
            if (P->std_grostl256) {
                for (int s = 0; s < 8; s++) {
                    if (!qg_sys_begin(sys, qg_bytes8_to_gf128(iv_g256 + 8 * s))) return 0;
                    if (!qg_sys_add_one(sys, hp, (uint8_t)s) || !qg_sys_add_one(sys, hq, (uint8_t)s)) return 0;
                    qg_sys_end(sys);
                }
            }
            if (inputs) {
                if (!P->std_grostl256) memcpy(inputs + (size_t)hp * 64u, blk, 64);
                else {
                    for (int b = 0; b < 64; b++) inputs[(size_t)hp * 64u + b] = blk[b] ^ iv_g256[b];
                    memcpy(inputs + (size_t)hq * 64u, blk, 64);
                }
                qg_eval_node_hash(P, blk, cur_dig);
            }
            cur_hp = hp; cur_hq = hq; idx_rem = parent_idx;
        }

        /* 6. Wire authenticated `otpk_root` (`cur_hp/cur_hq` output) into 2nd sponge block `h_sleaf1[v]`!
         *    M1[s] = O0[s] ^ M0[s] ^ otpk_root[s] for s < n_sub;
         *    M1[s] = O0[s] ^ M0[s]                for s >= n_sub (with TAG_STAKE_LEAF1 on s=7)! */
        for (int s = 0; s < 8; s++) {
            uint8_t tag8[8] = {0};
            if (s == 7) tag8[0] = QG_TAG_STAKE_LEAF1;
            gf128_t rhs = qg_bytes8_to_gf128(tag8);
            if (P->std_grostl256 && s < n_sub) rhs = gf128_add(rhs, qg_bytes8_to_gf128(iv_g256 + 8 * s));
            if (!qg_sys_begin(sys, rhs)) return 0;
            if (!qg_sys_add_one(sys, h_sleaf1[v], (uint8_t)s)) return 0;
            if (!qg_sys_add_one(sys, h_sleaf0[v], (uint8_t)(8 + s))) return 0;
            if (!qg_sys_add_one(sys, h_sleaf0[v], (uint8_t)s)) return 0;
            if (s < n_sub) {
                if (!qg_sys_add_one(sys, cur_hp, (uint8_t)(8 + s))) return 0;
                if (P->std_grostl256 && !qg_sys_add_one(sys, cur_hq, (uint8_t)(8 + s))) return 0;
            }
            qg_sys_end(sys);
        }
        if (inputs) {
            uint8_t otpk_pad[32] = {0}, d32[32];
            memcpy(otpk_pad, cur_dig, (size_t)P->n_bytes);
            qg_stake_leaf_sponge((uint32_t)vid, cp->dom.subepoch_id, cp->dom.epoch, wv->stake_u64,
                                 wv->pub_seed, otpk_pad,
                                 inputs + (size_t)h_sleaf0[v] * 64u,
                                 inputs + (size_t)h_sleaf1[v] * 64u, d32);
        }
    }
    #undef WIRE_NODE_TO_M

    /* 7. Deduplicated 2-Block Sponge Binary Merkle Tree from visited validator leaves up to `epoch_stake_root[32]`!
     *    Because `val_ids[0..n_votes-1]` are public, the exact set of visited tree nodes `[1 .. 4095]` is 100% public! */
    int16_t node_out_h[2 * QG_N_VALIDATORS];
    for (int i = 0; i < 2 * QG_N_VALIDATORS; i++) node_out_h[i] = -1;
    for (int v = 0; v < cp->n_votes; v++)
        node_out_h[QG_N_VALIDATORS + cp->val_ids[v]] = (int16_t)h_sleaf1[v];

    for (int lvl = QG_STAKE_DEPTH - 1; lvl >= 0; lvl--) {
        int base = 1 << lvl, cnt = 1 << lvl;
        for (int idx = 0; idx < cnt; idx++) {
            int nid = base + idx;
            int lh = node_out_h[2 * nid], rh = node_out_h[2 * nid + 1];
            if (lh < 0 && rh < 0) continue;
            if (p_cur + 2 > p_lim) return 0;
            uint16_t h0 = (uint16_t)(p_cur++), h1 = (uint16_t)(p_cur++);

            /* Block 0: M0[0..3] = left[0..3] (wired if lh >= 0!), M0[4..6] = 0, M0[7] = [TAG_NODE0, lvl, idx_lo, idx_hi, 0..0] */
            if (lh >= 0) {
                if (!qg_con_copy_n(sys, (uint16_t)lh, 8, h0, 0, 4)) return 0;
            }
            if (!qg_con_bind_sub(sys, h0, 4, zero8) || !qg_con_bind_sub(sys, h0, 5, zero8) || !qg_con_bind_sub(sys, h0, 6, zero8))
                return 0;
            uint8_t nb7[8] = {0}; uint16_t idx16 = (uint16_t)idx;
            nb7[0] = QG_TAG_STAKE_NODE0; nb7[1] = (uint8_t)lvl; memcpy(nb7 + 2, &idx16, 2);
            if (!qg_con_bind_sub(sys, h0, 7, nb7)) return 0;

            /* Block 1: M1[0..3] = O0[0..3] ^ M0[0..3] ^ right[0..3] (wired if rh >= 0; if rh < 0, right is witness sibling!),
             *          M1[4..7] = O0[4..7] ^ M0[4..7] ^ [TAG_NODE1 on s=7]!
             * Wait: if `rh < 0`, `right` is a private Merkle sibling, so `M1[0..3]` is unconstrained witness (holds `st0 ^ sib_R`),
             * while `M1[4..7]` (the 256-bit sponge capacity!) MUST STILL BE WIRED to `O0[4..7] ^ M0[4..7]`!! */
            for (int s = 0; s < 8; s++) {
                if (s < 4 && rh < 0) continue; /* rate absorbs private right sibling */
                uint8_t t8[8] = {0}; if (s == 7) t8[0] = QG_TAG_STAKE_NODE1;
                if (!qg_sys_begin(sys, qg_bytes8_to_gf128(t8))) return 0;
                if (!qg_sys_add_one(sys, h1, (uint8_t)s)) return 0;
                if (!qg_sys_add_one(sys, h0, (uint8_t)(8 + s))) return 0;
                if (!qg_sys_add_one(sys, h0, (uint8_t)s)) return 0;
                if (s < 4 && rh >= 0) {
                    if (!qg_sys_add_one(sys, (uint16_t)rh, (uint8_t)(8 + s))) return 0;
                }
                qg_sys_end(sys);
            }
            if (inputs && ep_wit) {
                uint8_t d32[32];
                qg_stake_node_sponge(ep_wit->stake_tree[2 * nid], ep_wit->stake_tree[2 * nid + 1],
                                     (uint8_t)lvl, (uint16_t)idx,
                                     inputs + (size_t)h0 * 64u, inputs + (size_t)h1 * 64u, d32);
            }
            node_out_h[nid] = (int16_t)h1;
        }
    }
    /* Bind root node `nid = 1` output `O[0..3]` to public 32-byte `cp->epoch_stake_root`! */
    if (node_out_h[1] < 0) return 0;
    if (!qg_con_bind_n(sys, (uint16_t)node_out_h[1], 8, 4, cp->epoch_stake_root)) return 0;

    /* 8. Populate Zero-Overflow 64-Bit Stake Accumulator on rows [QG_HASH_LIMIT .. N_HASHES - 1]! */
    if (!qg_populate_stake_adder_constraints(sys, cp->n_votes, stake_src_h, stake_src_s,
                                             cp->chunk_stake_u64, wit_stakes, inputs))
        return 0;
    return 1;
}

#endif /* QG_WIRING_AND_ADDER_H */
