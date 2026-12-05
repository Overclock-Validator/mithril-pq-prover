#ifndef QG_QROM256_RECURSION_H
#define QG_QROM256_RECURSION_H

/* ============================================================================
 * GF(2^256) QROM-SOUND STANDALONE VERIFIER + SINGLE-PROOF OUTER RECURSION +
 * STREAMING 100ms WAN VOTE-ARRIVAL PIPELINING + ADVERSARIAL RECURSIVE FUZZER
 * ============================================================================ */

#include "qg_qrom256_top.h"

#define QROM256_MAX_REC_CHILDREN 2
#define QROM256_MAX_TREE_NODES   64

static inline gf256_t qrom256_combine_leaf0_pt(
    const gf128_t leaf0_poly[QROM_N_CHUNKS][2][8], int pt_par,
    gf256_t lam, gf256_t lam2, const gf256_t eq_row[1 << LOG_INTERLEAVE]
) {
    static const int r_from_slot[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };
    gf256_t lams[3] = { gf256_one(), lam, lam2 }, acc = gf256_zero();
    for (int c = 0; c < QROM_N_CHUNKS; c++) {
#ifdef QROM_RS17
        gf256_t lm = lams[c];
        int rb = 0;
#else
        gf256_t lm = lams[c >> 1];
        int rb = (c & 1) * 8;
#endif
        for (int s = 0; s < 8; s++)
            acc = gf256_add(acc, gf256_mul_base(gf256_mul(lm, eq_row[rb + r_from_slot[s]]), leaf0_poly[c][pt_par][s]));
    }
    return acc;
}

#ifdef QROM_RS17
/* Authenticate Merkle cap array (`cap_len = 1 << cap_dep` 32B nodes) directly against FS-bound `expected_root[32]`! */
static int qrom256_verify_cap_to_root(const uint8_t (*cap)[32], uint32_t cap_len, const uint8_t expected_root[32]) {
    uint8_t buf_a[512][32] __attribute__((aligned(64)));
    uint8_t buf_b[256][32] __attribute__((aligned(64)));
    if (cap_len == 0 || cap_len > 512 || (cap_len & (cap_len - 1u)) != 0) return 0;
    memcpy(buf_a, cap, (size_t)cap_len * 32u);
    uint32_t cur = cap_len;
    while (cur > 1u) {
        uint32_t nxt = cur >> 1;
        if (nxt >= 4u) {
            for (uint32_t i = 0; i < nxt; i += 4u) qg_parents_4x(&buf_a[2u * i], &buf_b[i]);
        } else {
            for (uint32_t i = 0; i < nxt; i++) qg_parent_32(buf_a[2u * i], buf_a[2u * i + 1u], buf_b[i]);
        }
        memcpy(buf_a, buf_b, (size_t)nxt * 32u);
        cur = nxt;
    }
    return memcmp(buf_a[0], expected_root, 32) == 0;
}
#endif

/* Thread-safe, reentrant GF(2^256) Algebraic Header + Fiat-Shamir Verifier (ZERO writable static globals!) */
static int qrom256_verify_alg_header(
    const qg_lin_sys_t *sys, const uint8_t expected_pub_digest[32],
    const qrom256_hdr_t *hdr, qrom256_derived_chal_t *out_ch, int *err_code
) {
    if (memcmp(hdr->fs_pub_digest, expected_pub_digest, 32) != 0) { *err_code = 1; return 0; }
    if (hdr->n_queries <= 0 || hdr->n_queries > MAX_QUERIES)      { *err_code = 2; return 0; }
    if (hdr->pow_bits < 0 || hdr->pow_bits > 32)                  { *err_code = 2; return 0; }

#ifdef QROM_RS17
    if (!qrom256_verify_cap_to_root(hdr->tree0_cap, QROM_T0_CAP_LEN, hdr->commit_root))  { *err_code = 88; return 0; }
    if (!qrom256_verify_cap_to_root(hdr->fri0_cap,  QROM_F0_CAP_LEN, hdr->fri_roots[0])) { *err_code = 89; return 0; }
    if (!qrom256_verify_cap_to_root(hdr->fri1_cap,  QROM_F1_CAP_LEN, hdr->fri_roots[1])) { *err_code = 89; return 0; }
    if (!qrom256_verify_cap_to_root(hdr->fri2_cap,  QROM_F2_CAP_LEN, hdr->fri_roots[2])) { *err_code = 89; return 0; }
    if (!qrom256_verify_cap_to_root(hdr->fri3_cap,  QROM_F3_CAP_LEN, hdr->fri_roots[3])) { *err_code = 89; return 0; }
#endif

    qrom_fs_t fs; qrom_fs_init(&fs, "QG-QROM256-GROSTL-STARK-V1");
    qrom_fs_absorb(&fs, hdr->fs_pub_digest, 32);
    qrom_fs_absorb(&fs, hdr->commit_root, QROM_DIGEST_BYTES);

    /* 1. GF(2^256) S-Box Zerocheck */
    gf256_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = qrom_fs_squeeze_gf256(&fs, 10u + (uint32_t)k);
    gf256_t gamma = qrom_fs_squeeze_gf256(&fs, 50), gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = gf256_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam_A[r] = gp; gp = gf256_mul(gp, gamma); gam_B[r] = gp; gp = gf256_mul(gp, gamma); }

    gf256_t zc_claim = gf256_zero();
    for (int k = 0; k < LOG_ZC; k++) {
        gf256_t q0 = hdr->zc_q0[k], q2 = hdr->zc_q2[k], q3 = hdr->zc_q3[k];
        gf256_t q1 = gf256_mul(gf256_add(zc_claim, gf256_mul(gf256_add(gf256_one(), r_zc[k]), q0)), gf256_inv(r_zc[k]));
        if (k == 0 && (!gf256_eq(q0, gf256_zero()) || !gf256_eq(q1, gf256_zero()))) { *err_code = 3; return 0; }
        gf256_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[k] = qrom_fs_squeeze_gf256(&fs, 100u + (uint32_t)k);
        zc_claim = (k == 0) ? lagrange3_eval_gf256(q0, q1, q2, q3, z_zc[k], g_w2, g_w3, g_inv6)
                            : lagrange3_eval_gf256(q0, q1, q2, q3, z_zc[k], g_w2_ext, g_w3_ext, g_inv6_ext);
    }
    gf256_t rhs_sb = gf256_zero();
    for (int r = 0; r < N_ROUNDS; r++) {
        gf256_t x = hdr->X_claim[r], y = hdr->Y_claim[r];
        rhs_sb = gf256_add(rhs_sb, gf256_add(gf256_mul(gam_A[r], gf256_add(gf256_mul(gf256_sq(x), y), x)),
                                             gf256_mul(gam_B[r], gf256_add(gf256_mul(x, gf256_sq(y)), y))));
    }
    if (!gf256_eq(zc_claim, rhs_sb)) { *err_code = 4; return 0; }
    qrom_fs_absorb(&fs, hdr->X_claim, sizeof(hdr->X_claim));
    qrom_fs_absorb(&fs, hdr->Y_claim, sizeof(hdr->Y_claim));

    /* 2. GF(2^256) Zero-Overflow Adder + Bitmap Disjointness Zerocheck */
    gf256_t r_add[ADDER_VARS], z_add[ADDER_VARS], add_claim = gf256_zero();
    for (int k = 0; k < ADDER_VARS; k++) r_add[k] = qrom_fs_squeeze_gf256(&fs, 120u + (uint32_t)k);
    gf256_t gam_add = qrom_fs_squeeze_gf256(&fs, 140), gam_add2 = gf256_sq(gam_add);
    for (int k = 0; k < ADDER_VARS; k++) {
        gf256_t q0 = hdr->add_q0[k], q2 = hdr->add_q2[k], q3 = hdr->add_q3[k];
        gf256_t q1 = gf256_mul(gf256_add(add_claim, gf256_mul(gf256_add(gf256_one(), r_add[k]), q0)), gf256_inv(r_add[k]));
        if (k == 0 && (!gf256_eq(q0, gf256_zero()) || !gf256_eq(q1, gf256_zero()))) { *err_code = 5; return 0; }
        gf256_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_add[k] = qrom_fs_squeeze_gf256(&fs, 145u + (uint32_t)k);
        add_claim = lagrange3_eval_gf256(q0, q1, q2, q3, z_add[k], g_w2_ext, g_w3_ext, g_inv6_ext);
    }
    gf256_t i0_ev = gf256_one();
    for (int b = 0; b < 6; b++) i0_ev = gf256_mul(i0_ev, gf256_add(gf256_one(), z_add[b]));
    {
        gf256_t sc = hdr->add_claims[0], ac = hdr->add_claims[1], cc = hdr->add_claims[2], nc = hdr->add_claims[3], pc = hdr->add_claims[4];
        gf256_t e1 = gf256_add(gf256_add(ac, pc), gf256_add(sc, cc));
        gf256_t e2 = gf256_add(nc, gf256_add(gf256_mul(pc, sc), gf256_mul(cc, gf256_add(pc, sc))));
        gf256_t exp_add = gf256_add(e1, gf256_add(gf256_mul(gam_add, e2), gf256_mul(gam_add2, gf256_mul(i0_ev, cc))));
        if (!gf256_eq(add_claim, exp_add)) { *err_code = 6; return 0; }
    }
    qrom_fs_absorb(&fs, hdr->add_claims, sizeof(hdr->add_claims));

    /* 3. Stage 3B 16-Sublane Multilinear Check over GF(2^256) (Heap-scoped scratch -> 100% reentrant!) */
    gf256_t r_wire[QG_LOG_CONSTRAINTS];
    for (int k = 0; k < QG_LOG_CONSTRAINTS; k++) r_wire[k] = qrom_fs_squeeze_gf256(&fs, 160u + (uint32_t)k);
    int l_act = 1; while ((1u << l_act) < sys->n_con) l_act++;
    gf256_t *w_con = (gf256_t *)malloc((size_t)(1u << l_act) * sizeof(gf256_t));
    if (!w_con) { *err_code = -99; return 0; }
    gf256_build_eq_table_lsb(r_wire, l_act, w_con);
    gf256_t top_sc = gf256_one();
    for (int k = l_act; k < QG_LOG_CONSTRAINTS; k++) top_sc = gf256_mul(top_sc, gf256_add(gf256_one(), r_wire[k]));
    if (!gf256_eq(top_sc, gf256_one()))
        for (uint32_t j = 0; j < sys->n_con; j++) w_con[j] = gf256_mul(w_con[j], top_sc);

    gf256_t y_pub = gf256_zero();
    for (uint32_t j = 0; j < sys->n_con; j++)
        if (sys->rhs[j].w[0] | sys->rhs[j].w[1] | sys->rhs[j].w[2] | sys->rhs[j].w[3])
            y_pub = gf256_add(y_pub, gf256_mul_base(w_con[j], sys->rhs[j]));

    gf256_t ww_claim = y_pub, z_w[LOG_HASHES];
    for (int r = 0; r < LOG_HASHES; r++) {
        gf256_t s0 = hdr->ww_s0[r], s1 = hdr->ww_s1[r], s2 = hdr->ww_s2[r];
        if (!gf256_eq(gf256_add(s0, s1), ww_claim)) { free(w_con); *err_code = 10 + r; return 0; }
        gf256_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_w[r] = qrom_fs_squeeze_gf256(&fs, 180u + (uint32_t)r);
        ww_claim = gf256_add(s0, gf256_add(gf256_mul(z_w[r], gf256_add(gf256_add(s0, s1), s2)), gf256_mul(gf256_sq(z_w[r]), s2)));
    }
    gf256_t *eq_zw = (gf256_t *)malloc((size_t)N_HASHES * sizeof(gf256_t));
    if (!eq_zw) { free(w_con); *err_code = -99; return 0; }
    gf256_build_eq_table_lsb(z_w, LOG_HASHES, eq_zw);
    gf256_t c_sub[16]; memset(c_sub, 0, sizeof(c_sub));
    for (uint32_t j = 0; j < sys->n_con; j++) {
        gf256_t wc = w_con[j];
        for (uint32_t t = sys->con_off[j]; t < sys->con_off[j + 1]; t++) {
            const qg_term_t *tm = &sys->terms[t];
            gf256_t cw = tm->is_one ? wc : gf256_mul_base(wc, tm->coef);
            c_sub[tm->stream] = gf256_add(c_sub[tm->stream], gf256_mul(cw, eq_zw[tm->h]));
        }
    }
    free(eq_zw);
    free(w_con);
    gf256_t ww_rhs = gf256_zero();
    for (int l = 0; l < 8; l++) {
        ww_rhs = gf256_add(ww_rhs, gf256_mul(c_sub[l],     hdr->M_sub_claim[l]));
        ww_rhs = gf256_add(ww_rhs, gf256_mul(c_sub[8 + l], hdr->O_sub_claim[l]));
    }
    if (!gf256_eq(ww_claim, ww_rhs)) { *err_code = 30; return 0; }
    qrom_fs_absorb(&fs, hdr->M_sub_claim, sizeof(hdr->M_sub_claim));
    qrom_fs_absorb(&fs, hdr->O_sub_claim, sizeof(hdr->O_sub_claim));

    /* 4. Stage 4 Ring-Switching + 256-Round Moore-Frobenius Verifier */
    gf256_t eta = qrom_fs_squeeze_gf256(&fs, 200), rho = qrom_fs_squeeze_gf256(&fs, 201), xi = qrom_fs_squeeze_gf256(&fs, 202);
    gf256_t a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix_p[64], W_mix_q[64], eq_hi_tab[N_HH];
    static const int p_sh[8] = {0,1,2,3,4,5,6,7}, q_sh[8] = {1,3,5,7,0,2,4,6};
    compute_wiring_coeffs_gf256(eta, a_st, d_st, eta_pow);
    gf256_build_eq_table_lsb(z_zc, LOG_CELLS, eq_c);
    compute_grostl_wmix_gf256(eq_c, p_sh, W_mix_p);
    compute_grostl_wmix_gf256(eq_c, q_sh, W_mix_q);
    gf256_build_eq_table_lsb(z_zc + LOG_CELLS + 7, LOG_HH, eq_hi_tab);

    gf256_t S_q = gf256_zero();
    if (sys->has_q512) for (int hh = sys->B_q_start; hh < (int)(N_HH - 2); hh++) S_q = gf256_add(S_q, eq_hi_tab[hh]);
    gf256_t S_p = gf256_add(gf256_one(), S_q);

    gf256_t y_batch_A = gf256_mul_base(eta_pow[20], g_iota_0xa5);
    for (int r = 0; r < N_ROUNDS; r++) {
        gf256_t rcp = gf256_zero(), rcq = gf256_zero();
        for (int col = 0; col < 8; col++) {
            rcp = gf256_add(rcp, gf256_mul_base(eq_c[8 * col], iota8_gf128((uint8_t)((col << 4) ^ r))));
            for (int k = 0; k < 7; k++) rcq = gf256_add(rcq, gf256_mul_base(eq_c[8 * col + k], iota8_gf128(0xFFu)));
            rcq = gf256_add(rcq, gf256_mul_base(eq_c[8 * col + 7], iota8_gf128((uint8_t)(0xFFu ^ (col << 4) ^ r))));
        }
        gf256_t x_adj = gf256_add(hdr->X_claim[r], gf256_add(gf256_mul(S_p, rcp), gf256_mul(S_q, rcq)));
        if (r > 0) x_adj = gf256_add(x_adj, gf256_from_gf128(g_iota_0xa5));
        y_batch_A = gf256_add(y_batch_A, gf256_add(gf256_mul(eta_pow[r], x_adj), gf256_mul(eta_pow[10 + r], hdr->Y_claim[r])));
    }
    gf256_t rho_pow[16]; rho_pow[0] = gf256_one();
    for (int k = 1; k < 16; k++) rho_pow[k] = gf256_mul(rho_pow[k - 1], rho);
    gf256_t y_batch_B = gf256_zero(), xi_pow[5], y_batch_C = gf256_zero();
    for (int l = 0; l < 8; l++)
        y_batch_B = gf256_add(y_batch_B, gf256_add(gf256_mul(rho_pow[l], hdr->M_sub_claim[l]), gf256_mul(rho_pow[8 + l], hdr->O_sub_claim[l])));
    xi_pow[0] = gf256_one();
    for (int k = 1; k < 5; k++) xi_pow[k] = gf256_mul(xi_pow[k - 1], xi);
    for (int k = 0; k < 5; k++) y_batch_C = gf256_add(y_batch_C, gf256_mul(xi_pow[k], hdr->add_claims[k]));

    gf256_t eq_lo_A[128], eq_lo_B[128], eq_lo_C[128], chk_A = gf256_zero(), chk_B = gf256_zero(), chk_C = gf256_zero();
    gf256_build_eq_table_lsb(z_zc + LOG_CELLS, 7, eq_lo_A);
    gf256_build_eq_table_lsb(z_w,              7, eq_lo_B);
    gf256_build_eq_table_lsb(z_add + 6,        7, eq_lo_C);
    for (int u = 0; u < 128; u++) {
        chk_A = gf256_add(chk_A, gf256_mul(hdr->s_partial_A[u], eq_lo_A[u]));
        chk_B = gf256_add(chk_B, gf256_mul(hdr->s_partial_B[u], eq_lo_B[u]));
        chk_C = gf256_add(chk_C, gf256_mul(hdr->s_partial_C[u], eq_lo_C[u]));
    }
    if (!gf256_eq(chk_A, y_batch_A) || !gf256_eq(chk_B, y_batch_B) || !gf256_eq(chk_C, y_batch_C)) { *err_code = 31; return 0; }

    qrom_fs_absorb(&fs, hdr->s_partial_A, sizeof(hdr->s_partial_A));
    qrom_fs_absorb(&fs, hdr->s_partial_B, sizeof(hdr->s_partial_B));
    qrom_fs_absorb(&fs, hdr->s_partial_C, sizeof(hdr->s_partial_C));
    gf256_t alpha = qrom_fs_squeeze_gf256(&fs, 210), mu = qrom_fs_squeeze_gf256(&fs, 211), mu2 = gf256_sq(mu);

    gf256_t q_w[256];
    build_frob256_vpshufb(alpha, q_w, NULL);
    gf256_t y_rs_A = gf256_zero(), y_rs_B = gf256_zero(), y_rs_C = gf256_zero();
    for (int w = 0; w < 256; w++) {
        gf128_t sa = gf128_zero(), sb = gf128_zero(), sc = gf128_zero();
        int is_hi = (w >= 128), bit = w & 127;
        for (int u = 0; u < 128; u++) {
            uint32_t wa = is_hi ? hdr->s_partial_A[u].hi.w[bit >> 5] : hdr->s_partial_A[u].lo.w[bit >> 5];
            uint32_t wb = is_hi ? hdr->s_partial_B[u].hi.w[bit >> 5] : hdr->s_partial_B[u].lo.w[bit >> 5];
            uint32_t wc = is_hi ? hdr->s_partial_C[u].hi.w[bit >> 5] : hdr->s_partial_C[u].lo.w[bit >> 5];
            if ((wa >> (bit & 31)) & 1u) sa = gf128_add(sa, g_beta[u]);
            if ((wb >> (bit & 31)) & 1u) sb = gf128_add(sb, g_beta[u]);
            if ((wc >> (bit & 31)) & 1u) sc = gf128_add(sc, g_beta[u]);
        }
        y_rs_A = gf256_add(y_rs_A, gf256_mul_base(q_w[w], sa));
        y_rs_B = gf256_add(y_rs_B, gf256_mul_base(q_w[w], sb));
        y_rs_C = gf256_add(y_rs_C, gf256_mul_base(q_w[w], sc));
    }
    gf256_t wclaim = gf256_add(y_rs_A, gf256_add(gf256_mul(mu, y_rs_B), gf256_mul(mu2, y_rs_C)));
    gf256_t z_open[LOG_OUTER];
    for (int r = 0; r < LOG_OUTER; r++) {
        gf256_t s0 = hdr->wsc_s0[r], s1 = hdr->wsc_s1[r], s2 = hdr->wsc_s2[r];
        if (!gf256_eq(gf256_add(s0, s1), wclaim)) { *err_code = 40 + r; return 0; }
        gf256_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_open[r] = qrom_fs_squeeze_gf256(&fs, 300u + (uint32_t)r);
        wclaim = gf256_add(s0, gf256_add(gf256_mul(z_open[r], gf256_add(gf256_add(s0, s1), s2)), gf256_mul(gf256_sq(z_open[r]), s2)));
    }

    /* Succinct 256-Round Frobenius Evaluation of E_eval[0..2] */
    gf256_t eq_zb[8], eq_zc[64], eq_zs[4], eq_zh[N_HH], c_frob[256];
    gf256_build_eq_table_lsb(z_open + 0,  3, eq_zb);
    gf256_build_eq_table_lsb(z_open + 3,  6, eq_zc);
    gf256_build_eq_table_lsb(z_open + 9,  2, eq_zs);
    gf256_build_eq_table_lsb(z_open + 11, LOG_HH, eq_zh);
    c_frob[0] = gf256_one();
    for (int k = 1; k < 256; k++) c_frob[k] = gf256_mul(c_frob[k - 1], alpha);

    gf256_t a_cur[12], d_cur[12], wmp_cur[64], wmq_cur[64], zc_cur[6], zh_cur[LOG_HH], zwh_cur[LOG_HH], rho_cur[16], xi_cur[5], eq_zi_cur[64], zv7_cur = z_add[13];
    gf128_t b1_cur[8], b2_cur[8], e_poly_cur[64];
    memcpy(a_cur, a_st, sizeof(a_cur)); memcpy(d_cur, d_st, sizeof(d_cur));
    memcpy(wmp_cur, W_mix_p, sizeof(wmp_cur)); memcpy(wmq_cur, W_mix_q, sizeof(wmq_cur));
    memcpy(zc_cur, z_zc, 6 * sizeof(gf256_t));
    memcpy(zh_cur, z_zc + LOG_CELLS + 7, sizeof(zh_cur)); memcpy(zwh_cur, z_w + 7, sizeof(zwh_cur));
    memcpy(rho_cur, rho_pow, sizeof(rho_cur)); memcpy(xi_cur, xi_pow, sizeof(xi_cur));
    gf256_build_eq_table_lsb(z_add, 6, eq_zi_cur);
    for (int b = 0; b < 8; b++) { b1_cur[b] = IOTA16_BASIS[b]; b2_cur[b] = g_omega_tilde[b]; }
    for (int i = 0; i < 64; i++) { gf128_t e = gf128_zero(); e.w[i >> 5] = 1u << (i & 31); e_poly_cur[i] = e; }

    gf256_t E_eval_A[N_POLYS] = {0}, E_eval_B0 = gf256_zero(), E_eval_B2 = gf256_zero(), E_eval_C0 = gf256_zero();
    for (int k = 0; k < 256; k++) {
        gf256_t eq_hh_p = gf256_zero(), eq_hh_q = gf256_zero();
        if (!sys->has_q512) {
            eq_hh_p = gf256_one();
            for (int j = 0; j < LOG_HH; j++) eq_hh_p = gf256_mul(eq_hh_p, gf256_add(gf256_one(), gf256_add(zh_cur[j], z_open[11 + j])));
        } else {
            gf256_t eq_zhk[N_HH]; gf256_build_eq_table_lsb(zh_cur, LOG_HH, eq_zhk);
            for (uint32_t hh = 0; hh < N_HH; hh++) {
                gf256_t prod = gf256_mul(eq_zhk[hh], eq_zh[hh]);
                if ((int)hh >= sys->B_q_start && (int)hh < (int)(N_HH - 2)) eq_hh_q = gf256_add(eq_hh_q, prod);
                else eq_hh_p = gf256_add(eq_hh_p, prod);
            }
        }
        gf256_t C1 = gf256_one(), C2p = gf256_zero(), C2q = gf256_zero(), B1 = gf256_zero(), B2 = gf256_zero();
        for (int j = 0; j < 6; j++) C1 = gf256_mul(C1, gf256_add(gf256_one(), gf256_add(zc_cur[j], z_open[3 + j])));
        for (int c = 0; c < 64; c++) {
            C2p = gf256_add(C2p, gf256_mul(eq_zc[c], wmp_cur[c]));
            if (sys->has_q512) C2q = gf256_add(C2q, gf256_mul(eq_zc[c], wmq_cur[c]));
        }
        for (int b = 0; b < 8; b++)  { B1 = gf256_add(B1, gf256_mul_base(eq_zb[b], b1_cur[b])); B2 = gf256_add(B2, gf256_mul_base(eq_zb[b], b2_cur[b])); }
        gf256_t BC1 = gf256_mul(c_frob[k], gf256_mul(gf256_add(eq_hh_p, eq_hh_q), gf256_mul(B1, C1)));
        gf256_t C2_comb = sys->has_q512 ? gf256_add(gf256_mul(eq_hh_p, C2p), gf256_mul(eq_hh_q, C2q)) : gf256_mul(eq_hh_p, C2p);
        gf256_t BC2 = gf256_mul(c_frob[k], gf256_mul(B2, C2_comb));
        for (int m = 0; m < N_POLYS; m++) {
            gf256_t Am = gf256_zero(), Dm = gf256_zero();
            for (int s = 0; s < 4; s++) { Am = gf256_add(Am, gf256_mul(eq_zs[s], a_cur[4*m+s])); Dm = gf256_add(Dm, gf256_mul(eq_zs[s], d_cur[4*m+s])); }
            E_eval_A[m] = gf256_add(E_eval_A[m], gf256_add(gf256_mul(Am, BC1), gf256_mul(Dm, BC2)));
        }
        gf256_t eq_wh = gf256_one(), sum_m = gf256_zero(), sum_o = gf256_zero();
        for (int j = 0; j < LOG_HH; j++) eq_wh = gf256_mul(eq_wh, gf256_add(gf256_one(), gf256_add(zwh_cur[j], z_open[11 + j])));
        gf256_t bsum[8];
        for (int by = 0; by < 8; by++) {
            gf256_t bs = gf256_zero();
            for (int b = 0; b < 8; b++) bs = gf256_add(bs, gf256_mul_base(eq_zb[b], e_poly_cur[8 * by + b]));
            bsum[by] = bs;
        }
        for (int sub = 0; sub < 8; sub++) {
            gf256_t inner = gf256_zero();
            for (int by = 0; by < 8; by++) inner = gf256_add(inner, gf256_mul(eq_zc[8 * sub + by], bsum[by]));
            sum_m = gf256_add(sum_m, gf256_mul(rho_cur[sub], inner)); sum_o = gf256_add(sum_o, gf256_mul(rho_cur[8 + sub], inner));
        }
        gf256_t cwh = gf256_mul(c_frob[k], eq_wh);
        E_eval_B0 = gf256_add(E_eval_B0, gf256_mul(cwh, gf256_mul(eq_zs[0], sum_m)));
        E_eval_B2 = gf256_add(E_eval_B2, gf256_mul(cwh, gf256_mul(eq_zs[3], sum_o)));

        gf256_t eh_c = gf256_add(gf256_mul(gf256_add(gf256_one(), zv7_cur), eq_zh[N_HH - 2]), gf256_mul(zv7_cur, eq_zh[N_HH - 1]));
        gf256_t s0 = gf256_zero(), s1 = gf256_zero(), s2 = gf256_zero(), s3 = gf256_zero(), s4 = gf256_zero();
        for (int c = 0; c < 8; c++) {
            gf256_t bt = gf256_zero(), bprev = gf256_zero();
            for (int b = 0; b < 8; b++) {
                int i = (c << 3) | b;
                bt = gf256_add(bt, gf256_mul(eq_zb[b], eq_zi_cur[i]));
                if (i > 0) bprev = gf256_add(bprev, gf256_mul(eq_zb[b], eq_zi_cur[i - 1]));
            }
            s0 = gf256_add(s0, gf256_mul(eq_zc[ 0 + c], bt));
            s1 = gf256_add(s1, gf256_mul(eq_zc[ 8 + c], bt));
            s2 = gf256_add(s2, gf256_mul(eq_zc[16 + c], bt));
            s3 = gf256_add(s3, gf256_mul(eq_zc[16 + c], bprev));
            s4 = gf256_add(s4, gf256_mul(eq_zc[24 + c], bt));
        }
        gf256_t sum_c = gf256_add(gf256_add(gf256_mul(xi_cur[0], s0), gf256_mul(xi_cur[1], s1)),
                                  gf256_add(gf256_add(gf256_mul(xi_cur[2], s2), gf256_mul(xi_cur[3], s3)), gf256_mul(xi_cur[4], s4)));
        E_eval_C0 = gf256_add(E_eval_C0, gf256_mul(c_frob[k], gf256_mul(eh_c, gf256_mul(eq_zs[0], sum_c))));

        for (int i = 0; i < 12; i++) { a_cur[i] = gf256_sq(a_cur[i]); d_cur[i] = gf256_sq(d_cur[i]); }
        for (int i = 0; i < 8; i++)  { b1_cur[i] = gf128_sq(b1_cur[i]); b2_cur[i] = gf128_sq(b2_cur[i]); }
        for (int i = 0; i < 64; i++) {
            wmp_cur[i] = gf256_sq(wmp_cur[i]);
            if (sys->has_q512) wmq_cur[i] = gf256_sq(wmq_cur[i]);
            e_poly_cur[i] = gf128_sq(e_poly_cur[i]);
            eq_zi_cur[i] = gf256_sq(eq_zi_cur[i]);
        }
        for (int i = 0; i < 6; i++)  zc_cur[i] = gf256_sq(zc_cur[i]);
        for (int i = 0; i < LOG_HH; i++) { zh_cur[i] = gf256_sq(zh_cur[i]); zwh_cur[i] = gf256_sq(zwh_cur[i]); }
        for (int i = 0; i < 16; i++) rho_cur[i] = gf256_sq(rho_cur[i]);
        for (int i = 0; i < 5; i++)  xi_cur[i] = gf256_sq(xi_cur[i]);
        zv7_cur = gf256_sq(zv7_cur);
    }
    gf256_t E0 = gf256_add(E_eval_A[0], gf256_add(gf256_mul(mu, E_eval_B0), gf256_mul(mu2, E_eval_C0)));
    gf256_t E1 = E_eval_A[1], E2 = gf256_add(E_eval_A[2], gf256_mul(mu, E_eval_B2));
    gf256_t w_rhs = gf256_add(gf256_mul(hdr->t_claim[0], E0), gf256_add(gf256_mul(hdr->t_claim[1], E1), gf256_mul(hdr->t_claim[2], E2)));
    if (!gf256_eq(wclaim, w_rhs)) { *err_code = 60; return 0; }

    /* 5. Coupled GF(2^256) FRI + PoW + Query Index Derivation */
    qrom_fs_absorb(&fs, hdr->t_claim, sizeof(hdr->t_claim));
    gf256_t lam = qrom_fs_squeeze_gf256(&fs, 400), lam2 = gf256_sq(lam);
    gf256_t fclaim = gf256_add(hdr->t_claim[0], gf256_add(gf256_mul(lam, hdr->t_claim[1]), gf256_mul(lam2, hdr->t_claim[2])));
    gf256_t z_fri[LOG_K];
    int fri_r = 0;
    for (int i = 0; i < LOG_K; i++) {
        gf256_t s0 = hdr->fsc_s0[i], s1 = hdr->fsc_s1[i], s2 = hdr->fsc_s2[i];
        if (!gf256_eq(gf256_add(s0, s1), fclaim)) { *err_code = 70 + i; return 0; }
        gf256_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_fri[i] = qrom_fs_squeeze_gf256(&fs, 500u + (uint32_t)i);
        fclaim = gf256_add(s0, gf256_add(gf256_mul(z_fri[i], gf256_add(gf256_add(s0, s1), s2)), gf256_mul(gf256_sq(z_fri[i]), s2)));
        if ((i % 2 == 0) && fri_r < FRI_COMMIT_ROUNDS) qrom_fs_absorb(&fs, hdr->fri_roots[fri_r++], QROM_DIGEST_BYTES);
    }
    qrom_fs_absorb(&fs, hdr->F9, sizeof(hdr->F9));

    gf256_t f_cur[N_F9]; memcpy(f_cur, hdr->F9, sizeof(f_cur));
    uint32_t clen = N_F9;
    for (int ri = 9; ri < LOG_K; ri++) {
        clen >>= 1;
        for (uint32_t m = 0; m < clen; m++) f_cur[m] = fri_fold_pair_gf256(f_cur[2 * m], f_cur[2 * m + 1], ri, m, z_fri[ri]);
    }
    gf256_t c_final = f_cur[0];
    for (uint32_t k = 1; k < (1u << LOG_RATE); k++) if (!gf256_eq(f_cur[k], c_final)) { *err_code = 85; return 0; }

    gf256_t eq_col = gf256_one();
    for (int i = 0; i < LOG_K; i++) eq_col = gf256_mul(eq_col, gf256_add(gf256_one(), gf256_add(z_open[LOG_INTERLEAVE + i], z_fri[i])));
    if (!gf256_eq(fclaim, gf256_mul(c_final, eq_col))) { *err_code = 86; return 0; }

    uint8_t pow_rate[32]; memcpy(pow_rate, fs.st, 32);
    if (hdr->pow_bits > 0) {
        if (!qg_verify_pow(pow_rate, hdr->pow_nonce, hdr->pow_bits)) { *err_code = 87; return 0; }
        qrom_fs_absorb(&fs, &hdr->pow_nonce, sizeof(uint64_t));
    }

    if (out_ch) {
        out_ch->lam  = lam;
        out_ch->lam2 = lam2;
        gf256_build_eq_table_lsb(z_open, LOG_INTERLEAVE, out_ch->eq_row);
        memcpy(out_ch->z_fri, z_fri, sizeof(z_fri));
        memcpy(out_ch->pow_fs_rate, pow_rate, 32);
        for (int q = 0; q < hdr->n_queries; q++)
            out_ch->query_indices[q] = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
    }
    *err_code = 0;
    return 1;
}

static int qrom256_stark_verify_full(
    const qg_lin_sys_t *sys, const uint8_t expected_pub_digest[32],
    const qrom256_proof_t *pf, int *err_code
) {
    qrom256_derived_chal_t ch;
    if (!qrom256_verify_alg_header(sys, expected_pub_digest, &pf->hdr, &ch, err_code)) return 0;

    const qrom256_hdr_t *hdr = &pf->hdr;
    for (int q = 0; q < hdr->n_queries; q++) {
        uint32_t idx = ch.query_indices[q];
        const qrom256_query_t *qr = &pf->queries[q];
        if (qr->leaf_idx0 != idx) { *err_code = 90; return 0; }
        uint8_t lh[QROM_DIGEST_BYTES]; qrom256_hash_leaf0_poly(qr->leaf0_poly, lh);
        if (!qrom256_verify_merkle(lh, idx, qr->path0, LOG_RS - 1, hdr->commit_root)) { *err_code = 91; return 0; }

        gf256_t f0_ev = qrom256_combine_leaf0_pt(qr->leaf0_poly, 0, ch.lam, ch.lam2, ch.eq_row);
        gf256_t f0_od = qrom256_combine_leaf0_pt(qr->leaf0_poly, 1, ch.lam, ch.lam2, ch.eq_row);
        gf256_t cur_v = fri_fold_pair_gf256(f0_ev, f0_od, 0, idx, ch.z_fri[0]);
        uint32_t cur_i = idx;
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = cur_i >> 2, pos = cur_i & 3u;
            uint8_t flh[QROM_DIGEST_BYTES]; qrom256_hash_fri_leaf(qr->fri_leaf[r], flh);
            if (!qrom256_verify_merkle(flh, grp, qr->fri_path[r], FRI_DEPTH[r], hdr->fri_roots[r])) { *err_code = 92 + r; return 0; }
            if (!gf256_eq(qr->fri_leaf[r][pos], cur_v)) { *err_code = 96 + r; return 0; }
            int ri1 = 2 * r + 1, ri2 = 2 * r + 2;
            gf256_t m0 = fri_fold_pair_gf256(qr->fri_leaf[r][0], qr->fri_leaf[r][1], ri1, 2 * grp + 0, ch.z_fri[ri1]);
            gf256_t m1 = fri_fold_pair_gf256(qr->fri_leaf[r][2], qr->fri_leaf[r][3], ri1, 2 * grp + 1, ch.z_fri[ri1]);
            cur_v = fri_fold_pair_gf256(m0, m1, ri2, grp, ch.z_fri[ri2]);
            cur_i = grp;
        }
        if (!gf256_eq(cur_v, hdr->F9[cur_i])) { *err_code = 100; return 0; }
    }
    *err_code = 0;
    return 1;
}

static size_t qrom256_proof_wire_bytes(const qrom256_proof_t *pf) {
    size_t q_b = 4u + sizeof(gf128_t) * QROM_N_CHUNKS * 16u + (LOG_RS - 1) * QROM_DIGEST_BYTES
               + FRI_COMMIT_ROUNDS * 4u * sizeof(gf256_t)
               + (size_t)(FRI_DEPTH[0] + FRI_DEPTH[1] + FRI_DEPTH[2] + FRI_DEPTH[3]) * QROM_DIGEST_BYTES;
    return sizeof(qrom256_hdr_t) + (size_t)pf->hdr.n_queries * q_b;
}

/* ==================== CAT1-256F SINGLE-PROOF OUTER RECURSION + WAN PIPELINING ==================== */
#ifdef QROM_RS17

typedef struct {
    int           n_children;
    qrom256_hdr_t child_hdrs[QROM256_MAX_REC_CHILDREN];
    uint64_t      child_stakes[QROM256_MAX_REC_CHILDREN];
    uint64_t      child_bitmaps[QROM256_MAX_REC_CHILDREN][32];
    uint64_t      parent_stake_u64;
    uint64_t      parent_bitmap[32];
} qrom256_rec_pub_t;

/* Canonical LE Public-Input Encoders (Fixes ChatGPT Finding #7: ZERO struct pointers or padding!) */
static inline void qrom256_hash_chunk_pub(const qg_chunk_pub_t *cp, const uint64_t chunk_bmap[32], uint8_t out32[32]) {
    uint8_t buf[128 + QG_MAX_CHUNK_VOTES * 6 + 256];
    size_t off = 0;
    qg_encode_domain_ctx_le(&cp->dom, buf + off); off += 78;
    buf[off++] = cp->prof.profile_id;
    buf[off++] = (uint8_t)cp->prof.n_bytes;
    qg_put_u16_le(buf + off, (uint16_t)cp->prof.W); off += 2;
    qg_put_u16_le(buf + off, (uint16_t)cp->prof.L); off += 2;
    qg_put_u16_le(buf + off, (uint16_t)cp->prof.S); off += 2;
    buf[off++] = (uint8_t)cp->prof.arity;
    buf[off++] = (uint8_t)cp->prof.otpk_depth;
    buf[off++] = (uint8_t)cp->prof.in_pkt_path;
    buf[off++] = (uint8_t)cp->prof.std_grostl256;
    memcpy(buf + off, cp->epoch_stake_root, 32); off += 32;
    qg_put_u32_le(buf + off, (uint32_t)cp->n_votes); off += 4;
    qg_put_u64_le(buf + off, cp->chunk_stake_u64); off += 8;
    int nv = (cp->n_votes > 0 && cp->n_votes <= QG_MAX_CHUNK_VOTES) ? cp->n_votes : 0;
    for (int i = 0; i < nv; i++) {
        qg_put_u16_le(buf + off, cp->val_ids[i]); off += 2;
        qg_put_u32_le(buf + off, cp->nonces[i]);  off += 4;
    }
    for (int w = 0; w < 32; w++) {
        qg_put_u64_le(buf + off, chunk_bmap[w]); off += 8;
    }
    qrom_fs_t sp; qrom_fs_init(&sp, "QG-QROM256-CHUNK-PUB-V3");
    qrom_fs_absorb(&sp, buf, off);
    memcpy(out32, sp.st, 32);
}

static inline void qrom256_absorb_hdr_le(qrom_fs_t *sp, const qrom256_hdr_t *h) {
    qrom_fs_absorb(sp, h->fs_pub_digest, 32);
    qrom_fs_absorb(sp, h->commit_root, 32);
    uint8_t meta[16];
    qg_put_u32_le(meta + 0, (uint32_t)h->n_queries);
    qg_put_u32_le(meta + 4, (uint32_t)h->pow_bits);
    qg_put_u64_le(meta + 8, h->pow_nonce);
    qrom_fs_absorb(sp, meta, 16);
    qrom_fs_absorb(sp, h->zc_q0, sizeof(h->zc_q0)); qrom_fs_absorb(sp, h->zc_q2, sizeof(h->zc_q2)); qrom_fs_absorb(sp, h->zc_q3, sizeof(h->zc_q3));
    qrom_fs_absorb(sp, h->X_claim, sizeof(h->X_claim)); qrom_fs_absorb(sp, h->Y_claim, sizeof(h->Y_claim));
    qrom_fs_absorb(sp, h->add_q0, sizeof(h->add_q0)); qrom_fs_absorb(sp, h->add_q2, sizeof(h->add_q2)); qrom_fs_absorb(sp, h->add_q3, sizeof(h->add_q3));
    qrom_fs_absorb(sp, h->add_claims, sizeof(h->add_claims));
    qrom_fs_absorb(sp, h->ww_s0, sizeof(h->ww_s0)); qrom_fs_absorb(sp, h->ww_s1, sizeof(h->ww_s1)); qrom_fs_absorb(sp, h->ww_s2, sizeof(h->ww_s2));
    qrom_fs_absorb(sp, h->M_sub_claim, sizeof(h->M_sub_claim)); qrom_fs_absorb(sp, h->O_sub_claim, sizeof(h->O_sub_claim));
    qrom_fs_absorb(sp, h->s_partial_A, sizeof(h->s_partial_A)); qrom_fs_absorb(sp, h->s_partial_B, sizeof(h->s_partial_B)); qrom_fs_absorb(sp, h->s_partial_C, sizeof(h->s_partial_C));
    qrom_fs_absorb(sp, h->wsc_s0, sizeof(h->wsc_s0)); qrom_fs_absorb(sp, h->wsc_s1, sizeof(h->wsc_s1)); qrom_fs_absorb(sp, h->wsc_s2, sizeof(h->wsc_s2));
    qrom_fs_absorb(sp, h->t_claim, sizeof(h->t_claim));
    qrom_fs_absorb(sp, h->fsc_s0, sizeof(h->fsc_s0)); qrom_fs_absorb(sp, h->fsc_s1, sizeof(h->fsc_s1)); qrom_fs_absorb(sp, h->fsc_s2, sizeof(h->fsc_s2));
    qrom_fs_absorb(sp, h->fri_roots, sizeof(h->fri_roots));
    qrom_fs_absorb(sp, h->F9, sizeof(h->F9));
    qrom_fs_absorb(sp, h->tree0_cap, sizeof(h->tree0_cap));
    qrom_fs_absorb(sp, h->fri0_cap,  sizeof(h->fri0_cap));
    qrom_fs_absorb(sp, h->fri1_cap,  sizeof(h->fri1_cap));
    qrom_fs_absorb(sp, h->fri2_cap,  sizeof(h->fri2_cap));
    qrom_fs_absorb(sp, h->fri3_cap,  sizeof(h->fri3_cap));
}

static inline void qrom256_hash_rec_pub(const qrom256_rec_pub_t *rp, uint8_t out32[32]) {
    qrom_fs_t sp; qrom_fs_init(&sp, "QG-QROM256-REC-PUB-V3");
    uint8_t top[12 + 256];
    qg_put_u32_le(top + 0, (uint32_t)rp->n_children);
    qg_put_u64_le(top + 4, rp->parent_stake_u64);
    for (int w = 0; w < 32; w++) qg_put_u64_le(top + 12 + 8 * w, rp->parent_bitmap[w]);
    qrom_fs_absorb(&sp, top, sizeof(top));
    int nc = (rp->n_children > 0 && rp->n_children <= QROM256_MAX_REC_CHILDREN) ? rp->n_children : 0;
    for (int k = 0; k < nc; k++) {
        uint8_t cb[8 + 256];
        qg_put_u64_le(cb + 0, rp->child_stakes[k]);
        for (int w = 0; w < 32; w++) qg_put_u64_le(cb + 8 + 8 * w, rp->child_bitmaps[k][w]);
        qrom_fs_absorb(&sp, cb, sizeof(cb));
        qrom256_absorb_hdr_le(&sp, &rp->child_hdrs[k]);
    }
    memcpy(out32, sp.st, 32);
}

/* Wire deduplicated bottom `bot_depth = full_depth - cap_depth` Merkle levels and bind sub-roots to `cap_table`! */
static int qrom256_wire_dedup_merkle_to_cap(
    qg_lin_sys_t *sys, uint32_t *p_cur, uint32_t p_lim,
    int full_depth, int cap_depth, int n_q, const uint32_t *q_leaf_idx, const uint16_t *leaf_out_h,
    const uint8_t (*q_paths)[32], int path_stride,
    const uint8_t (*cap_table)[32], uint8_t *inputs
) {
    typedef struct { uint32_t idx; uint16_t h_out; uint8_t dig[32]; int first_q; } mnode_t;
    mnode_t cur[MAX_QUERIES], nxt[MAX_QUERIES];
    int n_cur = 0;
    int bot_depth = full_depth - cap_depth;
    if (bot_depth < 0) return 0;

    for (int q = 0; q < n_q; q++) {
        uint32_t idx = q_leaf_idx[q];
        int found = -1;
        for (int i = 0; i < n_cur; i++) if (cur[i].idx == idx) { found = i; break; }
        if (found >= 0) {
            if (cur[found].h_out != leaf_out_h[q]) {
                if (!qg_con_copy_n(sys, cur[found].h_out, 8, leaf_out_h[q], 8, 4)) return 0;
            }
        } else {
            cur[n_cur].idx = idx;
            cur[n_cur].h_out = leaf_out_h[q];
            cur[n_cur].first_q = q;
            if (inputs) qg_p512_mmo_32(inputs + (size_t)leaf_out_h[q] * 64u, cur[n_cur].dig);
            n_cur++;
        }
    }

    for (int d = 0; d < bot_depth; d++) {
        int n_nxt = 0;
        uint8_t used[MAX_QUERIES] = {0};
        for (int i = 0; i < n_cur; i++) {
            if (used[i]) continue;
            uint32_t pidx = cur[i].idx >> 1;
            int is_right = (int)(cur[i].idx & 1u);
            int sib_pos = -1;
            for (int j = i + 1; j < n_cur; j++)
                if (!used[j] && (cur[j].idx >> 1) == pidx) { sib_pos = j; break; }

            if (*p_cur >= p_lim) return 0;
            uint16_t hp = (uint16_t)((*p_cur)++);
            uint8_t blk[64] = {0};

            if (sib_pos >= 0) {
                used[sib_pos] = 1;
                uint16_t hl = is_right ? cur[sib_pos].h_out : cur[i].h_out;
                uint16_t hr = is_right ? cur[i].h_out       : cur[sib_pos].h_out;
                if (!qg_con_copy_n(sys, hl, 8, hp, 0, 4)) return 0;
                if (!qg_con_copy_n(sys, hr, 8, hp, 4, 4)) return 0;
                if (inputs) {
                    memcpy(blk +  0, is_right ? cur[sib_pos].dig : cur[i].dig, 32);
                    memcpy(blk + 32, is_right ? cur[i].dig       : cur[sib_pos].dig, 32);
                }
            } else {
                if (!is_right) {
                    if (!qg_con_copy_n(sys, cur[i].h_out, 8, hp, 0, 4)) return 0;
                    if (inputs) {
                        memcpy(blk +  0, cur[i].dig, 32);
                        memcpy(blk + 32, q_paths[cur[i].first_q * path_stride + d], 32);
                    }
                } else {
                    if (!qg_con_copy_n(sys, cur[i].h_out, 8, hp, 4, 4)) return 0;
                    if (inputs) {
                        memcpy(blk +  0, q_paths[cur[i].first_q * path_stride + d], 32);
                        memcpy(blk + 32, cur[i].dig, 32);
                    }
                }
            }
            nxt[n_nxt].idx = pidx;
            nxt[n_nxt].h_out = hp;
            nxt[n_nxt].first_q = cur[i].first_q;
            if (inputs) {
                memcpy(inputs + (size_t)hp * 64u, blk, 64);
                qg_p512_mmo_32(blk, nxt[n_nxt].dig);
            }
            n_nxt++;
        }
        memcpy(cur, nxt, (size_t)n_nxt * sizeof(mnode_t));
        n_cur = n_nxt;
    }

    uint32_t cap_lim = 1u << cap_depth;
    for (int i = 0; i < n_cur; i++) {
        if (cur[i].idx >= cap_lim) return 0;
        if (!qg_con_bind_n(sys, cur[i].h_out, 8, 4, cap_table[cur[i].idx])) return 0;
    }
    return 1;
}

/* Build deterministic GF(2^256) Outer Recursive Verifier Chunk for 1 or 2 QROM-sound child proofs!
 * Proves IN-CIRCUIT:
 *   1. All `Q` 23-perm `leaf0_poly` trees (`3` chunks x 4 blocks = 12 leaves + 11 merges) + deduplicated `tree0` paths to `tree0_cap`!
 *   2. All `Q` x 4 128B `fri_leaf` trees (`2` 64B blocks + `1` merge = 3 rows) + deduplicated `fri_trees[0..3]` paths to `fri0..3_cap`!
 *   3. Exact GF(2^256) FRI query-folding equations encoded as `2` GF(2^128)-linear constraints (`.lo` & `.hi`) per fold (`0` extra rows!)
 *   4. Child Grøstl-P512 PoW block + leading `pow_bits` zeros (`O_sub[0] + K_mask < 2^64`)!
 *   5. Zero-overflow 64-bit stake sum `child_stakes[0..n-1] == parent_stake_u64` AND
 *      in-circuit 2,048-bit participation bitmap disjointness (`b_left[w] + b_right[w] == b_parent[w]` with `carry[w] == 0` in slots `220..251`)! */
static int qrom256_build_recursive_chunk(
    const qrom256_rec_pub_t *rp, const qrom256_derived_chal_t *child_chals,
    const qrom256_proof_t * const *child_pfs /* prover only (NULL on verifier) */,
    qg_lin_sys_t *sys, uint8_t *inputs /* prover only */,
    uint32_t *out_active_rows
) {
    if (rp->n_children <= 0 || rp->n_children > QROM256_MAX_REC_CHILDREN) return 0;
    qg_sys_reset(sys);
    if (inputs) memset(inputs, 0, (size_t)N_HASHES * 64u);

    uint32_t p_cur = 0, p_lim = QG_HASH_LIMIT;
    uint16_t stake_src_h[QROM256_MAX_REC_CHILDREN];
    uint8_t  stake_src_s[QROM256_MAX_REC_CHILDREN];

    for (int ci = 0; ci < rp->n_children; ci++) {
        const qrom256_hdr_t          *hdr = &rp->child_hdrs[ci];
        const qrom256_derived_chal_t *ch  = &child_chals[ci];
        const qrom256_proof_t        *cpf = child_pfs ? child_pfs[ci] : NULL;
        int n_q = hdr->n_queries;

        /* 1. Child PoW block row + dedicated 64B-bound `child_stakes[ci]` row */
        if (p_cur + 2 > p_lim) return 0;
        uint16_t h_pow = (uint16_t)(p_cur++);
        uint8_t pow_blk[64];
        qg_make_pow_block(ch->pow_fs_rate, hdr->pow_nonce, hdr->pow_bits, pow_blk);
        if (!qg_con_bind_n(sys, h_pow, 0, 8, pow_blk)) return 0;
        if (inputs) memcpy(inputs + (size_t)h_pow * 64u, pow_blk, 64);
        if (hdr->pow_bits > 0) {
            int p_slot = sys->n_pow_checks++;
            sys->pow_rows[p_slot] = h_pow;
            sys->pow_bits[p_slot] = (uint8_t)hdr->pow_bits;
        }

        uint16_t h_st = (uint16_t)(p_cur++);
        uint8_t stb64[64] = {0}; qg_put_u64_le(stb64, rp->child_stakes[ci]);
        if (!qg_con_bind_n(sys, h_st, 0, 8, stb64)) return 0;
        if (inputs) memcpy(inputs + (size_t)h_st * 64u, stb64, 64);
        stake_src_h[ci] = h_st; stake_src_s[ci] = 0;

        /* 2. Per-query 23-row `leaf0_poly` + 3-row deduplicated `fri_leaf[0..3]` + exact GF(2^256) linear FRI folds */
        uint16_t leaf0_root_h[MAX_QUERIES];
        uint16_t saved_base_h[MAX_QUERIES][QROM_N_CHUNKS][2][2];
        uint16_t fri_base_h[FRI_COMMIT_ROUNDS][MAX_QUERIES][2];
        uint16_t fri_leaf_h[FRI_COMMIT_ROUNDS][MAX_QUERIES];
        uint32_t fri_grp_idx[FRI_COMMIT_ROUNDS][MAX_QUERIES];

        static const int r_from_slot[8] = { 0, 2, 4, 6, 1, 3, 5, 7 };
        gf256_t lams[3] = { gf256_one(), ch->lam, ch->lam2 };

        for (int q = 0; q < n_q; q++) {
            uint32_t qidx = ch->query_indices[q];
            const qrom256_query_t *qr = cpf ? &cpf->queries[q] : NULL;

            int dup_q0 = -1;
            for (int qp = 0; qp < q; qp++) if (ch->query_indices[qp] == qidx) { dup_q0 = qp; break; }

            uint16_t base_h[QROM_N_CHUNKS][2][2];
            if (dup_q0 >= 0) {
                memcpy(base_h, saved_base_h[dup_q0], sizeof(base_h));
                leaf0_root_h[q] = leaf0_root_h[dup_q0];
            } else {
                /* 12 base blocks + 11 FIFO merges = 23 rows for `QROM_RS17` `leaf0_poly`! */
                if (p_cur + 23 > p_lim) return 0;
                uint16_t q_h[24];
                uint8_t  q_dig[24][32];
                int tail = 0;
                for (int c = 0; c < QROM_N_CHUNKS; c++) {
                    for (int pt = 0; pt < 2; pt++) {
                        for (int hf = 0; hf < 2; hf++) {
                            uint16_t hb = (uint16_t)(p_cur++);
                            base_h[c][pt][hf] = hb;
                            q_h[tail] = hb;
                            if (inputs && qr) {
                                memcpy(inputs + (size_t)hb * 64u, &qr->leaf0_poly[c][pt][4 * hf], 64);
                                qg_p512_mmo_32(inputs + (size_t)hb * 64u, q_dig[tail]);
                            }
                            tail++;
                        }
                    }
                }
                int head = 0;
                while (tail - head > 1) {
                    uint16_t hm = (uint16_t)(p_cur++);
                    if (!qg_con_copy_n(sys, q_h[head],     8, hm, 0, 4)) return 0;
                    if (!qg_con_copy_n(sys, q_h[head + 1], 8, hm, 4, 4)) return 0;
                    if (inputs) {
                        memcpy(inputs + (size_t)hm * 64u +  0, q_dig[head],     32);
                        memcpy(inputs + (size_t)hm * 64u + 32, q_dig[head + 1], 32);
                        qg_p512_mmo_32(inputs + (size_t)hm * 64u, q_dig[tail]);
                    }
                    head += 2;
                    q_h[tail++] = hm;
                }
                memcpy(saved_base_h[q], base_h, sizeof(base_h));
                leaf0_root_h[q] = q_h[head];
            }

            /* 2b. Deduplicated 128B `fri_leaf[0..3]` (`hf0, hf1 -> hm` = 3 rows per unique `grp`) */
            uint32_t cur_idx = qidx;
            for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
                uint32_t grp = cur_idx >> 2;
                fri_grp_idx[r][q] = grp;
                int dup_f = -1;
                for (int qp = 0; qp < q; qp++) if (fri_grp_idx[r][qp] == grp) { dup_f = qp; break; }
                if (dup_f >= 0) {
                    fri_base_h[r][q][0] = fri_base_h[r][dup_f][0];
                    fri_base_h[r][q][1] = fri_base_h[r][dup_f][1];
                    fri_leaf_h[r][q]    = fri_leaf_h[r][dup_f];
                } else {
                    if (p_cur + 3 > p_lim) return 0;
                    uint16_t hf0 = (uint16_t)(p_cur++), hf1 = (uint16_t)(p_cur++), hm = (uint16_t)(p_cur++);
                    if (!qg_con_copy_n(sys, hf0, 8, hm, 0, 4)) return 0;
                    if (!qg_con_copy_n(sys, hf1, 8, hm, 4, 4)) return 0;
                    if (inputs && qr) {
                        uint8_t d0[32], d1[32];
                        memcpy(inputs + (size_t)hf0 * 64u, &qr->fri_leaf[r][0], 64);
                        memcpy(inputs + (size_t)hf1 * 64u, &qr->fri_leaf[r][2], 64);
                        qg_p512_mmo_32(inputs + (size_t)hf0 * 64u, d0);
                        qg_p512_mmo_32(inputs + (size_t)hf1 * 64u, d1);
                        memcpy(inputs + (size_t)hm * 64u +  0, d0, 32);
                        memcpy(inputs + (size_t)hm * 64u + 32, d1, 32);
                    }
                    fri_base_h[r][q][0] = hf0;
                    fri_base_h[r][q][1] = hf1;
                    fri_leaf_h[r][q]    = hm;
                }
                cur_idx = grp;
            }

            /* 2c. Exact GF(2^256) Linear FRI Query Folding Constraints (`2` GF(2^128) equations per fold, `0` extra rows!):
             *     Fold 0: A0 * f0_ev(leaf0_poly) + B0 * f0_od(leaf0_poly) == fri_leaf[0][qidx & 3] */
            gf256_t A0 = fri_fold_pair_gf256(gf256_one(),  gf256_zero(), 0, qidx, ch->z_fri[0]);
            gf256_t B0 = fri_fold_pair_gf256(gf256_zero(), gf256_one(),  0, qidx, ch->z_fri[0]);
            int pos0 = (int)(qidx & 3u);
            for (int part = 0; part < 2; part++) {
                if (!qg_sys_begin(sys, gf128_zero())) return 0;
                for (int pt = 0; pt < 2; pt++) {
                    gf256_t ab = (pt == 0) ? A0 : B0;
                    for (int c = 0; c < QROM_N_CHUNKS; c++) {
                        for (int s = 0; s < 8; s++) {
                            gf256_t W = gf256_mul(ab, gf256_mul(lams[c], ch->eq_row[r_from_slot[s]]));
                            gf128_t w128 = (part == 0) ? W.lo : W.hi;
                            if (!qg_sys_add_gf128_lane(sys, base_h[c][pt][s >> 2], 0, s & 3, w128)) return 0;
                        }
                    }
                }
                if (!qg_sys_add_gf128_lane(sys, fri_base_h[0][q][pos0 >> 1], 0, 2 * (pos0 & 1) + part, gf128_one())) return 0;
                qg_sys_end(sys);
            }

            /* Folds 1..4: For r = 0..3, fold `fri_leaf[r][0..3]` across 2 rounds -> `fri_leaf[r+1][grp & 3]` or `F9[grp]` */
            cur_idx = qidx;
            for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
                uint32_t grp = cur_idx >> 2;
                int ri1 = 2 * r + 1, ri2 = 2 * r + 2;
                gf256_t K[4];
                for (int j = 0; j < 4; j++) {
                    gf256_t u[4] = { gf256_zero(), gf256_zero(), gf256_zero(), gf256_zero() };
                    u[j] = gf256_one();
                    gf256_t m0 = fri_fold_pair_gf256(u[0], u[1], ri1, 2 * grp + 0, ch->z_fri[ri1]);
                    gf256_t m1 = fri_fold_pair_gf256(u[2], u[3], ri1, 2 * grp + 1, ch->z_fri[ri1]);
                    K[j] = fri_fold_pair_gf256(m0, m1, ri2, grp, ch->z_fri[ri2]);
                }
                int npos = (int)(grp & 3u);
                for (int part = 0; part < 2; part++) {
                    gf128_t rhs = (r + 1 < FRI_COMMIT_ROUNDS) ? gf128_zero() : ((part == 0) ? hdr->F9[grp].lo : hdr->F9[grp].hi);
                    if (!qg_sys_begin(sys, rhs)) return 0;
                    for (int j = 0; j < 4; j++) {
                        uint16_t hj = fri_base_h[r][q][j >> 1];
                        int lj_lo = 2 * (j & 1), lj_hi = lj_lo + 1;
                        if (part == 0) {
                            /* lo(K[j] * X) = K[j].lo * X.lo + (tau * K[j].hi) * X.hi */
                            if (!qg_sys_add_gf128_lane(sys, hj, 0, lj_lo, K[j].lo)) return 0;
                            if (!qg_sys_add_gf128_lane(sys, hj, 0, lj_hi, gf128_mul(g_gf256_tau, K[j].hi))) return 0;
                        } else {
                            /* hi(K[j] * X) = K[j].hi * X.lo + (K[j].lo + K[j].hi) * X.hi */
                            if (!qg_sys_add_gf128_lane(sys, hj, 0, lj_lo, K[j].hi)) return 0;
                            if (!qg_sys_add_gf128_lane(sys, hj, 0, lj_hi, gf128_add(K[j].lo, K[j].hi))) return 0;
                        }
                    }
                    if (r + 1 < FRI_COMMIT_ROUNDS) {
                        if (!qg_sys_add_gf128_lane(sys, fri_base_h[r + 1][q][npos >> 1], 0, 2 * (npos & 1) + part, gf128_one())) return 0;
                    }
                    qg_sys_end(sys);
                }
                cur_idx = grp;
            }
        }

        /* 3. Deduplicated bottom Merkle paths up to `tree0_cap` & `fri0..3_cap` (heap scratch -> thread-safe!) */
        uint8_t (*flat_paths)[32] = (inputs && cpf) ? (uint8_t (*)[32])malloc((size_t)MAX_QUERIES * 16u * 32u) : NULL;
        if (flat_paths) {
            for (int q = 0; q < n_q; q++)
                for (int d = 0; d < LOG_RS - 1; d++)
                    memcpy(flat_paths[q * (LOG_RS - 1) + d], cpf->queries[q].path0[d], 32);
        }
        if (!qrom256_wire_dedup_merkle_to_cap(sys, &p_cur, p_lim, LOG_RS - 1, QROM_T0_CAP_DEP, n_q, ch->query_indices,
                                              leaf0_root_h, flat_paths, LOG_RS - 1, hdr->tree0_cap, inputs)) {
            free(flat_paths); return 0;
        }

        const int f_cap_deps[4] = { QROM_F0_CAP_DEP, QROM_F1_CAP_DEP, QROM_F2_CAP_DEP, QROM_F3_CAP_DEP };
        const uint8_t (*f_caps[4])[32] = { hdr->fri0_cap, hdr->fri1_cap, hdr->fri2_cap, hdr->fri3_cap };
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            int dep = FRI_DEPTH[r];
            if (flat_paths) {
                for (int q = 0; q < n_q; q++)
                    for (int d = 0; d < dep; d++)
                        memcpy(flat_paths[q * dep + d], cpf->queries[q].fri_path[r][d], 32);
            }
            if (!qrom256_wire_dedup_merkle_to_cap(sys, &p_cur, p_lim, dep, f_cap_deps[r], n_q, fri_grp_idx[r],
                                                  fri_leaf_h[r], flat_paths, dep, f_caps[r], inputs)) {
                free(flat_paths); return 0;
            }
        }
        free(flat_paths);
    }

    /* 4. Wire In-Circuit Zero-Carry 2,048-Bit Bitmap Disjointness (`slots 220..251`) + Zero-Overflow Stake Sum! */
    if (rp->n_children == 2) {
        sys->has_bmap_merge = 1;
        memcpy(sys->bmap_left,   rp->child_bitmaps[0], 32 * sizeof(uint64_t));
        memcpy(sys->bmap_right,  rp->child_bitmaps[1], 32 * sizeof(uint64_t));
        memcpy(sys->bmap_parent, rp->parent_bitmap,    32 * sizeof(uint64_t));
    }
    if (!qg_populate_stake_adder_constraints(sys, rp->n_children, stake_src_h, stake_src_s,
                                             rp->parent_stake_u64, rp->child_stakes, inputs))
        return 0;
    if (out_active_rows) *out_active_rows = p_cur;
    return 1;
}

/* ==================== STANDALONE QROM-SOUND FINALITY CERTIFICATE ==================== */
typedef struct {
    qg_domain_ctx_t dom;
    qg_profile_t    prof;
    uint8_t         epoch_stake_root[32];
    uint64_t        epoch_total_stake;
    uint64_t        proven_stake;
    uint8_t         bitfield[QG_N_VALIDATORS / 8];
    uint8_t         val_chunk_id[QG_N_VALIDATORS]; /* 0..n_inner_chunks-1 (or 0xFF if absent): supports WAN arrival order! */
    int             n_total_votes;
    uint32_t        nonces[QG_N_VALIDATORS];       /* Ordered by (chunk_id, ascending val_id) */
    int             n_inner_chunks;
    int             n_rec_layers;
    int             layer_counts[8];
    qrom256_hdr_t   node_hdrs[QROM256_MAX_TREE_NODES];
    uint64_t        node_stakes[QROM256_MAX_TREE_NODES];
    qrom256_proof_t root_proof;                    /* ONLY 1 full GF(2^256) QROM STARK opening in entire cert! */
} qrom256_finality_cert_t;

static size_t qrom256_finality_cert_wire_bytes(const qrom256_finality_cert_t *cert) {
    int n_non_root = 0;
    for (int l = 0; l < cert->n_rec_layers; l++) n_non_root += cert->layer_counts[l];
    size_t pub_bytes  = 78u + 12u + 32u + 16u + 256u + QG_N_VALIDATORS + (size_t)cert->n_total_votes * 4u;
    size_t hdr_bytes  = (size_t)n_non_root * (sizeof(qrom256_hdr_t) + 8u);
    size_t root_bytes = qrom256_proof_wire_bytes(&cert->root_proof);
    return pub_bytes + hdr_bytes + root_bytes;
}

/* Standalone 1-Core Thread-Safe QROM-256F Finality Certificate Verifier (ChatGPT Findings #1, #2, #7) */
static int qrom256_verify_finality_cert(
    const qrom256_finality_cert_t *cert, const qg_verifier_policy_t *policy, int *err_out
) {
    if (!cert || !policy) { *err_out = -1; return 0; }
    if (memcmp(cert->dom.network_id, policy->expected_network_id, 16) != 0) { *err_out = -2; return 0; }
    if (cert->dom.protocol_version != policy->expected_protocol_version)    { *err_out = -3; return 0; }
    if (cert->dom.epoch != policy->expected_epoch)                          { *err_out = -4; return 0; }
    if (!qg_validate_domain_ctx(&cert->dom))                                { *err_out = -5; return 0; }
    if (cert->prof.profile_id != policy->required_profile_id || !qg_validate_profile_exact(&cert->prof)) {
        *err_out = -6; return 0;
    }
    if (memcmp(cert->epoch_stake_root, policy->expected_stake_root, 32) != 0) { *err_out = -7; return 0; }
    if (cert->epoch_total_stake != policy->authenticated_total_stake)         { *err_out = -8; return 0; }

    if (cert->proven_stake > policy->authenticated_total_stake || policy->authenticated_total_stake == 0) {
        *err_out = -10; return 0;
    }
    __uint128_t lhs = (__uint128_t)cert->proven_stake, tot = (__uint128_t)policy->authenticated_total_stake;
    if (cert->dom.cert_type == QG_CERT_FAST_80) {
        if (lhs * 5u < tot * 4u) { *err_out = -11; return 0; }
    } else if (cert->dom.cert_type == QG_CERT_FINAL_67 || cert->dom.cert_type == QG_CERT_SKIP_67) {
        if (lhs * 3u < tot * 2u) { *err_out = -12; return 0; }
    } else {
        *err_out = -13; return 0;
    }

    /* Validate canonical bounded binary recursion tree shape BEFORE indexing */
    if (cert->n_inner_chunks <= 0 || cert->n_inner_chunks > 32) { *err_out = -15; return 0; }
    if (cert->n_rec_layers <= 0 || cert->n_rec_layers > 8)      { *err_out = -16; return 0; }
    if (cert->layer_counts[0] != cert->n_inner_chunks)          { *err_out = -17; return 0; }
    int total_nodes = cert->n_inner_chunks, expected_prev = cert->n_inner_chunks;
    for (int l = 1; l < cert->n_rec_layers; l++) {
        if (expected_prev <= 2) { *err_out = -18; return 0; }
        int exp_cur = (expected_prev + 1) / 2;
        if (cert->layer_counts[l] != exp_cur) { *err_out = -18; return 0; }
        total_nodes += exp_cur;
        expected_prev = exp_cur;
    }
    if (expected_prev < 1 || expected_prev > 2 || total_nodes > QROM256_MAX_TREE_NODES) { *err_out = -19; return 0; }

    /* Validate `val_chunk_id` + `bitfield` consistency */
    int cnt_votes = 0;
    for (int v = 0; v < QG_N_VALIDATORS; v++) {
        uint8_t cid = cert->val_chunk_id[v];
        int in_bf = (cert->bitfield[v >> 3] >> (v & 7)) & 1;
        if (cid == 0xFFu) {
            if (in_bf) { *err_out = -20; return 0; }
        } else if (cid < (uint8_t)cert->n_inner_chunks) {
            if (!in_bf) { *err_out = -21; return 0; }
            cnt_votes++;
        } else {
            *err_out = -22; return 0;
        }
    }
    if (cnt_votes != cert->n_total_votes || cnt_votes <= 0) { *err_out = -23; return 0; }

    qg_lin_sys_t *v_sys = (qg_lin_sys_t *)calloc(1, sizeof(qg_lin_sys_t));
    qrom256_derived_chal_t *node_chals = (qrom256_derived_chal_t *)calloc(QROM256_MAX_TREE_NODES, sizeof(qrom256_derived_chal_t));
    uint64_t (*node_bmaps)[32] = (uint64_t (*)[32])calloc(QROM256_MAX_TREE_NODES, 32 * sizeof(uint64_t));
    if (!v_sys || !node_chals || !node_bmaps) {
        free(v_sys); free(node_chals); free(node_bmaps); *err_out = -99; return 0;
    }

    /* 1. Verify all inner consensus chunk headers + reconstruct per-chunk bitmaps */
    int nonce_cur = 0;
    for (int c = 0; c < cert->n_inner_chunks; c++) {
        const qrom256_hdr_t *chdr = &cert->node_hdrs[c];
        if (chdr->n_queries < policy->min_inner_queries || chdr->pow_bits < policy->min_inner_pow_bits) {
            free(v_sys); free(node_chals); free(node_bmaps); *err_out = -(150 + c); return 0;
        }
        qg_chunk_pub_t cp; memset(&cp, 0, sizeof(cp));
        cp.dom = cert->dom; cp.prof = cert->prof;
        memcpy(cp.epoch_stake_root, cert->epoch_stake_root, 32);
        int nv = 0;
        for (int v = 0; v < QG_N_VALIDATORS; v++) {
            if (cert->val_chunk_id[v] == (uint8_t)c) {
                if (nv >= QG_MAX_CHUNK_VOTES) { free(v_sys); free(node_chals); free(node_bmaps); *err_out = -25; return 0; }
                cp.val_ids[nv] = (uint16_t)v;
                cp.nonces[nv]  = cert->nonces[nonce_cur++];
                node_bmaps[c][v >> 6] |= (1ULL << (v & 63));
                nv++;
            }
        }
        if (nv <= 0) { free(v_sys); free(node_chals); free(node_bmaps); *err_out = -26; return 0; }
        cp.n_votes = nv;
        cp.chunk_stake_u64 = cert->node_stakes[c];

        uint8_t exp_pub[32]; qrom256_hash_chunk_pub(&cp, node_bmaps[c], exp_pub);
        if (!qg_build_consensus_chunk(&cp, NULL, NULL, v_sys, NULL)) {
            free(v_sys); free(node_chals); free(node_bmaps); *err_out = -(100 + c); return 0;
        }
        int sub_err = 0;
        if (!qrom256_verify_alg_header(v_sys, exp_pub, chdr, &node_chals[c], &sub_err)) {
            free(v_sys); free(node_chals); free(node_bmaps); *err_out = -(200 + c * 100 + sub_err); return 0;
        }
    }

    /* 2. Verify all intermediate recursive headers (Layers 1 .. n_rec_layers - 1) */
    int prev_off = 0, prev_cnt = cert->layer_counts[0];
    for (int l = 1; l < cert->n_rec_layers; l++) {
        int cur_cnt = cert->layer_counts[l], cur_off = prev_off + prev_cnt;
        for (int g = 0; g < cur_cnt; g++) {
            const qrom256_hdr_t *nhdr = &cert->node_hdrs[cur_off + g];
            if (nhdr->n_queries < policy->min_inner_queries || nhdr->pow_bits < policy->min_inner_pow_bits) {
                free(v_sys); free(node_chals); free(node_bmaps); *err_out = -(550 + l * 10 + g); return 0;
            }
            int nc = (2 * g + 1 < prev_cnt) ? 2 : 1;
            qrom256_rec_pub_t rp; memset(&rp, 0, sizeof(rp));
            rp.n_children = nc;
            uint64_t sum_st = 0;
            qrom256_derived_chal_t cch[2];
            for (int k = 0; k < nc; k++) {
                int cidx = prev_off + 2 * g + k;
                rp.child_hdrs[k]   = cert->node_hdrs[cidx];
                rp.child_stakes[k] = cert->node_stakes[cidx];
                memcpy(rp.child_bitmaps[k], node_bmaps[cidx], 32 * sizeof(uint64_t));
                cch[k] = node_chals[cidx];
                if (UINT64_MAX - sum_st < rp.child_stakes[k]) {
                    free(v_sys); free(node_chals); free(node_bmaps); *err_out = -560; return 0;
                }
                sum_st += rp.child_stakes[k];
            }
            if (nc == 2) {
                for (int w = 0; w < 32; w++) {
                    if (rp.child_bitmaps[0][w] & rp.child_bitmaps[1][w]) {
                        free(v_sys); free(node_chals); free(node_bmaps); *err_out = -561; return 0;
                    }
                    rp.parent_bitmap[w] = rp.child_bitmaps[0][w] | rp.child_bitmaps[1][w];
                }
            } else {
                memcpy(rp.parent_bitmap, rp.child_bitmaps[0], 32 * sizeof(uint64_t));
            }
            if (sum_st != cert->node_stakes[cur_off + g]) {
                free(v_sys); free(node_chals); free(node_bmaps); *err_out = -(570 + l * 10 + g); return 0;
            }
            rp.parent_stake_u64 = sum_st;
            memcpy(node_bmaps[cur_off + g], rp.parent_bitmap, 32 * sizeof(uint64_t));

            uint8_t exp_pub[32]; qrom256_hash_rec_pub(&rp, exp_pub);
            if (!qrom256_build_recursive_chunk(&rp, cch, NULL, v_sys, NULL, NULL)) {
                free(v_sys); free(node_chals); free(node_bmaps); *err_out = -(600 + l * 10 + g); return 0;
            }
            int sub_err = 0;
            if (!qrom256_verify_alg_header(v_sys, exp_pub, nhdr, &node_chals[cur_off + g], &sub_err)) {
                free(v_sys); free(node_chals); free(node_bmaps); *err_out = -(700 + l * 100 + sub_err); return 0;
            }
        }
        prev_off = cur_off;
        prev_cnt = cur_cnt;
    }

    /* 3. Verify the SINGLE ROOT GF(2^256) QROM STARK PROOF! */
    if (cert->root_proof.hdr.n_queries < policy->min_root_queries ||
        cert->root_proof.hdr.pow_bits  < policy->min_root_pow_bits) {
        free(v_sys); free(node_chals); free(node_bmaps); *err_out = -850; return 0;
    }
    qrom256_rec_pub_t root_rp; memset(&root_rp, 0, sizeof(root_rp));
    root_rp.n_children = prev_cnt;
    uint64_t root_sum = 0;
    qrom256_derived_chal_t root_cch[2];
    for (int k = 0; k < prev_cnt; k++) {
        int cidx = prev_off + k;
        root_rp.child_hdrs[k]   = cert->node_hdrs[cidx];
        root_rp.child_stakes[k] = cert->node_stakes[cidx];
        memcpy(root_rp.child_bitmaps[k], node_bmaps[cidx], 32 * sizeof(uint64_t));
        root_cch[k] = node_chals[cidx];
        if (UINT64_MAX - root_sum < root_rp.child_stakes[k]) {
            free(v_sys); free(node_chals); free(node_bmaps); *err_out = -860; return 0;
        }
        root_sum += root_rp.child_stakes[k];
    }
    if (prev_cnt == 2) {
        for (int w = 0; w < 32; w++) {
            if (root_rp.child_bitmaps[0][w] & root_rp.child_bitmaps[1][w]) {
                free(v_sys); free(node_chals); free(node_bmaps); *err_out = -861; return 0;
            }
            root_rp.parent_bitmap[w] = root_rp.child_bitmaps[0][w] | root_rp.child_bitmaps[1][w];
        }
    } else {
        memcpy(root_rp.parent_bitmap, root_rp.child_bitmaps[0], 32 * sizeof(uint64_t));
    }
    if (root_sum != cert->proven_stake) {
        free(v_sys); free(node_chals); free(node_bmaps); *err_out = -900; return 0;
    }
    root_rp.parent_stake_u64 = cert->proven_stake;

    uint8_t root_pub[32]; qrom256_hash_rec_pub(&root_rp, root_pub);
    if (!qrom256_build_recursive_chunk(&root_rp, root_cch, NULL, v_sys, NULL, NULL)) {
        free(v_sys); free(node_chals); free(node_bmaps); *err_out = -901; return 0;
    }
    int root_err = 0;
    if (!qrom256_stark_verify_full(v_sys, root_pub, &cert->root_proof, &root_err)) {
        free(v_sys); free(node_chals); free(node_bmaps); *err_out = -(1000 + root_err); return 0;
    }
    free(v_sys); free(node_chals); free(node_bmaps);
    *err_out = 0;
    return 1;
}

/* Batch OR Streaming 100ms WAN Vote-Arrival Pipelined Prover for 1,640 Votes -> 1 Single Root QROM-256F Cert!
 *   - If `wan_window_ms <= 0.0`: proves all 14 inner chunks + 13 recursive nodes back-to-back (batch wall time).
 *   - If `wan_window_ms > 0.0`: simulates realistic WAN vote arrivals in `arrival_perm[0..n_votes-1]` across
 *     `[0 .. wan_window_ms]`, sleeping until each chunk's last vote arrives on `CLOCK_MONOTONIC`, immediately
 *     proving ready inner chunks & ready binary-tree pairs while remaining votes are still in flight, and
 *     outputs exact post-quorum tail latency `*out_tail_ms = (t_done - t_quorum) * 1e3`! */
static int qrom256_prove_finality_cert(
    ccd_pool_t *pool, qrom256_mem_t *qm,
    const qg_epoch_state_t *ep, const qg_vote_wit_t *vals, uint64_t total_epoch_stake,
    int n_votes, const uint16_t *arrival_order /* length n_votes, arbitrary permutation! */,
    int inner_q, int inner_pow, int root_q, int root_pow,
    double wan_window_ms, double *out_total_ms, double *out_tail_ms, double *out_spine_ms,
    uint32_t *out_max_rec_rows, qrom256_finality_cert_t *cert
) {
    qg_prover_mem_t *pm = qm->base;
    const int chunk_cap = 123;
    int n_inner = (n_votes + chunk_cap - 1) / chunk_cap;
    if (n_inner <= 0 || n_inner > 32) return 0;

    memset(cert, 0, sizeof(*cert));
    memset(cert->val_chunk_id, 0xFF, sizeof(cert->val_chunk_id));
    cert->dom = ep->dom;
    cert->prof = ep->prof;
    memcpy(cert->epoch_stake_root, ep->epoch_stake_root, 32);
    cert->epoch_total_stake = total_epoch_stake;
    cert->n_total_votes = n_votes;
    cert->n_inner_chunks = n_inner;
    cert->layer_counts[0] = n_inner;

    /* Precompute tree layer offsets (`14 -> 7 -> 4 -> 2 -> 1`) */
    int n_layers = 1, l_off[8] = {0}, cur_cnt = n_inner;
    while (cur_cnt > 2) {
        int nxt = (cur_cnt + 1) / 2;
        l_off[n_layers] = l_off[n_layers - 1] + cur_cnt;
        cert->layer_counts[n_layers] = nxt;
        cur_cnt = nxt;
        n_layers++;
    }
    cert->n_rec_layers = n_layers;
    int tot_non_root = l_off[n_layers - 1] + cert->layer_counts[n_layers - 1];

    qrom256_proof_t *node_pfs = (qrom256_proof_t *)calloc((size_t)tot_non_root, sizeof(qrom256_proof_t));
    qrom256_derived_chal_t *node_chals = (qrom256_derived_chal_t *)calloc((size_t)tot_non_root, sizeof(qrom256_derived_chal_t));
    uint64_t (*node_bmaps)[32] = (uint64_t (*)[32])calloc((size_t)tot_non_root, 32 * sizeof(uint64_t));
    uint8_t *node_ready = (uint8_t *)calloc((size_t)tot_non_root, 1);
    qg_lin_sys_t *sys = (qg_lin_sys_t *)calloc(1, sizeof(qg_lin_sys_t));
    if (!node_pfs || !node_chals || !node_bmaps || !node_ready || !sys) {
        free(node_pfs); free(node_chals); free(node_bmaps); free(node_ready); free(sys); return 0;
    }

    uint32_t max_rec_rows = 0;
    double t_start = now_sec(), t_last_chunk_start = t_start;
    double t_quorum_target = t_start + wan_window_ms * 1e-3;
    int nonce_pos = 0;

    for (int c = 0; c < n_inner; c++) {
        int i0 = c * chunk_cap, i1 = (i0 + chunk_cap < n_votes) ? (i0 + chunk_cap) : n_votes;
        int nv = i1 - i0;

        /* In streaming WAN mode, wait on real wall-clock until the `i1`-th vote arrives over the WAN! */
        if (wan_window_ms > 0.0) {
            double frac = (double)i1 / (double)n_votes;
            double t_arrive = t_start + (wan_window_ms * 1e-3) * frac;
            while (now_sec() < t_arrive) { _mm_pause(); }
        }
        if (c == n_inner - 1) t_last_chunk_start = now_sec();

        /* Sort this arrival batch's `nv` validator IDs ascending for `qg_build_consensus_chunk` */
        uint16_t sorted_v[QG_MAX_CHUNK_VOTES];
        for (int k = 0; k < nv; k++) sorted_v[k] = arrival_order[i0 + k];
        for (int a = 1; a < nv; a++) {
            uint16_t key = sorted_v[a]; int b = a - 1;
            while (b >= 0 && sorted_v[b] > key) { sorted_v[b + 1] = sorted_v[b]; b--; }
            sorted_v[b + 1] = key;
        }

        qg_vote_wit_t *chunk_wits = (qg_vote_wit_t *)malloc((size_t)nv * sizeof(qg_vote_wit_t));
        qg_chunk_pub_t cp; memset(&cp, 0, sizeof(cp));
        cp.dom = ep->dom; cp.prof = ep->prof;
        memcpy(cp.epoch_stake_root, ep->epoch_stake_root, 32);
        cp.n_votes = nv;
        for (int k = 0; k < nv; k++) {
            uint16_t vid = sorted_v[k];
            chunk_wits[k] = vals[vid];
            cp.val_ids[k] = vid;
            cp.nonces[k]  = vals[vid].nonce_c;
            cp.chunk_stake_u64 += vals[vid].stake_u64;
            cert->val_chunk_id[vid] = (uint8_t)c;
            cert->bitfield[vid >> 3] |= (uint8_t)(1u << (vid & 7u));
            cert->nonces[nonce_pos++] = vals[vid].nonce_c;
            node_bmaps[c][vid >> 6] |= (1ULL << (vid & 63u));
        }
        cert->proven_stake += cp.chunk_stake_u64;
        cert->node_stakes[c] = cp.chunk_stake_u64;

        uint8_t pub_dig[32]; qrom256_hash_chunk_pub(&cp, node_bmaps[c], pub_dig);
        if (!qg_build_consensus_chunk(&cp, ep, chunk_wits, sys, pm->inputs)) {
            free(chunk_wits); free(node_pfs); free(node_chals); free(node_bmaps); free(node_ready); free(sys); return 0;
        }
        free(chunk_wits);
        qrom256_stark_prove_ex(pool, qm, sys, pub_dig, inner_q, inner_pow, NULL, NULL, &node_pfs[c], &node_chals[c]);
        cert->node_hdrs[c] = node_pfs[c].hdr;
        node_ready[c] = 1;

        /* Eagerly fold any recursive tree nodes whose children are now ready (overlaps WAN arrival!) */
        for (int l = 1; l < n_layers; l++) {
            int p_off = l_off[l - 1], p_cnt = cert->layer_counts[l - 1];
            int c_off = l_off[l],     c_cnt = cert->layer_counts[l];
            for (int g = 0; g < c_cnt; g++) {
                int dst = c_off + g;
                if (node_ready[dst]) continue;
                int nc = (2 * g + 1 < p_cnt) ? 2 : 1;
                int c0 = p_off + 2 * g;
                if (!node_ready[c0] || (nc == 2 && !node_ready[c0 + 1])) continue;

                qrom256_rec_pub_t rp; memset(&rp, 0, sizeof(rp));
                rp.n_children = nc;
                const qrom256_proof_t *cpfs[2];
                qrom256_derived_chal_t cch[2];
                for (int k = 0; k < nc; k++) {
                    int ci = c0 + k;
                    rp.child_hdrs[k]   = node_pfs[ci].hdr;
                    rp.child_stakes[k] = cert->node_stakes[ci];
                    memcpy(rp.child_bitmaps[k], node_bmaps[ci], 32 * sizeof(uint64_t));
                    cpfs[k] = &node_pfs[ci];
                    cch[k]  = node_chals[ci];
                    rp.parent_stake_u64 += rp.child_stakes[k];
                }
                for (int w = 0; w < 32; w++)
                    rp.parent_bitmap[w] = (nc == 2) ? (rp.child_bitmaps[0][w] | rp.child_bitmaps[1][w]) : rp.child_bitmaps[0][w];

                uint8_t rdig[32]; qrom256_hash_rec_pub(&rp, rdig);
                uint32_t act_r = 0;
                if (!qrom256_build_recursive_chunk(&rp, cch, cpfs, sys, pm->inputs, &act_r)) {
                    free(node_pfs); free(node_chals); free(node_bmaps); free(node_ready); free(sys); return 0;
                }
                if (act_r > max_rec_rows) max_rec_rows = act_r;
                qrom256_stark_prove_ex(pool, qm, sys, rdig, inner_q, inner_pow, NULL, NULL, &node_pfs[dst], &node_chals[dst]);
                cert->node_hdrs[dst]   = node_pfs[dst].hdr;
                cert->node_stakes[dst] = rp.parent_stake_u64;
                memcpy(node_bmaps[dst], rp.parent_bitmap, 32 * sizeof(uint64_t));
                node_ready[dst] = 1;
            }
        }
    }

    /* Final Root Proof (merges top 2 nodes of Layer `n_layers - 1` into 1 QROM-sound certificate!) */
    int top_off = l_off[n_layers - 1], top_cnt = cert->layer_counts[n_layers - 1];
    qrom256_rec_pub_t root_rp; memset(&root_rp, 0, sizeof(root_rp));
    root_rp.n_children = top_cnt;
    const qrom256_proof_t *rcpfs[2];
    qrom256_derived_chal_t rcch[2];
    for (int k = 0; k < top_cnt; k++) {
        int ci = top_off + k;
        root_rp.child_hdrs[k]   = node_pfs[ci].hdr;
        root_rp.child_stakes[k] = cert->node_stakes[ci];
        memcpy(root_rp.child_bitmaps[k], node_bmaps[ci], 32 * sizeof(uint64_t));
        rcpfs[k] = &node_pfs[ci];
        rcch[k]  = node_chals[ci];
        root_rp.parent_stake_u64 += root_rp.child_stakes[k];
    }
    for (int w = 0; w < 32; w++)
        root_rp.parent_bitmap[w] = (top_cnt == 2) ? (root_rp.child_bitmaps[0][w] | root_rp.child_bitmaps[1][w]) : root_rp.child_bitmaps[0][w];

    uint8_t root_dig[32]; qrom256_hash_rec_pub(&root_rp, root_dig);
    uint32_t r_act = 0;
    if (!qrom256_build_recursive_chunk(&root_rp, rcch, rcpfs, sys, pm->inputs, &r_act)) {
        free(node_pfs); free(node_chals); free(node_bmaps); free(node_ready); free(sys); return 0;
    }
    if (r_act > max_rec_rows) max_rec_rows = r_act;
    qrom256_stark_prove(pool, qm, sys, root_dig, root_q, root_pow, NULL, NULL, &cert->root_proof);

    double t_done = now_sec();
    if (out_total_ms) *out_total_ms = (t_done - t_start) * 1e3;
    if (out_tail_ms)  *out_tail_ms  = (wan_window_ms > 0.0) ? ((t_done - t_quorum_target) * 1e3) : ((t_done - t_start) * 1e3);
    if (out_spine_ms) *out_spine_ms = (t_done - t_last_chunk_start) * 1e3;
    if (out_max_rec_rows) *out_max_rec_rows = max_rec_rows;

    free(node_pfs); free(node_chals); free(node_bmaps); free(node_ready); free(sys);
    return 1;
}

typedef struct { int poly_idx; uint32_t bit_idx; } qrom256_trace_mut_t;
static void qrom256_apply_trace_mut(qg_prover_mem_t *pm, void *vctx) {
    const qrom256_trace_mut_t *m = (const qrom256_trace_mut_t *)vctx;
    pm->polys[m->poly_idx][m->bit_idx >> 3] ^= (uint8_t)(1u << (m->bit_idx & 7u));
}

/* Adversarial GF(2^256) Recursive Fuzzing + In-Circuit Duplicate-Validator Bitmap Overlap Test! */
static int qrom256_run_recursive_fuzz_suite(
    ccd_pool_t *pool, qrom256_mem_t *qm, const qg_epoch_state_t *ep, const qg_vote_wit_t *vals,
    int n_trials, int *out_rejected
) {
    qg_prover_mem_t *pm = qm->base;
    qrom256_proof_t *pf_a = (qrom256_proof_t *)calloc(1, sizeof(qrom256_proof_t));
    qrom256_proof_t *pf_b = (qrom256_proof_t *)calloc(1, sizeof(qrom256_proof_t));
    qrom256_proof_t *pf_dup = (qrom256_proof_t *)calloc(1, sizeof(qrom256_proof_t));
    qrom256_proof_t *pf_rec = (qrom256_proof_t *)calloc(1, sizeof(qrom256_proof_t));
    qg_lin_sys_t *sys = (qg_lin_sys_t *)calloc(1, sizeof(qg_lin_sys_t));
    uint8_t *base_in = (uint8_t *)malloc((size_t)N_HASHES * 64u);
    int rej = 0;

    /* 1. Prove two honest disjoint inner chunks (`0..31` and `32..63`) + 1 overlapping chunk (`31..62` shares Validator 31!) */
    uint64_t bm_a[32] = {0}, bm_b[32] = {0}, bm_dup[32] = {0};
    qg_chunk_pub_t cpa, cpb, cpdup;
    memset(&cpa, 0, sizeof(cpa)); memset(&cpb, 0, sizeof(cpb)); memset(&cpdup, 0, sizeof(cpdup));
    cpa.dom = cpb.dom = cpdup.dom = ep->dom;
    cpa.prof = cpb.prof = cpdup.prof = ep->prof;
    memcpy(cpa.epoch_stake_root, ep->epoch_stake_root, 32);
    memcpy(cpb.epoch_stake_root, ep->epoch_stake_root, 32);
    memcpy(cpdup.epoch_stake_root, ep->epoch_stake_root, 32);
    cpa.n_votes = cpb.n_votes = cpdup.n_votes = 32;
    for (int i = 0; i < 32; i++) {
        uint16_t va = (uint16_t)i, vb = (uint16_t)(32 + i), vd = (uint16_t)(31 + i);
        cpa.val_ids[i] = va; cpa.nonces[i] = vals[va].nonce_c; cpa.chunk_stake_u64 += vals[va].stake_u64; bm_a[va >> 6] |= 1ULL << (va & 63);
        cpb.val_ids[i] = vb; cpb.nonces[i] = vals[vb].nonce_c; cpb.chunk_stake_u64 += vals[vb].stake_u64; bm_b[vb >> 6] |= 1ULL << (vb & 63);
        cpdup.val_ids[i] = vd; cpdup.nonces[i] = vals[vd].nonce_c; cpdup.chunk_stake_u64 += vals[vd].stake_u64; bm_dup[vd >> 6] |= 1ULL << (vd & 63);
    }
    uint8_t da[32], db[32], ddup[32];
    qrom256_derived_chal_t cha, chb, chdup;
    memset(&cha, 0, sizeof(cha)); memset(&chb, 0, sizeof(chb)); memset(&chdup, 0, sizeof(chdup));
    int verr = 0;
    qrom256_hash_chunk_pub(&cpa, bm_a, da);
    if (!qg_build_consensus_chunk(&cpa, ep, &vals[0], sys, pm->inputs)) { fprintf(stderr, "[FATAL] fuzz build cpa failed!\n"); return 0; }
    qrom256_stark_prove(pool, qm, sys, da, 64, 8, NULL, NULL, pf_a);
    if (!qrom256_verify_alg_header(sys, da, &pf_a->hdr, &cha, &verr)) { fprintf(stderr, "[FATAL] fuzz verify pf_a failed err=%d!\n", verr); return 0; }

    qrom256_hash_chunk_pub(&cpb, bm_b, db);
    if (!qg_build_consensus_chunk(&cpb, ep, &vals[32], sys, pm->inputs)) { fprintf(stderr, "[FATAL] fuzz build cpb failed!\n"); return 0; }
    qrom256_stark_prove(pool, qm, sys, db, 64, 8, NULL, NULL, pf_b);
    if (!qrom256_verify_alg_header(sys, db, &pf_b->hdr, &chb, &verr)) { fprintf(stderr, "[FATAL] fuzz verify pf_b failed err=%d!\n", verr); return 0; }

    qrom256_hash_chunk_pub(&cpdup, bm_dup, ddup);
    if (!qg_build_consensus_chunk(&cpdup, ep, &vals[31], sys, pm->inputs)) { fprintf(stderr, "[FATAL] fuzz build cpdup failed!\n"); return 0; }
    qrom256_stark_prove(pool, qm, sys, ddup, 64, 8, NULL, NULL, pf_dup);
    if (!qrom256_verify_alg_header(sys, ddup, &pf_dup->hdr, &chdup, &verr)) { fprintf(stderr, "[FATAL] fuzz verify pf_dup failed err=%d!\n", verr); return 0; }

    /* 2. Test In-Circuit Duplicate-Validator Overlap Attack (`pf_a` + `pf_dup` share Validator 31!):
     *    Test BOTH `parent_bmap = bm_a | bm_dup` AND `parent_bmap = bm_a + bm_dup` -> BOTH must be rejected by carry==0! */
    for (int mode = 0; mode < 2; mode++) {
        qrom256_rec_pub_t bad_rp; memset(&bad_rp, 0, sizeof(bad_rp));
        bad_rp.n_children = 2;
        bad_rp.child_hdrs[0] = pf_a->hdr;   bad_rp.child_stakes[0] = cpa.chunk_stake_u64;   memcpy(bad_rp.child_bitmaps[0], bm_a, 256);
        bad_rp.child_hdrs[1] = pf_dup->hdr; bad_rp.child_stakes[1] = cpdup.chunk_stake_u64; memcpy(bad_rp.child_bitmaps[1], bm_dup, 256);
        bad_rp.parent_stake_u64 = cpa.chunk_stake_u64 + cpdup.chunk_stake_u64;
        for (int w = 0; w < 32; w++)
            bad_rp.parent_bitmap[w] = (mode == 0) ? (bm_a[w] | bm_dup[w]) : (bm_a[w] + bm_dup[w]);
        const qrom256_proof_t *bpfs[2] = { pf_a, pf_dup };
        qrom256_derived_chal_t bch[2] = { cha, chdup };
        uint8_t bdig[32]; qrom256_hash_rec_pub(&bad_rp, bdig);
        if (!qrom256_build_recursive_chunk(&bad_rp, bch, bpfs, sys, pm->inputs, NULL)) return 0;
        qrom256_stark_prove(pool, qm, sys, bdig, 64, 0, NULL, NULL, pf_rec);
        if (qrom256_stark_verify_full(sys, bdig, pf_rec, &verr)) { fprintf(stderr, "[FATAL] Overlapping validator accepted!\n"); return 0; }
        rej++;
    }

    /* 3. Build honest recursive chunk `(pf_a, pf_b)` and run `n_trials` S-box-consistent witness & column mutations! */
    qrom256_rec_pub_t rp; memset(&rp, 0, sizeof(rp));
    rp.n_children = 2;
    rp.child_hdrs[0] = pf_a->hdr; rp.child_stakes[0] = cpa.chunk_stake_u64; memcpy(rp.child_bitmaps[0], bm_a, 256);
    rp.child_hdrs[1] = pf_b->hdr; rp.child_stakes[1] = cpb.chunk_stake_u64; memcpy(rp.child_bitmaps[1], bm_b, 256);
    rp.parent_stake_u64 = cpa.chunk_stake_u64 + cpb.chunk_stake_u64;
    for (int w = 0; w < 32; w++) rp.parent_bitmap[w] = bm_a[w] | bm_b[w];
    const qrom256_proof_t *hpfs[2] = { pf_a, pf_b };
    qrom256_derived_chal_t hch[2] = { cha, chb };
    uint8_t rdig[32]; qrom256_hash_rec_pub(&rp, rdig);
    uint32_t act_rows = 0;
    if (!qrom256_build_recursive_chunk(&rp, hch, hpfs, sys, base_in, &act_rows)) return 0;

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int t = 0; t < n_trials; t++) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        uint64_t rv = rng * 0x2545F4914F6CDD1DULL;
        memcpy(pm->inputs, base_in, (size_t)N_HASHES * 64u);
        int kind = t % 3;
        if (kind == 0) {
            /* S-box-consistent input wire mutation on an active recursive Merkle/FRI/PoW/stake row */
            uint32_t row = (uint32_t)(rv % act_rows);
            pm->inputs[(size_t)row * 64u + ((rv >> 16) & 63u)] ^= (uint8_t)(1u << ((rv >> 24) & 7u));
            qrom256_stark_prove(pool, qm, sys, rdig, 64, 0, NULL, NULL, pf_rec);
        } else if (kind == 1) {
            /* Adder/bitmap carry-slot bit flip in `QG_HASH_LIMIT .. N_HASHES-1` */
            uint32_t slot = (rv & 1u) ? (uint32_t)(rv % 3u) : (220u + (uint32_t)((rv >> 8) % 32u));
            pm->inputs[(size_t)(QG_HASH_LIMIT + slot) * 64u + ((rv >> 16) % 32u)] ^= (uint8_t)(1u << ((rv >> 24) & 7u));
            qrom256_stark_prove(pool, qm, sys, rdig, 64, 0, NULL, NULL, pf_rec);
        } else {
            /* Committed bit-sliced trace column flip (violates S-box / MixBytes / Frobenius) */
            qrom256_trace_mut_t fm = { (int)(rv % 3u), (uint32_t)((rv >> 8) % (N_BYTES_POLY * 8u)) };
            qrom256_stark_prove(pool, qm, sys, rdig, 64, 0, qrom256_apply_trace_mut, &fm, pf_rec);
        }
        if (qrom256_stark_verify_full(sys, rdig, pf_rec, &verr)) {
            fprintf(stderr, "[FATAL] GF(2^256) recursive fuzzer trial %d (kind=%d) ACCEPTED!\n", t, kind);
            return 0;
        }
        rej++;
    }

    free(pf_a); free(pf_b); free(pf_dup); free(pf_rec); free(sys); free(base_in);
    *out_rejected = rej;
    return 1;
}

#endif /* QROM_RS17 */
#endif /* QG_QROM256_RECURSION_H */
