#ifndef QG_QROM256_TOP_H
#define QG_QROM256_TOP_H

#include "qg_qrom256_verifier.h"

typedef struct {
    qg_prover_mem_t   *base;
    uint8_t          (*tree0)[QROM_DIGEST_BYTES];
    uint8_t          (*chunk_roots)[QROM_N_CHUNKS][QROM_DIGEST_BYTES];
    uint8_t          (*fri_trees[FRI_COMMIT_ROUNDS])[QROM_DIGEST_BYTES];
    gf256_t           *eq_hash_lvl[LOG_HASHES + 1];
    gf128_t           *eq_h_lo[LOG_HASHES + 1], *eq_h_hi[LOG_HASHES + 1];
    __m512i           *eq_psi_lo, *eq_psi_hi;
    gf128_t           *X_al, *X_ah, *Y_al, *Y_ah, *X_bl, *X_bh, *Y_bl, *Y_bh;
    gf128_t           *sub_vl_a[16], *sub_vh_a[16], *sub_vl_b[16], *sub_vh_b[16];
    gf128_t           *sub_cl_a[16], *sub_ch_a[16], *sub_cl_b[16], *sub_ch_b[16];
    gf128_t           *Tl_a[N_POLYS], *Th_a[N_POLYS], *Tl_b[N_POLYS], *Th_b[N_POLYS];
    gf128_t           *El_a[N_POLYS], *Eh_a[N_POLYS], *El_b[N_POLYS], *Eh_b[N_POLYS];
    gf128_t           *T_row_l[N_POLYS], *T_row_h[N_POLYS];
    gf128_t           *Tfl_a, *Tfh_a, *Tfl_b, *Tfh_b, *Efl_a, *Efh_a, *Efl_b, *Efh_b;
    gf256_t                  *F_buf[LOG_K + 1];
    frob256_vpshufb_t        *fb;
    qrom256_adder_scratch_t  *add_scr;
    gf256_t                  *w_con;
    gf128_t                  *Wp_l, *Wp_h, *Wq_l, *Wq_h;
    gf128_t                  *WBM_l, *WBM_h, *WBO_l, *WBO_h, *WCM_l, *WCM_h;
    gf256_t                  *eq_col_tmp;
} qrom256_mem_t;

static void qrom256_mem_init(qrom256_mem_t *qm, qg_prover_mem_t *pm) {
    memset(qm, 0, sizeof(*qm));
    qm->base = pm;
    qm->tree0 = (uint8_t (*)[QROM_DIGEST_BYTES])aligned_alloc(64, (size_t)(2 * N_LEAVES0) * QROM_DIGEST_BYTES);
    size_t cr_sz = (size_t)MAX_WORKERS * QROM_CR_STRIDE * QROM_N_CHUNKS * QROM_DIGEST_BYTES;
    qm->chunk_roots = (uint8_t (*)[QROM_N_CHUNKS][QROM_DIGEST_BYTES])aligned_alloc(64, cr_sz);
    memset(qm->chunk_roots, 0, cr_sz);
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++)
        qm->fri_trees[r] = (uint8_t (*)[QROM_DIGEST_BYTES])aligned_alloc(64, (size_t)(2 * FRI_N_LEAVES[r]) * QROM_DIGEST_BYTES);
    for (int d = 0; d <= LOG_HASHES; d++) {
        size_t cnt = (size_t)N_HASHES >> d; if (cnt < 16) cnt = 16;
        qm->eq_hash_lvl[d] = (gf256_t *)aligned_alloc(64, cnt * sizeof(gf256_t));
        qm->eq_h_lo[d]     = (gf128_t *)aligned_alloc(64, cnt * sizeof(gf128_t));
        qm->eq_h_hi[d]     = (gf128_t *)aligned_alloc(64, cnt * sizeof(gf128_t));
    }
    qm->eq_psi_lo = (__m512i *)aligned_alloc(64, (N_HASHES >> 2) * sizeof(__m512i));
    qm->eq_psi_hi = (__m512i *)aligned_alloc(64, (N_HASHES >> 2) * sizeof(__m512i));

    size_t sz_xy_a = (size_t)N_ROUNDS * 2u * N_HASHES * sizeof(gf128_t);
    size_t sz_xy_b = (size_t)N_ROUNDS * N_HASHES * sizeof(gf128_t);
    qm->X_al = (gf128_t *)aligned_alloc(64, sz_xy_a); qm->X_ah = (gf128_t *)aligned_alloc(64, sz_xy_a);
    qm->Y_al = (gf128_t *)aligned_alloc(64, sz_xy_a); qm->Y_ah = (gf128_t *)aligned_alloc(64, sz_xy_a);
    qm->X_bl = (gf128_t *)aligned_alloc(64, sz_xy_b); qm->X_bh = (gf128_t *)aligned_alloc(64, sz_xy_b);
    qm->Y_bl = (gf128_t *)aligned_alloc(64, sz_xy_b); qm->Y_bh = (gf128_t *)aligned_alloc(64, sz_xy_b);

    for (int k = 0; k < 16; k++) {
        size_t sn = (size_t)N_HASHES * sizeof(gf128_t);
        qm->sub_vl_a[k] = (gf128_t *)aligned_alloc(64, sn); qm->sub_vh_a[k] = (gf128_t *)aligned_alloc(64, sn);
        qm->sub_vl_b[k] = (gf128_t *)aligned_alloc(64, sn); qm->sub_vh_b[k] = (gf128_t *)aligned_alloc(64, sn);
        qm->sub_cl_a[k] = (gf128_t *)aligned_alloc(64, sn); qm->sub_ch_a[k] = (gf128_t *)aligned_alloc(64, sn);
        qm->sub_cl_b[k] = (gf128_t *)aligned_alloc(64, sn); qm->sub_ch_b[k] = (gf128_t *)aligned_alloc(64, sn);
    }
    for (int m = 0; m < N_POLYS; m++) {
        size_t so = (size_t)N_OUTER * sizeof(gf128_t), sk = (size_t)N_K * sizeof(gf128_t);
        qm->Tl_a[m] = (gf128_t *)aligned_alloc(64, so); qm->Th_a[m] = (gf128_t *)aligned_alloc(64, so);
        qm->Tl_b[m] = (gf128_t *)aligned_alloc(64, so); qm->Th_b[m] = (gf128_t *)aligned_alloc(64, so);
        qm->El_a[m] = (gf128_t *)aligned_alloc(64, so); qm->Eh_a[m] = (gf128_t *)aligned_alloc(64, so);
        qm->El_b[m] = (gf128_t *)aligned_alloc(64, so); qm->Eh_b[m] = (gf128_t *)aligned_alloc(64, so);
        qm->T_row_l[m] = (gf128_t *)aligned_alloc(64, sk); qm->T_row_h[m] = (gf128_t *)aligned_alloc(64, sk);
    }
    size_t sk = (size_t)N_K * sizeof(gf128_t);
    qm->Tfl_a = (gf128_t *)aligned_alloc(64, sk); qm->Tfh_a = (gf128_t *)aligned_alloc(64, sk);
    qm->Tfl_b = (gf128_t *)aligned_alloc(64, sk); qm->Tfh_b = (gf128_t *)aligned_alloc(64, sk);
    qm->Efl_a = (gf128_t *)aligned_alloc(64, sk); qm->Efh_a = (gf128_t *)aligned_alloc(64, sk);
    qm->Efl_b = (gf128_t *)aligned_alloc(64, sk); qm->Efh_b = (gf128_t *)aligned_alloc(64, sk);
    for (int i = 0; i <= LOG_K; i++) {
        size_t cnt = (size_t)N_RS >> i; if (cnt < 16) cnt = 16;
        qm->F_buf[i] = (gf256_t *)aligned_alloc(64, cnt * sizeof(gf256_t));
    }
    size_t fb_sz = (sizeof(frob256_vpshufb_t) + 63u) & ~((size_t)63u);
    qm->fb = (frob256_vpshufb_t *)aligned_alloc(64, fb_sz);
    size_t as_sz = (sizeof(qrom256_adder_scratch_t) + 63u) & ~((size_t)63u);
    qm->add_scr = (qrom256_adder_scratch_t *)aligned_alloc(64, as_sz);
    qm->w_con   = (gf256_t *)aligned_alloc(64, (size_t)QG_MAX_CONSTRAINTS * sizeof(gf256_t));
    qm->Wp_l    = (gf128_t *)aligned_alloc(64, 12u * 512u * sizeof(gf128_t));
    qm->Wp_h    = (gf128_t *)aligned_alloc(64, 12u * 512u * sizeof(gf128_t));
    qm->Wq_l    = (gf128_t *)aligned_alloc(64, 12u * 512u * sizeof(gf128_t));
    qm->Wq_h    = (gf128_t *)aligned_alloc(64, 12u * 512u * sizeof(gf128_t));
    qm->WBM_l   = (gf128_t *)aligned_alloc(64, 512u * sizeof(gf128_t));
    qm->WBM_h   = (gf128_t *)aligned_alloc(64, 512u * sizeof(gf128_t));
    qm->WBO_l   = (gf128_t *)aligned_alloc(64, 512u * sizeof(gf128_t));
    qm->WBO_h   = (gf128_t *)aligned_alloc(64, 512u * sizeof(gf128_t));
    qm->WCM_l   = (gf128_t *)aligned_alloc(64, 512u * sizeof(gf128_t));
    qm->WCM_h   = (gf128_t *)aligned_alloc(64, 512u * sizeof(gf128_t));
    qm->eq_col_tmp = (gf256_t *)aligned_alloc(64, (size_t)N_K * sizeof(gf256_t));
}

static void qrom256_mem_free(qrom256_mem_t *qm) {
    free(qm->tree0); free(qm->chunk_roots);
    for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) free(qm->fri_trees[r]);
    for (int d = 0; d <= LOG_HASHES; d++) { free(qm->eq_hash_lvl[d]); free(qm->eq_h_lo[d]); free(qm->eq_h_hi[d]); }
    free(qm->eq_psi_lo); free(qm->eq_psi_hi);
    free(qm->X_al); free(qm->X_ah); free(qm->Y_al); free(qm->Y_ah);
    free(qm->X_bl); free(qm->X_bh); free(qm->Y_bl); free(qm->Y_bh);
    for (int k = 0; k < 16; k++) {
        free(qm->sub_vl_a[k]); free(qm->sub_vh_a[k]); free(qm->sub_vl_b[k]); free(qm->sub_vh_b[k]);
        free(qm->sub_cl_a[k]); free(qm->sub_ch_a[k]); free(qm->sub_cl_b[k]); free(qm->sub_ch_b[k]);
    }
    for (int m = 0; m < N_POLYS; m++) {
        free(qm->Tl_a[m]); free(qm->Th_a[m]); free(qm->Tl_b[m]); free(qm->Th_b[m]);
        free(qm->El_a[m]); free(qm->Eh_a[m]); free(qm->El_b[m]); free(qm->Eh_b[m]);
        free(qm->T_row_l[m]); free(qm->T_row_h[m]);
    }
    free(qm->Tfl_a); free(qm->Tfh_a); free(qm->Tfl_b); free(qm->Tfh_b);
    free(qm->Efl_a); free(qm->Efh_a); free(qm->Efl_b); free(qm->Efh_b);
    for (int i = 0; i <= LOG_K; i++) free(qm->F_buf[i]);
    free(qm->fb); free(qm->add_scr); free(qm->w_con);
    free(qm->Wp_l); free(qm->Wp_h); free(qm->Wq_l); free(qm->Wq_h);
    free(qm->WBM_l); free(qm->WBM_h); free(qm->WBO_l); free(qm->WBO_h); free(qm->WCM_l); free(qm->WCM_h);
    free(qm->eq_col_tmp);
}

static void qrom256_stark_prove_ex(
    ccd_pool_t *pool, qrom256_mem_t *qm, const qg_lin_sys_t *sys,
    const uint8_t fs_pub_digest[32], int n_queries, int pow_bits,
    qg_wit_mutate_fn mut_fn, void *mut_ctx, qrom256_proof_t *pf,
    qrom256_derived_chal_t *out_ch
) {
    qg_prover_mem_t *pm = qm->base;
    int nt = pool->n_threads;
    memcpy(pf->hdr.fs_pub_digest, fs_pub_digest, 32);
    pf->hdr.n_queries = n_queries;
    pf->hdr.pow_bits  = pow_bits;

    /* 1. Stage 1 Witness + Stage 2 Additive NTT + 4-Way GFNI 32B/48B Merkle Commit */
    qg_wit_ctx_t wctx = { pm->inputs, sys->has_q512, sys->B_q_start, pm->X_bytes, pm->Y_bytes,
                          { pm->polys[0], pm->polys[1], pm->polys[2] } };
    pool_run(pool, qg_stage1_wit_worker, &wctx);
    if (mut_fn) mut_fn(pm, mut_ctx);

    qrom256_split_ctx_t spctx;
    for (int m = 0; m < N_POLYS; m++) spctx.polys[m] = pm->polys[m];
    for (int c = 0; c < QROM_N_CHUNKS; c++) { spctx.polys_lo[c] = pm->polys_lo[c]; spctx.polys_hi[c] = pm->polys_hi[c]; }
    pool_run(pool, qrom256_split_polys_worker, &spctx);

    qrom256_commit_ctx_t cctx;
    for (int c = 0; c < QROM_N_CHUNKS; c++) { cctx.polys_lo[c] = pm->polys_lo[c]; cctx.polys_hi[c] = pm->polys_hi[c]; }
    cctx.tree0 = qm->tree0;
    cctx.chunk_roots = qm->chunk_roots;
    pool_run(pool, qrom256_commit_worker, &cctx);
    for (uint32_t lvl = (uint32_t)(nt >> 1); lvl >= 1; lvl >>= 1)
        for (uint32_t i = 0; i < lvl; i++)
            qrom_parent_dig(qm->tree0[2 * (lvl + i)], qm->tree0[2 * (lvl + i) + 1], qm->tree0[lvl + i]);
    memcpy(pf->hdr.commit_root, qm->tree0[1], QROM_DIGEST_BYTES);
#ifdef QROM_RS17
    memcpy(pf->hdr.tree0_cap, &qm->tree0[QROM_T0_CAP_LEN], sizeof(pf->hdr.tree0_cap));
#endif

    /* 2. 384-Bit-Capacity Fiat-Shamir + AVX-512 Vectorized Stage 3A GF(2^256) S-Box Zerocheck */
    qrom_fs_t fs; qrom_fs_init(&fs, "QG-QROM256-GROSTL-STARK-V1");
    qrom_fs_absorb(&fs, pf->hdr.fs_pub_digest, 32);
    qrom_fs_absorb(&fs, pf->hdr.commit_root, QROM_DIGEST_BYTES);

    gf256_t r_zc[LOG_ZC], z_zc[LOG_ZC];
    for (int k = 0; k < LOG_ZC; k++) r_zc[k] = qrom_fs_squeeze_gf256(&fs, 10u + (uint32_t)k);
    gf256_t gamma = qrom_fs_squeeze_gf256(&fs, 50), gam_A[N_ROUNDS], gam_B[N_ROUNDS], gp = gf256_one();
    for (int r = 0; r < N_ROUNDS; r++) { gam_A[r] = gp; gp = gf256_mul(gp, gamma); gam_B[r] = gp; gp = gf256_mul(gp, gamma); }

    for (int d = 0; d <= LOG_HASHES; d++) {
        uint32_t cnt = N_HASHES >> d;
        gf256_build_eq_table_lsb(r_zc + LOG_CELLS + d, LOG_HASHES - d, qm->eq_hash_lvl[d]);
        for (uint32_t i = 0; i < cnt; i++) {
            qm->eq_h_lo[d][i] = qm->eq_hash_lvl[d][i].lo;
            qm->eq_h_hi[d][i] = qm->eq_hash_lvl[d][i].hi;
        }
    }
    qg_psi_eq_ctx_t psi_l = { qm->eq_h_lo[0], qm->eq_psi_lo }, psi_h = { qm->eq_h_hi[0], qm->eq_psi_hi };
    pool_run(pool, qg_psi_eq_worker, &psi_l);
    pool_run(pool, qg_psi_eq_worker, &psi_h);

    /* Round 0: Pure GF(2^8) VGF2P8MULB (ZERO VPCLMULQDQ!) */
    {
        gf256_t eq_c0[32]; gf256_build_eq_table_lsb(r_zc + 1, 5, eq_c0);
        qrom256_r0_ctx_t r0c = { .X_bytes = pm->X_bytes, .Y_bytes = pm->Y_bytes, .eq_psi_lo = qm->eq_psi_lo,
                                 .eq_psi_hi = qm->eq_psi_hi, .eq_cell_r0 = eq_c0, .gam_A = gam_A, .gam_B = gam_B };
        pool_run(pool, qrom256_zc_r0_worker, &r0c);
        gf256_t q0 = gf256_zero(), q2 = gf256_zero(), q3 = gf256_zero();
        for (int t = 0; t < nt; t++) { q0 = gf256_add(q0, r0c.p_q0[t]); q2 = gf256_add(q2, r0c.p_q2[t]); q3 = gf256_add(q3, r0c.p_q3[t]); }
        pf->hdr.zc_q0[0] = q0; pf->hdr.zc_q2[0] = q2; pf->hdr.zc_q3[0] = q3;
        gf256_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[0] = qrom_fs_squeeze_gf256(&fs, 100);
    }

    /* Rounds 1..5: SoA VPSHUFB Nibble-LUT + 4-way VPCLMULQDQ Karatsuba Eval */
    for (int rk = 1; rk <= 5; rk++) {
        gf256_t eq_fold[32], eq_rem[16];
        gf128_t ef_l[32], ef_h[32];
        gf256_build_eq_table_lsb(z_zc, rk, eq_fold);
        for (int k = 0; k < (1 << rk); k++) { ef_l[k] = eq_fold[k].lo; ef_h[k] = eq_fold[k].hi; }
        if (rk < 5) gf256_build_eq_table_lsb(r_zc + rk + 1, 5 - rk, eq_rem);
        else        eq_rem[0] = gf256_one();

        qrom256_zc_stream_ctx_t sc __attribute__((aligned(64))) = {
            .X_bytes = pm->X_bytes, .Y_bytes = pm->Y_bytes, .eq_h_lo = qm->eq_h_lo[0], .eq_h_hi = qm->eq_h_hi[0],
            .eq_rem = eq_rem, .gam_A = gam_A, .gam_B = gam_B, .rk = rk,
            .X_lo_out = (rk == 5) ? qm->X_al : NULL, .X_hi_out = (rk == 5) ? qm->X_ah : NULL,
            .Y_lo_out = (rk == 5) ? qm->Y_al : NULL, .Y_hi_out = (rk == 5) ? qm->Y_ah : NULL
        };
        build_vpshufb_eq_lut(ef_l, 1 << rk, sc.lut_lo_l, sc.lut_hi_l);
        build_vpshufb_eq_lut(ef_h, 1 << rk, sc.lut_lo_h, sc.lut_hi_h);
        pool_run(pool, qrom256_zc_stream_worker, &sc);
        gf256_t q0 = gf256_zero(), q2 = gf256_zero(), q3 = gf256_zero();
        for (int t = 0; t < nt; t++) { q0 = gf256_add(q0, sc.p_q0[t]); q2 = gf256_add(q2, sc.p_q2[t]); q3 = gf256_add(q3, sc.p_q3[t]); }
        pf->hdr.zc_q0[rk] = q0; pf->hdr.zc_q2[rk] = q2; pf->hdr.zc_q3[rk] = q3;
        gf256_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[rk] = qrom_fs_squeeze_gf256(&fs, 100u + (uint32_t)rk);
    }

    /* Rounds 6..LOG_ZC-1: 4-way SoA Fold + Eval */
    gf128_t *Xcl = qm->X_al, *Xch = qm->X_ah, *Ycl = qm->Y_al, *Ych = qm->Y_ah;
    gf128_t *Xnl = qm->X_bl, *Xnh = qm->X_bh, *Ynl = qm->Y_bl, *Ynh = qm->Y_bh;
    uint32_t cur_h = N_HASHES << 1;
    for (int rk = 6; rk < LOG_ZC; rk++) {
        cur_h >>= 1;
        int d = rk - LOG_CELLS + 1;
        qrom256_zc_mat_soa_ctx_t mc = { .X_lo_in = Xcl, .X_hi_in = Xch, .Y_lo_in = Ycl, .Y_hi_in = Ych,
                                        .X_lo_out = Xnl, .X_hi_out = Xnh, .Y_lo_out = Ynl, .Y_hi_out = Ynh,
                                        .eq_h_lo = qm->eq_h_lo[d], .eq_h_hi = qm->eq_h_hi[d],
                                        .gam_A = gam_A, .gam_B = gam_B, .z_prev = z_zc[rk - 1], .n_out = cur_h };
        gf256_t q0 = gf256_zero(), q2 = gf256_zero(), q3 = gf256_zero();
        if (cur_h >= (uint32_t)(nt * 8)) {
            pool_run(pool, qrom256_zc_mat_soa_worker, &mc);
            for (int t = 0; t < nt; t++) { q0 = gf256_add(q0, mc.p_q0[t]); q2 = gf256_add(q2, mc.p_q2[t]); q3 = gf256_add(q3, mc.p_q3[t]); }
        } else {
            qrom256_zc_mat_soa_worker(0, 1, &mc, NULL);
            q0 = mc.p_q0[0]; q2 = mc.p_q2[0]; q3 = mc.p_q3[0];
        }
        pf->hdr.zc_q0[rk] = q0; pf->hdr.zc_q2[rk] = q2; pf->hdr.zc_q3[rk] = q3;
        gf256_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_zc[rk] = qrom_fs_squeeze_gf256(&fs, 100u + (uint32_t)rk);
        gf128_t *t;
        t = Xcl; Xcl = Xnl; Xnl = t; t = Xch; Xch = Xnh; Xnh = t;
        t = Ycl; Ycl = Ynl; Ynl = t; t = Ych; Ych = Ynh; Ynh = t;
    }
    for (int r = 0; r < N_ROUNDS; r++) {
        gf256_t x0 = { Xcl[2*r+0], Xch[2*r+0] }, x1 = { Xcl[2*r+1], Xch[2*r+1] };
        gf256_t y0 = { Ycl[2*r+0], Ych[2*r+0] }, y1 = { Ycl[2*r+1], Ych[2*r+1] };
        pf->hdr.X_claim[r] = gf256_add(x0, gf256_mul(z_zc[LOG_ZC - 1], gf256_add(x0, x1)));
        pf->hdr.Y_claim[r] = gf256_add(y0, gf256_mul(z_zc[LOG_ZC - 1], gf256_add(y0, y1)));
    }
    qrom_fs_absorb(&fs, pf->hdr.X_claim, sizeof(pf->hdr.X_claim));
    qrom_fs_absorb(&fs, pf->hdr.Y_claim, sizeof(pf->hdr.Y_claim));

    /* 3. AVX-512 SoA Adder Zerocheck */
    gf256_t z_add[ADDER_VARS];
    qrom256_run_adder_zerocheck(pm->polys[0], qm->add_scr, &fs, pf->hdr.add_q0, pf->hdr.add_q2, pf->hdr.add_q3, pf->hdr.add_claims, z_add);
    qrom_fs_absorb(&fs, pf->hdr.add_claims, sizeof(pf->hdr.add_claims));

    /* 4. AVX-512 SoA Stage 3B (16-Sublane Multilinear Constraint Sumcheck) */
    gf256_t r_wire[QG_LOG_CONSTRAINTS];
    for (int k = 0; k < QG_LOG_CONSTRAINTS; k++) r_wire[k] = qrom_fs_squeeze_gf256(&fs, 160u + (uint32_t)k);
    gf256_t *w_con = qm->w_con;
    int l_act = 1; while ((1u << l_act) < sys->n_con) l_act++;
    gf256_build_eq_table_lsb(r_wire, l_act, w_con);
    gf256_t top_sc = gf256_one();
    for (int k = l_act; k < QG_LOG_CONSTRAINTS; k++) top_sc = gf256_mul(top_sc, gf256_add(gf256_one(), r_wire[k]));
    if (!gf256_eq(top_sc, gf256_one()))
        for (uint32_t j = 0; j < sys->n_con; j++) w_con[j] = gf256_mul(w_con[j], top_sc);

    qg_ext16_ctx_t ex = { pm->polys[0], pm->polys[2], pm->sub_va };
    pool_run(pool, qg_extract_16sub_worker, &ex);
    for (int s = 0; s < 16; s++) {
        memcpy(qm->sub_vl_a[s], pm->sub_va[s], (size_t)N_HASHES * sizeof(gf128_t));
        memset(qm->sub_vh_a[s], 0, (size_t)N_HASHES * sizeof(gf128_t));
        memset(qm->sub_cl_a[s], 0, (size_t)N_HASHES * sizeof(gf128_t));
        memset(qm->sub_ch_a[s], 0, (size_t)N_HASHES * sizeof(gf128_t));
    }
    for (uint32_t j = 0; j < sys->n_con; j++) {
        gf256_t wc = w_con[j];
        for (uint32_t t = sys->con_off[j]; t < sys->con_off[j + 1]; t++) {
            const qg_term_t *tm = &sys->terms[t];
            gf256_t term = tm->is_one ? wc : gf256_mul_base(wc, tm->coef);
            qm->sub_cl_a[tm->stream][tm->h] = gf128_add(qm->sub_cl_a[tm->stream][tm->h], term.lo);
            qm->sub_ch_a[tm->stream][tm->h] = gf128_add(qm->sub_ch_a[tm->stream][tm->h], term.hi);
        }
    }
    /* Round 0 of Stage 3B (`V` is base-field GF(2^128)!) */
    gf256_t z_w[LOG_HASHES];
    {
        __m512i s0l = _mm512_setzero_si512(), s0h = _mm512_setzero_si512();
        __m512i s1l = _mm512_setzero_si512(), s1h = _mm512_setzero_si512();
        __m512i s2l = _mm512_setzero_si512(), s2h = _mm512_setzero_si512();
        for (int k = 0; k < 16; k++) {
            const gf128_t *vl = qm->sub_vl_a[k], *cl = qm->sub_cl_a[k], *ch = qm->sub_ch_a[k];
            for (uint32_t h = 0; h < N_HASHES; h += 8) {
                __m512i ve, vo, cel, col, ceh, coh;
                deinterleave_x4(_mm512_load_si512(&vl[h]), _mm512_load_si512(&vl[h + 4]), &ve, &vo);
                deinterleave_x4(_mm512_load_si512(&cl[h]), _mm512_load_si512(&cl[h + 4]), &cel, &col);
                deinterleave_x4(_mm512_load_si512(&ch[h]), _mm512_load_si512(&ch[h + 4]), &ceh, &coh);
                __m512i vd = _mm512_xor_si512(ve, vo);
                s0l = _mm512_xor_si512(s0l, gf128_mul_x4(ve, cel)); s0h = _mm512_xor_si512(s0h, gf128_mul_x4(ve, ceh));
                s1l = _mm512_xor_si512(s1l, gf128_mul_x4(vo, col)); s1h = _mm512_xor_si512(s1h, gf128_mul_x4(vo, coh));
                s2l = _mm512_xor_si512(s2l, gf128_mul_x4(vd, _mm512_xor_si512(cel, col)));
                s2h = _mm512_xor_si512(s2h, gf128_mul_x4(vd, _mm512_xor_si512(ceh, coh)));
            }
        }
        pf->hdr.ww_s0[0] = gf256_hsum_soa(s0l, s0h);
        pf->hdr.ww_s1[0] = gf256_hsum_soa(s1l, s1h);
        pf->hdr.ww_s2[0] = gf256_hsum_soa(s2l, s2h);
        gf256_t msg[3] = { pf->hdr.ww_s0[0], pf->hdr.ww_s1[0], pf->hdr.ww_s2[0] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_w[0] = qrom_fs_squeeze_gf256(&fs, 180);
    }
    gf128_t *Vcl[16], *Vch[16], *Vnl[16], *Vnh[16], *Ccl[16], *Cch[16], *Cnl[16], *Cnh[16];
    for (int k = 0; k < 16; k++) {
        Vcl[k] = qm->sub_vl_a[k]; Vch[k] = qm->sub_vh_a[k]; Vnl[k] = qm->sub_vl_b[k]; Vnh[k] = qm->sub_vh_b[k];
        Ccl[k] = qm->sub_cl_a[k]; Cch[k] = qm->sub_ch_a[k]; Cnl[k] = qm->sub_cl_b[k]; Cnh[k] = qm->sub_ch_b[k];
    }
    uint32_t cur_w = N_HASHES;
    for (int r = 1; r < LOG_HASHES; r++) {
        cur_w >>= 1;
        qrom256_sc_soa_ctx_t sc = { .n_polys = 16, .t_is_base = (r == 1), .n_out = cur_w, .ch = z_w[r - 1] };
        for (int k = 0; k < 16; k++) {
            sc.T_lo_in[k] = Vcl[k]; sc.T_hi_in[k] = Vch[k]; sc.E_lo_in[k] = Ccl[k]; sc.E_hi_in[k] = Cch[k];
            sc.T_lo_out[k] = Vnl[k]; sc.T_hi_out[k] = Vnh[k]; sc.E_lo_out[k] = Cnl[k]; sc.E_hi_out[k] = Cnh[k];
        }
        gf256_t s0 = gf256_zero(), s1 = gf256_zero(), s2 = gf256_zero();
        if (cur_w >= (uint32_t)(nt * 8)) {
            pool_run(pool, qrom256_sc_soa_worker, &sc);
            for (int t = 0; t < nt; t++) { s0 = gf256_add(s0, sc.p_s0[t]); s1 = gf256_add(s1, sc.p_s1[t]); s2 = gf256_add(s2, sc.p_s2[t]); }
        } else {
            qrom256_sc_soa_worker(0, 1, &sc, NULL); s0 = sc.p_s0[0]; s1 = sc.p_s1[0]; s2 = sc.p_s2[0];
        }
        pf->hdr.ww_s0[r] = s0; pf->hdr.ww_s1[r] = s1; pf->hdr.ww_s2[r] = s2;
        gf256_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg));
        z_w[r] = qrom_fs_squeeze_gf256(&fs, 180u + (uint32_t)r);
        for (int k = 0; k < 16; k++) {
            gf128_t *t;
            t = Vcl[k]; Vcl[k] = Vnl[k]; Vnl[k] = t; t = Vch[k]; Vch[k] = Vnh[k]; Vnh[k] = t;
            t = Ccl[k]; Ccl[k] = Cnl[k]; Cnl[k] = t; t = Cch[k]; Cch[k] = Cnh[k]; Cnh[k] = t;
        }
    }
    for (int l = 0; l < 8; l++) {
        gf256_t m0 = { Vcl[l][0], Vch[l][0] }, m1 = { Vcl[l][1], Vch[l][1] };
        gf256_t o0 = { Vcl[8+l][0], Vch[8+l][0] }, o1 = { Vcl[8+l][1], Vch[8+l][1] };
        pf->hdr.M_sub_claim[l] = gf256_add(m0, gf256_mul(z_w[LOG_HASHES - 1], gf256_add(m0, m1)));
        pf->hdr.O_sub_claim[l] = gf256_add(o0, gf256_mul(z_w[LOG_HASHES - 1], gf256_add(o0, o1)));
    }
    qrom_fs_absorb(&fs, pf->hdr.M_sub_claim, sizeof(pf->hdr.M_sub_claim));
    qrom_fs_absorb(&fs, pf->hdr.O_sub_claim, sizeof(pf->hdr.O_sub_claim));

    /* 5. AVX-512 Stage 4 Ring-Switching (3-pass Karatsuba Buckets + 512-bit VPSHUFB Frobenius O2!) */
    gf256_t eta = qrom_fs_squeeze_gf256(&fs, 200), rho = qrom_fs_squeeze_gf256(&fs, 201), xi = qrom_fs_squeeze_gf256(&fs, 202);
    gf256_t a_st[12], d_st[12], eta_pow[21], eq_c[64], W_mix_p[64], W_mix_q[64], eq_hi[N_HH], eq_w_hi[N_HH];
    static const int p_sh[8] = {0,1,2,3,4,5,6,7}, q_sh[8] = {1,3,5,7,0,2,4,6};
    compute_wiring_coeffs_gf256(eta, a_st, d_st, eta_pow);
    gf256_build_eq_table_lsb(z_zc, LOG_CELLS, eq_c);
    compute_grostl_wmix_gf256(eq_c, p_sh, W_mix_p);
    compute_grostl_wmix_gf256(eq_c, q_sh, W_mix_q);
    gf256_build_eq_table_lsb(z_zc + LOG_CELLS + 7, LOG_HH, eq_hi);
    gf256_build_eq_table_lsb(z_w + 7,              LOG_HH, eq_w_hi);

    gf128_t *Wp_l = qm->Wp_l, *Wp_h = qm->Wp_h;
    gf128_t *Wq_l = qm->Wq_l, *Wq_h = qm->Wq_h;
    gf128_t *WBM_l = qm->WBM_l, *WBM_h = qm->WBM_h;
    gf128_t *WBO_l = qm->WBO_l, *WBO_h = qm->WBO_h;
    gf128_t *WCM_l = qm->WCM_l, *WCM_h = qm->WCM_h;

    for (int st = 0; st < 12; st++) {
        for (int c = 0; c < 64; c++) {
            gf256_t wc1 = gf256_mul(a_st[st], eq_c[c]), wc2p = gf256_mul(d_st[st], W_mix_p[c]), wc2q = gf256_mul(d_st[st], W_mix_q[c]);
            for (int b = 0; b < 8; b++) {
                int idx = (st * 64 + c) * 8 + b;
                gf256_t vp = gf256_add(gf256_mul_base(wc1, IOTA16_BASIS[b]), gf256_mul_base(wc2p, g_omega_tilde[b]));
                gf256_t vq = gf256_add(gf256_mul_base(wc1, IOTA16_BASIS[b]), gf256_mul_base(wc2q, g_omega_tilde[b]));
                Wp_l[idx] = vp.lo; Wp_h[idx] = vp.hi; Wq_l[idx] = vq.lo; Wq_h[idx] = vq.hi;
            }
        }
    }
    gf256_t rho_pow[16]; rho_pow[0] = gf256_one();
    for (int k = 1; k < 16; k++) rho_pow[k] = gf256_mul(rho_pow[k - 1], rho);
    for (int sub = 0; sub < 8; sub++) {
        for (int by = 0; by < 8; by++) {
            int c = 8 * sub + by;
            for (int b = 0; b < 8; b++) {
                int bp = 8 * by + b, idx = c * 8 + b;
                gf128_t eb = gf128_zero(); eb.w[bp >> 5] = 1u << (bp & 31);
                gf256_t vm = gf256_mul_base(rho_pow[sub], eb), vo = gf256_mul_base(rho_pow[8 + sub], eb);
                WBM_l[idx] = vm.lo; WBM_h[idx] = vm.hi; WBO_l[idx] = vo.lo; WBO_h[idx] = vo.hi;
            }
        }
    }
    memset(WCM_l, 0, 512u * sizeof(gf128_t)); memset(WCM_h, 0, 512u * sizeof(gf128_t));
    gf256_t eq_zi[64], xi_pow[5]; xi_pow[0] = gf256_one();
    for (int k = 1; k < 5; k++) xi_pow[k] = gf256_mul(xi_pow[k - 1], xi);
    gf256_build_eq_table_lsb(z_add, 6, eq_zi);
    for (int i = 0; i < 64; i++) {
        int c = i >> 3, b = i & 7;
        gf256_t v0 = gf256_mul(xi_pow[0], eq_zi[i]), v1 = gf256_mul(xi_pow[1], eq_zi[i]), v4 = gf256_mul(xi_pow[4], eq_zi[i]);
        gf256_t wc = gf256_mul(xi_pow[2], eq_zi[i]);
        if (i > 0) wc = gf256_add(wc, gf256_mul(xi_pow[3], eq_zi[i - 1]));
        WCM_l[( 0 + c) * 8 + b] = v0.lo; WCM_h[( 0 + c) * 8 + b] = v0.hi;
        WCM_l[( 8 + c) * 8 + b] = v1.lo; WCM_h[( 8 + c) * 8 + b] = v1.hi;
        WCM_l[(16 + c) * 8 + b] = wc.lo; WCM_h[(16 + c) * 8 + b] = wc.hi;
        WCM_l[(24 + c) * 8 + b] = v4.lo; WCM_h[(24 + c) * 8 + b] = v4.hi;
    }
    gf256_t w_c_hh0 = gf256_add(gf256_one(), z_add[13]), w_c_hh1 = z_add[13];

    gf128_t sa_k[3][128], sb_k[3][128];
    memset(sa_k, 0, sizeof(sa_k)); memset(sb_k, 0, sizeof(sb_k));
    for (int pass = 0; pass < 3; pass++) {
        for (int i = 0; i < 12 * 512; i++) {
            pm->W_state_p[i] = (pass == 0) ? Wp_l[i] : (pass == 1) ? Wp_h[i] : gf128_add(Wp_l[i], Wp_h[i]);
            pm->W_state_q[i] = (pass == 0) ? Wq_l[i] : (pass == 1) ? Wq_h[i] : gf128_add(Wq_l[i], Wq_h[i]);
        }
        for (int i = 0; i < 512; i++) {
            pm->W_B_M[i] = (pass == 0) ? WBM_l[i] : (pass == 1) ? WBM_h[i] : gf128_add(WBM_l[i], WBM_h[i]);
            pm->W_B_O[i] = (pass == 0) ? WBO_l[i] : (pass == 1) ? WBO_h[i] : gf128_add(WBO_l[i], WBO_h[i]);
        }
        gf128_t eh128[N_HH], ewh128[N_HH];
        for (uint32_t h = 0; h < N_HH; h++) {
            eh128[h]  = (pass == 0) ? eq_hi[h].lo   : (pass == 1) ? eq_hi[h].hi   : gf128_add(eq_hi[h].lo,   eq_hi[h].hi);
            ewh128[h] = (pass == 0) ? eq_w_hi[h].lo : (pass == 1) ? eq_w_hi[h].hi : gf128_add(eq_w_hi[h].lo, eq_w_hi[h].hi);
        }
        qg_o1_a_ctx_t o1a = { .polys = { pm->polys[0], pm->polys[1], pm->polys[2] },
                              .W_state_p = pm->W_state_p, .W_state_q = pm->W_state_q, .eq_hi = eh128,
                              .has_q512 = sys->has_q512, .B_q_start = sys->B_q_start };
        pool_run(pool, qg_o1_a_worker, &o1a);
        qg_o1_b_ctx_t o1b = { .poly0 = pm->polys[0], .poly2 = pm->polys[2], .W_B_M = pm->W_B_M, .W_B_O = pm->W_B_O, .eq_w_hi = ewh128 };
        pool_run(pool, qg_o1_b_worker, &o1b);
        for (int t = 0; t < nt; t++)
            for (int u = 0; u < 128; u++) {
                sa_k[pass][u] = gf128_add(sa_k[pass][u], o1a.partial_s[t][u]);
                sb_k[pass][u] = gf128_add(sb_k[pass][u], o1b.partial_s[t][u]);
            }
    }
    for (int u = 0; u < 128; u++) {
        pf->hdr.s_partial_A[u] = (gf256_t){ gf128_add(sa_k[0][u], gf128_mul(g_gf256_tau, sa_k[1][u])), gf128_add(sa_k[2][u], sa_k[0][u]) };
        pf->hdr.s_partial_B[u] = (gf256_t){ gf128_add(sb_k[0][u], gf128_mul(g_gf256_tau, sb_k[1][u])), gf128_add(sb_k[2][u], sb_k[0][u]) };
        pf->hdr.s_partial_C[u] = gf256_zero();
    }
    gf256_t whs[2] = { w_c_hh0, w_c_hh1 };
    for (int bi = 0; bi < 2; bi++) {
        uint32_t v_base = ((N_HH - 2u) + (uint32_t)bi) << 11;
        for (uint32_t u = 0; u < 256; u++) {
            gf256_t wc = gf256_mul(whs[bi], (gf256_t){ WCM_l[u], WCM_h[u] });
            const uint8_t *row = pm->polys[0] + (size_t)(v_base + u) * 16u;
            for (uint32_t h_lo = 0; h_lo < 128; h_lo++)
                if ((row[h_lo >> 3] >> (h_lo & 7u)) & 1u) pf->hdr.s_partial_C[h_lo] = gf256_add(pf->hdr.s_partial_C[h_lo], wc);
        }
    }
    qrom_fs_absorb(&fs, pf->hdr.s_partial_A, sizeof(pf->hdr.s_partial_A));
    qrom_fs_absorb(&fs, pf->hdr.s_partial_B, sizeof(pf->hdr.s_partial_B));
    qrom_fs_absorb(&fs, pf->hdr.s_partial_C, sizeof(pf->hdr.s_partial_C));

    gf256_t alpha = qrom_fs_squeeze_gf256(&fs, 210), mu = qrom_fs_squeeze_gf256(&fs, 211), mu2 = gf256_sq(mu);
    gf256_t q_w_unused[256];
    build_frob256_vpshufb(alpha, q_w_unused, qm->fb);

    qrom256_o2_soa_ctx_t o2c = {
        .polys = { pm->polys[0], pm->polys[1], pm->polys[2] }, .Wp_l = Wp_l, .Wp_h = Wp_h, .Wq_l = Wq_l, .Wq_h = Wq_h,
        .eq_hi = eq_hi, .has_q512 = sys->has_q512, .B_q_start = sys->B_q_start,
        .WBM_l = WBM_l, .WBM_h = WBM_h, .WBO_l = WBO_l, .WBO_h = WBO_h, .eq_w_hi = eq_w_hi,
        .WCM_l = WCM_l, .WCM_h = WCM_h, .w_c_hh0 = w_c_hh0, .w_c_hh1 = w_c_hh1, .mu = mu, .mu2 = mu2, .fb = qm->fb,
        .T_lo = { qm->Tl_a[0], qm->Tl_a[1], qm->Tl_a[2] },
        .E_lo = { qm->El_a[0], qm->El_a[1], qm->El_a[2] }, .E_hi = { qm->Eh_a[0], qm->Eh_a[1], qm->Eh_a[2] }
    };
    pool_run(pool, qrom256_o2_soa_worker, &o2c);
    gf256_t s0 = gf256_zero(), s1 = gf256_zero(), s2 = gf256_zero();
    for (int t = 0; t < nt; t++) { s0 = gf256_add(s0, o2c.p_s0[t]); s1 = gf256_add(s1, o2c.p_s1[t]); s2 = gf256_add(s2, o2c.p_s2[t]); }
    pf->hdr.wsc_s0[0] = s0; pf->hdr.wsc_s1[0] = s1; pf->hdr.wsc_s2[0] = s2;
    gf256_t z_open[LOG_OUTER];
    { gf256_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg)); z_open[0] = qrom_fs_squeeze_gf256(&fs, 300); }

    gf128_t *Tcl[3] = { qm->Tl_a[0], qm->Tl_a[1], qm->Tl_a[2] }, *Tch[3] = { qm->Th_a[0], qm->Th_a[1], qm->Th_a[2] };
    gf128_t *Tnl[3] = { qm->Tl_b[0], qm->Tl_b[1], qm->Tl_b[2] }, *Tnh[3] = { qm->Th_b[0], qm->Th_b[1], qm->Th_b[2] };
    gf128_t *Ecl[3] = { qm->El_a[0], qm->El_a[1], qm->El_a[2] }, *Ech[3] = { qm->Eh_a[0], qm->Eh_a[1], qm->Eh_a[2] };
    gf128_t *Enl[3] = { qm->El_b[0], qm->El_b[1], qm->El_b[2] }, *Enh[3] = { qm->Eh_b[0], qm->Eh_b[1], qm->Eh_b[2] };
    uint32_t cur_n = N_OUTER;
    for (int r = 1; r < LOG_OUTER; r++) {
        cur_n >>= 1;
        gf128_t *Tdl[3] = { (r == LOG_INTERLEAVE) ? qm->T_row_l[0] : Tnl[0], (r == LOG_INTERLEAVE) ? qm->T_row_l[1] : Tnl[1], (r == LOG_INTERLEAVE) ? qm->T_row_l[2] : Tnl[2] };
        gf128_t *Tdh[3] = { (r == LOG_INTERLEAVE) ? qm->T_row_h[0] : Tnh[0], (r == LOG_INTERLEAVE) ? qm->T_row_h[1] : Tnh[1], (r == LOG_INTERLEAVE) ? qm->T_row_h[2] : Tnh[2] };
        qrom256_sc_soa_ctx_t mc = { .n_polys = N_POLYS, .t_is_base = (r == 1), .n_out = cur_n, .ch = z_open[r - 1] };
        for (int m = 0; m < N_POLYS; m++) {
            mc.T_lo_in[m] = Tcl[m]; mc.T_hi_in[m] = Tch[m]; mc.E_lo_in[m] = Ecl[m]; mc.E_hi_in[m] = Ech[m];
            mc.T_lo_out[m] = Tdl[m]; mc.T_hi_out[m] = Tdh[m]; mc.E_lo_out[m] = Enl[m]; mc.E_hi_out[m] = Enh[m];
        }
        s0 = s1 = s2 = gf256_zero();
        if (cur_n >= (uint32_t)(nt * 8)) {
            pool_run(pool, qrom256_sc_soa_worker, &mc);
            for (int t = 0; t < nt; t++) { s0 = gf256_add(s0, mc.p_s0[t]); s1 = gf256_add(s1, mc.p_s1[t]); s2 = gf256_add(s2, mc.p_s2[t]); }
        } else {
            qrom256_sc_soa_worker(0, 1, &mc, NULL); s0 = mc.p_s0[0]; s1 = mc.p_s1[0]; s2 = mc.p_s2[0];
        }
        pf->hdr.wsc_s0[r] = s0; pf->hdr.wsc_s1[r] = s1; pf->hdr.wsc_s2[r] = s2;
        gf256_t msg[3] = { s0, s1, s2 }; qrom_fs_absorb(&fs, msg, sizeof(msg)); z_open[r] = qrom_fs_squeeze_gf256(&fs, 300u + (uint32_t)r);
        for (int m = 0; m < N_POLYS; m++) {
            if (r == LOG_INTERLEAVE)          { Tcl[m] = qm->T_row_l[m]; Tch[m] = qm->T_row_h[m]; Tnl[m] = qm->Tl_a[m]; Tnh[m] = qm->Th_a[m]; }
            else if (r == LOG_INTERLEAVE + 1) { Tcl[m] = qm->Tl_a[m];    Tch[m] = qm->Th_a[m];    Tnl[m] = qm->Tl_b[m]; Tnh[m] = qm->Th_b[m]; }
            else                              { gf128_t *t; t = Tcl[m]; Tcl[m] = Tnl[m]; Tnl[m] = t; t = Tch[m]; Tch[m] = Tnh[m]; Tnh[m] = t; }
            gf128_t *et; et = Ecl[m]; Ecl[m] = Enl[m]; Enl[m] = et; et = Ech[m]; Ech[m] = Enh[m]; Enh[m] = et;
        }
    }
    for (int m = 0; m < N_POLYS; m++) {
        gf256_t t0 = { Tcl[m][0], Tch[m][0] }, t1 = { Tcl[m][1], Tch[m][1] };
        pf->hdr.t_claim[m] = gf256_add(t0, gf256_mul(z_open[LOG_OUTER - 1], gf256_add(t0, t1)));
    }
    qrom_fs_absorb(&fs, pf->hdr.t_claim, sizeof(pf->hdr.t_claim));

    /* 6. AVX-512 Coupled GF(2^256) FRI + 4-Way GFNI Merkle + GFNI PoW + Queries */
    gf256_t lam = qrom_fs_squeeze_gf256(&fs, 400), lam2 = gf256_sq(lam);
    gf256_t *eq_col_tmp = qm->eq_col_tmp;
    gf256_build_eq_table_lsb(z_open + LOG_INTERLEAVE, LOG_K, eq_col_tmp);
    for (uint32_t j = 0; j < N_K; j++) { qm->Efl_a[j] = eq_col_tmp[j].lo; qm->Efh_a[j] = eq_col_tmp[j].hi; }

    __m512i vll = gf128_bcast_x4(lam.lo), vlh = gf128_bcast_x4(lam.hi);
    __m512i vl2l = gf128_bcast_x4(lam2.lo), vl2h = gf128_bcast_x4(lam2.hi);
    gf256_unred_acc_t fa0, fa1, fa2;
    gf256_acc_zero(&fa0); gf256_acc_zero(&fa1); gf256_acc_zero(&fa2);
    for (uint32_t j = 0; j < N_K; j += 8) {
        __m512i tl[2], th[2], el[2], eh[2];
        for (int hf = 0; hf < 2; hf++) {
            uint32_t o = j + 4u * (uint32_t)hf;
            __m512i m1l, m1h, m2l, m2h;
            gf256_mul_soa_x4(vll, vlh, _mm512_load_si512(&qm->T_row_l[1][o]), _mm512_load_si512(&qm->T_row_h[1][o]), &m1l, &m1h);
            gf256_mul_soa_x4(vl2l, vl2h, _mm512_load_si512(&qm->T_row_l[2][o]), _mm512_load_si512(&qm->T_row_h[2][o]), &m2l, &m2h);
            tl[hf] = _mm512_ternarylogic_epi64(_mm512_load_si512(&qm->T_row_l[0][o]), m1l, m2l, 0x96);
            th[hf] = _mm512_ternarylogic_epi64(_mm512_load_si512(&qm->T_row_h[0][o]), m1h, m2h, 0x96);
            el[hf] = _mm512_load_si512(&qm->Efl_a[o]); eh[hf] = _mm512_load_si512(&qm->Efh_a[o]);
            _mm512_store_si512(&qm->Tfl_a[o], tl[hf]); _mm512_store_si512(&qm->Tfh_a[o], th[hf]);
        }
        __m512i tel, tol, teh, toh, eel, eol, eeh, eoh;
        deinterleave_x4(tl[0], tl[1], &tel, &tol); deinterleave_x4(th[0], th[1], &teh, &toh);
        deinterleave_x4(el[0], el[1], &eel, &eol); deinterleave_x4(eh[0], eh[1], &eeh, &eoh);
        gf256_madd_unred_soa_x4(tel, teh, eel, eeh, &fa0);
        gf256_madd_unred_soa_x4(tol, toh, eol, eoh, &fa1);
        gf256_madd_unred_soa_x4(_mm512_xor_si512(tel, tol), _mm512_xor_si512(teh, toh), _mm512_xor_si512(eel, eol), _mm512_xor_si512(eeh, eoh), &fa2);
    }
    pf->hdr.fsc_s0[0] = gf256_acc_finish(&fa0); pf->hdr.fsc_s1[0] = gf256_acc_finish(&fa1); pf->hdr.fsc_s2[0] = gf256_acc_finish(&fa2);

    qrom256_f0_ntt_ctx_t ntt_ctx = { qm->Tfl_a, qm->Tfh_a, qm->F_buf[0] };
    pool_run(pool, qrom256_f0_ntt_worker, &ntt_ctx);

    gf128_t *Tfcl = qm->Tfl_a, *Tfch = qm->Tfh_a, *Tfnl = qm->Tfl_b, *Tfnh = qm->Tfh_b;
    gf128_t *Efcl = qm->Efl_a, *Efch = qm->Efh_a, *Efnl = qm->Efl_b, *Efnh = qm->Efh_b;
    uint32_t fcur = N_K;
    int fri_r = 0;
    if (out_ch) {
        out_ch->lam  = lam;
        out_ch->lam2 = lam2;
        gf256_build_eq_table_lsb(z_open, LOG_INTERLEAVE, out_ch->eq_row);
    }
    for (int i = 0; i < LOG_K; i++) {
        gf256_t msg[3] = { pf->hdr.fsc_s0[i], pf->hdr.fsc_s1[i], pf->hdr.fsc_s2[i] };
        qrom_fs_absorb(&fs, msg, sizeof(msg));
        gf256_t zi = qrom_fs_squeeze_gf256(&fs, 500u + (uint32_t)i);
        if (out_ch) out_ch->z_fri[i] = zi;
        uint32_t f_nout = N_RS >> (i + 1);
        qrom256_fri_fold_ctx_t ffc = { qm->F_buf[i], qm->F_buf[i + 1], f_nout, i, zi };
        if (f_nout >= (uint32_t)(nt * 16)) pool_run(pool, qrom256_fri_fold_worker, &ffc);
        else                               qrom256_fri_fold_worker(0, 1, &ffc, NULL);

        if ((i % 2 == 0) && fri_r < FRI_COMMIT_ROUNDS) {
            uint32_t nl = f_nout >> 2;
            qrom256_fri_mc_ctx_t mc = { qm->F_buf[i + 1], qm->fri_trees[fri_r], nl };
            pool_run(pool, qrom256_fri_mc_worker, &mc);
            for (uint32_t lv = (uint32_t)(nt >> 1); lv >= 1; lv >>= 1)
                for (uint32_t k = 0; k < lv; k++)
                    qrom_parent_dig(qm->fri_trees[fri_r][2 * (lv + k)], qm->fri_trees[fri_r][2 * (lv + k) + 1], qm->fri_trees[fri_r][lv + k]);
            memcpy(pf->hdr.fri_roots[fri_r], qm->fri_trees[fri_r][1], QROM_DIGEST_BYTES);
#ifdef QROM_RS17
            if      (fri_r == 0) memcpy(pf->hdr.fri0_cap, &qm->fri_trees[0][QROM_F0_CAP_LEN], sizeof(pf->hdr.fri0_cap));
            else if (fri_r == 1) memcpy(pf->hdr.fri1_cap, &qm->fri_trees[1][QROM_F1_CAP_LEN], sizeof(pf->hdr.fri1_cap));
            else if (fri_r == 2) memcpy(pf->hdr.fri2_cap, &qm->fri_trees[2][QROM_F2_CAP_LEN], sizeof(pf->hdr.fri2_cap));
            else if (fri_r == 3) memcpy(pf->hdr.fri3_cap, &qm->fri_trees[3][QROM_F3_CAP_LEN], sizeof(pf->hdr.fri3_cap));
#endif
            qrom_fs_absorb(&fs, pf->hdr.fri_roots[fri_r], QROM_DIGEST_BYTES);
            fri_r++;
        }
        if (i + 1 < LOG_K) {
            fcur >>= 1;
            qrom256_sc_soa_ctx_t mc = { .T_lo_in = { Tfcl }, .T_hi_in = { Tfch }, .E_lo_in = { Efcl }, .E_hi_in = { Efch },
                                         .T_lo_out = { Tfnl }, .T_hi_out = { Tfnh }, .E_lo_out = { Efnl }, .E_hi_out = { Efnh },
                                         .n_polys = 1, .t_is_base = 0, .n_out = fcur, .ch = zi };
            s0 = s1 = s2 = gf256_zero();
            if (fcur >= (uint32_t)(nt * 8)) {
                pool_run(pool, qrom256_sc_soa_worker, &mc);
                for (int t = 0; t < nt; t++) { s0 = gf256_add(s0, mc.p_s0[t]); s1 = gf256_add(s1, mc.p_s1[t]); s2 = gf256_add(s2, mc.p_s2[t]); }
            } else {
                qrom256_sc_soa_worker(0, 1, &mc, NULL); s0 = mc.p_s0[0]; s1 = mc.p_s1[0]; s2 = mc.p_s2[0];
            }
            pf->hdr.fsc_s0[i + 1] = s0; pf->hdr.fsc_s1[i + 1] = s1; pf->hdr.fsc_s2[i + 1] = s2;
            gf128_t *t;
            t = Tfcl; Tfcl = Tfnl; Tfnl = t; t = Tfch; Tfch = Tfnh; Tfnh = t;
            t = Efcl; Efcl = Efnl; Efnl = t; t = Efch; Efch = Efnh; Efnh = t;
        }
    }
    memcpy(pf->hdr.F9, qm->F_buf[9], sizeof(pf->hdr.F9));
    qrom_fs_absorb(&fs, pf->hdr.F9, sizeof(pf->hdr.F9));

    if (out_ch) memcpy(out_ch->pow_fs_rate, fs.st, 32);
    if (pow_bits > 0) {
        qg_pow_ctx_t pctx; memcpy(pctx.fs_rate, fs.st, 32);
        pctx.pow_bits = pow_bits; atomic_store(&pctx.found, 0); pctx.winner_nonce = 0;
        pool_run(pool, qg_pow_grind_worker, &pctx);
        pf->hdr.pow_nonce = pctx.winner_nonce;
        qrom_fs_absorb(&fs, &pf->hdr.pow_nonce, sizeof(uint64_t));
    } else pf->hdr.pow_nonce = 0;

    for (int q = 0; q < n_queries; q++) {
        uint32_t idx = qrom_fs_squeeze_u32(&fs, 1000u + (uint32_t)q) & (N_LEAVES0 - 1u);
        pf->queries[q].leaf_idx0 = idx;
        if (out_ch) out_ch->query_indices[q] = idx;
        uint32_t node = N_LEAVES0 + idx;
        for (int d = 0; d < LOG_RS - 1; d++) { memcpy(pf->queries[q].path0[d], qm->tree0[node ^ 1u], QROM_DIGEST_BYTES); node >>= 1; }
        uint32_t cur_idx = idx;
        for (int r = 0; r < FRI_COMMIT_ROUNDS; r++) {
            uint32_t grp = cur_idx >> 2;
            memcpy(pf->queries[q].fri_leaf[r], &qm->F_buf[2 * r + 1][4 * grp], 4 * sizeof(gf256_t));
            uint32_t fn = FRI_N_LEAVES[r] + grp;
            for (int d = 0; d < FRI_DEPTH[r]; d++) { memcpy(pf->queries[q].fri_path[r][d], qm->fri_trees[r][fn ^ 1u], QROM_DIGEST_BYTES); fn >>= 1; }
            cur_idx = grp;
        }
    }
    qrom256_qeval_ctx_t qe;
    for (int c = 0; c < QROM_N_CHUNKS; c++) { qe.polys_lo[c] = pm->polys_lo[c]; qe.polys_hi[c] = pm->polys_hi[c]; }
    qe.pf = pf;
    pool_run(pool, qrom256_qeval_worker, &qe);
}

static inline void qrom256_stark_prove(
    ccd_pool_t *pool, qrom256_mem_t *qm, const qg_lin_sys_t *sys,
    const uint8_t fs_pub_digest[32], int n_queries, int pow_bits,
    qg_wit_mutate_fn mut_fn, void *mut_ctx, qrom256_proof_t *pf
) {
    qrom256_stark_prove_ex(pool, qm, sys, fs_pub_digest, n_queries, pow_bits, mut_fn, mut_ctx, pf, NULL);
}

#endif /* QG_QROM256_TOP_H */
