#ifndef QG_QROM256_VERIFIER_H
#define QG_QROM256_VERIFIER_H

#include "qg_qrom256_prover.h"

/* ==================== AVX-512 VECTORIZED ADDER + 3B + STAGE 4 + STAGE 5 ==================== */

typedef struct {
    gf128_t S_l[16384], S_h[16384], A_l[16384], A_h[16384], C_l[16384], C_h[16384];
    gf128_t N_l[16384], N_h[16384], P_l[16384], P_h[16384], I_l[16384], I_h[16384];
    gf256_t eq_suf[16384];
    gf128_t eq_l[16384], eq_h[16384];
} qrom256_adder_scratch_t;

static void qrom256_run_adder_zerocheck(
    const uint8_t *poly0, qrom256_adder_scratch_t *ascr, qrom_fs_t *fs,
    gf256_t add_q0[ADDER_VARS], gf256_t add_q2[ADDER_VARS], gf256_t add_q3[ADDER_VARS],
    gf256_t add_claims[5], gf256_t z_add_out[ADDER_VARS]
) {
    gf256_t r_add[ADDER_VARS];
    for (int k = 0; k < ADDER_VARS; k++) r_add[k] = qrom_fs_squeeze_gf256(fs, 120u + (uint32_t)k);
    gf256_t gam = qrom_fs_squeeze_gf256(fs, 140), gam2 = gf256_sq(gam);
    __m512i vgam_l = gf128_bcast_x4(gam.lo), vgam_h = gf128_bcast_x4(gam.hi);
    __m512i vg2_l  = gf128_bcast_x4(gam2.lo), vg2_h = gf128_bcast_x4(gam2.hi);

    gf128_t *S_l = ascr->S_l, *S_h = ascr->S_h, *A_l = ascr->A_l, *A_h = ascr->A_h, *C_l = ascr->C_l, *C_h = ascr->C_h;
    gf128_t *N_l = ascr->N_l, *N_h = ascr->N_h, *P_l = ascr->P_l, *P_h = ascr->P_h, *I_l = ascr->I_l, *I_h = ascr->I_h;
    memset(S_h, 0, sizeof(ascr->S_h)); memset(A_h, 0, sizeof(ascr->A_h)); memset(C_h, 0, sizeof(ascr->C_h));
    memset(N_h, 0, sizeof(ascr->N_h)); memset(P_h, 0, sizeof(ascr->P_h)); memset(I_h, 0, sizeof(ascr->I_h));

    for (uint32_t v = 0; v < 256; v++) {
        uint32_t h = QG_HASH_LIMIT + v;
        int cbits[64];
        for (int i = 0; i < 64; i++) cbits[i] = qg_poly0_get_bit(poly0, h, 16 + (i >> 3), i & 7);
        for (int i = 0; i < 64; i++) {
            uint32_t u = (v << 6) | (uint32_t)i;
            S_l[u] = qg_poly0_get_bit(poly0, h,  0 + (i >> 3), i & 7) ? gf128_one() : gf128_zero();
            A_l[u] = qg_poly0_get_bit(poly0, h,  8 + (i >> 3), i & 7) ? gf128_one() : gf128_zero();
            P_l[u] = qg_poly0_get_bit(poly0, h, 24 + (i >> 3), i & 7) ? gf128_one() : gf128_zero();
            C_l[u] = cbits[i] ? gf128_one() : gf128_zero();
            N_l[u] = ((i < 63) ? cbits[i + 1] : 0) ? gf128_one() : gf128_zero();
            I_l[u] = (i == 0) ? gf128_one() : gf128_zero();
        }
    }

    gf256_t *eq_suf = ascr->eq_suf;
    gf128_t *eq_l = ascr->eq_l, *eq_h = ascr->eq_h;
    uint32_t cur = 16384;
    for (int k = 0; k < ADDER_VARS; k++) {
        uint32_t half = cur >> 1;
        gf256_build_eq_table_lsb(r_add + k + 1, ADDER_VARS - 1 - k, eq_suf);
        for (uint32_t p = 0; p < half; p++) { eq_l[p] = eq_suf[p].lo; eq_h[p] = eq_suf[p].hi; }

        gf256_t q0 = gf256_zero(), q2 = gf256_zero(), q3 = gf256_zero();
        if (half >= 4) {
            gf256_unred_acc_t acc0, acc2, acc3;
            gf256_acc_zero(&acc0); gf256_acc_zero(&acc2); gf256_acc_zero(&acc3);
            for (uint32_t p = 0; p < half; p += 4) {
                __m512i sl0, sl1, sh0, sh1, al0, al1, ah0, ah1, cl0, cl1, ch0, ch1;
                __m512i nl0, nl1, nh0, nh1, pl0, pl1, ph0, ph1, il0, il1, ih0, ih1;
                deinterleave_x4(_mm512_loadu_si512(&S_l[2*p]), _mm512_loadu_si512(&S_l[2*p+4]), &sl0, &sl1);
                deinterleave_x4(_mm512_loadu_si512(&S_h[2*p]), _mm512_loadu_si512(&S_h[2*p+4]), &sh0, &sh1);
                deinterleave_x4(_mm512_loadu_si512(&A_l[2*p]), _mm512_loadu_si512(&A_l[2*p+4]), &al0, &al1);
                deinterleave_x4(_mm512_loadu_si512(&A_h[2*p]), _mm512_loadu_si512(&A_h[2*p+4]), &ah0, &ah1);
                deinterleave_x4(_mm512_loadu_si512(&C_l[2*p]), _mm512_loadu_si512(&C_l[2*p+4]), &cl0, &cl1);
                deinterleave_x4(_mm512_loadu_si512(&C_h[2*p]), _mm512_loadu_si512(&C_h[2*p+4]), &ch0, &ch1);
                deinterleave_x4(_mm512_loadu_si512(&N_l[2*p]), _mm512_loadu_si512(&N_l[2*p+4]), &nl0, &nl1);
                deinterleave_x4(_mm512_loadu_si512(&N_h[2*p]), _mm512_loadu_si512(&N_h[2*p+4]), &nh0, &nh1);
                deinterleave_x4(_mm512_loadu_si512(&P_l[2*p]), _mm512_loadu_si512(&P_l[2*p+4]), &pl0, &pl1);
                deinterleave_x4(_mm512_loadu_si512(&P_h[2*p]), _mm512_loadu_si512(&P_h[2*p+4]), &ph0, &ph1);
                deinterleave_x4(_mm512_loadu_si512(&I_l[2*p]), _mm512_loadu_si512(&I_l[2*p+4]), &il0, &il1);
                deinterleave_x4(_mm512_loadu_si512(&I_h[2*p]), _mm512_loadu_si512(&I_h[2*p+4]), &ih0, &ih1);

                __m512i dsl = _mm512_xor_si512(sl0, sl1), dsh = _mm512_xor_si512(sh0, sh1);
                __m512i dal = _mm512_xor_si512(al0, al1), dah = _mm512_xor_si512(ah0, ah1);
                __m512i dcl = _mm512_xor_si512(cl0, cl1), dch = _mm512_xor_si512(ch0, ch1);
                __m512i dnl = _mm512_xor_si512(nl0, nl1), dnh = _mm512_xor_si512(nh0, nh1);
                __m512i dpl = _mm512_xor_si512(pl0, pl1), dph = _mm512_xor_si512(ph0, ph1);
                __m512i dil = _mm512_xor_si512(il0, il1), dih = _mm512_xor_si512(ih0, ih1);

                __m512i ehl = _mm512_loadu_si512(&eq_l[p]), ehh = _mm512_loadu_si512(&eq_h[p]);
                gf256_unred_acc_t *accs[3] = { &acc0, &acc2, &acc3 };
                for (int t = 0; t < 3; t++) {
                    __m512i svl = (t == 0) ? sl0 : (t == 1) ? _mm512_xor_si512(sl0, gf128_mul_x_x4(dsl)) : _mm512_xor_si512(_mm512_xor_si512(sl0, gf128_mul_x_x4(dsl)), dsl);
                    __m512i svh = (t == 0) ? sh0 : (t == 1) ? _mm512_xor_si512(sh0, gf128_mul_x_x4(dsh)) : _mm512_xor_si512(_mm512_xor_si512(sh0, gf128_mul_x_x4(dsh)), dsh);
                    __m512i avl = (t == 0) ? al0 : (t == 1) ? _mm512_xor_si512(al0, gf128_mul_x_x4(dal)) : _mm512_xor_si512(_mm512_xor_si512(al0, gf128_mul_x_x4(dal)), dal);
                    __m512i avh = (t == 0) ? ah0 : (t == 1) ? _mm512_xor_si512(ah0, gf128_mul_x_x4(dah)) : _mm512_xor_si512(_mm512_xor_si512(ah0, gf128_mul_x_x4(dah)), dah);
                    __m512i cvl = (t == 0) ? cl0 : (t == 1) ? _mm512_xor_si512(cl0, gf128_mul_x_x4(dcl)) : _mm512_xor_si512(_mm512_xor_si512(cl0, gf128_mul_x_x4(dcl)), dcl);
                    __m512i cvh = (t == 0) ? ch0 : (t == 1) ? _mm512_xor_si512(ch0, gf128_mul_x_x4(dch)) : _mm512_xor_si512(_mm512_xor_si512(ch0, gf128_mul_x_x4(dch)), dch);
                    __m512i nvl = (t == 0) ? nl0 : (t == 1) ? _mm512_xor_si512(nl0, gf128_mul_x_x4(dnl)) : _mm512_xor_si512(_mm512_xor_si512(nl0, gf128_mul_x_x4(dnl)), dnl);
                    __m512i nvh = (t == 0) ? nh0 : (t == 1) ? _mm512_xor_si512(nh0, gf128_mul_x_x4(dnh)) : _mm512_xor_si512(_mm512_xor_si512(nh0, gf128_mul_x_x4(dnh)), dnh);
                    __m512i pvl = (t == 0) ? pl0 : (t == 1) ? _mm512_xor_si512(pl0, gf128_mul_x_x4(dpl)) : _mm512_xor_si512(_mm512_xor_si512(pl0, gf128_mul_x_x4(dpl)), dpl);
                    __m512i pvh = (t == 0) ? ph0 : (t == 1) ? _mm512_xor_si512(ph0, gf128_mul_x_x4(dph)) : _mm512_xor_si512(_mm512_xor_si512(ph0, gf128_mul_x_x4(dph)), dph);
                    __m512i ivl = (t == 0) ? il0 : (t == 1) ? _mm512_xor_si512(il0, gf128_mul_x_x4(dil)) : _mm512_xor_si512(_mm512_xor_si512(il0, gf128_mul_x_x4(dil)), dil);
                    __m512i ivh = (t == 0) ? ih0 : (t == 1) ? _mm512_xor_si512(ih0, gf128_mul_x_x4(dih)) : _mm512_xor_si512(_mm512_xor_si512(ih0, gf128_mul_x_x4(dih)), dih);

                    __m512i e1l = _mm512_xor_si512(_mm512_xor_si512(avl, pvl), _mm512_xor_si512(svl, cvl));
                    __m512i e1h = _mm512_xor_si512(_mm512_xor_si512(avh, pvh), _mm512_xor_si512(svh, cvh));
                    __m512i psl, psh, c_psl, c_psh, e3l, e3h, g_e2l, g_e2h, g2_e3l, g2_e3h;
                    gf256_mul_soa_x4(pvl, pvh, svl, svh, &psl, &psh);
                    gf256_mul_soa_x4(cvl, cvh, _mm512_xor_si512(pvl, svl), _mm512_xor_si512(pvh, svh), &c_psl, &c_psh);
                    __m512i e2l = _mm512_xor_si512(nvl, _mm512_xor_si512(psl, c_psl));
                    __m512i e2h = _mm512_xor_si512(nvh, _mm512_xor_si512(psh, c_psh));
                    gf256_mul_soa_x4(ivl, ivh, cvl, cvh, &e3l, &e3h);
                    gf256_mul_soa_x4(vgam_l, vgam_h, e2l, e2h, &g_e2l, &g_e2h);
                    gf256_mul_soa_x4(vg2_l, vg2_h, e3l, e3h, &g2_e3l, &g2_e3h);
                    __m512i totl = _mm512_ternarylogic_epi64(e1l, g_e2l, g2_e3l, 0x96);
                    __m512i toth = _mm512_ternarylogic_epi64(e1h, g_e2h, g2_e3h, 0x96);
                    gf256_madd_unred_soa_x4(ehl, ehh, totl, toth, accs[t]);
                }
            }
            q0 = gf256_acc_finish(&acc0); q2 = gf256_acc_finish(&acc2); q3 = gf256_acc_finish(&acc3);
        } else {
            gf128_t nw[3] = { gf128_zero(), g_w2_ext, g_w3_ext };
            gf256_t *qs[3] = { &q0, &q2, &q3 };
            for (uint32_t p = 0; p < half; p++) {
                gf256_t s0 = { S_l[2*p], S_h[2*p] }, ds = gf256_add(s0, (gf256_t){ S_l[2*p+1], S_h[2*p+1] });
                gf256_t a0 = { A_l[2*p], A_h[2*p] }, da = gf256_add(a0, (gf256_t){ A_l[2*p+1], A_h[2*p+1] });
                gf256_t c0 = { C_l[2*p], C_h[2*p] }, dc = gf256_add(c0, (gf256_t){ C_l[2*p+1], C_h[2*p+1] });
                gf256_t n0 = { N_l[2*p], N_h[2*p] }, dn = gf256_add(n0, (gf256_t){ N_l[2*p+1], N_h[2*p+1] });
                gf256_t p0 = { P_l[2*p], P_h[2*p] }, dp = gf256_add(p0, (gf256_t){ P_l[2*p+1], P_h[2*p+1] });
                gf256_t i0 = { I_l[2*p], I_h[2*p] }, di = gf256_add(i0, (gf256_t){ I_l[2*p+1], I_h[2*p+1] });
                for (int t = 0; t < 3; t++) {
                    gf256_t sv = gf256_add(s0, gf256_mul_base(ds, nw[t])), av = gf256_add(a0, gf256_mul_base(da, nw[t]));
                    gf256_t cv = gf256_add(c0, gf256_mul_base(dc, nw[t])), nv = gf256_add(n0, gf256_mul_base(dn, nw[t]));
                    gf256_t pv = gf256_add(p0, gf256_mul_base(dp, nw[t])), iv = gf256_add(i0, gf256_mul_base(di, nw[t]));
                    gf256_t e1 = gf256_add(gf256_add(av, pv), gf256_add(sv, cv));
                    gf256_t e2 = gf256_add(nv, gf256_add(gf256_mul(pv, sv), gf256_mul(cv, gf256_add(pv, sv))));
                    *qs[t] = gf256_add(*qs[t], gf256_mul(eq_suf[p], gf256_add(e1, gf256_add(gf256_mul(gam, e2), gf256_mul(gam2, gf256_mul(iv, cv))))));
                }
            }
        }
        add_q0[k] = q0; add_q2[k] = q2; add_q3[k] = q3;
        gf256_t msg[3] = { q0, q2, q3 }; qrom_fs_absorb(fs, msg, sizeof(msg));
        gf256_t zk = qrom_fs_squeeze_gf256(fs, 145u + (uint32_t)k);
        z_add_out[k] = zk;
        for (uint32_t p = 0; p < half; p++) {
            gf256_t s = gf256_add((gf256_t){S_l[2*p],S_h[2*p]}, gf256_mul(zk, gf256_add((gf256_t){S_l[2*p],S_h[2*p]}, (gf256_t){S_l[2*p+1],S_h[2*p+1]})));
            gf256_t a = gf256_add((gf256_t){A_l[2*p],A_h[2*p]}, gf256_mul(zk, gf256_add((gf256_t){A_l[2*p],A_h[2*p]}, (gf256_t){A_l[2*p+1],A_h[2*p+1]})));
            gf256_t c = gf256_add((gf256_t){C_l[2*p],C_h[2*p]}, gf256_mul(zk, gf256_add((gf256_t){C_l[2*p],C_h[2*p]}, (gf256_t){C_l[2*p+1],C_h[2*p+1]})));
            gf256_t n = gf256_add((gf256_t){N_l[2*p],N_h[2*p]}, gf256_mul(zk, gf256_add((gf256_t){N_l[2*p],N_h[2*p]}, (gf256_t){N_l[2*p+1],N_h[2*p+1]})));
            gf256_t pv= gf256_add((gf256_t){P_l[2*p],P_h[2*p]}, gf256_mul(zk, gf256_add((gf256_t){P_l[2*p],P_h[2*p]}, (gf256_t){P_l[2*p+1],P_h[2*p+1]})));
            gf256_t iv= gf256_add((gf256_t){I_l[2*p],I_h[2*p]}, gf256_mul(zk, gf256_add((gf256_t){I_l[2*p],I_h[2*p]}, (gf256_t){I_l[2*p+1],I_h[2*p+1]})));
            S_l[p]=s.lo; S_h[p]=s.hi; A_l[p]=a.lo; A_h[p]=a.hi; C_l[p]=c.lo; C_h[p]=c.hi;
            N_l[p]=n.lo; N_h[p]=n.hi; P_l[p]=pv.lo; P_h[p]=pv.hi; I_l[p]=iv.lo; I_h[p]=iv.hi;
        }
        cur = half;
    }
    add_claims[0] = (gf256_t){ S_l[0], S_h[0] }; add_claims[1] = (gf256_t){ A_l[0], A_h[0] };
    add_claims[2] = (gf256_t){ C_l[0], C_h[0] }; add_claims[3] = (gf256_t){ N_l[0], N_h[0] };
    add_claims[4] = (gf256_t){ P_l[0], P_h[0] };
}

static void compute_grostl_wmix_gf256(const gf256_t eq_c[64], const int *shift_arr, gf256_t W_mix[64]) {
    for (int col_src = 0; col_src < 8; col_src++) {
        for (int k = 0; k < 8; k++) {
            int c_src = 8 * col_src + k, col_dst = (col_src - shift_arr[k] + 8) & 7;
            gf256_t w = gf256_zero();
            for (int i = 0; i < 8; i++)
                w = gf256_add(w, gf256_mul_base(eq_c[8 * col_dst + i], iota8_gf128(GROSTL_CIRC[(k - i + 8) & 7])));
            W_mix[c_src] = w;
        }
    }
}

static void compute_wiring_coeffs_gf256(gf256_t eta, gf256_t a_st[12], gf256_t d_st[12], gf256_t eta_pow[21]) {
    eta_pow[0] = gf256_one();
    for (int i = 1; i <= 20; i++) eta_pow[i] = gf256_mul(eta_pow[i - 1], eta);
    a_st[0] = gf256_add(eta_pow[0], eta_pow[20]); d_st[0] = gf256_zero();
    for (int r = 0; r < 9; r++) { a_st[1 + r] = eta_pow[10 + r]; d_st[1 + r] = eta_pow[1 + r]; }
    a_st[10] = eta_pow[19]; d_st[10] = eta_pow[20];
    a_st[11] = eta_pow[20]; d_st[11] = gf256_zero();
}

/* Build 4 x 8 KB L1D-hot VPSHUFB Nibble-LUTs for 256-bit Moore-Frobenius Map!
 *   Phi_alpha(x_lo + Z * x_hi):
 *     bits 0..127 (`x_lo`) -> `q_ll` (.lo output), `q_lh` (.hi output)
 *     bits 128..255 (`x_hi`) -> `q_hl` (.lo output), `q_hh` (.hi output) */
typedef struct {
    __m512i q_ll_lo[16][4], q_ll_hi[16][4];
    __m512i q_lh_lo[16][4], q_lh_hi[16][4];
    __m512i q_hl_lo[16][4], q_hl_hi[16][4];
    __m512i q_hh_lo[16][4], q_hh_hi[16][4];
} frob256_vpshufb_t;

static void build_frob256_vpshufb(gf256_t alpha, gf256_t q_w_out[256], frob256_vpshufb_t *fb) {
    gf256_t c_frob[256], e_cur[256];
    c_frob[0] = gf256_one();
    for (int k = 1; k < 256; k++) c_frob[k] = gf256_mul(c_frob[k - 1], alpha);
    for (int w = 0; w < 256; w++) {
        e_cur[w] = gf256_zero();
        if (w < 128) e_cur[w].lo.w[w >> 5] = 1u << (w & 31);
        else         e_cur[w].hi.w[(w - 128) >> 5] = 1u << ((w - 128) & 31);
        q_w_out[w] = gf256_zero();
    }
    for (int k = 0; k < 256; k++) {
        gf256_t ck = c_frob[k];
        for (int w = 0; w < 256; w++) {
            q_w_out[w] = gf256_add(q_w_out[w], gf256_mul(ck, e_cur[w]));
            e_cur[w] = gf256_sq(e_cur[w]);
        }
    }
    if (fb) {
        for (int row = 0; row < 16; row++) {
            gf128_t b_ll[8], b_lh[8], b_hl[8], b_hh[8];
            for (int b = 0; b < 8; b++) {
                b_ll[b] = q_w_out[8 * row + b].lo;
                b_lh[b] = q_w_out[8 * row + b].hi;
                b_hl[b] = q_w_out[128 + 8 * row + b].lo;
                b_hh[b] = q_w_out[128 + 8 * row + b].hi;
            }
            build_vpshufb_byte_row(b_ll, fb->q_ll_lo[row], fb->q_ll_hi[row]);
            build_vpshufb_byte_row(b_lh, fb->q_lh_lo[row], fb->q_lh_hi[row]);
            build_vpshufb_byte_row(b_hl, fb->q_hl_lo[row], fb->q_hl_hi[row]);
            build_vpshufb_byte_row(b_hh, fb->q_hh_lo[row], fb->q_hh_hi[row]);
        }
    }
}

static inline __attribute__((always_inline)) void apply_frob256_16x_soa(
    const __m512i in_lo[4], const __m512i in_hi[4], const frob256_vpshufb_t *fb,
    __m512i out_lo[4], __m512i out_hi[4]
) {
    __m512i ll[4], lh[4], hl[4], hh[4];
    apply_vpshufb_16x_zmm4(in_lo, fb->q_ll_lo, fb->q_ll_hi, ll);
    apply_vpshufb_16x_zmm4(in_lo, fb->q_lh_lo, fb->q_lh_hi, lh);
    apply_vpshufb_16x_zmm4(in_hi, fb->q_hl_lo, fb->q_hl_hi, hl);
    apply_vpshufb_16x_zmm4(in_hi, fb->q_hh_lo, fb->q_hh_hi, hh);
    for (int k = 0; k < 4; k++) {
        out_lo[k] = _mm512_xor_si512(ll[k], hl[k]);
        out_hi[k] = _mm512_xor_si512(lh[k], hh[k]);
    }
}

/* Stage 4 O2: 100% 512-bit VPSHUFB + VPCLMULQDQ SoA Worker! */
typedef struct {
    const uint8_t           *polys[N_POLYS];
    const gf128_t           *Wp_l, *Wp_h, *Wq_l, *Wq_h;
    const gf256_t           *eq_hi;
    int                      has_q512, B_q_start;
    const gf128_t           *WBM_l, *WBM_h, *WBO_l, *WBO_h;
    const gf256_t           *eq_w_hi;
    const gf128_t           *WCM_l, *WCM_h;
    gf256_t                  w_c_hh0, w_c_hh1, mu, mu2;
    const frob256_vpshufb_t *fb;
    gf128_t                 *T_lo[N_POLYS], *E_lo[N_POLYS], *E_hi[N_POLYS];
    gf256_t                  p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} qrom256_o2_soa_ctx_t;

static void qrom256_o2_soa_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qrom256_o2_soa_ctx_t *ctx = (qrom256_o2_soa_ctx_t *)vctx;
    uint32_t hh_per = N_HH / (uint32_t)nt, hh0 = (uint32_t)tid * hh_per, hh1 = hh0 + hh_per;
    __m512i vmu_l  = gf128_bcast_x4(ctx->mu.lo),  vmu_h  = gf128_bcast_x4(ctx->mu.hi);
    __m512i vmu2_l = gf128_bcast_x4(ctx->mu2.lo), vmu2_h = gf128_bcast_x4(ctx->mu2.hi);
    __m512i s0_l = _mm512_setzero_si512(), s0_h = _mm512_setzero_si512();
    __m512i s1_l = _mm512_setzero_si512(), s1_h = _mm512_setzero_si512();
    __m512i s2_l = _mm512_setzero_si512(), s2_h = _mm512_setzero_si512();

    for (int m = 0; m < N_POLYS; m++) {
        const __m512i *pm512 = (const __m512i *)ctx->polys[m];
        const gf128_t *wpl = ctx->Wp_l + (size_t)m * 2048u, *wph = ctx->Wp_h + (size_t)m * 2048u;
        const gf128_t *wql = ctx->Wq_l + (size_t)m * 2048u, *wqh = ctx->Wq_h + (size_t)m * 2048u;
        gf128_t *Tl = ctx->T_lo[m], *El = ctx->E_lo[m], *Eh = ctx->E_hi[m];

        for (uint32_t hh = hh0; hh < hh1; hh++) {
            __m512i veh_l  = gf128_bcast_x4(ctx->eq_hi[hh].lo),   veh_h  = gf128_bcast_x4(ctx->eq_hi[hh].hi);
            __m512i vewh_l = gf128_bcast_x4(ctx->eq_w_hi[hh].lo), vewh_h = gf128_bcast_x4(ctx->eq_w_hi[hh].hi);
            int is_q = (ctx->has_q512 && (int)hh >= ctx->B_q_start && (int)hh < (int)(N_HH - 2));
            const gf128_t *wml = is_q ? wql : wpl, *wmh = is_q ? wqh : wph;
            int is_c_blk = (m == 0 && hh >= (N_HH - 2u));
            gf256_t ech = (hh == N_HH - 2u) ? ctx->w_c_hh0 : ctx->w_c_hh1;
            __m512i vech_l = gf128_bcast_x4(ech.lo), vech_h = gf128_bcast_x4(ech.hi);
            uint32_t v_base = hh << 11;

            for (uint32_t u = 0; u < 2048; u += 16) {
                uint32_t blk = v_base + u;
                __m512i pin[4] = {
                    _mm512_load_si512(&pm512[(blk >> 2) + 0]), _mm512_load_si512(&pm512[(blk >> 2) + 1]),
                    _mm512_load_si512(&pm512[(blk >> 2) + 2]), _mm512_load_si512(&pm512[(blk >> 2) + 3])
                };
                __m512i t_out[4];
                apply_vpshufb_16x_zmm4(pin, g_beta_vpshufb_lo, g_beta_vpshufb_hi, t_out);
                _mm512_store_si512(&Tl[blk + 0], t_out[0]); _mm512_store_si512(&Tl[blk + 4], t_out[1]);
                _mm512_store_si512(&Tl[blk + 8], t_out[2]); _mm512_store_si512(&Tl[blk + 12], t_out[3]);

                __m512i wa_l[4], wa_h[4], eo_l[4], eo_h[4];
                for (int k = 0; k < 4; k++)
                    gf256_mul_soa_x4(veh_l, veh_h, _mm512_load_si512(&wml[u + 4*k]), _mm512_load_si512(&wmh[u + 4*k]), &wa_l[k], &wa_h[k]);
                apply_frob256_16x_soa(wa_l, wa_h, ctx->fb, eo_l, eo_h);

                if ((m == 0 && u < 512) || (m == 2 && u >= 1536)) {
                    const gf128_t *wbl = (m == 0) ? (ctx->WBM_l + u) : (ctx->WBO_l + (u - 1536));
                    const gf128_t *wbh = (m == 0) ? (ctx->WBM_h + u) : (ctx->WBO_h + (u - 1536));
                    __m512i wb_l[4], wb_h[4], eb_l[4], eb_h[4];
                    for (int k = 0; k < 4; k++)
                        gf256_mul_soa_x4(vewh_l, vewh_h, _mm512_load_si512(&wbl[4*k]), _mm512_load_si512(&wbh[4*k]), &wb_l[k], &wb_h[k]);
                    apply_frob256_16x_soa(wb_l, wb_h, ctx->fb, eb_l, eb_h);
                    for (int k = 0; k < 4; k++) {
                        __m512i ml, mh;
                        gf256_mul_soa_x4(vmu_l, vmu_h, eb_l[k], eb_h[k], &ml, &mh);
                        eo_l[k] = _mm512_xor_si512(eo_l[k], ml); eo_h[k] = _mm512_xor_si512(eo_h[k], mh);
                    }
                }
                if (is_c_blk && u < 256) {
                    const gf128_t *wcl = ctx->WCM_l + u, *wch = ctx->WCM_h + u;
                    __m512i wc_l[4], wc_h[4], ec_l[4], ec_h[4];
                    for (int k = 0; k < 4; k++)
                        gf256_mul_soa_x4(vech_l, vech_h, _mm512_load_si512(&wcl[4*k]), _mm512_load_si512(&wch[4*k]), &wc_l[k], &wc_h[k]);
                    apply_frob256_16x_soa(wc_l, wc_h, ctx->fb, ec_l, ec_h);
                    for (int k = 0; k < 4; k++) {
                        __m512i ml, mh;
                        gf256_mul_soa_x4(vmu2_l, vmu2_h, ec_l[k], ec_h[k], &ml, &mh);
                        eo_l[k] = _mm512_xor_si512(eo_l[k], ml); eo_h[k] = _mm512_xor_si512(eo_h[k], mh);
                    }
                }
                for (int k = 0; k < 4; k++) {
                    _mm512_store_si512(&El[blk + 4*k], eo_l[k]);
                    _mm512_store_si512(&Eh[blk + 4*k], eo_h[k]);
                }
                /* In Round 0, `T` lives strictly in the base field GF(2^128) (`T_hi == 0` -> only 2 base muls/pair!) */
                for (int pair = 0; pair < 4; pair += 2) {
                    __m512i tev, tod, eel, eol, eeh, eoh;
                    deinterleave_x4(t_out[pair], t_out[pair + 1], &tev, &tod);
                    deinterleave_x4(eo_l[pair], eo_l[pair + 1], &eel, &eol);
                    deinterleave_x4(eo_h[pair], eo_h[pair + 1], &eeh, &eoh);
                    __m512i td = _mm512_xor_si512(tev, tod);
                    __m512i edl = _mm512_xor_si512(eel, eol), edh = _mm512_xor_si512(eeh, eoh);
                    s0_l = _mm512_xor_si512(s0_l, gf128_mul_x4(tev, eel)); s0_h = _mm512_xor_si512(s0_h, gf128_mul_x4(tev, eeh));
                    s1_l = _mm512_xor_si512(s1_l, gf128_mul_x4(tod, eol)); s1_h = _mm512_xor_si512(s1_h, gf128_mul_x4(tod, eoh));
                    s2_l = _mm512_xor_si512(s2_l, gf128_mul_x4(td,  edl)); s2_h = _mm512_xor_si512(s2_h, gf128_mul_x4(td,  edh));
                }
            }
        }
    }
    ctx->p_s0[tid] = gf256_hsum_soa(s0_l, s0_h);
    ctx->p_s1[tid] = gf256_hsum_soa(s1_l, s1_h);
    ctx->p_s2[tid] = gf256_hsum_soa(s2_l, s2_h);
}

/* 4-way AVX-512 SoA Multi-Poly Sumcheck Fold + Eval (handles Stage 3B 16-stream, Stage 4 3-poly, and Stage 5 FRI!) */
typedef struct {
    const gf128_t *T_lo_in[16], *T_hi_in[16], *E_lo_in[16], *E_hi_in[16];
    gf128_t       *T_lo_out[16], *T_hi_out[16], *E_lo_out[16], *E_hi_out[16];
    int            n_polys;
    int            t_is_base; /* 1 on Round 1 when T_hi_in == NULL (saves 33% muls!) */
    uint32_t       n_out;
    gf256_t        ch;
    gf256_t        p_s0[MAX_WORKERS], p_s1[MAX_WORKERS], p_s2[MAX_WORKERS];
} qrom256_sc_soa_ctx_t;

static void qrom256_sc_soa_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qrom256_sc_soa_ctx_t *ctx = (qrom256_sc_soa_ctx_t *)vctx;
    uint32_t pairs = ctx->n_out >> 1, p_per = pairs / (uint32_t)nt;
    uint32_t p0 = (uint32_t)tid * p_per, p1 = (tid == nt - 1) ? pairs : (p0 + p_per);
    __m512i vcl = gf128_bcast_x4(ctx->ch.lo), vch = gf128_bcast_x4(ctx->ch.hi);
    gf256_unred_acc_t a0, a1, a2;
    gf256_acc_zero(&a0); gf256_acc_zero(&a1); gf256_acc_zero(&a2);
    gf256_t tail_s0 = gf256_zero(), tail_s1 = gf256_zero(), tail_s2 = gf256_zero();

    for (int m = 0; m < ctx->n_polys; m++) {
        const gf128_t *tli = ctx->T_lo_in[m], *thi = ctx->T_hi_in[m];
        const gf128_t *eli = ctx->E_lo_in[m], *ehi = ctx->E_hi_in[m];
        gf128_t *tlo = ctx->T_lo_out[m], *tho = ctx->T_hi_out[m];
        gf128_t *elo = ctx->E_lo_out[m], *eho = ctx->E_hi_out[m];
        uint32_t p = p0;
        for (; p + 4 <= p1; p += 4) {
            uint32_t oi = 2 * p;
            __m512i t_ol[2], t_oh[2], e_ol[2], e_oh[2];
            for (int hf = 0; hf < 2; hf++) {
                uint32_t o = oi + 4u * (uint32_t)hf, ii = 2u * o;
                __m512i tel, tol, eel, eol, eeh, eoh, me_l, me_h;
                deinterleave_x4(_mm512_loadu_si512(&tli[ii]), _mm512_loadu_si512(&tli[ii + 4]), &tel, &tol);
                deinterleave_x4(_mm512_loadu_si512(&eli[ii]), _mm512_loadu_si512(&eli[ii + 4]), &eel, &eol);
                deinterleave_x4(_mm512_loadu_si512(&ehi[ii]), _mm512_loadu_si512(&ehi[ii + 4]), &eeh, &eoh);
                if (ctx->t_is_base) {
                    __m512i dt = _mm512_xor_si512(tel, tol);
                    t_ol[hf] = _mm512_xor_si512(tel, gf128_mul_x4(vcl, dt));
                    t_oh[hf] = gf128_mul_x4(vch, dt);
                } else {
                    __m512i teh, toh, mt_l, mt_h;
                    deinterleave_x4(_mm512_loadu_si512(&thi[ii]), _mm512_loadu_si512(&thi[ii + 4]), &teh, &toh);
                    gf256_mul_soa_x4(vcl, vch, _mm512_xor_si512(tel, tol), _mm512_xor_si512(teh, toh), &mt_l, &mt_h);
                    t_ol[hf] = _mm512_xor_si512(tel, mt_l); t_oh[hf] = _mm512_xor_si512(teh, mt_h);
                }
                gf256_mul_soa_x4(vcl, vch, _mm512_xor_si512(eel, eol), _mm512_xor_si512(eeh, eoh), &me_l, &me_h);
                e_ol[hf] = _mm512_xor_si512(eel, me_l); e_oh[hf] = _mm512_xor_si512(eeh, me_h);
                _mm512_storeu_si512(&tlo[o], t_ol[hf]); _mm512_storeu_si512(&tho[o], t_oh[hf]);
                _mm512_storeu_si512(&elo[o], e_ol[hf]); _mm512_storeu_si512(&eho[o], e_oh[hf]);
            }
            __m512i tel, tol, teh, toh, eel, eol, eeh, eoh;
            deinterleave_x4(t_ol[0], t_ol[1], &tel, &tol); deinterleave_x4(t_oh[0], t_oh[1], &teh, &toh);
            deinterleave_x4(e_ol[0], e_ol[1], &eel, &eol); deinterleave_x4(e_oh[0], e_oh[1], &eeh, &eoh);
            gf256_madd_unred_soa_x4(tel, teh, eel, eeh, &a0);
            gf256_madd_unred_soa_x4(tol, toh, eol, eoh, &a1);
            gf256_madd_unred_soa_x4(_mm512_xor_si512(tel, tol), _mm512_xor_si512(teh, toh),
                                    _mm512_xor_si512(eel, eol), _mm512_xor_si512(eeh, eoh), &a2);
        }
        for (; p < p1; p++) {
            uint32_t j0 = 2 * p, j1 = 2 * p + 1;
            gf256_t t00 = { tli[2*j0], ctx->t_is_base ? gf128_zero() : thi[2*j0] };
            gf256_t t01 = { tli[2*j0+1], ctx->t_is_base ? gf128_zero() : thi[2*j0+1] };
            gf256_t t10 = { tli[2*j1], ctx->t_is_base ? gf128_zero() : thi[2*j1] };
            gf256_t t11 = { tli[2*j1+1], ctx->t_is_base ? gf128_zero() : thi[2*j1+1] };
            gf256_t e00 = { eli[2*j0], ehi[2*j0] }, e01 = { eli[2*j0+1], ehi[2*j0+1] };
            gf256_t e10 = { eli[2*j1], ehi[2*j1] }, e11 = { eli[2*j1+1], ehi[2*j1+1] };
            gf256_t te = gf256_add(t00, gf256_mul(ctx->ch, gf256_add(t00, t01)));
            gf256_t to = gf256_add(t10, gf256_mul(ctx->ch, gf256_add(t10, t11)));
            gf256_t ee = gf256_add(e00, gf256_mul(ctx->ch, gf256_add(e00, e01)));
            gf256_t eo = gf256_add(e10, gf256_mul(ctx->ch, gf256_add(e10, e11)));
            tlo[j0] = te.lo; tho[j0] = te.hi; tlo[j1] = to.lo; tho[j1] = to.hi;
            elo[j0] = ee.lo; eho[j0] = ee.hi; elo[j1] = eo.lo; eho[j1] = eo.hi;
            tail_s0 = gf256_add(tail_s0, gf256_mul(te, ee));
            tail_s1 = gf256_add(tail_s1, gf256_mul(to, eo));
            tail_s2 = gf256_add(tail_s2, gf256_mul(gf256_add(te, to), gf256_add(ee, eo)));
        }
    }
    ctx->p_s0[tid] = gf256_add(gf256_acc_finish(&a0), tail_s0);
    ctx->p_s1[tid] = gf256_add(gf256_acc_finish(&a1), tail_s1);
    ctx->p_s2[tid] = gf256_add(gf256_acc_finish(&a2), tail_s2);
}

/* 16-Core SoA->AoS GF(2^256) F_0 Additive NTT Worker (supports both `QROM_RS17` 131,072-pt and `RS16` 65,536-pt!) */
typedef struct {
    const gf128_t *Tfl, *Tfh;
    gf256_t       *F0;
} qrom256_f0_ntt_ctx_t;

static void qrom256_f0_ntt_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qrom256_f0_ntt_ctx_t *ctx = (qrom256_f0_ntt_ctx_t *)vctx;
    gf128_t dl[4096] __attribute__((aligned(64))), dh[4096] __attribute__((aligned(64)));

#ifdef QROM_RS17
    uint32_t cosets_per_tid = 32u / (uint32_t)nt;
    for (uint32_t sub = 0; sub < cosets_per_tid; sub++) {
        uint32_t coset_id = (uint32_t)tid * cosets_per_tid + sub;
        uint32_t x_base = coset_id << 12;
        uint16_t c14 = g_what17_flat[14][coset_id >> 3] ^ (uint16_t)((coset_id >> 2) & 1u);
        uint16_t c13 = g_what17_flat[13][coset_id >> 2] ^ (uint16_t)((coset_id >> 1) & 1u);
        uint16_t c12 = g_what17_flat[12][coset_id >> 1] ^ (uint16_t)(coset_id & 1u);
        __m512i v14 = gf128_bcast_x4(iota16_gf128(c14));
        __m512i v13 = gf128_bcast_x4(iota16_gf128(c13));
        __m512i v12 = gf128_bcast_x4(iota16_gf128(c12));
        for (int pass = 0; pass < 2; pass++) {
            const gf128_t *src = (pass == 0) ? ctx->Tfl : ctx->Tfh;
            gf128_t *dst = (pass == 0) ? dl : dh;
            for (uint32_t j = 0; j < 4096; j += 4) {
                __m512i d0 = _mm512_xor_si512(_mm512_loadu_si512(&src[j + 0*4096]), gf128_mul_x4(v14, _mm512_loadu_si512(&src[j + 4*4096])));
                __m512i d1 = _mm512_xor_si512(_mm512_loadu_si512(&src[j + 1*4096]), gf128_mul_x4(v14, _mm512_loadu_si512(&src[j + 5*4096])));
                __m512i d2 = _mm512_xor_si512(_mm512_loadu_si512(&src[j + 2*4096]), gf128_mul_x4(v14, _mm512_loadu_si512(&src[j + 6*4096])));
                __m512i d3 = _mm512_xor_si512(_mm512_loadu_si512(&src[j + 3*4096]), gf128_mul_x4(v14, _mm512_loadu_si512(&src[j + 7*4096])));
                __m512i e0 = _mm512_xor_si512(d0, gf128_mul_x4(v13, d2));
                __m512i e1 = _mm512_xor_si512(d1, gf128_mul_x4(v13, d3));
                _mm512_store_si512(&dst[j], _mm512_xor_si512(e0, gf128_mul_x4(v12, e1)));
            }
            for (int i = 11; i >= 2; i--) {
                uint32_t half = 1u << i, stride = half << 1;
                for (uint32_t blk = 0; blk < 4096; blk += stride) {
                    __m512i vw = gf128_bcast_x4(iota16_gf128(g_what17_flat[i][(x_base | blk) >> (i + 1)]));
                    for (uint32_t j = 0; j < half; j += 4) {
                        __m512i u = _mm512_load_si512(&dst[blk + j]), v = _mm512_load_si512(&dst[blk + j + half]);
                        __m512i u2 = _mm512_xor_si512(u, gf128_mul_x4(vw, v));
                        _mm512_store_si512(&dst[blk + j], u2); _mm512_store_si512(&dst[blk + j + half], _mm512_xor_si512(u2, v));
                    }
                }
            }
            for (int i = 1; i >= 0; i--) {
                uint32_t half = 1u << i, stride = half << 1;
                for (uint32_t blk = 0; blk < 4096; blk += stride) {
                    gf128_t w = qrom_fri_twiddle_gf128(i, (x_base | blk) >> (i + 1));
                    for (uint32_t j = 0; j < half; j++) {
                        gf128_t u = dst[blk + j], v = dst[blk + j + half];
                        gf128_t u2 = gf128_add(u, gf128_mul(w, v));
                        dst[blk + j] = u2; dst[blk + j + half] = gf128_add(u2, v);
                    }
                }
            }
        }
        gf256_t *out = ctx->F0 + x_base;
        for (uint32_t j = 0; j < 4096; j++) out[j] = (gf256_t){ dl[j], dh[j] };
    }
#else
    uint32_t x_base = (uint32_t)tid << 12;
    for (int pass = 0; pass < 2; pass++) {
        f0_ntt_ctx_t fc = { (pass == 0) ? (gf128_t *)ctx->Tfl : (gf128_t *)ctx->Tfh, ((pass == 0) ? dl : dh) - x_base };
        qg_f0_ntt_worker(tid, nt, &fc, scr);
    }
    gf256_t *out = ctx->F0 + x_base;
    for (uint32_t j = 0; j < 4096; j++) out[j] = (gf256_t){ dl[j], dh[j] };
#endif
}

/* 4-way AVX-512 FRI Fold + 4-way GFNI FRI Merkle Commit */
typedef struct { const gf256_t *F_in; gf256_t *F_out; uint32_t n_out; int ri; gf256_t z; } qrom256_fri_fold_ctx_t;
static void qrom256_fri_fold_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qrom256_fri_fold_ctx_t *ctx = (qrom256_fri_fold_ctx_t *)vctx;
    uint32_t per = ctx->n_out / (uint32_t)nt, m0 = (uint32_t)tid * per, m1 = (tid == nt - 1) ? ctx->n_out : (m0 + per);
    __m512i vzl = gf128_bcast_x4(ctx->z.lo), vzh = gf128_bcast_x4(ctx->z.hi);
    uint32_t m = m0;
    for (; m + 4 <= m1; m += 4) {
        gf128_t f0l[4], f0h[4], f1l[4], f1h[4], w4[4], ol[4], oh[4];
        for (int k = 0; k < 4; k++) {
            f0l[k] = ctx->F_in[2*(m+k)].lo;   f0h[k] = ctx->F_in[2*(m+k)].hi;
            f1l[k] = ctx->F_in[2*(m+k)+1].lo; f1h[k] = ctx->F_in[2*(m+k)+1].hi;
            w4[k]  = qrom_fri_twiddle_gf128(ctx->ri, m + k);
        }
        __m512i vf0l = _mm512_loadu_si512(f0l), vf0h = _mm512_loadu_si512(f0h);
        __m512i vp_od_l = _mm512_xor_si512(vf0l, _mm512_loadu_si512(f1l));
        __m512i vp_od_h = _mm512_xor_si512(vf0h, _mm512_loadu_si512(f1h));
        __m512i vw = _mm512_loadu_si512(w4);
        __m512i vp_ev_l = _mm512_xor_si512(vf0l, gf128_mul_x4(vp_od_l, vw));
        __m512i vp_ev_h = _mm512_xor_si512(vf0h, gf128_mul_x4(vp_od_h, vw));
        __m512i ml, mh;
        gf256_mul_soa_x4(vzl, vzh, _mm512_xor_si512(vp_ev_l, vp_od_l), _mm512_xor_si512(vp_ev_h, vp_od_h), &ml, &mh);
        _mm512_storeu_si512(ol, _mm512_xor_si512(vp_ev_l, ml));
        _mm512_storeu_si512(oh, _mm512_xor_si512(vp_ev_h, mh));
        for (int k = 0; k < 4; k++) ctx->F_out[m + k] = (gf256_t){ ol[k], oh[k] };
    }
    for (; m < m1; m++) ctx->F_out[m] = fri_fold_pair_gf256(ctx->F_in[2 * m], ctx->F_in[2 * m + 1], ctx->ri, m, ctx->z);
}

typedef struct { const gf256_t *F_layer; uint8_t (*tree)[QROM_DIGEST_BYTES]; uint32_t n_leaves; } qrom256_fri_mc_ctx_t;
static void qrom256_fri_mc_worker(int tid, int nt, void *vctx, thread_scratch_t *scr) {
    (void)scr;
    qrom256_fri_mc_ctx_t *ctx = (qrom256_fri_mc_ctx_t *)vctx;
    uint32_t per = ctx->n_leaves / (uint32_t)nt, l0 = (uint32_t)tid * per;
    uint8_t (*leaves)[QROM_DIGEST_BYTES] = ctx->tree + ctx->n_leaves;
#if QROM_DIGEST_BYTES == 32
    for (uint32_t L = l0; L < l0 + per; L += 2) {
        if (L + 2 <= l0 + per) {
            __m512i o0, o1, o2, o3;
            qg_grostl_p512_mmo_4x(_mm512_loadu_si512(&ctx->F_layer[4*(L+0)+0]), _mm512_loadu_si512(&ctx->F_layer[4*(L+0)+2]),
                                  _mm512_loadu_si512(&ctx->F_layer[4*(L+1)+0]), _mm512_loadu_si512(&ctx->F_layer[4*(L+1)+2]),
                                  &o0, &o1, &o2, &o3);
            uint8_t b4[4][64] __attribute__((aligned(64)));
            _mm512_store_si512(b4[0], o0); _mm512_store_si512(b4[1], o1);
            _mm512_store_si512(b4[2], o2); _mm512_store_si512(b4[3], o3);
            qrom_parent_dig(b4[0], b4[1], leaves[L + 0]);
            qrom_parent_dig(b4[2], b4[3], leaves[L + 1]);
        } else {
            qrom256_hash_fri_leaf(&ctx->F_layer[4 * L], leaves[L]);
        }
    }
#else
    for (uint32_t L = l0; L < l0 + per; L++) qrom256_hash_fri_leaf(&ctx->F_layer[4 * L], leaves[L]);
#endif
    uint32_t lvl = ctx->n_leaves >> 1, b = l0 >> 1, cnt = per >> 1;
    while (cnt >= 1) {
        if (cnt >= 4) for (uint32_t i = 0; i < cnt; i += 4) qrom_parents_4x(ctx->tree + 2 * (lvl + b + i), ctx->tree + lvl + b + i);
        else          for (uint32_t i = 0; i < cnt; i++)     qrom_parent_dig(ctx->tree[2 * (lvl + b + i)], ctx->tree[2 * (lvl + b + i) + 1], ctx->tree[lvl + b + i]);
        lvl >>= 1; b >>= 1; cnt >>= 1;
    }
}

#endif /* QG_QROM256_VERIFIER_H */
