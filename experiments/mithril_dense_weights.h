#ifndef MITHRIL_DENSE_WEIGHTS_H
#define MITHRIL_DENSE_WEIGHTS_H

/* Each row has eight GF(2^256) weights. Prepare four 128-bit halves per
 * register so the existing four-way multiplier can work across columns. */
typedef struct { __m512i lo, hi; } m_four_weights_t;

static inline m_four_weights_t m_load_four_weights(const p1_fe_t *values) {
    __m512i a = _mm512_loadu_si512(values);
    __m512i b = _mm512_loadu_si512(values + 2);
    return (m_four_weights_t){
        _mm512_permutex2var_epi64(a, _mm512_setr_epi64(0,1,4,5,8,9,12,13), b),
        _mm512_permutex2var_epi64(a, _mm512_setr_epi64(2,3,6,7,10,11,14,15), b)
    };
}

static inline void m_weight_sum4(p1_fe_t *out, const m_gf256_pre_x4_t *left,
                                 m_four_weights_t a, const m_gf256_pre_x4_t *right,
                                 m_four_weights_t b) {
    __m512i al, ah, bl, bh;
    m_gf256_mul_pre_x4(left, a.lo, a.hi, &al, &ah);
    m_gf256_mul_pre_x4(right, b.lo, b.hi, &bl, &bh);
    __m512i lo = _mm512_xor_si512(al, bl), hi = _mm512_xor_si512(ah, bh);
    _mm512_storeu_si512(out, _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(0,1,8,9,2,3,10,11), hi));
    _mm512_storeu_si512(out + 2, _mm512_permutex2var_epi64(lo, _mm512_setr_epi64(4,5,12,13,6,7,14,15), hi));
}

static void m_build_dense_weights(m_s4_weights_t *W) {
    for (int s = 0; s < 12; s++) {
        p1_fe_t bd_z[8], bm_z[8], bd_r[8], bs_r[8];
        for (int b = 0; b < 8; b++) {
            bd_z[b] = p1_add(p1_mul_base(W->c_b1_z[s], IOTA16_BASIS[b]),
                             p1_add(p1_mul_base(W->c_b1sq_z[s], g_m_b1_sq[b]), p1_mul_base(W->c_b1sr_z[s], g_m_b1_sr[b])));
            bm_z[b] = p1_mul_base(W->c_m1_z[s], g_omega_tilde[b]);
            bd_r[b] = p1_add(p1_mul_base(W->c_b1_r[s], IOTA16_BASIS[b]), p1_mul_base(W->c_b1sr_r[s], g_m_b1_sr[b]));
            bs_r[b] = p1_mul_base(W->c_msr_r[s], g_m_b2_sr[b]);
        }
        for (int b = 0; b < 8; b += 4) {
            m_four_weights_t z = m_load_four_weights(bd_z + b);
            m_four_weights_t mz = m_load_four_weights(bm_z + b);
            m_four_weights_t r = m_load_four_weights(bd_r + b);
            m_four_weights_t mr = m_load_four_weights(bs_r + b);
            for (int c = 0; c < 64; c++) {
                m_gf256_pre_x4_t eq = m_gf256_prep_x4(W->eq_c[c]);
                m_gf256_pre_x4_t mix = m_gf256_prep_x4(W->W_mix[c]);
                m_gf256_pre_x4_t mix_sr = m_gf256_prep_x4(W->W_mix_sr[c]);
                m_weight_sum4(&W->az_scb[s][c][b], &eq, z, &mix, mz);
                m_weight_sum4(&W->ar_scb[s][c][b], &eq, r, &mix_sr, mr);
            }
        }
    }
}

#endif
