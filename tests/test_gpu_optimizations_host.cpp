/* ============================================================================
 * Host-Emulated Bit-Exact Verification of GPU Performance Optimizations:
 *   1. 8-Lane Column-Parallel Grøstl-P512 (warp8 model) vs scalar reference
 *      across 1,000 random 64-byte inputs (all 10 X, 10 Y, and M_out bytes).
 *   2. 2-Pass Fused 6-Level Shared-Memory Stage 2 RS32 NTT + Fused 768 B
 *      BLAKE3 Leaf Hashing + 4-Level Merkle Reduction vs real 9950X 8K fixture
 *      experiments/proofs/mithril_rs16_8k_diff.bin (32/32 B commit_root match!).
 * ============================================================================ */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <assert.h>

#include "../cuda/rs32_gpu_fast_kernels.cuh"

int main(void) {
    printf("=== Mithril GPU Optimization Bit-Exact Host Verification ===\n");

    /* 1. 1,000 random inputs: 8-lane column-parallel Grøstl-P512 == scalar reference */
    uint32_t rng = 0xDEADBEEFu;
    for (int t = 0; t < 1000; t++) {
        uint8_t in64[64];
        for (int i = 0; i < 64; i++) { rng = rng * 1664525u + 1013904223u; in64[i] = (uint8_t)(rng >> 24); }
        uint8_t X0[10][64], Y0[10][64], M0[64];
        uint8_t X1[10][64], Y1[10][64], M1[64];
        mithril_grostl_mmo_witness(in64, X0, Y0, M0);
        fast_grostl_mmo_col8_host(in64, X1, Y1, M1);
        assert(memcmp(X0, X1, sizeof(X0)) == 0);
        assert(memcmp(Y0, Y1, sizeof(Y0)) == 0);
        assert(memcmp(M0, M1, sizeof(M0)) == 0);
    }
    printf("[PASS] 1. 8-lane column-parallel Grøstl-P512 (warp8) == scalar reference (1,000/1,000 inputs, X+Y+M)\n");

    /* 2. Fused 6-level shared-mem RS32 NTT + fused 768B leaf hash + 4-level Merkle vs 9950X 8K commit_root */
    FILE *fp = fopen("experiments/proofs/mithril_rs16_8k_diff.bin", "rb");
    assert(fp != NULL);
    fseek(fp, 0, SEEK_END); long fsz = ftell(fp); fseek(fp, 0, SEEK_SET);
    uint32_t meta[8], hdr[13];
    uint8_t ref_root[32];
    assert(fread(meta, sizeof(uint32_t), 8, fp) == 8);
    assert(meta[0] == 0x4D544431u && meta[1] == 8192u && meta[2] == 16u && meta[7] == 247804u);
    assert(fread(hdr, sizeof(uint32_t), 13, fp) == 13);
    assert(fread(ref_root, 1, 32, fp) == 32);
    long inp_off = fsz - (long)meta[7] - (long)meta[1] * 64L;
    uint8_t *inputs = (uint8_t *)malloc((size_t)meta[1] * 64u);
    fseek(fp, inp_off, SEEK_SET);
    assert(fread(inputs, 64, meta[1], fp) == meta[1]);
    fclose(fp);

    /* Build Stage 1 bit-transposed polys using fast_grostl_mmo_col8_host */
    const uint32_t n_hh = 8192u >> 7;
    const uint32_t n_outer = 1u << (11 + 6);
    uint64_t *polys[3];
    for (int m = 0; m < 3; m++) polys[m] = (uint64_t *)calloc((size_t)n_outer * 2u, sizeof(uint64_t));
    for (uint32_t H = 0; H < n_hh; H++) {
        for (uint32_t l = 0; l < 128u; l++) {
            uint32_t h = (H << 7) | l;
            uint8_t Yloc[10][64], M_out[64];
            fast_grostl_mmo_col8_host(inputs + (size_t)h * 64u, NULL, Yloc, M_out);
            const uint8_t *st_ptr[12];
            st_ptr[0] = inputs + (size_t)h * 64u;
            for (int r = 0; r < 10; r++) st_ptr[1 + r] = Yloc[r];
            st_ptr[11] = M_out;
            uint64_t bit_mask = 1ULL << (l & 63u);
            uint32_t word_idx = l >> 6;
            for (int m = 0; m < 3; m++)
                for (int st = 0; st < 4; st++) {
                    const uint8_t *sp = st_ptr[m * 4 + st];
                    for (int c = 0; c < 64; c++) {
                        uint8_t val = sp[c];
                        for (int b = 0; b < 8; b++) if ((val >> b) & 1u) {
                            uint32_t v = (H << 11) | ((uint32_t)st << 9) | ((uint32_t)c << 3) | (uint32_t)b;
                            polys[m][(size_t)v * 2u + word_idx] |= bit_mask;
                        }
                    }
                }
        }
    }

    rs32_tables_t T;
    assert(rs32_tables_init(&T, 14u, 16u));
    uint8_t got_root[32];
    const uint64_t *cpolys[3] = { polys[0], polys[1], polys[2] };
    fast_stage2_fused_host(&T, cpolys, 14u, 16u, got_root);
    rs32_tables_free(&T);
    for (int m = 0; m < 3; m++) free(polys[m]);
    free(inputs);

    if (memcmp(got_root, ref_root, 32) != 0) {
        fprintf(stderr, "FAIL: fused Stage 2 commit_root mismatch vs 9950X!\n");
        return 1;
    }
    printf("[PASS] 2. Fused 6-level smem RS32 NTT + fused 768 B leaf hash + 4-level Merkle == 9950X commit_root (32/32 B BIT-EXACT)!\n");
    return 0;
}
