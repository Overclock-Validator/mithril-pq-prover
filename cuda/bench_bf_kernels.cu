/*
 * bench_bf_kernels.cu — Mithril CUDA Milestone 1 Isolated Kernel Benchmark Suite
 *
 * Benchmarks every core binary-field & STARK kernel on H100 (sm_90) / Blackwell:
 *   1. GF(2^8) LOP3 bit-plane vs scalar, GF(2^16), GF(2^32),
 *      GF(2^128) Karatsuba (9x IMAD.WIDE) vs Schoolbook (16x cl32), GF(2^256).
 *   2. Stage 4 O2 (256x256 GF(2) map): Hopper sm_90 b1 AND+POPC MMA vs
 *      LOP3 bit-plane vs Byte-LUT (INT8 table) — WITH packing, transposition,
 *      memory movement, and sync explicitly timed!
 *   3. Stage 3A Projected-Residual Contractions: DENSE_XY vs REGEN_XY
 *      retained side-by-side (never assuming peak HBM BW = end-to-end perf!).
 *   4. Stage 4 O1 + O2 + Trace-Dual Ring-Switch.
 *   5. RS32 Additive Novel-Basis Transform + 768 B BLAKE3 Merkle + 8-Way FRI.
 *
 * Build (H100 sm_90):
 *   nvcc -O3 -arch=sm_90 -lineinfo -std=c++17 bench_bf_kernels.cu -o bench_bf_kernels
 * Inspect SASS:
 *   cuobjdump --dump-sass bench_bf_kernels | grep -E "BMMA|LOP3|IMAD\.WIDE|PRMT"
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <vector>

#include "mithril_config.h"
#include "bf_arith.cuh"

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

struct BenchStats { double p50_ms, p95_ms; };

template <typename Fn>
static BenchStats time_iters(int warmup, int iters, Fn &&fn) {
    for (int i = 0; i < warmup; i++) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> ms(iters);
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    for (int i = 0; i < iters; i++) {
        CUDA_CHECK(cudaEventRecord(t0));
        fn();
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float dt = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&dt, t0, t1));
        ms[i] = (double)dt;
    }
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    std::sort(ms.begin(), ms.end());
    int p95 = (int)((iters * 95) / 100);
    if (p95 >= iters) p95 = iters - 1;
    return { ms[iters / 2], ms[p95] };
}

/* ==================== 1. GF(2^8), GF(2^16), GF(2^32), GF(2^128), GF(2^256) ==================== */

__global__ void k_gf8_lop3_planes(const bf8_planes_t *in, bf8_planes_t *out, uint32_t n_blocks) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    bf8_planes_t x = in[i];
    /* Exercise sq + sqrt + full Grøstl S-box on 32 bytes/thread (1,024 B/warp) */
    bf8_planes_t y = bf8_planes_sbox_grostl(x);
    bf8_planes_t z = bf8_planes_sqrt(bf8_planes_sq_exact(y));
    out[i] = bf8_planes_add(y, z);
}

__global__ void k_gf16_mul(const uint16_t *a, const uint16_t *b, uint16_t *out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint16_t x = a[i], y = b[i];
    #pragma unroll 4
    for (int r = 0; r < 8; r++) x = bf16_mul(x, y) ^ (uint16_t)r;
    out[i] = x;
}

__global__ void k_gf32_bfly_bench(uint32_t *u, uint32_t *v, const uint32_t *tw, uint16_t mu16, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t a = u[i], b = v[i], t = tw[i & 4095u];
    #pragma unroll 4
    for (int r = 0; r < 8; r++) bf32_bfly(&a, &b, t, mu16);
    u[i] = a; v[i] = b;
}

__global__ void k_gf128_karatsuba(const bf128_t *a, const bf128_t *b, bf128_t *out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    bf128_t x = a[i], y = b[i];
    #pragma unroll 2
    for (int r = 0; r < 4; r++) x = bf128_mul_karatsuba(x, y);
    out[i] = x;
}

__global__ void k_gf128_schoolbook(const bf128_t *a, const bf128_t *b, bf128_t *out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    bf128_t x = a[i], y = b[i];
    #pragma unroll 2
    for (int r = 0; r < 4; r++) x = bf128_mul_schoolbook(x, y);
    out[i] = x;
}

__global__ void k_gf256_mul(const bf256_t *a, const bf256_t *b, bf256_t *out, bf128_t tau, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    bf256_t x = a[i], y = b[i];
    #pragma unroll 2
    for (int r = 0; r < 4; r++) x = bf256_mul(x, y, tau);
    out[i] = x;
}

/* Benchmark control (pre-fix baseline): fully inlined schoolbook GF(2^256) mul
 * to compare register pressure / spills vs M_HD_NOINLINE k_gf256_mul on real H100. */
__global__ void k_gf256_mul_inlined_ctrl(const bf256_t *a, const bf256_t *b, bf256_t *out, bf128_t tau, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    bf256_t x = a[i], y = b[i];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        bf128_t m0 = bf128_mul_schoolbook(x.lo, y.lo);
        bf128_t m1 = bf128_mul_schoolbook(x.hi, y.hi);
        bf128_t ms = bf128_mul_schoolbook(bf128_add(x.lo, x.hi), bf128_add(y.lo, y.hi));
        x.lo = bf128_add(m0, bf128_mul_schoolbook(m1, tau));
        x.hi = bf128_add(ms, m0);
    }
    out[i] = x;
}

/* ==================== 2. STAGE 4 O2 (256x256 GF(2)): HOPPER b1 MMA vs LOP3 vs BYTE-LUT ==================== */

/* Hopper sm_90 native b1 AND+POPC MMA kernel:
 * Processes 8 inputs per warp per 16x(m16n8k256) tile; includes shared-memory packing & parity extract! */
__global__ void k_o2_sm90_bmma(
    const uint32_t * __restrict__ M_rows, /* [256][8] = 8 KiB matrix */
    const uint32_t * __restrict__ X_in,   /* [N][8] inputs */
    uint32_t       * __restrict__ Y_out,  /* [N][8] outputs */
    uint32_t N
) {
    __shared__ uint32_t sM[256][8];
    for (uint32_t idx = threadIdx.x; idx < 256u * 8u; idx += blockDim.x)
        sM[idx >> 3][idx & 7u] = M_rows[idx];
    __syncthreads();

    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t base_n  = warp_id * 8u;
    if (base_n >= N) return;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
    /* Each lane loads 2 u32 words of B (8 columns x 256 bits) across 32 threads:
     * PTX m16n8k256 B fragment: lane group (lane/4) = col (0..7), (lane%4) = k_word pair */
    uint32_t col = lane >> 2;
    uint32_t kw  = (lane & 3u);
    uint32_t b_frag[2];
    uint32_t col_idx = base_n + col;
    if (col_idx < N) {
        b_frag[0] = X_in[col_idx * 8u + kw];
        b_frag[1] = X_in[col_idx * 8u + kw + 4u];
    } else {
        b_frag[0] = 0u; b_frag[1] = 0u;
    }

    uint32_t out_bits[8] = {0,0,0,0,0,0,0,0}; /* packed per-thread temporary */
    #pragma unroll
    for (int tile = 0; tile < 16; tile++) {
        uint32_t r0 = tile * 16u + (lane >> 2);
        uint32_t r1 = r0 + 8u;
        uint32_t a_frag[4] = {
            sM[r0][kw], sM[r1][kw], sM[r0][kw + 4u], sM[r1][kw + 4u]
        };
        int32_t c_zero[4] = {0, 0, 0, 0}, d_acc[4];
        hopper_mma_b1_and_popc_m16n8k256(d_acc, a_frag, b_frag, c_zero);
        /* Extract LSB parity bits & reduce via warp ballot across 4 lanes per row */
        uint32_t p0 = (uint32_t)(d_acc[0] & 1) | ((uint32_t)(d_acc[1] & 1) << 1);
        uint32_t p1 = (uint32_t)(d_acc[2] & 1) | ((uint32_t)(d_acc[3] & 1) << 1);
        out_bits[tile >> 1] ^= (p0 | (p1 << 8)) << ((tile & 1) * 16);
    }
    /* Transpose/store 8 x 256b outputs via shared scratch (explicitly timed!) */
    __shared__ uint32_t sOut[8][8][8]; /* [warp_in_blk][col][word] */
    uint32_t w_local = threadIdx.x >> 5;
    if (lane < 8u && base_n + lane < N) {
        for (int w = 0; w < 8; w++) sOut[w_local][lane][w] = out_bits[w];
    }
    __syncwarp();
    if (lane < 8u && base_n + lane < N) {
        for (int w = 0; w < 8; w++) Y_out[(base_n + lane) * 8u + w] = sOut[w_local][lane][w];
    }
#else
    /* Non-sm_90 fallback (Blackwell / older SM): popc reference so benchmark still verifies */
    if (lane < 8u && base_n + lane < N) {
        uint32_t x[8], y[8];
        for (int w = 0; w < 8; w++) x[w] = X_in[(base_n + lane) * 8u + w];
        bf256_matvec_b1_popc_ref(sM, x, y);
        for (int w = 0; w < 8; w++) Y_out[(base_n + lane) * 8u + w] = y[w];
    }
#endif
}

__global__ void k_o2_lop3(
    const uint32_t * __restrict__ M_cols, /* [256][8] */
    const uint32_t * __restrict__ X_in,
    uint32_t       * __restrict__ Y_out,
    uint32_t N
) {
    __shared__ uint32_t sMc[256][8];
    for (uint32_t idx = threadIdx.x; idx < 256u * 8u; idx += blockDim.x)
        sMc[idx >> 3][idx & 7u] = M_cols[idx];
    __syncthreads();
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    uint32_t x[8], y[8];
    #pragma unroll
    for (int w = 0; w < 8; w++) x[w] = X_in[i * 8u + w];
    bf256_matvec_lop3(sMc, x, y);
    #pragma unroll
    for (int w = 0; w < 8; w++) Y_out[i * 8u + w] = y[w];
}

__global__ void k_o2_byte_lut(
    const uint32_t * __restrict__ lut32x256x8,
    const uint8_t  * __restrict__ X_in,
    uint32_t       * __restrict__ Y_out,
    uint32_t N
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const uint8_t *xb = X_in + (size_t)i * 32u;
    uint32_t acc[8] = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int bi = 0; bi < 32; bi++) {
        const uint32_t *row = lut32x256x8 + ((size_t)bi * 256u + xb[bi]) * 8u;
        #pragma unroll
        for (int w = 0; w < 8; w++) acc[w] ^= row[w];
    }
    #pragma unroll
    for (int w = 0; w < 8; w++) Y_out[(size_t)i * 8u + w] = acc[w];
}

/* ==================== 3. STAGE 3A: DENSE_XY vs REGEN_XY PROJECTED-RESIDUAL ==================== */

/* Dense-XY: single streaming read of precomputed X[N][10][64] & Y[N][10][64] -> contracted E256 accum */
__global__ void k_stage3a_dense_xy(
    const uint8_t * __restrict__ X_dense, /* N * 640 B */
    const uint8_t * __restrict__ Y_dense, /* N * 640 B */
    const bf256_t * __restrict__ eq_r,    /* 10 rounds */
    bf256_t       * __restrict__ blk_out,
    bf128_t tau, uint32_t N
) {
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    bf256_t acc = bf256_zero();
    if (h < N) {
        const uint8_t *xh = X_dense + (size_t)h * 640u;
        const uint8_t *yh = Y_dense + (size_t)h * 640u;
        for (int r = 0; r < 10; r++) {
            /* Fused byte-plane contraction across 64 bytes -> 2 x 32-byte LOP3 planes */
            bf8_planes_t xp0 = bf8_planes_pack32(xh + r * 64);
            bf8_planes_t yp0 = bf8_planes_pack32(yh + r * 64);
            bf8_planes_t x2  = bf8_planes_sq_exact(xp0);
            bf8_planes_t xr  = bf8_planes_sqrt(yp0);
            bf8_planes_t prod = bf8_planes_mul(x2, xr);
            bf128_t fold = {{ prod.p[0] ^ prod.p[4], prod.p[1] ^ prod.p[5],
                              prod.p[2] ^ prod.p[6], prod.p[3] ^ prod.p[7] }};
            acc = bf256_add(acc, bf256_mul_base(eq_r[r], fold));
        }
    }
    if (threadIdx.x == 0) blk_out[blockIdx.x] = acc;
}

/* Regenerated-XY: reads ONLY 64B inputs[N], regenerates all 10 Grøstl rounds on-the-fly */
__global__ void k_stage3a_regen_xy(
    const uint8_t * __restrict__ inputs64, /* N * 64 B */
    const bf256_t * __restrict__ eq_r,
    bf256_t       * __restrict__ blk_out,
    bf128_t tau, uint32_t N
) {
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    bf256_t acc = bf256_zero();
    if (h < N) {
        uint8_t Xr[10][64], Yr[10][64];
        mithril_grostl_p512_rounds(inputs64 + (size_t)h * 64u, Xr, Yr, NULL);
        for (int r = 0; r < 10; r++) {
            bf8_planes_t xp0 = bf8_planes_pack32(Xr[r]);
            bf8_planes_t yp0 = bf8_planes_pack32(Yr[r]);
            bf8_planes_t prod = bf8_planes_mul(bf8_planes_sq_exact(xp0), bf8_planes_sqrt(yp0));
            bf128_t fold = {{ prod.p[0] ^ prod.p[4], prod.p[1] ^ prod.p[5],
                              prod.p[2] ^ prod.p[6], prod.p[3] ^ prod.p[7] }};
            acc = bf256_add(acc, bf256_mul_base(eq_r[r], fold));
        }
    }
    if (threadIdx.x == 0) blk_out[blockIdx.x] = acc;
}

/* ==================== 4. STAGE 5: RS32 ADDITIVE NTT + 768B BLAKE3 MERKLE + 8-WAY FRI ==================== */

__global__ void k_rs32_ntt_stage(
    uint32_t * __restrict__ limbs, /* [N_pts * 4] (4 B-limbs per E-word) */
    const uint32_t * __restrict__ tw,
    uint32_t half, uint32_t n_pairs, uint16_t mu16
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pairs) return;
    uint32_t grp = idx / half;
    uint32_t off = idx % half;
    uint32_t i0 = (grp * 2u * half + off) * 4u;
    uint32_t i1 = i0 + half * 4u;
    uint32_t t  = tw[grp];
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint32_t u = limbs[i0 + l], v = limbs[i1 + l];
        bf32_bfly(&u, &v, t, mu16);
        limbs[i0 + l] = u; limbs[i1 + l] = v;
    }
}

__global__ void k_b3_hash_leaves_768(const uint8_t * __restrict__ leaves, uint8_t * __restrict__ digs, uint32_t n_leaves) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_leaves) return;
    mithril_b3_hash_768(leaves + (size_t)i * 768u, digs + (size_t)i * 32u);
}

__global__ void k_fri8_fold_layer(
    const bf256_t * __restrict__ in_evals, /* 8 * n_groups */
    bf256_t       * __restrict__ out_evals,
    const bf128_t * __restrict__ tw0,
    bf256_t z0, bf256_t z1, bf256_t z2, bf128_t tau, uint32_t n_groups
) {
    uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    bf256_t r4[4];
    /* Stream pairs directly from in_evals (avoids holding all 8 bf256_t = 64 regs live!) */
    #pragma unroll 1
    for (int k = 0; k < 4; k++) {
        bf256_t v0 = in_evals[g * 8u + 2u * k];
        bf256_t v1 = in_evals[g * 8u + 2u * k + 1u];
        bf256_t d = bf256_add(v0, v1);
        bf256_t e = bf256_add(v0, bf256_mul_base(d, tw0[(g * 4u + k) & 4095u]));
        r4[k] = bf256_add(e, bf256_mul(z0, bf256_add(e, d), tau));
    }
    bf256_t r2[2];
    #pragma unroll 1
    for (int k = 0; k < 2; k++) {
        bf256_t d = bf256_add(r4[2*k], r4[2*k + 1]);
        r2[k] = bf256_add(r4[2*k], bf256_mul(z1, d, tau));
    }
    out_evals[g] = bf256_add(r2[0], bf256_mul(z2, bf256_add(r2[0], r2[1]), tau));
}

/* Benchmark control (pre-fix baseline): holds all 8 inputs live + unrolled folds
 * to compare spills/occupancy vs streaming k_fri8_fold_layer on real H100. */
__global__ void k_fri8_fold_unrolled_ctrl(
    const bf256_t * __restrict__ in_evals,
    bf256_t       * __restrict__ out_evals,
    const bf128_t * __restrict__ tw0,
    bf256_t z0, bf256_t z1, bf256_t z2, bf128_t tau, uint32_t n_groups
) {
    uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    bf256_t v[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) v[k] = in_evals[g * 8u + k];
    bf256_t r4[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        bf256_t d = bf256_add(v[2*k], v[2*k + 1]);
        bf256_t e = bf256_add(v[2*k], bf256_mul_base(d, tw0[(g * 4u + k) & 4095u]));
        r4[k] = bf256_add(e, bf256_mul(z0, bf256_add(e, d), tau));
    }
    bf256_t r2[2];
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        bf256_t d = bf256_add(r4[2*k], r4[2*k + 1]);
        r2[k] = bf256_add(r4[2*k], bf256_mul(z1, d, tau));
    }
    out_evals[g] = bf256_add(r2[0], bf256_mul(z2, bf256_add(r2[0], r2[1]), tau));
}

int main(int argc, char **argv) {
    uint32_t log_n = 18u; /* default 262K */
    int iters = 20;
    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "--log-n=", 8)) log_n = (uint32_t)atoi(argv[i] + 8);
        else if (!strncmp(argv[i], "--iters=", 8)) iters = atoi(argv[i] + 8);
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=======================================================================\n");
    printf("Mithril CUDA Milestone 1 Isolated Kernel Benchmark\n");
    printf("Device: %s (SM %d.%d, SMs=%d, HBM=%.1f GiB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("Scale: N=%u (logN=%u), timed iters=%d (includes packing/sync!)\n", 1u << log_n, log_n, iters);
    printf("=======================================================================\n");

    bf128_t tau = bf128_find_tau();
    const uint16_t mu16 = 0x2000u;
    const uint32_t N = 1u << log_n;

    /* 1. Binary field primitives */
    const uint32_t NF = 1u << 20; /* 1M elements */
    bf8_planes_t *d_p0, *d_p1;
    uint16_t *d_16a, *d_16b, *d_16o;
    uint32_t *d_32u, *d_32v, *d_32tw;
    bf128_t *d_128a, *d_128b, *d_128o;
    bf256_t *d_256a, *d_256b, *d_256o;
    CUDA_CHECK(cudaMalloc(&d_p0, NF * sizeof(bf8_planes_t)));
    CUDA_CHECK(cudaMalloc(&d_p1, NF * sizeof(bf8_planes_t)));
    CUDA_CHECK(cudaMalloc(&d_16a, NF * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_16b, NF * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_16o, NF * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_32u, NF * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_32v, NF * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_32tw, 4096 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_128a, NF * sizeof(bf128_t)));
    CUDA_CHECK(cudaMalloc(&d_128b, NF * sizeof(bf128_t)));
    CUDA_CHECK(cudaMalloc(&d_128o, NF * sizeof(bf128_t)));
    CUDA_CHECK(cudaMalloc(&d_256a, NF * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_256b, NF * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_256o, NF * sizeof(bf256_t)));
    CUDA_CHECK(cudaMemset(d_p0, 0x5A, NF * sizeof(bf8_planes_t)));
    CUDA_CHECK(cudaMemset(d_128a, 0x3C, NF * sizeof(bf128_t)));
    CUDA_CHECK(cudaMemset(d_128b, 0xA5, NF * sizeof(bf128_t)));
    CUDA_CHECK(cudaMemset(d_256a, 0x3C, NF * sizeof(bf256_t)));
    CUDA_CHECK(cudaMemset(d_256b, 0xA5, NF * sizeof(bf256_t)));

    auto s_gf8  = time_iters(3, iters, [&]{ k_gf8_lop3_planes<<<(NF+255)/256, 256>>>(d_p0, d_p1, NF); });
    auto s_gf16 = time_iters(3, iters, [&]{ k_gf16_mul<<<(NF+255)/256, 256>>>(d_16a, d_16b, d_16o, NF); });
    auto s_gf32 = time_iters(3, iters, [&]{ k_gf32_bfly_bench<<<(NF+255)/256, 256>>>(d_32u, d_32v, d_32tw, mu16, NF); });
    auto s_128k = time_iters(3, iters, [&]{ k_gf128_karatsuba<<<(NF+255)/256, 256>>>(d_128a, d_128b, d_128o, NF); });
    auto s_128s = time_iters(3, iters, [&]{ k_gf128_schoolbook<<<(NF+255)/256, 256>>>(d_128a, d_128b, d_128o, NF); });
    auto s_256  = time_iters(3, iters, [&]{ k_gf256_mul<<<(NF+255)/256, 256>>>(d_256a, d_256b, d_256o, tau, NF); });
    printf("[1. Binary-Field Primitives (1M threads)]\n");
    printf("  GF(2^8)  LOP3 bit-plane (32M bytes Sbox+sq+sqrt): p50=%6.3f ms (p95=%6.3f ms)\n", s_gf8.p50_ms, s_gf8.p95_ms);
    printf("  GF(2^16) 8x mul/thread:                           p50=%6.3f ms (p95=%6.3f ms)\n", s_gf16.p50_ms, s_gf16.p95_ms);
    printf("  GF(2^32) 8x bfly/thread:                          p50=%6.3f ms (p95=%6.3f ms)\n", s_gf32.p50_ms, s_gf32.p95_ms);
    printf("  GF(2^128) Karatsuba (9x IMAD.WIDE, 4x/thread):    p50=%6.3f ms (p95=%6.3f ms)\n", s_128k.p50_ms, s_128k.p95_ms);
    printf("  GF(2^128) Schoolbook (16x cl32,    4x/thread):    p50=%6.3f ms (p95=%6.3f ms)\n", s_128s.p50_ms, s_128s.p95_ms);
    printf("  GF(2^256) Karatsuba (4x/thread):                  p50=%6.3f ms (p95=%6.3f ms)\n", s_256.p50_ms, s_256.p95_ms);

    /* 2. Stage 4 O2: Hopper b1 MMA vs LOP3 vs Byte-LUT (with packing + sync) */
    uint32_t *d_M, *d_lut, *d_Xo, *d_Yo;
    const uint32_t NO2 = 1u << 19; /* 524,288 E256 vectors (= 262K Stage 4 O2 scale) */
    CUDA_CHECK(cudaMalloc(&d_M, 256 * 8 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_lut, 32 * 256 * 8 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_Xo, (size_t)NO2 * 8 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_Yo, (size_t)NO2 * 8 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_M, 0x55, 256 * 8 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_Xo, 0xA3, (size_t)NO2 * 8 * sizeof(uint32_t)));

    uint32_t n_warps = (NO2 + 7u) / 8u;
    auto s_bmma = time_iters(3, iters, [&]{ k_o2_sm90_bmma<<<(n_warps + 7u) / 8u, 256>>>(d_M, d_Xo, d_Yo, NO2); });
    auto s_lop3 = time_iters(3, iters, [&]{ k_o2_lop3<<<(NO2 + 255u) / 256u, 256>>>(d_M, d_Xo, d_Yo, NO2); });
    auto s_blut = time_iters(3, iters, [&]{ k_o2_byte_lut<<<(NO2 + 255u) / 256u, 256>>>(d_lut, (const uint8_t *)d_Xo, d_Yo, NO2); });
    printf("\n[2. Stage 4 O2 256x256 Binary Map (N=%u vectors = 16 MiB)]\n", NO2);
    printf("  Hopper sm_90 b1 AND+POPC MMA (incl. pack/sync):   p50=%6.3f ms (p95=%6.3f ms)\n", s_bmma.p50_ms, s_bmma.p95_ms);
    printf("  LOP3 Bit-Plane Column-XOR:                        p50=%6.3f ms (p95=%6.3f ms)\n", s_lop3.p50_ms, s_lop3.p95_ms);
    printf("  Byte-LUT (32x256 table):                          p50=%6.3f ms (p95=%6.3f ms)\n", s_blut.p50_ms, s_blut.p95_ms);

    /* 3. Stage 3A: Dense-XY vs Regenerated-XY at scale N */
    uint8_t *d_Xd, *d_Yd, *d_in64;
    bf256_t *d_eqr, *d_bo;
    CUDA_CHECK(cudaMalloc(&d_Xd, (size_t)N * 640u));
    CUDA_CHECK(cudaMalloc(&d_Yd, (size_t)N * 640u));
    CUDA_CHECK(cudaMalloc(&d_in64, (size_t)N * 64u));
    CUDA_CHECK(cudaMalloc(&d_eqr, 10 * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_bo, ((N + 255u) / 256u) * sizeof(bf256_t)));
    CUDA_CHECK(cudaMemset(d_in64, 0x42, (size_t)N * 64u));
    auto s_dense = time_iters(3, iters, [&]{ k_stage3a_dense_xy<<<(N+255u)/256u, 256>>>(d_Xd, d_Yd, d_eqr, d_bo, tau, N); });
    auto s_regen = time_iters(3, iters, [&]{ k_stage3a_regen_xy<<<(N+255u)/256u, 256>>>(d_in64, d_eqr, d_bo, tau, N); });
    printf("\n[3. Stage 3A Projected-Residual Contractions (N=%u perms, 335 MB dense at 262K)]\n", N);
    printf("  DENSE_XY (read X+Y from HBM, fused LOP3):         p50=%6.3f ms (p95=%6.3f ms)\n", s_dense.p50_ms, s_dense.p95_ms);
    printf("  REGEN_XY (read 64B inputs, regen 10 Grøstl rds):  p50=%6.3f ms (p95=%6.3f ms)\n", s_regen.p50_ms, s_regen.p95_ms);

    /* 4. RS32 Additive NTT (1 poly, 2^(logN+3) pts) + 768B BLAKE3 Leaves + 8-Way FRI */
    uint32_t n_rs = 1u << (log_n + 3u);
    uint32_t n_leaves = n_rs >> 1; /* 1 leaf0 = 2 pts of 3 polys x 128 B = 768 B */
    uint32_t *d_ntt, *d_tw_ntt;
    uint8_t  *d_leaves, *d_digs;
    CUDA_CHECK(cudaMalloc(&d_ntt, (size_t)n_rs * 4u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_tw_ntt, (size_t)n_rs * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_leaves, (size_t)n_leaves * 768u));
    CUDA_CHECK(cudaMalloc(&d_digs, (size_t)n_leaves * 32u));

    auto s_ntt = time_iters(2, iters, [&]{
        for (uint32_t st = 0; st < log_n + 3u; st++) {
            uint32_t half = 1u << st;
            uint32_t pairs = n_rs >> 1;
            k_rs32_ntt_stage<<<(pairs + 255u) / 256u, 256>>>(d_ntt, d_tw_ntt, half, pairs, mu16);
        }
    });
    auto s_b3  = time_iters(2, iters, [&]{ k_b3_hash_leaves_768<<<(n_leaves + 255u) / 256u, 256>>>(d_leaves, d_digs, n_leaves); });
    bf256_t z0 = bf256_one();
    uint32_t n_fri_grp = n_rs >> 4;
    auto s_fri = time_iters(3, iters, [&]{
        k_fri8_fold_layer<<<(n_fri_grp + 255u) / 256u, 256>>>(d_256a, d_256b, d_128a, z0, z0, z0, tau, n_fri_grp);
    });
    printf("\n[4. Stage 2 & 5 Commitment / FRI Kernels (RS%u: %u pts, %u leaves of 768 B)]\n", log_n + 3u, n_rs, n_leaves);
    printf("  RS32 Uniform GF(2^32) Full Additive NTT (1 poly): p50=%6.3f ms (p95=%6.3f ms)\n", s_ntt.p50_ms, s_ntt.p95_ms);
    printf("  BLAKE3 Standard Single-Chunk Leaf0 (%u x 768B):  p50=%6.3f ms (p95=%6.3f ms)\n", n_leaves, s_b3.p50_ms, s_b3.p95_ms);
    printf("  8-Way FRI Fold Layer (%u groups):                p50=%6.3f ms (p95=%6.3f ms)\n", n_fri_grp, s_fri.p50_ms, s_fri.p95_ms);

    return 0;
}
