# Archived H100 SXM measurements

The supplied logs identify an NVIDIA H100 80 GB HBM3 and CUDA 12.8.93. They cover GPU commitments, a host proof interoperability test, and a GPU stage-kernel timing harness. The reported 262K batch contains 262,144 independent Grøstl permutations. A verified device signature rate is unavailable.

| Permutations | GPU commitment, legacy p50 ms | GPU commitment, fused p50 ms | Stage harness p50 ms | Stage 4 p50 ms | Average CU/block | CU/ns |
|---:|---:|---:|---:|---:|---|---|
| 8,192 | 4.325 | 4.064 | — | — | N/A | N/A |
| 16,384 | — | — | 284.540 | 277.930 | N/A | N/A |
| 65,536 | 27.561 | 26.492 | 1,135.016 | 1,110.588 | N/A | N/A |
| 262,144 | 115.344 | 108.218 | 4,543.245 | 4,441.725 | N/A | N/A |

The commitment interval runs from host input transfer through return of the 32-byte root. Both 8K device runs matched the CPU root. The 64K and 262K commitment logs report timings only. The full 247,804-byte 8K match was produced by host emulation. The host scalar verifier accepted all five fixtures and rejected all 40 modified proofs. [8K and host validation](05_gate1_equivalence.txt) · [Larger commitments](08_stage12_fused_vs_legacy.txt)

The stage driver uses fixed challenges and times separate kernels. In the supplied source, no stage writes a serialized proof to the device buffer copied back to the host. The compiler log contains the earlier O1 moments kernel. The supplied driver launches a newer 512-block O1 reduction and includes a coalesced Stage 2 transform. The archive provides no timings for this combination. A separate O2 microbenchmark exercises a different operation from O1. Subtracting Stage 4 or dividing permutation throughput by 87 would not establish signed batches proved per second. [Archived stage totals and percentiles](06_gate2_gate3_h100_e2e.txt) · [Compiler output](02_ptxas_h100_e2e_bench.txt) · [Isolated kernels](07_gate3_bench_bf_kernels.txt)

The stage log contains 25 observations per size summarized as p50, p95 and peak. Individual observations, means, p99 and process RSS are unavailable. The published source labels the harness as synthetic, initializes its device buffers, sizes its reduction scratch for the largest Stage 4 launch and separates Merkle input from output storage in the timing driver. The archive predates those integration changes. Host-specific paths and machine inventory have been omitted.

For this import, CUDA 12.8.93 with GCC 13 compiled and linked the three executables for `sm_90a`. Host tests reproduced the 8K byte-for-byte proof, both witness layouts, all five fixture acceptances, 40 tamper rejections and all nine contraction configurations. The current device build has no fresh H100 run in this report.
