# Recovering 16K verification time on Ryzen 7 9700X

The optimized build on `main` had lower proving latency and higher verification latency than the reference. After verifying identical proof bytes with the same verifier library, most of that difference tracked the effective frequency of the core immediately after proving. The updated arithmetic recovers the verification time. Both families also improved mean proving time in every 16K pair.

## What caused the original slowdown?

The two top-level verifier bodies are identical between the original reference and optimized drivers for each family. To distinguish compilation from the state left by the prover, both producer executables loaded each verifier as a shared library. Each cell below is the mean of 100 post-warmup checks of identical proof bytes (four order-balanced passes). Swapping the preceding producer adds 0.12–0.15 ms. Swapping verifier libraries behind the same producer changes the mean by at most 0.008 ms.

| Family | Producer | Reference verifier library (ms) | Optimized verifier library (ms) |
|---|---|---:|---:|
| RS32 | Reference | 2.748 | 2.756 |
| RS32 | Optimized | 2.882 | 2.878 |
| Wide | Reference | 2.889 | 2.886 |
| Wide | Optimized | 3.025 | 3.031 |

A second experiment pinned the calling thread to CPU 0, used the **same reference verifier library** for both producers, and bracketed each verifier call with fenced APERF and MPERF reads. Four checks of the same in-memory proof followed each production. The table uses four balanced passes × 20 measured iterations. Frequency is expressed relative to the counter reference rate as the ratio of summed APERF to summed MPERF.

| Family | Preceding producer | First verify (ms) | First APERF/MPERF | First actual cycles (millions) | Fourth verify (ms) |
|---|---|---:|---:|---:|---:|
| RS32 | Reference | 2.706 | 1.391 | 14.283 | 2.534 |
| RS32 | Optimized | 2.865 | 1.317 | 14.311 | 2.535 |
| Wide | Reference | 2.867 | 1.387 | 15.080 | 2.735 |
| Wide | Optimized | 3.025 | 1.311 | 15.046 | 2.736 |

Effective frequency during the first verification was 5.3% lower for RS32 and 5.5% lower for wide-leaf after the optimized producer. Actual cycles differed by less than 0.3%. The repeat checks converged within 0.001 ms at the displayed precision. Most of the additional elapsed time appeared in the ring-switch/Frobenius interval. The specific boost, thermal or power-control mechanism behind the frequency transition was not established. [Crossed-verifier data](crossed-verifier.csv) · [Counter samples](frequency.csv)

## 16,384 independent permutations

`main optimized` is the published optimized driver at `72641198cf0e`. `Reference` is the corresponding reference driver at the same commit. `PR optimized` is the optimized driver on `perf/ryzen-verifier-and-o1` (measured source commit `a1c6212f38a3`). The PR uses the quadratic field conjugate to advance 128 Frobenius steps, four-way field squares between successive powers, and four-way products for the prover’s dense Stage 4 weights. The verifier only needs the factored weights and skips constructing the two dense tables.

| Family | Arm | n | Prove mean / p99 / peak (ms) | Verify mean / p99 / peak (ms) | Prove peak pass/iteration | Process RSS median / peak (GiB) | Avg CU/block | CU/ns |
|---|---|---:|---:|---:|---|---:|---:|---:|
| RS32 | Reference | 150 | 20.932 / 21.400 / 22.044 | 2.688 / 2.823 / 2.825 | 2/3 | 0.189 / 0.188 | N/A | N/A |
| RS32 | main optimized | 150 | 16.148 / 16.310 / 16.336 | 2.848 / 2.935 / 2.963 | 3/10 | 0.189 / 0.188 | N/A | N/A |
| RS32 | PR optimized | 150 | 16.075 / 16.321 / 16.891 | 1.851 / 1.946 / 1.953 | 2/7 | 0.189 / 0.188 | N/A | N/A |
| Wide | Reference | 150 | 20.120 / 20.339 / 20.363 | 2.852 / 2.945 / 2.953 | 1/26 | 0.261 / 0.261 | N/A | N/A |
| Wide | main optimized | 150 | 17.041 / 17.613 / 17.652 | 2.993 / 3.075 / 3.111 | 3/12 | 0.238 / 0.238 | N/A | N/A |
| Wide | PR optimized | 150 | 16.852 / 17.164 / 17.347 | 2.331 / 2.401 / 2.403 | 5/10 | 0.238 / 0.238 | N/A | N/A |

Proving improved by 0.073 ms for RS32 and 0.189 ms for wide-leaf over the previous optimized build. Verification improved by 0.997 ms and 0.663 ms, respectively. Each improvement repeated across all six passes. Stage 4 proving saved 0.177 / 0.212 ms. Mean RS32 S3A increased 0.054 ms in all six pairs, and S5 increased 0.046 ms in five. Wide-leaf S5 increased 0.015 ms in all six. The RS32 proving peak increased 0.555 ms, with p99 up 0.011 ms. At the new peak, S4 was 0.69 ms above that pass’s median. These smaller regressions remain unexplained. [Individual observations](16k-samples.csv) · [Process high-water RSS, phase summaries and proof checksums](16k-passes.csv)

## 262,144 independent permutations

The additional RS32 arm applies the supplied four-coset replay experiment to the PR sources. When the hit slabs fit the workspace and the upper twiddles use the small field, it reuses source slab loads across four cosets. The comparison measures total proving time and includes the fallback. The one-million-permutations-per-second result supplied for a 16-core 9950X is an independent measurement on different hardware.

| Family | Arm | n | Prove mean / p99 / peak (ms) | Verify mean / p99 / peak (ms) | Prove peak pass/iteration | Process RSS median / peak (GiB) | Avg CU/block | CU/ns |
|---|---|---:|---:|---:|---|---:|---:|---:|
| RS32 | main optimized | 60 | 343.492 / 345.426 / 345.426 | 3.223 / 3.304 / 3.304 | 3/6 | 2.812 / 2.813 | N/A | N/A |
| RS32 | PR optimized | 60 | 339.718 / 341.087 / 341.087 | 2.260 / 2.341 / 2.341 | 5/10 | 2.812 / 2.813 | N/A | N/A |
| RS32 | PR + replay patch | 60 | 328.757 / 330.086 / 330.086 | 2.280 / 2.398 / 2.398 | 1/7 | 2.812 / 2.813 | N/A | N/A |
| Wide | main optimized | 40 | 270.091 / 271.441 / 271.441 | 11.531 / 11.612 / 11.612 | 2/8 | 3.223 / 3.225 | N/A | N/A |
| Wide | PR optimized | 40 | 270.490 / 271.175 / 271.175 | 10.896 / 10.953 / 10.953 | 4/9 | 3.223 / 3.225 | N/A | N/A |

RS32 proving improved by 3.774 ms on the PR. Its S3A stage rose by 0.576 ms in all six pairs while S4 fell by 4.379 ms. Adding the experimental replay patch cut a further 10.961 ms overall (about 797,000 permutations/s). S5 fell from 43.699 to 31.990 ms. S4 rose from 85.224 to 86.189 ms and verification rose 0.020 ms. Memory-controller traffic was not measured.

Wide-leaf proving rose by 0.399 ms (0.15%) on the PR. Three of four pairs were slower. The range of process means overlapped (269.416–270.903 ms on main, 270.308–270.657 ms on the PR). S2 and S4 increased 0.294 ms and 0.207 ms respectively. Verification fell 0.635 ms. The source of the small proving regression remains unresolved. [Individual observations](262k-samples.csv) · [High-water memory and proof checksums](262k-passes.csv)

## Correctness checks

- Both 16K drivers reproduced the reference proof bytes for all four workloads in ring-switch modes 0, 3 and 4 (24 family/workload/mode comparisons). Each driver verified its full proofs and exercised the built-in tamper cases.
- The Frobenius shortcut agreed with repeated scalar squaring on every one of the 256 binary basis vectors at all 256 powers, including negative representatives.
- At 262K the four-coset variant reproduced the independent fixture and matched the published optimized driver on variable-length chains and Merkle paths.
- At 8K the opt-in O1 CPU parity projection matched the complete reference wire proof for all four workloads. All four outputs passed the independent reference executable. The H100-compatible dense kernel compiled offline. Its packed host model matched all 128 native fixture words. Device execution and end-to-end GPU timings are open.

## Conditions and reproduction

The CPU was a Ryzen 7 9700X, Linux 7.0.0-44-generic, AMD P-state EPP performance governor, GCC 15.2.0, `-O3 -march=native`. Each benchmark held the shared machine lock. The main thread started on CPU 0. RS32 used eight physical cores, mixed encoding and Radix448. Wide-leaf used the global Bailey path and 16 logical CPUs with SMT. Both used 156 queries and zero PoW. Proving includes witness generation through serialization. Verification uses the program’s separate decode-and-verify timer. Process setup, validation and two additional warmup iterations per process are excluded. Each 16K process contributed 25 measured observations, and each 262K process contributed ten. All three-arm comparisons ran every ordering once. The two-arm 262K wide-leaf comparison ran AB, BA, BA, AB. P99 uses the nearest rank. The 262K p99 equals the peak because each arm has fewer than 100 observations.

RSS was sampled from the process after each proof and verification. Peak RSS is GNU time's whole-process high-water measurement, including initialization and warmup. The sampled median can slightly exceed GNU time's reading because Linux uses different accounting interfaces. There are no slots, transactions, CU, FRODO settings or fold waits in these standalone C benchmarks. Proof identity was checked across all arms on the complete final proof of each pass, with the published RS32 fixtures as additional oracles.

From the repository root on the CPU topology above, run:

```sh
python3 benchmarks/verifier-16k/reproduce.py results-16k
python3 benchmarks/verifier-16k/reproduce.py --log-size 18 results-262k
```

The replay patch is applied only to a temporary copy by the reproduction harness. The dense O1 parity and CUDA experiments are described in the [O1 implementation notes](../../experiments/o1/README.md).
