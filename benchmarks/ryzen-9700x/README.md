# Ryzen 7 9700X CPU prover benchmarks

December 5, 2026 · 2,000 measured proofs · 80 processes · 10 workloads

At 262,144 independent permutations, the optimized RS32 prover cut mean proving time from **533.36 to 340.01 ms** (1.57× throughput). The optimized wide-leaf prover cut it from **374.58 to 270.53 ms** (1.38×). Every workload improved in all four paired passes. Both prover families produced byte-identical reference and optimized proofs for every tested workload.

## Proving performance

| Workload | Reference mean (ms) | Optimized mean (ms) | Speedup | Paired speedup range | Throughput, ref → opt (kperm/s) | Avg CU/block | CU/ns |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RS32 8,192 | 9.50 | 7.72 | 1.23× | 1.22–1.23× | 862.7 → 1,060.6 | N/A | N/A |
| RS32 16,384 | 20.92 | 16.17 | 1.29× | 1.29–1.30× | 783.2 → 1,013.1 | N/A | N/A |
| RS32 65,536 | 116.97 | 84.68 | 1.38× | 1.35–1.42× | 560.3 → 774.0 | N/A | N/A |
| RS32 65,536 chains | 117.04 | 84.72 | 1.38× | 1.37–1.39× | 560.0 → 773.6 | N/A | N/A |
| RS32 262,144 | 533.36 | 340.01 | 1.57× | 1.56–1.57× | 491.5 → 771.0 | N/A | N/A |
| Wide 16,384 | 20.12 | 17.08 | 1.18× | 1.17–1.18× | 814.4 → 959.5 | N/A | N/A |
| Wide 65,536 | 87.82 | 67.75 | 1.30× | 1.27–1.32× | 746.3 → 967.4 | N/A | N/A |
| Wide 65,536 chains | 88.84 | 69.15 | 1.28× | 1.26–1.32× | 737.7 → 947.8 | N/A | N/A |
| Wide 131,072 | 187.26 | 136.02 | 1.38× | 1.37–1.39× | 700.0 → 963.6 | N/A | N/A |
| Wide 262,144 | 374.58 | 270.53 | 1.38× | 1.38–1.39× | 699.8 → 969.0 | N/A | N/A |

## Latency and process memory

Each row contains 100 measured proofs. The peak ID gives the pair and zero-based process iteration. RSS is in GiB.

| Workload | Arm | Prove p50 / p99 / peak (ms) | Peak ID | Verify mean / p99 / peak (ms) | RSS median / max sample / high-water (GiB) |
| --- | --- | --- | --- | --- | --- |
| RS32 8,192 | reference | 9.50 / 9.67 / 9.68 | 4/8 | 2.483 / 2.568 / 2.576 | 0.101 / 0.101 / 0.101 |
| RS32 8,192 | optimized | 7.69 / 7.97 / 8.11 | 3/25 | 2.606 / 2.815 / 2.851 | 0.101 / 0.101 / 0.101 |
| RS32 16,384 | reference | 20.97 / 21.27 / 21.27 | 2/19 | 2.695 / 2.809 / 2.814 | 0.189 / 0.189 / 0.188 |
| RS32 16,384 | optimized | 16.16 / 16.41 / 16.53 | 1/13 | 2.821 / 2.934 / 2.962 | 0.189 / 0.189 / 0.188 |
| RS32 65,536 | reference | 116.18 / 120.25 / 120.37 | 1/25 | 2.957 / 3.011 / 3.031 | 0.716 / 0.716 / 0.716 |
| RS32 65,536 | optimized | 84.29 / 93.80 / 94.69 | 4/6 | 2.966 / 3.043 / 3.061 | 0.713 / 0.713 / 0.714 |
| RS32 65,536 chains | reference | 116.88 / 118.32 / 118.67 | 2/26 | 3.295 / 3.354 / 3.370 | 0.716 / 0.716 / 0.716 |
| RS32 65,536 chains | optimized | 84.69 / 85.34 / 85.40 | 4/17 | 3.276 / 3.336 / 3.349 | 0.713 / 0.713 / 0.714 |
| RS32 262,144 | reference | 533.37 / 536.06 / 536.75 | 4/18 | 3.188 / 3.256 / 3.284 | 2.823 / 2.823 / 2.824 |
| RS32 262,144 | optimized | 339.66 / 342.23 / 342.24 | 4/11 | 3.235 / 3.290 / 3.310 | 2.812 / 2.812 / 2.813 |
| Wide 16,384 | reference | 20.12 / 20.29 / 20.30 | 2/21 | 2.851 / 2.976 / 3.047 | 0.261 / 0.261 / 0.261 |
| Wide 16,384 | optimized | 17.01 / 17.64 / 17.68 | 2/19 | 2.994 / 3.100 / 3.109 | 0.238 / 0.238 / 0.238 |
| Wide 65,536 | reference | 87.86 / 89.88 / 89.92 | 4/26 | 4.593 / 4.646 / 4.651 | 0.931 / 0.931 / 0.930 |
| Wide 65,536 | optimized | 67.66 / 68.95 / 72.90 | 1/16 | 4.597 / 4.692 / 4.729 | 0.838 / 0.838 / 0.836 |
| Wide 65,536 chains | reference | 88.77 / 91.31 / 91.38 | 4/16 | 4.974 / 5.078 / 5.155 | 0.931 / 0.931 / 0.930 |
| Wide 65,536 chains | optimized | 69.10 / 69.51 / 69.52 | 1/17 | 4.973 / 5.037 / 5.137 | 0.838 / 0.838 / 0.836 |
| Wide 131,072 | reference | 186.96 / 190.43 / 191.57 | 1/2 | 6.884 / 6.941 / 6.987 | 1.824 / 1.824 / 1.823 |
| Wide 131,072 | optimized | 136.05 / 136.55 / 136.57 | 1/16 | 6.857 / 6.908 / 6.932 | 1.628 / 1.628 / 1.628 |
| Wide 262,144 | reference | 374.50 / 378.70 / 379.25 | 1/12 | 11.950 / 12.373 / 12.376 | 3.606 / 3.606 / 3.609 |
| Wide 262,144 | optimized | 270.78 / 271.79 / 271.82 | 3/20 | 11.589 / 11.682 / 11.690 | 3.223 / 3.223 / 3.225 |

## Changes by stage

Values are optimized minus reference mean milliseconds per proof. Positive values indicate slower stages. S1 measures witness generation, S2 commitment, S3A zerocheck, S4 ring-switch and sumcheck, and S5 FRI and query opening. Serialization is timed separately.

| Workload | S1 | S2 | S3A | S4 | S5 | Serialize | Verify |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RS32 8,192 | -0.080 | -0.087 | -0.451 | -0.064 | -1.090 | +0.001 | +0.122 |
| RS32 16,384 | -0.031 | -0.188 | -1.624 | -0.502 | -2.402 | +0.001 | +0.126 |
| RS32 65,536 | +0.121 | -4.825 | -10.413 | -0.898 | -16.268 | -0.007 | +0.009 |
| RS32 65,536 chains | +0.136 | -4.978 | -9.859 | -0.918 | -16.696 | -0.005 | -0.019 |
| RS32 262,144 | -0.171 | -20.112 | -92.033 | -4.661 | -76.377 | -0.003 | +0.047 |
| Wide 16,384 | -0.073 | -1.860 | -1.093 | -0.145 | +0.125 | +0.003 | +0.142 |
| Wide 65,536 | -0.003 | -7.873 | -12.109 | -0.123 | +0.039 | -0.001 | +0.005 |
| Wide 65,536 chains | +0.000 | -7.248 | -12.319 | -0.157 | +0.031 | -0.003 | -0.001 |
| Wide 131,072 | -0.102 | -15.784 | -35.265 | -0.073 | -0.011 | -0.003 | -0.026 |
| Wide 262,144 | +0.004 | -32.081 | -71.791 | -0.177 | -0.006 | +0.001 | -0.362 |

## Stage regressions and tail observations

- At 262,144 permutations, RS32 saved 193.35 ms per proof on average. Zerocheck (S3A) accounted for 92.03 ms and FRI/query opening (S5) for 76.38 ms. The wide-leaf prover saved 104.05 ms, primarily in S3A (71.79 ms) and commitment (S2, 32.08 ms).
- **Verification slowed in all four pairs** for RS32 at 8,192, 16,384 and 262,144 permutations (+0.122, +0.126 and +0.047 ms), and for wide-leaf at 16,384 (+0.142 ms). In each case the four optimized pass means exceeded the full range of reference pass means. At 262,144 the wide-leaf verifier improved by 0.362 ms.
- At 65,536 permutations, RS32 witness generation took an extra 0.121 ms for independent inputs and 0.136 ms for chains. Wide-leaf S5 slowed by 0.125 ms at 16,384 and by 0.039 / 0.031 ms for independent / chain inputs at 65,536. Each slowdown repeated across all four pairs with disjoint pass-mean ranges. The stage timers locate these regressions. Their causes remain unresolved.
- Both optimized 65,536 independent workloads had isolated slow proofs. RS32's 94.69 ms peak was 10.45 ms above its own pass median, spread mainly across S2, S3A and S4. The wide-leaf peak was 72.90 ms against a 67.47 ms pass median, with S3A rising from 20.80 to 26.21 ms. Neither optimized peak exceeded its reference peak. No system trace was collected to establish a cause.

## Method and reproduction

Both implementations come from [commit 3bed553](https://github.com/Overclock-Validator/mithril-pq-prover/tree/3bed553004164722a94b82c3760853e9f0ac6a7a). The workloads are deterministic Grøstl-P512 permutation batches. Unqualified rows use independent permutations (`--wl=0`). The two “chains” rows use the variable-length connected workload (`--wl=2`) at the same domain size. Throughput counts permutation positions per second, calculated as total positions divided by total proving time. Chain throughput includes masked positions. These standalone C executables process no Solana blocks or transactions, so consumed CU/block, CU/ns, replay intervals, FRODO settings and replay fold waits are inapplicable.

| Setting | RS32 narrow-leaf | Wide-leaf |
| --- | --- | --- |
| Reference / optimized source in `experiments/` | `mithril_rs32.c` / `mithril_rs32_opt.c` | `mithril_cpu_final.c` / `mithril_cpu_final_opt.c` |
| Prover path | Mixed encoding, Radix448 (`--rs=3`) | Global Bailey commitment, seven-round ring switch (`--global --rs=4`) |
| Parallelism on this CPU | 8 workers on physical cores 0–7 | Global mode selects 16 workers on logical CPUs 0–15, including SMT siblings |
| Proof settings | 156 queries, PoW 0 | 156 queries, PoW 0 |

The machine had one AMD Ryzen 7 9700X, eight physical cores, 16 logical CPUs, 32 MiB L3 and 29.96 GiB of host RAM. It ran Linux 7.0.0-44-generic and GCC 15.2.0 with `-O3 -march=native`, the performance governor, the AMD P-state EPP driver and transparent huge pages set to `never`. The shared benchmark lock covered compilation and execution. Speedup is reference mean proving time divided by optimized mean proving time for the same workload. The historical 9950X figures use a different machine and core topology.

Each workload had four paired passes. With A as reference and B as optimized, the orders were AB, BA, BA, AB. Every arm started a fresh process, ran its built-in validation, then proved and verified the same input 27 times. Iterations 0 and 1 were warmup. Statistics use iterations 2–26. Each arm contributed 100 observations per workload. The paired range shows the four reference/optimized pass-mean ratios. It describes observed run-to-run variation. P99 is the nearest-rank 99th observation out of 100, so a single additional slow proof can move it. Peak is the slowest measured proof.

Proving starts with witness generation and ends after lossless serialization. Verify time comes from the program’s separate proof verifier/decoder. The calling thread started pinned to CPU 0 and the program pinned its other workers. The harness built temporary copies of the drivers with an observation immediately after the existing prove and verify timers. Each observation recorded the stage timers, a monotonic timestamp, and Linux process `VmRSS`. Process high-water RSS came from GNU time across the whole process, including initialization, validation and warmup. The RSS median uses one sample after each measured proof and verification. Linux reports `VmRSS` and GNU time’s high-water value through different accounting interfaces. The largest excess of a resident sample over the process high-water reading was 1.66 MiB. Both readings are preserved.

Each process verified every timed proof and passed its built-in tamper checks (seven for independent permutations, eight for chains). The harness compared the **complete final serialized proof** from every process against the other passes and arm for the same workload. It also compared all independent RS32 sizes to their repository fixtures and ran the standalone RS32 reference verifier on every optimized process’s final proof.

From the repository root on an idle Ryzen 7 9700X with the topology above, Linux, Python 3, GCC, GNU time, and taskset, run this command. The output directory must be new.

```sh
python3 benchmarks/ryzen-9700x/run.py benchmark-output
```

[Per-iteration observations, including warmup](samples.csv) · [Run order, wire hashes, tamper results and high-water RSS](passes.csv) · [Post-warmup statistics for each process](pass-statistics.csv) · [Benchmark harness](run.py)
