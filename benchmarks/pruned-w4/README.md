# Pruned-W4 witness pipeline on Ryzen 7 9700X

The host driver generates deterministic signed fixtures, verifies them, and packs 87 permutation inputs per signer. It then re-verifies each signature and compares every canonical witness byte and every padding byte. Both verification and the full audit use the worker count selected by `--nt`.

## Parallel full-witness audit

The serial control is the previous PR #1 head `fb7476326617`. The parallel audit is from `4ba1b65c8fb1` on `perf/ryzen-verifier-and-o1`. The PR target `main` at `72641198cf0e` has the signature verification primitive but no batch audit entry point. The same eight physical cores prepared and packed the same signed fixtures on both revisions. For the audit, the new driver invokes the existing serial checker on disjoint signer ranges. The last range includes all trailing padding. A range assigned to a thread that fails to start runs on the caller.

| Rows | Signatures | Audit workers | Audit mean / p99 / peak ms | Whole command mean / p99 / peak ms | Process RSS median / peak GiB | Avg CU/block | CU/ns |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 188 | 1 | 9.292 / 9.3 / 9.3 | 31.693 / 33.767 / 33.767 | 0.0040 / 0.0035 | N/A | N/A |
| 16,384 | 188 | 8 | 1.383 / 2.5 / 2.5 | 24.671 / 32.076 / 32.076 | 0.0030 / 0.0035 | N/A | N/A |
| 262,144 | 3,013 | 1 | 146.892 / 147.4 / 147.4 | 445.064 / 452.343 / 452.343 | 0.0229 / 0.0224 | N/A | N/A |
| 262,144 | 3,013 | 8 | 20.300 / 20.6 / 20.6 | 316.731 / 319.513 / 319.513 | 0.0069 / 0.0228 | N/A | N/A |

On the Ryzen 7 9700X, the full audit was faster in all 12 measured pairs at each size. Paired savings ranged from 6.8–8.1 ms at 16K (6.72× mean speedup) and 125.6–127.2 ms at 262K (7.24×). The complete command includes startup, key generation and signing, verification and packing, four tamper checks, restoration, the full audit, witness export and the measurement wrapper. Mean command time fell 22.2% and 28.8%. At 16K the command improved in 11/12 pairs. In pair 7 it rose 0.893 ms while key generation and signing rose from 10.4 to 19.9 ms, before the audit ran. The source of that variation is unresolved. At 262K the command improved in 12/12 pairs.

GCC 15.2.0, `-O3 -march=native`, CPUs 0–7, shared benchmark lock. Pair 0 warmed both revisions at both sizes and was excluded. The next 12 pairs alternated revision and size order in fresh processes. The driver reports audit time to 0.1 ms, including worker startup and joins. Nearest-rank p99 equals the maximum for 12 observations. RSS was sampled every 2 ms during the measured process lifetimes. Peak is the maximum whole-process high-water from GNU time. The sampled median and kernel high-water use different Linux interfaces. All 52 runs passed the four tamper checks and exported identical bytes within each size. [Raw phase times, process peaks and witness checksums](audit.csv) · [Timestamped process RSS](audit-rss.csv.gz)

Strict and address/undefined-behavior sanitizer builds passed the host wiring suite on the Ryzen. The tests cover unequal partitions, signature and witness corruption at worker boundaries, forced thread-start failures, undersized buffers, corrupt padding, empty signer batches and excess worker requests.

To repeat the comparison from the repository root on the same CPU topology:

```sh
build=$(mktemp -d)
git archive fb7476326617 experiments/mithril_sig_pipeline.c mithril_sig_batch.h wots_pruned_w4.h | tar -x -C "$build"
gcc -O3 -march=native -Wall -Wextra -Werror -I"$build" "$build/experiments/mithril_sig_pipeline.c" -pthread -lm -o "$build/serial"
gcc -O3 -march=native -Wall -Wextra -Werror -I. experiments/mithril_sig_pipeline.c -pthread -lm -o "$build/parallel"
taskset -c 0-7 python3 benchmarks/pruned-w4/audit.py "$build/serial" "$build/parallel" audit-results
```

The measurements below cover the introduction of the host pipeline at `afa33cc9c746` compared with `main` at `72641198cf0e`. Their whole-driver audit timings use the earlier serial implementation.

## Matched verification and packing

188 signatures fill 16,356 of 16,384 rows. The direct arm calls the target branch’s verification primitive once per signature and writes the same padding. The one-worker batch arm measures wrapper overhead. The eight-worker arm took 1.206 ms on average, a 7.53× speedup over the 9.076 ms direct loop. All process exports had SHA-256 `1acee09bfdbd660f4b162cdbf1628a8e00336147ce5aa5a6a63daf73a43ffd04`.

| 16K verify + pack | Workers | n | Mean / p99 / peak ms | RSS median / peak GiB | Avg CU/block | CU/ns |
|---|---:|---:|---:|---:|---:|---:|
| main, direct loop | 1 | 60 | 9.076 / 9.107 / 9.107 | 0.0039 / 0.0033 | N/A | N/A |
| perf/ryzen-verifier-and-o1 | 1 | 60 | 9.077 / 9.105 / 9.105 | 0.0039 / 0.0033 | N/A | N/A |
| perf/ryzen-verifier-and-o1 | 8 | 60 | 1.206 / 1.477 / 1.477 | 0.0039 / 0.0033 | N/A | N/A |

Each arm ran six processes in alternating forward/reverse order, with the first two of twelve iterations excluded per process. The timed region starts after prefilling the output buffer and ends after verifying the signatures and writing padding. Each iteration then regenerates the canonical trace for comparison. The C control preincludes the exact W4 header from the target commit. [Individual timings and export checksums](pack.csv)

## Whole driver

Each cell below gives mean / p99 / peak over five measured fresh processes per setting, after one discarded process. For these sample sizes the nearest-rank p99 equals the observed maximum. The driver prints phase times to 0.1 ms. The three columns measure distinct operations. Process setup, the four tamper checks, restoration and optional file I/O are outside these timers.

| Rows | Signatures | Workers | Keygen + sign ms | Verify + pack ms | Serial audit ms | RSS median / peak GiB | Avg CU/block | CU/ns |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 94 | 8 | 5.32 / 5.40 / 5.40 | 0.70 / 0.70 / 0.70 | 4.64 / 4.70 / 4.70 | 0.0034 / 0.0028 | N/A | N/A |
| 16,384 | 188 | 1 | 76.96 / 77.10 / 77.10 | 9.22 / 9.30 / 9.30 | 9.10 / 9.10 / 9.10 | 0.0027 / 0.0035 | N/A | N/A |
| 16,384 | 188 | 8 | 10.62 / 10.70 / 10.70 | 1.32 / 1.40 / 1.40 | 9.24 / 9.30 / 9.30 | 0.0040 / 0.0035 | N/A | N/A |
| 65,536 | 753 | 8 | 42.56 / 43.80 / 43.80 | 5.10 / 5.20 / 5.20 | 36.84 / 36.90 / 36.90 | 0.0078 / 0.0074 | N/A | N/A |
| 262,144 | 3,013 | 8 | 169.98 / 170.30 / 170.30 | 20.44 / 20.50 / 20.50 | 146.66 / 146.90 / 146.90 | 0.0229 / 0.0226 | N/A | N/A |

The serial audit cost 9.24 ms at 16K and 146.66 ms at 262K with eight-worker preparation. The earlier archive audit covered the root and authentication path. The measured revision checks all rows against their canonical encodings, including the message block, and checks padding. All 30 processes passed four signature tamper checks. The independent host wiring test checked 8,500 copy edges and 200 public boundaries and rejected all 87 mutations in its edge/boundary suite. Additional regressions corrupted each witness row and the padding, and injected thread-creation failures in both batch operations. [Driver phase times and high-water RSS](pipeline.csv) · [Timestamped process RSS](rss.csv)

## Prover regression check

The CPU provers used their existing independent-permutation workload, 156 queries and zero PoW. RS32 used eight physical cores and wide used 16 logical CPUs. Each arm contributed 150 timed iterations across six order-balanced processes, following two warmups per process. Proving includes serialization. Verification is timed separately on one core.

| 16K independent permutations | Branch | Prove mean / p99 / peak ms | Verify mean / p99 / peak ms | RSS median / peak GiB | Avg CU/block | CU/ns |
|---|---|---:|---:|---:|---:|---:|
| RS32 | main | 16.170 / 16.341 / 16.360 | 2.823 / 2.941 / 2.947 | 0.1886 / 0.1883 | N/A | N/A |
| RS32 | perf/ryzen-verifier-and-o1 | 16.048 / 16.354 / 16.400 | 1.848 / 1.939 / 1.981 | 0.1886 / 0.1883 | N/A | N/A |
| Wide | main | 18.144 / 64.142 / 64.428 | 2.990 / 3.098 / 3.106 | 0.2379 / 0.2378 | N/A | N/A |
| Wide | perf/ryzen-verifier-and-o1 | 16.853 / 17.274 / 19.152 | 2.331 / 2.413 / 2.423 | 0.2379 / 0.2377 | N/A | N/A |

RS32 mean proving improved 0.121 ms and its observed peak rose 0.040 ms. Stage 2 took 0.046 ms longer on average across all six paired passes. Stage 3A took 0.026 ms longer on average and rose in five pairs. Stage 4 fell 0.178 ms and improved in all six. The existing CPU S3A source is identical to the previous PR head. Wide proving had an unexplained 64.428 ms peak on main in pass 1, iteration 21, including 29.778 ms in Stage 4. Median wide proving was 17.009 ms on main and 16.830 ms on the PR. [Raw proof timings and stage breakdowns](prover-16k-samples.csv) · [Proof checksums and process peaks](prover-16k-passes.csv)

As a separate interoperability check, a benchmark-only input loader fed the verified 16K and 262K exports to the optimized independent-permutation RS32 prover. Both sizes produced repeatable proofs which passed verification and the seven existing tamper checks. This statement covers the Grøstl rows. Binding those rows to a public signer list and enforcing the signature graph inside RS32 requires additional circuit work.

## Conditions and reproduction

Ryzen 7 9700X, Linux, GCC 15.2.0, `-O3 -march=native`. The standalone host benchmarks held the shared test lock and used physical CPUs 0–7. RSS sampling for signature runs polled Linux process status every 2 ms. The matched-loop median uses samples between the end of the second warmup and the end of the last retained timing. The driver median covers the measured process lifetimes. For the prover, RSS is sampled after each measured proof. Peaks are GNU time process high-water measurements over the whole process including startup. Linux reports resident-page snapshots and high-water values through different interfaces. Small processes here had sampled RSS above the high-water reading. Both observations are retained. There are no replay blocks, slots, consumed CU, fold waits or FRODO settings in these workloads.

From the repository root, on the same Linux CPU topology:

```sh
taskset -c 0-7 python3 benchmarks/pruned-w4/run.py pipeline-results
python3 benchmarks/verifier-16k/reproduce.py prover-results
gcc -O3 -Wall -Wextra -Werror -I. tests/test_pw4_wiring_soundness.c -pthread -lm -o wiring
./wiring
(cd lean && lake build && lake env lean -DwarningAsError=true PohWotsPQ/AxiomAudit.lean)
```
