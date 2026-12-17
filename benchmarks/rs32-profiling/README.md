# RS32 prover and verifier on Ryzen 7 9700X

Baseline is PR #1 at `e00efe8bdee3bb5f7d6a28183fd2acbd48989350`. Candidate is the RS32 implementation introduced alongside this report. Both build the optimized CPU RS32 implementation. The reference binary is an independent compatibility check.

## Final end-to-end proving comparison

The selection criterion was the latency of a complete proof, through serialization. Each verification in this table immediately follows its proof. Absolute times are milliseconds. A triplet is mean / nearest-rank p99 / peak.

| Hashes | Revision | Samples | Prove ms | Verify ms | Median / high-water RSS GiB | Peak prove / verify pass:iteration | Avg CU/block | CU/ns |
|---:|---|---:|---|---|---|---|---|---|
| 16,384 | head | 120 | 16.376 / 18.873 / 19.112 | 1.823 / 1.943 / 2.101 | 0.189 / 0.188 | 5/4 / 5/18 | N/A | N/A |
| 16,384 | candidate | 120 | 15.962 / 16.434 / 17.288 | 1.307 / 1.391 / 1.421 | 0.189 / 0.188 | 4/6 / 2/7 | N/A | N/A |
| 262,144 | head | 36 | 339.653 / 341.005 / 341.005 | 2.260 / 2.322 / 2.322 | 2.812 / 2.813 | 3/6 / 5/6 | N/A | N/A |
| 262,144 | candidate | 36 | 319.648 / 320.487 / 320.487 | 1.807 / 1.854 / 1.854 | 2.815 / 2.816 | 0/2 / 1/6 | N/A | N/A |

- At 16,384, the candidate saved 0.413 ms per proof (2.52% less time). It was faster in 5 of six paired process means. Signed candidate-minus-head differences ranged from -2.120 to +0.013 ms.
- At 262,144, the candidate saved 20.006 ms per proof (5.89% less time). It was faster in 6 of six paired process means. Signed candidate-minus-head differences ranged from -21.730 to -18.988 ms.

At 16,384 the median paired saving was 0.083 ms (about 0.5%). One baseline pass averaged 18.208 ms, compared with 15.935–16.080 ms in the other five, and accounts for most of the overall mean improvement. The source of that slow pass was not established. At 262,144 the full candidate’s Stage 5 fell by 15.338 ms and Stage 4 by 4.488 ms. Stage 3A rose by 0.516 ms across all six pairs.

## Where the prover spends its time

| Size | Upper and lower RS encoding workers | Other leading symbols | User-cycle samples |
|---|---|---|---:|
| 16,384 | Upper 11.73%, lower 10.78% | Worker loop 8.98% (mostly pause instructions), first opening fold 8.85%, GFNI pass 8.16%, opening worker 7.59% | 7,692 |
| 262,144 | Upper 19.79%, lower 10.36% | Sumcheck worker 8.61%, first opening fold 8.19%, GFNI pass 7.07%, projected stream 6.88% | 21,757 |

Percentages are samples across threads inside the original proof call. Worker pause samples alone cannot establish a memory bottleneck or an achievable wall-time saving.

The candidate uses the existing four-coset selective replay patch and its F16 upper transform. At 262,144 it uses 512-point slabs and retains transformed weights in the existing Stage 4 buffers. The prover reads those weights in the first fold after sampling the transcript challenge. At 16,384 it uses 2,048-point slabs and recomputes the weights. CPU Stage 3A retains its original implementation.

### Isolated prover experiments

| Size | Experiment | Mean proving ms | Mean stage or replay ms |
|---|---|---:|---:|
| 262,144 | head (slab confirmation) | 339.565 | replay 24.515 |
| 262,144 | replay1024 (slab confirmation) | 325.281 | replay 9.027 |
| 262,144 | replay512 (slab confirmation) | 323.908 | replay 8.072 |
| 16,384 | replay (Stage 4 comparison) | 15.935 | Stage 4 4.690 |
| 16,384 | reuse (Stage 4 comparison) | 16.037 | Stage 4 4.790 |
| 262,144 | replay (Stage 4 comparison) | 325.084 | Stage 4 85.797 |
| 262,144 | reuse (Stage 4 comparison) | 320.354 | Stage 4 81.574 |

The weight experiment used 2,048-point slabs at 16,384 and 1,024 at 262,144. The independent direct slab comparison above disabled weight reuse. At 262,144, 512-point slabs increased mean after-proof verification from 1.756 to 1.802 ms versus 1,024. At 16,384 the preliminary 4,096-point slab gained only 0.035 ms over 2,048. The final comparison measures the selected changes together.

The next 262K prover target is the initial commitment encoding. With 512-point slabs, encoding and tree construction still took 80.23 ms, plus 12.37 ms to pack the input. The same comparison shows a smaller regression in the initial FRI fold (10.68 to 11.68 ms) alongside the larger replay saving (24.52 to 8.07 ms). At 16K the opening and first-fold workers together account for 16.44% of baseline samples, but writing out all transformed weights lost time. Measuring a smaller intermediate or improving the fold arithmetic would test a different hypothesis. Neither proposed follow-up has a measured speedup.

### Phase regressions and variation

| Size | Phase | Head mean ms | Candidate mean ms | Delta ms | Pairs slower / 6 |
|---|---|---:|---:|---:|---:|
| 16,384 | s1 | 1.057 | 1.087 | +0.029 | 6 |
| 16,384 | s2 | 2.763 | 2.568 | -0.196 | 0 |
| 16,384 | s3a | 4.941 | 4.914 | -0.027 | 5 |
| 16,384 | s4 | 4.831 | 4.704 | -0.128 | 2 |
| 16,384 | s5 | 2.728 | 2.636 | -0.092 | 1 |
| 16,384 | serialize | 0.055 | 0.055 | +0.000 | 4 |
| 262,144 | s1 | 22.040 | 22.104 | +0.064 | 4 |
| 262,144 | s2 | 93.075 | 92.314 | -0.761 | 0 |
| 262,144 | s3a | 94.475 | 94.991 | +0.516 | 6 |
| 262,144 | s4 | 86.256 | 81.768 | -4.488 | 0 |
| 262,144 | s5 | 43.684 | 28.347 | -15.338 | 0 |
| 262,144 | serialize | 0.124 | 0.125 | +0.001 | 4 |

Each pair uses the same deterministic input. Even-numbered final pairs ran head first, and odd-numbered pairs ran candidate first. Causes of timing movement in unchanged code are unresolved. The sample supports only a coarse tail estimate, especially at 262,144 where the 99th percentile equals the sample maximum.

## Verifier profile and independent verification timings

At 16,384, scalar BLAKE3 compression accounted for 25.90%, field multiplication 24.87%, and field squaring 13.27% of 1,560 samples. At 262,144 the corresponding shares were 32.53%, 21.89%, and 10.53% of 1,946 samples. The field patch batches the two Frobenius dot products and squarings four field elements at a time. The Merkle patch batches up to sixteen parent hashes per vector call, with a scalar remainder. Both retain the existing transcript, proof format, length checks and root checks.

| Hashes | Standalone verifier | Samples | Verify mean / p99 / peak ms | Median / high-water process RSS GiB | Avg CU/block | CU/ns |
|---:|---|---:|---|---|---|---|
| 16,384 | head | 160 | 1.574 / 1.590 / 1.591 | 0.010 / 0.023 | N/A | N/A |
| 16,384 | field | 160 | 1.300 / 1.315 / 1.316 | 0.010 / 0.023 | N/A | N/A |
| 16,384 | merkle | 160 | 1.380 / 1.386 / 1.397 | 0.010 / 0.023 | N/A | N/A |
| 16,384 | combined | 160 | 1.112 / 1.132 / 1.132 | 0.010 / 0.023 | N/A | N/A |
| 262,144 | head | 160 | 1.955 / 2.003 / 2.013 | 0.080 / 0.080 | N/A | N/A |
| 262,144 | field | 160 | 1.682 / 1.723 / 1.747 | 0.080 / 0.080 | N/A | N/A |
| 262,144 | merkle | 160 | 1.584 / 1.597 / 1.600 | 0.080 / 0.080 | N/A | N/A |
| 262,144 | combined | 160 | 1.331 / 1.346 / 1.348 | 0.080 / 0.080 | N/A | N/A |

Standalone runs verify a preloaded fixed proof on one core. Each variant ran eight order-balanced processes, with 20 retained calls per process. The combined standalone arm includes both verifier changes and the original 2,048-point prover layout. The final after-proof timings use the complete selected prover configuration. Core load and recent execution differ between the two experiments.

## Validation and scope

The measured implementation passed 18 cases across 8,192, 16,384, 65,536 and 262,144 hashes. The default proof matched the repository fixture byte-for-byte at every size. Additional cases at the two target sizes matched the PR head and passed the unmodified reference verifier. These included uniform encoding and linked workloads. The 16,384 checks included 15, 16, 17, 31, 32 and 33 queries. All built-in tamper checks passed (7/7 independent, 8/8 linked). The earlier 2,048-point combined implementation also passed 32 size/workload/ring-switch/query/encoding combinations. Performance conclusions apply to the timed workload below.

## Measurement and evidence

Ryzen 7 9700X, GCC 15.2.0, Linux, eight physical-core prover workers, main/verifier pinned to CPU 0, native optimized build. Independent permutations, mixed encoding, Radix448, 156 queries, zero PoW. Six alternating pairs, excluding the first two numbered iterations from each process. Each final proof matched the stored fixture. RSS was sampled after each proof/check pair, or after each standalone verification; process high-water covers startup through exit. CU metrics are unavailable for standalone proofs. Cycle profiles use 997 Hz user-cycle sampling restricted to the proof or verification interval. Raw files retain warmup.

[Paired observations](final-timings.csv) · [Reference checks](final-checks.csv) · [Cycle profile](cycles.csv) · [Standalone verification](standalone.csv) · [Slab comparison](confirm.csv) · [Stage 4 comparison](weights.csv)
