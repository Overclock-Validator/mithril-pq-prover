# RS32 initial commitment on Ryzen 7 9700X

Compared `main` at `72641198cf0e`, the PR before the encoder change at `6ba38f983c79`, and the PR with the encoder change at `e8691a9`. All three compiled from their own source trees with GCC 15.2.0 and `-O3 -march=native`. The before-encoder comparison isolates this optimization. The comparison with main measures the cumulative PR.

The packer converts 16 input words at a time using the existing AVX-512 nibble lookup for a binary linear map, then places the four 32-bit limbs in their original order. At 262,144 it packs four witness blocks at a time and uses streaming stores. At smaller sizes the witness and packing passes remain separate. The CPU Stage 3A implementation and proof format are shared with the preceding PR revision.

## End-to-end proving

| Hashes | Revision | Samples | Prove mean / p99 / peak ms | Verify mean / p99 / peak ms | Median / high-water RSS GiB | Avg CU/block | CU/ns |
|---:|---|---:|---|---|---|---|---|
| 16,384 | main | 120 | 16.181 / 16.339 / 16.342 | 2.806 / 2.926 / 2.933 | 0.189 / 0.188 | N/A | N/A |
| 16,384 | PR before encoder | 120 | 15.871 / 16.274 / 16.280 | 1.293 / 1.402 / 1.405 | 0.189 / 0.188 | N/A | N/A |
| 16,384 | perf/ryzen-verifier-and-o1 | 120 | 15.662 / 15.951 / 16.016 | 1.321 / 1.383 / 1.387 | 0.189 / 0.188 | N/A | N/A |
| 262,144 | main | 36 | 340.521 / 365.407 / 365.407 | 3.230 / 3.290 / 3.290 | 2.812 / 2.813 | N/A | N/A |
| 262,144 | PR before encoder | 36 | 319.342 / 321.311 / 321.311 | 1.814 / 1.860 / 1.860 | 2.815 / 2.816 | N/A | N/A |
| 262,144 | perf/ryzen-verifier-and-o1 | 36 | 314.517 / 316.580 / 316.580 | 1.798 / 1.869 / 1.869 | 2.815 / 2.816 | N/A | N/A |

At 16,384 the encoder change saved 0.209 ms per proof (1.31% of the preceding PR mean). The candidate was faster in 6/6 paired pass means. Candidate minus preceding PR ranged from -0.252 to -0.136 ms, median -0.217 ms. Slowest candidate proof was pass/iteration 5/3, versus 4/14 for the preceding PR.

At 262,144 the encoder change saved 4.825 ms per proof (1.51% of the preceding PR mean). The candidate was faster in 6/6 paired pass means. Candidate minus preceding PR ranged from -7.369 to -3.123 ms, median -4.605 ms. Slowest candidate proof was pass/iteration 2/4, versus 5/4 for the preceding PR.

The slowest 262K observation on main took 365.407 ms (pass/iteration 1/4). Excluding that observation would lower the main mean by 0.711 ms. The table retains it.

## Commitment timing and phase regressions

At 262,144 the candidate packs while generating the witness. Compare witness generation through commitment (S1 + S2) across revisions. Encode + tree includes coset transformation, leaf hashing and Merkle tree construction. Independent packing wall time is available only when the packer runs in its own pass.

| Hashes | Revision | S1 + S2 ms | Separate pack ms | Encode + tree ms | S3A ms | S4 ms | S5 ms |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16,384 | main | 3.695 | 0.670 | 1.945 | 4.843 | 4.898 | 2.690 |
| 16,384 | PR before encoder | 3.612 | 0.682 | 1.826 | 4.903 | 4.657 | 2.645 |
| 16,384 | perf/ryzen-verifier-and-o1 | 3.306 | 0.405 | 1.829 | 4.883 | 4.666 | 2.752 |
| 262,144 | main | 115.460 | 12.408 | 81.031 | 95.271 | 85.774 | 43.892 |
| 262,144 | PR before encoder | 114.449 | 12.312 | 80.012 | 95.072 | 81.451 | 28.245 |
| 262,144 | perf/ryzen-verifier-and-o1 | 110.159 | included in S1 | 80.447 | 93.929 | 82.053 | 28.252 |

At 16,384 the increases in mean time versus the preceding PR were encode + tree +0.003 ms (3/6 passes slower), S4 +0.009 ms (2/6 passes slower), S5 +0.107 ms (6/6 passes slower), serialization +0.001 ms (6/6 passes slower), verification +0.028 ms (5/6 passes slower). Causes of changes outside the edited code were not established.

At 262,144 the increases in mean time versus the preceding PR were encode + tree +0.435 ms (6/6 passes slower), S4 +0.602 ms (3/6 passes slower), S5 +0.007 ms (2/6 passes slower). Causes of changes outside the edited code were not established.

## Proof compatibility

Warmup and measured calls all passed an exact length and byte comparison with the stored independent Radix448 proof. The byte check runs after both timers stop. Separate runs matched the preceding PR byte for byte at 8K, 16K, 64K and 262K; each wire passed the unmodified reference decoder. The 16K and 262K cases also covered uniform encoding, workload modes 1–3, three ring-switch settings and 17 queries. Built-in negative checks passed (7/7 independent, 8/8 linked). [Compatibility results and digests](compat.csv)

## Method

One exclusive Ryzen 7 9700X, eight physical prover workers, verifier on core 0, mixed encoding, independent permutations, Radix448, 156 queries, zero proof of work. Six processes per arm and size, one of each possible ordering per pass. Discarded two numbered warmup repetitions per process and measured the next 20 (16K) or six (262K). Timers cover proof generation through serialization and, separately, verification immediately after proving. The selected input is an identical deterministic fixture in each arm. Nearest-rank p99 at 262K equals the largest observation. These standalone proofs expose no block CU, slot, or replay wait metrics.

Process RSS was sampled once after each proof/verification pair. The monotonic timestamp and RSS sample follow the timed intervals. GNU time high-water RSS covers the entire process, including initialization and warmup. The retained medians and maximum high-water value are shown in GiB. The two Linux RSS accounting sources may differ slightly. Raw data include warmup and zero-based pass and iteration numbers. [Paired observations](final.csv)

From the measured revision, use separate source checkouts for the two baselines and run the following command on an idle supported Linux host with the same CPU affinity. The driver reads the repository fixtures and refuses to overwrite its output.

```sh
git worktree add --detach ../rs32-main 72641198cf0e
git worktree add --detach ../rs32-before 6ba38f983c79
python3 benchmarks/rs32-commitment/measure.py --main ../rs32-main --prior ../rs32-before --candidate . --output measurements.csv
```
