# RS32 Stage 3A and Stage 4 on Ryzen 7 9700X

The measured revisions are target `main` at `72641198cf0e`, the preceding PR at `44f2597c153a`, and the updated PR at `681ae252d145`. All three arms use the optimized CPU RS32 prover. The preceding PR comparison isolates the work described here.

## Changes

Stage 3A transforms the high and low halves of a projected field value from the same witness rows in rounds 3–5. A GFNI byte-matrix kernel computes both halves and handles the paired-row XOR where needed. In round 13 and later, the worker folds the previous challenge into the existing structure-of-arrays buffers and accumulates the new message while the folded values are in registers. This removes a separate traversal and two temporary arrays. Independent permutation rounds run on separate workers when the hash dimension is large. The transcript still draws each challenge after the corresponding message.

Stage 4 evaluates the last radix block at the existing ring-switch challenge to recover the opening sum. The odd sum is that total plus the even sum in characteristic two. This removes an independent accumulation for Radix448 and 7-round ring switching. Legacy mode computes the odd sum directly. At 262K the first opening round also saves the converted terms alongside the weights with streaming stores, and the next fold reads them back. Smaller geometries recompute the terms.

## Full proving and verification

| Hashes | Revision | Samples | Prove mean / p99 / peak ms | Verify mean / p99 / peak ms | Median / high-water process RSS GiB | Avg CU/block | CU/ns |
|---:|---|---:|---|---|---|---|---|
| 16,384 | main | 120 | 16.209 / 16.462 / 16.634 | 2.795 / 2.917 / 2.918 | 0.189 / 0.188 | N/A | N/A |
| 16,384 | preceding PR | 120 | 15.704 / 15.994 / 16.031 | 1.298 / 1.372 / 1.384 | 0.189 / 0.188 | N/A | N/A |
| 16,384 | perf/ryzen-verifier-and-o1 | 120 | 15.253 / 15.541 / 15.570 | 1.323 / 1.418 / 1.433 | 0.189 / 0.188 | N/A | N/A |
| 262,144 | main | 36 | 339.790 / 342.027 / 342.027 | 3.225 / 3.296 / 3.296 | 2.812 / 2.813 | N/A | N/A |
| 262,144 | preceding PR | 36 | 315.719 / 317.756 / 317.756 | 1.797 / 1.860 / 1.860 | 2.815 / 2.816 | N/A | N/A |
| 262,144 | perf/ryzen-verifier-and-o1 | 36 | 309.412 / 311.155 / 311.155 | 1.797 / 1.844 / 1.844 | 2.815 / 2.816 | N/A | N/A |

At 16,384 the updated PR saved 0.452 ms per proof (2.88% less elapsed time) against the preceding PR. The updated PR was faster in all six paired passes. The paired change ranged from -0.522 to -0.357 ms. The median paired change was -0.455 ms.

At 262,144 the updated PR saved 6.307 ms per proof (2.00% less elapsed time) against the preceding PR. The updated PR was faster in all six paired passes. The paired change ranged from -6.912 to -5.716 ms. The median paired change was -6.353 ms.

## Phase and tail checks

| Hashes | Phase | main mean ms | Preceding PR mean ms | Updated PR mean ms | Change from preceding PR ms | Pairs slower / 6 |
|---:|---|---:|---:|---:|---:|---:|
| 16,384 | Witness | 1.089 | 1.080 | 1.132 | +0.052 | 6 |
| 16,384 | Commitment | 2.594 | 2.221 | 2.167 | -0.054 | 2 |
| 16,384 | Stage 3A | 4.864 | 4.913 | 4.614 | -0.299 | 0 |
| 16,384 | Stage 4 | 4.921 | 4.668 | 4.605 | -0.063 | 0 |
| 16,384 | Stage 5 | 2.687 | 2.767 | 2.681 | -0.086 | 0 |
| 16,384 | Serialize | 0.054 | 0.055 | 0.055 | -0.000 | 1 |
| 16,384 | Verify | 2.795 | 1.298 | 1.323 | +0.025 | 4 |
| 262,144 | Witness | 21.994 | 29.699 | 29.713 | +0.014 | 3 |
| 262,144 | Commitment | 93.114 | 80.396 | 80.461 | +0.065 | 6 |
| 262,144 | Stage 3A | 95.171 | 95.600 | 92.599 | -3.002 | 0 |
| 262,144 | Stage 4 | 85.723 | 81.489 | 78.254 | -3.235 | 0 |
| 262,144 | Stage 5 | 43.663 | 28.409 | 28.260 | -0.150 | 0 |
| 262,144 | Serialize | 0.125 | 0.125 | 0.125 | -0.000 | 3 |
| 262,144 | Verify | 3.225 | 1.797 | 1.797 | -0.000 | 3 |

Slowest proofs at 16,384 were main 16.634 ms (pass 5, iteration 8), preceding PR 16.031 ms (pass 3, iteration 14), perf/ryzen-verifier-and-o1 15.570 ms (pass 4, iteration 18).

Slowest proofs at 262,144 were main 342.027 ms (pass 2, iteration 4), preceding PR 317.756 ms (pass 4, iteration 5), perf/ryzen-verifier-and-o1 311.155 ms (pass 4, iteration 4).

At 16K, witness generation rose by 0.052 ms in all six paired passes and verification rose by 0.025 ms on average. At 262K, commitment rose by 0.065 ms in all six passes. At that size both PR revisions include packing in the witness interval, while main includes it in commitment. Compare the sum of those intervals across main and the PR. The input is identical across all passes. The number of 262K observations makes nearest-rank p99 equal the observed maximum. Timing movement in unedited phases has no demonstrated cause in this experiment.

## Validation

All 540 serialized proofs, including the two warmups per process, matched the stored Radix448 fixture in both length and bytes. Every proof passed verification. The fused high-axis kernel also matched scalar results in 30 cases, covering both sum selections and zero, one and random challenges. Opt-in CPU O1 parity builds at 8K and 16K matched the fixtures. Another 24 comparisons across 8K, 16K, 64K and 262K matched the preceding PR and passed the independent reference verifier. Cases covered eight and sixteen workers, independent and linked workloads, mixed and uniform encoding, three ring-switch settings and a 17-query case. All applicable built-in negative checks passed (7/7 independent, 8/8 linked). [Case matrix and wire digests](compat.csv)

## Measurement and reproduction

One exclusively locked Ryzen 7 9700X, GCC 15.2.0, native optimization, eight physical prover workers, verifier on CPU 0. Independent permutations, mixed encoding, Radix448, 156 queries, zero PoW. One process per arm in each of the six possible orderings. After two numbered warmups, each process contributed 20 proofs at 16K or six proofs at 262K. The proof interval includes serialization. Verification immediately follows the proof. The subsequent byte check and timestamped RSS sample are outside both intervals. RSS samples are per proof/verification pair; GNU time records the full child process high-water, including startup and warmup. The two kernel RSS accounting sources can differ slightly. Standalone proofs have no Solana slots, replay waits, or consumed CU. [Raw observations with pass order, timings, RSS and digests](timings.csv)

Run from the measured source revision on an idle host with the same instruction set and affinity. The benchmark uses the shared RS32 comparison driver.

```sh
git worktree add --detach ../rs32-main 72641198cf0e
git worktree add --detach ../rs32-before 44f2597c153a
python3 benchmarks/rs32-commitment/measure.py --main ../rs32-main --prior ../rs32-before --candidate . --output stage34.csv
```
