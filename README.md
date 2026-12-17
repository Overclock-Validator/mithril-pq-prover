# Mithril PQ Prover

Research code for proving batches of Grøstl-P512 computations and exploring hash-based transaction authentication. The snapshot contains reference and optimized CPU provers, serialized RS32 proofs, wallet experiments, GPU kernels, and Lean models.

## How a relayer could use a batch proof

[**SIR-WOTS**](https://github.com/Overclock-Validator/SIR-WOTS#direct-payments-and-relayer-aggregation) lets a wallet authorize a payment with a SHA-256 signature. The Solana research program checks each authorization directly. This repository explores a separate question. Can an RPC provider, relayer or block builder prove many signature checks together while users keep signing on their own devices?

```text
Direct verification
Wallet → signed payment → wallet program checks the signature and updates state

Proposed aggregation
Wallets → signed payments → relayer builds a proof → verifier checks the proof
                                                    against the ordered payments
```

A batch proof could reduce the signature data that validators receive. They would still need the transactions and enough public information to check which payments the proof covers. The first integration milestone is to bind the ordered messages, signing keys and state transitions to the proof so that a verifier rejects a substituted or reordered payment. A direct fallback would require both paths to enforce the same authorization and replay rules.

The CPU provers here operate on Grøstl-P512 computations. The archived CUDA signature experiment uses Grøstl A3 Direct. Neither establishes verification of a batch of SHA-256 SIR-WOTS payments.

### How a transaction could reference a proof

Two designs are under consideration. Both require new verification logic.

- **Block-level proof.** A leader includes the proof once. Each transaction identifies a scheme, proof and batch index. A one-byte scheme and two 16-bit indices occupy five bytes before framing. Validators reconstruct the ordered statement from the messages, keys, leaf indices and expected roots. They check the proof once and reject duplicate indices or reused signing leaves. Execution still has to enforce the wallet’s replay rules.
- **Program-level anchor.** A verifier checks a proof and records an authenticated batch root in a short-lived account. The wallet checks the account owner, expiry and membership of the exact payment before consuming its authorization. A root alone requires a membership witness or another authenticated lookup. Proof transport, verification cost and account limits remain open.

## Performance by workload

### H100 signature proving

The Phase 3H benchmark report covers an NVIDIA H100 80 GB SXM with CUDA 12.8. The A3 inputs are 1,811-byte Grøstl signatures. Serial p50 measures a batch through proof serialization. The pipeline interval measures time per completed batch across 20 batches. CPU verification is timed separately.

| Workload | Signatures | Proof (KB) | Serial p50 | Pipelined interval | Signatures/s, serial / pipelined | CPU verification |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A3 Direct, RS19 | 339 | 331.4 | 29.03 ms | 26.53 ms | 11,680 / 12,780 | 10.91 ms, 16 threads |
| A3 Direct, RS21 | 1,358 | 393.9 | 86.49 ms | 78.97 ms | 15,700 / 17,200 | 8.78 ms, 8 threads optimized |
| A3 Mode B, RS21 | 1,358 | 390.9 | 88.78 ms | 80.05 ms | 15,300 / 16,960 | 40.54 ms, 16 threads |
| Pruned-W4, RS21 | 3,012 | 394.4 | 70.04 ms | — | 43,000 / — | 4.67 ms, fast verifier |

Pruned-W4 groups three signers per transaction, giving 1,004 transactions in the measured batch. The raw RS21 core took 68.53 ms for 262,144 independent permutations. That workload excludes signature processing. These are reported Phase 3H results. The [archived CUDA summary](https://github.com/Overclock-Validator/SIR-WOTS/blob/main/SIRWOTS_CONTEXT_AND_README.md#2-headline-verified-numbers) records a separate run. Raw Phase 3H timing logs are unavailable here.

### Signature bandwidth

At 1,358 signatures, A3 Direct carries 2,459,338 raw signature bytes. The reported RS21 proof is about 394 KB. The table estimates the cost of repeating that proof size with a padded final batch, using 393,900 bytes per proof. It excludes transaction messages, public inputs, references and framing.

| Signatures | Raw A3 (MB) | RS21 proofs | Estimated proof data (MB) |
| ---: | ---: | ---: | ---: |
| 10,000 | 18.11 | 8 | 3.15 |
| 100,000 | 181.10 | 74 | 29.15 |
| 1,000,000 | 1811.00 | 737 | 290.30 |

A recursive proof could combine batches. Its size and proving time at these scales remain unmeasured.

### CPU proving

The separate Ryzen 9 9950X benchmark series reports the following independent permutation timings. The first row runs two local proofs concurrently. The remaining rows each measure one global proof.

| Permutations | Prover p50 | Permutations/s | One-core verification per proof |
| --- | ---: | ---: | ---: |
| 2 × 8,192 | 10.61 ms wall | 1.544M | 2.21 ms |
| 16,384 | 13.46 ms | 1.217M | 2.38 ms |
| 65,536 | 58.00 ms | 1.130M | 3.84 ms |
| 262,144 | 266.18 ms | 984.8K | 9.51 ms |

The following results use different prover configurations. The 9700X rows include a reproducible benchmark harness.

| Hardware | Work per proof | Proving time | Verification time |
| --- | --- | ---: | ---: |
| Ryzen 7 9700X | 262,144 independent permutations, RS32 | 340.01 ms | 3.235 ms |
| Ryzen 7 9700X | 262,144 independent permutations, wide leaf | 270.53 ms | 11.589 ms |
| Ryzen 9 9950X | 262,144 independent permutations, wide leaf, historical | 194.51 ms | 10.61 ms |

The [9700X report](benchmarks/ryzen-9700x/README.md) gives means over 100 optimized proofs per row. The [9950X results](MITHRIL_STATUS_AND_DIRECTIONS.md) come from a different checkpoint. Independent permutations omit signature wiring, so dividing those rates by a hash count would give an estimate only.

The [CUDA implementation](https://github.com/Overclock-Validator/SIR-WOTS/tree/main/cuda) is archived separately.

**Apple Silicon** measurements cover a different system. The [M4 Pro shielded pool test](https://github.com/Overclock-Validator/SIR-WOTS#stark-proving-benchmarks) took a median 155.17 ms to prove one spend and 2,381.69 ms for 16 spends. A comparable Mac measurement of this binary-field prover remains open.

For direct verification, the [SIR-WOTS v1 native verifier](https://github.com/Overclock-Validator/SIR-WOTS#ryzen-7-9700x-benchmark) processed 251,785 individual authorizations/s on one Ryzen 7 9700X core and 299,189/s in batches of 128. Those rates measure CPU signature checks without proof generation.

## Reproduce the 8K proof

On an AVX-512/GFNI-capable Linux host with GCC, run the following from the repository root. The roadmap classifies this 156-query configuration as a diagnostic benchmark profile. This builds both narrow-leaf provers for 8,192 independent permutations, generates a proof with each, compares their wire bytes with the supplied fixture, and verifies the optimized output with the reference implementation.

```bash
set -eu
build_dir=$(mktemp -d)
for variant in mithril_rs32 mithril_rs32_opt; do
  gcc -O3 -march=native -I. -Ibinius_gpu -Iengine -Iexperiments \
    -DP1_CAT1_256 -DP1_FRI_156Q -DP1_POW_BITS=0 -DP1_NARROW_RS32 \
    -DP1_LOG_HASHES=13 "experiments/$variant.c" -o "$build_dir/$variant" -lpthread -lm
  "$build_dir/$variant" --nt=1 --wl=0 --iters=1 --dump-proof="$build_dir/$variant.bin"
done
cmp "$build_dir/mithril_rs32.bin" "$build_dir/mithril_rs32_opt.bin"
cmp "$build_dir/mithril_rs32.bin" rs32_fixtures/mithril_rs16_8k_indep_radix448.bin
"$build_dir/mithril_rs32" --nt=1 --wl=0 --verify-proof="$build_dir/mithril_rs32_opt.bin"
```

The [Stage 3A and Stage 4 benchmarks](benchmarks/rs32-stage34/README.md) measure the fused CPU rounds, full proving time and proof equivalence. The [RS32 commitment benchmarks](benchmarks/rs32-commitment/README.md) compare complete 16K and 262K proofs against main and the preceding PR revision. The [Ryzen profile](benchmarks/rs32-profiling/README.md) covers four-coset replay, Stage 4 weight reuse, and verifier batching.

The [16K verifier investigation](benchmarks/verifier-16k/README.md) measures the effect of the preceding prover on core frequency and tests the updated arithmetic. The [dense O1 experiment](experiments/o1/README.md) includes the CPU parity path and the CUDA fixture check.

## Pruned-W4 signature witnesses

The host pipeline generates deterministic signed fixtures, verifies each signature, and packs 87 permutation inputs per signer. The full audit uses the same worker count as packing. Each worker re-verifies its signatures and compares every witness byte. The final worker also checks the zero padding. The independent-permutation RS32 proof covers the hash rows. A proof of batch authorization would also need to bind the required signer list and signature wiring.

```sh
gcc -O3 -Wall -Wextra -Werror -I. experiments/mithril_sig_pipeline.c -o pipeline -pthread -lm
./pipeline --nt=8 --n=16384
```

Use `--export-dir=DIR` with an existing directory to save the padded witness. The driver reports signature and witness bytes. [Ryzen timings and reproduction](benchmarks/pruned-w4/README.md)

The [single-byte QUASI QOTS experiment](experiments/quasi-byte-qots/README.md) compares two-, three- and four-chain SHA-256 signatures. It includes native signing and verification timings on an Apple M4 Pro, raw samples and exhaustive byte-level tests.

## Reproduced checks

- On a Ryzen 7 9700X, the two 8K outputs and the fixture shared SHA-256 `3f5b0b03d3fa2b35fbeaba549605bb4dbbc68ca6e72214252005fcbf12e29874` (247,804 bytes). Each prover passed seven tamper checks. The reference verifier accepted the optimized proof and all five standard fixtures (8K, 16K, 64K, and 262K Radix448, plus 262K seven-round).
- The C test passed 16 protocol-profile and wire-format checks and its Merkle parent domain-separation check. The Python harness agreed with the independent BLAKE3 library in 96 cases. The wallet state-machine suite passed all eight checks using stubbed WOTS signing and verification.
- Lean 4.19.0 built the default library. The axiom audit inspected 38 selected declarations, including the coordinate form of conjugation, butterfly and fold equations, and conditional signer-list invariants.

## Ryzen CPU benchmarks

The [Ryzen 7 9700X benchmark report](benchmarks/ryzen-9700x/README.md) compares the reference and optimized RS32 and wide-leaf provers. It includes proving and verification latency, per-stage changes, process RSS, raw observations, and reproduction commands.

## Snapshot coverage

The [CPU status notes](MITHRIL_STATUS_AND_DIRECTIONS.md) report historical Ryzen 9 9950X timings. The [checkpoint manifest](AUDIT_AND_CHECKPOINT_MANIFEST.md) and [roadmap](MITHRIL_STATUS_AND_ROADMAP.md) cover additional artifacts. The restored [RS32 CUDA directory](cuda/README.md) includes the device commitment prover and the host proof emulator. The [H100 records](benchmarks/h100-archive/README.md) identify which runs checked GPU roots and which checked complete host-generated proofs. The `cuda-ghash/` suite includes its own kernels, but its Rust vector generators are also absent. Some Lean modules named in the historical notes belong to other checkpoints.
