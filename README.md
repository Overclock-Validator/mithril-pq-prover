# Mithril PQ prover

Research code for proving batches of Grøstl-P512 computations and exploring hash-based transaction authentication. The snapshot contains reference and optimized CPU provers, serialized RS32 proofs, wallet experiments, GPU kernels, and Lean models.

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
