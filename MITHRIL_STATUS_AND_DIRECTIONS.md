# Mithril PQ Prover: Latest Status, Verified Benchmarks, and Next Directions

> The 9950X timings below are historical measurements. See the [snapshot validation](README.md) for the correctness checks reproduced for this publication.

Date: 2026-12-05
Bundle: `mithril-latest-20261205.tar.gz` (includes untouched baselines, optimized CPU provers, machine-checked Lean 4 proofs, and this roadmap)

---

## 1. Repository & Artifact Inventory

Inside `mithril-latest-20261205.tar.gz`:

- **Wide-Leaf CPU Prover:**
  - `experiments/mithril_cpu_final.c` (untouched reference baseline)
  - `experiments/mithril_cpu_final_opt.c` (optimized Zen 5 AVX-512 / GFNI prover)
- **Narrow RS32 CPU Prover:**
  - `experiments/mithril_rs32.c` (untouched reference baseline & reference verifier)
  - `experiments/mithril_rs32_opt.c` (Pass 3 optimized prover: algebraic + memory-traffic + Stage 5 AVX-512 + padded slab stride; 100% byte-for-byte proof identical to untouched `mithril_rs32.c`)
- **Lean 4 Machine-Checked Proofs (Lean `v4.19.0`, 0 `sorry`s, 0 custom axioms):**
  - `lean/PohWotsPQ/MithrilOptIdentities.lean`
- **This document:**
  - `MITHRIL_STATUS_AND_DIRECTIONS.md`

---

## 2. Verified CPU Prover Benchmarks (AMD Ryzen 9 9950X, 16T, `pow=0`)

All runs pinned to physical cores (`taskset -c 0-15`, `nt=16`, `pow=0`). Zero protocol, transcript, or verifier changes.

### 2a. Narrow RS32 (`mithril_rs32.c` vs `mithril_rs32_opt.c` Pass 3)

Every `(scale, workload)` proof matched the untouched `mithril_rs32` proof **byte-for-byte** (`cmp -s` + `sha256sum`), passed all `7/7` or `8/8` tamper checks, and cross-verified (`PASS, err=0`) under the untouched `mithril_rs32` reference verifier (`--verify-proof=`).

*(Note: `experiments/mithril_rs32.c` canonically supports `P1_LOG_HASHES` in `{13 (8K), 14 (16K), 16 (64K), 18 (262K)}` with fixed per-scale FRI arities. No new 131K protocol variant was introduced.)*

| Scale (`wl=0`) | Base p50 | Pass 3 Opt p50 (p95 / p99) | Speedup | Opt Perms/s | 1-Core Verify | Wire Size | Peak RSS (Base / Opt) |
|---|---|---|---|---|---|---|---|
| **16K** (`L=14`) | `16.31 ms` | **`13.32 ms`** (`13.57` / `13.99`) | **+22.4%** | `1,229.9K/s` | `2.53 ms` | `266,492 B` (`260.25 KiB`) | `196.6` / `196.8 MB` |
| **64K** (`L=16`) | `85.48 ms` | **`60.28 ms`** (`61.12` / `61.12`) | **+41.8%** | `1,087.1K/s` | `2.83 ms` | `332,412 B` (`324.62 KiB`) | `736.4` / `735.2 MB` |
| **262K** (`L=18`) | `424.65 ms` | **`270.65 ms`** (`272.05` / `272.05`) | **+56.9%** | `968.6K/s` | `3.05 ms` | `390,364 B` (`381.21 KiB`) | `2,895.7` / `2,883.8 MB` |

**262K (`wl=0`) Stage Breakdown (Base -> Pass 3 Opt):**
- `S1` (Witness): `18.25 -> 18.14 ms`
- `S2` (Pack + Enc/Hash): `98.30 -> 83.40 ms` (`enc+hash`: `87.22 -> 72.54 ms` via `+128B` padded slab stride)
- `S3A` (Proj / GFNI): `126.11 -> 74.60 ms` (`1.69x`)
- `S4` (O2 + WSC): `79.05 -> 55.39 ms` (`1.43x`)
- `S5` (F0 + FRI + Replay): `102.83 -> 38.99 ms` (`2.64x`; `F0`: `32.98 -> 7.91 ms` = `4.17x`, `replay`: `61.69 -> 22.93 ms` = `2.69x`)

**Workload Equivalence (`wl=0`, `wl=2` VarLen-Chains, `wl=3` Binary-Merkle-Paths):**
All 9 `(scale, wl)` pairs verified byte-for-byte identical to untouched `mithril_rs32`:
- `16K`: `wl=0` `88efd036...33306f` | `wl=2` `add8dbde...de6c8c` | `wl=3` `3deceb33...0d63d3`
- `64K`: `wl=0` `0d8ced8e...be07f9` | `wl=2` `f84af733...476fae` | `wl=3` `5af869d5...807aa4`
- `262K`: `wl=0` `df1e812b...a97428` | `wl=2` `50ed1829...772911` | `wl=3` `f99d3298...ade9a8`

### 2b. Wide-Leaf (`mithril_cpu_final.c` vs `mithril_cpu_final_opt.c`, `RS_MODE=4`)

| Scale | Base (`wl=0` / `wl=2`) | Opt (`wl=0` / `wl=2`) | Speedup | Opt Perms/s | 1-Core Verify | Peak RSS (Base / Opt) |
|---|---|---|---|---|---|---|
| **16K Global** | `15.33 ms` | **`12.46 ms`** | **+23.0%** | `1,314.8K/s` | `~2.5 ms` | `267.1` / `242.6 MB` |
| **16K Local `2x8`** | `10.88 ms/chk` | **`9.14 ms/chk`** | **+19.0%** | `1,793.3K/s` | `~2.5 ms` | `242.6 MB` |
| **64K Global** | `70.71` / `67.75 ms` | **`46.87`** / **`47.13 ms`** | **+50.9%** / **+43.8%** | `1,390.6K/s` | `~4.1 ms` | `951.7` / `855.6 MB` |
| **131K Global** | `150.65` / `153.24 ms` | **`96.16`** / **`97.35 ms`** | **+56.7%** / **+57.4%** | `1,346.4K/s` | `6.34 ms` | `1,866.2` / `1,666.2 MB` |
| **262K Global** | `310.07` / `310.51 ms` | **`194.51`** / **`197.35 ms`** | **+59.4%** / **+57.3%** | `1,328.3K/s` | `10.61 ms` | `3,694.6` / `3,301.5 MB` |

### 2c. Reproducible Compile & Verification Commands (RS32)

```bash
build_dir=$(mktemp -d)
for L in 14 16 18; do
  gcc -O3 -march=native -Wno-unused-function -I. -Ibinius_gpu -Iengine -Iexperiments \
    -DP1_CAT1_256 -DP1_FRI_156Q -DP1_POW_BITS=0 -DP1_NARROW_RS32 -DP1_LOG_HASHES=$L \
    experiments/mithril_rs32.c -o "$build_dir"/mithril_rs32_${L}_base -lpthread -lm
  gcc -O3 -march=native -Wno-unused-function -I. -Ibinius_gpu -Iengine -Iexperiments \
    -DP1_CAT1_256 -DP1_FRI_156Q -DP1_POW_BITS=0 -DP1_NARROW_RS32 -DP1_LOG_HASHES=$L \
    experiments/mithril_rs32_opt.c -o "$build_dir"/mithril_rs32_${L}_opt -lpthread -lm
done

for L in 14 16 18; do
  IT=$([ $L -eq 14 ] && echo 25 || ([ $L -eq 16 ] && echo 20 || echo 10))
  for W in 0 2 3; do
    taskset -c 0-15 "$build_dir"/mithril_rs32_${L}_base --nt=16 --wl=$W --iters=$IT --dump-proof="$build_dir"/rs32_${L}_wl${W}_base.bin
    taskset -c 0-15 "$build_dir"/mithril_rs32_${L}_opt  --nt=16 --wl=$W --iters=$IT --dump-proof="$build_dir"/rs32_${L}_wl${W}_opt.bin
    cmp -s "$build_dir"/rs32_${L}_wl${W}_base.bin "$build_dir"/rs32_${L}_wl${W}_opt.bin
    taskset -c 0 "$build_dir"/mithril_rs32_${L}_base --wl=$W --verify-proof="$build_dir"/rs32_${L}_wl${W}_opt.bin
  done
done
```

---

## 3. Lean 4 Formalization (`MithrilOptIdentities.lean`)

Verified with `lean PohWotsPQ/MithrilOptIdentities.lean` under `leanprover/lean4:v4.19.0` (0 errors, 0 `sorry`s, 0 custom axioms):

1. **`gf128_mul_tau_fast_eq`:** Machine-proved via `bv_decide` over all $2^{128}$ `BitVec 128` elements that the zero-`vpclmulqdq` shift-XOR formula `(a_lo <<< 121) ^^^ a_hi7 ^^^ (a_hi <<< 2) ^^^ (a_hi <<< 1) ^^^ a_hi` equals reference multiplication by $\tau = x^{121}$ modulo $x^{128} + x^7 + x^2 + x + 1$.
2. **`sc_recover_s1`, `sc_roundPoly_zero`, `sc_roundPoly_one`, `sc_fast_claim_update_eq`:** Proved over any `Char2CommRing` that $s_1 = C + s_0$ and $s_0 + z(C + s_2) + z^2 s_2 = g(z)$ (0 axioms).
3. **`gf256_mul_pre_eq`:** Proved equivalence of precomputed `b_lo + b_hi` scalar multiplication in `GF(2^256)` (0 axioms).
4. **`o2_regen_fold_eq`, `o2_regen_round1_s0_eq`, `o2_regen_round1_s2_eq`:** Proved zero-materialize O2 regeneration + fused Round-1 fold equivalence.
5. **`fri_fold_4lane_eq` & `selective_replay_store_skip`:** Proved 4-lane AVX-512 FRI fold equivalence and selective replay store-skipping equivalence.

---

## 4. Single-Root Consensus 131K Cryptographic Search Findings

Exact integer DP over actual Grøstl-P512 permutation counts (64B state) for 2,000 consensus validators (131,072 budget => `<= 65 perms/sig`):

- **4-ary `d=4` (16B nodes, 1 perm/node):** `64 perms/sig` (`128k` + `2k` root = `130k <= 131,072`), **but UNSAFE** because `4 x 16B = 64B` leaves **0 bytes** for domain separation/salt inside P512. Making 4-ary safe (2 perms/node) jumps to `93 perms/sig` (`186,000`).
- **3-ary `d=5..6` (16B nodes + 16B domain separation/salt, 1 perm/node, SAFE):** `71-75 perms/sig` (`142,000-150,000` at 128b; `80-85 perms/sig` at 144b). Cleanest safe 1-perm internal compression, misses 131K by ~8-14% for 2,000 validators (fits cleanly for `<= 1,800` validators or in 262K).
- **2-ary `d=8` (24B nodes + 16B DS, SAFE):** `105 perms/sig` (`210,000` -> fits 262K).
- **Grøstl-P1024 (128B state, 14 rounds):** ~2.8x STARK proving cost per permutation -> net ~1.9x loss in total STARK work.
- **Decision:** Keep consensus strictly nonrecursive and CPU-only. Do not weaken domain separation or node width to squeeze 2,000 validators into 131K; either target the **262K domain** (comfortably fits safe 3-ary 16B+16B-DS at 144b-160b and safe 2-ary 24B+16B-DS) or evaluate a small multi-root / cached-frontier design (4-root / 16-root) if 131K is a hard ceiling.

---

## 5. Solana 5-Slot (~1.0 s) Pipelining & Protocol-Change Impact

Calibrated from clean Pass 3 RS32 (`wl=2`, 9950X 16T, `87 perms/WOTS sig`) across 5 consecutive 200 ms slots:

- **Protocol changes (`tx_id = H(msg)`, `address = H(pk)` with 32-64B hash-based `pk` in tx, `1 sig/tx`):**
  - `tx_id = H(msg)` turns per-tx PQ signatures into strippable witness data (enabling ~8x-40x Turbine/blockstore bandwidth reduction: e.g. `2.84-5.05 MB` over 5 slots vs `23-35 MB` ML-DSA-44 or `75-112 MB` SLH-DSA-128s).
  - `1 sig/tx` cuts signature count by ~20% vs current ~1.25 sigs/tx, directly raising TPS/prover by ~20-25% and keeping the STARK circuit uniform.
  - `address = H(pk)` avoids 1 KB account-header bloat and stateful registry reads, with **0 extra STARK proving cost** (validators check `H(pk) == address` natively outside the STARK).
- **Pipelined `64K` micro-batching (~753 sigs, `60.1 ms` prove):**
  - At **5K TPS** (`1x 9950X`): flat `61-80 ms` end-of-slot tail, `3.31 MB` 5-slot wire, `6.3 ms/slot` 1-core verify.
  - At **10K TPS** (`1x 9950X`): **Whole-slot `262K` goes unstable** (`272 -> 560 ms` queue buildup), whereas **Pipelined `64K` stays 100% real-time stable on ONE 9950X** with flat `64-77 ms` tail latency (`5.05 MB` wire, `9.4 ms/slot` 1-core verify).
  - At **15K TPS** (`2x 9950X`): **Pipelined `64K`** stays flat at `53-60 ms` tail (`7.30 MB` wire); **Pipelined `16K`** hits `13.6 ms` flat tail but `21.5 MB` wire (erasing wire savings).

---

## 6. Recommended Next Directions

1. **CUDA GPU Prover Port (Priority 1 — Transaction Aggregation 100K sig/s Target):**
   - Port the exact 4 verified algebraic/memory wins (`tau = x^121` shift-XOR in PTX/CUDA, 2-accumulator recoverable sumcheck `s1 = claim ^ s0`, zero-materialize O2 + fused Round-1 fold, and parallel Stage 5 F0/FRI) into `cuda/mithril_gpu_prover.cu` and `cuda/pro1_contraction_kernels.cu`.
   - Require bit-exact proof equivalence against `cuda/rs32_verifier_scalar.cuh` and untouched CPU `mithril_rs32`.
   - Target: **~30 ms end-to-end 262K proving latency** on a single high-end GPU (~100K sig/s at 87 perms/sig, with ~30 ms whole-slot tail latency and minimal 390 KB proof size).

2. **Lean 4 Integration & End-to-End Link (Priority 2):**
   - Add `MithrilOptIdentities` to `lean/PohWotsPQ.lean` and run `lake build` + `AxiomAudit.lean`.
   - Connect `Char2CommRing` to the concrete `GF(2^256)` tower type in `StarkVerifierSpec.lean` so the sumcheck and FRI theorems compose directly with the verifier spec.

3. **Consensus Architecture Lock-In (Priority 3):**
   - Benchmark safe 3-ary (`3^6, w=4`, `71 perms/sig`) and safe 2-ary (`2^8, w=4, 24B`, `105 perms/sig`) on CPU in the 262K domain (`195 ms` wide-leaf / `271 ms` RS32 on 1x 9950X).
   - Decide whether 262K CPU-only single-root meets the consensus slot budget (e.g. 200-400 ms Alpenglow) or whether a small 4-root / 16-root cached frontier is worth pursuing to hit 131K (`96 ms` wide-leaf).

4. **Solana Pipelined Micro-Batch Prototype (Priority 4):**
   - Integrate pipelined `64K` RS32 proof generation into a leader-side micro-batch harness on real mainnet slot traces to measure real end-to-end shred emission latency, QUIC ingress vs Turbine egress savings, and validator replay overlap.
