# Mithril — Current State, Verified Knowledge & Future Directions

> This roadmap describes work across several checkpoints. See the [snapshot inventory and reproduced checks](README.md) for the files and validation available here.

**Date:** December 2026  
**Objective:** High-throughput, hash-based post-quantum transaction authentication for Solana (targeting 100K–1M TPS via optional user-space STARK aggregation), keeping the core proving engine application-independent, strictly hash-based (no lattice cryptography), and without mandatory consensus proving.

> **Evidence Classification Discipline:** Every technical claim below is tagged with its exact verification status: `Mathematically derived`, `Formally verified`, `CPU measured`, `CPU-reference tested`, `Offline compiled`, `Simulated`, `Actual GPU measured`, or `Analytical projection`.

---

## 1. What We Know Already (Verified Technical Foundation)

### A. Core STARK Architecture: Two-Channel Grøstl-P512 + Narrow-Leaf RS32
- **Primary commitment geometry (`CPU measured` on 9950X & `CPU-reference tested`):** Narrow-leaf `GF(2^{32})` (`RS32`, `768 B` leaves across `8` interleaved lanes, standard BLAKE3 leaves + `B3_PARENT` outer Merkle tree).
  - Eliminates the multi-chunk (>1,024 B) BLAKE3 leaf bottleneck of the legacy wide-leaf layout (`1,536–24,576 B` leaves) and scales cleanly across `RS16` (8K), `RS17` (16K), `RS19` (64K), and `RS21` (262K) into `GF(2^{32}) \setminus GF(2^{16})`.
- **Two-channel quadratic Grøstl S-box gate (`Mathematically derived`, `Formally verified`, `CPU-reference tested`):**
  - `U = x`, `V = y^2 + \theta \sqrt{y}`, `W = y + \theta \sqrt{x}`, `UV + W = 0` over `GF(2^{128})` / `GF(2^{256})` (`E = F[Z]/(Z^2 + Z + t^{121})`).
  - Both S-box inverse equations (`X^2 Y + X = 0` and `X Y^2 + Y = 0`) are **exhaustively proved necessary and sufficient** (`0 \mapsto 0` included) across all `65,536` `(x, y)` pairs in Lean 4.19 (`sbox_constraint_iff_inv`, `0 sorry`).
- **BaseFold multilinear FRI fold (`Mathematically derived`, `Formally verified`, `CPU-reference tested`):**
  - Forward novel-basis butterfly: `f_0 = u + \text{tw} \cdot v`, `f_1 = f_0 + v`.
  - Exact inverse + multilinear fold: `d = f_0 + f_1 = v`, `e = f_0 + \text{tw} \cdot d = u`, `fold = e + z(e + d) = (1+z)u + zv`.
  - Verified directly against `NTT(fold_poly(P, z))` on `256/256` quotient points, verified on high-coset `RS17`/`RS19`/`RS21` points, and formally proved in Lean 4.19 (`friFoldPair_butterfly_inv`).
- **Bit-Exact End-to-End CUDA Host-Emulated RS32 Prover & Independent Scalar Verifier (`CPU-reference tested`):**
  - `cuda/rs32_prover_host.cuh` executes all 5 stages using the CUDA codebase's dual `__host__ __device__` arithmetic and matches the 9950X AVX-512 8K reference fixture (`experiments/proofs/mithril_rs16_8k_diff.bin`) **bit-for-bit across every intermediate transcript message and all `247,804 / 247,804` wire bytes** in both `DENSE_XY` and `REGEN_XY` witness modes.
  - `cuda/rs32_verifier_scalar.cuh` (zero AVX-512, independent bitwise `bf128_mul_ref`) accepts all `5/5` real 9950X fixtures (`8K`/`16K`/`64K`/`262K`, `Radix448` & `7-Round`) and rejects `40/40` downgrade, geometry/mode mismatch, tamper, and truncation cases.

### B. Pro 1 Mathematical GPU Contractions (All 4 Verified Bit-Exact in RS32)
Implemented in `cuda/rs32_pro1_contractions.cuh` and tested in [`tests/test_pro1_contractions.cpp`](tests/test_pro1_contractions.cpp) (`CPU-reference tested`, `CPU measured` on scalar Xeon, `Formally verified`):
1. **Direct-`W` Correction (Immediate CPU + GPU Win):**
   - Replaces the R6 `P6 = \sum w_i U_6 V_6` endpoint-product contraction with `8,064` `E`-scalings folding the 64 singleton `W` vertices along `z_0..z_5`.
   - Removes **50.2%** of R6–R12 variable and public-weight `E` multiplications (`255J \to 127J`: `-81,920` of each at 8K; `-2,621,440` of each at 262K).
   - Measured scalar R6–R12 speedup: `383.5 ms` → `239.1–241.9 ms` (`-37.6%`), bit-exact `247,804 B` wire proof.
2. **Cube-Table Dual-Channel Contraction ($\kappa = \text{0xbc}$) & Ternary-Face Panels (`d=3` / `d=4`):**
   - $\kappa = \text{0xbc}$ ($\kappa^2 = \text{0xbd}$, $\kappa^2 + \kappa + 1 = 0$): `d_0 = x+y`, `d_1 = x+\kappa y`, `d_2 = d_1+y`, `a = d_1^3 + d_0^3`, `b = d_2^3 + d_0^3` yields `T = xy^2 = \kappa a + \kappa^2 b` and `S = x^2 y = \kappa^2 a + \kappa b` with one 256-byte cube LUT.
   - The **exact same linear map** `L(a,b)` encodes singleton `W` via `a = \kappa^2 d_2, b = \kappa d_1` (no cubing).
   - Verified exhaustively on all `65,536` `(x, y)` pairs in both C++ and Lean 4.19; `d=3` (216 faces) and `d=4` (324 faces) panels reproduce `247,804/247,804` wire bytes bit-for-bit.
   - Producer control (`CPU measured`, 13.1M evals): 16 KiB dual-output nibble LUT (`1.96 ms`) is `14.7x` faster than native `GF(2^8)` (`28.76 ms`) or 256 B cube LUT (`30.95 ms`) on CPU, confirming producer and contraction should remain decoupled.
3. **Fused Stage 4 O1/O2 Schedule:**
   - Accumulates `D_0[128]` and `D_2[128]` (`8 KiB`) over adjacent even/odd physical addresses during O1, reconstructs WSC round-0 `(s_0, s_1, s_2)` via `\Psi(D) = \sum \beta_l \Phi(D[l])`, and materializes **only half-length folded `T'`/`E'`** via immediate in-register endpoint folding (preserving exact composition order: $\Phi$ before multiplying by `z_0`).
   - Eliminates `37.7 MB` (8K) / `1.125 GiB` (262K) of algorithmic full-table traffic (`Mathematically derived`) while reproducing `247,804/247,804` wire bytes bit-for-bit (`Radix448` & `7-Round`).
4. **Native `GF(2^{256})` Recursive Karatsuba Binary Gram Contraction (`R6–R12`, 127 Bins):**
   - 4-level Karatsuba (`256 \to 128 \to 64 \to 32 \to 16`) splits each `E` product into `81` pairs of 16-bit forms; summing `16 \times 16` binary Gram matrices across all `J` streams before anti-diagonal XOR reduction and linear reconstruction reproduces all 127 bins and `247,804/247,804` wire bytes bit-for-bit.

### C. Hopper (`sm_90`) vs Blackwell (`sm_100`/`sm_120`) Offline CUDA Findings (`Offline compiled`)
Using userspace `nvcc 13.5.37` + `cuobjdump --dump-sass` with strict `set -euo pipefail` (logs in `cuda/logs/`):
- **Zero-spill kernel suite:** All 11 kernels in `cuda/mithril_gpu_prover.cu` and all 5 kernels in `cuda/pro1_contraction_kernels.cu` compile with **`0` errors and `0` register spills** across `sm_90`, `sm_100`, and `sm_120`. Pre-fix spilling controls (`k_gf256_mul_inlined_ctrl`, `k_fri8_fold_unrolled_ctrl`) are preserved in `cuda/bench_bf_kernels.cu` for empirical H100 comparison.
- **Confirmed Blackwell binary-MMA lowering:** `mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc` compiles to **native `BMMA`** on Hopper `sm_90` (`1 BMMA`, `272` SASS ins, `32` regs in `k_pro1_cube_panel_d4_bmma`), but is **lowered to `8 IMMA` instructions** on both Blackwell `sm_100` and `sm_120` (`0 BMMA`, `472` SASS ins, `48` regs).
- **Blackwell packed `UINT8` alternative:** `k_pro1_gram16_u8mma` (`mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32`, `a_0 + 128 a_1`, 3-chunk carry-safe reset) compiles to **`3 IMMA`**, `208–216` SASS ins, `30–40` regs, `0` spills — with the 96-term safe / 128-term overflow boundary verified in both C++ and Lean 4.19.

### D. Security Audit Hardening, Wallet Safety & Formal Verification
- **All 5 external audit findings implemented & verified offline** (see [`AUDIT_AND_CHECKPOINT_MANIFEST.md`](AUDIT_AND_CHECKPOINT_MANIFEST.md)):
  - **P1-1:** Verifier-controlled canonical protocol profile ([`mithril_protocol_profile.h`](mithril_protocol_profile.h)) + 116-byte explicit little-endian wire encode/decode (`16/16` unit checks + `40/40` proof rejections PASS).
  - **P1-2:** Removed unsafe 60s/`+150` wall-clock wallet unlock; enforced pre-sign non-rollbackable durable lease ceiling + crash-consistent watermark burn + automatic fresh-session rotation (`8/8` stubbed C state-machine tests PASS; `poh_protocol.c` & `test_poh_wots.c` offline compiled for `znver4`).
  - **P2-3:** Multi-chunk (>1,024 B) AVX-512 & scalar BLAKE3 leaf hashing cross-checked `96/96` against the **official Rust `blake3` crate** (`0..8192 B` boundaries + `768 / 1,536 / 6,144 / 24,576 B` leaves).
  - **P2-4 & P2-5:** Tri-state `RootEq` (`SKIPPED`/`PASS`/`FAIL`) and verified dual-worker `--local2x8` serialization/verification checks.
- **Lean 4.19 Formal Verification (`Formally verified`):** **`36 / 36` theorems** across `GrostlSbox`, `PohAntiReuse`, `StarkVerifierSpec`, `ConstantSumEncoder`, `TwoChannelGrostl`, and `Pro1Contractions` compile with **`0 sorry` and `0` custom axioms** (`lake build && lake env lean PohWotsPQ/AxiomAudit.lean`).
- **Signature Research (`Mathematically derived` + `Formally verified`):**
  - Current stable STARK proving benchmark: `117` Grøstl-P512 perms/sig (`W4` WOTS+C).
  - Direct constant-sum encoding (`ePrint 2023/850` / `SPHINCS-alpha`) eliminates signing-time grinding (`105–117` perms/sig, formally verified rank/unrank bijection + antichain property in `ConstantSumEncoder.lean`).
  - Pruned-tree endpoint authentication breaks the ~105-perm floor down to `87` perms/sig (fixed pruned `W4`, 243 chains) or lower (variable-frontier pruned), trading larger keygen per OTS leaf for fewer STARK-verified permutations.

---

## 2. What Is NOT Yet Measured (Strict Boundaries)

1. **No physical NVIDIA GPU timings yet (`Actual GPU measured` = 0):** Zero GPU devices exist in the current VM (`/dev/nvidia*` and `/dev/dri` absent). All CUDA results so far are `Offline compiled` (SASS/ptxas) and `CPU-reference tested` (host emulation).
2. **No live 9950X post-audit hardware reruns yet:** Historical wide-leaf `mithril_cpu_final.c` and `--local2x8` numbers from `mithril-final-cpu-repo.zip` remain **pre-audit measurements pending 9950X reruns**. Full `test_poh_wots.c` (real OpenSSL 3.5+ SLH-DSA-SHA2-128s + AVX-512 WOTS+C) also awaits live 9950X execution.
3. **Diagnostic vs Post-Quantum Parameter Security:** The current `256-bit` extension field / `32 B` digest / `156` query profile is a **diagnostic benchmark profile**; its Grøstl-P512 Fiat–Shamir sponge is **not** claimed QROM-secure. Production PQ parameters (`512-bit` field / `48–64 B` digest / `272+` queries) are already parameterized in `cuda/mithril_config.h`.

---

## 3. Potential Future Directions (Prioritized Roadmap)

### Priority 1 — First Physical H100 (`sm_90`) & Blackwell (`sm_100`/`sm_120`) Session
1. **End-to-End GPU Prover Bring-Up & Bit-Exact Differential Check:** Run `mithril_gpu_prover` on H100 against `experiments/proofs/mithril_rs16_8k_diff.bin` and verify `247,804/247,804` wire bytes on GPU.
2. **Empirical A/B Ablations (Inclusive Stage Latency & Useful Perms/s):**
   - *Stage 3A:* Native GPU Choice III vs Direct-W vs `d=3` (with/without W) vs `d=4` (with W), crossed with `DENSE_XY` vs `REGEN_XY` and shared-memory cube LUT vs register-shuffle LUT vs dual-nibble LUT (accounting for `~106 MB` partial shard spills at 262K).
   - *Stage 3A R6–R12:* Scalar/LOP3 Direct-W vs Hopper `k_pro1_gram16_bmma` vs Blackwell `k_pro1_gram16_u8mma` (with R5 epilogue layout fusion to avoid the `640 MiB` transpose, and SIMT fallback for late rounds).
   - *Stage 4:* Direct 2-product R0 vs O1 `D0`/`D2` moments + immediate in-register endpoint folding vs composed binary matrices (profiling actual DRAM bytes via Nsight Compute).
   - *Register-Pressure Controls:* Measure `k_gf256_mul` (`80 regs`) vs `k_gf256_mul_inlined_ctrl` (`255 regs`) and `k_fri8_fold_layer` (`86 regs`) vs `k_fri8_fold_unrolled_ctrl` (`138–176 regs`) directly on H100.
3. **Multi-Proof Batching & Concurrent Streams:** Amortize small-batch (8K) under-occupancy by running concurrent proofs across SMs and overlapping Stage 5 FRI / Merkle hashing with next-batch Stage 1/2.

### Priority 2 — 9950X Hardware Audit Closure & Direct-W CPU Port
1. Execute the exact 9950X commands in [`AUDIT_AND_CHECKPOINT_MANIFEST.md`](AUDIT_AND_CHECKPOINT_MANIFEST.md) to close P1-1..P2-5 on live AVX-512 hardware (including `test_poh_wots` with real OpenSSL 3.5+ SLH-DSA-SHA2-128s + multi-thread lease reservation stress tests).
2. Port **Direct-W** and **Fused Stage 4 O1/O2** into `experiments/mithril_rs32.c` (AVX-512) and measure live 9950X RS32 speedup at 8K–262K.

### Priority 3 — Post-Quantum Parameter Hardening & Cryptographic Security
1. **Provisional PQ Profile Benchmarking:** Benchmark the parameterized `512-bit` field / `48 B` digest / `272`-query / `20`-bit PoW profile in `cuda/mithril_config.h` on H100 to measure the exact PQ soundness vs throughput curve.
2. **Explicit Multi-Role Domain Separation:** Upgrade outer Merkle parent hashing (`B3_PARENT`) and FRI leaf hashing to bind explicit role, tree-ID, and depth tags (rather than relying solely on the absence of BLAKE3's `ROOT` flag).
3. **Full QROM / Proximity-Gap Soundness Analysis:** Formally bound the soundness error of the RS32 narrow-leaf BaseFold + two-channel Grøstl IOP + Fiat–Shamir sponge under quantum random oracle attacks (accounting for randomized message binding and multi-target signature security).

### Priority 4 — Signature Layer Evolution (Invisible to Ordinary Wallet Users)
1. **Direct Constant-Sum WOTS+C (Zero Grinding):** Replace signing-time grinding with the Lean-verified rank/unrank constant-sum encoder (`ConstantSumEncoder.lean`), moving public message-to-digit encoding outside the STARK (Aerie principle) while preserving randomized message hashing.
2. **Pruned-Tree Endpoint Authentication (`87` perms/sig):** Prototype fixed pruned `W4` (243 chains, `1,552 B` raw sig+path, `87` Grøstl-P512 perms/sig — a **25.6% reduction** in STARK-proven permutations per signature vs 117 perms!) and evaluate wallet keygen latency vs aggregation throughput.

### Priority 5 — Formal Verification & Solana User-Space Integration
1. **Lean 4.19 Extensions:** Formalize the full ternary-face projected-residual recurrence in `Char2Ring`, binary Gram anti-diagonal polynomial equivalence, and RS32 verifier soundness invariants.
2. **Optional User-Space Solana Aggregation Prototype:** Wrap the application-independent Mithril RS32 prover/verifier in an optional off-chain transaction aggregator + on-chain Solana BPF/sBPF verifier program (`~250–390 KB` proofs, zero consensus changes), targeting 100K–1M aggregated PQ signatures/s across a small GPU cluster.
