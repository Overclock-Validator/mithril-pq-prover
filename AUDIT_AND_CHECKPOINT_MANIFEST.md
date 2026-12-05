# Mithril Audit Hardening, E2E Interoperability & Checkpoint Manifest

> This manifest describes an earlier checkpoint. The published snapshot includes a subset of its CUDA and Lean artifacts. See the [snapshot inventory and reproduced checks](README.md).

**Checkpoint Archive:** `mithril-audit-hardened-checkpoint.zip`  
**Preserved Baselines (Untouched):**
- `mithril-final-cpu-repo.zip` (pre-audit wide-leaf CPU baseline)
- `mithril-cpu-rs32-snapshot.zip` (RS32 narrow-leaf 9950X reference + serialized fixtures)
- `mithril-gpu-ready-snapshot.zip` (initial CUDA Milestone 1 + offline `sm_90`/`sm_100`/`sm_120` build)

> **Evidence Classification Discipline:** Every result below is explicitly tagged as one of: `Mathematically derived`, `Formally verified`, `CPU measured`, `CPU-reference tested`, `Offline compiled`, `Simulated`, `Actual GPU measured`, or `Analytical projection`.  
> **Benchmark Integrity Notice:** All historical wide-leaf (`mithril_cpu_final.c`) and `--local2x8` dual-CCD throughput/latency numbers from `mithril-final-cpu-repo.zip` remain classified as **pre-audit measurements pending corrected 9950X hardware reruns**. RS32 narrow-leaf (`mithril_rs32.c`, `768 B` leaves) commitments and fixtures at 8K/16K/64K/262K were unaffected by the >1,024 B BLAKE3 chunk bug and are bit-exact verified below.

---

## 1. End-to-End Host-Emulated RS32 Interoperability (`CPU-reference tested`)

Implemented `cuda/rs32_prover_host.cuh` (complete 5-stage RS32 prover + lossless wire serializer using the CUDA codebase's dual `__host__ __device__` arithmetic: `bf128_mul_karatsuba`, `bf256_mul`, `bf32_bfly`, `mithril_grostl_mmo_witness`, `mithril_b3_hash_768`, `mithril_b3_hash_parent`, `mithril_fs_*`, `mithril_fri_fold_pair`, `mithril_b3_hash_fri_group`) and `cuda/rs32_verifier_scalar.cuh` (independent pure-scalar verifier built on bitwise `bf128_mul_ref`, zero AVX-512, enforcing `mithril_protocol_profile_t` before decoding the proof body).

Verified in [`tests/test_cuda_e2e_interop.cpp`](tests/test_cuda_e2e_interop.cpp):
1. **Stage-by-Stage & Exact Wire Byte Interoperability vs 9950X Reference (`experiments/proofs/mithril_rs16_8k_diff.bin`, `247,804 B`):**
   - `commit_root` (`32/32 B`): **BIT-EXACT**
   - Stage 3A `zc_q0[0..18]`, `zc_qinf[0..18]`, `U_claim[0..9]`: **BIT-EXACT**
   - Stage 4 `t_claim[0..2]` (`Radix448`): **BIT-EXACT**
   - Stage 5 `fri_roots[0..1]`, `a_final[0..127]`: **BIT-EXACT**
   - Complete lossless wire proof: **`247,804 / 247,804` bytes BIT-EXACT**
2. **Witness Mode Equivalence (`DENSE_XY` vs `REGEN_XY`):**
   - `MITHRIL_WIT_REGEN_XY` and `MITHRIL_WIT_DENSE_XY` emit **bit-for-bit identical `247,804 B` wire proofs**.
3. **Both Ring-Switch Modes (`Radix448` and `7-Round`) Accepted by Independent Pure-Scalar Verifier:**
   - Both CUDA host-emulated 8K `Radix448` and `7-Round` proofs are **ACCEPTED (`err=0`)** by `rs32_verify_independent_scalar` (bitwise `bf128_mul_ref`).
   - Cross-mode check: `7-Round` proof is **REJECTED** under a `Radix448` verifier policy.
4. **All 5 Real 9950X Fixtures (`RS16`/`RS17`/`RS19`/`RS21`) + 40/40 Negative Rejections:**
   - `mithril_rs16_8k_indep_radix448.bin` (`247,804 B`), `mithril_rs17_16k_indep_radix448.bin` (`266,492 B`), `mithril_rs19_64k_indep_radix448.bin` (`332,412 B`), `mithril_rs21_262k_indep_radix448.bin` (`390,364 B`), and `mithril_rs21_262k_indep_7r.bin` (`388,572 B`) all **PASS (`err=0`)**, exercising genuinely wide `GF(2^{32}) \setminus GF(2^{16})` high-coset points.
   - `40/40` negative tests (PoW downgrade, query downgrade, workload mismatch, ring-switch mode mismatch, geometry mismatch, field-width mismatch, tail bit-flip, truncation) **REJECTED**.
5. **Direct Novel-Basis Polynomial Interpolation & BaseFold FRI Fold Check (`Mathematically derived` + `CPU-reference tested` + `Formally verified`):**
   - Forward novel-basis butterfly (`mithril_rs32.c:900-901`): `f0 = u + tw*v`, `f1 = f0 + v`.
   - Inverse in characteristic 2: `d = f0 + f1 = v`, `e = f0 + tw*d = u`.
   - BaseFold multilinear fold along `z`: `(1+z)*u + z*v = u + z*(u+v) = e + z*(e+d)`.
   - Verified `NTT(fold_poly(P, z)) == mithril_fri_fold_pair(NTT(P), z)` across all `256/256` quotient points on a degree-128 polynomial, verified high-coset `GF(2^{32}) \setminus GF(2^{16})` twiddles at `RS17`/`RS19`/`RS21`, and formally proved `friFoldPair_butterfly_inv` in Lean 4.19 (`0 sorry`, `0` custom axioms).

---

## 2. Status of All Five External Audit Findings

| ID | Finding | Status | Verified Now | Remaining Hardware Verification (9950X) |
|---|---|---|---|---|
| **P1-1** | Verifier let proof wire header select security profile | **Implemented · Offline compiled · CPU-reference tested** | Canonical [`mithril_protocol_profile.h`](mithril_protocol_profile.h) + explicit 116-byte little-endian wire encode/decode (`mithril_canonical_hdr_encode_le` / `decode_le`, endianness & struct-padding independent). `16/16` unit checks PASS in [`tests/test_audit_regressions.c`](tests/test_audit_regressions.c). `40/40` complete proof rejections PASS in `rs32_verify_independent_scalar`. `mithril_cpu_final.c` (`MITHRIL_WIRE_WIDE_V2`) and `mithril_rs32.c` (`MITHRIL_WIRE_RS32_V1`) **Offline compiled** for `znver4` AVX-512 across all 4 scales (8K/16K/64K/262K). | Run live AVX-512 prover+verifier downgrade suite on 9950X. |
| **P1-2** | Wallet recovery wall-clock `+150` bump & pre-first-sig rollback could reuse OTS leaf; Lean model omitted rollback | **Implemented · Offline compiled · CPU-reference tested (state machine) · Formally verified (Lean 4.19)** | Removed wall-clock `+150` unlock from [`poh_protocol.c`](poh_protocol.c). Added pre-sign durable reservation ceiling (`poh_wallet_reserve_durable_ceiling`), crash-consistent watermark burn before `poh_wots_sign`, and automatic fresh-session rotation (`poh_wallet_recover_auto`). `8/8` stubbed C state-machine tests PASS in [`tests/test_wallet_state_machine.c`](tests/test_wallet_state_machine.c). `poh_protocol.c` and `test_poh_wots.c` **Offline compiled** for `znver4`. Lean 4.19 `PohAntiReuse.lean` proves `no_leaf_reuse` under arbitrary stale-backup rollback + non-rollbackable `durableLease` with **zero unproven external bound assumptions** (`29/29` theorems PASS, `0 sorry`, `0` custom axioms). | Run full end-to-end `test_poh_wots` with real OpenSSL 3.5+ SLH-DSA-SHA2-128s + AVX-512 WOTS+C, owner enrollment, old-authority revocation, and concurrent reservation stress test on 9950X. |
| **P2-3** | Wide-leaf Merkle leaf hashes diverged from standard BLAKE3 at 16K/64K/262K (>1,024 B) | **Implemented · Offline compiled · CPU-reference tested (official Rust `blake3`)** | Switched scalar `p1_hash_leaf0_scalar` to `b3_hash_std`; added counter-aware `b3_compress_16x_ctr_out32` & `b3_wide_leaf_feed_4blk_16x` in [`blake3_avx512.h`](blake3_avx512.h) (monolithic + Bailey). Cross-checked against **official Rust `blake3` crate**: `16/16` chunk-boundary lengths (`0..8192 B`) + `80/80` deterministic/random leaves (`768 / 1,536 / 6,144 / 24,576 B`) PASS. | Run live AVX-512 `b3_wide_leaf_feed_4blk_16x` vs scalar `b3_hash_std` differential check on 9950X across all 4 scales; regenerate wide-leaf V2 fixtures. |
| **P2-4** | `RootEq: PASS` printed when Bailey-vs-monolithic check was skipped | **Implemented · Offline compiled** | Replaced boolean `root_ok = 1` with tri-state `root_status` (`SKIPPED` / `PASS` / `FAIL`) in `mithril_cpu_final.c`. | Confirm live `RootEq: PASS` / `SKIPPED` output on 9950X. |
| **P2-5** | `--local2x8` counted unverified proofs and unchecked serialization toward throughput | **Implemented · Offline compiled** | Checked `wire_len > 0` on every timed iteration for both workers; verified both workers' warm-up and measured proofs outside the timed region against `mithril_protocol_profile_t`. | Re-measure `--local2x8` throughput on 9950X with both workers verified. |

---

## 3. GPU Simulation & Offline Validation Investigation Report

1. **Current VM Hardware Probe (`CPU measured`):**
   - Verified directly in this VM: `/dev/nvidia*` absent, `/dev/dri` absent, `lspci` shows no GPU device, no `vulkaninfo`/`clinfo` runtime. Zero physical GPU acceleration is available in this environment.
2. **CPU-Based CUDA / PTX Functional Simulators:**
   - **Ocelot / Barra / GPUOcelot:** Unmaintained legacy projects targeting PTX 2.x–3.x (Fermi/Kepler); cannot execute PTX 8.x (`sm_90`/`sm_100`/`sm_120`), warp-level `shfl.sync`, or Hopper `mma.sync.aligned.m16n8k256...b1.and.popc`.
   - **LLVM/CPU CUDA emulation (e.g. ZLUDA / SCALE / HIP-CPU):** Either require an AMD/Intel GPU device or do not faithfully emulate Hopper `sm_90` `b1` MMA PTX intrinsics or warp-level lockstep semantics.
   - **Engineering conclusion:** Host-executing the dual `__host__ __device__` CUDA codebase (`rs32_prover_host.cuh`) validates **all cryptographic math, transcript order, Merkle trees, and wire serialization bit-for-bit**, but is explicitly classified as **`CPU-reference tested`**, NOT GPU thread-model simulation (it does not exercise warp divergence, shared-memory bank conflicts, `__syncthreads()` races, or HBM coalescing).
3. **GPGPU-Sim vs Accel-Sim (Execution-Driven vs Trace-Driven):**
   - **GPGPU-Sim (execution-driven PTXPlus/PTX simulator):** Supports up to Volta/Turing/Ampere-era PTX with partial Ada patches; lacks native Hopper `sm_90` `mma.sync.aligned.m16n8k256...b1.and.popc`, TMA, and Blackwell `sm_100`/`sm_120` SASS/PTX support.
   - **Accel-Sim (trace-driven SASS timing simulator):** Models Hopper/Ampere timing accurately **only when fed SASS traces captured on a real physical NVIDIA GPU via NVBit (`tracer_nvbit`)**. Because we do not yet have physical H100 access, Accel-Sim cannot generate Hopper traces offline.
4. **9950X iGPU & Vulkan/OpenCL Feasibility:**
   - The Ryzen 9 9950X integrated Radeon RDNA2 iGPU has only 2 CUs (~128 shaders) sharing DDR5 host bandwidth — useful at most for trivial smoke tests, never for representative prover throughput. We deliberately avoid maintaining an AMD/Vulkan/OpenCL port and keep all GPU engineering focused on NVIDIA Hopper `sm_90` / Blackwell `sm_100`/`sm_120`.
5. **What We Validated Offline Instead (`Offline compiled`):**
   - Userspace CUDA 13.5.37 (`nvcc`, `ptxas`, `cuobjdump`, `nvdisasm`) with strict `set -euo pipefail` in `cuda/build_offline_sm.sh` (never piping `nvcc` into `grep` to mask exit codes).
   - Full `ptxas -v` and `cuobjdump --dump-sass` logs saved in `cuda/logs/` for `sm_90`, `sm_100`, and `sm_120`.

---

## 4. CUDA Register-Pressure Controls & Multi-Arch SASS Audit (`Offline compiled`)

Built via `bash cuda/build_offline_sm.sh` (`nvcc 13.5.37`, strict exit checks, full logs in `cuda/logs/`):

| Arch | Kernel | Variant | Regs | Spill St (B) | Spill Ld (B) | SMEM (B) | Static SASS Ins | Est. Theor. Occ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `sm_90` | `k_gf256_mul` | **Zero-spill (`M_HD_NOINLINE`)** | **80** | **0** | **0** | 0 | **976** | **37.5%** |
| `sm_90` | `k_gf256_mul_inlined_ctrl` | Pre-fix control (inlined) | 255 | 52 | 100 | 0 | 16,240 | 12.5% |
| `sm_90` | `k_fri8_fold_layer` | **Zero-spill (streaming)** | **86** | **0** | **0** | 0 | **1,152** | **31.2%** |
| `sm_90` | `k_fri8_fold_unrolled_ctrl` | Pre-fix control (8-live unrolled) | 138 | 0 | 0 | 0 | 1,544 | 18.8% |
| `sm_100` | `k_gf256_mul` / `_ctrl` | New vs Control | **80** / 255 | **0** / 0 | **0** / 0 | 0 | **928** / 15,080 | **37.5%** / 12.5% |
| `sm_100` | `k_fri8_fold_layer` / `_ctrl` | New vs Control | **86** / 176 | **0** / 0 | **0** / 0 | 0 | **1,112** / 1,536 | **31.2%** / 12.5% |
| `sm_120` | `k_gf256_mul` / `_ctrl` | New vs Control | **80** / 255 | **0** / 0 | **0** / 0 | 0 | **920** / 15,080 | **37.5%** / 12.5% |
| `sm_120` | `k_fri8_fold_layer` / `_ctrl` | New vs Control | **88** / 176 | **0** / 0 | **0** / 0 | 0 | **1,104** / 1,536 | **31.2%** / 12.5% |

- **All 11 kernels in `mithril_gpu_prover.cu`** compile with **0 errors and 0 register spills** across `sm_90`, `sm_100`, and `sm_120`.
- **Native SASS confirmation (`sm_90`):** `k_o2_sm90_bmma` emits **16 native `BMMA.168256` instructions** (`31 regs`, `320 SASS ins`, `100.0%` est. occ); `mithril_gpu_prover` and `bench_bf_kernels` emit `9,509` and `23,277` native `LOP3.LUT` instructions respectively.
- **Both control kernels are preserved in `bench_bf_kernels.cu`** so real H100 benchmarking will empirically measure runtime vs occupancy tradeoffs rather than assuming zero-spill is always faster.

---

## 5. Security-Profile, Fiat–Shamir & BLAKE3 Discipline

1. **Canonical Profile Encoding (`mithril_protocol_profile.h`):**
   - `mithril_canonical_hdr_encode_le` / `mithril_canonical_hdr_decode_le` serialize the 21 `uint32_t` fields + `public_stmt_hash[32]` into a fixed **116-byte explicit little-endian byte stream**, completely independent of C struct padding or host endianness.
   - Expected policy (`mithril_protocol_profile_t`) is always caller/verifier-supplied and validated **before** decoding the proof body.
   - **Witness-Relation Binding Note:** Absorbing `public_stmt_hash` into Fiat–Shamir alone binds challenges to the public statement, but full soundness requires binding public statement inputs into the arithmetic witness relation (e.g., Stage 3A boundary/workload mask & public input/output commitments). In Mithril RS32, `wl_mode` and the Stage 3A cross-permutation link masks are bound both in the arithmetic constraints and in the Fiat–Shamir header.
2. **Fiat–Shamir Sponge Security Terminology:**
   - The Grøstl-P512 sponge (`16 B` rate, `48 B` capacity, domain tags `0x51`/`0x52`/`0x53`) is a **heuristic Fiat–Shamir transcript sponge** under the current `256-bit` diagnostic parameter set. We explicitly do **not** claim it is QROM-secure; post-quantum QROM security requires formal analysis of the full interactive oracle proof + sponge capacity/field-width scaling (parameterized in `mithril_config.h` for provisional PQ profiles).
3. **BLAKE3 Internal Tree vs Mithril Outer Merkle Parent:**
   - Standard BLAKE3 leaf hashing (`b3_hash_std` / `b3_wide_leaf_feed_4blk_16x`) uses BLAKE3's internal `1,024 B` chunk binary tree with `CHUNK_START`, `CHUNK_END`, `PARENT`, and `ROOT` flags.
   - Mithril's outer Merkle tree (`mithril_b3_hash_parent`) hashes two `32 B` child digests with a single BLAKE3 compression carrying `B3_PARENT` (without `B3_ROOT`). While `tests/test_security_profile_and_blake3.py` confirms this is distinct from standard `BLAKE3(64B)`, the absence of `ROOT` alone is **not** comprehensive domain separation across all hash roles (e.g., between Stage 2 commitment trees and Stage 5 FRI trees or different tree depths); production domain separation should additionally bind explicit role/tree-ID/depth tags or keyed BLAKE3 contexts.

---

## 6. Wallet Recovery Refinement & Persistence Boundary Audit (`P1-2`)

| Boundary / Requirement | Current Design & Guarantee | Verification Level |
|---|---|---|
| **Durable Lease Persistence** | `durable_reserved_ceiling_slot` must live in non-rollbackable storage (hardware enclave monotonic counter or consensus-committed on-chain lease) persisted **before** any signature up to that ceiling is released. | `Formally verified` (`PohAntiReuse.lean`) · `CPU-reference tested` (stubbed C state machine) |
| **Rollback / Snapshot Cloning** | Restoring a stale backup triggers `poh_wallet_mark_restored`, locking the wallet until recovery completes. In-memory watermarks alone are **never** assumed rollback-safe. | `Formally verified` (`restoreFromStaleBackup`) · `CPU-reference tested` |
| **Concurrent Reservation Coordination** | Single-writer serialization (mutex/atomic CAS on durable lease increment) is required around `poh_wallet_reserve_durable_ceiling` + `poh_wallet_sign_tx`; multi-device sharing of one session seed is prohibited (each device uses a distinct `device_id`). | Documented TCB requirement (pending multi-thread 9950X stress test) |
| **Crash Boundaries** | (a) Crash after durable lease write, before local sign: lease ceiling advances safely (unused slots skipped on recovery). (b) Crash after local watermark burn, before `poh_wots_sign` returns: watermark already burned, leaf never reused. (c) Crash after `poh_wots_sign`, before tx broadcast: durable lease ceiling bounds all potentially leaked leaves. | `CPU-reference tested` (state machine) |
| **Default Consumer Recovery** | `poh_wallet_recover_auto` defaults to **automatic fresh-session rotation** (`poh_wallet_rotate_session`) whenever no verified durable lease is available: generates a cryptographically fresh WOTS+C seed + new `device_id`, requires Tier-1 SLH-DSA owner authorization to enroll the new session on-chain, and revokes the old session authority. | `Formally verified` (`rotateSession`) · `CPU-reference tested` (stubbed C) |
| **Verification Scope Distinction** | (1) **Lean 4.19 (`PohAntiReuse.lean`)**: abstract state-machine theorem `no_leaf_reuse` (zero unproven external bound hypotheses; explicit physical TCB assumptions documented). (2) **`tests/test_wallet_state_machine.c`**: 8/8 C state-machine tests with stubbed WOTS+C. (3) **`test_poh_wots.c`**: full OpenSSL 3.5+ SLH-DSA-SHA2-128s + AVX-512 WOTS+C integration (`Offline compiled`, pending live 9950X execution). | Strictly separated |

---

## 7. Lean 4.19 Formal Verification Summary (`Formally verified`)

- **`29 / 29` theorems** built and audited via `lake build && lake env lean PohWotsPQ/AxiomAudit.lean`: **0 `sorry`**, **0 custom axioms** (standard Lean axioms only: `propext`, `Quot.sound`, `Lean.ofReduceBool`).
- Newly added: `PohWotsPQ.TwoChannelGrostl.friFoldPair_butterfly_inv` — proves `friFoldPair tw z (u + tw*v) ((u + tw*v) + v) = u + z*(u + v)` over any characteristic-2 ring (`does not depend on any axioms`).

---

## 8. Reproducible Verification Commands

```bash
build_dir=$(mktemp -d)
# 1. End-to-End CUDA Host-Emulated 8K RS32 Interop + 5x 9950X Fixtures + 40 Rejections + High-Coset FRI
g++ -O3 -std=c++17 -Wno-unknown-pragmas -I. -Icuda tests/test_cuda_e2e_interop.cpp -o "$build_dir/test_cuda_e2e_interop" && "$build_dir/test_cuda_e2e_interop"

# 2. CUDA Host Algebra & Stage 1-2 Bit-Exact 8K Commit Check
(cd cuda && g++ -O3 -std=c++17 -Wno-unknown-pragmas -I.. -I. test_bf_cpu.cpp -o "$build_dir/test_bf_cpu" && "$build_dir/test_bf_cpu")

# 3. Offline CUDA Multi-Arch SASS/Register Audit (sm_90, sm_100, sm_120 -> cuda/logs/)
bash cuda/build_offline_sm.sh

# 4. Canonical Security Profile (16/16) + Official Rust BLAKE3 Cross-Check (96/96)
gcc -O3 -I. tests/test_audit_regressions.c -o "$build_dir/test_audit_regressions" && "$build_dir/test_audit_regressions"
python3 tests/test_security_profile_and_blake3.py "$build_dir/test_audit_regressions"

# 5. Wallet State-Machine Unit Tests (8/8, stubbed WOTS+C)
gcc -O3 -I. poh_protocol.c tests/test_wallet_state_machine.c -lcrypto -o "$build_dir/test_wallet_sm" && "$build_dir/test_wallet_sm"

# 6. Lean 4.19 Build & Exhaustive Axiom Audit (29/29 theorems, 0 sorry, 0 custom axioms)
(cd lean && lake build && lake env lean PohWotsPQ/AxiomAudit.lean)
```
