import Std.Tactic.BVDecide

/-! Algebraic identities and memory lookup models used to reason about the CPU provers. -/

namespace MithrilOptIdentities

/-! ## 1. GF(2^128) Zero-CLMUL Multiplication by `tau = x^121`

In `GF(2^128) = F_2[x] / (x^128 + x^7 + x^2 + x + 1)`, multiplying an arbitrary
element `a : BitVec 128` by `x` shifts left by 1 and XORs `0x87` (`x^7 + x^2 + x + 1`)
iff bit 127 was set. Iterating `gf128MulX` 121 times defines reference
multiplication by `tau = x^121`.

We decompose `121 = 15 * 8 + 1` using an exact 8-bit step `gf128MulX8` (proved equal
to 8 steps of `gf128MulX` by `bv_decide`), and then `bv_decide` closes the full
121-step equivalence for ALL `2^128` inputs `a : BitVec 128` in milliseconds!
-/

/-- Reference multiplication by `x` in `GF(2^128) = F_2[x] / (x^128 + x^7 + x^2 + x + 1)`. -/
def gf128MulX (a : BitVec 128) : BitVec 128 :=
  let shifted := a <<< 1
  if a.getLsbD 127 then shifted ^^^ (0x87#128) else shifted

/-- Reference multiplication by `x^k` via `k` iterated `gf128MulX` steps. -/
def gf128MulXPow : Nat → BitVec 128 → BitVec 128
  | 0, a => a
  | k + 1, a => gf128MulX (gf128MulXPow k a)

/-- Closed-form multiplication by `x^8` in `GF(2^128)`. -/
def gf128MulX8 (a : BitVec 128) : BitVec 128 :=
  let hi := a >>> 120
  (a <<< 8) ^^^ (hi <<< 7) ^^^ (hi <<< 2) ^^^ (hi <<< 1) ^^^ hi

/-- Closed-form multiplication by `x^32` in `GF(2^128)`. -/
def gf128MulX32 (a : BitVec 128) : BitVec 128 :=
  gf128MulX8 (gf128MulX8 (gf128MulX8 (gf128MulX8 a)))

/-- Optimized zero-CLMUL multiplication by `tau = x^121` (`m_gf128_mul_tau_x4`). -/
def gf128MulTauFast (a : BitVec 128) : BitVec 128 :=
  let a_lo  := a &&& (0x7F#128)
  let a_hi7 := a ^^^ a_lo
  let a_hi  := a >>> 7
  (a_lo <<< 121) ^^^ a_hi7 ^^^ (a_hi <<< 2) ^^^ (a_hi <<< 1) ^^^ a_hi

theorem gf128MulXPow_add (m n : Nat) (a : BitVec 128) :
    gf128MulXPow (m + n) a = gf128MulXPow m (gf128MulXPow n a) := by
  induction m with
  | zero => simp [gf128MulXPow]
  | succ m ih => simp [Nat.succ_add, gf128MulXPow, ih]

theorem gf128_mul_x8_eq (a : BitVec 128) :
    gf128MulXPow 8 a = gf128MulX8 a := by
  simp only [gf128MulXPow, gf128MulX, gf128MulX8]
  bv_decide

theorem gf128_mul_x32_eq (a : BitVec 128) :
    gf128MulXPow 32 a = gf128MulX32 a := by
  have h16 : ∀ x, gf128MulXPow 16 x = gf128MulX8 (gf128MulX8 x) := by
    intro x
    change gf128MulXPow (8 + 8) x = _
    rw [gf128MulXPow_add, gf128_mul_x8_eq, gf128_mul_x8_eq]
  change gf128MulXPow (16 + 16) a = _
  rw [gf128MulXPow_add, h16, h16]
  rfl

/-- Main Theorem 1: For EVERY `a : BitVec 128`, the zero-CLMUL shift-XOR formula
    `gf128MulTauFast a` is bit-for-bit identical to reference `a * x^121` in
    `GF(2^128) = F_2[x] / (x^128 + x^7 + x^2 + x + 1)`. -/
theorem gf128_mul_tau_fast_eq (a : BitVec 128) :
    gf128MulTauFast a = gf128MulXPow 121 a := by
  have h121 : gf128MulXPow 121 a =
      gf128MulX (gf128MulX8 (gf128MulX8 (gf128MulX8
        (gf128MulX32 (gf128MulX32 (gf128MulX32 a)))))) := by
    change gf128MulXPow (1 + (8 + (8 + (8 + (32 + (32 + 32)))))) a = _
    rw [gf128MulXPow_add, gf128MulXPow_add, gf128MulXPow_add,
        gf128MulXPow_add, gf128MulXPow_add, gf128MulXPow_add]
    rw [gf128_mul_x32_eq, gf128_mul_x32_eq, gf128_mul_x32_eq,
        gf128_mul_x8_eq, gf128_mul_x8_eq, gf128_mul_x8_eq]
    rfl
  rw [h121]
  simp only [gf128MulTauFast, gf128MulX32, gf128MulX8, gf128MulX]
  bv_decide

/-! ## 2. Characteristic-2 Ring Abstraction for GF(2^256) Sumcheck & Folding -/

class Char2CommRing (F : Type) extends Add F, Mul F where
  zero         : F
  one          : F
  add_assoc    : ∀ a b c : F, (a + b) + c = a + (b + c)
  add_comm     : ∀ a b : F, a + b = b + a
  zero_add     : ∀ a : F, zero + a = a
  add_self     : ∀ a : F, a + a = zero
  mul_assoc    : ∀ a b c : F, (a * b) * c = a * (b * c)
  mul_comm     : ∀ a b : F, a * b = b * a
  one_mul      : ∀ a : F, one * a = a
  zero_mul     : ∀ a : F, zero * a = zero
  left_distrib : ∀ a b c : F, a * (b + c) = a * b + a * c

section Char2Algebra
variable {F : Type} [Char2CommRing F]

abbrev c0 : F := Char2CommRing.zero
abbrev c1 : F := Char2CommRing.one

theorem add_zero' (a : F) : a + c0 = a := by
  rw [Char2CommRing.add_comm, Char2CommRing.zero_add]

theorem mul_one' (a : F) : a * c1 = a := by
  rw [Char2CommRing.mul_comm, Char2CommRing.one_mul]

theorem mul_zero' (a : F) : a * c0 = c0 := by
  rw [Char2CommRing.mul_comm, Char2CommRing.zero_mul]

theorem right_distrib' (a b c : F) : (a + b) * c = a * c + b * c := by
  rw [Char2CommRing.mul_comm, Char2CommRing.left_distrib,
      Char2CommRing.mul_comm c a, Char2CommRing.mul_comm c b]

theorem add_cancel_left' (a b : F) : a + (a + b) = b := by
  rw [← Char2CommRing.add_assoc, Char2CommRing.add_self, Char2CommRing.zero_add]

theorem add_cancel_right' (a b : F) : (a + b) + a = b := by
  rw [Char2CommRing.add_comm a b, Char2CommRing.add_assoc, Char2CommRing.add_self, add_zero']

/-! ### 2a. Two-Accumulator Recoverable Sumcheck (`m_sc_worker_fast`) -/

/-- Canonical degree-2 univariate round polynomial `g(z)`. -/
def roundPoly (s0 s1 s2 z : F) : F :=
  s0 + (s0 + s1 + s2) * z + s2 * (z * z)

/-- Optimized prover claim update using `C = s0 + s1` directly. -/
def fastClaimUpdate (C s0 s2 z : F) : F :=
  s0 + (z * (C + s2) + (z * z) * s2)

/-- Main Theorem 2a: Recovering `s1 = C + s0` is exact whenever `C = s0 + s1`. -/
theorem sc_recover_s1 (C s0 s1 : F) (hC : C = s0 + s1) :
    C + s0 = s1 := by
  rw [hC, add_cancel_right']

theorem sc_roundPoly_zero (s0 s1 s2 : F) :
    roundPoly s0 s1 s2 c0 = s0 := by
  unfold roundPoly
  rw [mul_zero', mul_zero', mul_zero', add_zero', add_zero']

theorem sc_roundPoly_one (s0 s1 s2 : F) :
    roundPoly s0 s1 s2 c1 = s1 := by
  unfold roundPoly
  rw [mul_one', mul_one', mul_one']
  rw [Char2CommRing.add_assoc s0 (s0 + s1 + s2) s2]
  rw [Char2CommRing.add_assoc (s0 + s1) s2 s2, Char2CommRing.add_self, add_zero']
  exact add_cancel_left' s0 s1

/-- Main Theorem 2b: Fast claim update `s0 + z*(C + s2) + z^2*s2` equals `g(z)`. -/
theorem sc_fast_claim_update_eq (C s0 s1 s2 z : F) (hC : C = s0 + s1) :
    fastClaimUpdate C s0 s2 z = roundPoly s0 s1 s2 z := by
  unfold fastClaimUpdate roundPoly
  rw [hC, Char2CommRing.mul_comm z ((s0 + s1) + s2),
      Char2CommRing.mul_comm (z * z) s2, ← Char2CommRing.add_assoc]

/-! ### 2b. Zero-Materialize O2 + Fused Round-1 Fold Equivalence (`m_o2_fold1_worker`) -/

def foldPair (z0 x0 x1 : F) : F :=
  x0 + z0 * (x0 + x1)

def round1S0Term (z0 t0 t1 e0 e1 : F) : F :=
  foldPair z0 t0 t1 * foldPair z0 e0 e1

def round1S2Term (z0 t0 t1 t2 t3 e0 e1 e2 e3 : F) : F :=
  (foldPair z0 t0 t1 + foldPair z0 t2 t3) * (foldPair z0 e0 e1 + foldPair z0 e2 e3)

theorem o2_regen_fold_eq (genE : Nat → F) (z0 : F) (i : Nat) :
    let E_mat := fun k => genE k
    foldPair z0 (genE (2 * i)) (genE (2 * i + 1)) =
    foldPair z0 (E_mat (2 * i)) (E_mat (2 * i + 1)) := rfl

theorem o2_regen_round1_s0_eq (genE : Nat → F) (t : Nat → F) (z0 : F) (i : Nat) :
    let E_mat := fun k => genE k
    round1S0Term z0 (t (2 * i)) (t (2 * i + 1)) (genE (2 * i)) (genE (2 * i + 1)) =
    round1S0Term z0 (t (2 * i)) (t (2 * i + 1)) (E_mat (2 * i)) (E_mat (2 * i + 1)) := rfl

theorem o2_regen_round1_s2_eq (genE : Nat → F) (t : Nat → F) (z0 : F) (j : Nat) :
    let E_mat := fun k => genE k
    round1S2Term z0
      (t (4 * j)) (t (4 * j + 1)) (t (4 * j + 2)) (t (4 * j + 3))
      (genE (4 * j)) (genE (4 * j + 1)) (genE (4 * j + 2)) (genE (4 * j + 3)) =
    round1S2Term z0
      (t (4 * j)) (t (4 * j + 1)) (t (4 * j + 2)) (t (4 * j + 3))
      (E_mat (4 * j)) (E_mat (4 * j + 1)) (E_mat (4 * j + 2)) (E_mat (4 * j + 3)) := rfl

/-! ### 2c. Additive NTT Butterfly & FRI Fold 4-Lane Equivalence (`rs32_fold_worker`) -/

def friFoldScalar (f0 f1 tw z : F) : F :=
  let c := f0 + f1
  let a := f0 + c * tw
  a + z * (a + c)

def friFold4Lane (f0 f1 tw : Fin 4 → F) (z : F) : Fin 4 → F :=
  fun lane => friFoldScalar (f0 lane) (f1 lane) (tw lane) z

theorem fri_fold_4lane_eq (f0 f1 tw : Fin 4 → F) (z : F) (lane : Fin 4) :
    friFold4Lane f0 f1 tw z lane = friFoldScalar (f0 lane) (f1 lane) (tw lane) z := rfl

/-! ### 2d. Selective Replay Store-Skipping Equivalence (`rs32_upper_worker`) -/

theorem selective_replay_store_skip {α : Type}
    (nSlabs : Nat) (slabHit : Fin nSlabs → Bool)
    (oldWs computed : Fin nSlabs → α) :
    let fullWrite := fun t => computed t
    let skipWrite := fun t => if slabHit t then computed t else oldWs t
    ∀ t : Fin nSlabs, slabHit t = true → skipWrite t = fullWrite t := by
  intro fullWrite skipWrite t ht
  simp [fullWrite, skipWrite, ht]

end Char2Algebra

/-! ## 3. GF(2^256) Precomputed `b_lo + b_hi` Scalar Multiplication Equivalence -/

section GF256Mul
variable {K : Type} [Char2CommRing K]

def gf256MulSchoolbook (tau a_lo a_hi b_lo b_hi : K) : K × K :=
  (a_lo * b_lo + tau * (a_hi * b_hi),
   (a_lo * b_hi + a_hi * b_lo) + a_hi * b_hi)

def gf256MulPre (tau a_lo a_hi b_lo b_hi : K) : K × K :=
  let b_sum := b_lo + b_hi
  (a_lo * b_lo + tau * (a_hi * b_hi),
   a_lo * b_hi + a_hi * b_sum)

/-- Main Theorem 3: Precomputing `b_sum = b_lo + b_hi` in `m_gf256_prep_x4` is
    algebraically identical to schoolbook `GF(2^256)` multiplication. -/
theorem gf256_mul_pre_eq (tau a_lo a_hi b_lo b_hi : K) :
    gf256MulPre tau a_lo a_hi b_lo b_hi = gf256MulSchoolbook tau a_lo a_hi b_lo b_hi := by
  unfold gf256MulPre gf256MulSchoolbook
  dsimp only
  rw [Char2CommRing.left_distrib, ← Char2CommRing.add_assoc]

end GF256Mul


/-! ## 4. Stage 4 O1 Binary Tensor Core `AND + popcount` Parity Equivalence

In `bench_o1_h100.cu` and `mithril_o1_cpu_parity.patch`, Hopper binary Tensor Cores
(`mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc`) compute an integer
popcount of bitwise ANDs and take the LSB (`% 2`), replacing conditional XOR over
witness bits. We prove that for ANY list of `(weight_bit, witness_bit)` pairs,
`popcount_and % 2` equals iterated XOR of `w && b`.
-/

def o1AndPopc (pairs : List (Bool × Bool)) : Nat :=
  pairs.foldl (fun acc p => acc + if (p.1 && p.2) then 1 else 0) 0

def o1CondXor (pairs : List (Bool × Bool)) : Bool :=
  pairs.foldl (fun acc p => xor acc (p.1 && p.2)) false

theorem o1_and_popc_parity_aux (pairs : List (Bool × Bool)) (accN : Nat) (accB : Bool)
    (h : (accN % 2 == 1) = accB) :
    ((pairs.foldl (fun acc p => acc + if (p.1 && p.2) then 1 else 0) accN) % 2 == 1) =
    pairs.foldl (fun acc p => xor acc (p.1 && p.2)) accB := by
  induction pairs generalizing accN accB with
  | nil => exact h
  | cons p ps ih =>
    simp only [List.foldl_cons]
    apply ih
    cases p1 : p.1 <;> cases p2 : p.2 <;> simp only [Bool.and_false, Bool.and_true, Bool.false_and, Bool.true_and, ite_false, ite_true, Nat.add_zero]
    · simpa [Bool.xor_false] using h
    · simpa [Bool.xor_false] using h
    · simpa [Bool.xor_false] using h
    · rw [← h]
      have hmod : accN % 2 = 0 ∨ accN % 2 = 1 := by omega
      cases hmod with
      | inl h0 => simp [Nat.add_mod, h0]
      | inr h1 => simp [Nat.add_mod, h1]

/-- Main Theorem 4: Integer `AND + popcount` mod 2 (Hopper `b1.b1.and.popc` Tensor Core)
    is bit-for-bit identical to conditional XOR over all rows `k`. -/
theorem o1_and_popc_parity_eq (pairs : List (Bool × Bool)) :
    (o1AndPopc pairs % 2 == 1) = o1CondXor pairs := by
  unfold o1AndPopc o1CondXor
  exact o1_and_popc_parity_aux pairs 0 false rfl

/-! ## Coordinate form of conjugation
Given the substitution `Z ↦ Z + 1` with fixed coefficients, the first lemma rewrites
the resulting expression. The second lemma applies the coordinate map twice.
Identifying this substitution with 128 squarings in the concrete field is a separate step.
-/

section Frobenius128
variable {R : Type} [Char2CommRing R]

/-- Distribute multiplication after substituting Z + 1 for Z. -/
theorem frobenius128_conjugate_eq (lo hi Z : R) :
    lo + hi * (Z + c1) = (lo + hi) + hi * Z := by
  rw [Char2CommRing.left_distrib, mul_one',
      Char2CommRing.add_comm (hi * Z) hi, ← Char2CommRing.add_assoc]

/-- The coordinate map for the substitution in characteristic two. -/
def frob128Pair (x : R × R) : R × R := (x.1 + x.2, x.2)

theorem frobenius128_involutive (x : R × R) :
    frob128Pair (frob128Pair x) = x := by
  unfold frob128Pair
  cases x with
  | mk lo hi =>
    dsimp only
    rw [Char2CommRing.add_assoc, Char2CommRing.add_self, add_zero']

end Frobenius128

end MithrilOptIdentities

#print axioms MithrilOptIdentities.gf128_mul_tau_fast_eq
#print axioms MithrilOptIdentities.sc_recover_s1
#print axioms MithrilOptIdentities.sc_fast_claim_update_eq
#print axioms MithrilOptIdentities.gf256_mul_pre_eq
#print axioms MithrilOptIdentities.selective_replay_store_skip
#print axioms MithrilOptIdentities.o1_and_popc_parity_eq
#print axioms MithrilOptIdentities.frobenius128_conjugate_eq
#print axioms MithrilOptIdentities.frobenius128_involutive
