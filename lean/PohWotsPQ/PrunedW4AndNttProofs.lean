import PohWotsPQ.StarkVerifierSpec
import PohWotsPQ.MithrilOptIdentities
import PohWotsPQ.MithrilGpuAndWiringProofs

/-! Equal-sum residual vectors, butterfly and fold equations in a characteristic-two
ring, and conditional invariants for a list of required signer slots. -/

namespace PohWotsPQ.PrunedW4AndNttProofs

open MithrilOptIdentities

/-! ## 1. Fixed Pruned-W4 Constant-Sum Antichain Property -/

/-- Sum of a list of natural numbers (total WOTS+ chain completion steps `k`). -/
def listSum : List Nat → Nat
  | []      => 0
  | x :: xs => x + listSum xs

/-- Componentwise dominance `r1 ≤ r2` (forger can hash forward from `r1` to `r2`). -/
inductive ListLe : List Nat → List Nat → Prop where
  | nil  : ListLe [] []
  | cons : ∀ {a b as bs}, a ≤ b → ListLe as bs → ListLe (a :: as) (b :: bs)

theorem listLe_sum_le {xs ys : List Nat} (h : ListLe xs ys) :
    listSum xs ≤ listSum ys := by
  induction h with
  | nil => exact Nat.le_refl 0
  | cons hab _ ih =>
    simp only [listSum]
    omega

/-- Equal-sum, componentwise ordered lists of natural numbers are equal. -/
theorem constant_sum_antichain {xs ys : List Nat}
    (hle : ListLe xs ys) (hsum : listSum xs = listSum ys) :
    xs = ys := by
  induction hle with
  | nil => rfl
  | @cons a b as bs hab htail ih =>
    simp only [listSum] at hsum
    have htail_le : listSum as ≤ listSum bs := listLe_sum_le htail
    have ha : a = b := by omega
    have hs : listSum as = listSum bs := by omega
    rw [ha, ih hs]

/-! ## 2. Additive NTT Butterfly & FRI Fold Round-Trip Correctness -/

section AdditiveNttAndFri
variable {F : Type} [Char2CommRing F]

/-- Linear polynomial `P(X) = a + c * X` evaluated at `x` in characteristic 2. -/
def evalLinear (a c x : F) : F :=
  a + c * x

/-- Additive NTT butterfly `(a', c') = (a + c * tw, a' + c)`. -/
def additiveNttBfly (a c tw : F) : F × F :=
  let a' := a + c * tw
  (a', a' + c)

/-- Main Theorem 2 (Additive NTT Butterfly Evaluation Correctness):
    In any `Char2CommRing F`, `additiveNttBfly a c tw` computes the exact pair of
    polynomial evaluations `(P(tw), P(tw + 1))` for `P(X) = a + c * X`. -/
theorem additive_ntt_bfly_eval_eq (a c tw : F) :
    additiveNttBfly a c tw = (evalLinear a c tw, evalLinear a c (tw + c1)) := by
  unfold additiveNttBfly evalLinear
  dsimp only
  congr 1
  rw [Char2CommRing.left_distrib, mul_one', Char2CommRing.add_assoc]

/-- Main Theorem 3a (FRI Coefficient Recovery):
    Given `f0 = P(tw)` and `f1 = P(tw + 1)`, the FRI folder recovers `c = f0 + f1`
    and `a = f0 + c * tw` exactly. -/
theorem fri_fold_recovers_coeffs (a c tw : F) :
    let (f0, f1) := additiveNttBfly a c tw
    let c_rec := f0 + f1
    let a_rec := f0 + c_rec * tw
    c_rec = c ∧ a_rec = a := by
  unfold additiveNttBfly
  dsimp only
  constructor
  · exact add_cancel_left' (a + c * tw) c
  · rw [add_cancel_left' (a + c * tw) c, Char2CommRing.add_assoc,
        Char2CommRing.add_self, add_zero']

/-- Folding the modeled pair of evaluations yields the stated challenge-dependent scalar. -/
theorem fri_fold_inverts_ntt_bfly (a c tw z : F) :
    let (f0, f1) := additiveNttBfly a c tw
    friFoldScalar f0 f1 tw z = a + z * (a + c) := by
  have ⟨hc, ha⟩ := fri_fold_recovers_coeffs a c tw
  unfold friFoldScalar additiveNttBfly
  dsimp only at hc ha ⊢
  rw [hc, Char2CommRing.add_assoc a (c * tw) (c * tw), Char2CommRing.add_self, add_zero']

end AdditiveNttAndFri

/-! ## Lane-count arithmetic and signer-list assumptions -/

/-- Exact 348-lane partition per PW4 signer:
    87 rows * 4 lanes = 348 = 166 public constants + 85 internal digest copies + 97 witness words. -/
theorem pw4_348_lane_partition :
    (87 * 4 = 348) ∧ (166 + 85 + 97 = 348) ∧ (79 + 18 = 97) ∧ (97 * 16 = 1552) := by
  decide

/-- Required signer slot in a transaction batch. -/
structure SignerSlot where
  txIdx      : Nat
  signerOrd  : Nat
  pkRootHash : Nat
  leafIdx    : Nat
  deriving DecidableEq

/-- Every slot in the supplied list satisfies the supplied predicate. -/
def batchAllVerified (verified : SignerSlot → Prop) (slots : List SignerSlot) : Prop :=
  ∀ s ∈ slots, verified s

/-- Given coverage of the supplied list, specialize it to one list member. -/
theorem batch_signer_coverage_sound (verified : SignerSlot → Prop)
    (slots : List SignerSlot) (h : batchAllVerified verified slots)
    (s : SignerSlot) (hs : s ∈ slots) : verified s :=
  h s hs

/-- Assuming distinct projected wallet/leaf pairs, different ordered indices have different pairs. -/
theorem batch_nodup_wallet_leaf {slots : List SignerSlot}
    (hnd : (slots.map (fun s => (s.pkRootHash, s.leafIdx))).Nodup)
    {i j : Nat} (hi : i < slots.length) (hj : j < slots.length) (hlt : i < j) :
    (slots[i].pkRootHash, slots[i].leafIdx) ≠ (slots[j].pkRootHash, slots[j].leafIdx) := by
  have hp := (List.pairwise_iff_getElem).mp hnd
  have hi' : i < (slots.map (fun s => (s.pkRootHash, s.leafIdx))).length := by simp [hi]
  have hj' : j < (slots.map (fun s => (s.pkRootHash, s.leafIdx))).length := by simp [hj]
  have hne := hp i j hi' hj' hlt
  simpa using hne

end PohWotsPQ.PrunedW4AndNttProofs
