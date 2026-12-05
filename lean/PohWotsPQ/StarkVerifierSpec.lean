/-
  PohWotsPQ/StarkVerifierSpec.lean
  Machine-checked Lean 4 algebraic specification & core soundness/completeness
  theorems for our Grøstl-P512 + WOTS+C FRI-Binius STARK Verifier:
    1. Abstract Characteristic-2 Field (`Char2Field`) axioms (satisfied by GF(2^128)).
    2. `gruen_q1_recovery`: Exact uniqueness of Gruen degree-3 round recovery
       q1 = (claim ⊞ (1 ⊞ r) ⊠ q0) ⊠ r^{-1} used in `grostl_stark_verify`.
    3. `char2_eq_sq_sum_one` & `char2_sbox_linear_expansion_2`: Exact characteristic-2
       identities powering our v6 Psi-basis R2 kernel (`zc_r2_gf8_worker`).
    4. `wots_rlc_completeness`: Completeness of our Stage 3B WOTS+C Wiring &
       Public-IO Random Linear Combination (RLC) check for ANY challenge β!
-/

namespace PohWotsPQ.StarkVerifierSpec

/-- Axiomatic Characteristic-2 Field (instantiated by GF(2^128) in our C verifier). -/
class Char2Field (F : Type) where
  zero : F
  one  : F
  add  : F → F → F
  mul  : F → F → F
  inv  : F → F
  add_comm  : ∀ a b : F, add a b = add b a
  add_assoc : ∀ a b c : F, add (add a b) c = add a (add b c)
  add_zero  : ∀ a : F, add a zero = a
  add_self  : ∀ a : F, add a a = zero          -- Characteristic 2: a + a = 0!
  mul_comm  : ∀ a b : F, mul a b = mul b a
  mul_assoc : ∀ a b c : F, mul (mul a b) c = mul a (mul b c)
  mul_one   : ∀ a : F, mul a one = a
  mul_zero  : ∀ a : F, mul a zero = zero
  left_distrib : ∀ a b c : F, mul a (add b c) = add (mul a b) (mul a c)
  mul_inv   : ∀ a : F, a ≠ zero → mul a (inv a) = one

section FieldLemmas
variable {F : Type} [Char2Field F]

local infixl:65 " ⊞ " => Char2Field.add
local infixl:70 " ⊠ " => Char2Field.mul
local notation "𝟎" => Char2Field.zero
local notation "𝟏" => Char2Field.one

def sq (a : F) : F := a ⊠ a

theorem zero_add (a : F) : 𝟎 ⊞ a = a := by
  rw [Char2Field.add_comm, Char2Field.add_zero]

theorem one_mul (a : F) : 𝟏 ⊠ a = a := by
  rw [Char2Field.mul_comm, Char2Field.mul_one]

theorem zero_mul (a : F) : 𝟎 ⊠ a = 𝟎 := by
  rw [Char2Field.mul_comm, Char2Field.mul_zero]

theorem right_distrib (a b c : F) : (a ⊞ b) ⊠ c = (a ⊠ c) ⊞ (b ⊠ c) := by
  rw [Char2Field.mul_comm, Char2Field.left_distrib, Char2Field.mul_comm c a, Char2Field.mul_comm c b]

/-- Characteristic-2 Freshman's Dream: (a ⊞ b)^2 = a^2 ⊞ b^2! -/
theorem sq_add (a b : F) : sq (a ⊞ b) = sq a ⊞ sq b := by
  unfold sq
  rw [Char2Field.left_distrib, right_distrib, right_distrib]
  rw [Char2Field.mul_comm b a]
  rw [Char2Field.add_assoc, ← Char2Field.add_assoc (a ⊠ b) (a ⊠ b) (b ⊠ b)]
  rw [Char2Field.add_self, zero_add]

theorem sq_mul (a b : F) : sq (a ⊠ b) = sq a ⊠ sq b := by
  unfold sq
  rw [Char2Field.mul_assoc, ← Char2Field.mul_assoc b a b, Char2Field.mul_comm b a,
      Char2Field.mul_assoc a b b, ← Char2Field.mul_assoc]

theorem sq_one : sq (𝟏 : F) = 𝟏 := by
  unfold sq; exact Char2Field.mul_one 𝟏

/-- Theorem 1 (Gruen Round-Polynomial Recovery Uniqueness):
    For any nonzero r ∈ F, the Gruen check (1 ⊞ r) ⊠ q0 ⊞ r ⊠ q1 = claim
    uniquely determines q1 = (claim ⊞ (1 ⊞ r) ⊠ q0) ⊠ r^{-1}! -/
theorem gruen_q1_recovery (r q0 q1 claim : F) (hr : r ≠ 𝟎)
    (hcheck : ((𝟏 ⊞ r) ⊠ q0) ⊞ (r ⊠ q1) = claim) :
    q1 = (claim ⊞ ((𝟏 ⊞ r) ⊠ q0)) ⊠ Char2Field.inv r := by
  rw [← hcheck]
  rw [Char2Field.add_comm ((𝟏 ⊞ r) ⊠ q0) (r ⊠ q1), Char2Field.add_assoc,
      Char2Field.add_self, Char2Field.add_zero]
  rw [Char2Field.mul_comm r q1, Char2Field.mul_assoc, Char2Field.mul_inv r hr, Char2Field.mul_one]

/-- Finite sum over a list in Char2Field. -/
def fsum : List F → F
  | []      => 𝟎
  | x :: xs => x ⊞ fsum xs

theorem sq_fsum (xs : List F) : sq (fsum xs) = fsum (xs.map sq) := by
  induction xs with
  | nil => simp [fsum, sq, Char2Field.mul_zero]
  | cons a as ih => simp only [fsum, List.map_cons, sq_add, ih]

theorem mul_fsum_left (c : F) (xs : List F) :
    c ⊠ fsum xs = fsum (xs.map (fun x => c ⊠ x)) := by
  induction xs with
  | nil => simp [fsum, Char2Field.mul_zero]
  | cons a as ih => simp only [fsum, List.map_cons, Char2Field.left_distrib, ih]

/-- Theorem 2A (Exact Characteristic-2 Weight-Squaring Identity Powering our v6 Psi-Basis R2 Kernel!):
    For any 4-tuple of eq-weights c0, c1, c2, c3 summing to 1:
      ((c0 ⊞ c1) ⊞ (c2 ⊞ c3) = 1)  ⇒  ((c0^2 ⊞ c1^2) ⊞ (c2^2 ⊞ c3^2) = 1)! -/
theorem char2_eq_sq_sum_one (c0 c1 c2 c3 : F)
    (hsum : ((c0 ⊞ c1) ⊞ (c2 ⊞ c3)) = 𝟏) :
    ((sq c0 ⊞ sq c1) ⊞ (sq c2 ⊞ sq c3)) = 𝟏 := by
  have h1 : sq c0 ⊞ sq c1 = sq (c0 ⊞ c1) := (sq_add c0 c1).symm
  have h2 : sq c2 ⊞ sq c3 = sq (c2 ⊞ c3) := (sq_add c2 c3).symm
  rw [h1, h2, ← sq_add, hsum, sq_one]

/-- Theorem 2B (Exact Bilinear S-Box Factoring in Characteristic 2):
    If c0 ⊞ c1 = 1, then (c0 x0 ⊞ c1 x1)^2 ⊠ (c0 y0 ⊞ c1 y1) ⊞ (c0 x0 ⊞ c1 x1)
    equals ∑_{i,j ∈ {0,1}} (c_i^2 ⊠ c_j) ⊠ (x_i^2 ⊠ y_j ⊞ x_j)! -/
theorem char2_sbox_linear_expansion_2 (c0 c1 x0 x1 y0 y1 : F)
    (hsum : c0 ⊞ c1 = 𝟏) :
    let X := (c0 ⊠ x0) ⊞ (c1 ⊠ x1)
    let Y := (c0 ⊠ y0) ⊞ (c1 ⊠ y1)
    let t (ci cj xi yj xj : F) := (sq ci ⊠ cj) ⊠ ((sq xi ⊠ yj) ⊞ xj)
    (sq X ⊠ Y) ⊞ X = ((t c0 c0 x0 y0 x0 ⊞ t c0 c1 x0 y1 x1) ⊞
                      (t c1 c0 x1 y0 x0 ⊞ t c1 c1 x1 y1 x1)) := by
  have hsq1 : sq c0 ⊞ sq c1 = 𝟏 := by
    rw [← sq_add, hsum, sq_one]
  have hX : ((c0 ⊠ x0) ⊞ (c1 ⊠ x1)) = (sq c0 ⊞ sq c1) ⊠ ((c0 ⊠ x0) ⊞ (c1 ⊠ x1)) := by
    rw [hsq1, one_mul]
  have hmul2 : ∀ a b u v : F, (a ⊞ b) ⊠ (u ⊞ v) = ((a ⊠ u) ⊞ (a ⊠ v)) ⊞ ((b ⊠ u) ⊞ (b ⊠ v)) := by
    intro a b u v
    rw [right_distrib, Char2Field.left_distrib, Char2Field.left_distrib]
  have hreg2 : ∀ a b c d : F, (a ⊞ b) ⊞ (c ⊞ d) = (a ⊞ c) ⊞ (b ⊞ d) := by
    intro a b c d
    rw [Char2Field.add_assoc, ← Char2Field.add_assoc b c d, Char2Field.add_comm b c,
        Char2Field.add_assoc c b d, ← Char2Field.add_assoc]
  have hterm : ∀ ci cj xi yj xj : F,
      ((sq ci ⊠ sq xi) ⊠ (cj ⊠ yj)) ⊞ (sq ci ⊠ (cj ⊠ xj)) =
      (sq ci ⊠ cj) ⊠ ((sq xi ⊠ yj) ⊞ xj) := by
    intro ci cj xi yj xj
    rw [Char2Field.left_distrib]
    congr 1
    · rw [Char2Field.mul_assoc, ← Char2Field.mul_assoc (sq xi) cj yj, Char2Field.mul_comm (sq xi) cj,
          Char2Field.mul_assoc cj (sq xi) yj, ← Char2Field.mul_assoc]
    · rw [Char2Field.mul_assoc]
  dsimp only
  calc (sq ((c0 ⊠ x0) ⊞ (c1 ⊠ x1)) ⊠ ((c0 ⊠ y0) ⊞ (c1 ⊠ y1))) ⊞ ((c0 ⊠ x0) ⊞ (c1 ⊠ x1))
      = (((sq c0 ⊠ sq x0) ⊞ (sq c1 ⊠ sq x1)) ⊠ ((c0 ⊠ y0) ⊞ (c1 ⊠ y1))) ⊞
        ((sq c0 ⊞ sq c1) ⊠ ((c0 ⊠ x0) ⊞ (c1 ⊠ x1))) := by
          rw [sq_add, sq_mul, sq_mul]; congr 1
    _ = (((((sq c0 ⊠ sq x0) ⊠ (c0 ⊠ y0)) ⊞ ((sq c0 ⊠ sq x0) ⊠ (c1 ⊠ y1))) ⊞
          (((sq c1 ⊠ sq x1) ⊠ (c0 ⊠ y0)) ⊞ ((sq c1 ⊠ sq x1) ⊠ (c1 ⊠ y1)))) ⊞
         (((sq c0 ⊠ (c0 ⊠ x0)) ⊞ (sq c0 ⊠ (c1 ⊠ x1))) ⊞
          ((sq c1 ⊠ (c0 ⊠ x0)) ⊞ (sq c1 ⊠ (c1 ⊠ x1))))) := by
          rw [hmul2, hmul2]
    _ = (((((sq c0 ⊠ sq x0) ⊠ (c0 ⊠ y0)) ⊞ (sq c0 ⊠ (c0 ⊠ x0))) ⊞
          (((sq c0 ⊠ sq x0) ⊠ (c1 ⊠ y1)) ⊞ (sq c0 ⊠ (c1 ⊠ x1)))) ⊞
         ((((sq c1 ⊠ sq x1) ⊠ (c0 ⊠ y0)) ⊞ (sq c1 ⊠ (c0 ⊠ x0))) ⊞
          (((sq c1 ⊠ sq x1) ⊠ (c1 ⊠ y1)) ⊞ (sq c1 ⊠ (c1 ⊠ x1))))) := by
          rw [hreg2]; congr 1
          · exact hreg2 _ _ _ _
          · exact hreg2 _ _ _ _
    _ = (((sq c0 ⊠ c0) ⊠ ((sq x0 ⊠ y0) ⊞ x0) ⊞ (sq c0 ⊠ c1) ⊠ ((sq x0 ⊠ y1) ⊞ x1)) ⊞
         ((sq c1 ⊠ c0) ⊠ ((sq x1 ⊠ y0) ⊞ x0) ⊞ (sq c1 ⊠ c1) ⊠ ((sq x1 ⊠ y1) ⊞ x1))) := by
          rw [hterm, hterm, hterm, hterm]

/-- Theorem 3 (Stage 3B WOTS+C Wiring & Public-IO RLC Completeness):
    If EVERY copy edge satisfies `M_lane[h_dst] = O_0[h_src]` and EVERY public
    binding satisfies `state[h] = pub_val`, then the RLC over ANY weights equals `Y_pub(β)`! -/
def rlcEdges (es : List (F × F × F)) : F :=
  fsum (es.map fun (w, m, o) => w ⊠ (m ⊞ o))

def rlcBindsLHS (bs : List (F × F × F)) : F :=
  fsum (bs.map fun (w, s, _) => w ⊠ s)

def rlcBindsRHS (bs : List (F × F × F)) : F :=
  fsum (bs.map fun (w, _, pub) => w ⊠ pub)

theorem wots_rlc_completeness
    (es : List (F × F × F)) (bs : List (F × F × F))
    (h_edges : ∀ e ∈ es, e.2.1 = e.2.2)
    (h_binds : ∀ b ∈ bs, b.2.1 = b.2.2) :
    rlcEdges es ⊞ rlcBindsLHS bs = rlcBindsRHS bs := by
  have he : rlcEdges es = 𝟎 := by
    unfold rlcEdges
    induction es with
    | nil => rfl
    | cons e rest ih =>
      have h1 : e.2.1 = e.2.2 := h_edges e (by simp)
      have hrest : fsum (rest.map fun x => x.1 ⊠ (x.2.1 ⊞ x.2.2)) = 𝟎 :=
        ih (fun x hx => h_edges x (by simp [hx]))
      simp only [List.map_cons, fsum, h1, Char2Field.add_self, Char2Field.mul_zero, hrest,
                 Char2Field.add_zero]
  have hb : rlcBindsLHS bs = rlcBindsRHS bs := by
    unfold rlcBindsLHS rlcBindsRHS
    congr 1
    exact List.map_congr_left fun b hb => by
      have h1 := h_binds b hb
      simp [h1]
  rw [he, zero_add, hb]

/-- Helper: adding b to both sides of a ⊞ b = 𝟎 yields a = b in characteristic 2. -/
theorem eq_of_add_eq_zero {a b : F} (h : a ⊞ b = 𝟎) : a = b := by
  have h1 : (a ⊞ b) ⊞ b = 𝟎 ⊞ b := congrArg (· ⊞ b) h
  rw [Char2Field.add_assoc, Char2Field.add_self, Char2Field.add_zero, zero_add] at h1
  exact h1

/-- Theorem 4 (ZERO-AXIOM Algebraic S-Box Inverse Equivalence — no `native_decide` / `ofReduceBool`!):
    In ANY characteristic-2 field with decidable equality (including GF(2^8) and GF(2^128)),
    the degree-3 pair (x^2 * y + x = 0 ∧ x * y^2 + y = 0) holds if and only if
    (x = 0 ∧ y = 0) ∨ (x ≠ 0 ∧ x * y = 1). -/
theorem sbox_algebraic_iff_inv [DecidableEq F] (x y : F) :
    ((sq x ⊠ y) ⊞ x = 𝟎 ∧ (x ⊠ sq y) ⊞ y = 𝟎) ↔
    ((x = 𝟎 ∧ y = 𝟎) ∨ (x ≠ 𝟎 ∧ x ⊠ y = 𝟏)) := by
  constructor
  · rintro ⟨hA, hB⟩
    by_cases hx : x = 𝟎
    · left
      refine ⟨hx, ?_⟩
      rw [hx, zero_mul, zero_add] at hB
      exact hB
    · right
      refine ⟨hx, ?_⟩
      have hxy : sq x ⊠ y = x := eq_of_add_eq_zero hA
      have hmul : Char2Field.inv x ⊠ (sq x ⊠ y) = Char2Field.inv x ⊠ x :=
        congrArg (Char2Field.inv x ⊠ ·) hxy
      unfold sq at hmul
      rw [← Char2Field.mul_assoc (Char2Field.inv x) (x ⊠ x) y,
          ← Char2Field.mul_assoc (Char2Field.inv x) x x,
          Char2Field.mul_comm (Char2Field.inv x) x,
          Char2Field.mul_inv x hx,
          one_mul] at hmul
      exact hmul
  · rintro (⟨hx, hy⟩ | ⟨_, hxy⟩)
    · subst hx; subst hy
      unfold sq
      simp [Char2Field.mul_zero, Char2Field.add_zero]
    · constructor
      · unfold sq
        rw [Char2Field.mul_assoc x x y, hxy, Char2Field.mul_one, Char2Field.add_self]
      · unfold sq
        rw [← Char2Field.mul_assoc x y y, hxy, one_mul, Char2Field.add_self]

end FieldLemmas

/-! ### Alpenglow Votor Consensus Vote-Type OTPK Separation (Critique #3) -/

/-- The 8 distinct per-window Votor OTPK slots in Alpenglow / Quantumglow, ensuring an honest
    validator never signs two distinct vote types or fallback candidates under one WOTS+C key. -/
inductive VotorVoteSlot : Type where
  | notarize       : VotorVoteSlot
  | finalize       : VotorVoteSlot
  | skip           : VotorVoteSlot
  | notarFallback0 : VotorVoteSlot
  | notarFallback1 : VotorVoteSlot
  | notarFallback2 : VotorVoteSlot
  | skipFallback   : VotorVoteSlot
  | reserved       : VotorVoteSlot
  deriving DecidableEq, Repr

def VotorVoteSlot.toIdx : VotorVoteSlot → Nat
  | .notarize       => 0
  | .finalize       => 1
  | .skip           => 2
  | .notarFallback0 => 3
  | .notarFallback1 => 4
  | .notarFallback2 => 5
  | .skipFallback   => 6
  | .reserved       => 7

theorem votor_slot_idx_lt_8 (v : VotorVoteSlot) : v.toIdx < 8 := by
  cases v <;> decide

theorem votor_slot_toIdx_injective {v1 v2 : VotorVoteSlot} (h : v1.toIdx = v2.toIdx) : v1 = v2 := by
  cases v1 <;> cases v2 <;> simp [VotorVoteSlot.toIdx] at h <;> rfl

/-- Validator sub-epoch OTPK leaf index for `(windowOffset, voteSlot)`. -/
def votorOtpkIndex (windowOffset : Nat) (voteSlot : VotorVoteSlot) : Nat :=
  windowOffset * 8 + voteSlot.toIdx

/-- Theorem 5: Distinct `(windowOffset, voteSlot)` pairs map to strictly distinct OTPK leaves. -/
theorem votor_otpk_index_injective (w1 w2 : Nat) (v1 v2 : VotorVoteSlot)
    (heq : votorOtpkIndex w1 v1 = votorOtpkIndex w2 v2) :
    w1 = w2 ∧ v1 = v2 := by
  unfold votorOtpkIndex at heq
  have hlt1 : v1.toIdx < 8 := votor_slot_idx_lt_8 v1
  have hlt2 : v2.toIdx < 8 := votor_slot_idx_lt_8 v2
  have hw : w1 = w2 := by omega
  have hv_idx : v1.toIdx = v2.toIdx := by omega
  exact ⟨hw, votor_slot_toIdx_injective hv_idx⟩

/-- Stateful Alpenglow Votor validator signing state within a sub-epoch OTPK tree:
    - `windowOffset`: current consensus slot offset within the sub-epoch (`0 .. maxWindows - 1`)
    - `usedSlots`: list of `VotorVoteSlot` indices (`0..7`) already signed in `windowOffset`
    - `emittedLeaves`: ghost audit trace of every OTPK leaf index ever signed -/
structure VotorValidatorState where
  windowOffset  : Nat
  usedSlots     : List Nat
  emittedLeaves : List Nat

def VotorStateInv (st : VotorValidatorState) : Prop :=
  (∀ i ∈ st.usedSlots, i < 8 ∧ (st.windowOffset * 8 + i) ∈ st.emittedLeaves) ∧
  (∀ l ∈ st.emittedLeaves,
    l < (st.windowOffset + 1) * 8 ∧
    (st.windowOffset * 8 ≤ l → (l - st.windowOffset * 8) ∈ st.usedSlots)) ∧
  st.emittedLeaves.Nodup

def VotorValidatorState.init : VotorValidatorState :=
  { windowOffset := 0, usedSlots := [], emittedLeaves := [] }

theorem votor_init_inv : VotorStateInv VotorValidatorState.init := by
  refine ⟨?_, ?_, List.nodup_nil⟩
  · intro i hi; cases hi
  · intro l hl; cases hl

inductive VotorStep (totalLeaves : Nat) : VotorValidatorState → VotorValidatorState → Prop where
  /-- Sign a specific Votor vote type (`Notarize`, `Finalize`, `Skip`, `NotarFallback0..2`, `SkipFallback`)
      in the current slot window, provided that exact vote slot has not yet been used in this window. -/
  | signVote (st : VotorValidatorState) (vs : VotorVoteSlot)
      (h_unused    : vs.toIdx ∉ st.usedSlots)
      (h_in_bounds : votorOtpkIndex st.windowOffset vs < totalLeaves) :
      VotorStep totalLeaves st {
        windowOffset  := st.windowOffset
        usedSlots     := vs.toIdx :: st.usedSlots
        emittedLeaves := votorOtpkIndex st.windowOffset vs :: st.emittedLeaves
      }
  /-- Advance monotonically to a strictly future slot window `nextWindow > st.windowOffset`,
      clearing the per-window `usedSlots` set. -/
  | advanceWindow (st : VotorValidatorState) (nextWindow : Nat)
      (h_gt : st.windowOffset < nextWindow) :
      VotorStep totalLeaves st {
        windowOffset  := nextWindow
        usedSlots     := []
        emittedLeaves := st.emittedLeaves
      }

theorem votor_step_preserves_inv (totalLeaves : Nat) {s s' : VotorValidatorState}
    (hinv : VotorStateInv s) (hstep : VotorStep totalLeaves s s') : VotorStateInv s' := by
  rcases hinv with ⟨h_used, h_emit, h_nodup⟩
  cases hstep with
  | signVote vs h_unused _ =>
    have hvs_lt : vs.toIdx < 8 := votor_slot_idx_lt_8 vs
    have h_not_in_emit : votorOtpkIndex s.windowOffset vs ∉ s.emittedLeaves := by
      intro hmem
      have hb := (h_emit _ hmem).2
      have hge : s.windowOffset * 8 ≤ votorOtpkIndex s.windowOffset vs := by
        unfold votorOtpkIndex; omega
      have hsub : votorOtpkIndex s.windowOffset vs - s.windowOffset * 8 = vs.toIdx := by
        unfold votorOtpkIndex; omega
      have hin := hb hge
      rw [hsub] at hin
      exact h_unused hin
    refine ⟨?_, ?_, List.nodup_cons.mpr ⟨h_not_in_emit, h_nodup⟩⟩
    · intro i hi
      dsimp only at hi ⊢
      rcases List.mem_cons.mp hi with rfl | hold
      · exact ⟨hvs_lt, List.mem_cons_self⟩
      · rcases h_used i hold with ⟨hilt, he⟩
        exact ⟨hilt, List.mem_cons_of_mem _ he⟩
    · intro l hl
      dsimp only at hl ⊢
      rcases List.mem_cons.mp hl with rfl | hold
      · constructor
        · unfold votorOtpkIndex; omega
        · intro _
          have hsub : votorOtpkIndex s.windowOffset vs - s.windowOffset * 8 = vs.toIdx := by
            unfold votorOtpkIndex; omega
          rw [hsub]
          exact List.mem_cons_self
      · rcases h_emit l hold with ⟨hlt, hwin⟩
        refine ⟨hlt, ?_⟩
        intro hge
        exact List.mem_cons_of_mem _ (hwin hge)
  | advanceWindow nextWindow h_gt =>
    refine ⟨?_, ?_, h_nodup⟩
    · intro i hi; cases hi
    · intro l hl
      dsimp only at hl ⊢
      rcases h_emit l hl with ⟨hlt, _⟩
      constructor
      · omega
      · intro hge; omega

inductive VotorReachable (totalLeaves : Nat) : VotorValidatorState → Prop where
  | init : VotorReachable totalLeaves VotorValidatorState.init
  | step {s s' : VotorValidatorState} :
      VotorReachable totalLeaves s → VotorStep totalLeaves s s' → VotorReachable totalLeaves s'

/-- Theorem 6 (MAIN CONSENSUS ANTI-REUSE THEOREM):
    Across ANY reachable execution of an Alpenglow/Quantumglow validator signing state machine
    (including arbitrary combinations of Notarize, Finalize, Skip, and up to 3 NotarFallback +
    SkipFallback votes per slot across arbitrarily many slots), NO consensus WOTS+C one-time
    key is EVER used twice (`emittedLeaves.Nodup`). -/
theorem no_consensus_key_reuse (totalLeaves : Nat) {s : VotorValidatorState}
    (hr : VotorReachable totalLeaves s) : s.emittedLeaves.Nodup := by
  have hinv : VotorStateInv s := by
    induction hr with
    | init => exact votor_init_inv
    | step _ hs ih => exact votor_step_preserves_inv totalLeaves ih hs
  exact hinv.2.2

/-! ### Soundness & Completeness of the In-Circuit Zero-Overflow Ripple-Carry Stake Adder -/

def b2n (b : Bool) : Nat := if b then 1 else 0

/-- Exact GF(2) full-adder sum and carry polynomials constrained in our STARK:
    `sumBit(a, b, cin) = a ⊕ b ⊕ cin`
    `carryOut(a, b, cin) = (a ∧ b) ⊕ (cin ∧ (a ⊕ b))` -/
def fullAdderSum (a b cin : Bool) : Bool := xor (xor a b) cin
def fullAdderCarry (a b cin : Bool) : Bool := xor (a && b) (cin && xor a b)

/-- Theorem 7A (1-Bit Full-Adder Exact Arithmetic Identity):
    For all bits `a, b, cin ∈ {false, true}`:
      `b2n (s) + 2 * b2n (cout) = b2n a + b2n b + b2n cin` iff
      `s = fullAdderSum a b cin ∧ cout = fullAdderCarry a b cin`. -/
theorem fullAdder_iff_arith (a b cin s cout : Bool) :
    (s = fullAdderSum a b cin ∧ cout = fullAdderCarry a b cin) ↔
    (b2n s + 2 * b2n cout = b2n a + b2n b + b2n cin) := by
  cases a <;> cases b <;> cases cin <;> cases s <;> cases cout <;> decide

/-- Little-endian binary integer value of a bit list. -/
def bitsVal : List Bool → Nat
  | []      => 0
  | b :: bs => b2n b + 2 * bitsVal bs

theorem bitsVal_lt_pow2 : ∀ (bs : List Bool), bitsVal bs < 2 ^ bs.length
  | [] => by simp [bitsVal]
  | b :: bs => by
    have ih := bitsVal_lt_pow2 bs
    have hb : b2n b ≤ 1 := by cases b <;> simp [b2n]
    simp only [bitsVal, List.length_cons, Nat.pow_succ]
    omega

/-- Multi-bit ripple-carry constraint predicate matching our STARK zero-overflow stake accumulator:
    Given input bit-lists `a, b`, output `s`, and internal carries `cin :: carries` (ending at `cout`). -/
inductive RippleCarryRel : List Bool → List Bool → List Bool → Bool → Bool → Prop where
  | nil (cin : Bool) : RippleCarryRel [] [] [] cin cin
  | cons {a b s : Bool} {as bs ss : List Bool} {cin cmid cout : Bool}
      (h_sum   : s = fullAdderSum a b cin)
      (h_carry : cmid = fullAdderCarry a b cin)
      (h_rest  : RippleCarryRel as bs ss cmid cout) :
      RippleCarryRel (a :: as) (b :: bs) (s :: ss) cin cout

theorem rippleCarry_arith_sound {a b s : List Bool} {cin cout : Bool}
    (h : RippleCarryRel a b s cin cout) :
    bitsVal s + (2 ^ s.length) * b2n cout = bitsVal a + bitsVal b + b2n cin := by
  induction h with
  | nil cin =>
    simp [bitsVal]
  | @cons a0 b0 s0 as bs ss cin0 cmid cout0 hs hc _ ih =>
    have h1 : b2n s0 + 2 * b2n cmid = b2n a0 + b2n b0 + b2n cin0 :=
      (fullAdder_iff_arith a0 b0 cin0 s0 cmid).mp ⟨hs, hc⟩
    simp only [bitsVal, List.length_cons, Nat.pow_succ]
    -- 2 ^ ss.length * 2 * b2n cout0 = 2 * (2 ^ ss.length * b2n cout0)
    have hpow : (2 ^ ss.length * 2) * b2n cout0 = 2 * (2 ^ ss.length * b2n cout0) := by
      rw [Nat.mul_comm (2 ^ ss.length) 2, Nat.mul_assoc]
    omega

/-- Theorem 7B (MAIN ZERO-OVERFLOW STAKE ACCUMULATOR SOUNDNESS THEOREM):
    Whenever `RippleCarryRel a b s false false` holds (`cin = 0` and final `cout = 0`),
    the output bit-vector `s` represents the EXACT un-truncated integer sum `bitsVal a + bitsVal b`
    with ZERO 2^n modular wrap-around (`bitsVal a + bitsVal b < 2 ^ s.length`)! -/
theorem rippleCarry_zero_overflow_sound {a b s : List Bool}
    (h : RippleCarryRel a b s false false) :
    bitsVal s = bitsVal a + bitsVal b ∧ bitsVal a + bitsVal b < 2 ^ s.length := by
  have harith := rippleCarry_arith_sound h
  simp [b2n] at harith
  have hlt := bitsVal_lt_pow2 s
  exact ⟨harith, by omega⟩

/-! ### Linear Batching Soundness Distinction (Complementing `wots_rlc_completeness`) -/

section SoundnessLemmas
variable {F : Type} [Char2Field F]
local infixl:65 " ⊞ " => Char2Field.add
local infixl:70 " ⊠ " => Char2Field.mul
local notation "𝟎" => Char2Field.zero

/-- Helper: cancellation in Char2Field (`a ⊠ c = b ⊠ c` with `c ≠ 0` implies `a = b`). -/
theorem mul_right_cancel_nz {a b c : F} (hc : c ≠ 𝟎) (h : a ⊠ c = b ⊠ c) : a = b := by
  have h1 : (a ⊠ c) ⊠ Char2Field.inv c = (b ⊠ c) ⊠ Char2Field.inv c := congrArg (· ⊠ Char2Field.inv c) h
  rw [Char2Field.mul_assoc, Char2Field.mul_inv c hc, Char2Field.mul_one,
      Char2Field.mul_assoc, Char2Field.mul_inv c hc, Char2Field.mul_one] at h1
  exact h1

/-- Theorem 8 (Degree-1 Batching Soundness — Distinct Root Uniqueness):
    If a violated constraint pair `(d0, d1)` satisfies `d0 ⊞ β1 ⊠ d1 = 0` AND `d0 ⊞ β2 ⊠ d1 = 0`
    at two distinct challenges `β1 ≠ β2`, then BOTH `d0 = 0` and `d1 = 0`!
    Equivalently, any nonzero residual `(d0, d1) ≠ (0, 0)` vanishes for AT MOST ONE `β ∈ F`
    (yielding exact `1 / |F|` soundness error per random challenge). -/
theorem linear_batch_two_point_sound {d0 d1 β1 β2 : F}
    (hne : β1 ≠ β2)
    (h1 : d0 ⊞ (β1 ⊠ d1) = 𝟎)
    (h2 : d0 ⊞ (β2 ⊠ d1) = 𝟎) :
    d0 = 𝟎 ∧ d1 = 𝟎 := by
  have he1 : d0 = β1 ⊠ d1 := eq_of_add_eq_zero h1
  have he2 : d0 = β2 ⊠ d1 := eq_of_add_eq_zero h2
  have hdiff : (β1 ⊠ d1) ⊞ (β2 ⊠ d1) = 𝟎 := by
    rw [← he1, ← he2, Char2Field.add_self]
  rw [← right_distrib] at hdiff
  have hβ_nz : β1 ⊞ β2 ≠ 𝟎 := by
    intro hz
    exact hne (eq_of_add_eq_zero hz)
  have hd1 : d1 = 𝟎 := by
    have hmul : d1 ⊠ (β1 ⊞ β2) = 𝟎 ⊠ (β1 ⊞ β2) := by
      rw [Char2Field.mul_comm, hdiff, zero_mul]
    exact mul_right_cancel_nz hβ_nz hmul
  refine ⟨?_, hd1⟩
  rw [he1, hd1, Char2Field.mul_zero]

end SoundnessLemmas

end PohWotsPQ.StarkVerifierSpec

