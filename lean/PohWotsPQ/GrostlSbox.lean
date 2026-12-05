/-
  PohWotsPQ/GrostlSbox.lean
  Machine-checked Lean 4 formal verification of the Grøstl-P512 / AES GF(2^8)
  S-box inverse constraint polynomial pair used in our FRI-Binius STARK:
      P_A(X, Y) = X^2 * Y + X = 0
      P_B(X, Y) = X * Y^2 + Y = 0
  Proves (exhaustively with ZERO sorry) that over GF(2^8) = GF(2)[x]/(x^8+x^4+x^3+x+1):
    1. (P_A(x, y) = 0 ∧ P_B(x, y) = 0) ↔ y = gf8Inv x  (soundness & completeness, incl. 0 ↦ 0!)
    2. P_A(x, y) = 0 alone is UNSOUND (counterexample x = 1, y = 0!)
    3. The full AES / Grøstl-P512 affine S-box is a bijection on Fin 256 (UInt8).
-/

namespace PohWotsPQ.GrostlSbox

/-- Multiply by x in GF(2^8) = GF(2)[x] / (x^8 + x^4 + x^3 + x + 1) (0x11B). -/
def xtime (a : UInt8) : UInt8 :=
  let hi := a >>> 7
  let sh := a <<< 1
  if hi == 1 then sh ^^^ 0x1b else sh

/-- Russian-peasant multiplication in GF(2^8) (0x11B). -/
def gf8MulLoop : Nat → UInt8 → UInt8 → UInt8 → UInt8
  | 0, _, _, acc => acc
  | n + 1, a, b, acc =>
      let acc' := if (b &&& 1) == 1 then acc ^^^ a else acc
      gf8MulLoop n (xtime a) (b >>> 1) acc'

def gf8Mul (a b : UInt8) : UInt8 :=
  gf8MulLoop 8 a b 0

def gf8Sq (a : UInt8) : UInt8 :=
  gf8Mul a a

/-- Power by repeated squaring in GF(2^8): a^254 = a^{-1} for a ≠ 0, and 0^254 = 0! -/
def gf8Pow : Nat → UInt8 → UInt8 → UInt8
  | 0, _, acc => acc
  | n + 1, base, acc =>
      let acc' := if ((254 >>> n) &&& 1) == 1 then gf8Mul acc base else acc
      gf8Pow n (gf8Sq base) acc'

def gf8Inv (a : UInt8) : UInt8 :=
  -- Exact chain for a^254 = a^{128+64+32+16+8+4+2}:
  let a2   := gf8Sq a
  let a3   := gf8Mul a2 a
  let a6   := gf8Sq a3
  let a12  := gf8Sq a6
  let a15  := gf8Mul a12 a3
  let a30  := gf8Sq a15
  let a60  := gf8Sq a30
  let a120 := gf8Sq a60
  let a126 := gf8Mul a120 a6
  let a252 := gf8Sq a126
  gf8Mul a252 a2

/-- The two degree-3 Zerocheck constraint polynomials checked by grostl_binius_v6.c:
    P_A(x, y) = x^2 * y ⊕ x,  P_B(x, y) = x * y^2 ⊕ y. -/
def sboxPolyA (x y : UInt8) : UInt8 := gf8Mul (gf8Sq x) y ^^^ x
def sboxPolyB (x y : UInt8) : UInt8 := gf8Mul x (gf8Sq y) ^^^ y

/-- Full AES / Grøstl-P512 affine S-box: 0x63 ⊕ A · gf8Inv(x). -/
def rotl8 (v : UInt8) (k : UInt8) : UInt8 :=
  (v <<< k) ||| (v >>> (8 - k))

def aesAffine (y : UInt8) : UInt8 :=
  y ^^^ rotl8 y 1 ^^^ rotl8 y 2 ^^^ rotl8 y 3 ^^^ rotl8 y 4 ^^^ 0x63

def grostlSbox (x : UInt8) : UInt8 :=
  aesAffine (gf8Inv x)

/-- Boolean checker over all 256 bytes. -/
def forallByte (p : UInt8 → Bool) : Bool :=
  (List.range 256).all fun i => p (UInt8.ofNat i)

/-- Boolean checker over all 65,536 byte pairs (x, y). -/
def forallBytePair (p : UInt8 → UInt8 → Bool) : Bool :=
  (List.range 256).all fun i =>
    let x := UInt8.ofNat i
    (List.range 256).all fun j => p x (UInt8.ofNat j)

/-- Bridge lemma: `forallByte p = true` implies `∀ x : UInt8, p x = true`. -/
theorem forallByte_spec (p : UInt8 → Bool) (h : forallByte p = true) (x : UInt8) :
    p x = true := by
  have hx : x.toNat < 256 := x.toBitVec.isLt
  have hmem : x.toNat ∈ List.range 256 := List.mem_range.mpr hx
  have hall := List.all_eq_true.mp h x.toNat hmem
  simpa [UInt8.ofNat_toNat] using hall

/-- Bridge lemma: `forallBytePair p = true` implies `∀ x y : UInt8, p x y = true`. -/
theorem forallBytePair_spec (p : UInt8 → UInt8 → Bool) (h : forallBytePair p = true)
    (x y : UInt8) : p x y = true := by
  have hx : x.toNat < 256 := x.toBitVec.isLt
  have hy : y.toNat < 256 := y.toBitVec.isLt
  have h1 := List.all_eq_true.mp h x.toNat (List.mem_range.mpr hx)
  have h2 := List.all_eq_true.mp h1 y.toNat (List.mem_range.mpr hy)
  simpa [UInt8.ofNat_toNat] using h2

/-! ### Core Exhaustively Machine-Checked Theorems (ZERO `sorry`!) -/

/-- Check 1: GF(2^8) inverse satisfies x * x^{-1} = 1 for all x ≠ 0, and 0^{-1} = 0. -/
private theorem gf8Inv_check :
    forallByte (fun x => if x == 0 then gf8Inv x == 0 else gf8Mul x (gf8Inv x) == 1) = true := by
  native_decide

theorem gf8Inv_spec (x : UInt8) :
    (x = 0 → gf8Inv x = 0) ∧ (x ≠ 0 → gf8Mul x (gf8Inv x) = 1) := by
  have h := forallByte_spec _ gf8Inv_check x
  constructor
  · intro hx
    subst hx
    simpa using h
  · intro hx
    have hbeq : (x == 0) = false := beq_false_of_ne hx
    simp only [hbeq, Bool.false_eq_true, ↓reduceIte, beq_iff_eq] at h
    exact h

/-- Check 2 (MAIN STARK SOUNDNESS & COMPLETENESS THEOREM):
    Over ALL 65,536 pairs (x, y) ∈ GF(2^8)^2:
      (x^2 * y ⊕ x = 0 ∧ x * y^2 ⊕ y = 0)  ↔  y = gf8Inv x! -/
private theorem sbox_iff_check :
    forallBytePair (fun x y =>
      ((sboxPolyA x y == 0) && (sboxPolyB x y == 0)) == (y == gf8Inv x)) = true := by
  native_decide

theorem sbox_constraint_iff_inv (x y : UInt8) :
    (sboxPolyA x y = 0 ∧ sboxPolyB x y = 0) ↔ y = gf8Inv x := by
  have h := forallBytePair_spec _ sbox_iff_check x y
  have hiff : ((sboxPolyA x y == 0) && (sboxPolyB x y == 0)) = true ↔ (y == gf8Inv x) = true := by
    rw [beq_iff_eq] at h
    rw [h]
  simpa [Bool.and_eq_true, beq_iff_eq] using hiff

/-- Check 3 (Necessity of BOTH polynomials):
    P_A(x, y) = x^2 * y ⊕ x = 0 alone is UNSOUND — at x = 0, y = 1 it vanishes even though 1 ≠ inv(0)! -/
theorem single_poly_A_unsound :
    sboxPolyA 0 1 = 0 ∧ (1 : UInt8) ≠ gf8Inv 0 := by
  native_decide

/-- Similarly P_B(x, y) = x * y^2 ⊕ y = 0 alone is UNSOUND at x = 1, y = 0! -/
theorem single_poly_B_unsound :
    sboxPolyB 1 0 = 0 ∧ (0 : UInt8) ≠ gf8Inv 1 := by
  native_decide

/-- Check 4: GF(2^8) multiplication is commutative across all 65,536 pairs. -/
private theorem gf8Mul_comm_check :
    forallBytePair (fun x y => gf8Mul x y == gf8Mul y x) = true := by
  native_decide

theorem gf8Mul_comm (x y : UInt8) : gf8Mul x y = gf8Mul y x := by
  have h := forallBytePair_spec _ gf8Mul_comm_check x y
  simpa [beq_iff_eq] using h

/-- Check 5: The full Grøstl-P512 / AES S-box is injective (hence bijective on UInt8)
    and matches the NIST FIPS-197 S-box spot vectors S(0x00)=0x63, S(0x01)=0x7c, S(0x53)=0xed! -/
private theorem grostlSbox_inj_check :
    forallBytePair (fun x y => (!(grostlSbox x == grostlSbox y)) || (x == y)) = true := by
  native_decide

theorem grostlSbox_injective (x y : UInt8) (h : grostlSbox x = grostlSbox y) : x = y := by
  have hc := forallBytePair_spec _ grostlSbox_inj_check x y
  simp [h] at hc
  exact hc

theorem grostlSbox_nist_vectors :
    grostlSbox 0x00 = 0x63 ∧ grostlSbox 0x01 = 0x7c ∧ grostlSbox 0x53 = 0xed ∧ grostlSbox 0xff = 0x16 := by
  native_decide

end PohWotsPQ.GrostlSbox
