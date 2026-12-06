import Mathlib

/-!
# Gram matrices and the membrane energy at the matrix level

Machine-checked versions of claims about Eqs. (gram) and (membrane) of
*Learning to Sculpt with Programmable Nematic Membranes*.

## A. Gram matrix of a face, Eq. (gram)

Paper: "`G_i = E_iᵀ E_i` ... so it fixes the shape of the face up to a rigid motion, and
`det G_i = 4 A_i²`, with `A_i` the area of the face."

## B. The membrane bracket, Eq. (membrane)

Paper: the bracket `tr(Ḡ⁻¹ G) + det Ḡ / det G - 3` of Eq. (membrane) "vanishes only for
`G_i = Ḡ_i`". We prove it for symmetric positive-definite `2 × 2` matrices, written by their
entries: `Ḡ = !![a, b; b, c]` with `a > 0` and `ac - b² > 0`, and `G = !![p, q; q, r]` with
`p > 0` and `pr - q² > 0`. By Sylvester's criterion these are exactly the positive-definite
symmetric `2 × 2` matrices.

The proof rests on an exact identity for the mixed discriminant,
`a² (T² - 4 det Ḡ det G) = (a(ar - cp) - 2b(aq - bp))² + 4 det Ḡ (aq - bp)²`,
where `T = cp - 2bq + ar = det Ḡ · tr(Ḡ⁻¹ G)`.
-/

open Matrix

namespace NematicShell

/-! ## A. Gram matrix of a face -/

/-- The `3 × 2` edge matrix `E_i` with the two edge vectors of a face as its columns. -/
def edgeMatrix (e₁ e₂ : Fin 3 → ℝ) : Matrix (Fin 3) (Fin 2) ℝ :=
  Matrix.of fun a j => ![e₁, e₂] j a

/-- The Gram matrix `G_i = E_iᵀ E_i` of Eq. (gram). -/
def gram (e₁ e₂ : Fin 3 → ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  (edgeMatrix e₁ e₂)ᵀ * edgeMatrix e₁ e₂

/-- The area of a face spanned by the edge vectors `e₁`, `e₂`, `|e₁ × e₂| / 2`. -/
noncomputable def faceArea (e₁ e₂ : Fin 3 → ℝ) : ℝ :=
  √(crossProduct e₁ e₂ ⬝ᵥ crossProduct e₁ e₂) / 2

/-- The Gram matrix holds the squared edge lengths and their scalar product. -/
lemma gram_eq (e₁ e₂ : Fin 3 → ℝ) :
    gram e₁ e₂ = !![e₁ ⬝ᵥ e₁, e₁ ⬝ᵥ e₂; e₂ ⬝ᵥ e₁, e₂ ⬝ᵥ e₂] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [gram, edgeMatrix, Matrix.mul_apply, dotProduct, Fin.sum_univ_three, Function.swap]

lemma self_dotProduct_nonneg (v : Fin 3 → ℝ) : 0 ≤ v ⬝ᵥ v := by
  simp only [dotProduct, Fin.sum_univ_three]
  exact add_nonneg (add_nonneg (mul_self_nonneg _) (mul_self_nonneg _)) (mul_self_nonneg _)

/-- `det G_i = 4 A_i²`. -/
lemma det_gram (e₁ e₂ : Fin 3 → ℝ) : (gram e₁ e₂).det = 4 * faceArea e₁ e₂ ^ 2 := by
  rw [gram_eq, det_fin_two_of, faceArea, div_pow, Real.sq_sqrt (self_dotProduct_nonneg _),
    cross_dot_cross]
  ring

/-! ## B. The membrane bracket -/

/-- The bracket of Eq. (membrane) for a rest metric `Ḡ` and a current metric `G`. -/
noncomputable def membraneBracket (Gbar G : Matrix (Fin 2) (Fin 2) ℝ) : ℝ :=
  trace (Gbar⁻¹ * G) + Gbar.det / G.det - 3

/-- The trace term in entries. -/
lemma trace_inv_mul {a b c p q r : ℝ} (hD : a * c - b ^ 2 ≠ 0) :
    trace ((!![a, b; b, c])⁻¹ * !![p, q; q, r]) = (c * p - 2 * b * q + a * r) / (a * c - b ^ 2) := by
  have hD' : a * c - b * b ≠ 0 := by rwa [← sq]
  rw [inv_def, adjugate_fin_two_of, det_fin_two_of, Ring.inverse_eq_inv', trace_fin_two]
  simp [Matrix.mul_apply, Fin.sum_univ_two]
  field_simp
  ring

/-- The scalar core: for `u > 0`, `d > 0` with `u² ≥ 4d`, `u + 1/d - 3 ≥ 0`. -/
lemma bracket_core_nonneg {u d : ℝ} (hu : 0 < u) (hd : 0 < d) (h : 4 * d ≤ u ^ 2) :
    0 ≤ u + 1 / d - 3 := by
  have h1 : 4 / u ^ 2 ≤ 1 / d := by
    rw [div_le_div_iff₀ (by positivity) hd]
    linarith
  have h2 : u + 4 / u ^ 2 - 3 = (u - 2) ^ 2 * (u + 1) / u ^ 2 := by
    field_simp
    ring
  have h3 : 0 ≤ (u - 2) ^ 2 * (u + 1) / u ^ 2 := by positivity
  linarith

/-- ... with equality only at `u = 2`, `d = 1`. -/
lemma bracket_core_eq_zero {u d : ℝ} (hu : 0 < u) (hd : 0 < d) (h : 4 * d ≤ u ^ 2)
    (h0 : u + 1 / d - 3 = 0) : u = 2 ∧ d = 1 := by
  have h1 : 4 / u ^ 2 ≤ 1 / d := by
    rw [div_le_div_iff₀ (by positivity) hd]
    linarith
  have h2 : u + 4 / u ^ 2 - 3 = (u - 2) ^ 2 * (u + 1) / u ^ 2 := by
    field_simp
    ring
  have h3 : 0 ≤ (u - 2) ^ 2 * (u + 1) / u ^ 2 := by positivity
  have h4 : (u - 2) ^ 2 * (u + 1) / u ^ 2 = 0 := by linarith
  have hu2 : u = 2 := by
    have : (u - 2) ^ 2 * (u + 1) = 0 := by
      rcases div_eq_zero_iff.1 h4 with h | h
      · exact h
      · exact absurd h (by positivity)
    rcases mul_eq_zero.1 this with h | h
    · linarith [pow_eq_zero_iff (n := 2) two_ne_zero |>.1 h]
    · linarith
  subst hu2
  refine ⟨rfl, ?_⟩
  have : 1 / d = 1 := by linarith
  rwa [one_div, inv_eq_one] at this

/-- The mixed discriminant identity. -/
lemma mixed_discriminant (a b c p q r : ℝ) :
    a ^ 2 * ((c * p - 2 * b * q + a * r) ^ 2 - 4 * (a * c - b ^ 2) * (p * r - q ^ 2)) =
      (a * (a * r - c * p) - 2 * b * (a * q - b * p)) ^ 2 + 4 * (a * c - b ^ 2) * (a * q - b * p) ^ 2 := by
  ring

/-- `tr(adj Ḡ · G) > 0` for positive-definite `Ḡ`, `G`. -/
lemma mixed_trace_pos {a b c p q r : ℝ} (ha : 0 < a) (hDb : 0 < a * c - b ^ 2) (hp : 0 < p)
    (hD : 0 < p * r - q ^ 2) : 0 < c * p - 2 * b * q + a * r := by
  have hc : 0 < c := by nlinarith [sq_nonneg b]
  have hr : 0 < r := by nlinarith [sq_nonneg q]
  -- `(ar + cp)² ≥ 4 acpr > 4 b²q²`
  have h1 : (2 * b * q) ^ 2 < (a * r + c * p) ^ 2 := by
    have : b ^ 2 * q ^ 2 < (a * c) * (p * r) := by
      have := mul_le_mul_of_nonneg_left (by nlinarith : q ^ 2 ≤ p * r) (sq_nonneg b)
      nlinarith [mul_pos (by linarith : 0 < a * c - b ^ 2) (by nlinarith : 0 < p * r)]
    nlinarith [sq_nonneg (a * r - c * p)]
  have := abs_lt_of_sq_lt_sq h1 (by positivity)
  linarith [le_abs_self (2 * b * q)]

/-- The membrane energy of a face is nonnegative. -/
lemma membraneBracket_nonneg {a b c p q r : ℝ} (ha : 0 < a) (hDb : 0 < a * c - b ^ 2)
    (hp : 0 < p) (hD : 0 < p * r - q ^ 2) :
    0 ≤ membraneBracket !![a, b; b, c] !![p, q; q, r] := by
  have hT := mixed_trace_pos ha hDb hp hD
  have hdisc : 4 * (a * c - b ^ 2) * (p * r - q ^ 2) ≤ (c * p - 2 * b * q + a * r) ^ 2 := by
    have := mixed_discriminant a b c p q r
    have : 0 ≤ a ^ 2 * ((c * p - 2 * b * q + a * r) ^ 2 -
        4 * (a * c - b ^ 2) * (p * r - q ^ 2)) := by rw [this]; positivity
    nlinarith [sq_pos_of_pos ha]
  unfold membraneBracket
  rw [trace_inv_mul hDb.ne', det_fin_two_of, det_fin_two_of, ← sq, ← sq]
  have := bracket_core_nonneg (u := (c * p - 2 * b * q + a * r) / (a * c - b ^ 2))
    (d := (p * r - q ^ 2) / (a * c - b ^ 2)) (by positivity) (by positivity) (by
      rw [div_pow, le_div_iff₀ (by positivity)]
      field_simp
      nlinarith)
  rwa [one_div_div] at this

/-- The membrane energy of a face vanishes only at its rest metric, `G = Ḡ`. -/
theorem membraneBracket_eq_zero_iff {a b c p q r : ℝ} (ha : 0 < a) (hDb : 0 < a * c - b ^ 2)
    (hp : 0 < p) (hD : 0 < p * r - q ^ 2) :
    membraneBracket !![a, b; b, c] !![p, q; q, r] = 0 ↔ !![p, q; q, r] = !![a, b; b, c] := by
  constructor
  · intro h0
    have hT := mixed_trace_pos ha hDb hp hD
    have hdisc : 4 * (a * c - b ^ 2) * (p * r - q ^ 2) ≤ (c * p - 2 * b * q + a * r) ^ 2 := by
      have := mixed_discriminant a b c p q r
      have : 0 ≤ a ^ 2 * ((c * p - 2 * b * q + a * r) ^ 2 -
          4 * (a * c - b ^ 2) * (p * r - q ^ 2)) := by rw [this]; positivity
      nlinarith [sq_pos_of_pos ha]
    unfold membraneBracket at h0
    rw [trace_inv_mul hDb.ne', det_fin_two_of, det_fin_two_of, ← sq, ← sq,
      ← one_div_div (p * r - q ^ 2)] at h0
    obtain ⟨hu, hd⟩ := bracket_core_eq_zero (by positivity) (by positivity) (by
      rw [div_pow, le_div_iff₀ (by positivity)]
      field_simp
      nlinarith) h0
    -- so `T = 2 det Ḡ` and `det G = det Ḡ`: the mixed discriminant vanishes
    rw [div_eq_iff hDb.ne'] at hu
    rw [div_eq_one_iff_eq hDb.ne'] at hd
    have hz : (a * (a * r - c * p) - 2 * b * (a * q - b * p)) ^ 2 +
        4 * (a * c - b ^ 2) * (a * q - b * p) ^ 2 = 0 := by
      rw [← mixed_discriminant, hu, hd]
      ring
    have hy : a * q - b * p = 0 := by
      have : 4 * (a * c - b ^ 2) * (a * q - b * p) ^ 2 = 0 := by
        have h1 := sq_nonneg (a * (a * r - c * p) - 2 * b * (a * q - b * p))
        have h2 : 0 ≤ 4 * (a * c - b ^ 2) * (a * q - b * p) ^ 2 := by positivity
        linarith
      have h4 : 4 * (a * c - b ^ 2) ≠ 0 := by positivity
      exact pow_eq_zero_iff two_ne_zero |>.1 ((mul_eq_zero.1 this).resolve_left h4)
    have hx : a * r - c * p = 0 := by
      have : (a * (a * r - c * p)) ^ 2 = 0 := by
        rw [hy] at hz
        nlinarith [sq_nonneg (a * (a * r - c * p)), sq_nonneg (a * c - b ^ 2)]
      exact (mul_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 this)).resolve_left ha.ne'
    -- so `G = (p/a) Ḡ`, and `det G = det Ḡ` forces `p = a`
    have hpa : p = a := by
      have e : a ^ 2 * (p * r - q ^ 2) = p ^ 2 * (a * c - b ^ 2) := by
        linear_combination p * a * hx - (a * q + b * p) * hy
      rw [hd] at e
      have h2 : a ^ 2 = p ^ 2 := mul_right_cancel₀ hDb.ne' e
      have : (a - p) * (a + p) = 0 := by linear_combination h2
      rcases mul_eq_zero.1 this with h | h <;> linarith
    have hq : q = b :=
      mul_left_cancel₀ ha.ne' (by rw [hpa] at hy; linarith : a * q = a * b)
    have hr : r = c :=
      mul_left_cancel₀ ha.ne' (by rw [hpa] at hx; linarith : a * r = a * c)
    rw [hpa, hq, hr]
  · intro h
    rw [h]
    unfold membraneBracket
    rw [trace_inv_mul hDb.ne', det_fin_two_of]
    have : a * c - b * b ≠ 0 := by nlinarith
    have h' : (c * a - 2 * b * b + a * c) / (a * c - b ^ 2) = 2 := by
      rw [div_eq_iff hDb.ne']
      ring
    rw [h', div_self this]
    norm_num

end NematicShell
