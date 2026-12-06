import Mathlib

/-!
# The adiabatic lag

Machine-checked version of Eq. (lag) of
*Learning to Sculpt with Programmable Nematic Membranes* and the mode formula that follows it.

Paper: "When the minimum moves slowly compared with the relaxation rates `ρ_k`, the lag is, to
leading adiabatic order, `X - X_m ≃ -K⁻¹ Γ Ẋ_m` ... Its component along the relaxation mode
`Ψ_k` is `Ψ_kᵀ Γ (X - X_m) ≃ Ψ_kᵀ ∇_X ∂_t U / ρ_k²`."

As in `Dynamics.lean`, we work in the inner product of the drag, where the linearized lag
`e = X - X_m` obeys `ė = -A e - Ẋ_m` with `A = Γ⁻¹ K` and lowest rate `ρ`:
`⟨A v, v⟩ ≥ ρ |v|²`. In these coordinates `-K⁻¹ Γ Ẋ_m = -A⁻¹ Ẋ_m`.

## Results

* `relaxation_bound`: for `ẇ = -A w + F(t)` with `|F| ≤ S`,
  `|w(t)| ≤ |w(0)| e^{-ρt} + S/ρ`. With `w(0) = 0` this is Eq. (lagbound).
* `adiabatic_lag`: Eq. (lag) with an error bound. If the shell starts on the branch,
  `|e(t) - (-A⁻¹ Ẋ_m(t))| ≤ |A⁻¹ Ẋ_m(0)| e^{-ρt} + sup|Ẍ_m| / ρ²`.
  The leading term `-A⁻¹ Ẋ_m` is first order in the speed of the minimum, the error second
  order (it involves `Ẍ_m`) after a transient that decays at the rate `ρ`.
* `lag_mode_component`: the mode formula, an exact identity for the leading term.
-/

open Real Set Matrix

namespace NematicShell

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Coercivity bounds the inverse: `|A⁻¹ y| ≤ |y| / ρ`. -/
lemma coercive_inv_le {A : E ≃L[ℝ] E} {ρ : ℝ} (hρ : 0 < ρ)
    (hA : ∀ v, ρ * ‖v‖ ^ 2 ≤ inner ℝ (A v) v) (y : E) : ‖A.symm y‖ ≤ ‖y‖ / ρ := by
  set x := A.symm y with hx
  have hAx : A x = y := by simp [hx]
  rw [le_div_iff₀ hρ]
  have h1 := hA x
  rw [hAx] at h1
  have h2 := real_inner_le_norm y x
  rcases (norm_nonneg x).eq_or_lt with h | h
  · rw [← h, zero_mul]
    exact norm_nonneg y
  · nlinarith

/-- Relaxation with a bounded drive: `|w(t)| ≤ |w(0)| e^{-ρt} + S/ρ`. -/
theorem relaxation_bound {A : E →L[ℝ] E} {ρ S T : ℝ} (hρ : 0 < ρ) (hS : 0 ≤ S)
    (hA : ∀ v, ρ * ‖v‖ ^ 2 ≤ inner ℝ (A v) v) {w F : ℝ → E}
    (hw : ∀ t ∈ Icc 0 T, HasDerivAt w (-A (w t) + F t) t)
    (hF : ∀ t ∈ Icc 0 T, ‖F t‖ ≤ S) :
    ∀ t ∈ Icc 0 T, ‖w t‖ ≤ ‖w 0‖ * exp (-(ρ * t)) + S / ρ := by
  set c := S / ρ with hc
  have hc0 : 0 ≤ c := div_nonneg hS hρ.le
  have hSc : S = ρ * c := by rw [mul_comm]; exact (div_eq_iff hρ.ne').1 hc.symm
  set w0 := ‖w 0‖ with hw0
  -- the comparison function `g`, which solves `ġ = S - ρ g`
  set g : ℝ → ℝ := fun t => w0 * exp (-(ρ * t)) + c with hg
  have hgc : ∀ t, c ≤ g t := fun t => by
    have := exp_pos (-(ρ * t))
    have := norm_nonneg (w 0)
    simp only [hg]
    nlinarith
  have hgd : ∀ t, HasDerivAt g (S - ρ * g t) t := by
    intro t
    have := ((((hasDerivAt_id' t).const_mul ρ).neg).exp.const_mul w0).add_const c
    refine this.congr_deriv ?_
    simp only [hg, Pi.neg_apply]
    rw [hSc]
    ring
  set f : ℝ → ℝ := fun t => ‖w t‖ ^ 2 with hfdef
  set f' : ℝ → ℝ := fun t => 2 * inner ℝ (w t) (-A (w t) + F t) with hf'def
  have hfd : ∀ t ∈ Icc 0 T, HasDerivAt f (f' t) t := fun t ht => (hw t ht).norm_sq
  -- `|w|²` stays below `g² + ε`: on that boundary it falls faster than `g²`
  have hbound : ∀ ε > 0, ∀ t ∈ Icc 0 T, f t ≤ g t ^ 2 + ε := by
    intro ε hε
    refine image_le_of_deriv_right_lt_deriv_boundary (f' := f') (B := fun t => g t ^ 2 + ε)
      (B' := fun t => 2 * g t * (S - ρ * g t))
      (fun t ht => (hfd t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hfd t (Ico_subset_Icc_self ht)).hasDerivWithinAt) ?_ ?_ ?_
    · show ‖w 0‖ ^ 2 ≤ g 0 ^ 2 + ε
      have : g 0 = w0 + c := by simp [hg]
      rw [this]
      nlinarith [norm_nonneg (w 0)]
    · intro t
      refine (((hgd t).pow 2).add_const ε).congr_deriv ?_
      simp
    · intro t ht hft
      have htI := Ico_subset_Icc_self ht
      set n := ‖w t‖ with hn
      have hn2 : n ^ 2 = g t ^ 2 + ε := hft
      have hgc' := hgc t
      have hgn : g t < n := by
        by_contra h
        push Not at h
        nlinarith [norm_nonneg (w t)]
      have h1 : ρ * n ^ 2 ≤ inner ℝ (w t) (A (w t)) := by
        rw [real_inner_comm]
        exact hA (w t)
      have h2 : inner ℝ (w t) (F t) ≤ n * S := by
        have := real_inner_le_norm (w t) (F t)
        have := mul_le_mul_of_nonneg_left (hF t htI) (norm_nonneg (w t))
        linarith
      have h3 : 0 < ρ * (n + g t) - S := by
        rw [hSc]
        nlinarith
      show 2 * inner ℝ (w t) (-A (w t) + F t) < 2 * g t * (S - ρ * g t)
      rw [inner_add_right, inner_neg_right]
      nlinarith [mul_pos (sub_pos.2 hgn) h3]
  intro t ht
  have hsq : ‖w t‖ ^ 2 ≤ g t ^ 2 := le_of_forall_pos_le_add fun ε hε => hbound ε hε t ht
  have hg0 : 0 ≤ g t := hc0.trans (hgc t)
  have : ‖w t‖ ≤ g t := by nlinarith [norm_nonneg (w t)]
  simpa [hg, hc] using this

/-- **Eq. (lag).** A shell that starts on the branch lags behind the moving minimum by
`-A⁻¹ Ẋ_m` (the paper's `-K⁻¹ Γ Ẋ_m`), up to a transient that decays at the lowest rate and
an error of order `sup |Ẍ_m| / ρ²`. -/
theorem adiabatic_lag {A : E ≃L[ℝ] E} {ρ S T : ℝ} (hρ : 0 < ρ) (hS : 0 ≤ S)
    (hA : ∀ v, ρ * ‖v‖ ^ 2 ≤ inner ℝ (A v) v) {e m m' : ℝ → E}
    (he : ∀ t ∈ Icc 0 T, HasDerivAt e (-A (e t) - m t) t)
    (hm : ∀ t ∈ Icc 0 T, HasDerivAt m (m' t) t) (hm' : ∀ t ∈ Icc 0 T, ‖m' t‖ ≤ S)
    (h0 : e 0 = 0) :
    ∀ t ∈ Icc 0 T,
      ‖e t - -A.symm (m t)‖ ≤ ‖A.symm (m 0)‖ * exp (-(ρ * t)) + S / ρ ^ 2 := by
  set w : ℝ → E := fun t => e t + A.symm (m t) with hwdef
  have hwd : ∀ t ∈ Icc 0 T,
      HasDerivAt w (-(A : E →L[ℝ] E) (w t) + A.symm (m' t)) t := by
    intro t ht
    have h1 := (A.symm : E →L[ℝ] E).hasFDerivAt.comp_hasDerivAt t (hm t ht)
    refine ((he t ht).add h1).congr_deriv ?_
    simp only [hwdef, ContinuousLinearEquiv.coe_coe, map_add,
      ContinuousLinearEquiv.apply_symm_apply]
    abel
  have hb := relaxation_bound (A := (A : E →L[ℝ] E)) (S := S / ρ) hρ (div_nonneg hS hρ.le)
    hA hwd fun t ht =>
      (coercive_inv_le hρ hA _).trans (div_le_div_of_nonneg_right (hm' t ht) hρ.le)
  intro t ht
  have h := hb t ht
  simp only [hwdef, h0, zero_add] at h
  rw [sub_neg_eq_add, show S / ρ ^ 2 = S / ρ / ρ by ring]
  exact h

/-- **The mode formula.** With `K` and `Γ` symmetric, `K` invertible, and a relaxation mode
`K Ψ = ρ Γ Ψ` with `ρ ≠ 0`, the component along `Ψ` of the leading lag
`-K⁻¹ Γ Ẋ_m = K⁻¹ Γ K⁻¹ b`, where `Ẋ_m = -K⁻¹ b` and `b = ∇_X ∂_t U`, is `Ψᵀ b / ρ²`. -/
lemma lag_mode_component {n : Type*} [Fintype n] [DecidableEq n] {K Γ : Matrix n n ℝ}
    (hK : Kᵀ = K) (hΓ : Γᵀ = Γ) (hKu : IsUnit K.det) {Ψ b : n → ℝ} {ρ : ℝ} (hρ : ρ ≠ 0)
    (hmode : K *ᵥ Ψ = ρ • (Γ *ᵥ Ψ)) :
    Ψ ⬝ᵥ (Γ *ᵥ (K⁻¹ *ᵥ (Γ *ᵥ (K⁻¹ *ᵥ b)))) = (Ψ ⬝ᵥ b) / ρ ^ 2 := by
  have hKinv : (K⁻¹)ᵀ = K⁻¹ := by rw [transpose_nonsing_inv, hK]
  -- `K⁻¹ Γ Ψ = Ψ / ρ`
  have hΓΨ : K⁻¹ *ᵥ (Γ *ᵥ Ψ) = ρ⁻¹ • Ψ := by
    have : Γ *ᵥ Ψ = ρ⁻¹ • (K *ᵥ Ψ) := by
      rw [hmode, smul_smul, inv_mul_cancel₀ hρ, one_smul]
    rw [this, mulVec_smul, mulVec_mulVec, nonsing_inv_mul _ hKu, one_mulVec]
  -- so `Ψᵀ Γ K⁻¹ y = Ψᵀ y / ρ` for every `y`
  have key : ∀ y, Ψ ⬝ᵥ (Γ *ᵥ (K⁻¹ *ᵥ y)) = ρ⁻¹ * (Ψ ⬝ᵥ y) := by
    intro y
    rw [dotProduct_mulVec, ← mulVec_transpose, hΓ, dotProduct_mulVec, ← mulVec_transpose,
      hKinv, hΓΨ, smul_dotProduct, smul_eq_mul]
  rw [key, key]
  field_simp

end NematicShell
