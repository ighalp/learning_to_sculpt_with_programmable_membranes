import Mathlib

/-!
# Dynamics of retrieval: energy balance, moving minimum and lag

Machine-checked versions of Sec. 2.7 (dynamics, stability and access) of
*Learning to Sculpt with Programmable Nematic Membranes*.

The space of shapes is a real inner product space `E` (the paper's `ℝ^{3N}`), and the driving
potential is `U : E × ℝ → ℝ`, `U(X, t) = H(X; a(t))` (Eq. (drivingU)). Its derivative at a
point is a continuous linear map `L` on `E × ℝ`: `L (v, 0)` is the derivative along the shape
direction `v`, given by the gradient `∇_X U`, and `L (0, 1) = ∂_t U` is the power supplied by
the cooling.

## A. Energy balance, Eqs. (dUdt) and (ebalance)
## B. The moving minimum, Eq. (movingmin)
## C. The lag bound, Eq. (lagbound)

Not covered: the existence of the branch `X_m(t)` (the implicit function theorem is cited by
the paper and is in Mathlib, but not applied here), the adiabatic expansion of Eq. (lag), and
the stochastic part (Eqs. (langevin) to (jumpmap)).
-/

open Real Set Filter Topology

namespace NematicShell

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-! ## A. Energy balance -/

/-- Eq. (dUdt): along `Γ Ẋ = -∇_X U`, `d/dt U(X(t), t) = ∂_t U - Ẋᵀ Γ Ẋ`. -/
lemma hasDerivAt_drivingPotential (U : E × ℝ → ℝ) (L : E × ℝ →L[ℝ] ℝ) (g : E) (Ut : ℝ)
    (Γ : E →L[ℝ] E) (X : ℝ → E) (X' : E) (t : ℝ) (hU : HasFDerivAt U L (X t, t))
    (hgrad : ∀ v, L (v, 0) = inner ℝ g v) (ht : L (0, 1) = Ut) (hX : HasDerivAt X X' t)
    (hflow : Γ X' = -g) :
    HasDerivAt (fun s => U (X s, s)) (Ut - inner ℝ (Γ X') X') t := by
  have hp : HasDerivAt (fun s => (X s, s)) (X', 1) t := hX.prodMk (hasDerivAt_id' t)
  refine (HasFDerivAt.comp_hasDerivAt (f := fun s => (X s, s)) t hU hp).congr_deriv ?_
  have : ((X', 1) : E × ℝ) = (X', 0) + (0, 1) := by simp
  rw [this, map_add, hgrad, ht, hflow, inner_neg_left]
  ring

/-- With the activation held fixed (`∂_t U = 0`) and a positive drag, the energy never
increases. -/
lemma drivingPotential_deriv_nonpos (Γ : E →L[ℝ] E) (hΓ : ∀ v, 0 ≤ inner ℝ (Γ v) v)
    (X' : E) : (0 : ℝ) - inner ℝ (Γ X') X' ≤ 0 := by
  linarith [hΓ X']

/-- Eq. (ebalance): integrating Eq. (dUdt) from the oven, the change of the driving potential
is the work of the cooling `W_p` minus the dissipated energy `Q_d ≥ 0`. Here `f(s)` stands
for `U(X(s), s)`, `w(s)` for `∂_t U` and `q(s)` for `Ẋᵀ Γ Ẋ`. -/
lemma energy_balance {f w q : ℝ → ℝ} {t : ℝ} (ht : 0 ≤ t)
    (hf : ∀ s ∈ uIcc 0 t, HasDerivAt f (w s - q s) s) (hw : Continuous w) (hq : Continuous q)
    (hq0 : ∀ s, 0 ≤ q s) :
    f t - f 0 = (∫ s in (0 : ℝ)..t, w s) - (∫ s in (0 : ℝ)..t, q s) ∧
      0 ≤ ∫ s in (0 : ℝ)..t, q s := by
  refine ⟨?_, intervalIntegral.integral_nonneg ht fun s _ => hq0 s⟩
  rw [← intervalIntegral.integral_sub (hw.intervalIntegrable _ _) (hq.intervalIntegrable _ _)]
  exact (intervalIntegral.integral_eq_sub_of_hasDerivAt hf
    ((hw.sub hq).intervalIntegrable _ _)).symm

/-- "The shell starts at `U = 0`, and for a design without prestress it ends at `U = 0` as
well, so all the work of the cooling is dissipated, `W_p = Q_d`." -/
lemma work_eq_dissipation {f w q : ℝ → ℝ} {t : ℝ} (ht : 0 ≤ t)
    (hf : ∀ s ∈ uIcc 0 t, HasDerivAt f (w s - q s) s) (hw : Continuous w) (hq : Continuous q)
    (hq0 : ∀ s, 0 ≤ q s) (h0 : f 0 = 0) (h1 : f t = 0) :
    (∫ s in (0 : ℝ)..t, w s) = ∫ s in (0 : ℝ)..t, q s := by
  have := (energy_balance ht hf hw hq hq0).1
  rw [h0, h1] at this
  linarith

/-! ## B. The moving minimum -/

/-- Differentiating the stationarity condition `∇_X U(X_m(t), t) = 0` along a differentiable
branch: `K Ẋ_m + ∇_X ∂_t U = 0`. Here `F(X, t) = ∇_X U(X, t)` and `L` is its derivative, so
`L (v, 0) = K v` with the Hessian `K` and `L (0, 1) = ∇_X ∂_t U`. -/
lemma movingMin_identity (F : E × ℝ → E) (L : E × ℝ →L[ℝ] E) (Xm : ℝ → E) (V : E) (t : ℝ)
    (hF : HasFDerivAt F L (Xm t, t)) (hXm : HasDerivAt Xm V t)
    (hstat : ∀ s, F (Xm s, s) = 0) : L (V, 0) + L (0, 1) = 0 := by
  have hp : HasDerivAt (fun s => (Xm s, s)) (V, 1) t := hXm.prodMk (hasDerivAt_id' t)
  have h1 := HasFDerivAt.comp_hasDerivAt (f := fun s => (Xm s, s)) t hF hp
  have h2 : HasDerivAt (F ∘ fun s => (Xm s, s)) 0 t := by
    have : (F ∘ fun s => (Xm s, s)) = fun _ => 0 := funext fun s => hstat s
    rw [this]
    exact hasDerivAt_const t 0
  rw [← map_add, show ((V, 0) : E × ℝ) + (0, 1) = (V, 1) by simp]
  exact h1.unique h2

/-- Eq. (movingmin): where the Hessian `K` is invertible,
`Ẋ_m = -K⁻¹ ∇_X ∂_t U`. -/
theorem movingMin_velocity (F : E × ℝ → E) (L : E × ℝ →L[ℝ] E) (K : E ≃L[ℝ] E) (Xm : ℝ → E)
    (V : E) (t : ℝ) (hF : HasFDerivAt F L (Xm t, t)) (hK : ∀ v, K v = L (v, 0))
    (hXm : HasDerivAt Xm V t) (hstat : ∀ s, F (Xm s, s) = 0) :
    V = -K.symm (L (0, 1)) := by
  have h := movingMin_identity F L Xm V t hF hXm hstat
  rw [← hK, add_eq_zero_iff_eq_neg] at h
  rw [← map_neg, ← h, ContinuousLinearEquiv.symm_apply_apply]

/-- The one-dimensional form, `ẋ_m = -U_xt / U_xx`. -/
lemma movingMin_velocity_one_dim (F : ℝ × ℝ → ℝ) (L : ℝ × ℝ →L[ℝ] ℝ) (xm : ℝ → ℝ)
    (v t Uxx Uxt : ℝ) (hF : HasFDerivAt F L (xm t, t)) (hxx : ∀ w, L (w, 0) = Uxx * w)
    (hxt : L (0, 1) = Uxt) (hUxx : Uxx ≠ 0) (hxm : HasDerivAt xm v t)
    (hstat : ∀ s, F (xm s, s) = 0) : v = -Uxt / Uxx := by
  have h := movingMin_identity F L xm v t hF hxm hstat
  rw [hxx, hxt] at h
  field_simp
  linarith

/-- "Along the branch the stationarity condition also gives `d/dt U(X_m, t) = ∂_t U`." -/
lemma hasDerivAt_potential_along_branch (U : E × ℝ → ℝ) (L : E × ℝ →L[ℝ] ℝ) (Xm : ℝ → E)
    (V : E) (t : ℝ) (hU : HasFDerivAt U L (Xm t, t)) (hstat : ∀ v, L (v, 0) = 0)
    (hXm : HasDerivAt Xm V t) : HasDerivAt (fun s => U (Xm s, s)) (L (0, 1)) t := by
  have hp : HasDerivAt (fun s => (Xm s, s)) (V, 1) t := hXm.prodMk (hasDerivAt_id' t)
  refine (HasFDerivAt.comp_hasDerivAt (f := fun s => (Xm s, s)) t hU hp).congr_deriv ?_
  rw [show ((V, 1) : E × ℝ) = (V, 0) + (0, 1) by simp, map_add, hstat, zero_add]

/-! ## C. The lag bound

Work in the inner product of the drag, `⟨u, v⟩_Γ = uᵀ Γ v`, which is the inner product of
`E` here. Linearized about the branch, the lag `e = X - X_m` obeys
`ė = -A e - Ẋ_m` with `A = Γ⁻¹ K`, self-adjoint in this inner product with lowest rate
`ρ_min`: `⟨A v, v⟩ ≥ ρ_min |v|²` (rigid motions removed from `E`). The shell starts at the
minimum, `e(0) = 0`. Then `|X - X_m|_Γ ≤ sup_{s ≤ t} |Ẋ_m(s)|_Γ / ρ_min`. -/

/-- Eq. (lagbound). -/
theorem lag_bound {A : E →L[ℝ] E} {ρ S T : ℝ} (hρ : 0 < ρ) (hS : 0 ≤ S)
    (hA : ∀ v, ρ * ‖v‖ ^ 2 ≤ inner ℝ (A v) v) {e m : ℝ → E}
    (he : ∀ t ∈ Icc 0 T, HasDerivAt e (-A (e t) - m t) t)
    (hm : ∀ t ∈ Icc 0 T, ‖m t‖ ≤ S) (h0 : e 0 = 0) :
    ∀ t ∈ Icc 0 T, ‖e t‖ ≤ S / ρ := by
  set c := S / ρ with hc
  have hc0 : 0 ≤ c := div_nonneg hS hρ.le
  set f : ℝ → ℝ := fun t => ‖e t‖ ^ 2 with hfdef
  set f' : ℝ → ℝ := fun t => 2 * inner ℝ (e t) (-A (e t) - m t) with hf'def
  have hfd : ∀ t ∈ Icc 0 T, HasDerivAt f (f' t) t := fun t ht => (he t ht).norm_sq
  -- where `|e|² ≥ c² + ε` the squared lag decreases
  have hdec : ∀ ε > 0, ∀ t ∈ Ico 0 T, f t = c ^ 2 + ε → f' t < 0 := by
    intro ε hε t ht hft
    have htI : t ∈ Icc 0 T := Ico_subset_Icc_self ht
    set n := ‖e t‖ with hn
    have hn2 : n ^ 2 = c ^ 2 + ε := hft
    have hnc : c < n := by
      by_contra h
      push Not at h
      nlinarith [norm_nonneg (e t)]
    have hn0 : 0 < n := lt_of_le_of_lt hc0 hnc
    have h1 : ρ * n ^ 2 ≤ inner ℝ (e t) (A (e t)) := by
      rw [real_inner_comm]
      exact hA (e t)
    have h2 : -inner ℝ (e t) (m t) ≤ n * S := by
      have := abs_real_inner_le_norm (e t) (m t)
      have := mul_le_mul_of_nonneg_left (hm t htI) (norm_nonneg (e t))
      linarith [neg_abs_le (inner ℝ (e t) (m t))]
    have h3 : S < ρ * n := by
      rw [hc, div_lt_iff₀ hρ] at hnc
      linarith
    simp only [hf'def, inner_sub_right, inner_neg_right]
    nlinarith
  have hbound : ∀ ε > 0, ∀ t ∈ Icc 0 T, f t ≤ c ^ 2 + ε := by
    intro ε hε
    refine image_le_of_deriv_right_lt_deriv_boundary (f' := f') (B := fun _ => c ^ 2 + ε)
      (B' := fun _ => 0)
      (fun t ht => (hfd t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hfd t (Ico_subset_Icc_self ht)).hasDerivWithinAt) ?_
      (fun _ => hasDerivAt_const _ _) (hdec ε hε)
    show ‖e 0‖ ^ 2 ≤ c ^ 2 + ε
    rw [h0, norm_zero]
    nlinarith [sq_nonneg c]
  intro t ht
  have hsq : ‖e t‖ ^ 2 ≤ c ^ 2 :=
    le_of_forall_pos_le_add fun ε hε => hbound ε hε t ht
  by_contra h
  push Not at h
  nlinarith [norm_nonneg (e t)]

end NematicShell
