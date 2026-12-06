import NematicShell.Dynamics
import Physlib.StatisticalMechanics.CanonicalEnsemble.Finite

/-!
# Noise, escape and occupations

Machine-checked versions of the exact statements in Eqs. (langevin) to (jumpmap) of
*Learning to Sculpt with Programmable Nematic Membranes*.

## Results

* `gibbs_zero_current`, Eq. (langevin): for a frozen potential the density `e^{-U/Θ}` has
  zero probability current, `Θ ∇ρ + ρ ∇U = 0`, so it is stationary for the Langevin dynamics.
* `hasDerivAt_barrier`, Eq. (barrierIJ): the barrier changes at the rate
  `∂_t U|_{X_s} - ∂_t U|_{X_I}`, "since the stationarity condition holds at a saddle as at a
  minimum".
* `survival_ode` and `survival_activation`, Eq. (survival): `P_stay` solves
  `Ṗ = -k_I P` exactly when `P = exp(-∫_{a_0}^{a} k_I / ȧ da')`.
* `master_conserves`, Eq. (master): the master equation conserves total probability.
* `kramers_detailed_balance` and `kramers_weights_stationary`: with the Eyring-Kramers rates of
  Eq. (kramers), the weights `e^{-U_I/Θ} (det K_I)^{-1/2}` named in the paper satisfy detailed
  balance, so they are a stationary solution of the master equation.
* `jump_conserves`, `jump_nonneg`, Eq. (jumpmap): the jump map keeps occupations a
  probability distribution.
* `wellEnsemble_probability_stationary`: the same weights, written as the Boltzmann
  probabilities of a finite canonical ensemble of Physlib (`CanonicalEnsemble`) whose states are
  the wells, with free energies `U_I + (Θ/2) ln det K_I` at the temperature with `k_B T = Θ`.
* `thermal_energy_ratio`: `k_B T / (μ h_p L²) ≈ 1.6 × 10⁻²¹` at 25 °C for a unit of 2.5 J,
  with the value of `k_B` taken from Physlib (`boltzmannConstant`).

Not covered: the Eyring-Kramers formula itself, an asymptotic result of large-deviation
theory, and convergence of the master equation to its stationary state.
-/

open Real Finset

namespace NematicShell

/-! ## A. The Gibbs density -/

section Gibbs

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- `ρ = e^{-U/Θ}` has derivative `D` with `Θ D + ρ ∇U = 0`: zero probability current. -/
lemma gibbs_zero_current (U : E → ℝ) (L : E →L[ℝ] ℝ) (x : E) {Θ : ℝ} (hΘ : Θ ≠ 0)
    (hU : HasFDerivAt U L x) :
    ∃ D : E →L[ℝ] ℝ, HasFDerivAt (fun y => exp (-U y / Θ)) D x ∧
      Θ • D + exp (-U x / Θ) • L = 0 := by
  refine ⟨exp (-U x / Θ) • ((-Θ⁻¹) • L), ?_, ?_⟩
  · have hfun : (fun y => exp (-U y / Θ)) = fun y => exp (-Θ⁻¹ * U y) := by
      funext y
      congr 1
      ring
    rw [hfun]
    refine (hU.const_mul (-Θ⁻¹)).exp.congr_fderiv ?_
    congr 2
    ring
  · ext v
    simp only [add_apply, FunLike.coe_smul, Pi.smul_apply, smul_eq_mul, zero_apply]
    field_simp
    ring

end Gibbs

/-! ## B. The barrier between two wells -/

section Barrier

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Along a branch of minima `X_I(t)` and a branch of saddles `X_s(t)`, both stationary, the
barrier `ΔU = U(X_s, t) - U(X_I, t)` changes at the rate `∂_t U|_{X_s} - ∂_t U|_{X_I}`. -/
lemma hasDerivAt_barrier (U : E × ℝ → ℝ) (LI Ls : E × ℝ →L[ℝ] ℝ) (XI Xs : ℝ → E)
    (VI Vs : E) (t : ℝ) (hUI : HasFDerivAt U LI (XI t, t)) (hUs : HasFDerivAt U Ls (Xs t, t))
    (hstatI : ∀ v, LI (v, 0) = 0) (hstats : ∀ v, Ls (v, 0) = 0)
    (hXI : HasDerivAt XI VI t) (hXs : HasDerivAt Xs Vs t) :
    HasDerivAt (fun s => U (Xs s, s) - U (XI s, s)) (Ls (0, 1) - LI (0, 1)) t :=
  (hasDerivAt_potential_along_branch U Ls Xs Vs t hUs hstats hXs).sub
    (hasDerivAt_potential_along_branch U LI XI VI t hUI hstatI hXI)

end Barrier

/-! ## C. Survival in a well, Eq. (survival) -/

/-- `Ṗ = -k P` gives `P(t) = P(0) exp(-∫₀ᵗ k)`. -/
lemma survival_ode {P k : ℝ → ℝ} (hk : Continuous k) (hP : ∀ t, HasDerivAt P (-k t * P t) t)
    (t : ℝ) : P t = P 0 * exp (-∫ s in (0 : ℝ)..t, k s) := by
  set I : ℝ → ℝ := fun u => ∫ s in (0 : ℝ)..u, k s with hI
  have hId : ∀ u, HasDerivAt I (k u) u := fun u => (hk.integral_hasStrictDerivAt 0 u).hasDerivAt
  -- `Q = P e^{I}` is constant
  set Q : ℝ → ℝ := fun u => P u * exp (I u) with hQ
  have hQd : ∀ u, HasDerivAt Q 0 u := by
    intro u
    refine ((hP u).mul (hId u).exp).congr_deriv ?_
    ring
  have hconst : Q t = Q 0 :=
    is_const_of_deriv_eq_zero (fun u => (hQd u).differentiableAt) (fun u => (hQd u).deriv) t 0
  have hI0 : I 0 = 0 := by simp [hI]
  simp only [hQ, hI0, exp_zero, mul_one] at hconst
  rw [← hconst, mul_assoc, ← exp_add]
  simp [hI]

/-- With the activation `a(t)` rising at the rate `ȧ = r(a)`, the integral over time becomes
the integral over the activation in Eq. (survival): `∫ k_I(a(s)) ds = ∫ k_I(a) / ȧ(a) da`. -/
lemma survival_activation {a r k : ℝ → ℝ} (t : ℝ) (ha : ∀ s, HasDerivAt a (r (a s)) s)
    (hr : Continuous r) (hr0 : ∀ x, r x ≠ 0) (hk : Continuous k) :
    ∫ s in (0 : ℝ)..t, k (a s) = ∫ x in a 0..a t, k x / r x := by
  have hac : Continuous a := continuous_iff_continuousAt.2 fun s => (ha s).continuousAt
  have := intervalIntegral.integral_comp_mul_deriv (a := 0) (b := t) (f := a)
    (f' := fun s => r (a s)) (g := fun x => k x / r x) (fun s _ => ha s)
    (hr.comp hac).continuousOn (hk.div hr hr0)
  rw [← this]
  congr 1
  funext s
  simp only [Function.comp_apply]
  field_simp [hr0 (a s)]

/-! ## D. The master equation, Eq. (master) -/

section Master

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The right side of Eq. (master): `ṗ_I = ∑_{J ≠ I} (k_JI p_J - k_IJ p_I)`. -/
def masterRHS (k : ι → ι → ℝ) (p : ι → ℝ) (I : ι) : ℝ :=
  ∑ J ∈ univ.erase I, (k J I * p J - k I J * p I)

lemma masterRHS_eq_sum (k : ι → ι → ℝ) (p : ι → ℝ) (I : ι) :
    masterRHS k p I = ∑ J, (k J I * p J - k I J * p I) :=
  sum_erase _ (by ring)

/-- The master equation conserves total probability. -/
lemma master_conserves (k : ι → ι → ℝ) (p : ι → ℝ) : ∑ I, masterRHS k p I = 0 := by
  simp only [masterRHS_eq_sum, sum_sub_distrib]
  rw [sum_comm]
  exact sub_self _

/-- Detailed balance makes a distribution stationary. -/
lemma detailed_balance_stationary {k : ι → ι → ℝ} {w : ι → ℝ}
    (hdb : ∀ I J, w I * k I J = w J * k J I) (I : ι) : masterRHS k w I = 0 := by
  rw [masterRHS_eq_sum]
  exact sum_eq_zero fun J _ => by linarith [hdb I J]

/-- The Eyring-Kramers rate of Eq. (kramers) from well `I` to well `J` over the saddle between
them, with saddle rate `ρ_s`, saddle Hessian determinant `D_s` and saddle energy `U_s`. -/
noncomputable def kramersRate (ρs Ds Us : ι → ι → ℝ) (DK U : ι → ℝ) (Θ : ℝ) (I J : ι) : ℝ :=
  |ρs I J| / (2 * π) * √(DK I / |Ds I J|) * exp (-(Us I J - U I) / Θ)

/-- The equilibrium weight `e^{-U_I/Θ} (det K_I)^{-1/2}` named in the paper. -/
noncomputable def gibbsWeight (DK U : ι → ℝ) (Θ : ℝ) (I : ι) : ℝ :=
  exp (-U I / Θ) / √(DK I)

omit [Fintype ι] [DecidableEq ι] in
lemma weight_mul_kramersRate (ρs Ds Us : ι → ι → ℝ) {DK : ι → ℝ} (U : ι → ℝ) (Θ : ℝ)
    (hDK : ∀ I, 0 < DK I) (I J : ι) :
    gibbsWeight DK U Θ I * kramersRate ρs Ds Us DK U Θ I J =
      |ρs I J| / (2 * π) / √|Ds I J| * exp (-Us I J / Θ) := by
  have hs : 0 < √(DK I) := sqrt_pos.2 (hDK I)
  have e : exp (-U I / Θ) * exp (-(Us I J - U I) / Θ) = exp (-Us I J / Θ) := by
    rw [← exp_add]
    congr 1
    ring
  unfold gibbsWeight kramersRate
  rw [sqrt_div (hDK I).le, ← e]
  field_simp

omit [Fintype ι] [DecidableEq ι] in
/-- The weights satisfy detailed balance with the Kramers rates when the saddle between `I`
and `J` is the saddle between `J` and `I`. -/
theorem kramers_detailed_balance {ρs Ds Us : ι → ι → ℝ} {DK : ι → ℝ} (U : ι → ℝ) (Θ : ℝ)
    (hρ : ∀ I J, ρs I J = ρs J I) (hD : ∀ I J, Ds I J = Ds J I) (hU : ∀ I J, Us I J = Us J I)
    (hDK : ∀ I, 0 < DK I) (I J : ι) :
    gibbsWeight DK U Θ I * kramersRate ρs Ds Us DK U Θ I J =
      gibbsWeight DK U Θ J * kramersRate ρs Ds Us DK U Θ J I := by
  rw [weight_mul_kramersRate _ _ _ _ _ hDK, weight_mul_kramersRate _ _ _ _ _ hDK, hρ, hD, hU]

/-- "Many hops bring the occupations of Eq. (master) to the equilibrium weights
`e^{-U_I/Θ} (det K_I)^{-1/2}`": these weights are stationary. -/
theorem kramers_weights_stationary {ρs Ds Us : ι → ι → ℝ} {DK : ι → ℝ} (U : ι → ℝ) (Θ : ℝ)
    (hρ : ∀ I J, ρs I J = ρs J I) (hD : ∀ I J, Ds I J = Ds J I) (hU : ∀ I J, Us I J = Us J I)
    (hDK : ∀ I, 0 < DK I) (I : ι) :
    masterRHS (kramersRate ρs Ds Us DK U Θ) (gibbsWeight DK U Θ) I = 0 :=
  detailed_balance_stationary (kramers_detailed_balance U Θ hρ hD hU hDK) I

/-! ## E. The jump map, Eq. (jumpmap) -/

omit [DecidableEq ι] in
/-- If every row of the landing fractions sums to one, the jump map conserves probability. -/
lemma jump_conserves (tr : ι → ι → ℝ) (hrow : ∀ I, ∑ J, tr I J = 1) (p : ι → ℝ) :
    ∑ J, ∑ I, tr I J * p I = ∑ I, p I := by
  rw [sum_comm]
  simp [← sum_mul, hrow]

omit [DecidableEq ι] in
/-- ... and keeps occupations nonnegative. -/
lemma jump_nonneg {tr : ι → ι → ℝ} (htr : ∀ I J, 0 ≤ tr I J) {p : ι → ℝ} (hp : ∀ I, 0 ≤ p I)
    (J : ι) : 0 ≤ ∑ I, tr I J * p I :=
  sum_nonneg fun I _ => mul_nonneg (htr I J) (hp I)

end Master

/-! ## F. The wells as a canonical ensemble

The weights `e^{-U_I/Θ} (det K_I)^{-1/2}` are the Boltzmann factors `e^{-F_I/Θ}` of the free
energies `F_I = U_I + (Θ/2) ln det K_I` of the wells, the second term being the entropy of the
harmonic fluctuations within a well. We state this with the canonical ensemble of Physlib: its
microstates are the wells, and its temperature `T` is the one with `k_B T = Θ`. -/

section Canonical

open CanonicalEnsemble Temperature

variable {ι : Type} [Fintype ι] [DecidableEq ι] [MeasurableSpace ι] [MeasurableSingletonClass ι]

/-- The canonical ensemble whose microstates are the wells, with free energies
`U_I + (Θ/2) ln det K_I`. -/
noncomputable def wellEnsemble (U DK : ι → ℝ) (Θ : ℝ) : CanonicalEnsemble ι where
  energy I := U I + Θ / 2 * log (DK I)
  dof := 0
  energy_measurable := .of_discrete
  μ := MeasureTheory.Measure.count

instance (U DK : ι → ℝ) (Θ : ℝ) : IsFinite (wellEnsemble U DK Θ) where
  μ_eq_count := rfl
  dof_eq_zero := rfl
  phase_space_unit_eq_one := rfl

/-- The temperature with `k_B T = Θ`. -/
noncomputable def noiseTemperature (kB : BoltzmannConstant) (Θ : ℝ) : Temperature :=
  ofβ kB (1 / Θ).toNNReal

lemma β_noiseTemperature (kB : BoltzmannConstant) {Θ : ℝ} (hΘ : 0 < Θ) :
    (β kB (noiseTemperature kB Θ) : ℝ) = 1 / Θ := by
  rw [noiseTemperature, β_ofβ, Real.coe_toNNReal _ (by positivity)]

omit [DecidableEq ι] in
/-- The Boltzmann factor of a well is the weight `e^{-U_I/Θ} (det K_I)^{-1/2}` of the paper. -/
lemma exp_wellEnergy {U DK : ι → ℝ} {Θ : ℝ} (hΘ : 0 < Θ) (hDK : ∀ I, 0 < DK I)
    (kB : BoltzmannConstant) (I : ι) :
    exp (-(β kB (noiseTemperature kB Θ) : ℝ) * (wellEnsemble U DK Θ).energy I) =
      gibbsWeight DK U Θ I := by
  rw [β_noiseTemperature kB hΘ, gibbsWeight, sqrt_eq_rpow, rpow_def_of_pos (hDK I), ← exp_sub]
  congr 1
  simp only [wellEnsemble]
  field_simp
  ring

/-- **Kramers equilibrium, canonical form.** The Boltzmann probabilities of the wells, in
Physlib's canonical ensemble at the temperature `k_B T = Θ`, are a stationary solution of the
master equation with the Eyring-Kramers rates. -/
theorem wellEnsemble_probability_stationary {ρs Ds Us : ι → ι → ℝ} {DK : ι → ℝ} (U : ι → ℝ)
    {Θ : ℝ} (hΘ : 0 < Θ) (hρ : ∀ I J, ρs I J = ρs J I) (hD : ∀ I J, Ds I J = Ds J I)
    (hU : ∀ I J, Us I J = Us J I) (hDK : ∀ I, 0 < DK I) (kB : BoltzmannConstant) (I : ι) :
    masterRHS (kramersRate ρs Ds Us DK U Θ)
      ((wellEnsemble U DK Θ).probability kB (noiseTemperature kB Θ)) I = 0 := by
  refine detailed_balance_stationary (fun I J => ?_) I
  simp only [probability, exp_wellEnergy hΘ hDK, div_mul_eq_mul_div,
    kramers_detailed_balance U Θ hρ hD hU hDK I J]

end Canonical

/-! ## G. The thermal scale

Paper: "For thermal noise at room temperature, `Θ/μh_pL² = 1.6 × 10⁻²¹`", with the energy
unit `μ h_p L² = 2.5 J`, `Θ = k_B T` and `T = 298.15 K`. The value of `k_B` in SI units is
Physlib's `boltzmannConstant SI`, `1.380649 × 10⁻²³ J/K`. -/

open LTMCTUnitChoices in
lemma thermal_energy_ratio :
    (1.6e-21 : ℝ) ≤ (boltzmannConstant SI : ℝ) * 298.15 / 2.5 ∧
      (boltzmannConstant SI : ℝ) * 298.15 / 2.5 < (1.7e-21 : ℝ) := by
  simp only [boltzmannConstant_in_SI]
  norm_num

end NematicShell
