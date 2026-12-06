import Mathlib

/-!
# Energy laws of the programmable nematic shell

Machine-checked versions of exact claims in Sec. 2 and 3.1 of
*Learning to Sculpt with Programmable Nematic Membranes* (I. Halperin, 2026),
`Shape_memory_closed_head_paper/Shape_memory_in_closed_elastic_membranes.tex`.
Each section names the equation of the paper it checks.

See `lean/README.md` for how to build and check these files.
-/

open Real Filter Topology

namespace NematicShell

/-! ## 1. Membrane energy, Eq. (membrane)

With principal stretches `l₁ l₂` of a face relative to its rest shape, the bracket of
Eq. (membrane) equals `l₁² + l₂² + (l₁ l₂)⁻² - 3`.
Paper: "The energy vanishes only for G_i = Ḡ_i". -/

/-- Incompressible neo-Hookean membrane density (the bracket of Eq. (membrane)). -/
noncomputable def membraneDensity (l₁ l₂ : ℝ) : ℝ :=
  l₁ ^ 2 + l₂ ^ 2 + 1 / (l₁ * l₂) ^ 2 - 3

/-- Sum-of-squares certificate: times `(l₁ l₂)²` the density is a sum of two
nonnegative terms. -/
lemma membraneDensity_mul_sq {l₁ l₂ : ℝ} (h₁ : l₁ ≠ 0) (h₂ : l₂ ≠ 0) :
    membraneDensity l₁ l₂ * (l₁ * l₂) ^ 2 =
      (l₁ - l₂) ^ 2 * (l₁ * l₂) ^ 2 + (l₁ * l₂ - 1) ^ 2 * (2 * (l₁ * l₂) + 1) := by
  unfold membraneDensity
  field_simp
  ring

lemma membraneDensity_nonneg {l₁ l₂ : ℝ} (h₁ : 0 < l₁) (h₂ : 0 < l₂) :
    0 ≤ membraneDensity l₁ l₂ := by
  have e := membraneDensity_mul_sq h₁.ne' h₂.ne'
  have hs : 0 < l₁ * l₂ := mul_pos h₁ h₂
  have hr : 0 ≤ (l₁ - l₂) ^ 2 * (l₁ * l₂) ^ 2 + (l₁ * l₂ - 1) ^ 2 * (2 * (l₁ * l₂) + 1) := by
    positivity
  have hs2 : 0 < (l₁ * l₂) ^ 2 := by positivity
  nlinarith

/-- The membrane energy of a face vanishes exactly at its rest shape. -/
lemma membraneDensity_eq_zero_iff {l₁ l₂ : ℝ} (h₁ : 0 < l₁) (h₂ : 0 < l₂) :
    membraneDensity l₁ l₂ = 0 ↔ l₁ = 1 ∧ l₂ = 1 := by
  constructor
  · intro h
    have e := membraneDensity_mul_sq h₁.ne' h₂.ne'
    rw [h, zero_mul] at e
    have hs : 0 < l₁ * l₂ := mul_pos h₁ h₂
    have ha : 0 ≤ (l₁ - l₂) ^ 2 * (l₁ * l₂) ^ 2 := by positivity
    have hb : 0 ≤ (l₁ * l₂ - 1) ^ 2 * (2 * (l₁ * l₂) + 1) := by positivity
    have ha0 : (l₁ - l₂) ^ 2 * (l₁ * l₂) ^ 2 = 0 := by linarith
    have hb0 : (l₁ * l₂ - 1) ^ 2 * (2 * (l₁ * l₂) + 1) = 0 := by linarith
    have hd : l₁ - l₂ = 0 :=
      (pow_eq_zero_iff two_ne_zero).1 ((mul_eq_zero.1 ha0).resolve_right (by positivity))
    have hp : l₁ * l₂ - 1 = 0 :=
      (pow_eq_zero_iff two_ne_zero).1 ((mul_eq_zero.1 hb0).resolve_right (by positivity))
    have hl : l₂ = l₁ := by linarith
    subst hl
    constructor <;> nlinarith
  · rintro ⟨rfl, rfl⟩
    norm_num [membraneDensity]

/-! ## 2. Hinge energy, Eq. (bending)

Without the stiffness `k_e`, a hinge contributes
`cos⁴(θ̄/2) (2 tan(θ/2) - 2 tan(θ̄/2))²`.
Paper: the prefactor "makes the energy `k_e(θ_e - θ̄_e)²` for small deviations at any rest
angle". The exact identity `hingeShape_eq` below shows this: the energy is
`4 (cos(θ̄/2)/cos(θ/2))² sin²((θ-θ̄)/2)`, whose leading term is `(θ - θ̄)²`. -/

/-- Hinge energy of Eq. (bending) divided by the stiffness `k_e`. -/
noncomputable def hingeShape (θ θbar : ℝ) : ℝ :=
  cos (θbar / 2) ^ 4 * (2 * tan (θ / 2) - 2 * tan (θbar / 2)) ^ 2

lemma tan_sub_tan {x y : ℝ} (hx : cos x ≠ 0) (hy : cos y ≠ 0) :
    tan x - tan y = sin (x - y) / (cos x * cos y) := by
  rw [tan_eq_sin_div_cos, tan_eq_sin_div_cos, sin_sub]
  field_simp

/-- Exact closed form of the hinge energy. -/
lemma hingeShape_eq {θ θbar : ℝ} (h : cos (θ / 2) ≠ 0) (hb : cos (θbar / 2) ≠ 0) :
    hingeShape θ θbar = 4 * (cos (θbar / 2) / cos (θ / 2)) ^ 2 * sin ((θ - θbar) / 2) ^ 2 := by
  unfold hingeShape
  rw [show 2 * tan (θ / 2) - 2 * tan (θbar / 2) = 2 * (tan (θ / 2) - tan (θbar / 2)) by ring,
    tan_sub_tan h hb, show θ / 2 - θbar / 2 = (θ - θbar) / 2 by ring]
  field_simp
  ring

lemma hingeShape_nonneg (θ θbar : ℝ) : 0 ≤ hingeShape θ θbar := by
  unfold hingeShape
  positivity

lemma cos_half_pos {θ : ℝ} (h : θ ∈ Set.Ioo (-π) π) : 0 < cos (θ / 2) :=
  cos_pos_of_mem_Ioo ⟨by linarith [h.1], by linarith [h.2]⟩

/-- For angles in `(-π, π)` a hinge carries no energy exactly at its rest angle. -/
lemma hingeShape_eq_zero_iff {θ θbar : ℝ} (h : θ ∈ Set.Ioo (-π) π)
    (hb : θbar ∈ Set.Ioo (-π) π) : hingeShape θ θbar = 0 ↔ θ = θbar := by
  have c := cos_half_pos h
  have cb := cos_half_pos hb
  rw [hingeShape_eq c.ne' cb.ne']
  have hq : 0 < 4 * (cos (θbar / 2) / cos (θ / 2)) ^ 2 := by positivity
  rw [mul_eq_zero, or_iff_right hq.ne', pow_eq_zero_iff two_ne_zero,
    sin_eq_zero_iff_of_lt_of_lt (by linarith [h.1, hb.2]) (by linarith [h.2, hb.1])]
  constructor <;> intro e <;> linarith

/-! ## 3. Gas energy, Eqs. (gas) and (pin)

Paper: "`∂H_g/∂V = p_e - p_in`, `H_g` vanishes at `V = V⋆`", and for a sealed shell at room
temperature with `Π = p_e` it equals `p_e V⋆ [V/V⋆ - 1 - ln(V/V⋆)] ≥ 0`. -/

/-- Gas energy of Eq. (gas); `P` is the stored pressure `Π` of the paper. -/
noncomputable def gasEnergy (pe P Vs Tg Tenv V : ℝ) : ℝ :=
  pe * (V - Vs) - Tg / Tenv * P * Vs * log (V / Vs)

/-- Pressure of the enclosed air, Eq. (pin). -/
noncomputable def innerPressure (P Vs Tg Tenv V : ℝ) : ℝ :=
  Tg / Tenv * P * Vs / V

lemma hasDerivAt_gasEnergy (pe P Tg Tenv : ℝ) {Vs V : ℝ} (hVs : 0 < Vs) (hV : 0 < V) :
    HasDerivAt (gasEnergy pe P Vs Tg Tenv) (pe - innerPressure P Vs Tg Tenv V) V := by
  have h1 : HasDerivAt (fun x => x / Vs) (1 / Vs) V := (hasDerivAt_id' V).div_const Vs
  have h2 := (((hasDerivAt_id' V).sub_const Vs).const_mul pe).sub
    ((h1.log (by positivity)).const_mul (Tg / Tenv * P * Vs))
  unfold gasEnergy innerPressure
  refine h2.congr_deriv ?_
  have := hVs.ne'
  have := hV.ne'
  field_simp

lemma gasEnergy_self (pe P Tg Tenv : ℝ) {Vs : ℝ} (hVs : 0 < Vs) :
    gasEnergy pe P Vs Tg Tenv Vs = 0 := by
  simp [gasEnergy, div_self hVs.ne']

lemma gasEnergy_stored (pe Tenv : ℝ) {Vs V : ℝ} (hT : Tenv ≠ 0) (hVs : 0 < Vs) :
    gasEnergy pe pe Vs Tenv Tenv V = pe * Vs * (V / Vs - 1 - log (V / Vs)) := by
  unfold gasEnergy
  rw [div_self hT]
  field_simp

/-- With `Π = p_e` at room temperature the gas energy is nonnegative. -/
lemma gasEnergy_stored_nonneg {pe Tenv Vs V : ℝ} (hpe : 0 ≤ pe) (hT : Tenv ≠ 0)
    (hVs : 0 < Vs) (hV : 0 < V) : 0 ≤ gasEnergy pe pe Vs Tenv Tenv V := by
  rw [gasEnergy_stored pe Tenv hT hVs]
  have := log_le_sub_one_of_pos (div_pos hV hVs)
  have : 0 ≤ V / Vs - 1 - log (V / Vs) := by linarith
  positivity

/-- ... and vanishes only at the volume of the head. -/
lemma gasEnergy_stored_eq_zero_iff {pe Tenv Vs V : ℝ} (hpe : 0 < pe) (hT : Tenv ≠ 0)
    (hVs : 0 < Vs) (hV : 0 < V) : gasEnergy pe pe Vs Tenv Tenv V = 0 ↔ V = Vs := by
  rw [gasEnergy_stored pe Tenv hT hVs]
  constructor
  · intro h
    by_contra hne
    have hx : V / Vs ≠ 1 := by
      rwa [Ne, div_eq_one_iff_eq hVs.ne']
    have := log_lt_sub_one_of_pos (div_pos hV hVs) hx
    have : 0 < pe * Vs * (V / Vs - 1 - log (V / Vs)) := by
      have : 0 < V / Vs - 1 - log (V / Vs) := by linarith
      positivity
    linarith
  · rintro rfl
    simp [div_self hVs.ne']

/-! ## 4. Sealing condition, Eq. (seal)

Paper: with `p_seal = p_atm`, `p_atm V⋆ / T_env = p_seal V_sph / T_NI` gives
`T_NI / T_env = V_sph / V⋆`. -/

lemma seal_condition {patm Vs Vsph Tenv TNI : ℝ} (hp : patm ≠ 0) (hVs : Vs ≠ 0)
    (hT : Tenv ≠ 0) (hN : TNI ≠ 0) (h : patm * Vs / Tenv = patm * Vsph / TNI) :
    TNI / Tenv = Vsph / Vs := by
  field_simp at h ⊢
  linarith

/-! ## 5. Steric barrier, Eq. (steric)

`B(d; d̂) = -κ (d - d̂)² ln(d/d̂)` for `d < d̂` and `0` otherwise. We check that it is
nonnegative, joins zero smoothly at `d = d̂` (zero derivative), and diverges at contact. -/

/-- The IPC barrier of Eq. (steric). -/
noncomputable def barrier (κ dhat d : ℝ) : ℝ :=
  if d < dhat then -κ * (d - dhat) ^ 2 * log (d / dhat) else 0

lemma barrier_nonneg {κ dhat d : ℝ} (hκ : 0 ≤ κ) (hd : 0 < d) (hdhat : 0 < dhat) :
    0 ≤ barrier κ dhat d := by
  unfold barrier
  split_ifs with h
  · have : log (d / dhat) ≤ 0 :=
      log_nonpos (by positivity) ((div_le_one hdhat).2 h.le)
    have : 0 ≤ (d - dhat) ^ 2 * -log (d / dhat) := by
      have : 0 ≤ -log (d / dhat) := by linarith
      positivity
    nlinarith
  · exact le_rfl

/-- The barrier has zero slope where it switches on, so its force is continuous. -/
lemma hasDerivAt_barrier_dhat (κ : ℝ) {dhat : ℝ} (hdhat : 0 < dhat) :
    HasDerivAt (barrier κ dhat) 0 dhat := by
  -- the smooth branch `g` and its derivative at `d̂`
  set g : ℝ → ℝ := fun d => -κ * (d - dhat) ^ 2 * log (d / dhat) with hg
  have hlog : HasDerivAt (fun d => log (d / dhat)) ((1 / dhat) / (dhat / dhat)) dhat :=
    ((hasDerivAt_id' dhat).div_const dhat).log (by positivity)
  have hsq : HasDerivAt (fun d => (d - dhat) ^ 2) (2 * (dhat - dhat) ^ 1 * 1) dhat :=
    ((hasDerivAt_id' dhat).sub_const dhat).pow 2
  have hgd : HasDerivAt g 0 dhat := by
    have := (hsq.const_mul (-κ)).mul hlog
    refine (this.congr_deriv ?_).congr_of_eventuallyEq ?_
    · simp
    · exact Eventually.of_forall fun d => by simp [hg, mul_assoc]
  -- left of `d̂` the barrier is `g`, right of it zero
  have hl : HasDerivWithinAt (barrier κ dhat) 0 (Set.Iic dhat) dhat := by
    refine hgd.hasDerivWithinAt.congr (fun d hd => ?_) ?_
    · unfold barrier
      split_ifs with h
      · rfl
      · have : d = dhat := le_antisymm hd (not_lt.1 h)
        simp [hg, this]
    · simp [barrier, hg]
  have hr : HasDerivWithinAt (barrier κ dhat) 0 (Set.Ici dhat) dhat := by
    refine (hasDerivWithinAt_const dhat (Set.Ici dhat) (0 : ℝ)).congr (fun d hd => ?_) ?_
    · simp [barrier, not_lt.2 (Set.mem_Ici.1 hd)]
    · simp [barrier]
  have := hl.union hr
  rwa [Set.Iic_union_Ici, hasDerivWithinAt_univ] at this

/-- The barrier diverges at contact, `d → 0⁺`. -/
lemma tendsto_barrier_zero {κ dhat : ℝ} (hκ : 0 < κ) (hdhat : 0 < dhat) :
    Tendsto (barrier κ dhat) (𝓝[>] 0) atTop := by
  -- `-log(d/d̂) = -log d + log d̂ → +∞`
  have hlog : Tendsto (fun d => -log d + log dhat) (𝓝[>] 0) atTop :=
    tendsto_atTop_add_const_right _ _ (tendsto_neg_atBot_atTop.comp tendsto_log_nhdsGT_zero)
  have hsq : Tendsto (fun d => κ * (d - dhat) ^ 2) (𝓝[>] 0) (𝓝 (κ * (0 - dhat) ^ 2)) :=
    (((continuous_id.sub continuous_const).pow 2).const_mul κ).tendsto 0 |>.mono_left
      nhdsWithin_le_nhds
  have hpos : 0 < κ * (0 - dhat) ^ 2 := by
    have : (0 - dhat) ^ 2 = dhat ^ 2 := by ring
    rw [this]
    positivity
  refine (hsq.pos_mul_atTop hpos hlog).congr' ?_
  have : ∀ᶠ d in 𝓝[>] (0 : ℝ), d ∈ Set.Ioo 0 dhat := Ioo_mem_nhdsGT hdhat
  filter_upwards [this] with d hd
  simp only [barrier, hd.2, ↓reduceIte, log_div hd.1.ne' hdhat.ne']
  ring

/-! ## 6. Activation law, Eq. (cooling)

`a(χ) = ((χ² + χ_s²)^{β/2} - χ_s^β) / ((1 + χ_s²)^{β/2} - χ_s^β)`.
Paper: `a ∈ [0, 1]` runs from the oven (`χ = 0`) to room temperature (`χ = 1`), and
`a ≈ χ^β` for `χ ≫ χ_s`. -/

/-- The activation of Eq. (cooling) as a function of the reduced temperature `χ`. -/
noncomputable def activation (β χs χ : ℝ) : ℝ :=
  ((χ ^ 2 + χs ^ 2) ^ (β / 2) - χs ^ β) / ((1 + χs ^ 2) ^ (β / 2) - χs ^ β)

lemma sq_rpow_half {x : ℝ} (hx : 0 ≤ x) (β : ℝ) : (x ^ 2) ^ (β / 2) = x ^ β := by
  rw [← rpow_natCast, ← rpow_mul hx]
  congr 1
  push_cast
  ring

lemma activation_den_pos {β χs : ℝ} (hβ : 0 < β) (hs : 0 ≤ χs) :
    0 < (1 + χs ^ 2) ^ (β / 2) - χs ^ β := by
  rw [← sq_rpow_half hs β]
  have : (χs ^ 2) ^ (β / 2) < (1 + χs ^ 2) ^ (β / 2) :=
    rpow_lt_rpow (by positivity) (by linarith) (by linarith)
  linarith

lemma activation_zero {β χs : ℝ} (hs : 0 ≤ χs) : activation β χs 0 = 0 := by
  simp [activation, sq_rpow_half hs]

lemma activation_one {β χs : ℝ} (hβ : 0 < β) (hs : 0 ≤ χs) : activation β χs 1 = 1 := by
  simp only [activation, one_pow]
  exact div_self (activation_den_pos hβ hs).ne'

/-- The activation rises strictly as the wall cools. -/
lemma activation_strictMonoOn {β χs : ℝ} (hβ : 0 < β) (hs : 0 ≤ χs) :
    StrictMonoOn (activation β χs) (Set.Ici 0) := by
  intro x hx y hy hxy
  unfold activation
  refine div_lt_div_of_pos_right ?_ (activation_den_pos hβ hs)
  have : x ^ 2 + χs ^ 2 < y ^ 2 + χs ^ 2 := by
    have := Set.mem_Ici.1 hx
    nlinarith
  have := rpow_lt_rpow (by positivity) this (by linarith : 0 < β / 2)
  linarith

/-- Without smoothing the law is the pure power `χ^β`. -/
lemma activation_unsmoothed {β χ : ℝ} (hβ : 0 < β) (hχ : 0 ≤ χ) :
    activation β 0 χ = χ ^ β := by
  simp [activation, sq_rpow_half hχ, zero_rpow hβ.ne']

/-! ## 7. Material limits, Eqs. (admissible) and (sreq)

For in-plane stretches `lperp ≤ lpar` and thickness stretch `(lpar lperp)⁻¹`, the face is
admissible for elongation `λ_s` when
`λ_s^{-1/2} ≤ lperp ≤ lpar ≤ λ_s` and `λ_s^{-1} ≤ lpar lperp ≤ λ_s^{1/2}`.
Paper: `λ_req = max_α max(λ_α, λ_α^{-2})` is "the smallest intrinsic elongation that admits
face i", i.e. the face is admissible exactly when `λ_req ≤ λ_s`. -/

/-- Admissibility of a face, Eq. (admissible). -/
def Admissible (ls lpar lperp : ℝ) : Prop :=
  (√ls)⁻¹ ≤ lperp ∧ lperp ≤ lpar ∧ lpar ≤ ls ∧ ls⁻¹ ≤ lpar * lperp ∧ lpar * lperp ≤ √ls

/-- The required elongation of a face, Eq. (sreq). -/
noncomputable def lreq (lpar lperp : ℝ) : ℝ :=
  max (max lpar (lpar ^ 2)⁻¹) <|
    max (max lperp (lperp ^ 2)⁻¹) (max (lpar * lperp)⁻¹ (((lpar * lperp)⁻¹) ^ 2)⁻¹)

/-- `λ⁻² ≤ λ_s` is the lower bound `λ_s^{-1/2} ≤ λ`. -/
lemma inv_sq_le_iff {l ls : ℝ} (hl : 0 < l) (hls : 0 < ls) :
    (l ^ 2)⁻¹ ≤ ls ↔ (√ls)⁻¹ ≤ l := by
  have hs : 0 < √ls := sqrt_pos.2 hls
  have hsq : (l * √ls) ^ 2 = ls * l ^ 2 := by rw [mul_pow, sq_sqrt hls.le]; ring
  rw [inv_eq_one_div, div_le_iff₀ (by positivity), inv_eq_one_div, div_le_iff₀ hs]
  have := mul_pos hl hs
  constructor
  · intro h
    by_contra h'
    rw [not_le] at h'
    nlinarith
  · intro h
    nlinarith

/-- A face is admissible for elongation `λ_s` exactly when `λ_req ≤ λ_s`, so `λ_req` is the
smallest elongation that admits it. -/
lemma admissible_iff_lreq_le {ls lpar lperp : ℝ} (hls : 0 < ls) (hperp : 0 < lperp)
    (hord : lperp ≤ lpar) : Admissible ls lpar lperp ↔ lreq lpar lperp ≤ ls := by
  have hpar : 0 < lpar := lt_of_lt_of_le hperp hord
  have hp : 0 < lpar * lperp := mul_pos hpar hperp
  unfold Admissible lreq
  simp only [max_le_iff]
  rw [inv_sq_le_iff hpar hls, inv_sq_le_iff hperp hls, inv_le_comm₀ hp hls, inv_pow, inv_inv,
    ← le_sqrt hp.le]
  constructor
  · rintro ⟨h1, -, h3, h4, h5⟩
    exact ⟨⟨h3, by linarith⟩, ⟨by linarith, h1⟩, h4, h5⟩
  · rintro ⟨⟨h3, -⟩, ⟨-, h1⟩, h4, h5⟩
    exact ⟨h1, hord, h3, h4, h5⟩
  · exact hls.le

/-! ## 8. Single-hinge bend test is not sufficient, Sec. 2.3

Paper: "For `L_i = 0` and `λ_s = 3`, three hinges with in-plane normals `120°` apart that each
need `ζ = 0.4` pass Eq. (bendcap), but together they need a layer difference `0.4 I`, whose
trace exceeds `½ ln 3`."

A symmetric half-difference `Z = [[z₁₁, z₁₂], [z₁₂, z₂₂]]` bends the hinge with normal `p` by
`pᵀ Z p`. The normals are `(1, 0)` and `(-1/2, ±√3/2)`. -/

/-- The bend `pᵀ Z p` of a hinge with normal `p = (p₁, p₂)`. -/
def bend (z₁₁ z₁₂ z₂₂ p₁ p₂ : ℝ) : ℝ := z₁₁ * p₁ ^ 2 + 2 * z₁₂ * p₁ * p₂ + z₂₂ * p₂ ^ 2

/-- Three hinges `120°` apart that each need `ζ` force `Z = ζ I`. -/
lemma three_hinges_force_isotropic {z₁₁ z₁₂ z₂₂ ζ : ℝ}
    (h₀ : bend z₁₁ z₁₂ z₂₂ 1 0 = ζ)
    (h₁ : bend z₁₁ z₁₂ z₂₂ (-1 / 2) (√3 / 2) = ζ)
    (h₂ : bend z₁₁ z₁₂ z₂₂ (-1 / 2) (-(√3 / 2)) = ζ) :
    z₁₁ = ζ ∧ z₁₂ = 0 ∧ z₂₂ = ζ := by
  have h3 : √3 ^ 2 = 3 := sq_sqrt (by norm_num)
  have hs : √3 ≠ 0 := by positivity
  simp only [bend] at h₀ h₁ h₂
  have e₁ : z₁₂ * √3 = 0 := by nlinarith
  have hz : z₁₂ = 0 := (mul_eq_zero.1 e₁).resolve_right hs
  subst hz
  rw [show (√3 / 2) ^ 2 = 3 / 4 by rw [div_pow, h3]; norm_num] at h₁
  refine ⟨by linarith, rfl, by linarith⟩

lemma log_three_bounds : 0.8 ≤ log 3 ∧ log 3 < 1.6 := by
  constructor
  · rw [le_log_iff_exp_le (by norm_num)]
    have := exp_one_lt_d9
    have : exp 0.8 ≤ exp 1 := exp_le_exp.2 (by norm_num)
    linarith
  · rw [log_lt_iff_lt_exp (by norm_num)]
    have := quadratic_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 1.6)
    linarith

/-- One hinge alone with `ζ = 0.4`, `λ_s = 3`: the layers `±ζ p pᵀ` have eigenvalues
`±0.4, 0` and trace `±0.4`, all within the bounds of Eq. (aset). -/
lemma single_hinge_admissible :
    -(1 / 2) * log 3 ≤ -0.4 ∧ (0.4 : ℝ) ≤ log 3 ∧ -log 3 ≤ -0.4 ∧ (0.4 : ℝ) ≤ 1 / 2 * log 3 := by
  have := log_three_bounds
  refine ⟨?_, ?_, ?_, ?_⟩ <;> linarith [this.1]

/-- Three hinges together: the layer `0.4 I` has trace `0.8 > ½ ln 3`, outside Eq. (aset). -/
lemma three_hinges_inadmissible : 1 / 2 * log 3 < 2 * (0.4 : ℝ) := by
  linarith [log_three_bounds.2]

/-! ## 9. Counting of Sec. 3.1 for head A

Paper: head A has 19,178 vertices, 38,352 faces and 57,528 hinges. Balance has 172,584
unknowns against 57,534 equations, so the programmes that hold the head form a family of
dimension at least 115,050. -/

lemma headA_counts :
    let V := 19178; let F := 38352; let E := 57528
    V - E + F = (2 : ℤ) ∧ 2 * E = 3 * F ∧ 3 * F + E = 172584 ∧ 3 * V = 57534 ∧
      (3 * F + E) - 3 * V = 115050 := by
  norm_num

/-! ## 10. Dissipation, Eq. (dynamics) at fixed activation

Paper: "With the activation held fixed, Eq. (dynamics) carries the shell downhill in H."
For `Γ Ẋ = -∇H` with a positive drag `Γ`, `d/dt H(X(t)) = -Ẋᵀ Γ Ẋ ≤ 0`. -/

section Dissipation

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

/-- Along overdamped dynamics the energy decreases at the rate of dissipation. -/
lemma hasDerivAt_energy_gradientFlow (H : E → ℝ) (gradH : E → E) (Γ : E →L[ℝ] E)
    (X X' : ℝ → E) (t : ℝ) (hH : HasGradientAt H (gradH (X t)) (X t))
    (hX : HasDerivAt X (X' t) t) (hflow : Γ (X' t) = -gradH (X t)) :
    HasDerivAt (fun s => H (X s)) (-inner ℝ (Γ (X' t)) (X' t)) t := by
  have := hH.hasFDerivAt.comp_hasDerivAt t hX
  refine this.congr_deriv ?_
  rw [hflow]
  simp [inner_neg_left]

omit [CompleteSpace E] in
/-- With a positive drag the energy never increases at fixed activation. -/
lemma dissipation_nonpos (Γ : E →L[ℝ] E) (hΓ : ∀ v, 0 ≤ inner ℝ (Γ v) v) (v : E) :
    -inner ℝ (Γ v) v ≤ 0 :=
  neg_nonpos.2 (hΓ v)

end Dissipation

end NematicShell
