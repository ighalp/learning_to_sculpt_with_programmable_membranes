# What is verified in the paper

This note lists the statements of *Learning to Sculpt with Programmable Nematic Membranes*
(`Shape_memory_closed_head_paper/Shape_memory_in_closed_elastic_membranes.tex`) that are proved
in Lean, and the parts of the paper that are not. Equation and section numbers follow the
compiled PDF. Lemma names refer to the files in `NematicShell/`; see [README.md](README.md) for
how to run them.

## What a Lean proof establishes

Lean checks that a precisely stated mathematical claim follows from its hypotheses. Every
result below is a complete proof: there are 107 lemmas and theorems, none uses `sorry`, and all
rely only on Lean's three standard axioms.

A Lean proof does not establish that a model describes a real material: that a neo-Hookean law
fits a nematic elastomer, that the hinge energy describes bending, or that a design can be
fabricated. It also does not check the simulations. What it establishes is that the formulas of
the paper have the properties the paper states, under the hypotheses written in each lemma.

## Verified

### Energies of the shell (Secs. 2.2-2.5)

| Paper | Statement | Lean |
|---|---|---|
| Eq. (1) | `det G_i = 4 A_i²` for `G_i = E_iᵀ E_i` | `det_gram`, `gram_eq` |
| Eq. (2) | The membrane bracket `tr(Ḡ⁻¹G) + det Ḡ / det G - 3` is nonnegative for positive-definite `2 × 2` metrics and vanishes only for `G = Ḡ` | `membraneBracket_nonneg`, `membraneBracket_eq_zero_iff` |
| Eq. (2) | In principal stretches, `λ₁² + λ₂² + (λ₁λ₂)⁻² - 3 ≥ 0`, zero only at `λ₁ = λ₂ = 1` | `membraneDensity_nonneg`, `membraneDensity_eq_zero_iff` |
| Eq. (3) | Exact form of the hinge energy: `4 (cos(θ̄/2)/cos(θ/2))² sin²((θ-θ̄)/2)`, hence `≈ k_e (θ - θ̄)²` for small deviations at any rest angle; nonnegative, zero only at `θ = θ̄` for angles in `(-π, π)` | `hingeShape_eq`, `hingeShape_nonneg`, `hingeShape_eq_zero_iff` |
| Eqs. (4), (5) | A face is admissible for elongation `λ_s` exactly when `λ_req ≤ λ_s`, so `λ_req` is the smallest elongation that admits it | `admissible_iff_lreq_le` |
| Sec. 2.3 | The example after Eq. (7): three hinges `120°` apart that each need `ζ = 0.4` force the layer difference `0.4 I`; each passes the single-hinge test at `λ_s = 3`, together they violate the trace bound, `½ ln 3 < 0.8` | `three_hinges_force_isotropic`, `single_hinge_admissible`, `three_hinges_inadmissible` |
| Eq. (9) | Sealing at pressure balance gives `T_NI / T_env = V_sph / V⋆` | `seal_condition` |
| Eqs. (10), (11) | `∂H_g/∂V = p_e - p_in`; `H_g(V⋆) = 0`; with `Π = p_e` at room temperature `H_g = p_e V⋆ [V/V⋆ - 1 - ln(V/V⋆)] ≥ 0`, zero only at `V = V⋆` | `hasDerivAt_gasEnergy`, `gasEnergy_self`, `gasEnergy_stored_nonneg`, `gasEnergy_stored_eq_zero_iff` |
| Eq. (12) | The steric barrier is nonnegative, switches on with zero slope at `d̂` and diverges at contact | `barrier_nonneg`, `hasDerivAt_barrier_dhat`, `tendsto_barrier_zero` |
| Eq. (13) | The activation law satisfies `a(0) = 0`, `a(1) = 1`, rises strictly with cooling, and equals `χ^β` without smoothing | `activation_zero`, `activation_one`, `activation_strictMonoOn`, `activation_unsmoothed` |

### Inverse design and storage (Sec. 3.1, Appendix B)

| Paper | Statement | Lean |
|---|---|---|
| Sec. 3.1 | Counting for head A: Euler characteristic 2, 172,584 unknowns, 57,534 equations, a family of dimension at least 115,050 | `headA_counts` |
| Eq. (31), App. B | The least-prestress problem `min ½ zᵀWz` subject to `Qz = φ` has at most one solution for positive-definite `W` | `least_prestress_unique` |
| App. B | A balanced `z` of the form `Wz = Qᵀν`, which includes the closed form `W⁻¹Qᵀ(QW⁻¹Qᵀ)⁺φ_g`, is that solution | `least_prestress_of_kkt` |
| App. B | Without a load the solution is `z = 0`, the design without prestress | `least_prestress_zero_load` |
| Sec. 3.1 | The full energy `H = H_m + H_b + H_g + H_s` of a mesh is nonnegative, and zero exactly when every face is at its rest metric, every hinge at its rest angle, the volume at `V⋆` (if sealed), and no contact pair within range | `Shell.energy_nonneg`, `Shell.energy_eq_zero_iff` |
| Sec. 3.1 | For a design without prestress the head is a global minimum | `Shell.isMinOn_of_energy_eq_zero` |
| Sec. 3.1 | "The failure is one of access, not of storage": every state with a face or hinge off its rest value has higher energy than the head | `Shell.energy_lt_of_not_rest` |
| Sec. 3.1 | "Since the faces are connected through their hinges, it is the head up to a rigid motion": if every face has its rest metric and every hinge its signed rest angle, on a mesh connected through hinges with nondegenerate faces, one proper rigid motion (rotation in `SO(3)` and translation) carries the head onto the state | `rigidity` |

The proof of `rigidity` builds the motion from one face (`face_motion_exists`) and carries it
across each hinge (`hinge_propagate`, `hinge_data_of_angle`). The signed dihedral angle is the
angle between the two face normals measured about the shared edge, defined through `atan2`. The
orientation convention of the paper, faces `(a, b, c)` and `(b, a, d)`, flips one normal,
which shifts every angle by `π` and does not affect the statement.

### Dynamics (Sec. 2.7)

| Paper | Statement | Lean |
|---|---|---|
| Eq. (14) | At fixed activation the energy decreases at the rate `Ẋᵀ Γ Ẋ` | `hasDerivAt_energy_gradientFlow`, `dissipation_nonpos` |
| Eq. (16) | `d/dt U(X(t), t) = ∂_t U - Ẋᵀ Γ Ẋ` | `hasDerivAt_drivingPotential` |
| Eq. (17) | `U(t) - U(0) = W_p - Q_d` with `Q_d ≥ 0`; `W_p = Q_d` for a design without prestress | `energy_balance`, `work_eq_dissipation` |
| Eq. (18) | Along a differentiable branch of minima, `Ẋ_m = -K⁻¹ ∇_X ∂_t U`; in one dimension `ẋ_m = -U_xt / U_xx` | `movingMin_velocity`, `movingMin_velocity_one_dim` |
| Sec. 2.7 | Along the branch `d/dt U(X_m, t) = ∂_t U` | `hasDerivAt_potential_along_branch` |
| Eq. (19) | The lag is `-K⁻¹ Γ Ẋ_m` up to a transient decaying at `ρ_min` and an error of order `sup|Ẍ_m| / ρ_min²` | `adiabatic_lag` |
| Eq. (19) | Its component along a relaxation mode is `Ψ_kᵀ ∇_X ∂_t U / ρ_k²` | `lag_mode_component` |
| Eq. (20) | `|X - X_m|_Γ ≤ sup |Ẋ_m|_Γ / ρ_min` | `lag_bound`, `relaxation_bound` |

### Noise and occupations (Sec. 2.7)

| Paper | Statement | Lean |
|---|---|---|
| Eq. (22) | For a frozen potential, `e^{-U/Θ}` carries no probability current, so it is stationary | `gibbs_zero_current` |
| Eq. (23) | The barrier changes at the rate `∂_t U` at the saddle minus `∂_t U` at the minimum | `hasDerivAt_barrier` |
| Eq. (25) | `P_stay = exp(-∫ k_I/ȧ da')` solves `Ṗ = -k_I P`, including the change from time to activation | `survival_ode`, `survival_activation` |
| Eq. (26) | The master equation conserves probability | `master_conserves` |
| Eqs. (24), (26) | With the Eyring-Kramers rates of Eq. (24), the weights `e^{-U_I/Θ} (det K_I)^{-1/2}` named in the paper satisfy detailed balance, so they are stationary | `kramers_detailed_balance`, `kramers_weights_stationary` |
| Eqs. (24), (26) | The same weights are the Boltzmann probabilities of a canonical ensemble of Physlib whose states are the wells, with free energies `U_I + (Θ/2) ln det K_I` at the temperature `k_B T = Θ`; these probabilities are stationary | `wellEnsemble`, `exp_wellEnergy`, `wellEnsemble_probability_stationary` |
| Eq. (27) | The jump map keeps occupations a probability distribution | `jump_conserves`, `jump_nonneg` |
| Sec. 2.7 | `k_B T / (μ h_p L²) = 1.6 × 10⁻²¹` at 25 °C for an energy unit of 2.5 J, with `k_B` from Physlib | `thermal_energy_ratio` |

## Hypotheses made explicit

The proofs state assumptions that the paper uses implicitly. All are consistent with the text.

- Stretches are positive, hinge angles lie in `(-π, π)`, and faces have positive area.
- The membrane statement at the matrix level is for symmetric positive-definite `2 × 2`
  metrics (by Sylvester's criterion, `a > 0` and `ac - b² > 0`).
- The lag bound and the adiabatic lag hold for a frozen Hessian `K` (as the paper states), with
  rigid motions removed so that `Γ⁻¹K` is coercive with constant `ρ_min` in the drag inner
  product, and for a shell that starts on the branch (`X(0) = X_m(0)`, true at the sphere).
- The moving-minimum formula assumes that the branch is differentiable and its Hessian
  invertible.
- The survival formula assumes a continuous rate and a cooling rate `ȧ` that never vanishes.
- Kramers detailed balance assumes that the saddle between wells `I` and `J` is the saddle
  between `J` and `I`, and that `det K_I > 0` at every minimum.

## Not verified

- **Simulations and numbers**: every result of Secs. 3.2-4 (designs, retrievals, robustness,
  timescales), and the numbers quoted in Sec. 2 apart from the counts of head A, the sealing
  relation and the thermal ratio.
- **Physical modelling**: the neo-Hookean and neoclassical laws, the hinge model and its
  calibration, the laminate model of Eqs. (7), (8) (the paper itself calls it a small-strain
  estimate), the phenomenological activation law, the ideal-gas treatment.
- **Existence statements cited from the literature**: existence of the branch `X_m(t)` by the
  implicit function theorem, and the Eyring-Kramers formula of Eq. (24), an asymptotic result
  of large-deviation theory. The proofs use the formula only through its form.
- **Convergence**: that the master equation approaches its stationary state, and the
  classification of tipping mechanisms.
- **Non-convexity of the constrained design** (Eqs. (31), (32)): only the problem without
  material constraints is treated.

## Issue found in the manuscript

In Sec. 2.7, line 352 of the `.tex` file contains two leftover placeholder words, `E2BARRIER`
(after "`Θ/μh_pL² = 1.6 × 10⁻²¹`.") and `AGITATION` (before "The rates `k_IJ` vanish"), which
appear as literal text in the PDF.
