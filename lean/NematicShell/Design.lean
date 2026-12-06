import NematicShell.EnergyLaws

/-!
# Storage and the least-prestress design

Machine-checked versions of the design argument of Sec. 3.1 and Appendix B of
*Learning to Sculpt with Programmable Nematic Membranes*.

## A. The least-prestress problem, Eq. (design) at the ideal level

Paper: "At the ideal level the regularized problem has a unique solution, since balance is
linear and `R` strictly convex, and for `φ_g = 0` it is the programme without prestress."
The problem is `min ½ zᵀ W z` subject to `Q z = φ`, with `W` positive definite.

## B. A design without prestress stores the head as a global minimum

Paper: "For a design without prestress the head is nevertheless the global minimum ...
since every term of `H` is nonnegative ... A state of zero energy has every face at its rest
metric and every hinge at its rest angle." and "The failure is one of access, not of storage."

Not covered here: that a state with every face and hinge at rest is the head up to a rigid
motion. That rigidity statement needs the combinatorics of the mesh.
-/

open Real Finset Matrix

namespace NematicShell

/-! ## A. The least-prestress problem -/

section LeastPrestress

variable {m n : Type*} [Fintype m] [Fintype n]

/-- The prestress regularizer `R(z) = ½ zᵀ W z`. -/
noncomputable def prestress (W : Matrix n n ℝ) (z : n → ℝ) : ℝ := (1 / 2) * (z ⬝ᵥ W *ᵥ z)

/-- Positive definiteness of `W`, written on vectors. -/
def PosDefQuad (W : Matrix n n ℝ) : Prop := ∀ x : n → ℝ, x ≠ 0 → 0 < x ⬝ᵥ W *ᵥ x

lemma prestress_smul (W : Matrix n n ℝ) (c : ℝ) (z : n → ℝ) :
    prestress W (c • z) = c ^ 2 * prestress W z := by
  simp only [prestress, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]
  ring

/-- Parallelogram law of a quadratic form; no symmetry of `W` is needed. -/
lemma prestress_parallelogram (W : Matrix n n ℝ) (a b : n → ℝ) :
    prestress W (a + b) + prestress W (a - b) = 2 * prestress W a + 2 * prestress W b := by
  simp only [prestress, mulVec_add, mulVec_sub, dotProduct_add, add_dotProduct,
    dotProduct_sub, sub_dotProduct]
  ring

omit [Fintype m] in
/-- Uniqueness: two minimizers of the prestress under the same balance equations coincide. -/
lemma least_prestress_unique {W : Matrix n n ℝ} (hW : PosDefQuad W) {Q : Matrix m n ℝ}
    {z₁ z₂ : n → ℝ} {φ' : m → ℝ} (h₁ : Q *ᵥ z₁ = φ') (h₂ : Q *ᵥ z₂ = φ')
    (hmin₁ : ∀ z, Q *ᵥ z = φ' → prestress W z₁ ≤ prestress W z)
    (hmin₂ : ∀ z, Q *ᵥ z = φ' → prestress W z₂ ≤ prestress W z) : z₁ = z₂ := by
  -- the midpoint is feasible
  have hmid : Q *ᵥ ((1 / 2 : ℝ) • (z₁ + z₂)) = φ' := by
    rw [mulVec_smul, mulVec_add, h₁, h₂, ← two_smul ℝ φ', smul_smul]
    norm_num
  have e₁ := hmin₁ _ hmid
  have e₂ := hmin₁ _ h₂
  have e₃ := hmin₂ _ h₁
  have par := prestress_parallelogram W z₁ z₂
  rw [prestress_smul] at e₁
  -- so the prestress of the difference is not positive
  have hle : prestress W (z₁ - z₂) ≤ 0 := by nlinarith
  by_contra hne
  have := hW _ (sub_ne_zero.2 hne)
  unfold prestress at hle
  linarith

/-- Symmetry moves `W` across the dot product. -/
lemma dotProduct_mulVec_symm {W : Matrix n n ℝ} (hW : Wᵀ = W) (a b : n → ℝ) :
    a ⬝ᵥ W *ᵥ b = b ⬝ᵥ W *ᵥ a := by
  rw [dotProduct_mulVec, ← mulVec_transpose, hW, dotProduct_comm]

/-- Around a point `zs` of the form `W zs = Qᵀ ν` that satisfies balance, the prestress of
every balanced `z` splits exactly into that of `zs` and that of `z - zs`. -/
lemma prestress_split {W : Matrix n n ℝ} (hW : Wᵀ = W) {Q : Matrix m n ℝ} {φ' : m → ℝ}
    {z zs : n → ℝ} {ν : m → ℝ} (hz : Q *ᵥ z = φ') (hzs : Q *ᵥ zs = φ')
    (hkkt : W *ᵥ zs = Qᵀ *ᵥ ν) :
    prestress W z = prestress W zs + prestress W (z - zs) := by
  have hd : Q *ᵥ (z - zs) = 0 := by rw [mulVec_sub, hz, hzs, sub_self]
  -- the cross term vanishes because `z - zs` lies in the null space of `Q`
  have hcross : (z - zs) ⬝ᵥ W *ᵥ zs = 0 := by
    rw [hkkt, dotProduct_mulVec, vecMul_transpose, hd, zero_dotProduct]
  have hcross' : zs ⬝ᵥ W *ᵥ (z - zs) = 0 := by rw [dotProduct_mulVec_symm hW, hcross]
  have hz' : z = zs + (z - zs) := by abel
  conv_lhs => rw [hz']
  simp only [prestress, mulVec_add, dotProduct_add, add_dotProduct] at hcross hcross' ⊢
  rw [hcross, hcross']
  ring

/-- The stationary point of the Lagrangian is the unique least-prestress programme. This
covers the closed form `z = W⁻¹ Qᵀ (Q W⁻¹ Qᵀ)⁺ φ_g` of Appendix B, which has this form. -/
lemma least_prestress_of_kkt {W : Matrix n n ℝ} (hWs : Wᵀ = W) (hW : PosDefQuad W)
    {Q : Matrix m n ℝ} {φ' : m → ℝ} {zs : n → ℝ} {ν : m → ℝ} (hzs : Q *ᵥ zs = φ')
    (hkkt : W *ᵥ zs = Qᵀ *ᵥ ν) {z : n → ℝ} (hz : Q *ᵥ z = φ') :
    prestress W zs ≤ prestress W z ∧ (prestress W z = prestress W zs ↔ z = zs) := by
  rw [prestress_split hWs hz hzs hkkt]
  have hnn : 0 ≤ prestress W (z - zs) := by
    by_cases h : z - zs = 0
    · simp [h, prestress]
    · have := hW _ h
      unfold prestress
      positivity
  refine ⟨by linarith, ⟨fun h => ?_, fun h => by simp [h, prestress]⟩⟩
  by_contra hne
  have := hW _ (sub_ne_zero.2 hne)
  unfold prestress at h
  linarith

/-- Without a load (vented shell, or sealed at pressure balance), the least-prestress
programme is the one without prestress, `z = 0`: it has zero prestress and every other
programme has more. -/
lemma least_prestress_zero_load {W : Matrix n n ℝ} (hW : PosDefQuad W) (z : n → ℝ) :
    prestress W 0 ≤ prestress W z ∧ (prestress W z = prestress W 0 ↔ z = 0) := by
  have h0 : prestress W 0 = 0 := by simp [prestress]
  rw [h0]
  refine ⟨?_, ⟨fun h => ?_, fun h => by simp [h, prestress]⟩⟩
  · by_cases h : z = 0
    · simp [h, prestress]
    · have := hW _ h
      unfold prestress
      positivity
  · by_contra hne
    have := hW _ hne
    unfold prestress at h
    linarith

end LeastPrestress

/-! ## B. Storage: the full shell energy

The energy of the paper, `H = H_m + H_b + H_g + H_s`, over a mesh with faces `ι`, hinges `κ`
and contact pairs `P`. The configuration space `C` is arbitrary; the model only needs, for
every configuration, the principal stretches of each face relative to its rest shape, the
dihedral angle of each hinge, the enclosed volume and the distance of each contact pair. -/

section Storage

/-- Rest data and geometry of a programmed shell. `pgas` is `p_e` for a shell sealed at room
temperature with `Π = p_e`, and `0` for a vented shell. -/
structure Shell (C ι κ P : Type*) where
  /-- Membrane weight `μ h Ā_i / 2` of face `i`. -/
  w : ι → ℝ
  /-- Principal stretches of face `i` relative to its rest shape. -/
  l₁ : ι → C → ℝ
  l₂ : ι → C → ℝ
  /-- Stiffness `k_e` of hinge `e`. -/
  k : κ → ℝ
  /-- Dihedral angle of hinge `e` and its rest angle. -/
  θ : κ → C → ℝ
  θbar : κ → ℝ
  /-- Gas: pressure, room temperature, head volume and enclosed volume. -/
  pgas : ℝ
  Tenv : ℝ
  Vs : ℝ
  V : C → ℝ
  /-- Contact: barrier stiffness, ranges and pair distances. -/
  κs : ℝ
  dhat : P → ℝ
  d : P → C → ℝ

/-- The physical hypotheses on a shell. -/
structure Shell.Valid {C ι κ P : Type*} (S : Shell C ι κ P) : Prop where
  w_pos : ∀ i, 0 < S.w i
  l₁_pos : ∀ i X, 0 < S.l₁ i X
  l₂_pos : ∀ i X, 0 < S.l₂ i X
  k_pos : ∀ e, 0 < S.k e
  θ_mem : ∀ e X, S.θ e X ∈ Set.Ioo (-π) π
  θbar_mem : ∀ e, S.θbar e ∈ Set.Ioo (-π) π
  pgas_nonneg : 0 ≤ S.pgas
  Tenv_ne : S.Tenv ≠ 0
  Vs_pos : 0 < S.Vs
  V_pos : ∀ X, 0 < S.V X
  κs_pos : 0 < S.κs
  dhat_pos : ∀ p, 0 < S.dhat p
  d_pos : ∀ p X, 0 < S.d p X

variable {C ι κ P : Type*} [Fintype ι] [Fintype κ] [Fintype P]

/-- The total energy `H = H_m + H_b + H_g + H_s` at room temperature. -/
noncomputable def Shell.energy (S : Shell C ι κ P) (X : C) : ℝ :=
  (∑ i, S.w i * membraneDensity (S.l₁ i X) (S.l₂ i X)) +
  (∑ e, S.k e * hingeShape (S.θ e X) (S.θbar e)) +
  gasEnergy S.pgas S.pgas S.Vs S.Tenv S.Tenv (S.V X) +
  (∑ p, barrier S.κs (S.dhat p) (S.d p X))

/-- The barrier is zero exactly out of range. -/
lemma barrier_eq_zero_iff {κ dhat d : ℝ} (hκ : 0 < κ) (hd : 0 < d) (hdhat : 0 < dhat) :
    barrier κ dhat d = 0 ↔ dhat ≤ d := by
  unfold barrier
  split_ifs with h
  · simp only [not_le.2 h, iff_false]
    have hl : log (d / dhat) < 0 := log_neg (by positivity) ((div_lt_one hdhat).2 h)
    have hs : 0 < (d - dhat) ^ 2 := by
      have : d - dhat ≠ 0 := by linarith
      positivity
    nlinarith [mul_pos hκ hs]
  · simp [not_lt.1 h]

omit [Fintype ι] [Fintype κ] [Fintype P] in
lemma gas_part_nonneg {S : Shell C ι κ P} (hS : S.Valid) (X : C) :
    0 ≤ gasEnergy S.pgas S.pgas S.Vs S.Tenv S.Tenv (S.V X) :=
  gasEnergy_stored_nonneg hS.pgas_nonneg hS.Tenv_ne hS.Vs_pos (hS.V_pos X)

omit [Fintype ι] [Fintype κ] [Fintype P] in
lemma gas_part_eq_zero_iff {S : Shell C ι κ P} (hS : S.Valid) (X : C) :
    gasEnergy S.pgas S.pgas S.Vs S.Tenv S.Tenv (S.V X) = 0 ↔ S.pgas = 0 ∨ S.V X = S.Vs := by
  rcases hS.pgas_nonneg.eq_or_lt with h | h
  · simp only [← h, true_or, iff_true]
    rw [gasEnergy_stored 0 S.Tenv hS.Tenv_ne hS.Vs_pos]
    ring
  · rw [gasEnergy_stored_eq_zero_iff h hS.Tenv_ne hS.Vs_pos (hS.V_pos X)]
    simp [h.ne']

/-- Every term of the energy is nonnegative. -/
lemma Shell.energy_nonneg {S : Shell C ι κ P} (hS : S.Valid) (X : C) : 0 ≤ S.energy X := by
  have h1 : 0 ≤ ∑ i, S.w i * membraneDensity (S.l₁ i X) (S.l₂ i X) :=
    sum_nonneg fun i _ => mul_nonneg (hS.w_pos i).le
      (membraneDensity_nonneg (hS.l₁_pos i X) (hS.l₂_pos i X))
  have h2 : 0 ≤ ∑ e, S.k e * hingeShape (S.θ e X) (S.θbar e) :=
    sum_nonneg fun e _ => mul_nonneg (hS.k_pos e).le (hingeShape_nonneg _ _)
  have h4 : 0 ≤ ∑ p, barrier S.κs (S.dhat p) (S.d p X) :=
    sum_nonneg fun p _ => barrier_nonneg hS.κs_pos.le (hS.d_pos p X) (hS.dhat_pos p)
  have := gas_part_nonneg hS X
  unfold Shell.energy
  linarith

/-- A state has zero energy exactly when every face is at its rest shape, every hinge at its
rest angle, the gas at its stored volume (if sealed), and no contact pair within range. -/
lemma Shell.energy_eq_zero_iff {S : Shell C ι κ P} (hS : S.Valid) (X : C) :
    S.energy X = 0 ↔
      (∀ i, S.l₁ i X = 1 ∧ S.l₂ i X = 1) ∧ (∀ e, S.θ e X = S.θbar e) ∧
      (S.pgas = 0 ∨ S.V X = S.Vs) ∧ (∀ p, S.dhat p ≤ S.d p X) := by
  have n1 : ∀ i ∈ (univ : Finset ι), 0 ≤ S.w i * membraneDensity (S.l₁ i X) (S.l₂ i X) :=
    fun i _ => mul_nonneg (hS.w_pos i).le
      (membraneDensity_nonneg (hS.l₁_pos i X) (hS.l₂_pos i X))
  have n2 : ∀ e ∈ (univ : Finset κ), 0 ≤ S.k e * hingeShape (S.θ e X) (S.θbar e) :=
    fun e _ => mul_nonneg (hS.k_pos e).le (hingeShape_nonneg _ _)
  have n4 : ∀ p ∈ (univ : Finset P), 0 ≤ barrier S.κs (S.dhat p) (S.d p X) :=
    fun p _ => barrier_nonneg hS.κs_pos.le (hS.d_pos p X) (hS.dhat_pos p)
  have s1 := sum_nonneg n1
  have s2 := sum_nonneg n2
  have s4 := sum_nonneg n4
  have g := gas_part_nonneg hS X
  -- the energy vanishes exactly when each of the four nonnegative parts does
  have split : S.energy X = 0 ↔
      (∑ i, S.w i * membraneDensity (S.l₁ i X) (S.l₂ i X)) = 0 ∧
      (∑ e, S.k e * hingeShape (S.θ e X) (S.θbar e)) = 0 ∧
      gasEnergy S.pgas S.pgas S.Vs S.Tenv S.Tenv (S.V X) = 0 ∧
      (∑ p, barrier S.κs (S.dhat p) (S.d p X)) = 0 := by
    unfold Shell.energy
    constructor
    · intro h
      refine ⟨?_, ?_, ?_, ?_⟩ <;> linarith
    · rintro ⟨a, b, c, d⟩
      rw [a, b, c, d]
      ring
  rw [split, sum_eq_zero_iff_of_nonneg n1, sum_eq_zero_iff_of_nonneg n2,
    sum_eq_zero_iff_of_nonneg n4, gas_part_eq_zero_iff hS X]
  simp only [mem_univ, true_implies]
  -- each term: a positive weight times a density that vanishes only at rest
  have f1 : ∀ i, S.w i * membraneDensity (S.l₁ i X) (S.l₂ i X) = 0 ↔
      S.l₁ i X = 1 ∧ S.l₂ i X = 1 := fun i => by
    rw [mul_eq_zero, or_iff_right (hS.w_pos i).ne',
      membraneDensity_eq_zero_iff (hS.l₁_pos i X) (hS.l₂_pos i X)]
  have f2 : ∀ e, S.k e * hingeShape (S.θ e X) (S.θbar e) = 0 ↔ S.θ e X = S.θbar e :=
    fun e => by
      rw [mul_eq_zero, or_iff_right (hS.k_pos e).ne',
        hingeShape_eq_zero_iff (hS.θ_mem e X) (hS.θbar_mem e)]
  have f4 : ∀ p, barrier S.κs (S.dhat p) (S.d p X) = 0 ↔ S.dhat p ≤ S.d p X := fun p =>
    barrier_eq_zero_iff hS.κs_pos (hS.d_pos p X) (hS.dhat_pos p)
  simp only [f1, f2, f4]

/-- A head of zero energy is a global minimum of the energy. -/
theorem Shell.isMinOn_of_energy_eq_zero {S : Shell C ι κ P} (hS : S.Valid) {Xs : C}
    (h : S.energy Xs = 0) : IsMinOn S.energy Set.univ Xs :=
  isMinOn_univ_iff.2 fun X => by rw [h]; exact S.energy_nonneg hS X

/-- "The failure is one of access, not of storage": for a design without prestress, any
state with a face off its rest shape or a hinge off its rest angle has strictly higher
energy than the head. -/
lemma Shell.energy_lt_of_not_rest {S : Shell C ι κ P} (hS : S.Valid) {Xs X : C}
    (h : S.energy Xs = 0)
    (hX : (∃ i, ¬(S.l₁ i X = 1 ∧ S.l₂ i X = 1)) ∨ ∃ e, S.θ e X ≠ S.θbar e) :
    S.energy Xs < S.energy X := by
  rw [h]
  refine lt_of_le_of_ne (S.energy_nonneg hS X) (Ne.symm fun h0 => ?_)
  obtain ⟨hf, hh, -, -⟩ := (S.energy_eq_zero_iff hS X).1 h0
  rcases hX with ⟨i, hi⟩ | ⟨e, he⟩
  · exact hi (hf i)
  · exact he (hh e)

end Storage

end NematicShell
