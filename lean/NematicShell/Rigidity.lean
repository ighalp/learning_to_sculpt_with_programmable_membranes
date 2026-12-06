import Mathlib

/-!
# Rigidity: a state of zero energy is the head up to a rigid motion

Machine-checked version of the last step of the storage argument of Sec. 3.1 of
*Learning to Sculpt with Programmable Nematic Membranes*:

"A state of zero energy has every face at its rest metric and every hinge at its rest angle,
and since the faces are connected through their hinges, it is the head up to a rigid motion."

## Set-up

Positions are vectors of `ℝ³` (`Fin 3 → ℝ`). A hinge `e` joins the face `fi e` with vertices
`{a, b, c}` and the face `fj e` with vertices `{a, b, d}` along the shared edge `ab`. With
`u = x_b - x_a`, `p = x_c - x_a`, `q = x_d - x_a`, the faces have normals `u × p` and `u × q`,
and the signed dihedral angle is the angle from the first normal to the second, measured
about the edge direction `u`:

`θ = arg(cos-part + i sin-part)`, with
`cos-part = (u × p) · (u × q)` and `sin-part = ((u × p) × (u × q)) · u / |u|`.

For consistently oriented faces `(a, b, c)` and `(b, a, d)` the second normal is
`-(u × q)`, which shifts `θ` by `π` and does not affect equality of angles.

## Results

* `face_motion_exists`: two congruent nondegenerate triangles are related by a proper rigid
  motion (rotation in `SO(3)` plus translation).
* `hinge_propagate`: a proper motion that carries one face of a hinge to its place carries
  the other face too, if the hinge has its rest data.
* `hinge_data_of_angle`: equal face metrics and equal signed dihedral angle give equal hinge
  data.
* `rigidity`: on a mesh whose faces are connected through hinges, if every face has its rest
  metric and every hinge its rest angle, one proper rigid motion carries the head to the state.
-/

open Matrix Set

namespace NematicShell

local notation "V3" => Fin 3 → ℝ

/-! ## A. Proper rigid motions -/

/-- A proper rigid motion `x ↦ R x + t` with `R ∈ SO(3)`. -/
structure Motion where
  R : Matrix (Fin 3) (Fin 3) ℝ
  t : V3
  orth : Rᵀ * R = 1
  det_one : R.det = 1

/-- The action of a motion on a point. -/
def Motion.apply (M : Motion) (x : V3) : V3 := M.R *ᵥ x + M.t

lemma Motion.dot_map (M : Motion) (x y : V3) : (M.R *ᵥ x) ⬝ᵥ (M.R *ᵥ y) = x ⬝ᵥ y := by
  rw [dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, M.orth, one_mulVec]

/-- The cofactor identity `(M a) × (M b) = (adj M)ᵀ (a × b)`. -/
lemma cross_mulVec (A : Matrix (Fin 3) (Fin 3) ℝ) (a b : V3) :
    crossProduct (A *ᵥ a) (A *ᵥ b) = (adjugate A)ᵀ *ᵥ crossProduct a b := by
  ext i
  fin_cases i <;>
    simp [cross_apply, mulVec, dotProduct, Fin.sum_univ_three, adjugate_fin_three] <;> ring

/-- A rotation preserves the cross product. -/
lemma Motion.cross_map (M : Motion) (a b : V3) :
    M.R *ᵥ crossProduct a b = crossProduct (M.R *ᵥ a) (M.R *ᵥ b) := by
  have hinv : M.R⁻¹ = M.Rᵀ := inv_eq_left_inv M.orth
  have hadj : adjugate M.R = M.Rᵀ := by
    rw [← hinv, inv_def, M.det_one]
    simp
  rw [cross_mulVec, hadj, transpose_transpose]

lemma Motion.map_sub (M : Motion) (x y : V3) : M.apply x - M.apply y = M.R *ᵥ (x - y) := by
  simp only [Motion.apply, mulVec_sub]
  abel

/-! ## B. Frames of a face -/

/-- The frame of a face: the matrix with columns `u`, `p`, `u × p`. -/
def frame (u p : V3) : Matrix (Fin 3) (Fin 3) ℝ :=
  Matrix.of fun i j => ![u, p, crossProduct u p] j i

lemma frame_mulVec_e0 (u p : V3) : frame u p *ᵥ ![1, 0, 0] = u := by
  ext i
  simp [frame, mulVec, dotProduct, Fin.sum_univ_three]

lemma frame_mulVec_e1 (u p : V3) : frame u p *ᵥ ![0, 1, 0] = p := by
  ext i
  simp [frame, mulVec, dotProduct, Fin.sum_univ_three]

lemma det_frame (u p : V3) : (frame u p).det = crossProduct u p ⬝ᵥ crossProduct u p := by
  simp [frame, det_fin_three, cross_apply, dotProduct, Fin.sum_univ_three]
  ring

/-- The Gram matrix of a frame depends only on `u·u`, `u·p`, `p·p`. -/
lemma frame_gram (u p : V3) :
    (frame u p)ᵀ * frame u p =
      !![u ⬝ᵥ u, u ⬝ᵥ p, 0; u ⬝ᵥ p, p ⬝ᵥ p, 0;
        0, 0, u ⬝ᵥ u * (p ⬝ᵥ p) - u ⬝ᵥ p * (u ⬝ᵥ p)] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [frame, Matrix.mul_apply, Fin.sum_univ_three, dotProduct, cross_apply, Function.swap] <;> ring

/-- The area of a face (squared, times four) from its Gram entries. -/
lemma cross_self_dot (u p : V3) :
    crossProduct u p ⬝ᵥ crossProduct u p = u ⬝ᵥ u * (p ⬝ᵥ p) - u ⬝ᵥ p * (u ⬝ᵥ p) := by
  rw [cross_dot_cross, dotProduct_comm p u]

/-! ## C. One face: congruent triangles are related by a proper motion -/

/-- Two triangles with equal Gram data, the first nondegenerate, are related by a proper
rigid motion. -/
theorem face_motion_exists {xa xb xc ya yb yc : V3}
    (huu : (xb - xa) ⬝ᵥ (xb - xa) = (yb - ya) ⬝ᵥ (yb - ya))
    (hup : (xb - xa) ⬝ᵥ (xc - xa) = (yb - ya) ⬝ᵥ (yc - ya))
    (hpp : (xc - xa) ⬝ᵥ (xc - xa) = (yc - ya) ⬝ᵥ (yc - ya))
    (hnd : crossProduct (xb - xa) (xc - xa) ⬝ᵥ crossProduct (xb - xa) (xc - xa) ≠ 0) :
    ∃ M : Motion, M.apply xa = ya ∧ M.apply xb = yb ∧ M.apply xc = yc := by
  set F := frame (xb - xa) (xc - xa) with hF
  set F' := frame (yb - ya) (yc - ya) with hF'
  have hdetF : F.det ≠ 0 := by rwa [hF, det_frame]
  have hunit : IsUnit F.det := isUnit_iff_ne_zero.2 hdetF
  have hgram : F'ᵀ * F' = Fᵀ * F := by rw [hF, hF', frame_gram, frame_gram, huu, hup, hpp]
  have hdet : F'.det = F.det := by
    rw [hF, hF', det_frame, det_frame, cross_self_dot, cross_self_dot, huu, hup, hpp]
  set R := F' * F⁻¹ with hR
  have horth : Rᵀ * R = 1 := by
    calc Rᵀ * R = (F⁻¹)ᵀ * (F'ᵀ * F') * F⁻¹ := by
          simp only [hR, transpose_mul, Matrix.mul_assoc]
      _ = (F⁻¹)ᵀ * (Fᵀ * F) * F⁻¹ := by rw [hgram]
      _ = (F * F⁻¹)ᵀ * (F * F⁻¹) := by simp only [transpose_mul, Matrix.mul_assoc]
      _ = 1 := by rw [mul_nonsing_inv _ hunit, transpose_one, Matrix.one_mul]
  have hdetR : R.det = 1 := by
    rw [hR, det_mul, det_nonsing_inv, hdet, Ring.inverse_eq_inv', mul_inv_cancel₀ hdetF]
  -- `R` carries the edges `u`, `p` of the first triangle to those of the second
  have hRu : R *ᵥ (xb - xa) = yb - ya := by
    have e0 := frame_mulVec_e0 (xb - xa) (xc - xa)
    rw [← hF] at e0
    rw [← e0, hR, mulVec_mulVec, Matrix.mul_assoc, nonsing_inv_mul _ hunit, Matrix.mul_one,
      hF', frame_mulVec_e0]
  have hRp : R *ᵥ (xc - xa) = yc - ya := by
    have e1 := frame_mulVec_e1 (xb - xa) (xc - xa)
    rw [← hF] at e1
    rw [← e1, hR, mulVec_mulVec, Matrix.mul_assoc, nonsing_inv_mul _ hunit, Matrix.mul_one,
      hF', frame_mulVec_e1]
  refine ⟨⟨R, ya - R *ᵥ xa, horth, hdetR⟩, ?_, ?_, ?_⟩ <;> simp only [Motion.apply]
  · abel
  · rw [mulVec_sub] at hRu
    rw [← sub_eq_zero]
    rw [← sub_eq_zero] at hRu
    rw [← hRu]
    abel
  · rw [mulVec_sub] at hRp
    rw [← sub_eq_zero]
    rw [← sub_eq_zero] at hRp
    rw [← hRp]
    abel

/-! ## D. Across a hinge -/

/-- A vector orthogonal to `u`, `p` and `u × p` vanishes when `u × p ≠ 0`. -/
lemma eq_zero_of_orthogonal_frame {u p v : V3} (hu : v ⬝ᵥ u = 0) (hp : v ⬝ᵥ p = 0)
    (hn : v ⬝ᵥ crossProduct u p = 0)
    (hnd : crossProduct u p ⬝ᵥ crossProduct u p ≠ 0) : v = 0 := by
  -- `|n|² v = (v·n) n + n × ((v·p) u - (v·u) p)` with `n = u × p`
  have key : (crossProduct u p ⬝ᵥ crossProduct u p) • v =
      (v ⬝ᵥ crossProduct u p) • crossProduct u p +
        crossProduct (crossProduct u p) ((v ⬝ᵥ p) • u - (v ⬝ᵥ u) • p) := by
    ext i
    fin_cases i <;> simp [cross_apply, dotProduct, Fin.sum_univ_three] <;> ring
  rw [hu, hp, hn, zero_smul, zero_smul, zero_smul, sub_zero, map_zero, zero_add] at key
  exact (smul_eq_zero.1 key).resolve_left hnd

/-- A proper motion carrying the face `{a, b, c}` of a hinge to its place carries the apex
`d` of the other face too, when the hinge data `u·q`, `p·q` and `q·(u × p)` agree. -/
theorem hinge_propagate (M : Motion) {xa xb xc xd ya yb yc yd : V3}
    (ha : M.apply xa = ya) (hb : M.apply xb = yb) (hc : M.apply xc = yc)
    (huq : (xb - xa) ⬝ᵥ (xd - xa) = (yb - ya) ⬝ᵥ (yd - ya))
    (hpq : (xc - xa) ⬝ᵥ (xd - xa) = (yc - ya) ⬝ᵥ (yd - ya))
    (htr : (xd - xa) ⬝ᵥ crossProduct (xb - xa) (xc - xa) =
      (yd - ya) ⬝ᵥ crossProduct (yb - ya) (yc - ya))
    (hnd : crossProduct (yb - ya) (yc - ya) ⬝ᵥ crossProduct (yb - ya) (yc - ya) ≠ 0) :
    M.apply xd = yd := by
  have hu : M.R *ᵥ (xb - xa) = yb - ya := by rw [← M.map_sub, hb, ha]
  have hp : M.R *ᵥ (xc - xa) = yc - ya := by rw [← M.map_sub, hc, ha]
  have hn : M.R *ᵥ crossProduct (xb - xa) (xc - xa) = crossProduct (yb - ya) (yc - ya) := by
    rw [M.cross_map, hu, hp]
  -- `v = R q - q'` is orthogonal to the frame of the image face
  set v := M.R *ᵥ (xd - xa) - (yd - ya) with hv
  have e1 : (M.R *ᵥ (xd - xa)) ⬝ᵥ (yb - ya) = (yd - ya) ⬝ᵥ (yb - ya) := by
    conv_lhs => rw [← hu]
    rw [M.dot_map, dotProduct_comm, huq, dotProduct_comm]
  have e2 : (M.R *ᵥ (xd - xa)) ⬝ᵥ (yc - ya) = (yd - ya) ⬝ᵥ (yc - ya) := by
    conv_lhs => rw [← hp]
    rw [M.dot_map, dotProduct_comm, hpq, dotProduct_comm]
  have h1 : v ⬝ᵥ (yb - ya) = 0 := by rw [hv, sub_dotProduct, e1, sub_self]
  have h2 : v ⬝ᵥ (yc - ya) = 0 := by rw [hv, sub_dotProduct, e2, sub_self]
  have h3 : v ⬝ᵥ crossProduct (yb - ya) (yc - ya) = 0 := by
    rw [hv, sub_dotProduct, ← hn, M.dot_map, htr, hn, sub_self]
  have hv0 := eq_zero_of_orthogonal_frame h1 h2 h3 hnd
  rw [hv, sub_eq_zero, ← M.map_sub, ha] at hv0
  rw [sub_eq_iff_eq_add] at hv0
  rw [hv0]
  abel

/-! ## E. From the signed dihedral angle to the hinge data -/

/-- The signed dihedral angle of a hinge with edge `u` and wings `p`, `q`. -/
noncomputable def dihedral (u p q : V3) : ℝ :=
  Complex.arg ⟨crossProduct u p ⬝ᵥ crossProduct u q,
    crossProduct (crossProduct u p) (crossProduct u q) ⬝ᵥ u / √(u ⬝ᵥ u)⟩

lemma dihedral_cos_part (u p q : V3) :
    crossProduct u p ⬝ᵥ crossProduct u q = u ⬝ᵥ u * (p ⬝ᵥ q) - u ⬝ᵥ q * (p ⬝ᵥ u) :=
  cross_dot_cross u p u q

lemma dihedral_sin_part (u p q : V3) :
    crossProduct (crossProduct u p) (crossProduct u q) ⬝ᵥ u =
      u ⬝ᵥ u * (q ⬝ᵥ crossProduct u p) := by
  simp [cross_apply, dotProduct, Fin.sum_univ_three]
  ring

/-- `|n_i|² |n_j|² = (n_i·n_j)² + |u|² (q·(u × p))²`, in Gram entries. -/
lemma dihedral_norm_identity (u p q : V3) :
    (u ⬝ᵥ u * (p ⬝ᵥ q) - u ⬝ᵥ q * (p ⬝ᵥ u)) ^ 2 + u ⬝ᵥ u * (q ⬝ᵥ crossProduct u p) ^ 2 =
      (u ⬝ᵥ u * (p ⬝ᵥ p) - u ⬝ᵥ p * (u ⬝ᵥ p)) * (u ⬝ᵥ u * (q ⬝ᵥ q) - u ⬝ᵥ q * (u ⬝ᵥ q)) := by
  simp [cross_apply, dotProduct, Fin.sum_univ_three]
  ring

lemma dot_self_nonneg (v : V3) : 0 ≤ v ⬝ᵥ v := by
  simp only [dotProduct, Fin.sum_univ_three]
  exact add_nonneg (add_nonneg (mul_self_nonneg _) (mul_self_nonneg _)) (mul_self_nonneg _)

lemma dot_self_pos_of_cross {u p : V3} (h : crossProduct u p ⬝ᵥ crossProduct u p ≠ 0) :
    0 < u ⬝ᵥ u := by
  rcases (dot_self_nonneg u).eq_or_lt with h0 | h0
  · exfalso
    apply h
    have : u = 0 := by
      have := dot_self_nonneg u
      ext i
      simp only [dotProduct, Fin.sum_univ_three] at h0
      fin_cases i <;> simp <;> nlinarith [mul_self_nonneg (u 0), mul_self_nonneg (u 1),
        mul_self_nonneg (u 2)]
    simp [this]
  · exact h0

/-- Equal face metrics and an equal signed dihedral angle give equal hinge data
`p·q` and `q·(u × p)`. -/
theorem hinge_data_of_angle {u p q u' p' q' : V3}
    (huu : u ⬝ᵥ u = u' ⬝ᵥ u') (hup : u ⬝ᵥ p = u' ⬝ᵥ p') (hpp : p ⬝ᵥ p = p' ⬝ᵥ p')
    (huq : u ⬝ᵥ q = u' ⬝ᵥ q') (hqq : q ⬝ᵥ q = q' ⬝ᵥ q')
    (hnd : crossProduct u p ⬝ᵥ crossProduct u p ≠ 0)
    (hθ : dihedral u p q = dihedral u' p' q') :
    p ⬝ᵥ q = p' ⬝ᵥ q' ∧ q ⬝ᵥ crossProduct u p = q' ⬝ᵥ crossProduct u' p' := by
  have hu0 : 0 < u ⬝ᵥ u := dot_self_pos_of_cross hnd
  have hs : 0 < √(u ⬝ᵥ u) := Real.sqrt_pos.2 hu0
  -- the two complex numbers have equal moduli, so equal arguments make them equal
  set z : ℂ := ⟨crossProduct u p ⬝ᵥ crossProduct u q,
    crossProduct (crossProduct u p) (crossProduct u q) ⬝ᵥ u / √(u ⬝ᵥ u)⟩ with hz
  set z' : ℂ := ⟨crossProduct u' p' ⬝ᵥ crossProduct u' q',
    crossProduct (crossProduct u' p') (crossProduct u' q') ⬝ᵥ u' / √(u' ⬝ᵥ u')⟩ with hz'
  have hsq : ∀ (a b c : V3), 0 < a ⬝ᵥ a →
      ‖(⟨crossProduct a b ⬝ᵥ crossProduct a c,
        crossProduct (crossProduct a b) (crossProduct a c) ⬝ᵥ a / √(a ⬝ᵥ a)⟩ : ℂ)‖ ^ 2 =
      (a ⬝ᵥ a * (b ⬝ᵥ b) - a ⬝ᵥ b * (a ⬝ᵥ b)) * (a ⬝ᵥ a * (c ⬝ᵥ c) - a ⬝ᵥ c * (a ⬝ᵥ c)) := by
    intro a b c ha
    rw [Complex.sq_norm, Complex.normSq_mk, dihedral_cos_part, dihedral_sin_part,
      ← dihedral_norm_identity]
    have : √(a ⬝ᵥ a) ^ 2 = a ⬝ᵥ a := Real.sq_sqrt ha.le
    field_simp
    rw [this]
    ring
  have hnorm : ‖z‖ = ‖z'‖ := by
    have h1 := hsq u p q hu0
    have h2 := hsq u' p' q' (huu ▸ hu0)
    rw [← hz] at h1
    rw [← hz'] at h2
    rw [← huu, ← hup, ← hpp, ← huq, ← hqq] at h2
    exact (pow_left_inj₀ (norm_nonneg _) (norm_nonneg _) two_ne_zero).1 (h1.trans h2.symm)
  have hzz : z = z' := Complex.ext_norm_arg hnorm hθ
  have hre := congrArg Complex.re hzz
  have him := congrArg Complex.im hzz
  simp only [hz, hz'] at hre him
  rw [dihedral_cos_part, dihedral_cos_part, dotProduct_comm p u, dotProduct_comm p' u',
    ← huu, ← huq, ← hup] at hre
  rw [dihedral_sin_part, dihedral_sin_part, ← huu, div_left_inj₀ hs.ne'] at him
  constructor
  · have : u ⬝ᵥ u * (p ⬝ᵥ q) = u ⬝ᵥ u * (p' ⬝ᵥ q') := by linarith
    exact mul_left_cancel₀ hu0.ne' this
  · exact mul_left_cancel₀ hu0.ne' him

/-! ## F. The whole shell -/

/-- A triangulated surface: faces with three vertices each, and hinges joining the face
`fi e` with vertices `{a, b, c}` to the face `fj e` with vertices `{a, b, d}`. -/
structure Mesh (Vtx Face Hinge : Type*) where
  vert : Face → Fin 3 → Vtx
  fi : Hinge → Face
  fj : Hinge → Face
  a : Hinge → Vtx
  b : Hinge → Vtx
  c : Hinge → Vtx
  d : Hinge → Vtx
  range_fi : ∀ e, range (vert (fi e)) = {a e, b e, c e}
  range_fj : ∀ e, range (vert (fj e)) = {a e, b e, d e}

variable {Vtx Face Hinge : Type*}

/-- Two faces are adjacent when a hinge joins them. -/
def Mesh.Adj (S : Mesh Vtx Face Hinge) (f g : Face) : Prop :=
  ∃ e, (S.fi e = f ∧ S.fj e = g) ∨ (S.fi e = g ∧ S.fj e = f)

/-- The data of hinge `e` in a configuration `X`: edge `u` and wings `p`, `q`. -/
def Mesh.u (S : Mesh Vtx Face Hinge) (X : Vtx → V3) (e : Hinge) : V3 := X (S.b e) - X (S.a e)
def Mesh.p (S : Mesh Vtx Face Hinge) (X : Vtx → V3) (e : Hinge) : V3 := X (S.c e) - X (S.a e)
def Mesh.q (S : Mesh Vtx Face Hinge) (X : Vtx → V3) (e : Hinge) : V3 := X (S.d e) - X (S.a e)

/-- Every face of hinge `e` has the same metric in `X` and `Y`, written in the frame of the
hinge, and the hinge has the same signed dihedral angle. -/
structure Mesh.AtRest (S : Mesh Vtx Face Hinge) (X Y : Vtx → V3) (e : Hinge) : Prop where
  uu : S.u X e ⬝ᵥ S.u X e = S.u Y e ⬝ᵥ S.u Y e
  up : S.u X e ⬝ᵥ S.p X e = S.u Y e ⬝ᵥ S.p Y e
  pp : S.p X e ⬝ᵥ S.p X e = S.p Y e ⬝ᵥ S.p Y e
  uq : S.u X e ⬝ᵥ S.q X e = S.u Y e ⬝ᵥ S.q Y e
  qq : S.q X e ⬝ᵥ S.q X e = S.q Y e ⬝ᵥ S.q Y e
  angle : dihedral (S.u X e) (S.p X e) (S.q X e) = dihedral (S.u Y e) (S.p Y e) (S.q Y e)

/-- Both faces of hinge `e` are nondegenerate (positive area) in `X`. -/
def Mesh.Nondeg (S : Mesh Vtx Face Hinge) (X : Vtx → V3) (e : Hinge) : Prop :=
  crossProduct (S.u X e) (S.p X e) ⬝ᵥ crossProduct (S.u X e) (S.p X e) ≠ 0 ∧
    crossProduct (S.u X e) (S.q X e) ⬝ᵥ crossProduct (S.u X e) (S.q X e) ≠ 0

lemma cross_self_dot_congr {u p u' p' : V3} (huu : u ⬝ᵥ u = u' ⬝ᵥ u')
    (hup : u ⬝ᵥ p = u' ⬝ᵥ p') (hpp : p ⬝ᵥ p = p' ⬝ᵥ p') :
    crossProduct u p ⬝ᵥ crossProduct u p = crossProduct u' p' ⬝ᵥ crossProduct u' p' := by
  rw [cross_self_dot, cross_self_dot, huu, hup, hpp]

/-- Swapping the wings flips the sign of the triple product. -/
lemma triple_swap (u p q : V3) :
    p ⬝ᵥ crossProduct u q = -(q ⬝ᵥ crossProduct u p) := by
  simp [cross_apply, dotProduct, Fin.sum_univ_three]
  ring

/-- Crossing a hinge: a motion that places one face places the other. -/
lemma Mesh.step (S : Mesh Vtx Face Hinge) {X Y : Vtx → V3} (M : Motion) {e : Hinge}
    (hr : S.AtRest X Y e) (hn : S.Nondeg X e) {f g : Face}
    (hfg : (S.fi e = f ∧ S.fj e = g) ∨ (S.fi e = g ∧ S.fj e = f))
    (hf : ∀ v ∈ range (S.vert f), M.apply (X v) = Y v) :
    ∀ v ∈ range (S.vert g), M.apply (X v) = Y v := by
  obtain ⟨huu, hup, hpp, huq, hqq, hang⟩ := hr
  obtain ⟨hn1, hn2⟩ := hn
  simp only [Mesh.u, Mesh.p, Mesh.q] at huu hup hpp huq hqq hang hn1 hn2
  obtain ⟨hpq, htr⟩ := hinge_data_of_angle huu hup hpp huq hqq hn1 hang
  have hnY1 : crossProduct (Y (S.b e) - Y (S.a e)) (Y (S.c e) - Y (S.a e)) ⬝ᵥ
      crossProduct (Y (S.b e) - Y (S.a e)) (Y (S.c e) - Y (S.a e)) ≠ 0 := by
    rwa [← cross_self_dot_congr huu hup hpp]
  have hnY2 : crossProduct (Y (S.b e) - Y (S.a e)) (Y (S.d e) - Y (S.a e)) ⬝ᵥ
      crossProduct (Y (S.b e) - Y (S.a e)) (Y (S.d e) - Y (S.a e)) ≠ 0 := by
    rwa [← cross_self_dot_congr huu huq hqq]
  rcases hfg with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · -- from `{a, b, c}` to `{a, b, d}`
    rw [S.range_fi] at hf
    rw [S.range_fj]
    have ha := hf (S.a e) (by simp)
    have hb := hf (S.b e) (by simp)
    have hc := hf (S.c e) (by simp)
    have hd := hinge_propagate M ha hb hc huq hpq htr hnY1
    intro v hv
    rcases hv with rfl | rfl | rfl
    exacts [ha, hb, hd]
  · -- from `{a, b, d}` to `{a, b, c}`
    rw [S.range_fj] at hf
    rw [S.range_fi]
    have ha := hf (S.a e) (by simp)
    have hb := hf (S.b e) (by simp)
    have hd := hf (S.d e) (by simp)
    have htr' : (X (S.c e) - X (S.a e)) ⬝ᵥ crossProduct (X (S.b e) - X (S.a e))
        (X (S.d e) - X (S.a e)) = (Y (S.c e) - Y (S.a e)) ⬝ᵥ crossProduct
        (Y (S.b e) - Y (S.a e)) (Y (S.d e) - Y (S.a e)) := by
      rw [triple_swap, triple_swap (Y (S.b e) - Y (S.a e)), htr]
    have hc := hinge_propagate M ha hb hd hup
      (by rw [dotProduct_comm, hpq, dotProduct_comm]) htr' hnY2
    intro v hv
    rcases hv with rfl | rfl | rfl
    exacts [ha, hb, hc]

/-- **Rigidity.** On a mesh whose faces are connected through hinges, a configuration `Y`
in which every face has the metric it has in `X` and every hinge the signed dihedral angle it
has in `X` is `X` moved by a single proper rigid motion. -/
theorem rigidity (S : Mesh Vtx Face Hinge) {X Y : Vtx → V3}
    (hconn : ∀ f g, Relation.ReflTransGen S.Adj f g) (e₀ : Hinge)
    (hr : ∀ e, S.AtRest X Y e) (hn : ∀ e, S.Nondeg X e) :
    ∃ M : Motion, ∀ f k, M.apply (X (S.vert f k)) = Y (S.vert f k) := by
  -- a motion for the first face of `e₀`
  obtain ⟨huu, hup, hpp, -, -, -⟩ := hr e₀
  have hn0 := (hn e₀).1
  simp only [Mesh.u, Mesh.p] at huu hup hpp hn0
  obtain ⟨M, ha, hb, hc⟩ := face_motion_exists huu hup hpp hn0
  refine ⟨M, fun f k => ?_⟩
  -- carry it across hinges to every face
  have base : ∀ v ∈ range (S.vert (S.fi e₀)), M.apply (X v) = Y v := by
    rw [S.range_fi]
    intro v hv
    rcases hv with rfl | rfl | rfl
    exacts [ha, hb, hc]
  have all : ∀ g, Relation.ReflTransGen S.Adj (S.fi e₀) g →
      ∀ v ∈ range (S.vert g), M.apply (X v) = Y v := by
    intro g hg
    induction hg with
    | refl => exact base
    | tail _ hadj ih =>
      obtain ⟨e, he⟩ := hadj
      exact S.step M (hr e) (hn e) he ih
  exact all f (hconn _ f) _ ⟨k, rfl⟩

end NematicShell
