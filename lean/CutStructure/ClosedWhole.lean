import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.Calculus.ContDiff.Comp
import Mathlib.Analysis.Fourier.AddCircleMulti
import Mathlib.Basic.Real.Basic
import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.LinearAlgebra.Span.Basic
import Mathlib.MeasureTheory.Integral.DivergenceTheorem
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Topology.Algebra.InfiniteSum.Constructions

/-!
# Solvability on a closed whole

The closed whole in two forms. On the periodic lattice `(ℤ/n)^D` of any dimension `D`, side `n` and spacing `h`, the
discrete Laplacian `(ΔU)(x) = ∑_i (U(x + eᵢ) + U(x - eᵢ) - 2 U(x))/h²` sums to zero over the lattice for every `U`, so
`ΔU = Λ - S` has a solution only at `Λ` the mean of `S`; `Λ ≥ 0` where `S ≥ 0`, zero only where `S` vanishes
everywhere; a uniform change `S → S + s₀` with `Λ → Λ + s₀` leaves the equation as it is; and conversely every `f` of
mean zero is `ΔU` for some `U`, unique up to a constant. On the flat torus, a box `[a, a + L]` with opposite faces
identified, the integral of `∇²U` vanishes for every periodic, twice continuously differentiable `U`, with the same
three consequences, `S` then vanishing almost everywhere where `Λ = 0`.

The field equations' static scalar part, each way its constant can enter: `ΔU = aΛ - κρ` is solvable only at
`Λ = κρ̄/a`. The trace equation's static part, `a = -2`, gives `Λ = -(κ/2)ρ̄ ≤ 0`, and exactly, `ΔW = -W³(2Λ + κρ)`
for `W = e^U`, the content's mean weighted by `W³`; general relativity's `00` component, `a = 1`, would give `Λ = κρ̄`;
Poisson's equation with no constant has a solution only where the content vanishes.
-/

namespace CutStructure.ClosedWhole

section Lattice

open scoped BigOperators

variable {D n : ℕ} [NeZero n]

/-- The unit step along axis `i` of the periodic lattice `(ℤ/n)^D`. -/
def latticeStep (i : Fin D) : Fin D → ZMod n := Pi.single i 1

/-- The discrete Laplacian on the periodic lattice of spacing `h`: `(ΔU)(x) = ∑_i (U(x + eᵢ) + U(x - eᵢ) - 2
U(x))/h²`. -/
noncomputable def latticeLaplacian (h : ℝ) (U : (Fin D → ZMod n) → ℝ) (x : Fin D → ZMod n) : ℝ :=
  ∑ i, (U (x + latticeStep i) + U (x - latticeStep i) - 2 * U x) / h ^ 2

/-- A sum over the periodic lattice is unchanged by translating the summand. -/
theorem lattice_sum_translate (U : (Fin D → ZMod n) → ℝ) (a : Fin D → ZMod n) :
    ∑ x, U (x + a) = ∑ x, U x :=
  Fintype.sum_equiv (Equiv.addRight a) _ _ fun _ => rfl

/-- The discrete Laplacian sums to zero over the periodic lattice, for every `U`. -/
theorem lattice_sum_laplacian (h : ℝ) (U : (Fin D → ZMod n) → ℝ) : ∑ x, latticeLaplacian h U x = 0 := by
  unfold latticeLaplacian
  rw [Finset.sum_comm]
  refine Finset.sum_eq_zero fun i _ => ?_
  rw [← Finset.sum_div, Finset.sum_sub_distrib, Finset.sum_add_distrib, lattice_sum_translate]
  simp_rw [sub_eq_add_neg _ (latticeStep i)]
  rw [lattice_sum_translate, ← Finset.mul_sum]
  ring

/-- `filtered.closed-whole-solvability`: on the periodic lattice `ΔU = Λ - S` has a solution only if `Λ` is the mean
of `S`. -/
theorem lattice_solvable_only_at_mean (h Λ : ℝ) (S U : (Fin D → ZMod n) → ℝ)
    (hU : ∀ x, latticeLaplacian h U x = Λ - S x) : Λ = (∑ x, S x) / Fintype.card (Fin D → ZMod n) := by
  have hcard : (Fintype.card (Fin D → ZMod n) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have h0 := lattice_sum_laplacian h U
  simp only [hU, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at h0
  field_simp
  linarith

/-- `filtered.closed-whole-solvability`: where `S` is never negative and `ΔU = Λ - S` is solved, `Λ ≥ 0`, with `Λ = 0`
exactly where `S` vanishes everywhere. -/
theorem lattice_constant_nonneg (h Λ : ℝ) (S U : (Fin D → ZMod n) → ℝ) (hS : ∀ x, 0 ≤ S x)
    (hU : ∀ x, latticeLaplacian h U x = Λ - S x) : 0 ≤ Λ ∧ (Λ = 0 ↔ ∀ x, S x = 0) := by
  rw [lattice_solvable_only_at_mean h Λ S U hU]
  have hcard : (0 : ℝ) < Fintype.card (Fin D → ZMod n) := Nat.cast_pos.mpr Fintype.card_pos
  refine ⟨div_nonneg (Finset.sum_nonneg fun x _ => hS x) hcard.le, ?_⟩
  rw [div_eq_zero_iff, or_iff_left hcard.ne', Finset.sum_eq_zero_iff_of_nonneg fun x _ => hS x]
  simp

omit [NeZero n] in
/-- `filtered.closed-whole-solvability`: a uniform change `S → S + s₀` with `Λ → Λ + s₀` leaves `ΔU = Λ - S`, and so
its solutions, as they are. -/
theorem lattice_uniform_change (h Λ s0 : ℝ) (S U : (Fin D → ZMod n) → ℝ) :
    (∀ x, latticeLaplacian h U x = Λ - S x) ↔ (∀ x, latticeLaplacian h U x = (Λ + s0) - (S x + s0)) := by
  simp only [add_sub_add_right_eq_sub]

omit [NeZero n] in
/-- At a maximum of a `U` whose discrete Laplacian vanishes everywhere, each neighbour along each axis holds the
maximum. -/
theorem lattice_max_step {h : ℝ} (hh : h ≠ 0) {U : (Fin D → ZMod n) → ℝ} (hlap : ∀ x, latticeLaplacian h U x = 0)
    {x : Fin D → ZMod n} (hx : ∀ y, U y ≤ U x) (i : Fin D) : U (x + latticeStep i) = U x := by
  have hh2 : 0 < h ^ 2 := by positivity
  have hterm : ∀ j ∈ Finset.univ, (U (x + latticeStep j) + U (x - latticeStep j) - 2 * U x) / h ^ 2 ≤ 0 :=
    fun j _ => div_nonpos_of_nonpos_of_nonneg (by linarith [hx (x + latticeStep j), hx (x - latticeStep j)])
      hh2.le
  have hzero := (Finset.sum_eq_zero_iff_of_nonpos hterm).mp (hlap x) i (Finset.mem_univ i)
  rw [div_eq_zero_iff, or_iff_left hh2.ne'] at hzero
  linarith [hx (x + latticeStep i), hx (x - latticeStep i)]

/-- A `U` whose discrete Laplacian vanishes everywhere is constant, so solutions of `ΔU = f` are unique up to a
constant. -/
theorem lattice_harmonic_constant {h : ℝ} (hh : h ≠ 0) {U : (Fin D → ZMod n) → ℝ}
    (hlap : ∀ x, latticeLaplacian h U x = 0) (x y : Fin D → ZMod n) : U x = U y := by
  obtain ⟨x0, -, hx0⟩ := Finset.exists_max_image Finset.univ U Finset.univ_nonempty
  have hmax : ∀ y, U y ≤ U x0 := fun y => hx0 y (Finset.mem_univ y)
  have hsteps : ∀ (i : Fin D) (k : ℕ) (z : Fin D → ZMod n), U z = U x0 → U (z + k • latticeStep i) = U x0 := by
    intro i k
    induction k with
    | zero => intro z hz; simpa using hz
    | succ k ih =>
      intro z hz
      have hk := ih z hz
      rw [succ_nsmul, ← add_assoc,
        lattice_max_step hh hlap (fun y => hk ▸ hmax y) i, hk]
  have hall : ∀ (s : Finset (Fin D)) (c : Fin D → ℕ),
      U (x0 + ∑ i ∈ s, c i • latticeStep i) = U x0 := by
    intro s c
    induction s using Finset.induction_on with
    | empty => simp
    | insert j s hj ih =>
      rw [Finset.sum_insert hj, add_comm (c j • latticeStep j), ← add_assoc]
      exact hsteps j (c j) _ ih
  have hreach : ∀ z : Fin D → ZMod n, U z = U x0 := by
    intro z
    have hz : z = x0 + ∑ i, ((z - x0) i).val • latticeStep i := by
      funext k
      simp only [Pi.add_apply, Finset.sum_apply, Pi.smul_apply, latticeStep, Pi.single_apply, smul_ite, smul_zero,
        Finset.sum_ite_eq, Finset.mem_univ, ite_true, nsmul_one, ZMod.natCast_zmod_val, Pi.sub_apply]
      abel
    rw [hz]
    exact hall Finset.univ _
  exact (hreach x).trans (hreach y).symm

/-- The discrete Laplacian as a linear map on functions on the lattice. -/
noncomputable def latticeLaplacianMap (h : ℝ) :
    ((Fin D → ZMod n) → ℝ) →ₗ[ℝ] ((Fin D → ZMod n) → ℝ) where
  toFun U := latticeLaplacian h U
  map_add' U V := by
    funext x
    simp only [latticeLaplacian, Pi.add_apply, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring
  map_smul' c U := by
    funext x
    simp only [latticeLaplacian, Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    ring

/-- The sum over the lattice, as a linear functional. -/
noncomputable def latticeSum : ((Fin D → ZMod n) → ℝ) →ₗ[ℝ] ℝ where
  toFun f := ∑ x, f x
  map_add' f g := by simp [Finset.sum_add_distrib]
  map_smul' c f := by simp [Finset.mul_sum]

/-- Conversely, every `f` of mean zero on the lattice is the discrete Laplacian of some `U`: the Laplacian's range is
the kernel of the sum, both of dimension one less than the lattice's size, its kernel being the constants. -/
theorem lattice_solvable_of_mean_zero {h : ℝ} (hh : h ≠ 0) (f : (Fin D → ZMod n) → ℝ) (hf : ∑ x, f x = 0) :
    ∃ U, ∀ x, latticeLaplacian h U x = f x := by
  set L := latticeLaplacianMap (D := D) (n := n) h
  have hker : LinearMap.ker L = Submodule.span ℝ {fun _ => (1 : ℝ)} := by
    ext U
    simp only [LinearMap.mem_ker, Submodule.mem_span_singleton]
    constructor
    · intro hU
      have hl : ∀ x, latticeLaplacian h U x = 0 := fun x => congrFun hU x
      obtain ⟨x0⟩ : Nonempty (Fin D → ZMod n) := inferInstance
      exact ⟨U x0, funext fun x => by simp [lattice_harmonic_constant hh hl x0 x]⟩
    · rintro ⟨a, rfl⟩
      funext x
      show latticeLaplacian h (a • fun _ => (1 : ℝ)) x = 0
      simp [latticeLaplacian, show a + a - 2 * a = 0 by ring]
  have hrange_le : LinearMap.range L ≤ LinearMap.ker latticeSum := by
    rintro g ⟨U, rfl⟩
    exact lattice_sum_laplacian h U
  have hsum_onto : LinearMap.range (latticeSum (D := D) (n := n)) = ⊤ := by
    refine LinearMap.range_eq_top.mpr fun r => ⟨fun _ => r / Fintype.card (Fin D → ZMod n), ?_⟩
    have hcard : (Fintype.card (Fin D → ZMod n) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
    show ∑ _x : Fin D → ZMod n, r / Fintype.card (Fin D → ZMod n) = r
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    field_simp
  have hone : (fun _ => (1 : ℝ)) ≠ (0 : (Fin D → ZMod n) → ℝ) := by
    intro h1
    have := congrFun h1 0
    simp at this
  have hdimL : Module.finrank ℝ (LinearMap.range L) + 1 = Fintype.card (Fin D → ZMod n) := by
    have := LinearMap.finrank_range_add_finrank_ker L
    rw [hker, finrank_span_singleton hone, Module.finrank_fintype_fun_eq_card] at this
    exact this
  have hdimS : Module.finrank ℝ (LinearMap.ker (latticeSum (D := D) (n := n))) + 1 =
      Fintype.card (Fin D → ZMod n) := by
    have := LinearMap.finrank_range_add_finrank_ker (latticeSum (D := D) (n := n))
    rw [hsum_onto, finrank_top, Module.finrank_self, Module.finrank_fintype_fun_eq_card] at this
    omega
  have heq : LinearMap.range L = LinearMap.ker latticeSum :=
    Submodule.eq_of_le_of_finrank_eq hrange_le (by omega)
  have hmem : f ∈ LinearMap.ker (latticeSum (D := D) (n := n)) := hf
  rw [← heq] at hmem
  obtain ⟨U, hU⟩ := hmem
  exact ⟨U, fun x => congrFun hU x⟩

end Lattice

section FieldStatic

/-! ### The field equations' static scalar part

The field equations state the depth's equation without a constant, `∇²U = -κρ` (Poisson's, `κ = 4πG/c²`), and the
trace equation with one, `R + 8πG T/c⁴ = 4Λ`. For their metric the trace equation's static part reads
`∇²U = -2Λ - κρ` at linear order and `∇²e^U = -e^{3U}(2Λ + κρ)` exactly; general relativity's `00` component would read
`∇²U = Λ - κρ`. Each way the constant can enter is carried here. -/

open scoped BigOperators

variable {D n : ℕ} [NeZero n]

/-- `field.closed-whole-solvability`: on the periodic lattice, a static scalar part `ΔU = aΛ - κρ` with `a ≠ 0`, `a`
the factor with which the constant enters the depth's equation, has a solution only at `Λ = κ ρ̄ / a`. -/
theorem lattice_constant_of_entry (h a κ Λ : ℝ) (ha : a ≠ 0) (ρ U : (Fin D → ZMod n) → ℝ)
    (hU : ∀ x, latticeLaplacian h U x = a * Λ - κ * ρ x) :
    Λ = κ * ((∑ x, ρ x) / Fintype.card (Fin D → ZMod n)) / a := by
  have hm := lattice_solvable_only_at_mean h (a * Λ) (fun x => κ * ρ x) U hU
  rw [← Finset.mul_sum, mul_div_assoc] at hm
  rw [eq_div_iff ha, mul_comm]
  exact hm

/-- `field.closed-whole-solvability`: read as the trace equation's static part gives it, `ΔU = -2Λ - κρ`, the
periodic lattice has a solution only at `Λ = -(κ/2) ρ̄`; where `κ > 0` and `ρ ≥ 0`, `Λ ≤ 0`, with `Λ = 0` exactly
where `ρ` vanishes everywhere. -/
theorem lattice_trace_reading (h κ Λ : ℝ) (hκ : 0 < κ) (ρ U : (Fin D → ZMod n) → ℝ) (hρ : ∀ x, 0 ≤ ρ x)
    (hU : ∀ x, latticeLaplacian h U x = -2 * Λ - κ * ρ x) :
    Λ = -(κ / 2) * ((∑ x, ρ x) / Fintype.card (Fin D → ZMod n)) ∧ Λ ≤ 0 ∧ (Λ = 0 ↔ ∀ x, ρ x = 0) := by
  have hc := lattice_constant_of_entry h (-2) κ Λ (by norm_num) ρ U hU
  have hS : ∀ x, 0 ≤ κ * ρ x := fun x => mul_nonneg hκ.le (hρ x)
  obtain ⟨hnonneg, hzero⟩ := lattice_constant_nonneg h (-2 * Λ) (fun x => κ * ρ x) U hS hU
  refine ⟨?_, by linarith, ?_⟩
  · rw [hc]
    ring
  · constructor
    · intro h0
      have := hzero.mp (by rw [h0]; ring)
      exact fun x => (mul_eq_zero.mp (this x)).resolve_left hκ.ne'
    · intro h0
      have := hzero.mpr fun x => by simp [h0 x]
      linarith

omit [NeZero n] in
/-- `field.closed-whole-solvability`: under the trace equation's reading a uniform change `ρ → ρ + δ` with
`Λ → Λ - κδ/2` leaves `ΔU = -2Λ - κρ`, and so its solutions, as they are: the constant moves with the content, at the
opposite sign. -/
theorem lattice_trace_uniform_change (h κ Λ δ : ℝ) (ρ U : (Fin D → ZMod n) → ℝ) :
    (∀ x, latticeLaplacian h U x = -2 * Λ - κ * ρ x) ↔
      (∀ x, latticeLaplacian h U x = -2 * (Λ - κ * δ / 2) - κ * (ρ x + δ)) := by
  have key : ∀ x, -2 * (Λ - κ * δ / 2) - κ * (ρ x + δ) = -2 * Λ - κ * ρ x := fun x => by ring
  simp only [key]

/-- `field.closed-whole-solvability`: the static trace equation exactly, `ΔW = -W³(2Λ + κρ)` for the positive
`W = e^U`, on the periodic lattice: it has a solution only at `Λ = -(κ/2) ∑ W³ρ / ∑ W³`, the content's mean weighted by
`W³`, so `Λ ≤ 0` where `κ ≥ 0` and `ρ ≥ 0`. -/
theorem lattice_trace_exact (h κ Λ : ℝ) (hκ : 0 ≤ κ) (ρ W : (Fin D → ZMod n) → ℝ) (hW : ∀ x, 0 < W x)
    (hρ : ∀ x, 0 ≤ ρ x) (hU : ∀ x, latticeLaplacian h W x = -(W x ^ 3 * (2 * Λ + κ * ρ x))) :
    Λ = -(κ / 2) * (∑ x, W x ^ 3 * ρ x) / (∑ x, W x ^ 3) ∧ Λ ≤ 0 := by
  have h0 := lattice_sum_laplacian h W
  simp only [hU, Finset.sum_neg_distrib, neg_eq_zero, mul_add, Finset.sum_add_distrib] at h0
  have hpos : 0 < ∑ x, W x ^ 3 := Finset.sum_pos (fun x _ => pow_pos (hW x) 3) Finset.univ_nonempty
  have hsplit : ∑ x, W x ^ 3 * (2 * Λ) = 2 * Λ * ∑ x, W x ^ 3 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun x _ => by ring
  have hcontent : ∑ x, W x ^ 3 * (κ * ρ x) = κ * ∑ x, W x ^ 3 * ρ x := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun x _ => by ring
  rw [hsplit, hcontent] at h0
  have hw : 0 ≤ ∑ x, W x ^ 3 * ρ x := Finset.sum_nonneg fun x _ => mul_nonneg (pow_pos (hW x) 3).le (hρ x)
  refine ⟨?_, ?_⟩
  · field_simp
    linarith
  · nlinarith [mul_nonneg hκ hw]

/-- `field.closed-whole-solvability`: read as general relativity's `00` component would give it, `ΔU = Λ - κρ`, the
lattice has a solution only at `Λ = κ ρ̄`, Einstein's static relation (Einstein 1917), never negative where `κ ≥ 0` and `ρ ≥ 0`. -/
theorem lattice_zeroth_component_reading (h κ Λ : ℝ) (hκ : 0 ≤ κ) (ρ U : (Fin D → ZMod n) → ℝ)
    (hρ : ∀ x, 0 ≤ ρ x) (hU : ∀ x, latticeLaplacian h U x = Λ - κ * ρ x) :
    Λ = κ * ((∑ x, ρ x) / Fintype.card (Fin D → ZMod n)) ∧ 0 ≤ Λ := by
  refine ⟨?_, (lattice_constant_nonneg h Λ (fun x => κ * ρ x) U (fun x => mul_nonneg hκ (hρ x)) hU).1⟩
  have hm := lattice_solvable_only_at_mean h Λ (fun x => κ * ρ x) U hU
  rw [← Finset.mul_sum, mul_div_assoc] at hm
  exact hm

/-- `field.closed-whole-solvability`: with Poisson's premise held as stated, `ΔU = -κρ` and no constant, the lattice
has a solution only where the content vanishes everywhere, so a closed whole holds no static content. -/
theorem lattice_poisson_reading (h κ : ℝ) (hκ : 0 < κ) (ρ U : (Fin D → ZMod n) → ℝ) (hρ : ∀ x, 0 ≤ ρ x)
    (hU : ∀ x, latticeLaplacian h U x = -κ * ρ x) : ∀ x, ρ x = 0 := by
  have hU' : ∀ x, latticeLaplacian h U x = 0 - κ * ρ x := fun x => by rw [hU x]; ring
  have hzero := (lattice_constant_nonneg h 0 (fun x => κ * ρ x) U (fun x => mul_nonneg hκ.le (hρ x)) hU').2
  exact fun x => (mul_eq_zero.mp (hzero.mp rfl x)).resolve_left hκ.ne'

end FieldStatic

open MeasureTheory Set UnitAddTorus

section Box

variable {n : ℕ}

/-- Inserting a coordinate `c + d` at `i` is inserting `c` and stepping `d` along axis `i`. -/
theorem insertNth_add_single (i : Fin (n + 1)) (c d : ℝ) (x : Fin n → ℝ) :
    Fin.insertNth i (c + d) x = Fin.insertNth i c x + d • Pi.single i (1 : ℝ) := by
  funext j
  by_cases h : j = i
  · subst h
    simp
  · obtain ⟨k, rfl⟩ := Fin.exists_succAbove_eq h
    simp [h]

/-- On the periodic box `[a, a + L]`, a flux, real or vector-valued, whose `i`-th component is periodic along axis `i`
has the integral of its divergence vanish, its opposite faces cancelling (the divergence theorem on a box). -/
theorem torus_integral_divergence {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (a L : Fin (n + 1) → ℝ) (hL : 0 ≤ L)
    (F : Fin (n + 1) → (Fin (n + 1) → ℝ) → E)
    (F' : Fin (n + 1) → (Fin (n + 1) → ℝ) → (Fin (n + 1) → ℝ) →L[ℝ] E)
    (hper : ∀ i x, F i (x + L i • Pi.single i 1) = F i x) (Hc : ∀ i, ContinuousOn (F i) (Icc a (a + L)))
    (Hd : ∀ x ∈ pi univ fun i => Ioo (a i) ((a + L) i), ∀ i, HasFDerivAt (F i) (F' i x) x)
    (Hi : IntegrableOn (fun x => ∑ i, F' i x (Pi.single i 1)) (Icc a (a + L))) :
    ∫ x in Icc a (a + L), ∑ i, F' i x (Pi.single i 1) = 0 := by
  have hle : a ≤ a + L := le_add_of_nonneg_right hL
  rw [integral_divergence_of_hasFDerivAt_off_countable' a (a + L) hle F F' ∅ countable_empty Hc
    (fun x hx => Hd x hx.1) Hi]
  refine Finset.sum_eq_zero fun i _ => ?_
  rw [sub_eq_zero]
  refine setIntegral_congr_fun measurableSet_Icc fun x _ => ?_
  simp only [Pi.add_apply]
  rw [insertNth_add_single, hper]

/-- The Laplacian `∑_i ∂_i ∂_i U`, through Fréchet derivatives. -/
noncomputable def boxLaplacian (U : (Fin (n + 1) → ℝ) → ℝ) (x : Fin (n + 1) → ℝ) : ℝ :=
  ∑ i, fderiv ℝ (fun y => fderiv ℝ U y (Pi.single i 1)) x (Pi.single i 1)

/-- On the flat torus the integral of `∇²U` vanishes for every periodic, twice continuously differentiable `U`. -/
theorem torus_integral_laplacian (a L : Fin (n + 1) → ℝ) (hL : 0 ≤ L) {U : (Fin (n + 1) → ℝ) → ℝ}
    (hU : ContDiff ℝ 2 U) (hper : ∀ i x, U (x + L i • Pi.single i 1) = U x) :
    ∫ x in Icc a (a + L), boxLaplacian U x = 0 := by
  set F : Fin (n + 1) → (Fin (n + 1) → ℝ) → ℝ := fun i y => fderiv ℝ U y (Pi.single i 1) with hFdef
  have hF : ∀ i, ContDiff ℝ 1 (F i) := fun i =>
    (hU.fderiv_right (m := 1) one_add_one_eq_two.le).clm_apply contDiff_const
  have hFper : ∀ i x, F i (x + L i • Pi.single i 1) = F i x := by
    intro i x
    have hfun : (fun y => U (y + L i • Pi.single i 1)) = U := funext (hper i)
    simp only [hFdef]
    rw [← fderiv_comp_add_right, hfun]
  have hcont : Continuous fun x => ∑ i, fderiv ℝ (F i) x (Pi.single i 1) :=
    continuous_finsetSum _ fun i _ => ((hF i).continuous_fderiv one_ne_zero).clm_apply continuous_const
  exact torus_integral_divergence a L hL F (fun i x => fderiv ℝ (F i) x) hFper
    (fun i => (hF i).continuous.continuousOn)
    (fun x _ i => ((hF i).differentiable one_ne_zero x).hasFDerivAt)
    (hcont.continuousOn.integrableOn_compact isCompact_Icc)

/-- The box `[a, a + L]` has volume `∏ i, L i`. -/
theorem box_volume (a L : Fin (n + 1) → ℝ) (hL : 0 ≤ L) :
    volume.real (Icc a (a + L)) = ∏ i, L i := by
  rw [Measure.real, Real.volume_Icc_pi_toReal (le_add_of_nonneg_right hL)]
  simp

/-- `filtered.closed-whole-solvability`: on the flat torus `∇²U = Λ - S` has a periodic solution only at `Λ` the mean
of `S` over the box. -/
theorem torus_solvable_only_at_mean (a L : Fin (n + 1) → ℝ) (hL : ∀ i, 0 < L i) {U : (Fin (n + 1) → ℝ) → ℝ}
    (hU : ContDiff ℝ 2 U) (hper : ∀ i x, U (x + L i • Pi.single i 1) = U x) {Λ : ℝ}
    {S : (Fin (n + 1) → ℝ) → ℝ} (hS : IntegrableOn S (Icc a (a + L)))
    (hlap : ∀ x ∈ Icc a (a + L), boxLaplacian U x = Λ - S x) :
    Λ = (∫ x in Icc a (a + L), S x) / ∏ i, L i := by
  have hL0 : 0 ≤ L := fun i => (hL i).le
  have h0 := torus_integral_laplacian a L hL0 hU hper
  rw [setIntegral_congr_fun measurableSet_Icc hlap,
    integral_sub (continuousOn_const.integrableOn_compact isCompact_Icc) hS, setIntegral_const, smul_eq_mul,
    box_volume a L hL0] at h0
  have hprod : (0 : ℝ) < ∏ i, L i := Finset.prod_pos fun i _ => hL i
  field_simp
  linarith

/-- `filtered.closed-whole-solvability`: on the flat torus, where `S` is never negative, `Λ ≥ 0`, with `Λ = 0` exactly
where `S` vanishes almost everywhere. -/
theorem torus_constant_nonneg (a L : Fin (n + 1) → ℝ) (hL : ∀ i, 0 < L i) {U : (Fin (n + 1) → ℝ) → ℝ}
    (hU : ContDiff ℝ 2 U) (hper : ∀ i x, U (x + L i • Pi.single i 1) = U x) {Λ : ℝ}
    {S : (Fin (n + 1) → ℝ) → ℝ} (hS : IntegrableOn S (Icc a (a + L))) (hS0 : ∀ x ∈ Icc a (a + L), 0 ≤ S x)
    (hlap : ∀ x ∈ Icc a (a + L), boxLaplacian U x = Λ - S x) :
    0 ≤ Λ ∧ (Λ = 0 ↔ S =ᵐ[volume.restrict (Icc a (a + L))] 0) := by
  rw [torus_solvable_only_at_mean a L hL hU hper hS hlap]
  have hprod : (0 : ℝ) < ∏ i, L i := Finset.prod_pos fun i _ => hL i
  refine ⟨div_nonneg (setIntegral_nonneg measurableSet_Icc hS0) hprod.le, ?_⟩
  rw [div_eq_zero_iff, or_iff_left hprod.ne']
  exact integral_eq_zero_iff_of_nonneg_ae (ae_restrict_of_forall_mem measurableSet_Icc hS0) hS

/-- `filtered.closed-whole-solvability`: on the flat torus a uniform change `S → S + s₀` with `Λ → Λ + s₀` leaves `∇²U
= Λ - S` as it is. -/
theorem torus_uniform_change {U : (Fin (n + 1) → ℝ) → ℝ} {Λ s0 : ℝ} {S : (Fin (n + 1) → ℝ) → ℝ}
    (K : Set (Fin (n + 1) → ℝ)) :
    (∀ x ∈ K, boxLaplacian U x = Λ - S x) ↔ (∀ x ∈ K, boxLaplacian U x = (Λ + s0) - (S x + s0)) := by
  simp only [add_sub_add_right_eq_sub]

/-- `field.closed-whole-solvability`: on the flat torus, read as the trace equation's static part gives it,
`∇²U = -2Λ - κρ` has a periodic solution only at `Λ = -(κ/2)` times the content's mean over the box. -/
theorem torus_trace_reading (a L : Fin (n + 1) → ℝ) (hL : ∀ i, 0 < L i) {U : (Fin (n + 1) → ℝ) → ℝ}
    (hU : ContDiff ℝ 2 U) (hper : ∀ i x, U (x + L i • Pi.single i 1) = U x) {Λ κ : ℝ}
    {ρ : (Fin (n + 1) → ℝ) → ℝ} (hρ : IntegrableOn ρ (Icc a (a + L)))
    (hlap : ∀ x ∈ Icc a (a + L), boxLaplacian U x = -2 * Λ - κ * ρ x) :
    Λ = -(κ / 2) * ((∫ x in Icc a (a + L), ρ x) / ∏ i, L i) := by
  have hm := torus_solvable_only_at_mean a L hL hU hper (hρ.const_mul κ) hlap
  rw [integral_const_mul, mul_div_assoc] at hm
  linarith

end Box

end CutStructure.ClosedWhole
