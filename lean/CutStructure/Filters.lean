import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Module.LinearMap.Defs
import Mathlib.Analysis.Calculus.ContDiff.Comp
import Mathlib.Analysis.Fourier.AddCircleMulti
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Basic.Complex.BigOperators
import Mathlib.LinearAlgebra.CrossProduct
import Mathlib.MeasureTheory.Integral.DivergenceTheorem
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Topology.Algebra.InfiniteSum.Constructions

/-!
# Filters: nested levels, bands and boosts at right angles

A level is a filtered field, its stress `τ = F(u v) - F(u) F(v)`. Three exact statements of refinement:

* the Germano identity: for any two linear filters `F` and `G`, the stress at `G ∘ F` is the filtered stress plus the
  resolved stress, `T = G τ + L`;
* band additivity: with the enstrophy read through Parseval as the sum over wavevectors of `|i k × û(k)|²`, the curl
  commutes with the projections onto disjoint bands of wavevectors, so the enstrophy is the sum of the bands', and a
  linear depth equation adds the bands' depths; on the torus a field's squared `L²` norm adds over any partition of
  its wavevectors into bands, so band additivity holds of fields;
* boosts at right angles: a boost `v` taken at right angles to a composite `u`, in its frame, gives the squared speed
  `u² + v² (1 - u²)`, so `1 - u² = ∏ (1 - vᵢ²)` and `ln γ` adds.
-/

namespace CutStructure.Filters

open scoped BigOperators

section Germano

variable {A : Type*} [Ring A] [Module ℝ A]

/-- A level's stress under a filter `F`: `τ(u, v) = F(u v) - F(u) F(v)`. -/
def filteredStress (F : A → A) (u v : A) : A := F (u * v) - F u * F v

/-- `filtered.cut-structure`: the Germano identity (Germano 1992) for any two linear filters. With the filter `F` and a test filter
`G`, the stress at `G ∘ F` is the filtered stress plus the resolved stress, `T(u, v) = G(τ(u, v)) + G(F u F v) - (G F
u)(G F v)`, for fields in any ring. -/
theorem germano (F G : A →ₗ[ℝ] A) (u v : A) :
    filteredStress (G ∘ F) u v = G (filteredStress F u v) + (G (F u * F v) - G (F u) * G (F v)) := by
  simp only [filteredStress, Function.comp_apply, map_sub]
  abel

end Germano

section Bands

variable {K B : Type*} [Fintype K] [Fintype B] [DecidableEq B]

/-- The curl in Fourier form, `i k × û(k)`, of a field's amplitudes over a finite set of wavevectors. -/
noncomputable def curlHat (k : K → Fin 3 → ℝ) (f : K → Fin 3 → ℂ) : K → Fin 3 → ℂ :=
  fun q => Complex.I • crossProduct (fun i => (k q i : ℂ)) (f q)

/-- The projection onto one band of wavevectors, `β` assigning each wavevector its band. -/
def bandPart (β : K → B) (b : B) (f : K → Fin 3 → ℂ) : K → Fin 3 → ℂ :=
  fun q => if β q = b then f q else 0

/-- The enstrophy in Fourier form, read through Parseval: `∑_k |i k × û(k)|²`. -/
noncomputable def enstrophy (k : K → Fin 3 → ℝ) (f : K → Fin 3 → ℂ) : ℝ :=
  ∑ q, ∑ i, Complex.normSq (curlHat k f q i)

omit [Fintype K] [Fintype B] in
/-- The curl commutes with the band projections. -/
theorem curl_commutes_with_bands (k : K → Fin 3 → ℝ) (β : K → B) (b : B) (f : K → Fin 3 → ℂ) :
    curlHat k (bandPart β b f) = bandPart β b (curlHat k f) := by
  funext q
  by_cases h : β q = b <;> simp [curlHat, bandPart, h]

omit [Fintype K] in
/-- The bands are disjoint and cover every wavevector, so a field is the sum of its bands. -/
theorem sum_bandPart_eq (β : K → B) (f : K → Fin 3 → ℂ) : f = ∑ b, bandPart β b f := by
  funext q i
  have h : ∀ c, (if β q = c then f q else 0) i = if β q = c then f q i else 0 := fun c => by
    split_ifs <;> rfl
  simp [bandPart, Finset.sum_apply, h]

/-- `filtered.cut-structure`: the enstrophy adds over disjoint bands of wavevectors, the curl commuting with the band
projections. -/
theorem enstrophy_adds_over_bands (k : K → Fin 3 → ℝ) (β : K → B) (f : K → Fin 3 → ℂ) :
    enstrophy k f = ∑ b, enstrophy k (bandPart β b f) := by
  unfold enstrophy
  simp_rw [curl_commutes_with_bands]
  calc ∑ q, ∑ i, Complex.normSq (curlHat k f q i)
      = ∑ q, ∑ b, ∑ i, Complex.normSq (bandPart β b (curlHat k f) q i) := by
        refine Finset.sum_congr rfl fun q _ => ?_
        rw [Finset.sum_eq_single (β q)]
        · simp [bandPart]
        · intro b _ hb
          have hb' : ¬β q = b := fun h => hb h.symm
          simp [bandPart, hb']
        · simp
    _ = ∑ b, ∑ q, ∑ i, Complex.normSq (bandPart β b (curlHat k f) q i) := Finset.sum_comm

omit [DecidableEq B] in
/-- `filtered.cut-structure`: depths add over bands. Under any linear depth equation `L U = c S`, the depths of the
bands' sources sum to the depth of their sum. -/
theorem depths_add_over_bands {V W : Type*} [AddCommGroup V] [Module ℝ V] [AddCommGroup W] [Module ℝ W]
    (L : V →ₗ[ℝ] W) (c : ℝ) (U : B → V) (S : B → W) (h : ∀ b, L (U b) = c • S b) :
    L (∑ b, U b) = c • ∑ b, S b := by
  simp [map_sum, h, Finset.smul_sum]

end Bands

section RightAngles

/-- The squared speed of boosts composed at right angles: each boost `v`, taken in the frame of the composite so far
and at right angles to it, adds `v² (1 - u²)` to the squared speed `u²`. -/
def rightAngleSpeedSq : List ℝ → ℝ
  | [] => 0
  | v :: vs => rightAngleSpeedSq vs + v ^ 2 * (1 - rightAngleSpeedSq vs)

/-- The Lorentz factor of a squared speed, `γ = 1/√(1 - u²)`. -/
noncomputable def lorentzFactor (s : ℝ) : ℝ := (Real.sqrt (1 - s))⁻¹

/-- A boost `v` at right angles to `u` in its frame gives the velocity `(u, v √(1 - u²))`, whose squared speed `w²`
has `1 - w² = (1 - u²)(1 - v²)`. -/
theorem right_angle_pair (u v : ℝ) (hu : u ^ 2 ≤ 1) :
    1 - (u ^ 2 + (v * Real.sqrt (1 - u ^ 2)) ^ 2) = (1 - u ^ 2) * (1 - v ^ 2) := by
  rw [mul_pow, Real.sq_sqrt (by linarith)]
  ring

/-- `filtered.cut-structure`: boosts at right angles compose as `1 - u² = ∏ (1 - vᵢ²)`. -/
theorem right_angles_compose (vs : List ℝ) :
    1 - rightAngleSpeedSq vs = (vs.map fun v => 1 - v ^ 2).prod := by
  induction vs with
  | nil => simp [rightAngleSpeedSq]
  | cons v vs ih =>
    simp only [rightAngleSpeedSq, List.map_cons, List.prod_cons, ← ih]
    ring

/-- `filtered.cut-structure`: so `ln γ` adds across levels, for boosts each below the speed of light. -/
theorem log_lorentz_adds (vs : List ℝ) (h : ∀ v ∈ vs, v ^ 2 < 1) :
    Real.log (lorentzFactor (rightAngleSpeedSq vs)) = (vs.map fun v => Real.log (lorentzFactor (v ^ 2))).sum := by
  have key : ∀ s : ℝ, 0 < 1 - s → Real.log (lorentzFactor s) = -(Real.log (1 - s)) / 2 := by
    intro s hs
    rw [lorentzFactor, Real.log_inv, Real.log_sqrt hs.le]
    ring
  have pos : ∀ ws : List ℝ, (∀ v ∈ ws, v ^ 2 < 1) → 0 < 1 - rightAngleSpeedSq ws := by
    intro ws hws
    rw [right_angles_compose]
    apply List.prod_pos
    intro x hx
    obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hx
    linarith [hws v hv]
  induction vs with
  | nil => simp [rightAngleSpeedSq, lorentzFactor]
  | cons v vs ih =>
    have hv : v ^ 2 < 1 := h v (by simp)
    have hvs : ∀ w ∈ vs, w ^ 2 < 1 := fun w hw => h w (by simp [hw])
    have hw := pos vs hvs
    have hprod : 1 - rightAngleSpeedSq (v :: vs) = (1 - rightAngleSpeedSq vs) * (1 - v ^ 2) := by
      simp only [rightAngleSpeedSq]
      ring
    have hpos : 0 < 1 - rightAngleSpeedSq (v :: vs) := pos (v :: vs) h
    rw [List.map_cons, List.sum_cons, ← ih hvs, key _ hpos, key _ hw, key _ (by linarith), hprod,
      Real.log_mul hw.ne' (by linarith)]
    ring

end RightAngles

open MeasureTheory Set UnitAddTorus

section Parseval

local notation "L²(" α ")" => Lp ℂ 2 (volume : Measure α)

/-- The unit circle's measure, its Haar measure of total mass one, as Mathlib's Fourier analysis on the torus takes
it. -/
noncomputable local instance : MeasureSpace UnitAddCircle := ⟨AddCircle.haarAddCircle⟩

variable {d : Type*} [Fintype d]

/-- Parseval on the torus of any dimension: a field's squared `L²` norm is the sum of its Fourier coefficients'
squared norms. -/
theorem parseval_torus (f : L²(UnitAddTorus d)) :
    HasSum (fun k => ‖mFourierCoeff f k‖ ^ 2) (∫ t, ‖f t‖ ^ 2) :=
  hasSum_sq_mFourierCoeff f

/-- For any partition of the wavevectors into finitely many bands, a field's squared `L²` norm is the sum over the
bands of the band's squared coefficients. -/
theorem norm_sq_adds_over_bands {B : Type*} [Fintype B] (β : (d → ℤ) → B) (f : L²(UnitAddTorus d)) :
    ∑ b, ∑' k : β ⁻¹' {b}, ‖mFourierCoeff f k‖ ^ 2 = ∫ t, ‖f t‖ ^ 2 :=
  (hasSum_fintype _).unique ((parseval_torus f).tsum_fiberwise β)

/-- `filtered.cut-structure`: so a vector field's enstrophy `∑_c ∫ |ω_c|²` adds over the bands of its coefficients,
for fields on the torus. -/
theorem enstrophy_adds_over_bands_of_fields {B : Type*} [Fintype B] (β : (d → ℤ) → B)
    (ω : Fin 3 → L²(UnitAddTorus d)) :
    ∑ c, ∫ t, ‖ω c t‖ ^ 2 = ∑ b, ∑ c, ∑' k : β ⁻¹' {b}, ‖mFourierCoeff (ω c) k‖ ^ 2 := by
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun c _ => (norm_sq_adds_over_bands β (ω c)).symm

end Parseval

end CutStructure.Filters
