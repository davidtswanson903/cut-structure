import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Complex.RealDeriv
import Mathlib.Analysis.SpecialFunctions.Complex.Analytic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

/-!
# Two real heat equations, and the one sign the time reading changes

Partial derivatives along a direction: a field `f` on a real vector space has the partial derivative `a` along `v`
where, at every point `x`, the line `t ↦ f (x + t v)` has derivative `a x` at `t = 0`; the rules for sums, products,
quotients, the exponential, the square root and the logarithm carry such statements through the expressions below, so
that their identities are proved of fields and their derivatives, not of symbols.

On spacetime `ℝ × ℝ³`, for real fields `R`, `S`, `V` whose partial derivatives in time and space are given, the two
ends `η = e^((R+S)/λ)` and `η* = e^((R-S)/λ)` and their density `n = η η*` (the two-ended diffusion's heat
equations, Schrödinger 1931; Zambrini 1986):

* the forward end's heat equation over `η*` less the backward end's over `η` is continuity, `∂_t n + ∇·(n ∇S)`, times
  `λ/n`; their sum is `-2` times Hamilton-Jacobi with `-(V + Q)`, Bohm's `Q = -(λ²/2) ∇²√n/√n`; so the two heat
  equations hold if and only if continuity and that Hamilton-Jacobi do;
* for `ψ = e^((R + iS)/λ)`, `|ψ|² = n`, Schrödinger's residual is `ψ` times Hamilton-Jacobi with `+(V + Q)`, negated,
  plus `i λ/(2n)` times continuity, so Schrödinger's equation holds if and only if continuity and Hamilton-Jacobi with
  `+(V + Q)` do: the time reading changes the sign of `V + Q` and nothing else;
* at `t = -iτ`, a solution of Schrödinger's equation obeys the forward heat equation, and its conjugate's continuation
  the backward one.
-/

namespace CutStructure.TimeReading

section

variable {E : Type*} [AddCommGroup E] [Module ℝ E]
variable {𝔸 : Type*} [NontriviallyNormedField 𝔸] [NormedAlgebra ℝ 𝔸]

/-- The partial derivative of `f` along `v` at `x`: the derivative of `t ↦ f (x + t v)` at `t = 0`. -/
noncomputable def pd (v : E) (f : E → 𝔸) (x : E) : 𝔸 := deriv (fun t : ℝ => f (x + t • v)) 0

/-- `f` has the partial derivative `a` along `v` at every point. -/
def HasPd (v : E) (f a : E → 𝔸) : Prop := ∀ x, HasDerivAt (fun t : ℝ => f (x + t • v)) (a x) 0

namespace HasPd

variable {v : E} {f g a b : E → 𝔸}

/-- A partial derivative that exists is the one `pd` computes. -/
theorem pd_eq (h : HasPd v f a) : pd v f = a := funext fun x => (h x).deriv

/-- A constant field has partial derivative zero. -/
theorem const (c : 𝔸) : HasPd v (fun _ => c) (fun _ => (0 : 𝔸)) := fun _ => hasDerivAt_const _ _

/-- The partial derivative of a sum is the sum of the partial derivatives. -/
theorem add (hf : HasPd v f a) (hg : HasPd v g b) : HasPd v (fun x => f x + g x) (fun x => a x + b x) :=
  fun x => (hf x).add (hg x)

/-- The partial derivative of a difference is the difference of the partial derivatives. -/
theorem sub (hf : HasPd v f a) (hg : HasPd v g b) : HasPd v (fun x => f x - g x) (fun x => a x - b x) :=
  fun x => (hf x).sub (hg x)

/-- The partial derivative of a negation is the negated partial derivative. -/
theorem neg (hf : HasPd v f a) : HasPd v (fun x => -f x) (fun x => -a x) := fun x => (hf x).neg

/-- The product rule for partial derivatives. -/
theorem mul (hf : HasPd v f a) (hg : HasPd v g b) :
    HasPd v (fun x => f x * g x) (fun x => a x * g x + f x * b x) := fun x => by
  convert (hf x).mul (hg x) using 1
  simp

/-- A constant factor comes out of a partial derivative. -/
theorem const_mul (c : 𝔸) (hf : HasPd v f a) : HasPd v (fun x => c * f x) (fun x => c * a x) :=
  fun x => (hf x).const_mul c

/-- The quotient rule for partial derivatives, where the denominator never vanishes. -/
theorem div (hf : HasPd v f a) (hg : HasPd v g b) (hg0 : ∀ x, g x ≠ 0) :
    HasPd v (fun x => f x / g x) (fun x => (a x * g x - f x * b x) / g x ^ 2) := fun x => by
  convert (hf x).div (hg x) (by simpa using hg0 x) using 1
  simp

/-- The partial derivative of a finite sum is the sum of the partial derivatives. -/
theorem sum {ι : Type*} (s : Finset ι) {F A : ι → E → 𝔸} (h : ∀ i ∈ s, HasPd v (F i) (A i)) :
    HasPd v (fun x => ∑ i ∈ s, F i x) (fun x => ∑ i ∈ s, A i x) := fun x => by
  have := HasDerivAt.sum (u := s) (A := fun i t => F i (x + t • v)) fun i hi => h i hi x
  convert this using 1
  funext t
  simp [Finset.sum_apply]

/-- A partial derivative carries over to fields and derivatives equal pointwise. -/
theorem congr (h : HasPd v f a) (hfg : ∀ x, f x = g x) (hab : ∀ x, a x = b x) : HasPd v g b := by
  have hf : f = g := funext hfg
  have ha : a = b := funext hab
  exact hf ▸ ha ▸ h

end HasPd

end

section Real

variable {E : Type*} [AddCommGroup E] [Module ℝ E] {v : E} {f a : E → ℝ}

/-- The chain rule for the exponential. -/
theorem HasPd.exp (hf : HasPd v f a) : HasPd v (fun x => Real.exp (f x)) (fun x => Real.exp (f x) * a x) :=
  fun x => by
    convert (hf x).exp using 1
    simp

/-- The chain rule for the square root, where the field never vanishes. -/
theorem HasPd.sqrt (hf : HasPd v f a) (h0 : ∀ x, f x ≠ 0) :
    HasPd v (fun x => Real.sqrt (f x)) (fun x => a x / (2 * Real.sqrt (f x))) := fun x => by
  convert (hf x).sqrt (by simpa using h0 x) using 1
  simp

/-- The chain rule for the logarithm, where the field never vanishes. -/
theorem HasPd.log (hf : HasPd v f a) (h0 : ∀ x, f x ≠ 0) :
    HasPd v (fun x => Real.log (f x)) (fun x => a x / f x) := fun x => by
  convert (hf x).log (by simpa using h0 x) using 1
  simp

/-- A real field's partial derivative carries to the field read as complex. -/
theorem HasPd.ofReal (hf : HasPd v f a) : HasPd v (fun x => (f x : ℂ)) (fun x => (a x : ℂ)) :=
  fun x => (hf x).ofReal_comp

/-- The chain rule for the complex exponential. -/
theorem HasPd.cexp {F A : E → ℂ} (hf : HasPd v F A) :
    HasPd v (fun x => Complex.exp (F x)) (fun x => Complex.exp (F x) * A x) := fun x => by
  convert (hf x).cexp using 1
  simp

end Real

open scoped BigOperators
open Complex

/-- Spacetime, a time and a point of space. -/
abbrev Spacetime := ℝ × (Fin 3 → ℝ)

/-- The time direction. -/
def timeDir : Spacetime := (1, 0)

/-- The direction of space axis `i`. -/
def spaceDir (i : Fin 3) : Spacetime := (0, Pi.single i 1)

/-- The Laplacian in space, `∑_i ∂_i ∂_i f`. -/
noncomputable def spaceLaplacian {𝔸 : Type*} [NontriviallyNormedField 𝔸] [NormedAlgebra ℝ 𝔸] (f : Spacetime → 𝔸)
    (p : Spacetime) : 𝔸 :=
  ∑ i, pd (spaceDir i) (pd (spaceDir i) f) p

section Ends

variable (lam : ℝ) (R S V : Spacetime → ℝ)

/-- The backward end, `η = e^((R+S)/λ)`. -/
noncomputable def backwardEnd (p : Spacetime) : ℝ := Real.exp ((R p + S p) / lam)

/-- The forward end, `η* = e^((R-S)/λ)`. -/
noncomputable def forwardEnd (p : Spacetime) : ℝ := Real.exp ((R p - S p) / lam)

/-- The density, the product of the ends, `n = η η*`. -/
noncomputable def density (p : Spacetime) : ℝ := backwardEnd lam R S p * forwardEnd lam R S p

/-- The backward heat equation's residual, `-λ ∂_t η - ((λ²/2) ∇²η - V η)`. -/
noncomputable def heatBackward (p : Spacetime) : ℝ :=
  -lam * pd timeDir (backwardEnd lam R S) p - (lam ^ 2 / 2 * spaceLaplacian (backwardEnd lam R S) p - V p * backwardEnd lam R S p)

/-- The forward heat equation's residual, `λ ∂_t η* - ((λ²/2) ∇²η* - V η*)`. -/
noncomputable def heatForward (p : Spacetime) : ℝ :=
  lam * pd timeDir (forwardEnd lam R S) p - (lam ^ 2 / 2 * spaceLaplacian (forwardEnd lam R S) p - V p * forwardEnd lam R S p)

/-- Continuity's residual, `∂_t n + ∇·(n ∇S)`. -/
noncomputable def continuity (p : Spacetime) : ℝ :=
  pd timeDir (density lam R S) p + ∑ i, pd (spaceDir i) (fun q => density lam R S q * pd (spaceDir i) S q) p

/-- Bohm's potential of the density, `Q = -(λ²/2) ∇²√n/√n` (Bohm 1952). -/
noncomputable def bohmPotential (p : Spacetime) : ℝ :=
  -(lam ^ 2 / 2) * spaceLaplacian (fun q => Real.sqrt (density lam R S q)) p / Real.sqrt (density lam R S p)

/-- Hamilton-Jacobi's residual with the potential `σ (V + Q)`: `∂_t S + |∇S|²/2 + σ (V + Q)`. -/
noncomputable def hamiltonJacobi (σ : ℝ) (p : Spacetime) : ℝ :=
  pd timeDir S p + (∑ i, pd (spaceDir i) S p ^ 2) / 2 + σ * (V p + bohmPotential lam R S p)

/-- The wavefunction, `ψ = e^((R + iS)/λ)`. -/
noncomputable def wavefunction (p : Spacetime) : ℂ := Complex.exp (((R p : ℂ) + I * S p) / lam)

/-- Schrödinger's residual, `iλ ∂_t ψ + (λ²/2) ∇²ψ - V ψ`. -/
noncomputable def schrodinger (p : Spacetime) : ℂ :=
  I * lam * pd timeDir (wavefunction lam R S) p + lam ^ 2 / 2 * spaceLaplacian (wavefunction lam R S) p - V p * wavefunction lam R S p

/-- The backward end written as `e^((R + 1·S)/λ)`. -/
theorem backwardEnd_eq : backwardEnd lam R S = fun p => Real.exp ((R p + 1 * S p) / lam) := by
  funext p; simp [backwardEnd]

/-- The forward end written as `e^((R + (-1)·S)/λ)`. -/
theorem forwardEnd_eq : forwardEnd lam R S = fun p => Real.exp ((R p + -1 * S p) / lam) := by
  funext p; simp [forwardEnd, sub_eq_add_neg]

/-- The density written as the product of the two ends' exponentials. -/
theorem density_eq : density lam R S =
    fun p => Real.exp ((R p + 1 * S p) / lam) * Real.exp ((R p + -1 * S p) / lam) := by
  funext p; rw [density, backwardEnd_eq, forwardEnd_eq]

/-- The square root of the density is `e^(R/λ)`. -/
theorem sqrt_density :
    (fun q => Real.sqrt (density lam R S q)) = fun q => Real.exp ((R q + 0 * S q) / lam) := by
  funext q
  rw [density, backwardEnd, forwardEnd, ← Real.exp_add, zero_mul, add_zero,
    show (R q + S q) / lam + (R q - S q) / lam = R q / lam + R q / lam by ring, Real.exp_add,
    Real.sqrt_mul_self (Real.exp_pos _).le]

/-- `filtered.quantized.density`, `field.quantized.density`: the density, the product of the two ends, is `|ψ|²`. -/
theorem density_eq_normSq (p : Spacetime) : Complex.normSq (wavefunction lam R S p) = density lam R S p := by
  rw [Complex.normSq_eq_norm_sq, wavefunction, Complex.norm_exp, density, backwardEnd, forwardEnd, ← Real.exp_add, sq, ← Real.exp_add]
  congr 1
  have : (((R p : ℂ) + I * S p) / lam).re = R p / lam := by
    simp [Complex.div_ofReal_re]
  rw [this]
  ring

end Ends

section Fields

variable {lam : ℝ} {R S V Rt St : Spacetime → ℝ} {Rx Sx Rxx Sxx : Fin 3 → Spacetime → ℝ}

/-- The partial derivative of `(f + σ g)/λ`. -/
theorem hasPd_ratio {v : Spacetime} {f g a b : Spacetime → ℝ} (σ : ℝ) (hf : HasPd v f a) (hg : HasPd v g b) :
    HasPd v (fun p => (f p + σ * g p) / lam) (fun p => (a p + σ * b p) / lam) :=
  ((hf.add (hg.const_mul σ)).const_mul (1 / lam)).congr (fun p => by ring) fun p => by ring

/-- The partial derivative of an end, `e^((R + σ S)/λ)`. -/
theorem hasPd_end {v : Spacetime} {a b : Spacetime → ℝ} (σ : ℝ) (hR : HasPd v R a) (hS : HasPd v S b) :
    HasPd v (fun p => Real.exp ((R p + σ * S p) / lam))
      (fun p => Real.exp ((R p + σ * S p) / lam) * ((a p + σ * b p) / lam)) :=
  (hasPd_ratio σ hR hS).exp

/-- The second partial derivative of an end along a space axis. -/
theorem pd_pd_end {σ : ℝ} (hRx : ∀ i, HasPd (spaceDir i) R (Rx i)) (hSx : ∀ i, HasPd (spaceDir i) S (Sx i))
    (hRxx : ∀ i, HasPd (spaceDir i) (Rx i) (Rxx i)) (hSxx : ∀ i, HasPd (spaceDir i) (Sx i) (Sxx i)) (i : Fin 3) :
    pd (spaceDir i) (pd (spaceDir i) fun p => Real.exp ((R p + σ * S p) / lam)) = fun p =>
      Real.exp ((R p + σ * S p) / lam) * ((Rx i p + σ * Sx i p) / lam) * ((Rx i p + σ * Sx i p) / lam) +
        Real.exp ((R p + σ * S p) / lam) * ((Rxx i p + σ * Sxx i p) / lam) := by
  rw [(hasPd_end σ (hRx i) (hSx i)).pd_eq]
  exact ((hasPd_end σ (hRx i) (hSx i)).mul (hasPd_ratio σ (hRxx i) (hSxx i))).pd_eq

/-- The ends' heat equations, continuity and Bohm's potential, read off from the fields' derivatives. -/
theorem heat_ends_parts (hl : lam ≠ 0) (hRt : HasPd timeDir R Rt) (hSt : HasPd timeDir S St)
    (hRx : ∀ i, HasPd (spaceDir i) R (Rx i)) (hSx : ∀ i, HasPd (spaceDir i) S (Sx i))
    (hRxx : ∀ i, HasPd (spaceDir i) (Rx i) (Rxx i)) (hSxx : ∀ i, HasPd (spaceDir i) (Sx i) (Sxx i)) (p : Spacetime) :
    heatBackward lam R S V p = backwardEnd lam R S p * (-(Rt p + St p) -
        (∑ i, ((Rx i p + Sx i p) ^ 2 / 2 + lam / 2 * (Rxx i p + Sxx i p)) - V p)) ∧
      heatForward lam R S V p = forwardEnd lam R S p * ((Rt p - St p) -
        (∑ i, ((Rx i p - Sx i p) ^ 2 / 2 + lam / 2 * (Rxx i p - Sxx i p)) - V p)) ∧
      continuity lam R S p = density lam R S p * (2 / lam) *
        (Rt p + ∑ i, (Rx i p * Sx i p + lam / 2 * Sxx i p)) ∧
      bohmPotential lam R S p = -(1 / 2) * ∑ i, (Rx i p ^ 2 + lam * Rxx i p) := by
  have h2 := fun σ => pd_pd_end (lam := lam) (σ := σ) hRx hSx hRxx hSxx
  have hE : ∀ σ, Real.exp ((R p + σ * S p) / lam) ≠ 0 := fun σ => (Real.exp_pos _).ne'
  have hSx' : ∀ i, pd (spaceDir i) S = Sx i := fun i => (hSx i).pd_eq
  have hdx : ∀ i, pd (spaceDir i) (fun q => density lam R S q * Sx i q) = fun q =>
      (Real.exp ((R q + 1 * S q) / lam) * ((Rx i q + 1 * Sx i q) / lam) * Real.exp ((R q + -1 * S q) / lam) +
        Real.exp ((R q + 1 * S q) / lam) * (Real.exp ((R q + -1 * S q) / lam) * ((Rx i q + -1 * Sx i q) / lam))) * Sx i q +
        Real.exp ((R q + 1 * S q) / lam) * Real.exp ((R q + -1 * S q) / lam) * Sxx i q := fun i => by
    rw [density_eq]
    exact (((hasPd_end 1 (hRx i) (hSx i)).mul (hasPd_end (-1) (hRx i) (hSx i))).mul (hSxx i)).pd_eq
  have hdt : pd timeDir (density lam R S) = fun q =>
      Real.exp ((R q + 1 * S q) / lam) * ((Rt q + 1 * St q) / lam) * Real.exp ((R q + -1 * S q) / lam) + Real.exp ((R q + 1 * S q) / lam) * (Real.exp ((R q + -1 * S q) / lam) * ((Rt q + -1 * St q) / lam)) := by
    rw [density_eq]
    exact ((hasPd_end 1 hRt hSt).mul (hasPd_end (-1) hRt hSt)).pd_eq
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [heatBackward, spaceLaplacian, backwardEnd_eq, (hasPd_end 1 hRt hSt).pd_eq, h2, Fin.sum_univ_three]
    have := hE 1
    field_simp
  · simp only [heatForward, spaceLaplacian, forwardEnd_eq, (hasPd_end (-1) hRt hSt).pd_eq, h2, Fin.sum_univ_three]
    have := hE (-1)
    field_simp
    ring
  · simp only [continuity, hSx', hdx, hdt, Fin.sum_univ_three]
    rw [density_eq]
    field_simp
    ring
  · simp only [bohmPotential]
    rw [show Real.sqrt (density lam R S p) = Real.exp ((R p + 0 * S p) / lam) from
      congrFun (sqrt_density lam R S) p]
    simp only [sqrt_density, spaceLaplacian, h2, Fin.sum_univ_three]
    have := hE 0
    field_simp
    ring

/-- `filtered.quantized.time-flips-v-plus-q`, `field.quantized.time-flips-v-plus-q`: the forward end's heat equation over `η*` less the backward end's over
`η` is continuity times `λ/n`. -/
theorem heat_ends_difference (hl : lam ≠ 0) (hRt : HasPd timeDir R Rt) (hSt : HasPd timeDir S St)
    (hRx : ∀ i, HasPd (spaceDir i) R (Rx i)) (hSx : ∀ i, HasPd (spaceDir i) S (Sx i))
    (hRxx : ∀ i, HasPd (spaceDir i) (Rx i) (Rxx i)) (hSxx : ∀ i, HasPd (spaceDir i) (Sx i) (Sxx i)) (p : Spacetime) :
    heatForward lam R S V p / forwardEnd lam R S p - heatBackward lam R S V p / backwardEnd lam R S p =
      lam / density lam R S p * continuity lam R S p := by
  obtain ⟨hB, hF, hC, -⟩ := heat_ends_parts (V := V) hl hRt hSt hRx hSx hRxx hSxx p
  rw [hB, hF, hC]
  have h1 : backwardEnd lam R S p ≠ 0 := (Real.exp_pos _).ne'
  have h2 : forwardEnd lam R S p ≠ 0 := (Real.exp_pos _).ne'
  have h3 : density lam R S p ≠ 0 := mul_ne_zero h1 h2
  simp only [Fin.sum_univ_three]
  field_simp
  ring

/-- `filtered.quantized.time-flips-v-plus-q`, `field.quantized.time-flips-v-plus-q`: and their sum is `-2` times Hamilton-Jacobi with `-(V + Q)`. -/
theorem heat_ends_sum (hl : lam ≠ 0) (hRt : HasPd timeDir R Rt) (hSt : HasPd timeDir S St)
    (hRx : ∀ i, HasPd (spaceDir i) R (Rx i)) (hSx : ∀ i, HasPd (spaceDir i) S (Sx i))
    (hRxx : ∀ i, HasPd (spaceDir i) (Rx i) (Rxx i)) (hSxx : ∀ i, HasPd (spaceDir i) (Sx i) (Sxx i)) (p : Spacetime) :
    heatForward lam R S V p / forwardEnd lam R S p + heatBackward lam R S V p / backwardEnd lam R S p =
      -2 * hamiltonJacobi lam R S V (-1) p := by
  obtain ⟨hB, hF, -, hQ⟩ := heat_ends_parts (V := V) hl hRt hSt hRx hSx hRxx hSxx p
  rw [hB, hF, hamiltonJacobi, hQ, hSt.pd_eq]
  have hSx' : ∀ i, pd (spaceDir i) S = Sx i := fun i => (hSx i).pd_eq
  simp only [hSx']
  have h1 : backwardEnd lam R S p ≠ 0 := (Real.exp_pos _).ne'
  have h2 : forwardEnd lam R S p ≠ 0 := (Real.exp_pos _).ne'
  simp only [Fin.sum_univ_three]
  field_simp
  ring

/-- `filtered.quantized.time-flips-v-plus-q`, `field.quantized.time-flips-v-plus-q`: so the two ends' heat equations hold if and only if continuity and
Hamilton-Jacobi with `-(V + Q)` do. -/
theorem heat_ends_iff (hl : lam ≠ 0) (hRt : HasPd timeDir R Rt) (hSt : HasPd timeDir S St)
    (hRx : ∀ i, HasPd (spaceDir i) R (Rx i)) (hSx : ∀ i, HasPd (spaceDir i) S (Sx i))
    (hRxx : ∀ i, HasPd (spaceDir i) (Rx i) (Rxx i)) (hSxx : ∀ i, HasPd (spaceDir i) (Sx i) (Sxx i)) (p : Spacetime) :
    (heatBackward lam R S V p = 0 ∧ heatForward lam R S V p = 0) ↔
      (continuity lam R S p = 0 ∧ hamiltonJacobi lam R S V (-1) p = 0) := by
  have hd := heat_ends_difference (V := V) hl hRt hSt hRx hSx hRxx hSxx p
  have hs := heat_ends_sum (V := V) hl hRt hSt hRx hSx hRxx hSxx p
  have h1 : backwardEnd lam R S p ≠ 0 := (Real.exp_pos _).ne'
  have h2 : forwardEnd lam R S p ≠ 0 := (Real.exp_pos _).ne'
  have h3 : lam / density lam R S p ≠ 0 := div_ne_zero hl (mul_ne_zero h1 h2)
  constructor
  · rintro ⟨hB, hF⟩
    rw [hB, hF, zero_div, zero_div, sub_zero] at hd
    rw [hB, hF, zero_div, zero_div, add_zero] at hs
    exact ⟨(mul_eq_zero.mp hd.symm).resolve_left h3, by linarith⟩
  · rintro ⟨hC, hH⟩
    rw [hC, mul_zero] at hd
    rw [hH, mul_zero] at hs
    have hF : heatForward lam R S V p / forwardEnd lam R S p = 0 := by linarith
    have hB : heatBackward lam R S V p / backwardEnd lam R S p = 0 := by linarith
    exact ⟨(div_eq_zero_iff.mp hB).resolve_right h1, (div_eq_zero_iff.mp hF).resolve_right h2⟩

/-- The partial derivative of the wavefunction. -/
theorem hasPd_wavefunction {v : Spacetime} {a b : Spacetime → ℝ} (hR : HasPd v R a) (hS : HasPd v S b) :
    HasPd v (wavefunction lam R S) (fun p => wavefunction lam R S p * (((a p : ℂ) + I * b p) / lam)) := by
  have he : HasPd v (fun p => ((R p : ℂ) + I * S p) / lam) (fun p => ((a p : ℂ) + I * b p) / lam) :=
    ((hR.ofReal.add (hS.ofReal.const_mul I)).const_mul (1 / (lam : ℂ))).congr (fun p => by ring)
      fun p => by ring
  exact he.cexp

/-- `filtered.quantized.time-flips-v-plus-q`, `field.quantized.time-flips-v-plus-q`: Schrödinger's residual is `ψ` times Hamilton-Jacobi with `+(V + Q)`,
negated, plus `i λ/(2n)` times continuity. -/
theorem schrodinger_residual_eq (hl : lam ≠ 0) (hRt : HasPd timeDir R Rt) (hSt : HasPd timeDir S St)
    (hRx : ∀ i, HasPd (spaceDir i) R (Rx i)) (hSx : ∀ i, HasPd (spaceDir i) S (Sx i))
    (hRxx : ∀ i, HasPd (spaceDir i) (Rx i) (Rxx i)) (hSxx : ∀ i, HasPd (spaceDir i) (Sx i) (Sxx i)) (p : Spacetime) :
    schrodinger lam R S V p = wavefunction lam R S p * (-(hamiltonJacobi lam R S V 1 p : ℂ) +
      I * ((lam / (2 * density lam R S p) * continuity lam R S p : ℝ) : ℂ)) := by
  obtain ⟨-, -, hC, hQ⟩ := heat_ends_parts (V := V) hl hRt hSt hRx hSx hRxx hSxx p
  have hd : density lam R S p ≠ 0 := mul_ne_zero (Real.exp_pos _).ne' (Real.exp_pos _).ne'
  have hc : lam / (2 * density lam R S p) * continuity lam R S p =
      Rt p + ∑ i, (Rx i p * Sx i p + lam / 2 * Sxx i p) := by
    rw [hC]
    field_simp
  have hSx' : ∀ i, pd (spaceDir i) S = Sx i := fun i => (hSx i).pd_eq
  have h2 : ∀ i, pd (spaceDir i) (pd (spaceDir i) (wavefunction lam R S)) = fun p =>
      wavefunction lam R S p * (((Rx i p : ℂ) + I * Sx i p) / lam) * (((Rx i p : ℂ) + I * Sx i p) / lam) +
        wavefunction lam R S p * (((Rxx i p : ℂ) + I * Sxx i p) / lam) := fun i => by
    rw [(hasPd_wavefunction (hRx i) (hSx i)).pd_eq]
    have he : HasPd (spaceDir i) (fun p => ((Rx i p : ℂ) + I * Sx i p) / lam)
        (fun p => ((Rxx i p : ℂ) + I * Sxx i p) / lam) :=
      (((hRxx i).ofReal.add ((hSxx i).ofReal.const_mul I)).const_mul (1 / (lam : ℂ))).congr
        (fun p => by ring) fun p => by ring
    exact ((hasPd_wavefunction (hRx i) (hSx i)).mul he).pd_eq
  rw [hc, hamiltonJacobi, hQ, hSt.pd_eq]
  simp only [schrodinger, spaceLaplacian, (hasPd_wavefunction hRt hSt).pd_eq, h2, hSx', Fin.sum_univ_three]
  have hl' : (lam : ℂ) ≠ 0 := by exact_mod_cast hl
  push_cast
  field_simp
  ring_nf
  simp only [I_sq]
  ring

/-- `filtered.quantized.time-flips-v-plus-q`, `field.quantized.time-flips-v-plus-q`: so Schrödinger's equation holds if and only if continuity and
Hamilton-Jacobi with `+(V + Q)` do. -/
theorem schrodinger_iff (hl : lam ≠ 0) (hRt : HasPd timeDir R Rt) (hSt : HasPd timeDir S St)
    (hRx : ∀ i, HasPd (spaceDir i) R (Rx i)) (hSx : ∀ i, HasPd (spaceDir i) S (Sx i))
    (hRxx : ∀ i, HasPd (spaceDir i) (Rx i) (Rxx i)) (hSxx : ∀ i, HasPd (spaceDir i) (Sx i) (Sxx i)) (p : Spacetime) :
    schrodinger lam R S V p = 0 ↔ (continuity lam R S p = 0 ∧ hamiltonJacobi lam R S V 1 p = 0) := by
  have hψ : wavefunction lam R S p ≠ 0 := Complex.exp_ne_zero _
  rw [schrodinger_residual_eq hl hRt hSt hRx hSx hRxx hSxx p, mul_eq_zero, or_iff_right hψ]
  have hd : density lam R S p ≠ 0 := mul_ne_zero (Real.exp_pos _).ne' (Real.exp_pos _).ne'
  have hk : lam / (2 * density lam R S p) ≠ 0 := div_ne_zero hl (mul_ne_zero two_ne_zero hd)
  rw [Complex.ext_iff]
  simp only [Complex.add_re, Complex.neg_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re, Complex.I_im,
    Complex.ofReal_im, Complex.zero_re, Complex.add_im, Complex.neg_im, Complex.mul_im, Complex.zero_im]
  constructor
  · rintro ⟨h1, h2⟩
    have h2' : lam / (2 * density lam R S p) * continuity lam R S p = 0 := by linarith
    exact ⟨(mul_eq_zero.mp h2').resolve_left hk, by linarith⟩
  · rintro ⟨h1, h2⟩
    rw [h1, h2]
    constructor <;> ring

end Fields

section Continuation

/-- At `t = -iτ` a solution of Schrödinger's equation, `iλ ∂_t Φ = HΦ`, obeys the forward heat equation, `λ ∂_τ φ =
-HΦ`, for `φ(τ) = Φ(-iτ)`. -/
theorem continuation_forward {lam : ℝ} {Φ : ℂ → ℂ} {Φ' h : ℂ} {τ : ℝ} (hΦ : HasDerivAt Φ Φ' (-I * τ))
    (hS : I * lam * Φ' = h) :
    HasDerivAt (fun s : ℝ => Φ (-I * s)) (-I * Φ') τ ∧ lam * (-I * Φ') = -h := by
  refine ⟨?_, by rw [← hS]; ring⟩
  have h1 : HasDerivAt (fun z : ℂ => Φ (-I * z)) (Φ' * (-I * 1)) (τ : ℂ) :=
    hΦ.comp (τ : ℂ) ((hasDerivAt_id (τ : ℂ)).const_mul (-I))
  have h2 := h1.comp_ofReal (z := τ)
  simpa [mul_comm] using h2

/-- And the conjugate's continuation, `-iλ ∂_t Ψ = HΨ`, obeys the backward heat equation, `-λ ∂_τ φ = -HΨ`, for `φ(τ)
= Ψ(-iτ)`. -/
theorem continuation_backward {lam : ℝ} {Ψ : ℂ → ℂ} {Ψ' h : ℂ} {τ : ℝ} (hΨ : HasDerivAt Ψ Ψ' (-I * τ))
    (hS : -I * lam * Ψ' = h) :
    HasDerivAt (fun s : ℝ => Ψ (-I * s)) (-I * Ψ') τ ∧ -lam * (-I * Ψ') = -h := by
  refine ⟨?_, by rw [← hS]; ring⟩
  have h1 : HasDerivAt (fun z : ℂ => Ψ (-I * z)) (Ψ' * (-I * 1)) (τ : ℂ) :=
    hΨ.comp (τ : ℂ) ((hasDerivAt_id (τ : ℂ)).const_mul (-I))
  have h2 := h1.comp_ofReal (z := τ)
  simpa [mul_comm] using h2

end Continuation

end CutStructure.TimeReading
