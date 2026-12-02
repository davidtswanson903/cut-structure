import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Complex.RealDeriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Ring

/-!
# The quantum potential: the closure's stress has divergence n∇Q

Partial derivatives along a direction: a field `f` on a real vector space has the partial derivative `a` along `v`
where, at every point `x`, the line `t ↦ f (x + t v)` has derivative `a x` at `t = 0`; the rules for sums, products,
quotients, the exponential, the square root and the logarithm carry such statements through the expressions below, so
that their identities are proved of fields and their derivatives, not of symbols.

For a density `n > 0` on space, with its partial derivatives `∂_i n = g_i`, `∂_j g_i = H_ij` (symmetric, as for every
twice continuously differentiable `n`) and `∂_k H_ij = T_ijk`, the closure's stress
`τ_c = (λ²/4)(∇n ∇n/n - I ∇²n)` has divergence `n ∇Q`, with Bohm's `Q = -(λ²/2) ∇²√n/√n` (Madelung 1927; Bohm 1952), wherever `n > 0`; so the
closed force per unit density is the gradient `-∇Q`.
-/

namespace CutStructure.QuantumPotential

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
open Matrix

/-- The unit vector along axis `i` of space. -/
def axis (i : Fin 3) : Fin 3 → ℝ := Pi.single i 1

/-- Kronecker's delta. -/
def kronecker (i j : Fin 3) : ℝ := if i = j then 1 else 0

/-- The Laplacian, `∑_k ∂_k ∂_k f`. -/
noncomputable def laplacian (f : (Fin 3 → ℝ) → ℝ) (x : Fin 3 → ℝ) : ℝ := ∑ k, pd (axis k) (pd (axis k) f) x

/-- The closure's stress, `τ_c = (λ²/4)(∇n ∇n/n - I ∇²n)`. -/
noncomputable def closureStress (lam : ℝ) (n : (Fin 3 → ℝ) → ℝ) (i j : Fin 3) (x : Fin 3 → ℝ) : ℝ :=
  lam ^ 2 / 4 * (pd (axis i) n x * pd (axis j) n x / n x - kronecker i j * laplacian n x)

/-- Bohm's potential, `Q = -(λ²/2) ∇²√n/√n` (Bohm 1952). -/
noncomputable def bohmPotential (lam : ℝ) (n : (Fin 3 → ℝ) → ℝ) (x : Fin 3 → ℝ) : ℝ :=
  -(lam ^ 2 / 2) * laplacian (fun y => Real.sqrt (n y)) x / Real.sqrt (n x)

section Fields

variable {lam : ℝ} {n : (Fin 3 → ℝ) → ℝ} {g : Fin 3 → (Fin 3 → ℝ) → ℝ}
  {H : Fin 3 → Fin 3 → (Fin 3 → ℝ) → ℝ} {T : Fin 3 → Fin 3 → Fin 3 → (Fin 3 → ℝ) → ℝ}

/-- The closure's stress in terms of the density's first and second derivatives. -/
theorem closureStress_eq (hn : ∀ i, HasPd (axis i) n (g i)) (hg : ∀ i j, HasPd (axis j) (g i) (H i j)) (i j : Fin 3) :
    closureStress lam n i j = fun y => lam ^ 2 / 4 * (g i y * g j y / n y - kronecker i j * ∑ k, H k k y) := by
  have h1 : ∀ k, pd (axis k) n = g k := fun k => (hn k).pd_eq
  have h2 : ∀ i j, pd (axis j) (g i) = H i j := fun i j => (hg i j).pd_eq
  funext y
  simp only [closureStress, laplacian, h1, h2]

/-- The partial derivative of the closure's stress, from the density's derivatives. -/
theorem hasPd_closureStress (hpos : ∀ x, 0 < n x) (hn : ∀ i, HasPd (axis i) n (g i))
    (hg : ∀ i j, HasPd (axis j) (g i) (H i j)) (hH : ∀ i j k, HasPd (axis k) (H i j) (T i j k)) (i j : Fin 3) :
    HasPd (axis j) (fun y => lam ^ 2 / 4 * (g i y * g j y / n y - kronecker i j * ∑ k, H k k y))
      (fun y => lam ^ 2 / 4 * (((H i j y * g j y + g i y * H j j y) * n y - g i y * g j y * g j y) / n y ^ 2 -
        kronecker i j * ∑ k, T k k j y)) :=
  ((((hg i j).mul (hg j j)).div (hn j) fun y => (hpos y).ne').sub
    ((HasPd.sum Finset.univ fun k _ => hH k k j).const_mul (kronecker i j))).const_mul (lam ^ 2 / 4)

/-- Bohm's potential in terms of the density's first and second derivatives. -/
theorem bohmPotential_eq (hpos : ∀ x, 0 < n x) (hn : ∀ i, HasPd (axis i) n (g i)) (hg : ∀ i j, HasPd (axis j) (g i) (H i j)) :
    bohmPotential lam n = fun y =>
      -(lam ^ 2 / 4) * ((∑ k, H k k y) / n y - (∑ k, g k y * g k y) / (2 * (n y * n y))) := by
  have hsq : ∀ k, HasPd (axis k) (fun y => Real.sqrt (n y)) (fun y => g k y / (2 * Real.sqrt (n y))) :=
    fun k => (hn k).sqrt fun y => (hpos y).ne'
  have hsq2 : ∀ k, HasPd (axis k) (fun y => g k y / (2 * Real.sqrt (n y)))
      (fun y => (H k k y * (2 * Real.sqrt (n y)) - g k y * (2 * (g k y / (2 * Real.sqrt (n y))))) /
        (2 * Real.sqrt (n y)) ^ 2) :=
    fun k => (hg k k).div ((hsq k).const_mul 2) fun y => by
      have := Real.sqrt_pos.mpr (hpos y)
      positivity
  have h1 : ∀ k, pd (axis k) (fun y => Real.sqrt (n y)) = fun y => g k y / (2 * Real.sqrt (n y)) :=
    fun k => (hsq k).pd_eq
  have h2 : ∀ k, pd (axis k) (fun y => g k y / (2 * Real.sqrt (n y))) =
      fun y => (H k k y * (2 * Real.sqrt (n y)) - g k y * (2 * (g k y / (2 * Real.sqrt (n y))))) /
        (2 * Real.sqrt (n y)) ^ 2 := fun k => (hsq2 k).pd_eq
  funext y
  simp only [bohmPotential, laplacian, h1, h2, Fin.sum_univ_three]
  have hs0 : 0 < Real.sqrt (n y) := Real.sqrt_pos.mpr (hpos y)
  have hn' : n y = Real.sqrt (n y) ^ 2 := (Real.sq_sqrt (hpos y).le).symm
  generalize Real.sqrt (n y) = s at hs0 hn' ⊢
  rw [hn']
  field_simp
  ring

/-- The partial derivative of Bohm's potential, from the density's derivatives. -/
theorem hasPd_bohmPotential (hpos : ∀ x, 0 < n x) (hn : ∀ i, HasPd (axis i) n (g i))
    (hg : ∀ i j, HasPd (axis j) (g i) (H i j)) (hH : ∀ i j k, HasPd (axis k) (H i j) (T i j k)) (i : Fin 3) :
    HasPd (axis i) (fun y => -(lam ^ 2 / 4) * ((∑ k, H k k y) / n y - (∑ k, g k y * g k y) / (2 * (n y * n y))))
      (fun y => -(lam ^ 2 / 4) * (((∑ k, T k k i y) * n y - (∑ k, H k k y) * g i y) / n y ^ 2 -
        ((∑ k, (H k i y * g k y + g k y * H k i y)) * (2 * (n y * n y)) -
          (∑ k, g k y * g k y) * (2 * (g i y * n y + n y * g i y))) / (2 * (n y * n y)) ^ 2)) :=
  (((HasPd.sum Finset.univ fun k _ => hH k k i).div (hn i) fun y => (hpos y).ne').sub
    ((HasPd.sum Finset.univ fun k _ => (hg k i).mul (hg k i)).div (((hn i).mul (hn i)).const_mul 2)
      fun y => by have := hpos y; positivity)).const_mul (-(lam ^ 2 / 4))

/-- `filtered.quantized.quantum-potential`, `field.quantized.quantum-potential`: the closure's stress has divergence `n ∇Q`, with Bohm's `Q = -(λ²/2)
∇²√n/√n`, wherever `n > 0`, for a density whose second derivatives are symmetric. -/
theorem closure_divergence (hpos : ∀ x, 0 < n x) (hn : ∀ i, HasPd (axis i) n (g i))
    (hg : ∀ i j, HasPd (axis j) (g i) (H i j)) (hH : ∀ i j k, HasPd (axis k) (H i j) (T i j k))
    (hsym : ∀ i j x, H i j x = H j i x) (i : Fin 3) (x : Fin 3 → ℝ) :
    ∑ j, pd (axis j) (closureStress lam n i j) x = n x * pd (axis i) (bohmPotential lam n) x := by
  have hS : ∀ j, pd (axis j) (closureStress lam n i j) =
      fun y => lam ^ 2 / 4 * (((H i j y * g j y + g i y * H j j y) * n y - g i y * g j y * g j y) / n y ^ 2 -
        kronecker i j * ∑ k, T k k j y) := fun j => by
    rw [closureStress_eq hn hg]
    exact (hasPd_closureStress (lam := lam) hpos hn hg hH i j).pd_eq
  have hQ : pd (axis i) (bohmPotential lam n) =
      fun y => -(lam ^ 2 / 4) * (((∑ k, T k k i y) * n y - (∑ k, H k k y) * g i y) / n y ^ 2 -
        ((∑ k, (H k i y * g k y + g k y * H k i y)) * (2 * (n y * n y)) -
          (∑ k, g k y * g k y) * (2 * (g i y * n y + n y * g i y))) / (2 * (n y * n y)) ^ 2) := by
    rw [bohmPotential_eq hpos hn hg]
    exact (hasPd_bohmPotential (lam := lam) hpos hn hg hH i).pd_eq
  rw [hQ]
  simp only [hS, Fin.sum_univ_three, kronecker]
  have hx := (hpos x).ne'
  fin_cases i <;> simp <;> simp only [hsym 1 0 x, hsym 2 0 x, hsym 2 1 x] <;> field_simp <;> ring

/-- So the closed force per unit density is the gradient `-∇Q`, `-(∇·τ_c)/n = -∇Q`. -/
theorem closure_force_eq_neg_grad (hpos : ∀ x, 0 < n x) (hn : ∀ i, HasPd (axis i) n (g i))
    (hg : ∀ i j, HasPd (axis j) (g i) (H i j)) (hH : ∀ i j k, HasPd (axis k) (H i j) (T i j k))
    (hsym : ∀ i j x, H i j x = H j i x) (i : Fin 3) (x : Fin 3 → ℝ) :
    -(∑ j, pd (axis j) (closureStress lam n i j) x) / n x = -pd (axis i) (bohmPotential lam n) x := by
  rw [closure_divergence hpos hn hg hH hsym i x]
  field_simp [(hpos x).ne']

end Fields

end CutStructure.QuantumPotential
