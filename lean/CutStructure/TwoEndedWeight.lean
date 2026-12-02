import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-!
# The two-ended weight

A pair's two wings each take a setting, an angle `a` or `b`, and an outcome, `x` or `y`, read as its sign `±1`
(`true` the outcome `+1`); each wing's setting and outcome fix a unit vector in the x–z plane, the direction at angle
`a + (1 - x)π/2`, which is `x · (sin a, 0, cos a)`, so the two outcomes' directions are opposite
(`direction_at_angle`). For a correlation matrix `T` the pair's weight is
`w(x, y | a, b) = (1 + n(a, x) · T n(b, y))/4`, a finite sum over the four outcome pairs:

* it sums to one, and each wing's marginal is `1/2` whatever the other wing's setting, so it sends no signal;
* its correlation, `E(a, b) = ∑ (±1)(±1) w`, is `n̂(a) · T n̂(b)`, which is `T_xx sin a sin b + T_zz cos a cos b` where
  `T` has no x–z cross terms, and `-cos(a - b)` for the singlet's `T = -1`;
* at the settings `a = 0, π/2` and `b = π/4, -π/4` the singlet's CHSH combination is `-2√2`.
-/

namespace CutStructure.TwoEndedWeight

open Real Matrix

/-- An outcome's sign: `+1` for `true`, `-1` for `false`. -/
noncomputable def sign (x : Bool) : ℝ := if x then 1 else -1

/-- The unit vector a wing's setting `a` and outcome `x` fix in the x–z plane, `sign x · (sin a, 0, cos a)`. -/
noncomputable def direction (a : ℝ) (x : Bool) : Fin 3 → ℝ := ![sign x * sin a, 0, sign x * cos a]

/-- The pair's weight `w(x, y | a, b) = (1 + n(a, x) · T n(b, y))/4` for a correlation matrix `T`. -/
noncomputable def weight (T : Matrix (Fin 3) (Fin 3) ℝ) (a b : ℝ) (x y : Bool) : ℝ :=
  (1 + direction a x ⬝ᵥ (T *ᵥ direction b y)) / 4

/-- The pair's correlation, `E(a, b) = ∑_{x, y} sign x · sign y · w(x, y | a, b)`. -/
noncomputable def correlation (T : Matrix (Fin 3) (Fin 3) ℝ) (a b : ℝ) : ℝ :=
  ∑ x, ∑ y, sign x * sign y * weight T a b x y

variable (T : Matrix (Fin 3) (Fin 3) ℝ) (a b : ℝ)

/-- `two-ended-weight.correlation`, `field.entangled-correlations`: the weight is normalized, summing to one over the
four outcome pairs. -/
theorem weight_sum : ∑ x, ∑ y, weight T a b x y = 1 := by
  simp [weight, direction, sign, dotProduct, mulVec, Fin.sum_univ_three]
  ring

/-- `two-ended-weight.correlation`, `field.entangled-correlations`: the first wing's marginal is `1/2` whatever the
second wing's setting, so the second wing's choice sends it no signal. -/
theorem weight_marginal_first (x : Bool) : ∑ y, weight T a b x y = 1 / 2 := by
  cases x <;> simp [weight, direction, sign, dotProduct, mulVec, Fin.sum_univ_three] <;> ring

/-- `two-ended-weight.correlation`, `field.entangled-correlations`: the second wing's marginal is `1/2` whatever the
first wing's setting. -/
theorem weight_marginal_second (y : Bool) : ∑ x, weight T a b x y = 1 / 2 := by
  cases y <;> simp [weight, direction, sign, dotProduct, mulVec, Fin.sum_univ_three] <;> ring

/-- `two-ended-weight.correlation`, `field.entangled-correlations`: the correlation is `n̂(a) · T n̂(b)`, the matrix's
x–z block between the two settings' directions. -/
theorem correlation_eq :
    correlation T a b = T 0 0 * sin a * sin b + T 0 2 * sin a * cos b + T 2 0 * cos a * sin b +
      T 2 2 * cos a * cos b := by
  simp [correlation, weight, direction, sign, dotProduct, mulVec, Fin.sum_univ_three]
  ring

/-- `two-ended-weight.correlation`, `field.entangled-correlations`: with no x–z cross terms,
`E(a, b) = T_xx sin a sin b + T_zz cos a cos b`. -/
theorem correlation_of_no_cross_terms (h02 : T 0 2 = 0) (h20 : T 2 0 = 0) :
    correlation T a b = T 0 0 * sin a * sin b + T 2 2 * cos a * cos b := by
  rw [correlation_eq, h02, h20]
  ring

/-- `two-ended-weight.correlation`, `field.entangled-correlations`: the singlet's `T = -1` gives `E(a, b) = -cos(a - b)`. -/
theorem correlation_of_singlet : correlation (-1) a b = -cos (a - b) := by
  rw [correlation_eq, cos_sub]
  simp [Matrix.neg_apply]

/-- `two-ended-weight.correlation`, `field.entangled-correlations`: at the settings `a = 0, π/2` and `b = π/4, -π/4`
the singlet's CHSH combination `E₀₀ + E₀₁ + E₁₀ - E₁₁` is `-2√2`, beyond the bound `2` of settings independent of the
state (Clauser and others 1969). -/
theorem singlet_chsh :
    correlation (-1) 0 (π / 4) + correlation (-1) 0 (-(π / 4)) + correlation (-1) (π / 2) (π / 4) -
      correlation (-1) (π / 2) (-(π / 4)) = -2 * √2 := by
  simp only [correlation_of_singlet]
  have h1 : (π / 2 - π / 4) = π / 4 := by ring
  have h2 : (π / 2 - -(π / 4)) = π / 2 + π / 4 := by ring
  rw [h1, h2, cos_add, cos_pi_div_two, sin_pi_div_two]
  simp only [zero_sub, cos_neg, sub_neg_eq_add, zero_add, cos_pi_div_four, sin_pi_div_four]
  ring

/-- `two-ended-weight.correlation`: a wing's direction is the one at angle `a + (1 - x)π/2` for the outcome's sign
`x = ±1`, the setting's own direction for `+1` and the opposite one for `-1`. -/
theorem direction_at_angle (x : Bool) :
    direction a x = ![sin (a + (1 - sign x) * π / 2), 0, cos (a + (1 - sign x) * π / 2)] := by
  cases x
  · have hs : sign false = -1 := by simp [sign]
    have h : a + (1 - sign false) * π / 2 = a + π := by
      rw [hs]
      ring
    rw [h, sin_add_pi, cos_add_pi]
    simp [direction, sign]
  · have hs : sign true = 1 := by simp [sign]
    have h : a + (1 - sign true) * π / 2 = a := by
      rw [hs]
      ring
    rw [h]
    simp [direction, sign]

end CutStructure.TwoEndedWeight
