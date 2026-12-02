import Mathlib.Algebra.Polynomial.Coeff
import Mathlib.Algebra.Polynomial.Eval.Defs
import Mathlib.Analysis.SpecialFunctions.Complex.LogBounds
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Pow.Continuity
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Data.Nat.Factorial.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# The exponential metric's post-Newtonian coefficients

The exponential metric (Yilmaz 1958) has `-g_tt = e^(-2U)` and `g_ij = e^(2U) δ_ij`. Their Taylor coefficients at `U = 0` are
`(∓2)ⁿ/n!`. Against the post-Newtonian forms (Will 2014; Epstein and Shapiro 1980) `-g_tt = 1 - 2U + 2β U² + …` and `g_ij = (1 + 2γ U + (3/2) δ U²) δ_ij`
they give `β = γ = 1` and `δ = 4/3`, with a `U³` term of `-4/3` in `-g_tt`, where Schwarzschild's metric in isotropic
coordinates has `δ = 1` and `-3/2`; and the lapse `e^(-U)` is positive at every finite depth.

The regress: across `n` nested levels sharing the depth, each with its square root harmonic, the lapse is
`N_n = (1 - U/2n)^{2n}`, which tends to `e^{-U}`; its square's coefficients give the Newtonian `-2U` and
`β_n = 1 - 1/4n`, one level's `3/4`, below one at every finite count; so a band's lower edge `1 - Δ` admits a regress
that stops after `n` levels exactly when `n ≥ 1/(4Δ)`.
-/

namespace CutStructure.ExponentialMetric

/-- The `n`-th Taylor coefficient at zero of `U ↦ e^(c U)`, `(dⁿ/dUⁿ e^(c U))(0)/n!`. -/
noncomputable def expCoeff (c : ℝ) (n : ℕ) : ℝ := iteratedDeriv n (fun U => Real.exp (c * U)) 0 / n.factorial

/-- The `n`-th Taylor coefficient of `U ↦ e^(c U)` is `cⁿ/n!`. -/
theorem expCoeff_eq (c : ℝ) (n : ℕ) : expCoeff c n = c ^ n / n.factorial := by
  simp [expCoeff, iteratedDeriv_exp_const_mul]

/-- `filtered.weak-field`, `field.weak-field`, `field.second-order`: the exponential metric's clock `e^(-2U)` gives
the Newtonian `-2U`, `β = 1` and a `U³` term of `-4/3`; its rulers `e^(2U)` give `γ = 1` and `δ = 4/3`, a spatial `U²`
coefficient of `2`. -/
theorem exponential_metric_coefficients :
    expCoeff (-2) 1 = -2 ∧ expCoeff (-2) 2 / 2 = 1 ∧ expCoeff (-2) 3 = -4 / 3 ∧ expCoeff 2 1 / 2 = 1 ∧
      expCoeff 2 2 / (3 / 2) = 4 / 3 := by
  simp only [expCoeff_eq, Nat.factorial]
  norm_num

/-- `field.second-order`: Schwarzschild's metric in isotropic coordinates, with `U = M/ρ`, has `-g_tt = ((1 - U/2)/(1
+ U/2))² = 1 - 2U + 2U² - (3/2)U³ + U⁴ (1 + 3U/8)/(1 + U/2)²` and `g_ij/δ_ij = (1 + U/2)⁴ = 1 + 2U + (3/2)U² + U³/2 +
U⁴/16`: the same first order and `β = γ = 1`, with a spatial `U²` coefficient of `3/2` and a `U³` term of `-3/2`. -/
theorem schwarzschild_isotropic_coefficients (U : ℝ) (hU : 1 + U / 2 ≠ 0) :
    ((1 - U / 2) / (1 + U / 2)) ^ 2 =
        1 - 2 * U + 2 * 1 * U ^ 2 - 3 / 2 * U ^ 3 + U ^ 4 * ((1 + 3 * U / 8) / (1 + U / 2) ^ 2) ∧
      (1 + U / 2) ^ 4 = 1 + 2 * 1 * U + 3 / 2 * 1 * U ^ 2 + U ^ 3 / 2 + U ^ 4 / 16 := by
  have h2 : 2 + U ≠ 0 := fun h => hU (by linarith)
  constructor
  · rw [show 1 + U / 2 = (2 + U) / 2 by ring, show 1 - U / 2 = (2 - U) / 2 by ring]
    field_simp
    ring
  · ring

/-- The lapse `e^(-U)` is positive at every finite depth. -/
theorem exponential_lapse_pos (U : ℝ) : 0 < Real.exp (-U) := Real.exp_pos _

section Regress

open Filter Topology Polynomial

/-- The lapse across `n` nested levels sharing the depth `U`, each reading `U/n` with its square root harmonic:
`N_n = (1 - U/2n)^{2n}`. -/
noncomputable def levelsLapse (n : ℕ) (U : ℝ) : ℝ := (1 - U / (2 * n)) ^ (2 * n)

/-- `field.lapse-across-levels`: the regress's limit, `N_n = (1 - U/2n)^{2n} → e^{-U}` as the count of levels grows. -/
theorem regress_limit (U : ℝ) : Tendsto (fun n : ℕ => levelsLapse n U) atTop (𝓝 (Real.exp (-U))) := by
  have hdouble : Tendsto (fun n : ℕ => 2 * n) atTop atTop :=
    tendsto_atTop_mono (fun n => Nat.le_mul_of_pos_left n two_pos) tendsto_id
  refine ((Real.tendsto_one_add_div_pow_exp (-U)).comp hdouble).congr fun n => ?_
  simp only [Function.comp_apply, levelsLapse]
  push_cast
  ring

/-- The first three Taylor coefficients of `(1 + aU)^m`: `1`, `m a` and `m(m - 1)/2 a²`. -/
theorem coeff_one_add_C_mul_X_pow (a : ℝ) (m : ℕ) :
    ((1 + C a * X) ^ m).coeff 0 = 1 ∧ ((1 + C a * X) ^ m).coeff 1 = m * a ∧
      ((1 + C a * X) ^ m).coeff 2 = m * (m - 1) / 2 * a ^ 2 := by
  induction m with
  | zero => simp [coeff_one]
  | succ m ih =>
    obtain ⟨h0, h1, h2⟩ := ih
    have e : (1 + C a * X) ^ (m + 1) = (1 + C a * X) ^ m + ((1 + C a * X) ^ m * C a) * X := by ring
    rw [e]
    refine ⟨?_, ?_, ?_⟩
    · rw [coeff_add, coeff_mul_X_zero, h0, add_zero]
    · rw [coeff_add, show (1 : ℕ) = 0 + 1 from rfl, coeff_mul_X, coeff_mul_C, h0, zero_add, h1]
      push_cast
      ring
    · rw [coeff_add, show (2 : ℕ) = 1 + 1 from rfl, coeff_mul_X, coeff_mul_C, h1, show (1 + 1 : ℕ) = 2 from rfl, h2]
      push_cast
      ring

/-- `field.lapse-across-levels`: the squared lapse across `n` levels is the polynomial `(1 - X/2n)^{4n}` evaluated at the depth. -/
theorem levelsLapse_sq_eq_eval (n : ℕ) (U : ℝ) :
    levelsLapse n U ^ 2 = ((1 + C (-(1 / (2 * n : ℝ))) * X) ^ (4 * n)).eval U := by
  simp only [levelsLapse, eval_pow, eval_add, eval_one, eval_mul, eval_C, eval_X, ← pow_mul]
  rw [show 2 * n * 2 = 4 * n by ring]
  congr 1
  ring

/-- `field.lapse-across-levels`: across `n ≥ 1` levels the squared lapse `N_n² = (1 - U/2n)^{4n}`, read against
`-g_tt = 1 - 2U + 2β U² + …`, has the Newtonian `-2U` and `β_n = 1 - 1/4n`. -/
theorem beta_at_levels (n : ℕ) (hn : n ≠ 0) :
    ((1 + C (-(1 / (2 * n : ℝ))) * X) ^ (4 * n)).coeff 1 = -2 ∧
      ((1 + C (-(1 / (2 * n : ℝ))) * X) ^ (4 * n)).coeff 2 / 2 = 1 - 1 / (4 * (n : ℝ)) := by
  obtain ⟨-, h1, h2⟩ := coeff_one_add_C_mul_X_pow (-(1 / (2 * n : ℝ))) (4 * n)
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  refine ⟨?_, ?_⟩
  · rw [h1]
    push_cast
    field_simp
    ring
  · rw [h2]
    push_cast
    field_simp
    ring

/-- `field.one-level-beta`: one level reads `N = (1 - U/2)²`, whose `β` is `3/4`. -/
theorem one_level_beta : ((1 + C (-(1 / (2 * ((1 : ℕ) : ℝ)))) * X) ^ (4 * 1)).coeff 2 / 2 = (3 / 4 : ℝ) := by
  rw [(beta_at_levels 1 one_ne_zero).2]
  norm_num

/-- `field.termination-bound`: a regress that stops after `n ≥ 1` levels reads a `β` at or above a band's lower edge
`1 - Δ`, `Δ > 0`, exactly when `n ≥ 1/(4Δ)`, so the band bounds the count of levels from below. -/
theorem beta_in_band_iff (n : ℕ) (hn : n ≠ 0) {Δ : ℝ} (hΔ : 0 < Δ) :
    1 - Δ ≤ 1 - 1 / (4 * (n : ℝ)) ↔ 1 / (4 * Δ) ≤ (n : ℝ) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  rw [sub_le_sub_iff_left, div_le_iff₀ (by positivity), div_le_iff₀ (by positivity)]
  constructor <;> intro h <;> nlinarith

/-- `field.lapse-across-levels`: `β_n < 1` at every finite count, so only the regress with no bottom reads `β = 1`. -/
theorem beta_at_levels_lt_one (n : ℕ) (hn : n ≠ 0) : 1 - 1 / (4 * (n : ℝ)) < 1 := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  have : 0 < 1 / (4 * (n : ℝ)) := by positivity
  linarith

end Regress

end CutStructure.ExponentialMetric
