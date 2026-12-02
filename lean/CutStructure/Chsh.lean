import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.Prod
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# The CHSH bound for settings independent of the state

With settings independent of the state, each side's outcome is, for each state, a fixed function of its own setting,
`±1`. The CHSH combination `S = A₀ B₀ + A₀ B₁ + A₁ B₀ - A₁ B₁ = A₀ (B₀ + B₁) + A₁ (B₀ - B₁)` is then `±2` for each
deterministic assignment, eight of the sixteen reaching `2`, and at most `2` in magnitude for any state drawn
independently of the settings, a mixture of them.
-/

namespace CutStructure.Chsh

open scoped BigOperators

/-- CHSH's combination of four outcomes, `S = A₀ B₀ + A₀ B₁ + A₁ B₀ - A₁ B₁` (Clauser and others 1969). -/
def chsh {R : Type*} [CommRing R] (a0 a1 b0 b1 : R) : R := a0 * b0 + a0 * b1 + a1 * b0 - a1 * b1

/-- The combination factors as `S = A₀ (B₀ + B₁) + A₁ (B₀ - B₁)`. -/
theorem chsh_factors {R : Type*} [CommRing R] (a0 a1 b0 b1 : R) :
    chsh a0 a1 b0 b1 = a0 * (b0 + b1) + a1 * (b0 - b1) := by
  unfold chsh
  ring

/-- For deterministic outcomes `±1`, `S` is `2` or `-2`. -/
theorem chsh_deterministic {a0 a1 b0 b1 : ℝ} (h0 : a0 = 1 ∨ a0 = -1) (h1 : a1 = 1 ∨ a1 = -1)
    (h2 : b0 = 1 ∨ b0 = -1) (h3 : b1 = 1 ∨ b1 = -1) : chsh a0 a1 b0 b1 = 2 ∨ chsh a0 a1 b0 b1 = -2 := by
  rcases h0 with rfl | rfl <;> rcases h1 with rfl | rfl <;> rcases h2 with rfl | rfl <;>
    rcases h3 with rfl | rfl <;> norm_num [chsh]

/-- `chsh.bound`: `|S| ≤ 2` over every deterministic assignment of outcomes `±1`. -/
theorem chsh_deterministic_bound {a0 a1 b0 b1 : ℝ} (h0 : a0 = 1 ∨ a0 = -1) (h1 : a1 = 1 ∨ a1 = -1)
    (h2 : b0 = 1 ∨ b0 = -1) (h3 : b1 = 1 ∨ b1 = -1) : |chsh a0 a1 b0 b1| ≤ 2 := by
  rcases chsh_deterministic h0 h1 h2 h3 with h | h <;> rw [h] <;> norm_num

/-- An outcome `±1` read from a Boolean. -/
def outcome (x : Bool) : ℤ := if x then 1 else -1

/-- Of the sixteen deterministic assignments, eight reach `S = 2`. -/
theorem chsh_eight_of_sixteen_reach_two :
    Fintype.card (Bool × Bool × Bool × Bool) = 16 ∧
      (Finset.univ.filter fun x : Bool × Bool × Bool × Bool =>
        chsh (outcome x.1) (outcome x.2.1) (outcome x.2.2.1) (outcome x.2.2.2) = 2).card = 8 := by
  decide

/-- `chsh.bound`, `filtered.entangled-correlations`, `field.entangled-correlations`: for any state drawn independently of the settings, a mixture of
deterministic assignments with weights `w`, the correlations `E(Aₐ, B_b) = ∑ w Aₐ B_b` hold `|S| ≤ 2`. -/
theorem chsh_mixture_bound {Λ : Type*} [Fintype Λ] (w : Λ → ℝ) (hw : ∀ l, 0 ≤ w l) (hsum : ∑ l, w l = 1)
    (A0 A1 B0 B1 : Λ → ℝ) (hA0 : ∀ l, A0 l = 1 ∨ A0 l = -1) (hA1 : ∀ l, A1 l = 1 ∨ A1 l = -1)
    (hB0 : ∀ l, B0 l = 1 ∨ B0 l = -1) (hB1 : ∀ l, B1 l = 1 ∨ B1 l = -1) :
    |(∑ l, w l * (A0 l * B0 l)) + (∑ l, w l * (A0 l * B1 l)) + (∑ l, w l * (A1 l * B0 l))
      - (∑ l, w l * (A1 l * B1 l))| ≤ 2 := by
  have hS : (∑ l, w l * (A0 l * B0 l)) + (∑ l, w l * (A0 l * B1 l)) + (∑ l, w l * (A1 l * B0 l))
      - (∑ l, w l * (A1 l * B1 l)) = ∑ l, w l * chsh (A0 l) (A1 l) (B0 l) (B1 l) := by
    simp only [chsh, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun l _ => ?_
    ring
  rw [hS]
  calc |∑ l, w l * chsh (A0 l) (A1 l) (B0 l) (B1 l)|
      ≤ ∑ l, |w l * chsh (A0 l) (A1 l) (B0 l) (B1 l)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ l, w l * 2 := by
        refine Finset.sum_le_sum fun l _ => ?_
        rw [abs_mul, abs_of_nonneg (hw l)]
        exact mul_le_mul_of_nonneg_left (chsh_deterministic_bound (hA0 l) (hA1 l) (hB0 l) (hB1 l)) (hw l)
    _ = 2 := by rw [← Finset.sum_mul, hsum, one_mul]

end CutStructure.Chsh
