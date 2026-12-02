import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.LocallyConvex.AbsConvexOpen
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Algebra.BigOperators.Field

/-!
# The degree identity

An arrangement has members `N : X → ℝ`, in which it is held stationary, boundary values `N_B : B → ℝ`, fixed from
outside, and coordinates `q : Fin m → ℝ`, held to a constraint `C q = 0`. Its value is a sum of shares `H s`, each
positively homogeneous of its own degree `p s` in members and boundary jointly.

* `degree_identity`: along a branch of points stationary in the members and, with multipliers, in the coordinates,
  the value's derivative in the boundary scale `N₀` is `(∑ s, p s * H s) / N₀`.
* `closed_arrangements`, `closed_arrangements_of_stationary`: with no boundary, the degree-weighted sum of the shares
  vanishes at a stationary point, so with every degree positive either every share vanishes or one is negative.
* `rpow_linear_independent`: distinct real powers are linearly independent as functions on the positive reals.
* `one_degree_no_absolute_scale`, `one_degree_no_absolute_scale_of_shares`: in a closed arrangement whose classes have
  distinct degrees, the ray through a stationary point is stationary exactly when each class is stationary by itself,
  and a class of non-zero degree then has zero value along it.
-/

namespace CutStructure.DegreeIdentity

open scoped InnerProductSpace
variable {X B S : Type*} [Fintype X] [Fintype B] [Fintype S]
variable {m k : ℕ}

/-- The domain of a share: the members `N`, the boundary values `N_B` and the coordinates `q`. -/
private abbrev ShareDomain (X B : Type*) (m : ℕ) := (X → ℝ) × (B → ℝ) × (Fin m → ℝ)

/-- A function of a product, differentiable at `(x₀, y₀)`, has as its derivative in the first argument the full
derivative composed with the inclusion `x ↦ (x, y₀)`. -/
private lemma hasFDerivAt_slice_fst {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] {f : E × F → ℝ} {L : E × F →L[ℝ] ℝ}
    {x₀ : E} {y₀ : F} (hf : HasFDerivAt f L (x₀, y₀)) :
    HasFDerivAt (fun x => f (x, y₀)) (L.comp (ContinuousLinearMap.inl ℝ E F)) x₀ :=
  HasFDerivAt.comp x₀ hf (hasFDerivAt_prodMk_left x₀ y₀)

/-- A function of a product, differentiable at `(x₀, y₀)`, has as its derivative in the second argument the full
derivative composed with the inclusion `y ↦ (x₀, y)`. -/
private lemma hasFDerivAt_slice_snd {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] {f : E × F → ℝ} {L : E × F →L[ℝ] ℝ}
    {x₀ : E} {y₀ : F} (hf : HasFDerivAt f L (x₀, y₀)) :
    HasFDerivAt (fun y => f (x₀, y)) (L.comp (ContinuousLinearMap.inr ℝ E F)) y₀ :=
  HasFDerivAt.comp y₀ hf (hasFDerivAt_prodMk_right x₀ y₀)

/-- `degree-identity.theorem`: the degree identity. Let the shares `H s` be continuously differentiable and
positively homogeneous of degree `p s` in members and boundary jointly, let the boundary be a profile `n` scaled by
`N₀`, and let the branch `N₀ ↦ (N* N₀, q* N₀)` be differentiable, feasible, stationary in the members, and stationary
in the coordinates with multipliers `μ N₀`. Then along the branch the value's derivative in `N₀` is the
degree-weighted sum of the shares over `N₀`. Neither the profile nor the branch need be positive, and the multipliers
are assumed rather than the full rank of the constraint's derivative that would supply them. -/
theorem degree_identity
    (n : B → ℝ)
    (C : (Fin m → ℝ) → EuclideanSpace ℝ (Fin k))
    (hC1 : ContDiff ℝ 1 C)
    (H : S → (X → ℝ) → (B → ℝ) → (Fin m → ℝ) → ℝ)
    (hH1 : ∀ s, ContDiff ℝ 1 (fun d : ShareDomain X B m => H s d.1 d.2.1 d.2.2))
    (p : S → ℝ)
    (hHomog : ∀ s (N : X → ℝ) (NB : B → ℝ) (q : Fin m → ℝ) (lam : ℝ), 0 < lam →
      H s (lam • N) (lam • NB) q = lam ^ (p s) * H s N NB q)
    (Nstar : ℝ → X → ℝ) (qstar : ℝ → Fin m → ℝ)
    (hNstar_diff : ∀ N0, 0 < N0 → DifferentiableAt ℝ Nstar N0)
    (hqstar_diff : ∀ N0, 0 < N0 → DifferentiableAt ℝ qstar N0)
    (hstatN : ∀ N0, 0 < N0 →
      fderiv ℝ (fun N' => ∑ s, H s N' (N0 • n) (qstar N0)) (Nstar N0) = 0)
    (mu : ℝ → EuclideanSpace ℝ (Fin k))
    (hstatQ : ∀ N0, 0 < N0 →
      fderiv ℝ (fun q' => ∑ s, H s (Nstar N0) (N0 • n) q') (qstar N0)
        = (innerSL ℝ (mu N0)).comp (fderiv ℝ C (qstar N0)))
    (hfeas : ∀ N0, 0 < N0 → C (qstar N0) = 0) :
    ∀ N0, 0 < N0 →
      HasDerivAt (fun N0' => ∑ s, H s (Nstar N0') (N0' • n) (qstar N0'))
        ((∑ s, p s * H s (Nstar N0) (N0 • n) (qstar N0)) / N0) N0 := by
  intro N0 h0
  set Nx := Nstar N0 with hNxdef
  set NB := N0 • n with hNBdef
  set qx := qstar N0 with hqxdef
  set Htot' : ShareDomain X B m → ℝ := fun d => ∑ s, H s d.1 d.2.1 d.2.2 with hHtot'def
  have hHtot1 : ContDiff ℝ 1 Htot' := ContDiff.sum fun s _ => hH1 s
  have hHtotDiffAt : DifferentiableAt ℝ Htot' (Nx, NB, qx) :=
    (hHtot1.differentiable one_ne_zero) (Nx, NB, qx)
  set L : ShareDomain X B m →L[ℝ] ℝ := fderiv ℝ Htot' (Nx, NB, qx) with hLdef
  have hHtot : HasFDerivAt Htot' L (Nx, NB, qx) := hHtotDiffAt.hasFDerivAt
  -- stationarity in the members, carried to the joint derivative `L`
  have hLNzero : ∀ a : X → ℝ, L (a, (0 : B → ℝ), (0 : Fin m → ℝ)) = 0 := by
    have hslice : HasFDerivAt (fun a => Htot' (a, NB, qx))
        (L.comp (ContinuousLinearMap.inl ℝ (X → ℝ) ((B → ℝ) × (Fin m → ℝ)))) Nx :=
      hasFDerivAt_slice_fst hHtot
    have hz : fderiv ℝ (fun N' => ∑ s, H s N' NB qx) Nx =
        L.comp (ContinuousLinearMap.inl ℝ (X → ℝ) ((B → ℝ) × (Fin m → ℝ))) := hslice.fderiv
    have hz0 : fderiv ℝ (fun N' => ∑ s, H s N' NB qx) Nx = 0 := hstatN N0 h0
    intro a
    have hcomp0 : L.comp (ContinuousLinearMap.inl ℝ (X → ℝ) ((B → ℝ) × (Fin m → ℝ))) = 0 := by
      rw [← hz, hz0]
    have hco := congrFun (congrArg (DFunLike.coe) hcomp0) a
    exact hco
  -- stationarity in the coordinates with multipliers, carried to the joint derivative `L`
  have hLqmu : ∀ c : Fin m → ℝ,
      L ((0 : X → ℝ), (0 : B → ℝ), c) = innerSL ℝ (mu N0) (fderiv ℝ C qx c) := by
    have hslice1 : HasFDerivAt (fun bc : (B → ℝ) × (Fin m → ℝ) => Htot' (Nx, bc))
        (L.comp (ContinuousLinearMap.inr ℝ (X → ℝ) ((B → ℝ) × (Fin m → ℝ)))) (NB, qx) :=
      hasFDerivAt_slice_snd hHtot
    have hslice2 : HasFDerivAt (fun q' => ∑ s, H s Nx NB q')
        ((L.comp (ContinuousLinearMap.inr ℝ (X → ℝ) ((B → ℝ) × (Fin m → ℝ)))).comp
          (ContinuousLinearMap.inr ℝ (B → ℝ) (Fin m → ℝ))) qx :=
      hasFDerivAt_slice_snd hslice1
    have hz : fderiv ℝ (fun q' => ∑ s, H s Nx NB q') qx =
        (L.comp (ContinuousLinearMap.inr ℝ (X → ℝ) ((B → ℝ) × (Fin m → ℝ)))).comp
          (ContinuousLinearMap.inr ℝ (B → ℝ) (Fin m → ℝ)) := hslice2.fderiv
    have hz0 : fderiv ℝ (fun q' => ∑ s, H s Nx NB q') qx =
        (innerSL ℝ (mu N0)).comp (fderiv ℝ C qx) := hstatQ N0 h0
    intro c
    have hcomp0 : (L.comp (ContinuousLinearMap.inr ℝ (X → ℝ) ((B → ℝ) × (Fin m → ℝ)))).comp
        (ContinuousLinearMap.inr ℝ (B → ℝ) (Fin m → ℝ))
        = (innerSL ℝ (mu N0)).comp (fderiv ℝ C qx) := by rw [← hz, hz0]
    have hco := congrFun (congrArg (DFunLike.coe) hcomp0) c
    exact hco
  -- feasibility along the branch: the constraint's derivative along it vanishes
  have hDCq0 : fderiv ℝ C qx (deriv qstar N0) = 0 := by
    have hCconst : HasDerivAt (fun N0' => C (qstar N0')) 0 N0 := by
      have heq : (fun N0' => C (qstar N0')) =ᶠ[nhds N0]
          (fun _ => (0 : EuclideanSpace ℝ (Fin k))) := by
        filter_upwards [Ioi_mem_nhds h0] with N0' hN0'
        exact hfeas N0' hN0'
      exact (hasDerivAt_const N0 (0 : EuclideanSpace ℝ (Fin k))).congr_of_eventuallyEq heq
    have hCchain : HasDerivAt (fun N0' => C (qstar N0'))
        (fderiv ℝ C qx (deriv qstar N0)) N0 := by
      have hCdiff : HasFDerivAt C (fderiv ℝ C qx) qx :=
        ((hC1.differentiable one_ne_zero) qx).hasFDerivAt
      have hqderiv0 : HasDerivAt qstar (deriv qstar N0) N0 :=
        (hqstar_diff N0 h0).hasDerivAt
      exact HasFDerivAt.comp_hasDerivAt N0 hCdiff hqderiv0
    exact hCchain.unique hCconst
  -- the derivative along the branch, by the chain rule
  have hNderiv : HasDerivAt Nstar (deriv Nstar N0) N0 := (hNstar_diff N0 h0).hasDerivAt
  have hqderiv : HasDerivAt qstar (deriv qstar N0) N0 := (hqstar_diff N0 h0).hasDerivAt
  have hNBderiv : HasDerivAt (fun N0' : ℝ => N0' • n) n N0 := by
    have := (hasDerivAt_id N0).smul_const n
    simpa using this
  have hgammaderiv : HasDerivAt (fun N0' : ℝ => (Nstar N0', N0' • n, qstar N0'))
      (deriv Nstar N0, n, deriv qstar N0) N0 :=
    hNderiv.prodMk (hNBderiv.prodMk hqderiv)
  have hpoint0 : (Nstar N0, N0 • n, qstar N0) =
      (fun N0' : ℝ => (Nstar N0', N0' • n, qstar N0')) N0 := rfl
  have hVderiv : HasDerivAt (fun N0' => Htot' (Nstar N0', N0' • n, qstar N0'))
      (L (deriv Nstar N0, n, deriv qstar N0)) N0 :=
    HasFDerivAt.comp_hasDerivAt_of_eq N0 hHtot hgammaderiv hpoint0
  -- the members' and the coordinates' terms vanish, leaving the boundary's
  have hVderiv' : L (deriv Nstar N0, n, deriv qstar N0)
      = L (deriv Nstar N0, (0 : B → ℝ), (0 : Fin m → ℝ))
        + L ((0 : X → ℝ), n, (0 : Fin m → ℝ)) + L ((0 : X → ℝ), (0 : B → ℝ), deriv qstar N0) := by
    have hsplit : (deriv Nstar N0, n, deriv qstar N0)
        = ((deriv Nstar N0, (0 : B → ℝ), (0 : Fin m → ℝ)) : ShareDomain X B m)
          + ((0 : X → ℝ), n, (0 : Fin m → ℝ)) + ((0 : X → ℝ), (0 : B → ℝ), deriv qstar N0) := by
      simp
    rw [hsplit, map_add, map_add]
  have hVderivClean : HasDerivAt (fun N0' => Htot' (Nstar N0', N0' • n, qstar N0'))
      (L ((0 : X → ℝ), n, (0 : Fin m → ℝ))) N0 := by
    have heq0 : L (deriv Nstar N0, n, deriv qstar N0) = L ((0 : X → ℝ), n, (0 : Fin m → ℝ)) := by
      rw [hVderiv']
      have h1 : L (deriv Nstar N0, (0 : B → ℝ), (0 : Fin m → ℝ)) = 0 := hLNzero (deriv Nstar N0)
      have h2 : L ((0 : X → ℝ), (0 : B → ℝ), deriv qstar N0) = 0 := by
        have h3 := hLqmu (deriv qstar N0)
        rw [hDCq0] at h3
        simpa using h3
      rw [h1, h2]
      ring
    rw [← heq0]
    exact hVderiv
  -- Euler's step: the derivative at λ = 1 of λ ↦ H(λ N*, λ N_B, q*), read two ways
  have hNx1 : HasDerivAt (fun lam : ℝ => lam • Nx) Nx 1 := by
    have := (hasDerivAt_id (1 : ℝ)).smul_const Nx
    simpa using this
  have hNB1 : HasDerivAt (fun lam : ℝ => lam • NB) NB 1 := by
    have := (hasDerivAt_id (1 : ℝ)).smul_const NB
    simpa using this
  have hqx1 : HasDerivAt (fun _ : ℝ => qx) (0 : Fin m → ℝ) 1 := hasDerivAt_const 1 qx
  have hgamma2deriv : HasDerivAt (fun lam : ℝ => (lam • Nx, lam • NB, qx))
      (Nx, NB, (0 : Fin m → ℝ)) 1 :=
    hNx1.prodMk (hNB1.prodMk hqx1)
  have hpoint1 : (Nx, NB, qx) = (fun lam : ℝ => (lam • Nx, lam • NB, qx)) 1 := by simp
  have hfderiv1 : HasDerivAt (fun lam : ℝ => Htot' (lam • Nx, lam • NB, qx))
      (L (Nx, NB, (0 : Fin m → ℝ))) 1 :=
    HasFDerivAt.comp_hasDerivAt_of_eq 1 hHtot hgamma2deriv hpoint1
  -- and directly, from each share's homogeneity
  have heuler : HasDerivAt (fun lam : ℝ => ∑ s, lam ^ (p s) * H s Nx NB qx)
      (∑ s, p s * H s Nx NB qx) 1 := by
    apply HasDerivAt.fun_sum
    intro s _
    have h1 : HasDerivAt (fun lam : ℝ => lam ^ (p s)) (p s * (1 : ℝ) ^ (p s - 1)) 1 :=
      Real.hasDerivAt_rpow_const (Or.inl one_ne_zero)
    have h2 := h1.mul_const (H s Nx NB qx)
    have h2' : p s * (1 : ℝ) ^ (p s - 1) * H s Nx NB qx = p s * H s Nx NB qx := by
      rw [Real.one_rpow]; ring
    rwa [h2'] at h2
  have heventually :
      (fun lam : ℝ => Htot' (lam • Nx, lam • NB, qx))
        =ᶠ[nhds (1 : ℝ)] (fun lam : ℝ => ∑ s, lam ^ (p s) * H s Nx NB qx) := by
    filter_upwards [Ioi_mem_nhds (show (0 : ℝ) < 1 by norm_num)] with lam hlam
    show (∑ s, H s (lam • Nx) (lam • NB) qx) = ∑ s, lam ^ (p s) * H s Nx NB qx
    exact Finset.sum_congr rfl fun s _ => hHomog s Nx NB qx lam hlam
  have hfderiv1' : HasDerivAt (fun lam : ℝ => Htot' (lam • Nx, lam • NB, qx))
      (∑ s, p s * H s Nx NB qx) 1 := heuler.congr_of_eventuallyEq heventually
  have hLNBeq : L (Nx, NB, (0 : Fin m → ℝ)) = ∑ s, p s * H s Nx NB qx :=
    hfderiv1.unique hfderiv1'
  -- assemble: `L(N*, N_B, 0) = N₀ L(0, n, 0)`
  have hLNBsplit : L (Nx, NB, (0 : Fin m → ℝ))
      = L (Nx, (0 : B → ℝ), (0 : Fin m → ℝ)) + L ((0 : X → ℝ), NB, (0 : Fin m → ℝ)) := by
    have hsplit : (Nx, NB, (0 : Fin m → ℝ))
        = ((Nx, (0 : B → ℝ), (0 : Fin m → ℝ)) : ShareDomain X B m) + ((0 : X → ℝ), NB, (0 : Fin m → ℝ)) := by
      simp
    rw [hsplit, map_add]
  have hLNBscale : L ((0 : X → ℝ), NB, (0 : Fin m → ℝ)) = N0 * L ((0 : X → ℝ), n, (0 : Fin m → ℝ)) := by
    have hscale : ((0 : X → ℝ), NB, (0 : Fin m → ℝ)) = N0 • ((0 : X → ℝ), n, (0 : Fin m → ℝ)) := by
      simp [hNBdef]
    rw [hscale, map_smul, smul_eq_mul]
  have hLNBcalc : N0 * L ((0 : X → ℝ), n, (0 : Fin m → ℝ)) = ∑ s, p s * H s Nx NB qx := by
    have h1 : L (Nx, (0 : B → ℝ), (0 : Fin m → ℝ)) = 0 := hLNzero Nx
    rw [← hLNBeq, hLNBsplit, h1, zero_add, hLNBscale]
  have hfinalderiv : L ((0 : X → ℝ), n, (0 : Fin m → ℝ)) = (∑ s, p s * H s Nx NB qx) / N0 := by
    rw [eq_div_iff (ne_of_gt h0), mul_comm]
    exact hLNBcalc
  exact hVderivClean.congr_deriv hfinalderiv

open Filter Topology in
/-- `degree-identity.independence-of-powers`: distinct real powers are linearly independent as functions on the
positive reals. If a finite combination of `lam ^ (pw s)` with distinct exponents vanishes at every positive `lam`,
every coefficient is zero. The largest exponent's term, divided by its own power, is a constant equal to minus a sum
of terms that each tend to zero as `lam` grows, so its coefficient is zero; induction does the rest. -/
theorem rpow_linear_independent {S : Type*} [DecidableEq S] (pw cf : S → ℝ) :
    ∀ t : Finset S, Set.InjOn pw t →
      (∀ lam : ℝ, 0 < lam → ∑ s ∈ t, cf s * lam ^ (pw s) = 0) → ∀ s ∈ t, cf s = 0 := by
  intro t
  induction t using Finset.strongInduction with
  | _ t ih =>
    intro hinj hzero
    rcases t.eq_empty_or_nonempty with rfl | hne
    · simp
    obtain ⟨m, hm, hmax⟩ := t.exists_max_image pw hne
    have hkey : ∀ lam : ℝ, 1 < lam →
        cf m = -∑ s ∈ t.erase m, cf s * lam ^ (pw s - pw m) := by
      intro lam hlam
      have hlam0 : (0 : ℝ) < lam := by linarith
      have hpow : (0 : ℝ) < lam ^ (pw m) := Real.rpow_pos_of_pos hlam0 _
      have hsplit := Finset.add_sum_erase t (fun s => cf s * lam ^ (pw s)) hm
      have h0 := hzero lam hlam0
      rw [← hsplit] at h0
      have hdiv : cf m + ∑ s ∈ t.erase m, cf s * lam ^ (pw s - pw m) = 0 := by
        have hq : (cf m * lam ^ (pw m)
            + ∑ s ∈ t.erase m, cf s * lam ^ (pw s)) / lam ^ (pw m) = 0 := by
          rw [h0, zero_div]
        rw [add_div, Finset.sum_div, mul_div_assoc, div_self (ne_of_gt hpow), mul_one] at hq
        refine hq.symm ▸ ?_
        congr 1
        refine Finset.sum_congr rfl fun s _ => ?_
        rw [mul_div_assoc, Real.rpow_sub hlam0]
      linarith [hdiv]
    have hzeroc : cf m = 0 := by
      have htend : Tendsto (fun lam : ℝ => -∑ s ∈ t.erase m, cf s * lam ^ (pw s - pw m))
          atTop (𝓝 (-∑ s ∈ t.erase m, (0 : ℝ))) := by
        refine Filter.Tendsto.neg (tendsto_finsetSum _ fun s hs => ?_)
        have hlt : pw s < pw m := by
          rcases lt_or_eq_of_le (hmax s (Finset.mem_of_mem_erase hs)) with h | h
          · exact h
          · exact absurd (hinj (Finset.mem_of_mem_erase hs) hm h)
              (Finset.ne_of_mem_erase hs)
        have hdecay : Tendsto (fun lam : ℝ => lam ^ (pw s - pw m)) atTop (𝓝 0) := by
          have := tendsto_rpow_neg_atTop (y := pw m - pw s) (by linarith)
          simpa [neg_sub] using this
        simpa using hdecay.const_mul (cf s)
      have hconst : Tendsto (fun _ : ℝ => cf m) atTop (𝓝 (-∑ s ∈ t.erase m, (0 : ℝ))) := by
        refine htend.congr' ?_
        filter_upwards [eventually_gt_atTop (1 : ℝ)] with lam hlam
        exact (hkey lam hlam).symm
      simpa using tendsto_nhds_unique tendsto_const_nhds hconst
    intro s hs
    rcases eq_or_ne s m with rfl | hne'
    · exact hzeroc
    refine ih (t.erase m) (Finset.erase_ssubset hm)
      (hinj.mono fun x hx => Finset.mem_of_mem_erase hx) ?_ s
      (Finset.mem_erase.mpr ⟨hne', hs⟩)
    intro lam hlam
    have hsplit := Finset.add_sum_erase t (fun s => cf s * lam ^ (pw s)) hm
    have h0 := hzero lam hlam
    rw [← hsplit, hzeroc, zero_mul, zero_add] at h0
    exact h0

/-- `degree-identity.rays`: one degree and no absolute scale, over coefficients. With distinct degrees `p s`, the
components `g s w` of each class's gradient, scaling along the ray as `lam ^ (p s - 1)`, sum to zero at every positive
`lam` exactly when each class's gradient vanishes; and a class of non-zero degree whose value `lam ^ (p s) * Hval s`
is constant along the ray has zero value, since `2 ^ (p s) ≠ 1`. -/
theorem one_degree_no_absolute_scale {S W : Type*} [Fintype S] [DecidableEq S]
    (p : S → ℝ) (hp : Function.Injective p) (g : S → W → ℝ) (Hval cval : S → ℝ) :
    ((∀ lam : ℝ, 0 < lam → ∀ w : W, ∑ s, g s w * lam ^ (p s - 1) = 0)
        ↔ ∀ (s : S) (w : W), g s w = 0)
      ∧ (∀ s : S, p s ≠ 0 →
          (∀ lam : ℝ, 0 < lam → lam ^ (p s) * Hval s = cval s) → Hval s = 0) := by
  constructor
  · constructor
    · intro hray s w
      refine rpow_linear_independent (fun s => p s - 1) (fun s => g s w) Finset.univ
        (fun a _ b _ hab => hp (by linarith [sub_left_injective hab])) ?_ s (Finset.mem_univ s)
      intro lam hlam
      exact hray lam hlam w
    · intro hzero lam _ w
      exact Finset.sum_eq_zero fun s _ => by rw [hzero s w, zero_mul]
  · intro s hps hray
    have h1 := hray 1 one_pos
    rw [Real.one_rpow, one_mul] at h1
    have h2 := hray 2 two_pos
    rw [← h1] at h2
    have hne : (2 : ℝ) ^ (p s) ≠ 1 := by
      rcases lt_or_gt_of_ne hps with h | h
      · have hlt : (2 : ℝ) ^ (p s) < (2 : ℝ) ^ (0 : ℝ) :=
          (Real.rpow_lt_rpow_left_iff one_lt_two).mpr h
        rw [Real.rpow_zero] at hlt
        exact ne_of_lt hlt
      · have hgt : (2 : ℝ) ^ (0 : ℝ) < (2 : ℝ) ^ (p s) :=
          (Real.rpow_lt_rpow_left_iff one_lt_two).mpr h
        rw [Real.rpow_zero] at hgt
        exact ne_of_gt hgt
    have hz : ((2 : ℝ) ^ (p s) - 1) * Hval s = 0 := by
      rw [sub_mul, one_mul, h2, sub_self]
    rcases mul_eq_zero.mp hz with h | h
    · exact absurd (sub_eq_zero.mp h) hne
    · exact h

section ForShares

variable {X Q F S : Type*} [Fintype X] [NormedAddCommGroup Q] [NormedSpace ℝ Q]
  [NormedAddCommGroup F] [NormedSpace ℝ F] [Fintype S]

/-- A point `(N, q)` of a closed arrangement is stationary: feasible, stationary in the members `N`, and stationary
in `q` along the constraint, the gradient in `q` vanishing on the kernel of the constraint's derivative. `V s` is the
share of class `s`; with no boundary a share takes the members alone. -/
def Stationary (V : S → (X → ℝ) → Q → ℝ) (C : Q → F) (N : X → ℝ) (q : Q) : Prop :=
  C q = 0 ∧ fderiv ℝ (fun N' => ∑ s, V s N' q) N = 0 ∧
    ∀ v : Q, fderiv ℝ C q v = 0 → fderiv ℝ (fun q' => ∑ s, V s N q') q v = 0

/-- Class `s` is stationary by itself at `(N, q)`: its gradient in the members vanishes and its gradient in `q`
vanishes on the kernel of the constraint's derivative. -/
def ClassStationary (V : S → (X → ℝ) → Q → ℝ) (C : Q → F) (s : S) (N : X → ℝ) (q : Q) :
    Prop :=
  fderiv ℝ (fun N' => V s N' q) N = 0 ∧
    ∀ v : Q, fderiv ℝ C q v = 0 → fderiv ℝ (fun q' => V s N q') q v = 0

omit [NormedAddCommGroup Q] [NormedSpace ℝ Q] [Fintype S] in
/-- `degree-identity.rays`: a class of degree `p` has a gradient in the members homogeneous of degree `p - 1` along
the ray, `D_N V(t • N) a = t ^ (p - 1) * D_N V(N) a`. -/
theorem fderiv_members_along_ray (V : S → (X → ℝ) → Q → ℝ) (p : S → ℝ)
    (hhom : ∀ s N q (t : ℝ), 0 < t → V s (t • N) q = t ^ (p s) * V s N q)
    (hdN : ∀ s N q, DifferentiableAt ℝ (fun N' => V s N' q) N)
    (s : S) (N : X → ℝ) (q : Q) {t : ℝ} (ht : 0 < t) (a : X → ℝ) :
    fderiv ℝ (fun N' => V s N' q) (t • N) a
      = t ^ (p s - 1) * fderiv ℝ (fun N' => V s N' q) N a := by
  set f : (X → ℝ) → ℝ := fun N' => V s N' q with hf
  have h1 : HasFDerivAt (fun N' => f (t • N'))
      ((fderiv ℝ f (t • N)).comp (t • ContinuousLinearMap.id ℝ (X → ℝ))) N :=
    (hdN s (t • N) q).hasFDerivAt.comp N ((hasFDerivAt_id N).const_smul t)
  have h2 : HasFDerivAt (fun N' => f (t • N')) (t ^ (p s) • fderiv ℝ f N) N := by
    have hfun : (fun N' => f (t • N')) = fun N' => t ^ (p s) * f N' :=
      funext fun N' => hhom s N' q t ht
    rw [hfun]
    exact (hdN s N q).hasFDerivAt.const_mul _
  have h3 := congrArg (fun L : (X → ℝ) →L[ℝ] ℝ => L a) (h1.unique h2)
  simp only [ContinuousLinearMap.comp_apply, smul_apply,
    ContinuousLinearMap.id_apply, smul_eq_mul, map_smul] at h3
  have hpow : t ^ (p s) = t * t ^ (p s - 1) := by
    rw [Real.rpow_sub ht, Real.rpow_one]
    field_simp
  rw [hpow, mul_assoc] at h3
  exact mul_left_cancel₀ (ne_of_gt ht) h3

omit [Fintype X] [Fintype S] in
/-- `degree-identity.rays`: a class of degree `p` has a gradient in `q` homogeneous of degree `p` along the ray,
`D_q V(t • N) v = t ^ p * D_q V(N) v`. -/
theorem fderiv_coordinates_along_ray (V : S → (X → ℝ) → Q → ℝ) (p : S → ℝ)
    (hhom : ∀ s N q (t : ℝ), 0 < t → V s (t • N) q = t ^ (p s) * V s N q)
    (hdQ : ∀ s N q, DifferentiableAt ℝ (fun q' => V s N q') q)
    (s : S) (N : X → ℝ) (q : Q) {t : ℝ} (ht : 0 < t) (v : Q) :
    fderiv ℝ (fun q' => V s (t • N) q') q v
      = t ^ (p s) * fderiv ℝ (fun q' => V s N q') q v := by
  have hfun : (fun q' => V s (t • N) q') = fun q' => t ^ (p s) * V s N q' :=
    funext fun q' => hhom s N q' t ht
  rw [hfun, fderiv_const_mul (hdQ s N q)]
  simp

omit [NormedAddCommGroup Q] [NormedSpace ℝ Q] [Fintype S] in
/-- Euler's relation for one class: where its gradient in the members vanishes at `N`, `p * V(N, q) = 0`, the
derivative at `t = 1` of `t ↦ V(t • N, q)` read once by the chain rule and once by homogeneity (Euler's identity for
homogeneous functions, Encyclopedia of Mathematics, Homogeneous function). -/
theorem degree_mul_value_eq_zero (V : S → (X → ℝ) → Q → ℝ) (p : S → ℝ)
    (hhom : ∀ s N q (t : ℝ), 0 < t → V s (t • N) q = t ^ (p s) * V s N q)
    (hdN : ∀ s N q, DifferentiableAt ℝ (fun N' => V s N' q) N)
    (s : S) (N : X → ℝ) (q : Q) (hg : fderiv ℝ (fun N' => V s N' q) N = 0) :
    p s * V s N q = 0 := by
  have hpath : HasDerivAt (fun t : ℝ => t • N) N 1 := by
    simpa using (hasDerivAt_id (1 : ℝ)).smul_const N
  have hc : HasDerivAt (fun t : ℝ => V s (t • N) q)
      (fderiv ℝ (fun N' => V s N' q) N N) 1 :=
    (hdN s N q).hasFDerivAt.comp_hasDerivAt_of_eq 1 hpath (by simp)
  rw [hg, zero_apply] at hc
  have hh : HasDerivAt (fun t : ℝ => t ^ (p s) * V s N q) (p s * V s N q) 1 := by
    have h1 : HasDerivAt (fun t : ℝ => t ^ (p s)) (p s * (1 : ℝ) ^ (p s - 1)) 1 :=
      Real.hasDerivAt_rpow_const (Or.inl one_ne_zero)
    simpa [Real.one_rpow] using h1.mul_const (V s N q)
  have heq : (fun t : ℝ => V s (t • N) q) =ᶠ[nhds (1 : ℝ)]
      (fun t : ℝ => t ^ (p s) * V s N q) := by
    filter_upwards [Ioi_mem_nhds (show (0 : ℝ) < 1 by norm_num)] with t ht
    exact hhom s N q t ht
  exact ((hh.congr_of_eventuallyEq heq).unique hc)

/-- `degree-identity.rays`: one degree and no absolute scale, for shares. Let the classes `V s` of a closed
arrangement have distinct degrees `p s`, and let `(N, q)` be stationary. Then the ray `t • N` is stationary exactly
when each class is stationary by itself; on a stationary ray every class of non-zero degree has zero value; with a
single class the per-class condition is stationarity itself; and with a single class of non-zero degree the value
vanishes on the whole ray. -/
theorem one_degree_no_absolute_scale_of_shares (V : S → (X → ℝ) → Q → ℝ) (p : S → ℝ)
    (hp : Function.Injective p)
    (hhom : ∀ s N q (t : ℝ), 0 < t → V s (t • N) q = t ^ (p s) * V s N q)
    (hdN : ∀ s N q, DifferentiableAt ℝ (fun N' => V s N' q) N)
    (hdQ : ∀ s N q, DifferentiableAt ℝ (fun q' => V s N q') q)
    (C : Q → F) (N : X → ℝ) (q : Q) (hstat : Stationary V C N q) :
    ((∀ t : ℝ, 0 < t → Stationary V C (t • N) q) ↔ ∀ s, ClassStationary V C s N q)
      ∧ ((∀ t : ℝ, 0 < t → Stationary V C (t • N) q) →
          ∀ s, p s ≠ 0 → ∀ t : ℝ, 0 < t → V s (t • N) q = 0)
      ∧ ((∀ s s' : S, s = s') →
          ((∀ s, ClassStationary V C s N q) ↔
            (fderiv ℝ (fun N' => ∑ s, V s N' q) N = 0 ∧
              ∀ v : Q, fderiv ℝ C q v = 0 → fderiv ℝ (fun q' => ∑ s, V s N q') q v = 0)))
      ∧ ((∀ s s' : S, s = s') → (∀ s, p s ≠ 0) →
          ∀ t : ℝ, 0 < t → ∑ s, V s (t • N) q = 0) := by
  classical
  -- the sum's gradients are the sums of the classes' gradients
  have hsumN : ∀ N' : X → ℝ, ∀ a : X → ℝ,
      fderiv ℝ (fun N'' => ∑ s, V s N'' q) N' a = ∑ s, fderiv ℝ (fun N'' => V s N'' q) N' a := by
    intro N' a
    rw [fderiv_fun_sum (fun s _ => hdN s N' q), sum_apply]
  have hsumQ : ∀ N' : X → ℝ, ∀ v : Q,
      fderiv ℝ (fun q' => ∑ s, V s N' q') q v = ∑ s, fderiv ℝ (fun q' => V s N' q') q v := by
    intro N' v
    rw [fderiv_fun_sum (fun s _ => hdQ s N' q), sum_apply]
  -- the equivalence
  have hiff : (∀ t : ℝ, 0 < t → Stationary V C (t • N) q) ↔ ∀ s, ClassStationary V C s N q := by
    constructor
    · intro hray s
      refine ⟨?_, fun v hv => ?_⟩
      · ext a
        refine rpow_linear_independent (fun s => p s - 1) (fun s => fderiv ℝ (fun N' => V s N' q) N a)
          Finset.univ (fun a _ b _ hab => hp (by linarith [sub_left_injective hab])) ?_ s
          (Finset.mem_univ s)
        intro lam hlam
        have h0 := congrArg (fun L : (X → ℝ) →L[ℝ] ℝ => L a) (hray lam hlam).2.1
        simp only [zero_apply] at h0
        rw [hsumN] at h0
        rw [← h0]
        refine Finset.sum_congr rfl fun s _ => ?_
        rw [fderiv_members_along_ray V p hhom hdN s N q hlam a, mul_comm]
      · refine rpow_linear_independent p (fun s => fderiv ℝ (fun q' => V s N q') q v) Finset.univ
          (fun a _ b _ hab => hp hab) ?_ s (Finset.mem_univ s)
        intro lam hlam
        have h0 := (hray lam hlam).2.2 v hv
        rw [hsumQ] at h0
        rw [← h0]
        refine Finset.sum_congr rfl fun s _ => ?_
        rw [fderiv_coordinates_along_ray V p hhom hdQ s N q hlam v, mul_comm]
    · intro hcls t ht
      refine ⟨hstat.1, ?_, fun v hv => ?_⟩
      · ext a
        rw [hsumN, zero_apply]
        refine Finset.sum_eq_zero fun s _ => ?_
        rw [fderiv_members_along_ray V p hhom hdN s N q ht a, (hcls s).1,
          zero_apply, mul_zero]
      · rw [hsumQ]
        refine Finset.sum_eq_zero fun s _ => ?_
        rw [fderiv_coordinates_along_ray V p hhom hdQ s N q ht v, (hcls s).2 v hv, mul_zero]
  -- on a stationary ray, a class of non-zero degree has zero value all along it
  have hzero : (∀ t : ℝ, 0 < t → Stationary V C (t • N) q) →
      ∀ s, p s ≠ 0 → ∀ t : ℝ, 0 < t → V s (t • N) q = 0 := by
    intro hray s hps t ht
    have hv := degree_mul_value_eq_zero V p hhom hdN s N q ((hiff.mp hray s).1)
    have hV0 : V s N q = 0 := (mul_eq_zero.mp hv).resolve_left hps
    rw [hhom s N q t ht, hV0, mul_zero]
  -- at one class, the class's condition is the sum's
  have hone : (∀ s s' : S, s = s') →
      ((∀ s, ClassStationary V C s N q) ↔
        (fderiv ℝ (fun N' => ∑ s, V s N' q) N = 0 ∧
          ∀ v : Q, fderiv ℝ C q v = 0 → fderiv ℝ (fun q' => ∑ s, V s N q') q v = 0)) := by
    intro hsub
    rcases isEmpty_or_nonempty S with hS | ⟨⟨s₀⟩⟩
    · refine ⟨fun _ => ⟨?_, fun v _ => ?_⟩, fun _ s => isEmptyElim s⟩
      · simp
      · simp
    · have hsumV : ∀ N' q', ∑ s, V s N' q' = V s₀ N' q' := by
        intro N' q'
        rw [Finset.sum_eq_single s₀ (fun b _ hb => absurd (hsub b s₀) hb)
          (fun h => absurd (Finset.mem_univ s₀) h)]
      simp only [hsumV]
      constructor
      · intro h
        exact h s₀
      · intro h s
        rw [hsub s s₀]
        exact h
  refine ⟨hiff, hzero, hone, fun hsub hps t ht => ?_⟩
  have hcls : ∀ s, ClassStationary V C s N q := (hone hsub).mpr ⟨hstat.2.1, hstat.2.2⟩
  exact Finset.sum_eq_zero fun s _ => hzero (hiff.mpr hcls) s (hps s) t ht

end ForShares

/-- `degree-identity.closed-arrangements`: closed arrangements, over the shares' values. Where the degree-weighted
sum of the values vanishes, the values sum to zero when every degree is one; and when every degree is positive,
either every value is zero or some value is negative. -/
theorem closed_arrangements {S : Type*} [Fintype S] (p V : S → ℝ)
    (hstat : ∑ s, p s * V s = 0) :
    ((∀ s, p s = 1) → ∑ s, V s = 0)
      ∧ ((∀ s, 0 < p s) → ((∀ s, V s = 0) ∨ ∃ s, V s < 0)) := by
  constructor
  · intro hone
    rw [← hstat]
    exact (Finset.sum_congr rfl fun s _ => by rw [hone s, one_mul]).symm
  · intro hpos
    by_cases hall : ∀ s, 0 ≤ V s
    · refine Or.inl fun s => ?_
      have hterms : ∀ s ∈ (Finset.univ : Finset S), p s * V s = 0 :=
        (Finset.sum_eq_zero_iff_of_nonneg
          (fun s _ => mul_nonneg (hpos s).le (hall s))).mp hstat
      have := hterms s (Finset.mem_univ s)
      exact (mul_eq_zero.mp this).resolve_left (ne_of_gt (hpos s))
    · obtain ⟨s, hs⟩ := not_forall.mp hall
      exact Or.inr ⟨s, lt_of_not_ge hs⟩

/-- `degree-identity.closed-arrangements`: closed arrangements, at a stationary point. Let each share `V s` be
positively homogeneous of degree `p s` in the members and differentiable at `N`. Where the total has derivative zero
at `N`, the degree-weighted sum of the shares vanishes there; with every degree one the total vanishes there; so with
every degree one and the total positive away from zero, no non-zero `N` is stationary; and with every degree positive,
either every share vanishes at `N` or one is negative. -/
theorem closed_arrangements_of_stationary {X S : Type*} [Fintype X] [Fintype S]
    (V : S → (X → ℝ) → ℝ) (p : S → ℝ)
    (hhom : ∀ s (M : X → ℝ) (t : ℝ), 0 < t → V s (t • M) = t ^ (p s) * V s M)
    (N : X → ℝ) (hdiff : ∀ s, DifferentiableAt ℝ (V s) N) :
    (HasFDerivAt (fun M => ∑ s, V s M) (0 : (X → ℝ) →L[ℝ] ℝ) N →
        ∑ s, p s * V s N = 0)
      ∧ ((∀ s, p s = 1) → HasFDerivAt (fun M => ∑ s, V s M) (0 : (X → ℝ) →L[ℝ] ℝ) N →
          ∑ s, V s N = 0)
      ∧ ((∀ s, p s = 1) → (∀ M : X → ℝ, M ≠ 0 → 0 < ∑ s, V s M) → N ≠ 0 →
          ¬ HasFDerivAt (fun M => ∑ s, V s M) (0 : (X → ℝ) →L[ℝ] ℝ) N)
      ∧ (HasFDerivAt (fun M => ∑ s, V s M) (0 : (X → ℝ) →L[ℝ] ℝ) N → (∀ s, 0 < p s) →
          (∀ s, V s N = 0) ∨ ∃ s, V s N < 0) := by
  -- Euler's relation for each share: the derivative at `t = 1` of `t ↦ V s (t • N)`, read two ways
  have heuler : ∀ s, fderiv ℝ (V s) N N = p s * V s N := by
    intro s
    have hpath : HasDerivAt (fun t : ℝ => t • N) N 1 := by
      simpa using (hasDerivAt_id (1 : ℝ)).smul_const N
    have hc : HasDerivAt (fun t : ℝ => V s (t • N)) (fderiv ℝ (V s) N N) 1 :=
      (hdiff s).hasFDerivAt.comp_hasDerivAt_of_eq 1 hpath (by simp)
    have hh : HasDerivAt (fun t : ℝ => t ^ (p s) * V s N) (p s * V s N) 1 := by
      have h1 : HasDerivAt (fun t : ℝ => t ^ (p s)) (p s * (1 : ℝ) ^ (p s - 1)) 1 :=
        Real.hasDerivAt_rpow_const (Or.inl one_ne_zero)
      simpa [Real.one_rpow] using h1.mul_const (V s N)
    have heq : (fun t : ℝ => V s (t • N)) =ᶠ[nhds (1 : ℝ)]
        (fun t : ℝ => t ^ (p s) * V s N) := by
      filter_upwards [Ioi_mem_nhds (show (0 : ℝ) < 1 by norm_num)] with t ht
      exact hhom s N t ht
    exact hc.unique (hh.congr_of_eventuallyEq heq)
  -- at a stationary point the degree-weighted sum vanishes
  have hsum : HasFDerivAt (fun M => ∑ s, V s M) (0 : (X → ℝ) →L[ℝ] ℝ) N →
      ∑ s, p s * V s N = 0 := by
    intro hstat
    have hH : HasFDerivAt (fun M => ∑ s, V s M) (∑ s, fderiv ℝ (V s) N) N :=
      HasFDerivAt.fun_sum fun s _ => (hdiff s).hasFDerivAt
    have h0 := congrArg (fun L : (X → ℝ) →L[ℝ] ℝ => L N) (hH.unique hstat)
    simp only [FunLike.coe_sum, Finset.sum_apply, zero_apply, heuler] at h0
    exact h0
  have hone : (∀ s, p s = 1) → HasFDerivAt (fun M => ∑ s, V s M) (0 : (X → ℝ) →L[ℝ] ℝ) N →
      ∑ s, V s N = 0 :=
    fun hp hstat => (closed_arrangements p (fun s => V s N) (hsum hstat)).1 hp
  refine ⟨hsum, hone, fun hp hpos hN hstat => ?_,
    fun hstat hp => (closed_arrangements p (fun s => V s N) (hsum hstat)).2 hp⟩
  have h1 := hone hp hstat
  have h2 := hpos N hN
  linarith

end CutStructure.DegreeIdentity
