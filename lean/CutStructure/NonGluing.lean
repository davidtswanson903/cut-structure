import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fintype.Prod
import Mathlib.LinearAlgebra.Span.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Exact constraints do not glue

A cut divided into finitely many cells, each pair of neighbouring cells joined by an oriented face, is a finite
directed graph: the cells its vertices, the faces its edges, a flux a number on each edge. The divergence at a cell is
the flux leaving it less the flux arriving, and Gauss's constraint (Jackson 1999) says that a cell's charge is that divergence.

* On a closed graph, every edge having both its ends among the cells, the divergences sum to zero: a closed cut holds
  no net charge.
* The charges of a piece, a set of cells, sum to the flux through the edges leaving it less the flux through the
  edges entering it: the edges inside a piece cancel, and only its interfaces remain.
* Pieces composed into one object each carry their own copy of the flux. The composed charges sum to the jumps across
  the interfaces, each edge's copy at its source end's piece less its copy at its target end's; the pieces glue into
  one flux on the whole exactly when no edge jumps, and then the total vanishes.
* A mismatch of one piece's copy on one edge is a source on that edge, at that piece's end, equal to the mismatch, and
  nowhere else.
* So two composed objects can agree on every piece's readings, the flux on the edges inside it, and differ on the
  whole-cut constraint: the pieces' readings do not decide it without the interface data, and with the interface data
  they do.

In the general linear form, a linear constraint is decided by linear readings exactly when the readings' kernel lies in
the constraint's, so one configuration the readings do not see and the constraint does shows the constraint undecided.
-/

namespace CutStructure.NonGluing

open scoped BigOperators

section Graph

variable {V E ι : Type*} [Fintype V] [Fintype E] [DecidableEq V]

/-- The divergence of a flux `f` on the edges of a finite directed graph with ends `src` and `dst`: at each vertex, the
flux on the edges leaving it less the flux on the edges arriving. -/
def divergence (src dst : E → V) (f : E → ℝ) (v : V) : ℝ :=
  ∑ e, ((if src e = v then f e else 0) - (if dst e = v then f e else 0))

/-- `non-gluing.whole-cut-constraints`: on a closed graph the divergences of any flux sum to zero, so a closed cut
holds no net charge. -/
theorem sum_divergence (src dst : E → V) (f : E → ℝ) : ∑ v, divergence src dst f v = 0 := by
  unfold divergence
  rw [Finset.sum_comm]
  refine Finset.sum_eq_zero fun e _ => ?_
  rw [Finset.sum_sub_distrib]
  simp

omit [Fintype V] in
/-- `non-gluing.whole-cut-constraints`: the charges of a piece `P` sum to the flux on the edges leaving it less the
flux on the edges entering it; an edge with both ends in `P` counts once each way and cancels, so only the interface
edges remain. -/
theorem sum_divergence_piece (src dst : E → V) (f : E → ℝ) (P : Finset V) :
    ∑ v ∈ P, divergence src dst f v =
      ∑ e, ((if src e ∈ P then f e else 0) - (if dst e ∈ P then f e else 0)) := by
  unfold divergence
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun e _ => ?_
  rw [Finset.sum_sub_distrib]
  simp [Finset.sum_ite_eq]

/-- The charge of a composed object at a vertex: the divergence there of the flux its own piece carries, the pieces
assigned by `piece` and piece `i` carrying the flux `g i`. -/
def composedCharge (src dst : E → V) (piece : V → ι) (g : ι → E → ℝ) (v : V) : ℝ :=
  divergence src dst (g (piece v)) v

/-- The jump at an edge of a composed object: the copy its source end's piece carries less the copy its target end's
piece carries. -/
def interfaceJump (src dst : E → V) (piece : V → ι) (g : ι → E → ℝ) (e : E) : ℝ :=
  g (piece (src e)) e - g (piece (dst e)) e

variable {src dst : E → V} {piece : V → ι} {g : ι → E → ℝ}

/-- `non-gluing.whole-cut-constraints`: a composed object's charges sum to the jumps across its edges. -/
theorem sum_composedCharge : ∑ v, composedCharge src dst piece g v = ∑ e, interfaceJump src dst piece g e := by
  unfold composedCharge divergence interfaceJump
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun e _ => ?_
  rw [Finset.sum_sub_distrib]
  simp

omit [Fintype V] [Fintype E] [DecidableEq V] in
/-- An edge with both ends in one piece does not jump. -/
theorem interfaceJump_of_interior {e : E} (h : piece (src e) = piece (dst e)) :
    interfaceJump src dst piece g e = 0 := by
  simp [interfaceJump, h]

/-- The pieces glue when one flux `F` on the whole agrees with every piece's copy on every edge that touches it. -/
def Glues (src dst : E → V) (piece : V → ι) (g : ι → E → ℝ) : Prop :=
  ∃ F : E → ℝ, ∀ e, g (piece (src e)) e = F e ∧ g (piece (dst e)) e = F e

omit [Fintype V] [Fintype E] [DecidableEq V] in
/-- `non-gluing.whole-cut-constraints`: the pieces glue into one flux on the whole exactly when no edge jumps, that
is, only if their fluxes agree across every interface. -/
theorem glues_iff : Glues src dst piece g ↔ ∀ e, interfaceJump src dst piece g e = 0 := by
  constructor
  · rintro ⟨F, hF⟩ e
    simp [interfaceJump, (hF e).1, (hF e).2]
  · intro h
    refine ⟨fun e => g (piece (src e)) e, fun e => ⟨rfl, ?_⟩⟩
    have he := h e
    simp only [interfaceJump] at he
    linarith

omit [Fintype V] in
/-- Glued pieces read the divergence of the one flux they agree on. -/
theorem composedCharge_of_glues {F : E → ℝ} (hF : ∀ e, g (piece (src e)) e = F e ∧ g (piece (dst e)) e = F e) :
    composedCharge src dst piece g = divergence src dst F := by
  funext v
  unfold composedCharge divergence
  refine Finset.sum_congr rfl fun e _ => ?_
  have h1 : (if src e = v then g (piece v) e else 0) = (if src e = v then F e else 0) := by
    split_ifs with h
    · rw [← h]
      exact (hF e).1
    · rfl
  have h2 : (if dst e = v then g (piece v) e else 0) = (if dst e = v then F e else 0) := by
    split_ifs with h
    · rw [← h]
      exact (hF e).2
    · rfl
  rw [h1, h2]

/-- `non-gluing.whole-cut-constraints`: pieces that glue on a closed cut hold no net charge. -/
theorem sum_composedCharge_of_glues (h : Glues src dst piece g) : ∑ v, composedCharge src dst piece g v = 0 := by
  rw [sum_composedCharge]
  exact Finset.sum_eq_zero fun e _ => glues_iff.mp h e

variable [DecidableEq ι] [DecidableEq E]

/-- Every piece carries the one flux `F`, except that piece `j` carries `F e₀ + δ` on the edge `e₀`. -/
def mismatched (F : E → ℝ) (j : ι) (e₀ : E) (δ : ℝ) : ι → E → ℝ :=
  fun i e => if i = j ∧ e = e₀ then F e + δ else F e

omit [Fintype V] in
/-- `non-gluing.whole-cut-constraints`: a mismatch is a source on its edge equal to the mismatch. The composed
object's charge differs from the one flux's divergence only at the ends of `e₀` that lie in piece `j`, by `δ` at its
source end and `-δ` at its target end. -/
theorem composedCharge_mismatched (F : E → ℝ) (j : ι) (e₀ : E) (δ : ℝ) (v : V) :
    composedCharge src dst piece (mismatched F j e₀ δ) v - divergence src dst F v =
      if piece v = j then δ * ((if src e₀ = v then 1 else 0) - (if dst e₀ = v then 1 else 0)) else 0 := by
  unfold composedCharge divergence mismatched
  rw [← Finset.sum_sub_distrib]
  by_cases hv : piece v = j
  · subst hv
    simp only [true_and, ↓reduceIte]
    rw [Finset.sum_eq_single e₀]
    · simp only [↓reduceIte]
      split_ifs <;> ring
    · intro e _ he
      simp [he]
    · simp
  · simp [hv]

/-- `non-gluing.whole-cut-constraints`: the whole-cut constraint is not decided by the pieces' readings without the
interface data. Across an interface edge `e₀`, the one flux `F` and the same flux with its source end's piece's copy of
`e₀` shifted by `δ ≠ 0` agree on the flux inside every piece; the first holds no net charge on the closed cut, and the
second does. -/
theorem not_decided_without_interface_data (F : E → ℝ) {e₀ : E} (h₀ : piece (src e₀) ≠ piece (dst e₀)) {δ : ℝ}
    (hδ : δ ≠ 0) :
    (∀ i e, piece (src e) = i → piece (dst e) = i → F e = mismatched F (piece (src e₀)) e₀ δ i e) ∧
      ∑ v, composedCharge src dst piece (fun _ => F) v = 0 ∧
      ∑ v, composedCharge src dst piece (mismatched F (piece (src e₀)) e₀ δ) v ≠ 0 := by
  refine ⟨?_, ?_, ?_⟩
  · intro i e hs hd
    unfold mismatched
    split_ifs with hc
    · exfalso
      obtain ⟨hi, he⟩ := hc
      subst he
      exact h₀ ((hs.trans hi).trans (hd.trans hi).symm)
    · rfl
  · rw [sum_composedCharge]
    simp [interfaceJump]
  · rw [sum_composedCharge, Finset.sum_eq_single e₀]
    · simp only [interfaceJump, mismatched, and_self, ↓reduceIte, Ne.symm h₀, false_and]
      simpa using hδ
    · intro e _ he
      simp [interfaceJump, mismatched, he]
    · simp

omit [DecidableEq E] in
/-- `non-gluing.whole-cut-constraints`: with the interface data the readings decide it. Two composed objects whose
pieces' copies agree on every interface edge hold the same total charge, whatever they carry inside. -/
theorem decided_with_interface_data {g' : ι → E → ℝ}
    (h : ∀ e, piece (src e) ≠ piece (dst e) →
      g (piece (src e)) e = g' (piece (src e)) e ∧ g (piece (dst e)) e = g' (piece (dst e)) e) :
    ∑ v, composedCharge src dst piece g v = ∑ v, composedCharge src dst piece g' v := by
  rw [sum_composedCharge, sum_composedCharge]
  refine Finset.sum_congr rfl fun e _ => ?_
  by_cases hi : piece (src e) = piece (dst e)
  · rw [interfaceJump_of_interior hi, interfaceJump_of_interior hi]
  · simp only [interfaceJump, (h e hi).1, (h e hi).2]

end Graph

section Linear

variable {X Y : Type*} [AddCommGroup X] [Module ℝ X] [AddCommGroup Y] [Module ℝ Y]

/-- `non-gluing.whole-cut-constraints`: in the general linear form, a linear constraint `C` is decided by linear
readings `r`, every two configurations with the same readings taking the same value, exactly when the readings'
kernel lies in the constraint's. -/
theorem decided_iff_ker_le (r : X →ₗ[ℝ] Y) (C : X →ₗ[ℝ] ℝ) :
    (∀ x y, r x = r y → C x = C y) ↔ LinearMap.ker r ≤ LinearMap.ker C := by
  constructor
  · intro h x hx
    rw [LinearMap.mem_ker] at hx ⊢
    simpa using h x 0 (by simp [hx])
  · intro h x y hxy
    have hk : x - y ∈ LinearMap.ker r := by rw [LinearMap.mem_ker, map_sub, hxy, sub_self]
    have hc := h hk
    rw [LinearMap.mem_ker, map_sub, sub_eq_zero] at hc
    exact hc

/-- `non-gluing.whole-cut-constraints`: one configuration the readings do not see and the constraint does shows the
constraint undecided by the readings. -/
theorem not_decided_of_mode (r : X →ₗ[ℝ] Y) (C : X →ₗ[ℝ] ℝ) {x₀ : X} (hr : r x₀ = 0) (hC : C x₀ ≠ 0) :
    ¬ ∀ x y, r x = r y → C x = C y := by
  rw [decided_iff_ker_le]
  intro h
  exact hC (h (LinearMap.mem_ker.mpr hr))

end Linear

end CutStructure.NonGluing
