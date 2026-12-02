import CutStructure.DegreeIdentity
import CutStructure.ClosedWhole
import CutStructure.Filters
import CutStructure.Chsh
import CutStructure.TransverseTraceless
import CutStructure.ExponentialMetric
import CutStructure.TimeReading
import CutStructure.QuantumPotential
import CutStructure.NonGluing
import CutStructure.TwoEndedWeight

/-!
# CutStructure

The results the paper proves, proved again: one module per result, each named for its mathematics and importing
nothing but Mathlib, and each declaration's docstring naming the claim it proves by the claim's key.

* `DegreeIdentity` — the degree identity, the closed-arrangement corollary, one degree with no absolute scale, and
  the independence of real powers.
* `ClosedWhole` — solvability on the periodic lattice and the torus only at the source's mean, the constant's sign,
  and a uniform change moving the constant with it.
  The same for the field equations' static scalar part, under each way its constant can enter.
* `Filters` — the Germano identity, depths and enstrophy adding over bands, and `ln γ` adding at right angles.
* `Chsh` — the CHSH bound for settings independent of the state, over deterministic assignments and their mixtures.
* `TransverseTraceless` — the projector idempotent, transverse and of trace two, so two polarizations.
* `ExponentialMetric` — the exponential metric's post-Newtonian coefficients beside Schwarzschild's, the regress's
  limit, `β` at `n` levels and the band's lower bound on `n`.
* `TimeReading` — the two real heat equations giving continuity and Hamilton–Jacobi, and the one sign the time
  reading changes.
* `QuantumPotential` — the closure's stress has divergence `n∇Q`.
* `NonGluing` — on a closed graph cut into pieces, the total charge vanishes, a piece's charge is its outward
  interface flux, the composed charges sum to the interface jumps, and the whole-cut constraint is decided by the
  pieces' readings with the interface data and not without.
* `TwoEndedWeight` — the two-ended weight normalized, its marginals a half, its correlation, the singlet's `-cos(a - b)`
  and CHSH value `-2√2`.
-/
