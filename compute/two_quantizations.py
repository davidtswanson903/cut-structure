r"""Two quantizations of one classical oscillator, Schrödinger's and the polymer representation's (Ashtekar and
others 2003), differ in a prediction: the polymer levels lie below n + 1/2 at every finite polymer scale.

In units of hbar omega and the oscillator length l = (hbar/m omega)^(1/2), with lam = mu/l,
    H_S = p^2/2 + x^2/2,     H_mu = (1 - cos(lam p))/lam^2 + x^2/2,                                       (11)
and Schrödinger's levels are n + 1/2. The polymer representation has no operator p, only the translations e^(i lam p)
through mu, so a state lives on a lattice x = (x0 + j) mu, and each offset x0 in [0, 1) is a superselection sector
that H_mu preserves; parity takes x0 to 1 - x0, so x0 in [0, 1/2] covers every sector. On the lattice of x0,
    (H_mu psi)_j = psi_j/lam^2 - (psi_(j+1) + psi_(j-1))/(2 lam^2) + ((x0 + j) lam)^2 psi_j/2,
a tridiagonal matrix whose levels the check finds exactly, by bisecting a Sturm count at many digits.

Read in momentum, x = i d/dp, the same Hamiltonian is Mathieu's equation (DLMF §28.2): with z = lam p/2,
psi'' + (a - 2 q cos 2z) psi = 0, q = 4/lam^4 and E = lam^2 a/8 + 1/lam^2, and the sector x0 is the Floquet condition
psi(z + pi) = e^(2 pi i x0) psi(z). The periodic sector's levels are the characteristic values a_n (n even) and b_(n+1)
(n odd), the antiperiodic sector's b_(n+1) (n even) and a_n (n odd): the two edges of level n's band. The second route
takes the edges as Mathieu's characteristic values and the sectors between them by the narrow band's cosine law,
    E_n(x0) = (E_n(0) + E_n(1/2))/2 + (E_n(0) - E_n(1/2))/2 cos(2 pi x0).

The mu^2 term. Expanded, (1 - cos(lam p))/lam^2 = p^2/2 - lam^2 p^4/24 + ..., so to first order
E_n = n + 1/2 - (lam^2/24) <n|p^4|n> = n + 1/2 - (2n^2 + 2n + 1) lam^2/32, with <n|p^4|n> = 3(2n^2 + 2n + 1)/4 from
the ladder operators; the second route fits the exact levels at small lam.
"""
from __future__ import annotations

import fractions
import math
from functools import cache

import mpmath
import numpy as np
import sympy as sp
from scipy.linalg import eigh_tridiagonal
from scipy.special import mathieu_a, mathieu_b

from compute import inputs
from compute.numbers import Number, significant
from compute.routes import Route


def settings() -> dict:
    return inputs("two_quantizations")


def scale() -> float:
    """The polymer scale mu/l at which the paper states the levels."""
    return 1 / settings()["scale_denominator"]


def sectors() -> list[fractions.Fraction]:
    """The sectors read, x0 = k/(2 m) for k = 0 ... m, from the periodic to the antiperiodic."""
    between = settings()["sectors_between"]
    return [fractions.Fraction(k, 2 * between) for k in range(between + 1)]


def schrodinger_levels(count: int) -> list[fractions.Fraction]:
    """Schrödinger's levels, n + 1/2."""
    return [fractions.Fraction(2 * n + 1, 2) for n in range(count)]


# --- the polymer levels on the lattice of a sector -------------------------------------------------------------------
def sector_lattice(lam, offset, reach):
    """The lattice Hamiltonian of the sector x0 = offset: its diagonal 1/lam^2 + x_j^2/2 and the square of its
    off-diagonal 1/(2 lam^2), for x_j = (x0 + j) lam within `reach` oscillator lengths of zero: the polymer
    representation's lattice of one superselection sector (Ashtekar and others 2003)."""
    half = int(math.ceil(reach / float(lam)))
    sites = [(offset + j) * lam for j in range(-half, half + 1)]
    diagonal = [1 / lam ** 2 + x ** 2 / 2 for x in sites]
    return diagonal, (1 / (2 * lam ** 2)) ** 2, len(sites)


def sturm_count(diagonal, off_squared, value) -> int:
    """How many eigenvalues of the symmetric tridiagonal matrix lie below `value`: the negative pivots of its LDL^T
    factorization shifted by `value`, q_i = (c_i - value) - b_i^2/q_(i-1), the Sturm count (Barth and others 1967,
    Eqs. (1) to (5))."""
    count, pivot = 0, diagonal[0] - value
    count += pivot < 0
    for d in diagonal[1:]:
        pivot = d - value - off_squared / (pivot if pivot != 0 else mpmath.mpf(10) ** (-mpmath.mp.dps))
        count += pivot < 0
    return count


def polymer_lattice_level(lam, offset, n, reach, digits):
    """Level n of the sector x0 = offset, by bisection on the Sturm count between 0 (H_mu >= 0) and n + 1 (H_mu <= H_S,
    so level n lies at or below n + 1/2), to `digits` digits (the bisection method, DLMF §3.8(iii))."""
    with mpmath.workdps(digits + 5):
        lam_mp, offset_mp = mpmath.mpf(lam), mpmath.mpf(offset.numerator) / offset.denominator
        diagonal, off_squared, _ = sector_lattice(lam_mp, offset_mp, reach)
        low, high = mpmath.mpf(0), mpmath.mpf(n + 1)
        for _ in range(int(math.ceil((digits + 2) * math.log2(10)))):
            middle = (low + high) / 2
            if sturm_count(diagonal, off_squared, middle) > n:
                high = middle
            else:
                low = middle
        return float((low + high) / 2)


def _levels_result(by_sector: dict, count: int) -> dict:
    """The levels by sector, the paper's ground state and first spacing (in the periodic sector), and each one's
    spread over every sector read."""
    names = list(by_sector)
    grounds = [by_sector[k][0] for k in names]
    spacings = [by_sector[k][1] - by_sector[k][0] for k in names]
    return {"sectors": by_sector,
            "ground_state": grounds[0], "first_spacing": spacings[0],
            "ground_state_spread": max(grounds) - min(grounds), "first_spacing_spread": max(spacings) - min(spacings),
            "level_spreads": [max(by_sector[k][n] for k in names) - min(by_sector[k][n] for k in names) for n in range(count)],
            "below_schrodinger": [float(s - max(by_sector[k][n] for k in names))
                                  for n, s in enumerate(schrodinger_levels(count))]}


def _sector_name(offset: fractions.Fraction) -> str:
    return f"x0 = {offset.numerator}/{offset.denominator}"


def polymer_levels() -> dict:
    """The check: the polymer levels at the paper's scale in every sector read, each found exactly on its lattice."""
    s = settings()
    lam = scale()
    found = {_sector_name(x0): [polymer_lattice_level(lam, x0, n, s["reach"], s["digits"]) for n in range(s["levels"])]
             for x0 in sectors()}
    return _levels_result(found, s["levels"])


# --- the band's edges as Mathieu characteristic values ----------------------------------------------------------------
def mathieu_band_edges(lam, n) -> tuple[float, float]:
    """Level n in the periodic sector (x0 = 0) and the antiperiodic (x0 = 1/2), from Mathieu's characteristic values at
    q = 4/lam^4: a_n or b_(n+1), whichever has the sector's period, E = lam^2 a/8 + 1/lam^2 (Mathieu's equation, its
    eigenvalues and Floquet's theorem, DLMF §28.2)."""
    q = 4 / lam ** 4
    energy = lambda a: lam ** 2 * a / 8 + 1 / lam ** 2
    upper_order = mathieu_b(n + 1, q)
    lower_order = mathieu_a(n, q)
    periodic, antiperiodic = (lower_order, upper_order) if n % 2 == 0 else (upper_order, lower_order)
    return energy(float(periodic)), energy(float(antiperiodic))


def narrow_band_level(edges, offset) -> float:
    """A sector between the band's edges by the narrow band's cosine law."""
    periodic, antiperiodic = edges
    return (periodic + antiperiodic) / 2 + (periodic - antiperiodic) / 2 * math.cos(2 * math.pi * float(offset))


def polymer_levels_by_mathieu() -> dict:
    """The second route: the band's edges as Mathieu characteristic values, the sectors between by the cosine law."""
    s = settings()
    lam = scale()
    edges = [mathieu_band_edges(lam, n) for n in range(s["levels"])]
    found = {_sector_name(x0): [narrow_band_level(edges[n], x0) for n in range(s["levels"])] for x0 in sectors()}
    return _levels_result(found, s["levels"])


# --- the mu^2 term -----------------------------------------------------------------------------------------------------
def momentum_fourth_moment(n: int) -> fractions.Fraction:
    """<n|p^4|n> for the oscillator, p = i(a^dagger - a)/sqrt 2, from the ladder operators on a truncated basis."""
    size = n + 3
    lower = sp.zeros(size, size)
    for k in range(1, size):
        lower[k - 1, k] = sp.sqrt(k)
    momentum = sp.I * (lower.T - lower) / sp.sqrt(2)
    fourth = (momentum ** 4).applyfunc(sp.nsimplify)
    return fractions.Fraction(str(sp.nsimplify(sp.expand(fourth[n, n]))))


def polymer_correction() -> dict:
    """The check: the mu^2 term's coefficient by first-order perturbation theory, -<n|p^4|n>/24 per lam^2, against
    -(2n^2 + 2n + 1)/32."""
    count = settings()["fit_levels"]
    found = [-momentum_fourth_moment(n) / 24 for n in range(count)]
    return {"coefficients": found,
            "closed_form": [fractions.Fraction(-(2 * n * n + 2 * n + 1), 32) for n in range(count)]}


def lattice_levels(lam, count, reach):
    """The lowest levels of the periodic sector's lattice in double precision."""
    diagonal, off_squared, size = sector_lattice(lam, 0.0, reach)
    return eigh_tridiagonal(np.array(diagonal), -math.sqrt(off_squared) * np.ones(size - 1), select="i",
                            select_range=(0, count - 1), eigvals_only=True)


def polymer_correction_by_fit() -> dict:
    """The second route: (E_n - n - 1/2)/lam^2 from the exact levels at small lam, fitted by a cubic in lam^2 and read
    at lam = 0."""
    s = settings()
    count, scales = s["fit_levels"], np.array(s["fit_scales"])
    rows = np.array([lattice_levels(lam, count, s["reach"]) for lam in scales])
    found = []
    for n in range(count):
        ratio = (rows[:, n] - (n + 0.5)) / scales ** 2
        found.append(float(np.polyfit(scales ** 2, ratio, 3)[-1]))
    return {"coefficients": found, "closed_form": [fractions.Fraction(-(2 * n * n + 2 * n + 1), 32) for n in range(count)]}


ROUTES = [Route(polymer_levels, polymer_levels_by_mathieu, tolerance=1e-12),
          Route(polymer_correction, polymer_correction_by_fit, tolerance=1e-8)]


@cache
def _levels() -> dict:
    return polymer_levels()


def sector_spread_bound() -> float:
    """The power of ten at or above the ground state's and the first spacing's spread over every sector."""
    found = _levels()
    return 10.0 ** math.ceil(math.log10(max(found["ground_state_spread"], found["first_spacing_spread"])))


def NUMBERS() -> list[Number]:
    """(11)'s numbers: the scale's denominator, the polymer's ground state and first spacing there, Schrödinger's, and
    the bound on their change across the sectors."""
    found = _levels()
    return [Number("quantization.polymer-scale-denominator", settings()["scale_denominator"], "parameter"),
            Number("quantization.polymer-ground-state", found["ground_state"], "computed", 3),
            Number("quantization.polymer-first-spacing", found["first_spacing"], "computed", 3),
            Number("quantization.schrodinger-ground-state", fractions.Fraction(1, 2), "exact"),
            Number("quantization.schrodinger-spacing", 1, "exact"),
            Number("quantization.polymer-sector-spreadBound", sector_spread_bound(), "bound", 1)]


def TABLES() -> dict[str, str]:
    """The levels at the paper's scale: Schrödinger's, the polymer's in the periodic and antiperiodic sectors, the
    first-order estimate from the mu^2 term, and each level's spread over the sectors."""
    found = _levels()
    lam = scale()
    names = list(found["sectors"])
    lines = [r"\begin{tabular}{rrrrrr}",
             r"$n$ & Schr\"odinger & polymer, $x_0 = 0$ & polymer, $x_0 = 1/2$ & first order in $\mu^2$ & spread over sectors \\ \hline"]
    for n, s in enumerate(schrodinger_levels(settings()["levels"])):
        first_order = float(s) - (2 * n * n + 2 * n + 1) * lam ** 2 / 32
        lines.append(f"{n} & {float(s):.1f} & {found['sectors'][names[0]][n]:.9f} & {found['sectors'][names[-1]][n]:.9f} & "
                     f"{first_order:.6f} & ${significant(found['level_spreads'][n], 2)}$ \\\\")
    lines.append(r"\end{tabular}")
    return {"two-quantizations": "\n".join(lines) + "\n"}
