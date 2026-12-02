r"""The mixed-degree counterexample: a positive total with two stationary points away from zero.

The function f(x) = x^4 - a x^3 + x^2 is a sum of three shares of degrees 4, 3 and 2. With a^2 < 4 the quadratic
x^2 - a x + 1 has no real root, so f = x^2 (x^2 - a x + 1) is positive at every x != 0. Its derivative is
f'(x) = x (4 x^2 - 3 a x + 2), so for 9 a^2 > 32 it is stationary at the two roots of 4 x^2 - 3 a x + 2, where the
degree-weighted sum of the shares, x f'(x) = 4 x^4 - 3 a x^3 + 2 x^2, vanishes as the closed-arrangement corollary
requires, and the cubic share -a x^3 is negative. A positive total is therefore no bar to a stationary point when the
degrees are mixed: the exclusion holds only as stated.

The check takes the stationary points from the quadratic's closed form; the second route finds them by bracketing the
sign changes of f' on a grid and bisecting, with no use of the closed form.
"""
from __future__ import annotations

import math

from compute import inputs
from compute.numbers import Number
from compute.routes import Route

DEGREES = (4, 3, 2)


def coefficient() -> float:
    """The cubic share's coefficient a, from compute/inputs/mixed_degree.toml."""
    return float(inputs("mixed_degree")["coefficient"])


def shares(x: float, a: float) -> dict[int, float]:
    """The three shares by degree: x^4, -a x^3 and x^2."""
    return {4: x ** 4, 3: -a * x ** 3, 2: x ** 2}


def total_value(x: float, a: float) -> float:
    """f(x) = x^4 - a x^3 + x^2, the sum of the shares."""
    return sum(shares(x, a).values())


def derivative_value(x: float, a: float) -> float:
    """f'(x) = 4 x^3 - 3 a x^2 + 2 x."""
    return 4 * x ** 3 - 3 * a * x ** 2 + 2 * x


def degree_weighted_sum(x: float, a: float) -> float:
    """The degree-weighted sum of the shares, sum_p p f_p(x), which is x f'(x) by Euler's identity for homogeneous
    functions (Encyclopedia of Mathematics, Homogeneous function)."""
    return sum(p * value for p, value in shares(x, a).items())


def positive_away_from_zero(a: float) -> bool:
    """Whether f > 0 at every x != 0: f = x^2 (x^2 - a x + 1), positive exactly when a^2 < 4."""
    return a * a < 4


def stationary_points_closed_form(a: float) -> tuple[float, float]:
    """The roots of 4 x^2 - 3 a x + 2, (3a -/+ sqrt(9 a^2 - 32))/8, the stationary points away from zero."""
    root = math.sqrt(9 * a * a - 32)
    return (3 * a - root) / 8, (3 * a + root) / 8


def stationary_points_by_bracketing(a: float, reach: float = 4.0, cells: int = 4000) -> tuple[float, ...]:
    """The zeros of f' on (0, reach], found by its sign changes over a grid of cells and bisected to roundoff (the
    bisection method, DLMF §3.8(iii))."""
    found = []
    edges = [reach * (i + 1) / cells for i in range(cells)]
    for left, right in zip(edges, edges[1:]):
        if derivative_value(left, a) == 0:
            found.append(left)
            continue
        if derivative_value(left, a) * derivative_value(right, a) < 0:
            lo, hi = left, right
            for _ in range(200):
                mid = (lo + hi) / 2
                if derivative_value(lo, a) * derivative_value(mid, a) <= 0:
                    hi = mid
                else:
                    lo = mid
                if hi - lo <= 4 * math.ulp(hi):
                    break
            found.append((lo + hi) / 2)
    return tuple(found)


def _at(points: tuple[float, ...], a: float) -> dict:
    """The counterexample's values at its stationary points: each point, the total there, the cubic share there and
    the degree-weighted sum there."""
    out = {"points": list(points)}
    out["totals"] = [total_value(x, a) for x in points]
    out["cubic_shares"] = [shares(x, a)[3] for x in points]
    out["weighted_sums"] = [degree_weighted_sum(x, a) for x in points]
    return out


def counterexample_stationary_points() -> dict:
    """The check: the stationary points away from zero by the closed form, with the total, the cubic share and the
    degree-weighted sum at each; the total positive away from zero."""
    a = coefficient()
    assert positive_away_from_zero(a)
    return _at(stationary_points_closed_form(a), a)


def counterexample_stationary_points_by_bracketing() -> dict:
    """The second route: the same values at the stationary points found by bracketing f' and bisecting."""
    a = coefficient()
    return _at(stationary_points_by_bracketing(a), a)


ROUTES = [Route(counterexample_stationary_points, counterexample_stationary_points_by_bracketing, tolerance=1e-12)]


def NUMBERS() -> list[Number]:
    """The coefficient and the two stationary points, as §4 prints them."""
    first, second = counterexample_stationary_points()["points"]
    return [Number("counterexample.coefficient", coefficient(), "parameter", 3),
            Number("counterexample.first-stationary-point", first, "computed", 2),
            Number("counterexample.second-stationary-point", second, "computed", 2)]
