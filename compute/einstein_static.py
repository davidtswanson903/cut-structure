r"""Einstein's static universe (Einstein 1917) as the closed-arrangement corollary's instance in cosmology, the
paper's displays (7) and (8).

For pressureless matter the continuity equation keeps M = rho a^3 constant, and the acceleration equation and the
Friedmann constraint (Friedman 1922) become motion in a potential, c = 1:
    a'' = -U'(a),   U = U_m + U_Lambda = -4 pi G M/(3a) - Lambda a^2/6,   a'^2/2 + U = -k/2.
The matter share has degree -1 in the scale factor and the constant's share degree 2. A static universe has
a' = a'' = 0, a stationary point of a closed arrangement with one member, so Euler's identity in a gives the
corollary's degree-weighted sum, -U_m + 2 U_Lambda = a U'(a) = 0: the constant's share is half the matter share,
Lambda = 4 pi G rho > 0, and the constraint at a' = 0 gives k = Lambda a^2 = +1 and a = Lambda^(-1/2).

The check: each share's degree by Euler's identity, a dU_s/da = p_s U_s, and the static point solved symbolically.
The second route: each degree as the share's logarithmic slope, read numerically, and the static point found by
root-finding U'(a) = 0 at G = M = 1 and a chosen Lambda, with k from the constraint.
"""
from __future__ import annotations

import math

import sympy as sp
from scipy.optimize import brentq

from compute.numbers import Number
from compute.routes import Route

LAMBDA = 0.37  # the constant the second route sets, in units with G = M = 1


def shares(a, lam, g=1, m=1):
    """The potential's two shares at the scale factor a, matter's and the constant's, the Friedmann equations read
    as motion in a potential (Friedman 1922)."""
    return {"matter": -4 * sp.pi * g * m / (3 * a) if isinstance(a, sp.Basic) else -4 * math.pi * g * m / (3 * a),
            "constant": -lam * a ** 2 / 6}


def einstein_static_solution() -> dict:
    """The check: each share's degree p by Euler's identity for homogeneous functions, a dU/da = p U (Encyclopedia of
    Mathematics, Homogeneous function), and the static point of U(a) with the constraint's k,
    symbolically: Lambda over 4 pi G rho, the curvature k over Lambda a^2, and a Lambda^(1/2) over k^(1/2), which
    is one, so a = Lambda^(-1/2) at k = +1: Einstein's values (Einstein 1917)."""
    a, lam, g, m = sp.symbols("a Lambda G M", positive=True)
    found = shares(a, lam, g, m)
    degrees = {name: sp.simplify(a * sp.diff(u, a) / u) for name, u in found.items()}
    total = found["matter"] + found["constant"]
    static = sp.solve(sp.Eq(sp.diff(total, a), 0), lam)[0]          # Lambda at a stationary point of radius a
    rho = m / a ** 3                                                  # M = rho a^3, as (7) defines it
    curvature = sp.simplify(-2 * total.subs(lam, static))             # k = -2U at a' = 0
    return {"matter_degree": float(degrees["matter"]), "constant_degree": float(degrees["constant"]),
            "constant_over_four_pi_g_rho": float(sp.simplify(static / (4 * sp.pi * g * rho))),
            "curvature_over_lambda_a_squared": float(sp.simplify(curvature / (static * a ** 2))),
            "radius_times_root_lambda_at_unit_curvature": float(sp.simplify(a * sp.sqrt(static) / sp.sqrt(curvature)))}


def einstein_static_solution_by_root_finding(lam: float = LAMBDA) -> dict:
    """The second route: the degrees as logarithmic slopes, and the static radius as the root of U'(a), numerically."""
    slope = lambda name, a, h=1e-6: (math.log(abs(shares(a * (1 + h), lam)[name]))
                                     - math.log(abs(shares(a * (1 - h), lam)[name]))) / (math.log(1 + h) - math.log(1 - h))
    force = lambda a: (4 * math.pi / (3 * a ** 2)) - lam * a / 3       # U'(a), G = M = 1
    radius = brentq(force, 1e-3, 1e3, xtol=1e-15)
    rho = 1 / radius ** 3
    total = sum(shares(radius, lam).values())
    curvature = -2 * total
    return {"matter_degree": slope("matter", 1.7), "constant_degree": slope("constant", 1.7),
            "constant_over_four_pi_g_rho": lam / (4 * math.pi * rho),
            "curvature_over_lambda_a_squared": curvature / (lam * radius ** 2),
            "radius_times_root_lambda_at_unit_curvature": radius * math.sqrt(lam) / math.sqrt(curvature)}


ROUTES = [Route(einstein_static_solution, einstein_static_solution_by_root_finding, tolerance=1e-8)]


def NUMBERS() -> list[Number]:
    """The two shares' degrees, which §4 prints."""
    found = einstein_static_solution()
    return [Number("static-universe.matter-degree", round(found["matter_degree"]), "exact"),
            Number("static-universe.constant-degree", round(found["constant_degree"]), "exact")]
