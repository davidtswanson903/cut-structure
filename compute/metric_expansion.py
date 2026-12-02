r"""The weak field and the second order of both systems' static metric, against general relativity's.

A static metric in isotropic coordinates, ds^2 = -A(U) dt^2 + B(U) dx^2 with U = M/rho (G = c = 1), is read against
the post-Newtonian forms (Will 2014; Epstein and Shapiro 1980)
    A = 1 - 2U + 2 beta U^2 + a3 U^3 + ...,    B = 1 + 2 gamma U + b2 U^2 + ...,    b2 = (3/2) delta,
and light passing the mass at impact parameter b is deflected by 4 M/b + k (M/b)^2 + ..., with
k = pi (2 + 2 gamma - beta + b2/2), the post-post-Newtonian deflection (Epstein and Shapiro 1980).

  - The filtered system's metric is the exponential one (Yilmaz 1958) at any count of levels, A = e^(-2U), B = e^(2U): gamma = beta = 1.
    Its flat-slice alternative keeps the clock e^(-2M/r) with flat transverse rulers,
    -e^(-2M/r) dt^2 + e^(2M/r) dr^2 + r^2 dOmega^2; carried to the isotropic radius, B = r^2/rho^2 with
    d ln rho/dr = e^(M/r)/r, it reads beta = 2, which Mercury's perihelion excludes (Park and others 2017).
  - The field equations' lapse across n levels is N_n = (1 - U/2n)^(2n), with A = N^2 and B = N^(-2): one level
    reads beta = 3/4, and the regress's fixed point, N = e^(-U), is the exponential metric, gamma = beta = 1.
  - Both systems' alpha1 to alpha3 come from a moving point mass (compute/moving_mass.py).
  - General relativity's is Schwarzschild's in isotropic coordinates, A = ((1 - U/2)/(1 + U/2))^2, B = (1 + U/2)^4.

The checks expand the metrics symbolically; the second routes fit the same coefficients numerically from the metric
functions sampled at small U, carry the flat slices to the isotropic radius by quadrature, and integrate light's
orbits for the deflection.

The records these readings meet: gamma - 1 (the Shapiro delay to Cassini), alpha1 to alpha3 (the preferred-frame
bounds), and a gyroscope's precessions over general relativity's for the same orbit, the geodetic (1 + 2 gamma)/3 and
the frame dragging (1 + gamma + alpha1/4)/2, the parametrized post-Newtonian precessions (Will 2014, Eq. (69)); for
the filtered system, the field equations (at the fixed point; one level's gamma is the same) and general relativity,
whose moving point mass at first order is its rest field boosted. Beta's record is read by compute/levels.py.
"""
from __future__ import annotations

import fractions
import math
from functools import cache

import numpy as np
import sympy as sp
from scipy.integrate import quad

from compute import moving_mass
from compute.numbers import Number
from compute.routes import Route


# --- the metrics, each A(U) and B(U) ----------------------------------------------------------------------------------
def exponential_metric(u):
    """The exponential metric: A = e^(-2U), B = e^(2U) (Yilmaz 1958); sympy or numpy by its argument."""
    exp = sp.exp if isinstance(u, sp.Basic) else np.exp
    return exp(-2 * u), exp(2 * u)


def schwarzschild_isotropic(u):
    """Schwarzschild's metric in isotropic coordinates: A = ((1 - U/2)/(1 + U/2))^2, B = (1 + U/2)^4."""
    return ((1 - u / 2) / (1 + u / 2)) ** 2, (1 + u / 2) ** 4


def lapse_at_levels(u, levels):
    """The field equations' lapse across n nested levels sharing the depth, N_n = (1 - U/2n)^(2n)."""
    return (1 - u / (2 * levels)) ** (2 * levels)


def held_metric(u, levels=1):
    """The field equations' static metric at n levels: A = N_n^2 and B = N_n^(-2), clocks at the lapse and rulers
    contracted by it."""
    lapse = lapse_at_levels(u, levels)
    return lapse ** 2, lapse ** -2


# --- the coefficients --------------------------------------------------------------------------------------------------
def series_coefficients(metric) -> dict:
    """A metric's post-Newtonian coefficients by its series at U = 0: the first order of A, beta, gamma, b2 and a3,
    exact, read against the parametrized post-Newtonian forms (Will 2014)."""
    u = sp.Symbol("U")
    a, b = metric(u)
    sa = sp.series(a, u, 0, 4).removeO()
    sb = sp.series(b, u, 0, 3).removeO()
    return {"first_order": sa.coeff(u, 1), "beta": sa.coeff(u, 2) / 2, "gamma": sb.coeff(u, 1) / 2,
            "spatial_quadratic": sb.coeff(u, 2), "cubic": sa.coeff(u, 3)}


def coefficients_by_fit(metric, step=2e-3, points=9) -> dict:
    """The same coefficients fitted numerically: A and B sampled at U = step * j, |j| <= points // 2, and fitted by
    polynomials of degree points - 1."""
    u = step * (np.arange(points) - points // 2)
    a, b = metric(u)
    ca = np.polynomial.polynomial.polyfit(u, a, points - 1)
    cb = np.polynomial.polynomial.polyfit(u, b, points - 1)
    return {"first_order": ca[1], "beta": ca[2] / 2, "gamma": cb[1] / 2, "spatial_quadratic": cb[2], "cubic": ca[3]}


def deflection_second_order_coefficient(beta, gamma, spatial_quadratic):
    """The deflection's second-order coefficient, k = pi (2 + 2 gamma - beta + b2/2), b2 = (3/2) delta, light's
    post-post-Newtonian deflection in a generalized metric (Epstein and Shapiro 1980)."""
    pi = sp.pi if isinstance(beta, sp.Basic) else math.pi
    return pi * (2 + 2 * gamma - beta + spatial_quadratic / 2)


def light_deflection(metric, impact, mass=1.0):
    """Light's deflection by the static metric at impact parameter b, integrated along its orbit. With
    F = B rho^2/A, the closest approach rho0 solves F(rho0) = b^2, and the angle swept is
    2 int du/(u sqrt(F(rho0/u)/F(rho0) - 1)) over u in (0, 1], taken with u = 1 - s^2. The ratio is formed from
    logarithms, ln F(rho0/u) - ln F(rho0) = [L(rho0/u) - L(rho0)] - 2 ln u with L = ln(B/A), so that it keeps its
    precision as u tends to one; the deflection is the angle less pi."""
    def log_ratio(rho):
        a, b = metric(mass / rho)
        return math.log(b) - math.log(a)
    lo, hi = impact * 0.5, impact * 1.5
    target = 2 * math.log(impact)
    for _ in range(200):  # bisect ln F(rho0) = 2 ln b, F increasing far from the mass
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if log_ratio(mid) + 2 * math.log(mid) < target else (lo, mid)
    rho0 = (lo + hi) / 2
    l0 = log_ratio(rho0)

    def orbit_integrand(s):
        s = max(s, 1e-9)
        u = 1 - s * s
        excess = (log_ratio(rho0 / u) - l0) - 2 * math.log1p(-s * s)
        return 4 * s / (u * math.sqrt(math.expm1(excess)))
    swept, _ = quad(orbit_integrand, 0.0, 1.0, epsabs=0.0, epsrel=1e-13, limit=400)
    return swept - math.pi


def deflection_coefficient_by_orbits(metric, depths=tuple(np.linspace(0.001, 0.008, 8))):
    """The deflection's second-order coefficient from orbits at M/b = each depth: the excess over the first order,
    4 M/b (the Newtonian limit with gamma = 1), divided by (M/b)^2 and fitted in powers of M/b, whose constant term is
    k; with the excess over the fitted terms, the largest, which shows the fit held."""
    eps = np.array(depths)
    found = np.array([light_deflection(metric, 1 / e) for e in eps])
    excess = (found / eps - 4) / eps
    fit = np.polynomial.polynomial.polyfit(eps, excess, 4)
    return fit[0], float(np.abs(np.polynomial.polynomial.polyval(eps, fit) - excess).max())


# --- the flat-slice alternative -----------------------------------------------------------------------------------------
def flat_slice_clock(r, mass=1.0):
    """The flat-slice alternative's clock, A = e^(-2M/r), at the areal radius r."""
    return np.exp(-2 * mass / r)


@cache
def flat_slice_beta():
    """The flat-slice alternative's beta, symbolic: rho(r) = r exp(-int_r^oo (e^(M/s) - 1)/s ds) to second order in
    M, inverted to r(rho), and A = e^(-2M/r(rho)) expanded in M/rho."""
    m, r, rho, s = sp.symbols("M r rho s", positive=True)
    c2 = sp.Symbol("c2", real=True)
    tail = sp.integrate(sp.series(sp.exp(m / s) - 1, m, 0, 3).removeO() / s, (s, r, sp.oo))
    isotropic = sp.series(r * sp.exp(-tail), m, 0, 3).removeO()
    guess = rho + m + c2 * m ** 2 / rho
    solved = sp.solve(sp.expand(sp.series(isotropic.subs(r, guess), m, 0, 3).removeO() - rho).coeff(m, 2), c2)[0]
    clock = sp.series(sp.exp(-2 * m / guess.subs(c2, solved)), m, 0, 3).removeO()
    return sp.simplify(clock.coeff(m, 2) * rho ** 2 / 2)


def flat_slice_beta_by_quadrature(radii=tuple(np.linspace(50.0, 500.0, 10))):
    """The same beta numerically: rho at each areal radius by quadrature, A at it, and 2 beta fitted as the coefficient
    of (M/rho)^2 in A - 1 + 2M/rho."""
    xs, ys = [], []
    for r in radii:
        tail, _ = quad(lambda x: np.expm1(x) / x if x else 1.0, 0.0, 1 / r, epsabs=0.0, epsrel=1e-13)  # x = M/s
        rho = r * np.exp(-tail)
        xs.append(1 / rho)
        ys.append((flat_slice_clock(r) - 1 + 2 / rho) * rho ** 2)
    fit = np.polynomial.polynomial.polyfit(np.array(xs), np.array(ys), 4)
    return fit[0] / 2


# --- the routes ---------------------------------------------------------------------------------------------------------
def filtered_weak_field() -> dict:
    """The check for the filtered system: gamma and beta of the exponential metric, its flat-slice alternative's beta,
    and alpha1 to alpha3 of its moving point mass, in closed form."""
    found = series_coefficients(exponential_metric)
    alphas = moving_mass.closed_form("filtered")["alphas"]
    return {"gamma": float(found["gamma"]), "beta": float(found["beta"]), "flat_slice_beta": float(flat_slice_beta()),
            "alpha1": alphas[0], "alpha2": alphas[1], "alpha3": alphas[2]}


def filtered_weak_field_by_fit() -> dict:
    """The second route for the filtered system: the coefficients fitted from the metric sampled, the flat slices
    carried by quadrature, and the alphas fitted against the parametrized metric."""
    found = coefficients_by_fit(exponential_metric)
    alphas = moving_mass.fitted_alphas(moving_mass.filtered_metric)
    return {"gamma": found["gamma"], "beta": found["beta"], "flat_slice_beta": flat_slice_beta_by_quadrature(),
            "alpha1": alphas[0], "alpha2": alphas[1], "alpha3": alphas[2]}


def field_weak_field() -> dict:
    """The check for the field equations: gamma and beta at the regress's fixed point and at one level, and alpha1 to
    alpha3 of the boosted rest field, in closed form."""
    fixed, one = series_coefficients(exponential_metric), series_coefficients(held_metric)
    alphas = moving_mass.closed_form("field")["alphas"]
    return {"gamma": float(fixed["gamma"]), "beta": float(fixed["beta"]), "one_level_gamma": float(one["gamma"]),
            "one_level_beta": float(one["beta"]), "alpha1": alphas[0], "alpha2": alphas[1], "alpha3": alphas[2]}


def field_weak_field_by_fit() -> dict:
    """The second route for the field equations: the coefficients fitted from the metrics sampled, and the alphas
    fitted against the parametrized metric from the rest field boosted numerically."""
    fixed, one = coefficients_by_fit(exponential_metric), coefficients_by_fit(held_metric)
    alphas = moving_mass.fitted_alphas(moving_mass.field_metric)
    return {"gamma": fixed["gamma"], "beta": fixed["beta"], "one_level_gamma": one["gamma"],
            "one_level_beta": one["beta"], "alpha1": alphas[0], "alpha2": alphas[1], "alpha3": alphas[2]}


@cache
def _second_order() -> dict:
    ours, theirs = series_coefficients(exponential_metric), series_coefficients(schwarzschild_isotropic)
    k_ours = deflection_second_order_coefficient(ours["beta"], ours["gamma"], ours["spatial_quadratic"])
    k_theirs = deflection_second_order_coefficient(theirs["beta"], theirs["gamma"], theirs["spatial_quadratic"])
    return {"cubic": ours["cubic"], "schwarzschild_cubic": theirs["cubic"],
            "spatial_quadratic": ours["spatial_quadratic"], "schwarzschild_spatial_quadratic": theirs["spatial_quadratic"],
            "deflection": k_ours, "schwarzschild_deflection": k_theirs, "deflection_ratio": sp.nsimplify(k_ours / k_theirs)}


def second_order_coefficients() -> dict:
    """The check for the second order, one metric for both systems: A's U^3 coefficient and B's U^2 coefficient
    against Schwarzschild's, and light's second-order deflection against general relativity's, in closed form."""
    return {k: float(v) for k, v in _second_order().items()}


def second_order_by_integration() -> dict:
    """The second route: the coefficients fitted from the metrics sampled, and the deflection's second order from
    light's orbits integrated at several impact parameters."""
    ours, theirs = coefficients_by_fit(exponential_metric), coefficients_by_fit(schwarzschild_isotropic)
    k_ours, _ = deflection_coefficient_by_orbits(exponential_metric)
    k_theirs, _ = deflection_coefficient_by_orbits(schwarzschild_isotropic)
    return {"cubic": ours["cubic"], "schwarzschild_cubic": theirs["cubic"], "spatial_quadratic": ours["spatial_quadratic"],
            "schwarzschild_spatial_quadratic": theirs["spatial_quadratic"], "deflection": k_ours,
            "schwarzschild_deflection": k_theirs, "deflection_ratio": k_ours / k_theirs}


# --- the gyroscopes and the weak-field records ---------------------------------------------------------------------
GYROSCOPE_READINGS = {"filtered": (exponential_metric, "filtered"), "field": (exponential_metric, "field"),
                      "general-relativity": (schwarzschild_isotropic, "field")}


def gyroscope_precession_ratios() -> dict:
    """The check: each reading's gyroscope precessions over general relativity's for the same orbit, the geodetic
    (1 + 2 gamma)/3 and the frame dragging (1 + gamma + alpha1/4)/2 (Will 2014, Eq. (69)), from its metric's gamma by
    the series and its moving mass's alpha1 in closed form."""
    out = {}
    for reading, (metric, system) in GYROSCOPE_READINGS.items():
        gamma = sp.nsimplify(series_coefficients(metric)["gamma"])
        alpha1 = sp.nsimplify(moving_mass.closed_form(system)["alphas"][0])
        out[reading] = {"geodetic": float((1 + 2 * gamma) / 3), "frame_dragging": float((1 + gamma + alpha1 / 4) / 2)}
    return out


def gyroscope_precession_ratios_by_fit() -> dict:
    """The second route: the same ratios from gamma fitted to the metric sampled and alpha1 fitted to each moving
    mass's metric evaluated numerically."""
    out = {}
    for reading, (metric, system) in GYROSCOPE_READINGS.items():
        gamma = coefficients_by_fit(metric)["gamma"]
        alpha1 = moving_mass.fitted_alphas(moving_mass.filtered_metric if system == "filtered" else moving_mass.field_metric)[0]
        out[reading] = {"geodetic": (1 + 2 * gamma) / 3, "frame_dragging": (1 + gamma + alpha1 / 4) / 2}
    return out


ROUTES = [Route(filtered_weak_field, filtered_weak_field_by_fit, tolerance=1e-8),
          Route(field_weak_field, field_weak_field_by_fit, tolerance=1e-8),
          Route(second_order_coefficients, second_order_by_integration, tolerance=1e-6),
          Route(gyroscope_precession_ratios, gyroscope_precession_ratios_by_fit, tolerance=1e-7)]


def CONFORMS() -> dict:
    """The weak-field records' readings: gamma - 1, alpha1 to alpha3, and the gyroscopes' precessions over general
    relativity's, for the filtered system, the field equations and general relativity."""
    gamma = {r: float(series_coefficients(m)["gamma"]) - 1 for r, (m, _) in GYROSCOPE_READINGS.items()}
    alphas = {r: moving_mass.closed_form(system)["alphas"] for r, (_, system) in GYROSCOPE_READINGS.items()}
    gyro = gyroscope_precession_ratios()
    return {"shapiro-delay.gamma": gamma,
            **{f"preferred-frame.alpha{i + 1}": {r: float(a[i]) for r, a in alphas.items()} for i in range(3)},
            "gyroscope.geodetic": {r: g["geodetic"] for r, g in gyro.items()},
            "gyroscope.frame-dragging": {r: g["frame_dragging"] for r, g in gyro.items()}}


def _as_fraction(value) -> fractions.Fraction:
    return fractions.Fraction(int(sp.numer(value)), int(sp.denom(value)))


def NUMBERS() -> list[Number]:
    """Table 3's weak-field and second-order values."""
    filtered = series_coefficients(exponential_metric)
    one = series_coefficients(held_metric)
    second = _second_order()
    return [Number("weak-field.gamma", _as_fraction(filtered["gamma"]), "exact"),
            Number("weak-field.beta", _as_fraction(filtered["beta"]), "exact"),
            Number("weak-field.flat-slice-beta", _as_fraction(flat_slice_beta()), "exact"),
            Number("weak-field.one-level-gamma", _as_fraction(one["gamma"]), "exact"),
            Number("second-order.cubic", _as_fraction(second["cubic"]), "exact"),
            Number("second-order.schwarzschild-cubic", _as_fraction(second["schwarzschild_cubic"]), "exact"),
            Number("second-order.spatial-quadratic", _as_fraction(second["spatial_quadratic"]), "exact"),
            Number("second-order.schwarzschild-spatial-quadratic", _as_fraction(second["schwarzschild_spatial_quadratic"]), "exact"),
            Number("second-order.deflection-ratio", _as_fraction(second["deflection_ratio"]), "exact")]
