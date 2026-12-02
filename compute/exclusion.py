r"""The excluded quantization choice, for both systems: quantized at the content's own length, does a source keep its
inverse square at the short-range test's separations?

The filtered system. Quantized at one length lam = hbar/(m c) for every level, the flow beneath carried into a source of
mass M (units G = c = 1, lam a length) closes its Bernoulli equation with a quantum pressure: v^2/2 - M/r + Q = 0,
Q = -(lam^2/2) lap(sqrt n)/sqrt n (Madelung 1927; Bohm 1952), with r^2 n v constant. Its exact solution is the zero-energy wave of
-(lam^2/2) lap psi - (M/r) psi = 0, carried inward: v/sqrt(2M/r) = F(z) = 2/(pi z (J1(z)^2 + Y1(z)^2)),
z = 2 sqrt(2 M r)/lam. The pull it gives, a = d(v^2/2)/dr, departs from Newton's by
delta = 1 - F^2 + z F F', which is (3/16) lam^2/(M r) = 3/(2 z^2) far out (the first-order bend) and tends to one
where z is small: there the carried speed saturates and the inverse square is lost. A source keeps its inverse square
to a tolerance eps at r only for lam < sqrt((16/3) eps M r) at first order. At the content's own length, the proton's,
a gram at a millimetre is bent elevenfold at first order, and at the short-range test's closest separation every
source below the exclusion mass departs past the tolerance a departure of unit strength at the test's range would give
two point masses, (1 + s/range) e^(-s/range).

The field equations. Quantized at the same length, the regress's lapse is read as the doubled state's density, sqrt N
in each end's place. Within one level sqrt N = 1 - U/2 is harmonic, so its quantum potential vanishes at any length and
the inverse square is kept exactly; at the fixed point, read as one state, sqrt N = e^(-U/2) has
Q = -(lam^2/8)|grad U|^2 away from content, whose force departs from Newton's by (lam^2/2) r_g/r^3, r_g = G M/c^2: a
departure proportional to the source's mass, far below any test at laboratory masses.

The short-range test's figures, its range at unit strength and its closest separation, and its bodies' stated geometry
are read from its record (records/inverse-square.short-range.yaml) through compute/conformance. The record does not
state the masses of the bodies whose data give its limit, only their size; the density a body of that size would need
to reach the exclusion mass is computed, and the departure is read for the earlier bodies' stated mass.

The checks take the closed forms; the second routes integrate the zero-energy equation numerically for two real
solutions from far out and read the carried flow off them, and difference sqrt N on a radial grid.
"""
from __future__ import annotations

import math
from functools import cache

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import j0, j1, y0, y1

from compute import conformance, inputs
from compute.numbers import Number
from compute.routes import Route

FEMTO = 1e-15


def constants():
    """G, hbar and c, and the content's mass, from compute/inputs/."""
    found, setting = inputs("constants"), inputs("exclusion")
    return (found["gravitational_constant"]["value"], found["planck_constant"]["value"] / (2 * math.pi),
            found["speed_of_light"]["value"], setting["proton_mass"]["value"])


def content_length():
    """The content's own length, hbar/(m c), at the proton's mass, in metres."""
    g, hbar, c, mass = constants()
    return hbar / (mass * c)


def largest_length_kept(mass, distance, tolerance):
    """The largest length at which a source keeps its inverse square to the tolerance at first order,
    sqrt((16/3) eps G M r/c^2), in metres."""
    g, _, c, _ = constants()
    return math.sqrt(16 / 3 * tolerance * g * mass * distance / c ** 2)


def first_order_bend(length, mass, distance):
    """The first-order bend of the pull, (3/16) lam^2 c^2/(G M r)."""
    g, _, c, _ = constants()
    return 3 / 16 * length ** 2 * c ** 2 / (g * mass * distance)


def wave_argument(length, mass, distance):
    """z = 2 sqrt(2 r_g r)/lam, r_g = G M/c^2."""
    g, _, c, _ = constants()
    return 2 * math.sqrt(2 * g * mass / c ** 2 * distance) / length


def carried_speed_ratio(z):
    """F(z) = v/sqrt(2M/r) = 2/(pi z (J1^2 + Y1^2)), and its derivative from J1' = J0 - J1/z, Y1' = Y0 - Y1/z, the
    Bessel functions' derivatives (DLMF §10.6(ii))."""
    a, b = j1(z), y1(z)
    da, db = j0(z) - a / z, y0(z) - b / z
    s = a * a + b * b
    f = 2 / (math.pi * z * s)
    return f, -f / z - f * (2 * a * da + 2 * b * db) / s


def pull_departure(z):
    """The pull's departure from Newton's, delta = 1 - F^2 + z F F'."""
    f, df = carried_speed_ratio(z)
    return 1 - f * f + z * f * df


RECORD = "inverse-square.short-range"


def short_range_record() -> dict:
    """The short-range test's record: its range at unit strength (the limit's lower edge) and its geometry."""
    found = conformance.record(RECORD)
    if found is None:
        raise FileNotFoundError(f"records/{RECORD}.yaml is missing; the exclusion reads its geometry")
    return {"range_at_unit_strength_m": float(conformance.cited_form(found)["lower"]), **found["geometry"]}


def closest_separation():
    """The test's closest separation, from its record."""
    return float(short_range_record()["closest_separation_m"])


def unit_strength_tolerance():
    """The fractional departure a Yukawa term of unit strength at the test's range gives two point masses at its
    closest separation, (1 + s/range) e^(-s/range), the short-range test's Yukawa term at gravitational strength
    (Lee and others 2020)."""
    record = short_range_record()
    ratio = record["closest_separation_m"] / record["range_at_unit_strength_m"]
    return (1 + ratio) * math.exp(-ratio)


def _exclusion_mass(departure_of_z):
    """The source mass at which the departure at the closest separation equals the tolerance, from the z there."""
    g, _, c, _ = constants()
    s = closest_separation()
    tol = unit_strength_tolerance()
    z = brentq(lambda x: departure_of_z(x) - tol, 0.05, 50.0, xtol=1e-14)
    lam = content_length()
    return (z * lam / 2) ** 2 / (2 * s) * c ** 2 / g


def inverse_square_bend() -> dict:
    """The check, in closed form: the content's length in femtometres; the largest length each set source keeps its
    inverse square at; the first-order bend at the content's length for sources from grams to micrograms at a
    millimetre; the tolerance at the test's closest separation; the exact departure there for the same sources; whether
    each is excluded; and the exclusion mass."""
    setting = inputs("exclusion")
    lam = content_length()
    s = closest_separation()
    cases = setting["sources"]
    small = setting["light_sources"]
    departures = [pull_departure(wave_argument(lam, m, s)) for m in small["mass_kg"]]
    tol = unit_strength_tolerance()
    return {"content_length_fm": lam / FEMTO,
            "largest_length_kept_fm": [largest_length_kept(m, r, t) / FEMTO for m, r, t in
                                       zip(cases["mass_kg"], cases["distance_m"], cases["tolerance"])],
            "first_order_bend": [first_order_bend(lam, m, small["distance_m"]) for m in small["mass_kg"]],
            "tolerance_at_closest": tol, "departure_at_closest": departures,
            "excluded": bool(all(d > tol for d in departures)), "exclusion_mass_kg": _exclusion_mass(pull_departure)}


@cache
def _zero_energy_solutions(z_far=3000.0, z_near=0.03):
    """Two real solutions of the zero-energy equation, integrated once inward from far out (lam = M = 1, so
    z = 2 sqrt(2r)): phi = r psi obeys phi'' = -(2/r) phi, started in its slowly varying form phi ~ r^(1/4) cos z and
    r^(1/4) sin z; the dense solution, and the radius it starts at."""
    r_far = z_far ** 2 / 8
    k = math.sqrt(2 / r_far)
    amp, damp = r_far ** 0.25, 0.25 * r_far ** -0.75

    def rhs(r, y):
        return [y[1], -2 / r * y[0], y[3], -2 / r * y[2]]
    start = [amp * math.cos(z_far), damp * math.cos(z_far) - amp * k * math.sin(z_far),
             amp * math.sin(z_far), damp * math.sin(z_far) + amp * k * math.cos(z_far)]
    solved = solve_ivp(rhs, [r_far, z_near ** 2 / 8], start, method="DOP853", rtol=1e-13, atol=1e-16, dense_output=True)
    return solved.sol, r_far


def zero_energy_ratio(z_values):
    """The second route's F(z): the carried flow is phi1 + i phi2, whose density is (phi1^2 + phi2^2)/r^2 and whose
    flux r^2 n v is the Wronskian, so F = W sqrt(r/2)/(phi1^2 + phi2^2), scaled to its value far out, one."""
    solution, r_far = _zero_energy_solutions()

    def ratio(r):
        p1, d1, p2, d2 = solution(r)
        return abs(p1 * d2 - p2 * d1) * math.sqrt(r / 2) / (p1 * p1 + p2 * p2)
    far = ratio(r_far * 0.98)
    return [ratio(x ** 2 / 8) / far for x in z_values]


def pull_departure_by_integration(z, step=1e-4):
    """delta = 1 - F^2 + z F F', F from the integrated solutions and F' by a central difference in z."""
    f, up, down = zero_energy_ratio([z, z * (1 + step), z * (1 - step)])
    return 1 - f * f + z * f * (up - down) / (2 * z * step)


def inverse_square_bend_by_integration() -> dict:
    """The second route: the content's length; each largest length by root-finding on the first-order bend; the first
    order as 3/(2 z^2) from the wave's argument; the departures from the integrated zero-energy solutions; the exclusion
    mass by root-finding on them."""
    setting = inputs("exclusion")
    lam = content_length()
    s = closest_separation()
    cases = setting["sources"]
    small = setting["light_sources"]
    kept = [brentq(lambda x: first_order_bend(x, m, r) - t, 1e-25, 1e-10, xtol=1e-35) / FEMTO
            for m, r, t in zip(cases["mass_kg"], cases["distance_m"], cases["tolerance"])]
    first = [3 / (2 * wave_argument(lam, m, small["distance_m"]) ** 2) for m in small["mass_kg"]]
    departures = [pull_departure_by_integration(wave_argument(lam, m, s)) for m in small["mass_kg"]]
    tol = unit_strength_tolerance()
    return {"content_length_fm": lam / FEMTO, "largest_length_kept_fm": kept, "first_order_bend": first,
            "tolerance_at_closest": tol, "departure_at_closest": departures,
            "excluded": bool(all(d > tol for d in departures)), "exclusion_mass_kg": _exclusion_mass(pull_departure_by_integration)}


# --- the regress quantized at the same length -------------------------------------------------------------------------
LEVEL_COUNTS = (1, 2, 16)


def regress_quantum_potential() -> dict:
    """The quantum potential of the regress's lapse read as the doubled state's density, sqrt N in each end's place,
    Q = -(lam^2/2) lap(sqrt N)/sqrt N (Bohm 1952), for a point source U = r_g/r away from it, symbolically: zero
    within one level, -(lam^2/2)(1 - 1/n)|grad U|^2/(4 (1 - U/2n)^2) across n levels sharing the depth, and -(lam^2/8)|grad U|^2 at the
    fixed point, each against its closed form as terms left; and the fixed point's force over Newton's, as a multiple of
    lam^2 r_g/r^3 (c = 1)."""
    r, rg, lam, n = sp.symbols("r r_g lambda n", positive=True)
    depth = rg / r
    radial = lambda f: sp.diff(f, r, 2) + 2 / r * sp.diff(f, r)
    potential = lambda root: sp.simplify(-lam ** 2 / 2 * radial(root) / root)
    grad = sp.diff(depth, r) ** 2
    level = potential(1 - depth / 2)
    levels = potential((1 - depth / (2 * n)) ** n)
    fixed = potential(sp.exp(-depth / 2))
    left = [sp.simplify(level), sp.simplify(levels - (-lam ** 2 / 2 * (1 - 1 / n) * grad / (4 * (1 - depth / (2 * n)) ** 2))),
            sp.simplify(fixed + lam ** 2 / 8 * grad)]
    force_ratio = sp.simplify(sp.diff(fixed, r) / sp.diff(-depth, r) / (lam ** 2 * rg / r ** 3))
    return {"terms_left": float(sum(e != 0 for e in left)), "fixed_point_force_coefficient": float(force_ratio)}


def regress_departure(mass, distance):
    """The fixed point's fractional departure from Newton's pull at the content's length, (lam^2/2) r_g/r^3."""
    g, _, c, _ = constants()
    return content_length() ** 2 / 2 * (g * mass / c ** 2) / distance ** 3


def regress_bend() -> dict:
    """The check, in closed form: the regress's quantum potential within a level, across levels and at the fixed
    point; the fixed point's departure at the test's closest separation for a kilogram and the small sources, as
    log10, against the tolerance; whether any is excluded."""
    setting = inputs("exclusion")
    s = closest_separation()
    masses = [1.0] + list(setting["light_sources"]["mass_kg"])
    found = regress_quantum_potential()
    departures = [regress_departure(m, s) for m in masses]
    return {**found, "log10_departure_at_closest": [math.log10(d) for d in departures],
            "excluded": bool(any(d > unit_strength_tolerance() for d in departures))}


def regress_bend_by_differences(points=6001) -> dict:
    """The second route: sqrt N on a radial grid in units of r_g, its radial Laplacian by central differences, within
    one level and at the fixed point (lam = r_g = 1), the force of the fixed point's Q over Newton's by differencing Q,
    and the departures at the test's separation from the coefficient so found."""
    r = np.linspace(3.0, 6.0, points)
    h = r[1] - r[0]

    def potential(root):
        values = root(r)
        lap = (values[2:] - 2 * values[1:-1] + values[:-2]) / h ** 2 + 2 / r[1:-1] * (values[2:] - values[:-2]) / (2 * h)
        return -0.5 * lap / values[1:-1]
    level = potential(lambda x: 1 - 1 / (2 * x))
    fixed = potential(lambda x: np.exp(-1 / (2 * x)))
    exact_grad = (1 / r[1:-1] ** 2) ** 2
    q_force = np.gradient(fixed, h)[1:-1]
    newton = (1 / r[2:-2] ** 2)  # -d(-U)/dr with U = 1/r, its magnitude
    coefficient = float(np.median(q_force / newton / (1 / r[2:-2] ** 3)))
    setting = inputs("exclusion")
    s = closest_separation()
    g, _, c, _ = constants()
    masses = [1.0] + list(setting["light_sources"]["mass_kg"])
    departures = [abs(coefficient) * content_length() ** 2 * (g * m / c ** 2) / s ** 3 for m in masses]
    left = float(np.abs(level).max() > 1e-6) + float(np.abs(fixed + exact_grad / 8).max() / (exact_grad.max() / 8) > 1e-5)
    terms_left = left + float(abs(regress_quantum_potential_levels_check()) > 1e-4)
    return {"terms_left": terms_left, "fixed_point_force_coefficient": round(coefficient, 6),
            "log10_departure_at_closest": [math.log10(d) for d in departures],
            "excluded": bool(any(d > unit_strength_tolerance() for d in departures))}


def regress_quantum_potential_levels_check(levels=16, at=4.0, step=1e-2) -> float:
    """Across n levels, the quantum potential by differences at one radius against its closed form (lam = r_g = 1)."""
    root = lambda x: (1 - 1 / (2 * levels * x)) ** levels
    v = [root(at - step), root(at), root(at + step)]
    lap = (v[2] - 2 * v[1] + v[0]) / step ** 2 + 2 / at * (v[2] - v[0]) / (2 * step)
    found = -0.5 * lap / v[1]
    u = 1 / at
    closed = -0.5 * (1 - 1 / levels) * (1 / at ** 2) ** 2 / (4 * (1 - u / (2 * levels)) ** 2)
    return (found - closed) / closed


ROUTES = [Route(inverse_square_bend, inverse_square_bend_by_integration, tolerance=1e-6),
          Route(regress_bend, regress_bend_by_differences, tolerance=1e-4)]


def density_to_reach(mass_kg) -> float:
    """The density, in kg/m^3, a solid disc of the record's test-body diameter and attractor thickness would need to
    weigh the given mass; its hole pattern would only raise it."""
    record = short_range_record()
    return mass_kg / (math.pi * (record["test_body_diameter_m"] / 2) ** 2 * record["attractor_thickness_m"])


def NUMBERS() -> list[Number]:
    """The content's length, the tolerance at the test's closest separation, the exclusion mass, the density a test
    body of the record's size would need to reach it, the bend at the earlier bodies' stated mass, and the regress's
    largest departure at that separation, as a power of ten."""
    flow, regress = inverse_square_bend(), regress_bend()
    earlier = short_range_record()["earlier_test_body_mass_kg"]
    return [Number("exclusion.content-length-fm", flow["content_length_fm"], "computed", 3),
            Number("exclusion.tolerance-at-closest", flow["tolerance_at_closest"], "computed", 2),
            Number("exclusion.exclusion-mass-kg", flow["exclusion_mass_kg"], "computed", 2),
            Number("exclusion.density-to-reach-kg-m3", density_to_reach(flow["exclusion_mass_kg"]), "computed", 2),
            Number("exclusion.departure-at-stated-mass",
                   pull_departure(wave_argument(content_length(), earlier, closest_separation())), "computed", 4),
            Number("exclusion.regress-departure-log10", max(regress["log10_departure_at_closest"]), "computed", 2),
            # the record's range at unit strength, in micrometres, which Table B1's record cell prints
            Number("exclusion.cited-range-micrometres", short_range_record()["range_at_unit_strength_m"] * 1e6,
                   "measured", 3)]


def CONFORMS() -> dict:
    """The short-range record's readings: the departure of the pull at the test's closest separation against the
    tolerance a unit-strength departure at its range gives there; for the filtered system quantized at the content's
    length, at the earlier bodies' stated mass; for the field equations at their fixed point read as one state, a
    kilogram's (their largest); for general relativity, none."""
    tol, s = unit_strength_tolerance(), closest_separation()
    earlier = short_range_record()["earlier_test_body_mass_kg"]
    return {RECORD: {"filtered": {"departure": pull_departure(wave_argument(content_length(), earlier, s)), "tolerance": tol},
                     "field": {"departure": regress_departure(1.0, s), "tolerance": tol},
                     "general-relativity": {"departure": 0.0, "tolerance": tol}}}
