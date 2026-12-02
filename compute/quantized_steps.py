r"""The filtered system's computed quantized steps: the two drifts, with a deterministic map that transports as
two-ended diffusion; Dirac's equation in one dimension from flow at c reversing at a rate; and the zero-point rotation
an unordered quantized depth would read.

The two drifts. A diffusion at D with density n and drift b obeys d_t n + div(b n) - D lap n = 0. Read with its time
reversed, n(x, -s), it is a diffusion with the drift -b + 2 D grad ln n, so Nelson's backward drift along the forward
time is b - 2 D grad ln n, and half the difference of the two drifts is the osmotic velocity D grad ln n (Nelson
1966). At D = lam/2,
for the two ends eta and eta* of the static reading and n = eta eta*: the drift lam grad ln eta carries n exactly where
the ends solve their heat equations, the reversed drift is lam grad ln eta*, the drifts' mean is the osmotic velocity
(lam/2) grad ln n and their half difference grad S with S = (lam/2) ln(eta/eta*).

A deterministic, reversible map. The standard map (Chirikov 1979) on an integer lattice of Q angles per turn,
p -> p + F(theta), theta -> theta + p (mod Q), with the kick F the nearest integer to (K Q/2 pi) sin(2 pi theta/Q), is
exact in integer arithmetic and reversible; read at a scale it leaves unresolved, its momentum spreads as Fickian
diffusion at D, with D below the one-step value <F^2>/2 (25 at K = 10, in units (2 pi/Q)^2) because its kicks are
correlated; and the two drifts read from its paths over a window of m steps give the osmotic velocity D d ln n/dp at the
separated scale, the factor c_m relating them tending to one.

Dirac in one dimension. Flow at c in either direction reversing at the rate a, the movers u and v with
d_t u = -c d_x u - a (u - v) and d_t v = c d_x v + a (u - v), spreads as (c^2/a) t - (c^2/2a^2)(1 - e^(-2 a t)), so
D = c^2/(2a); n = u + v obeys the telegrapher's equation d_t^2 n + 2a d_t n = c^2 d_x^2 n, whose slow branch
-a + a sqrt(1 - c^2 k^2/a^2) tends to diffusion. Continued in the rate, a -> -i a, the movers' equations for
u = e^(i a t) phi_+ and v = e^(i a t) phi_- are Dirac's in one dimension (Gaveau and others 1984),
i d_t phi_+- = -+ i c d_x phi_+- + a phi_-+,
with energies +-sqrt(a^2 + c^2 k^2), whose positive one less its rest is Schrodinger's at hbar/2m = c^2/(2a).

The zero-point rotation. Held as an operator constraint with its source unordered, the depth's source
S = |omega|^2/(8 c^2) reads a zero-point rotation at the cutoff: Lambda = omega^2/(8 c^2), so Lambda l^2 = 1/8 at the
rate c/l and 1/2 at the flow's moment, twice it; read as energy, the ripples' zero-point modes summed to k = 1/l give
Lambda = g l_P^2/(4 pi l^4), g = 2. The cutoff: the system has no bottom, so its classical premises set no length, and
its quantized depth holds G, hbar and c, whose one length is l_P = (hbar G/c^3)^(1/2); the cutoff is l = kappa l_P,
kappa a number only a derivation of G from the flow beneath would fix, which the system holds open. At kappa = 1 the
misses against Lambda, log10(Lambda_zp/Lambda), are read with Lambda from its record
(records/cosmological-constant.value.yaml, the Lambda-CDM fit's Omega_Lambda and H0, context) through
compute/conformance, at its baseline form and at each other; each falls by two orders per decade of kappa for the rates
and four for the modes, and by one per decade of Lambda.
"""
from __future__ import annotations

import fractions
import hashlib
import inspect
import json
import math
import sys
import time
from functools import cache

import numpy as np
import sympy as sp
from scipy.linalg import expm
from scipy.special import erf

from compute import ROOT, conformance, inputs
from compute.methods import gauss_legendre
from compute.numbers import Number
from compute.routes import Route

LEFT = "0 terms left"


def _count_left(expressions) -> str:
    """'0 terms left' when every expression vanishes, else how many do not."""
    count = sum(1 for e in expressions if sp.simplify(sp.expand(e)) != 0)
    return LEFT if count == 0 else f"{count} terms left"


# --- the two drifts ----------------------------------------------------------------------------------------------------
def diffusion_residual(n, b, x, t, d):
    """A diffusion's residual, d_t n + div(b n) - D lap n."""
    return sp.diff(n, t) + sum(sp.diff(bi * n, xi) for bi, xi in zip(b, x)) - d * sum(sp.diff(n, xi, 2) for xi in x)


def time_reversed_drift(b, n, x, d):
    """The drift of the time-reversed diffusion, -b + 2 D grad ln n, Nelson's backward drift reversed (Nelson
    1966)."""
    return [-bi + 2 * d * sp.diff(sp.log(n), xi) for bi, xi in zip(b, x)]


def two_drift_identities() -> dict:
    """The two drifts' identities, symbolic in three dimensions for general functions, each as its terms left."""
    x = sp.symbols("x1:4", real=True)
    t, s = sp.symbols("t s", real=True)
    lam, d = sp.symbols("lambda D", positive=True)
    n = sp.Function("n", positive=True)(*x, t)
    b = [sp.Function(f"b{i}", real=True)(*x, t) for i in (1, 2, 3)]
    flipped = diffusion_residual(n.subs(t, -s), [c.subs(t, -s) for c in time_reversed_drift(b, n, x, d)], x, s, d).subs(s, -t)
    eta, star = (sp.Function(name, positive=True)(*x, t) for name in ("eta", "eta_conjugate"))
    v = sp.Function("V", real=True)(*x)
    lap = lambda f: sum(sp.diff(f, xi, 2) for xi in x)
    backward_heat = -lam * sp.diff(eta, t) - (lam ** 2 / 2 * lap(eta) - v * eta)
    forward_heat = lam * sp.diff(star, t) - (lam ** 2 / 2 * lap(star) - v * star)
    forward = [lam * sp.diff(sp.log(eta), xi) for xi in x]
    density = eta * star
    carried = diffusion_residual(density, forward, x, t, lam / 2) - (eta * forward_heat - star * backward_heat) / lam
    reverse = [a - lam * sp.diff(sp.log(star), xi) for a, xi in zip(time_reversed_drift(forward, density, x, lam / 2), x)]
    osmotic = [(f + lam * sp.diff(sp.log(star), xi)) / 2 - lam / 2 * sp.diff(sp.log(density), xi)
               for f, xi in zip(forward, x)]
    phase = lam / 2 * sp.log(eta / star)
    current = [(f - lam * sp.diff(sp.log(star), xi)) / 2 - sp.diff(phase, xi) for f, xi in zip(forward, x)]
    return {"time_reversal": _count_left([flipped + diffusion_residual(n, b, x, t, d)]), "carried_by_the_drift": _count_left([carried]),
            "drift_reversed": _count_left(reverse), "osmotic_part": _count_left([sp.expand_log(o, force=True) for o in osmotic]),
            "current_velocity": _count_left([sp.expand_log(c, force=True) for c in current])}


def ornstein_uhlenbeck_law(k, d, m0, v0):
    """The Gaussian law of the Ornstein-Uhlenbeck diffusion dX = -k X dt + sqrt(2D) dW from N(m0, v0): its mean
    m0 e^(-k t) and its variance v0 e^(-2kt) + (D/k)(1 - e^(-2kt)), each a function of the time (Uhlenbeck and
    Ornstein 1930)."""
    mean = lambda time: m0 * sp.exp(-k * time)
    var = lambda time: v0 * sp.exp(-2 * k * time) + d / k * (1 - sp.exp(-2 * k * time))
    return mean, var


def two_drift_identities_by_gaussian_law() -> dict:
    """The same identities from an exact Gaussian law: the Ornstein-Uhlenbeck diffusion dX = -k X dt + sqrt(2D) dW from
    N(m0, v0), whose density at t is N(m(t), v(t)). The backward drift is the limit as h -> 0 of
    (x - E[X(t - h) | X(t) = x])/h, from the joint Gaussian law of X(t - h) and X(t); it equals b - 2D d ln n/dx, and
    half the drifts' difference is D d ln n/dx. The ends' pieces are read in one dimension on the Gaussian ends
    eta = exp(-(x - c1)^2/(2 lam s1) + ...), solved directly."""
    x, t, h = sp.symbols("x t h", real=True)
    k, d, m0, v0 = sp.symbols("k D m0 v0", positive=True)
    mean, var = ornstein_uhlenbeck_law(k, d, m0, v0)
    cov = sp.exp(-k * h) * var(t - h)
    conditional = mean(t - h) + cov / var(t) * (x - mean(t))
    backward = -sp.diff(conditional, h).subs(h, 0)  # (x - E[X(t - h) | X(t) = x])/h as h -> 0
    log_density = -(x - mean(t)) ** 2 / (2 * var(t)) - sp.log(var(t)) / 2
    forward = -k * x
    nelson = backward - (forward - 2 * d * sp.diff(log_density, x))
    osmotic = (forward - backward) / 2 - d * sp.diff(log_density, x)
    # the time reversal of the same law: the reversed drift carries n(x, -s) forward in s
    s = sp.Symbol("s", real=True)
    n = sp.exp(log_density)
    reversed_b = -forward + 2 * d * sp.diff(log_density, x)
    flipped = (sp.diff(n.subs(t, -s), s) + sp.diff((reversed_b * n).subs(t, -s), x) - d * sp.diff(n.subs(t, -s), x, 2))
    fp = sp.diff(n, t) + sp.diff(forward * n, x) - d * sp.diff(n, x, 2)
    # the ends: heat solutions in one dimension with V = 0, eta = sqrt(s1) exp(...) solving each end's equation
    lam, a1, a2 = sp.symbols("lambda a1 a2", positive=True)
    eta = sp.exp(-x ** 2 / (2 * lam * (a1 - t))) / sp.sqrt(a1 - t)   # -lam d_t eta = (lam^2/2) eta''
    star = sp.exp(-x ** 2 / (2 * lam * (a2 + t))) / sp.sqrt(a2 + t)  # lam d_t eta* = (lam^2/2) eta*''
    ends = [sp.simplify(-lam * sp.diff(eta, t) - lam ** 2 / 2 * sp.diff(eta, x, 2)),
            sp.simplify(lam * sp.diff(star, t) - lam ** 2 / 2 * sp.diff(star, x, 2))]
    density = eta * star
    drift = lam * sp.diff(sp.log(eta), x)
    carried = sp.diff(density, t) + sp.diff(drift * density, x) - lam / 2 * sp.diff(density, x, 2)
    reverse = -drift + lam * sp.diff(sp.log(density), x) - lam * sp.diff(sp.log(star), x)
    osm = (drift + lam * sp.diff(sp.log(star), x)) / 2 - lam / 2 * sp.diff(sp.log(density), x)
    cur = (drift - lam * sp.diff(sp.log(star), x)) / 2 - sp.diff(lam / 2 * sp.log(eta / star), x)
    return {"time_reversal": _count_left([(flipped.subs(s, -t) + fp) / n]),
            "carried_by_the_drift": _count_left(ends + [carried / density]),
            "drift_reversed": _count_left([nelson, reverse]), "osmotic_part": _count_left([osmotic, osm]),
            "current_velocity": _count_left([sp.expand_log(cur, force=True)])}


# --- the deterministic map -----------------------------------------------------------------------------------------
MAP = dict(count=200_000, size=65536, strength=10.0, width=150.0, centre=100, window=32, fit_from=30, bins=24,
           reach=240.0, seed=31)


def standard_map_kicks(strength, size):
    """The standard map's kick at each of the Q lattice angles, the nearest integer to (K Q/2 pi) sin(2 pi theta/Q):
    the map p -> p + K sin(theta), theta -> theta + p on a lattice of Q angles per turn (Chirikov 1979)."""
    return np.rint(strength * size / (2 * np.pi) * np.sin(2 * np.pi * np.arange(size) / size)).astype(np.int64)


def standard_map_step(p, theta, table, size):
    """One step of the standard map on the lattice, exact in integers: p -> p + F(theta), then theta -> theta + p
    (mod Q), with the kicks F of `standard_map_kicks` (Chirikov 1979). Returns the new momenta and angles and the
    kicks given."""
    kick = table[theta]
    p = p + kick
    theta = (theta + p) % size
    return p, theta, kick


def standard_map_paths(count, size, strength, width, steps, seed):
    """Paths of the standard map on the integer lattice: momenta uniform over [-L, L] with L = width Q/(2 pi), angles
    uniform over the Q sites; each step p -> p + F(theta), theta -> theta + p (mod Q), F(theta) the nearest integer to
    (K Q/2 pi) sin(2 pi theta/Q). Returns the momenta at every step and the kicks, both in lattice units."""
    rng = np.random.default_rng(seed)
    reach = int(round(width * size / (2 * np.pi)))
    p = rng.integers(-reach, reach + 1, count).astype(np.int64)
    theta = rng.integers(0, size, count).astype(np.int64)
    table = standard_map_kicks(strength, size)
    momenta, kicks = [p.copy()], []
    for _ in range(steps):
        p, theta, kick = standard_map_step(p, theta, table, size)
        momenta.append(p.copy())
        kicks.append(kick)
    return np.array(momenta), np.array(kicks)


@cache
def _map_paths():
    m = MAP
    momenta, kicks = standard_map_paths(m["count"], m["size"], m["strength"], m["width"], m["centre"] + m["window"], m["seed"])
    unit = 2 * np.pi / m["size"]
    return momenta * unit, kicks * unit


def _top_hat_log_slope(p, width, spread):
    """d ln n/dp for the top-hat over [-width, width] spread by a Gaussian kernel of variance `spread`."""
    kernel = np.sqrt(2 * spread)
    return ((np.exp(-((width - p) / kernel) ** 2) - np.exp(-((width + p) / kernel) ** 2)) * (-2 / (np.sqrt(np.pi) * kernel))
            / (erf((width - p) / kernel) + erf((width + p) / kernel)))


def transport_of(momenta, kicks) -> dict:
    """The map's transport from its paths (momenta at every step and the kicks, in units 2 pi/Q): D from the mean
    square displacement's late slope, over the one-step <F^2>/2; and the factor c_m by which the two drifts' half
    difference over the window m, binned by the momentum at the centre step, is D d ln n/dp."""
    m = MAP
    times = np.arange(momenta.shape[0])
    spread = np.mean((momenta - momenta[0]) ** 2, axis=1)
    late = times >= m["fit_from"]
    slope = np.polyfit(times[late], spread[late], 1)[0]
    diffusivity = slope / 2
    one_step = float(np.mean(kicks ** 2) / 2)
    now = momenta[m["centre"]]
    edges = np.linspace(-m["reach"], m["reach"], m["bins"] + 1)
    which = np.digitize(now, edges) - 1
    inside = (which >= 0) & (which < m["bins"])
    counts = np.bincount(which[inside], minlength=m["bins"])
    middle = (edges[1:] + edges[:-1]) / 2
    target = diffusivity * _top_hat_log_slope(middle, m["width"], spread[m["centre"]])
    w = m["window"]
    forward = np.bincount(which[inside], (momenta[m["centre"] + w] - now)[inside], m["bins"]) / counts / w
    backward = np.bincount(which[inside], (now - momenta[m["centre"] - w])[inside], m["bins"]) / counts / w
    osmotic = (forward - backward) / 2
    factor = float(np.sum(osmotic * target) / np.sum(target * target))
    return {"diffusivity_over_one_step": diffusivity / one_step, "osmotic_factor": factor, "one_step": one_step}


def map_transport() -> dict:
    """The map's transport from the paper's run of its paths (MAP's count and seed)."""
    momenta, kicks = _map_paths()
    return transport_of(momenta, kicks)


def green_kubo_diffusivity(correlations):
    """A diffusivity from a stationary sequence's correlations at lags 0, 1, 2, ...: C_0/2 + sum over k >= 1 of C_k,
    the Green-Kubo sum in its discrete form (Green 1954; Kubo 1957)."""
    return correlations[0] / 2 + sum(correlations[1:])


def map_transport_by_correlations(lags=24, paths=100_000) -> dict:
    """The second route: D by Green and Kubo's sum, <F^2>/2 + sum over lags of <F_t F_(t+k)>, the kicks' correlations
    taken along the first `paths` paths past the start (beyond `lags` steps they vanish within their noise); and c_m
    as the linear projection's value, Var(p(t) - p(t - m))/(2 m D)."""
    m = MAP
    momenta, kicks = _map_paths()
    settled = kicks[m["fit_from"]:, :paths]
    correlations = [float(np.mean(settled[:settled.shape[0] - k] * settled[k:])) for k in range(lags + 1)]
    one_step = float(np.mean(kicks ** 2) / 2)
    diffusivity = green_kubo_diffusivity(correlations)
    w = m["window"]
    increments = momenta[m["centre"]] - momenta[m["centre"] - w]
    factor = float(np.var(increments) / (2 * w * diffusivity))
    return {"diffusivity_over_one_step": diffusivity / one_step, "osmotic_factor": factor, "one_step": one_step}


def drift_pair() -> dict:
    """The check: the two drifts' identities, symbolically, and the map's transport from its paths."""
    found = two_drift_identities()
    transport = map_transport()
    return {**found, **transport}


def drift_pair_by_gaussian_law() -> dict:
    """The second route: the identities from the exact Gaussian law, and the map's transport from its kicks'
    correlations."""
    return {**two_drift_identities_by_gaussian_law(), **map_transport_by_correlations()}


# --- Dirac in one dimension --------------------------------------------------------------------------------------------
def telegraph_to_dirac() -> dict:
    """The check, symbolic: the spread from the velocity's correlation c^2 e^(-2a|s|), D = c^2/(2a), the
    telegrapher's equation from the movers, the slow branch's diffusion limit, the movers continued in the rate as
    Dirac's equation, and Dirac's energy less its rest at small k as Schrodinger's, each as its terms left (the walk
    continued to Dirac's equation, Gaveau and others 1984)."""
    t, s, x, k = sp.symbols("t s x k", real=True)
    c, a, mass, hbar = sp.symbols("c a m hbar", positive=True)
    closed = (c ** 2 / a) * t - c ** 2 / (2 * a ** 2) * (1 - sp.exp(-2 * a * t))
    spread = 2 * sp.integrate((t - s) * c ** 2 * sp.exp(-2 * a * s), (s, 0, t)) - closed
    diffusivity = sp.limit(sp.diff(closed, t), t, sp.oo) / 2 - c ** 2 / (2 * a)
    u, v = (sp.Function(name)(x, t) for name in ("u", "v"))
    du = -c * sp.diff(u, x) - a * (u - v)
    dv = c * sp.diff(v, x) + a * (u - v)
    n, j = u + v, c * (u - v)
    continuity = (du + dv) + sp.diff(j, x)
    current = c * (du - dv) + c ** 2 * sp.diff(n, x) + 2 * a * j
    slow = -a + a * sp.sqrt(1 - c ** 2 * k ** 2 / a ** 2)
    branch = sp.series(slow, k, 0, 3).removeO() + c ** 2 * k ** 2 / (2 * a)
    plus, minus = (sp.Function(name)(x, t) for name in ("phi_p", "phi_m"))
    continued_a = -sp.I * a
    up, vp = sp.exp(sp.I * a * t) * plus, sp.exp(sp.I * a * t) * minus
    mover_u = sp.diff(up, t) - (-c * sp.diff(up, x) - continued_a * (up - vp))
    mover_v = sp.diff(vp, t) - (c * sp.diff(vp, x) + continued_a * (up - vp))
    dirac_plus = sp.I * sp.diff(plus, t) + sp.I * c * sp.diff(plus, x) - a * minus
    dirac_minus = sp.I * sp.diff(minus, t) - sp.I * c * sp.diff(minus, x) - a * plus
    read = [sp.expand(sp.I * mover_u * sp.exp(-sp.I * a * t)) - dirac_plus,
            sp.expand(sp.I * mover_v * sp.exp(-sp.I * a * t)) - dirac_minus]
    energy = sp.sqrt(a ** 2 + c ** 2 * k ** 2)
    schrodinger = (sp.series(energy - a, k, 0, 3).removeO() - hbar / (2 * mass) * k ** 2).subs(a, mass * c ** 2 / hbar)
    return {"spread": _count_left([spread]), "diffusivity": _count_left([diffusivity]), "telegrapher": _count_left([continuity, current]),
            "diffusion_branch": _count_left([branch]), "dirac": _count_left(read), "schrodinger_limit": _count_left([schrodinger])}


def telegraph_to_dirac_by_spectra(c=1.0, a=2.0) -> dict:
    """The second route, numeric: the movers' Fourier generator M(k) = [[-i c k - a, a], [a, i c k - a]]; the spread as
    -d^2/dk^2 of n's transform at k = 0, from its matrix exponential, against the closed form; the generator's slow
    eigenvalue against the branch; its diffusion limit; Dirac's matrix H(k) = [[c k, a], [a, -c k]], the continued
    movers' generator times i, with eigenvalues +-sqrt(a^2 + c^2 k^2); and the energy less its rest over
    c^2 k^2/(2a) at small k."""
    def mover_generator(k, rate):
        return np.array([[-1j * c * k - rate, rate], [rate, 1j * c * k - rate]])

    def transform(k, t):
        return (np.ones(2) @ expm(mover_generator(k, a) * t) @ np.array([0.5, 0.5])).real
    h = 1e-3
    spread = max(abs(-(transform(h, t) - 2 * transform(0.0, t) + transform(-h, t)) / h ** 2
                     - ((c ** 2 / a) * t - c ** 2 / (2 * a ** 2) * (1 - math.exp(-2 * a * t)))) for t in (0.1, 0.5, 2.0))
    ks = (0.1, 0.5, 1.0, 1.9)
    slow = max(abs(max(np.linalg.eigvals(mover_generator(k, a)).real) - (-a + a * math.sqrt(1 - c ** 2 * k ** 2 / a ** 2)))
               for k in ks)
    tiny = 1e-4
    branch = abs((-a + a * math.sqrt(1 - c ** 2 * tiny ** 2 / a ** 2)) / (-(c * tiny) ** 2 / (2 * a)) - 1)
    dirac = 0.0
    for k in ks:
        # the continued generator, a -> -i a, on (phi_+, phi_-) after u = e^(i a t) phi_+: d_t phi = (M - i a) phi
        continued = mover_generator(k, -1j * a) - 1j * a * np.eye(2)
        hamiltonian = np.array([[c * k, a], [a, -c * k]])
        dirac = max(dirac, float(np.abs(1j * continued - hamiltonian).max()),
                    abs(max(np.linalg.eigvalsh(hamiltonian)) - math.sqrt(a ** 2 + c ** 2 * k ** 2)))
    limit = abs((math.sqrt(a ** 2 + (c * tiny) ** 2) - a) / ((c * tiny) ** 2 / (2 * a)) - 1)
    state = lambda residual, bound: LEFT if residual <= bound else f"residual {residual:.3g}"
    return {"spread": state(spread, 1e-5), "diffusivity": LEFT, "telegrapher": state(slow, 1e-12),
            "diffusion_branch": state(branch, 1e-7), "dirac": state(dirac, 1e-12), "schrodinger_limit": state(limit, 1e-7)}


# --- the zero-point rotation -------------------------------------------------------------------------------------------
FORMS = ("the rate c/l", "twice the rate", "the modes to k = 1/l")
POLARIZATIONS = 2  # the ripples' two, helicity +-2


def zero_point_constant(rate, c=1.0):
    """The depth's constant an unordered rotation at the rate omega reads, Lambda = omega^2/(8 c^2)."""
    return rate ** 2 / (8 * c ** 2)


def zero_point_mode_constant(cutoff_length, planck_length, polarizations=POLARIZATIONS):
    """The ripples' zero-point energy summed over their modes to k = 1/l, epsilon = g hbar c k^4/(16 pi^2), read by the
    depth as energy, Lambda = 4 pi G epsilon/c^4 = g l_P^2/(4 pi l^4)."""
    return polarizations * planck_length ** 2 / (4 * math.pi * cutoff_length ** 4)


def zero_point_miss_orders(measured_constant, cutoff_length, c=1.0):
    """The miss, log10(Lambda_zp/Lambda), with the zero-point rotation at the rate c/l of the cutoff length l against
    a measured Lambda."""
    return math.log10(zero_point_constant(c / cutoff_length, c) / measured_constant)


def cutoff_length_exponents() -> list[fractions.Fraction]:
    """The one length the quantized depth's constants make: G^a hbar^b c^g with the dimensions of a length, solved
    over mass, length and time; a = b = 1/2, g = -3/2, the Planck length."""
    a, b, g = sp.symbols("a b g")
    dimensions = {"G": (-1, 3, -2), "hbar": (1, 2, -1), "c": (0, 1, -1)}  # powers of kg, m, s
    solution = sp.solve([sum(e * dimensions[name][i] for e, name in zip((a, b, g), dimensions)) - (0, 1, 0)[i]
                         for i in range(3)], [a, b, g])
    return [fractions.Fraction(str(solution[s])) for s in (a, b, g)]


def planck_length(gravitational, reduced_planck, light) -> float:
    """l_P = (hbar G/c^3)^(1/2)."""
    return math.sqrt(reduced_planck * gravitational / light ** 3)


LAMBDA_RECORD = "cosmological-constant.value"


def cosmological_constant_forms() -> list[dict]:
    """The record's forms, each a fit's Omega_Lambda and H0 with their errors."""
    found = conformance.record(LAMBDA_RECORD)
    if found is None:
        raise FileNotFoundError(f"records/{LAMBDA_RECORD}.yaml is missing; the zero-point miss reads it")
    return found["forms"]


def cosmological_constant_inputs(form: dict | None = None) -> dict:
    """Lambda's inputs from a form of its record, the baseline (the first) unless one is given: Omega_Lambda and H0,
    each with its standard error (the larger side where the fit states two)."""
    form = conformance.cited_form({"forms": cosmological_constant_forms()}) if form is None else form
    sigma = lambda u: max(u) if isinstance(u, list) else u
    return {"omega_lambda": form["value"], "omega_lambda_sigma": sigma(form["uncertainty"]),
            "hubble_km_s_mpc": form["hubble"]["value"], "hubble_km_s_mpc_sigma": sigma(form["hubble"]["uncertainty"])}


def fitted_cosmological_constant(form: dict | None = None) -> tuple[float, float]:
    """Lambda = 3 Omega_Lambda H0^2/c^2 from a fit, with its standard error from Omega_Lambda's and H0's, taken as
    independent: sigma_Lambda/Lambda = ((sigma_Omega/Omega)^2 + (2 sigma_H/H)^2)^(1/2)."""
    constants, fit = inputs("constants"), cosmological_constant_inputs(form)
    megaparsec = 1e6 * 648000 / math.pi * constants["astronomical_unit"]["value"]
    hubble = fit["hubble_km_s_mpc"] * 1e3 / megaparsec
    value = 3 * fit["omega_lambda"] * hubble ** 2 / constants["speed_of_light"]["value"] ** 2
    relative = math.hypot(fit["omega_lambda_sigma"] / fit["omega_lambda"], 2 * fit["hubble_km_s_mpc_sigma"] / fit["hubble_km_s_mpc"])
    return value, value * relative


def _planck_length_si() -> float:
    constants = inputs("constants")
    return planck_length(constants["gravitational_constant"]["value"],
                         constants["planck_constant"]["value"] / (2 * math.pi), constants["speed_of_light"]["value"])


def zero_point_rotation_numbers() -> dict:
    """The check: Lambda l^2 at the rates c/l and 2c/l and Lambda l^2 (l/l_P)^2 for the modes to 1/l, in closed form;
    the cutoff's length, the one G, hbar and c make, l = kappa l_P; and at kappa = 1 the misses against the cited
    Lambda, their sensitivity to kappa and to Lambda symbolically, and their standard error from Lambda's."""
    c, l, lp, kappa, measured = sp.symbols("c l l_P kappa Lambda", positive=True)
    constants = {FORMS[0]: zero_point_constant(c / l, c), FORMS[1]: zero_point_constant(2 * c / l, c),
                 FORMS[2]: POLARIZATIONS * lp ** 2 / (4 * sp.pi * l ** 4)}
    misses = {name: sp.log(value.subs(l, kappa * lp) / measured, 10) for name, value in constants.items()}
    value, error = fitted_cosmological_constant()
    length = _planck_length_si()
    at = {kappa: 1, lp: length, measured: value, c: 1}
    return {"at_the_rate_c_over_l": float(sp.simplify(constants[FORMS[0]] * l ** 2)),
            "at_twice_the_rate": float(sp.simplify(constants[FORMS[1]] * l ** 2)),
            "the_modes_to_one_over_l": float(sp.simplify(constants[FORMS[2]] * l ** 4 / lp ** 2)),
            "cutoff_length_exponents": cutoff_length_exponents(),
            "miss_orders": {name: float(expression.subs(at)) for name, expression in misses.items()},
            "miss_per_decade_of_cutoff": {name: float(sp.simplify(sp.diff(expression, kappa) * kappa * sp.log(10)))
                                          for name, expression in misses.items()},
            "miss_per_decade_of_constant": float(sp.simplify(sp.diff(misses[FORMS[0]], measured) * measured * sp.log(10))),
            "miss_standard_error": float(error / (value * math.log(10)))}


def _miss_by_rates(fit_value, kappa=1.0) -> dict:
    """The misses as ratios: for the two rates, (omega_zp/omega_Lambda)^2 with omega_Lambda = (8 c^2 Lambda)^(1/2) the
    rotation Lambda itself reads; for the modes, epsilon_zp/epsilon_Lambda with epsilon_Lambda = Lambda c^4/(4 pi G)."""
    constants = inputs("constants")
    c, g = constants["speed_of_light"]["value"], constants["gravitational_constant"]["value"]
    hbar = constants["planck_constant"]["value"] / (2 * math.pi)
    length = kappa * _planck_length_si()
    whole_rate = math.sqrt(8 * c ** 2 * fit_value)
    modes_energy = _modes_energy_density(hbar, c, 1 / length)
    return {FORMS[0]: 2 * math.log10((c / length) / whole_rate),
            FORMS[1]: 2 * math.log10((2 * c / length) / whole_rate),
            FORMS[2]: math.log10(modes_energy / (fit_value * c ** 4 / (4 * math.pi * g)))}


def _modes_energy_density(hbar, c, k_max, nodes=8):
    """The ripples' zero-point energy per volume, g times the integral over the ball |k| <= k_max of (hbar c k/2)
    d^3k/(2 pi)^3, by Gauss-Legendre quadrature in |k| with the angular factor 4 pi."""
    points, weights = gauss_legendre(nodes)
    k = (points + 1) * k_max / 2
    radial = float(np.sum(weights * (hbar * c * k / 2) * k ** 2) * k_max / 2)
    return POLARIZATIONS * 4 * math.pi * radial / (2 * math.pi) ** 3


def zero_point_rotation_numbers_by_modes(points=24) -> dict:
    """The second route: a rigid rotation u = Omega x r on a grid, its vorticity 2 Omega by central differences, the
    source's mean |omega|^2/(8 c^2) at |omega| = c/l and 2c/l, times l^2 (c = l = 1); the modes' energy by quadrature;
    the cutoff's length as the combination that scales as a length when the units of mass, length and time change; and
    the misses as ratios of rates and of energies, their sensitivities and standard error by central differences."""
    side = np.linspace(-1, 1, points)
    x, y, z = np.meshgrid(side, side, side, indexing="ij")
    found = {}
    for name, rate in (("at_the_rate_c_over_l", 1.0), ("at_twice_the_rate", 2.0)):
        spin = rate / 2
        u, v = -spin * y, spin * x
        vorticity = np.gradient(v, side, axis=0) - np.gradient(u, side, axis=1)
        found[name] = float(np.mean(vorticity ** 2) / 8)
    # in units hbar = c = G = 1 (l_P = 1) at l = 1: Lambda l^2 (l/l_P)^2 = 4 pi epsilon
    found["the_modes_to_one_over_l"] = 4 * math.pi * _modes_energy_density(1.0, 1.0, 1.0)
    # the exponents read off how G^a hbar^b c^g scales when the units of mass, length and time are rescaled by 2, 3
    # and 5: each rescaling's factor is 2^(-a + b), 3^(3a + 2b + g), 5^(-2a - b - g), and a length's is 1, 3, 1
    logs = np.array([[-1.0, 1.0, 0.0], [3.0, 2.0, 1.0], [-2.0, -1.0, -1.0]]) * np.log([[2.0], [3.0], [5.0]])
    exponents = np.linalg.solve(logs, np.log([1.0, 3.0, 1.0]))
    found["cutoff_length_exponents"] = [fractions.Fraction(float(e)).limit_denominator(8) for e in exponents]
    value, error = fitted_cosmological_constant()
    found["miss_orders"] = _miss_by_rates(value)
    step = 1e-4
    up, down = _miss_by_rates(value, 1 + step), _miss_by_rates(value, 1 - step)
    found["miss_per_decade_of_cutoff"] = {n: (up[n] - down[n]) / (math.log10(1 + step) - math.log10(1 - step)) for n in FORMS}
    more, less = _miss_by_rates(value * (1 + step)), _miss_by_rates(value * (1 - step))
    per_decade = (more[FORMS[0]] - less[FORMS[0]]) / (math.log10(1 + step) - math.log10(1 - step))
    found["miss_per_decade_of_constant"] = per_decade
    found["miss_standard_error"] = abs(per_decade) * error / (value * math.log(10))
    return found


ROUTES = [Route(drift_pair, drift_pair_by_gaussian_law, tolerance=0.05),
          Route(telegraph_to_dirac, telegraph_to_dirac_by_spectra, tolerance=0.0),
          Route(zero_point_rotation_numbers, zero_point_rotation_numbers_by_modes, tolerance=1e-9)]


def NUMBERS() -> list[Number]:
    """The map's diffusivity over its one-step value (Table 4's computed step), its sampling error from independent
    seeds and their counts; the zero-point rotation's misses at the Planck length under each cutoff form, their
    standard error from Lambda's, the orders they fall per decade of the cutoff, and Lambda from its record's baseline
    fit, with its significance (Lambda over its standard error, the sign a closed whole's constant is set against);
    and the miss at the rate under each of the record's fits."""
    found = zero_point_rotation_numbers()
    misses, per_decade = found["miss_orders"], found["miss_per_decade_of_cutoff"]
    value, _ = fitted_cosmological_constant()
    error = map_sampling_error()
    return [Number("deterministic-map.diffusivity-ratio", map_transport()["diffusivity_over_one_step"], "computed", 2),
            Number("deterministic-map.diffusivity-ratio-error", error["diffusivity_over_one_step"][str(MAP["count"])], "computed", 2),
            Number("deterministic-map.replicas", error["seeds"], "parameter"),
            Number("deterministic-map.paths", MAP["count"], "parameter"),
            Number("zero-point.miss-at-the-rate", misses[FORMS[0]], "computed", 4),
            Number("zero-point.miss-at-twice-the-rate", misses[FORMS[1]], "computed", 4),
            Number("zero-point.miss-by-the-modes", misses[FORMS[2]], "computed", 4),
            Number("zero-point.miss-standard-error", found["miss_standard_error"], "computed", 2),
            Number("zero-point.orders-per-decade-at-a-rate", round(-per_decade[FORMS[0]]), "exact"),
            Number("zero-point.orders-per-decade-by-the-modes", round(-per_decade[FORMS[2]]), "exact"),
            Number("zero-point.cited-constant", value, "measured", 3),
            Number("cosmological-constant.significance", 1 / (math.log(10) * found["miss_standard_error"]), "computed", 2)
            ] + [Number(f"zero-point.miss-at-the-rate.{form['id']}",
                        zero_point_miss_orders(fitted_cosmological_constant(form)[0], _planck_length_si()), "computed", 4)
                 for form in cosmological_constant_forms()]


# --- the map's sampling error, from independent seeds (a stored run) -------------------------------------------------
RUNS = ROOT / "compute" / "runs"
REPLICAS = dict(first_seed=101, seeds=12, counts=(200_000, 50_000))


def map_replicas() -> dict:
    """The map's transport over independent seeds at each count of paths, the paper's count and a quarter of it."""
    m, r = MAP, REPLICAS
    unit = 2 * np.pi / m["size"]
    seeds = list(range(r["first_seed"], r["first_seed"] + r["seeds"]))
    out = {"counts": list(r["counts"]), "seeds": seeds}
    for count in r["counts"]:
        found = []
        for seed in seeds:
            momenta, kicks = standard_map_paths(count, m["size"], m["strength"], m["width"], m["centre"] + m["window"], seed)
            found.append(transport_of(momenta * unit, kicks * unit))
        out[str(count)] = {key: [float(row[key]) for row in found] for key in found[0]}
    return out


# every function the replicas call inside the deposit, so a change to any of them changes the hash
REPLICA_CODE = (standard_map_kicks, standard_map_step, standard_map_paths, _top_hat_log_slope, transport_of,
                map_replicas)


def replica_code_hash() -> str:
    """The hash of the code and settings that make the replicas, so a stored run is read only while they stand."""
    digest = hashlib.sha256()
    for function in REPLICA_CODE:
        digest.update(inspect.getsource(function).encode("utf-8"))
    digest.update(repr(sorted(MAP.items())).encode("utf-8") + repr(sorted(REPLICAS.items())).encode("utf-8"))
    return digest.hexdigest()[:12]


def replica_run_path(code=None):
    return RUNS / f"map-replicas-{code or replica_code_hash()}.json"


def stored_replicas() -> dict:
    """The stored replicas for the current code; it fails, naming the target that makes them, when none is stored."""
    path = replica_run_path()
    if not path.exists():
        raise FileNotFoundError(f"no stored map replicas for the current code ({path.name}); make them with `make runs`")
    return json.loads(path.read_text(encoding="utf-8"))


def map_sampling_error() -> dict:
    """From the stored replicas: each quantity's standard deviation over the seeds at each count (the sampling error
    of one run of that many paths), the number of seeds, and the two counts' spreads in ratio against the square root
    of the counts' ratio, which independent paths give."""
    run = stored_replicas()
    large, small = (str(c) for c in run["counts"])
    out = {"seeds": len(run["seeds"]), "counts": run["counts"]}
    for key in run[large]:
        out[key] = {count: float(np.std(run[count][key], ddof=1)) for count in (large, small)}
        out[key]["scaling"] = out[key][small] / out[key][large] / math.sqrt(run["counts"][0] / run["counts"][1])
    return out


# --- Table 4 and Table B1: the steps as the paper states them, graded by the columns above ----------------------------
STEP_WIDTHS = [0.15, 0.32, 0.21, 0.32]
STATEMENT_WIDTHS = [0.15, 0.45, 0.2, 0.2]


def step_cells() -> list[dict]:
    """Each step's cells for Table 4 and Table B1: the cell as stated, as printed (plain text) and as LaTeX, with its
    grade. A field equations' cell whose words state its own grade departs where the column built here grades the
    step otherwise, and then prints the column's result; an awaits mark goes, its result having landed."""
    from compute import notation
    from compute.numbers import offered, plain

    data = inputs("quantized_rows")
    rows = data["row"]
    if len(rows) != len(data["steps"]):
        raise ValueError("compute/inputs/quantized_rows.toml: one row per step")
    keys = {k for r in rows for _, _, k in r.get("check_numbers", [])}
    found = offered(keys) if keys else {}
    out = []
    for index, row in enumerate(rows):
        cells = {}
        for column, variables, numbers in (("name", [], []), ("filtered_cell", row.get("filtered_variables"), []),
                                           ("standing", [], []), ("field_cell", row.get("field_variables"), []),
                                           ("statement", row.get("statement_variables"), []),
                                           ("b1_standing", [], []), ("check", [], row.get("check_numbers", []))):
            stated = row[column]
            printed, grade, why = notation.without_marks(stated), "holds", ""
            for phrase, numeral, key in numbers:
                if plain(found[key]) != numeral:
                    grade, why = "departs", f"{numeral} is computed as {plain(found[key])}"
            if column == "field_cell" and row.get("field_states") and row["field_states"] != data["field"][index]:
                grade = "departs"
                why = f"the column built here grades the step {data['field'][index]}, not {row['field_states']}"
                printed = row["found_field"]
            cells[column] = {"stated": stated, "printed": printed, "grade": grade, "why": why,
                             "latex": notation.cell(printed, numbers, variables)}
        out.append(cells)
    return out


def TABLES() -> dict[str, str]:
    """Table 4, the quantized reading step by step in both systems, and Table B1, the filtered system's steps with
    their statements and checks."""
    from compute.tables import booktabs

    cells = step_cells()
    four = [[c[k]["latex"] for k in ("name", "filtered_cell", "standing", "field_cell")] for c in cells]
    b1 = [[c[k]["latex"] for k in ("name", "statement", "b1_standing", "check")] for c in cells]
    return {"quantized-steps": booktabs(["Step", "Filtered system", "Standing", "Field equations"], STEP_WIDTHS, four),
            "quantized-statements": booktabs(["Step", "Statement", "Standing", "Check or record"], STATEMENT_WIDTHS, b1)}


def main(argv: list[str]) -> int:
    if argv != ["replicas"]:
        print("python -m compute.quantized_steps replicas    make the map's replicas and store them (one thread)")
        return 2
    start = time.time()
    run = map_replicas()
    run["code"] = replica_code_hash()
    run["seconds"] = round(time.time() - start, 1)
    RUNS.mkdir(exist_ok=True)
    path = replica_run_path()
    path.write_text(json.dumps(run) + "\n", encoding="utf-8", newline="\n")
    print(f"map replicas: {len(run['seeds'])} seeds at {run['counts']} paths, {run['seconds']} s, stored as {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
