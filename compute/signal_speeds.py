r"""The fastest signal each of the gallery's evolution systems carries, from its characteristic speeds, in units of c.

A first-order system d_t w + A(k) w = 0 (k the wavevector's direction) carries signals at the eigenvalues of its
principal symbol A, a hyperbolic system's characteristic speeds (Wald 1984); the fastest signal is the largest over
directions. A dispersive system without a principal
symbol of first order carries them at its group velocity d omega/dk, which may grow without bound.

  - A relativistic field (Klein-Gordon, the case Noether's theorem is applied to for relativistic fields, Noether
    1918):
    with pi = d_t phi and chi = d_x phi, d_t (pi, chi) = [[0, c^2], [1, 0]] d_x (pi, chi) + lower order: speeds +-c.
  - Galilean mechanics, read through Schrödinger's field: omega = hbar k^2/2m, group velocity hbar k/m, unbounded.
  - Maxwell's theory: d_t E = c^2 curl B, d_t B = -curl E, whose symbol at k has eigenvalues +-c|k| (twice) and 0
    (the constraints' modes, twice).
  - General relativity, linearized in harmonic gauge: each component of the trace-reversed perturbation obeys the
    wave equation, symbol omega^2 = c^2 k^2: speeds +-c.
  - Incompressible flow, as the limit of compressible flow at a fixed flow speed U (Klainerman and Majda 1981):
    linearized Euler,
    d_t (rho, u) + [[U, rho0], [a^2/rho0, U]] d_x (rho, u) = 0, has speeds U +- a, which the incompressible limit,
    the sound speed a sent to infinity, takes past every bound.
  - The Friedmann case's perturbations (Friedman 1922): a fluid with p = w rho c^2 (0 <= w <= 1) carries sound at c sqrt(w) and
    the metric's tensor part carries waves at c, so the fastest signal is c.

The check takes each in closed form, symbolically, its unbounded ones as limits; the second route takes the symbols'
eigenvalues numerically at sampled directions and parameters, and an unbounded speed as one that grows past every
sample's bound along a sequence (k or a growing by a factor of ten each time).
"""
from __future__ import annotations

import math

import numpy as np
import sympy as sp

from compute.routes import Route

SYSTEMS = ("klein_gordon", "schrodinger", "maxwell", "linearized_einstein", "incompressible_limit", "perturbed_friedmann")
GROWTH = 1e6  # an unbounded speed: the last of the sequence's speeds over the first exceeds this


def _cross_matrix(k):
    """The matrix of k x ., so that curl acts on a plane wave e^(i k.x) as i times it."""
    return sp.Matrix([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])


def _largest_speed(matrix, wavenumber=1) -> sp.Expr:
    """The largest |eigenvalue| of a principal symbol over the wavenumber."""
    found = [sp.Abs(sp.simplify(v)) for v in matrix.eigenvals()]
    return sp.simplify(sp.Max(*found) / wavenumber)


def characteristic_speeds() -> dict:
    """The check: each system's fastest signal in closed form, in units of c (c = 1), infinity where unbounded."""
    c, a, u0, rho0, hbar, m, k, w = sp.symbols("c a U rho0 hbar m k w", positive=True)
    found = {}
    found["klein_gordon"] = _largest_speed(sp.Matrix([[0, c ** 2], [1, 0]]))
    found["schrodinger"] = sp.limit(sp.diff(hbar * k ** 2 / (2 * m), k), k, sp.oo)
    cross = _cross_matrix((0, 0, k))
    # a plane wave e^(i(k.x - omega t)): omega E = -c^2 k x B and omega B = k x E, so omega is an eigenvalue of this
    maxwell = sp.BlockMatrix([[sp.zeros(3), -c ** 2 * cross], [cross, sp.zeros(3)]]).as_explicit()
    found["maxwell"] = _largest_speed(maxwell, k)
    omega = sp.Symbol("omega")
    roots = sp.solve(sp.Eq(-omega ** 2 + c ** 2 * k ** 2, 0), omega)
    found["linearized_einstein"] = sp.Max(*[sp.Abs(r) for r in roots]) / k
    compressible = _largest_speed(sp.Matrix([[u0, rho0], [a ** 2 / rho0, u0]]))
    found["incompressible_limit"] = sp.limit(compressible, a, sp.oo)
    sound = _largest_speed(sp.Matrix([[0, rho0], [w * c ** 2 / rho0, 0]]))
    fastest = sp.Max(sound, c)
    found["perturbed_friedmann"] = sp.Max(*[fastest.subs(w, value) for value in (0, sp.Rational(1, 3), 1)])
    return {name: (math.inf if value == sp.oo else float(value.subs(c, 1))) for name, value in found.items()}


def _numeric_largest(matrix) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def _grows_without_bound(speeds) -> bool:
    return all(b > a for a, b in zip(speeds, speeds[1:])) and speeds[-1] / speeds[0] > GROWTH


def characteristic_speeds_numerically(samples=8, seed=5) -> dict:
    """The second route: the symbols' eigenvalues numerically, at random directions and parameters, c = 1."""
    rng = np.random.default_rng(seed)
    mass_term = rng.uniform(0.5, 2.0)
    # (phi, pi, chi) with d_t phi = pi, d_t pi = d_x chi - m^2 phi, d_t chi = d_x pi: omega/k at a large k
    k_large = 1e6
    full = np.array([[0.0, 1j, 0.0], [-1j * mass_term ** 2, 0.0, k_large], [0.0, k_large, 0.0]])
    found = {"klein_gordon": _numeric_largest(full) / k_large}
    ks = 10.0 ** np.arange(samples)
    hbar, mass = rng.uniform(0.5, 2.0, 2)
    omega = lambda k: hbar * k ** 2 / (2 * mass)
    group = [float((omega(k * (1 + 1e-3)) - omega(k * (1 - 1e-3))) / (2e-3 * k)) for k in ks]
    found["schrodinger"] = math.inf if _grows_without_bound(group) else max(group)
    maxwell = []
    for _ in range(samples):
        k = rng.normal(size=3)
        cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        symbol = np.block([[np.zeros((3, 3)), cross], [-cross, np.zeros((3, 3))]])
        maxwell.append(_numeric_largest(symbol) / np.linalg.norm(k))
    found["maxwell"] = max(maxwell)
    einstein = []
    for _ in range(samples):
        k = rng.normal(size=3)
        # the wave operator on each of the ten components as a first-order system in (d_t h, k h): [[0, |k|^2], [1, 0]]
        size = float(np.linalg.norm(k))
        einstein.append(_numeric_largest(np.array([[0.0, size], [size, 0.0]])) / size)
    found["linearized_einstein"] = max(einstein)
    carrying_speed, density = rng.uniform(0.01, 0.1), rng.uniform(0.5, 2.0)
    limit = [_numeric_largest(np.array([[carrying_speed, density], [a ** 2 / density, carrying_speed]])) for a in ks]
    found["incompressible_limit"] = math.inf if _grows_without_bound(limit) else max(limit)
    friedmann = []
    for equation_of_state in np.linspace(0.0, 1.0, samples):
        sound = _numeric_largest(np.array([[0.0, density], [equation_of_state / density, 0.0]]))
        friedmann.append(max(sound, 1.0))
    found["perturbed_friedmann"] = max(friedmann)
    return found


ROUTES = [Route(characteristic_speeds, characteristic_speeds_numerically, tolerance=1e-9)]
