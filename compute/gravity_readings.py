r"""Gravity's constraint read two ways: held classical, the branches' phases add with no entangling part; held as an
operator constraint, a pair of branches gains G m M tau/(hbar d).

Each of two masses m and M is held in two branches, L and R, the setup of the proposed test of gravity's quantum
character (Bose and others 2017; Marletto and Vedral 2017). Read as an operator constraint, the depth is built from
the content beneath, so the depth at mass one's branch i reads mass two's branch j, U_ij = G M/(c^2 d_ij), and the
branch pair (i, j) gains the phase phi_ij = m c^2 U_ij tau/hbar = G m M tau/(hbar d_ij) from the term -m c^2 U. Read
classically, each mass sees the other's field as one classical source, its mean over the branches, so each branch pair's
phase is a sum of one-body phases. The entangling part of a pair's phases, E = phi_LR + phi_RL - phi_LL - phi_RR, is
what no product of one-body phases gives: zero classically, non-zero as an operator.

The settings are compute/inputs/gravity_readings.toml, the constants compute/inputs/constants.toml. The check takes
the phases in closed form; the second route evolves the two masses' branch state under each reading's Hamiltonian,
diagonal in the branches, and reads the entangling part from the state's amplitudes,
E = arg(c_LR c_RL/(c_LL c_RR)).

The field equations read the same constraint through their own premises: the depth from Poisson's equation with
Newton's G, and a held clock at the lapse, whose lag (1 - N) tau, times the rest energy, is the branch's phase; every
lapse form reads the same phase at first order, and the phases are the filtered system's, shown as a computed
identity. Their second route takes the depth of a uniform ball by quadrature.
"""
from __future__ import annotations

import cmath
import math

import numpy as np
import sympy as sp

from compute import inputs
from compute.methods import gauss_legendre
from compute.numbers import Number
from compute.routes import Route


def constants():
    """G, hbar and c from compute/inputs/constants.toml."""
    found = inputs("constants")
    return (found["gravitational_constant"]["value"], found["planck_constant"]["value"] / (2 * math.pi),
            found["speed_of_light"]["value"])


def cases():
    """The settings: masses, distances and times."""
    found = inputs("gravity_readings")
    return list(zip(found["mass_kg"], found["distance_m"], found["time_s"]))


def branch_phase(m, big_m, distance, time):
    """phi = G m M tau/(hbar d), one branch pair's phase as an operator constraint, two masses each held in two
    branches (Bose and others 2017; Marletto and Vedral 2017)."""
    g, hbar, _ = constants()
    return g * m * big_m * time / (hbar * distance)


def geometry():
    """The branches' places along one axis: mass one at -s/2 and +s/2, mass two at D -/+ s/2, D the centres'
    separation and s = D - d the split, with d the closest approach (the first two cases)."""
    (_, closest, _), (_, centres, _) = cases()[:2]
    split = centres - closest
    return [-split / 2, split / 2], [centres - split / 2, centres + split / 2]


def phase_matrix(m, time, reading):
    """The 2 x 2 branch pairs' phases: as an operator constraint each pair at its own distance; classically each
    mass in the other's mean field, phi_ij = (phi_i. + phi_.j)/2 averaged over the other's branches."""
    ones, twos = geometry()
    exact = np.array([[branch_phase(m, m, abs(y - x), time) for y in twos] for x in ones])
    if reading == "operator":
        return exact
    first = exact.mean(axis=1)   # mass one's branch in mass two's mean field
    second = exact.mean(axis=0)  # mass two's branch in mass one's mean field
    return (first[:, None] + second[None, :]) / 2


def entangling_combination(phases):
    """E = phi_LR + phi_RL - phi_LL - phi_RR."""
    return float(phases[0, 1] + phases[1, 0] - phases[0, 0] - phases[1, 1])


def branch_pair_phases() -> dict:
    """The check: one pair's phase at each setting, and the entangling part under each reading, in closed form."""
    m, _, time = cases()[0]
    return {"pair_phases": [branch_phase(mass, mass, d, t) for mass, d, t in cases()],
            "operator_entangling": entangling_combination(phase_matrix(m, time, "operator")),
            "classical_entangling": entangling_combination(phase_matrix(m, time, "classical"))}


def evolved_amplitudes(energies, time):
    """The branch state (|L> + |R>)(|L> + |R>)/2 evolved under a Hamiltonian diagonal in the branch pairs, with energy
    E_ij: amplitudes e^(-i E_ij tau/hbar)/2, by the matrix exponential of the diagonal generator."""
    _, hbar, _ = constants()
    mover_generator = np.diag(np.asarray(energies, dtype=float).ravel())
    start = np.full(4, 0.5, dtype=complex)
    values, vectors = np.linalg.eigh(mover_generator)
    return (vectors @ np.diag(np.exp(-1j * values * time / hbar)) @ vectors.T @ start).reshape(2, 2)


def branch_pair_phases_by_evolution() -> dict:
    """The second route: each phase as the argument the evolution gives a single branch pair at energy
    -G m M/d, and the entangling part from the two masses' evolved amplitudes under each reading's energies, the
    operator reading's -G m M/d_ij and the classical one's each mass in the other's mean potential."""
    g, hbar, _ = constants()
    pairs = []
    for mass, d, t in cases():
        amplitude = np.exp(-1j * (-g * mass * mass / d) * t / hbar)  # one branch pair, energy -G m^2/d
        pairs.append(cmath.phase(amplitude) % (2 * math.pi))
    m, _, time = cases()[0]
    ones, twos = geometry()
    energies = np.array([[-g * m * m / abs(y - x) for y in twos] for x in ones])
    classical = (energies.mean(axis=1)[:, None] + energies.mean(axis=0)[None, :]) / 2
    found = {}
    for name, e in (("operator", energies), ("classical", classical)):
        c = evolved_amplitudes(e, time)
        found[name] = cmath.phase(c[0, 1] * c[1, 0] / (c[0, 0] * c[1, 1]))
    return {"pair_phases": pairs, "operator_entangling": found["operator"], "classical_entangling": found["classical"]}


# --- the field equations' reading of the same constraint ------------------------------------------------------------
# The field equations' depth obeys Poisson's equation with Newton's G, so a mass M at distance d gives U = G M/(c^2 d);
# a held part's clock runs at the lapse N, so a branch held for tau at depth U lags the far clock by (1 - N) tau, and its
# rest energy m c^2 turns the lag into the phase m c^2 (1 - N) tau/hbar. At first order in U every lapse form reads
# the same phase, G m M tau/(hbar d): one level's (1 - U/2)^2, n levels' (1 - U/2n)^(2n) and the fixed point's e^(-U)
# differ from one another only at U^2. The two readings of the constraint apply as they do in the filtered system.

LAPSE_FORMS = {"one_level": lambda u: (1 - u / 2) ** 2, "sixteen_levels": lambda u: (1 - u / 32) ** 32,
               "fixed_point": lambda u: math.exp(-u)}


def lapse_lag(depth, form):
    """1 - N at a depth U for one lapse form, accurate at depths far below one."""
    if form == "fixed_point":
        return -math.expm1(-depth)
    if form == "one_level":
        return depth - depth * depth / 4
    return -math.expm1(32 * math.log1p(-depth / 32))


def field_depth_of_point_mass(mass, distance):
    """The field equations' depth from Poisson's premise, lap U = -4 pi G rho/c^2, for a point mass: the Green
    function 1/(4 pi r) of the Laplacian, symbolically, evaluated at the distance."""
    g, _, c = constants()
    r, big_m, newton, light = sp.symbols("r M G c", positive=True)
    green = 1 / (4 * sp.pi * r)  # lap(1/(4 pi r)) = -delta
    depth = 4 * sp.pi * newton * big_m / light ** 2 * green
    return float(depth.subs({r: distance, big_m: mass, newton: g, light: c}))


def field_phase_matrix(m, time, reading, form="fixed_point", depth_of=field_depth_of_point_mass):
    """The branch pairs' phases m c^2 (1 - N) tau/hbar under the field equations, each pair at its own distance as an
    operator constraint, each mass in the other's mean field classically."""
    _, hbar, c = constants()
    ones, twos = geometry()
    exact = np.array([[m * c * c * lapse_lag(depth_of(m, abs(y - x)), form) * time / hbar for y in twos] for x in ones])
    if reading == "operator":
        return exact
    first, second = exact.mean(axis=1), exact.mean(axis=0)
    return (first[:, None] + second[None, :]) / 2


def field_branch_phases() -> dict:
    """The check: one pair's phase at each setting from the field equations' depth and lapse, the entangling part
    under each reading, and, as computed identities, the phases' agreement with the filtered system's and among the
    lapse forms, each the largest relative difference."""
    _, hbar, c = constants()
    m, _, time = cases()[0]
    pairs = [mass * c * c * lapse_lag(field_depth_of_point_mass(mass, d), "fixed_point") * t / hbar for mass, d, t in cases()]
    filtered = branch_pair_phases()
    against = max(abs(a - b) / abs(b) for a, b in zip(pairs, filtered["pair_phases"]))
    forms = max(abs(field_phase_matrix(m, time, "operator", f) - field_phase_matrix(m, time, "operator")).max()
                / abs(field_phase_matrix(m, time, "operator")).max() for f in LAPSE_FORMS)
    return {"pair_phases": pairs, "operator_entangling": entangling_combination(field_phase_matrix(m, time, "operator")),
            "classical_entangling": entangling_combination(field_phase_matrix(m, time, "classical")),
            "same_as_filtered": bool(against < 1e-12), "lapse_forms_agree": bool(forms < 1e-12)}


def depth_of_ball_by_quadrature(mass, distance, points=48):
    """The second route's depth: a uniform ball of the mass, radius a quarter of the distance, its depth at the
    distance from the centre by Gauss-Legendre quadrature of G rho/(c^2 |x - x'|) over the ball, azimuth done."""
    g, _, c = constants()
    radius = distance / 4
    density = mass / (4 / 3 * math.pi * radius ** 3)
    s, ws = gauss_legendre(points)
    mu, wm = gauss_legendre(points)
    shells = radius * (s + 1) / 2
    total = 0.0
    for si, wi in zip(shells, ws * radius / 2):
        total += wi * 2 * math.pi * si * si * np.sum(wm / np.sqrt(distance ** 2 + si ** 2 - 2 * distance * si * mu))
    return g * density * total / c ** 2


def field_branch_phases_by_evolution() -> dict:
    """The second route: the depth of a uniform ball by quadrature, each pair's phase as the argument a branch pair's
    evolution gives at the energy -m c^2 (1 - N), and the entangling part from the two masses' evolved amplitudes under
    each reading; the agreements read from the evolved phases."""
    _, hbar, c = constants()
    pairs = []
    for mass, d, t in cases():
        energy = -mass * c * c * lapse_lag(depth_of_ball_by_quadrature(mass, d), "fixed_point")
        pairs.append(cmath.phase(np.exp(-1j * energy * t / hbar)) % (2 * math.pi))
    m, _, time = cases()[0]
    ones, twos = geometry()
    found, by_form = {}, {}
    for form in LAPSE_FORMS:
        energies = np.array([[-m * c * c * lapse_lag(depth_of_ball_by_quadrature(m, abs(y - x)), form) for y in twos] for x in ones])
        classical = (energies.mean(axis=1)[:, None] + energies.mean(axis=0)[None, :]) / 2
        for name, e in (("operator", energies), ("classical", classical)):
            amplitudes = evolved_amplitudes(e, time)
            by_form[(form, name)] = cmath.phase(amplitudes[0, 1] * amplitudes[1, 0] / (amplitudes[0, 0] * amplitudes[1, 1]))
    filtered = branch_pair_phases_by_evolution()
    against = max(abs(a - b) / abs(b) for a, b in zip(pairs, filtered["pair_phases"]))
    spread = max(abs(by_form[(f, "operator")] - by_form[("fixed_point", "operator")]) for f in LAPSE_FORMS)
    return {"pair_phases": pairs, "operator_entangling": by_form[("fixed_point", "operator")],
            "classical_entangling": by_form[("fixed_point", "classical")],
            "same_as_filtered": bool(against < 1e-12), "lapse_forms_agree": bool(spread / abs(by_form[("fixed_point", "operator")]) < 1e-12)}


ROUTES = [Route(branch_pair_phases, branch_pair_phases_by_evolution, tolerance=1e-12),
          Route(field_branch_phases, field_branch_phases_by_evolution, tolerance=1e-12)]


def NUMBERS() -> list[Number]:
    """One pair's phase at Bose and others' settings, and the entangling part as an operator constraint."""
    found = branch_pair_phases()
    return [Number("gravity-readings.pair-phase", found["pair_phases"][0], "computed", 2),
            Number("gravity-readings.entangling-phase", found["operator_entangling"], "computed", 2)]
