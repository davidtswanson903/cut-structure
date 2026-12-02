r"""The two-ended weight of an entangled pair, and the CHSH combination with and without settings independent of the
state.

Each wing's setting and outcome fix a unit vector, n(a, x) = x (sin a, 0, cos a) for the setting a and the outcome
x = +-1, and the pair's weight is
    w(x, y | a, b) = (1 + n(a, x) . T n(b, y))/4,
T the pair's correlation matrix, diagonal (T_xx, T_yy, T_zz), and minus the identity for the singlet. The weight sums
to one over the four outcome pairs, each wing's marginal is 1/2 whatever the other's setting, so no signal passes, and
the correlation is E(a, b) = sum x y w = T_xx sin a sin b + T_zz cos a cos b, the singlet's -cos(a - b). CHSH's
combination S = E(a0, b0) + E(a0, b1) + E(a1, b0) - E(a1, b1) reaches 2 sqrt 2 at a = 0, pi/2 and b = pi/4, -pi/4 up to
sign; with settings independent of the state, every outcome a fixed function of its own wing's setting for each state,
S is a mixture of its values over the sixteen deterministic assignments, each 2 or -2, so |S| <= 2.

The checks take the sums symbolically and enumerate the assignments; the second routes evaluate the weight
numerically at random settings and correlations, maximize S over the four settings numerically, and maximize it over
mixtures of local deterministic assignments by linear programming.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import sympy as sp
from scipy.optimize import linprog, minimize

from compute.routes import Route


def direction(angle, outcome):
    """n(a, x) = x (sin a, 0, cos a); sympy or numpy by the angle."""
    trig = (sp.sin, sp.cos) if isinstance(angle, sp.Basic) else (math.sin, math.cos)
    return [outcome * trig[0](angle), 0, outcome * trig[1](angle)]


def pair_weight(x, y, a, b, matrix):
    """w(x, y | a, b) = (1 + n(a, x) . T n(b, y))/4 for a diagonal T."""
    na, nb = direction(a, x), direction(b, y)
    return (1 + sum(na[i] * matrix[i] * nb[i] for i in range(3))) / 4


def weight_correlation(a, b, t):
    """E(a, b) = sum_(x, y) x y w(x, y | a, b)."""
    return sum(x * y * pair_weight(x, y, a, b, t) for x in (1, -1) for y in (1, -1))


def chsh_combination(e00, e01, e10, e11):
    """CHSH's combination of four correlations, S = E00 + E01 + E10 - E11 (Clauser and others 1969)."""
    return e00 + e01 + e10 - e11


def two_ended_weight_sums() -> dict:
    """The check, symbolic in the settings and the correlation matrix: the weight's total, each marginal, the
    correlation against T_xx sin a sin b + T_zz cos a cos b, and the singlet's against -cos(a - b)."""
    a, b, txx, tyy, tzz = sp.symbols("a b T_xx T_yy T_zz", real=True)
    t = (txx, tyy, tzz)
    total = sp.simplify(sum(pair_weight(x, y, a, b, t) for x in (1, -1) for y in (1, -1)))
    marginal_a = [sp.simplify(sum(pair_weight(x, y, a, b, t) for y in (1, -1))) for x in (1, -1)]
    marginal_b = [sp.simplify(sum(pair_weight(x, y, a, b, t) for x in (1, -1))) for y in (1, -1)]
    general = sp.simplify(weight_correlation(a, b, t) - (txx * sp.sin(a) * sp.sin(b) + tzz * sp.cos(a) * sp.cos(b)))
    singlet = sp.simplify(weight_correlation(a, b, (-1, -1, -1)) + sp.cos(a - b))
    return {"total": float(total), "marginals": [float(m) for m in marginal_a + marginal_b],
            "correlation_left": float(general != 0), "singlet_left": float(singlet != 0)}


def two_ended_weight_sums_on_settings(draws=200, seed=11) -> dict:
    """The second route, numeric: the same at random settings and correlation matrices, each sum's largest departure
    from its value, and the correlations' from their closed forms."""
    rng = np.random.default_rng(seed)
    totals, marginals, general, singlet = [], [[], [], [], []], 0.0, 0.0
    for _ in range(draws):
        a, b = rng.uniform(-math.pi, math.pi, 2)
        t = tuple(rng.uniform(-1, 1, 3))
        totals.append(sum(pair_weight(x, y, a, b, t) for x in (1, -1) for y in (1, -1)))
        for i, x in enumerate((1, -1)):
            marginals[i].append(sum(pair_weight(x, y, a, b, t) for y in (1, -1)))
            marginals[2 + i].append(sum(pair_weight(y, x, a, b, t) for y in (1, -1)))
        general = max(general, abs(weight_correlation(a, b, t) - (t[0] * math.sin(a) * math.sin(b) + t[2] * math.cos(a) * math.cos(b))))
        singlet = max(singlet, abs(weight_correlation(a, b, (-1, -1, -1)) + math.cos(a - b)))
    worst = lambda values, target: max(values, key=lambda v: abs(v - target))
    return {"total": worst(totals, 1.0), "marginals": [worst(m, 0.5) for m in marginals],
            "correlation_left": float(general > 1e-12), "singlet_left": float(singlet > 1e-12)}


def deterministic_values():
    """S over the sixteen deterministic assignments of outcomes +-1 to the four settings, A0 A1 for one wing and B0 B1
    for the other, each 2 or -2, so every mixture of them stays at or below 2 (Clauser and others 1969)."""
    return [chsh_combination(a0 * b0, a0 * b1, a1 * b0, a1 * b1) for a0, a1, b0, b1 in itertools.product((1, -1), repeat=4)]


def entangled_correlations() -> dict:
    """The check: the singlet weight's S at a = 0, pi/2 and b = pi/4, -pi/4, symbolically, and the largest |S| over
    the deterministic assignments, which bounds every mixture of them."""
    singlet = (-1, -1, -1)
    angles_a, angles_b = (0, sp.pi / 2), (sp.pi / 4, -sp.pi / 4)
    e = [[weight_correlation(sp.Integer(0) + x, sp.Integer(0) + y, singlet) for y in angles_b] for x in angles_a]
    s = sp.nsimplify(sp.simplify(-chsh_combination(e[0][0], e[0][1], e[1][0], e[1][1])))
    values = deterministic_values()
    return {"two_ended_s": float(abs(s)), "two_ended_s_over_root_two": float(sp.simplify(abs(s) / sp.sqrt(2))),
            "independent_settings_bound": float(max(abs(v) for v in values)),
            "assignments_reaching_two": float(sum(v == 2 for v in values))}


def entangled_correlations_by_optimization(starts=16, seed=3) -> dict:
    """The second route: the largest S of the singlet's weight over all four settings by numerical maximization from
    random starts, and the largest S over every mixture of local deterministic assignments by linear programming over
    the mixture's sixteen weights; the count of assignments reaching 2 from the program's vertices."""
    rng = np.random.default_rng(seed)
    singlet = (-1, -1, -1)

    def negative_s(angles):
        a0, a1, b0, b1 = angles
        return -abs(chsh_combination(weight_correlation(a0, b0, singlet), weight_correlation(a0, b1, singlet),
                         weight_correlation(a1, b0, singlet), weight_correlation(a1, b1, singlet)))
    best = max(-minimize(negative_s, rng.uniform(-math.pi, math.pi, 4), method="BFGS", options={"gtol": 1e-12}).fun
               for _ in range(starts))
    values = np.array(deterministic_values(), dtype=float)
    program = linprog(-values, A_eq=np.ones((1, values.size)), b_eq=[1.0], bounds=[(0, 1)] * values.size, method="highs")
    reaching = sum(1 for v in values if abs(v - (-program.fun)) < 1e-12)
    return {"two_ended_s": best, "two_ended_s_over_root_two": best / math.sqrt(2),
            "independent_settings_bound": -program.fun, "assignments_reaching_two": float(reaching)}


# --- the field equations' mirror: the doubled state under each conjugation ----------------------------------------
# The field equations read each cut with its mirror: the far side holds the near side's state with its time flow
# reversed and its charges and chirality conjugated, the doubled state |rho^(1/2)> = sum_i sqrt(p_i) |i> (x) J|i>,
# J antiunitary, an expectation its overlap with itself, every conserved charge balanced by its mirror's,
# (Q (x) 1 - 1 (x) J Q J^-1)|rho^(1/2)> = 0. For a two-level system the conjugations the premises admit are carried:
# the transpose, J = K the complex conjugation in a fixed basis, as the charge balance (Q (x) 1 - 1 (x) Q^T) writes it;
# time reversal, J = -i sigma_y K, which reverses a spin and squares to -1 (Wigner's time reversal, Wigner 1931, as
# stated in a monograph on time reversal; Roberts 2022, Proposition 3.5); and time reversal after a half-turn about
# the cut's normal (taken along x), J = -i sigma_z K, which keeps the cut's plane and reflects across it.

PAULI = (np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], dtype=complex))
CONJUGATIONS = {"transpose": np.eye(2, dtype=complex), "time_reversal": -1j * PAULI[1], "reflection": -1j * PAULI[2]}
HALF = np.eye(2, dtype=complex) / 2


def antiunitary(unitary_part, vector):
    """J v = U conj(v), an antiunitary map: a unitary after the complex conjugation in the fixed basis."""
    return unitary_part @ np.conj(vector)


def doubled_state(rho, unitary_part):
    """|rho^(1/2)> = sum_i sqrt(p_i) |e_i> (x) J|e_i> over rho's eigenvectors, the thermofield double's form
    (Takahashi and Umezawa 1975)."""
    values, vectors = np.linalg.eigh(rho)
    return sum(math.sqrt(max(p, 0.0)) * np.kron(vectors[:, i], antiunitary(unitary_part, vectors[:, i]))
               for i, p in enumerate(values))


def mirrored_charge(charge, unitary_part):
    """The mirror's charge, J Q J^-1 = U conj(Q) U^-1."""
    return unitary_part @ np.conj(charge) @ np.linalg.inv(unitary_part)


def pair_correlation_matrix(state):
    """T_ij = <sigma_i (x) sigma_j> in the state."""
    return np.array([[float(np.real(np.vdot(state, np.kron(a, b) @ state))) for b in PAULI] for a in PAULI])


def plane_correlation(matrix, a, b):
    """E(a, b) = n(a) . T n(b) for the directions (sin, 0, cos) in the x-z plane."""
    na, nb = np.array([math.sin(a), 0.0, math.cos(a)]), np.array([math.sin(b), 0.0, math.cos(b)])
    return float(na @ matrix @ nb)


SAMPLED_SETTINGS = ((0.3, 1.1), (-0.8, 2.4), (1.7, 0.2), (2.9, -1.3))


def _correlation_reading(matrix):
    """Which closed form E(a, b) follows at the sampled settings: the singlet's -cos(a - b), cos(a - b) or cos(a + b)."""
    forms = {"minus_cos_difference": lambda a, b: -math.cos(a - b), "cos_difference": lambda a, b: math.cos(a - b),
             "cos_sum": lambda a, b: math.cos(a + b)}
    return {name: bool(all(abs(plane_correlation(matrix, a, b) - f(a, b)) < 1e-12 for a, b in SAMPLED_SETTINGS))
            for name, f in forms.items()}


def horodecki_largest_chsh(matrix):
    """The largest CHSH value a two-qubit state reaches over all settings, 2 sqrt(t1^2 + t2^2), t1 and t2 the two
    largest singular values of its correlation matrix T (Horodecki's criterion, Horodecki and others 1995)."""
    singular = np.linalg.svd(matrix, compute_uv=False)
    return float(2 * math.sqrt(singular[0] ** 2 + singular[1] ** 2))


def doubled_states() -> dict:
    """The check, by construction: under each conjugation the doubled state at rho = 1/2, its norm, its marginal on
    the near side against rho, the expectation identity <A (x) 1> = Tr(rho A) on a sample observable, the charge
    balance's residual for the three spin charges, T's diagonal, which closed form E follows, and the largest CHSH
    value, 2 sqrt(t1^2 + t2^2) from T's two largest singular values (Horodecki's criterion); and the bound for settings
    independent of the state, over the deterministic assignments."""
    observable = np.array([[0.3, 0.2 - 0.5j], [0.2 + 0.5j, -0.7]])
    out = {}
    for name, u in CONJUGATIONS.items():
        state = doubled_state(HALF, u)
        near = np.einsum("ij,kj->ik", state.reshape(2, 2), state.reshape(2, 2).conj())
        balance = max(float(np.linalg.norm((np.kron(q, np.eye(2)) - np.kron(np.eye(2), mirrored_charge(q, u))) @ state))
                      for q in PAULI)
        matrix = pair_correlation_matrix(state)
        out[name] = {"norm": float(np.vdot(state, state).real), "marginal_left": float(np.abs(near - HALF).max()),
                     "expectation_left": float(abs(np.vdot(state, np.kron(observable, np.eye(2)) @ state) - np.trace(HALF @ observable))),
                     "balance_left": balance, "correlation_diagonal": [float(x) for x in np.diag(matrix)],
                     **_correlation_reading(matrix), "largest_chsh": horodecki_largest_chsh(matrix)}
    out["independent_settings_bound"] = float(max(abs(v) for v in deterministic_values()))
    return out


def doubled_states_by_balance(starts=16, seed=23) -> dict:
    """The second route: each doubled state found as the common null vector of its three charge balances, unique up
    to phase, scaled to unit norm; its marginal and expectation as the check reads them; T from the state; which closed
    form E follows; the largest CHSH value by numerical maximization over the four settings in three dimensions; and
    the independent-settings bound by the linear program over the local assignments."""
    rng = np.random.default_rng(seed)
    observable = np.array([[0.3, 0.2 - 0.5j], [0.2 + 0.5j, -0.7]])
    out = {}
    for name, u in CONJUGATIONS.items():
        stacked = np.vstack([np.kron(q, np.eye(2)) - np.kron(np.eye(2), mirrored_charge(q, u)) for q in PAULI])
        _, s, vt = np.linalg.svd(stacked)
        state = vt[-1].conj()
        balance = float(s[-1])
        near = np.einsum("ij,kj->ik", state.reshape(2, 2), state.reshape(2, 2).conj())
        matrix = pair_correlation_matrix(state)

        def negative_s(angles):
            a0, a1, b0, b1 = (np.array([math.sin(t) * math.cos(f), math.sin(t) * math.sin(f), math.cos(t)])
                              for t, f in zip(angles[::2], angles[1::2]))
            return -abs(a0 @ matrix @ b0 + a0 @ matrix @ b1 + a1 @ matrix @ b0 - a1 @ matrix @ b1)
        best = max(-minimize(negative_s, rng.uniform(-math.pi, math.pi, 8), method="BFGS", options={"gtol": 1e-12}).fun
                   for _ in range(starts))
        out[name] = {"norm": float(np.vdot(state, state).real), "marginal_left": float(np.abs(near - HALF).max()),
                     "expectation_left": float(abs(np.vdot(state, np.kron(observable, np.eye(2)) @ state) - np.trace(HALF @ observable))),
                     "balance_left": balance, "correlation_diagonal": [float(x) for x in np.diag(matrix)],
                     **_correlation_reading(matrix), "largest_chsh": float(best)}
    values = np.array(deterministic_values(), dtype=float)
    program = linprog(-values, A_eq=np.ones((1, values.size)), b_eq=[1.0], bounds=[(0, 1)] * values.size, method="highs")
    out["independent_settings_bound"] = float(-program.fun)
    return out


def CONFORMS() -> dict:
    """The Bell tests' record: S at most 2 sqrt 2 under the systems' premise, Tsirelson's bound on any quantum state
    (Cirel'son 1980), its value at an ideal singlet, and at most 2 with settings independent of the state."""
    found = entangled_correlations()
    return {"bell-tests.chsh": {"two-ended": {"at_most": found["two_ended_s"], "ideal": True},
                                "independent-settings": {"at_most": found["independent_settings_bound"]}}}


ROUTES = [Route(two_ended_weight_sums, two_ended_weight_sums_on_settings, tolerance=1e-12),
          Route(entangled_correlations, entangled_correlations_by_optimization, tolerance=1e-9),
          Route(doubled_states, doubled_states_by_balance, tolerance=1e-9)]


def NUMBERS() -> list:
    """The bound with settings independent of the state, which §8 prints: S stays at or below it."""
    from compute.numbers import Number

    return [Number("chsh.independent-settings-bound", round(entangled_correlations()["independent_settings_bound"]),
                   "exact")]
