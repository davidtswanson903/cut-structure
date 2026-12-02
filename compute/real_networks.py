r"""Real numbers and networks: the complex unit read as one quarter turn for the whole, against one per source.

The static reading's complex numbers can be read on a real pair: a density matrix as
rho~ = Re rho (x) I/2 + Im rho (x) J/2 and an operator as O~ = Re O (x) I + Im O (x) J, with J = [[0, -1], [1, 0]] the
quarter turn, J^2 = -1. Then Tr(rho~ O~) = Tr(rho O), and the reading of a product is the product of the readings, so
real numbers reproduce every probability, provided one J serves the whole (McKague and others 2009).

The entanglement-swapping network (Renou and others 2021) shows what rests on that proviso. Two sources each share the pair phi+ between a wing
and the middle party; the middle party makes a Bell-state measurement, y = 0 to 3 projecting on phi+, phi-, psi- and
psi+; one wing measures sigma_X, sigma_Y, sigma_Z and the other (X + Y), (X - Y), (Y + Z), (Y - Z), (X + Z), (X - Z),
each over sqrt 2. With S_xz,y = <A_x (x) M_y (x) C_z> and p_y = <I (x) M_y (x) I>, the witness of the tests of quantum
theory over the real numbers, in the statement the network test's record gives it (records/network-tests.witness.yaml),
    T_y = s1 s2 (S11 + S12) - s1 (S21 - S22) + s1 s2 (S15 + S16) + s2 (S35 - S36) - s1 (S23 + S24) + s2 (S33 - S34),
with s1 = (-1)^y1 and s2 = (-1)^y2 for y = y2 y1 in binary, is W = (1/5) sum_y T_y - (4/5) sum_y p_y, and the game's
score with a complete Bell-state measurement is sum_y T_y. Complex quantum theory, with the sources composed as a
Kronecker product, gives W = (6 sqrt 2 - 4)/5 and the score 6 sqrt 2; so does the real pair with one J for the whole.
With each source carrying its own J, a lone J has no mean, the correlations along Y vanish, and W falls to
(4 sqrt 2 - 4)/5 and the score to 4 sqrt 2.

The check contracts the whole network's state and operators under each reading. The second route uses entanglement
swapping instead: the middle party's outcome y, at probability 1/4, leaves the wings in the Bell state it projects on,
whose correlations are read off its Pauli table (phi+: XX = 1, YY = -1, ZZ = 1, and so on); with one J per source the
Y terms of each wing's observable are dropped.
"""
from __future__ import annotations

import math

import numpy as np

from compute.routes import Route

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.array([[1, 0], [0, -1]], dtype=complex)
J = np.array([[0.0, -1.0], [1.0, 0.0]])
BELL = {"phi+": (1, 0, 0, 1), "phi-": (1, 0, 0, -1), "psi-": (0, 1, -1, 0), "psi+": (0, 1, 1, 0)}
MIDDLE_ORDER = ("phi+", "phi-", "psi-", "psi+")


def bell_state_projector(kind):
    """The projector on a Bell state of two spins, the first the slower index."""
    v = np.array(BELL[kind], dtype=complex) / math.sqrt(2)
    return np.outer(v, v.conj())


def wing_measurements(y_terms=1.0):
    """The wings' observables: sigma_X, sigma_Y, sigma_Z for the first, and the six combinations over sqrt 2 for the
    second; `y_terms` scales every sigma_Y they hold (zero drops it)."""
    y = y_terms * Y
    r = math.sqrt(2)
    return [X, y, Z], [(X + y) / r, (X - y) / r, (y + Z) / r, (y - Z) / r, (X + Z) / r, (X - Z) / r]


def state_on_real_pair(rho):
    """A density matrix read on the real pair with one J: Re rho (x) I/2 + Im rho (x) J/2 (McKague and others
    2009)."""
    return np.kron(rho.real, np.eye(2) / 2) + np.kron(rho.imag, J / 2)


def operator_on_real_pair(operator):
    """An operator read on the real pair with one J: Re O (x) I + Im O (x) J (McKague and others 2009)."""
    return np.kron(operator.real, np.eye(2)) + np.kron(operator.imag, J)


def _reorder(matrix, dims, order):
    """A matrix on a product of spaces with its factors permuted to `order`."""
    n = len(dims)
    size = int(np.prod(dims))
    return matrix.reshape(dims + dims).transpose(list(order) + [n + i for i in order]).reshape(size, size)


def network_correlators(reading: str):
    """S[x][y][z] = <A_x (x) M_y (x) C_z> and p[y] = <I (x) M_y (x) I> over the four spins (A, B1, B2, C), each source
    phi+ on (A, B1) and (B2, C), under a reading: 'complex' (Kronecker products of complex matrices), 'one turn' (the
    whole's state and operators read on one real pair) or 'turn per source' (each source on its own real pair, the
    factors ordered (A, f1, B1, B2, C, f2))."""
    source = bell_state_projector("phi+")
    alice, charlie = wing_measurements()
    middle = [bell_state_projector(k) for k in MIDDLE_ORDER]
    if reading == "complex":
        state = np.kron(source, source)
        expect = lambda a, m, c: np.trace(state @ np.kron(np.kron(a, m), c)).real
    elif reading == "one turn":
        state = state_on_real_pair(np.kron(source, source))
        expect = lambda a, m, c: np.trace(state @ operator_on_real_pair(np.kron(np.kron(a, m), c)))
    else:
        first = _reorder(state_on_real_pair(source), [2, 2, 2], [0, 2, 1])  # (A, B1, f1) to (A, f1, B1)
        state = np.kron(first, state_on_real_pair(source))                    # (A, f1, B1, B2, C, f2)
        expect = lambda a, m, c: np.trace(state @ np.kron(np.kron(operator_on_real_pair(a), m.real), operator_on_real_pair(c)))
    s = np.array([[[expect(a, m, c) for c in charlie] for m in middle] for a in alice])
    p = np.array([expect(I2, m, I2) for m in middle])
    return s, p


def network_witness_terms(s):
    """T_y for y = 0 to 3, with S_xz numbered from one: CHSH's combination for each of the middle party's outcomes
    in the network that separates real from complex quantum theory (Renou and others 2021)."""
    out = []
    for y in range(4):
        s1, s2 = (-1) ** (y % 2), (-1) ** (y // 2)
        at = lambda x, z: s[x - 1, y, z - 1]
        out.append(s1 * s2 * (at(1, 1) + at(1, 2)) - s1 * (at(2, 1) - at(2, 2)) + s1 * s2 * (at(1, 5) + at(1, 6))
                   + s2 * (at(3, 5) - at(3, 6)) - s1 * (at(2, 3) + at(2, 4)) + s2 * (at(3, 3) - at(3, 4)))
    return np.array(out)


def witness(s, p):
    """W = (1/5) sum_y T_y - (4/5) sum_y p_y."""
    return float(network_witness_terms(s).sum() / 5 - 4 * p.sum() / 5)


def score(s):
    """The game's score with a complete Bell-state measurement, sum_y T_y (Renou and others 2021)."""
    return float(network_witness_terms(s).sum())


def _readings(correlators) -> dict:
    out = {}
    for name, label in (("complex", "complex"), ("one turn", "one_turn"), ("turn per source", "turn_per_source")):
        s, p = correlators(name)
        out[f"{label}_witness"], out[f"{label}_score"] = witness(s, p), score(s)
    s0, p0 = correlators("complex")
    s1, p1 = correlators("one turn")
    out["one_turn_against_complex"] = float(max(np.abs(s1 - s0).max(), np.abs(p1 - p0).max()))
    return out


def one_turn_identity_by_draws(draws=40, seed=23) -> float:
    """The real pair's reading with one J, tested on random states and operators in two, four and sixteen
    dimensions: the largest departure among Tr(rho~ O~) - Tr(rho O), the reading of a product against the product of
    the readings, rho~'s asymmetry, and rho~'s spectrum against rho's halved and taken twice."""
    rng = np.random.default_rng(seed)
    worst = float(np.abs(J @ J + np.eye(2)).max())
    for dim in (2, 4, 16):
        for _ in range(draws):
            g = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
            rho = g @ g.conj().T
            rho /= np.trace(rho).real
            a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
            b = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
            observable = a + a.conj().T
            state = state_on_real_pair(rho)
            worst = max(worst, abs(np.trace(state @ operator_on_real_pair(observable)) - np.trace(rho @ observable).real),
                        float(np.abs(operator_on_real_pair(a @ b) - operator_on_real_pair(a) @ operator_on_real_pair(b)).max()),
                        float(np.abs(state - state.T).max()),
                        float(np.abs(np.sort(np.linalg.eigvalsh(state)) - np.sort(np.repeat(np.linalg.eigvalsh(rho), 2) / 2)).max()))
    return worst


def one_turn_identity_symbolically(dim=2) -> float:
    """The same identities for general complex matrices of one dimension, symbolically: rho and O with independent
    real and imaginary parts; the terms left in Tr(rho~ O~) - Re Tr(rho O) and in the product's reading."""
    import sympy as sp
    def general(name):
        re_ = sp.Matrix(dim, dim, lambda i, j: sp.Symbol(f"{name}r{i}{j}", real=True))
        im_ = sp.Matrix(dim, dim, lambda i, j: sp.Symbol(f"{name}i{j}{i}", real=True))
        return re_, im_
    turn = sp.Matrix(J.astype(int))
    eye = sp.eye(2)
    kron = lambda x, y: sp.kronecker_product(x, y)
    rr, ri = general("p")
    orr, ori = general("o")
    ar, ai = general("a")
    br, bi = general("b")
    state = kron(rr, eye) / 2 + kron(ri, turn) / 2
    trace = sp.expand((state * (kron(orr, eye) + kron(ori, turn))).trace() - (rr * orr - ri * ori).trace())
    product = (kron(ar * br - ai * bi, eye) + kron(ar * bi + ai * br, turn)
               - (kron(ar, eye) + kron(ai, turn)) * (kron(br, eye) + kron(bi, turn)))
    left = (trace != 0) + sum(1 for x in sp.expand(product) if x != 0)
    return float(left)


def network_readings() -> dict:
    """The check: the witness and the score under complex quantum theory, the real pair with one turn for the whole,
    and the real pair with a turn per source, from the whole network contracted; the one-turn reading's largest
    departure from the complex one; and the one-turn identities' largest departure over random states and operators,
    below roundoff."""
    return {**_readings(network_correlators), "one_turn_identities": float(one_turn_identity_by_draws() < 1e-12)}


PAULI_TABLE = {"phi+": (1, -1, 1), "phi-": (-1, 1, 1), "psi+": (1, 1, -1), "psi-": (-1, -1, -1)}


def swapped_correlators(reading: str):
    """The second route's correlators: the middle party's outcome y at probability 1/4 leaves the wings in the Bell
    state it projects on (entanglement swapping, Żukowski and others 1993), so S_xz,y = (1/4) <A_x (x) C_z> in that state, read off the state's Pauli table; with a turn
    per source, the Y terms of both wings' observables dropped."""
    y_terms = 0.0 if reading == "turn per source" else 1.0
    alice, charlie = wing_measurements(y_terms)
    paulis = (X, Y, Z)

    def components(op):
        return [np.trace(op @ q).real / 2 for q in paulis]
    s = np.zeros((3, 4, 6))
    for y, kind in enumerate(MIDDLE_ORDER):
        table = PAULI_TABLE[kind]
        for i, a in enumerate(alice):
            for j, c in enumerate(charlie):
                ca, cc = components(a), components(c)
                s[i, y, j] = 0.25 * sum(ca[k] * cc[k] * table[k] for k in range(3))
    return s, np.full(4, 0.25)


def network_readings_by_bell_states() -> dict:
    """The second route, by entanglement swapping and the Bell states' Pauli tables, and the one-turn identities
    symbolically for general matrices."""
    return {**_readings(swapped_correlators), "one_turn_identities": float(one_turn_identity_symbolically() == 0)}


ROUTES = [Route(network_readings, network_readings_by_bell_states, tolerance=1e-12)]


def CONFORMS() -> dict:
    """The network tests' records: the witness and the score at most complex quantum theory's, their values at ideal
    sources, under one quarter turn for the whole; and their values under a turn per source, at the same settings."""
    found = network_readings()
    return {"network-tests.witness": {"one-turn": {"at_most": found["one_turn_witness"], "ideal": True},
                                      "turn-per-source": found["turn_per_source_witness"]},
            "network-tests.game-score": {"one-turn": {"at_most": found["one_turn_score"], "ideal": True},
                                         "turn-per-source": found["turn_per_source_score"]}}
