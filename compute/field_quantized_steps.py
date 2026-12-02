r"""The field equations' quantized reading, built in the filtered system's steps with the mirror given: the computed
steps, and both columns' counts.

  - The static reading. Within one level sqrt N is harmonic away from content, so it is the rest state of the
    imaginary-time heat equations -lam d_tau eta = (lam^2/2) lap eta - V eta and lam d_tau eta~ = (lam^2/2) lap eta~ - V eta~
    at V = 0 (Schrödinger 1931; Zambrini 1986), with the mirror supplying the second factor: eta = eta~ = sqrt N, their
    product the lapse N in the density's place. Read with N^(1/4) as each end instead (sqrt N in the density's place), the rest state needs the
    potential V = -(lam^2/8)|grad ln sqrt N|^2, which the premises do not hold; the fixed point's e^(-U/2) needs
    V = (lam^2/8)|grad U|^2, so the static reading holds level by level.
  - Toward that derivation. The two drifts' identities hold for any positive density, so for N: at rest the doubled
    state's drifts are +-(lam/2) grad ln N, the osmotic velocity (Nelson 1966), with no current.
  - Born's rule (Born 1926, as his Nobel lecture states it; Born 1954), in its trace form (Roberts 2022, Eq. (3.19)).
    An expectation is the doubled state's overlap with itself, the thermofield double's form (Takahashi and Umezawa
    1975), <rho^(1/2)| A (x) 1 |rho^(1/2)> = Tr(rho A).
  - Schrodinger's equation. A held particle's Lagrangian in the field equations' metric,
    -m c^2 sqrt(N^2 - 2 g_0i v^i/c - v^2/(c^2 N^2)), gives the potential -m c^2 U and the vector potential m c g_0i,
    so with g_0i = -4 V_i/c^3 moving content enters with the factor -4 m/c^2 on V_i.
  - Dirac in three dimensions. A Weyl spinor (Weyl 1929, as stated in the Stanford Encyclopedia; Bell and Korté 2024,
    §4.5.4) and its chirality-conjugated mirror, sigma.p on one and -sigma.p on the other, coupled by the mass, are
    Dirac's alpha = diag(sigma, -sigma) and beta, which anticommute (Dirac's Nobel lecture, Dirac 1933); with the
    connection entering through the phase alone, (sigma.pi)^2 = pi^2 - q hbar sigma.B, so g = 2 (Dirac 1933), and a
    Pauli term (Pauli 1941, as a later paper attributes it; Merdaci and others 2017) of strength kappa moves it to
    2 (1 + kappa) (Steinmetz and others 2019, Eqs. (1), (2) and (6)): the measured g selects the coupling.
  - Gravity. The transverse-traceless ripples' circular polarizations turn by e^(-+2 i theta) under a rotation by
    theta about the wave's direction: helicity 2.

Each check is symbolic; each second route numeric.
"""
from __future__ import annotations

import math

import numpy as np
import sympy as sp

from compute import inputs
from compute.numbers import Number
from compute.routes import Route

R, RG, LAM = sp.symbols("r r_g lambda", positive=True)


def _radial_laplacian(f):
    return sp.diff(f, R, 2) + 2 / R * sp.diff(f, R)


def rest_state_potential(end):
    """The potential at which an end is the heat equations' rest state, V = (lam^2/2) lap(end)/end, the two
    imaginary-time heat equations of the two-ended diffusion (Schrödinger 1931; Zambrini 1986)."""
    return sp.simplify(LAM ** 2 / 2 * _radial_laplacian(end) / end)


def doubled_static_reading() -> dict:
    """The check, symbolic, for a point source U = r_g/r away from it: one level's end sqrt N = 1 - U/2 is the rest
    state at V = 0 (terms left), its product with its mirror the lapse; the ends N^(1/4) need V over
    lam^2 |grad ln sqrt N|^2 of -1/8; the fixed point's end e^(-U/2) needs V over lam^2 |grad U|^2 of 1/8; and the
    quantum potential within the level, -V, vanishes."""
    depth = RG / R
    level = 1 - depth / 2
    root_lapse = level  # sqrt N for one level
    quarter = sp.sqrt(root_lapse)
    fixed = sp.exp(-depth / 2)
    log_grad = sp.diff(sp.log(root_lapse), R) ** 2
    depth_grad = sp.diff(depth, R) ** 2
    return {"level_rest_state_left": float(rest_state_potential(level) != 0),
            "product_is_the_lapse": bool(sp.simplify(level * level - (1 - depth / 2) ** 2) == 0),
            "quarter_root_potential_ratio": float(sp.simplify(rest_state_potential(quarter) / (LAM ** 2 * log_grad))),
            "fixed_point_potential_ratio": float(sp.simplify(rest_state_potential(fixed) / (LAM ** 2 * depth_grad))),
            "level_quantum_potential": float(-rest_state_potential(level))}


def doubled_static_reading_by_differences(points=6001) -> dict:
    """The second route: each end on a radial grid in units of r_g (lam = 1), its Laplacian by central differences, and
    each potential's ratio read at the grid's middle."""
    r = np.linspace(3.0, 6.0, points)
    h = r[1] - r[0]
    mid = points // 2

    def potential(values):
        lap = (values[2:] - 2 * values[1:-1] + values[:-2]) / h ** 2 + 2 / r[1:-1] * (values[2:] - values[:-2]) / (2 * h)
        return 0.5 * lap / values[1:-1]
    level = 1 - 1 / (2 * r)
    quarter, fixed = np.sqrt(level), np.exp(-1 / (2 * r))
    log_grad = (np.gradient(np.log(level), h)) ** 2
    depth_grad = (1 / r ** 2) ** 2
    v_level, v_quarter, v_fixed = potential(level), potential(quarter), potential(fixed)
    return {"level_rest_state_left": float(np.abs(v_level).max() > 1e-8),
            "product_is_the_lapse": bool(np.allclose(level * level, (1 - 1 / (2 * r)) ** 2, rtol=0, atol=1e-15)),
            "quarter_root_potential_ratio": round(float(v_quarter[mid] / log_grad[mid + 1]), 5),
            "fixed_point_potential_ratio": round(float(v_fixed[mid] / depth_grad[mid + 1]), 5),
            "level_quantum_potential": round(float(-v_level[mid]), 10)}


def doubled_drifts() -> dict:
    """The check, symbolic, for a general positive static density N(r) with ends eta = eta~ = sqrt N: the forward
    drift lam grad ln eta carries N (the Fokker-Planck residual at D = lam/2), the drifts' half difference is the osmotic
    velocity (lam/2) grad ln N (Nelson 1966), and their mean, the current, vanishes; each as terms left. The residual
    is the Fokker-Planck equation's, d_t N = -div(b N) + D lap N, for drift b and diffusion D (Fokker 1914; Planck
    1917, as named in the translation of Schrödinger's paper; Chetrite and others 2021, Eqs. (39) and (42a))."""
    n = sp.Function("N", positive=True)(R)
    end = sp.sqrt(n)
    forward = LAM * sp.diff(sp.log(end), R)
    backward = -forward + LAM * sp.diff(sp.log(n), R)  # the time-reversed drift, -b + 2 D grad ln n at D = lam/2
    carried = sp.simplify(sp.diff(R ** 2 * forward * n, R) / R ** 2 - LAM / 2 * _radial_laplacian(n))
    osmotic = sp.simplify((forward + backward) / 2 - LAM / 2 * sp.diff(sp.log(n), R))
    current = sp.simplify((forward - backward) / 2)
    return {"carried_left": float(carried != 0), "osmotic_left": float(osmotic != 0), "current_left": float(current != 0)}


def doubled_drifts_by_differences(points=2001) -> dict:
    """The second route: the same three residuals on a radial grid for one level's N = (1 - 1/2r)^2 (lam = 1)."""
    r = np.linspace(3.0, 6.0, points)
    h = r[1] - r[0]
    n = (1 - 1 / (2 * r)) ** 2
    forward = np.gradient(np.log(np.sqrt(n)), h)
    backward = -forward + np.gradient(np.log(n), h)
    flux = r ** 2 * forward * n
    carried = np.gradient(flux, h) / r ** 2 - 0.5 * (np.gradient(np.gradient(n, h), h) + 2 / r * np.gradient(n, h))
    osmotic = (forward + backward) / 2 - 0.5 * np.gradient(np.log(n), h)
    current = (forward - backward) / 2
    inner = slice(5, -5)
    return {"carried_left": float(np.abs(carried[inner]).max() > 1e-6), "osmotic_left": float(np.abs(osmotic[inner]).max() > 1e-12),
            "current_left": float(np.abs(current[inner]).max() > 1e-12)}


def doubled_overlap() -> dict:
    """The check, symbolic: for any 2 x 2 complex S with rho = S S^dagger and any A, the doubled state |S> =
    sum_ij S_ij |i>|j> has <S| A (x) 1 |S> = Tr(rho A), as terms left; and its norm is Tr rho: the doubled state of
    the thermofield double (Takahashi and Umezawa 1975). Tr(rho A) is Born's rule (Born 1926, as his Nobel lecture
    states it; Born 1954) in its trace form (Roberts 2022, Eq. (3.19))."""
    s = sp.Matrix(2, 2, sp.symbols("s0:4"))
    a = sp.Matrix(2, 2, sp.symbols("a0:4"))
    vector = sp.Matrix([s[i, j] for i in range(2) for j in range(2)])
    big = sp.kronecker_product(a, sp.eye(2))
    overlap = (vector.H * big * vector)[0, 0]
    rho = s * s.H
    return {"overlap_left": float(sp.expand(overlap - (rho * a).trace()) != 0),
            "norm_left": float(sp.expand((vector.H * vector)[0, 0] - rho.trace()) != 0)}


def doubled_overlap_numerically(seed=29) -> dict:
    """The second route: random densities and observables in two, three and five dimensions, the doubled state built
    from rho's eigenvectors under the complex conjugation, its overlap against Tr(rho A) and its norm against one."""
    rng = np.random.default_rng(seed)
    overlap = norm = 0.0
    for dim in (2, 3, 5):
        x = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        rho = x @ x.conj().T
        rho /= np.trace(rho).real
        a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        values, vectors = np.linalg.eigh(rho)
        state = sum(math.sqrt(max(p, 0.0)) * np.kron(vectors[:, i], vectors[:, i].conj()) for i, p in enumerate(values))
        overlap = max(overlap, abs(np.vdot(state, np.kron(a, np.eye(dim)) @ state) - np.trace(rho @ a)))
        norm = max(norm, abs(np.vdot(state, state) - 1))
    return {"overlap_left": float(overlap > 1e-12), "norm_left": float(norm > 1e-12)}


def held_particle_hamiltonian() -> dict:
    """The check, symbolic: a held particle's Lagrangian in the field equations' metric, expanded in the
    post-Newtonian orders (U and v^2/c^2 of one order, g_0i of one and a half), its potential's coefficient on U over
    m c^2 and its coefficient on g_0i v^i over m c; with g_0i = -4 V_i/c^3, the factor on V_i v^i over m/c^2."""
    m, c, eps = sp.symbols("m c epsilon", positive=True)
    u = sp.Symbol("U")
    v = sp.symbols("v1:4")
    g = sp.symbols("g1:4")
    lapse = sp.exp(-eps ** 2 * u)
    speed2 = sum((eps * vi) ** 2 for vi in v)
    shift = sum(eps ** 3 * gi * eps * vi for gi, vi in zip(g, v))
    lagrangian = -m * c ** 2 * sp.sqrt(lapse ** 2 - 2 * shift / c - speed2 / (c ** 2 * lapse ** 2))
    series = sp.expand(sp.series(lagrangian, eps, 0, 5).removeO())
    potential = sp.simplify(series.coeff(eps, 2).coeff(u) / (m * c ** 2))
    vector = sp.simplify(series.coeff(eps, 4).coeff(g[0]).coeff(v[0]) / (m * c))
    big_v = sp.Symbol("V1")
    factor = sp.simplify(vector * m * c * (-4 * big_v / c ** 3) / (m / c ** 2) / big_v)
    return {"potential_over_rest_energy": float(-potential), "vector_coupling_over_m_c": float(vector),  # V = -potential m c^2 U
            "factor_on_moving_content": float(factor)}


def held_particle_hamiltonian_by_hamilton_jacobi() -> dict:
    """The second route: the mass shell g^mn p_m p_n = -m^2 c^2 of the same metric solved for the energy at sample
    momenta, potentials and shifts numerically (c = m = 1), the energy less the rest fitted against
    (p - A)^2/2 - U to read U's coefficient and A = g."""
    rng = np.random.default_rng(31)
    potentials, couplings = [], []
    for _ in range(6):
        u, g = 1e-5 * rng.uniform(0.5, 1.5), 1e-6 * rng.normal(size=3)
        lapse = math.exp(-u)
        metric = np.diag([-lapse ** 2, 1 / lapse ** 2, 1 / lapse ** 2, 1 / lapse ** 2])
        metric[0, 1:] = metric[1:, 0] = g
        inverse = np.linalg.inv(metric)
        p = 1e-3 * rng.normal(size=3)

        def energy(p_space):
            # g^00 E^2 - 2 E g^0i p_i + g^ij p_i p_j = -1 with p_0 = -E
            a = inverse[0, 0]
            b = -2 * inverse[0, 1:] @ p_space
            cc = p_space @ inverse[1:, 1:] @ p_space + 1
            return (-b - math.sqrt(b * b - 4 * a * cc)) / (2 * a)
        e0 = energy(np.zeros(3)) - 1  # the energy of a particle at rest, less the rest energy: -U to first order
        potentials.append(e0 / u)  # V = -m c^2 U, so the energy at rest less the rest energy over U is -1
        step = 1e-4
        gradient = np.array([(energy(step * k) - energy(-step * k)) / (2 * step) for k in np.eye(3)])
        couplings.append(float(np.median(-gradient / g)))  # dE/dp at p = 0 is -A = -g
    return {"potential_over_rest_energy": round(float(np.mean(potentials)), 4),
            "vector_coupling_over_m_c": round(float(np.median(couplings)), 4),
            "factor_on_moving_content": -4.0 * round(float(np.median(couplings)), 4)}


SIGMA = (sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]]))


def mirror_dirac() -> dict:
    """The check, symbolic: alpha_i = diag(sigma_i, -sigma_i), the near chirality with sigma.p and its mirror with
    -sigma.p, and beta exchanging them: the anticommutators {alpha_i, alpha_j} = 2 delta_ij, {alpha_i, beta} = 0,
    beta^2 = 1 as terms left, Dirac's conditions (Dirac 1933); H^2 = (p^2 + m^2) for H = alpha.p + beta m; the Pauli
    product (sigma.a)(sigma.b) = a.b + i sigma.(a x b); and with [pi_x, pi_y] = i q hbar B the spin term of
    (sigma.pi)^2/2m, read as -g (q/2m) S.B with S = hbar sigma/2, giving g (Dirac 1933); a Pauli term of strength
    kappa adding 2 kappa to it (Pauli 1941; Steinmetz and others 2019, Eqs. (2) and (6))."""
    zero = sp.zeros(2, 2)
    alpha = [sp.Matrix(sp.BlockMatrix([[s, zero], [zero, -s]])) for s in SIGMA]
    beta = sp.Matrix(sp.BlockMatrix([[zero, sp.eye(2)], [sp.eye(2), zero]]))
    left = sum((alpha[i] * alpha[j] + alpha[j] * alpha[i] - (2 if i == j else 0) * sp.eye(4)) != sp.zeros(4, 4)
               for i in range(3) for j in range(3))
    left += sum((a * beta + beta * a) != sp.zeros(4, 4) for a in alpha) + int(beta * beta != sp.eye(4))
    p = sp.symbols("p1:4", real=True)
    m = sp.Symbol("m", positive=True)
    h = sum((alpha[i] * p[i] for i in range(3)), sp.zeros(4, 4)) + beta * m
    square_left = int(sp.simplify(h * h - (sum(x ** 2 for x in p) + m ** 2) * sp.eye(4)) != sp.zeros(4, 4))
    a_, b_ = sp.symbols("a1:4"), sp.symbols("b1:4")
    dot = lambda x: sum((SIGMA[i] * x[i] for i in range(3)), sp.zeros(2, 2))
    cross = [a_[1] * b_[2] - a_[2] * b_[1], a_[2] * b_[0] - a_[0] * b_[2], a_[0] * b_[1] - a_[1] * b_[0]]
    pauli_left = int(sp.expand(dot(a_) * dot(b_) - sum(x * y for x, y in zip(a_, b_)) * sp.eye(2) - sp.I * dot(cross)) != sp.zeros(2, 2))
    q, hbar, field, kappa = sp.symbols("q hbar B kappa", positive=True)
    # (sigma.pi)^2 - pi^2 = i sigma_z [pi_x, pi_y] for a field along z, since sigma_x sigma_y = i sigma_z
    spin_term = (sp.I * SIGMA[2] * (sp.I * q * hbar * field)) / (2 * m)
    g_value = sp.simplify(-spin_term[0, 0] / (q / (2 * m) * hbar / 2 * field))
    pauli = -kappa * q * hbar / (2 * m) * SIGMA[2] * field
    g_with = sp.simplify(-(spin_term + pauli)[0, 0] / (q / (2 * m) * hbar / 2 * field))
    return {"anticommutators_left": float(left), "square_left": float(square_left), "pauli_product_left": float(pauli_left),
            "minimal_coupling_g": float(g_value), "pauli_term_shift": float(sp.simplify((g_with - g_value) / kappa))}


def mirror_dirac_numerically(levels=40, seed=37) -> dict:
    """The second route: the anticommutators and the square checked on random momenta; the Pauli product on random
    vectors; and g from the squared operator in a uniform field on a truncated oscillator basis (hbar = q = B = m = 1),
    pi_x = (a + a^dagger)/sqrt 2, pi_y = -i (a - a^dagger)/sqrt 2: the spin splitting of (sigma.pi)^2/2 on the lowest
    states over the splitting S.B/(2m) would give at g = 1."""
    rng = np.random.default_rng(seed)
    s = [np.array(x, dtype=complex) for x in SIGMA]
    zero = np.zeros((2, 2))
    alpha = [np.block([[x, zero], [zero, -x]]) for x in s]
    beta = np.block([[zero, np.eye(2)], [np.eye(2), zero]])
    left = 0.0
    for _ in range(5):
        p, m = rng.normal(size=3), rng.uniform(0.5, 2.0)
        h = sum(alpha[i] * p[i] for i in range(3)) + beta * m
        left = max(left, np.abs(h @ h - (p @ p + m * m) * np.eye(4)).max())
    anti = max(np.abs(alpha[i] @ alpha[j] + alpha[j] @ alpha[i] - 2 * (i == j) * np.eye(4)).max() for i in range(3) for j in range(3))
    anti = max(anti, max(np.abs(a @ beta + beta @ a).max() for a in alpha), np.abs(beta @ beta - np.eye(4)).max())
    a_, b_ = rng.normal(size=3), rng.normal(size=3)
    dot = lambda x: sum(s[i] * x[i] for i in range(3))
    pauli = np.abs(dot(a_) @ dot(b_) - (a_ @ b_) * np.eye(2) - 1j * dot(np.cross(a_, b_))).max()
    lower = np.diag(np.sqrt(np.arange(1, levels)), 1).astype(complex)
    pix, piy = (lower + lower.conj().T) / math.sqrt(2), -1j * (lower - lower.conj().T) / math.sqrt(2)
    square = np.kron(s[0], pix) + np.kron(s[1], piy)
    h = square @ square / 2
    kinetic = np.kron(np.eye(2), (pix @ pix + piy @ piy) / 2)
    def spin_splitting_g(operator):
        spin = (operator - kinetic)[np.ix_([0, levels], [0, levels])]  # spin up and down on the lowest oscillator state
        return float(np.real(spin[1, 1] - spin[0, 0])) / 0.5  # the splitting over the one g = 1 would give
    kappa = 0.3
    with_pauli = h + np.kron(-kappa * s[2] / 2, np.eye(levels))  # a Pauli term -kappa (q hbar/2m) sigma.B
    return {"anticommutators_left": float(anti > 1e-12), "square_left": float(left > 1e-12), "pauli_product_left": float(pauli > 1e-12),
            "minimal_coupling_g": round(spin_splitting_g(h), 10), "pauli_term_shift": round((spin_splitting_g(with_pauli) - spin_splitting_g(h)) / kappa, 10)}


def ripple_helicity() -> dict:
    """The check, symbolic: for a wave along z, the circular transverse-traceless polarizations
    e_+- = (x +- i y)(x +- i y)/2 under a rotation by theta about z turn as e^(-+2 i theta) e_+-; the helicity read from
    the phase per unit angle, and both transverse and traceless."""
    theta = sp.Symbol("theta", real=True)
    rotation = sp.Matrix([[sp.cos(theta), -sp.sin(theta), 0], [sp.sin(theta), sp.cos(theta), 0], [0, 0, 1]])
    found = []
    for sign in (1, -1):
        e = sp.Matrix([1, sign * sp.I, 0])
        pol = e * e.T / 2
        turned = sp.simplify(rotation * pol * rotation.T)
        ratio = sp.simplify(turned[0, 0] / pol[0, 0])
        found.append(sp.simplify(sp.I * sp.diff(sp.log(ratio), theta)))
    e = sp.Matrix([1, sp.I, 0])
    pol = e * e.T / 2
    return {"helicities": [float(x) for x in found], "traceless": bool(sp.simplify(pol.trace()) == 0),
            "transverse": bool(pol * sp.Matrix([0, 0, 1]) == sp.zeros(3, 1))}


def ripple_helicity_numerically(angle=0.731) -> dict:
    """The second route: the rotation by an angle about z acting on the transverse-traceless subspace (a 2 x 2 action
    on the plus and cross polarizations), its eigenvalues e^(+-i h angle) read for h."""
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    plus = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]]) / math.sqrt(2)
    cross = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]]) / math.sqrt(2)
    basis = [plus, cross]
    action = np.array([[np.sum(b * (rotation @ a @ rotation.T)) for a in basis] for b in basis])
    phases = sorted(np.angle(np.linalg.eigvals(action)) / angle)
    return {"helicities": [round(float(x), 12) for x in sorted(phases, reverse=True)],
            "traceless": bool(abs(np.trace(plus)) < 1e-15), "transverse": bool(np.allclose(plus @ np.array([0, 0, 1.0]), 0))}


def column_counts() -> dict:
    """Each column's count of steps by category, from compute/inputs/quantized_rows.toml."""
    rows = inputs("quantized_rows")
    out = {}
    for column in ("filtered", "field"):
        graded = rows[column]
        if len(graded) != len(rows["steps"]) or not set(graded) <= set(rows["categories"]):
            raise ValueError(f"the {column} column's grades do not match the steps and categories")
        out[column] = {k: graded.count(k) for k in rows["categories"]}
    return out


def CONFORMS() -> dict:
    """The electron's record: g/2 at minimal coupling, 1, which the measured g departs from, and the Pauli term's
    strength, g/2 = 1 + kappa, which it selects."""
    found = mirror_dirac()
    return {"electron.magnetic-moment": {"minimal-coupling": found["minimal_coupling_g"] / 2,
                                         "pauli-term": {"selects": "the Pauli term's strength"}}}


ROUTES = [Route(doubled_static_reading, doubled_static_reading_by_differences, tolerance=1e-5),
          Route(doubled_drifts, doubled_drifts_by_differences, tolerance=0.0),
          Route(doubled_overlap, doubled_overlap_numerically, tolerance=0.0),
          Route(held_particle_hamiltonian, held_particle_hamiltonian_by_hamilton_jacobi, tolerance=1e-3),
          Route(mirror_dirac, mirror_dirac_numerically, tolerance=1e-8),
          Route(ripple_helicity, ripple_helicity_numerically, tolerance=1e-10)]


def resting_on(step: str, edges: dict) -> set[str]:
    """The steps a step rests on, directly or through the steps they rest on."""
    found, todo = set(), list(edges.get(step, []))
    while todo:
        used = todo.pop()
        if used not in found:
            found.add(used)
            todo += edges.get(used, [])
    return found


def read_on_static_reading() -> int:
    """The filtered system's steps read off that rest on the static reading, directly or through the rows above,
    whose derivation is held open, from compute/inputs/quantized_rows.toml's grades and rests-on."""
    rows = inputs("quantized_rows")
    edges = rows["rests_on"]
    unknown = {s for k, v in edges.items() for s in [k, *v]} - set(rows["steps"])
    if unknown:
        raise ValueError(f"compute/inputs/quantized_rows.toml: rests-on names no step {sorted(unknown)}")
    return sum(1 for step, grade in zip(rows["steps"], rows["filtered"])
               if grade == "read" and "static reading" in resting_on(step, edges))


def NUMBERS() -> list[Number]:
    """Both columns' counts of steps by category, the count of steps, and the filtered system's steps read off that
    rest on the static reading."""
    counts = column_counts()
    out = [Number(f"quantized.{column}.{category}", value, "exact") for column, found in counts.items()
           for category, value in found.items()]
    return out + [Number("quantized.steps", len(inputs("quantized_rows")["steps"]), "exact"),
                  Number("quantized.filtered.read-on-static-reading", read_on_static_reading(), "exact")]
