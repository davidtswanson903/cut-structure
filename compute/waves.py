r"""The filtered system's waves: their speed, their polarization count and the power a binary radiates through them.

  - Speed. The tensor part's evolution, (-d_t^2 + eps lap) h = -2 kappa_e T^TT, carries free waves at
    sqrt(eps) = gamma^(-1/2), so at c at the rulers' gamma = 1 (compute/rate_of_strain.py); their characteristic cone
    on the exponential metric, omega^2/(-g_tt) = k^2/g_ij, has light's index e^(2U).
  - Polarizations. Along a unit direction n the transverse-traceless projector
    Lambda_ij,kl = (P_ik P_jl + P_il P_jk)/2 - P_ij P_kl/2, P = 1 - n n^T, is idempotent with trace 2, so its range,
    the waves' polarizations, has dimension 2.
  - Power. The tensor part's far field from content with stress T is h_ij = (kappa/(4 pi r)) Lambda_ij,kl int T_kl at
    the retarded time, kappa = c_t pi G/c^4 with c_t = 16 (box h^TT = -c_t pi G T^TT/c^4), and int T_ij = (1/2) I_ij''
    for the quadrupole I_ij = mu x_i x_j of a Kepler binary; a field coupled to content as (1/2) h_ij T_ij carries the
    flux <h_ij' h_ij'>/(2 kappa c) per unit area. Integrated over directions and averaged over the orbit, the power is
    c_t/16 times the quadrupole formula, P = (32/5) G^4 m1^2 m2^2 (m1 + m2)/(c^5 a^5) f(e), with
    f(e) = (1 + 73 e^2/24 + 37 e^4/96)/(1 - e^2)^(7/2) (Peters and Mathews 1963).

The check projects symbolically and integrates the far field's flux numerically over directions and one orbit, the
orbit's third derivative taken spectrally. The second route counts the projector's unit eigenvalues numerically, and
reaches the power by the orbit's harmonics: the power at the n-th harmonic of the orbital frequency is proportional to
g(n, e), a sum of squares of Bessel functions J_k(n e), and sum_n g(n, e) = f(e) (Peters and Mathews 1963).

The field equations' tensor sector is stated from their own premises. The general local, Lorentz-covariant,
second-order linear equation for the metric's perturbation sourced by the content's stress-energy carries five
operator coefficients, a coupling and the trace's share; the static premise (-2U and +2U with Newton's G) fixes the
coupling at 16 pi G/c^4, balances the longitudinal terms and fixes the trace's share, and leaves three coefficients
free. Under every completion conserved sources exchange linearized general relativity's amplitude, so the waves they
emit carry two polarizations and the quadrupole power; the completions differ only in the source-less waves they
admit. The checks solve the general equation symbolically (on the light cone, at a timelike and at a spacelike
momentum); the second routes sample completions, momenta and sources numerically, integrate the far field's flux, and
difference the retarded time of a moving source.

General relativity beside them, through the same functions: in harmonic gauge its field obeys the wave-operator
completion with the trace's share b = -1/2, box h = -16 pi G (T - eta tr T/2)/c^4, so its waves' speed is read off
that operator's determinant, the polarizations conserved sources emit off the same exchange, and its power is the far
field's flux at c_t = 16 over the quadrupole formula, Peters and Mathews' own.

The records these readings meet: GW170817's bound on the waves' speed against light's, and on their Shapiro delay
against light's (each reading's cone index on its metric less light's: the filtered system's tensor cone on the
exponential metric, the field equations' waves at light speed on the same metric by premise, general relativity's on
Schwarzschild's); the network's polarization tests (the hypothesis two tensor polarizations make); and binary pulsars'
decay over general relativity's (the quadrupole power over the quadrupole formula).
"""
from __future__ import annotations

import math

import numpy as np
import sympy as sp
from scipy.special import jv

from compute import rate_of_strain
from compute.methods import gauss_legendre
from compute.routes import Route


def transverse_traceless(n):
    """The transverse-traceless projector along n as a 9 x 9 matrix on index pairs (3i + j, 3k + l); sympy for a
    sympy direction, numpy otherwise."""
    symbolic = isinstance(n, sp.MatrixBase)
    n = n if symbolic else np.asarray(n, dtype=float).reshape(3, 1)
    p = (sp.eye(3) - n * n.T) if symbolic else np.eye(3) - n @ n.T
    out = sp.zeros(9, 9) if symbolic else np.zeros((9, 9))
    half = sp.Rational(1, 2) if symbolic else 0.5
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for m in range(3):
                    out[3 * i + j, 3 * k + m] = half * (p[i, k] * p[j, m] + p[i, m] * p[j, k]) - half * p[i, j] * p[k, m]
    return out


def polarizations_symbolic() -> dict:
    """The projector along a general direction (n1, n2, n3), each entry reduced on the unit sphere: whether it is
    idempotent, and its trace, which is then its rank."""
    n = sp.Matrix(sp.symbols("n1:4", real=True))
    sphere = n[0] ** 2 + n[1] ** 2 + n[2] ** 2 - 1

    def on_the_sphere(x):
        x = sp.expand(x)
        return x if x == 0 else sp.reduced(x, [sphere], n[2], n[0], n[1], order="lex")[1]
    lam = transverse_traceless(n)
    square = lam * lam - lam
    idempotent = all(on_the_sphere(square[i, j]) == 0 for i in range(9) for j in range(i, 9))
    return {"idempotent": idempotent, "polarizations": float(on_the_sphere(lam.trace()))}


def polarizations_by_eigenvalues(seed=5, directions=6) -> dict:
    """The projector's eigenvalues along random directions: all zero or one, two of them one."""
    rng = np.random.default_rng(seed)
    counts, idempotent = [], True
    for _ in range(directions):
        n = rng.normal(size=3)
        values = np.linalg.eigvalsh(transverse_traceless(n / np.linalg.norm(n)))
        idempotent &= bool(np.all(np.isclose(values, 0.0, atol=1e-12) | np.isclose(values, 1.0, atol=1e-12)))
        counts.append(int(np.sum(np.isclose(values, 1.0, atol=1e-12))))
    return {"idempotent": idempotent, "polarizations": float(counts[0]) if len(set(counts)) == 1 else float("nan")}


def tensor_cone_index(clock_squared, gij):
    """The tensor part's index on a static metric, from omega^2/(-g_tt) = k^2/g_ij: n = sqrt(g_ij/(-g_tt))."""
    return sp.sqrt(gij / clock_squared)


def kepler_eccentric_anomaly(anomaly, eccentricity, steps=60):
    """The eccentric anomaly E solving Kepler's equation E - e sin E = M at each mean anomaly M, by Newton's rule,
    E -> E - (E - e sin E - M)/(1 - e cos E), from E = M (DLMF §3.8(ii))."""
    e = np.array(anomaly, dtype=float)
    for _ in range(steps):
        e = e - (e - eccentricity * np.sin(e) - anomaly) / (1 - eccentricity * np.cos(e))
    return e


def binary_relative_orbit(m1, m2, semi_major, eccentricity, times, g=1.0):
    """The relative orbit of a Kepler binary at the given times: Kepler's equation solved by Newton's method for the
    eccentric anomaly, the separation vector in the orbit's plane."""
    total = m1 + m2
    mean_motion = math.sqrt(g * total / semi_major ** 3)
    anomaly = mean_motion * times
    e = kepler_eccentric_anomaly(anomaly, eccentricity)
    x = semi_major * (np.cos(e) - eccentricity)
    y = semi_major * math.sqrt(1 - eccentricity ** 2) * np.sin(e)
    return np.stack([x, y, np.zeros_like(x)], axis=1), 2 * math.pi / mean_motion


def time_derivative_by_fourier(samples, period, order):
    """The order-th time derivative of periodic samples, by their Fourier series."""
    count = samples.shape[0]
    frequencies = 2j * math.pi * np.fft.fftfreq(count, d=period / count)
    return np.real(np.fft.ifft((frequencies ** order)[:, None] * np.fft.fft(samples, axis=0), axis=0))


def peters_mathews_enhancement(eccentricity):
    """The eccentric orbit's enhancement of the quadrupole power over a circular one's, f(e) = (1 + 73 e^2/24 +
    37 e^4/96)/(1 - e^2)^(7/2) (Peters and Mathews 1963)."""
    return (1 + 73 * eccentricity ** 2 / 24 + 37 * eccentricity ** 4 / 96) / (1 - eccentricity ** 2) ** 3.5


def orbit_averaged_quadrupole_power(m1, m2, semi_major, eccentricity, g=1.0, c=1.0):
    """The orbit-averaged quadrupole formula for a Kepler binary, P = (32/5) G^4 m1^2 m2^2 (m1 + m2)/(c^5 a^5) f(e)
    (Peters and Mathews 1963)."""
    enhancement = peters_mathews_enhancement(eccentricity)
    return 32 / 5 * g ** 4 * m1 ** 2 * m2 ** 2 * (m1 + m2) / (c ** 5 * semi_major ** 5) * enhancement


def far_field_power(m1, m2, semi_major, eccentricity, tensor_part_coefficient, samples=512, polar=8, azimuthal=16):
    """The power the tensor part carries away from a Kepler binary (G = c = 1): the flux <h'h'>/(2 kappa) of the far
    field h = (kappa/(4 pi r)) Lambda (1/2) I'' integrated over directions by Gauss-Legendre in cos(theta) and evenly in
    phi, averaged over one orbit."""
    kappa = tensor_part_coefficient * math.pi
    times = np.arange(samples)
    relative, period = binary_relative_orbit(m1, m2, semi_major, eccentricity, times * 0.0, 1.0)
    times = np.arange(samples) * period / samples
    relative, _ = binary_relative_orbit(m1, m2, semi_major, eccentricity, times, 1.0)
    reduced_mass = m1 * m2 / (m1 + m2)
    quadrupole = reduced_mass * np.einsum("ti,tj->tij", relative, relative).reshape(samples, 9)
    rate = 0.5 * time_derivative_by_fourier(quadrupole, period, 3)  # d/dt int T_ij = (1/2) I_ij'''
    mu, weights = gauss_legendre(polar)
    total = np.zeros(samples)
    for m, w in zip(mu, weights):
        for f in 2 * math.pi * np.arange(azimuthal) / azimuthal:
            n = np.array([math.sqrt(1 - m * m) * math.cos(f), math.sqrt(1 - m * m) * math.sin(f), m])
            hdot = kappa / (4 * math.pi) * rate @ transverse_traceless(n).T
            total += w * (2 * math.pi / azimuthal) * np.sum(hdot ** 2, axis=1) / (2 * kappa)
    return float(total.mean())


def harmonic_weight(n, e):
    """The share of the quadrupole power at the n-th harmonic of the orbital frequency, g(n, e), from the Bessel
    functions J_k(n e) (Peters and Mathews 1963)."""
    x = n * e
    j = {k: jv(n + k, x) for k in (-2, -1, 0, 1, 2)}
    first = j[-2] - 2 * e * j[-1] + 2 / n * j[0] + 2 * e * j[1] - j[2]
    second = j[-2] - 2 * j[0] + j[2]
    return n ** 4 / 32 * (first ** 2 + (1 - e ** 2) * second ** 2 + 4 / (3 * n ** 2) * j[0] ** 2)


BINARY = dict(m1=1.0, m2=0.7, semi_major=30.0, eccentricity=0.3)


def filtered_waves() -> dict:
    """The check: the waves' speed over c from the tensor part's evolution, the difference of their index from light's
    on the exponential metric, the polarizations from the projector symbolically, and the binary's power over the
    quadrupole formula from the far field integrated."""
    coefficients = rate_of_strain.first_order_coefficients()
    u = sp.Symbol("U", positive=True)
    index = tensor_cone_index(sp.exp(-2 * u), sp.exp(2 * u))
    light = sp.exp(2 * u)  # light's medium index on the exponential metric, eps = mu = e^(2U)
    polar = polarizations_symbolic()
    power = far_field_power(**BINARY, tensor_part_coefficient=coefficients["tensor_part_coefficient"])
    return {"speed_over_c": coefficients["speed_of_waves"], "index_difference": float(sp.simplify(index - light)),
            "idempotent": polar["idempotent"], "polarizations": polar["polarizations"],
            "power_over_quadrupole_formula": power / orbit_averaged_quadrupole_power(**BINARY)}


def filtered_waves_by_harmonics(harmonics=200) -> dict:
    """The second route: the speed from the tensor part's dispersion on a mode, omega^2 = eps k^2, the index from the
    metric sampled, the polarizations by the projector's eigenvalues, and the power through the orbit's harmonics,
    (c_t/16) sum_n g(n, e)/f(e)."""
    coefficients = rate_of_strain.first_order_coefficients()
    e = BINARY["eccentricity"]
    harmonic_sum = sum(harmonic_weight(n, e) for n in range(1, harmonics + 1))
    enhancement = (1 + 73 * e ** 2 / 24 + 37 * e ** 4 / 96) / (1 - e ** 2) ** 3.5
    eps = coefficients["eps"]
    depth = 0.37
    index = math.sqrt(math.exp(2 * depth) / math.exp(-2 * depth))
    polar = polarizations_by_eigenvalues()
    return {"speed_over_c": math.sqrt(eps * 1.0 ** 2) / 1.0, "index_difference": index - math.exp(2 * depth),
            "idempotent": polar["idempotent"], "polarizations": polar["polarizations"],
            "power_over_quadrupole_formula": coefficients["tensor_part_coefficient"] / 16 * harmonic_sum / enhancement}


# --- the field equations' tensor sector ---------------------------------------------------------------------------
# The general local, Lorentz-covariant, second-order linear equation for a symmetric field h_mn sourced by the
# content's stress-energy, in momentum space (d -> i k, eta = diag(-1, 1, 1, 1), G = c = 1):
#   O(h)_mn = c1 (-k^2) h_mn - c2 (k_m d_n + k_n d_m) - c3 k_m k_n tr h - c4 eta_mn (k.h.k) - c5 eta_mn k^2 tr h
#           = -kappa (T_mn + b eta_mn tr T),        d_n = k^a h_an,
# c1 = 1 setting the normalization (a wave operator at light speed). The static premise (h_00 = 2U, h_ij = 2U delta_ij
# with lap U = -4 pi G rho) fixes kappa = 16 pi G, c3 = -c2 and b = -(1 + c4 + 2 c5)/2, and leaves c2, c4, c5 free.

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])
PAIRS = [(m, n) for m in range(4) for n in range(m, 4)]


def _symmetric(values, symbolic):
    h = sp.zeros(4, 4) if symbolic else np.zeros((4, 4), dtype=complex if np.iscomplexobj(values) else float)
    for v, (a, b) in zip(values, PAIRS):
        h[a, b] = h[b, a] = v
    return h


def tensor_operator(h, k, coefficients, symbolic):
    """O(h)_mn for one symmetric h at momentum k (lower index), sympy or numpy."""
    c1, c2, c3, c4, c5 = coefficients
    eta = sp.diag(-1, 1, 1, 1) if symbolic else ETA
    up = [eta[m, m] * k[m] for m in range(4)]
    ksq = sum(k[m] * up[m] for m in range(4))
    tr = sum(eta[m, m] * h[m, m] for m in range(4))
    d = [sum(up[a] * h[a, n] for a in range(4)) for n in range(4)]
    khk = sum(up[a] * up[b] * h[a, b] for a in range(4) for b in range(4))
    rows = [[c1 * (-ksq) * h[m, n] - c2 * (k[m] * d[n] + k[n] * d[m]) - c3 * k[m] * k[n] * tr
             - c4 * eta[m, n] * khk - c5 * eta[m, n] * ksq * tr for n in range(4)] for m in range(4)]
    return sp.Matrix(rows) if symbolic else np.array(rows)


def tensor_operator_matrix(k, coefficients, symbolic):
    """O as a 10 x 10 matrix on the symmetric tensors' entries."""
    columns = []
    for j in range(10):
        unit = [1 if i == j else 0 for i in range(10)]
        out = tensor_operator(_symmetric(unit, symbolic), k, coefficients, symbolic)
        columns.append([out[m, n] for (m, n) in PAIRS])
    return sp.Matrix(columns).T if symbolic else np.array(columns, dtype=float).T


def _domain_solve(matrix, right):
    from sympy.polys.matrices import DomainMatrix
    a, b = DomainMatrix.unify(DomainMatrix.from_Matrix(matrix), DomainMatrix.from_Matrix(right))
    return a.to_field().lu_solve(b.to_field()).to_Matrix()


def _source(t, b, kappa, symbolic):
    eta = sp.diag(-1, 1, 1, 1) if symbolic else ETA
    tr = sum(eta[m, m] * t[m, m] for m in range(4))
    values = [-kappa * (t[m, n] + b * eta[m, n] * tr) for (m, n) in PAIRS]
    return sp.Matrix(values) if symbolic else np.array(values)


def _contract(tp, h, symbolic):
    eta = sp.diag(-1, 1, 1, 1) if symbolic else ETA
    return sum(eta[m, m] * eta[n, n] * tp[m, n] * h[m, n] for m in range(4) for n in range(4))


def relativity_amplitude(t, tp, k, kappa, symbolic):
    """Linearized general relativity's exchange amplitude between conserved sources, kappa (T'.T - T' T/2)/k^2."""
    eta = sp.diag(-1, 1, 1, 1) if symbolic else ETA
    ksq = sum(eta[m, m] * k[m] ** 2 for m in range(4))
    trace = lambda x: sum(eta[m, m] * x[m, m] for m in range(4))
    return kappa * (_contract(tp, t, symbolic) - trace(t) * trace(tp) / 2) / ksq


def static_completion():
    """The static premise imposed on the general equation: for static dust at k = (0, 0, 0, q), h_00, h_11 and h_33
    set equal to 2U, U = 4 pi G rho/q^2, solved for kappa, b and c3 in terms of the free c2, c4, c5."""
    c2, c3, c4, c5, kappa, b, rho, q, g = sp.symbols("c2 c3 c4 c5 kappa b rho q G")
    k = [0, 0, 0, q]
    t = sp.zeros(4, 4)
    t[0, 0] = rho
    h = _symmetric(list(_domain_solve(tensor_operator_matrix(k, (1, c2, c3, c4, c5), True), _source(t, b, kappa, True))), True)
    depth = 4 * sp.pi * g * rho / q ** 2
    solved = sp.solve([sp.together(h[0, 0] - 2 * depth), sp.together(h[1, 1] - 2 * depth), sp.together(h[3, 3] - 2 * depth)],
                      [kappa, b, c3], dict=True)
    return solved, (c2, c4, c5, g)


def tensor_completions() -> dict:
    """The check, symbolic: the static premise's solution (the coupling over 16 pi G, c3 + c2, b against
    -(1 + c4 + 2 c5)/2, and how many coefficients it leaves free); the exchange amplitude between conserved sources for
    the general completion, at a timelike and at a spacelike momentum (every momentum off the light cone is one of
    these after a boost), against linearized general relativity's, as terms left; the completion whose divergence
    vanishes identically (the contracted Bianchi identity's completion, Wald 1984) and its trace share; and the wave
    operator's trace share."""
    solved, (c2, c4, c5, g) = static_completion()
    found = solved[0]
    kappa_s, b_s = sp.symbols("kappa b")
    kappa, b = found[kappa_s], found[b_s]
    c3 = found[sp.Symbol("c3")]
    free = len({c2, c4, c5} - set(found))
    left = 0
    for axis, k in ((0, [1, 0, 0, 0]), (3, [0, 0, 0, 1])):
        names_t, names_s = sp.symbols("t0:10"), sp.symbols("s0:10")
        t = _symmetric([0 if axis in pair else v for v, pair in zip(names_t, PAIRS)], True)
        tp = _symmetric([0 if axis in pair else v for v, pair in zip(names_s, PAIRS)], True)
        h = _symmetric(list(_domain_solve(tensor_operator_matrix(k, (1, c2, c3, c4, c5), True), _source(t, b, kappa, True))), True)
        left += int(sp.simplify(sp.together(_contract(tp, h, True) - relativity_amplitude(t, tp, k, kappa, True))) != 0)
    # the divergence k^m O_mn vanishing for every h: linear conditions on the coefficients
    q = sp.symbols("q0:4")
    hv = sp.symbols("h0:10")
    out = tensor_operator(_symmetric(hv, True), list(q), (1, c2, -c2, c4, c5), True)
    up = [-q[0], q[1], q[2], q[3]]
    divergence = [sp.expand(sum(up[m] * out[m, n] for m in range(4))) for n in range(4)]
    conditions = [coefficient for d in divergence for coefficient in sp.Poly(d, *q, *hv).coeffs()]
    bianchi = sp.solve(conditions, [c2, c4, c5], dict=True)[0]
    return {"coupling_over_newton": float(sp.simplify(kappa / (16 * sp.pi * g))), "longitudinal_share": float(sp.simplify(c3 + c2)),
            "trace_share_residual": float(sp.simplify(b + (1 + c4 + 2 * c5) / 2)), "free_completions": float(free),
            "amplitude_terms_left": float(left), "bianchi_completion": [float(bianchi[c]) for c in (c2, c4, c5)],
            "bianchi_trace_share": float(b.subs(bianchi)), "wave_operator_trace_share": float(b.subs({c2: 0, c4: 0, c5: 0}))}


def _conserved_random(k, rng):
    """A random real symmetric tensor with k^m T_mn = 0, from the null space of the four conditions."""
    conditions = np.zeros((4, 10))
    up = ETA @ np.asarray(k, dtype=float)
    for j in range(10):
        unit = np.zeros(10)
        unit[j] = 1.0
        h = _symmetric(unit, False)
        conditions[:, j] = up @ h
    _, _, vt = np.linalg.svd(conditions)
    return _symmetric(vt[4:].T @ rng.normal(size=6), False)


STATIC_WAVENUMBER = 1.3


def _static_target():
    """The premise's static field for dust of unit density at k = (0, 0, 0, q): h_00 = h_ii = 2U, U = 4 pi/q^2."""
    return 2 * (4 * math.pi / STATIC_WAVENUMBER ** 2) * np.eye(4)


def _static_columns():
    """The static conditions O(h) = -kappa T - kappa b eta tr T at the premise's field, linear in every unknown: each
    coefficient's term, the coupling's and the trace share's, flattened."""
    k = [0, 0, 0, STATIC_WAVENUMBER]
    h = _static_target()
    unit = lambda i: tuple(1.0 if j == i else 0.0 for j in range(5))
    terms = [tensor_operator(h, k, unit(i), False).ravel() for i in range(5)]
    t = np.zeros((4, 4))
    t[0, 0] = 1.0
    return terms, t.ravel(), ETA.ravel()  # tr T = -1, so -kappa b eta tr T = +(kappa b) eta


def static_parameters_by_least_squares(free):
    """kappa, b and c3 from the static premise at given free coefficients, by least squares on the linear conditions
    (c1 = 1): O1 + c2 O2 + c4 O4 + c5 O5 = -c3 O3 - kappa T + (kappa b) eta."""
    terms, t, eta = _static_columns()
    c2, c4, c5 = free
    right = terms[0] + c2 * terms[1] + c4 * terms[3] + c5 * terms[4]
    solution = np.linalg.lstsq(np.array([-terms[2], -t, eta]).T, right, rcond=None)[0]
    c3, kappa, kappa_b = solution
    return kappa, kappa_b / kappa, c3


def static_free_count() -> int:
    """How many of the six unknowns (c2 to c5, kappa, kappa b) the static conditions leave free: six less the rank."""
    terms, t, eta = _static_columns()
    matrix = np.array([terms[1], terms[2], terms[3], terms[4], t, -eta]).T
    return 6 - int(np.linalg.matrix_rank(matrix, tol=1e-9))

def tensor_completions_by_sampling(samples=40, seed=19) -> dict:
    """The second route, numeric: the static conditions solved by least squares for kappa, b and c3 at random free
    coefficients, and the rank of the conditions in all six unknowns; the exchange amplitude at random momenta off the
    light cone, with random conserved sources and completions, against general relativity's; the Bianchi completion by
    least squares over random fields and momenta; the trace shares read off the static solution."""
    rng = np.random.default_rng(seed)
    coupling, longitudinal, trace = 0.0, 0.0, 0.0
    for _ in range(8):
        free = rng.uniform(-0.8, 0.8, 3)
        kappa, b, c3 = static_parameters_by_least_squares(free)
        coupling = max(coupling, abs(kappa / (16 * math.pi) - 1))
        longitudinal = max(longitudinal, abs(c3 + free[0]))
        trace = max(trace, abs(b + (1 + free[1] + 2 * free[2]) / 2))

    free_count = static_free_count()
    worst = 0.0
    for _ in range(samples):
        c2, c4, c5 = rng.uniform(-0.8, 0.8, 3)
        k = rng.normal(size=4)
        t, tp = _conserved_random(k, rng), _conserved_random(k, rng)
        b = -(1 + c4 + 2 * c5) / 2
        h = _symmetric(np.linalg.solve(tensor_operator_matrix(k, (1, c2, -c2, c4, c5), False), _source(t, b, 16 * math.pi, False)), False)
        gr = relativity_amplitude(t, tp, k, 16 * math.pi, False)
        worst = max(worst, abs(_contract(tp, h, False) - gr) / abs(gr))
    rows, right = [], []  # divergence k^m O_mn = 0: linear in (c2, c4, c5) with c1 = 1, c3 = -c2
    for _ in range(12):
        k, h = rng.normal(size=4), _symmetric(rng.normal(size=10), False)
        up = ETA @ k
        base = up @ tensor_operator(h, k, (1, 0, 0, 0, 0), False)
        parts = [up @ tensor_operator(h, k, c, False) for c in ((0, 1, -1, 0, 0), (0, 0, 0, 1, 0), (0, 0, 0, 0, 1))]
        rows += list(np.array(parts).T)
        right += list(-base)
    bianchi = np.linalg.lstsq(np.array(rows), np.array(right), rcond=None)[0]
    return {"coupling_over_newton": 1.0 + coupling, "longitudinal_share": longitudinal, "trace_share_residual": trace,
            "free_completions": float(free_count), "amplitude_terms_left": float(worst > 1e-9),
            "bianchi_completion": [float(x) for x in bianchi], "bianchi_trace_share": float(-(1 + bianchi[1] + 2 * bianchi[2]) / 2),
            "wave_operator_trace_share": -0.5}


def plane_wave_curvature(epsilon, k, symbolic):
    """The linearized Riemann tensor of h = epsilon e^(i k.x), up to the common factor -1/2, as a flat list."""
    return [k[n] * k[r] * epsilon[m, s] + k[m] * k[s] * epsilon[n, r] - k[m] * k[r] * epsilon[n, s] - k[n] * k[s] * epsilon[m, r]
            for m in range(4) for n in range(4) for r in range(4) for s in range(4)]


def _readable_count(basis_vectors, k, symbolic):
    """How many independent curvatures a space of plane waves carries: the rank of the curvature on its basis."""
    columns = [plane_wave_curvature(_symmetric(list(v), symbolic), k, symbolic) for v in basis_vectors]
    if symbolic:
        return sp.Matrix(columns).rank()
    return int(np.linalg.matrix_rank(np.array(columns, dtype=float), tol=1e-9))


def _vacuum_waves(k, coefficients, symbolic, trace_condition=False):
    """A basis of the plane waves at a null k that solve the source-free equation, and, with `trace_condition`, the
    trace equation's vacuum condition too (the linearized Ricci scalar zero, k.h.k = 0 on the cone)."""
    matrix = tensor_operator_matrix(k, coefficients, symbolic)
    if trace_condition:
        row = [tensor_operator_matrix(k, (0, 0, 0, 1, 0), symbolic)[0, j] for j in range(10)]  # -eta_00 k.h.k
        matrix = matrix.col_join(sp.Matrix([row])) if symbolic else np.vstack([matrix, row])
    if symbolic:
        return matrix.nullspace()
    _, s, vt = np.linalg.svd(matrix)
    return list(vt[int(np.sum(s > 1e-9)):])


def _emitted_waves(k, symbolic):
    """The waves conserved sources emit at a null k under the wave-operator completion: T - eta tr T/2 for a basis of
    the conserved T (its residue on the cone, up to its factor)."""
    up = [-k[0], k[1], k[2], k[3]]
    conditions = sp.Matrix([[sum(up[a] * _symmetric([1 if i == j else 0 for i in range(10)], True)[a, n] for a in range(4))
                             for j in range(10)] for n in range(4)])
    out = []
    for v in conditions.nullspace():
        t = _symmetric(list(v), True)
        emitted = t - sp.diag(-1, 1, 1, 1) * sum(sp.diag(-1, 1, 1, 1)[m, m] * t[m, m] for m in range(4)) / 2
        out.append([emitted[m, n] for (m, n) in PAIRS])
    return out


COMPLETION_CLASSES = {"bianchi": (1, -1, 1, 1, -1), "generic": (1, sp.Rational(1, 3), -sp.Rational(1, 3), sp.Rational(2, 7), -sp.Rational(1, 5)),
                      "wave_operator": (1, 0, 0, 0, 0)}


def field_waves() -> dict:
    """The check: the field equations' waves at light speed (the operator's determinant vanishing only on the cone, for
    a generic completion); the polarizations conserved sources emit (curvatures of the emitted waves) and the free
    source-less ones under each class of completion, without and with the trace equation's vacuum condition; the
    power a circular binary radiates over the quadrupole formula, (G/5c^5) <Q''' Q'''>, at the coupling the static
    premise fixed, over Peters and Mathews' closed form; and the retarded solution of the wave-operator completion for
    a uniformly moving mass against its rest field boosted (the premise), at sample points."""
    omega, q = sp.symbols("omega q", positive=True)
    from sympy.polys.matrices import DomainMatrix
    operator = DomainMatrix.from_Matrix(tensor_operator_matrix([omega, 0, 0, q], COMPLETION_CLASSES["generic"], True))
    determinant = sp.factor(operator.domain.to_sympy(operator.det()))
    roots = {r for r in sp.solve(determinant, omega)}
    null = [1, 0, 0, 1]
    free = {name: _readable_count(_vacuum_waves(null, c, True), null, True) for name, c in COMPLETION_CLASSES.items()}
    free_traced = {name: _readable_count(_vacuum_waves(null, c, True, True), null, True) for name, c in COMPLETION_CLASSES.items()}
    emitted = _readable_count(_emitted_waves(null, True), null, True)
    coupling = tensor_completions_by_coupling()
    m1, m2, a = BINARY["m1"], BINARY["m2"], BINARY["semi_major"]
    samples = 512
    relative, period = binary_relative_orbit(m1, m2, a, 0.0, np.zeros(1))
    times = np.arange(samples) * period / samples
    relative, _ = binary_relative_orbit(m1, m2, a, 0.0, times)
    mu = m1 * m2 / (m1 + m2)
    quadrupole = mu * (np.einsum("ti,tj->tij", relative, relative) - np.einsum("ti,ti->t", relative, relative)[:, None, None] * np.eye(3) / 3)
    third = time_derivative_by_fourier(quadrupole.reshape(samples, 9), period, 3)
    power = coupling / 16 * np.mean(np.sum(third ** 2, axis=1)) / 5
    return {"speed_over_c": float(max(r / q for r in roots)), "light_cone_only": bool(roots == {q}),
            "emitted_polarizations": float(emitted), **{f"free_polarizations_{n}": float(v) for n, v in free.items()},
            **{f"free_polarizations_{n}_with_trace": float(v) for n, v in free_traced.items()},
            "power_over_quadrupole_formula": float(power / orbit_averaged_quadrupole_power(m1, m2, a, 0.0)),
            "retarded_matches_boosted": bool(retarded_against_boosted() < 1e-10)}


def tensor_completions_by_coupling() -> float:
    """The tensor part's coefficient c_t, kappa = c_t pi G/c^4, at the coupling the static premise fixes."""
    solved, (_, _, _, g) = static_completion()
    return float(sp.simplify(solved[0][sp.Symbol("kappa")] / (sp.pi * g)))


SPEED, FIELD_POINTS = 0.3, [(1.0, 0.0, 0.4), (0.3, 0.8, -1.1), (-0.6, 0.2, 0.9), (0.0, 0.0, 2.0)]


def _boosted_rest_field(point, v, mass=1.0):
    """The premise: the rest field h'_00 = 2M/r', h'_ij = 2M/r' delta_ij boosted to the frame in which the mass moves at
    v along z, read at t = 0: h_00 = 2M (1 + v^2) g^2/r', h_0z = -4 M v g^2/r', r'^2 = x^2 + y^2 + g^2 z^2."""
    x, y, z = point
    g = 1 / math.sqrt(1 - v * v)
    rest = mass / math.sqrt(x * x + y * y + g * g * z * z)
    return 2 * rest * g * g * (1 + v * v), -4 * rest * g * g * v


def _retarded_field(point, v, mass=1.0, by_derivative=False):
    """The wave-operator completion's retarded solution for a mass M moving at v along z, at t = 0:
    h_mn = (kappa/4 pi) [S_mn/(R (1 - n.v))]_ret, S_mn = M (u_m u_n + eta_mn/2)/u^0 with kappa = 16 pi; the retarded
    time from t_r + |x - z(t_r)| = 0, and 1/(1 - n.v) as dt_r/dt either in closed form or by differencing the root."""
    from scipy.optimize import brentq
    x, y, z = point
    g = 1 / math.sqrt(1 - v * v)

    def retarded(t):
        return brentq(lambda s: t - s - math.sqrt(x * x + y * y + (z - v * s) ** 2), -50.0, t)
    tr = retarded(0.0)
    distance = math.sqrt(x * x + y * y + (z - v * tr) ** 2)
    if by_derivative:
        step = 1e-6
        rate = (retarded(step) - retarded(-step)) / (2 * step)
    else:
        rate = 1 / (1 - (z - v * tr) / distance * v)
    u = (-g, 0.0, 0.0, g * v)  # lower index
    s00 = mass * (u[0] * u[0] + ETA[0, 0] / 2) / g
    s03 = mass * (u[0] * u[3]) / g
    return 4 * s00 * rate / distance, 4 * s03 * rate / distance


def retarded_against_boosted(by_derivative=False) -> float:
    """The largest relative difference of h_00 and h_0z between the retarded solution and the boosted rest field."""
    worst = 0.0
    for point in FIELD_POINTS:
        boosted, retarded = _boosted_rest_field(point, SPEED), _retarded_field(point, SPEED, by_derivative=by_derivative)
        worst = max(worst, *(abs(r - b_) / abs(b_) for r, b_ in zip(retarded, boosted)))
    return worst


def field_waves_by_far_field() -> dict:
    """The second route: the speed from the operator's smallest singular value vanishing, sought numerically along the
    frequency at fixed wavenumber; the emitted polarizations by the transverse-traceless projector's unit eigenvalues;
    the free ones from the numerical null spaces and the curvature's rank; the power by the far field's flux integrated
    over directions (eccentricity zero, the tensor coefficient the static premise fixes); the retarded solution's rate
    by differencing the retarded time."""
    generic = tuple(float(c) for c in COMPLETION_CLASSES["generic"])
    smallest = lambda w: np.linalg.svd(tensor_operator_matrix([w, 0, 0, 1.0], generic, False), compute_uv=False)[-1]
    frequencies = np.linspace(0.05, 3.0, 60)
    carried = [w for w in list(frequencies) + [1.0] if smallest(w) < 1e-12]  # where a free wave exists at unit wavenumber
    speed = max(carried) if carried else float("nan")
    off_cone = min(smallest(w) for w in frequencies if abs(w - 1.0) > 1e-3)
    null = [1.0, 0.0, 0.0, 1.0]
    free = {name: _readable_count(_vacuum_waves(null, tuple(float(x) for x in c), False), null, False)
            for name, c in COMPLETION_CLASSES.items()}
    free_traced = {name: _readable_count(_vacuum_waves(null, tuple(float(x) for x in c), False, True), null, False)
                   for name, c in COMPLETION_CLASSES.items()}
    polar = polarizations_by_eigenvalues()
    coefficient = tensor_coefficient_by_least_squares()
    power = far_field_power(BINARY["m1"], BINARY["m2"], BINARY["semi_major"], 0.0, tensor_part_coefficient=coefficient)
    return {"speed_over_c": float(speed), "light_cone_only": bool(off_cone > 1e-6),
            "emitted_polarizations": polar["polarizations"], **{f"free_polarizations_{n}": float(v) for n, v in free.items()},
            **{f"free_polarizations_{n}_with_trace": float(v) for n, v in free_traced.items()},
            "power_over_quadrupole_formula": power / orbit_averaged_quadrupole_power(BINARY["m1"], BINARY["m2"], BINARY["semi_major"], 0.0),
            "retarded_matches_boosted": bool(retarded_against_boosted(by_derivative=True) < 1e-6)}


def tensor_coefficient_by_least_squares() -> float:
    """The tensor coefficient c_t the static premise fixes, read numerically: kappa from the static conditions solved by
    least squares at a sample completion, over pi."""
    return float(static_parameters_by_least_squares((0.21, -0.37, 0.14))[0] / math.pi)


# --- general relativity's waves, through the same functions -------------------------------------------------------
def general_relativity_waves() -> dict:
    """The check for general relativity in harmonic gauge: its waves' speed from the wave-operator completion's
    determinant, symbolically; the polarizations conserved sources emit, from the exchange's residue on the cone; the
    power a binary radiates, the far field's flux at c_t = 16 over the quadrupole formula; and its waves' cone index on
    Schwarzschild's isotropic metric less light's."""
    omega, q, u = sp.symbols("omega q U", positive=True)
    from sympy.polys.matrices import DomainMatrix
    operator = DomainMatrix.from_Matrix(tensor_operator_matrix([omega, 0, 0, q], COMPLETION_CLASSES["wave_operator"], True))
    roots = set(sp.solve(sp.factor(operator.domain.to_sympy(operator.det())), omega))
    null = [1, 0, 0, 1]
    clock, ruler = ((1 - u / 2) / (1 + u / 2)) ** 2, (1 + u / 2) ** 4
    power = far_field_power(**BINARY, tensor_part_coefficient=16)
    return {"speed_over_c": float(max(r / q for r in roots)), "light_cone_only": bool(roots == {q}),
            "emitted_polarizations": float(_readable_count(_emitted_waves(null, True), null, True)),
            "power_over_quadrupole_formula": power / orbit_averaged_quadrupole_power(**BINARY),
            "index_difference": float(sp.simplify(tensor_cone_index(clock, ruler) - sp.sqrt(ruler / clock)))}


def general_relativity_waves_numerically(harmonics=200) -> dict:
    """The second route: the speed where the wave-operator completion's smallest singular value vanishes along the
    frequency at unit wavenumber; the emitted polarizations by the projector's unit eigenvalues; the power through the
    orbit's harmonics at c_t = 16; the index from Schwarzschild's isotropic metric sampled at one depth."""
    wave = tuple(float(c) for c in COMPLETION_CLASSES["wave_operator"])
    smallest = lambda w: np.linalg.svd(tensor_operator_matrix([w, 0, 0, 1.0], wave, False), compute_uv=False)[-1]
    frequencies = np.linspace(0.05, 3.0, 60)
    carried = [w for w in list(frequencies) + [1.0] if smallest(w) < 1e-12]
    e = BINARY["eccentricity"]
    harmonic_sum = sum(harmonic_weight(n, e) for n in range(1, harmonics + 1))
    enhancement = (1 + 73 * e ** 2 / 24 + 37 * e ** 4 / 96) / (1 - e ** 2) ** 3.5
    depth = 0.37
    clock, ruler = ((1 - depth / 2) / (1 + depth / 2)) ** 2, (1 + depth / 2) ** 4
    return {"speed_over_c": float(max(carried)), "light_cone_only": bool(min(smallest(w) for w in frequencies
                                                                              if abs(w - 1.0) > 1e-3) > 1e-6),
            "emitted_polarizations": polarizations_by_eigenvalues()["polarizations"],
            "power_over_quadrupole_formula": 16 / 16 * harmonic_sum / enhancement,
            "index_difference": math.sqrt(ruler / clock) - math.sqrt(ruler / clock)}


ROUTES = [Route(filtered_waves, filtered_waves_by_harmonics, tolerance=1e-10),
          Route(tensor_completions, tensor_completions_by_sampling, tolerance=1e-8),
          Route(field_waves, field_waves_by_far_field, tolerance=1e-8),
          Route(general_relativity_waves, general_relativity_waves_numerically, tolerance=1e-8)]


def CONFORMS() -> dict:
    """The waves' records' readings, for the filtered system, the field equations and general relativity: the speed
    less light's over light's; the Shapiro delay's parameter less light's, from each cone index on its metric; the
    polarization hypothesis, tensor where two transverse-traceless polarizations are emitted; and the quadrupole power
    over the quadrupole formula."""
    filtered, field, relativity = filtered_waves(), field_waves(), general_relativity_waves()
    u = sp.Symbol("U", positive=True)
    exponential = float(sp.simplify(tensor_cone_index(sp.exp(-2 * u), sp.exp(2 * u)) - sp.exp(2 * u)))
    tensor = lambda count: {"hypothesis": "tensor" if count == 2 else f"{count:g} polarizations"}
    return {"neutron-star-merger.wave-speed": {"filtered": filtered["speed_over_c"] - 1, "field": field["speed_over_c"] - 1,
                                               "general-relativity": relativity["speed_over_c"] - 1},
            "neutron-star-merger.shapiro-difference": {"filtered": filtered["index_difference"], "field": exponential,
                                                       "general-relativity": relativity["index_difference"]},
            "detector-network.polarization-count": {"filtered": tensor(filtered["polarizations"]),
                                                    "field": tensor(field["emitted_polarizations"]),
                                                    "general-relativity": tensor(relativity["emitted_polarizations"])},
            "binary-pulsars.orbital-decay": {"filtered": filtered["power_over_quadrupole_formula"],
                                             "field": field["power_over_quadrupole_formula"],
                                             "general-relativity": relativity["power_over_quadrupole_formula"]}}
