r"""The closed whole: the depth's equation lap U = Lambda - S on a periodic box is solvable only at Lambda = mean(S),
and a uniform change of S moves Lambda with it and leaves U as it was.

The source is the flow beneath's rotation, S = |curl b|^2/(8 c^2) (c = 1), for a divergence-free field b on the box
[0, 2 pi)^3, a sum of a few Fourier modes b = sum_m A_m cos(k_m . x + phi_m) with A_m . k_m = 0. Its curl is
-sum_m (k_m x A_m) sin(k_m . x + phi_m). The integral of lap U over the closed box vanishes, so the part of Lambda - S
that is constant over the box is the part no U can meet: zero at Lambda = mean(S), and (r - 1) mean(S) at
Lambda = r mean(S). Lambda is positive where anything rotates and zero for a field with no curl.

The check samples b on an N^3 grid, takes its curl and solves the equation spectrally, reading the unmet part as the
right side's mean; the second route evaluates the curl in closed form at the lattice's points, writes the discrete
Laplacian as a sparse matrix and solves the bordered system [L 1; 1^T 0] [U; c] = [Lambda - S; 0], whose multiplier c is
the part L U cannot meet, since every column of L sums to zero.

The field equations' static scalar part goes through the same box. Their metric's Ricci scalar is
R = -2 e^(-2U)(lap U + |grad U|^2), so the trace equation, R + 8 pi G T/c^4 = 4 Lambda, reads lap U = -2 Lambda - kappa rho
at linear order (kappa = 4 pi G/c^2), where general relativity's 00 component would read lap U = Lambda - kappa rho; with
Poisson's premise the trace equation agrees at linear order only at Lambda = 0. On the closed box each reading is
solvable only at its own constant: -kappa mean(rho)/2 under the trace equation, never positive, and kappa mean(rho),
Einstein's static relation (Einstein 1917), under the 00 component; with no constant the content must vanish.

The trace equation is held on the whole, its integral over a closed whole's proper volume. The curvature times the
slice's volume element, sqrt(gamma) = e^(3U), is a divergence, sqrt(gamma) R = -2 lap e^U, so the integral leaves only
the constant: Lambda = -(kappa/2) times the content's mean over proper volume, its density weighted by e^(3U), exactly,
which a uniform depth makes the plain mean; pointwise the trace equation then asks nothing of the metric. The check
reaches the identity from the four-dimensional Christoffel symbols and the constant on the box by quadrature for the
depth U = a sin x and the content rho = 1 + b sin x; the second route reaches the identity by the 3 + 1 split and the
constant in closed form, the weighted mean being 1 + b I_1(3a)/I_0(3a), I_n the modified Bessel functions.
"""
from __future__ import annotations

import fractions

import numpy as np
import sympy as sp
import scipy.sparse as sparse
import scipy.sparse.linalg as linalg

from compute.numbers import Number
from compute.routes import Route

GRID = 16
MODES = ((1, 0, 0), (0, 2, 1), (1, -1, 3), (2, 1, -1))
RAISED, SHIFT = 1.2, 0.37


def field_modes(seed=7):
    """The modes of a divergence-free field: each wavevector k with an amplitude A across it and a phase."""
    rng = np.random.default_rng(seed)
    out = []
    for k in MODES:
        k = np.array(k, dtype=float)
        a = rng.normal(size=3)
        a -= (a @ k) / (k @ k) * k
        out.append((k, a, rng.uniform(0, 2 * np.pi)))
    return out


def box_lattice(points=GRID):
    """The box's lattice, x_i = 2 pi j/N, as three arrays of shape (N, N, N)."""
    x = 2 * np.pi * np.arange(points) / points
    return np.meshgrid(x, x, x, indexing="ij")


def sampled_field(points=GRID, compressional=False):
    """The field b sampled on the lattice; with `compressional`, a gradient field of the same modes instead,
    b = sum_m k_m cos(k_m . x + phi_m), whose curl vanishes."""
    x = box_lattice(points)
    b = np.zeros((3, points, points, points))
    for k, a, phase in field_modes():
        wave = np.cos(k[0] * x[0] + k[1] * x[1] + k[2] * x[2] + phase)
        for i in range(3):
            b[i] += (k[i] if compressional else a[i]) * wave
    return b


def depth_source(curl):
    """The depth's source, S = |curl b|^2/8 (c = 1)."""
    return (curl ** 2).sum(axis=0) / 8


def curl_by_fourier(b):
    """The curl of a periodic field by spectral derivatives."""
    points = b.shape[1]
    k = np.fft.fftfreq(points, d=1 / points)
    kx, ky, kz = np.meshgrid(k, k, k, indexing="ij")
    hat = np.fft.fftn(b, axes=(1, 2, 3))
    d = lambda comp, kk: np.real(np.fft.ifftn(1j * kk * hat[comp]))
    return np.stack([d(2, ky) - d(1, kz), d(0, kz) - d(2, kx), d(1, kx) - d(0, ky)])


def closed_form_curl(points=GRID):
    """The curl in closed form at the lattice's points, -sum_m (k_m x A_m) sin(k_m . x + phi_m)."""
    x = box_lattice(points)
    curl = np.zeros((3, points, points, points))
    for k, a, phase in field_modes():
        wave = np.sin(k[0] * x[0] + k[1] * x[1] + k[2] * x[2] + phase)
        cross = np.cross(k, a)
        for i in range(3):
            curl[i] -= cross[i] * wave
    return curl


def spectral_depth(right):
    """lap U = right on the periodic box, spectrally: U's coefficients -right_k/k^2 away from k = 0; with the unmet
    part, right's mean, and the residual of lap U against right less its mean."""
    points = right.shape[0]
    k = np.fft.fftfreq(points, d=1 / points)
    k2 = sum(kk ** 2 for kk in np.meshgrid(k, k, k, indexing="ij"))
    hat = np.fft.fftn(right)
    unmet = hat[0, 0, 0].real / right.size
    hat[0, 0, 0] = 0.0
    u_hat = -hat / np.where(k2 == 0, 1.0, k2)
    u = np.real(np.fft.ifftn(u_hat))
    residual = np.abs(np.real(np.fft.ifftn(-k2 * u_hat)) - (right - unmet)).max()
    return u, unmet, residual


def lattice_laplacian(points=GRID):
    """The discrete Laplacian on the periodic lattice of spacing 2 pi/N, (U(x + e_i) + U(x - e_i) - 2U(x))/h^2 summed
    over the axes, as a sparse matrix."""
    h = 2 * np.pi / points
    one = sparse.diags([np.ones(points - 1), -2 * np.ones(points), np.ones(points - 1)], [-1, 0, 1], format="lil")
    one[0, points - 1] = one[points - 1, 0] = 1.0
    one = one.tocsr() / h ** 2
    eye = sparse.identity(points, format="csr")
    return (sparse.kron(sparse.kron(one, eye), eye) + sparse.kron(sparse.kron(eye, one), eye)
            + sparse.kron(sparse.kron(eye, eye), one)).tocsr()


def bordered_depth(laplacian, right):
    """lap U + c = right with sum U = 0, solved as one bordered system: U, and the multiplier c, the part of right that
    no U meets."""
    size = right.size
    ones = sparse.csr_matrix(np.ones((size, 1)))
    system = sparse.bmat([[laplacian, ones], [ones.T, None]], format="csc")
    solved = linalg.spsolve(system, np.append(right.ravel(), 0.0))
    return solved[:-1].reshape(right.shape), solved[-1]


def closed_box_solvability() -> dict:
    """The check, spectrally: Lambda = mean(S) and its unmet part, the unmet part at 1.2 mean(S), Lambda's move under
    a uniform change of S and U's, and the compressional field's Lambda over the rotational one's."""
    source = depth_source(curl_by_fourier(sampled_field()))
    lam = source.mean()
    u, unmet, residual = spectral_depth(lam - source)
    _, unmet_raised, _ = spectral_depth(RAISED * lam - source)
    moved = (source + SHIFT * lam).mean()
    u_moved, _, _ = spectral_depth(moved - (source + SHIFT * lam))
    compressional = depth_source(curl_by_fourier(sampled_field(compressional=True))).mean()
    return {"constant_positive": bool(lam > 0), "unmet_at_the_mean": abs(unmet) / lam,
            "solution_residual": residual / lam, "unmet_raised": unmet_raised / lam,
            "constant_moves_with_source": (moved - lam) / (SHIFT * lam),
            "depth_change": float(np.abs(u_moved - u).max() / np.abs(u).max()),
            "compressional_over_rotational": compressional / lam}


def closed_box_solvability_by_differences() -> dict:
    """The second route, on the lattice with the curl in closed form: the bordered system's multiplier is the unmet
    part at each Lambda, and U before and after a uniform change from the same sparse solve."""
    source = depth_source(closed_form_curl())
    lam = source.mean()
    laplacian = lattice_laplacian()
    u, unmet = bordered_depth(laplacian, lam - source)
    residual = np.abs((laplacian @ u.ravel()).reshape(u.shape) + unmet - (lam - source)).max()
    _, unmet_raised = bordered_depth(laplacian, RAISED * lam - source)
    raised_source = source + SHIFT * lam
    moved = raised_source.mean()
    u_moved, _ = bordered_depth(laplacian, moved - raised_source)
    return {"constant_positive": bool(lam > 0), "unmet_at_the_mean": abs(unmet) / lam,
            "solution_residual": residual / lam, "unmet_raised": unmet_raised / lam,
            "constant_moves_with_source": (moved - lam) / (SHIFT * lam),
            "depth_change": float(np.abs(u_moved - u).max() / np.abs(u).max()),
            "compressional_over_rotational": 0.0}  # a gradient's curl vanishes identically in closed form


# --- the field equations' static scalar part --------------------------------------------------------------------------
# The field equations state the depth's equation without a constant, lap U = -kappa rho (kappa = 4 pi G/c^2), and the
# trace equation with one, R + 8 pi G T/c^4 = 4 Lambda, for the metric ds^2 = -N^2 c^2 dt^2 + dx^2/N^2, N = e^(-U).
# Which factor the constant enters the depth's equation with is computed, not read off: the trace equation's static
# part, against general relativity's 00 component (the form of Appendix C, which the field equations do not state).
# Units c = 1 below, and the content static dust, T = -rho.

SPACE = sp.symbols("x y z", real=True)


def _space_laplacian(f):
    return sum(sp.diff(f, v, 2) for v in SPACE)


def _gradient_square(f):
    return sum(sp.diff(f, v) ** 2 for v in SPACE)


def christoffel(metric, coordinates):
    """The Christoffel symbols Gamma^a_bc of a metric, as nested lists."""
    inverse = metric.inv()
    size = len(coordinates)
    return [[[sp.simplify(sum(inverse[a, d] * (sp.diff(metric[d, b], coordinates[c]) + sp.diff(metric[d, c], coordinates[b])
                                               - sp.diff(metric[b, c], coordinates[d])) for d in range(size)) / 2)
              for c in range(size)] for b in range(size)] for a in range(size)]


def ricci_tensor(metric, coordinates):
    """R_bc = d_a Gamma^a_bc - d_c Gamma^a_ba + Gamma^a_ad Gamma^d_bc - Gamma^a_cd Gamma^d_ba."""
    gamma = christoffel(metric, coordinates)
    size = len(coordinates)
    out = sp.zeros(size, size)
    for b in range(size):
        for c in range(size):
            out[b, c] = sum(sp.diff(gamma[a][b][c], coordinates[a]) - sp.diff(gamma[a][b][a], coordinates[c])
                            + sum(gamma[a][a][d] * gamma[d][b][c] - gamma[a][c][d] * gamma[d][b][a] for d in range(size))
                            for a in range(size))
    return out


def field_static_metric(depth):
    """The field equations' static metric with its lapse at the regress's fixed point: diag(-e^(-2U), e^(2U) 1)."""
    lapse = sp.exp(-depth)
    return sp.diag(-lapse ** 2, 1 / lapse ** 2, 1 / lapse ** 2, 1 / lapse ** 2)


def linear_constant_factor(curvature_of, depth_symbol):
    """The factor a with which the constant enters lap U = a Lambda - kappa rho at linear order, and the content's
    factor in units of kappa, from a curvature expression linear in lap U set against its source."""
    eps = sp.Symbol("epsilon")
    u = sp.Function("u", real=True)(*SPACE)
    linear = sp.series(curvature_of(eps * u), eps, 0, 2).removeO().coeff(eps, 1)
    per_laplacian = sp.simplify(linear / _space_laplacian(u))
    return per_laplacian


def trace_equation_static_part() -> dict:
    """The check, by the four-dimensional Christoffel symbols: the field equations' Ricci scalar against
    -2 e^(-2U)(lap U + |grad U|^2), exactly, as terms left; at linear order R = -2 lap U, so the trace equation,
    R = 4 Lambda + 8 pi G rho, gives lap U = -2 Lambda - kappa rho; general relativity's 00 component,
    R_tt = N^2 (4 pi G rho - Lambda), gives lap U = Lambda - kappa rho; and Poisson's premise agrees with the trace
    equation at linear order only at Lambda = 0. Each constant on a closed whole, kappa mean(rho)/a, over Einstein's."""
    t = sp.Symbol("t", real=True)
    coordinates = (t, *SPACE)
    depth = sp.Function("U", real=True)(*SPACE)
    ricci = ricci_tensor(field_static_metric(depth), coordinates)
    inverse = field_static_metric(depth).inv()
    scalar = sp.simplify(sum(inverse[a, b] * ricci[a, b] for a in range(4) for b in range(4)))
    exact_left = sp.simplify(scalar + 2 * sp.exp(-2 * depth) * (_space_laplacian(depth) + _gradient_square(depth)))

    def scalar_of(u):
        g = field_static_metric(u)
        r = ricci_tensor(g, coordinates)
        gi = g.inv()
        return sum(gi[a, b] * r[a, b] for a in range(4) for b in range(4))

    def time_component_of(u):
        return ricci_tensor(field_static_metric(u), coordinates)[0, 0]
    per_laplacian = linear_constant_factor(scalar_of, depth)             # R = per_laplacian * lap U at linear order
    trace_factor = sp.Rational(4) / per_laplacian                         # lap U = (4 Lambda + 2 kappa rho)/per_laplacian
    trace_content = sp.Rational(2) / per_laplacian                        # in units of kappa = 4 pi G
    time_per_laplacian = linear_constant_factor(time_component_of, depth)  # R_tt = time_per_laplacian * lap U
    zeroth_factor = -1 / time_per_laplacian                               # R_tt = kappa rho - Lambda at linear order
    zeroth_content = 1 / time_per_laplacian
    # Poisson's premise, lap U = -kappa rho, put in the trace equation at linear order: per_laplacian (-kappa rho) =
    # 4 Lambda + 2 kappa rho holds for every rho only at Lambda = 0 when per_laplacian = -2
    consistent = sp.solve(sp.Eq(per_laplacian * (-1), 2 + 4 * sp.Symbol("L") / sp.Symbol("k")), sp.Symbol("L"))
    return {"exact_terms_left": float(exact_left != 0), "trace_constant_factor": float(trace_factor),
            "trace_content_factor": float(trace_content), "zeroth_constant_factor": float(zeroth_factor),
            "zeroth_content_factor": float(zeroth_content), "poisson_and_trace_agree_at": float(consistent[0]),
            "trace_constant_over_einstein": float(-trace_content / trace_factor / (-zeroth_content / zeroth_factor)),
            "zeroth_constant_over_einstein": 1.0}


def static_split_curvature(depth):
    """The 3 + 1 split of the static metric -N^2 dt^2 + h with N = e^(-U) and h = dx^2/N^2: its Ricci scalar
    R = R[h] - 2 Delta_h N/N and R_tt = N Delta_h N, the slice's curvature R[h] from its own three-dimensional
    Christoffel symbols and Delta_h N = h^(-1/2) d_i(h^(1/2) h^ij d_j N), the static case of the 3 + 1 decomposition
    of the curvature (Gourgoulhon 2012)."""
    lapse = sp.exp(-depth)
    slice_metric = sp.eye(3) / lapse ** 2
    slice_inverse = slice_metric.inv()
    slice_ricci = ricci_tensor(slice_metric, SPACE)
    slice_scalar = sum(slice_inverse[i, j] * slice_ricci[i, j] for i in range(3) for j in range(3))
    root = sp.sqrt(slice_metric.det())
    beltrami = sum(sp.diff(root * sum(slice_inverse[i, j] * sp.diff(lapse, SPACE[j]) for j in range(3)), SPACE[i])
                   for i in range(3)) / root
    return slice_scalar - 2 * beltrami / lapse, lapse * beltrami


def trace_equation_static_part_by_split() -> dict:
    """The second route, by the 3 + 1 split of a static metric, -N^2 dt^2 + h: R = R[h] - 2 Delta_h N/N and
    R_tt = N Delta_h N, with the slice's curvature R[h] from its own three-dimensional Christoffel symbols and
    Delta_h N = h^(-1/2) d_i(h^(1/2) h^ij d_j N); at linear order each set against its source as the check does."""
    depth = sp.Function("U", real=True)(*SPACE)
    split = static_split_curvature
    scalar, time_component = split(depth)
    exact_left = sp.simplify(scalar + 2 * sp.exp(-2 * depth) * (_space_laplacian(depth) + _gradient_square(depth)))
    per_laplacian = linear_constant_factor(lambda u: split(u)[0], depth)
    time_per_laplacian = linear_constant_factor(lambda u: split(u)[1], depth)
    trace_factor, trace_content = 4 / per_laplacian, 2 / per_laplacian
    zeroth_factor, zeroth_content = -1 / time_per_laplacian, 1 / time_per_laplacian
    # the closed whole's constants, kappa mean(rho)/a with the content's factor, each over Einstein's kappa mean(rho)
    trace_over = (-trace_content / trace_factor) / (-zeroth_content / zeroth_factor)
    # Poisson's premise against the trace equation at linear order: per_laplacian (-1) = 2 + 4 Lambda/kappa
    agree = (-per_laplacian - 2) / 4
    return {"exact_terms_left": float(exact_left != 0), "trace_constant_factor": float(trace_factor),
            "trace_content_factor": float(trace_content), "zeroth_constant_factor": float(zeroth_factor),
            "zeroth_content_factor": float(zeroth_content), "poisson_and_trace_agree_at": float(agree),
            "trace_constant_over_einstein": float(trace_over), "zeroth_constant_over_einstein": 1.0}


# --- the trace equation held on the whole -----------------------------------------------------------------------------
WHOLE_DEPTH, WHOLE_CONTENT = 0.3, 0.4  # U = a sin x and rho = 1 + b sin x on the box, kappa = 1
WHOLE_POINTS = 64


def _whole_result(terms_left, weighted, uniform, integral) -> dict:
    return {"volume_element_times_curvature_minus_divergence_terms_left": terms_left,
            "constant_over_plain_mean": -0.5 * weighted, "uniform_depth_constant_over_mean": uniform,
            "curvature_over_proper_volume": integral}


def trace_on_the_whole() -> dict:
    """The check: e^(3U) R + 2 lap e^U expanded to zero, R from the four-dimensional Christoffel symbols; on the box, for
    U = a sin x and rho = 1 + b sin x, the constant the integrated trace equation fixes, -(kappa/2) times the content's
    mean weighted by e^(3U), over the plain mean, by quadrature on the periodic grid; a uniform depth's, which is
    -1/2; and the integral of e^(3U) R over the box, spectrally, relative to its largest value."""
    t = sp.Symbol("t", real=True)
    depth = sp.Function("U", real=True)(*SPACE)
    metric = field_static_metric(depth)
    ricci = ricci_tensor(metric, (t, *SPACE))
    inverse = metric.inv()
    scalar = sum(inverse[a, b] * ricci[a, b] for a in range(4) for b in range(4))
    left = sp.simplify(sp.exp(3 * depth) * scalar + 2 * _space_laplacian(sp.exp(depth)))
    x = np.arange(WHOLE_POINTS) * 2 * np.pi / WHOLE_POINTS
    u = WHOLE_DEPTH * np.sin(x)
    rho = 1 + WHOLE_CONTENT * np.sin(x)
    weight = np.exp(3 * u)
    weighted = float((weight * rho).sum() / weight.sum())
    uniform_weight = np.exp(3 * 0.7 * np.ones_like(x))
    uniform = float(-0.5 * (uniform_weight * rho).sum() / uniform_weight.sum() / rho.mean())
    k = np.fft.fftfreq(WHOLE_POINTS, 1 / WHOLE_POINTS)
    du = np.real(np.fft.ifft(1j * k * np.fft.fft(u)))
    ddu = np.real(np.fft.ifft(-(k ** 2) * np.fft.fft(u)))
    integrand = weight * (-2 * np.exp(-2 * u) * (ddu + du ** 2))
    integral = float(integrand.mean() / np.abs(integrand).max())
    return _whole_result(float(left != 0), weighted, uniform, integral)


def weighted_mean_closed_form(a, b):
    """The content 1 + b sin x averaged with the weight e^(3U), U = a sin x, over a period, in closed form:
    1 + b I_1(3a)/I_0(3a), from the modified Bessel functions' integral representation
    I_n(z) = (1/pi) int_0^pi e^(z cos t) cos(n t) dt (DLMF §10.32(i))."""
    from scipy.special import iv

    return 1 + b * iv(1, 3 * a) / iv(0, 3 * a)


def trace_on_the_whole_by_split() -> dict:
    """The second route: e^(3U) R + 2 lap e^U by the 3 + 1 split's curvature, R = R[h] - 2 Delta_h N/N; the weighted
    mean in closed form, (1 + b I_1(3a)/I_0(3a)), the uniform depth's -1/2 exactly, and the integral of a divergence
    over a closed box, zero."""
    depth = sp.Function("U", real=True)(*SPACE)
    scalar, _ = static_split_curvature(depth)
    left = sp.simplify(sp.exp(3 * depth) * scalar + 2 * _space_laplacian(sp.exp(depth)))
    a, b = WHOLE_DEPTH, WHOLE_CONTENT
    weighted = weighted_mean_closed_form(a, b)
    return _whole_result(float(left != 0), float(weighted), -0.5, 0.0)


# the closed box under each way the constant can enter: lap U = a Lambda - kappa rho, kappa = 1, the content a positive
# density of a few modes; a = -2 the trace equation's, a = 1 general relativity's 00 component's, and no constant
# Poisson's premise as stated
CONTENT_MODES = ((1, 0, 0), (0, 1, 1), (1, -1, 2))
READINGS = {"trace": -2.0, "zeroth": 1.0}


def box_content(points=GRID, seed=13):
    """A positive content density on the box's lattice, 1 + 0.3 sum_m cos(k_m . x + phi_m)/3."""
    rng = np.random.default_rng(seed)
    x = box_lattice(points)
    rho = np.ones((points, points, points))
    for k in CONTENT_MODES:
        rho += 0.1 * np.cos(k[0] * x[0] + k[1] * x[1] + k[2] * x[2] + rng.uniform(0, 2 * np.pi))
    return rho


def einstein_static_constant(rho):
    """Einstein's static relation on the box, Lambda = kappa mean(rho) at kappa = 1, the constant of his static
    universe (Einstein 1917)."""
    return rho.mean()


def _field_box(solve) -> dict:
    """The closed box's constants under each reading with a given solver, solve(right) -> (U, unmet part). The unmet
    part is linear in the constant, a Lambda - mean(rho), so the constant the box needs is read off the solve at
    Lambda = 0, and again for the content raised uniformly by a fraction SHIFT of its mean."""
    rho = box_content()
    einstein = einstein_static_constant(rho)
    change = SHIFT * einstein
    out = {}
    for name, a in READINGS.items():
        _, unmet = solve(-rho)
        lam = -unmet / a
        _, unmet_moved = solve(-(rho + change))
        moved = -unmet_moved / a
        u, left = solve(a * lam - rho)
        u_moved, _ = solve(a * moved - (rho + change))
        out[f"{name}_constant_over_einstein"] = lam / einstein
        out[f"{name}_unmet_at_its_constant"] = abs(left) / einstein
        out[f"{name}_move_over_change"] = (moved - lam) / change
        out[f"{name}_depth_change"] = float(np.abs(u_moved - u).max() / np.abs(u).max())
    _, unmet = solve(-rho)
    out["poisson_unmet_over_content"] = unmet / einstein
    out["trace_constant_negative"] = bool(out["trace_constant_over_einstein"] < 0)
    return out


def field_closed_box() -> dict:
    """The check, spectrally on the periodic box: under each reading the constant the box needs over Einstein's
    kappa mean(rho), the unmet part there, the constant's move under a uniform change of the content over the change,
    and the depth's change; with no constant, the unmet part is the content's whole mean."""
    def solve(right):
        u, unmet, _ = spectral_depth(right)
        return u, unmet
    return _field_box(solve)


def field_closed_box_by_differences() -> dict:
    """The second route, on the finite-difference lattice: the bordered system's multiplier is the unmet part."""
    laplacian = lattice_laplacian()
    return _field_box(lambda right: bordered_depth(laplacian, right))


ROUTES = [Route(closed_box_solvability, closed_box_solvability_by_differences, tolerance=1e-10),
          Route(trace_equation_static_part, trace_equation_static_part_by_split, tolerance=1e-12),
          Route(field_closed_box, field_closed_box_by_differences, tolerance=1e-10),
          Route(trace_on_the_whole, trace_on_the_whole_by_split, tolerance=1e-12)]


def NUMBERS() -> list[Number]:
    """The factor with which the trace equation enters the constant in the depth's equation, and the closed whole's
    constant under that reading over Einstein's static relation."""
    found = trace_equation_static_part()
    over = fractions.Fraction(found["trace_constant_over_einstein"]).limit_denominator(12)
    return [Number("field.trace-equation.constant-factor", fractions.Fraction(found["trace_constant_factor"]).limit_denominator(12), "exact"),
            Number("field.closed-whole.constant-over-einstein", over, "exact"),
            # the constant as a multiple of pi G rho-bar/c^2, Einstein's being 4: Table 3's field equations' cell
            Number("field.closed-whole.constant-coefficient", 4 * over, "exact")]
