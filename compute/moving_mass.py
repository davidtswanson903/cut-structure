r"""A point mass moving at velocity v, read at first order in its mass, and the preferred-frame parameters alpha1 to
alpha3 it gives, for both systems (G = c = 1).

At a field point r n, at the time the mass passes the origin, the metric's departure from flat space is read as
    h_0i = -a M v_i/r - b M (v.n) n_i/r          (first order in v)
    h_00 = 2M/r + c_phi M v^2/r + c_a M (v.n)^2/r (second order in v).
A change of time slicing t -> t + lambda d_t chi, with chi = -M|x - v t| the superpotential, moves a by lambda, b by
-lambda, c_phi by 2 lambda and c_a by -2 lambda. The parametrized post-Newtonian metric (Will 2014) of a point mass
moving at v through the frame in which it is written (the conservation-law parameters zeta and xi zero), with U the potential of
the rest-mass density over coordinate volume, M/r = U + Phi_1/2, has in its standard slicing
    a = (4 gamma + 3 + alpha1 - alpha2)/2,  b = (1 + alpha2)/2,  c_phi = 2 gamma + 1 + alpha3,  c_a = 0,
so the slicing-invariant combinations give the three parameters:
    alpha1 = 2(a + b) - 4 gamma - 4,  alpha2 = 2b - c_a - 1,  alpha3 = c_a + c_phi + 1 - 2 gamma - 2.

The field equations read moving content as its rest field boosted, h'_00 = 2U', h'_ij = 2 gamma U' delta_ij in the
mass's rest frame. The filtered system reads it from its own equations in the flow's frame: the depth from the moving
content's energy, U = M g/r with g = 1/sqrt(1 - v^2); the vector part from lap w = c_v pi p_perp with p = M g v; and the
lapse from the trace-free stress, A = eps gamma U - (3/2) kappa_e pi T_ij K_ij with T_ij = M g v_i v_j and
K_ij = -d_i d_j lap^-2 delta + delta_ij lap^-1 delta/3, lap^-1 delta = -1/(4 pi r), lap^-2 delta = -r/(8 pi); h_00 = 2A,
h_0i = w_i (compute/rate_of_strain.py gives c_v, kappa_e and eps).

The check reads the terms in closed form and the parameters through the invariant combinations. The second route
evaluates each system's metric numerically at sample field points and fits alpha1, alpha2, alpha3 and the slicing
lambda directly against the parametrized metric above, by least squares.
"""
from __future__ import annotations

from functools import cache

import numpy as np
import sympy as sp

from compute import rate_of_strain
from compute.methods import richardson_extrapolation


def alphas_from_terms(a, b, c_phi, c_a, gamma=1):
    """alpha1, alpha2 and alpha3 from a moving point mass's terms, through the slicing-invariant combinations."""
    return 2 * (a + b) - 4 * gamma - 4, 2 * b - c_a - 1, c_a + c_phi + 1 - 2 * gamma - 2


def _terms(h0x, h0z, h00, m, r, v, mu):
    """a, b, c_phi and c_a read from h_0x, h_0z (to first order in v) and h_00 (to second) at r n with
    n = (sqrt(1 - mu^2), 0, mu) and v along z."""
    def order(x, n):
        return sp.expand(sp.series(sp.simplify(x), v, 0, n + 1).removeO())
    h0x, h0z, h00 = order(h0x, 1), order(h0z, 1), order(h00, 2)
    across = sp.sqrt(1 - mu ** 2)
    b = sp.simplify(-h0x * r / (m * v * mu * across)) if h0x != 0 else sp.Integer(0)
    a = sp.simplify(-h0z * r / (m * v) - b * mu ** 2)
    second = sp.expand(h00.coeff(v, 2) * r / m)
    c_a = sp.simplify(second.coeff(mu, 2))
    return [a, b, sp.simplify(second - c_a * mu ** 2), c_a]


def boosted_rest_field_terms(gamma=1):
    """The field equations' reading, closed form: the rest field h'_00 = 2M/r', h'_ij = 2 gamma M/r' delta_ij,
    transformed to the frame in which the mass moves at v along z; at t = 0, t' = -g v z and z' = g z, so
    r'^2 = x^2 + y^2 + g^2 z^2."""
    x, z = sp.symbols("x z", real=True)
    m, r, v, mu = sp.symbols("M r v mu", positive=True)
    g = 1 / sp.sqrt(1 - v ** 2)
    rest = m / sp.sqrt(x ** 2 + g ** 2 * z ** 2)
    # h_mu_nu = (d x'^alpha/d x^mu)(d x'^beta/d x^nu) h'_alpha_beta, with dt'/dt = g, dt'/dz = -g v, dz'/dt = -g v,
    # dz'/dz = g
    h00 = g ** 2 * 2 * rest + g ** 2 * v ** 2 * 2 * gamma * rest
    h0z = g * (-g * v) * 2 * rest + (-g * v) * g * 2 * gamma * rest
    point = {x: r * sp.sqrt(1 - mu ** 2), z: r * mu}
    return _terms(sp.Integer(0), h0z.subs(point), h00.subs(point), m, r, v, mu)


def filtered_system_terms(gamma=1):
    """The filtered system's reading, closed form, from its depth, vector part and lapse at the coefficients its
    rate-of-strain premise fixes."""
    found = rate_of_strain.first_order_coefficients(gamma)
    c_v, kappa_e, eps = (sp.nsimplify(found[k]) for k in ("vector_part_coefficient", "kappa_e", "eps"))
    x, y, z = sp.symbols("x y z", real=True)
    m, r, v, mu = sp.symbols("M r v mu", positive=True)
    places = (x, y, z)
    distance = sp.sqrt(x ** 2 + y ** 2 + z ** 2)
    inverse, inverse_laplacian_squared = -1 / (4 * sp.pi * distance), -distance / (8 * sp.pi)
    g = 1 / sp.sqrt(1 - v ** 2)
    velocity = (0, 0, v)
    depth = m * g / distance
    stress = sum(m * g * velocity[i] * velocity[j] * (-sp.diff(inverse_laplacian_squared, places[i], places[j])
                                                      + (inverse / 3 if i == j else 0))
                 for i in range(3) for j in range(3))
    lapse = eps * gamma * depth - sp.Rational(3, 2) * kappa_e * sp.pi * stress
    current = [m * g * c for c in velocity]
    along = sum(current[j] * sp.diff(inverse_laplacian_squared, places[j]) for j in range(3))
    shift = [c_v * sp.pi * (current[i] * inverse - sp.diff(along, places[i])) for i in range(3)]
    point = {x: r * sp.sqrt(1 - mu ** 2), y: 0, z: r * mu}
    return _terms(shift[0].subs(point), shift[2].subs(point), 2 * lapse.subs(point), m, r, v, mu)


@cache
def closed_form(system: str, gamma=1) -> dict:
    """A system's terms and parameters in closed form: 'field' or 'filtered'."""
    terms = boosted_rest_field_terms(gamma) if system == "field" else filtered_system_terms(gamma)
    alphas = alphas_from_terms(*terms, gamma)
    return {"terms": [float(t) for t in terms], "alphas": [float(a) for a in alphas]}


# --- the second route: each metric numerically at sample points, fitted directly against the parametrized metric ---
SAMPLES = [(r, mu) for r in (1.0, 2.0) for mu in (-0.9, -0.5, 0.0, 0.3, 0.7, 1.0)]


def _lorentz(v):
    """The Lorentz transformation to the rest frame of content moving at v along z, x' = L x on (t, x, y, z)."""
    g = 1 / np.sqrt(1 - v * v)
    out = np.eye(4)
    out[0, 0] = out[3, 3] = g
    out[0, 3] = out[3, 0] = -g * v
    return out


def field_metric(mass, v, r, mu, gamma=1.0):
    """The field equations' metric perturbation at (t = 0, r n), numerically: the linear rest field at the point's
    rest-frame position, carried back by the Lorentz matrices."""
    point = np.array([0.0, r * np.sqrt(1 - mu * mu), 0.0, r * mu])
    lam = _lorentz(v)
    rest = lam @ point
    u = mass / np.linalg.norm(rest[1:])
    h_rest = np.diag([2 * u, 2 * gamma * u, 2 * gamma * u, 2 * gamma * u])
    return lam.T @ h_rest @ lam


def filtered_metric(mass, v, r, mu, gamma=1.0):
    """The filtered system's metric perturbation at (t = 0, r n), numerically from its kernels: the depth, the lapse
    with its trace-free stress, and the vector part's closed form w = -(c_v/8)(p/r)(e_z + (n.e_z) n)."""
    found = rate_of_strain.first_order_coefficients(gamma)
    c_v, kappa_e, eps = found["vector_part_coefficient"], found["kappa_e"], found["eps"]
    g = 1 / np.sqrt(1 - v * v)
    n = np.array([np.sqrt(1 - mu * mu), 0.0, mu])
    depth = mass * g / r
    # T_ij K_ij for T = M g v^2 e_z e_z: K_zz = (1 - mu^2)/(8 pi r) - 1/(12 pi r)
    stress = mass * g * v * v * ((1 - mu * mu) / (8 * np.pi * r) - 1 / (12 * np.pi * r))
    lapse = eps * gamma * depth - 1.5 * kappa_e * np.pi * stress
    shift = -(c_v / 8) * (mass * g * v / r) * (np.array([0.0, 0.0, 1.0]) + mu * n)
    h = np.zeros((4, 4))
    h[0, 0] = 2 * lapse
    h[0, 1:] = h[1:, 0] = shift
    return h


def fitted_alphas(metric, gamma=1.0, mass=1e-6, speed=2e-3):
    """alpha1, alpha2, alpha3 and the slicing lambda fitted against the parametrized metric of a moving point mass:
    the fit at the speeds v and v/2, extrapolated to zero speed (Richardson's step, the fit's error being of order
    v^2)."""
    fast, slow = _fit_at_speed(metric, gamma, mass, speed), _fit_at_speed(metric, gamma, mass, speed / 2)
    return [richardson_extrapolation(a, b, 2) for a, b in zip(fast, slow)]


def _fit_at_speed(metric, gamma, mass, speed):
    """The fit at one speed, by least squares over the sample points: the parts first order in M (central differences
    in M) and odd in v for h_0i, even and second order in v for h_00 (central differences in v)."""
    rows, right = [], []
    for r, mu in SAMPLES:
        n = np.array([np.sqrt(1 - mu * mu), 0.0, mu])
        first = {s: (metric(mass, s * speed, r, mu, gamma) - metric(-mass, s * speed, r, mu, gamma)) / (2 * mass)
                 for s in (-1, 0, 1)}
        odd = (first[1] - first[-1]) / 2
        even = (first[1] + first[-1]) / 2 - first[0]
        along = speed * mu
        for i in (0, 2):
            v_i = speed if i == 2 else 0.0
            # h_0i = -[(4g+3+a1-a2)/2 + lam] v_i/r - [(1+a2)/2 - lam] (v.n) n_i/r
            rows.append([-v_i / (2 * r), (v_i - along * n[i]) / (2 * r), 0.0, -(v_i - along * n[i]) / r])
            right.append(odd[0, i + 1] + (4 * gamma + 3) / 2 * v_i / r + along * n[i] / (2 * r))
        # h_00's second order: [2g + 1 + a3 + 2 lam] v^2/r - 2 lam (v.n)^2/r
        rows.append([0.0, 0.0, speed ** 2 / r, 2 * (speed ** 2 - along ** 2) / r])
        right.append(even[0, 0] - (2 * gamma + 1) * speed ** 2 / r)
    solution = np.linalg.lstsq(np.array(rows), np.array(right), rcond=None)[0]
    return [float(x) for x in solution]


def GOLDEN() -> dict:
    """The outputs in brief: each system's terms and parameters in closed form, and the fitted ones."""
    return {"closed_form": {s: closed_form(s) for s in ("field", "filtered")},
            "fitted": {"field": fitted_alphas(field_metric), "filtered": fitted_alphas(filtered_metric)}}
