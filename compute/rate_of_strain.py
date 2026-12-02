r"""The filtered system's first-order coefficients, from its premise that gravity is a level's reading of the flow
beneath: the rate of strain of its rulers, K_ij = d_(i w_j) - gamma delta_ij d_t U, responds to the content beneath
with one coefficient for each part.

Everything is read on a plane wave e^(i(k z - omega t)), in units with c = 1 and coefficients as multiples of pi G.
U is the clocks' depth and gamma U the rulers'; w the vector part; h the tensor part, transverse and traceless.

  - The vector part: the general first-order operator a d_j K_ij + b d_i K must not see a change of time slicing,
    w -> w + grad(chi), which fixes b = -a; the depth's Poisson equation, lap U = -4 pi G rho, with continuity,
    d_t rho + div p = 0, fixes its coefficient kappa_v = 8 pi G gamma a; its transverse part then reads
    lap w_perp = c_v pi G p_perp with c_v = 16 gamma.
  - The tensor part: the strain's evolution, d_t K_ij = -d_i d_j Phi + eps R_ij - kappa_e T_ij + delta_ij (...), with
    the rulers' curvature R_ij = (k_i k_j + delta_ij k^2) gamma U + (k^2/2) h_ij. Its transverse part with Euler,
    d_t p_i + d_j T_ij = 0, and the vector part's constraint fixes kappa_e = kappa_v; its static traceless longitudinal
    part with the clocks' Phi = -U fixes eps = 1/gamma; its transverse-traceless part is then
    (-d_t^2 + eps lap) h = -2 kappa_e T^TT, waves at speed sqrt(eps) = gamma^(-1/2) with the coefficient
    c_t = 2 kappa_e/(pi G) = 16 gamma.
  - The lapse of moving content: the evolution's trace-free longitudinal part, in the slicing where the vector part is
    transverse, has no part from the rulers' rate, and fixes the lapse's depth A = eps gamma U - (3/2) kappa_e
    (T_zz - T_kk/3)/k^2, the rulers' depth read through eps less the content's trace-free stress along the wave.
"""
from __future__ import annotations

from functools import cache

import sympy as sp


def strain_of_mode(k, w, omega, gamma, u):
    """The rate of strain of a mode, K_ij = (i/2)(k_i w_j + k_j w_i) + i omega gamma U delta_ij, the Fourier form of
    d_(i w_j) - gamma delta_ij d_t U."""
    return sp.I / 2 * (k * w.T + w * k.T) + sp.I * omega * gamma * u * sp.eye(3)


@cache
def vector_part(gamma=1):
    """The vector part's coefficients at the rulers' gamma: b/a from slicing invariance, kappa_v/(pi G a) from the
    depth's Poisson equation with continuity, and c_v, the coefficient of lap w_perp = c_v pi G p_perp."""
    k, omega, g = sp.symbols("k omega G", positive=True)
    wx, wy, wz, u, rho, pz, chi, a, b = sp.symbols("w_x w_y w_z U rho p_z chi a b")
    kv, w = sp.Matrix([0, 0, k]), sp.Matrix([wx, wy, wz])
    strain = strain_of_mode(kv, w, omega, gamma, u)
    operator = a * sp.I * strain * kv + b * sp.I * kv * strain.trace()
    shifted = operator.subs(wz, wz + sp.I * k * chi)
    b_of_a = sp.solve(sp.expand(shifted[2] - operator[2]).coeff(chi), b)[0]
    operator = sp.expand(operator.subs(b, b_of_a))
    along = operator[2].subs(u, 4 * sp.pi * g * rho / k ** 2).subs(rho, k * pz / omega)
    kappa = sp.simplify(along / pz)
    half = sp.simplify(-operator[0].coeff(wx) / k ** 2)
    return {"b_over_a": sp.simplify(b_of_a / a), "kappa_over_pi_g_a": sp.simplify(kappa / (sp.pi * g * a)),
            "vector_part_coefficient": sp.simplify(kappa / half / (sp.pi * g)),
            "slicing_left": sp.simplify(along.coeff(wz))}


@cache
def tensor_part(gamma=1):
    """The tensor part's coefficients at the rulers' gamma: kappa_e/kappa_v, eps, the free waves' speed squared, and
    c_t, the coefficient of box h^TT = -c_t pi G T^TT."""
    k, omega = sp.symbols("k omega", positive=True)
    px, kv_, ke, eps, u, h, t_tt, s2 = sp.symbols("p_x kappa_v kappa_e epsilon U h T s2")
    wx = -2 * kv_ * px / k ** 2                       # the vector constraint's transverse part, (a/2) lap w = kappa_v p
    txz = omega * px / k                              # Euler on the mode: -i omega p_x + i k T_xz = 0
    ratio = sp.solve(sp.Eq(-sp.I * omega * (sp.I / 2 * k * wx), -ke * txz), ke)[0] / kv_
    eps_value = sp.solve(sp.Eq(sp.Rational(2, 3) * k ** 2 * (-u) + eps * sp.Rational(2, 3) * k ** 2 * gamma * u, 0), eps)[0]
    rate = -sp.I * omega * (sp.I * omega / 2 * h)     # d_t K^TT with K^TT = -(1/2) d_t h
    forced = sp.solve(sp.Eq(rate, eps_value * k ** 2 / 2 * h - ke * t_tt), h)[0]
    coefficient = sp.simplify((-forced * (omega ** 2 - eps_value * k ** 2) / t_tt).subs(ke, ratio * kv_) / kv_)
    free = sp.solve(sp.Eq(rate.subs(omega, sp.sqrt(s2) * k), eps_value * k ** 2 / 2 * h), s2)[0]
    kappa_v = vector_part(gamma)["kappa_over_pi_g_a"]   # in units pi G, at a = 1
    return {"kappa_e_over_kappa_v": sp.simplify(ratio), "eps": sp.simplify(eps_value),
            "speed_squared": sp.simplify(free), "tensor_part_coefficient": sp.simplify(coefficient * kappa_v)}


@cache
def lapse_of_moving_content(gamma=1):
    """The lapse's depth from the evolution's trace-free longitudinal part, A = eps gamma U - (3/2) kappa_e
    (T_zz - T_kk/3)/k^2, in the slicing where the vector part is transverse: A as a sympy expression in U, the stress's
    components, k, eps and kappa_e, and the rulers' rate's part, which vanishes."""
    k, omega = sp.symbols("k omega", positive=True)
    u, eps, ke, phi, wx, wy = sp.symbols("U epsilon kappa_e Phi w_x w_y")
    names = "xyz"
    stress = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"T_{names[min(i, j)]}{names[max(i, j)]}"))
    kv, w = sp.Matrix([0, 0, k]), sp.Matrix([wx, wy, 0])
    rate = -sp.I * omega * strain_of_mode(kv, w, omega, gamma, u)
    curvature = (kv * kv.T + k ** 2 * sp.eye(3)) * gamma * u
    right = kv * kv.T * phi + eps * curvature - ke * stress
    along = kv * kv.T / k ** 2 - sp.eye(3) / 3

    def longitudinal_trace_free_part(m):
        return sp.expand(sum(along[i, j] * m[i, j] for i in range(3) for j in range(3)))
    rate_part = sp.simplify(longitudinal_trace_free_part(rate))
    solved = sp.solve(sp.Eq(rate_part, longitudinal_trace_free_part(right)), phi)[0]
    return {"lapse_depth": sp.expand(-solved), "rate_part": rate_part, "symbols": (u, stress, k, eps, ke)}


def first_order_coefficients(gamma=1) -> dict[str, float]:
    """The filtered system's first-order coefficients at the rulers' gamma: the vector part's c_v, the tensor part's
    c_t, kappa_e and kappa_v in units of pi G, eps, and the waves' speed over c."""
    vector, tensor = vector_part(gamma), tensor_part(gamma)
    kappa_v = vector["kappa_over_pi_g_a"]
    return {"vector_part_coefficient": float(vector["vector_part_coefficient"]), "tensor_part_coefficient": float(tensor["tensor_part_coefficient"]),
            "kappa_v": float(kappa_v), "kappa_e": float(tensor["kappa_e_over_kappa_v"] * kappa_v),
            "eps": float(tensor["eps"]), "speed_of_waves": float(sp.sqrt(tensor["speed_squared"]))}


def GOLDEN() -> dict:
    """The outputs in brief: the coefficients at gamma = 1, and the lapse's depth as written."""
    lapse = lapse_of_moving_content()
    return {"coefficients": first_order_coefficients(), "lapse_depth": str(lapse["lapse_depth"]), "rate_part": str(lapse["rate_part"])}
