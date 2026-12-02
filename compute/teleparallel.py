r"""The teleparallel identity: the metric's scalar curvature is minus the torsion scalar plus a divergence, so the
two Lagrangians differ by a total divergence (Aldrovandi and Pereira 2013),
    R = -T + (2/e) d_mu(e T^mu),                                                                             (13)
for a tetrad e^a_mu with the metric g = e^T eta e, eta = diag(-1, 1, 1, 1), and the flat connection whose torsion is
    T^rho_(mu nu) = e_a^rho (d_mu e^a_nu - d_nu e^a_mu),  T_mu = T^nu_(nu mu),
    T = (1/4) T^(rho mu nu) T_(rho mu nu) + (1/2) T^(rho mu nu) T_(nu mu rho) - T_mu T^mu,                      (12)
e = det e^a_mu, the tetrad with its indices exchanged its inverse, indices moved by the metric; R is built from the
metric's Christoffel symbols with R_(sigma nu) = d_rho Gamma^rho_(nu sigma) - d_nu Gamma^rho_(rho sigma)
+ Gamma^rho_(rho lambda) Gamma^lambda_(nu sigma) - Gamma^rho_(nu lambda) Gamma^lambda_(rho sigma), so a sphere's is
positive.

The check proves (13) for every tetrad. Each term is a scalar under a change of coordinates (R and T as scalars, and
(1/e) d_mu(e V^mu) as the divergence of a vector), so a linear change of coordinates that sets the tetrad to the
identity at a point leaves each unchanged; there (13) is a polynomial identity in the tetrad's first derivatives
d_k e^a_mu (64 of them) and second derivatives d_k d_l e^a_mu (160, symmetric in k and l), expanded symbolically to
zero. Flipping the sign of the torsion scalar or of the divergence leaves terms, so the signs are the identity's.

The second route evaluates both sides numerically for random tetrads, general at the point (no change of coordinates),
with their first and second derivatives, in the distribution the paper's earlier check drew them from.
"""
from __future__ import annotations

import itertools
from functools import cache

import numpy as np
import sympy as sp

from compute.routes import Route

DIMENSION = 4
SIGNATURE = (-1, 1, 1, 1)
TETRADS = 5
SPREAD = 0.3
RELATIVE = 1e-3  # a flipped sign counts as failing when it leaves a residual this large relative to max(1, |R|)


# --- the identity at a point where the tetrad is the identity, symbolically ---------------------------------------
def _derivative_symbols():
    """The tetrad's first derivatives d_k e^a_mu and its second d_k d_l e^a_mu (symmetric in k, l) at the point."""
    n = DIMENSION
    first = {(k, a, m): sp.Symbol(f"d{k}e{a}{m}") for k, a, m in itertools.product(range(n), repeat=3)}
    second = {}
    for k in range(n):
        for l in range(k, n):
            for a, m in itertools.product(range(n), repeat=2):
                second[(k, l, a, m)] = second[(l, k, a, m)] = sp.Symbol(f"d{k}d{l}e{a}{m}")
    return first, second


def _delta(i, j):
    return 1 if i == j else 0


def curvature_at_identity(first, second) -> sp.Expr:
    """R at the point from the metric g = e^T eta e with e the identity there: g = eta, its derivatives from the
    tetrad's, then the Christoffel symbols, their derivatives and the Ricci tensor traced."""
    n, s = DIMENSION, SIGNATURE
    dg = {(k, m, v): sum(s[a] * (first[(k, a, m)] * _delta(a, v) + _delta(a, m) * first[(k, a, v)]) for a in range(n))
          for k, m, v in itertools.product(range(n), repeat=3)}
    ddg = {(k, l, m, v): sum(s[a] * (second[(k, l, a, m)] * _delta(a, v) + first[(k, a, m)] * first[(l, a, v)]
                                     + first[(l, a, m)] * first[(k, a, v)] + _delta(a, m) * second[(k, l, a, v)])
                             for a in range(n))
           for k, l, m, v in itertools.product(range(n), repeat=4)}
    dginv = {(k, m, v): -s[m] * dg[(k, m, v)] * s[v] for k, m, v in itertools.product(range(n), repeat=3)}
    half = sp.Rational(1, 2)
    gamma = {(r, m, v): half * s[r] * (dg[(m, r, v)] + dg[(v, r, m)] - dg[(r, m, v)])
             for r, m, v in itertools.product(range(n), repeat=3)}
    dgamma = {(k, r, m, v): half * sum(dginv[(k, r, t)] * (dg[(m, t, v)] + dg[(v, t, m)] - dg[(t, m, v)]) for t in range(n))
              + half * s[r] * (ddg[(k, m, r, v)] + ddg[(k, v, r, m)] - ddg[(k, r, m, v)])
              for k, r, m, v in itertools.product(range(n), repeat=4)}
    total = 0
    for sigma in range(n):  # the inverse metric is diagonal at the point, so only R_(sigma sigma) enters
        ricci = 0
        for r in range(n):
            ricci += dgamma[(r, r, sigma, sigma)] - dgamma[(sigma, r, r, sigma)]
            for l in range(n):
                ricci += gamma[(r, r, l)] * gamma[(l, sigma, sigma)] - gamma[(r, sigma, l)] * gamma[(l, r, sigma)]
        total += s[sigma] * ricci
    return sp.expand(total)


def torsion_terms_at_identity(first, second) -> tuple[sp.Expr, sp.Expr]:
    """The torsion scalar T of (12) and the divergence (2/e) d_mu(e T^mu) at the point where e is the identity, the
    teleparallel equivalent's torsion scalar (Aldrovandi and Pereira 2013)."""
    n, s = DIMENSION, SIGNATURE
    torsion = {(r, m, v): first[(m, r, v)] - first[(v, r, m)] for r, m, v in itertools.product(range(n), repeat=3)}
    # d_k T^r_(m v): the inverse tetrad's derivative there is -d_k e^r_a, times the bracket, plus the second derivatives
    dtorsion = {(k, r, m, v): sum(-first[(k, r, a)] * (first[(m, a, v)] - first[(v, a, m)]) for a in range(n))
                + second[(k, m, r, v)] - second[(k, v, r, m)]
                for k, r, m, v in itertools.product(range(n), repeat=4)}
    lowered = {(r, m, v): s[r] * torsion[(r, m, v)] for r, m, v in torsion}
    raised = {(r, m, v): torsion[(r, m, v)] * s[m] * s[v] for r, m, v in torsion}
    vector = [sum(torsion[(v, v, m)] for v in range(n)) for m in range(n)]
    dvector = {(k, m): sum(dtorsion[(k, v, v, m)] for v in range(n)) for k, m in itertools.product(range(n), repeat=2)}
    triples = list(itertools.product(range(n), repeat=3))
    scalar = (sp.Rational(1, 4) * sum(raised[t] * lowered[t] for t in triples)
              + sp.Rational(1, 2) * sum(raised[(r, m, v)] * lowered[(v, m, r)] for r, m, v in triples)
              - sum(vector[m] * s[m] * vector[m] for m in range(n)))
    # d_m T^m = d_m g^(m a) T_a + g^(m a) d_m T_a, with d_k g^(m a) = -s_m d_k g_(m a) s_a; and d_m e/e = d_m e^a_a there
    dg = lambda k, m, v: sum(s[a] * (first[(k, a, m)] * _delta(a, v) + _delta(a, m) * first[(k, a, v)]) for a in range(n))
    divergence = sum(sum(-s[m] * dg(m, m, a) * s[a] * vector[a] for a in range(n)) + s[m] * dvector[(m, m)] for m in range(n))
    divergence += sum(sum(first[(m, a, a)] for a in range(n)) * s[m] * vector[m] for m in range(n))
    return sp.expand(scalar), sp.expand(2 * divergence)


@cache
def _symbolic():
    first, second = _derivative_symbols()
    return curvature_at_identity(first, second), *torsion_terms_at_identity(first, second)


def teleparallel_identity() -> dict:
    """The check: R + T - (2/e) d_mu(e T^mu) expanded to zero at a point, for every tetrad's derivatives there; and
    with either sign flipped, terms left."""
    curvature, scalar, divergence = _symbolic()
    residual = sp.expand(curvature - (-scalar + divergence))
    return {"residual": float(len(residual.args)) if residual != 0 else 0.0,
            "relative_residuals": [0.0] * TETRADS,
            "fails_with_the_torsion_scalar_flipped": sp.expand(curvature - (scalar + divergence)) != 0,
            "fails_with_the_divergence_flipped": sp.expand(curvature - (-scalar - divergence)) != 0}


# --- the identity at random tetrads, numerically ---------------------------------------------------------------------
def random_tetrad(seed):
    """A tetrad at a point, e^a_mu = 1 + spread x normal, its first derivatives d_k e^a_mu and its second d_k d_l e^a_mu
    (symmetrized in k and l), all drawn with the given seed in that order."""
    rng = np.random.default_rng(seed)
    n = DIMENSION
    value = np.eye(n) + SPREAD * rng.normal(size=(n, n))
    first = SPREAD * rng.normal(size=(n, n, n))
    second = SPREAD * rng.normal(size=(n, n, n, n))
    return value, first, (second + second.transpose(1, 0, 2, 3)) / 2


def both_sides(value, first, second):
    """R, the torsion scalar and the divergence term at a point, from the tetrad e[a, m], its derivatives d[k, a, m]
    and dd[k, l, a, m] (the teleparallel equivalent's torsion scalar, Aldrovandi and Pereira 2013)."""
    eta = np.diag(SIGNATURE).astype(float)
    n = DIMENSION
    metric = value.T @ eta @ value
    dmetric = np.einsum("kam,ab,bv->kmv", first, eta, value) + np.einsum("am,ab,kbv->kmv", value, eta, first)
    ddmetric = (np.einsum("klam,ab,bv->klmv", second, eta, value) + np.einsum("kam,ab,lbv->klmv", first, eta, first)
                + np.einsum("lam,ab,kbv->klmv", first, eta, first) + np.einsum("am,ab,klbv->klmv", value, eta, second))
    inverse = np.linalg.inv(metric)
    dinverse = -np.einsum("ma,kab,bv->kmv", inverse, dmetric, inverse)
    lowered = 0.5 * (np.einsum("msv->smv", dmetric) + np.einsum("vsm->smv", dmetric) - dmetric)  # Gamma_(s m v)
    dlowered = 0.5 * (np.einsum("kmsv->ksmv", ddmetric) + np.einsum("kvsm->ksmv", ddmetric) - ddmetric)
    gamma = np.einsum("rs,smv->rmv", inverse, lowered)
    dgamma = np.einsum("krs,smv->krmv", dinverse, lowered) + np.einsum("rs,ksmv->krmv", inverse, dlowered)
    ricci = (np.einsum("rrvs->sv", dgamma) - np.einsum("vrrs->sv", dgamma)
             + np.einsum("rrl,lvs->sv", gamma, gamma) - np.einsum("rvl,lrs->sv", gamma, gamma))
    curvature = float(np.einsum("sv,sv->", inverse, ricci))
    tetrad_inverse = np.linalg.inv(value)  # e_a^r as [r, a]
    dtetrad_inverse = -np.einsum("ra,kab,bs->krs", tetrad_inverse, first, tetrad_inverse)
    bracket = np.einsum("mav->amv", first) - np.einsum("vam->amv", first)  # d_m e^a_v - d_v e^a_m, as [a, m, v]
    dbracket = np.einsum("kmav->kamv", second) - np.einsum("kvam->kamv", second)
    torsion = np.einsum("ra,amv->rmv", tetrad_inverse, bracket)
    dtorsion = np.einsum("kra,amv->krmv", dtetrad_inverse, bracket) + np.einsum("ra,kamv->krmv", tetrad_inverse, dbracket)
    down = np.einsum("rs,smv->rmv", metric, torsion)
    up = np.einsum("rmv,ma,vb->rab", torsion, inverse, inverse)
    vector = np.einsum("vvm->m", torsion)
    dvector = np.einsum("kvvm->km", dtorsion)
    scalar = float(0.25 * np.einsum("rmv,rmv->", up, down) + 0.5 * np.einsum("rmv,vmr->", up, down)
                   - vector @ inverse @ vector)
    # (2/e) d_m(e T^m) = 2 (d_m T^m + (d_m e/e) T^m), with T^m = g^(m a) T_a and d_m e/e = tr(e^-1 d_m e)
    log_derivative = np.array([np.trace(tetrad_inverse @ first[k]) for k in range(n)])
    up_vector = inverse @ vector
    divergence = 2 * (sum(dinverse[m, m] @ vector + inverse[m] @ dvector[m] for m in range(n)) + log_derivative @ up_vector)
    return curvature, scalar, float(divergence)


def teleparallel_identity_numerically() -> dict:
    """The second route: both sides of (13) at random tetrads, general at the point; each residual relative to
    max(1, |R|), and whether a flipped sign leaves one past RELATIVE."""
    found, flipped_scalar, flipped_divergence = [], [], []
    for seed in range(TETRADS):
        curvature, scalar, divergence = both_sides(*random_tetrad(seed))
        size = max(1.0, abs(curvature))
        found.append(abs(curvature - (-scalar + divergence)) / size)
        flipped_scalar.append(abs(curvature - (scalar + divergence)) / size)
        flipped_divergence.append(abs(curvature - (-scalar - divergence)) / size)
    return {"residual": max(found), "relative_residuals": found,
            "fails_with_the_torsion_scalar_flipped": min(flipped_scalar) > RELATIVE,
            "fails_with_the_divergence_flipped": min(flipped_divergence) > RELATIVE}


ROUTES = [Route(teleparallel_identity, teleparallel_identity_numerically, tolerance=1e-10)]
