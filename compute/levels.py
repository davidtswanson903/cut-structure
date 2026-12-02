r"""The field equations' regress: the lapse across n nested levels sharing the depth, and its beta.

Within one level the square root of the lapse is harmonic away from content, so one level's lapse is N_1 = (1 - U/2)^2;
across nested levels the lapses multiply, so n levels sharing the depth U, each reading U/n, read
N_n = (1 - U/2n)^(2n), which tends to e^(-U) as n grows: the regress's fixed point, the exponential metric. With clocks
at the lapse and rulers contracted by it, A = N^2, and A = 1 - 2U + 2 beta U^2 + ... gives beta_n = 1 - 1/4n: one
level's 3/4, and 1 only at the fixed point.

The check expands N_n^2 symbolically and takes the limit; the second route convolves the binomial series of N_n exactly
in rational arithmetic and reaches the limit numerically by Richardson's extrapolation in 1/n.

Since beta_n < 1 at every finite count, the band the planetary ephemerides allow for beta bounds the count from below:
n >= 1/(4D), D the band's lower edge's distance below one, at the paper's two standard deviations
(compute/inputs/conformance.toml), read from the record (records/planetary-ephemerides.beta.yaml) through
compute/conformance: the form the paper cites for the number it prints, and every form the record carries for the
conformance table; the check takes the closed form, the second route searches upward over n.
"""
from __future__ import annotations

import fractions
import math

import numpy as np
import sympy as sp

from compute import conformance
from compute.methods import five_point_second_derivative, richardson_extrapolation
from compute.numbers import Number
from compute.routes import Route

LEVELS = (1, 2, 3, 4, 8, 16)


def lapse_at_n_levels(u, levels):
    """N_n = (1 - U/2n)^(2n), the lapse across n levels sharing the depth."""
    return (1 - u / (2 * levels)) ** (2 * levels)


def fixed_point_lapse(u):
    """The regress's fixed point, N = e^(-U)."""
    return sp.exp(-u) if isinstance(u, sp.Basic) else math.exp(-u)


def beta_from_lapse(n_of_u) -> sp.Expr:
    """beta from a lapse, A = N^2 = 1 - 2U + 2 beta U^2 + ..., exact (the parametrized post-Newtonian form, Will
    2014)."""
    u = sp.Symbol("U")
    return sp.series(n_of_u(u) ** 2, u, 0, 3).removeO().coeff(u, 2) / 2


def beta_at_levels(levels: int) -> fractions.Fraction:
    """beta_n = 1 - 1/4n, in closed form."""
    return 1 - fractions.Fraction(1, 4 * levels)


def beta_by_binomial_series(levels: int) -> fractions.Fraction:
    """beta_n from the binomial series of N_n = sum_k C(2n, k) (-U/2n)^k, squared by convolution in rational
    arithmetic: A's U^2 coefficient over two."""
    term = [fractions.Fraction(math.comb(2 * levels, k)) * fractions.Fraction(-1, 2 * levels) ** k for k in range(3)]
    quadratic = sum(term[i] * term[2 - i] for i in range(3))
    return quadratic / 2


def lapse_across_levels() -> dict:
    """The check: beta at 1, 2, 3, 4, 8 and 16 levels and at the fixed point by A's series, the limit of N_n, and
    beta_n's closed form against each."""
    n = sp.Symbol("n", positive=True)
    u = sp.Symbol("U")
    general = sp.simplify(sp.series(lapse_at_n_levels(u, n) ** 2, u, 0, 3).removeO().coeff(u, 2) / 2)
    limit = sp.simplify(sp.limit(lapse_at_n_levels(u, n), n, sp.oo) - fixed_point_lapse(u))
    return {"beta": [float(beta_from_lapse(lambda x, k=k: lapse_at_n_levels(x, k))) for k in LEVELS],
            "beta_at_the_fixed_point": float(beta_from_lapse(fixed_point_lapse)),
            "closed_form_left": float(sp.simplify(general - (1 - 1 / (4 * n))) != 0), "limit_left": float(limit)}


def lapse_across_levels_by_series() -> dict:
    """The second route: each beta_n by the binomial series exactly, the fixed point's from e^(-U)'s own series,
    (1 - 2U + 2U^2 ...), and the limit of N_n at U = 0.3 by Richardson's extrapolation of N_n and N_2n."""
    u = 0.3
    big = 2 ** 20

    def accurate(levels):  # N_n = exp(2n log(1 - U/2n)), its precision kept at large n
        return math.exp(2 * levels * math.log1p(-u / (2 * levels)))
    extrapolated = richardson_extrapolation(accurate(big), accurate(2 * big), 1)
    fixed = fractions.Fraction(2 ** 2, 2) / 2  # e^(-2U) = sum (-2U)^k/k!, its U^2 coefficient over two
    return {"beta": [float(beta_by_binomial_series(k)) for k in LEVELS], "beta_at_the_fixed_point": float(fixed),
            "closed_form_left": float(any(beta_by_binomial_series(k) != beta_at_levels(k) for k in LEVELS)),
            "limit_left": abs(extrapolated - fixed_point_lapse(u))}


def one_level_beta() -> fractions.Fraction:
    """The check for one level: N = (1 - U/2)^2, A = N^2 = (1 - U/2)^4, beta by its series."""
    value = beta_from_lapse(lambda x: lapse_at_n_levels(x, 1))
    return fractions.Fraction(int(sp.numer(value)), int(sp.denom(value)))


def one_level_beta_by_expansion() -> float:
    """The second route for one level: A = (1 - U/2)^4 sampled at small U, its second derivative at zero by the
    five-point difference, over four."""
    h = 1e-3

    def squared_lapse(x):
        return lapse_at_n_levels(x, 1) ** 2
    return five_point_second_derivative(squared_lapse, 0.0, h) / 4


def level_lapse(share):
    """One level's lapse for its share u of the depth, the square root harmonic within the level: (1 - u/2)^2."""
    return (1 - share / 2) ** 2


def lapses_multiply_across_levels() -> dict:
    """The check for the field equations' cut structure: n levels each reading the share U/n, their lapses
    multiplied, are N_n, so ln N adds over the levels; and their product's limit, the regress's fixed point, is the
    exponential metric's lapse, e^(-U), whose own levels are again e^(-u) each (the fixed point the same at every
    cut)."""
    u, n = sp.symbols("U n", positive=True)
    root = sp.Symbol("t", positive=True)  # t = 1 - U/2n, positive where each level's share keeps its lapse positive
    share = 2 * n * (1 - root)
    product = sp.simplify(sp.powdenest(level_lapse(share / n) ** n, force=True) - lapse_at_n_levels(share, n))
    logs = sp.simplify(sp.expand_log(sp.log(level_lapse(share / n) ** n), force=True)
                       - sp.expand_log(n * sp.log(level_lapse(share / n)), force=True))
    limit = sp.simplify(sp.limit(level_lapse(u / n) ** n, n, sp.oo) - fixed_point_lapse(u))
    same = sp.simplify(fixed_point_lapse(u / n) ** n - fixed_point_lapse(u))
    return {"product_left": float(product != 0), "logs_left": float(logs != 0), "limit_left": float(limit),
            "fixed_point_left": float(same != 0)}


def lapses_multiply_across_levels_numerically(depths=(0.1, 0.5, 1.3), counts=(1, 2, 7, 40)) -> dict:
    """The second route: the levels' lapses multiplied one by one against N_n, the logs summed against ln N_n, the
    product at 2^20 levels against e^(-U) by Richardson's step, and e^(-u) multiplied over n levels against e^(-U)."""
    product = logs = same = 0.0
    for u in depths:
        for n in counts:
            lapses = [level_lapse(u / n) for _ in range(n)]
            product = max(product, abs(math.prod(lapses) / lapse_at_n_levels(u, n) - 1))
            logs = max(logs, abs(sum(math.log(x) for x in lapses) - math.log(lapse_at_n_levels(u, n))))
            same = max(same, abs(math.prod(fixed_point_lapse(u / n) for _ in range(n)) / fixed_point_lapse(u) - 1))
    big = 2 ** 20
    accurate = lambda u, k: math.exp(2 * k * math.log1p(-u / (2 * k)))  # (1 - u/2k)^(2k), its precision kept
    limit = max(abs(richardson_extrapolation(accurate(u, big), accurate(u, 2 * big), 1) - fixed_point_lapse(u))
                for u in depths)
    return {"product_left": float(product > 1e-12), "logs_left": float(logs > 1e-12), "limit_left": limit,
            "fixed_point_left": float(same > 1e-12)}


# --- the lower bound on the levels ---------------------------------------------------------------------------------
# A regress that stops after n levels reads beta_n = 1 - 1/4n < 1, so the band the ephemerides allow for beta,
# 1 + offset +- k sigma, bounds n from below: beta_n reaches the band's lower edge 1 - D, D = k sigma - offset, exactly
# when n >= 1/(4D); and where the band's upper edge lies below 1, it bounds n from above too. The band is read from the
# record through compute/conformance, at the bar it sets.

RECORD = "planetary-ephemerides.beta"


def ephemerides_forms() -> list[dict]:
    """The record's forms, each a stated beta - 1 with its standard error."""
    found = conformance.record(RECORD)
    if found is None:
        raise FileNotFoundError(f"records/{RECORD}.yaml is missing; the least count reads it")
    return found["forms"]


def band_of(form: dict) -> tuple[fractions.Fraction, fractions.Fraction, int]:
    """One form's band: beta - 1's offset and standard error as exact decimals, and the bar's standard deviations."""
    return fractions.Fraction(str(form["value"])), fractions.Fraction(str(form["uncertainty"])), int(conformance.bar())


def ephemerides_band() -> tuple[fractions.Fraction, fractions.Fraction, int, str]:
    """The band of the form the paper cites, and its label."""
    form = conformance.cited_form({"forms": ephemerides_forms()})
    return (*band_of(form), form["label"])


def levels_allowed(offset, sigma, deviations):
    """The least and the greatest count of levels whose beta_n = 1 - 1/4n lies in the band 1 + offset +- k sigma, in
    closed form: n >= 1/(4D) with D = k sigma - offset, and n <= 1/(4E) with E = -(offset + k sigma) where the upper
    edge lies below one (None where it does not bound n); (None, None) where no finite count reaches the band."""
    below = deviations * sigma - offset  # the lower edge's distance below one
    if below <= 0:
        return None, None
    least = math.ceil(fractions.Fraction(1) / (4 * below))
    above = -(offset + deviations * sigma)  # the upper edge's distance below one, where positive
    if above <= 0:
        return least, None
    greatest = math.floor(fractions.Fraction(1) / (4 * above))
    return (least, greatest) if least <= greatest else (None, None)


def least_levels_in_band() -> dict:
    """The check, in closed form: the least count the band allows at the given standard deviations and at one and at
    three, whether the band bounds the count from above, and beta at the least count and one below it, against the
    band's lower edge."""
    offset, sigma, k, _ = ephemerides_band()
    least, greatest = levels_allowed(offset, sigma, k)
    edge = 1 + offset - k * sigma
    return {"least_levels": least, "bounded_above": greatest is not None,
            "least_levels_at_one_sigma": levels_allowed(offset, sigma, 1)[0],
            "least_levels_at_three_sigma": levels_allowed(offset, sigma, 3)[0],
            "beta_at_least_over_edge": float(beta_at_levels(least) - edge),
            "beta_one_below_over_edge": float(beta_at_levels(least - 1) - edge)}


def least_levels_by_search(limit=10 ** 6) -> dict:
    """The second route: a search upward over n, beta_n by A's binomial series in rational arithmetic, for the first
    count inside the band at each count of standard deviations, and a check on the upper edge at the found count and
    far beyond it."""
    offset, sigma, k, _ = ephemerides_band()

    def first_inside(deviations):
        lower, upper = 1 + offset - deviations * sigma, 1 + offset + deviations * sigma
        n = 1
        while n < limit:
            beta = beta_by_binomial_series(n)
            if lower <= beta <= upper:
                return n
            n += 1
        return None
    least = first_inside(k)
    upper = 1 + offset + k * sigma
    still_inside = all(beta_by_binomial_series(n) <= upper for n in (least, 10 * least, 1000 * least))
    edge = 1 + offset - k * sigma
    return {"least_levels": least, "bounded_above": not still_inside,
            "least_levels_at_one_sigma": first_inside(1), "least_levels_at_three_sigma": first_inside(3),
            "beta_at_least_over_edge": float(beta_by_binomial_series(least) - edge),
            "beta_one_below_over_edge": float(beta_by_binomial_series(least - 1) - edge)}


ROUTES = [Route(lapse_across_levels, lapse_across_levels_by_series, tolerance=1e-12),
          Route(one_level_beta, one_level_beta_by_expansion, tolerance=1e-9),
          Route(lapses_multiply_across_levels, lapses_multiply_across_levels_numerically, tolerance=1e-12),
          Route(least_levels_in_band, least_levels_by_search, tolerance=1e-15)]


def least_levels_by_form() -> dict:
    """The least count the band allows under each of the record's forms, by its id, in closed form; None where no
    finite count reaches the band."""
    return {form["id"]: levels_allowed(*band_of(form))[0] for form in ephemerides_forms()}


def NUMBERS() -> list[Number]:
    """One level's beta, which §7 and §8 print, the least count of levels the band allows under the cited form, and
    under each of the record's forms."""
    offset, sigma, _, _ = ephemerides_band()
    out = [Number("field.one-level-beta", one_level_beta(), "exact"),
           Number("regress.least-levels", least_levels_in_band()["least_levels"], "exact", grouped=True),
           # the cited form's beta - 1 and its standard error, in units of 10^-5, as §8 prints them
           Number("regress.cited-band.offset", float(offset) * 1e5, "measured", 2),
           Number("regress.cited-band.uncertainty", float(sigma) * 1e5, "measured", 2)]
    return out + [Number(f"regress.least-levels.{form}", least, "exact") for form, least in least_levels_by_form().items()
                  if least is not None]


def CONFORMS() -> dict:
    """Beta's record: beta - 1 for the filtered system and the field equations at the fixed point (the exponential
    metric's lapse, e^(-U)), at one level ((1 - U/2)^2) and for general relativity (Schwarzschild's isotropic lapse,
    (1 - U/2)/(1 + U/2)), each from its lapse's squared series; and the regress's count of levels, which the band
    bounds from below, under each form."""
    beta = lambda lapse: float(beta_from_lapse(lapse)) - 1
    return {RECORD: {"filtered": beta(fixed_point_lapse), "field": beta(fixed_point_lapse),
                     "field-one-level": beta(lambda u: lapse_at_n_levels(u, 1)),
                     "general-relativity": beta(lambda u: (1 - u / 2) / (1 + u / 2)),
                     "field-levels": {"bounds": {"freedom": "the regress's count of levels n", "relation": "at least",
                                                 "by_form": least_levels_by_form(), "unit": "levels"}}}}


def draw_price_of_a_bottom(path) -> None:
    """Figure 3, the price of a bottom: 1 - beta_n = 1/4n against n on logarithmic axes, the band the ephemerides
    allow at the paper's standard deviations under the record's cited form, the least count it allows marked, one
    level's beta labelled and the fixed point's beta = 1 as the limit."""
    from compute.figures import save, style

    plt = style()
    offset, sigma, k, label = ephemerides_band()
    found = least_levels_in_band()
    least = found["least_levels"]
    edge = float(k * sigma - offset)  # the band's lower edge's distance below one
    counts = np.unique(np.round(np.logspace(0, 5, 400)).astype(int))
    deficit = [float(1 - beta_at_levels(int(n))) for n in counts]
    figure, axes = plt.subplots(figsize=(4.6, 3.2))
    axes.loglog(counts, deficit, color="C0", linestyle="-", label=r"$1 - \beta_n = 1/4n$")
    axes.axhspan(1e-8, edge, color="C2", alpha=0.15, linewidth=0,
                 label=f"allowed band, {k} standard deviations\n(Park and others 2017)")
    axes.axhline(edge, color="C2", linestyle="--", linewidth=1)
    axes.axvline(least, color="C3", linestyle=":", linewidth=1.2, label=f"least count, n = {least}")
    one = float(1 - one_level_beta())
    axes.plot([1], [one], marker="o", color="C0", linestyle="none")
    axes.annotate(rf"one level: $\beta = {one_level_beta().numerator}/{one_level_beta().denominator}$", (1, one),
                  xytext=(8, -12), textcoords="offset points", fontsize=8)
    axes.annotate(r"$\beta \to 1$ at the fixed point, $n \to \infty$", (1e5, 1 / 4e5), xytext=(1.3, 5e-7),
                  textcoords="data", fontsize=8, arrowprops={"arrowstyle": "->", "linewidth": 0.8})
    axes.set_xlim(0.8, 1.3e5)
    axes.set_ylim(2e-7, 1.0)
    axes.set_xlabel("levels sharing the depth, $n$")
    axes.set_ylabel(r"$1 - \beta_n$")
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.5)
    save(figure, path)


def FIGURES() -> dict:
    """Figure 3."""
    return {"the-price-of-a-bottom": draw_price_of_a_bottom}
