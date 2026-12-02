r"""The substrate's own rate, for both systems: what a change beneath would show as, and what sets its size.

The field equations. A held part's clock reads the lapse, and across nested levels the lapses multiply, ln N =
sum_l ln N_l. Within one level N_l = (1 - u_l/2)^2 for the level's share u_l of the depth, the shares summing to the
depth U that the content sets. So, at fixed content:
  - a redistribution of the shares, u_l -> u_l + d_l with sum d_l = 0, moves ln N at second order,
    -(1/4) sum d_l^2/(1 - u/2)^2 for two equal shares moved apart;
  - a change of the count of levels sharing U moves ln N_n = 2n ln(1 - U/2n) by U^2/(4n^2) per level, to leading
    order; since ln N_n = -U + (beta_n - 1) U^2 + ..., the clock drifts by U^2 times beta's drift, beta_n' = n'/(4n^2);
  - one level gaining a second shifts ln N by U^2/8;
  - at the regress's fixed point each level reads e^(-u_l), so ln N = -U whatever the shares do, and the count no
    longer moves it: the clock shows no rate of the levels beneath.
The filtered system. The depth's source is the flow beneath's mean enstrophy over 8 c^2, S = Omega/(8 c^2), so a change
beneath shows as a drift of the source the level reads, at fixed content a drift of the coupling S/rho: ideal dynamics
raise it by (C1), d Omega/dt = 2 <omega . e omega>. In the Taylor-Green flow (Taylor and Green 1937) its logarithmic rate is of the order of
the flow's speed over its length; the size is the flow beneath's strain rate, which the system leaves open.

The field equations' checks are symbolic, their second routes numeric products of the levels' lapses; the filtered
system's check differences the stored runs' enstrophy, its second route reads the stored stretching.

The records these rates meet, read through compute/conformance: a bound on a drift of G bounds the flow beneath's time
scale, its length over its speed, from below, at the source's mean logarithmic rate over the run (the drift being
upward, the bound's upper side at two standard deviations is the one read); beta's change between two spans of the
ephemerides bounds how fast a regress that stops at the least count could change its count, |n'| <= 4 n^2 |beta'|.
The fixed point, and general relativity, whose G is constant, read no drift of either.
"""
from __future__ import annotations

import fractions
import math

import numpy as np
import sympy as sp

from compute import conformance, enstrophy
from compute.numbers import Number
from compute.routes import Route


def level_lapse(share):
    """One level's lapse for its share of the depth, the square root harmonic within the level: (1 - u/2)^2."""
    return (1 - share / 2) ** 2


def levels_clock_drift() -> dict:
    """The check, symbolic: the redistribution of two equal shares u by +-d, its effect on ln N over d^2 at u -> 0 and
    exactly; d ln N_n/dn's leading term over U^2/n^2; the clock's second-order coefficient over beta_n - 1; one level
    gaining a second, over U^2; and at the fixed point, the redistribution's and the count's effects, exactly."""
    u, d, big_u, n, eps = sp.symbols("u d U n epsilon", positive=True)
    moved = 2 * sp.log(1 - (u + d) / 2) + 2 * sp.log(1 - (u - d) / 2) - 4 * sp.log(1 - u / 2)
    exact = sp.simplify(sp.exp(moved / 2).simplify() - (1 - d ** 2 / (4 * (1 - u / 2) ** 2)))
    small = sp.series(moved, d, 0, 3).removeO().coeff(d, 2)
    per_count = sp.series(sp.diff(2 * n * sp.log(1 - eps * big_u / (2 * n)), n), eps, 0, 3).removeO().coeff(eps, 2)
    clock = sp.series(2 * n * sp.log(1 - eps * big_u / (2 * n)), eps, 0, 3).removeO().coeff(eps, 2)
    added = sp.series(4 * sp.log(1 - eps * big_u / 4) - 2 * sp.log(1 - eps * big_u / 2), eps, 0, 3).removeO().coeff(eps, 2)
    shares = sp.symbols("s1:4", positive=True)
    fixed_moved = sp.simplify(sp.log(sp.prod([sp.exp(-(s + e)) for s, e in zip(shares, (d, -d, 0))]))
                              - sp.log(sp.prod([sp.exp(-s) for s in shares])))
    fixed_count = sp.simplify(sp.diff(sp.log(sp.exp(-big_u / n) ** n), n))
    return {"redistribution_exact_left": float(exact != 0),
            "redistribution_over_d_squared": float(sp.limit(small, u, 0)) / 2,
            "count_over_u_squared_per_n_squared": float(sp.simplify(per_count * n ** 2 / big_u ** 2)),
            "clock_coefficient_over_beta_deficit": float(sp.simplify(clock / big_u ** 2 / (-1 / (4 * n)))),
            "added_level_over_u_squared": float(sp.simplify(added / big_u ** 2)),
            "fixed_point_redistribution": float(fixed_moved), "fixed_point_count": float(fixed_count)}


def levels_clock_drift_numerically() -> dict:
    """The second route: the levels' lapses multiplied numerically at small depths and shares, each effect read off by
    finite differences and fits."""
    u, d = 1e-4, 1e-3
    lapse = lambda shares: math.prod(level_lapse(s) for s in shares)
    moved = math.log(lapse([u + d, u - d])) - math.log(lapse([u, u]))
    big = 1e-3
    count = lambda n: 2 * n * math.log1p(-big / (2 * n))
    slopes = [(count(n + 1e-3) - count(n - 1e-3)) / 2e-3 * n * n / big ** 2 for n in (40.0, 400.0)]
    clock = [(count(n) + big) / big ** 2 / (-1 / (4 * n)) for n in (40.0, 400.0)]
    added = (4 * math.log1p(-big / 4) - 2 * math.log1p(-big / 2)) / big ** 2
    shares = np.array([0.1, 0.25, 0.4])
    fixed = math.log(math.prod(math.exp(-s) for s in shares + np.array([0.01, -0.01, 0.0]))) - math.log(math.prod(math.exp(-s) for s in shares))
    fixed_count = lambda n: n * math.log(math.exp(-big / n))
    fixed_slope = (fixed_count(40.001) - fixed_count(39.999)) / 0.002
    exact_left = abs(moved - 2 * math.log1p(-d * d / (4 * (1 - u / 2) ** 2)))
    return {"redistribution_exact_left": float(exact_left > 1e-12), "redistribution_over_d_squared": round(moved / (2 * d * d), 4),
            "count_over_u_squared_per_n_squared": round(float(np.mean(slopes)), 3),
            "clock_coefficient_over_beta_deficit": round(float(np.mean(clock)), 3),
            "added_level_over_u_squared": round(added, 3), "fixed_point_redistribution": round(fixed, 14),
            "fixed_point_count": round(fixed_slope, 9)}


def flow_beneath_rate() -> dict:
    """The check: from the finer stored run, the enstrophy's mean logarithmic rate over the run,
    ln(Omega(T)/Omega(0))/T, and its rate at the run's end, d ln Omega/dt by differencing the samples, in units of the
    flow's speed over its length."""
    run = enstrophy.stored_run(enstrophy.RESOLUTIONS[1])
    t, omega = np.array(run["t"]), np.array(run["omega"])
    rate = np.gradient(np.log(omega), t, edge_order=2)
    return {"mean_rate": float(math.log(omega[-1]) / t[-1]), "final_rate": float(rate[-1]), "final_time": float(t[-1])}


def flow_beneath_rate_by_budget() -> dict:
    """The second route: the same from (C1), the stored stretching over the enstrophy, s/(Omega/Omega(0)), the mean
    from the stretching integrated."""
    run = enstrophy.omega_through_stretching(enstrophy.stored_run(enstrophy.RESOLUTIONS[1]))
    raw = enstrophy.stored_run(enstrophy.RESOLUTIONS[1])
    t, omega, s = np.array(raw["t"]), np.array(run["omega"]), np.array(raw["stretching"])
    rate = s / np.array(raw["omega"])
    return {"mean_rate": float(math.log(omega[-1]) / t[-1]), "final_rate": float(rate[-1]), "final_time": float(t[-1])}


ROUTES = [Route(levels_clock_drift, levels_clock_drift_numerically, tolerance=1e-3),
          Route(flow_beneath_rate, flow_beneath_rate_by_budget, tolerance=5e-3)]


def CONFORMS() -> dict:
    """The drift records' readings: the filtered system's time scale bounded by each bound on G's drift, and the
    stopped regress's count's rate bounded by beta's change at the least count; no drift for the fixed point and for
    general relativity."""
    from compute import levels

    rate = flow_beneath_rate()["mean_rate"]
    drift = conformance.record("gravitational-constant.drift")
    scale = {f["id"]: rate / conformance.resolved(f, "bound")["upper_bar"] for f in drift["forms"]}
    least = levels.least_levels_in_band()["least_levels"]
    beta = conformance.record("planetary-ephemerides.beta-drift")
    widest = {}
    for f in beta["forms"]:
        form = conformance.resolved(f, "measurement")
        span = max(abs(form["value"] - conformance.bar() * form["below"]), abs(form["value"] + conformance.bar() * form["above"]))
        widest[f["id"]] = 4 * least ** 2 * span
    return {"gravitational-constant.drift": {
                "filtered": {"bounds": {"freedom": "the flow beneath's time scale, its length over its speed",
                                        "relation": "at least", "by_form": scale, "unit": "years"}},
                "field": 0.0, "general-relativity": 0.0},
            "planetary-ephemerides.beta-drift": {
                "filtered": 0.0, "field": 0.0, "general-relativity": 0.0,
                "field-levels": {"bounds": {"freedom": f"a stopped regress's count's rate at {least} levels",
                                            "relation": "at most", "by_form": widest, "unit": "levels per year"}}}}


def NUMBERS() -> list[Number]:
    """The levels' count's coefficient and one added level's, the flow beneath's mean logarithmic rate, the least time
    scale the tightest bound on G's drift allows it, and the most a stopped regress's count may change a year."""
    found = levels_clock_drift()
    readings = CONFORMS()
    scale = max(readings["gravitational-constant.drift"]["filtered"]["bounds"]["by_form"].values())
    count = readings["planetary-ephemerides.beta-drift"]["field-levels"]["bounds"]["by_form"]["subsets"]
    return [Number("rate.count-coefficient", fractions.Fraction(found["count_over_u_squared_per_n_squared"]).limit_denominator(16), "exact"),
            Number("rate.added-level-coefficient", fractions.Fraction(found["added_level_over_u_squared"]).limit_denominator(16), "exact"),
            Number("rate.flow-beneath-mean", flow_beneath_rate()["mean_rate"], "computed", 2),
            Number("rate.flow-beneath-least-time-scale-years", scale, "computed", 2),
            Number("rate.stopped-regress-count-rate", count, "computed", 2)]
