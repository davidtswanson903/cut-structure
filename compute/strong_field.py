r"""The strong field at eikonal order, one metric for both systems, against general relativity's at fixed mass.

The exponential metric (Yilmaz 1958), ds^2 = -e^(-2m/rho) dt^2 + e^(2m/rho) dx^2 with m = GM/c^2, has a lapse
e^(-m/rho) above zero at every finite depth, so no horizon. Its areal radius R = rho e^(m/rho) is least at rho = m, a
throat (Boonserm and others 2018). Light's
circular orbit sits where the impact parameter b(rho) = rho sqrt(B/A) is least: rho = 2m, with b = 2e m, the shadow's
radius, against Schwarzschild's 3 sqrt(3) m. In the eikonal limit a mode rings at Omega_c (l + 1/2) - i (n + 1/2)
lambda, with Omega_c = sqrt(A/B)/rho the orbit's angular frequency and lambda its orbits' Lyapunov exponent (Cardoso
and others 2009); at fixed
mass the frequency is 3 sqrt(3)/(2e) = 0.956 of general relativity's.

For light, rho_dot^2 = V(rho) = (E^2/A - L^2/(B rho^2))/B and t_dot = E/A, so lambda = sqrt(V''/(2 t_dot^2)) at the
orbit. The check takes each quantity in closed form; the second route finds the throat and the orbit by root-finding,
and measures lambda and Omega_c by integrating light's orbits that start just off the circular one.
"""
from __future__ import annotations

import math
from functools import cache

import numpy as np
import sympy as sp
from scipy.optimize import brentq
from scipy.special import expi

from compute.methods import five_point_second_derivative
from compute.numbers import Number
from compute.routes import Route

METRICS = ("exponential", "schwarzschild")


def isotropic_metric(name: str, rho, m=1):
    """A(rho) and B(rho) of a metric in isotropic coordinates: the exponential (Yilmaz 1958), or Schwarzschild's."""
    if name == "exponential":
        exp = sp.exp if isinstance(rho, sp.Basic) else np.exp
        return exp(-2 * m / rho), exp(2 * m / rho)
    u = m / rho
    return ((1 - u / 2) / (1 + u / 2)) ** 2, (1 + u / 2) ** 4


def closed_forms(name: str) -> dict:
    """The orbit's radius, the shadow's radius b_c, Omega_c and lambda in closed form (m = 1), and the throat. With
    F = B rho^2/A, the orbit is where F' = 0 and b_c^2 = F there; V = (E^2/(A B))(1 - b^2/F), whose first two terms
    vanish at the orbit, so V'' = (E^2/(A B)) F''/F and lambda^2 = V''/(2 t_dot^2) = A F''/(2 B F): the eikonal
    ringdown from the photon sphere's frequency and Lyapunov exponent (Cardoso and others 2009)."""
    rho = sp.Symbol("rho", positive=True)
    a, b = isotropic_metric(name, rho)
    f = rho ** 2 * b / a
    floor = 1 if name == "exponential" else sp.Rational(1, 2)
    orbit = max(r for r in sp.solve(sp.numer(sp.together(sp.diff(f, rho))), rho) if r.is_real and r > floor)
    at = lambda expression: sp.radsimp(sp.nsimplify(expression.subs(rho, orbit)))
    shadow = sp.sqrt(at(f))
    lyapunov = sp.sqrt(at(a * sp.diff(f, rho, 2) / (2 * b * f)))
    areal_squared = rho ** 2 * b
    throats = [r for r in sp.solve(sp.numer(sp.together(sp.diff(areal_squared, rho))), rho) if r.is_real and r > 0]
    return {"orbit": orbit, "shadow": shadow, "frequency": sp.sqrt(at(a / b)) / orbit, "lyapunov": lyapunov,
            "throat": throats[0] if name == "exponential" else None}


def strong_field() -> dict:
    """The check: the exponential metric's throat, orbit and shadow beside Schwarzschild's shadow, and the eikonal
    ringdown's frequency and damping at fixed mass over general relativity's, in closed form."""
    ours, theirs = closed_forms("exponential"), closed_forms("schwarzschild")
    return {"throat": float(ours["throat"]), "photon_orbit": float(ours["orbit"]), "shadow": float(ours["shadow"]),
            "schwarzschild_shadow": float(theirs["shadow"]),
            "frequency_ratio": float(ours["frequency"] / theirs["frequency"]),
            "damping_ratio": float(ours["lyapunov"] / theirs["lyapunov"]),
            "lyapunov_over_frequency": float(ours["lyapunov"] / ours["frequency"])}


def _numeric(name: str):
    """A(rho), B(rho) and the impact parameter b(rho) = rho sqrt(B/A) as floats (m = 1)."""
    def ab(rho):
        return isotropic_metric(name, float(rho))
    return ab, lambda rho: rho * math.sqrt(ab(rho)[1] / ab(rho)[0])


def orbit_by_roots(name: str, step=1e-6) -> tuple[float, float]:
    """The circular orbit, where b'(rho) = 0, by bracketing and Brent's method (Brent 1971), scipy's brentq, on a
    central difference of b."""
    _, impact = _numeric(name)
    slope = lambda r: (impact(r * (1 + step)) - impact(r * (1 - step))) / (2 * r * step)
    lo, hi = (1.2, 5.0) if name == "exponential" else (0.6, 5.0)
    orbit = brentq(slope, lo, hi, xtol=1e-14, rtol=1e-15)
    return orbit, impact(orbit)


def rates_by_orbits(name: str, step=1e-3) -> tuple[float, float]:
    """Omega_c and lambda read from light's radial motion numerically: Omega_c = d phi/dt on the circular orbit; and,
    with W(rho) = (d rho/dt)^2 = A^2 (1/A - b_c^2/(B rho^2))/B for the circular orbit's impact parameter, a small
    departure from the orbit grows as e^(lambda t) with lambda^2 = W''(rho_c)/2, W'' taken by the five-point
    difference."""
    ab, _ = _numeric(name)
    orbit, impact = orbit_by_roots(name)
    a0, b0 = ab(orbit)
    frequency = impact * a0 / (b0 * orbit ** 2)  # d phi/dt = (L/(B rho^2))/(E/A) with L/E = b

    def w(r):
        a, b = ab(r)
        return a * a * (1 / a - impact ** 2 / (b * r * r)) / b
    h = step * orbit
    curvature = five_point_second_derivative(w, orbit, h)
    return frequency, math.sqrt(curvature / 2)


def strong_field_by_orbits() -> dict:
    """The second route: the throat by Brent's method on the areal radius's slope, the orbits by Brent's method on the
    impact parameter's, and the rates from light's radial motion read numerically."""
    throat = brentq(lambda r: math.exp(1 / r) * (1 - 1 / r), 0.5, 3.0, xtol=1e-15)  # d/drho (rho e^(m/rho)), m = 1
    ours, theirs = orbit_by_roots("exponential"), orbit_by_roots("schwarzschild")
    f_ours, l_ours = rates_by_orbits("exponential")
    f_theirs, l_theirs = rates_by_orbits("schwarzschild")
    return {"throat": throat, "photon_orbit": ours[0], "shadow": ours[1], "schwarzschild_shadow": theirs[1],
            "frequency_ratio": f_ours / f_theirs, "damping_ratio": l_ours / l_theirs,
            "lyapunov_over_frequency": l_ours / f_ours}


ROUTES = [Route(strong_field, strong_field_by_orbits, tolerance=1e-6)]


def NUMBERS() -> list[Number]:
    """The eikonal ringdown's frequency at fixed mass over general relativity's, which §8 and Table 3 print, and the
    shadow's radius over Schwarzschild's at fixed mass less one."""
    found = strong_field()
    return [Number("strong-field.ringdown-ratio", found["frequency_ratio"], "computed", 3),
            Number("strong-field.shadow-excess", found["shadow"] / found["schwarzschild_shadow"] - 1, "computed", 3)]


def CONFORMS() -> dict:
    """The strong field's record: the shadow's size over Schwarzschild's at fixed mass less one, for both systems (one
    metric, the exponential) and for general relativity, whose own shadow over itself is zero. The eikonal frequency
    is offered to no record: the detectors measure the (2,2,0) mode, exact in the eikonal correspondence only at high
    multipole order, and its frequency needs the perturbation equation about the strong-field metric, which neither
    system states (records/ringdown.frequencies.yaml, context)."""
    found = strong_field()
    theirs = closed_forms("schwarzschild")
    return {"black-hole-shadows.size": {"filtered": found["shadow"] / found["schwarzschild_shadow"] - 1,
                                        "field": found["shadow"] / found["schwarzschild_shadow"] - 1,
                                        "general-relativity": float(theirs["shadow"] / theirs["shadow"]) - 1}}


# --- Figure 2: where the mirror can be seen ------------------------------------------------------------------------------
def kruskal_curves(radii=(3, 4, 6), times=(-2.0, -1.0, 1.0, 2.0), reach=2.0, samples=400) -> dict:
    """Schwarzschild's maximal extension in Kruskal coordinates (m = 1), T^2 - X^2 = (1 - r/2) e^(r/2): the horizon
    r = 2 as the two diagonals T = +-X, the singularity r = 0 as T^2 - X^2 = 1, each radius r > 2 as a hyperbola in the
    first exterior (X > |T|) and the second (X < -|T|), and each Schwarzschild time t as the line T = X tanh(t/4)
    (Kruskal 1960; Szekeres 1960)."""
    t = np.linspace(-reach, reach, samples)
    out = {"horizon": [(t, t), (t, -t)], "singularity": [], "radii": {}, "times": {}}
    for sign in (1, -1):
        x = np.linspace(-math.sqrt(reach ** 2 - 1), math.sqrt(reach ** 2 - 1), samples)
        out["singularity"].append((x, sign * np.sqrt(1 + x ** 2)))
    for r in radii:
        size = (r / 2 - 1) * math.exp(r / 2)
        branch = np.sqrt(size + t ** 2)
        keep = branch <= reach
        out["radii"][r] = [(branch[keep], t[keep]), (-branch[keep], t[keep])]
    for time in times:
        x = np.linspace(0, reach, samples)
        out["times"][time] = [(x, x * math.tanh(time / 4)), (-x, -x * math.tanh(time / 4))]
    return out


def areal_radius_at(name: str, rho, m=1.0):
    """The areal radius R = rho B^(1/2) of an isotropic metric: rho e^(m/rho) for the exponential, rho (1 + m/2 rho)^2
    for Schwarzschild's; each has its least value at the bridge between two sides."""
    if name == "exponential":
        return rho * np.exp(m / rho)
    return rho * (1 + m / (2 * rho)) ** 2


def tortoise_coordinate(name: str, rho, m=1.0):
    """The tortoise coordinate r*, dr* = (B/A)^(1/2) d rho, zero at the photon sphere. For the exponential metric
    (B/A)^(1/2) = e^(2m/rho), whose integral is rho e^(2m/rho) - 2m Ei(2m/rho), Ei the exponential integral (DLMF
    §6.2(i)); for Schwarzschild's, in its areal radius r, r* = r + 2m ln(r/2m - 1), with r the areal radius of rho."""
    if name == "exponential":
        primitive = lambda x: x * np.exp(2 * m / x) - 2 * m * expi(2 * m / x)
        return primitive(rho) - primitive(2 * m)
    areal = areal_radius_at(name, rho, m)
    primitive = lambda r: r + 2 * m * np.log(r / (2 * m) - 1)
    return primitive(areal) - primitive(3 * m)


@cache
def _potential_function(name: str, multipole: int):
    rho = sp.Symbol("rho", positive=True)
    a, b = isotropic_metric(name, rho)
    areal = rho * sp.sqrt(b)
    d = lambda f: sp.sqrt(a / b) * sp.diff(f, rho)  # d/dr*
    potential = a * multipole * (multipole + 1) / areal ** 2 + d(d(areal)) / areal
    return sp.lambdify(rho, sp.simplify(potential), "numpy")


def scalar_wave_potential(name: str, rho, multipole=2):
    """The potential a massless scalar's radial wave meets, psi'' + (omega^2 - V) psi = 0 in r*:
    V = A l(l + 1)/R^2 + (1/R) d^2R/dr*^2 (m = 1)."""
    return _potential_function(name, multipole)(rho)


def draw_where_the_mirror_can_be_seen(path) -> None:
    """Figure 2, three panels at the journal's column width, 119 mm at most, lettered 8 pt there: (a) general
    relativity's two exteriors in Kruskal coordinates, the horizon hiding the second from the first, a signal from the
    second ending at the singularity; (b) each metric's areal radius against its isotropic radius, the least value a
    horizon for Schwarzschild's (the lapse zero there) and a throat for the exponential (the lapse e^(-1)); and (c)
    the waves' potential against r*, toward the horizon for Schwarzschild's and toward the far side for the
    exponential."""
    from compute.figures import save, style

    plt = style()
    font = 8  # every label at the journal's least size at the figure's printed width, 119 mm at most
    sizes = {"font.size": font, "axes.labelsize": font, "xtick.labelsize": font, "ytick.labelsize": font,
             "legend.fontsize": font}
    kept = {key: plt.rcParams[key] for key in sizes}  # restored after drawing, so no other figure changes
    plt.rcParams.update(sizes)
    figure = plt.figure(figsize=(4.55, 6.6), layout="constrained")
    panels = figure.subplot_mosaic([["kruskal"], ["radius"], ["potential"]],
                                   gridspec_kw={"height_ratios": [1.45, 1, 1]})
    kruskal, radius, potential = panels["kruskal"], panels["radius"], panels["potential"]
    curves = kruskal_curves(radii=(2.2, 2.5, 3.0))
    for x, y in curves["horizon"]:
        kruskal.plot(x, y, color="C1", linestyle="--", linewidth=1.2)
    for x, y in curves["singularity"]:
        kruskal.plot(x, y, color="C7", linestyle="-", linewidth=2.0)
    for branches in curves["radii"].values():
        for x, y in branches:
            kruskal.plot(x, y, color="C0", linestyle="-", linewidth=0.8, alpha=0.6)
    for branches in curves["times"].values():
        for x, y in branches:
            kruskal.plot(x, y, color="C0", linestyle=":", linewidth=0.7, alpha=0.6)
    kruskal.fill_between([-2, 0], [-2, 0], [2, 0], color="C1", alpha=0.08, linewidth=0)
    kruskal.annotate("", xy=(-0.12, 1.05), xytext=(-1.1, 0.05),
                     arrowprops={"arrowstyle": "->", "color": "C3", "linewidth": 1.1})
    kruskal.text(-1.15, -0.05, "a signal\nfrom III", fontsize=font, ha="center", va="top", color="C3")
    for text, place in (("I", (1.35, 0.0)), ("III", (-1.65, 0.45)), ("II", (0.0, 0.6)), ("IV", (0.0, -0.6))):
        kruskal.text(*place, text, ha="center", va="center", fontsize=font)
    kruskal.text(0.0, 1.62, "singularity", ha="center", fontsize=font)
    kruskal.text(1.3, -1.75, "horizon", ha="center", fontsize=font, color="C1")
    kruskal.set_xlim(-2, 2)
    kruskal.set_ylim(-2, 2)
    kruskal.set_aspect("equal")
    kruskal.set_xlabel("$X$")
    kruskal.set_ylabel("$T$")
    kruskal.set_title(r"$\mathbf{a}$  general relativity's two exteriors", fontsize=font, loc="left")
    names = {"exponential": "exponential metric", "schwarzschild": "Schwarzschild"}
    rho = np.logspace(-1.3, 1.3, 400)
    for name, colour, line, marker in (("exponential", "C0", "-", "o"), ("schwarzschild", "C1", "--", "s")):
        least = 1.0 if name == "exponential" else 0.5
        lapse = math.sqrt(float(isotropic_metric(name, least)[0]))
        radius.semilogx(rho, areal_radius_at(name, rho), color=colour, linestyle=line, label=names[name])
        radius.plot([least], [areal_radius_at(name, least)], marker=marker, color=colour, linestyle="none")
        # the throat's label above it on a short leader, clear of both curves; the horizon's beneath it
        above = name == "exponential"
        radius.annotate(f"lapse {lapse:.2f}", (least, areal_radius_at(name, least)),
                        xytext=(0, 26) if above else (0, -13), textcoords="offset points", fontsize=font,
                        ha="center", arrowprops={"arrowstyle": "-", "linewidth": 0.6, "color": "0.3",
                                                 "shrinkA": 1, "shrinkB": 4} if above else None)
    radius.text(8.0, 1.0, "near side", fontsize=font, ha="center")
    radius.text(0.11, 1.0, "far side", fontsize=font, ha="center")
    radius.set_xlabel(r"isotropic radius $\rho/m$")
    radius.set_ylabel(r"areal radius $R/m$")
    radius.set_ylim(0, 12)
    radius.legend(loc="upper center", fontsize=font)
    radius.set_title(r"$\mathbf{b}$  the least sphere: a horizon, or a throat", fontsize=font, loc="left")
    for name, colour, line, start in (("exponential", "C0", "-", 0.12), ("schwarzschild", "C1", "--", 0.5 + 1e-6)):
        rho = np.logspace(math.log10(start), 1.6, 1500)
        potential.plot(tortoise_coordinate(name, rho), scalar_wave_potential(name, rho), color=colour, linestyle=line,
                       label=names[name])
    throat = float(tortoise_coordinate("exponential", np.array([1.0]))[0])
    potential.axvline(throat, color="C0", linestyle=":", linewidth=0.8)
    potential.text(throat - 0.4, 0.262, "the throat", fontsize=font, rotation=90, va="top", ha="right", color="C0")
    potential.text(-24, 0.245, "to the left:\nSchwarzschild toward\nthe horizon, where\nwaves only enter; the\n"
                               "exponential metric\ntoward the far side,\nwhose state sets\nwhat returns",
                   fontsize=font, va="top")
    potential.set_xlim(-25, 25)
    potential.set_ylim(-0.005, 0.27)
    potential.set_xlabel(r"tortoise coordinate $r^*/m$, zero at the photon sphere")
    potential.set_ylabel(r"wave potential $V m^2$, $l = 2$")
    potential.legend(loc="upper right", fontsize=font)
    potential.set_title(r"$\mathbf{c}$  the waves' potential", fontsize=font, loc="left")
    save(figure, path)
    plt.rcParams.update(kept)


def FIGURES() -> dict:
    """Figure 2."""
    return {"where-the-mirror-can-be-seen": draw_where_the_mirror_can_be_seen}
