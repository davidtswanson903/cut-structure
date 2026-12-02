r"""The enstrophy budget on a closed periodic box: the constant solvability needs is the static whole's, not the
evolution's.

On a closed whole the depth's equation is solvable only at Lambda = mean(S) (compute/closed_whole.py), and the source
is a mean square of the rotation of the flow beneath, S = Omega/(8 c^2) with Omega = <|omega|^2> its mean enstrophy.
Under the ideal (inviscid, incompressible) dynamics of a flow on a periodic box the enstrophy obeys
    d Omega/dt = 2 <omega . e omega>,   e = (grad u + grad u^T)/2,                                  (C1)
so it rises wherever vortex lines are stretched on average, and the Lambda solvability needs would rise with it.

The flow is the Taylor-Green flow on [0, 2 pi)^3 (Taylor and Green 1937), u0 = (sin x cos y cos z, -cos x sin y cos z,
0), whose enstrophy growth under ideal dynamics is a standard test (Brachet and others 1983), evolved by the
pseudo-spectral Euler equations, the nonlinear term u x omega projected onto divergence-free fields and truncated by
the two-thirds rule, with classical fourth-order Runge-Kutta steps dt = 0.4 (2 pi/N) to t = T, sampled every 0.05 in
time: Omega(t)/Omega(0), the energy E(t)/E(0) and the stretching 2 <omega . e omega>/Omega(0). Each run is stored in
compute/runs/ keyed by the hash of the code that made it; make check reads the stored runs and never makes one.

    python -m compute.enstrophy run N [T]    make the run at N^3 and store it (one thread)
    python -m compute.enstrophy status       list the stored runs and whether each is the current code's

The check reads Omega(t)/Omega(0) from the two finest runs: the last time on the 0.05 grid up to which they agree within
one per cent, the ratio the finer reads there, their relative difference there, and the largest energy drift. The
second route reaches the same ratio and agreement through (C1): Omega(t)/Omega(0) = 1 + int_0^t 2 <omega . e omega> dt'
/Omega(0), the stored stretching integrated by Simpson's rule.

Each cited method stands in a function of its own: the two-thirds rule (`two_thirds_mask`), the projection
(`leray_projection`), the flow (`taylor_green_velocity`), and the Runge-Kutta step and Simpson's and the trapezoidal
rules (compute/methods.py); the solver and the routes join them.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import sys
import time

import numpy as np
from scipy import fft

from compute import ROOT
from compute.methods import runge_kutta_step, simpson_pair, trapezoid_step
from compute.numbers import Number
from compute.routes import Route

RUNS = ROOT / "compute" / "runs"
RESOLUTIONS = (96, 128)
FINAL_TIME = 4.0
AGREEMENT = 0.01
WORKERS = 1


def two_thirds_mask(k, points):
    """The two-thirds rule's mask: the wavevectors each of whose components lies below N/3 in size, the rest
    truncated so that the quadratic term's products cannot alias onto the kept modes (dealiasing by Fourier
    truncation, Orszag 1971)."""
    return (np.abs(k[0]) < points / 3) & (np.abs(k[1]) < points / 3) & (np.abs(k[2]) < points / 3)


def box_wavevectors(points):
    """The box's wavevectors for a real-to-complex transform, k_i of shape (3, N, N, N/2 + 1), and the two-thirds
    rule's mask."""
    k1 = np.fft.fftfreq(points, 1.0 / points)
    kz = np.fft.rfftfreq(points, 1.0 / points)
    k = np.stack(np.meshgrid(k1, k1, kz, indexing="ij"))
    return k, two_thirds_mask(k, points)


def forward(a):
    return fft.rfftn(a, axes=(1, 2, 3), workers=WORKERS)


def inverse(a, points):
    return fft.irfftn(a, s=(points, points, points), axes=(1, 2, 3), workers=WORKERS)


def taylor_green_velocity(points):
    """The Taylor-Green flow on the N^3 grid of [0, 2 pi)^3, u0 = (sin x cos y cos z, -cos x sin y cos z, 0) (Taylor
    and Green 1937)."""
    x = np.arange(points) * 2 * np.pi / points
    gx, gy, gz = np.meshgrid(x, x, x, indexing="ij")
    return np.stack([np.sin(gx) * np.cos(gy) * np.cos(gz), -np.cos(gx) * np.sin(gy) * np.cos(gz), 0 * gx])


def curl_hat(u_hat, k):
    """The curl in Fourier space, i k x u."""
    return 1j * np.stack([k[1] * u_hat[2] - k[2] * u_hat[1], k[2] * u_hat[0] - k[0] * u_hat[2],
                          k[0] * u_hat[1] - k[1] * u_hat[0]])


def leray_projection(n_hat, k, k2):
    """A field's projection onto divergence-free fields in Fourier space, n - k (k . n)/k^2, the one
    projection methods make at each step (Chorin 1968; Témam 1969)."""
    return n_hat - k * (k * n_hat).sum(0) / k2


def euler_rhs(u_hat, k, mask, k2, points):
    """d u/dt for the ideal flow in rotational form, the projection of u x omega onto divergence-free fields,
    truncated by the two-thirds rule."""
    u, w = inverse(u_hat, points), inverse(curl_hat(u_hat, k), points)
    n_hat = forward(np.cross(u, w, axis=0)) * mask
    return leray_projection(n_hat, k, k2)


def box_means(u_hat, k, points):
    """The mean enstrophy <|omega|^2>, the energy <|u|^2>/2 and the stretching 2 <omega . e omega>, e the rate of
    strain, all by spectral derivatives."""
    u, w = inverse(u_hat, points), inverse(curl_hat(u_hat, k), points)
    grad = [[inverse(1j * k[i][None] * u_hat[j][None], points)[0] for j in range(3)] for i in range(3)]
    stretching = sum(w[i] * 0.5 * (grad[i][j] + grad[j][i]) * w[j] for i in range(3) for j in range(3))
    return float((w ** 2).sum(0).mean()), float(0.5 * (u ** 2).sum(0).mean()), float(2 * stretching.mean())


def evolve_taylor_green(points, final_time=FINAL_TIME, every_time=0.05):
    """The run at N^3: fourth-order Runge-Kutta steps dt = 0.4 (2 pi/N) adjusted to end at T, sampled every
    `every_time`; returns the run's record."""
    k, mask = box_wavevectors(points)
    k2 = (k ** 2).sum(0)
    k2[0, 0, 0] = 1.0
    u_hat = forward(taylor_green_velocity(points)) * mask
    omega0, energy0, stretch0 = box_means(u_hat, k, points)
    dt = 0.4 * 2 * np.pi / points
    steps = int(round(final_time / dt))
    dt = final_time / steps
    every = max(1, int(round(every_time / dt)))
    out = {"N": points, "T": final_time, "dt": dt, "omega0": omega0, "energy0": energy0, "t": [0.0], "omega": [1.0],
           "energy": [1.0], "stretching": [stretch0 / omega0]}
    rhs = lambda v: euler_rhs(v, k, mask, k2, points)
    for n in range(1, steps + 1):
        u_hat = runge_kutta_step(rhs, u_hat, dt)
        if n % every == 0 or n == steps:
            omega, energy, stretch = box_means(u_hat, k, points)
            out["t"].append(n * dt)
            out["omega"].append(omega / omega0)
            out["energy"].append(energy / energy0)
            out["stretching"].append(stretch / omega0)
    return out


# every function the run calls inside the deposit, so a change to any of them changes the hash
SOLVER = (two_thirds_mask, box_wavevectors, forward, inverse, taylor_green_velocity, curl_hat, leray_projection,
          euler_rhs, box_means, runge_kutta_step, evolve_taylor_green)


def code_hash() -> str:
    """The hash of the code that makes a run: the solver's functions' source, so a stored run is read only while its
    code stands."""
    digest = hashlib.sha256()
    for function in SOLVER:
        digest.update(inspect.getsource(function).encode("utf-8"))
    return digest.hexdigest()[:12]


def run_path(points, code=None):
    return RUNS / f"enstrophy-N{points:03d}-{code or code_hash()}.json"


def stored_run(points) -> dict:
    """The stored run at N^3 for the current code; it fails, naming the target that makes it, when none is stored."""
    path = run_path(points)
    if not path.exists():
        raise FileNotFoundError(f"no stored enstrophy run at N = {points} for the current code ({path.name}); "
                                f"make it with `make runs`")
    return json.loads(path.read_text(encoding="utf-8"))


def agreement_time(coarse, fine, tolerance=AGREEMENT, box_lattice=0.05):
    """The last time, floored to the grid, up to which the coarse run's Omega/Omega(0), interpolated to the fine run's
    times, stays within `tolerance` of the fine run's, relatively; with the fine run's sample nearest it."""
    tf, of = np.array(fine["t"]), np.array(fine["omega"])
    oc = np.interp(tf, np.array(coarse["t"]), np.array(coarse["omega"]))
    relative = np.abs(oc - of) / of
    within = np.cumprod(relative < tolerance).astype(bool)
    last = float(tf[within][-1])
    moment = math.floor(last / box_lattice + 1e-9) * box_lattice
    index = int(np.argmin(np.abs(tf - moment)))
    return moment, index, relative


def omega_through_stretching(run):
    """Omega(t)/Omega(0) by (C1): one plus the stretching's integral from zero, Simpson's rule over each pair of
    samples and the trapezoid on a last odd one."""
    t, s = np.array(run["t"]), np.array(run["stretching"])
    out = [1.0]
    for i in range(1, len(t)):
        if i % 2 == 0:
            h0, h1 = t[i - 1] - t[i - 2], t[i] - t[i - 1]
            if abs(h0 - h1) < 1e-12:
                out.append(out[i - 2] + simpson_pair(h0, s[i - 2], s[i - 1], s[i]))
                continue
        out.append(out[i - 1] + trapezoid_step(t[i] - t[i - 1], s[i - 1], s[i]))
    return {**run, "omega": out}


def _budget(coarse, fine):
    moment, index, relative = agreement_time(coarse, fine)
    return {"time": moment, "ratio": float(fine["omega"][index]), "agreement": float(relative[index])}


def mean_enstrophy_rise() -> dict:
    """The check: from the stored runs at 96^3 and 128^3, the last time they agree within one per cent, the finer
    run's Omega/Omega(0) there and their relative difference there."""
    coarse, fine = (stored_run(n) for n in RESOLUTIONS)
    return _budget(coarse, fine)


def mean_enstrophy_rise_by_stretching() -> dict:
    """The second route: the same from Omega/Omega(0) reached through (C1), the stored stretching integrated."""
    coarse, fine = (omega_through_stretching(stored_run(n)) for n in RESOLUTIONS)
    return _budget(coarse, fine)


def energy_drift() -> float:
    """The largest departure of E(t)/E(0) from one over the two finest runs."""
    return max(max(abs(e - 1) for e in stored_run(n)["energy"]) for n in RESOLUTIONS)


ROUTES = [Route(mean_enstrophy_rise, mean_enstrophy_rise_by_stretching, tolerance=2e-3)]


def NUMBERS() -> list[Number]:
    """Appendix C's numbers: the two resolutions, the time and the ratio, the agreement in per cent, the energy
    drift and the power of ten it stays below; and the time each stored run took, as the run measured it, which the
    archive's technical info states."""
    found = mean_enstrophy_rise()
    drift = energy_drift()
    took = {n: stored_run(n)["seconds"] for n in RESOLUTIONS}
    return [Number("enstrophy.coarse-resolution", RESOLUTIONS[0], "parameter"),
            Number("enstrophy.fine-resolution", RESOLUTIONS[1], "parameter"),
            Number("enstrophy.agreement-time", found["time"], "computed", 2),
            Number("enstrophy.ratio", found["ratio"], "computed", 3),
            Number("enstrophy.agreement-per-cent", 100 * found["agreement"], "computed", 1),
            Number("enstrophy.energy-drift", drift, "computed", 2),
            Number("enstrophy.energy-driftBound", 10.0 ** math.ceil(math.log10(drift)), "bound", 1),
            # the energy is held to better than one part in 10 to this power, as Appendix C prints it
            Number("enstrophy.energy-drift-orders", math.floor(-math.log10(drift)), "exact"),
            Number("enstrophy.coarse-run-seconds", took[RESOLUTIONS[0]], "measured", 3),
            Number("enstrophy.fine-run-seconds", took[RESOLUTIONS[1]], "measured", 3)]


def GOLDEN() -> dict:
    """A small configuration: the same solver at 16^3 to t = 0.5, its keys the stored runs'."""
    run = evolve_taylor_green(16, 0.5)
    return {k: run[k] for k in ("N", "T", "dt", "omega0", "energy0", "t", "omega", "energy", "stretching")}


def main(argv: list[str]) -> int:
    if argv[:1] == ["status"]:
        current = code_hash()
        for path in sorted(RUNS.glob("enstrophy-*.json")):
            print(f"{path.name}: {'current' if path.stem.endswith(current) else 'made by other code'}")
        return 0
    if argv[:1] != ["run"] or len(argv) not in (2, 3):
        print(__doc__)
        return 2
    points = int(argv[1])
    final_time = float(argv[2]) if len(argv) == 3 else FINAL_TIME
    start = time.time()
    run = evolve_taylor_green(points, final_time)
    run["code"] = code_hash()
    run["seconds"] = round(time.time() - start, 1)
    RUNS.mkdir(exist_ok=True)
    path = run_path(points) if final_time == FINAL_TIME else RUNS / f"enstrophy-N{points:03d}-T{final_time:g}-{run['code']}.json"
    path.write_text(json.dumps(run) + "\n", encoding="utf-8", newline="\n")
    print(f"N = {points}: Omega/Omega0 {run['omega'][-1]:.6f} at t = {run['t'][-1]:g}, energy {run['energy'][-1]:.12f}, "
          f"{run['seconds']} s, stored as {path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))


def fine_and_coarse_finals() -> dict:
    """Each stored finest run's Omega/Omega(0) at its last sample, by its resolution, which the received runs fix."""
    return {f"N{n}": stored_run(n)["omega"][-1] for n in RESOLUTIONS}


def draw_static_whole(path) -> None:
    """Figure A1, the constant is the static whole's: from the stored runs, Omega(t)/Omega(0) at both resolutions
    against the constant line a fixed Lambda would need, the last time they agree within one per cent and the ratio
    there marked; beneath, each run's energy drift |E(t)/E(0) - 1|."""
    from compute.figures import save, style
    from compute.numbers import significant

    plt = style()
    runs = {n: stored_run(n) for n in RESOLUTIONS}
    found = mean_enstrophy_rise()
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(4.6, 4.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    styles = {RESOLUTIONS[0]: ("C0", "-", "o"), RESOLUTIONS[1]: ("C1", "--", "s")}
    for n, run in runs.items():
        colour, line, marker = styles[n]
        top.plot(run["t"], run["omega"], color=colour, linestyle=line, marker=marker, markevery=8, markersize=4,
                 label=f"$N = {n}$")
        drift = np.maximum(np.abs(np.array(run["energy"]) - 1), 1e-17)
        bottom.semilogy(run["t"], drift, color=colour, linestyle=line, marker=marker, markevery=8, markersize=4)
    top.axhline(1.0, color="C7", linestyle=":", linewidth=1.2, label=r"a fixed $\Lambda$ (the mean held)")
    top.axvline(found["time"], color="C7", linestyle="-", linewidth=0.8, alpha=0.6)
    top.plot([found["time"]], [found["ratio"]], marker="D", color="C3", linestyle="none", markersize=5,
             label=f"agreement within one per cent to $t = {significant(found['time'], 2)}$")
    top.annotate(f"${significant(found['ratio'], 3)}$", (found["time"], found["ratio"]), xytext=(-24, 6),
                 textcoords="offset points", fontsize=8)
    top.set_ylabel(r"$\Omega(t)/\Omega(0)$")
    top.legend(loc="upper left", fontsize=7.5)
    bottom.set_ylabel(r"$|E(t)/E(0) - 1|$")
    bottom.set_xlabel("time, in the flow's length over its speed")
    save(figure, path)


def FIGURES() -> dict:
    """Figure A1."""
    return {"the-constant-is-the-static-wholes": draw_static_whole}
