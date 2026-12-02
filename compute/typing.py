r"""The typing of both systems on ordering and extent, each placement computed by a test the classification can run.

A statement is read in its discrete form on a periodic ring of L sites, over one time slice or two, as the span W of
the linear functionals that decide it (its unknowns, such as the depth whose solvability is at issue, eliminated).

  - The extent test. A statement is pointwise when W is spanned by functionals each supported within a fixed radius of
    one site as the cut grows: its decision radius, the least r such that the functionals of W supported within r of
    some site span W, stays bounded. It is whole-cut when the decision radius grows with the cut: deciding it needs the
    whole cut or a closed piece of it. A constraint is both when it has a pointwise form and a whole-cut form and the
    whole-cut form's functionals lie in the span of the pointwise form's, the divergence theorem under closure.
  - The ordering test. A statement is order-free when W is spanned by functionals each supported on one time slice,
    one cut deciding it, and ordered when deciding it takes two slices and the step between them.

The rows are compute/inputs/typing.toml, and the tables are written from them. The check finds each local span by
restricting W to the functionals that vanish off a window; the second route solves for the same span as a joint null
space of W and the window's coordinates.

The gallery. The same file holds the five cases of the paper's gallery, each with the forms in which the field states
it, typed by the same two tests; three cases need a periodic square of sites, a torus, where a ring has no such form (in
one dimension the linear scalar curvature of a slice vanishes, and a divergence-free field is constant), and there a
window of radius r is the square of side 2r + 1 about a site. A case's split runs along an axis when one of its global
forms and one of its local forms sit at different ends of it. The split is read two ways, a finite choice: over every
form the case has, as the definition's "it is both when it has forms at both ends" reads it, and over only the forms
Table 1 names. Its signal speed is compute/signal_speeds.py's.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.linalg import null_space

from compute import inputs
from compute.routes import Route

SIZES = (8, 12, 16)
TORUS_SIZES = (4, 6, 8)
TORUS_FORMS = ("hamiltonian_check", "hamiltonian_integral", "hamiltonian_solve", "gauss_solve", "momentum_check",
               "divergence_free",
               "momentum_with_pressure", "pressure_check", "pressure_solve")
GALLERY_FORMS = ("continuity", "charge", "charge_flux_balance", "homogeneous_constraint", "homogeneous_integral",
                 "inhomogeneous_integral", "homogeneous_evolution") + TORUS_FORMS
READINGS = ("every form", "the forms Table 1 names")
STEP = 0.1  # a step's length in the evolution forms' stencils; the placements do not depend on it


def _ring(size, step):
    return (step % size + size) % size


class Lattice:
    """The variables of a discrete form on a ring (dimension one, sites the integers mod L) or a torus (dimension two,
    sites the pairs mod L): fields with one value per site on a time slice, and single values read at one site or at
    none. Rows are built once every variable is made."""

    def __init__(self, size, dimension):
        self.size, self.dimension = size, dimension
        self.points = [p[0] if dimension == 1 else p for p in itertools.product(range(size), repeat=dimension)]
        self.sites, self.slices = [], []

    def field(self, slice_=0):
        start = len(self.sites)
        self.sites += self.points
        self.slices += [slice_] * len(self.points)
        return {p: start + i for i, p in enumerate(self.points)}

    def value(self, site=None, slice_=0):
        self.sites.append(site)
        self.slices.append(slice_)
        return len(self.sites) - 1

    def shift(self, point, axis, step):
        if self.dimension == 1:
            return _ring(self.size, point + step)
        moved = list(point)
        moved[axis] = _ring(self.size, moved[axis] + step)
        return tuple(moved)

    def row(self, entries):
        out = np.zeros(len(self.sites))
        for index, coefficient in entries:
            out[index] += coefficient
        return out


def _eliminated(lattice, rows, columns):
    """The combinations of the rows that do not touch the eliminated columns: the statement with those unknowns gone."""
    system = np.array(rows)
    left = null_space(system[:, columns].T).T
    return list(left @ system)


def _laplacian(lattice, field, point, scale=1.0):
    """The lattice Laplacian of a field at a point, the sum over neighbours less 2 dimension times the point's value."""
    entries = [(field[point], -2.0 * lattice.dimension * scale)]
    for axis in range(lattice.dimension):
        for step in (1, -1):
            entries.append((field[lattice.shift(point, axis, step)], scale))
    return entries


def _metric_flux(lattice, h, point, i):
    """F_i = sum_j D-_j h_ij - D-_i (h_xx + h_yy) at a point, with backward differences."""
    out = []
    for j in range(2):
        out += [(h[(i, j)][point], 1.0), (h[(i, j)][lattice.shift(point, j, -1)], -1.0)]
    for diagonal in (h[(0, 0)], h[(1, 1)]):
        out += [(diagonal[point], -1.0), (diagonal[lattice.shift(point, i, -1)], 1.0)]
    return out


def _linear_curvature(lattice, h, point):
    """The linear scalar curvature of a slice, sum_i D+_i F_i: the divergence of the metric's flux, so its sum over a
    region is the flux through the region's edges, exactly."""
    out = []
    for i in range(2):
        out += _metric_flux(lattice, h, lattice.shift(point, i, 1), i)
        out += [(index, -c) for index, c in _metric_flux(lattice, h, point, i)]
    return out


def gallery_form(form, size):
    """The deciding functionals of a gallery form (rows), with each variable's site and time slice."""
    lattice = Lattice(size, 2 if form in TORUS_FORMS else 1)
    points, half = lattice.points, size // 2
    rows = []
    if form in ("continuity", "charge_flux_balance"):
        density, after, current = lattice.field(0), lattice.field(1), lattice.field(0)  # current[x] on the link x, x + 1
        balances = [lattice.row([(after[x], 1), (density[x], -1), (current[x], 1), (current[_ring(size, x - 1)], -1)])
                    for x in points]
        rows = balances if form == "continuity" else [sum(balances[x] for x in range(half))]
    elif form == "charge":
        density = lattice.field(0)
        charge = lattice.value()
        rows = [lattice.row([(density[x], 1) for x in points] + [(charge, -1)])]
    elif form in ("homogeneous_constraint", "homogeneous_integral", "inhomogeneous_integral"):
        rate, density = lattice.field(0), lattice.field(0)  # the expansion rate's and the density's perturbations
        constraint = [lattice.row([(rate[x], 2.0), (density[x], -1.0)]) for x in points]
        same = [] if form == "inhomogeneous_integral" else [
            lattice.row([(f[x], 1), (f[_ring(size, x + 1)], -1)]) for f in (rate, density) for x in points]
        rows = (constraint if form == "homogeneous_constraint" else [sum(constraint)]) + same
    elif form == "homogeneous_evolution":
        rate, density, rate_after, density_after = lattice.field(0), lattice.field(0), lattice.field(1), lattice.field(1)
        for x in points:
            rows.append(lattice.row([(rate_after[x], 1), (rate[x], -1 + 2 * STEP), (density[x], STEP / 2)]))
            rows.append(lattice.row([(density_after[x], 1), (density[x], -1 + 3 * STEP), (rate[x], 3 * STEP)]))
        rows += [lattice.row([(f[x], 1), (f[_ring(size, x + 1)], -1)])
                 for f in (rate, density, rate_after, density_after) for x in points]
    elif form in ("hamiltonian_check", "hamiltonian_integral"):
        xx, xy, yy, energy = lattice.field(), lattice.field(), lattice.field(), lattice.field()
        h = {(0, 0): xx, (0, 1): xy, (1, 0): xy, (1, 1): yy}
        checks = [lattice.row(_linear_curvature(lattice, h, p) + [(energy[p], -1)]) for p in points]
        rows = checks if form == "hamiltonian_check" else [sum(checks[k] for k, p in enumerate(points) if p[0] < half)]
    elif form in ("hamiltonian_solve", "gauss_solve", "pressure_solve", "pressure_check"):
        solution, source = lattice.field(), lattice.field()
        # the conformal factor's: R = -2 lap psi for h_ij = 2 psi delta_ij; the field's longitudinal part's, E = -grad phi,
        # so div E = -lap phi = rho (epsilon_0 = 1), Gauss's differential form solved (Jackson 1999)
        scale = {"hamiltonian_solve": -2.0, "gauss_solve": -1.0}.get(form, 1.0)
        rows = [lattice.row(_laplacian(lattice, solution, p, scale) + [(source[p], -1)]) for p in points]
        if form != "pressure_check":
            origin, neighbour = points[0], lattice.shift(points[0], 0, 1)
            difference = lattice.value(site=origin)
            rows = [np.append(r, 0.0) for r in rows]
            rows.append(lattice.row([(difference, 1), (solution[neighbour], -1), (solution[origin], 1)]))
            rows = _eliminated(lattice, rows, [solution[p] for p in points])
    elif form == "momentum_check":
        xx, xy, yy, px, py = lattice.field(), lattice.field(), lattice.field(), lattice.field(), lattice.field()
        k = {(0, 0): xx, (0, 1): xy, (1, 0): xy, (1, 1): yy}
        for p in points:
            for i, momentum in ((0, px), (1, py)):
                entries = []
                for j in range(2):
                    entries += [(k[(i, j)][lattice.shift(p, j, 1)], 1.0), (k[(i, j)][p], -1.0)]
                for diagonal in (xx, yy):
                    entries += [(diagonal[lattice.shift(p, i, 1)], -1.0), (diagonal[p], 1.0)]
                rows.append(lattice.row(entries + [(momentum[p], -1.0)]))
    elif form == "divergence_free":
        u, v = lattice.field(), lattice.field()  # u on each cell's east face, v on its north face
        rows = [lattice.row([(u[p], 1), (u[lattice.shift(p, 0, -1)], -1), (v[p], 1), (v[lattice.shift(p, 1, -1)], -1)])
                for p in points]
    elif form == "momentum_with_pressure":
        u, v, pressure = lattice.field(0), lattice.field(0), lattice.field(0)
        u_after, v_after = lattice.field(1), lattice.field(1)
        speed = 0.3  # a uniform flow carrying the perturbation
        for p in points:
            for now, after, axis in ((u, u_after, 0), (v, v_after, 1)):
                rows.append(lattice.row([(after[p], 1), (now[p], -1),
                                         (now[lattice.shift(p, 0, 1)], STEP * speed / 2),
                                         (now[lattice.shift(p, 0, -1)], -STEP * speed / 2),
                                         (pressure[lattice.shift(p, axis, 1)], STEP), (pressure[p], -STEP)]))
    else:
        raise ValueError(f"no gallery form {form}")
    width = len(lattice.sites)
    rows = [r if len(r) == width else np.append(r, np.zeros(width - len(r))) for r in rows]
    return np.array(rows), lattice.sites, lattice.slices


def form_sizes(form):
    """The cut sizes a form is typed at: rings of 8, 12 and 16 sites, or tori of side 4, 6 and 8."""
    return TORUS_SIZES if form in TORUS_FORMS else SIZES


def discrete_form(form, size):
    """A statement's deciding functionals W (rows) over its variables, with each variable's site (None for none) and
    time slice."""
    if form in GALLERY_FORMS:
        return gallery_form(form, size)
    sites, slices, rows = [], [], []

    def variables(count, slice_=0, at_sites=True):
        start = len(sites)
        for x in range(count):
            sites.append(x if at_sites else None)
            slices.append(slice_)
        return list(range(start, start + count))
    n = size
    if form in ("elliptic", "solvability"):
        u, s = variables(n), variables(n)
        c = variables(n) if form == "solvability" else None
        system = []
        for x in range(n):
            row = np.zeros(3 * n if c else 2 * n)
            row[u[x]] -= 2
            row[u[_ring(n, x + 1)]] += 1
            row[u[_ring(n, x - 1)]] += 1
            row[s[x]] -= 1 if not c else -1
            if c:
                row[c[x]] -= 1
            system.append(row)
        if c:
            for x in range(n):
                row = np.zeros(3 * n)
                row[c[x]], row[c[_ring(n, x + 1)]] = 1, -1
                system.append(row)
            a = np.array(system)
            left = null_space(a[:, u].T).T  # eliminate the depth u: the combinations that do not touch it
            rows = list(left @ a)
        else:
            rows = system
    elif form in ("gauss", "gauss_integral"):
        e, q = variables(n), variables(n)  # e[x] on the link from x to x + 1
        for x in range(n):
            row = np.zeros(2 * n)
            row[e[x]] += 1
            row[e[_ring(n, x - 1)]] -= 1
            row[q[x]] -= 1
            rows.append(row)
        if form == "gauss_integral":
            arc = range(n // 2)
            row = np.zeros(2 * n)
            for x in arc:
                row[q[x]] += 1
            row[e[n // 2 - 1]] -= 1
            row[e[_ring(n, -1)]] += 1
            rows = [row]
    elif form == "evolution":
        now, then = variables(n, 0), variables(n, 1)
        for x in range(n):
            row = np.zeros(2 * n)
            row[then[x]] = 1
            row[now[x]] = -1 + 2 * 0.1
            row[now[_ring(n, x + 1)]] -= 0.1
            row[now[_ring(n, x - 1)]] -= 0.1
            rows.append(row)
    elif form == "reading":
        field, reading = variables(n), variables(n)
        for x in range(n):
            row = np.zeros(2 * n)
            row[reading[x]], row[field[x]] = 1, -1
            rows.append(row)
    elif form == "elapsed":
        before, after, rate = variables(n, 0), variables(n, 1), variables(n, 0)
        for x in range(n):
            row = np.zeros(3 * n)
            row[after[x]], row[before[x]], row[rate[x]] = 1, -1, -1
            rows.append(row)
    else:
        raise ValueError(f"no discrete form {form}")
    return np.array(rows), sites, slices


def _rank(matrix):
    return int(np.linalg.matrix_rank(matrix, tol=1e-9)) if len(matrix) else 0


def local_span_by_restriction(w, keep):
    """The functionals of W's span that vanish off the kept coordinates: y^T W with y^T W[:, off] = 0."""
    off = [i for i in range(w.shape[1]) if not keep[i]]
    if not off:
        return w
    y = null_space(w[:, off].T)
    return (y.T @ w) if y.size else np.zeros((0, w.shape[1]))


def local_span_by_joint_null_space(w, keep):
    """The same span as the joint null space of [W^T, -P] over (y, z), P the kept coordinates' columns: the z part."""
    kept = [i for i in range(w.shape[1]) if keep[i]]
    projector = np.zeros((w.shape[1], len(kept)))
    for j, i in enumerate(kept):
        projector[i, j] = 1.0
    joint = null_space(np.hstack([w.T, -projector]))
    if not joint.size:
        return np.zeros((0, w.shape[1]))
    return (projector @ joint[w.shape[0]:]).T


def _distance(a, b, size):
    """The distance on a ring, or on a torus the larger of the two coordinates' ring distances."""
    if isinstance(a, tuple):
        return max(_distance(x, y, size) for x, y in zip(a, b))
    return min(abs(a - b), size - abs(a - b))


def decision_radius(form, size, local_span):
    """The least radius at which the functionals of W supported within it of some site span W."""
    w, sites, _ = discrete_form(form, size)
    full = _rank(w)
    points = Lattice(size, 2 if form in TORUS_FORMS else 1).points
    for radius in range(size):
        pieces = []
        for x in points:
            keep = [s is not None and _distance(s, x, size) <= radius for s in sites]
            pieces.append(local_span(w, keep))
        if _rank(np.vstack(pieces)) == full:
            return radius
    return size


def needs_two_slices(form, size, local_span):
    """Whether deciding the statement takes two time slices: W not spanned by functionals on one slice each."""
    w, _, slices = discrete_form(form, size)
    pieces = [local_span(w, [t == k for t in slices]) for k in (0, 1)]
    return _rank(np.vstack(pieces)) < _rank(w)


def joined(whole, pointwise, size):
    """Whether a whole-cut form's functionals lie in the span of a pointwise form's: the identity that joins them."""
    a, _, _ = discrete_form(whole, size)
    b, _, _ = discrete_form(pointwise, size)
    if a.shape[1] != b.shape[1]:
        # the solvability's variables (u, s, c) against the elliptic form's (u, s) with the constant read in s
        return None
    return _rank(np.vstack([b, a])) == _rank(b)


def _placed(form, local_span) -> dict:
    sizes = form_sizes(form)
    radii = [decision_radius(form, n, local_span) for n in sizes]
    extent = "pointwise" if len(set(radii)) == 1 else "whole-cut"
    ordering = "ordered" if needs_two_slices(form, sizes[0], local_span) else "order-free"
    return {"ordering": ordering, "extent": extent, "radii": [float(r) for r in radii]}


def statement_key(row) -> str:
    """A statement's key in the typing: its system and name, and for the gallery its case too."""
    return f"gallery: {row['case']}: {row['name']}" if row["system"] == "gallery" else f"{row['system']}: {row['name']}"


def split_axes(forms, placed) -> list[str]:
    """The axes along which some global form and some local form of a case sit at different ends."""
    found = []
    for axis in ("extent", "ordering"):
        ends = {role: {placed[statement_key(f)][axis] for f in forms if f["role"] == role} for role in ("global", "local")}
        if any(g != l for g in ends["global"] for l in ends["local"]):
            found.append(axis)
    return found


def _gallery(data, placed) -> dict:
    """Each case's split under each reading, its joins, its coincidence under homogeneity, and the received cells
    graded against the tests."""
    splits, joins, coincide, grades = {}, {}, {}, {}
    for case in data["case"]:
        forms = [r for r in data["statement"] if r["system"] == "gallery" and r["case"] == case["key"]]
        sides = [f for f in forms if f["role"] in ("global", "local")]
        by_reading = {READINGS[0]: split_axes(sides, placed), READINGS[1]: split_axes([f for f in sides if f["named"]], placed)}
        splits[case["key"]] = {k: " and ".join(v) for k, v in by_reading.items()}
        joins[case["key"]] = {f"{whole} in {point}": bool(joined(whole, point, form_sizes(whole)[0]))
                              for whole, point in case["joins"]}
        contrast = [f for f in forms if f["role"] == "contrast"]
        if contrast:
            homogeneous = all(placed[statement_key(f)]["extent"] == "pointwise" for f in sides)
            apart = all(placed[statement_key(f)]["extent"] == "whole-cut" for f in contrast)
            coincide[case["key"]] = homogeneous and apart
        grades[f"{case['key']}: the split"] = {k: "holds" if sorted(v) == sorted(case["expects_split"]) else "departs"
                                               for k, v in by_reading.items()}
        for f in forms:
            for axis, expected in f["expects"].items():
                grades[f"{case['key']}: {f['name']}: {axis}"] = (
                    "holds" if placed[statement_key(f)][axis] == expected else "departs")
    return {"the gallery's splits": splits, "the gallery's joins": joins,
            "the gallery's ends coinciding under homogeneity": coincide, "the received cells": grades}


def _typing(local_span) -> dict:
    data = inputs("typing")
    out = {}
    for row in data["statement"]:
        out[statement_key(row)] = _placed(row["form"], local_span)
    out["the Gauss constraint's integral form joined to its differential form"] = bool(joined("gauss_integral", "gauss", SIZES[0]))
    out.update(_gallery(data, out))
    return out


def typing_on_two_axes() -> dict:
    """The check: every statement of both systems and of the gallery typed by the two tests, each local span found by
    restriction, with the gallery's splits, joins and graded cells."""
    return _typing(local_span_by_restriction)


def typing_on_two_axes_by_joint_null_space() -> dict:
    """The second route: the same typing, each local span found as a joint null space."""
    return _typing(local_span_by_joint_null_space)


ROUTES = [Route(typing_on_two_axes, typing_on_two_axes_by_joint_null_space, tolerance=0.0)]


def _speed_words(value, infinite_word) -> str:
    return "light speed" if value == 1.0 else (infinite_word if value == float("inf") else f"{value:g} c")


def gallery_speeds() -> dict:
    """Each case's signal speed cell, from the characteristic speeds, and whether it is the received cell's reading."""
    from compute.signal_speeds import characteristic_speeds

    speeds = characteristic_speeds()
    out = {}
    for case in inputs("typing")["case"]:
        found = [speeds[system] for system, _ in case["speeds"]]
        words = [(_speed_words(v, case.get("infinite_word", "infinite")) + (f" {w}" if w else ""))
                 for v, (_, w) in zip(found, case["speeds"])]
        out[case["key"]] = {"speeds": found, "cell": "; ".join(words),
                            "received": "holds" if found == list(case["expects_speeds"]) else "departs"}
    return out


def received_cells() -> dict:
    """Each case's cells as Table 1 and Table 2 received them, read from the data file: its two names and the cells."""
    out = {}
    for case in inputs("typing")["case"]:
        cells = {k.removeprefix("received_"): v for k, v in case.items() if k.startswith("received_")}
        out[case["key"]] = {"name": f"{case['name']} [{case['cite']}]", "two_axes_name": case["two_axes_name"], **cells}
    return out


def gallery_split_cell(case, axes, coincide) -> str:
    """Table 1's 'the split runs between' cell from a case's split axes."""
    words = [case["extent_words"]] if "extent" in axes else []
    words += [case["ordering_words"]] if "ordering" in axes else []
    if coincide:
        words.append(case["coincide_words"])
    return "; ".join(words)


def TABLES() -> dict[str, str]:
    """The typing table of both systems; Table 1, the gallery with its split and signal speed graded; and Table 2, the
    gallery on two axes, every placement graded: each cell as the paper states it where the typing holds it, the
    typing's own words where it departs (gallery_cells)."""
    found = typing_on_two_axes()
    data = inputs("typing")
    lines = [r"\begin{tabular}{llll}", r"System & Statement & Ordering & Extent \\ \hline"]
    for row in data["statement"]:
        if row["system"] == "gallery":
            continue
        value = found[statement_key(row)]
        label = "filtered system" if row["system"] == "filtered" else "field equations"
        lines.append(f"{label} & {row['name']} & {value['ordering']} & {value['extent']} \\\\")
    lines.append(r"\end{tabular}")
    tables = {"typing": "\n".join(lines) + "\n"}
    from compute import notation
    from compute.tables import booktabs

    first, second = gallery_cells()
    tables["gallery"] = booktabs(GALLERY_COLUMNS, GALLERY_WIDTHS,
                                 [[notation.cell(c["printed"]) for c in row] for row in first])
    tables["gallery-two-axes"] = booktabs(["Case", "Ordering", "Extent"], [0.18, 0.4, 0.42],
                                          [[notation.cell(c["printed"]) for c in row] for row in second])
    return tables


GALLERY_COLUMNS = ["Case", "Global form", "Local form", "What joins them", "Where they part", "The split runs between",
                   "Signal speed"]
GALLERY_WIDTHS = [0.12, 0.15, 0.13, 0.15, 0.15, 0.15, 0.15]


def gallery_cells() -> tuple[list, list]:
    """Table 1's and Table 2's cells, each as stated, as printed and with its grade: a cell prints as the paper states
    it where the typing above places it so (its split, its signal speed, each form's ordering and extent), and prints
    the typing's own words where it departs."""
    found = typing_on_two_axes()
    data = inputs("typing")
    speeds = gallery_speeds()
    grades = found["the received cells"]
    first, second = [], []
    for case in data["case"]:
        key = case["key"]
        axes = found["the gallery's splits"][key][READINGS[0]].split(" and ")
        coincide = found["the gallery's ends coinciding under homogeneity"].get(key, False)
        split_holds = grades[f"{key}: the split"][READINGS[0]] == "holds"
        speed_holds = speeds[key]["received"] == "holds"
        cell = lambda stated, printed, holds, why="": {"stated": stated, "printed": printed,
                                                       "grade": "holds" if holds else "departs", "why": why}
        first.append([cell(f"{case['name']} [{case['cite']}]", f"{case['name']} [{case['cite']}]", True),
                      cell(case["received_global"], case["received_global"], True),
                      cell(case["received_local"], case["received_local"], True),
                      cell(case["received_joins"], case["received_joins"], True),
                      cell(case["received_parts"], case["received_parts"], True),
                      cell(case["received_split"], case["received_split"] if split_holds
                           else gallery_split_cell(case, axes, coincide), split_holds,
                           "" if split_holds else f"read over every form, the case splits on {' and '.join(axes)}"),
                      cell(case["received_speed"], case["received_speed"] if speed_holds else speeds[key]["cell"],
                           speed_holds)])
        forms = [r for r in data["statement"] if r["system"] == "gallery" and r["case"] == key]
        placed = lambda axis, roles: "; ".join(f"{f['label']} {found[statement_key(f)][axis]}" for f in forms
                                               if f["role"] in roles)
        holds = lambda axis: all(v == "holds" for k, v in grades.items()
                                 if k.startswith(f"{key}: ") and k.endswith(f": {axis}"))
        extent = placed("extent", ("global", "local")) + ("; " + placed("extent", ("contrast",)) if coincide else "")
        second.append([cell(case["two_axes_name"], case["two_axes_name"], True),
                       cell(case["received_ordering"], case["received_ordering"] if holds("ordering")
                            else placed("ordering", ("global", "local")), holds("ordering")),
                       cell(case["received_extent"], case["received_extent"] if holds("extent") else extent,
                            holds("extent"))])
    return first, second


# --- Figure 1: the gallery on two axes ----------------------------------------------------------------------------------
ROLES = {"global": ("o", "C0", "a global form"), "local": ("s", "C1", "a local form"),
         "contrast": ("x", "C7", "a form beside them, for contrast")}


def _wrapped(text, width=20):
    words, lines, line = text.split(), [], ""
    for word in words:
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return "\n".join(lines + [line])


PANEL_FONT = 8   # every label at the journal's least size at the figure's printed width
ROW = 1.25       # a panel's row height in its extent's units, so stacked forms' labels clear each other


def draw_gallery_two_axes(path) -> None:
    """Figure 1, the gallery on two axes: one panel per case, lettered a to e, each form at its place on extent
    (across) and ordering (down) as the tests put it, marked by its role in Table 1; the identities that join a
    case's forms drawn as lines, labelled; each case named beside its letter with its signal speed. Drawn at the
    journal's column width, 119 mm at most, its lettering 8 pt there."""
    from compute.figures import save, style

    plt = style()
    found = typing_on_two_axes()
    speeds = gallery_speeds()
    data = inputs("typing")
    figure, grid = plt.subplots(3, 2, figsize=(4.55, 6.75), layout="constrained",
                                gridspec_kw={"height_ratios": [0.98, 1.14, 1.1]})
    panels = list(grid.flat)
    for letter, axes, case in zip("abcde", panels, data["case"]):
        forms = [r for r in data["statement"] if r["system"] == "gallery" and r["case"] == case["key"]]
        cells: dict = {}
        for form in forms:
            placed = found[statement_key(form)]
            cell = (0 if placed["extent"] == "pointwise" else 1, 1 if placed["ordering"] == "order-free" else 0)
            cells.setdefault(cell, []).append(form)
        where, centred = {}, set()
        cells_of = {f["name"]: cell for cell, members in cells.items() for f in members}
        level = {(a, b) for a, b, _ in case["figure_joins"] if cells_of[a][1] == cells_of[b][1]}
        joined_along_extent = {name for pair in level for name in pair}
        # a form at the lower left of a join across both axes: its label goes beneath it, clear of the rising join
        rising = {min((a, b), key=lambda n: cells_of[n][1]) for a, b, _ in case["figure_joins"]
                  if cells_of[a][0] != cells_of[b][0] and cells_of[a][1] != cells_of[b][1]}
        for (x, y), members in cells.items():
            members = sorted(members, key=lambda f: f.get("figure_order", 0))  # stable: the file's order otherwise
            # a cell's forms sit higher where an identity is written beneath a join along extent, clearing the divide
            start = 0.45 if any(f["name"] in joined_along_extent for f in members) else 0.15
            for i, form in enumerate(members):
                lone = 0.45 if form["name"] in joined_along_extent else 0.7 if form["name"] in rising else 0.3
                base = lone if len(members) == 1 else start + i * 0.55
                where[form["name"]] = (x + 0.1, y * ROW + base)
            if len(members) == 1 and members[0]["role"] == "contrast":  # joined to nothing: the cell's middle
                where[members[0]["name"]] = (x + 0.5, y * ROW + 0.3)
                centred.add(members[0]["name"])
        for first, second, identity in case["figure_joins"]:
            (x1, y1), (x2, y2) = where[first], where[second]
            axes.plot([x1, x2], [y1, y2], color="C2", linestyle="-", linewidth=1.0, zorder=1)
            if y1 == y2:  # a join along extent: its identity beneath the line, clear of its markers, on a white ground
                axes.text((x1 + x2) / 2 + 0.05, y1 - 0.12, identity if len(identity) <= 20 else _wrapped(identity, 19),
                          fontsize=PANEL_FONT, color="C2",
                          ha="center", va="top", zorder=3,
                          bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
            elif x1 == x2:  # a join along ordering: its identity beside the line, below the divide
                axes.text(x1 + 0.07, ROW - 0.2, identity if len(identity) <= 20 else _wrapped(identity, 18),
                          fontsize=PANEL_FONT, color="C2", ha="left", va="top", zorder=3)
            else:  # a join across both: its identity in the empty quadrant beneath the join's upper end
                axes.text(max(x1, x2) - 0.04, ROW - 0.1, _wrapped(identity, 14), fontsize=PANEL_FONT,
                          color="C2", ha="left", va="top", zorder=3)
        for form in forms:
            marker, colour, _ = ROLES[form["role"]]
            x, y = where[form["name"]]
            axes.plot([x], [y], marker=marker, color=colour, markersize=5, linestyle="none", zorder=2)
            label = _wrapped(form.get("figure_label", form["label"]), 13)
            if form["name"] in centred:  # its label centred above it, so a long word stays inside the cell
                axes.text(x, y + 0.08, label, fontsize=PANEL_FONT, va="bottom", ha="center", zorder=3)
            elif form["name"] in rising:  # its join leaves up and to the right, so its label sits beneath it
                axes.text(x + 0.06, y - 0.07, label, fontsize=PANEL_FONT, va="top", ha="left", zorder=3)
            else:
                axes.text(x + 0.06, y + 0.05, label, fontsize=PANEL_FONT, va="bottom", ha="left", zorder=3)
        axes.axvline(1, color="C7", linewidth=0.8)
        axes.axhline(ROW, color="C7", linewidth=0.8)
        axes.set_xlim(0, 2)
        axes.set_ylim(0, 2 * ROW + 0.4)
        axes.set_xticks([0.5, 1.5], ["pointwise", "whole-cut"], fontsize=PANEL_FONT)
        axes.set_yticks([ROW / 2, 1.5 * ROW], ["ordered", "order-free"], fontsize=PANEL_FONT, rotation=90,
                        va="center")
        axes.grid(False)
        speed = speeds[case["key"]]["cell"].replace("; ", ", ")
        axes.set_title(f"$\\mathbf{{{letter}}}$  {case['two_axes_name']}\n"
                       + _wrapped(f"signal speed: {speed}", 34), fontsize=PANEL_FONT, loc="left")
    legend = panels[-1]
    legend.axis("off")
    for role, (marker, colour, label) in ROLES.items():
        legend.plot([], [], marker=marker, color=colour, linestyle="none", label=_wrapped(label, 20))
    legend.plot([], [], color="C2", linestyle="-", label=_wrapped("the identity that joins two forms", 20))
    legend.legend(loc="center", fontsize=PANEL_FONT)
    save(figure, path)


def FIGURES() -> dict:
    """Figure 1."""
    return {"the-gallery-on-two-axes": draw_gallery_two_axes}
