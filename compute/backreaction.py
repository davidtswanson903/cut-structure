r"""Buchert's backreaction over a partition of a domain: exactly the pieces' backreactions and the spread of their
expansions.

For irrotational dust averaged over a domain D of a slice of a chosen foliation, the averaged equations carry the
kinematical backreaction (Buchert 2000)
    Q_D = (2/3)(<theta^2>_D - <theta>_D^2) - 2 <sigma^2>_D,
theta the expansion, sigma^2 the shear scalar, <.>_D the volume average over D. Partition D into pieces D_i with volume
weights w_i = V_i/V_D. A volume average over D is the weighted mean of the averages over the pieces, so
<sigma^2>_D = sum w_i <sigma^2>_i, and the law of total variance splits the expansion's variance over D into the mean
of its variances over the pieces and the variance of the pieces' means. So
    Q_D = sum_i w_i Q_{D_i} + (2/3) sum_i w_i (<theta>_{D_i} - <theta>_D)^2,
exactly: the coarse domain's unresolved term is its pieces' unresolved terms averaged plus what is resolved between the
two scales, the shape of (3). The split relates scalar averages on one foliation, and it does not close: two fine
fields with the same coarse averages, the pieces' <theta>_{D_i} and <sigma^2>_{D_i}, give different Q_D, so the
coarse description does not fix it.

A domain here is a set of cells, each with its volume and its values of theta and sigma^2, read as constant on it. The
check computes Q_D over seeded random fields directly and through the split, in floating point, for partitions into
two to eight pieces; expands the two-piece split symbolically (each piece's average expansion, its expansion's variance
and its shear free); and sets two fine fields with the same coarse averages side by side. The second route computes the
same in exact rational arithmetic, the random fields rounded to rationals, the two-piece identity evaluated at random
rational points, a polynomial identity's test, and reaches each residual as exactly zero.
"""
from __future__ import annotations

import fractions
import random

import sympy as sp

from compute.routes import Route

SEED = 20261125
DOMAINS = 12          # random domains in the check
CELLS = 48            # cells in each
PIECES = (2, 3, 5, 8)  # partitions of each domain into this many pieces
POINTS = 40           # random rational points at which the second route evaluates the two-piece identity
SAME_COARSE = {"pieces": [[0, 1], [2, 3]], "volumes": [1, 1, 1, 1], "shear": [0, 0, 0, 0],
               "uniform": [2, 2, 6, 6], "spread": [1, 3, 5, 7]}  # two fine fields, each piece's averages the same


def average(values, volumes):
    """The volume average of a cellwise value over the cells given."""
    return sum(v * w for v, w in zip(values, volumes)) / sum(volumes)


def backreaction(theta, shear, volumes):
    """Q_D = (2/3)(<theta^2>_D - <theta>_D^2) - 2 <sigma^2>_D over the cells given (Buchert 2000)."""
    mean = average(theta, volumes)
    return fractions.Fraction(2, 3) * (average([t * t for t in theta], volumes) - mean * mean) \
        - 2 * average(shear, volumes) if isinstance(mean, fractions.Fraction) else \
        (2 / 3) * (average([t * t for t in theta], volumes) - mean * mean) - 2 * average(shear, volumes)


def split(theta, shear, volumes, pieces):
    """The split: sum_i w_i Q_{D_i} + (2/3) sum_i w_i (<theta>_{D_i} - <theta>_D)^2, the pieces given as lists of cells."""
    total = sum(volumes)
    mean = average(theta, volumes)
    exact = isinstance(mean, fractions.Fraction)
    two_thirds = fractions.Fraction(2, 3) if exact else 2 / 3
    out = 0
    for piece in pieces:
        t, s, v = [theta[c] for c in piece], [shear[c] for c in piece], [volumes[c] for c in piece]
        weight = sum(v) / total
        out += weight * backreaction(t, s, v) + two_thirds * weight * (average(t, v) - mean) ** 2
    return out


def _fields(rng: random.Random):
    """A seeded domain: each cell's volume, expansion and shear scalar, and its partitions."""
    volumes = [rng.uniform(0.2, 2.0) for _ in range(CELLS)]
    theta = [rng.gauss(1.0, 0.6) for _ in range(CELLS)]
    shear = [rng.uniform(0.0, 0.3) for _ in range(CELLS)]
    partitions = []
    for count in PIECES:
        cells = list(range(CELLS))
        rng.shuffle(cells)
        cuts = sorted(rng.sample(range(1, CELLS), count - 1))
        partitions.append([cells[a:b] for a, b in zip([0, *cuts], [*cuts, CELLS])])
    return volumes, theta, shear, partitions


def _two_pieces_symbols():
    """Two pieces, each with its weight, its average expansion t_i, its expansion's variance v_i and its shear s_i."""
    w = sp.Symbol("w", positive=True)
    t1, t2, v1, v2, s1, s2 = sp.symbols("t1 t2 v1 v2 s1 s2", real=True)
    return w, (t1, t2), (v1, v2), (s1, s2)


def _two_pieces_residual(w, t, v, s):
    """Q_D over the two pieces, from their averages, less the split: zero for every weight and average."""
    weights = (w, 1 - w)
    mean = weights[0] * t[0] + weights[1] * t[1]
    square = sum(weights[i] * (t[i] ** 2 + v[i]) for i in range(2))   # <theta^2>_D from each piece's mean and variance
    whole = sp.Rational(2, 3) * (square - mean ** 2) - 2 * sum(weights[i] * s[i] for i in range(2))
    pieces = sum(weights[i] * (sp.Rational(2, 3) * v[i] - 2 * s[i]) for i in range(2))
    spread = sp.Rational(2, 3) * sum(weights[i] * (t[i] - mean) ** 2 for i in range(2))
    return whole - pieces - spread


def _same_coarse(exact: bool):
    """The two fine fields' Q_D, each piece's averages the same."""
    convert = fractions.Fraction if exact else float
    data = SAME_COARSE
    volumes, shear = [convert(x) for x in data["volumes"]], [convert(x) for x in data["shear"]]
    out = {}
    for name in ("uniform", "spread"):
        theta = [convert(x) for x in data[name]]
        out[name] = {"pieces' average expansions": [average([theta[c] for c in p], [volumes[c] for c in p])
                                                    for p in data["pieces"]],
                     "Q_D": backreaction(theta, shear, volumes)}
    return out


def _result(largest, symbolic, same):
    return {"the split's largest residual over every partition": largest,
            "the two-piece split, symbolically": symbolic,
            "two fine fields with the same coarse averages": same,
            "the coarse averages fix Q_D": same["uniform"]["Q_D"] == same["spread"]["Q_D"]}


def backreaction_split() -> dict:
    """The check: Q_D directly and through the split for every seeded partition, in floating point; the two-piece split
    expanded symbolically; and two fine fields with the same coarse averages and different Q_D."""
    rng = random.Random(SEED)
    largest = 0.0
    for _ in range(DOMAINS):
        volumes, theta, shear, partitions = _fields(rng)
        whole = backreaction(theta, shear, volumes)
        for pieces in partitions:
            largest = max(largest, abs(float(whole - split(theta, shear, volumes, pieces))))
    w, t, v, s = _two_pieces_symbols()
    symbolic = float(sp.expand(_two_pieces_residual(w, t, v, s)) != 0)
    return _result(largest, symbolic, _same_coarse(exact=False))


def backreaction_split_exactly() -> dict:
    """The second route: the same partitions with every value rounded to a rational, in exact arithmetic; the
    two-piece identity at random rational points; and the two fine fields in exact arithmetic."""
    rng = random.Random(SEED)
    largest = fractions.Fraction(0)
    for _ in range(DOMAINS):
        volumes, theta, shear, partitions = _fields(rng)
        rational = [[fractions.Fraction(round(x * 1000), 1000) for x in column] for column in (volumes, theta, shear)]
        whole = backreaction(rational[1], rational[2], rational[0])
        for pieces in partitions:
            largest = max(largest, abs(whole - split(rational[1], rational[2], rational[0], pieces)))
    points = random.Random(SEED + 1)
    symbolic = fractions.Fraction(0)
    for _ in range(POINTS):
        draw = lambda: fractions.Fraction(points.randint(-50, 50), points.randint(1, 20))
        w = fractions.Fraction(points.randint(1, 99), 100)
        residual = _two_pieces_residual(sp.Rational(w), (sp.Rational(draw()), sp.Rational(draw())),
                                        (sp.Rational(abs(draw())), sp.Rational(abs(draw()))),
                                        (sp.Rational(abs(draw())), sp.Rational(abs(draw()))))
        symbolic = max(symbolic, abs(fractions.Fraction(str(residual))))
    return _result(float(largest), float(symbolic != 0), _same_coarse(exact=True))


ROUTES = [Route(backreaction_split, backreaction_split_exactly, tolerance=1e-12)]
