r"""Exact constraints do not glue, in their discrete form: Gauss's constraint (Jackson 1999) on a closed graph cut
into pieces.

A closed graph's cells are its vertices and its faces its edges, each edge carrying a flux; the charge at a vertex is
the divergence there, the flux leaving it less the flux arriving. The graph is drawn as Lemma 3's computation draws it:
24 vertices, 80 vertex pairs drawn at random with the self-pairs dropped, a ring through every vertex so that the graph
is connected, four pieces assigned at random, and a random flux.

  - A closed graph holds no net charge: the divergences sum to zero.
  - A piece's charge is its outward interface flux: the edges inside it cancel.
  - Composed from pieces that each carry their own copy of the flux, with one piece's copy of one interface edge raised
    by 0.7, the composed charges differ from the one flux's only at that edge's end in that piece, by the mismatch:
    a source on the interface, and nowhere else. The composed object meets the constraint on every piece and not on
    the whole, whose total charge is the mismatch.
  - So the two composed objects, the glued one and the mismatched one, agree on every piece's readings, the flux on the
    edges inside it, and differ on the whole-cut constraint; with the interface copies read too, the total is decided.

The check builds the divergence edge by edge and composes the pieces directly. The second route reads the same graph
through its incidence matrix: the all-ones row annihilates it, each piece's charge is its indicator against the
matrix, and on the space of the pieces' copies the whole-cut constraint lies outside the row space of the pieces'
interior readings and inside it once the interface copies join them.
"""
from __future__ import annotations

from functools import cache

import numpy as np

from compute.routes import Route

GRAPH = dict(seed=5, vertices=24, pairs=80, pieces=4)
MISMATCH = 0.7


@cache
def closed_graph():
    """The graph, its pieces and its flux, drawn in the order Lemma 3's computation draws them: the pairs, the pieces,
    the flux. Edges run from the smaller vertex to the larger."""
    rng = np.random.default_rng(GRAPH["seed"])
    n = GRAPH["vertices"]
    drawn = rng.integers(0, n, size=(GRAPH["pairs"], 2))
    edges = {tuple(sorted(int(v) for v in e)) for e in drawn if e[0] != e[1]}
    edges |= {tuple(sorted((v, (v + 1) % n))) for v in range(n)}
    edges = sorted(edges)
    piece = rng.integers(0, GRAPH["pieces"], size=n)
    flux = rng.normal(size=len(edges))
    return edges, piece, flux


def divergence(edges, flux, vertices):
    """The flux leaving each vertex less the flux arriving."""
    out = np.zeros(vertices)
    for (a, b), f in zip(edges, flux):
        out[a] += f
        out[b] -= f
    return out


def composed_charge(edges, piece, copies, vertices):
    """Each vertex reads the divergence of its own piece's copy of the flux."""
    out = np.zeros(vertices)
    for k, (a, b) in enumerate(edges):
        out[a] += copies[piece[a]][k]
        out[b] -= copies[piece[b]][k]
    return out


def interface_edges(edges, piece):
    """The edges whose two ends lie in different pieces."""
    return [k for k, (a, b) in enumerate(edges) if piece[a] != piece[b]]


def mismatched_copies(flux, pieces, which, edge, mismatch):
    """Every piece carries the flux, and piece `which` carries it raised by the mismatch on one edge."""
    copies = [flux.copy() for _ in range(pieces)]
    copies[which][edge] += mismatch
    return copies


def interior_readings(edges, piece, copies):
    """Each piece's readings: its copy of the flux on the edges with both ends in it."""
    return [[copies[i][k] for k, (a, b) in enumerate(edges) if piece[a] == i == piece[b]] for i in range(len(copies))]


def closed_graph_gauss() -> dict:
    """The check, edge by edge: the total charge, each piece's charge against its outward interface flux, the source a
    mismatch of 0.7 on the first interface edge puts at that edge's target end (its piece's copy raised), at its other
    end and elsewhere, the composed total, and whether the pieces' interior readings, and then those with the interface
    copies, decide the total."""
    edges, piece, flux = closed_graph()
    n, pieces = GRAPH["vertices"], GRAPH["pieces"]
    rho = divergence(edges, flux, n)
    cut = interface_edges(edges, piece)
    worst = 0.0
    for p in range(pieces):
        outward = sum(flux[k] if piece[edges[k][0]] == p else -flux[k] for k in cut if p in (piece[edges[k][0]], piece[edges[k][1]]))
        worst = max(worst, abs(rho[piece == p].sum() - outward))
    first = cut[0]
    a, b = edges[first]
    glued = [flux.copy() for _ in range(pieces)]
    shifted = mismatched_copies(flux, pieces, piece[b], first, MISMATCH)
    source = composed_charge(edges, piece, shifted, n) - rho
    elsewhere = max(abs(source[v]) for v in range(n) if v not in (a, b))
    same_inside = interior_readings(edges, piece, glued) == interior_readings(edges, piece, shifted)
    totals = (composed_charge(edges, piece, glued, n).sum(), composed_charge(edges, piece, shifted, n).sum())
    rng = np.random.default_rng(17)  # two objects that agree on the interface copies and differ inside
    inside = [k for k in range(len(edges)) if k not in cut]
    one, two = [flux.copy() for _ in range(pieces)], [flux.copy() for _ in range(pieces)]
    for i in range(pieces):
        one[i][inside] += rng.normal(size=len(inside))
        two[i][inside] += rng.normal(size=len(inside))
    decided_with = abs(composed_charge(edges, piece, one, n).sum() - composed_charge(edges, piece, two, n).sum()) < 1e-12
    return {"vertices": float(n), "edges": float(len(edges)), "interface_edges": float(len(cut)),
            "total_charge": float(abs(rho.sum())), "piece_charge_residual": float(worst),
            "source_at_the_raised_end": float(source[b]), "source_at_the_other_end": float(source[a]),
            "largest_source_elsewhere": float(elsewhere), "composed_total": float(totals[1]),
            "glued_total": float(abs(totals[0])),
            "decided_without_interface_data": bool(same_inside and abs(totals[0] - totals[1]) < 1e-12),
            "decided_with_interface_data": bool(decided_with)}


def incidence(edges, vertices):
    """The incidence matrix: +1 where an edge leaves a vertex, -1 where it arrives."""
    d = np.zeros((vertices, len(edges)))
    for k, (a, b) in enumerate(edges):
        d[a, k], d[b, k] = 1.0, -1.0
    return d


def in_row_space(rows, functional):
    """The part of a functional outside the row space of a reading matrix, by least squares, relative to its size."""
    if rows.shape[0] == 0:
        return float(np.linalg.norm(functional))
    coefficients, *_ = np.linalg.lstsq(rows.T, functional, rcond=None)
    return float(np.linalg.norm(rows.T @ coefficients - functional) / np.linalg.norm(functional))


def closed_graph_gauss_by_incidence() -> dict:
    """The second route, by the incidence matrix D: the all-ones row times D, each piece's indicator times D against
    the flux on its cut, the mismatch's source as D applied to the copies' difference on the raised end's rows, and on
    the space of the pieces' copies (piece by edge) the composed total as a functional, tested against the row space
    of the interior readings and of the interior and interface readings together."""
    edges, piece, flux = closed_graph()
    n, pieces, m = GRAPH["vertices"], GRAPH["pieces"], len(edges)
    d = incidence(edges, n)
    ones = np.ones(n)
    worst = 0.0
    cut = [k for k in range(m) if piece[edges[k][0]] != piece[edges[k][1]]]
    for p in range(pieces):
        indicator = (piece == p).astype(float)
        coboundary = indicator @ d  # supported on the cut: +1 on edges leaving the piece, -1 on edges entering
        worst = max(worst, abs(indicator @ d @ flux - coboundary[cut] @ flux[cut]))
    first = cut[0]
    a, b = edges[first]
    # copies as one vector over (piece, edge); the composed charge is a linear map on it
    composed = np.zeros((n, pieces * m))
    for k, (u, w) in enumerate(edges):
        composed[u, piece[u] * m + k] += 1.0
        composed[w, piece[w] * m + k] -= 1.0
    glued = np.tile(flux, pieces)
    shifted = glued.copy()
    shifted[piece[b] * m + first] += MISMATCH
    source = composed @ shifted - d @ flux
    elsewhere = max(abs(source[v]) for v in range(n) if v not in (a, b))
    total = ones @ composed
    interior = np.array([np.eye(pieces * m)[i * m + k] for i in range(pieces) for k in range(m)
                         if piece[edges[k][0]] == i == piece[edges[k][1]]])
    touching = np.array([np.eye(pieces * m)[piece[edges[k][end]] * m + k] for k in cut for end in (0, 1)])
    return {"vertices": float(n), "edges": float(m), "interface_edges": float(len(cut)),
            "total_charge": float(abs(ones @ d @ flux)), "piece_charge_residual": float(worst),
            "source_at_the_raised_end": float(source[b]), "source_at_the_other_end": float(source[a]),
            "largest_source_elsewhere": float(elsewhere), "composed_total": float(total @ shifted),
            "glued_total": float(abs(total @ glued)),
            "decided_without_interface_data": in_row_space(interior, total) < 1e-10,
            "decided_with_interface_data": in_row_space(np.vstack([interior, touching]), total) < 1e-10}


ROUTES = [Route(closed_graph_gauss, closed_graph_gauss_by_incidence, tolerance=1e-10)]
