"""The second-route report: every computed result reached two ways, and the ones with no second route listed.

    python -m compute.routes    run every pair; fail on a disagreement; list each result with no second route

A computation module offers its pairs by `ROUTES`, a list of `Route`s. A route's `check` is the function that
computes the paper's result; its `second_route` reaches the same result another way, written apart from it, and the
two must agree within `tolerance` (zero for an exact result). Where no second route exists yet, `second_route` is
None and `none` says why; the report lists each such result.
"""
from __future__ import annotations

import dataclasses
import fractions
import math
import sys
from typing import Callable

from compute import computations


@dataclasses.dataclass(frozen=True)
class Route:
    """A computed result's two ways: the check that computes it, and its second route, or None with the reason."""
    check: Callable[[], object]
    second_route: Callable[[], object] | None
    tolerance: float = 0.0
    none: str = ""


def agree(a, b, tolerance: float) -> bool:
    """Whether two results are the same: numbers within the tolerance, exact ones equal, sequences and mappings
    entry by entry."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(agree(a[k], b[k], tolerance) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(agree(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, (int, fractions.Fraction)) and isinstance(b, (int, fractions.Fraction)) and tolerance == 0:
        return a == b
    if isinstance(a, (int, float, fractions.Fraction)) and isinstance(b, (int, float, fractions.Fraction)):
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tolerance) or float(a) == float(b)
    return a == b


def routes() -> list[Route]:
    """Every pair the computation modules offer."""
    return [r for module in computations() if hasattr(module, "ROUTES") for r in module.ROUTES]


def report(pairs: list[Route]) -> tuple[list[str], list[str]]:
    """The disagreements, and the results with no second route, each with its reason."""
    disagree, alone = [], []
    for r in pairs:
        name = f"{r.check.__module__}.{r.check.__name__}"
        if r.second_route is None:
            alone.append(f"{name}: no second route ({r.none or 'no reason given'})")
            continue
        first, second = r.check(), r.second_route()
        if not agree(first, second, r.tolerance):
            disagree.append(f"{name} gives {first!r}, its second route {r.second_route.__name__} gives {second!r}")
    return disagree, alone


def main() -> int:
    pairs = routes()
    disagree, alone = report(pairs)
    for line in disagree:
        print(f"disagrees: {line}")
    for line in alone:
        print(f"one route: {line}")
    print(f"{len(pairs) - len(alone)} results reached two ways, {len(alone)} with one, {len(disagree)} disagreeing")
    return 1 if disagree else 0


if __name__ == "__main__":
    sys.exit(main())
