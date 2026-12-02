"""Every figure the paper shows, drawn into figures/ from the computations.

    python -m compute.figures    draw figures/<name>.pdf for each figure a computation offers

A computation module offers its figures by a function `FIGURES()` returning {name: a function that draws the figure
into the path it is given}; each figure is drawn from the computation it names, never by hand. Every figure takes one
look: matplotlib's ten default colours for the series, a 9-point font and a light grid, and a marker or a line style
on every series as well, so that a figure still reads in grey. Its lettering is embedded as TrueType outlines (Type 42)
rather than matplotlib's default Type 3, which journals' checks of a submitted PDF may refuse. A drawing function may
also be given a .png path, to look at the figure.
"""
from __future__ import annotations

import sys

from compute import ROOT, computations

OUT = ROOT / "figures"
STYLE = {"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False, "pdf.fonttype": 42}
METADATA = {"CreationDate": None}  # so a figure redrawn from the same results is the same file


def style():
    """The figures' look, set before any figure is drawn; returns pyplot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(STYLE)
    plt.rcParams["axes.prop_cycle"] = matplotlib.rcParamsDefault["axes.prop_cycle"]
    return plt


def save(figure, path):
    """Write a figure to its path (PDF for the paper, PNG to look at), and close it."""
    figure.savefig(path, metadata=METADATA if str(path).endswith(".pdf") else None, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(figure)


def figures() -> dict:
    """Every figure the computations offer, by name, with the function that draws it."""
    found: dict = {}
    for module in computations():
        for name, draw in (module.FIGURES() if hasattr(module, "FIGURES") else {}).items():
            if name in found:
                raise ValueError(f"two computations offer the figure {name}")
            found[name] = draw
    return found


def main() -> int:
    style()
    found = figures()
    OUT.mkdir(exist_ok=True)
    for name, draw in found.items():
        draw(OUT / f"{name}.pdf")
    print(f"drew {len(found)} figures into figures/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
