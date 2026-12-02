r"""Table 3, the two systems through the same items, generated: each cell as the paper states it, graded by the
computations behind it, printed as stated where it holds and as the deposit's result where it departs.

The cells are compute/inputs/demonstrations.toml's. A cell's grade reads the computations: each numeral it prints
must be the number its key computes, as the paper prints that number (the second order's coefficients, the eikonal
ringdown), and the field equations' constant on a closed whole must be Einstein's static relation, 4 pi G rho-bar/c^2,
for the cell to hold as stated; where the closed whole gives another constant (compute/closed_whole.py), the cell
prints that constant. An awaits mark in a cell goes, its result having landed: the table prints the result. The
numbers print by macro, so the table shows each one as paper/numbers.tex defines it.
"""
from __future__ import annotations

import functools

from compute import inputs, notation
from compute.numbers import offered, plain

WIDTHS = [0.16, 0.32, 0.28, 0.24]
COLUMNS = ("item", "filtered", "field", "standing")
CONSTANT = "field.closed-whole.constant-coefficient"
# Einstein's static relation, Lambda = 4 pi G rho-bar/c^2 (Einstein 1917), as a multiple of pi G rho-bar/c^2
EINSTEIN = 4


@functools.lru_cache(maxsize=1)
def cells() -> tuple[dict, ...]:
    """Each row's cells: for each column, the cell as stated, the cell as printed (plain text), its LaTeX and its
    grade, holds or departs, with the reason where it departs."""
    data = inputs("demonstrations")
    keys = {key for row in data["row"] for _, _, key in row.get("numbers", [])} | {CONSTANT}
    found = offered(keys)
    rows = []
    for row in data["row"]:
        numbers = row.get("numbers", [])
        out = {}
        for column in COLUMNS:
            stated = row[column]
            printed, grade, why, cell_numbers = notation.without_marks(stated), "holds", "", []
            for phrase, numeral, key in numbers:
                if phrase in stated:
                    cell_numbers.append([phrase, numeral, key])
                    if plain(found[key]) != numeral:
                        grade, why = "departs", f"{numeral} is computed as {plain(found[key])}"
            if column == "field" and "found_field" in row:
                coefficient = found[CONSTANT]
                if coefficient.value != EINSTEIN:
                    grade = "departs"
                    why = f"the closed whole fixes the constant at {plain(coefficient)} pi G rho-bar/c^2, not Einstein's"
                    printed = row["found_field"].replace("{coefficient}", plain(coefficient))
                    cell_numbers = [[f"Λ = {plain(coefficient)}π", plain(coefficient), CONSTANT]]
            latex = notation.cell(printed, cell_numbers)
            out[column] = {"stated": stated, "printed": printed, "latex": latex, "grade": grade, "why": why}
        rows.append(out)
    return tuple(rows)


def TABLES() -> dict[str, str]:
    """Table 3."""
    data = inputs("demonstrations")
    rows = [[row[c]["latex"] for c in COLUMNS] for row in cells()]
    from compute.tables import booktabs

    return {"demonstrations": booktabs(data["columns"], WIDTHS, rows)}
