r"""The decay ledger's physics rows: each substrate with what it carries, its own rate, the measurement that finds or
bounds the rate, its source, and the verdict; a substrate with no rate of its own is fitted rather than found.

The rows are compute/inputs/decay_ledger.toml. The dead cases' rows (and the one contrast beyond them) are cited; the
two systems' rows are computed: their rate cells print the numbers compute/substrate_rate.py gives, and their
verdicts are read off its rates. The filtered system's flow beneath carries a rate when its enstrophy's mean
logarithmic rate is not zero; the field equations' levels carry none at the regress's fixed point when both the
shares' redistribution and the count leave the clock unmoved there; a regress that stops carries one when the count
moves the clock, and has a bottom.
"""
from __future__ import annotations

from compute import inputs, substrate_rate

VERDICTS = {"carries": "carries a rate: occupies the option",
            "none": "no rate: fails the ledger",
            "bottom": "carries a rate, and has a bottom, which the measured β bounds from below"}


def verdict(source: str) -> str:
    """A system row's verdict, read off the computed rates."""
    if source == "flow_beneath":
        return VERDICTS["carries"] if substrate_rate.flow_beneath_rate()["mean_rate"] != 0 else VERDICTS["none"]
    drift = substrate_rate.levels_clock_drift()
    if source == "fixed_point":
        unmoved = drift["fixed_point_redistribution"] == 0 and drift["fixed_point_count"] == 0
        return VERDICTS["none"] if unmoved else VERDICTS["carries"]
    if source == "stopped_regress":
        return VERDICTS["bottom"] if drift["count_over_u_squared_per_n_squared"] != 0 else VERDICTS["none"]
    raise ValueError(f"no verdict from {source}")


def ledger_rows() -> list[dict]:
    """The rows, each rate cell's {key} replaced by its number as the paper prints it and each system's verdict
    read off its rate."""
    printed = {n.key: n.tex() for n in substrate_rate.NUMBERS()}
    out = []
    for row in inputs("decay_ledger")["row"]:
        rate, measurement = row["rate"], row["measurement"]
        for key in row.get("numbers", []):
            rate = rate.replace("{" + key + "}", f"${printed[key]}$")
            measurement = measurement.replace("{" + key + "}", f"${printed[key]}$")
        out.append({**row, "rate": rate, "measurement": measurement,
                    "verdict": row.get("verdict") or verdict(row["verdict_from"])})
    return out


def TABLES() -> dict[str, str]:
    """The ledger's physics rows, the rows beyond the paper's named cases marked, and each source not yet checked."""
    lines = [r"\begin{tabular}{p{2.6cm}p{2.6cm}p{3.0cm}p{3.0cm}p{2.4cm}p{2.0cm}}",
             r"Substrate & What it carries & Its own rate & The measurement that finds or bounds it & Source & Verdict \\ \hline"]
    for row in ledger_rows():
        mark = r"$^{\dagger}$" if row["beyond"] else ""
        source = row["source"] + {True: "", "secondary": r"$^{\ddagger}$"}.get(row["checked"], r"$^{*}$")
        lines.append(f"{row['substrate']}{mark} & {row['carries']} & {row['rate']} & {row['measurement']} & {source} & "
                     f"{row['verdict']} \\\\")
    lines.append(r"\end{tabular}")
    lines.append(r"% $^{\dagger}$ a row beyond the paper's named cases, entered as a contrast; $^{*}$ a source to be checked when "
                 r"retrieved; $^{\ddagger}$ a source checked against a secondary source only")
    return {"decay-ledger": "\n".join(lines) + "\n"}
