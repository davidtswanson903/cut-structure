"""The paper's computations: one module per computation, each equation a function with an independent second route.

The computation modules sit beside the machinery that gathers them: `numbers` writes every number the paper prints
into paper/numbers.tex, `routes` reaches each computed result its second way, `tables` and `figures` write tables/ and
figures/, `conformance` sets each computed value against its record in records/, and `notation` sets the plain-text
mathematics of the manuscript's prose and of the tables as LaTeX, by one table; `methods` holds the standard
numerical methods the computations share, each in a function of its own with its source, and REFERENCES.md lists
the works the code cites. A computation reads its parameters from compute/inputs/ and writes nothing else. The
package needs the Python that pyproject.toml's requires-python names, and refuses an older one, naming both.
"""
from __future__ import annotations

import importlib
import os
import pathlib
import pkgutil
import re
import sys
import tomllib

# Every computation runs its numerical libraries on one thread, so results do not depend on the machine and parallel
# runs do not oversubscribe it; set before numpy or scipy first loads.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

ROOT = pathlib.Path(__file__).resolve().parents[1]  # the deposit
INPUTS = ROOT / "compute" / "inputs"
MACHINERY = ("numbers", "routes", "tables", "figures", "conformance", "notation", "methods")


def required_python(pyproject: pathlib.Path = ROOT / "pyproject.toml") -> tuple[int, int] | None:
    """The least Python version requires-python names, read without tomllib so an older interpreter can still say
    what it lacks."""
    try:
        text = pyproject.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None  # an installed copy, away from its pyproject.toml
    found = re.search(r'^requires-python\s*=\s*">=\s*(\d+)\.(\d+)', text, re.M)
    return (int(found.group(1)), int(found.group(2))) if found else None


def require_python(version: tuple = tuple(sys.version_info), pyproject: pathlib.Path = ROOT / "pyproject.toml") -> None:
    """Refuse an interpreter older than the one the deposit requires, naming both."""
    least = required_python(pyproject)
    if least and tuple(version[:2]) < least:
        raise SystemExit(f"this deposit needs Python {least[0]}.{least[1]} or later (requires-python in "
                         f"pyproject.toml); this is Python {version[0]}.{version[1]}")


def inputs(name: str) -> dict:
    """The parameters and settings a computation reads, compute/inputs/<name>.toml, each with its source where it is
    a measured or defined value."""
    with open(INPUTS / f"{name}.toml", "rb") as handle:
        return tomllib.load(handle)


def computations() -> list:
    """The computation modules of the package, imported, in the order of their names; the machinery is not one."""
    found = []
    for info in sorted(pkgutil.iter_modules([str(ROOT / "compute")]), key=lambda m: m.name):
        if info.name not in MACHINERY and not info.name.startswith("_"):
            found.append(importlib.import_module(f"compute.{info.name}"))
    return found


require_python()
